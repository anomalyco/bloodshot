// Closed fluid boxes, clocked by each authored event rather than the
// playback rate. All state is under the canvas lock. Checkpoints accelerate
// random access; the canonical input is still geometry + recipe + time.
#import "pathtrace_plume_slots.h"
#import "pathtrace_aether_pool.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#pragma GCC visibility push(hidden)

enum { Clear, Predict, React, Diverge, Poisson, Project, Refine, Cluster, Prefix, Gather, Illuminate, Blend, Pipelines };
enum { TickHz=BsPlumeTickHz, Sweeps=12, Anchors=BsPlumeAnchors, Period=48 };
static id<MTLComputePipelineState> kernel[Pipelines];
static NSString *g_fireMsl;
// Shared single-solve scratch textures (plumes integrate sequentially and finish
// before the next slot begins; only single-plume ae36 retains spin..movingGas).
static id<MTLTexture> g_advection, g_movingGas, g_spin, g_provisional, g_pressure[2], g_rhs;
static id<MTLTexture> g_loopA, g_loopB, g_loopCoarseA, g_loopSkinB, g_loopSkin, g_loopGasB, g_loopGas;
static BsTex3Pool g_plumePool = {
    .tag = "fluid", .maxEntries = 56u, .maxBytesCap = 768ull << 20, .minBytesFloor = 128ull << 20, .wsDiv = 32u
};
typedef BsPlumeState State;

// Evaluate each trajectory once per solver step. A head is swept between
// two times, not stamped at the end: even a thin, fast tail stays joined.
// The recipe is never mutated in the checkpoint key or between seeks.
static simd_float3 stream_point(BsFireJet q,float t) {
    float x=t*(1.79f-.79f*t);
    return x*q.reach.xyz+(4*x*(1-x))*q.bow.xyz;
}

static void sweep_streams(BsFireBox *step,const BsFireJet *jets) {
    float end=step->clock.x,dt=step->grid.w;
    int active=0;
    float limit=0;
    for (int i=0;i<(int)step->streams.x;++i) {
        BsFireJet q=jets[i];
        float lo=fmaxf(q.shape.y,end-dt),hi=fminf(q.shape.z,end);
        if (hi<=lo) continue;
        float span=q.shape.z-q.shape.y;
        float a=(lo-q.shape.y)/span,b=(hi-q.shape.y)/span;
        simd_float3 first=stream_point(q,a),last=stream_point(q,b);
        float t=(a+b)*.5f;
        float radius=q.shape.x*(.419f+t*(1.089f-.508f*t));
        // A short wick vents at the base and narrows towards the tip.
        // Shape only the injected segment; all previous gas is advected.
        if (q.reach.w>0) {
            float wick=q.shape.x*(1.f-.938f*t*(1.45f-.45f*t));
            radius+=q.reach.w*(wick-radius);
        }
        float tail=fmaxf(0.f,fminf(1.f,(1-t)*3.1f));
        float gain=q.shape.w*tail*((hi-lo)/dt);
        simd_float3 velocity=(last-first)/fmaxf(.00001f,hi-lo);
        float speed=simd_length(velocity);
        step->jets[active++]=(BsFireJet){
            simd_make_float4(first,radius),simd_make_float4(last,gain),
            simd_make_float4(velocity/fmaxf(.001f,speed),speed)
        };
        limit=fmaxf(limit,fmaxf(simd_length(first),simd_length(last))+radius*1.98f);
    }
    step->streams.y=active;
    step->streams.z=limit*limit;
}

static BsPlumeSlot g_slots[BS_PLUME_MAX];
static uint64_t g_slotClock = 0;
static bool g_slotsInit = false;

static void init_slots_once(void) {
    if (g_slotsInit) return;
    for (unsigned s=0;s<BS_PLUME_MAX;++s) {
        g_slots[s].solved=-1;
        g_slots[s].holdTick=-1;
        for (int i=0;i<Anchors;++i) g_slots[s].keyTick[i]=-1;
    }
    g_slotsInit=true;
}

void bs_plume_begin_frame(void) {
    init_slots_once();
    for (unsigned s=0;s<BS_PLUME_MAX;++s) g_slots[s].usedThisFrame=false;
}

void bs_plume_slot_forget(unsigned idx) {
    if (idx>=BS_PLUME_MAX) return;
    BsPlumeSlot *sl=&g_slots[idx];
    sl->identity=nil;
    sl->meshVel=nil;
    sl->moving.meta=simd_make_uint4(0,0,0,0);
    sl->solved=-1;
    sl->holdTick=-1;
    sl->hold[0]=(State){0}; sl->hold[1]=(State){0};
    bs_plume_release_rest36(sl);
    for (int i=0;i<Anchors;++i) sl->keyTick[i]=-1;
    bs_aether_forget_slot(idx);
}

void bs_fire_forget(void) {
    bs_maps_clear_plumes();
    for (unsigned s=0;s<BS_PLUME_MAX;++s) {
        g_slots[s].identity=nil;
        g_slots[s].meshVel=nil;
        g_slots[s].moving.meta=simd_make_uint4(0,0,0,0);
        g_slots[s].solved=-1;
        g_slots[s].holdTick=-1;
        g_slots[s].hold[0]=(State){0}; g_slots[s].hold[1]=(State){0};
        for (int k=0;k<4;++k) g_slots[s].rest36[k]=nil;
        g_slots[s].usedThisFrame=false;
        for (int i=0;i<Anchors;++i) g_slots[s].keyTick[i]=-1;
    }
    g_advection=nil; g_movingGas=nil; g_spin=nil; g_provisional=nil;
    g_rhs=nil; g_pressure[0]=nil; g_pressure[1]=nil;
    g_loopA=nil; g_loopB=nil; g_loopCoarseA=nil;
    g_loopSkinB=nil; g_loopSkin=nil; g_loopGasB=nil; g_loopGas=nil;
    bs_tex3_pool_clear(&g_plumePool);
    g_slotsInit=true;
    bs_aether_forget();
}

bool bs_plume_compile_pipelines(const char *kind, NSString *const *names, size_t count,
                                id<MTLComputePipelineState> __strong *out, char *err, size_t cap) {
    if (!g_fireMsl) {
        g_fireMsl=[@[bs_fire_fluid(),@"#define AE_PREPASS 1",bs_trace_maps(),@"#undef AE_PREPASS",
                     bs_fire_shading(),bs_aether_vol_msl()] componentsJoinedByString:@"\n"];
    }
    return bs_metal_compile_pipelines(g_fireMsl,kind,names,count,out,err,cap);
}

void bs_plume_capture_steam_scratch(id<MTLTexture> __strong out[6]) {
    out[0]=g_spin; out[1]=g_provisional;
    out[2]=g_advection; out[3]=g_movingGas;
}

bool bs_plume_ready(char *err,size_t cap) {
    static NSString *const names[Pipelines]={
        @"empty_fire",@"predict_fire",@"react_fire",@"diverge_fire",@"poisson_fire",
        @"project_fire",@"refine_fire",@"cluster_fire",@"prefix_fire",@"gather_fire",@"illuminate_fire",@"blend_fire"
    };
    if (kernel[Blend]) return true;
    return bs_plume_compile_pipelines("plume",names,Pipelines,kernel,err,cap);
}

static bool image(id<MTLTexture> __strong *out,MTLSize n,MTLPixelFormat format) {
    id<MTLDevice> dev=bs_metal_device();
    if (!dev) return false;
    id<MTLTexture> t=*out;
    if (t && t.device==dev && t.pixelFormat==format &&
        t.width==n.width && t.height==n.height && t.depth==n.depth) return true;
    bool upload=format==MTLPixelFormatRGBA32Float;
    MTLTextureDescriptor *d=[MTLTextureDescriptor new];
    d.textureType=MTLTextureType3D;
    d.pixelFormat=format;
    d.usage=upload ? MTLTextureUsageShaderRead : MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    d.storageMode=upload ? MTLStorageModeShared : MTLStorageModePrivate;
    d.hazardTrackingMode=MTLHazardTrackingModeTracked;
    d.width=n.width;
    d.height=n.height;
    d.depth=n.depth;
    *out=[dev newTextureWithDescriptor:d];
    return *out!=nil;
}

static bool allocate_state(State *p,MTLSize n) {
    return image(&p->flow,n,MTLPixelFormatRGBA16Float) &&
           image(&p->gas,n,MTLPixelFormatRGBA16Float) &&
           image(&p->skin,n,MTLPixelFormatRGBA16Float) &&
           image(&p->restA,n,MTLPixelFormatRGBA16Float) &&
           image(&p->restB,n,MTLPixelFormatRGBA16Float) &&
           image(&p->ash,n,MTLPixelFormatRGBA16Float);
}

MTLSize bs_plume_cell_count(const BsFireBox *s) {
    return MTLSizeMake(s->grid.x,s->grid.y,s->grid.z);
}

static bool scratch_image(id<MTLTexture> __strong *out,MTLSize n,MTLPixelFormat format) {
    return bs_tex3_pool_acquire(&g_plumePool,out,n.width,n.height,n.depth,format,1u,
                                MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
}

void bs_plume_release_rest36(BsPlumeSlot *sl) {
    for (int k=0;k<4;++k) {
        if (!sl->rest36[k]) continue;
        id<MTLTexture> t=sl->rest36[k];
        sl->rest36[k]=nil;
        bs_tex3_pool_park(&g_plumePool,t);
    }
}

bool bs_plume_acquire_rest36(BsPlumeSlot *sl,MTLSize n,bool sameEndpoint,
                             id<MTLTexture> __strong out[6],char *err,size_t cap) {
    int need=sameEndpoint ? 2 : 4;
    for (int k=need;k<4;++k) {
        if (!sl->rest36[k]) continue;
        id<MTLTexture> t=sl->rest36[k];
        sl->rest36[k]=nil;
        bs_tex3_pool_park(&g_plumePool,t);
    }
    for (int k=0;k<need;++k) {
        if (!scratch_image(&sl->rest36[k],n,MTLPixelFormatRGBA16Float)) {
            bs_plume_release_rest36(sl);
            bs_err_set(err,cap,"Scene3D multi-plume ae36 rest-map allocation failed");
            return false;
        }
    }
    out[0]=sl->rest36[0]; out[1]=sl->rest36[1];
    out[2]=sameEndpoint ? sl->rest36[0] : sl->rest36[2];
    out[3]=sameEndpoint ? sl->rest36[1] : sl->rest36[3];
    return true;
}

bool bs_plume_ensure_scratch(MTLSize n,char *err,size_t cap) {
    if (scratch_image(&g_advection,n,MTLPixelFormatRGBA16Float) &&
        scratch_image(&g_movingGas,n,MTLPixelFormatRGBA16Float) &&
        scratch_image(&g_spin,n,MTLPixelFormatRGBA16Float) &&
        scratch_image(&g_provisional,n,MTLPixelFormatRGBA16Float) &&
        scratch_image(&g_rhs,n,MTLPixelFormatR16Float) &&
        scratch_image(&g_pressure[0],n,MTLPixelFormatR16Float) &&
        scratch_image(&g_pressure[1],n,MTLPixelFormatR16Float))
        return true;
    bs_err_set(err,cap,"Scene3D fluid scratch allocation failed");
    return false;
}

bool bs_plume_storage(BsPlumeSlot *sl,const BsFireBox *s,char *err,size_t cap) {
    MTLSize n=bs_plume_cell_count(s);
    MTLSize both=MTLSizeMake(2*n.width,2*n.height,4*n.depth);
    // Surface shadows sample the fine table. The second table holds
    // spatial moments over 6³ clusters for the softer light in the soot.
    NSUInteger fine=(n.width/4)*(n.height/4)*(n.depth/4);
    NSUInteger coarse=((n.width+23)/24)*((n.height+23)/24)*((n.depth+23)/24);
    NSUInteger bytes=2*sizeof(simd_float4)*(fine+coarse);
    if (!sl->lights || sl->lights.length<bytes)
        sl->lights=[bs_metal_device() newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    // A D3 replay already contains both optical endpoints. The combustion
    // step, velocity buffers, pressure sweeps and rest maps never run.
    // Keep one cleared, inert fuel/ash field for the shared receiver pass.
    if ((sl->solverFlags & BsPlumeImpact) && sl->lights) {
        if (image(&sl->shape,n,MTLPixelFormatRGBA32Float) && image(&sl->scatter,n,MTLPixelFormatRGBA16Float) &&
            image(&sl->volume,both,MTLPixelFormatRGBA16Float) && image(&sl->state[0].skin,n,MTLPixelFormatRGBA16Float))
            return true;
        bs_err_set(err,cap,"Scene3D D3 optical allocation failed");
        return false;
    }
    if (sl->lights && allocate_state(&sl->state[0],n) && allocate_state(&sl->state[1],n) &&
        image(&sl->shape,n,MTLPixelFormatRGBA32Float) && image(&sl->scatter,n,MTLPixelFormatRGBA16Float) &&
        image(&sl->volume,both,MTLPixelFormatRGBA16Float) && bs_plume_ensure_scratch(n,err,cap))
        return true;
    bs_err_set(err,cap,"Scene3D fluid field allocation failed");
    return false;
}

static void run_enc(id<MTLComputeCommandEncoder> ce,BsPlumeSlot *sl,int pass,const BsFireBox *s,
                    id<MTLTexture> __unsafe_unretained const *args,NSUInteger nargs) {
    [ce setComputePipelineState:kernel[pass]];
    if (pass!=Clear) [ce setBytes:s length:sizeof(*s) atIndex:0];
    if (pass>=Cluster) [ce setBuffer:sl->lights offset:0 atIndex:1];
    for (NSUInteger j=0;j<nargs;++j)
        [ce setTexture:args[j] atIndex:j];
    MTLSize n=bs_plume_cell_count(s), group=MTLSizeMake(4,4,4);
    if (pass==Refine) n=MTLSizeMake(n.width*2,n.height*2,n.depth*2);
    if (pass==Prefix) n=group=MTLSizeMake(MIN((NSUInteger)256,kernel[Prefix].maxTotalThreadsPerThreadgroup),1,1);
    if (pass==Gather) n=MTLSizeMake((n.width+23)/24,(n.height+23)/24,(n.depth+23)/24);
    [ce dispatchThreads:n threadsPerThreadgroup:group];
}

static bool run(id<MTLCommandBuffer> cb,BsPlumeSlot *sl,int pass,const BsFireBox *s,
                NSArray<id<MTLTexture>> *args,char *err,size_t cap) {
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D fluid step",err,cap);
    if (!ce) return false;
    id<MTLTexture> __unsafe_unretained buf[16];
    NSUInteger nargs=MIN(args.count,(NSUInteger)16);
    for (NSUInteger j=0;j<nargs;++j) buf[j]=args[j];
    run_enc(ce,sl,pass,s,buf,nargs);
    [ce endEncoding];
    return true;
}

static bool snapshot(id<MTLCommandBuffer> cb,const BsFireBox *s,State *a,State *b,char *err,size_t cap) {
    MTLSize n=bs_plume_cell_count(s);
    if (!allocate_state(b,n)) { bs_err_set(err,cap,"Scene3D fluid checkpoint allocation failed"); return false; }
    id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D fluid checkpoint",err,cap);
    if (!blit) return false;
    id<MTLTexture> from[]={a->flow,a->gas,a->skin,a->restA,a->restB,a->ash};
    id<MTLTexture> to[]={b->flow,b->gas,b->skin,b->restA,b->restB,b->ash};
    for (unsigned j=0;j<sizeof(from)/sizeof(from[0]);++j)
        [blit copyFromTexture:from[j] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:n toTexture:to[j] destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0,0,0)];
    [blit endEncoding];
    return true;
}

enum { PlumeMaxInflight = 4 };
typedef struct {
    id<MTLCommandBuffer> cb[PlumeMaxInflight];
    const char *label[PlumeMaxInflight];
    unsigned count;
    int curSolved, pendingHold, pendingAnchor[Anchors];
    bool dirtySolved;
} BsPlumePipe;

static bool pipe_pop(BsPlumePipe *p,char *err,size_t cap) {
    id<MTLCommandBuffer> first=p->cb[0];
    const char *lbl=p->label[0];
    for (unsigned i=1;i<p->count;++i) { p->cb[i-1]=p->cb[i]; p->label[i-1]=p->label[i]; }
    --p->count;
    p->cb[p->count]=nil; p->label[p->count]=NULL;
    return bs_metal_wait(first,lbl,err,cap);
}

static bool pipe_submit(BsPlumePipe *p,id<MTLCommandBuffer> cb,const char *label,char *err,size_t cap) {
    if (!cb) { bs_err_set(err,cap,"Scene3D fluid command buffer allocation failed"); return false; }
    if (p->count>=PlumeMaxInflight && !pipe_pop(p,err,cap)) return false;
    [cb commit];
    p->cb[p->count]=cb;
    p->label[p->count]=label;
    ++p->count;
    return true;
}

static bool pipe_drain(BsPlumePipe *p,char *err,size_t cap) {
    bool ok=true;
    while (p->count>0) {
        if (!pipe_pop(p,ok ? err : NULL,ok ? cap : 0u)) ok=false;
    }
    return ok;
}

static bool copy_volume_half(id<MTLCommandBuffer> cb,id<MTLTexture> vol,char *err,size_t cap) {
    NSUInteger halfD=vol.depth/2;
    id<MTLBlitCommandEncoder> bl=bs_metal_blit(cb,"Scene3D static shutter copy",err,cap);
    if (!bl) return false;
    [bl copyFromTexture:vol sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
             sourceSize:MTLSizeMake(vol.width,vol.height,halfD)
              toTexture:vol destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,halfD)];
    [bl endEncoding];
    return true;
}

#include "pathtrace_plume_loop.h"

static bool advance(BsPlumeSlot *sl,BsFireBox box,int target,BsPlumePipe *pipe,char *err,size_t cap) {
    if (pipe->curSolved==target) return true;
    // Reconstruct both endpoints of the containing interval. A periodic snapshot
    // of the upper endpoint alone is insufficient for fractional times; the
    // 1-slot FlowMap pre-shutter-close hold stores both [k-1, k] endpoints.
    bool isFm=(sl->solverFlags & BsPlumeFlowMap)!=0;
    int nAnchors=isFm ? BsPlumeFmAnchors : Anchors;
    int from=pipe->curSolved<target ? pipe->curSolved : -1;
    int best=-1;
    bool useHold=false;
    if (isFm && sl->holdTick>=1 && sl->holdTick<=target && sl->holdTick>from) {
        from=sl->holdTick;
        useHold=true;
    }
    for (int j=0;j<nAnchors;++j) {
        if (sl->keyTick[j]>from && sl->keyTick[j]<target) { from=sl->keyTick[j]; best=j; useHold=false; }
    }
    id<MTLCommandBuffer> restoreCb=nil;
    if (useHold || best>=0 || from<0) {
        restoreCb=[bs_metal_queue() commandBuffer];
        if (useHold) {
            bool needBoth=(from==target);
            if (!snapshot(restoreCb,&box,&sl->hold[from&1],&sl->state[from&1],err,cap)) return false;
            if (needBoth && !snapshot(restoreCb,&box,&sl->hold[1-(from&1)],&sl->state[1-(from&1)],err,cap)) return false;
            if (!bs_aether_fm_restore(restoreCb,BsAetherFmHoldIdx,from,needBoth,err,cap)) return false;
        } else if (best>=0) {
            if (!snapshot(restoreCb,&box,&sl->anchor[best],&sl->state[from&1],err,cap)) return false;
            if (isFm && !bs_aether_fm_restore(restoreCb,(unsigned)best,from,false,err,cap)) return false;
        } else {
            from=0;
            for (int j=0;j<2;++j) {
                State *a=sl->state+j;
                if (!run(restoreCb,sl,Clear,&box,@[a->flow,a->gas,a->skin,a->restA,a->restB,a->ash],err,cap)) return false;
            }
            if (isFm) bs_aether_reset_flowmap(restoreCb,&box);
        }
        sl->solved=-1;
        pipe->dirtySolved=true;
        if (from==target) {
            if (!pipe_submit(pipe,restoreCb,"Scene3D fluid restore",err,cap)) return false;
            pipe->curSolved=target;
            return true;
        }
    }
    // Bound each command buffer to 8 steps on a long cold seek to stay clear of
    // GPU watchdogs, while pipelining up to PlumeMaxInflight buffers. History is
    // published only after all committed buffers complete in bs_plume_expose.
    float maxDim=simd_reduce_max(box.grid.xyz);
    bool allowCkpt=isFm ? (maxDim<=176.f) : (!(sl->solverFlags & BsPlumeCoupled) || maxDim<=176.f);
    BsFireBox recipe=box;
    while (from<target) @autoreleasepool {
        int stop=MIN(from+8,target);
        id<MTLCommandBuffer> cb=restoreCb ? restoreCb : [bs_metal_queue() commandBuffer];
        restoreCb=nil;
        // Reuse one serial compute encoder across consecutive fluid steps and
        // all Poisson sweeps (all 3D textures are MTLHazardTrackingModeTracked);
        // close before Aether passes or checkpoint blits.
        id<MTLComputeCommandEncoder> stepCe=nil;
        const MTLSize cells=bs_plume_cell_count(&box), cellGroup=MTLSizeMake(4,4,4);
        for (int step=from+1;step<=stop;++step) {
            State *a=sl->state+((step-1)&1), *b=sl->state+(step&1);
            box.clock.x=step*box.grid.w;
            if (box.streams.x>0) sweep_streams(&box,recipe.jets);
            bool hasMov=(sl->meshVel!=nil || sl->moving.meta.x>0u);
            bool hasSettle=!(sl->solverFlags & BsPlumeCoupled) && box.solver.z>0.f;
            bool hasVisc=!(sl->solverFlags & BsPlumeCoupled) && sl->viscosity>0.f;
            if ((sl->solverFlags & BsPlumeAetherSimMask) || hasMov || hasSettle || hasVisc) {
                if (stepCe) { [stepCe endEncoding]; stepCe=nil; }
                BsFireBox simBox = box;
                if ((sl->solverFlags & BsPlumeSteamOnly) && simd_reduce_max(simBox.power.xyz) <= 0.f) {
                    simBox.power.xyz = simd_make_float3(1.f, 1.f, 1.f);
                }
                if (!isFm) {
                    if (!run(cb,sl,Predict,&simBox,@[a->flow,a->gas,g_advection,g_movingGas,g_spin,
                                                     a->restA,a->restB,b->restA,b->restB],err,cap)) return false;
                }
                if (!bs_aether_step(cb, &(BsAetherStepSpec){
                        .box = &simBox, .step = step, .flags = sl->solverFlags,
                        .flowA = a->flow, .gasA = a->gas, .restA0 = a->restA, .restB0 = a->restB,
                        .flowB = b->flow, .gasB = b->gas, .restA1 = b->restA, .restB1 = b->restB,
                        .shape = sl->shape, .adv = g_advection, .movGas = g_movingGas, .spin = g_spin,
                        .prov = g_provisional, .p1 = g_pressure[1], .reactPipe = kernel[React],
                        .skinA = a->skin, .skinB = b->skin, .ashA = a->ash, .ashB = b->ash,
                        .moving = hasMov ? &sl->moving : NULL, .meshVel = sl->meshVel,
                        .viscosity = hasVisc ? sl->viscosity : 0.f,
                    }, err, cap)) return false;
            } else {
                if (!stepCe) {
                    stepCe=bs_metal_compute(cb,"Scene3D fluid step",err,cap);
                    if (!stepCe) return false;
                }
                id<MTLTexture> __unsafe_unretained pred[]={a->flow,a->gas,g_advection,g_movingGas,g_spin,
                                                           a->restA,a->restB,b->restA,b->restB};
                id<MTLTexture> __unsafe_unretained react[]={a->flow,a->gas,a->skin,g_advection,g_movingGas,g_spin,sl->shape,
                                                            g_provisional,b->gas,b->skin,a->ash,b->ash,g_pressure[1]};
                id<MTLTexture> __unsafe_unretained div[]={g_provisional,b->gas,sl->shape,g_rhs,g_pressure[0],g_pressure[1]};
                run_enc(stepCe,sl,Predict,&box,pred,9);
                run_enc(stepCe,sl,React,&box,react,13);
                run_enc(stepCe,sl,Diverge,&box,div,6);
                [stepCe setComputePipelineState:kernel[Poisson]];
                [stepCe setTexture:g_rhs atIndex:1];
                [stepCe setTexture:sl->shape atIndex:2];
                for (int p=0;p<Sweeps;++p) {
                    [stepCe setTexture:g_pressure[p&1] atIndex:0];
                    [stepCe setTexture:g_pressure[1-(p&1)] atIndex:3];
                    [stepCe dispatchThreads:cells threadsPerThreadgroup:cellGroup];
                }
                id<MTLTexture> __unsafe_unretained proj[]={g_provisional,g_pressure[Sweeps&1],sl->shape,b->flow};
                run_enc(stepCe,sl,Project,&box,proj,4);
            }
            if (!(step%Period) && allowCkpt) {
                if (stepCe) { [stepCe endEncoding]; stepCe=nil; }
                int j=(step/Period)%nAnchors;
                if (!snapshot(cb,&box,b,sl->anchor+j,err,cap)) return false;
                if (isFm && !bs_aether_fm_save(cb,(unsigned)j,step,false,err,cap)) return false;
                sl->keyTick[j]=-1;
                pipe->pendingAnchor[j]=step;
            }
        }
        if (stepCe) [stepCe endEncoding];
        // Invalidate destinations before committing so a mid-buffer GPU error
        // cannot leave stale state or anchor ticks pointing at partial writes.
        sl->solved=-1;
        pipe->dirtySolved=true;
        if (!pipe_submit(pipe,cb,"Scene3D fluid integration",err,cap)) return false;
        from=stop;
    }
    pipe->curSolved=target;
    return true;
}

bool bs_plume_expose(BsTrace *frame,BsPlumeSlot *sl,bool updateLeaves,id<MTLBuffer> vertices,id<MTLBuffer> indices,
                   BsFireBox box,float age,float shutter,float loopPeriod,float loopBlend,char *err,size_t cap) {
    bool impact=(sl->solverFlags & BsPlumeImpact)!=0;
    bool coupled=(sl->solverFlags & BsPlumeCoupled)!=0;
    bool isFm=(sl->solverFlags & BsPlumeFlowMap)!=0;
    bool logGpu=getenv("BLOODSHOT_GPU_INFO") && (impact || sl->renderMode==BS_PLUME_RENDER_NEUMANN_P1);
    // A cold optical-only vent samples an analytic field. Keep a
    // clear state for refinement without advancing a dummy fire.
    bool ventOnly=box.streams.w>0 && !box.chemistry.y && !simd_reduce_max(box.power) && !(sl->solverFlags & BsPlumeSteamOnly);
    bool freezeTick=impact || ventOnly || (sl->aetherUni.micro.y>0 && coupled);
    float hz=box.streams.x>0 ? (float)(2*TickHz) : (float)TickHz;
    BsPlumeLoopSample ls[2]={
        bs_plume_loop_sample(age,loopPeriod,loopBlend),
        bs_plume_loop_sample(age+shutter,loopPeriod,loopBlend),
    };
    float whens[2]={ ls[0].age_a, ls[1].age_a };
    float ticks[2]={ freezeTick ? 0.f : whens[0]*hz, freezeTick ? 0.f : whens[1]*hz };
    int ends[2]={ (int)ceilf(ticks[0]), (int)ceilf(ticks[1]) };
    bool sameEndpoint=!impact && whens[0]==whens[1] && ls[0].age_b==ls[1].age_b && ls[0].weight_b==ls[1].weight_b;
    float maxDim=simd_reduce_max(box.grid.xyz);
    bool saveHold=!impact && !(loopPeriod>0.f) && isFm && ends[1]>ends[0] && ends[0]>=1 &&
                  maxDim<=256.f && (!coupled || maxDim<=176.f);

    BsPlumePipe pipe={ .curSolved=sl->solved, .pendingHold=-1 };
    for (int j=0;j<Anchors;++j) pipe.pendingAnchor[j]=-1;
    id<MTLCommandBuffer> sharedCb=nil;

    for (int t=impact ? 1 : 0;t<2;++t) {
        bool needLoop=!impact && ls[t].weight_b>0.f && !(t==1 && sameEndpoint);
        if (needLoop) {
            float whenB=ls[t].age_b, tickB=freezeTick ? 0.f : whenB*hz;
            int endB=(int)ceilf(tickB);
            if (!advance(sl,box,endB,&pipe,err,cap)) goto fail;
            box.clock=simd_make_float4(whenB,1.f+tickB-endB,t,box.streams.w>0 ? bs_plume_vent_drag : 0);
            State *bb=sl->state+(endB&1), *ab=sl->state+(1-(endB&1));
            id<MTLCommandBuffer> cbB=sharedCb ? sharedCb : [bs_metal_queue() commandBuffer];
            sharedCb=nil;
            if (!capture_loop_branch(cbB,frame,sl,&box,ab,bb,t,1.f+tickB-endB,t==1 || sameEndpoint,err,cap))
                goto fail;
            if (!pipe_submit(&pipe,cbB,"Scene3D fire loop branch",err,cap)) goto fail;
        }
        float when=whens[t], tick=ticks[t];
        int end=ends[t];
        if (!impact && !advance(sl,box,end,&pipe,err,cap)) goto fail;
        box.clock=simd_make_float4(when,1.f+tick-end,t,box.streams.w>0 ? bs_plume_vent_drag : 0);
        State *b=sl->state+(end&1), *a=sl->state+(1-(end&1));
        id<MTLCommandBuffer> cb=sharedCb ? sharedCb : [bs_metal_queue() commandBuffer];
        sharedCb=nil;
        if (t==0 && saveHold && sl->holdTick!=end) {
            if (!snapshot(cb,&box,&sl->state[0],&sl->hold[0],err,cap) ||
                !snapshot(cb,&box,&sl->state[1],&sl->hold[1],err,cap) ||
                !bs_aether_fm_save(cb,BsAetherFmHoldIdx,end,true,err,cap)) goto fail;
            sl->holdTick=-1;
            pipe.pendingHold=end;
        }
        bool needAe36=(sl->renderMode>0 && !coupled && sl->aetherUni.micro.z>0.f);
        if (impact) {
            a=b;
            if (!bs_aether_clear_fuel(cb,b->skin,err,cap)) goto fail;
            if (sl->aetherUni.micro.x>0 && sl->renderMode!=2) {
                if (err && cap) err[0]='\0';
                frame->plumeWalls=bs_plume_walls(cb,frame,&box,vertices.contents,indices.contents,err,cap);
                if (!frame->plumeWalls) { if (err && cap && !err[0]) bs_err_set(err,cap,"D3 optical geometry allocation failed"); goto fail; }
            }
            if (!bs_impact_light_field(cb,&box,age,sl->aetherUni.optics.x,sl->volume,err,cap)) goto fail;
        } else if (t==1 && sameEndpoint && !needAe36) {
            // Downstream mip, cluster, and thermal_at readers still sample both z-halves;
            // blit the identical t=0 half instead of rerunning 2x refinement.
            if (!copy_volume_half(cb,sl->volume,err,cap)) goto fail;
        } else {
            if (!refine_plume_half(cb,frame,sl,&box,a,b,t,err,cap)) goto fail;
            if (needLoop) {
                NSUInteger zOff=(NSUInteger)t*(sl->volume.depth/2);
                if (!blit_volume_slice(cb,sl->volume,zOff,g_loopA,err,cap) ||
                    !dispatch_blend_fire(cb,g_loopA,g_loopB,sl->volume,ls[t].weight_b,(uint32_t)zOff,err,cap)) goto fail;
            }
        }
        if (updateLeaves && !bs_fire_leaves(cb,frame,vertices,&box,a->skin,b->skin,
                                            impact?a->skin:a->ash,impact?b->skin:b->ash,err,cap)) goto fail;
        if (t) {
            bool steamOnly = (sl->renderMode > 0) && ((sl->solverFlags & BsPlumeSteamOnly) != 0);
            if (!steamOnly) {
                if (!run(cb,sl,Cluster,&box,@[sl->volume],err,cap) ||
                    !run(cb,sl,Prefix,&box,@[],err,cap) ||
                    !run(cb,sl,Gather,&box,@[],err,cap)) goto fail;
            }
            id<MTLTexture> skin0=a->skin, skin1=b->skin;
            if (!impact && ls[1].weight_b>0.f && g_loopSkinB) {
                if (!blend_loop_coarse(cb,a->skin,b->skin,1.f+tick-end,g_loopSkinB,ls[1].weight_b,g_loopSkin,err,cap))
                    goto fail;
                skin0=g_loopSkin; skin1=g_loopSkin;
            }
            if (sl->renderMode > 0) {
                BsPlumeShadow shadow = {0};
                bool needShadow = !coupled && (sl->renderMode == 1 || sl->renderMode == 2 ||
                                               sl->renderMode == 4 || sl->renderMode == BS_PLUME_RENDER_NEUMANN_P1);
                if (needShadow) {
                    if (!bs_plume_shadow_tree(cb, frame, sl->lightIgnore, &shadow, err, cap)) goto fail;
                    memcpy(shadow.lightObj, sl->lightObj, sizeof(shadow.lightObj));
                }
                if (!bs_aether_shade(cb, &(BsAetherShadeSpec){
                        .frame = frame, .box = &box, .au = &sl->aetherUni, .shape = sl->shape,
                        .bodyA = skin0, .bodyB = skin1, .volume = sl->volume, .scatter = sl->scatter,
                        .lights = sl->lights, .shadow = needShadow ? &shadow : NULL, .halfIdx = t, .doLight = true,
                        .copyPrefilter = (sl->rest36[0] != nil),
                    }, err, cap)) goto fail;
                if (steamOnly && (sl->renderMode == 2 || sl->renderMode == BS_PLUME_RENDER_NEUMANN_P1 || coupled)) {
                    if (!run(cb,sl,Prefix,&box,@[],err,cap) || !run(cb,sl,Gather,&box,@[],err,cap)) goto fail;
                }
            } else {
                id<MTLTexture> gas0=a->gas, gas1=b->gas;
                if (!impact && ls[1].weight_b>0.f && g_loopGasB) {
                    if (!blend_loop_coarse(cb,a->gas,b->gas,1.f+tick-end,g_loopGasB,ls[1].weight_b,g_loopGas,err,cap))
                        goto fail;
                    gas0=g_loopGas; gas1=g_loopGas;
                } else if (!impact && loopPeriod>0.f) {
                    // Keep smoke_t(gas1, ...) interpolated outside the overlap too so
                    // fractional-tick (period + blend) * Hz boundaries never jump.
                    MTLSize csz=bs_plume_cell_count(&box);
                    if (!image(&g_loopGas,csz,MTLPixelFormatRGBA16Float)) {
                        bs_err_set(err,cap,"Scene3D plume loop scratch allocation failed");
                        goto fail;
                    }
                    if (!dispatch_blend_fire(cb,a->gas,b->gas,g_loopGas,1.f+tick-end,0u,err,cap))
                        goto fail;
                    gas0=g_loopGas; gas1=g_loopGas;
                }
                id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D fire illuminate",err,cap);
                if (!ce) goto fail;
                [ce setComputePipelineState:kernel[Illuminate]];
                [ce setBytes:&box length:sizeof(box) atIndex:0];
                [ce setBuffer:sl->lights offset:0 atIndex:1];
                if (frame->objects) [ce setBuffer:frame->objects offset:0 atIndex:3];
                bs_maps_bind(ce);
                [ce setBytes:sl->lightObj length:sizeof(sl->lightObj) atIndex:7];
                id<MTLTexture> __unsafe_unretained texs[6]={gas0,gas1,skin0,skin1,sl->scatter,sl->volume};
                for (NSUInteger j=0;j<6;++j) [ce setTexture:texs[j] atIndex:j];
                [ce dispatchThreads:bs_plume_cell_count(&box) threadsPerThreadgroup:MTLSizeMake(4,4,4)];
                [ce endEncoding];
            }
        }
        if (t==0 && !impact && ends[0]==ends[1] && !logGpu && !(ls[1].weight_b>0.f && !sameEndpoint)) {
            sharedCb=cb;
        } else {
            if (!pipe_submit(&pipe,cb,"Scene3D fire radiance",err,cap)) goto fail;
            if (logGpu) {
                if (!pipe_drain(&pipe,err,cap)) goto fail;
                fprintf(stderr,"Aether endpoint %d GPU %.3f ms, Metal %llu bytes\n",t,
                        1000.*(cb.GPUEndTime-cb.GPUStartTime),(unsigned long long)bs_metal_device().currentAllocatedSize);
            }
        }
    }
    // Drain every committed buffer before returning so majBounds CPU readback
    // and published checkpoint ticks only observe completed GPU work.
    if (!pipe_drain(&pipe,err,cap)) goto fail;
    bs_plume_shadow_commit();
    if (pipe.dirtySolved) sl->solved=pipe.curSolved;
    for (int j=0;j<Anchors;++j)
        if (pipe.pendingAnchor[j]>=0) sl->keyTick[j]=pipe.pendingAnchor[j];
    if (pipe.pendingHold>=0) sl->holdTick=pipe.pendingHold;
    return true;
fail:
    bs_plume_shadow_discard();
    (void)pipe_drain(&pipe,NULL,0u);
    sl->solved=-1;
    return false;
}

BsPlumeSlot *bs_plume_acquire_slot(NSData *key,unsigned sflags,unsigned *outIdx,bool *hit) {
    for (unsigned s=0;s<BS_PLUME_MAX;++s) {
        if (!g_slots[s].usedThisFrame && g_slots[s].identity &&
            g_slots[s].solverFlags==sflags && [g_slots[s].identity isEqualToData:key]) {
            g_slots[s].usedThisFrame=true;
            g_slots[s].lastUsed=++g_slotClock;
            *hit=true;
            *outIdx=s;
            return &g_slots[s];
        }
    }
    unsigned pick=0;
    uint64_t oldest=UINT64_MAX;
    for (unsigned s=0;s<BS_PLUME_MAX;++s) {
        if (g_slots[s].usedThisFrame) continue;
        if (!g_slots[s].identity) { pick=s; break; }
        if (g_slots[s].lastUsed<oldest) { oldest=g_slots[s].lastUsed; pick=s; }
    }
    bs_plume_slot_forget(pick);
    g_slots[pick].usedThisFrame=true;
    g_slots[pick].lastUsed=++g_slotClock;
    *hit=false;
    *outIdx=pick;
    return &g_slots[pick];
}

#pragma GCC visibility pop
