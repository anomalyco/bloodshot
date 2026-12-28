// Closed fluid boxes, clocked by each authored event rather than the
// playback rate. All state is under the canvas lock. Checkpoints accelerate
// random access; the canonical input is still geometry + recipe + time.
#import "pathtrace_plume_slots.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#pragma GCC visibility push(hidden)

enum { Clear, Predict, React, Diverge, Poisson, Project, Refine, Cluster, Prefix, Gather, Illuminate, Pipelines };
enum { TickHz=BsPlumeTickHz, Sweeps=12, Anchors=BsPlumeAnchors, Period=48 };
static id<MTLComputePipelineState> kernel[Pipelines];
static id<MTLLibrary> g_fireLib;
static BsMetalDigest g_fireDigest;
// Shared single-solve scratch textures (plumes integrate sequentially and finish
// before the next slot begins; only single-plume ae36 retains spin..movingGas).
static id<MTLTexture> g_advection, g_movingGas, g_spin, g_provisional, g_pressure[2], g_rhs;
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
        g_slots[s].usedThisFrame=false;
        for (int i=0;i<Anchors;++i) g_slots[s].keyTick[i]=-1;
    }
    g_slotsInit=true;
    bs_aether_forget();
}

id<MTLLibrary> bs_plume_library(void) { return g_fireLib; }
BsMetalDigest bs_plume_library_digest(void) { return g_fireDigest; }

void bs_plume_capture_steam_scratch(id<MTLTexture> __strong out[6]) {
    out[0]=g_spin; out[1]=g_provisional;
    out[2]=g_advection; out[3]=g_movingGas;
}

bool bs_plume_ready(char *err,size_t cap) {
    static NSString *const names[Pipelines]={
        @"empty_fire",@"predict_fire",@"react_fire",@"diverge_fire",@"poisson_fire",
        @"project_fire",@"refine_fire",@"cluster_fire",@"prefix_fire",@"gather_fire",@"illuminate_fire"
    };
    if (kernel[Illuminate] && g_fireLib) return true;
    id<MTLDevice> dev=bs_metal_device();
    if (!dev) { bs_err_set(err,cap,"MTLCreateSystemDefaultDevice returned nil"); return false; }
    double libMs=0.0;
    if (!g_fireLib) {
        NSString *text=[[bs_fire_fluid() stringByAppendingString:bs_fire_shading()] stringByAppendingString:bs_aether_vol_msl()];
        const bool measure=getenv("BLOODSHOT_GPU_INFO")!=NULL;
        const uint64_t t0=measure ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0u;
        NSError *ne=nil;
        g_fireLib=[dev newLibraryWithSource:text options:nil error:&ne];
        if (!g_fireLib) { bs_err_set_ns(err,cap,"Scene3D fluid shader compile failed",ne); return false; }
        if (measure) libMs=(double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)-t0)*1.0e-6;
        g_fireDigest=bs_metal_library_digest(dev,nil,text);
    }
    return bs_metal_archive_library_pipelines(g_fireLib,g_fireDigest,"plume",names,Pipelines,libMs,kernel,err,cap);
}

static bool image(id<MTLTexture> __strong *out,MTLSize n,MTLPixelFormat format) {
    id<MTLTexture> t=*out;
    if (t && t.width==n.width && t.height==n.height && t.depth==n.depth) return true;
    bool upload=format==MTLPixelFormatRGBA32Float;
    MTLTextureDescriptor *d=[MTLTextureDescriptor new];
    d.textureType=MTLTextureType3D;
    d.pixelFormat=format;
    d.usage=upload ? MTLTextureUsageShaderRead : MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    d.storageMode=upload ? MTLStorageModeShared : MTLStorageModePrivate;
    d.width=n.width;
    d.height=n.height;
    d.depth=n.depth;
    *out=[bs_metal_device() newTextureWithDescriptor:d];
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

bool bs_plume_ensure_scratch(MTLSize n,char *err,size_t cap) {
    if (image(&g_advection,n,MTLPixelFormatRGBA16Float) &&
        image(&g_movingGas,n,MTLPixelFormatRGBA16Float) &&
        image(&g_spin,n,MTLPixelFormatRGBA16Float) &&
        image(&g_provisional,n,MTLPixelFormatRGBA16Float) &&
        image(&g_rhs,n,MTLPixelFormatR16Float) &&
        image(&g_pressure[0],n,MTLPixelFormatR16Float) &&
        image(&g_pressure[1],n,MTLPixelFormatR16Float))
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

static bool run(id<MTLCommandBuffer> cb,BsPlumeSlot *sl,int pass,const BsFireBox *s,
                NSArray<id<MTLTexture>> *args,char *err,size_t cap) {
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D fluid step",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:kernel[pass]];
    if (pass!=Clear) [ce setBytes:s length:sizeof(*s) atIndex:0];
    if (pass>=Cluster) [ce setBuffer:sl->lights offset:0 atIndex:1];
    for (NSUInteger j=0;j<args.count;++j)
        [ce setTexture:args[j] atIndex:j];
    MTLSize n=bs_plume_cell_count(s), group=MTLSizeMake(4,4,4);
    if (pass==Refine) n=MTLSizeMake(n.width*2,n.height*2,n.depth*2);
    if (pass==Prefix) n=group=MTLSizeMake(1,1,1);
    if (pass==Gather) n=MTLSizeMake((n.width+23)/24,(n.height+23)/24,(n.depth+23)/24);
    [ce dispatchThreads:n threadsPerThreadgroup:group];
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

static bool advance(BsPlumeSlot *sl,BsFireBox box,int target,char *err,size_t cap) {
    if (sl->solved==target) return true;
    // Reconstruct both endpoints of the containing interval. A snapshot
    // of the upper endpoint alone is insufficient for fractional times.
    int from=sl->solved<target ? sl->solved : -1;
    int best=-1;
    if (!(sl->solverFlags & BsPlumeFlowMap)) {
        for (int j=0;j<Anchors;++j) {
            if (sl->keyTick[j]>from && sl->keyTick[j]<target) { from=sl->keyTick[j]; best=j; }
        }
    }
    if (best>=0 || from<0) {
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        if (best>=0) {
            if (!snapshot(cb,&box,&sl->anchor[best],&sl->state[from&1],err,cap)) return false;
        } else {
            from=0;
            for (int j=0;j<2;++j) {
                State *a=sl->state+j;
                if (!run(cb,sl,Clear,&box,@[a->flow,a->gas,a->skin,a->restA,a->restB,a->ash],err,cap)) return false;
            }
        }
        sl->solved=-1;
        if (!bs_metal_finish(cb,"Scene3D fluid restore",err,cap)) return false;
    }
    // Bound submissions on a long cold seek. History is published only
    // after its GPU commands complete; any error invalidates the entire tape.
    BsFireBox recipe=box;
    while (from<target) @autoreleasepool {
        int stop=MIN(from+8,target);
        int pending[Anchors];
        for (int j=0;j<Anchors;++j) pending[j]=-1;
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        for (int step=from+1;step<=stop;++step) {
            State *a=sl->state+((step-1)&1), *b=sl->state+(step&1);
            box.clock.x=step*box.grid.w;
            if (box.streams.x>0) sweep_streams(&box,recipe.jets);
            bool hasMov=(sl->meshVel!=nil || sl->moving.meta.x>0u);
            bool hasSettle=!(sl->solverFlags & BsPlumeCoupled) && box.solver.z>0.f;
            if ((sl->solverFlags & BsPlumeAetherSimMask) || hasMov || hasSettle) {
                BsFireBox simBox = box;
                if ((sl->solverFlags & BsPlumeSteamOnly) && simd_reduce_max(simBox.power.xyz) <= 0.f) {
                    simBox.power.xyz = simd_make_float3(1.f, 1.f, 1.f);
                }
                if (!(sl->solverFlags & BsPlumeFlowMap)) {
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
                    }, err, cap)) return false;
            } else {
                if (!run(cb,sl,Predict,&box,@[a->flow,a->gas,g_advection,g_movingGas,g_spin,
                                              a->restA,a->restB,b->restA,b->restB],err,cap) ||
                    !run(cb,sl,React,&box,@[a->flow,a->gas,a->skin,g_advection,g_movingGas,g_spin,sl->shape,
                                            g_provisional,b->gas,b->skin,a->ash,b->ash,g_pressure[1]],err,cap) ||
                    !run(cb,sl,Diverge,&box,@[g_provisional,b->gas,sl->shape,g_rhs,g_pressure[0],g_pressure[1]],err,cap)) return false;
                for (int p=0;p<Sweeps;++p)
                    if (!run(cb,sl,Poisson,&box,@[g_pressure[p&1],g_rhs,sl->shape,g_pressure[1-(p&1)]],err,cap)) return false;
                if (!run(cb,sl,Project,&box,@[g_provisional,g_pressure[Sweeps&1],sl->shape,b->flow],err,cap)) return false;
            }
            if (!(step%Period) && !(sl->solverFlags & BsPlumeFlowMap) &&
                (!(sl->solverFlags & BsPlumeCoupled) || simd_reduce_max(box.grid.xyz)<=176.f)) {
                int j=(step/Period)%Anchors;
                if (!snapshot(cb,&box,b,sl->anchor+j,err,cap)) return false;
                pending[j]=step;
            }
        }
        // Invalidate destinations before committing so a mid-buffer GPU error
        // cannot leave stale state or anchor ticks pointing at partial writes.
        sl->solved=-1;
        for (int j=0;j<Anchors;++j)
            if (pending[j]>=0) sl->keyTick[j]=-1;
        if (!bs_metal_finish(cb,"Scene3D fluid integration",err,cap)) return false;
        for (int j=0;j<Anchors;++j)
            if (pending[j]>=0) sl->keyTick[j]=pending[j];
        from=stop;
        sl->solved=stop;
    }
    sl->solved=target;
    return true;
}

bool bs_plume_expose(BsTrace *frame,BsPlumeSlot *sl,bool updateLeaves,id<MTLBuffer> vertices,id<MTLBuffer> indices,
                   BsFireBox box,float age,float shutter,char *err,size_t cap) {
    bool impact=(sl->solverFlags & BsPlumeImpact)!=0;
    for (int t=impact ? 1 : 0;t<2;++t) {
        float when=fmaxf(0.f,age+t*shutter);
        // A cold optical-only vent samples an analytic field. Keep a
        // clear state for refinement without advancing a dummy fire.
        bool ventOnly=box.streams.w>0 && !box.chemistry.y && !simd_reduce_max(box.power) && !(sl->solverFlags & BsPlumeSteamOnly);
        float tick=(impact || ventOnly || (sl->aetherUni.micro.y>0 && (sl->solverFlags & BsPlumeCoupled))) ? 0.f
            : when*(box.streams.x>0 ? 2*TickHz : TickHz);
        int end=(int)ceilf(tick);
        if (!impact && !advance(sl,box,end,err,cap)) return false;
        box.clock=simd_make_float4(when,1.f+tick-end,t,box.streams.w>0 ? bs_plume_vent_drag : 0);
        State *b=sl->state+(end&1), *a=sl->state+(1-(end&1));
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        if (impact) {
            a=b;
            if (!bs_aether_clear_fuel(cb,b->skin,err,cap)) return false;
            if (sl->aetherUni.micro.x>0 && sl->renderMode!=2) {
                if (err && cap) err[0]='\0';
                frame->plumeWalls=bs_plume_walls(cb,frame,&box,vertices.contents,indices.contents,err,cap);
                if (!frame->plumeWalls) { if (err && cap && !err[0]) bs_err_set(err,cap,"D3 optical geometry allocation failed"); return false; }
            }
            if (!bs_impact_light_field(cb,&box,age,sl->aetherUni.optics.x,sl->volume,err,cap)) return false;
        } else if (sl->renderMode > 0) {
            if (!bs_aether_shade(cb, &(BsAetherShadeSpec){
                    .frame = frame, .box = &box, .au = &sl->aetherUni, .shape = sl->shape,
                    .flowA = a->flow, .flowB = b->flow, .gasA = a->gas, .gasB = b->gas,
                    .restA0 = a->restA, .restB0 = a->restB, .restA1 = b->restA, .restB1 = b->restB,
                    .bodyA = a->skin, .bodyB = b->skin, .volume = sl->volume, .scatter = sl->scatter,
                    .lights = sl->lights, .halfIdx = t, .doLight = false,
                }, err, cap)) return false;
        } else {
            if (!run(cb,sl,Refine,&box,@[a->flow,b->flow,a->gas,b->gas,sl->volume,
                                         a->restA,a->restB,b->restA,b->restB],err,cap)) return false;
        }
        if (updateLeaves && !bs_fire_leaves(cb,frame,vertices,&box,a->skin,b->skin,
                                            impact?a->skin:a->ash,impact?b->skin:b->ash,err,cap)) return false;
        if (t) {
            bool steamOnly = (sl->renderMode > 0) && ((sl->solverFlags & BsPlumeSteamOnly) != 0);
            if (!steamOnly) {
                if (!run(cb,sl,Cluster,&box,@[sl->volume],err,cap) ||
                    !run(cb,sl,Prefix,&box,@[],err,cap) ||
                    !run(cb,sl,Gather,&box,@[],err,cap)) return false;
            }
            if (sl->renderMode > 0) {
                if (!bs_aether_shade(cb, &(BsAetherShadeSpec){
                        .frame = frame, .box = &box, .au = &sl->aetherUni, .shape = sl->shape,
                        .bodyA = a->skin, .bodyB = b->skin, .volume = sl->volume, .scatter = sl->scatter,
                        .lights = sl->lights, .halfIdx = t, .doLight = true,
                    }, err, cap)) return false;
                if (steamOnly && (sl->renderMode == 2 || sl->renderMode == BS_PLUME_RENDER_NEUMANN_P1 ||
                                  (sl->solverFlags & BsPlumeCoupled))) {
                    if (!run(cb,sl,Prefix,&box,@[],err,cap) || !run(cb,sl,Gather,&box,@[],err,cap)) return false;
                }
            } else {
                if (!run(cb,sl,Illuminate,&box,@[a->gas,b->gas,a->skin,b->skin,sl->scatter,sl->volume],err,cap)) return false;
            }
        }
        if (!bs_metal_finish(cb,"Scene3D fire radiance",err,cap)) return false;
        if (getenv("BLOODSHOT_GPU_INFO") && (impact || sl->renderMode==BS_PLUME_RENDER_NEUMANN_P1))
            fprintf(stderr,"Aether endpoint %d GPU %.3f ms, Metal %llu bytes\n",t,
                    1000.*(cb.GPUEndTime-cb.GPUStartTime),(unsigned long long)bs_metal_device().currentAllocatedSize);
    }
    return true;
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
