// Closed fluid boxes, clocked by each authored event rather than the
// playback rate. All state is under the canvas lock. Checkpoints accelerate
// random access; the canonical input is still geometry + recipe + time.
#import "plume_internal.h"
#include <math.h>
#include <string.h>
#include "pathtrace_plume_emit.h"
#pragma GCC visibility push(hidden)

enum { Clear, Predict, React, Diverge, Poisson, Project, Refine, Cluster, Prefix, Gather, Illuminate, Pipelines };
enum { TickHz=60, Sweeps=12, Anchors=8, Period=48 };
static id<MTLComputePipelineState> kernel[Pipelines];
static id<MTLLibrary> g_fireLib;
// Shared single-solve scratch textures (plumes integrate sequentially and finish
// before the next slot begins; only single-plume ae36 retains spin..movingGas).
static id<MTLTexture> g_advection, g_movingGas, g_spin, g_provisional, g_pressure[2], g_rhs;
static id<MTLBuffer> g_plumeTableBuf, g_plumeEmbersBuf;

typedef struct { id<MTLTexture> flow, gas, skin, restA, restB, ash; } State;
typedef struct {
    id<MTLTexture> shape, meshVel, volume, scatter;
    BsMovingObbSet moving;
    id<MTLBuffer> lights;
    NSData *identity;
    int solved;
    unsigned solverFlags, renderMode;
    BsAetherUni aetherUni;
    State state[2], anchor[Anchors];
    int keyTick[Anchors];
    uint64_t lastUsed;
    bool usedThisFrame;
} BsPlumeSlot;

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

static void slot_forget(unsigned idx) {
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

static bool ready(char *err,size_t cap) {
    static NSString *const names[Pipelines]={
        @"empty_fire",@"predict_fire",@"react_fire",@"diverge_fire",@"poisson_fire",
        @"project_fire",@"refine_fire",@"cluster_fire",@"prefix_fire",@"gather_fire",@"illuminate_fire"
    };
    if (kernel[Illuminate] && g_fireLib) return true;
    NSString *text=[[bs_fire_fluid() stringByAppendingString:bs_fire_shading()] stringByAppendingString:bs_aether_vol_msl()];
    NSError *ne=nil;
    g_fireLib=[bs_metal_device() newLibraryWithSource:text options:nil error:&ne];
    if (!g_fireLib) { bs_err_set_ns(err,cap,"Scene3D fluid shader compile failed",ne); return false; }
    for (int i=0;i<Pipelines;++i) {
        id<MTLFunction> fn=[g_fireLib newFunctionWithName:names[i]];
        if (!fn) { bs_err_set(err,cap,"Scene3D fluid kernel missing"); return false; }
        kernel[i]=[bs_metal_device() newComputePipelineStateWithFunction:fn error:&ne];
        if (!kernel[i]) { bs_err_set_ns(err,cap,"Scene3D fluid pipeline failed",ne); return false; }
    }
    return true;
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

static MTLSize cell_count(const BsFireBox *s) {
    return MTLSizeMake(s->grid.x,s->grid.y,s->grid.z);
}

static bool ensure_scratch(MTLSize n,char *err,size_t cap) {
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

static bool storage(BsPlumeSlot *sl,const BsFireBox *s,char *err,size_t cap) {
    MTLSize n=cell_count(s);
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
        image(&sl->volume,both,MTLPixelFormatRGBA16Float) && ensure_scratch(n,err,cap))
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
    MTLSize n=cell_count(s), group=MTLSizeMake(4,4,4);
    if (pass==Refine) n=MTLSizeMake(n.width*2,n.height*2,n.depth*2);
    if (pass==Prefix) n=group=MTLSizeMake(1,1,1);
    if (pass==Gather) n=MTLSizeMake((n.width+23)/24,(n.height+23)/24,(n.depth+23)/24);
    [ce dispatchThreads:n threadsPerThreadgroup:group];
    [ce endEncoding];
    return true;
}

static bool snapshot(id<MTLCommandBuffer> cb,const BsFireBox *s,State *a,State *b,char *err,size_t cap) {
    MTLSize n=cell_count(s);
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

static bool expose(BsTrace *frame,BsPlumeSlot *sl,bool updateLeaves,id<MTLBuffer> vertices,id<MTLBuffer> indices,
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
        box.clock=simd_make_float4(when,1.f+tick-end,t,box.streams.w>0 ? ventDrag : 0);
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

static unsigned acquire_slot(NSData *key,unsigned sflags,bool *hit) {
    for (unsigned s=0;s<BS_PLUME_MAX;++s) {
        if (!g_slots[s].usedThisFrame && g_slots[s].identity &&
            g_slots[s].solverFlags==sflags && [g_slots[s].identity isEqualToData:key]) {
            g_slots[s].usedThisFrame=true;
            g_slots[s].lastUsed=++g_slotClock;
            *hit=true;
            return s;
        }
    }
    unsigned pick=0;
    uint64_t oldest=UINT64_MAX;
    for (unsigned s=0;s<BS_PLUME_MAX;++s) {
        if (g_slots[s].usedThisFrame) continue;
        if (!g_slots[s].identity) { pick=s; break; }
        if (g_slots[s].lastUsed<oldest) { oldest=g_slots[s].lastUsed; pick=s; }
    }
    slot_forget(pick);
    g_slots[pick].usedThisFrame=true;
    g_slots[pick].lastUsed=++g_slotClock;
    *hit=false;
    return pick;
}

typedef struct {
    id<MTLTexture> hot, soot, sootDir, maj, r5Ord, r5Lut;
    id<MTLBuffer> embers;
    simd_float3 center, extent, activeCenter, activeExtent;
    float feather;
    BsAetherUni uni;
    uint32_t emberCount;
    bool hasEmbers, nonempty;
} BsPlumeResult;

static bool distill_one(BsTrace *frame,const BsObject *source,NSUInteger srcIdx,NSUInteger nextSrcIdx,
                        uint32_t sourceCount,uint32_t pi,bool hasAirBox,const BsAetherUni *fields,
                        unsigned sflags,unsigned rmode,bool coupled,
                        id<MTLBuffer> vertices,id<MTLBuffer> indices,BsPlumeResult *out,char *err,size_t cap) {
    float *c=frame->camera;
    const BsObject *objects=frame->objects.contents;
    float age=source->cone.y, shutter=source->optic.y, resolution=source->detail.x;
    float pitch=source->finish.y, curlDetail=source->scatter.z;
    bool impact=(sflags & BsPlumeImpact)!=0;
    simd_float3 center, half;
    if (hasAirBox) {
        center=simd_make_float3(c[BS_CAM_AIR_BOX_X],c[BS_CAM_AIR_BOX_Y],c[BS_CAM_AIR_BOX_Z]);
        half=simd_make_float3(c[BS_CAM_AIR_BOX_HX],c[BS_CAM_AIR_BOX_HY],c[BS_CAM_AIR_BOX_HZ]);
    } else {
        vent_domain_box(source,&center,&half);
        if (sourceCount==1u || pi==0u) vent_domain(c,source);
    }
    BsFireBox box={0};
    box.span=simd_make_float4(2*half.x,2*half.y,2*half.z,source->detail.y);
    box.lo=simd_make_float4(center.x-half.x,center.y-half.y,center.z-half.z,source->surface.x);
    float scale=resolution/simd_reduce_max(box.span.xyz);
    box.grid=simd_make_float4(cells(box.span.x,scale),cells(box.span.y,scale),cells(box.span.z,scale),1.f/TickHz);
    if ((resolution>320.f || coupled) && !dense_safe(&box,sflags,Anchors,err,cap)) return false;
    box.tip=simd_make_float4(source->origin.xyz,source->x.x*.5f);
    box.jet=source->base;
    box.chemistry=simd_make_float4(source->cone.x,source->cone.z,source->lamp.x,source->cone.w);
    box.power=simd_make_float4(source->emit.xyz,source->optic.w);
    box.solver=simd_make_float4((float)sflags,(float)rmode,coupled ? 0.f : source->fuzz.w,coupled ? 0.f : source->surface.y);
    // In single-plume scenes attach all burst jets as before; in multi-plume scenes
    // attach burst jets emitted between this plume and the next (matching Scene3D.burst).
    NSUInteger j0=(sourceCount==1u) ? 0 : srcIdx+1;
    NSUInteger j1=(sourceCount==1u) ? frame->count : nextSrcIdx;
    for (NSUInteger i=j0;i<j1;++i) {
        const BsObject *o=objects+i;
        if (o->finish.w!=BS_DRAW_BURST_JET) continue;
        if (box.streams.x>=BS_BURST_STREAMS || source->optic.w<=0 || o->cone.x<=0 || o->cone.y<0 ||
            o->cone.z<=o->cone.y || o->cone.w<=0 || o->cone.w>8 ||
            o->base.w<0 || o->base.w>1 || simd_length_squared(o->base.xyz)<1e-8f) {
            bs_err_set(err,cap,"Scene3D burst needs 1-32 nonempty streams, positive width and gain, taper 0-1 and ordered times");
            return false;
        }
        int slot=(int)box.streams.x;
        box.jets[slot]=(BsFireJet){o->base,o->origin,o->cone};
        box.streams.x+=1;
    }
    if (box.streams.x>0) box.grid.w=1.f/(TickHz*2);
    // Camera, shutter, extrinsic lighting and soot tint do not change the velocity solve.
    BsFireBox dynamics=box;
    dynamics.chemistry.y=0;
    dynamics.solver.w=0;
    NSMutableData *key=[NSMutableData dataWithBytes:&dynamics length:sizeof(dynamics)];
    BsMovingObbSet moving;
    collect_plume_key_and_lights(frame,objects,&box,age,shutter,&moving,key);
    bool hit=false;
    unsigned slotIdx=acquire_slot(key,sflags,&hit);
    BsPlumeSlot *sl=&g_slots[slotIdx];
    sl->solverFlags=sflags;
    sl->renderMode=rmode;
    bs_aether_select_slot(slotIdx);
    sl->moving=moving;
    if (!hit) {
        if (!storage(sl,&box,err,cap) ||
            !bs_fire_surface(sl->shape,&sl->meshVel,&box,shutter,objects,frame->count,vertices.contents,indices.contents,err,cap)) {
            slot_forget(slotIdx);
            return false;
        }
        sl->identity=[key copy];
    } else if (!impact && !ensure_scratch(cell_count(&box),err,cap)) {
        return false;
    }
    // The optical trail does not push the gas; keep it outside the checkpoint key.
    box.streams.w=pitch;
    box.trail=simd_make_float4(source->medium.xyz,source->detail.w);
    if (box.trail.w<0 || (box.trail.w>0 && (box.trail.y<=0 || box.trail.z<=0))) {
        bs_err_set(err,cap,"Scene3D smoke trail needs positive duration and radius, nonnegative extinction");
        return false;
    }
    box.sky=simd_make_float4(c[BS_CAM_SKY_R],c[BS_CAM_SKY_G],c[BS_CAM_SKY_B],bs_plume_em_scale(source,sflags,coupled));
    fill_aether_uni(&sl->aetherUni,frame,source,&box,fields,sflags,rmode,coupled);
    bool hasMov=(sl->meshVel!=nil || sl->moving.meta.x>0u);
    bool hasSettle=!coupled && box.solver.z>0.f;
    if ((sflags || rmode || hasMov || hasSettle) &&
        !bs_aether_init(g_fireLib,&box,sflags,rmode,hasMov,hasSettle,err,cap)) {
        slot_forget(slotIdx);
        return false;
    }
    // Coupled/D3 plumes store exhaust, steam-box and light counts in `micro` and
    // skip allocating fluid scratch grids, so never enable ae36 micro-rest capture
    // on coupled/impact plumes (or when multiple plumes share scratch).
    const unsigned need36 = BsPlumeFlowMap | BsPlumeWorleyCauli |
                            BsPlumeScaleInvariant | BsPlumeSteamOnly;
    if (sourceCount==1u && !coupled && !impact && rmode==2 && (sflags & need36)==need36 && curlDetail>0.55f) {
        frame->steam[0]=g_spin; frame->steam[1]=g_provisional;
        frame->steam[2]=g_advection; frame->steam[3]=g_movingGas;
        sl->aetherUni.micro=simd_make_float4(fmaxf(0.f,age)/box.grid.w,
            fmaxf(0.f,age+shutter)/box.grid.w, fmaxf(box.tip.w,4.f*box.span.y/box.grid.y),
            (float)((unsigned)box.chemistry.w % 257u)*.137f);
    }
    if (!expose(frame,sl,pi==0u,vertices,indices,box,age,shutter,err,cap)) {
        slot_forget(slotIdx);
        return false;
    }
    *out=(BsPlumeResult){
        .hot=sl->volume, .soot=(sourceCount==1u && frame->soot) ? frame->soot : sl->scatter,
        .embers=sl->lights, .center=center, .extent=half,
        .activeCenter=center, .activeExtent=half, .nonempty=true,
        .feather=(hasAirBox && c[BS_CAM_AIR_BOX_ENABLED]>0.f) ? c[BS_CAM_AIR_BOX_FEATHER] : 0.f,
    };
    if (rmode>0) {
        id<MTLTexture> sDir=nil, maj=nil; float mm=1.0f;
        bs_aether_get_textures(&sDir,&maj,&mm);
        out->sootDir=(sourceCount==1u && frame->sootDir) ? frame->sootDir : sDir;
        out->maj=maj;
        uint32_t mb[6];
        if (maj && bs_aether_get_maj_bounds(mb)) {
            if (mb[0]>mb[3] || mb[1]>mb[4] || mb[2]>mb[5]) {
                out->nonempty=false;
                out->activeExtent=simd_make_float3(0.f,0.f,0.f);
            } else {
                // maj already spans both shutter endpoints plus a 2-fine-voxel halo; pad UV for FP rounding.
                simd_float3 md=simd_make_float3((float)maj.width,(float)maj.height,(float)maj.depth);
                simd_float3 uv0=simd_clamp(simd_make_float3((float)mb[0],(float)mb[1],(float)mb[2])/md-1e-4f,0.f,1.f);
                simd_float3 uv1=simd_clamp(simd_make_float3((float)(mb[3]+1u),(float)(mb[4]+1u),(float)(mb[5]+1u))/md+1e-4f,0.f,1.f);
                simd_float3 lo=center-half+2.f*half*uv0, hi=center-half+2.f*half*uv1;
                out->activeCenter=0.5f*(lo+hi);
                out->activeExtent=0.5f*(hi-lo);
            }
        }
        if (rmode==BS_PLUME_RENDER_NEUMANN_P1 && !coupled) {
            id<MTLTexture> rOrd=nil, rLut=nil;
            bs_aether_r5_get_textures(&rOrd,&rLut);
            out->r5Ord=rOrd; out->r5Lut=rLut;
        }
        sl->aetherUni.mode.w=mm;
        out->uni=sl->aetherUni;
        if (coupled) out->uni.mode.y=(float)(sflags & ~BsPlumeSteamOnly);
    } else {
        out->uni=sl->aetherUni;
        out->uni.mode=simd_make_float4(0.f,(float)sflags,0.f,1.f);
    }
    bool steamOnly=(sflags & BsPlumeSteamOnly)!=0;
    out->hasEmbers=!(steamOnly && rmode>0 && rmode!=2 && rmode!=BS_PLUME_RENDER_NEUMANN_P1 && !coupled);
    MTLSize n=cell_count(&box);
    out->emberCount=(uint32_t)((n.width/4)*(n.height/4)*(n.depth/4));
    return true;
}

static bool publish_multi_plumes(const BsPlumeResult *res,uint32_t count,char *err,size_t cap) {
    if (!bs_shared_buf_ensure(&g_plumeTableBuf,sizeof(BsPlumeTable))) {
        bs_err_set(err,cap,"Scene3D multi-plume table allocation failed");
        return false;
    }
    uint32_t totalEmbers=0, emitCount=0;
    for (uint32_t i=0;i<count;++i) {
        if (res[i].hasEmbers && res[i].embers && res[i].emberCount>0) {
            totalEmbers+=res[i].emberCount;
            emitCount++;
        }
    }
    const NSUInteger coalBytes=2*sizeof(simd_float4);
    id<MTLBuffer> packedEmbers=nil;
    if (totalEmbers>0) {
        NSUInteger need=(NSUInteger)totalEmbers*coalBytes;
        if (!g_plumeEmbersBuf || g_plumeEmbersBuf.length<need)
            g_plumeEmbersBuf=[bs_metal_device() newBufferWithLength:need options:MTLResourceStorageModePrivate];
        if (!g_plumeEmbersBuf) { bs_err_set(err,cap,"Scene3D multi-plume ember allocation failed"); return false; }
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        id<MTLBlitCommandEncoder> bl=bs_metal_blit(cb,"Scene3D pack plume embers",err,cap);
        if (!bl) return false;
        uint32_t off=0;
        for (uint32_t i=0;i<count;++i) {
            if (!res[i].hasEmbers || !res[i].embers || !res[i].emberCount) continue;
            [bl copyFromBuffer:res[i].embers sourceOffset:0 toBuffer:g_plumeEmbersBuf
             destinationOffset:(NSUInteger)off*coalBytes size:(NSUInteger)res[i].emberCount*coalBytes];
            off+=res[i].emberCount;
        }
        [bl endEncoding];
        if (!bs_metal_finish(cb,"Scene3D pack plume embers",err,cap)) return false;
        packedEmbers=g_plumeEmbersBuf;
    }
    BsPlumeTable *tbl=(BsPlumeTable *)g_plumeTableBuf.contents;
    memset(tbl,0,sizeof(*tbl));
    tbl->header=simd_make_uint4(count,emitCount,0,0);
    id<MTLTexture> __unsafe_unretained tex3d[BS_PLUME_MAX*BsPlumeTexPerSlot]={0};
    id<MTLTexture> __unsafe_unretained lut1d[BS_PLUME_MAX]={0};
    uint32_t off=0;
    for (uint32_t i=0;i<count;++i) {
        const BsPlumeResult *r=&res[i];
        uint32_t flags=0, eOff=0, eCnt=0;
        uint32_t b=i*BsPlumeTexPerSlot;
        tex3d[b+BsPlumeTexHot]=r->hot;
        tex3d[b+BsPlumeTexSoot]=r->soot;
        if (r->sootDir) { tex3d[b+BsPlumeTexSootDir]=r->sootDir; flags|=BsPlumeFlagSootDir; }
        if (r->maj)     { tex3d[b+BsPlumeTexMaj]=r->maj;         flags|=BsPlumeFlagMaj; }
        if (r->r5Ord)   { tex3d[b+BsPlumeTexR5Ord]=r->r5Ord;     flags|=BsPlumeFlagR5Ord; }
        if (r->r5Lut)   { lut1d[i]=r->r5Lut;                     flags|=BsPlumeFlagR5Lut; }
        if (r->hasEmbers && r->embers && r->emberCount>0) {
            flags|=BsPlumeFlagEmbers; eOff=off; eCnt=r->emberCount; off+=eCnt;
        }
        tbl->slot[i]=(BsPlumeGpuDesc){
            .center=simd_make_float4(r->center,1.f), .extent=simd_make_float4(r->extent,r->feather),
            .mode=r->uni.mode, .albedo=r->uni.albedo, .optics=r->uni.optics,
            .sunDir=r->uni.sunDir, .sunRad=r->uni.sunRad, .skyRad=r->uni.skyRad, .gndRad=r->uni.gndRad,
            .pt0Pos=r->uni.pt0Pos, .pt0Flux=r->uni.pt0Flux, .pt1Pos=r->uni.pt1Pos, .pt1Flux=r->uni.pt1Flux,
            .meta=simd_make_uint4(flags,eOff,eCnt,0),
            .activeCenter=simd_make_float4(r->activeCenter,r->nonempty ? 1.f : 0.f),
            .activeExtent=simd_make_float4(r->activeExtent,0.f),
        };
    }
    bs_maps_set_plumes(g_plumeTableBuf,packedEmbers,count,tex3d,lut1d);
    return true;
}

bool bs_trace_distill(BsTrace *frame,id<MTLBuffer> vertices,id<MTLBuffer> indices,char *err,size_t cap) {
    init_slots_once();
    bs_maps_clear_plumes();
    for (unsigned s=0;s<BS_PLUME_MAX;++s) g_slots[s].usedThisFrame=false;
    frame->plumeWalls=nil;
    frame->burnVertices=nil;
    frame->burnMeshes=nil;
    frame->plume=nil;
    frame->plumeCount=0;
    for (NSUInteger k=0;k<6;++k) frame->steam[k]=nil;
    frame->embers=nil;
    frame->soot=nil;
    frame->sootDir=nil;
    frame->majorant=nil;
    frame->r5Ord=nil;
    frame->r5Lut=nil;
    memset(&frame->aether,0,sizeof(frame->aether));
    const float *c=frame->camera;
    const BsObject *objects=frame->objects.contents;
    const BsObject *sources[BS_PLUME_MAX]={0};
    NSUInteger srcIdx[BS_PLUME_MAX]={0};
    uint32_t sourceCount=0;
    bool hasFireSurf=false;
    frame->cryo.lo.w=0;
    BsAetherUni fields={0};
    fields.pt1Flux=simd_make_float4(1,1,0,0);
    for (NSUInteger i=0;i<frame->count;++i) {
        if (objects[i].finish.w==BS_DRAW_INSTANCE && objects[i].closeX.w>=2.f && objects[i].closeX.w<=4.f) hasFireSurf=true;
        if (objects[i].finish.w==BS_DRAW_CRYO && !bs_cryo_add(&frame->cryo,objects+i,i,err,cap)) return false;
        if (objects[i].finish.w!=BS_DRAW_PLUME) continue;
        if (objects[i].detail.x==BS_PLUME_EXHAUST || objects[i].detail.x==BS_PLUME_STEAM_BOX) {
            if (!add_field(&fields,objects+i,i,err,cap)) return false;
            continue;
        }
        if (objects[i].detail.x==BS_PLUME_EXCLUDE_BOX) {
            if (!add_exclude_box(&fields,objects+i,err,cap)) return false;
            continue;
        }
        if (sourceCount>=BS_PLUME_MAX) {
            bs_err_set(err,cap,"Scene3D expects at most 16 plumes per frame");
            return false;
        }
        sources[sourceCount]=objects+i;
        srcIdx[sourceCount]=i;
        sourceCount++;
    }
    bool attached=fields.micro.x>0 || fields.micro.y>0;
    if (sourceCount==0) {
        if (attached) { bs_err_set(err,cap,"Scene3D exhaust and steam boxes require a plume"); return false; }
        if (fields.gndRad.w>0.f) {
            frame->aether.gndRad.w=fields.gndRad.w;
            memcpy(frame->aether.excl,fields.excl,sizeof(fields.excl));
        }
        return true;
    }
    bool hasAirBox=c[BS_CAM_AIR_BOX_ENABLED]!=0.f;
    unsigned sflags[BS_PLUME_MAX]={0}, rmodes[BS_PLUME_MAX]={0};
    bool coupled[BS_PLUME_MAX]={0}, anyCoupled=attached;
    for (uint32_t pi=0;pi<sourceCount;++pi) {
        if (!validate_plume(sources[pi],&fields,attached,hasAirBox,&sflags[pi],&rmodes[pi],&coupled[pi],err,cap))
            return false;
        anyCoupled=anyCoupled || coupled[pi];
    }
    if (sourceCount>1u && anyCoupled) {
        bs_err_set(err,cap,"Scene3D coupled transport (exhaust, steam box, vapor, or D3 impact) supports one plume per frame");
        return false;
    }
    if (!ready(err,cap)) return false;
    BsPlumeResult res[BS_PLUME_MAX]={0};
    for (uint32_t pi=0;pi<sourceCount;++pi) {
        NSUInteger nextIdx=(pi+1u<sourceCount) ? srcIdx[pi+1u] : frame->count;
        if (!distill_one(frame,sources[pi],srcIdx[pi],nextIdx,sourceCount,pi,hasAirBox,&fields,
                         sflags[pi],rmodes[pi],coupled[pi],vertices,indices,&res[pi],err,cap))
            return false;
    }
    bool anyNonempty=false;
    for (uint32_t pi=0;pi<sourceCount;++pi) anyNonempty=anyNonempty || res[pi].nonempty;
    if (!anyNonempty && !anyCoupled && !hasFireSurf && !(frame->control & BsControlGeneric)) {
        for (NSUInteger k=0;k<6;++k) frame->steam[k]=nil;
        frame->soot=nil; frame->sootDir=nil;
        if (fields.gndRad.w>0.f) {
            frame->aether.gndRad.w=fields.gndRad.w;
            memcpy(frame->aether.excl,fields.excl,sizeof(fields.excl));
        }
        return true;
    }
    frame->plumeCount=sourceCount;
    frame->plume=res[0].hot;
    frame->soot=res[0].soot;
    frame->sootDir=res[0].sootDir;
    frame->majorant=res[0].maj;
    if (!coupled[0]) {
        frame->r5Ord=res[0].r5Ord;
        frame->r5Lut=res[0].r5Lut;
    }
    frame->embers=res[0].embers;
    if (rmodes[0]>0) {
        frame->aether=res[0].uni;
    } else {
        frame->aether.pt0Flux.w=res[0].uni.pt0Flux.w;
        if (fields.gndRad.w>0.f) {
            frame->aether.gndRad.w=fields.gndRad.w;
            memcpy(frame->aether.excl,fields.excl,sizeof(fields.excl));
        }
    }
    if (sourceCount>1u && !publish_multi_plumes(res,sourceCount,err,cap)) return false;
    return true;
}

void bs_fire_bind(id<MTLComputeCommandEncoder> ce,const BsTrace *frame) {
    [ce setBytes:&frame->aether length:sizeof(frame->aether) atIndex:18];
    if (frame->cryo.lo.w>0 || (frame->control & BsControlGeneric))
        [ce setBytes:&frame->cryo length:sizeof(frame->cryo) atIndex:19];
    bool coupled=((unsigned)frame->aether.mode.y & BsPlumeCoupled)!=0;
    unsigned rmode=(unsigned)(frame->aether.mode.x+0.5f);
    bool fields=(!coupled && frame->plumeCount==1u && frame->aether.micro.z>0) ||
                (coupled && rmode>=3u);
    for (NSUInteger k=0;k<6;++k)
        [ce setTexture:fields ? frame->steam[k] : nil atIndex:22+k];
    if (frame->plume) {
        [ce setTexture:frame->soot atIndex:11];
        [ce setTexture:frame->plume atIndex:12];
        [ce setTexture:frame->sootDir atIndex:18];
        [ce setTexture:frame->majorant atIndex:19];
        [ce setTexture:frame->r5Ord atIndex:20];
        [ce setTexture:frame->r5Lut atIndex:21];
        [ce setBuffer:frame->embers offset:0 atIndex:12];
    } else {
        [ce setTexture:nil atIndex:11];
        [ce setTexture:nil atIndex:12];
        [ce setTexture:nil atIndex:18];
        [ce setTexture:nil atIndex:19];
        [ce setTexture:nil atIndex:20];
        [ce setTexture:nil atIndex:21];
        if (frame->control & BsControlGeneric) {
            // Keep the unused light table bound for the all-features control.
            [ce setBuffer:frame->objects offset:0 atIndex:12];
        }
    }
}

#pragma GCC visibility pop