// A closed fluid box, clocked by the authored event rather than the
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
static id<MTLTexture> shape, advection, movingGas, spin, provisional, pressure[2], rhs;
static id<MTLTexture> volume, scatter;
static id<MTLBuffer> lights;
static NSData *identity;
static id<MTLLibrary> g_fireLib;
static int solved=-1;
static unsigned g_solverFlags=0, g_renderMode=0;
static BsAetherUni g_aetherUni;
typedef struct { id<MTLTexture> flow, gas, skin, restA, restB, ash; } State;
static State state[2], anchor[Anchors];
static int keyTick[Anchors];

void bs_fire_forget(void) {
    identity=nil;
    solved=-1;
    for (int i=0;i<Anchors;++i)
        keyTick[i]=-1;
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

static bool storage(const BsFireBox *s,char *err,size_t cap) {
    MTLSize n=cell_count(s);
    MTLSize both=MTLSizeMake(2*n.width,2*n.height,4*n.depth);
    // Surface shadows sample the fine table. The second table holds
    // spatial moments over 6³ clusters for the softer light in the soot.
    NSUInteger fine=(n.width/4)*(n.height/4)*(n.depth/4);
    NSUInteger coarse=((n.width+23)/24)*((n.height+23)/24)*((n.depth+23)/24);
    NSUInteger bytes=2*sizeof(simd_float4)*(fine+coarse);
    if (!lights || lights.length<bytes)
        lights=[bs_metal_device() newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    // A D3 replay already contains both optical endpoints. The combustion
    // step, velocity buffers, pressure sweeps and rest maps never run.
    // Keep one cleared, inert fuel/ash field for the shared receiver pass.
    if ((g_solverFlags & BsPlumeImpact) && lights) {
        if (image(&shape,n,MTLPixelFormatRGBA32Float) && image(&scatter,n,MTLPixelFormatRGBA16Float) &&
            image(&volume,both,MTLPixelFormatRGBA16Float) && image(&state[0].skin,n,MTLPixelFormatRGBA16Float))
            return true;
        bs_err_set(err,cap,"Scene3D D3 optical allocation failed");
        return false;
    }
    if (lights && allocate_state(&state[0],n) && allocate_state(&state[1],n) &&
        image(&shape,n,MTLPixelFormatRGBA32Float) && image(&scatter,n,MTLPixelFormatRGBA16Float) &&
        image(&volume,both,MTLPixelFormatRGBA16Float) && image(&advection,n,MTLPixelFormatRGBA16Float) &&
        image(&movingGas,n,MTLPixelFormatRGBA16Float) && image(&spin,n,MTLPixelFormatRGBA16Float) &&
        image(&provisional,n,MTLPixelFormatRGBA16Float) && image(&rhs,n,MTLPixelFormatR16Float) &&
        image(&pressure[0],n,MTLPixelFormatR16Float) && image(&pressure[1],n,MTLPixelFormatR16Float))
        return true;
    bs_err_set(err,cap,"Scene3D fluid field allocation failed");
    return false;
}

static bool run(id<MTLCommandBuffer> cb,int pass,const BsFireBox *s,NSArray<id<MTLTexture>> *args,
                char *err,size_t cap) {
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D fluid step",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:kernel[pass]];
    if (pass!=Clear) [ce setBytes:s length:sizeof(*s) atIndex:0];
    if (pass>=Cluster) [ce setBuffer:lights offset:0 atIndex:1];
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

static bool advance(BsFireBox box,int target,char *err,size_t cap) {
    if (solved==target) return true;
    // Reconstruct both endpoints of the containing interval. A snapshot
    // of the upper endpoint alone is insufficient for fractional times.
    int from=solved<target ? solved : -1;
    int best=-1;
    if (!(g_solverFlags & BsPlumeFlowMap)) {
        for (int j=0;j<Anchors;++j) {
            if (keyTick[j]>from && keyTick[j]<target) { from=keyTick[j]; best=j; }
        }
    }
    if (best>=0 || from<0) {
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        if (best>=0) {
            if (!snapshot(cb,&box,&anchor[best],&state[from&1],err,cap)) return false;
        } else {
            from=0;
            for (int j=0;j<2;++j) {
                State *a=state+j;
                if (!run(cb,Clear,&box,@[a->flow,a->gas,a->skin,a->restA,a->restB,a->ash],err,cap)) return false;
            }
        }
        solved=-1;
        if (!bs_metal_finish(cb,"Scene3D fluid restore",err,cap)) return false;
    }
    // Bound submissions on a long cold seek. History is published only
    // after its GPU commands complete; any error invalidates the entire tape.
    BsFireBox recipe=box;
    while (from<target) @autoreleasepool {
        int stop=MIN(from+8,target);
        int pending[Anchors];
        for (int j=0;j<Anchors;++j)
            pending[j]=-1;
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        for (int step=from+1;step<=stop;++step) {
            State *a=state+((step-1)&1), *b=state+(step&1);
            box.clock.x=step*box.grid.w;
            if (box.streams.x>0) sweep_streams(&box,recipe.jets);
            if (g_solverFlags & (BsPlumeOpenBounds | BsPlumeMultigrid | BsPlumeFlowMap | BsPlumeScaleInvariant | BsPlumeSteamOnly)) {
                BsFireBox simBox = box;
                if ((g_solverFlags & BsPlumeSteamOnly) && simd_reduce_max(simBox.power.xyz) <= 0.f) {
                    simBox.power.xyz = simd_make_float3(1.f, 1.f, 1.f);
                }
                if (!(g_solverFlags & BsPlumeFlowMap)) {
                    if (!run(cb,Predict,&simBox,@[a->flow,a->gas,advection,movingGas,spin,
                                                  a->restA,a->restB,b->restA,b->restB],err,cap)) return false;
                }
                if (!bs_aether_step(cb, &(BsAetherStepSpec){
                        .box = &simBox, .step = step, .flags = g_solverFlags,
                        .flowA = a->flow, .gasA = a->gas, .restA0 = a->restA, .restB0 = a->restB,
                        .flowB = b->flow, .gasB = b->gas, .restA1 = b->restA, .restB1 = b->restB,
                        .shape = shape, .adv = advection, .movGas = movingGas, .spin = spin,
                        .prov = provisional, .p1 = pressure[1], .reactPipe = kernel[React],
                        .skinA = a->skin, .skinB = b->skin, .ashA = a->ash, .ashB = b->ash,
                    }, err, cap)) return false;
            } else {
                if (!run(cb,Predict,&box,@[a->flow,a->gas,advection,movingGas,spin,
                                            a->restA,a->restB,b->restA,b->restB],err,cap) ||
                    !run(cb,React,&box,@[a->flow,a->gas,a->skin,advection,movingGas,spin,shape,
                                          provisional,b->gas,b->skin,a->ash,b->ash,pressure[1]],err,cap) ||
                    !run(cb,Diverge,&box,@[provisional,b->gas,shape,rhs,pressure[0],pressure[1]],err,cap)) return false;
                for (int p=0;p<Sweeps;++p)
                    if (!run(cb,Poisson,&box,@[pressure[p&1],rhs,shape,pressure[1-(p&1)]],err,cap)) return false;
                if (!run(cb,Project,&box,@[provisional,pressure[Sweeps&1],shape,b->flow],err,cap)) return false;
            }
            if (!(step%Period) && !(g_solverFlags & BsPlumeFlowMap) &&
                (!(g_solverFlags & BsPlumeCoupled) || simd_reduce_max(box.grid.xyz)<=176.f)) {
                int j=(step/Period)%Anchors;
                if (!snapshot(cb,&box,b,anchor+j,err,cap)) return false;
                pending[j]=step;
            }
        }
        // Invalidate destinations before committing so a mid-buffer GPU error
        // cannot leave stale state or anchor ticks pointing at partial writes.
        solved=-1;
        for (int j=0;j<Anchors;++j)
            if (pending[j]>=0) keyTick[j]=-1;
        if (!bs_metal_finish(cb,"Scene3D fluid integration",err,cap)) return false;
        for (int j=0;j<Anchors;++j)
            if (pending[j]>=0) keyTick[j]=pending[j];
        from=stop;
        solved=stop;
    }
    solved=target;
    return true;
}

static bool expose(BsTrace *frame,id<MTLBuffer> vertices,id<MTLBuffer> indices,BsFireBox box,float age,float shutter,char *err,size_t cap) {
    bool impact=(g_solverFlags & BsPlumeImpact)!=0;
    for (int t=impact ? 1 : 0;t<2;++t) {
        float when=fmaxf(0.f,age+t*shutter);
        // A cold optical-only vent samples an analytic field. Keep a
        // clear state for refinement without advancing a dummy fire.
        bool ventOnly=box.streams.w>0 && !box.chemistry.y && !simd_reduce_max(box.power) && !(g_solverFlags & BsPlumeSteamOnly);
        float tick=(impact || ventOnly || (g_aetherUni.micro.y>0 && (g_solverFlags & BsPlumeCoupled))) ? 0.f
            : when*(box.streams.x>0 ? 2*TickHz : TickHz);
        int end=(int)ceilf(tick);
        if (!impact && !advance(box,end,err,cap)) return false;
        box.clock=simd_make_float4(when,1.f+tick-end,t,box.streams.w>0 ? ventDrag : 0);
        State *b=state+(end&1), *a=state+(1-(end&1));
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        if (impact) {
            a=b;
            if (!bs_aether_clear_fuel(cb,b->skin,err,cap)) return false;
            if (g_aetherUni.micro.x>0 && g_renderMode!=2) {
                frame->plumeWalls=bs_plume_walls(cb,frame,&box,vertices.contents,indices.contents);
                if (!frame->plumeWalls) { bs_err_set(err,cap,"D3 optical geometry allocation failed"); return false; }
            }
            if (!bs_impact_light_field(cb,&box,age,g_aetherUni.optics.x,volume,err,cap)) return false;
        } else if (g_renderMode > 0) {
            if (!bs_aether_shade(cb, &(BsAetherShadeSpec){
                    .frame = frame, .box = &box, .au = &g_aetherUni, .shape = shape,
                    .flowA = a->flow, .flowB = b->flow, .gasA = a->gas, .gasB = b->gas,
                    .restA0 = a->restA, .restB0 = a->restB, .restA1 = b->restA, .restB1 = b->restB,
                    .bodyA = a->skin, .bodyB = b->skin, .volume = volume, .scatter = scatter,
                    .lights = lights, .halfIdx = t, .doLight = false,
                }, err, cap)) return false;
        } else {
            if (!run(cb,Refine,&box,@[a->flow,b->flow,a->gas,b->gas,volume,
                                      a->restA,a->restB,b->restA,b->restB],err,cap)) return false;
        }
        if (!bs_fire_leaves(cb,frame,vertices,&box,a->skin,b->skin,impact?a->skin:a->ash,impact?b->skin:b->ash,err,cap)) return false;
        if (t) {
            bool steamOnly = (g_renderMode > 0) && ((g_solverFlags & BsPlumeSteamOnly) != 0);
            if (!steamOnly) {
                if (!run(cb,Cluster,&box,@[volume],err,cap) ||
                    !run(cb,Prefix,&box,@[],err,cap) ||
                    !run(cb,Gather,&box,@[],err,cap)) return false;
            }
            if (g_renderMode > 0) {
                if (!bs_aether_shade(cb, &(BsAetherShadeSpec){
                        .frame = frame, .box = &box, .au = &g_aetherUni, .shape = shape,
                        .bodyA = a->skin, .bodyB = b->skin, .volume = volume, .scatter = scatter,
                        .lights = lights, .halfIdx = t, .doLight = true,
                    }, err, cap)) return false;
                if (steamOnly && (g_renderMode == 2 || g_renderMode == BS_PLUME_RENDER_NEUMANN_P1 ||
                                  (g_solverFlags & BsPlumeCoupled))) {
                    if (!run(cb,Prefix,&box,@[],err,cap) || !run(cb,Gather,&box,@[],err,cap)) return false;
                }
            } else {
                if (!run(cb,Illuminate,&box,@[a->gas,b->gas,a->skin,b->skin,scatter,volume],err,cap)) return false;
            }
        }
        if (!bs_metal_finish(cb,"Scene3D fire radiance",err,cap)) return false;
        if (getenv("BLOODSHOT_GPU_INFO") && (impact || g_renderMode==BS_PLUME_RENDER_NEUMANN_P1))
            fprintf(stderr,"Aether endpoint %d GPU %.3f ms, Metal %llu bytes\n",t,
                    1000.*(cb.GPUEndTime-cb.GPUStartTime),(unsigned long long)bs_metal_device().currentAllocatedSize);
    }
    return true;
}

bool bs_trace_distill(BsTrace *frame,id<MTLBuffer> vertices,id<MTLBuffer> indices,char *err,size_t cap) {
    frame->plumeWalls=nil;
    frame->burnVertices=nil;
    frame->burnMeshes=nil;
    frame->plume=nil;
    for (NSUInteger k=0; k<6; ++k)
        frame->steam[k]=nil;
    frame->embers=nil;
    frame->soot=nil;
    frame->sootDir=nil;
    frame->majorant=nil;
    frame->r5Ord=nil;
    frame->r5Lut=nil;
    memset(&frame->aether, 0, sizeof(frame->aether));
    float *c=frame->camera;
    const BsObject *objects=frame->objects.contents, *source=NULL;
    frame->cryo.lo.w=0;
    BsAetherUni fields={0};
    fields.pt1Flux=simd_make_float4(1,1,0,0);
    for (NSUInteger i=0;i<frame->count;++i) {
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
        if (source) { bs_err_set(err,cap,"Scene3D expects one plume per bounded domain"); return false; }
        source=objects+i;
    }
    bool attached=fields.micro.x>0 || fields.micro.y>0;
    if (!source) {
        if (attached) { bs_err_set(err,cap,"Scene3D exhaust and steam boxes require a plume"); return false; }
        if (fields.gndRad.w>0.f) {
            frame->aether.gndRad.w=fields.gndRad.w;
            memcpy(frame->aether.excl,fields.excl,sizeof(fields.excl));
        }
        return true;
    }
    float age=source->cone.y, shutter=source->optic.y, resolution=source->detail.x;
    float pitch=source->finish.y;
    if (pitch<0 || pitch>1 || (pitch>0 && simd_length_squared(source->base.xz)<1e-8f)) {
        bs_err_set(err,cap,"Scene3D vent needs drop/run in 0-1 and a horizontal launch velocity");
        return false;
    }
    if (pitch>0 && !c[BS_CAM_AIR_BOX_ENABLED]) vent_domain(c,source);
    float rawFlags = source->scatter.x, rawMode = source->scatter.y;
    float curlDetail = source->scatter.z, dropletUm = source->scatter.w;
    if (!isfinite(rawFlags) || floorf(rawFlags) != rawFlags || rawFlags < 0.f || rawFlags > (float)BS_PLUME_SOLVER_MASK) {
        bs_err_set(err, cap, "Scene3D plume solver flags contain unknown bits");
        return false;
    }
    if (!isfinite(rawMode) || floorf(rawMode) != rawMode || rawMode < 0.f || rawMode > (float)BS_PLUME_RENDER_MAX) {
        bs_err_set(err, cap, "Scene3D plume render mode out of range");
        return false;
    }
    unsigned sflags = (unsigned)rawFlags, rmode = (unsigned)rawMode;
    bool impact=(sflags & BsPlumeImpact)!=0;
    if (impact && (!(sflags & BsPlumeVapor) || fields.micro.y || !isfinite(age) || age<0 ||
                   !isfinite(shutter) || fabsf(shutter-1.f/120)>1.e-6f)) {
        bs_err_set(err,cap,"D3 needs vapor, film time, a 1/120 s shutter and no steam boxes");
        return false;
    }
    bool coupled=attached || (sflags & (BsPlumeCoupled|BsPlumeVapor));
    if (coupled) {
        if (rmode<(impact ? 2u : 3u) || rmode>5) {
            bs_err_set(err,cap,"Scene3D coupled transport requires NullScatter, Hybrid or NeumannP1");
            return false;
        }
        sflags |= BsPlumeCoupled|BsPlumeSteamOnly;
    }
    if (!isfinite(curlDetail) || curlDetail < 0.f || curlDetail > 3.f || (curlDetail > 0.f && !(sflags & BS_PLUME_WORLEY_CAULI))) {
        bs_err_set(err, cap, "Scene3D plume curl_detail must be in [0, 3] and requires solver.worley_cauli");
        return false;
    }
    if (rmode == BS_PLUME_RENDER_LEGACY && (sflags & (BS_PLUME_WORLEY_CAULI | BS_PLUME_STEAM_ONLY))) {
        bs_err_set(err, cap, "Scene3D plume worley_cauli and steam_only require a non-legacy render mode");
        return false;
    }
    if (!isfinite(dropletUm) || (dropletUm != 0.f && (dropletUm < 2.f || dropletUm > 200.f))) {
        bs_err_set(err, cap, "Scene3D plume droplet_um must be 0 or in [2, 200]");
        return false;
    }
    if (!isfinite(source->media.x) || !isfinite(source->media.y) || !isfinite(source->media.z) || !isfinite(source->media.w) ||
        simd_reduce_min(source->media.xyz) < 0.f || simd_reduce_max(source->media.xyz) > 0.999f ||
        source->media.w < -0.95f || source->media.w > 0.95f) {
        bs_err_set(err, cap, "Scene3D plume albedo must be in [0, 0.999] and anisotropy in [-0.95, 0.95]");
        return false;
    }
    if (!isfinite(source->fuzz.x) || !isfinite(source->fuzz.y) || !isfinite(source->fuzz.z) ||
        simd_reduce_min(source->fuzz.xyz) < 0.f || simd_reduce_max(source->fuzz.xyz) > 1.f) {
        bs_err_set(err, cap, "Scene3D plume ground_albedo must be in [0, 1]");
        return false;
    }
    float maxRes = (sflags || rmode != BS_PLUME_RENDER_LEGACY) ? 485.f : 176.f;
    if (!c[BS_CAM_AIR_BOX_ENABLED] || source->x.x<=0 || source->cone.x<=0 || source->cone.z<0 ||
        source->optic.w<0 || source->optic.w>9 || source->base.y<=0 || resolution<24 || resolution>maxRes || age+shutter>240) {
        bs_err_set(err,cap,
            "Scene3D plume needs a box, positive radius, height and rise, burst 0–9, "
            "24–176 legacy / 24–485 Metal AetherVol cells and age at most 240 s");
        return false;
    }
    if (!ready(err,cap)) return false;
    if (sflags != g_solverFlags) { bs_fire_forget(); }
    g_solverFlags = sflags;
    g_renderMode = rmode;

    BsFireBox box={0};
    box.span=simd_make_float4(2*c[BS_CAM_AIR_BOX_HX],2*c[BS_CAM_AIR_BOX_HY],2*c[BS_CAM_AIR_BOX_HZ],source->detail.y);
    box.lo=simd_make_float4(c[BS_CAM_AIR_BOX_X]-c[BS_CAM_AIR_BOX_HX],c[BS_CAM_AIR_BOX_Y]-c[BS_CAM_AIR_BOX_HY],
        c[BS_CAM_AIR_BOX_Z]-c[BS_CAM_AIR_BOX_HZ],0);
    float scale=resolution/simd_reduce_max(box.span.xyz);
    box.grid=simd_make_float4(cells(box.span.x,scale),cells(box.span.y,scale),cells(box.span.z,scale),1.f/TickHz);
    if ((resolution>320.f || coupled) && !dense_safe(&box,sflags,Anchors,err,cap)) return false;
    box.tip=simd_make_float4(source->origin.xyz,source->x.x*.5f);
    box.jet=source->base;
    box.chemistry=simd_make_float4(source->cone.x,source->cone.z,source->lamp.x,source->cone.w);
    box.power=simd_make_float4(source->emit.xyz,source->optic.w);
    box.solver=simd_make_float4((float)sflags,(float)rmode,0.f,0.f);
    for (NSUInteger i=0;i<frame->count;++i) {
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
    // Camera, shutter and extrinsic lighting never change a simulation.
    // Mesh bytes are invalidated by the same transaction as the BLAS.
    // Soot tint is an optical property, only read by the refinement and
    // illumination passes. Editing it need not replay the velocity solve.
    BsFireBox dynamics=box;
    dynamics.chemistry.y=0;
    NSMutableData *key=[NSMutableData dataWithBytes:&dynamics length:sizeof(dynamics)];
    collect_plume_key_and_lights(frame,objects,&box,key);
    if (!identity || ![identity isEqualToData:key]) {
        bs_fire_forget();
        if (!storage(&box,err,cap) ||
            !bs_fire_surface(shape,&box,objects,frame->count,vertices.contents,indices.contents,err,cap)) return false;
        identity=[key copy];
    }
    // The optical trail does not push the gas. Changing it must not
    // invalidate the fluid checkpoints above.
    box.streams.w=pitch;
    box.trail=simd_make_float4(source->medium.xyz,source->detail.w);
    if (box.trail.w<0 || (box.trail.w>0 && (box.trail.y<=0 || box.trail.z<=0))) {
        bs_err_set(err,cap,"Scene3D smoke trail needs positive duration and radius, nonnegative extinction");
        return false;
    }
    box.sky=simd_make_float4(c[BS_CAM_SKY_R],c[BS_CAM_SKY_G],c[BS_CAM_SKY_B],0);
    fill_aether_uni(&g_aetherUni,frame,source,&box,&fields,sflags,rmode,coupled);
    if ((g_solverFlags || g_renderMode) && !bs_aether_init(g_fireLib, &box, g_solverFlags, g_renderMode, err, cap)) return false;
    const unsigned need36 = BsPlumeFlowMap | BsPlumeWorleyCauli |
                            BsPlumeScaleInvariant | BsPlumeSteamOnly;
    if (rmode == 2 && (sflags & need36) == need36 && curlDetail > 0.55f) {
        // The final solve releases these four grids before tracing starts.
        frame->steam[0]=spin; frame->steam[1]=provisional;
        frame->steam[2]=advection; frame->steam[3]=movingGas;
        g_aetherUni.micro = simd_make_float4(fmaxf(0.f,age)/box.grid.w,
            fmaxf(0.f,age+shutter)/box.grid.w, fmaxf(box.tip.w,4.f*box.span.y/box.grid.y),
            (float)((unsigned)box.chemistry.w % 257u)*.137f);
    }
    if (!expose(frame,vertices,indices,box,age,shutter,err,cap)) { bs_fire_forget(); return false; }
    frame->plume=volume; frame->embers=lights;
    if (!frame->soot) frame->soot=scatter;
    if (g_renderMode > 0) {
        id<MTLTexture> sDir=nil, maj=nil; float mm=1.0f;
        bs_aether_get_textures(&sDir, &maj, &mm);
        if (!frame->sootDir) frame->sootDir = sDir;
        frame->majorant = maj;
        if (g_renderMode == BS_PLUME_RENDER_NEUMANN_P1 && !coupled) {
            id<MTLTexture> rOrd=nil, rLut=nil;
            bs_aether_r5_get_textures(&rOrd, &rLut);
            frame->r5Ord = rOrd; frame->r5Lut = rLut;
        }
        g_aetherUni.mode.w = mm;
        frame->aether = g_aetherUni;
        // Bit 32 suppresses empty fire tables in legacy Hybrid/NullScatter.
        // Their coupled tables are populated. Keep bit 64 for the eye march.
        if (coupled) frame->aether.mode.y=(float)(sflags & ~BsPlumeSteamOnly);
    } else if (g_aetherUni.gndRad.w > 0.f) {
        frame->aether.gndRad.w = g_aetherUni.gndRad.w;
        memcpy(frame->aether.excl, g_aetherUni.excl, sizeof(g_aetherUni.excl));
    }
    return true;
}

void bs_fire_bind(id<MTLComputeCommandEncoder> ce,const BsTrace *frame) {
    [ce setBytes:&frame->aether length:sizeof(frame->aether) atIndex:18];
    if (frame->cryo.lo.w>0 || (frame->control & BsControlGeneric))
        [ce setBytes:&frame->cryo length:sizeof(frame->cryo) atIndex:19];
    bool fields=frame->aether.micro.z>0 || ((unsigned)frame->aether.mode.y & BsPlumeCoupled);
    for (NSUInteger k=0; k<6; ++k)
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
