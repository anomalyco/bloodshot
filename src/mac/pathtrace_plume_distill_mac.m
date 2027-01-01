// Scene3D plume distillation, multi-plume GPU table packing, and compute
// encoder binding. Fluid integration and checkpoint slots live in
// pathtrace_plume_mac.m; all state is under the canvas lock.
#import "pathtrace_plume_slots.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pathtrace_plume_emit.h"
#pragma GCC visibility push(hidden)

static id<MTLBuffer> g_plumeTableBuf, g_plumeEmbersBuf;

typedef struct {
    id<MTLTexture> hot, soot, sootDir, maj, r5Ord, r5Lut, rest36[4];
    id<MTLBuffer> embers;
    simd_float3 center, extent, activeCenter, activeExtent;
    float feather;
    BsAetherUni uni;
    uint32_t emberCount;
    bool hasEmbers, nonempty;
} BsPlumeResult;

static bool distill_one(BsTrace *frame,const BsObject *source,const BsPlumeExt *ext,
                        NSUInteger srcIdx,NSUInteger nextSrcIdx,
                        uint32_t sourceCount,uint32_t pi,bool hasAirBox,const BsAetherUni *fields,
                        unsigned sflags,unsigned rmode,bool coupled,
                        id<MTLBuffer> vertices,id<MTLBuffer> indices,BsPlumeResult *out,char *err,size_t cap) {
    float *c=frame->camera;
    const BsObject *objects=frame->objects.contents;
    float age=source->cone.y, shutter=source->optic.y, resolution=source->detail.x;
    float pitch=source->finish.y, curlDetail=source->scatter.z;
    bool impact=(sflags & BsPlumeImpact)!=0;
    simd_float3 center, half;
    float feather=0.f;
    bool hasOwnBox=resolve_plume_domain(source,c,hasAirBox,&center,&half,&feather);
    if (!hasOwnBox && !hasAirBox && (sourceCount==1u || pi==0u)) {
        vent_domain(c,source);
    } else if (hasOwnBox && sourceCount==1u && coupled) {
        // Coupled transport reads the single-plume camera box rather than PlumeTable.
        for (int j=0;j<3;++j) {
            c[BS_CAM_AIR_BOX_X+j]=center[j];
            c[BS_CAM_AIR_BOX_HX+j]=half[j];
        }
        c[BS_CAM_AIR_BOX_FEATHER]=feather;
        if (!hasAirBox) c[BS_CAM_AIR_BOX_ENABLED]=-1.f;
    }
    BsFireBox box={0};
    box.span=simd_make_float4(2*half.x,2*half.y,2*half.z,source->detail.y);
    box.lo=simd_make_float4(center.x-half.x,center.y-half.y,center.z-half.z,source->surface.x);
    float scale=resolution/simd_reduce_max(box.span.xyz);
    box.grid=simd_make_float4(cells(box.span.x,scale),cells(box.span.y,scale),cells(box.span.z,scale),1.f/BsPlumeTickHz);
    box.tip=simd_make_float4(source->origin.xyz,source->x.x*.5f);
    box.jet=source->base;
    box.chemistry=simd_make_float4(source->cone.x,source->cone.z,source->lamp.x,source->cone.w);
    box.power=simd_make_float4(source->emit.xyz,source->optic.w);
    box.solver=simd_make_float4((float)sflags,(float)rmode,coupled ? 0.f : source->fuzz.w,coupled ? 0.f : source->surface.y);
    box.ext=*ext;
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
    if (box.streams.x>0) box.grid.w=1.f/(BsPlumeTickHz*2);
    // Camera, shutter, extrinsic lighting, soot tint and look-only extension
    // fields do not change the velocity solve; keep only shape0..shape4 in the
    // fluid-sim checkpoint key. (Refinement and shading always re-run per
    // exposure, and canvas/temporal caches hash the full BS_PLUME_EXT packet.)
    BsFireBox dynamics=box;
    dynamics.chemistry.y=0;
    // Bucket subnormals separately so CPU (> 0) and GPU FTZ (== 0) never share a slot.
    float radPeak=simd_reduce_max(box.power.xyz);
    dynamics.power.xyz=simd_make_float3(radPeak>=FLT_MIN ? 1.f : (radPeak>0.f ? 2.f : 0.f),0.f,0.f);
    dynamics.solver.w=0;
    dynamics.ext.meta=simd_make_float4(0,0,0,0);
    dynamics.ext.look0=simd_make_float4(0,0,0,0);
    dynamics.ext.look1=simd_make_float4(0,0,0,0);
    dynamics.ext.look2=simd_make_float4(0,0,0,0);
    dynamics.ext.look3=simd_make_float4(0,0,0,0);
    dynamics.ext.look4=simd_make_float4(0,0,0,0);
    NSMutableData *key=[NSMutableData dataWithBytes:&dynamics length:sizeof(dynamics)];
    float visc=coupled ? 0.f : source->surface.w;
    if (visc>0.f) [key appendBytes:&visc length:sizeof(visc)];
    BsMovingObbSet moving;
    uint8_t lightIgnore[8];
    uint32_t lightObj[8];
    collect_plume_key_and_lights(frame,objects,&box,age,shutter,&moving,lightIgnore,lightObj,key);
    bool hit=false;
    unsigned slotIdx=0;
    BsPlumeSlot *sl=bs_plume_acquire_slot(key,sflags,&slotIdx,&hit);
    if (getenv("BLOODSHOT_GPU_INFO"))
        fprintf(stderr,"plume_slot[%u] slot=%u cache=%s\n",pi,slotIdx,hit ? "hit" : "miss");
    sl->solverFlags=sflags;
    sl->renderMode=rmode;
    sl->viscosity=visc;
    bs_aether_select_slot(slotIdx);
    sl->moving=moving;
    memcpy(sl->lightIgnore,lightIgnore,sizeof(lightIgnore));
    memcpy(sl->lightObj,lightObj,sizeof(lightObj));
    if (!hit) {
        if (!bs_plume_storage(sl,&box,err,cap) ||
            !bs_fire_surface(sl->shape,&sl->meshVel,&box,shutter,objects,frame->count,vertices.contents,indices.contents,err,cap)) {
            bs_plume_slot_forget(slotIdx);
            return false;
        }
        sl->identity=[key copy];
    } else if (!impact && !bs_plume_ensure_scratch(bs_plume_cell_count(&box),err,cap)) {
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
    bool hasVisc=visc>0.f;
    if ((sflags || rmode || hasMov || hasSettle || hasVisc) &&
        !bs_aether_init(&box,sflags,rmode,hasMov,hasSettle,hasVisc,err,cap)) {
        bs_plume_slot_forget(slotIdx);
        return false;
    }
    // Coupled/D3 plumes store exhaust, steam-box and light counts in `micro` and
    // skip allocating fluid scratch grids, so never enable ae36 on coupled/impact
    // plumes. Single-plume aliases shared scratch; multi-plume retains pooled
    // per-slot coarse RGBA16F rest maps so subsequent solves cannot overwrite them.
    bool want36=bs_plume_wants_ae36(sflags,rmode,coupled,curlDetail) && !(source->lamp.y>0.f);
    if (want36) {
        if (sourceCount==1u) {
            bs_plume_release_rest36(sl);
            bs_plume_capture_steam_scratch(frame->steam);
        } else {
            bool sameEnd=fmaxf(0.f,age)==fmaxf(0.f,age+shutter);
            if (!bs_plume_acquire_rest36(sl,bs_plume_cell_count(&box),sameEnd,frame->steam,err,cap)) {
                bs_plume_slot_forget(slotIdx);
                return false;
            }
        }
        sl->aetherUni.micro=simd_make_float4(fmaxf(0.f,age)/box.grid.w,
            fmaxf(0.f,age+shutter)/box.grid.w, fmaxf(box.tip.w,4.f*box.span.y/box.grid.y),
            (float)((unsigned)box.chemistry.w % 257u)*.137f);
    } else {
        bs_plume_release_rest36(sl);
        if (!coupled && !(sflags&BsPlumeImpact) && rmode==2u && (sflags&BsPlumeSteamOnly) &&
            ext->look0.x>0.5f) {
            // Populate shutter tick bounds for primary-ray AeMemo reuse while keeping micro.z == 0.
            sl->aetherUni.micro=simd_make_float4(fmaxf(0.f,age)/box.grid.w,
                fmaxf(0.f,age+shutter)/box.grid.w, 0.f, 0.f);
        }
    }
    if (!bs_plume_expose(frame,sl,pi==0u,vertices,indices,box,age,shutter,source->lamp.y,source->lamp.z,err,cap)) {
        bs_plume_slot_forget(slotIdx);
        return false;
    }
    *out=(BsPlumeResult){
        .hot=sl->volume, .soot=(sourceCount==1u && frame->soot) ? frame->soot : sl->scatter,
        .embers=sl->lights, .center=center, .extent=half,
        .activeCenter=center, .activeExtent=half, .nonempty=true,
        .feather=feather,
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
        } else if (sourceCount>1u && want36 && sl->aetherUni.micro.z>0.f && frame->steam[4]) {
            for (int k=0;k<4;++k) out->rest36[k]=frame->steam[k];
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
    MTLSize n=bs_plume_cell_count(&box);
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
        else if (r->rest36[0] && r->rest36[1] && r->rest36[2] && r->rest36[3]) {
            tex3d[b+BsPlumeTexAe36Ao]=r->rest36[0];
            tex3d[b+BsPlumeTexAe36Bo]=r->rest36[1];
            tex3d[b+BsPlumeTexAe36Ac]=r->rest36[2];
            tex3d[b+BsPlumeTexAe36Bc]=r->rest36[3];
            flags|=BsPlumeFlagAe36;
        }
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
            .micro=r->uni.micro,
            .ext=r->uni.ext,
        };
    }
    bs_maps_set_plumes(g_plumeTableBuf,packedEmbers,count,tex3d,lut1d);
    return true;
}

bool bs_trace_distill(BsTrace *frame,id<MTLBuffer> vertices,id<MTLBuffer> indices,char *err,size_t cap) {
    bs_plume_begin_frame();
    bs_maps_clear_plumes();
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
    const BsObject *extObjs[BS_PLUME_MAX]={0};
    const BsObject *rawExts[BS_PLUME_MAX]={0};
    NSUInteger srcIdx[BS_PLUME_MAX]={0};
    uint32_t sourceCount=0, rawExtCount=0;
    bool hasFireSurf=false, hasFoliage=false, hasMovingObs=false;
    frame->cryo.lo.w=0;
    BsAetherUni fields={0};
    fields.pt1Flux=simd_make_float4(1,1,0,0);
    for (NSUInteger i=0;i<frame->count;++i) {
        if (objects[i].finish.w==BS_DRAW_INSTANCE && objects[i].closeX.w>0.f) {
            if (objects[i].closeX.w>=2.f && objects[i].closeX.w<=4.f) hasFireSurf=true;
            if (objects[i].closeX.w==4.f) hasFoliage=true;
            if (objects[i].closeOrigin.w>0.f || (objects[i].span.y&BsTwoPoses)) hasMovingObs=true;
        }
        if (objects[i].finish.w==BS_DRAW_CRYO && !bs_cryo_add(&frame->cryo,objects+i,i,err,cap)) return false;
        if (objects[i].finish.w!=BS_DRAW_PLUME) continue;
        if (objects[i].detail.x==BS_PLUME_EXHAUST || objects[i].detail.x==BS_PLUME_STEAM_BOX) {
            if (!add_field(&fields,objects+i,i,err,cap)) return false;
            continue;
        }
        if (objects[i].detail.x==BS_PLUME_EXCLUDE_BOX) {
            if (!add_exclude_box(&fields,objects+i,err,cap)) return false;
            if (objects[i].cone.y>0.5f &&
                (simd_length_squared(objects[i].fuzz.xyz)>0.f || simd_length_squared(objects[i].surface.xyz)>0.f))
                hasMovingObs=true;
            continue;
        }
        if (objects[i].detail.x==BS_PLUME_EXT) {
            if (rawExtCount>=BS_PLUME_MAX) {
                bs_err_set(err,cap,"Scene3D plume extension record must immediately follow its owning plume (no orphan or duplicate)");
                return false;
            }
            rawExts[rawExtCount++]=objects+i;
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
    // pathtrace_frame_mac.m packs non-light records in reverse order and saves
    // the original authored draw index in label.x; pair each BS_PLUME_EXT with
    // the plume whose authored index is immediately preceding (label.x - 1).
    for (uint32_t ei=0;ei<rawExtCount;++ei) {
        const BsObject *eo=rawExts[ei];
        bool matched=false;
        if (eo->label.x>0u) {
            for (uint32_t pi=0;pi<sourceCount;++pi) {
                if (sources[pi]->label.x==eo->label.x-1u && extObjs[pi]==NULL) {
                    extObjs[pi]=eo;
                    matched=true;
                    break;
                }
            }
        }
        if (!matched) {
            bs_err_set(err,cap,"Scene3D plume extension record must immediately follow its owning plume (no orphan or duplicate)");
            return false;
        }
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
    bool coupled[BS_PLUME_MAX]={0}, anyCoupled=attached, anyLoop=false;
    BsPlumeExt exts[BS_PLUME_MAX];
    for (uint32_t pi=0;pi<sourceCount;++pi) {
        if (!validate_plume(sources[pi],&fields,attached,hasAirBox,&sflags[pi],&rmodes[pi],&coupled[pi],err,cap))
            return false;
        if (extObjs[pi]) {
            if (!bs_plume_ext_validate(extObjs[pi],&exts[pi],err,cap)) return false;
        } else {
            exts[pi]=bs_plume_ext_default();
        }
        anyCoupled=anyCoupled || coupled[pi];
        anyLoop=anyLoop || (sources[pi]->lamp.y>0.f);
    }
    if (anyLoop && hasFoliage) {
        bs_err_set(err,cap,"Scene3D looping plume cannot combine with burning foliage");
        return false;
    }
    if (anyLoop && hasMovingObs) {
        bs_err_set(err,cap,"Scene3D looping plume cannot combine with moving fluid obstacles");
        return false;
    }
    if (sourceCount>1u && anyCoupled) {
        bs_err_set(err,cap,"Scene3D coupled transport (exhaust, steam box, vapor, or D3 impact) supports one plume per frame");
        return false;
    }
    uint64_t totalBytes=0, peakLoopBytes=0, peakLoopGasBytes=0;
    bool checkDense=(sourceCount>1u || anyLoop);
    for (uint32_t pi=0;pi<sourceCount;++pi) {
        simd_float3 ctr, hlf; float fth=0.f;
        resolve_plume_domain(sources[pi],c,hasAirBox,&ctr,&hlf,&fth);
        simd_float3 span=2.f*hlf;
        float resP=sources[pi]->detail.x;
        float sc=resP/simd_reduce_max(span);
        simd_float3 g=simd_make_float3(cells(span.x,sc),cells(span.y,sc),cells(span.z,sc));
        bool isLoop=sources[pi]->lamp.y>0.f;
        bool retain36=(sourceCount>1u) && !isLoop && bs_plume_wants_ae36(sflags[pi],rmodes[pi],coupled[pi],sources[pi]->scatter.z);
        uint64_t b=plume_vram_bytes(g,sflags[pi],BsPlumeAnchors,retain36);
        totalBytes=(b>UINT64_MAX-totalBytes) ? UINT64_MAX : (totalBytes+b);
        if (isLoop) {
            uint64_t gasB=0, loopB=plume_loop_scratch_bytes(g,&gasB);
            if (loopB>peakLoopBytes) peakLoopBytes=loopB;
            if (rmodes[pi]==0u && gasB>peakLoopGasBytes) peakLoopGasBytes=gasB;
        }
        if (resP>176.f || sourceCount>1u || coupled[pi]) checkDense=true;
    }
    totalBytes=(peakLoopBytes>UINT64_MAX-totalBytes) ? UINT64_MAX : (totalBytes+peakLoopBytes);
    totalBytes=(peakLoopGasBytes>UINT64_MAX-totalBytes) ? UINT64_MAX : (totalBytes+peakLoopGasBytes);
    if (checkDense && !dense_safe(totalBytes,err,cap)) return false;
    if (!bs_plume_ready(err,cap)) return false;
    BsPlumeResult res[BS_PLUME_MAX]={0};
    for (uint32_t pi=0;pi<sourceCount;++pi) {
        NSUInteger nextIdx=(pi+1u<sourceCount) ? srcIdx[pi+1u] : frame->count;
        if (!distill_one(frame,sources[pi],&exts[pi],srcIdx[pi],nextIdx,sourceCount,pi,hasAirBox,&fields,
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
        frame->aether.ext=res[0].uni.ext;
        if (fields.gndRad.w>0.f) {
            frame->aether.gndRad.w=fields.gndRad.w;
            memcpy(frame->aether.excl,fields.excl,sizeof(fields.excl));
        }
    }
    bool useTable=(sourceCount>1u) || (sources[0]->aux_maps.w==1.f && !coupled[0]);
    if (useTable && !publish_multi_plumes(res,sourceCount,err,cap)) return false;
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
    bool fluxOnly=(!coupled && frame->plumeCount==1u && rmode==2u);
    bool lutOnly=(!coupled && frame->plumeCount>1u && frame->steam[4]!=nil);
    for (NSUInteger k=0;k<6;++k)
        [ce setTexture:(fields || (k==5 && fluxOnly) || (k==4 && lutOnly)) ? frame->steam[k] : nil atIndex:22+k];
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
