// Included once from pathtrace_plume_distill_mac.m (matching pathtrace_strips.h).
// Stateless plume emitter, domain/budget, and light-packing helpers.
#pragma once
#import "pathtrace_plume_slots.h"
#import "media_shared.h"
#include "../gpu/color_transfer_abi.h"
#include "../gpu/pathtrace_map_abi.h"
#include <math.h>
#include <string.h>

// A pitched trail can supply its own grid when the shot has unbounded
// air. Mark the crop as thermal-only; shafts and transmittance still see
// the original infinite medium. An authored air box takes precedence.
static void vent_domain_box(const BsObject *source,simd_float3 *outCenter,simd_float3 *outHalf) {
    simd_float3 d=source->base.xyz*bs_plume_vent_drag;
    float h=source->cone.x,r=source->medium.z;
    float side=.336f*h+9*r;
    float bottom=.58f*simd_length(d.xz)*source->finish.y+9*r;
    float top=h+3*r;
    *outCenter=source->origin.xyz+simd_make_float3(.58f*d.x,.5f*(top-bottom),.58f*d.z);
    *outHalf=simd_make_float3(side+.58f*fabsf(d.x),.5f*(top+bottom),side+.58f*fabsf(d.z));
}
static void vent_domain(float *c,const BsObject *source) {
    simd_float3 center, half;
    vent_domain_box(source,&center,&half);
    for (int j=0;j<3;++j) {
        c[BS_CAM_AIR_BOX_X+j]=center[j];
        c[BS_CAM_AIR_BOX_HX+j]=half[j];
    }
    c[BS_CAM_AIR_BOX_ENABLED]=-1;
}

static bool resolve_plume_domain(const BsObject *source,const float *c,bool hasAirBox,
                                 simd_float3 *outCenter,simd_float3 *outHalf,float *outFeather) {
    if (source->aux_maps.w==1.f) {
        *outCenter=source->aux_maps.xyz;
        *outHalf=source->spec_tint.xyz;
        *outFeather=source->spec_tint.w;
        return true;
    }
    if (hasAirBox) {
        *outCenter=simd_make_float3(c[BS_CAM_AIR_BOX_X],c[BS_CAM_AIR_BOX_Y],c[BS_CAM_AIR_BOX_Z]);
        *outHalf=simd_make_float3(c[BS_CAM_AIR_BOX_HX],c[BS_CAM_AIR_BOX_HY],c[BS_CAM_AIR_BOX_HZ]);
        *outFeather=(c[BS_CAM_AIR_BOX_ENABLED]>0.f) ? c[BS_CAM_AIR_BOX_FEATHER] : 0.f;
        return false;
    }
    vent_domain_box(source,outCenter,outHalf);
    *outFeather=0.f;
    return false;
}

static float cells(float length,float scale) {
    return fmaxf(8.f,4.f*ceilf(length*scale*.25f));
}

static bool exhaust_valid(const BsObject *o) {
    return fabsf(simd_length_squared(o->base.xyz)-1.f)<=.001f &&
           fabsf(simd_length_squared(o->media.xyz)-1.f)<=.001f &&
           simd_dot(o->base.xyz,o->media.xyz)>=-.999f &&
           simd_reduce_min(o->cone.xyz)>0 && simd_reduce_min(o->scatter.xyz)>0 &&
           simd_reduce_min(o->emit.xyz)>=0 && simd_reduce_min(o->medium.xyz)>=0 &&
           o->base.w>=0 && o->base.w<=1 && o->emit.w>=0 && o->emit.w<=1 &&
           simd_reduce_min(o->fuzz)>=0 && simd_reduce_min(o->surface)>=0 &&
           o->cone.w>=0 && o->scatter.w>=0 && o->detail.y>=0 && o->lamp.y>=0;
}

// Counts and object indices occupy the unused point proxy and rest-map
// lanes in coupled mode. The actual scene buffers are shared by both passes.
static bool add_field(BsAetherUni *u,const BsObject *o,NSUInteger slot,char *err,size_t cap) {
    if (o->detail.x==BS_PLUME_EXHAUST) {
        if (u->micro.x>=BS_EXHAUST_MAX || !exhaust_valid(o)) {
            bs_err_set(err,cap,"Scene3D expects up to four exhausts with unit axes, positive dimensions and valid optics");
            return false;
        }
        u->pt0Pos[(unsigned)u->micro.x]=(float)slot;
        u->micro.x+=1;
        if (simd_any(o->origin.xyz!=o->closeOrigin.xyz) || simd_any(o->base.xyz!=o->media.xyz) ||
            simd_any(o->emit.xyz!=o->medium.xyz) || simd_any(o->cone!=o->scatter) ||
            o->base.w!=o->emit.w || o->detail.y!=o->lamp.y || simd_any(o->fuzz!=o->surface) ||
            (o->fuzz.w>0 && o->detail.w!=o->media.w) ||
            ((o->detail.y || o->lamp.y) && (o->detail.w!=o->media.w || o->optic.w!=o->lamp.x)))
            u->pt1Flux.y=2.f;
        // One radiometric unit for all half grids, undone on readback.
        float j=simd_reduce_max(simd_max(o->emit.xyz,o->medium.xyz));
        j=fmaxf(j,simd_reduce_max(simd_max(o->fuzz.xyz,o->surface.xyz)));
        float span=simd_reduce_max(simd_max(o->cone.xyz,o->scatter.xyz));
        u->pt1Flux.x=fmaxf(u->pt1Flux.x,j*span/512.f);
    } else {
        if (u->micro.y>=BS_STEAM_BOX_MAX || simd_reduce_min(o->base.xyz)<=0 || o->cone.x<0 || o->cone.y<0) {
            bs_err_set(err,cap,"Scene3D expects up to eight steam boxes with positive half sizes and nonnegative extinction");
            return false;
        }
        unsigned i=(unsigned)u->micro.y;
        if (i<4) u->pt0Flux[i]=(float)slot;
        else u->pt1Pos[i-4]=(float)slot;
        u->micro.y+=1;
    }
    return true;
}

static bool add_exclude_box(BsAetherUni *u,const BsObject *o,char *err,size_t cap) {
    unsigned idx=(unsigned)u->gndRad.w;
    if (idx>=BS_EXCLUDE_BOX_MAX || !isfinite(o->cone.x) || o->cone.x<0.f ||
        (o->cone.y!=0.f && o->cone.y!=1.f) ||
        !isfinite(o->fuzz.x) || !isfinite(o->fuzz.y) || !isfinite(o->fuzz.z) ||
        !isfinite(o->surface.x) || !isfinite(o->surface.y) || !isfinite(o->surface.z) ||
        !isfinite(o->base.x) || !isfinite(o->base.y) || !isfinite(o->base.z) ||
        simd_reduce_min(o->base.xyz)<=0.f) {
        bs_err_set(err,cap,"Scene3D expects up to 16 volume exclusion boxes with positive half sizes and nonnegative feather");
        return false;
    }
    simd_float3 cx=o->x.xyz, cy=o->y.xyz, cz=o->z.xyz;
    float sx=simd_length(cx), sy=simd_length(cy), sz=simd_length(cz);
    if (!(sx>1e-8f && sy>1e-8f && sz>1e-8f)) {
        bs_err_set(err,cap,"Scene3D volume exclusion box pose must be invertible");
        return false;
    }
    simd_float3x3 R={ .columns={ cx/sx, cy/sy, cz/sz } };
    if (fabsf(simd_determinant(R))<1e-6f) {
        bs_err_set(err,cap,"Scene3D volume exclusion box pose must be invertible");
        return false;
    }
    simd_float3x3 invR=simd_inverse(R);
    // Rows of invR map (p - center) into world-scaled local box coordinates so
    // feather stays in world units even for rotated or scaled poses.
    simd_float3 r0=simd_make_float3(invR.columns[0].x,invR.columns[1].x,invR.columns[2].x);
    simd_float3 r1=simd_make_float3(invR.columns[0].y,invR.columns[1].y,invR.columns[2].y);
    simd_float3 r2=simd_make_float3(invR.columns[0].z,invR.columns[1].z,invR.columns[2].z);
    simd_float3 ctr=o->origin.xyz;
    unsigned b=idx*4u;
    u->excl[b+0]=simd_make_float4(r0,-simd_dot(r0,ctr));
    u->excl[b+1]=simd_make_float4(r1,-simd_dot(r1,ctr));
    u->excl[b+2]=simd_make_float4(r2,-simd_dot(r2,ctr));
    u->excl[b+3]=simd_make_float4(o->base.x*sx,o->base.y*sy,o->base.z*sz,o->cone.x);
    u->gndRad.w=(float)(idx+1u);
    return true;
}

// Fine shutter texture alone costs 128 B per simulation cell. Budget both
// states, scratch, maps, multigrid levels and possible seek checkpoints
// before allocating any one of them. The longest edge rounds up to four.
static inline bool bs_plume_wants_ae36(unsigned sflags,unsigned rmode,bool coupled,float curlDetail) {
    const unsigned need36=BsPlumeFlowMap|BsPlumeWorleyCauli|BsPlumeScaleInvariant;
    return !coupled && !(sflags&BsPlumeImpact) && rmode==2u && (sflags&need36)==need36 && curlDetail>0.55f;
}

static uint64_t plume_vram_bytes(simd_float3 grid,unsigned flags,unsigned anchors,bool retainAe36) {
    uint64_t count=(uint64_t)grid.x*(uint64_t)grid.y*(uint64_t)grid.z;
    bool checkpoints=!(flags&BsPlumeCoupled) || simd_reduce_max(grid)<=176.f;
    uint64_t perCell=((flags&BsPlumeFlowMap) || !checkpoints) ? 576u : (420u+anchors*48u);
    // Refined pair 128 B, shape + skin + receivers 40 B, majorants,
    // four directional orders, fluence and multigrid scratch.
    if ((flags&BsPlumeImpact) && !(flags&(BsPlumeFlowMap|BsPlumeScaleInvariant))) perCell=304u;
    // Multi-plume ae36 retains up to four coarse RGBA16F rest maps (32 B/cell).
    if (retainAe36) perCell+=32u;
    return (count>UINT64_MAX/perCell) ? UINT64_MAX : count*perCell;
}

static bool dense_safe(uint64_t totalBytes,char *err,size_t cap) {
    uint64_t budget=bs_metal_device().recommendedMaxWorkingSetSize;
    if (budget && totalBytes>budget*3/5) {
        bs_err_set(err,cap,"Scene3D dense plume exceeds the Metal working set; reduce grid resolution or tighten the air box");
        return false;
    }
    return true;
}

// Per-plume HDR emission scale so RGBA16F (max 65504) never clips ultra-bright
// fire cores above radiance ~1000, while leaving ordinary plumes bit-identical (1.0).
static inline float bs_plume_em_scale(const BsObject *source,unsigned sflags,bool coupled) {
    if (coupled || (sflags & BsPlumeSteamOnly)) return 1.0f;
    float peak=simd_reduce_max(source->emit.xyz);
    return peak>1000.0f ? (peak/1000.0f) : 1.0f;
}

// The plume treats a panel as one finite source. Cache its colour under the
// canvas lock by map generation and index, independent of UV address mode.
static simd_float3 plume_screen_mean(float binding) {
    static struct { uint64_t gen; simd_float3 rgb; } cache[BS_MAP_MAX_COUNT];
    uint32_t index=(uint32_t)binding & BS_MAP_BIND_MASK;
    const uint32_t *record=bs_map_record((float)index);
    if (!record || (record[0] & (BS_MAP_FLAGS_MASK ^ BS_MAP_HDR16_BIT))) return simd_make_float3(0,0,0);
    uint64_t gen=bs_maps_gen();
    if (cache[index-1].gen==gen) return cache[index-1].rgb;
    size_t w=record[0]&BS_MAP_WIDTH_MASK,h=record[1];
    simd_double3 sum=simd_make_double3(0,0,0);
    if (record[0]&BS_MAP_HDR16_BIT) {
        const _Float16 *p=(const _Float16 *)(record+2);
        for (size_t i=0;i<w*h;i++,p+=4) sum+=simd_make_double3(p[0],p[1],p[2]);
    } else {
        uint8_t *decoded=NULL;
        const uint8_t *p=(const uint8_t *)(record+2);
        if (!w) {
            decoded=bs_image_decode_embedded(p,h,&w,&h);
            if (!decoded) return simd_make_float3(0,0,0);
            p=decoded;
        }
        float linear[256];
        for (unsigned i=0;i<256;i++) linear[i]=bs_srgb_to_lin(i/255.f);
        for (size_t i=0;i<w*h;i++,p+=4)
            sum+=simd_make_double3(linear[p[0]],linear[p[1]],linear[p[2]]);
        free(decoded);
    }
    cache[index-1].gen=gen;
    sum/=(double)(w*h);
    cache[index-1].rgb=simd_make_float3(sum.x,sum.y,sum.z);
    return cache[index-1].rgb;
}

// Append fluid-obstacle poses and solid VolumeExcludeBox records to the checkpoint
// key, collect moving solid OBBs, and rank the top 8 finite lights.
static void collect_plume_key_and_lights(const BsTrace *frame,const BsObject *objects,
                                         BsFireBox *box,float age,float shutter,
                                         BsMovingObbSet *moving,uint8_t lightIgnore[8],
                                         uint32_t lightObj[8],NSMutableData *key) {
    memset(moving,0,sizeof(*moving));
    memset(lightIgnore,0,8);
    memset(lightObj,0,sizeof(uint32_t)*8);
    float ranked[8]={0};
    for (NSUInteger j=0;j<frame->count;++j) {
        const BsObject *o=objects+j;
        if (o->finish.w==BS_DRAW_PLUME && o->detail.x==BS_PLUME_EXCLUDE_BOX && o->cone.y>0.5f) {
            [key appendBytes:&o->x length:sizeof(simd_float4)*4];
            [key appendBytes:&o->base length:sizeof(simd_float4)];
            bool isMov=(simd_length_squared(o->fuzz.xyz)>0.f || simd_length_squared(o->surface.xyz)>0.f);
            if (isMov && moving->meta.x<BS_EXCLUDE_BOX_MAX) {
                simd_float3 cx=o->x.xyz, cy=o->y.xyz, cz=o->z.xyz;
                float sx=simd_length(cx), sy=simd_length(cy), sz=simd_length(cz);
                simd_float3x3 R={ .columns={ cx/sx, cy/sy, cz/sz } };
                simd_float3x3 invR=simd_inverse(R);
                BsMovingObb mb={
                    .r0=simd_make_float4(invR.columns[0].x,invR.columns[1].x,invR.columns[2].x,0.f),
                    .r1=simd_make_float4(invR.columns[0].y,invR.columns[1].y,invR.columns[2].y,0.f),
                    .r2=simd_make_float4(invR.columns[0].z,invR.columns[1].z,invR.columns[2].z,0.f),
                    .center=simd_make_float4(o->origin.xyz,fmaxf(0.f,age)),
                    .halfExt=simd_make_float4(o->base.x*sx,o->base.y*sy,o->base.z*sz,0.f),
                    .vel=simd_make_float4(o->fuzz.xyz,0.f),
                    .omega=simd_make_float4(o->surface.xyz,0.f),
                };
                moving->box[moving->meta.x++]=mb;
                float tRef=mb.center.w;
                [key appendBytes:&mb.vel length:sizeof(simd_float4)*2];
                [key appendBytes:&tRef length:sizeof(tRef)];
            }
        } else if (o->finish.w==BS_DRAW_INSTANCE && o->closeX.w>0) {
            [key appendBytes:&o->x length:sizeof(simd_float4)*4];
            simd_float2 flags=simd_make_float2(o->closeX.w,o->closeOrigin.w);
            [key appendBytes:&flags length:sizeof(flags)];
            [key appendBytes:&o->span length:sizeof(o->span)];
            if (o->closeOrigin.w>0 || (o->span.y&BsTwoPoses)) {
                [key appendBytes:&o->closeX length:sizeof(simd_float4)*4];
                [key appendBytes:&shutter length:sizeof(float)];
            }
        } else if (o->finish.w>0 && o->finish.w!=BS_DRAW_DIRECTIONAL && o->lamp.x>0) {
            // Keep the strongest contributors, not just the current winner.
            // A stroke can be brighter than a lamp for a single exposure.
            // A negative area identifies an ideal point and carries
            // its squared falloff radius instead of an aperture.
            bool point=o->finish.w==BS_DRAW_POINT_LIGHT,cone=point || o->finish.w==BS_DRAW_SPOT;
            bool oneSided=o->finish.w==BS_DRAW_STUDIO_LIGHT && o->cone.x>0;
            simd_float3 emit=o->emit.xyz*o->lamp.x;
            if (o->finish.w==BS_DRAW_SOFTBOX && o->pbr.y>0.f) emit*=plume_screen_mean(o->pbr.y);
            // Mean of the separable cos^2(pi*u)*cos^2(pi*v) window over [-0.5, 0.5]^2.
            if (o->finish.w==BS_DRAW_DIFFUSER || o->finish.w==BS_DRAW_SILK) emit*=0.25f;
            BsFireLight src={
                // Floor point-light softening2 to a normal float so 0, -0, or FTZ subnormals
                // never negate to -0.0f and hit the center.w == 0 end-of-list sentinel.
                .center=simd_make_float4(o->origin.xyz,point ? -fmaxf(o->cone.z,1e-12f) : o->nx.w),
                // axis.w = -2 marks a one-sided studio panel (area > 0) within the 48-byte
                // BsFireLight ABI, avoiding smoothstep(0, 0, mu) and point-light collisions.
                .axis=simd_make_float4(o->z.xyz,cone ? o->cone.y : (oneSided ? -2.f : -1.f)),
                .flux=simd_make_float4(emit,cone ? o->cone.x : -1)
            };
            simd_float3 cl=simd_clamp(o->origin.xyz,box->lo.xyz,box->lo.xyz+box->span.xyz);
            float ld2=simd_length_squared(o->origin.xyz-cl)+(point ? fmaxf(o->cone.z,0.01f) : 1.0f);
            float power=(point ? 1.0f : o->nx.w)*(0.2126f*src.flux.x+0.7152f*src.flux.y+0.0722f*src.flux.z)/ld2;
            if (o->finish.w==BS_DRAW_SPOT && o->lamp.y>0.f) power*=sqrtf(bs_spot_gobo_mean(o->lamp.y,NULL));
            // Match lamp_ignore() in pathtrace_msl_common.metal.inc.
            bool hasIgn=point || o->finish.w==BS_DRAW_SOFTBOX || o->finish.w==BS_DRAW_STUDIO_LIGHT ||
                        o->finish.w==BS_DRAW_DIFFUSER || o->finish.w==BS_DRAW_SILK;
            uint8_t ign=hasIgn ? (uint8_t)((uint32_t)o->cone.w & 255u) : 0u;
            uint32_t objIdx=(uint32_t)j;
            for (int k=0;k<8 && power>0;++k) {
                if (power<=ranked[k]) continue;
                BsFireLight swap=box->lights[k];
                box->lights[k]=src; src=swap;
                uint8_t swapIgn=lightIgnore[k];
                lightIgnore[k]=ign; ign=swapIgn;
                uint32_t swapObj=lightObj[k];
                lightObj[k]=objIdx; objIdx=swapObj;
                float weaker=ranked[k];
                ranked[k]=power; power=weaker;
            }
        }
    }
}

// Populate BsAetherUni including directional sun (which legacy box.lights[8]
// skipped) and top 2 point lights, plus coupled exhaust/steam/impact fields.
static void fill_aether_uni(BsAetherUni *u,const BsTrace *frame,const BsObject *source,
                            const BsFireBox *box,const BsAetherUni *fields,
                            unsigned sflags,unsigned rmode,bool coupled) {
    const float *c=frame->camera;
    const BsObject *objects=frame->objects.contents;
    float age=source->cone.y, shutter=source->optic.y;
    float curlDetail=source->scatter.z, dropletUm=source->scatter.w;
    bool impact=(sflags & BsPlumeImpact)!=0;
    memset(u, 0, sizeof(*u));
    u->ext = box->ext;
    u->mode = simd_make_float4((float)rmode, (float)sflags, (float)BsAetherMaxBounces, 1.0f);
    u->albedo = source->media;
    u->optics = simd_make_float4(dropletUm, curlDetail, fmaxf(source->cone.z, 1.0f), age);
    simd_float3 horiz = simd_make_float3(fmaxf(c[BS_CAM_SKY_R], 0.0f), fmaxf(c[BS_CAM_SKY_G], 0.0f), fmaxf(c[BS_CAM_SKY_B], 0.0f));
    simd_float3 zen = simd_make_float3(fmaxf(c[BS_CAM_ZENITH_R], 0.0f), fmaxf(c[BS_CAM_ZENITH_G], 0.0f), fmaxf(c[BS_CAM_ZENITH_B], 0.0f));
    float dp = fmaxf(c[BS_CAM_DOME_POWER], 0.0f);
    // sky_radiance (H + Z * max(y,0)^p) and env_miss (HDRI/procedural dome) are additive;
    // domeUpper is already the upper-hemisphere solid-angle mean scaled by HDRI strength (0 when off).
    simd_float3 sky = horiz + zen * (1.0f / (dp + 1.0f)) + frame->domeUpper;
    simd_float3 sunR = simd_make_float3(0.0f, 0.0f, 0.0f);
    float sunY = 0.0f;
    float ptRank[2] = { 0.0f, 0.0f };
    simd_float3 bLo = box->lo.xyz, bHi = box->lo.xyz + box->span.xyz;
    for (NSUInteger j=0; j<frame->count; ++j) {
        const BsObject *o = objects + j;
        if (o->finish.w == BS_DRAW_DIRECTIONAL && o->lamp.x > 0 && u->sunDir.w == 0.0f) {
            simd_float3 sd = -o->z.xyz;
            float sl = simd_length(sd);
            if (sl > 1e-6f) sd /= sl;
            float gain = o->lamp.x * (2.0f / (1.0f + o->cone.x));
            sunR = o->emit.xyz * gain; sunY = fmaxf(sd.y, 0.0f);
            u->sunDir = simd_make_float4(sd, 1.0f);
            u->sunRad = simd_make_float4(sunR, 0.0f);
        } else if (o->finish.w == BS_DRAW_POINT_LIGHT && o->lamp.x > 0) {
            simd_float3 fl = o->emit.xyz * o->lamp.x;
            simd_float3 cl = simd_clamp(o->origin.xyz, bLo, bHi);
            float d2 = simd_length_squared(o->origin.xyz - cl);
            float soft = fmaxf(o->cone.z, 0.01f);
            float pw = (0.2126f * fl.x + 0.7152f * fl.y + 0.0722f * fl.z) / (d2 + soft);
            if (pw > ptRank[0]) {
                ptRank[1] = ptRank[0];
                u->pt1Pos = u->pt0Pos;
                u->pt1Flux = u->pt0Flux;
                ptRank[0] = pw;
                u->pt0Pos = simd_make_float4(o->origin.xyz, soft);
                u->pt0Flux = simd_make_float4(fl, 0.0f);
            } else if (pw > ptRank[1]) {
                ptRank[1] = pw;
                u->pt1Pos = simd_make_float4(o->origin.xyz, soft);
                u->pt1Flux = simd_make_float4(fl, 0.0f);
            }
        }
    }
    u->skyRad = simd_make_float4(sky, 0.0f);
    simd_float3 gndIrr = horiz + zen * (2.0f / (dp + 2.0f)) + frame->domeUpper + sunR * (sunY / 3.14159265f);
    u->gndRad = simd_make_float4(gndIrr * source->fuzz.xyz, fields->gndRad.w);
    if (fields->gndRad.w > 0.0f) memcpy(u->excl, fields->excl, sizeof(u->excl));
    if (coupled) {
        u->mode.z=BsReferenceBounces;
        u->optics.x=dropletUm;
        if (sflags & BsPlumeVapor) {
            u->albedo=simd_make_float4(.998f,.998f,.998f,source->media.w ? source->media.w : .83f);
        }
        u->pt0Pos=fields->pt0Pos; u->pt0Flux=fields->pt0Flux;
        u->pt1Pos=fields->pt1Pos; u->pt1Flux=fields->pt1Flux;
        if (shutter>0 && !fields->micro.y) {
            u->pt1Flux.y=2;
            u->pt1Flux.w=1; // separate opening and closing densities
        }
        // D3 excludes steam boxes. Use their two index vectors for
        // the outgoing direction of the phase-resolved radiance cache.
        if (impact) {
            u->pt0Flux=simd_make_float4(c[BS_CAM_EYE_X],c[BS_CAM_EYE_Y],c[BS_CAM_EYE_Z],0);
            u->pt1Pos=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ?
                simd_make_float4(c[BS_CAM_CLOSE_EYE_X],c[BS_CAM_CLOSE_EYE_Y],c[BS_CAM_CLOSE_EYE_Z],0) : u->pt0Flux;
        }
        float lightCount=isfinite(c[BS_CAM_GPU_LIGHT_COUNT]) ? c[BS_CAM_GPU_LIGHT_COUNT] : 0.f;
        u->micro=simd_make_float4(
            fmaxf(0.f,fminf(fields->micro.x,(float)BS_EXHAUST_MAX)),
            fmaxf(0.f,fminf(fields->micro.y,(float)BS_STEAM_BOX_MAX)),
            0.f,
            fmaxf(0.f,fminf(lightCount,(float)frame->count)));
        bool other=u->micro.w>0 || simd_reduce_max(zen)>0;
        u->pt1Flux.z=(fields->micro.x>0 && other) ? 2 : 1;
        u->skyRad=simd_make_float4(horiz+(impact ? frame->domeUpper : frame->domeMean),dp);
        u->gndRad=simd_make_float4(zen,fields->gndRad.w);
    } else {
        u->pt0Flux.w = (box->sky.w > 1.0f) ? box->sky.w : 1.0f;
        u->pt1Flux.w = source->surface.z;
        if (shutter == 0.0f) {
            // Both shutter halves of `volume` are identical; raymarch skips the second slice fetch.
            u->sunRad.w = 1.0f;
        }
    }
}

static bool validate_plume(const BsObject *source,const BsAetherUni *fields,bool attached,
                           bool hasAirBox,unsigned *outFlags,unsigned *outMode,bool *outCoupled,
                           char *err,size_t cap) {
    float age=source->cone.y, shutter=source->optic.y, resolution=source->detail.x;
    float pitch=source->finish.y;
    if (pitch<0 || pitch>1 || (pitch>0 && simd_length_squared(source->base.xz)<1e-8f)) {
        bs_err_set(err,cap,"Scene3D vent needs drop/run in 0-1 and a horizontal launch velocity");
        return false;
    }
    float rawFlags=source->scatter.x, rawMode=source->scatter.y;
    float curlDetail=source->scatter.z, dropletUm=source->scatter.w;
    if (!isfinite(rawFlags) || floorf(rawFlags)!=rawFlags || rawFlags<0.f || rawFlags>(float)BS_PLUME_SOLVER_MASK) {
        bs_err_set(err,cap,"Scene3D plume solver flags contain unknown bits");
        return false;
    }
    if (!isfinite(rawMode) || floorf(rawMode)!=rawMode || rawMode<0.f || rawMode>(float)BS_PLUME_RENDER_MAX) {
        bs_err_set(err,cap,"Scene3D plume render mode out of range");
        return false;
    }
    unsigned sflags=(unsigned)rawFlags, rmode=(unsigned)rawMode;
    bool impact=(sflags & BsPlumeImpact)!=0;
    if (impact && (!(sflags & BsPlumeVapor) || fields->micro.y || !isfinite(age) || age<0 ||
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
    if (!isfinite(curlDetail) || curlDetail<0.f || curlDetail>3.f ||
        (curlDetail>0.f && !(sflags & (BS_PLUME_WORLEY_CAULI | BS_PLUME_WAVELET_TURB)))) {
        bs_err_set(err,cap,"Scene3D plume curl_detail must be in [0, 3] and requires solver.worley_cauli or solver.wavelet_turb");
        return false;
    }
    if (rmode==BS_PLUME_RENDER_LEGACY && (sflags & (BS_PLUME_WORLEY_CAULI | BS_PLUME_WAVELET_TURB | BS_PLUME_STEAM_ONLY))) {
        bs_err_set(err,cap,"Scene3D plume worley_cauli, wavelet_turb and steam_only require a non-legacy render mode");
        return false;
    }
    float settle=source->fuzz.w, expand=source->surface.x, tempK=source->surface.y;
    if (!isfinite(settle) || settle<0.f || settle>20.f) {
        bs_err_set(err,cap,"Scene3D plume settling_speed must be in [0, 20]");
        return false;
    }
    if (!isfinite(expand) || expand<0.f || expand>4.f) {
        bs_err_set(err,cap,"Scene3D plume expansion must be in [0, 4]");
        return false;
    }
    if (!isfinite(tempK) || (tempK!=0.f && (tempK<1200.f || tempK>8000.f))) {
        bs_err_set(err,cap,"Scene3D plume flame_temp_k must be 0 or in [1200, 8000]");
        return false;
    }
    float chemi=source->surface.z;
    if (!isfinite(chemi) || chemi<0.f) {
        bs_err_set(err,cap,"Scene3D plume chemiluminescence must be finite and >= 0");
        return false;
    }
    float visc=source->surface.w;
    if (!isfinite(visc) || visc<0.f) {
        bs_err_set(err,cap,"Scene3D plume viscosity must be finite and >= 0");
        return false;
    }
    if (!isfinite(dropletUm) || (dropletUm!=0.f && (dropletUm<2.f || dropletUm>200.f))) {
        bs_err_set(err,cap,"Scene3D plume droplet_um must be 0 or in [2, 200]");
        return false;
    }
    if (!isfinite(source->media.x) || !isfinite(source->media.y) || !isfinite(source->media.z) || !isfinite(source->media.w) ||
        simd_reduce_min(source->media.xyz)<0.f || simd_reduce_max(source->media.xyz)>0.999f ||
        source->media.w<-0.95f || source->media.w>0.95f) {
        bs_err_set(err,cap,"Scene3D plume albedo must be in [0, 0.999] and anisotropy in [-0.95, 0.95]");
        return false;
    }
    if (!isfinite(source->fuzz.x) || !isfinite(source->fuzz.y) || !isfinite(source->fuzz.z) ||
        simd_reduce_min(source->fuzz.xyz)<0.f || simd_reduce_max(source->fuzz.xyz)>1.f) {
        bs_err_set(err,cap,"Scene3D plume ground_albedo must be in [0, 1]");
        return false;
    }
    float bEn=source->aux_maps.w;
    if (!isfinite(bEn) || (bEn!=0.f && bEn!=1.f)) {
        bs_err_set(err,cap,"Scene3D plume bounds enabled tag must be 0 or 1");
        return false;
    }
    bool hasOwnBox=(bEn==1.f);
    if (hasOwnBox) {
        simd_float3 bc=source->aux_maps.xyz, bh=source->spec_tint.xyz;
        float bf=source->spec_tint.w;
        if (!isfinite(bc.x) || !isfinite(bc.y) || !isfinite(bc.z) ||
            !isfinite(bh.x) || !isfinite(bh.y) || !isfinite(bh.z) ||
            bh.x<=0.f || bh.y<=0.f || bh.z<=0.f ||
            !isfinite(2.f*bh.x) || !isfinite(2.f*bh.y) || !isfinite(2.f*bh.z) ||
            !isfinite(bf) || bf<0.f || bf>1.f) {
            bs_err_set(err,cap,"Scene3D plume bounds require finite center, positive finite half_size and feather in [0, 1]");
            return false;
        }
    }
    float maxRes=(rmode!=BS_PLUME_RENDER_LEGACY) ? 485.f : 176.f;
    bool bounded=hasAirBox || hasOwnBox || pitch>0;
    bool velOk=isfinite(source->base.x) && isfinite(source->base.y) && isfinite(source->base.z) &&
        (source->base.x!=0.f || source->base.y!=0.f || source->base.z!=0.f);
    if (!bounded || source->x.x<=0 || source->cone.x<=0 || source->cone.z<0 ||
        source->optic.w<0 || source->optic.w>9 || !velOk || resolution<24 || resolution>maxRes || age+shutter>240) {
        bs_err_set(err,cap,
            "Scene3D plume needs a box, positive radius and height, finite nonzero velocity, burst 0–9, "
            "24–176 legacy / 24–485 Metal AetherVol cells and age at most 240 s");
        return false;
    }
    *outFlags=sflags; *outMode=rmode; *outCoupled=coupled;
    return true;
}

