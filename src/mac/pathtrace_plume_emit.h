// Included once from pathtrace_plume_mac.m (matching pathtrace_strips.h).
// Stateless plume emitter, stream-sweep, domain/budget, and light-packing helpers.
#pragma once
#import "plume_internal.h"
#include <math.h>
#include <string.h>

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

// A pitched trail can supply its own grid when the shot has unbounded
// air. Mark the crop as thermal-only; shafts and transmittance still see
// the original infinite medium. An authored air box takes precedence.
static const float ventDrag=.216f;
static void vent_domain(float *c,const BsObject *source) {
    simd_float3 d=source->base.xyz*ventDrag;
    float h=source->cone.x,r=source->medium.z;
    float side=.336f*h+9*r;
    float bottom=.58f*simd_length(d.xz)*source->finish.y+9*r;
    float top=h+3*r;
    simd_float3 center=source->origin.xyz+simd_make_float3(.58f*d.x,.5f*(top-bottom),.58f*d.z);
    simd_float3 half=simd_make_float3(side+.58f*fabsf(d.x),.5f*(top+bottom),side+.58f*fabsf(d.z));
    for (int j=0;j<3;++j) {
        c[BS_CAM_AIR_BOX_X+j]=center[j];
        c[BS_CAM_AIR_BOX_HX+j]=half[j];
    }
    c[BS_CAM_AIR_BOX_ENABLED]=-1;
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
        !isfinite(o->base.x) || !isfinite(o->base.y) || !isfinite(o->base.z) ||
        simd_reduce_min(o->base.xyz)<=0.f) {
        bs_err_set(err,cap,"Scene3D expects up to four volume exclusion boxes with positive half sizes and nonnegative feather");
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
static bool dense_safe(const BsFireBox *box,unsigned flags,unsigned anchors,char *err,size_t cap) {
    uint64_t count=(uint64_t)box->grid.x*(uint64_t)box->grid.y*(uint64_t)box->grid.z;
    bool checkpoints=!(flags&BsPlumeCoupled) || simd_reduce_max(box->grid.xyz)<=176.f;
    uint64_t bytes=count*((flags&BsPlumeFlowMap) || !checkpoints ? 576 : 420+anchors*48);
    // Refined pair 128 B, shape + skin + receivers 40 B, majorants,
    // four directional orders, fluence and multigrid scratch.
    if ((flags&BsPlumeImpact) && !(flags&(BsPlumeFlowMap|BsPlumeScaleInvariant))) bytes=count*304;
    uint64_t budget=bs_metal_device().recommendedMaxWorkingSetSize;
    if (budget && bytes>budget*3/5) {
        bs_err_set(err,cap,"Scene3D dense plume exceeds the Metal working set; reduce grid resolution or tighten the air box");
        return false;
    }
    return true;
}

// Append fluid-obstacle poses to the checkpoint key and rank the top 8 finite
// lights contributing to the plume box.
static void collect_plume_key_and_lights(const BsTrace *frame,const BsObject *objects,
                                         BsFireBox *box,NSMutableData *key) {
    float ranked[8]={0};
    for (NSUInteger j=0;j<frame->count;++j) {
        const BsObject *o=objects+j;
        if (o->finish.w==BS_DRAW_INSTANCE && o->closeX.w>0) {
            [key appendBytes:&o->x length:sizeof(simd_float4)*4];
            simd_float2 flags=simd_make_float2(o->closeX.w,o->closeOrigin.w);
            [key appendBytes:&flags length:sizeof(flags)];
            [key appendBytes:&o->span length:sizeof(o->span)];
        } else if (o->finish.w>0 && o->finish.w!=BS_DRAW_DIRECTIONAL && o->lamp.x>0) {
            // Keep the strongest contributors, not just the current winner.
            // A stroke can be brighter than a lamp for a single exposure.
            // A negative area identifies an ideal point and carries
            // its squared falloff radius instead of an aperture.
            bool point=o->finish.w==BS_DRAW_POINT_LIGHT,cone=point || o->finish.w==BS_DRAW_SPOT;
            BsFireLight src={
                .center=simd_make_float4(o->origin.xyz,point ? -o->cone.z : o->nx.w),
                .axis=simd_make_float4(o->z.xyz,cone ? o->cone.y : -1),
                .flux=simd_make_float4(o->emit.xyz*o->lamp.x,cone ? o->cone.x : -1)
            };
            simd_float3 cl=simd_clamp(o->origin.xyz,box->lo.xyz,box->lo.xyz+box->span.xyz);
            float ld2=simd_length_squared(o->origin.xyz-cl)+(point ? fmaxf(o->cone.z,0.01f) : 1.0f);
            float power=(point ? 1.0f : o->nx.w)*(0.2126f*src.flux.x+0.7152f*src.flux.y+0.0722f*src.flux.z)/ld2;
            for (int k=0;k<8 && power>0;++k) {
                if (power<=ranked[k]) continue;
                BsFireLight swap=box->lights[k];
                box->lights[k]=src; src=swap;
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
        u->micro=fields->micro;
        u->micro.w=c[BS_CAM_GPU_LIGHT_COUNT];
        bool other=u->micro.w>0 || simd_reduce_max(zen)>0;
        u->pt1Flux.z=(fields->micro.x>0 && other) ? 2 : 1;
        u->skyRad=simd_make_float4(horiz+(impact ? frame->domeUpper : frame->domeMean),dp);
        u->gndRad=simd_make_float4(zen,fields->gndRad.w);
    } else if (shutter == 0.0f) {
        // Both shutter halves of `volume` are identical; raymarch skips the second slice fetch.
        u->sunRad.w = 1.0f;
    }
}
