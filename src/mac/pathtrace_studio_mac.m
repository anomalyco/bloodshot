// Direct sampling of a linked studio. The ordinary emitter CDF stays intact.
// Each private list shares a tail with set zero, including when there are no
// ordinary emitters. Zero-power flags keep their TLAS masks and no proposal.
#import "pathtrace_internal.h"
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

// Only a real Mesh3D.panel() has this area parameterization. Arbitrary
// shaped and moving swatches remain visible to the ordinary path sampler.
static bool unit_panel(const BsObject *o,const float *v,const uint32_t *ix) {
    static const uint32_t corners[]={0,1,2,2,1,3};
    if (o->span.y!=4 || o->span.w!=6 || o->closeOrigin.w!=0 ||
        memcmp(ix+o->span.z,corners,sizeof(corners))) return false;
    for (unsigned k=0;k<4;++k) {
        const float *p=v+8*(o->span.x+k);
        if (p[0]!=(k&1)-.5f || p[1]!=(k>>1)-.5f || p[2]!=0) return false;
    }
    return true;
}

bool bs_trace_studio(BsTrace *frame,const float *v,const uint32_t *ix,float power) {
    BsObject *objects=frame->objects.contents;
    const float *c=frame->camera;
    // This proposal is for finite panels and smooth static optical shells.
    // Other estimators keep their own distributions and visibility laws.
    if (frame->transforms || frame->deforming || c[BS_CAM_AIR_SIGMA_S] || c[BS_CAM_AIR_SIGMA_A] ||
        c[BS_CAM_HDRI_PROB] || c[BS_CAM_DI_CANDIDATES] || c[BS_CAM_PHOTONS] ||
        c[BS_CAM_PROBE_ITERS] || c[BS_CAM_HISTORY_COUNT]) return false;
    bool shell=false, screens=false;
    for (NSUInteger k=0;k<frame->count;++k) {
        const BsObject *o=objects+k;
        float kind=o->finish.w;
        if (kind==BS_DRAW_LENS) continue;
        if (!(o->closeY.w>=0 && o->closeY.w<=5 && floorf(o->closeY.w)==o->closeY.w)) return false;
        if (kind>0 && ((kind>BS_DRAW_DIFFUSER && kind!=BS_DRAW_SILK) || !unit_panel(o,v,ix))) return false;
        if ((kind==BS_DRAW_STUDIO_LIGHT || kind==BS_DRAW_SILK) && o->lamp.w==0.f) return false;
        if ((kind==BS_DRAW_SOFTBOX || kind==BS_DRAW_STUDIO_LIGHT || kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK) &&
            (o->cone.y>0.f || o->cone.w>0.f)) return false;
        if (kind==BS_DRAW_FOG || kind==BS_DRAW_CRYO || kind==BS_DRAW_PANE || kind==BS_DRAW_PLUME || kind==BS_DRAW_MIST || kind==BS_DRAW_CONTACT_SHADOWS ||
            o->x.w || o->lamp.z || o->closeZ.w>0 || simd_reduce_max(o->media.xyz)>0 || o->media.w>0 || o->scatter.w>0 ||
                o->cone.w==6 || o->optic.z || bs_scatter_rate(o)) return false;
        if (kind==BS_DRAW_INSTANCE &&
            (!simd_equal(o->fuzz, (simd_float4){1,1,1,0}) ||
             !simd_equal(o->surface, (simd_float4){.5f,0,1,1}) ||
             !simd_equal(o->aux_maps, (simd_float4){0,0,0,0}) ||
             !simd_equal(o->spec_tint, (simd_float4){1,1,1,1}))) return false;
        if (kind==BS_DRAW_OPTICAL_SHELL) {
            if (o->maps.y || o->finish.y || o->detail.w) return false;
            shell=true;
        } else if (o->medium.w>1) return false;
        screens|=kind==BS_DRAW_BOUNCE_CARD && simd_reduce_max(o->emit.xyz)>0 && unit_panel(o,v,ix);
    }
    if (!screens && !(shell && power>0)) return false;
    // An ordinary light's stored density already includes its normalized
    // selection probability. Express screen masses in those same units.
    float mass[6]={power>0 ? 1.f : 0.f};
    uint32_t head[6]={0};
    for (unsigned set=0;set<6;++set) {
        head[set]=head[0];
        mass[set]=mass[0];
        for (NSUInteger k=0;k<frame->count;++k) {
            BsObject *o=objects+k;
            if (o->finish.w!=BS_DRAW_BOUNCE_CARD || (unsigned)o->closeY.w!=set ||
                simd_reduce_max(o->emit.xyz)<=0 || !unit_panel(o,v,ix)) continue;
            o->ny.w=sqrtf(o->nx.w*simd_reduce_max(o->emit.xyz))/(power>0 ? power : 1.f);
            mass[set]+=o->ny.w;
            o->label.w=head[set];
            head[set]=(uint32_t)k+1;
        }
    }
    for (NSUInteger k=0;k<frame->count;++k) {
        BsObject *o=objects+k;
        if (o->finish.w>0) continue;
        unsigned set=(unsigned)o->closeY.w;
        o->label.z=head[set];
        o->nz.w=mass[set];
    }
    return true;
}
NSString *bs_trace_panel_msl(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_studio_panel.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
