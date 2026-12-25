// Tag 13: one point read per covered pixel. Neither the inset nor its shadow
// resamples the clip. The previous effect's result is premultiplied linear RGBA.
#import "fx_internal.h"

#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

typedef struct {
    simd_float2 center, extent;
    float radius, width, shadow, softness;
    simd_float4 border;
    simd_float2 offset;
} BsFrame;

static NSString *bs_msl_fx_frame(void) {
    static const char k_msl[] = {
#embed "shaders/fx_frame.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

bool bs_fx_frame(BsFx *fx, const float *p) {
    const NSUInteger w = fx->src.width, h = fx->src.height;
    // The stack rejects non-finite words. Bound raw records too; an empty
    // frame still writes every texel so a preceding pass cannot show through.
    BsFrame u = {};
    if (fabsf(p[1]) <= 65536 && fabsf(p[2]) <= 65536 &&
        p[3] > 0 && p[3] <= 65536 && p[4] > 0 && p[4] <= 65536) {
        u.extent = (simd_float2){p[3], p[4]} * 0.5f;
        u.center = (simd_float2){p[1], p[2]} + u.extent;
        const float limit = fminf(u.extent.x, u.extent.y);
        u.radius = fminf(fmaxf(p[5], 0), limit);
        u.width = fminf(fmaxf(p[6], 0), limit);
        u.border = simd_clamp((simd_float4){p[7], p[8], p[9], p[10]}, 0.0f, 1.0f);
        u.shadow = fminf(fmaxf(p[11], 0), 1);
        u.offset = simd_clamp((simd_float2){p[12], p[13]}, -65536.0f, 65536.0f);
        u.softness = fminf(fmaxf(p[14], 0), 512);
        if (!u.radius && (!u.width || !u.border.a) && !u.shadow &&
            p[1] <= 0 && p[2] <= 0 && p[1] + p[3] >= w && p[2] + p[4] >= h) return true;
    }
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_pass(fx, &pipeline, bs_msl_fx_frame(), @"fx_frame", &u, sizeof(u), w, h);
}
