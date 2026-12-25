#import "fx_internal.h"
#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

typedef struct {
    simd_float4 wheel; // center, radius, feather in degrees, hue offset in sextants
    simd_float4 sat;   // lower and upper edges, feather, invert
    simd_float4 ev;    // lower and upper stops relative to 18% grey, feather, matte
    simd_float4 trim;  // saturation, linear gain, effect mix
} BsSecondary;

static NSString *bs_msl_fx_hsl_secondary(void) {
    static const char k_msl[] = {
#embed "shaders/fx_hsl_secondary.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

bool bs_fx_hsl_secondary(BsFx *fx, const float *p) {
    static const float low[] = {-3600,0,0, 0,0,0, -24,-24,0, -3600,0,-8, 0,0};
    static const float high[] = {3600,180,180, 1,1,1, 24,24,8, 3600,4,8, 1,1};
    for (unsigned i = 0; i < 14; i++) {
        if (p[1+i] < low[i] || p[1+i] > high[i] || (i >= 12 && p[1+i] != floorf(p[1+i]))) {
            bs_err_set(fx->err, fx->cap, "invalid HSL secondary parameter");
            return false;
        }
    }
    const float turn = remainderf(p[10], 360) / 60;
    if (!p[14] && !turn && p[11] == 1 && p[12] == 0) return true;
    const BsSecondary u = {
        .wheel = {remainderf(p[1], 360), p[2], p[3], turn},
        .sat = {p[4], p[5], p[6], p[13]},
        .ev = {p[7], p[8], p[9], p[14]},
        .trim = {p[11], exp2f(p[12]), fx->amount, 0}
    };
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_pass(fx, &pipeline, bs_msl_fx_hsl_secondary(), @"fx_hsl_secondary", &u, sizeof(u), fx->src.width, fx->src.height);
}
