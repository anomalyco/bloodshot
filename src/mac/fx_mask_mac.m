// Tag 11: signed distances in layer output pixels. One full-size pass, no history.
#import "fx_internal.h"

#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

typedef struct {
    simd_float2 center, radius, turn, feather;
    float corner, expansion, opacity;
    uint32_t box, invert;
} BsMask;

static NSString *bs_msl_fx_mask(void) {
    static const char k_msl[] = {
#embed "shaders/fx_mask.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// bs_fx_set rejects non-finite records. Bound raw parameters like the typed builder.
static float mask_px(float v, float lo) {
    return fminf(fmaxf(v, lo), 65536.0f);
}

bool bs_fx_mask(BsFx *fx, const float *p) {
    const double angle = remainder((double)p[6], 360.0) * (M_PI / 180.0);
    const simd_float2 r = { mask_px(p[4], 0), mask_px(p[5], 0) };
    const BsMask u = {
        .center = { mask_px(p[2], -65536), mask_px(p[3], -65536) },
        .radius = r,
        .turn = { (float)cos(angle), (float)sin(angle) },
        .feather = { mask_px(p[9], 0.5f), mask_px(p[10], 0.5f) },
        .corner = fminf(fmaxf(p[7], 0), fminf(r.x, r.y)),
        .expansion = mask_px(p[8], -65536),
        .opacity = fminf(fmaxf(p[12], 0), 1),
        .box = p[1] != 0, .invert = p[11] != 0
    };
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_pass(fx, &pipeline, bs_msl_fx_mask(), @"fx_mask", &u, sizeof(u), fx->src.width, fx->src.height);
}
