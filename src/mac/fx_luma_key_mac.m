// Measure straight luminance so translucent edges key like their opaque centres.
// Apply the retained fraction to all four premultiplied channels exactly once.
#import "fx_internal.h"

#include <math.h>

#pragma GCC visibility push(hidden)

static NSString *bs_msl_fx_luma_key(void) {
    static const char k_msl[] = {
#embed "shaders/fx_luma_key.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

bool bs_fx_luma_key(BsFx *fx, const float *p) {
    if (p[4] <= 0 && !p[5]) return true;
    float u[5];
    for (int i = 0; i < 5; i++)
        u[i] = fminf(fmaxf(p[i + 1], 0), 1);
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_pass(fx, &pipeline, bs_msl_fx_luma_key(), @"fx_luma_key", u, sizeof(u), fx->src.width, fx->src.height);
}
