// Tag 16: a single ordered, project-frame-locked grain pass over linear premultiplied RGBA.
#import "fx_internal.h"
#include <math.h>

#pragma GCC visibility push(hidden)

typedef struct {
    float y, c, inv_size, fine, coarse, shadow, highlight, response;
    uint32_t seed;
} BsGrain;

static NSString *bs_msl_fx_film_grain(void) {
    static const char k_msl[] = {
#embed "shaders/fx_film_grain.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static uint32_t grain_word(const float *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 16);
}

bool bs_fx_film_grain(BsFx *fx, const float *p) {
    // Reject malformed raw records as well as non-finite words caught by bs_fx_set.
    for (int i = 1; i <= 12; i++) {
        const float limit = i >= 9 ? 65535 : i == 4 ? 4 : i == 2 || i == 3 ? 0.08f : 1;
        if (p[i] < (i == 4 ? 0.6f : 0) || p[i] > limit || (i >= 9 && floorf(p[i]) != p[i])) {
            bs_err_set(fx->err, fx->cap, "invalid film grain parameters");
            return false;
        }
    }
    if (p[1] == 0 || (p[2] == 0 && p[3] == 0)) return true;
    const BsGrain u = {
        .y = p[1] * p[2], .c = p[1] * p[3], .inv_size = 1 / p[4],
        .fine = sqrtf(1 - p[5]), .coarse = sqrtf(p[5]),
        .shadow = p[6], .highlight = p[7], .response = p[8],
        .seed = grain_word(p+9) ^ grain_word(p+11)
    };
    static id<MTLComputePipelineState> pipeline;
    static NSString *source;
    if (!source) source = [bs_metal_msl_common() stringByAppendingString:bs_msl_fx_film_grain()];
    return bs_fx_pass(fx, &pipeline, source, @"fx_film_grain", &u, sizeof(u), fx->src.width, fx->src.height);
}
