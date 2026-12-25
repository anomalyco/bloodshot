// One pass over linear premultiplied pixels. Chromaticity cancels the original alpha;
// the hue projection and its luma compensation are both linear in premultiplied RGB.
#import "fx_internal.h"

#include <simd/simd.h>

#pragma GCC visibility push(hidden)

typedef struct {
    simd_float3 screen, axis, side;
    float tolerance, feather, spill, strength;
    uint32_t matte;
} BsChromaKey;

static NSString *bs_msl_fx_chroma_key(void) {
    static const char k_msl[] = {
#embed "shaders/fx_chroma_key.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

bool bs_fx_chroma_key(BsFx *fx, const float *p) {
    if (p[7] <= 0 && !p[8]) return true;
    const simd_float3 rgb = simd_clamp((simd_float3){p[1], p[2], p[3]}, 0.0f, 1.0f);
    const float sum = simd_reduce_add(rgb);
    const simd_float3 screen = (rgb - rgb.yzx) / fmaxf(sum, 1.0f / 255.0f);
    // Orthonormal hue basis in the plane perpendicular to grey. Scale the transverse
    // direction by cot(60 degrees) so the correction fades to zero at either edge.
    const simd_float3 centred = screen - screen.zxy; // proportional to RGB minus its mean
    const float length = simd_length(centred);
    const simd_float3 axis = length > 1e-6f ? centred / length : (simd_float3){0, 0, 0};
    const simd_float4 controls = simd_clamp((simd_float4){p[4], p[5], p[6], p[7]}, 0.0f, 1.0f);
    const BsChromaKey u = {
        .screen = screen, .axis = axis, .side = (axis.yzx - axis.zxy) / 3.0f,
        .tolerance = controls.x, .feather = controls.y, .spill = controls.z * controls.w,
        .strength = controls.w, .matte = p[8] != 0
    };
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_pass(fx, &pipeline, bs_msl_fx_chroma_key(), @"fx_chroma_key", &u, sizeof(u), fx->src.width, fx->src.height);
}
