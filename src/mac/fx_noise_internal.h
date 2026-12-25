// Shared tag 6/7 wire prefix (NoiseField.pack), and the value-only specialization
// of bloodshot.Noise.fractal3. One cell in each direction per octave, no noise texture.
#ifndef BLOODSHOT_FX_NOISE_INTERNAL_H
#define BLOODSHOT_FX_NOISE_INTERNAL_H

#import "fx_internal.h"
#include <math.h>

typedef struct {
    float inv_x, inv_y, evolution;
    uint32_t seed, octaves;
    float x, y;
    uint32_t transparent;
} BsFxNoise;

static inline BsFxNoise bs_fx_noise_params(const float *p) {
    // The stack rejects non-finite records. Bound raw finite inputs too, before
    // integer conversion, even if the caller bypassed the typed Blood builders.
    const uint32_t lo = (uint32_t)fminf(fmaxf(p[4], 0), 65535);
    const uint32_t hi = (uint32_t)fminf(fmaxf(p[5], 0), 65535);
    return (BsFxNoise){
        .inv_x = 1.0f / fminf(fmaxf(p[1], 1), 65536),
        .inv_y = 1.0f / fminf(fmaxf(p[2], 1), 65536),
        .evolution = fminf(fmaxf(p[3], -65536), 65536),
        .seed = lo | (hi << 16),
        .octaves = (uint32_t)fminf(fmaxf(p[6], 0), 8)
    };
}

// Constructed once on first use under the stack's pipeline lock. bs_pcg is
// the exact RXS-M-XS permutation documented in src/noise/noise.blood.
static inline NSString *bs_fx_noise_source(NSString *kernel) {
    static NSString *const field = @
    "struct Field { float inv_x, inv_y, evolution; uint seed, octaves; float x, y; uint transparent; };\n"
    "inline float knot(uint seed, uint h) {\n"
    "    return float(bs_pcg(seed ^ h) >> 8u) * 0x1p-23f - 1.0f;\n"
    "}\n"
    "inline float plane(uint seed, uint h, float2 t) {\n"
    "    uint next = h + 0x85ebca77u;\n"
    "    float a = mix(knot(seed,h), knot(seed,h + 0x9e3779b1u), t.x);\n"
    "    float b = mix(knot(seed,next), knot(seed,next + 0x9e3779b1u), t.x);\n"
    "    return mix(a,b,t.y);\n"
    "}\n"
    "inline float fbm(float2 pixel, constant Field &u, uint seed) {\n"
    "    float3 p = float3(pixel * float2(u.inv_x, u.inv_y), u.evolution);\n"
    "    float sum = 0, weight = 0, amp = 1;\n"
    "    for (uint i = 0; i < u.octaves; ++i) {\n"
    "        float3 base = floor(p), f = p - base;\n"
    "        uint3 c = as_type<uint3>(int3(base));\n"
    "        uint h = c.x * 0x9e3779b1u + c.y * 0x85ebca77u + c.z * 0xc2b2ae3du;\n"
    "        float3 t = f*f*f * (f * (f*6.0f - 15.0f) + 10.0f);\n"
    "        float a = plane(seed,h,t.xy), b = plane(seed,h + 0xc2b2ae3du,t.xy);\n"
    "        sum += amp * mix(a,b,t.z);\n"
    "        weight += amp;\n"
    "        amp *= 0.5f;\n"
    "        p *= 2.0f;\n"
    "    }\n"
    "    return sum / weight;\n"
    "}\n";
    return [[bs_metal_msl_common() stringByAppendingString:field] stringByAppendingString:kernel];
}

#endif
