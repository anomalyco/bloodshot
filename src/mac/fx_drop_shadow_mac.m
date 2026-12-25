// Alpha-contour shadow. The full-colour source stays live until the final over;
// only single-channel coverage is dilated, filtered and translated.
#import "fx_internal.h"

#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

enum { MaxPairs = 188 }; // ceil(3 * 125) pixels either side, two per bilinear tap.
typedef struct {
    uint32_t vertical, fromAlpha, step, pairs;
    simd_float2 origin;
    float centre, taps[2 * MaxPairs];
} ShadowBlur;
typedef struct {
    simd_float4 ink;
    simd_float2 origin;
    uint32_t step, fromAlpha, only;
} ShadowMix;

static NSString *const kShadow = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
BS_FX_OUTSIDE
"struct Blur { uint vertical, fromAlpha, step, pairs; float2 origin; float centre, taps[376]; };\n"
"struct Mix { float4 ink; float2 origin; uint step, fromAlpha, only; };\n"
"constexpr sampler zero(coord::pixel, address::clamp_to_zero, filter::linear);\n"
"inline float coverage(texture2d<float, access::sample> src, float2 p, uint fromAlpha) {\n"
"    float4 c = src.sample(zero, p);\n"
"    return fromAlpha ? c.a : c.r;\n"
"}\n"
"\n"
"kernel void fx_shadow_blur(texture2d<float, access::sample> src [[texture(0)]],\n"
"                           texture2d<float, access::write> dst [[texture(1)]],\n"
"                           constant Blur &u [[buffer(0)]], constant uint4 &box [[buffer(1)]], uint2 q [[thread_position_in_grid]],\n"
"                           uint2 tid [[thread_position_in_threadgroup]], uint2 group [[threads_per_threadgroup]],\n"
"                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],\n"
"                           uint lanes [[threads_per_simdgroup]]) {\n"
"    // Only remap full groups: each SIMD group owns two 16-pixel lines\n"
"    // along the blur axis, independent of the hardware's lane ordering.\n"
"    bool scan = !box.z && u.step == 1 && u.pairs >= 10 && u.pairs <= 12 && all(group == 16u) && lanes == 32u;\n"
"    if (scan) {\n"
"        uint2 xy = uint2(lane % 16u, sg * 2u + lane / 16u);\n"
"        q = q - tid + (u.vertical ? xy.yx : xy);\n"
"    }\n"
"    // Grid step <= 3. Allow glow (186), blur (42), offset (10), mask\n"
"    // padding (12) and two reconstruction cells per side. Clear reused masks.\n"
"    int2 site = int2(q.x*u.step, q.y*(u.vertical ? u.step : 1u));\n"
"    if (outside(site, box, 288)) { dst.write(float4(0), q); return; }\n"
"    float2 axis = u.vertical ? float2(0,1) : float2(1,0);\n"
"    float2 p = float2(q);\n"
"    p[u.vertical] *= float(u.step);\n"
"    p += u.origin + 0.5f;\n"
"    float centre = coverage(src, p, u.fromAlpha);\n"
"    // The unit-step origin is integral; fractional translation is applied at resolve.\n"
"    // Up to 12 bilinear pairs reach at most 24 texels either side. These four\n"
"    // shifts of [0,15] cover every texel in [-24,39]. Dense lines skip the probe.\n"
"    if (scan && !simd_any(centre != 0.0f)) {\n"
"        float4 v = float4(coverage(src, p - axis*24, u.fromAlpha), coverage(src, p - axis*8, u.fromAlpha),\n"
"                          coverage(src, p + axis*8, u.fromAlpha), coverage(src, p + axis*24, u.fromAlpha));\n"
"        if (!simd_any(any(v != 0.0f))) { dst.write(float4(0), q); return; }\n"
"    }\n"
"    float sum = centre * u.centre;\n"
"    for (uint i = 0; i < u.pairs; ++i) {\n"
"        float2 d = axis * u.taps[2*i];\n"
"        float pair = coverage(src, p-d, u.fromAlpha) + coverage(src, p+d, u.fromAlpha);\n"
"        sum += pair * u.taps[2*i+1];\n"
"    }\n"
"    dst.write(float4(sum), q);\n"
"}\n"
"\n"
// Fuse the wide Gaussian's cubic B-spline reconstruction into the composite.
"inline float reconstruct(texture2d<float, access::sample> mask, float2 x) {\n"
"    float2 i = floor(x), t = x - i, s = 1.0f - t;\n"
"    float2 w0 = s*s*s / 6.0f, w3 = t*t*t / 6.0f;\n"
"    float2 a = w0 + (4.0f - 6.0f*t*t + 3.0f*t*t*t) / 6.0f, b = 1.0f - a;\n"
"    float2 lo = i + 0.5f - w0/a, hi = i + 1.5f + w3/b;\n"
"    float top = mix(mask.sample(zero, lo).r, mask.sample(zero, float2(hi.x,lo.y)).r, b.x);\n"
"    float bot = mix(mask.sample(zero, float2(lo.x,hi.y)).r, mask.sample(zero, hi).r, b.x);\n"
"    return mix(top, bot, b.y);\n"
"}\n"
"\n"
"kernel void fx_drop_shadow(texture2d<float, access::read> src [[texture(0)]],\n"
"                           texture2d<float, access::write> dst [[texture(1)]],\n"
"                           texture2d<float, access::sample> mask [[texture(2)]],\n"
"                           constant Mix &u [[buffer(0)]], constant uint4 &box [[buffer(1)]], uint2 q [[thread_position_in_grid]]) {\n"
"    if (outside(int2(q), box, 288) || u.ink.a == 0.0f) { dst.write(float4(0), q); return; }\n"
"    float2 p = float2(q) / float(u.step) + u.origin;\n"
"    float a = u.step > 1 ? reconstruct(mask, p) : coverage(mask, p + 0.5f, u.fromAlpha);\n"
"    float4 shadow = u.ink * saturate(a);\n"
"    if (u.only) { dst.write(shadow, q); return; }\n"
"    float4 c = src.read(q);\n"
"    dst.write(c + (1.0f - saturate(c.a)) * shadow, q);\n"
"}\n";

static bool shadow_masks(BsFx *fx, unsigned count) {
    // Fixed halo so animating spread never reallocates a texture. The blur
    // also uses this space for its (at most four) extra reconstruction cells.
    const uint32_t w = (uint32_t)fx->src.width + 2 * BS_FX_SPREAD_MAX;
    const uint32_t h = (uint32_t)fx->src.height + 2 * BS_FX_SPREAD_MAX;
    for (unsigned i = 0; i < count; i++) {
        id<MTLTexture> __strong *t = &fx->stack->shadow[i];
        if (*t && (*t).width == w && (*t).height == h) continue;
        *t = bs_metal_texture(MTLPixelFormatR16Float, w, h, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1);
        if (!*t) {
            bs_err_set(fx->err, fx->cap, "failed allocating drop shadow mask");
            return false;
        }
    }
    return true;
}

// Move the convolution's output lattice, not a cropped, already blurred image.
// Whole grid steps are absorbed by the two passes; the fractional part is
// sampled once at resolve. This keeps the grid anchored to the source as it
// moves and retains the full inward-facing tail of a shadow at a clipped edge.
static bool shadow_blur(BsFx *fx, float sigma, simd_float2 offset, ShadowMix *mix) {
    const NSUInteger w = fx->src.width, h = fx->src.height;
    const uint32_t step = mix->step;
    const float pad = BS_FX_SPREAD_MAX;
    const simd_float2 cells = { floorf(offset.x / step), floorf(offset.y / step) };
    const simd_float2 start = -(cells + 2.0f) * (float)step;
    // Two extra grid sites either side cover the fractional shift and the
    // four-point reconstruction stencil. Write every row the vertical pass
    // can sample, including the transparent halo when spread is disabled.
    const NSUInteger gw = (w - 1 + step - 1) / step + 5;
    const NSUInteger gh = (h - 1 + step - 1) / step + 5;
    const float smooth = step == 1 ? sigma : sqrtf(sigma * sigma - step * step / 3.0f);
    ShadowBlur u = {
        .fromAlpha = mix->fromAlpha, .step = step,
        .origin = { start.x + (mix->fromAlpha ? 0 : pad), mix->fromAlpha ? -pad : 0 }
    };
    long reach;
    u.pairs = (uint32_t)bs_gauss_taps(smooth, MaxPairs, u.taps, &u.centre, &reach);
    static id<MTLComputePipelineState> blur;
    id<MTLTexture> mask = fx->stack->shadow[0], temp = fx->stack->shadow[1];
    if (!bs_fx_dispatch(fx, &blur, kShadow, @"fx_shadow_blur", &u, sizeof(u), gw, temp.height,
                        u.fromAlpha ? fx->src : mask, temp, nil)) return false;
    u.vertical = 1;
    u.fromAlpha = 0;
    u.origin = (simd_float2){ 0, start.y + pad };
    if (!bs_fx_dispatch(fx, &blur, kShadow, @"fx_shadow_blur", &u, sizeof(u), gw, gh, temp, mask, nil)) return false;
    mix->origin = 2.0f - (offset - cells * (float)step) / (float)step;
    mix->fromAlpha = 0;
    return true;
}

bool bs_fx_drop_shadow(BsFx *fx, const float *p) {
    const NSUInteger w = fx->src.width, h = fx->src.height;
    const float sigma = 0.5f * fminf(fmaxf(p[1], 0), 250);
    const float spread = fminf(fmaxf(p[2], 0), BS_FX_SPREAD_MAX);
    const simd_float2 offset = simd_clamp((simd_float2){p[3], p[4]}, -65536.0f, 65536.0f);
    const simd_float4 tint = simd_clamp((simd_float4){p[5], p[6], p[7], p[8]}, 0.0f, 1.0f);
    // As in Gaussian blur, the first neighbour below sigma 0.1 has negligible
    // weight. At wide radii keep at least four output samples per sigma.
    const bool blur = sigma >= 0.1f;
    const uint32_t step = (sigma >= 8 && w >= 8 && h >= 8) ? (uint32_t)(sigma / 4) : 1;
    const float reach = ceilf(spread) + ceilf(3 * sigma) + 2 * step;
    const bool empty = !tint.a || fabsf(offset.x) >= w + reach || fabsf(offset.y) >= h + reach;
    ShadowMix mix = { .step = step, .only = p[9] != 0, .fromAlpha = 1 };
    if (empty) {
        if (!mix.only) return true;
        // Shadow-only replaces the input even when no shadow can reach it.
    } else {
        mix.ink = (simd_float4){tint.r, tint.g, tint.b, 1} * tint.a;
        mix.origin = -offset;
        if (!shadow_masks(fx, blur ? 2 : spread > 0 ? 1 : 0)) return false;
        if (spread > 0) {
            if (!bs_fx_spread_alpha(fx, spread, fx->stack->shadow[0])) return false;
            mix.fromAlpha = 0;
            mix.origin += (float)BS_FX_SPREAD_MAX;
        }
        if (blur && !shadow_blur(fx, sigma, offset, &mix)) return false;
    }
    static id<MTLComputePipelineState> composite;
    return bs_fx_dispatch(fx, &composite, kShadow, @"fx_drop_shadow", &mix, sizeof(mix), w, h,
                          fx->src, nil, mix.fromAlpha ? fx->src : fx->stack->shadow[0]);
}
