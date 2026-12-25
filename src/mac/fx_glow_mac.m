// A scale-space glow using only the stack's two RGBA32F textures. One keeps the
// layer intact, the other holds disjoint, successively smaller tiles. Each
// reduction halves both axes, so even 512 px haze costs fixed small filters.
#import "fx_internal.h"

#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

typedef struct { simd_uint2 at, size; } GlowTile;
typedef struct {
    GlowTile src, dst;
    simd_uint2 shift;
    float threshold, knee, weight;
    uint32_t first;
} GlowStep;
typedef struct {
    simd_float4 tint;
    float strength, falloff;
    simd_uint2 shift;
    GlowTile src;
    float amount;
    int32_t reach;
} GlowMix;

static NSString *const kGlow = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
BS_FX_OUTSIDE
"struct Tile { uint2 at, size; };\n"
"struct GlowStep { Tile src, dst; uint2 shift; float threshold, knee, weight; uint first; };\n"
"struct GlowMix { float4 tint; float strength, falloff; uint2 shift; Tile src; float amount; int reach; };\n"
"\n"
"kernel void fx_glow_copy(texture2d<float, access::read> src [[texture(0)]],\n"
"                         texture2d<float, access::write> dst [[texture(1)]],\n"
"                         uint2 q [[thread_position_in_grid]]) {\n"
"    dst.write(src.read(q), q);\n"
"}\n"
"\n"
"// Bound the actual raster, including any ink outside the CPU estimate.\n"
"// One update per occupied SIMD group. bs_metal_dispatch uses 16x16 tiles.\n"
"kernel void fx_glow_ink(texture2d<float, access::read> src [[texture(0)]],\n"
"                        texture2d<float, access::write> dst [[texture(1)]],\n"
"                        device atomic_uint *ink [[buffer(1)]], uint2 q [[thread_position_in_grid]]) {\n"
"    float4 c = src.read(q);\n"
"    dst.write(c, q);\n"
"    if (simd_any(any(c != 0.0f)) && simd_is_first()) {\n"
"        uint2 lo = q & ~15u;\n"
"        atomic_fetch_max_explicit(ink + 0, ~lo.x, memory_order_relaxed);\n"
"        atomic_fetch_max_explicit(ink + 1, ~lo.y, memory_order_relaxed);\n"
"        atomic_fetch_max_explicit(ink + 2, lo.x + 16u, memory_order_relaxed);\n"
"        atomic_fetch_max_explicit(ink + 3, lo.y + 16u, memory_order_relaxed);\n"
"    }\n"
"}\n"
"\n"
"// Work in premultiplied units: threshold and knee scale with coverage.\n"
"// No unpremultiply at small alpha, and a hard threshold is well-defined.\n"
"inline float bright(float4 c, constant GlowStep &u) {\n"
"    float d = min(c.a, max(c.r, max(c.g, c.b))) - c.a*u.threshold;\n"
"    float k = c.a*u.knee;\n"
"    float s = clamp(d+k, 0.0f, 2.0f*k);\n"
"    return max(d, s*s / max(4.0f*k, 1e-20f));\n"
"}\n"
"\n"
"// Separable binomial low-pass, variance 1.5 per axis. The 16x16 group\n"
"// shares its horizontal results for 16 vertical outputs (stride 2).\n"
"constant float taps[7] = { 1, 6, 15, 20, 15, 6, 1 };\n"
"kernel void fx_glow_down(texture2d<float, access::read> src [[texture(0)]],\n"
"                         texture2d<float, access::read_write> atlas [[texture(1)]],\n"
"                         constant GlowStep &u [[buffer(0)]], constant uint4 &box [[buffer(1)]], uint2 q [[thread_position_in_grid]],\n"
"                         uint2 tid [[thread_position_in_threadgroup]], uint2 group [[threads_per_threadgroup]]) {\n"
"    threadgroup float rows[37][16];\n"
"    int2 start = int2(2*q.x, 2*(q.y-tid.y)) - int2(u.shift) - 3;\n"
"    for (uint row = tid.y; row < 2*group.y+5; row += group.y) {\n"
"        if (u.first && outside(start + int2(3, row), box, 3)) { rows[row][tid.x] = 0; continue; }\n"
"        float h = 0;\n"
"        for (int i = 0; i < 7; i++) {\n"
"            uint2 p = uint2(start + int2(i, row));\n"
"            if (all(p < u.src.size)) {\n"
"                float v = u.first ? bright(src.read(p), u) : atlas.read(u.src.at+p).r;\n"
"                h += taps[i]*v;\n"
"            }\n"
"        }\n"
"        rows[row][tid.x] = h;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float v = 0;\n"
"    for (uint i = 0; i < 7; i++) v += taps[i]*rows[2*tid.y+i][tid.x];\n"
"    atlas.write(float4(v*(1.0f/4096.0f)), u.dst.at+q);\n"
"}\n"
"\n"
"// Stage the coarse neighborhood once per <=16x16 threadgroup so atlas (read_write)\n"
"// is read at most once per coarse texel instead of 16 times per output pixel.\n"
"inline int2 load_expand_tile(texture2d<float, access::read_write> atlas, Tile tile,\n"
"                             uint2 q0, uint2 tid, uint2 group, threadgroup float buf[12][12]) {\n"
"    int2 lo = int2(q0 / 2u) - 1;\n"
"    int2 hi = int2((q0 + group - 1u) / 2u) + 2;\n"
"    uint2 span = uint2(hi - lo + 1);\n"
"    uint total = span.x * span.y;\n"
"    uint stride = group.x * group.y;\n"
"    for (uint k = tid.y * group.x + tid.x; k < total; k += stride) {\n"
"        uint lx = k % span.x, ly = k / span.x;\n"
"        int2 p = lo + int2(lx, ly);\n"
"        buf[ly][lx] = (p.x >= 0 && p.y >= 0 && uint(p.x) < tile.size.x && uint(p.y) < tile.size.y)\n"
"            ? atlas.read(tile.at + uint2(p)).r : 0.0f;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    return lo;\n"
"}\n"
"\n"
"// The same filter on a zero-interleaved grid, normalised for each parity.\n"
"inline float expand_buf(threadgroup const float buf[12][12], int2 lo, uint2 q) {\n"
"    bool ox = (q.x & 1u) != 0u, oy = (q.y & 1u) != 0u;\n"
"    float4 x = ox ? float4(1,15,15,1) : float4(6,20,6,0);\n"
"    float4 y = oy ? float4(1,15,15,1) : float4(6,20,6,0);\n"
"    uint2 o = uint2(int2(q / 2u) - 1 - lo);\n"
"    uint nx = ox ? 4u : 3u, ny = oy ? 4u : 3u;\n"
"    float sum = 0;\n"
"    for (uint j = 0; j < ny; j++) {\n"
"        float row = 0;\n"
"        for (uint i = 0; i < nx; i++) row += x[i] * buf[o.y + j][o.x + i];\n"
"        sum += y[j] * row;\n"
"    }\n"
"    return sum * (1.0f / 1024.0f);\n"
"}\n"
"\n"
"kernel void fx_glow_up(texture2d<float, access::read_write> atlas [[texture(1)]],\n"
"                       constant GlowStep &u [[buffer(0)]], uint2 q [[thread_position_in_grid]],\n"
"                       uint2 tid [[thread_position_in_threadgroup]], uint2 group [[threads_per_threadgroup]]) {\n"
"    threadgroup float buf[12][12];\n"
"    int2 lo = load_expand_tile(atlas, u.src, (q - tid) + u.shift, tid, group, buf);\n"
"    if (q.x >= u.dst.size.x || q.y >= u.dst.size.y) return;\n"
"    float fine = atlas.read(u.dst.at+q).r;\n"
"    float wide = expand_buf(buf, lo, q+u.shift);\n"
"    atlas.write(float4(mix(fine, wide, u.weight)), u.dst.at+q);\n"
"}\n"
"\n"
"kernel void fx_glow_mix(texture2d<float, access::read_write> atlas [[texture(0)]],\n"
"                        texture2d<float, access::read_write> base [[texture(1)]],\n"
"                        constant GlowMix &u [[buffer(0)]], constant uint4 &box [[buffer(1)]], uint2 q [[thread_position_in_grid]],\n"
"                        uint2 tid [[thread_position_in_threadgroup]], uint2 group [[threads_per_threadgroup]]) {\n"
"    // Uniform whole-group cull before the threadgroup barrier.\n"
"    uint2 g0 = q - tid;\n"
"    if (box.z != 0 && (any(int2(g0) + int2(group) - 1 < int2(~box.xy) - u.reach) || any(int2(g0) >= int2(box.zw) + u.reach))) return;\n"
"    threadgroup float buf[12][12];\n"
"    int2 lo = load_expand_tile(atlas, u.src, g0 + u.shift, tid, group, buf);\n"
"    if (q.x >= base.get_width() || q.y >= base.get_height()) return;\n"
"    // Each down/up pair adds six pixels of support at its own scale.\n"
"    if (outside(int2(q), box, u.reach)) return;\n"
"    float4 dry = base.read(q);\n"
"    float4 c = dry;\n"
"    // BGRA8 rounds the sRGB codes independently of linear alpha.\n"
"    c.rgb = clamp(c.rgb, 0.0f, c.a);\n"
"    float light = u.strength * expand_buf(buf, lo, q+u.shift);\n"
"    if (light <= 0.0f) {\n"
"        if (any(c.rgb != dry.rgb)) base.write(u.amount == 1 ? c : mix(dry, c, u.amount), q);\n"
"        return;\n"
"    }\n"
"    // Soft saturation, then opacity falloff. Screen is monotone in both\n"
"    // inputs, so glow.rgb <= glow.a preserves premultiplication on clear.\n"
"    float4 glow = u.tint * powr(light/(1.0f+light), u.falloff);\n"
"    float4 wet = c + (1.0f-c)*glow;\n"
"    base.write(u.amount == 1 ? wet : mix(dry, wet, u.amount), q);\n"
"}\n";

// Each down/up pair adds 3 units of variance at its own scale: sigma^2
// after n pairs is 3*(1+4+...+4^(n-1)) = 4^n-1. Fade the outermost
// octave continuously as the requested two-sigma radius crosses levels.
bool bs_fx_glow(BsFx *fx, const float *p) {
    if (p[7] <= 0 || p[9] <= 0) return true;
    const float radius = fminf(p[7], 512.0f);
    const float octaves = 0.5f * log2f(1.0f + 0.25f * radius * radius);
    const simd_float4 tint = simd_clamp((simd_float4){p[3], p[4], p[5], p[6]}, 0.0f, 1.0f);
    const float peak = simd_reduce_max(tint.rgb);
    if (octaves <= 0 || tint.a == 0 || peak == 0) return true;
    const float threshold = fminf(fmaxf(p[1], 0), 1);
    const float knee = fminf(fmaxf(p[2], 0), threshold);
    if (threshold == 1 && knee == 0) return true;

    const uint32_t w = (uint32_t)fx->src.width, h = (uint32_t)fx->src.height;
    // Reduction reaches 3*(2^n-1) pixels outside the frame. Keep three
    // guard texels per side where space permits, fewer on tiny layers.
    // Pack in rows; even 1x1 has room for its first (unpadded) tile.
    const simd_uint2 pad = simd_min((simd_uint2){w, h} / 24, (simd_uint2){3, 3});
    GlowTile tiles[8];
    float weights[8];
    const float ratio = exp2f(1 - 2 * fminf(fmaxf(p[8], 0), 1));
    float energy = 1;
    uint32_t x = 0, y = 0, row = 0, n = 0;
    simd_uint2 grid = { w, h };
    while (n < 8 && n < octaves) {
        grid = (grid + 1) / 2;
        const simd_uint2 size = grid + 2 * pad;
        if (x + size.x > w) {
            x = 0;
            y += row;
            row = 0;
        }
        if (y + size.y > h) break;
        tiles[n] = (GlowTile){ {x, y}, size };
        weights[n] = energy * fminf(1, octaves - n);
        energy *= ratio;
        x += size.x;
        if (row < size.y) row = size.y;
        n++;
        if (grid.x == 1 && grid.y == 1) break;
    }

    static id<MTLComputePipelineState> copy, ink, down, up, mix;
    if (!down) down = bs_metal_compile_pipeline(kGlow, @"fx_glow_down", fx->err, fx->cap);
    if (down && !up) up = bs_metal_compile_pipeline(kGlow, @"fx_glow_up", fx->err, fx->cap);
    if (up && !mix) mix = bs_metal_compile_pipeline(kGlow, @"fx_glow_mix", fx->err, fx->cap);
    if (!down || !up || !mix) return false;
    // Only a first-in-stack glow needs to decode/copy the caller's read-only
    // texture. Otherwise the preceding effect already left a writable base.
    const bool need_copy = fx->src != fx->stack->scratch[0] && fx->src != fx->stack->scratch[1];
    id<MTLTexture> orig_src = fx->src;
    bool use_ink = false;
    if (need_copy) {
        BsFxStack *stack = fx->stack;
        const float *shadow = stack->words[1];
        const bool with_shadow = stack->count == 2 && p == stack->words[0] && n <= 5 &&
            shadow[0] == 14 && shadow[1] >= 0 && shadow[1] <= 28 && shadow[2] == 0 &&
            fabsf(shadow[3]) <= 10 && fabsf(shadow[4]) <= 10;
        const bool single = fx->shutter_glow && n <= 6;
        if (stack->sparse && (with_shadow || single)) {
            if (!stack->ink) stack->ink = [bs_metal_device() newBufferWithLength:16 options:MTLResourceStorageModePrivate];
            if (!stack->ink) {
                bs_err_set(fx->err, fx->cap, "failed allocating glow ink bounds");
                return false;
            }
            if (!ink) ink = bs_metal_compile_pipeline(kGlow, @"fx_glow_ink", fx->err, fx->cap);
            if (!ink) return false;
            id<MTLBlitCommandEncoder> be = bs_metal_blit(fx->cb, "glow ink bounds", fx->err, fx->cap);
            if (!be) return false;
            [be fillBuffer:stack->ink range:NSMakeRange(0, 16) value:0];
            [be endEncoding];
            fx->bounded = true;
            use_ink = true;
        } else {
            if (!copy) copy = bs_metal_compile_pipeline(kGlow, @"fx_glow_copy", fx->err, fx->cap);
            if (!copy) return false;
        }
        id<MTLTexture> dst = bs_fx_target(fx);
        if (!dst) return false;
        fx->src = dst;
    }
    id<MTLTexture> base = fx->src;
    id<MTLTexture> atlas = bs_fx_target(fx);
    if (!atlas) { fx->src = orig_src; return false; }
    // Keep copy/ink, all down/up octaves and final mix in one compute encoder.
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(fx->cb, "fx_glow", fx->err, fx->cap);
    if (!ce) { fx->src = orig_src; return false; }
    if (fx->barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    fx->barrier = false;
    const MTLSize tg = MTLSizeMake(16, 16, 1);
    const uint32_t full_box[4] = {0};
    if (fx->bounded) [ce setBuffer:fx->stack->ink offset:0 atIndex:1];
    else [ce setBytes:full_box length:sizeof(full_box) atIndex:1];
    if (need_copy) {
        [ce setComputePipelineState:use_ink ? ink : copy];
        [ce setTexture:orig_src atIndex:0];
        [ce setTexture:base atIndex:1];
        [ce dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:tg];
        [ce memoryBarrierWithScope:use_ink ? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures) : MTLBarrierScopeTextures];
    }
    [ce setComputePipelineState:down];
    [ce setTexture:base atIndex:0];
    [ce setTexture:atlas atIndex:1];
    GlowStep step = { .src = { {0, 0}, {w, h} }, .threshold = threshold, .knee = knee };
    for (uint32_t i = 0; i < n; i++) {
        step.first = i == 0;
        step.dst = tiles[i];
        step.shift = i == 0 ? 2 * pad : pad;
        [ce setBytes:&step length:sizeof(step) atIndex:0];
        [ce dispatchThreads:MTLSizeMake(step.dst.size.x, step.dst.size.y, 1) threadsPerThreadgroup:tg];
        [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
        step.src = step.dst;
    }
    // A normalised weighted sum reconstructed from the coarsest tile inwards.
    if (n > 1) {
        [ce setComputePipelineState:up];
        step.shift = pad;
        float total = weights[n-1];
        for (uint32_t i = n-1; i > 0; i--) {
            step.dst = tiles[i-1];
            step.weight = total / (total + weights[i-1]);
            total += weights[i-1];
            [ce setBytes:&step length:sizeof(step) atIndex:0];
            [ce dispatchThreadgroups:MTLSizeMake((step.dst.size.x + 15u) / 16u, (step.dst.size.y + 15u) / 16u, 1)
                threadsPerThreadgroup:tg];
            [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
            step.src = step.dst;
        }
    }
    const GlowMix u = {
        .tint = (simd_float4){tint.r, tint.g, tint.b, peak} * tint.a,
        .strength = fminf(p[9], 16) * fminf(1, octaves),
        .falloff = fminf(fmaxf(p[10], 0.5f), 2),
        .amount = fx->amount, .shift = 2 * pad, .src = tiles[0],
        .reach = fx->shutter_glow && fx->bounded ? 6 * ((1 << n) - 1) : 186
    };
    [ce setComputePipelineState:mix];
    [ce setTexture:atlas atIndex:0];
    [ce setTexture:base atIndex:1];
    [ce setBytes:&u length:sizeof(u) atIndex:0];
    [ce dispatchThreadgroups:MTLSizeMake((w + 15u) / 16u, (h + 15u) / 16u, 1) threadsPerThreadgroup:tg];
    [ce endEncoding];
    return true;
}
