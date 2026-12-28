// LayerComp's Metal shader source, pipeline cache and kernel encoders.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "layer_internal.h"

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

static NSString *const kBsLayerLocalMsl = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct BsLayerGpu { float4 m; float4 at; float4 op; float4 valid; uint4 d; uint4 s; uint4 roi; };\n"
"static_assert(sizeof(BsLayerGpu) == 112, \"BsLayerGpu ABI\");\n"
"static_assert(__builtin_offsetof(BsLayerGpu, at) == 16 && __builtin_offsetof(BsLayerGpu, op) == 32 && "
"__builtin_offsetof(BsLayerGpu, valid) == 48 && __builtin_offsetof(BsLayerGpu, d) == 64 && "
"__builtin_offsetof(BsLayerGpu, s) == 80 && __builtin_offsetof(BsLayerGpu, roi) == 96, \"BsLayerGpu ABI offsets\");\n"
"struct BsLayerBlurGpu { float4 dir; uint4 d; };\n"
"static_assert(sizeof(BsLayerBlurGpu) == 32, \"BsLayerBlurGpu ABI\");\n"
"static_assert(__builtin_offsetof(BsLayerBlurGpu, d) == 16, \"BsLayerBlurGpu ABI offsets\");\n"
"\n"
"constexpr sampler lin_clamp(coord::normalized, address::clamp_to_edge, filter::linear);\n"
"\n"

"// Catmull-Rom bicubic in 9 bilinear taps over premultiplied RGBA: crisp at ~1:1 resampling.\n"
"inline float4 ly_sample_cr(texture2d<float, access::sample> tex, float2 sp, float2 size) {\n"
"    float2 t1 = floor(sp - 0.5f) + 0.5f;\n"
"    float2 f = sp - t1;\n"
"    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));\n"
"    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);\n"
"    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));\n"
"    float2 w3 = f * f * (-0.5f + 0.5f * f);\n"
"    float2 w12 = w1 + w2;\n"
"    float2 t12 = (t1 + w2 / w12) / size;\n"
"    float2 t0 = (t1 - 1.0f) / size;\n"
"    float2 t3 = (t1 + 2.0f) / size;\n"
"    float4 r = float4(0.0f);\n"
"    r += tex.sample(lin_clamp, float2(t0.x, t0.y), level(0.0f)) * (w0.x * w0.y);\n"
"    r += tex.sample(lin_clamp, float2(t12.x, t0.y), level(0.0f)) * (w12.x * w0.y);\n"
"    r += tex.sample(lin_clamp, float2(t3.x, t0.y), level(0.0f)) * (w3.x * w0.y);\n"
"    r += tex.sample(lin_clamp, float2(t0.x, t12.y), level(0.0f)) * (w0.x * w12.y);\n"
"    r += tex.sample(lin_clamp, float2(t12.x, t12.y), level(0.0f)) * (w12.x * w12.y);\n"
"    r += tex.sample(lin_clamp, float2(t3.x, t12.y), level(0.0f)) * (w3.x * w12.y);\n"
"    r += tex.sample(lin_clamp, float2(t0.x, t3.y), level(0.0f)) * (w0.x * w3.y);\n"
"    r += tex.sample(lin_clamp, float2(t12.x, t3.y), level(0.0f)) * (w12.x * w3.y);\n"
"    r += tex.sample(lin_clamp, float2(t3.x, t3.y), level(0.0f)) * (w3.x * w3.y);\n"
"    return r;\n"
"}\n"
"\n"

"kernel void layer_blur(\n"
"    texture2d<float, access::sample> src [[texture(0)]],\n"
"    texture2d<float, access::write> dst [[texture(1)]],\n"
"    constant BsLayerBlurGpu &u [[buffer(0)]],\n"
"    constant float *taps [[buffer(1)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") {\n"
"    uint2 q = gid + u.d.zw;\n"
"    if (q.x >= u.d.x || q.y >= u.d.y) return;\n"
"    float2 size = float2(float(u.d.x), float(u.d.y));\n"
"    float2 uv = (float2(q) + 0.5f) / size;\n"
"    float2 dir = u.dir.xy / size;\n"
"    float4 acc = src.sample(lin_clamp, uv, level(0.0f)) * u.dir.z;\n"
"    int n = int(u.dir.w);\n"
"    for (int i = 0; i < n; i++) {\n"
"        float2 o = dir * taps[2 * i];\n"
"        acc += (src.sample(lin_clamp, uv + o, level(0.0f)) + src.sample(lin_clamp, uv - o, level(0.0f))) * taps[2 * i + 1];\n"
"    }\n"
"    dst.write(acc, q);\n"
"}\n"
"\n"
"// For premultiplied source S and backdrop D only their overlap is blended:\n"
"// S*(1-Ad) + D*(1-As) + As*Ad*B(D/Ad, S/As). Factor out the alphas where\n"
"// possible: those modes need no division and keep highlights above white.\n"
"inline float3 ly_blend(uint mode, float4 s, float3 d, float da) {\n"
"    if (da == 0.0f) return s.rgb;\n"
"    if (mode == 4u) return s.rgb + d; // Add (linear dodge)\n"
"    float3 outside = s.rgb * (1.0f - da) + d * (1.0f - s.a);\n"
"    float3 x = s.rgb * da, y = d * s.a;\n"
"    switch (mode) {\n"
"        case 1u: return outside + s.rgb * d; // Multiply\n"
"        case 5u: return outside + abs(y - x); // Difference\n"
"        case 7u: return outside + min(y, x); // Darken\n"
"        case 8u: return outside + max(y, x); // Lighten\n"
"    }\n"
"    // These three curves define black and white as endpoints. Both alphas\n"
"    // are positive here. Overlay branches on the backdrop, Soft Light on ink.\n"
"    float3 b = saturate(d / da), ink = saturate(s.rgb / s.a);\n"
"    float3 blend;\n"
"    if (mode == 2u) { // Screen\n"
"        blend = b + ink - b * ink;\n"
"    } else if (mode == 3u) { // Overlay\n"
"        blend = select(1.0f - 2.0f * (1.0f - b) * (1.0f - ink), 2.0f * b * ink, b <= 0.5f);\n"
"    } else { // W3C Soft Light, including the cubic toe below 1/4\n"
"        float3 curve = select(sqrt(b), ((16.0f * b - 12.0f) * b + 4.0f) * b, b <= 0.25f);\n"
"        blend = b + (2.0f * ink - 1.0f) * select(curve - b, b * (1.0f - b), ink <= 0.5f);\n"
"    }\n"
"    return outside + (s.a * da) * blend;\n"
"}\n"
"\n"
"inline float4 ly_at(texture2d<float, access::sample> lay, constant BsLayerGpu &p, uint2 q) {\n"
"    float2 o = float2(q) + 0.5f - p.at.zw;\n"
"    float2 sp = p.at.xy + float2(p.m.x * o.x + p.m.y * o.y, p.m.z * o.x + p.m.w * o.y);\n"

"    if (!(sp.x >= p.valid.x && sp.y >= p.valid.y && sp.x < p.valid.z && sp.y < p.valid.w)) return float4(0.0f);\n"
"    float2 size = float2(float(p.d.x), float(p.d.y));\n"
"    float4 L;\n"
"    if (p.op.z > 0.5f) {\n"
"        L = lay.read(uint2(sp));\n"
"    } else {\n"
"        if (p.op.y > 0.5f) {\n"
"            L = lay.sample(lin_clamp, sp / size, level(0.0f));\n"
"        } else {\n"
"            L = ly_sample_cr(lay, sp, size);\n"
"        }\n"
"        // The layer's own frame edge, anti-aliased over one output pixel.\n"
"        float inside = min(min(sp.x, size.x - sp.x), min(sp.y, size.y - sp.y));\n"
"        L *= clamp(inside * p.op.w + 0.5f, 0.0f, 1.0f);\n"
"    }\n"
"    return L;\n"
"}\n"
"// Specialize at compile time: branching at runtime changes Normal rounding by one code.\n"
"template<bool blended, bool masked>\n"
"inline bool ly_ink(texture2d<float, access::sample> lay, constant BsLayerGpu &p, uint2 q,\n"
"                   device const half2 *coverage, thread float4 &L) {\n"
"    if (q.x >= p.d.x || q.y >= p.d.y) return false;\n"
"    float k = 1.0f;\n"
"    if (masked) {\n"
"        uint2 r = q - p.roi.xy;\n"
"        k = all(r < p.roi.zw) ? float(coverage[r.y * p.roi.z + r.x][p.s.z & 1u]) : 0.0f;\n"
"        if (p.s.z & 2u) k = 1.0f - k;\n"
"        if (k <= 0.0f) return false;\n"
"    }\n"
"    L = ly_at(lay, p, q);\n"
"    if (!blended) {\n"
"        L = clamp(L, 0.0f, 1.0f) * p.op.x;\n"
"        if (L.a <= 0.0f && L.r <= 0.0f && L.g <= 0.0f && L.b <= 0.0f) return false;\n"
"    } else {\n"
"        // Negative filter lobes are black. Keep HDR through group opacity and blend.\n"
"        L = float4(max(L.rgb, 0.0f), saturate(L.a)) * p.op.x;\n"
"        // Add (4) accepts pure-emissive premultiplied light (alpha 0, RGB > 0) such as\n"
"        // additive shader stamps; other modes may divide by s.a and require L.a > 0.\n"
"        if (L.a <= 0.0f && (p.s.y != 4u || (L.r <= 0.0f && L.g <= 0.0f && L.b <= 0.0f))) return false;\n"
"    }\n"
"    if (masked) L *= k;\n"
"    return true;\n"
"}\n"
"template<bool blended, bool masked>\n"
"inline void ly_comp(texture2d<float, access::sample> lay, device uchar4 *frame,\n"
"                    constant BsLayerGpu &p, uint2 gid, device const half2 *coverage) {\n"
"    uint2 q = gid + p.d.zw;\n"
"    float4 L;\n"
"    if (!ly_ink<blended, masked>(lay, p, q, coverage, L)) return;\n"
"    uint idx = q.y * p.s.x + q.x;\n"
"    float3 col = L.rgb;\n"
"    float a = L.a;\n"
"    if (blended || L.a < 1.0f) {\n"
"        uchar4 raw = frame[idx];\n"
"        float3 d8_rgb = bs_bgra_rgb(raw);\n"
"        float d8_a = bs_bgra_a(raw);\n"
"        col = blended ? ly_blend(p.s.y, L, sf_to_lin(d8_rgb), d8_a)\n"
"                      : L.rgb + sf_to_lin(d8_rgb) * (1.0f - L.a);\n"
"        a = L.a + d8_a * (1.0f - L.a);\n"
"    }\n"
"    // A defocused layer is a smooth gradient: screen-static TPDF dither keeps it from banding.\n"
"    float delta = p.op.y > 0.5f ? bs_tpdf(q) : 0.0f;\n"
"    float3 e = clamp(floor(sf_to_srgb(col) * 255.0f + delta + 0.5f), 0.0f, 255.0f);\n"
"    float a8 = clamp(floor(clamp(a, 0.0f, 1.0f) * 255.0f + 0.5f), 0.0f, 255.0f);\n"
"    frame[idx] = uchar4(uchar(e.z), uchar(e.y), uchar(e.x), uchar(a8));\n"
"}\n"
"\n"
"kernel void layer_comp(\n"
"    texture2d<float, access::sample> lay [[texture(0)]],\n"
"    device uchar4 *frame [[buffer(0)]],\n"
"    constant BsLayerGpu &p [[buffer(1)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") {\n"
"    ly_comp<false, false>(lay, frame, p, gid, nullptr);\n"
"}\n"
"\n"
"kernel void layer_blend(\n"
"    texture2d<float, access::sample> lay [[texture(0)]],\n"
"    device uchar4 *frame [[buffer(0)]],\n"
"    constant BsLayerGpu &p [[buffer(1)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") {\n"
"    ly_comp<true, false>(lay, frame, p, gid, nullptr);\n"
"}\n"
"kernel void layer_save(\n"
"    texture2d<float, access::sample> lay [[texture(0)]],\n"
"    device half2 *coverage [[buffer(0)]],\n"
"    constant BsLayerGpu &p [[buffer(1)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") {\n"
"    // Exact-size dispatch. Even pixels outside the transformed shape overwrite old bytes.\n"
"    float4 s = saturate(ly_at(lay, p, gid + p.d.zw)) * p.op.x;\n"
"    float y = min(s.a, dot(s.rgb, float3(0.2126f, 0.7152f, 0.0722f)));\n"
"    coverage[gid.y * p.roi.z + gid.x] = half2(s.a, y);\n"
"}\n"
"kernel void layer_mask(\n"
"    texture2d<float, access::sample> lay [[texture(0)]],\n"
"    device uchar4 *frame [[buffer(0)]],\n"
"    constant BsLayerGpu &p [[buffer(1)]],\n"
"    device const half2 *coverage [[buffer(2)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") { ly_comp<false, true>(lay, frame, p, gid, coverage); }\n"
"kernel void layer_mask_blend(\n"
"    texture2d<float, access::sample> lay [[texture(0)]],\n"
"    device uchar4 *frame [[buffer(0)]],\n"
"    constant BsLayerGpu &p [[buffer(1)]],\n"
"    device const half2 *coverage [[buffer(2)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") { ly_comp<true, true>(lay, frame, p, gid, coverage); }\n"
"// Linear premultiplied accumulation: no intermediate sRGB store or readback.\n"
"template<bool masked>\n"
"inline void ly_linear(texture2d<float,access::sample> lay, texture2d<float,access::read_write> dst,\n"
"                      constant BsLayerGpu &p, uint2 gid, device const half2 *coverage) {\n"
"    uint2 q = gid + p.d.zw;\n"
"    float4 L;\n"
"    bool ink = p.s.y ? ly_ink<true, masked>(lay, p, q, coverage, L)\n"
"                     : ly_ink<false, masked>(lay, p, q, coverage, L);\n"
"    if (!ink) return;\n"
"    float3 col = L.rgb;\n"
"    float a = L.a;\n"
"    if (p.s.y || L.a < 1.0f) {\n"
"        float4 d = dst.read(q);\n"
"        col = p.s.y ? ly_blend(p.s.y, L, d.rgb, d.a) : L.rgb + d.rgb * (1.0f - L.a);\n"
"        a = L.a + d.a * (1.0f - L.a);\n"
"    }\n"
"    dst.write(p.s.w ? saturate(float4(col, a)) : float4(clamp(col, -65504.0f, 65504.0f), a), q);\n"
"}\n"
"kernel void layer_linear(texture2d<float,access::sample> lay [[texture(0)]],\n"
"                         texture2d<float,access::read_write> dst [[texture(1)]],\n"
"                         constant BsLayerGpu &p [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {\n"
"    ly_linear<false>(lay, dst, p, gid, nullptr);\n"
"}\n"
BS_FX_OUTSIDE
"kernel void layer_linear_glow(texture2d<float,access::sample> lay [[texture(0)]],\n"
"                              texture2d<float,access::read_write> dst [[texture(1)]],\n"
"                              constant BsLayerGpu &p [[buffer(1)]], constant uint4 &box [[buffer(2)]],\n"
"                              uint2 gid [[thread_position_in_grid]]) {\n"
"    uint2 q = gid + p.d.zw;\n"
"    float2 o = float2(q) + 0.5f - p.at.zw;\n"
"    float2 sp = p.op.z > 0.5f ? (float2(q) - p.at.zw) : p.at.xy + float2(p.m.x * o.x + p.m.y * o.y, p.m.z * o.x + p.m.w * o.y);\n"
"    // 6 * (2^6 - 1) = 378 px, plus a guard for bicubic sampling and rounding.\n"
"    if (outside(int2(floor(sp)), box, 384)) return;\n"
"    ly_linear<false>(lay, dst, p, gid, nullptr);\n"
"}\n"
"kernel void layer_linear_mask(texture2d<float,access::sample> lay [[texture(0)]],\n"
"                              texture2d<float,access::read_write> dst [[texture(1)]],\n"
"                              constant BsLayerGpu &p [[buffer(1)]], device const half2 *coverage [[buffer(2)]],\n"
"                              uint2 gid [[thread_position_in_grid]]) {\n"
"    ly_linear<true>(lay, dst, p, gid, coverage);\n"
"}\n";

// The shared prelude (metal_shared.m) once, in front of LayerComp's kernels.
NSString *bs_layer_msl(void) {
    static NSString *src = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ src = [bs_metal_msl_common() stringByAppendingString:kBsLayerLocalMsl]; });
    return src;
}

bool bs_layer_ensure_pipelines(BsLayerState *st, unsigned kernel, char *err_buf, size_t err_cap) {
    static NSString *const names[LY_KERNELS] = { @"layer_comp", @"layer_blend", @"layer_save", @"layer_mask", @"layer_mask_blend",
                                                  @"layer_linear", @"layer_linear_mask", @"layer_linear_glow" };
    if (!st->blur) st->blur = bs_metal_compile_pipeline(bs_layer_msl(), @"layer_blur", err_buf, err_cap);
    if (st->blur && !st->comp[kernel]) {
        st->comp[kernel] = bs_metal_compile_pipeline(bs_layer_msl(), names[kernel], err_buf, err_cap);
    }
    if (!st->blur || !st->comp[kernel] || !bs_metal_queue()) {
        if (err_buf[0] == '\0') bs_err_set(err_buf, err_cap, "failed creating LayerComp pipelines");
        return false;
    }
    return true;
}

static bool ly_encode_blur(
    id<MTLComputePipelineState> blur_pipe,
    id<MTLCommandBuffer> cb,
    id<MTLTexture> from,
    id<MTLTexture> to,
    const BsLayerBlurGpu *b,
    const float *taps,
    int ntaps,
    long w,
    long h,
    bool barrier,
    char *err_buf,
    size_t err_cap
) {
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "LayerComp blur", err_buf, err_cap);
    if (!ce) return false;
    if (barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:blur_pipe];
    [ce setTexture:from atIndex:0];
    [ce setTexture:to atIndex:1];
    [ce setBytes:b length:sizeof(*b) atIndex:0];
    [ce setBytes:taps length:(NSUInteger)(ntaps * 2) * sizeof(float) atIndex:1];
    return bs_metal_dispatch(ce, (NSUInteger)w, (NSUInteger)h);
}

bool bs_layer_encode_plan(
    const BsLayerState *st,
    id<MTLCommandBuffer> cb,
    id<MTLTexture> layer_srgb, id<MTLTexture> linear_dst,
    id<MTLBuffer> frame_buf, uint32_t stride_px,
    uint32_t width, uint32_t height,
    const BsLayerPlan *plan,
    bool need_layer_barrier, id<MTLBuffer> glow_ink,
    char *err_buf,
    size_t err_cap
) {
    const long W = (long)width, H = (long)height;
    bool did_barrier = false;
    if (plan->blurred) {
        const long wx0 = ly_clampl(plan->vx0 - 1, 0, W), wx1 = ly_clampl(plan->vx1 + 1, 0, W);
        const long wy0 = ly_clampl(plan->vy0 - 1, 0, H), wy1 = ly_clampl(plan->vy1 + 1, 0, H);
        const long hy0 = ly_clampl(wy0 - plan->reach - 1, 0, H), hy1 = ly_clampl(wy1 + plan->reach + 1, 0, H);
        const BsLayerBlurGpu bh = {
            .dir = { 1.0f, 0.0f, plan->w0, (float)plan->ntaps },
            .d = { width, height, (uint32_t)wx0, (uint32_t)hy0 },
        };
        const BsLayerBlurGpu bv = {
            .dir = { 0.0f, 1.0f, plan->w0, (float)plan->ntaps },
            .d = { width, height, (uint32_t)wx0, (uint32_t)wy0 },
        };
        if (!ly_encode_blur(st->blur, cb, layer_srgb, st->a, &bh, plan->taps, plan->ntaps, wx1 - wx0, hy1 - hy0,
        need_layer_barrier, err_buf, err_cap))
            return false;
        if (!ly_encode_blur(st->blur, cb, st->a, st->b, &bv, plan->taps, plan->ntaps, wx1 - wx0, wy1 - wy0, false, err_buf, err_cap))
            return false;
        did_barrier = true;
    }

    BsLayerGpu gpu = plan->gpu;
    gpu.s[0] = stride_px;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "LayerComp", err_buf, err_cap);
    if (!ce) return false;
    if (need_layer_barrier && !did_barrier) {
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    }
    [ce setComputePipelineState:st->comp[plan->kernel]];
    [ce setTexture:(plan->blurred ? st->b : layer_srgb) atIndex:0];
    if (linear_dst) [ce setTexture:linear_dst atIndex:1];
    else [ce setBuffer:(plan->kernel == LY_SAVE ? plan->matte->buf : frame_buf) offset:0 atIndex:0];
    if (plan->kernel == LY_LINEAR_GLOW) [ce setBuffer:glow_ink offset:0 atIndex:2];
    if (plan->matte && plan->kernel != LY_SAVE) [ce setBuffer:plan->matte->buf offset:0 atIndex:2];
    [ce setBytes:&gpu length:sizeof(gpu) atIndex:1];
    return bs_metal_dispatch(ce, (NSUInteger)(plan->rx1 - plan->rx0), (NSUInteger)(plan->ry1 - plan->ry0));
}

#pragma GCC visibility pop
