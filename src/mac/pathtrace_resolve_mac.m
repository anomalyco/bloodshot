// Spatial reconstruction MSL and OIDN Metal pack/unpack bridge (with 3x3 MAD firefly clamping
// and emission-clean bypass for noise-free primary-hit emitters).
#import "pathtrace_internal.h"
#import "pathtrace_oidn.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_resolve(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_resolve.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static id<MTLComputePipelineState> g_oidn_pack_pso[2];
static id<MTLComputePipelineState> g_oidn_unpack_pso[2];

// Alpha and optional bypassed primary-emitter RGB are stored in a dedicated half4 buffer
// (xyz = exact pre-OIDN RGB when bypassed, or x = -1 when filtered; w = alpha) so in-place
// OIDN albedo/normal prefiltering cannot clobber the fourth padding lane of a HALF3/FLOAT3
// strided pixel, and so oidn_unpack never aliases `dst` with `diff`.
// Note: `front` mixes split-glass mirror reflections, sampled direct-sun penumbrae, and
// studio emissive texels, so it is NOT bypassed around OIDN; it is added after the 3x3
// firefly clamp so genuine sharp glints/highlights in `front` are never clamped.
static const char k_oidn_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct OidnParams { uint w, h, flags, ox, oy; };\n"
    "// Bit-level finiteness stays intact under default MTLMathModeFast (options:nil).\n"
    "static inline bool fin1(float v) { return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u; }\n"
    "static inline bool3 fin3_mask(float3 v) { return (as_type<uint3>(v) & 0x7fffffffu) < 0x7f800000u; }\n"
    "static inline float3 fin3(float3 v) { return select(float3(0.0f), v, fin3_mask(v)); }\n"
    "// Hue-preserving fp16 HDR clamp: +Inf saturates to 65000 instead of zeroing a single\n"
    "// overflowing channel (which turns warm highlights blue); any NaN zeroes all three.\n"
    "static inline float3 clamp_hdr3(float3 v) {\n"
    "    uint3 b = as_type<uint3>(v);\n"
    "    if (any((b & 0x7fffffffu) > 0x7f800000u)) return float3(0.0f);\n"
    "    bool3 posInf = (b == 0x7f800000u);\n"
    "    float3 c = select(max(v, 0.0f), float3(0.0f), b >= 0x80000000u);\n"
    "    if (any(posInf)) return select(min(c, 65000.0f), float3(65000.0f), posInf);\n"
    "    float hi = max(c.x, max(c.y, c.z));\n"
    "    return hi > 65000.0f ? min(c * (65000.0f / hi), 65000.0f) : c;\n"
    "}\n"
    "static inline float luma3(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }\n"
    "static inline float3 read_lit(texture2d<half, access::read> diff,\n"
    "                              texture2d<half, access::read> spec,\n"
    "                              float3 albRaw, uint2 sp, bool split) {\n"
    "    float3 d = clamp_hdr3(float3(diff.read(sp).rgb));\n"
    "    if (!split) return d;\n"
    "    float3 s = is_null_texture(spec) ? float3(0.0f) : clamp_hdr3(float3(spec.read(sp).rgb));\n"
    "    return clamp_hdr3(albRaw * d + s);\n"
    "}\n"
    "static inline void sort_asc(thread float *v, uint n) {\n"
    "    for (uint i = 1u; i < n; ++i) {\n"
    "        float key = v[i];\n"
    "        uint j = i;\n"
    "        while (j > 0u && v[j - 1u] > key) { v[j] = v[j - 1u]; --j; }\n"
    "        v[j] = key;\n"
    "    }\n"
    "}\n"
    "static inline float sorted_median(thread const float *v, uint n) {\n"
    "    uint m = n >> 1u;\n"
    "    return (n & 1u) != 0u ? v[m] : 0.5f * (v[m - 1u] + v[m]);\n"
    "}\n"
    "kernel void oidn_pack(texture2d<half, access::read> diff [[texture(0)]],\n"
    "                      texture2d<half, access::read> spec [[texture(1)]],\n"
    "                      texture2d<half, access::read> front [[texture(2)]],\n"
    "                      texture2d<half, access::read> albedo [[texture(3)]],\n"
    "                      texture2d<half, access::read> guide [[texture(4)]],\n"
    "                      device BS_T4 *outColor [[buffer(0)]],\n"
    "                      device BS_T4 *outAlbedo [[buffer(1)]],\n"
    "                      device BS_T4 *outNormal [[buffer(2)]],\n"
    "                      device half4 *outAlpha [[buffer(4)]],\n"
    "                      constant OidnParams &u [[buffer(3)]],\n"
    "                      uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x >= u.w || p.y >= u.h) return;\n"
    "    const bool split = (u.flags & 1u) != 0u;\n"
    "    const bool hasFront = split && (u.flags & 2u) != 0u && !is_null_texture(front);\n"
    "    const bool hasGuides = (u.flags & 4u) != 0u && !is_null_texture(albedo) && !is_null_texture(guide);\n"
    "    const bool mist = (u.flags & 8u) != 0u;\n"
    "    const bool doClamp = (u.flags & 16u) != 0u;\n"
    "    const bool allowBypass = (u.flags & 32u) != 0u;\n"
    "    uint2 sp = p + uint2(u.ox, u.oy);\n"
    "    float4 d = float4(diff.read(sp));\n"
    "    float4 a = hasGuides ? float4(albedo.read(sp)) : float4(1.0f, 1.0f, 1.0f, 0.0f);\n"
    "    float4 g = hasGuides ? float4(guide.read(sp)) : float4(0.0f);\n"
    "    float3 albRaw = fin3(a.rgb);\n"
    "    float3 lit;\n"
    "    float3 f = float3(0.0f);\n"
    "    float alpha;\n"
    "    bool varFinite;\n"
    "    if (split) {\n"
    "        float4 s = is_null_texture(spec) ? float4(0.0f) : float4(spec.read(sp));\n"
    "        lit = clamp_hdr3(albRaw * clamp_hdr3(d.rgb) + clamp_hdr3(s.rgb));\n"
    "        if (hasFront) f = clamp_hdr3(float3(front.read(sp).rgb));\n"
    "        varFinite = fin1(d.w) && fin1(s.w);\n"
    "        alpha = (fin1(d.w) ? d.w : 0.0f) + (fin1(s.w) ? s.w : 0.0f);\n"
    "    } else {\n"
    "        lit = clamp_hdr3(d.rgb);\n"
    "        varFinite = fin1(d.w);\n"
    "        alpha = fin1(d.w) ? d.w : 1.0f;\n"
    "    }\n"
    "    // 3x3 luminance-MAD clamp for isolated HDR fireflies (cap >= 0.4, so cy <= 0.4 skips reads).\n"
    "    // Primary emitters/sky (albedo.w < -0.99 outside lit media) are skipped and excluded from\n"
    "    // neighbor stats; flooring the cap at the second-highest neighbor keeps edges, 2x2+\n"
    "    // highlights, and 1-px-wide bright strips intact while suppressing 1-2 px spikes.\n"
    "    const bool centerEmitter = hasGuides && !mist && fin1(a.w) && a.w < -0.99f;\n"
    "    const float cy = luma3(lit);\n"
    "    if (doClamp && !centerEmitter && cy > 0.4f && u.w >= 2u && u.h >= 2u) {\n"
    "        float ys[8];\n"
    "        uint cnt = 0u;\n"
    "        for (int dy = -1; dy <= 1; ++dy) {\n"
    "            int qy = int(p.y) + dy;\n"
    "            if (qy < 0 || uint(qy) >= u.h) continue;\n"
    "            for (int dx = -1; dx <= 1; ++dx) {\n"
    "                if (dx == 0 && dy == 0) continue;\n"
    "                int qx = int(p.x) + dx;\n"
    "                if (qx < 0 || uint(qx) >= u.w) continue;\n"
    "                uint2 nsp = uint2(uint(qx) + u.ox, uint(qy) + u.oy);\n"
    "                float3 naRaw = float3(1.0f);\n"
    "                if (hasGuides) {\n"
    "                    float4 na = float4(albedo.read(nsp));\n"
    "                    if (!mist && fin1(na.w) && na.w < -0.99f) continue;\n"
    "                    naRaw = fin3(na.rgb);\n"
    "                }\n"
    "                ys[cnt++] = luma3(read_lit(diff, spec, naRaw, nsp, split));\n"
    "            }\n"
    "        }\n"
    "        if (cnt >= 3u) {\n"
    "            sort_asc(ys, cnt);\n"
    "            float med = sorted_median(ys, cnt);\n"
    "            float secondMax = ys[cnt - 2u];\n"
    "            float ds[8];\n"
    "            for (uint i = 0u; i < cnt; ++i) ds[i] = abs(ys[i] - med);\n"
    "            sort_asc(ds, cnt);\n"
    "            float sigma = 1.4826f * sorted_median(ds, cnt);\n"
    "            float floorVal = 0.05f + 0.25f * med;\n"
    "            float cap = max(med + 8.0f * max(sigma, floorVal), secondMax);\n"
    "            if (cy > cap) lit *= (cap / cy);\n"
    "        }\n"
    "    }\n"
    "    // Bypass OIDN only for full-coverage, noise-free, finite-depth primary-hit emitters:\n"
    "    // - a.w < -0.999 and g.xyz == 0 reject partial-coverage AA/DOF surface edges and volume hits;\n"
    "    // - 0 < g.w < 10000 rejects sky misses and pixels with a scattered volume sample;\n"
    "    // - allowBypass is cleared on the host for lit media (mist) and any open-air ior == 1 Medium3D\n"
    "    //   (even unlit), because rays transmitting straight through a null medium record a finite\n"
    "    //   guide.depth (aired + hit.distance) and zero sample variance when all samples transmit;\n"
    "    // - !any(f > 0) rejects stochastic front glints;\n"
    "    // - allowBypass is also cleared on the host when min spp < 2, because average() always\n"
    "    //   reports zero sample variance at 1 spp (so DOF, motion blur and AA edges stay denoised);\n"
    "    // - sample variance (alpha) <= 1e-4 * mean2 (<= 1% relative std error) rejects noisy\n"
    "    //   multi-sample emitter edges, thermal/cryo scatter, and faint alpha cards.\n"
    "    const float mean2 = dot(lit, lit) * (1.0f / 3.0f);\n"
    "    const bool bypass = allowBypass && centerEmitter && a.w < -0.999f &&\n"
    "        all(fin3_mask(g.xyz)) && fin1(g.w) && dot(g.xyz, g.xyz) < 1e-8f && g.w > 0.0f && g.w < 10000.0f &&\n"
    "        !any(f > 0.0f) && varFinite && alpha >= 0.0f && alpha < 64900.0f &&\n"
    "        alpha <= 1e-4f * mean2;\n"
    "    float3 col = clamp_hdr3(lit + f);\n"
    "    float3 oidnCol = col;\n"
    "    float3 oidnAlb = clamp(albRaw, 0.0f, 1.0f);\n"
    "    float3 oidnN = g.xyz;\n"
    "    // Inpaint bypassed emitter border pixels in OIDN's input (color median plus matching\n"
    "    // surface albedo/normal) so bright 1-2 px emitters neither bleed halos nor trigger a\n"
    "    // false albedo=1 irradiance dip on adjacent dark surfaces. Keep the true emitter value\n"
    "    // whenever a neighbor is a partial-coverage AA/DOF edge, glass, or fiber (and in wide\n"
    "    // emitter interiors with cnt == 0) so OIDN does not crush antialiased emitter edges.\n"
    "    if (bypass) {\n"
    "        float rs[8], gs[8], bs[8];\n"
    "        float3 sumAlb = float3(0.0f), sumN = float3(0.0f);\n"
    "        uint cnt = 0u;\n"
    "        bool hasPartial = false;\n"
    "        for (int dy = -1; dy <= 1 && !hasPartial; ++dy) {\n"
    "            int qy = int(p.y) + dy;\n"
    "            if (qy < 0 || uint(qy) >= u.h) continue;\n"
    "            for (int dx = -1; dx <= 1; ++dx) {\n"
    "                if (dx == 0 && dy == 0) continue;\n"
    "                int qx = int(p.x) + dx;\n"
    "                if (qx < 0 || uint(qx) >= u.w) continue;\n"
    "                uint2 nsp = uint2(uint(qx) + u.ox, uint(qy) + u.oy);\n"
    "                float4 na = float4(albedo.read(nsp));\n"
    "                if (fin1(na.w) && na.w < -0.99f) continue;\n"
    "                float3 nn = float4(guide.read(nsp)).xyz;\n"
    "                if (!fin1(na.w) || na.w < 0.0f || !all(fin3_mask(nn)) ||\n"
    "                    nn.z < -1.25f || dot(nn, nn) < 0.9f) {\n"
    "                    hasPartial = true;\n"
    "                    break;\n"
    "                }\n"
    "                float3 naRaw = fin3(na.rgb);\n"
    "                float3 nc = read_lit(diff, spec, naRaw, nsp, split);\n"
    "                rs[cnt] = nc.r; gs[cnt] = nc.g; bs[cnt] = nc.b;\n"
    "                sumAlb += clamp(naRaw, 0.0f, 1.0f);\n"
    "                sumN += nn;\n"
    "                ++cnt;\n"
    "            }\n"
    "        }\n"
    "        if (!hasPartial && cnt > 0u) {\n"
    "            sort_asc(rs, cnt); sort_asc(gs, cnt); sort_asc(bs, cnt);\n"
    "            oidnCol = float3(sorted_median(rs, cnt), sorted_median(gs, cnt), sorted_median(bs, cnt));\n"
    "            float invCnt = 1.0f / float(cnt);\n"
    "            oidnAlb = sumAlb * invCnt;\n"
    "            oidnN = sumN * invCnt;\n"
    "        }\n"
    "    }\n"
    "    alpha = clamp(fin1(alpha) ? alpha : 1.0f, 0.0f, 65000.0f);\n"
    "    uint idx = p.y * u.w + p.x;\n"
    "    outColor[idx] = BS_T4(BS_T3(oidnCol), BS_T1(1.0f));\n"
    "    outAlpha[idx] = half4(bypass ? half3(col) : half3(-1.0h, 0.0h, 0.0h), half(alpha));\n"
    "    if (hasGuides) {\n"
    "        float3 n = oidnN;\n"
    "        if (!all(fin3_mask(n)) || n.z < -1.25f) {\n"
    "            n = float3(0.0f);\n"
    "        } else {\n"
    "            float len = length(n);\n"
    "            if (len > 1.0f) n /= len;\n"
    "            n = clamp(n, -1.0f, 1.0f);\n"
    "        }\n"
    "        outAlbedo[idx] = BS_T4(BS_T3(oidnAlb), BS_T1(0.0f));\n"
    "        outNormal[idx] = BS_T4(BS_T3(n), BS_T1(0.0f));\n"
    "    }\n"
    "}\n"
    "kernel void oidn_unpack(device const BS_T4 *inColor [[buffer(0)]],\n"
    "                        device const half4 *inAlpha [[buffer(1)]],\n"
    "                        texture2d<half, access::write> dst [[texture(0)]],\n"
    "                        constant OidnParams &u [[buffer(2)]],\n"
    "                        uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x >= u.w || p.y >= u.h) return;\n"
    "    uint idx = p.y * u.w + p.x;\n"
    "    half4 saved = inAlpha[idx];\n"
    "    if (((u.flags & 32u) != 0u) && saved.x >= 0.0h) {\n"
    "        dst.write(saved, p + uint2(u.ox, u.oy));\n"
    "        return;\n"
    "    }\n"
    "    float3 c = clamp_hdr3(float3(inColor[idx].rgb));\n"
    "    dst.write(half4(half3(c), saved.w), p + uint2(u.ox, u.oy));\n"
    "}\n";

bool bs_oidn_ensure_pipelines(bool f32, char *err, size_t cap) {
    const int slot = f32 ? 1 : 0;
    if (g_oidn_pack_pso[slot] && g_oidn_unpack_pso[slot]) return true;
    NSString *body = bs_embed_msl(k_oidn_msl, sizeof(k_oidn_msl) - 1u);
    NSString *defs = f32
        ? @"#define BS_T4 float4\n#define BS_T3 float3\n#define BS_T1 float\n"
        : @"#define BS_T4 half4\n#define BS_T3 half3\n#define BS_T1 half\n";
    NSString *src = [defs stringByAppendingString:body];
    if (!g_oidn_pack_pso[slot]) g_oidn_pack_pso[slot] = bs_metal_compile_pipeline(src, @"oidn_pack", err, cap);
    if (!g_oidn_unpack_pso[slot]) g_oidn_unpack_pso[slot] = bs_metal_compile_pipeline(src, @"oidn_unpack", err, cap);
    return g_oidn_pack_pso[slot] && g_oidn_unpack_pso[slot];
}

static bool oidn_rect_fits(id<MTLTexture> tex, uint32_t ox, uint32_t oy, uint32_t w, uint32_t h) {
    return tex && ox < tex.width && oy < tex.height && w <= tex.width - ox && h <= tex.height - oy;
}

static id<MTLCommandBuffer> oidn_run(id<MTLCommandBuffer> cb, id<MTLTexture> diff,
                                     id<MTLTexture> spec, id<MTLTexture> front,
                                     id<MTLTexture> albedo, id<MTLTexture> guide,
                                     id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                     uint32_t w, uint32_t h, bool mist, bool clamp_fireflies,
                                     bool bypass_emitters, char *err, size_t cap) {
    const bool guided = albedo != nil || guide != nil;
    if (!cb || !w || !h || w > 16384u || h > 16384u ||
        !oidn_rect_fits(diff, ox, oy, w, h) || !oidn_rect_fits(dst, ox, oy, w, h) ||
        (guided && (!oidn_rect_fits(albedo, ox, oy, w, h) || !oidn_rect_fits(guide, ox, oy, w, h)))) {
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: invalid texture or dimensions");
        return nil;
    }
    BsOidnScratch scratch = {0};
    double initMs = 0.0;
    if (!bs_oidn_prepare(w, h, guided, mist, &scratch, &initMs, err, cap)) return nil;

    const int psoSlot = scratch.f32 ? 1 : 0;
    const uint32_t flags = (spec ? BS_OIDN_FLAG_SPLIT : 0u) |
                           ((spec && front) ? BS_OIDN_FLAG_FRONT : 0u) |
                           (guided ? BS_OIDN_FLAG_GUIDES : 0u) |
                           (mist ? BS_OIDN_FLAG_MIST : 0u) |
                           (clamp_fireflies ? BS_OIDN_FLAG_CLAMP : 0u) |
                           ((bypass_emitters && guided) ? BS_OIDN_FLAG_BYPASS : 0u);
    const BsOidnParams params = { w, h, flags, ox, oy };
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D OIDN pack", err, cap);
    if (!ce) return nil;
    [ce setComputePipelineState:g_oidn_pack_pso[psoSlot]];
    [ce setTexture:diff atIndex:0];
    [ce setTexture:spec atIndex:1];
    [ce setTexture:front atIndex:2];
    [ce setTexture:albedo atIndex:3];
    [ce setTexture:guide atIndex:4];
    [ce setBuffer:scratch.color offset:0 atIndex:0];
    [ce setBuffer:scratch.albedo offset:0 atIndex:1];
    [ce setBuffer:scratch.normal offset:0 atIndex:2];
    [ce setBytes:&params length:sizeof(params) atIndex:3];
    [ce setBuffer:scratch.alpha offset:0 atIndex:4];
    if (!bs_metal_dispatch(ce, w, h)) return nil;

    if (!bs_oidn_execute(cb, w, h, guided, spec != nil, initMs, err, cap)) return nil;

    id<MTLCommandBuffer> outCb = [bs_metal_queue() commandBuffer];
    if (!outCb) {
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: unpack command buffer unavailable");
        bs_oidn_abort_async();
        return nil;
    }
    ce = bs_metal_compute(outCb, "Scene3D OIDN unpack", err, cap);
    if (!ce) {
        bs_oidn_abort_async();
        return nil;
    }
    [ce setComputePipelineState:g_oidn_unpack_pso[psoSlot]];
    [ce setBuffer:scratch.color offset:0 atIndex:0];
    [ce setBuffer:scratch.alpha offset:0 atIndex:1];
    [ce setBytes:&params length:sizeof(params) atIndex:2];
    [ce setTexture:dst atIndex:0];
    if (!bs_metal_dispatch(ce, w, h)) {
        bs_oidn_abort_async();
        return nil;
    }
    return outCb;
}

id<MTLCommandBuffer> bs_trace_oidn_frame(id<MTLCommandBuffer> cb, id<MTLTexture> diff,
                                         id<MTLTexture> spec, id<MTLTexture> front,
                                         id<MTLTexture> albedo, id<MTLTexture> guide,
                                         id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                         uint32_t w, uint32_t h, bool mist, bool allow_bypass,
                                         char *err, size_t cap) {
    if (!albedo || !guide) {
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: invalid texture or dimensions");
        return nil;
    }
    const bool bypass = allow_bypass && !mist && !bs_maps_has_null_mediums();
    return oidn_run(cb, diff, spec, front, albedo, guide, dst, ox, oy, w, h, mist, true, bypass, err, cap);
}

id<MTLCommandBuffer> bs_trace_oidn(id<MTLCommandBuffer> cb, id<MTLTexture> diff,
                                   id<MTLTexture> spec, id<MTLTexture> front,
                                   id<MTLTexture> albedo, id<MTLTexture> guide,
                                   id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                   uint32_t w, uint32_t h, bool mist, char *err, size_t cap) {
    return bs_trace_oidn_frame(cb, diff, spec, front, albedo, guide, dst, ox, oy, w, h, mist, true, err, cap);
}

id<MTLCommandBuffer> bs_oidn_filter_rgba16f(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                            id<MTLTexture> albedo, id<MTLTexture> normal,
                                            id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                            uint32_t w, uint32_t h, bool clamp_fireflies,
                                            char *err, size_t cap) {
    return oidn_run(cb, src, nil, nil, albedo, normal, dst, ox, oy, w, h, false, clamp_fireflies, false, err, cap);
}

#pragma GCC visibility pop
