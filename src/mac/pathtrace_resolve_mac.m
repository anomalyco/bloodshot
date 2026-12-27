// Spatial reconstruction MSL and OIDN Metal pack/unpack bridge (with 3x3 MAD firefly clamping).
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

// Alpha is stored in a dedicated float buffer so in-place OIDN albedo/normal prefiltering
// cannot clobber the fourth padding lane of a HALF3/FLOAT3 strided pixel.
// Note: `front` mixes split-glass mirror reflections, sampled direct-sun penumbrae, and
// studio emissive texels, so it is NOT bypassed around OIDN; it is added after the 3x3
// firefly clamp so genuine sharp glints/highlights in `front` are never clamped.
static const char k_oidn_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct OidnParams { uint w, h, flags, ox, oy; };\n"
    "static inline float3 fin3(float3 v) { return select(float3(0.0f), v, isfinite(v)); }\n"
    "static inline float luma3(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }\n"
    "static inline float3 read_lit(texture2d<half, access::read> diff,\n"
    "                              texture2d<half, access::read> spec,\n"
    "                              float3 albRaw, uint2 sp, bool split) {\n"
    "    float3 d = fin3(float3(diff.read(sp).rgb));\n"
    "    if (!split) return clamp(d, 0.0f, 65000.0f);\n"
    "    float3 s = is_null_texture(spec) ? float3(0.0f) : fin3(float3(spec.read(sp).rgb));\n"
    "    return clamp(fin3(albRaw * d + s), 0.0f, 65000.0f);\n"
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
    "                      device float *outAlpha [[buffer(4)]],\n"
    "                      constant OidnParams &u [[buffer(3)]],\n"
    "                      uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x >= u.w || p.y >= u.h) return;\n"
    "    const bool split = (u.flags & 1u) != 0u;\n"
    "    const bool hasFront = split && (u.flags & 2u) != 0u && !is_null_texture(front);\n"
    "    const bool hasGuides = (u.flags & 4u) != 0u && !is_null_texture(albedo) && !is_null_texture(guide);\n"
    "    const bool mist = (u.flags & 8u) != 0u;\n"
    "    const bool doClamp = (u.flags & 16u) != 0u;\n"
    "    uint2 sp = p + uint2(u.ox, u.oy);\n"
    "    float4 d = float4(diff.read(sp));\n"
    "    float4 a = hasGuides ? float4(albedo.read(sp)) : float4(1.0f, 1.0f, 1.0f, 0.0f);\n"
    "    float3 albRaw = fin3(a.rgb);\n"
    "    float3 lit;\n"
    "    float3 f = float3(0.0f);\n"
    "    float alpha;\n"
    "    if (split) {\n"
    "        float4 s = is_null_texture(spec) ? float4(0.0f) : float4(spec.read(sp));\n"
    "        lit = clamp(fin3(albRaw * fin3(d.rgb) + fin3(s.rgb)), 0.0f, 65000.0f);\n"
    "        if (hasFront) f = clamp(fin3(float3(front.read(sp).rgb)), 0.0f, 65000.0f);\n"
    "        alpha = (isfinite(d.w) ? d.w : 0.0f) + (isfinite(s.w) ? s.w : 0.0f);\n"
    "    } else {\n"
    "        lit = clamp(fin3(d.rgb), 0.0f, 65000.0f);\n"
    "        alpha = isfinite(d.w) ? d.w : 1.0f;\n"
    "    }\n"
    "    // 3x3 luminance-MAD clamp for isolated HDR fireflies (cap >= 0.4, so cy <= 0.4 skips reads).\n"
    "    // Primary emitters/sky (albedo.w < -0.99 outside lit media) are skipped and excluded from\n"
    "    // neighbor stats; flooring the cap at the second-highest neighbor keeps edges, 2x2+\n"
    "    // highlights, and 1-px-wide bright strips intact while suppressing 1-2 px spikes.\n"
    "    const bool centerEmitter = hasGuides && !mist && isfinite(a.w) && a.w < -0.99f;\n"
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
    "                    if (!mist && isfinite(na.w) && na.w < -0.99f) continue;\n"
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
    "    float3 col = clamp(fin3(lit + f), 0.0f, 65000.0f);\n"
    "    alpha = clamp(isfinite(alpha) ? alpha : 1.0f, 0.0f, 65000.0f);\n"
    "    uint idx = p.y * u.w + p.x;\n"
    "    outColor[idx] = BS_T4(BS_T3(col), BS_T1(1.0f));\n"
    "    outAlpha[idx] = alpha;\n"
    "    if (hasGuides) {\n"
    "        float3 alb = clamp(albRaw, 0.0f, 1.0f);\n"
    "        float3 n = float4(guide.read(sp)).xyz;\n"
    "        if (!all(isfinite(n)) || n.z < -1.25f) {\n"
    "            n = float3(0.0f);\n"
    "        } else {\n"
    "            float len = length(n);\n"
    "            if (len > 1.0f) n /= len;\n"
    "            n = clamp(n, -1.0f, 1.0f);\n"
    "        }\n"
    "        outAlbedo[idx] = BS_T4(BS_T3(alb), BS_T1(0.0f));\n"
    "        outNormal[idx] = BS_T4(BS_T3(n), BS_T1(0.0f));\n"
    "    }\n"
    "}\n"
    "kernel void oidn_unpack(device const BS_T4 *inColor [[buffer(0)]],\n"
    "                        device const float *inAlpha [[buffer(1)]],\n"
    "                        texture2d<half, access::write> dst [[texture(0)]],\n"
    "                        constant OidnParams &u [[buffer(2)]],\n"
    "                        uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x >= u.w || p.y >= u.h) return;\n"
    "    uint idx = p.y * u.w + p.x;\n"
    "    float3 c = clamp(fin3(float3(inColor[idx].rgb)), 0.0f, 65000.0f);\n"
    "    dst.write(half4(half3(c), half(inAlpha[idx])), p + uint2(u.ox, u.oy));\n"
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
                                     char *err, size_t cap) {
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
                           (clamp_fireflies ? BS_OIDN_FLAG_CLAMP : 0u);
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

id<MTLCommandBuffer> bs_trace_oidn(id<MTLCommandBuffer> cb, id<MTLTexture> diff,
                                   id<MTLTexture> spec, id<MTLTexture> front,
                                   id<MTLTexture> albedo, id<MTLTexture> guide,
                                   id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                   uint32_t w, uint32_t h, bool mist, char *err, size_t cap) {
    if (!albedo || !guide) {
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: invalid texture or dimensions");
        return nil;
    }
    return oidn_run(cb, diff, spec, front, albedo, guide, dst, ox, oy, w, h, mist, true, err, cap);
}

id<MTLCommandBuffer> bs_oidn_filter_rgba16f(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                            id<MTLTexture> albedo, id<MTLTexture> normal,
                                            id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                            uint32_t w, uint32_t h, bool clamp_fireflies,
                                            char *err, size_t cap) {
    return oidn_run(cb, src, nil, nil, albedo, normal, dst, ox, oy, w, h, false, clamp_fireflies, err, cap);
}

#pragma GCC visibility pop
