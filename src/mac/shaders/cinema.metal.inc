#include <metal_stdlib>
using namespace metal;

// Mirrors `BsCinemaGpu` in src/gpu/cinema_abi.h (checked by tools/layouts/constants.blood).
struct BsCinemaGpu {
    float4 bloom;
    float4 optics;
    float4 amb;
    float4 pos;
    float4 stock;
    float4 look;
    uint4 d;
    uint4 q;
    float4 film0;
    float4 film1;
    float4 film2;
    float4 camera;
    float4 chroma;
};
struct BsCinemaBlurGpu {
    float4 dir;
    uint4 d;
    float taps[96];
};
static_assert(sizeof(BsCinemaGpu) == 208 && __builtin_offsetof(BsCinemaGpu, d) == 96 &&
    __builtin_offsetof(BsCinemaGpu, q) == 112 && __builtin_offsetof(BsCinemaGpu, film0) == 128 &&
    __builtin_offsetof(BsCinemaGpu, camera) == 176 && __builtin_offsetof(BsCinemaGpu, chroma) == 192, "BsCinemaGpu ABI");
static_assert(sizeof(BsCinemaBlurGpu) == 416 && __builtin_offsetof(BsCinemaBlurGpu, taps) == 32, "BsCinemaBlurGpu ABI");

constexpr sampler lin_clamp(coord::normalized, address::clamp_to_edge, filter::linear);

// Compiled under Metal's default fast math, where isfinite() may be folded away.
inline bool cn_nonfin(float v) { return (as_type<uint>(v) & 0x7fffffffu) >= 0x7f800000u; }
inline bool3 cn_nonfin3(float3 v) { return (as_type<uint3>(v) & 0x7fffffffu) >= 0x7f800000u; }
inline float3 cn_fin3(float3 v) { return select(v, float3(0.0f), cn_nonfin3(v)); }
inline float4 cn_fin4(float4 v) { return select(v, float4(0.0f), (as_type<uint4>(v) & 0x7fffffffu) >= 0x7f800000u); }

// Reuses sf_to_srgb from metal_shared.metal.inc (prepended by cinema_mac.m).
inline float3 cn_to_srgb(float3 c) { return sf_to_srgb(cn_fin3(c)); }

inline float3 cn_to_709(float3 c) {
    c = saturate(cn_fin3(c));
    return select(1.099296827f * powr(c, float3(.45f)) - .099296827f,
                  4.5f * c, c < .0180539685f);
}

// Hue- and luminance-preserving saturation in display-linear Rec.709 [0, alpha].
// Shrinks chroma gain uniformly to the gamut boundary when sat_k > 1 would clip a channel.
// Pass pixel alpha for premultiplied 2D RGB (alpha <= 0 leaves RGB unchanged), or 1.0f for opaque plates.
inline float3 cn_apply_saturation(float3 c, float sat_k, float alpha) {
    float a = cn_nonfin(alpha) ? 0.0f : saturate(alpha);
    if (a <= 0.0f) return c;
    float3 s = clamp(cn_fin3(c), 0.0f, a);
    float y = dot(s, float3(0.2126f, 0.7152f, 0.0722f));
    float3 d = s - y;
    float k = sat_k;
    if (k > 1.0f) {
        float mx = max(d.r, max(d.g, d.b));
        float mn = min(d.r, min(d.g, d.b));
        if (mx > 1.0e-6f) k = min(k, (a - y) / mx);
        if (mn < -1.0e-6f) k = min(k, -y / mn);
        k = max(k, 1.0f);
    }
    return clamp(y + d * k, 0.0f, a);
}

// Soft-knee bright pass on the brightest channel: saturated ink blooms like white.
inline float3 cn_bright(float3 c, float th, float knee, float inv_knee4) {
    float m = max(c.r, max(c.g, c.b));
    float soft = clamp(m - th + knee, 0.0f, 2.0f * knee);
    soft = soft * soft * inv_knee4;
    return c * (max(soft, m - th) / max(m, 1.0e-5f));
}

kernel void cinema_extract(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant BsCinemaGpu &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.q.x || gid.y >= p.q.y) return;
    if (cn_nonfin(p.bloom.x) || cn_nonfin(p.bloom.y)) { dst.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid); return; }
    float2 invSize = 1.0f / float2(float(p.d.x), float(p.d.y));
    // Threshold each texel before averaging the 4x4 block (with Karis weighting
    // to keep isolated single-pixel fireflies from blooming into halos).
    float2 uv0 = (float2(gid) * 4.0f + 0.5f) * invSize;
    float th = max(p.bloom.x, 0.0f);
    float knee = min(max(p.bloom.y, 0.0f), 1.0e18f);
    float invKnee4 = 1.0f / (4.0f * knee + 1.0e-5f);
    bool sepHal = p.look.z > 0.0f && !cn_nonfin(p.look.z);
    float hth = sepHal ? max(p.look.z, 0.0f) : 0.0f;
    float hkneeRaw = as_type<float>(p.q.w);
    float hknee = (sepHal && !cn_nonfin(hkneeRaw)) ? min(max(hkneeRaw, 0.0f), 1.0e18f) : 0.0f;
    float invHKnee4 = 1.0f / (4.0f * hknee + 1.0e-5f);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    float3 hacc = float3(0.0f);
    float hwsum = 0.0f;
    for (int y = 0; y < 4; ++y) {
        float vy = uv0.y + float(y) * invSize.y;
        for (int x = 0; x < 4; ++x) {
            float3 s = min(max(cn_fin3(src.sample(lin_clamp, float2(uv0.x + float(x) * invSize.x, vy), level(0.0f)).rgb), 0.0f), 65504.0f);
            float3 b = cn_bright(s, th, knee, invKnee4);
            float w = 1.0f / (1.0f + max(b.r, max(b.g, b.b)));
            acc += b * w;
            wsum += w;
            if (sepHal) {
                float3 hb = cn_bright(s, hth, hknee, invHKnee4);
                float hw = 1.0f / (1.0f + max(hb.r, max(hb.g, hb.b)));
                hacc += hb * hw;
                hwsum += hw;
            }
        }
    }
    float hval = sepHal ? min(dot(min(hacc / max(hwsum, 1.0e-5f), 65504.0f), float3(0.55f, 0.35f, 0.10f)), 65504.0f) : 1.0f;
    dst.write(float4(min(acc / max(wsum, 1.0e-5f), 65504.0f), hval), gid);
}

kernel void cinema_blur(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant BsCinemaBlurGpu &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.d.x || gid.y >= u.d.y) return;
    float2 invSize = 1.0f / float2(float(u.d.x), float(u.d.y));
    float2 uv = (float2(gid) + 0.5f) * invSize;
    float2 dir = u.dir.xy * invSize;
    float4 acc = src.sample(lin_clamp, uv, level(0.0f)) * u.dir.z;
    int n = min(max(int(u.dir.w), 0), 48);
    for (int i = 0; i < n; i++) {
        float2 o = dir * u.taps[2 * i];
        acc += (src.sample(lin_clamp, uv + o, level(0.0f)) + src.sample(lin_clamp, uv - o, level(0.0f))) * u.taps[2 * i + 1];
    }
    dst.write(acc, gid);
}

inline uint cn_hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
// Uniform [0, 1) for lattice point `p` under `seed`.
inline float cn_rand(uint2 p, uint seed) {
    return float(cn_hash(p.x + cn_hash(p.y + seed)) >> 8) * (1.0f / 16777216.0f);
}
// Film grain in about [-1.8, 1.8]: triangular per-pixel noise plus a 2x2 box of a second
// stream, soft clumps two pixels across. Both are stationary (the same variance at every
// pixel), so the grain reads as silver halide and never weaves or beats against the pixel grid.
inline float cn_grain(uint2 gid, uint seed) {
    uint s0 = cn_hash(seed);
    float fine = cn_rand(gid, s0) + cn_rand(gid, s0 ^ 0x9E3779B9U) - 1.0f;
    uint s1 = s0 ^ 0x85EBCA6BU;
    float clump = cn_rand(gid, s1) + cn_rand(gid + uint2(1u, 0u), s1) + cn_rand(gid + uint2(0u, 1u), s1) + cn_rand(gid + uint2(1u, 1u), s1);
    return fine * 0.75f + (clump * 0.5f - 1.0f) * 1.05f;
}
inline float cn_qnoise(float2 p, uint seed) {
    float2 fl = floor(p);
    float2 f = p - fl;
    f = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    uint2 c = uint2(int2(fl) + 1048576);
    uint hy0 = cn_hash(c.y + seed);
    uint hy1 = cn_hash(c.y + 1u + seed);
    float a = mix(float(cn_hash(c.x + hy0) >> 8), float(cn_hash(c.x + 1u + hy0) >> 8), f.x);
    float b = mix(float(cn_hash(c.x + hy1) >> 8), float(cn_hash(c.x + 1u + hy1) >> 8), f.x);
    // L2 normalization keeps variance constant (1/12) between lattice knots and cell centres.
    float2 var = 1.0f - 2.0f * f * (1.0f - f);
    return (mix(a, b, f.y) * (1.0f / 16777216.0f) - 0.5f) * rsqrt(var.x * var.y);
}
// Two rotated octaves of quintic lattice noise (primary dye grain + soft micro-clump),
// RMS-matched to cn_grain so `grain` keeps one intuitive strength scale.
inline float cn_cloud(float2 p, uint seed) {
    float2 shift = float2(cn_rand(uint2(17u, 53u), seed), cn_rand(uint2(97u, 131u), seed)) * 256.0f;
    // Rotate both octaves off the pixel axes (-22.5 deg and +37 deg, 59.5 deg apart).
    float2 q1 = float2(0.9238795f * p.x + 0.3826834f * p.y,
                      -0.3826834f * p.x + 0.9238795f * p.y) + shift;
    float2 q2 = float2(0.7986355f * p.x - 0.6018150f * p.y,
                       0.6018150f * p.x + 0.7986355f * p.y) * 0.52f + shift.yx + float2(31.7f, 19.3f);
    return (cn_qnoise(q1, seed) + 0.55f * cn_qnoise(q2, seed ^ 0x9E3779B9U)) * 1.3077f;
}
inline float3 cn_grain_rgb(uint2 gid, float width, float size_ref, float chroma, uint seed) {
    float gsize = max(max(size_ref, 1.0f) * (width * (1.0f / 1920.0f)), 0.75f);
    uint s = cn_hash(seed ^ 0x243F6A88U);
    float2 p = (float2(gid) + 0.5f) / gsize;
    float luma = cn_cloud(p, s);
    if (chroma <= 0.0f) return float3(luma);
    float3 rgb = float3(
        cn_cloud(p + float2(17.3f, 5.1f), s ^ 0x85EBCA6BU),
        cn_cloud(p + float2(3.7f, 29.9f), s ^ 0xC2B2AE35U),
        cn_cloud(p + float2(41.1f, 13.7f), s ^ 0x27D4EB2FU)
    );
    float norm = rsqrt(max(1.0f - 2.0f * chroma * (1.0f - chroma), 0.25f));
    float3 dye_wt = mix(float3(1.0f), float3(1.06f, 0.92f, 1.12f), chroma);
    return mix(float3(luma), rgb, chroma) * (norm * dye_wt);
}
inline float cn_seed_tri(uint seed, uint salt_a, uint salt_b) {
    float a = float(cn_hash(seed ^ salt_a) >> 8) * (1.0f / 16777216.0f);
    float b = float(cn_hash(seed ^ salt_b) >> 8) * (1.0f / 16777216.0f);
    return a + b - 1.0f;
}
// The printed sheet (blood-lang.org's .bs-ink-grain and .bs-ink-paper): feTurbulence fractalNoise
// at 0.85 cycles per point, two octaves, three channels taken to grey by luminance. It is a pure
// function of the pixel, so the print never moves.
inline float cn_vnoise(float2 p, uint seed) {
    float2 i = floor(p);
    float2 f = p - i;
    f = f * f * (3.0f - 2.0f * f);
    uint2 c = uint2(int2(i) + 8192);
    float a = mix(cn_rand(c, seed), cn_rand(c + uint2(1u, 0u), seed), f.x);
    float b = mix(cn_rand(c + uint2(0u, 1u), seed), cn_rand(c + uint2(1u, 1u), seed), f.x);
    return mix(a, b, f.y);
}
inline float cn_tooth(float2 p, uint seed) {
    float3 n;
    for (uint ch = 0u; ch < 3u; ch++) {
        uint s = cn_hash(seed * 3u + ch + 1u);
        n[ch] = (cn_vnoise(p, s) + 0.5f * cn_vnoise(p * 2.0f + 7.31f, s ^ 0x68E31DA4U)) * (1.0f / 1.5f);
    }
    // Value noise spreads about 1.4x wider than feTurbulence's gradient noise: narrow it to match.
    return 0.5f + (dot(n, float3(0.2126f, 0.7152f, 0.0722f)) - 0.5f) * 0.7f;
}

kernel void cinema_tooth_bake(
    texture2d<float, access::write> dst [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint W = dst.get_width(), H = dst.get_height();
    if (gid.x >= W || gid.y >= H) return;
    float2 tp = (float2(gid) + 0.5f) * (0.425f * 1080.0f / float(H));
    float speck = clamp(4.0f * cn_tooth(tp, 4u) - 1.1f, 0.0f, 1.0f);
    float paper = clamp(2.6f - 4.0f * cn_tooth(tp, 9u), 0.0f, 1.0f);
    dst.write(float4(speck, paper, 0.0f, 0.0f), gid);
}

// FILM
kernel void cinema_resolve(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::sample> bloom [[texture(1)]],
    texture2d<float, access::sample> hal [[texture(2)]],
texture2d<float, access::read> ink [[texture(4)]],
    texture2d<float, access::sample> spikes [[texture(5)]],
    texture2d<float, access::read> tooth [[texture(6)]],
    texture2d<float, access::write> dst [[texture(3)]],
    constant BsCinemaGpu &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint W = p.d.x;
    uint H = p.d.y;
    if (gid.x >= W || gid.y >= H) return;
    // Deferred FFmpeg capture (avwriter_capture_mac.m). Only the transient
    // sRGB UI can disappear when the canvas swaps buffers. Keep those exact
    // samples; the linear plate and shutter sums remain in their own textures.
    if (dst.get_num_mip_levels() > 1) {
        float4 ui = CN_LINEAR ? ink.read(gid) : src.read(gid);
        dst.write(float4(cn_to_srgb(ui.rgb),ui.a),gid);
        return;
    }
    // The opaque RGB48LE target is three R16Unorm samples per pixel.
    bool wide = dst.get_width() == 3*W || dst.get_height() == 3*H;
    float2 size = float2(float(W), float(H));
    float2 uv = (float2(gid) + 0.5f) / size;
    float asp = p.pos.z;
    // Offset from the optical centre in frame heights; r2 is 1 at the corners.
    float2 dc = (uv - 0.5f) * float2(asp, 1.0f);
    float r2 = dot(dc, dc) / (0.25f * (asp * asp + 1.0f));
    float2 sample_uv = uv;
    bool warped = false;
    if (CN_LINEAR) {
        float k1 = p.film1.x;
        if (k1 != 0.0f) {
            float overscan = k1 < 0.0f ? (1.0f / (1.0f - k1)) : 1.0f;
            sample_uv = 0.5f + (uv - 0.5f) * ((1.0f - k1 * r2) * overscan);
            warped = true;
        }
        if (p.film2.z > 0.0f && p.d.z != 0u) {
            float amp = p.film2.z * (size.x * (1.0f / 1920.0f));
            float2 wpx = float2(cn_seed_tri(p.d.z, 0xA511E9B3U, 0x63D83595U),
                                cn_seed_tri(p.d.z, 0xD1B54A35U, 0x94D049BBU)) * amp;
            sample_uv += wpx / size;
            warped = true;
        }
    }
    float4 c0 = warped ? cn_fin4(src.sample(lin_clamp, sample_uv, level(0.0f))) : cn_fin4(src.read(gid));
    // Explicit optical camera row (src/gpu/cinema_abi.h): (enabled, veiling, exposure_ev, sensor_curve).
    bool optical = CN_LINEAR && p.camera.x > 0.5f;
    if (CN_LINEAR && !optical) c0.rgb = clamp(c0.rgb, -65504.0f, 65504.0f);
    float4 stock = CN_LINEAR ? p.stock : float4(0);
    float3 col = c0.rgb;
    if (stock.w > 0) {
        float3 sp = negative_spread(src,sample_uv,size,col,stock.w);
        col = select(clamp(sp, -65504.0f, 65504.0f), col, cn_nonfin3(sp));
    }
    if (CN_LINEAR && (p.film0.z > 0.0f || p.film0.w > 0.0f)) {
        float sigma = (p.film0.z + p.film0.w * r2) * (size.x * (1.0f / 1920.0f));
        if (sigma > 0.01f) col = cn_mtf_soften(src, sample_uv, size, col, sigma);
    }
    if (p.optics.x > 0.0f) {
        // Lateral dispersion grows with r^2: red lands farther out, blue closer in.
        float2 radial = dc / max(length(dc), 1.0e-6f);
        float2 tangent = float2(-radial.y, radial.x) * smoothstep(.88f,1.f,sqrt(r2));
        float2 off = mix(radial*r2,tangent,stock.x) * p.optics.x / size;
        if (any(off!=0)) {
            float sr = src.sample(lin_clamp, sample_uv - off, level(0.0f)).r;
            float sb = src.sample(lin_clamp, sample_uv + off, level(0.0f)).b;
            if (!cn_nonfin(sr)) col.r += clamp(sr, -65504.0f, 65504.0f) - c0.r;
            if (!cn_nonfin(sb)) col.b += clamp(sb, -65504.0f, 65504.0f) - c0.b;
            col = max(col,0.f);
        }
    }
    if (p.amb.r > 0.0f || p.amb.g > 0.0f || p.amb.b > 0.0f) {
        // A soft key light screened over the frame: it lifts the void, never the highlights.
        float2 ad = (uv - p.pos.xy) * float2(asp, 1.0f);
        float3 a = p.amb.rgb * exp(-dot(ad, ad) * p.amb.w);
        col += a * (1.0f - clamp(col, 0.0f, 1.0f));
    }
    float2 quv = warped ? (sample_uv * size / (4.0f * float2(float(p.q.x), float(p.q.y))))
                        : ((float2(gid) + 0.5f) / (4.0f * float2(float(p.q.x), float(p.q.y))));
    if (optical) {
        // The final expansion already mixed sharp light with scattered
        // light. Any explicit aberrations act on the remaining sharp share.
        float sharp = 1.f - saturate(p.camera.y);
        float3 base_b = warped ? cn_fin3(bloom.sample(lin_clamp, sample_uv, level(0.0f)).rgb) : cn_fin3(bloom.read(gid).rgb);
        col = base_b + sharp*(col-c0.rgb);
    } else if (p.pos.w >= 1.0f) {
        float2 halfUV = warped ? (sample_uv * size / (2.0f * float2(bloom.get_width(), bloom.get_height())))
                               : ((float2(gid) + 0.5f) / (2.0f * float2(bloom.get_width(), bloom.get_height())));
        float4 light = cn_fin4(bloom.sample(lin_clamp, halfUV, level(0.0f)));
        bool customHal = p.chroma.x >= 0.0f;
        float3 red = customHal ? p.chroma.xyz : mix(float3(1,.095f,.035f),float3(1,.025f,.009f),stock.x);
        if (!customHal && CN_LINEAR && p.film2.y > 0.0f) red = mix(red, float3(1.0f, 0.14f, 0.028f), p.film2.y * 0.55f);
        // When a dedicated halation threshold is set, keep light.a isolated from the bloom-thresholded RGB channel.
        float stain = p.look.z > 0.0f ? light.a : mix(light.a,.3f*light.a+.7f*light.r,stock.x);
        col += light.rgb * p.bloom.z + red * (stain * p.bloom.w);
    } else if (p.bloom.z > 0.0f || p.bloom.w > 0.0f) {
        float4 tail4 = cn_fin4(hal.sample(lin_clamp, quv, level(0.0f)));
        float3 tail = tail4.rgb;
        // Bloom: a tight core and a tail twice as wide, the shape of a lens's point spread.
        col += mix(cn_fin3(bloom.sample(lin_clamp, quv, level(0.0f)).rgb), tail, 0.45f) * p.bloom.z;
        // Halation: highlight energy scattered back through the film base (defaults to warm red).
        float hstain = p.look.z > 0.0f ? tail4.a : dot(tail, float3(0.55f, 0.35f, 0.10f));
        float3 htint = p.chroma.x >= 0.0f ? p.chroma.xyz : float3(1.0f, 0.26f, 0.08f);
        col += htint * (hstain * p.bloom.w);
    }
    if (CN_LINEAR && !optical && p.pos.w >= 1.0f) {
        if (p.look.w > 0.0f) col += cn_fin3(aperture(spikes,hal,sample_uv,p.pos.w-1,size,stock.x,p.q.z!=0)) * p.look.w;
        if (stock.y+stock.z>0) col += cn_fin3(coated_lens(hal.read(uint2(0)),sample_uv,size,stock.y,stock.z));
    }
    if (p.optics.y > 0.0f) {
        // Cosine-fourth falloff: cos^4(theta) with tan^2(theta) = k^2 r^2.
        float v = 1.0f / (1.0f + p.optics.y * r2);
        col *= v * v;
    }
    float titleMask = 0;
    bool rgb_grain = p.film0.x > 0.0f || p.film0.y > 0.0f;
    if (CN_LINEAR) {
        float4 title = cn_fin4(ink.read(gid));
        titleMask = title.a * (rgb_grain ? 1.0f : stock.x);
        float3 exposed = optical ? sensor_exposure(cn_fin3(col), p.camera.z, p.camera.w)
                                 : clamp(cn_fin3(col), -65504.0f, 65504.0f);
        if (p.film2.w > 0.0f && p.d.z != 0u) {
            float fg = max(1.0f + cn_seed_tri(p.d.z, 0x3C6EF372U, 0xBB67AE85U) * p.film2.w, 0.5f);
            exposed *= fg;
        }
        if (p.film1.w > 0.0f) exposed = cn_subtractive_dye(exposed, p.film1.w);
        float3 negative = p.look.y > 0.5f ? agx_ocio(exposed, p.look.x) : agx(exposed, p.look.x);
        if (stock.x>0) negative = mix(negative,release_print(negative),stock.x);
        if (p.film2.x != 0.0f || p.film1.y > 0.0f) {
            negative = cn_print_chemistry(negative, p.film2.x, p.film1.y, p.film1.z);
        }
        if (p.chroma.w != 1.0f) negative = cn_apply_saturation(negative, p.chroma.w, 1.0f);
        col = title.rgb + negative * (1.0f - title.a);
        c0.a = 1.0f;
    } else if (p.chroma.w != 1.0f) {
        col = cn_apply_saturation(col, p.chroma.w, c0.a);
    }
    if (CN_FLOAT_OUT && !CN_TOOTH && p.optics.z <= 0.0f) {
        // Stay in linear light for the float canvas; film_output encodes and dithers once.
        dst.write(float4(saturate(cn_fin3(col)), saturate(c0.a)), gid);
        return;
    }
    float3 e = wide ? cn_to_709(col) : cn_to_srgb(col);
    if (CN_TOOTH) {
        // Specks of worn ink multiplied over everything, then the paper's tooth screened on top.
        float2 sp = tooth.read(gid).rg;
        e *= 1.0f - 0.24f * p.optics.w * (1.0f - sp.x);
        e += 0.025f * p.optics.w * sp.y * (1.0f - e);
    }
    if (p.optics.z > 0.0f) {
        float L = dot(e, float3(0.2126f, 0.7152f, 0.0722f));
        if (rgb_grain) {
            float shadow_in = smoothstep(0.0f, 0.14f, L);
            float hi_out = 1.0f - smoothstep(0.45f, 1.0f, L);
            float l2 = L * L;
            float dye_w = shadow_in * (0.20f + 0.80f * hi_out) * (1.0f - l2 * l2) * (1.0f - titleMask);
            e += cn_grain_rgb(gid, size.x, p.film0.x, p.film0.y, p.d.z) * (p.optics.z * dye_w);
        } else {
            // Monochrome grain, strongest in the shadows and midtones and gone at white.
            float wgt = (1.0f - L * L) * (0.4f + 0.6f * smoothstep(0.0f, 0.2f, L));
            float dye = sqrt(saturate(4*L*(1-L)))*smoothstep(.015f,.19f,L);
            wgt = mix(wgt,dye,stock.x)*(1-titleMask);
            e += cn_grain(gid, p.d.z) * p.optics.z * wgt;
        }
    }
    if (CN_FLOAT_OUT) {
        // Tooth and grain are shaped in sRGB; return to linear without 8-bit quantization.
        dst.write(float4(sf_to_lin(saturate(e)), saturate(c0.a)), gid);
        return;
    }
    if (wide) {
        // Quantize only at 16 bits, after the look and grain. FFmpeg
        // receives full-range R'G'B' and does the 10-bit range conversion.
        for (uint i=0; i<3; ++i) {
            uint j = 3*gid.x+i;
            uint2 p16 = dst.get_width()==W ? uint2(j%W,3*gid.y+j/W) : uint2(j,gid.y);
            dst.write(float4(saturate(e[i])),p16);
        }
        return;
    }
    // Screen-static TPDF dither from white noise (an ordered pattern moires when a player
    // scales the frame), fading out within one code of black and white so both stay exact.
    // Independent R/G/B TPDF draws break up Cb/Cr banding on coloured gradients while keeping
    // strictly neutral greys exact (R == G == B) so monochrome film grain never picks up tint.
    float3 rawD = float3(cn_rand(gid, 0x51ED270BU) - cn_rand(gid, 0xB5297A4DU),
                         cn_rand(gid, 0x68E31DA4U) - cn_rand(gid, 0x1B873593U),
                         cn_rand(gid, 0xA24BAED4U) - cn_rand(gid, 0x9E3779B1U));
    float chroma = max(e.r, max(e.g, e.b)) - min(e.r, min(e.g, e.b));
    float3 delta = mix(float3(rawD.x), rawD, smoothstep(1.0e-4f, 1.0f / 255.0f, chroma));
    float3 v = clamp(e, 0.0f, 1.0f) * 255.0f;
    float3 o = clamp(floor(v + delta * clamp(min(v, 255.0f - v), 0.0f, 1.0f) + 0.5f), 0.0f, 255.0f);
    float a8 = clamp(floor(c0.a * 255.0f + 0.5f), 0.0f, 255.0f);
    dst.write(float4(o, a8) * (1.0f / 255.0f), gid);
}
