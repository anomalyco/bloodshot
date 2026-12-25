#include <metal_stdlib>
using namespace metal;
constexpr sampler bilinear(coord::normalized, address::clamp_to_edge, filter::linear);

// Compiled under Metal's default fast math, where isfinite() may be folded away.
inline bool bl_nonfin(float v) { return (as_type<uint>(v) & 0x7fffffffu) >= 0x7f800000u; }
inline float3 bl_finite_pos(float3 v) {
    return max(select(v, float3(0.0f), (as_type<uint3>(v) & 0x7fffffffu) >= 0x7f800000u), 0.0f);
}

struct BloomKey {
    float4 b;
    float4 h;
};

kernel void bloom_extract(texture2d<float, access::read> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          constant BloomKey &key [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= dst.get_width() || p.y >= dst.get_height()) return;
    float4 k = key.b;
    if (bl_nonfin(k.x) || bl_nonfin(k.y)) { dst.write(float4(0.0f), p); return; }
    float th = max(k.x, 0.0f);
    float knee = min(max(k.y, 0.0f), 1.0e18f);
    float denom = 4.0f * knee;
    bool sepHal = k.w > 0.0f && !bl_nonfin(key.h.x) && !bl_nonfin(key.h.y);
    float hth = sepHal ? max(key.h.x, 0.0f) : 0.0f;
    float hknee = sepHal ? min(max(key.h.y, 0.0f), 1.0e18f) : 0.0f;
    float hdenom = 4.0f * hknee;
    uint2 last = uint2(src.get_width(), src.get_height()) - 1u;
    float3 sum = 0.0f;
    float3 hsum = 0.0f;
    // Decode sRGB and threshold EACH sample. A single hot filament survives a dark 2x2.
    for (uint i = 0; i < 4; ++i) {
        float3 c = min(bl_finite_pos(src.read(min(2u*p + uint2(i & 1u, i >> 1u), last)).rgb), 262016.0f);
        float peak = max(c.r, max(c.g, c.b));
        float lift = k.z > 0.0f ? 1.0f : 1.0f + 2.0f*peak*peak;
        float invPeak = 1.0f / max(peak, 1e-5f);
        float soft = clamp(peak - th + knee, 0.0f, 2.0f*knee);
        float excess = max(peak - th, denom > 0.0f ? (soft*soft) / denom : 0.0f);
        // Only the legacy canvas is display-referred. Expand its highlight shoulder for optical exposure;
        // preserve hue and let values above 1 travel unclipped until the final grade.
        sum += c * (excess * invPeak) * lift;
        if (sepHal) {
            float hsoft = clamp(peak - hth + hknee, 0.0f, 2.0f*hknee);
            float hexcess = max(peak - hth, hdenom > 0.0f ? (hsoft*hsoft) / hdenom : 0.0f);
            hsum += c * (hexcess * invPeak) * lift;
        }
    }
    float3 light = min(sum * 0.25f, 65504.0f);
    float3 hlight = sepHal ? min(hsum * 0.25f, 65504.0f) : light;
    dst.write(float4(light, min(dot(hlight, float3(0.65f, 0.27f, 0.08f)), 65504.0f)), p);
}

kernel void bloom_reduce(texture2d<float> src [[texture(0)]],
                         texture2d<float, access::write> dst [[texture(1)]],
                         uint2 p [[thread_position_in_grid]]) {
    uint2 size = uint2(dst.get_width(), dst.get_height());
    if (any(p >= size)) return;
    float2 uv = (float2(p)+0.5f) / float2(size);
    float2 d = 1.0f / float2(src.get_width(), src.get_height());
    float2 e = float2(d.x, -d.y);
    float4 v = 4.0f*src.sample(bilinear, uv);
    v += src.sample(bilinear, uv+d) + src.sample(bilinear, uv-d);
    v += src.sample(bilinear, uv+e) + src.sample(bilinear, uv-e);
    dst.write(v * 0.125f, p);
}

kernel void bloom_expand(texture2d<float> src [[texture(0)]],
                         texture2d<float, access::write> dst [[texture(1)]],
                         texture2d<float, access::read> detail [[texture(2)]],
                         constant float4 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    uint2 size = uint2(dst.get_width(), dst.get_height());
    if (any(p >= size)) return;
    float2 uv = (float2(p)+0.5f) / float2(size);
    float2 d = 0.5f / float2(src.get_width(), src.get_height());
    float2 e = float2(d.x, -d.y);
    float2 x = float2(2.0f*d.x, 0.0f), y = float2(0.0f, 2.0f*d.y);
    float4 v = src.sample(bilinear, uv+d) + src.sample(bilinear, uv-d)
             + src.sample(bilinear, uv+e) + src.sample(bilinear, uv-e);
    v = (2.0f*v + src.sample(bilinear, uv+x) + src.sample(bilinear, uv-x)
                + src.sample(bilinear, uv+y) + src.sample(bilinear, uv-y)) / 12.0f;
    if (k.y > 0.0f) {
        // Horizontal wings on the lens only. The film scatters isotropically behind it.
        float3 wings = 0.0f;
        for (int j = 1; j <= 4; ++j) {
            float2 off = x * (float(j) * (0.65f + 0.25f*k.y));
            wings += (5.0f-float(j)) * (src.sample(bilinear, uv+off).rgb + src.sample(bilinear, uv-off).rgb);
        }
        v.rgb = mix(v.rgb, wings * 0.05f, k.y / (k.y + 2.0f));
    }
    // Unit DC gain at any depth. The red emulsion keeps more of the distant levels.
    float4 w = float4(k.x * 0.71f, k.x * 0.71f, k.x * 0.71f, k.z * k.w);
    dst.write(mix(detail.read(p), v, w), p);
}
