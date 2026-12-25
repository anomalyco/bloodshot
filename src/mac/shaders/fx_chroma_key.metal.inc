#include <metal_stdlib>
using namespace metal;
struct ChromaKey {
    float3 screen, axis, side;
    float tolerance, feather, spill, strength;
    uint matte;
};
constant float3 luma = float3(0.2126f, 0.7152f, 0.0722f);

// Only suppress hue in the screen's 120-degree sector. For a green screen the
// axial projection minus the transverse term measures G - max(R,B), up to scale.
inline float3 despill(float4 c, constant ChromaKey &u) {
    float excess = dot(c.rgb, u.axis) - abs(dot(c.rgb, u.side));
    if (excess <= 0.0f || u.spill == 0.0f) return c.rgb;
    float3 clean = c.rgb - excess * (u.axis - dot(u.axis, luma));
    // Non-primary screen hues can push a channel out of gamut. Compress chroma
    // towards equal-luma grey instead of clipping and changing the brightness.
    float lo = min(clean.r, min(clean.g, clean.b)), hi = max(clean.r, max(clean.g, clean.b));
    if (lo < 0.0f || hi > c.a) {
        float y = clamp(dot(c.rgb, luma), 0.0f, c.a);
        float fit = min(y / max(y - lo, 1e-12f), (c.a - y) / max(hi - y, 1e-12f));
        clean = y + (clean - y) * saturate(fit);
    }
    return mix(c.rgb, clean, u.spill);
}

kernel void fx_chroma_key(texture2d<float, access::read> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          constant ChromaKey &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float4 c = src.read(q);
    // BGRA8 quantises colour and alpha separately (e.g. linear(188) > 128/255).
    c.rgb = clamp(c.rgb, 0.0f, c.a);
    float sum = max(c.r + c.g + c.b, max(c.a / 255.0f, 1e-12f));
    // Pairwise differences cancel grey exactly and scale chroma lengths by sqrt(3).
    float3 chroma = (c.rgb - c.gbr) / sum;
    float d = saturate(length(chroma - u.screen) * rsqrt(6.0f)) - u.tolerance;
    float mask = u.feather > 0.0f ? smoothstep(0.0f, u.feather, d) : float(d > 0.0f);
    float keep = mix(1.0f, mask, u.strength);
    float a = c.a * keep;
    if (u.matte) dst.write(float4(a, a, a, 1.0f), q);
    else dst.write(float4(despill(c, u) * keep, a), q);
}
