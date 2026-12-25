#include <metal_stdlib>
using namespace metal;
struct Secondary { float4 wheel, sat, ev, trim; };

// Signed distance outside a closed range. No division at a hard edge.
// Keep closed, hard endpoints inclusive across float rounding (especially 0/360).
inline float falloff(float d, float w, float epsilon) {
    if (w == 0.0f) return d <= epsilon ? 1.0f : 0.0f;
    if (d <= 0.0f) return 1.0f;
    if (d >= w) return 0.0f;
    float t = d / w;
    return 1.0f - t*t*(3.0f - 2.0f*t);
}

kernel void fx_hsl_secondary(texture2d<float, access::read> src [[texture(0)]],
                             texture2d<float, access::write> dst [[texture(1)]],
                             constant Secondary &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float4 p = src.read(q);
    p = select(p, float4(0.0f), (as_type<uint4>(p) & 0x7fffffffu) >= 0x7f800000u);
    if (p.a <= 0.0f) { dst.write(float4(0.0f), q); return; }
    const float3 Y = float3(0.2126f, 0.7152f, 0.0722f);
    // Subtract only the negative pedestal from an earlier signed grade. Alpha
    // and exposure cancel in both ratios. Absolute EV alone needs straight Y.
    float base = min(0.0f, min3(p.r, p.g, p.b));
    float3 v = sqrt(max(p.rgb - base, 0.0f));
    float hi = max3(v.r, v.g, v.b), lo = min3(v.r, v.g, v.b), c = hi - lo;
    float y = dot(p.rgb, Y);
    float h = 0.0f, s = 0.0f, key = 0.0f;
    if (c > hi * 1e-6f && y > 0.0f) {
        s = saturate(c / (hi + lo));
        h = hi == v.r ? (v.g - v.b)/c :
            hi == v.g ? 2.0f + (v.b - v.r)/c : 4.0f + (v.r - v.g)/c;
        float delta = 60.0f*h - u.wheel.x;
        float d = abs(delta - 360.0f * round(delta / 360.0f));
        key = falloff(d - u.wheel.y, u.wheel.z, 1e-4f);
        key *= falloff(u.sat.x - s, min(u.sat.x, u.sat.z), 1e-6f);
        key *= falloff(s - u.sat.y, u.sat.z, 1e-6f);
        if (u.ev.x > -24.0f || u.ev.y < 24.0f) {
            float ev = log2(max(y / (0.18f * p.a), 1e-20f));
            if (u.ev.x > -24.0f) key *= falloff(u.ev.x - ev, u.ev.z, 1e-5f);
            if (u.ev.y < 24.0f) key *= falloff(ev - u.ev.y, u.ev.z, 1e-5f);
        }
    }
    if (u.sat.w != 0.0f) key = 1.0f - key;
    // Preview the selection before creative mix, on the original coverage.
    if (u.ev.w != 0.0f) { dst.write(float4(float3(key * p.a), p.a), q); return; }
    if (key == 0.0f) { dst.write(p, q); return; }
    float3 wet = p.rgb;
    if (s > 0.0f && (u.wheel.w != 0.0f || u.trim.x != 1.0f)) {
        // Rebuild the HSL spoke at L=1/2, then restore linear luminance.
        float3 phase = fract((h + u.wheel.w)/6.0f + float3(0.0f, 2.0f/3.0f, 1.0f/3.0f));
        float3 spoke = saturate(abs(6.0f*phase - 3.0f) - 1.0f);
        float3 rgb = 1.0f + saturate(s * u.trim.x) * (2.0f*spoke - 1.0f);
        rgb *= rgb;
        wet = base + rgb * ((y - base) / dot(rgb, Y));
    }
    // Match the grade pass's scene-linear headroom even across stacked gains.
    wet = clamp(wet * u.trim.y, -65504.0f * p.a, 65504.0f * p.a);
    float w = key * u.trim.z;
    dst.write(float4(w == 1.0f ? wet : mix(p.rgb, wet, w), p.a), q);
}
