#include <metal_stdlib>
using namespace metal;
struct Project {
    float4 col[3];
    float4 edge[5];
    float4 crop;
};
constexpr sampler bilinear(coord::pixel, address::clamp_to_edge, filter::linear);
kernel void fx_project(texture2d<float, access::sample> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       constant Project &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float3 p = float3(float2(q) + 0.5f, 1.0f);
    float3 c0 = u.col[0].xyz, c1 = u.col[1].xyz, c2 = u.col[2].xyz;
    float3 peak = max(max(abs(c0), abs(c1)), abs(c2));
    if (max3(peak.x, peak.y, peak.z) > 1e16f) {
        // Homographies are scale-invariant; keep c0..c2 <= 1e16 so h never overflows float.
        c0 *= 0x1.0p-80f;
        c1 *= 0x1.0p-80f;
        c2 *= 0x1.0p-80f;
    }
    float3 h = c0 * p.x + c1 * p.y + c2;
    float coverage = 1.0f;
    for (uint i = 0; i < 5; ++i)
        coverage *= saturate(dot(u.edge[i].xyz, p) + 0.5f);
    if (!(h.z > 0.0f && coverage > 0.0f)) { dst.write(float4(0), q); return; }
    float2 lo = u.crop.xy, hi = u.crop.zw;
    // Guard divisions before dividing so near-horizon tiny h.z never yields Inf/NaN under fast math.
    bool2 s_ok = h.z >= abs(h.xy) * 1e-12f;
    float2 s = select(copysign(hi + 1.0f, h.xy), h.xy / select(float2(1.0f), float2(h.z), s_ok), s_ok);
    // Jacobian columns give the footprint of an output pixel. Keep a single exact
    // bilinear read at 1:1, but split a footprint wider than two texels into quarters.
    float2 nx = c0.xy - c0.z * s, ny = c1.xy - c1.z * s;
    bool d_ok = all(s_ok) && all(h.z >= max(abs(nx), abs(ny)) * 1e-10f);
    float4 color;
    if (d_ok) {
        float safe_hz = d_ok ? h.z : 1.0f;
        float2 dx = nx / safe_hz, dy = ny / safe_hz;
        if (max(dot(dx, dx), dot(dy, dy)) > 4.0f) {
            float2 a = 0.25f * (dx + dy), b = 0.25f * (dx - dy);
            color = 0.25f * (src.sample(bilinear, clamp(s+a,lo,hi)) + src.sample(bilinear, clamp(s-a,lo,hi))
                           + src.sample(bilinear, clamp(s+b,lo,hi)) + src.sample(bilinear, clamp(s-b,lo,hi)));
        } else {
            color = src.sample(bilinear, clamp(s, lo, hi));
        }
    } else {
        color = src.sample(bilinear, clamp(s, lo, hi));
    }
    dst.write(color * coverage, q);
}
