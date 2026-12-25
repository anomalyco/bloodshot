#include <metal_stdlib>
using namespace metal;
struct Lut {
    float4 low;
    float4 scale;
    uint4 flags;
};
inline float3 lut_encode(float3 v) {
    float3 x = abs(v);
    return copysign(select(1.055f * powr(x, float3(1.0f / 2.4f)) - 0.055f,
                           12.92f * x, x <= 0.00313066844f), v);
}
inline float3 lut_decode(float3 v) {
    float3 x = abs(v);
    return copysign(select(powr((x + 0.055f) / 1.055f, float3(2.4f)),
                           x / 12.92f, x <= 0.040448236f), v);
}
kernel void fx_lut(texture2d<float, access::read> src [[texture(0)]],
                   texture2d<float, access::write> dst [[texture(1)]],
                   texture3d<float, access::read> table [[texture(2)]],
                   constant Lut &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float4 p = src.read(q);
    p = select(p, float4(0.0f), (as_type<uint4>(p) & 0x7fffffffu) >= 0x7f800000u);
    if (p.a <= 0.0f) { dst.write(float4(0.0f), q); return; }
    if (u.flags.y && all(p.rgb >= 0.0f) && all(p.rgb <= p.a)) { dst.write(p, q); return; }
    float3 x = clamp(p.rgb / p.a, -65504.0f, 65504.0f);
    if (u.flags.x) x = lut_encode(x);
    uint n = table.get_width();
    float3 pos = saturate((x - u.low.xyz) * u.scale.xyz) * float(n - 1);
    uint3 i = min(uint3(pos), uint3(n - 2));
    float3 t = pos - float3(i);
    uint a = 0, b = 1, c = 2;
    if (t[a] < t[b]) {
        uint s = a;
        a = b;
        b = s;
    }
    if (t[b] < t[c]) {
        uint s = b;
        b = c;
        c = s;
    }
    if (t[a] < t[b]) {
        uint s = a;
        a = b;
        b = s;
    }
    uint3 j = i; j[a]++;
    uint3 k = j; k[b]++;
    float3 v = (1.0f - t[a]) * table.read(i).rgb + (t[a] - t[b]) * table.read(j).rgb
             + (t[b] - t[c]) * table.read(k).rgb + t[c] * table.read(i + 1).rgb;
    v = mix(x, v, u.low.w);
    if (u.flags.x) v = lut_decode(v);
    dst.write(float4(clamp(v, -65504.0f, 65504.0f) * p.a, p.a), q);
}
