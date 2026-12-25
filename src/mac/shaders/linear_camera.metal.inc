#include <metal_stdlib>
using namespace metal;
struct Conversion {
    int4 axis;
    float2 phase;
    float full, opacity;
};
kernel void linear_camera(texture2d<float, access::read> y [[texture(0)]],
                          texture2d<float, access::read> uv [[texture(1)]],
                          texture2d<half, access::write> dst [[texture(2)]],
                          constant Conversion &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    if (half(u.opacity) == 0.0h) { dst.write(half4(0), q); return; }
    int2 p = u.axis.xz * int(q.x) + u.axis.yw * int(q.y);
    int2 edge = int2(y.get_width(), y.get_height()) - 1;
    p += select(int2(0), edge, (u.axis.xz + u.axis.yw) < 0);
    float2 grid = float2(0.5f, uv.get_height() == y.get_height() ? 1.0f : 0.5f);
    float2 limit = float2(uv.get_width(), uv.get_height()) - 1.0f;
    float2 pos = clamp((float2(p) - u.phase) * grid, float2(0), limit);
    uint2 a = uint2(pos), b = min(a + 1u, uint2(limit));
    float2 f = pos - float2(a);
    constexpr float codes = 65535.0f / 64.0f;
    float2 c = mix(rint(uv.read(a).rg * codes), rint(uv.read(uint2(b.x, a.y)).rg * codes), f.x);
    if (f.y > 0.0f) {
        float2 d = mix(rint(uv.read(uint2(a.x, b.y)).rg * codes), rint(uv.read(b).rg * codes), f.x);
        c = mix(c, d, f.y);
    }
    float l = rint(y.read(uint2(p)).r * codes);
    l = u.full ? l / 1023.0f : (l - 64.0f) / 876.0f;
    c = (c - 512.0f) / (u.full ? 1023.0f : 896.0f);
    float3 v = l + float3(1.5748f*c.y, -0.187324273f*c.x - 0.468124273f*c.y, 1.8556f*c.x);
    float3 x = abs(v);
    float3 light = select(powr((x + 0.099296827f) / 1.099296827f, float3(1.0f / 0.45f)),
                          x / 4.5f, x < 0.081242858f);
    dst.write(half4(float4(copysign(light, v) * u.opacity, u.opacity)), q);
}
