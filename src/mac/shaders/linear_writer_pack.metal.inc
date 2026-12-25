#include <metal_stdlib>
using namespace metal;
kernel void linear_to_y416(texture2d<half, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           device atomic_uint &invalid [[buffer(0)]],
                           uint2 p [[thread_position_in_grid]]) {
    half4 h = src.read(p);
    if (any((as_type<ushort4>(h) & 0x7c00u) == 0x7c00u) || h.a < 0.0h || h.a > 1.0h) {
        atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        return;
    }
    float a = float(h.a);
    float3 straight = a * 65535.0f > 0.5f ? float3(h.rgb) / a : float3(0);
    float3 x = saturate(straight);
    float3 v = select(1.099296827f * powr(x, float3(0.45f)) - 0.099296827f,
                      4.5f * x, x < 0.0180539685f);
    float y = dot(v, float3(0.2126f, 0.7152f, 0.0722f));
    float2 uv = (v.br - y) / float2(1.8556f, 1.5748f);
    float3 codes = float3(4096.0f + 56064.0f * y, 32768.0f + 57344.0f * uv);
    dst.write(float4(a, saturate(codes / 65535.0f)), p);
}
