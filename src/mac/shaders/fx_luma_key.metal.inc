#include <metal_stdlib>
using namespace metal;
struct LumaKey { float level, tolerance, feather, strength, matte; };
kernel void fx_luma_key(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant LumaKey &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float4 c = src.read(q);
    // BGRA8 quantises colour and alpha separately (e.g. linear(188) > 128/255).
    c.rgb = clamp(c.rgb, 0.0f, c.a);
    float y = saturate(dot(c.rgb, float3(0.2126f, 0.7152f, 0.0722f)) / max(c.a, 1e-12f));
    float d = abs(y - u.level) - u.tolerance;
    float mask = u.feather > 0.0f ? smoothstep(0.0f, u.feather, d) : float(d > 0.0f);
    c *= mix(1.0f, mask, u.strength);
    dst.write(u.matte != 0.0f ? float4(c.aaa, 1.0f) : c, q);
}
