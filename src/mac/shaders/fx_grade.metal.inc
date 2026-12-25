#include <metal_stdlib>
using namespace metal;
struct Grade {
    float4 row[3];
    float4 power;
    float4 contrast;
    uint4 origin;
};

inline float3 grade_sat(float3 rgb, float s) {
    if (s == 1.0f || all(rgb == rgb.xxx)) return rgb;
    float3 v = float3(dot(rgb, float3(0.4122214708f, 0.5363325363f, 0.0514459929f)),
                      dot(rgb, float3(0.2119034982f, 0.6806995451f, 0.1073969566f)),
                      dot(rgb, float3(0.0883024619f, 0.2817188376f, 0.6299787005f)));
    v = copysign(powr(abs(v), float3(1.0f / 3.0f)), v);
    float l = dot(v, float3(0.2104542553f, 0.7936177850f, -0.0040720468f));
    v = mix(float3(l), v, s);
    v = v * v * v;
    return float3(dot(v, float3( 4.0767416621f, -3.3077115913f,  0.2309699292f)),
                  dot(v, float3(-1.2684380046f,  2.6097574011f, -0.3413193965f)),
                  dot(v, float3(-0.0041960863f, -0.7034186147f,  1.7076147010f)));
}

kernel void fx_grade(texture2d<float, access::read> src [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]],
                     constant Grade &u [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    uint2 q = gid + u.origin.xy;
    float4 p = src.read(q);
    p = select(p, float4(0.0f), (as_type<uint4>(p) & 0x7fffffffu) >= 0x7f800000u);
    if (p.a <= 0.0f) { dst.write(float4(0.0f), q); return; }
    float a = min(p.a, 1.0f);
    float4 c = float4(clamp(p.rgb / a, -65504.0f, 65504.0f), 1.0f);
    float3 v = float3(dot(c, u.row[0]), dot(c, u.row[1]), dot(c, u.row[2]));
    if (any(u.power.xyz != 1.0f)) v = copysign(powr(abs(v), u.power.xyz), v);
    v = grade_sat(v * u.contrast.x + u.contrast.y, u.power.w);
    float3 wet = clamp(v, -65504.0f, 65504.0f) * a;
    dst.write(float4(u.contrast.z == 1 ? wet : mix(p.rgb, wet, u.contrast.z), a), q);
}
