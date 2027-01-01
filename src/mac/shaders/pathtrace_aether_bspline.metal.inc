#ifndef BS_PATHTRACE_AETHER_BSPLINE_MSL
#define BS_PATHTRACE_AETHER_BSPLINE_MSL
// Shared 8-tap C2 cubic B-spline lookup for half-float 3D volume grids
// (used by both the ray-transport pyro/aether library and the aether refine prepass).
inline float4 ae_bspline4(texture3d<half, access::sample> tex, float3 uv) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float3 d = float3(tex.get_width(), tex.get_height(), tex.get_depth()), p = uv * d - 0.5f, f = fract(p), f2 = f * f, f3 = f2 * f,
        o = 1.0f - f;
    float3 w0 = o*o*o/6.0f, w1 = (4.0f + 3.0f*f3 - 6.0f*f2)/6.0f, w2 = (1.0f + 3.0f*(f + f2 - f3))/6.0f, w3 = f3/6.0f;
    float3 s0 = w0 + w1, s1 = w2 + w3, t0 = (floor(p) - 0.5f + w1/s0) / d, t1 = (floor(p) + 1.5f + w3/s1) / d;
    float4 c00 = mix(float4(tex.sample(s,float3(t0.x,t0.y,t0.z),level(0.f))), float4(tex.sample(s,float3(t1.x,t0.y,t0.z),level(0.f))),
        s1.x);
    float4 c10 = mix(float4(tex.sample(s,float3(t0.x,t1.y,t0.z),level(0.f))), float4(tex.sample(s,float3(t1.x,t1.y,t0.z),level(0.f))),
        s1.x);
    float4 c01 = mix(float4(tex.sample(s,float3(t0.x,t0.y,t1.z),level(0.f))), float4(tex.sample(s,float3(t1.x,t0.y,t1.z),level(0.f))),
        s1.x);
    float4 c11 = mix(float4(tex.sample(s,float3(t0.x,t1.y,t1.z),level(0.f))), float4(tex.sample(s,float3(t1.x,t1.y,t1.z),level(0.f))),
        s1.x);
    return mix(mix(c00, c10, s1.y), mix(c01, c11, s1.y), s1.z);
}
#endif
