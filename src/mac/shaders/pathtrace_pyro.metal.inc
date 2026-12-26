using ThermalGrid = texture3d<half, access::sample>;

// One importance table in both the solver and the path tracer. Power is
// the integral of emission over the cell, not a surface radiance.
struct CoalLight { float4 center, power; };

uint coal_count(texture3d<half> map) {
    return (map.get_width() / 8) * (map.get_height() / 8) * (map.get_depth() / 16);
}
CoalLight coal_pick(device const CoalLight *lights, uint n, float u) {
    float total = lights[n - 1].power.w;
    if (!(total > 0)) return CoalLight{float4(0), float4(0)};
    uint lo = 0, hi = n - 1;
    while (lo < hi) {
        uint k = (hi + lo) / 2;
        if (lights[k].power.w <= u * total) lo = k + 1;
        else hi = k;
    }
    CoalLight pick = lights[lo];
    pick.power.xyz *= total / max(1e-20f, dot(pick.power.xyz, float3(1)));
    return pick;
}

// Shared volume packet and grid samplers for steam, droplets and light connections.
struct AetherUni {
    float4 mode;    // render_mode, solver_flags, max_bounces, majorant_max
    float4 albedo;  // spectral omega0 rgb, hg anisotropy g
    float4 optics;  // droplet_um, curl_detail, extinction_scale, time_s
    float4 sunDir;  // to-sun unit xyz, enabled
    float4 sunRad;  // directional sun irradiance rgb, pad
    float4 skyRad;  // upper sky ambient rgb, pad
    float4 gndRad;  // lower ground bounce rgb, w = active exclusion box count (0..4)
    float4 pt0Pos;  // primary point light xyz, softening2
    float4 pt0Flux; // primary point light flux rgb, pad
    float4 pt1Pos;  // secondary point light xyz, softening2
    float4 pt1Flux; // secondary point light flux rgb, pad
    float4 micro;   // shutter ticks (open/close), rest radius (0 disables), Worley offset
    float4 excl[16]; // up to 4 OBBs: 3 inv-rot rows (xyz, -dot(r,c)), (half_xyz, feather)
};
static_assert(sizeof(AetherUni) == 448 && __builtin_offsetof(AetherUni, excl) == 192, "AetherUni ABI");

using AeLut = texture3d<float,access::sample>;
using AeDome = texture2d<half,access::sample>;
struct AeMaps {
    ThermalGrid ao,bo,ac,bc;
    AeLut lut;
    ThermalGrid flux;
    AeDome env;
};

float4 thermal_at(ThermalGrid map, float3 uv, float time) {
    constexpr sampler sample_volume(coord::normalized, address::clamp_to_edge, filter::linear);
    float dz = 1.f / float(map.get_depth());
    uv.z = .5f * clamp(uv.z, dz, 1 - dz);
    float4 a = float4(map.sample(sample_volume, uv, level(0.f)));
    float4 b = float4(map.sample(sample_volume, uv + float3(0, 0, .5f), level(0.f)));
    float4 v=mix(a,b,time);
    // The D3 shutter stores inverse centimetres with negative A. Decode
    // after interpolation for surface shadows, eye rays and connections.
    if (v.a<0) v.ra*=float2(1000,-1000);
    return v;
}
float3 grid_uv(constant Camera &cam, float3 p) {
    return .5f + .5f * (p - cam.aerosol.xyz) / cam.extent.xyz;
}

inline float4 ae_bspline4(ThermalGrid tex, float3 uv) {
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

float thermal_shadow(ThermalGrid map, constant Camera &cam, float3 p, float3 d, float end, float time, float u) {
    float2 range = air_chord(cam, p, d, end);
    if (range.y <= range.x) return 1;
    float step = (range.y - range.x) / 36;
    float3 a = grid_uv(cam, p + d * (range.x + step * u));
    float3 delta = .5f * step * d / cam.extent.xyz;
    float mass = 0;
    [[unroll(1)]] for (int i = 0; i < 36; ++i) {
        mass += thermal_at(map, a + float(i) * delta, time).a;
        if (mass * step > 9.2f) return 0;
    }
    return exp(-mass * step);
}
