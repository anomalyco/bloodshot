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
    float4 gndRad;  // lower ground bounce rgb, w = active exclusion box count (0..16)
    float4 pt0Pos;  // primary point light xyz, softening2
    float4 pt0Flux; // primary point light flux rgb, pad
    float4 pt1Pos;  // secondary point light xyz, softening2
    float4 pt1Flux; // secondary point light flux rgb, pad
    float4 micro;   // shutter ticks (open/close), rest radius (0 disables), Worley offset
    float4 excl[64]; // up to 16 OBBs: 3 inv-rot rows (xyz, -dot(r,c)), (half_xyz, feather)
};
static_assert(sizeof(AetherUni) == 1216 && __builtin_offsetof(AetherUni, excl) == 192, "AetherUni ABI");

constant uint kPlumeMax = 16u;
constant uint kPlumeTexPerSlot = 5u;
constant uint kPlumeFlagSootDir = 1u << 0;
constant uint kPlumeFlagMaj = 1u << 1;
constant uint kPlumeFlagR5Ord = 1u << 2;
constant uint kPlumeFlagR5Lut = 1u << 3;
constant uint kPlumeFlagEmbers = 1u << 4;

struct PlumeGpuDesc {
    float4 center;   // world box center xyz, 1
    float4 extent;   // world box half-size xyz, 0
    float4 mode;     // render_mode, solver_flags, max_bounces, majorant_max
    float4 albedo;   // spectral omega0 rgb, hg anisotropy g
    float4 optics;   // droplet_um, curl_detail, extinction_scale, time_s
    float4 sunDir;   // to-sun unit xyz, sun_enabled
    float4 sunRad;   // directional sun irradiance rgb, staticVol (1/0)
    float4 skyRad;   // upper sky ambient rgb, r5 g1
    float4 gndRad;   // lower ground bounce rgb, exclCount
    float4 pt0Pos;   // primary point light xyz, softening2
    float4 pt0Flux;  // primary point light flux rgb, pad
    float4 pt1Pos;   // secondary point light xyz, softening2
    float4 pt1Flux;  // secondary point light flux rgb, pad
    uint4 meta;      // x = texFlags, y = emberOffset, z = emberCount, w = pad
};
static_assert(sizeof(PlumeGpuDesc) == 224 && alignof(PlumeGpuDesc) == 16, "PlumeGpuDesc ABI");

struct PlumeTable {
    uint4 header;    // x = count (0..16), y = emitCount, z = pad, w = pad
    PlumeGpuDesc slot[16];
};
static_assert(sizeof(PlumeTable) == 16 + 16 * 224, "PlumeTable ABI");

// Compact lighting/optics slice shared by single-plume and multi-plume trackers
// so callers never copy the 1 KB scene-wide exclusion-box array by value.
struct AeLightUni {
    float4 mode, albedo, optics, sunDir, sunRad, skyRad, gndRad, pt0Pos, pt0Flux, pt1Pos, pt1Flux;
};
inline AeLightUni ae_light_from_uni(constant AetherUni &au) {
    return AeLightUni{au.mode, au.albedo, au.optics, au.sunDir, au.sunRad, au.skyRad, au.gndRad,
                      au.pt0Pos, au.pt0Flux, au.pt1Pos, au.pt1Flux};
}
inline AeLightUni ae_light_from_desc(device const PlumeGpuDesc &d) {
    return AeLightUni{d.mode, d.albedo, d.optics, d.sunDir, d.sunRad, d.skyRad, d.gndRad,
                      d.pt0Pos, d.pt0Flux, d.pt1Pos, d.pt1Flux};
}

inline device const PlumeTable *plume_table(device const MapBank &bank) {
    return bank.plumes ? reinterpret_cast<device const PlumeTable *>(bank.plumes) : nullptr;
}
inline uint plume_count(device const MapBank &bank) {
    device const PlumeTable *t = plume_table(bank);
    return t ? min(t->header.x, kPlumeMax) : 0u;
}
inline float2 ae_box_chord(float3 center, float3 extent, float3 p, float3 d, float end) {
    float3 q = center - p;
    if (any(abs(d) < 1e-24f && abs(q) > extent)) return float2(0.f);
    float3 dir = select(d, float3(1e-24f), abs(d) < 1e-24f);
    float3 a = (q - extent) / dir;
    float3 b = (q + extent) / dir;
    float3 lo = min(a, b), hi = max(a, b);
    float start = max(0.f, max(lo.x, max(lo.y, lo.z)));
    float stop = min(end, min(hi.x, min(hi.y, hi.z)));
    return stop > start ? float2(start, stop) : float2(0.f);
}
inline float3 ae_box_uv(float3 center, float3 extent, float3 p) {
    return .5f + .5f * (p - center) / extent;
}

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

inline float thermal_shadow_box(ThermalGrid map, float3 center, float3 extent,
                                float3 p, float3 d, float end, float time, float u) {
    float2 range = ae_box_chord(center, extent, p, d, end);
    if (range.y <= range.x) return 1.f;
    float step = (range.y - range.x) / 36.f;
    float3 a = ae_box_uv(center, extent, p + d * (range.x + step * u));
    float3 delta = .5f * step * d / extent;
    float mass = 0.f;
    [[unroll(1)]] for (int i = 0; i < 36; ++i) {
        mass += thermal_at(map, a + float(i) * delta, time).a;
        if (mass * step > 9.2f) return 0.f;
    }
    return exp(-mass * step);
}

inline float thermal_shadow_all(device const MapBank &bank, ThermalGrid hot, constant Camera &cam,
                                float3 p, float3 d, float end, float time, float u) {
    uint n = plume_count(bank);
    if (n <= 1u) return thermal_shadow(hot, cam, p, d, end, time, u);
    device const PlumeTable *tbl = plume_table(bank);
    float tr = 1.f;
    [[unroll(1)]] for (uint i = 0u; i < n; ++i) {
        device const PlumeGpuDesc &pd = tbl->slot[i];
        tr *= thermal_shadow_box(bank.plumeTex[i * kPlumeTexPerSlot], pd.center.xyz, pd.extent.xyz,
                                 p, d, end, time, u);
        if (tr < 1e-4f) return 0.f;
    }
    return tr;
}
