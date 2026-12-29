using ThermalGrid = texture3d<half, access::sample>;

// One importance table in both the solver and the path tracer. Power is
// the integral of emission over the cell, not a surface radiance.
struct CoalLight { float4 center, power; };

uint coal_count(texture3d<half> map) {
    return (map.get_width() / 8) * (map.get_height() / 8) * (map.get_depth() / 16);
}
CoalLight coal_pick(device const CoalLight *lights, uint n, float u) {
    if (n == 0u) return CoalLight{float4(0), float4(0)};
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
// Unbiased 4-candidate stratified RIS (Talbot et al. 2005) over the global
// power CDF with target p_hat(i) = power_i / (d_i^2 + r_i^2). Since
// coal_pick already returns L_i / p(i) with p(i) = power_i / total, the
// candidate weight simplifies to 1 / (d_i^2 + r_i^2) (strictly > 0 for every
// nonzero emitter) and the unbiased estimator factor is wSum / (M * chosenW).
inline CoalLight coal_pick_ris(device const CoalLight *lights, uint n, float3 pos, float u0, uint seed) {
    if (n <= 1u) return coal_pick(lights, n, u0);
    if (!(lights[n - 1u].power.w > 0.f)) return CoalLight{float4(0), float4(0)};
    constexpr uint kM = 4u;
    CoalLight chosen = CoalLight{float4(0), float4(0)};
    float wSum = 0.f, chosenW = 0.f;
    [[unroll]] for (uint k = 0u; k < kM; ++k) {
        float uk = min((u0 + float(k)) * (1.f / float(kM)), 0.99999994f);
        CoalLight c = coal_pick(lights, n, uk);
        if (!(dot(c.power.xyz, float3(1.f)) > 0.f)) continue;
        float3 off = c.center.xyz - pos;
        float w = 1.f / max(dot(off, off) + max(c.center.w, 0.f), 1e-10f);
        wSum += w;
        if (chosenW == 0.f || uniform01(seed ^ (0x9e3779b9u * (k + 1u))) * wSum < w) {
            chosen = c;
            chosenW = w;
        }
    }
    if (!(chosenW > 0.f)) return CoalLight{float4(0), float4(0)};
    chosen.power.xyz *= wSum / (float(kM) * chosenW);
    return chosen;
}

// Shared volume packet and grid samplers for steam, droplets and light connections.
struct PlumeExt {
    float4 meta;   // has_ext (0/1), version (0 or 1), host rest_period ticks (0 = 144), 0
    float4 shape0; // source_noise, puff_freq_hz, premix, buoyancy
    float4 shape1; // smoke_weight, dissipation, evaporation, disturbance
    float4 shape2; // shredding, vorticity, baroclinic, flame_lifespan_s
    float4 shape3; // cooling_rate, rad_cooling, soot_yield, curl_scale
    float4 shape4; // rest_period_s, cold_buoyancy, 0, 0
    float4 look0;  // detail (0..4), detail_amp, detail_scale, strain_max
    float4 look1;  // density_toe, density_ceil, density_gamma, shadow_density
    float4 look2;  // anisotropy_back, back_weight, multi_scatter, emit_toe
    float4 look3;  // emit_ceil, emit_gamma, soot_mask_fire, fire_scatter_scale
    float4 look4;  // fire_scatter_tightness, light_scale, core_weight, soot_alpha
};
static_assert(sizeof(PlumeExt) == 176 && alignof(PlumeExt) == 16, "PlumeExt ABI");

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
    PlumeExt ext;    // unpacked BS_PLUME_EXT (defaults with meta.x == 0 when absent)
};
static_assert(sizeof(AetherUni) == 1392 && __builtin_offsetof(AetherUni, excl) == 192 &&
              __builtin_offsetof(AetherUni, ext) == 1216, "AetherUni ABI");

constant uint kPlumeMax = 16u;
constant uint kPlumeTexPerSlot = 8u;
constant uint kPlumeFlagSootDir = 1u << 0;
constant uint kPlumeFlagMaj = 1u << 1;
constant uint kPlumeFlagR5Ord = 1u << 2;
constant uint kPlumeFlagR5Lut = 1u << 3;
constant uint kPlumeFlagEmbers = 1u << 4;
constant uint kPlumeFlagAe36 = 1u << 5;

struct PlumeGpuDesc {
    float4 center;   // world box center xyz, 1
    float4 extent;   // world box half-size xyz, feather (0..1)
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
    float4 activeCenter; // conservative nonempty AABB center xyz, 1 if nonempty else 0
    float4 activeExtent; // conservative nonempty AABB half-size xyz, 0
    float4 micro;        // shutter ticks (open/close), rest radius (0 disables), Worley offset
    PlumeExt ext;        // unpacked BS_PLUME_EXT (defaults with meta.x == 0 when absent)
};
static_assert(sizeof(PlumeGpuDesc) == 448 && alignof(PlumeGpuDesc) == 16 &&
              __builtin_offsetof(PlumeGpuDesc, ext) == 272, "PlumeGpuDesc ABI");

struct PlumeTable {
    uint4 header;    // x = count (0..16), y = emitCount, z = pad, w = pad
    PlumeGpuDesc slot[16];
};
static_assert(sizeof(PlumeTable) == 16 + 16 * 448, "PlumeTable ABI");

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
// Matches AirBox3D.feather in pathtrace_air_medium.metal.inc on +-X, +-Z, and
// +Y, while keeping the -Y floor face unfeathered (1.0) so grounded flames and
// plumes do not fade out above the floor or logs.
inline float ae_box_feather(float3 uvp, float feather) {
    if (!(feather > 0.f)) return 1.f;
    float3 rim = float3(1.f - abs(2.f * uvp.x - 1.f),
                        2.f * (1.f - uvp.y),
                        1.f - abs(2.f * uvp.z - 1.f));
    float3 f = smoothstep(float3(0.f), float3(feather), rim);
    return f.x * f.y * f.z;
}
// Return the earliest exit t of the current empty majorant brick when every
// plume in active is grid-backed and empty at tc; otherwise return tc.
inline float ae_multi_empty_exit(device const MapBank &bank, device const PlumeTable *tbl,
                                 uint active, float3 ro, float3 rd, float tc, float tNext) {
    float eps = max(1e-6f, abs(tc) * 1e-6f);
    float3 wp = ro + rd * (tc + min(eps, 0.25f * (tNext - tc)));
    float tExit = tNext;
    for (uint bits = active; bits; bits &= bits - 1u) {
        uint i = ctz(bits);
        device const PlumeGpuDesc &pd = tbl->slot[i];
        if (int(pd.mode.x + 0.5f) == 0 || (pd.meta.x & kPlumeFlagMaj) == 0u) return tc;
        float3 boxC = pd.center.xyz, boxE = pd.extent.xyz;
        float3 uvp = ae_box_uv(boxC, boxE, wp);
        if (any(uvp < 0.f) || any(uvp > 1.f)) return tc;
        ThermalGrid maj = bank.plumeTex[i * kPlumeTexPerSlot + 3u];
        int3 md = int3(maj.get_width(), maj.get_height(), maj.get_depth());
        int3 mc = clamp(int3(uvp * float3(md)), int3(0), md - 1);
        if (float(maj.read(uint3(mc)).x) > 1e-5f) return tc;
        float3 csz = (2.f * boxE) / float3(md);
        float3 nextB = (float3(mc) + select(float3(0.f), float3(1.f), rd >= 0.f)) * csz + (boxC - boxE);
        float3 safeD = select(rd, float3(1.f), abs(rd) <= 1e-8f);
        float3 tx = select(float3(INFINITY), (nextB - ro) / safeD, abs(rd) > 1e-8f);
        tExit = min(tExit, min(tx.x, min(tx.y, tx.z)));
    }
    return tExit > tc + eps ? min(tNext, tExit) : tc;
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

// Single-tap extinction read when both shutter halves are identical (shutter == 0),
// preserving the D3 negative-alpha inverse-centimetre decode from thermal_at().
inline float thermal_alpha_at(ThermalGrid map, float3 uv, float time, bool staticVol) {
    if (!staticVol) return thermal_at(map, uv, time).a;
    constexpr sampler sample_volume(coord::normalized, address::clamp_to_edge, filter::linear);
    float dz = 1.f / float(map.get_depth());
    float a = float(map.sample(sample_volume, float3(uv.xy, .5f * clamp(uv.z, dz, 1.f - dz)), level(0.f)).a);
    return a < 0.f ? a * -1000.f : a;
}

float thermal_shadow(ThermalGrid map, constant Camera &cam, float3 p, float3 d, float end, float time, float u,
                     constant float4 *excl = nullptr, uint exclCount = 0u, bool staticVol = false,
                     float shadowDens = 1.f) {
    if (shadowDens <= 0.f) return 1;
    float2 range = air_chord(cam, p, d, end);
    if (range.y <= range.x) return 1;
    float feather = cam.aerosol.w > 0.f ? cam.extent.w : 0.f;
    float step = (range.y - range.x) / 36;
    float sStep = (shadowDens == 1.f) ? step : (step * shadowDens);
    float t0 = range.x + step * u;
    float3 a = grid_uv(cam, p + d * t0);
    float3 delta = .5f * step * d / cam.extent.xyz;
    bool useExcl = excl != nullptr && exclCount > 0u;
    float mass = 0;
    [[unroll(1)]] for (int i = 0; i < 36; ++i) {
        float keep = useExcl ? volume_exclude_mask(excl, exclCount, p + d * (t0 + float(i) * step)) : 1.f;
        if (keep > 0.f) {
            float3 uv = a + float(i) * delta;
            mass += thermal_alpha_at(map, uv, time, staticVol) * ae_box_feather(uv, feather) * keep;
            if (mass * sStep > 12.f) return 0;
        }
    }
    return exp(-mass * sStep);
}

inline float thermal_shadow_box(ThermalGrid map, ThermalGrid maj, bool hasMaj, device const PlumeGpuDesc &pd,
                                float3 p, float3 d, float end, float time, float u,
                                constant float4 *excl = nullptr, uint exclCount = 0u) {
    if (pd.activeCenter.w <= 0.5f) return 1.f;
    float shadowDens = pd.ext.look1.w;
    if (shadowDens <= 0.f) return 1.f;
    float2 range = ae_box_chord(pd.activeCenter.xyz, pd.activeExtent.xyz, p, d, end);
    if (range.y <= range.x) return 1.f;
    float3 center = pd.center.xyz, extent = pd.extent.xyz;
    float feather = pd.extent.w;
    bool staticVol = pd.sunRad.w > 0.5f;
    bool useExcl = excl != nullptr && exclCount > 0u;
    float step = (range.y - range.x) / 36.f;
    float sStep = (shadowDens == 1.f) ? step : (step * shadowDens);
    float uc = clamp(u, 0.f, 0.99999994f);
    // Amanatides-Woo DDA over the 8^3 majorant grid (which spans both shutter
    // endpoints plus a 2-voxel halo), skipping empty bricks while preserving
    // the exact 36-step jittered quadrature points on occupied bricks.
    if (hasMaj) {
        int3 md = int3(maj.get_width(), maj.get_height(), maj.get_depth());
        if (all(md > 0)) {
            float3 u0 = clamp(ae_box_uv(center, extent, p + d * range.x), 1e-5f, 1.f - 1e-5f);
            int3 cell = clamp(int3(u0 * float3(md)), int3(0), md - 1);
            int3 cstep = select(int3(-1), int3(1), d >= 0.f);
            float3 csz = (2.f * extent) / float3(md);
            float3 nextB = (float3(cell) + select(float3(0.f), float3(1.f), d >= 0.f)) * csz + (center - extent);
            float3 safeD = select(d, float3(1.f), abs(d) <= 1e-8f);
            float3 tMax = select(float3(INFINITY), (nextB - p) / safeD, abs(d) > 1e-8f);
            float3 tDelta = select(float3(INFINITY), abs(csz / safeD), abs(d) > 1e-8f);
            int maxIter = md.x + md.y + md.z + 3;
            float tau = 0.f, t = range.x;
            uint i = 0u;
            [[unroll(1)]] for (int iter = 0; iter < maxIter && t < range.y && i < 36u; ++iter) {
                float tNext = min(range.y, min(tMax.x, min(tMax.y, tMax.z)));
                float ts = range.x + (float(i) + uc) * step;
                if (ts < tNext) {
                    if (float(maj.read(uint3(cell)).x) > 1e-5f) {
                        [[unroll(1)]] for (; i < 36u; ++i) {
                            float ti = range.x + (float(i) + uc) * step;
                            if (ti >= tNext) break;
                            float3 wp = p + d * ti;
                            float keep = useExcl ? volume_exclude_mask(excl, exclCount, wp) : 1.f;
                            if (keep > 0.f) {
                                float3 uv = ae_box_uv(center, extent, wp);
                                tau += thermal_alpha_at(map, uv, time, staticVol) * ae_box_feather(uv, feather) * keep * sStep;
                                if (tau > 12.f) return 0.f;
                            }
                        }
                    } else {
                        uint adv = uint((tNext - ts) / step);
                        if (adv > 1u) i = min(36u, i + adv - 1u);
                        while (i < 36u && range.x + (float(i) + uc) * step < tNext) ++i;
                    }
                }
                t = max(t, tNext);
                if (tMax.x <= tMax.y && tMax.x <= tMax.z) { tMax.x += tDelta.x; cell.x += cstep.x; }
                else if (tMax.y <= tMax.z)                { tMax.y += tDelta.y; cell.y += cstep.y; }
                else                                      { tMax.z += tDelta.z; cell.z += cstep.z; }
                if (any(cell < 0) || any(cell >= md)) break;
            }
            return exp(-tau);
        }
    }
    float t0 = range.x + step * uc;
    float3 a = ae_box_uv(center, extent, p + d * t0);
    float3 delta = .5f * step * d / extent;
    float mass = 0.f;
    [[unroll(1)]] for (int i = 0; i < 36; ++i) {
        float keep = useExcl ? volume_exclude_mask(excl, exclCount, p + d * (t0 + float(i) * step)) : 1.f;
        if (keep > 0.f) {
            float3 uv = a + float(i) * delta;
            mass += thermal_alpha_at(map, uv, time, staticVol) * ae_box_feather(uv, feather) * keep;
            if (mass * sStep > 12.f) return 0.f;
        }
    }
    return exp(-mass * sStep);
}

inline float thermal_shadow_all(device const MapBank &bank, ThermalGrid hot, constant Camera &cam,
                                float3 p, float3 d, float end, float time, float u,
                                constant float4 *excl = nullptr, uint exclCount = 0u, bool staticVol = false,
                                float shadowDens = 1.f) {
    uint n = plume_count(bank);
    if (n == 0u) return thermal_shadow(hot, cam, p, d, end, time, u, excl, exclCount, staticVol, shadowDens);
    device const PlumeTable *tbl = plume_table(bank);
    float tr = 1.f;
    [[unroll(1)]] for (uint i = 0u; i < n; ++i) {
        device const PlumeGpuDesc &pd = tbl->slot[i];
        uint base = i * kPlumeTexPerSlot;
        ThermalGrid map = bank.plumeTex[base];
        bool hasMaj = int(pd.mode.x + 0.5f) != 0 && (pd.meta.x & kPlumeFlagMaj) != 0u;
        ThermalGrid maj = hasMaj ? bank.plumeTex[base + 3u] : map;
        tr *= thermal_shadow_box(map, maj, hasMaj, pd, p, d, end, time, u, excl, exclCount);
        if (tr < 6e-6f) return 0.f;
    }
    return tr;
}
