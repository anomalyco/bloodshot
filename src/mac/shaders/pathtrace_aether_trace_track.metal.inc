#ifdef AE_PREPASS
// Integer fine-grid fetch for density restriction and majorant construction.
// Like the normalized eye fetch below, return (medium, total extinction).
inline float2 ae_sample_density(Grid grid,uint3 i,uint endpoint) {
    return abs(float2(grid.read(i+uint3(0,0,endpoint*(grid.get_depth()/2))).ra));
}
#else
inline float4 ae_thermal_at(ThermalGrid map, float3 uv, float time, bool staticVol) {
    if (!staticVol) return thermal_at(map, uv, time);
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float dz = 1.f / float(map.get_depth());
    return float4(map.sample(s, float3(uv.xy, 0.5f * clamp(uv.z, dz, 1.f - dz)), level(0.f)));
}
// Exact central-difference density gradient; skips the second shutter half when shutter == 0
// (12 -> 6 trilinear fetches) and shares the clamped z0 coordinate across x/y taps otherwise.
inline float3 ae_density_grad(ThermalGrid map, float3 uvp, float3 uvH, float3 inv2H, float time, bool staticVol) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float dz = 1.f / float(map.get_depth());
    float z0 = 0.5f * clamp(uvp.z, dz, 1.f - dz);
    float zp = 0.5f * clamp(uvp.z + uvH.z, dz, 1.f - dz);
    float zm = 0.5f * clamp(uvp.z - uvH.z, dz, 1.f - dz);
    float gx = float(map.sample(s, float3(uvp.x + uvH.x, uvp.y, z0), level(0.f)).a)
             - float(map.sample(s, float3(uvp.x - uvH.x, uvp.y, z0), level(0.f)).a);
    float gy = float(map.sample(s, float3(uvp.x, uvp.y + uvH.y, z0), level(0.f)).a)
             - float(map.sample(s, float3(uvp.x, uvp.y - uvH.y, z0), level(0.f)).a);
    float gz = float(map.sample(s, float3(uvp.xy, zp), level(0.f)).a)
             - float(map.sample(s, float3(uvp.xy, zm), level(0.f)).a);
    if (!staticVol) {
        float gx1 = float(map.sample(s, float3(uvp.x + uvH.x, uvp.y, z0 + 0.5f), level(0.f)).a)
                  - float(map.sample(s, float3(uvp.x - uvH.x, uvp.y, z0 + 0.5f), level(0.f)).a);
        float gy1 = float(map.sample(s, float3(uvp.x, uvp.y + uvH.y, z0 + 0.5f), level(0.f)).a)
                  - float(map.sample(s, float3(uvp.x, uvp.y - uvH.y, z0 + 0.5f), level(0.f)).a);
        float gz1 = float(map.sample(s, float3(uvp.xy, zp + 0.5f), level(0.f)).a)
                  - float(map.sample(s, float3(uvp.xy, zm + 0.5f), level(0.f)).a);
        return mix(float3(gx, gy, gz), float3(gx1, gy1, gz1), time) * inv2H;
    }
    return float3(gx, gy, gz) * inv2H;
}

// Fast 3D Amanatides-Woo DDA ratio tracking through the 8^3 super-voxel majorant grid!
inline float ae_ratio_tr_box(ThermalGrid map, ThermalGrid maj, float3 boxC, float3 boxE,
                             float3 p, float3 d, float maxDist, float time, thread uint &rng, bool staticVol = false,
                             float feather = 0.0f, constant float4 *excl = nullptr, uint exclCount = 0u,
                             float shadowDens = 1.0f) {
    float2 rngT = ae_box_chord(boxC, boxE, p, d, maxDist);
    if (rngT.y <= rngT.x) return 1.0f;
    float3 span = 2.0f * boxE;
    int3 md = int3(maj.get_width(), maj.get_height(), maj.get_depth());
    float3 u0 = clamp(ae_box_uv(boxC, boxE, p + d * rngT.x), 1e-5f, 1.0f - 1e-5f);
    int3 cell = clamp(int3(u0 * float3(md)), int3(0), md - 1);
    int3 step = select(int3(-1), int3(1), d >= 0.0f);
    float3 invD = select(float3(-1e9f), float3(1e9f), d >= 0.0f);
    invD = select(invD, 1.0f / d, abs(d) > 1e-8f);
    float3 csz = span / float3(md);
    float3 nextB = (float3(cell) + select(float3(0.0f), float3(1.0f), d >= 0.0f)) * csz - span * 0.5f + boxC;
    float3 tMax = (nextB - p) * invD;
    float3 tDelta = abs(csz * invD);

    int maxIter = md.x + md.y + md.z + 3;
    float T = 1.0f;
    float t = rngT.x;
    for (int iter = 0; iter < maxIter && t < rngT.y && T > 0.002f; ++iter) {
        float tNext = min(rngT.y, min(tMax.x, min(tMax.y, tMax.z)));
        float smaj = float(maj.read(uint3(cell)).x) * shadowDens;
        if (smaj > 1e-5f) {
            float tc = t;
            int kMax = (shadowDens > 1.0f) ? min(int(ceil(24.0f * shadowDens)), 96) : 24;
            for (int k = 0; k < kMax; ++k) {
                tc -= log(max(1e-6f, 1.0f - ae_u01(rng))) / smaj;
                if (tc >= tNext) break;
                float3 wp = p + d * tc;
                float3 uvp = ae_box_uv(boxC, boxE, wp);
                float keep = (feather > 0.0f) ? ae_box_feather(uvp, feather) : 1.0f;
                if (exclCount > 0u && keep > 0.0f) keep *= volume_exclude_mask(excl, exclCount, wp);
                if (keep <= 0.0f) continue;
                float sig = ae_thermal_at(map, uvp, time, staticVol).a * keep * shadowDens;
                T *= clamp(1.0f - sig / smaj, 0.0f, 1.0f);
                if (T < 0.002f) return 0.0f;
            }
        }
        t = tNext;
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) { tMax.x += tDelta.x; cell.x += step.x; }
        else if (tMax.y <= tMax.z)                { tMax.y += tDelta.y; cell.y += step.y; }
        else                                      { tMax.z += tDelta.z; cell.z += step.z; }
        if (any(cell < 0) || any(cell >= md)) break;
    }
    return T;
}

inline float ae_ratio_tr(ThermalGrid map, ThermalGrid maj, constant Camera &cam,
                         float3 p, float3 d, float maxDist, float time, thread uint &rng, bool staticVol = false,
                         constant float4 *excl = nullptr, uint exclCount = 0u, float shadowDens = 1.0f) {
    float feather = cam.aerosol.w > 0.f ? cam.extent.w : 0.f;
    return ae_ratio_tr_box(map, maj, cam.aerosol.xyz, cam.extent.xyz, p, d, maxDist, time, rng, staticVol,
                           feather, excl, exclCount, shadowDens);
}

float3 emitted(device const Object &,float3,float3,device const MapBank &,float);
float3 cone_direction(float3,float,float2);
float cap_area(float,float);
float3 stellar_flux(device const Object &,float3,float3);

// One unbiased conditional irradiance sample (scaled by lamp.x scatter gain,
// before phase and visibility) from a scene lamp in objects[0..cam.limits.y).
inline bool ae_sample_lamp(device const Object &light, device const MapBank &bank,
                           float3 p, thread uint &rng,
                           thread float3 &E, thread float3 &d, thread float &dist, thread uint &ignore) {
    if (light.lamp.x <= 0.0f) return false;
    ignore = 0u;
    float2 u = float2(ae_u01(rng), ae_u01(rng));
    if (light.finish.w == 6) {
        d = cone_direction(-light.z.xyz, 1.0f - light.cone.x, u);
        E = light.emit.rgb * (2.0f / (1.0f + light.cone.x));
        dist = INFINITY;
    } else if (light.finish.w == 4) {
        float3 v = light.origin.xyz - p;
        float d2 = dot(v, v), r2 = light.x.x * light.x.x;
        if (d2 <= r2) return false;
        float area = cap_area(r2, d2);
        d = cone_direction(normalize(v), area / (2.0f * pi), u);
        float z = dot(d, v);
        dist = z - sqrt(max(0.0f, z * z - d2 + r2));
        E = area * stellar_flux(light, normalize(d * dist - v), d);
    } else {
        float3 x = light.origin.xyz;
        if (light.finish.w != 8) x += light.x.xyz * (u.x - 0.5f) + light.y.xyz * (u.y - 0.5f);
        float3 v = x - p;
        float d2 = dot(v, v);
        if (d2 <= 0.0f) return false;
        dist = sqrt(d2); d = v / dist;
        if (light.finish.w == 8) {
            E = point_flux(light, -d, d2, bank);
            ignore = uint(light.cone.w);
        } else {
            E = emitted(light, x, -d, bank, 0.0f) * (abs(dot(d, light.z.xyz)) * light.nx.w / d2);
            ignore = lamp_ignore(light);
        }
    }
    E *= light.lamp.x;
    return peak(E) > 0.0f;
}

// Next-Event Estimation at a volume scatter vertex over the scene's active lamp
// buffer (objects[0..nLights)) plus one unbiased uniform-sphere sky/ground sample.
// Evaluates every lamp directly up to 8 lights (zero selection variance, matching
// ae_reference_nee); above 8 lights, draws 4 stratified samples from the frame's
// power CDF (nz.w / ny.w) so per-bounce ratio-tracking cost stays bounded.
// Keep uncoupled plume NEE out of line: it calls visibility() and is invoked
// from multiple single- and multi-plume branches, so inlining it duplicates
// shadow-ray traversal and overflows AGX PSO specialization on heavy scenes.
__attribute__((noinline)) float3 ae_nee_box(World scene, device const Object *obj, device const MapBank &bank, uint nLights,
                         ThermalGrid map, ThermalGrid maj, float3 boxC, float3 boxE, AeLightUni au,
                         AePhase phase, float3 p, float3 rd, float time, float relax, thread uint &rng, bool staticVol,
                         float feather = 0.0f, constant float4 *excl = nullptr, uint exclCount = 0u,
                         float shadowDens = 1.0f) {
    float3 sum = float3(0.0f);
    if (runtime_features ? nLights > 0u : has_lights) {
        constexpr uint kDirectMax = 8u;
        constexpr uint kCdfPicks = 4u;
        bool all = nLights <= kDirectMax;
        uint count = all ? nLights : kCdfPicks;
        for (uint s = 0u; s < count; ++s) {
            uint j = s;
            float invP = 1.0f;
            if (!all) {
                float pick = (float(s) + ae_u01(rng)) * (1.0f / float(kCdfPicks));
                uint lo = 0u, hi = nLights - 1u;
                while (lo < hi) {
                    uint mid = (lo + hi) >> 1u;
                    if (pick >= obj[mid].nz.w) lo = mid + 1u;
                    else hi = mid;
                }
                j = lo;
                float pSel = obj[j].ny.w;
                if (pSel <= 0.0f) continue;
                invP = 1.0f / (float(kCdfPicks) * pSel);
            }
            float3 E, d; float dist; uint ignore;
            if (!ae_sample_lamp(obj[j], bank, p, rng, E, d, dist, ignore)) continue;
            float ph = ae_phase_eval_p(dot(rd, d), phase, relax);
            if (ph <= 1e-6f) continue;
            float3 vis = visibility(scene, obj, bank, p, d, dist, time, 0.0f, ignore, false);
            if (peak(vis) <= 0.0f) continue;
            float tr = ae_ratio_tr_box(map, maj, boxC, boxE, p, d, dist, time, rng, staticVol,
                                       feather, excl, exclCount, shadowDens);
            sum += E * vis * (ph * tr * invP);
        }
    }
    // Single unbiased uniform-sphere sky + ground sample (exact 1/(4*pi) pdf, zero pole bias).
    if (peak(au.skyRad.rgb) > 0.0f || peak(au.gndRad.rgb) > 0.0f) {
        float3 ambD = ae_scatter_dir(float3(0, 1, 0), 2.0f * ae_u01(rng) - 1.0f, 2.0f * pi * ae_u01(rng));
        float3 ambC = (ambD.y >= 0.0f) ? au.skyRad.rgb : au.gndRad.rgb;
        if (peak(ambC) > 0.0f) {
            float trA = ae_ratio_tr_box(map, maj, boxC, boxE, p, ambD, INFINITY, time, rng, staticVol,
                                        feather, excl, exclCount, shadowDens);
            sum += ambC * (ae_phase_eval_p(dot(rd, ambD), phase, relax) * trA * 4.0f * pi);
        }
    }
    return sum;
}

// Delta tracking through the 8^3 super-voxel majorant grid; returns true if real scatter occurred at tHit.
inline bool ae_delta_track_box(ThermalGrid map, ThermalGrid maj, float3 boxC, float3 boxE,
                               float3 p, float3 d, float end, float time, thread uint &rng,
                               thread float &tHit, thread float4 &cellHit, bool staticVol = false,
                               float feather = 0.0f, constant float4 *excl = nullptr, uint exclCount = 0u) {
    float2 rngT = ae_box_chord(boxC, boxE, p, d, end);
    if (rngT.y <= rngT.x) return false;
    float3 span = 2.0f * boxE;
    int3 md = int3(maj.get_width(), maj.get_height(), maj.get_depth());
    float3 u0 = clamp(ae_box_uv(boxC, boxE, p + d * rngT.x), 1e-5f, 1.0f - 1e-5f);
    int3 cell = clamp(int3(u0 * float3(md)), int3(0), md - 1);
    int3 step = select(int3(-1), int3(1), d >= 0.0f);
    float3 invD = select(float3(-1e9f), float3(1e9f), d >= 0.0f);
    invD = select(invD, 1.0f / d, abs(d) > 1e-8f);
    float3 csz = span / float3(md);
    float3 nextB = (float3(cell) + select(float3(0.0f), float3(1.0f), d >= 0.0f)) * csz - span * 0.5f + boxC;
    float3 tMax = (nextB - p) * invD;
    float3 tDelta = abs(csz * invD);

    int maxIter = md.x + md.y + md.z + 3;
    float t = rngT.x;
    for (int iter = 0; iter < maxIter && t < rngT.y; ++iter) {
        float tNext = min(rngT.y, min(tMax.x, min(tMax.y, tMax.z)));
        float smaj = float(maj.read(uint3(cell)).x);
        if (smaj > 1e-5f) {
            float tc = t;
            for (int k = 0; k < 32; ++k) {
                tc -= log(max(1e-6f, 1.0f - ae_u01(rng))) / smaj;
                if (tc >= tNext) break;
                float3 wp = p + d * tc;
                float3 uvp = ae_box_uv(boxC, boxE, wp);
                float keep = (feather > 0.0f) ? ae_box_feather(uvp, feather) : 1.0f;
                if (exclCount > 0u && keep > 0.0f) keep *= volume_exclude_mask(excl, exclCount, wp);
                if (keep <= 0.0f) continue;
                float4 c = ae_thermal_at(map, uvp, time, staticVol) * keep;
                if (ae_u01(rng) * smaj < c.a) {
                    tHit = tc;
                    cellHit = c;
                    return true;
                }
            }
        }
        t = tNext;
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) { tMax.x += tDelta.x; cell.x += step.x; }
        else if (tMax.y <= tMax.z)                { tMax.y += tDelta.y; cell.y += step.y; }
        else                                      { tMax.z += tDelta.z; cell.z += step.z; }
        if (any(cell < 0) || any(cell >= md)) break;
    }
    return false;
}

inline bool ae_delta_track(ThermalGrid map, ThermalGrid maj, constant Camera &cam,
                           float3 p, float3 d, float end, float time, thread uint &rng,
                           thread float &tHit, thread float4 &cellHit, bool staticVol = false,
                           constant float4 *excl = nullptr, uint exclCount = 0u) {
    float feather = cam.aerosol.w > 0.f ? cam.extent.w : 0.f;
    return ae_delta_track_box(map, maj, cam.aerosol.xyz, cam.extent.xyz, p, d, end, time, rng, tHit, cellHit, staticVol,
                              feather, excl, exclCount);
}

inline float ae_fine_g3(float3 p) {
    uint3 i = as_type<uint3>(int3(floor(p)));
    uint b = i.x + 1319u * i.y + 195017u * i.z;
    float3 f = fract(p); f = f * f * (3.0f - 2.0f * f);
    uint4 h0 = b + uint4(0u, 1u, 1319u, 1320u);
    h0 ^= h0 >> 16u;
    h0 *= 0x7feb352du;
    h0 ^= h0 >> 15u;
    h0 *= 0x846ca68bu;
    h0 ^= h0 >> 16u;
    uint4 h1 = (b + 195017u) + uint4(0u, 1u, 1319u, 1320u);
    h1 ^= h1 >> 16u;
    h1 *= 0x7feb352du;
    h1 ^= h1 >> 15u;
    h1 *= 0x846ca68bu;
    h1 ^= h1 >> 16u;
    float4 pl = mix(float4(h0 >> 8u) * 0x1p-23f - 1.0f, float4(h1 >> 8u) * 0x1p-23f - 1.0f, f.z);
    float2 rw = mix(pl.xz, pl.yw, f.x);
    return mix(rw.x, rw.y, f.y);
}
// Nyquist-faded world-space billow skin for non-combusting smoke/steam without ae36.
// Squaring g doubles spatial frequency, so each octave fades across fp / ell in [0.25, 0.50].
inline float ae_skin_noise(float sigma, float3 wp, float cell2, float fp, float curlDetail, float age,
                           float4 look0 = float4(0.0f, 0.5f, 1.0f, 0.0f)) {
    // Negative age marks a looping plume; skip the non-periodic world-space scroll fallback.
    if (age < 0.0f) return sigma;
    uint dm = uint(look0.x + 0.5f);
    if (dm == 1u) return sigma;
    float skin = (1.0f - smoothstep(0.20f, 3.2f, sigma)) * smoothstep(0.002f, 0.10f, sigma);
    if (skin <= 0.005f) return sigma;
    float invS = (dm == 0u) ? 1.0f : (1.0f / clamp(look0.z, 0.1f, 8.0f));
    float baseScale = max(cell2 * 2.2f * invS, 0.01f);
    float f1 = 1.0f - smoothstep(0.25f, 0.50f, fp / baseScale);
    if (f1 <= 1e-4f) return sigma;
    float3 mp = wp / baseScale + float3(0.0f, -age * 0.28f, 0.0f);
    float g1 = ae_fine_g3(mp);
    float d0 = (0.68f - g1 * g1) * (0.68f * f1);
    float f2 = 1.0f - smoothstep(0.25f, 0.50f, fp * (2.07f / baseScale));
    if (f2 > 1e-4f) {
        float g2 = ae_fine_g3(mp * 2.07f + 5.7f);
        d0 += (0.68f - g2 * g2) * (0.32f * f2);
    }
    if (dm != 0u) {
        float amp = clamp(look0.y, 0.0f, 2.0f);
        if (amp <= 1e-5f) return sigma;
        float m = (d0 - 0.50f * (0.68f * f1 + 0.32f * f2)) * skin * amp;
        if (dm == 3u) return sigma * clamp(1.0f + m * 0.45f, 0.74f, 1.30f);
        if (dm == 4u) return sigma * clamp(1.0f + m * 0.26f, 0.82f, 1.18f);
        return max(0.0f, sigma * clamp(1.0f + m * 0.75f, 0.30f, 1.55f) - max(0.0f, -m) * 0.08f);
    }
    float grit = saturate((curlDetail - 1.6f) / 1.4f);
    if (grit > 0.001f) {
        float f3 = 1.0f - smoothstep(0.25f, 0.50f, fp * (4.23f / baseScale));
        if (f3 > 1e-4f) {
            float g3 = ae_fine_g3(mp * 4.23f + 11.3f);
            d0 = mix(d0, d0 * 0.72f + (0.55f - g3 * g3) * 0.48f, grit * f3);
        }
    }
    float micro = d0 * skin * min(curlDetail, mix(1.8f, 2.6f, grit));
    return max(0.0f, sigma * clamp(1.0f + micro * mix(0.42f, 0.78f, grit), mix(0.35f, 0.0f, grit), mix(1.38f, 1.65f, grit))
                     - max(0.0f, -micro) * mix(0.12f, 0.32f, grit));
}
// Occupancy-aware log-irradiance gradient of sootDir (H * W, W), pointing toward the
// dominant attenuated direct light source (P1/Fick flux direction) with zero extra VRAM
// when the exact L1 flux grid is unavailable (e.g. multi-plume scenes). Returns (dir, coh).
inline float4 ae_hot_dir_grad(ThermalGrid sootDir, float3 uvp, float3 boxE, float3 fallbackDir) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const float3 luma = float3(0.2126f, 0.7152f, 0.0722f);
    float3 dim = max(float3(sootDir.get_width(), sootDir.get_height(), sootDir.get_depth()), float3(1.0f));
    float3 du = 1.0f / dim;
    float3 hw = max(2.0f * boxE * du, float3(1e-4f));
    float4 c0 = float4(sootDir.sample(s, uvp, level(0.0f)));
    float h0 = (c0.a > 1e-4f) ? log(max(dot(c0.rgb, luma) / c0.a, 1e-5f)) : -11.512925f;
    float3 g = float3(0.0f);
    for (int k = 0; k < 3; ++k) {
        float3 o = float3(0.0f); o[k] = du[k];
        float4 cp = float4(sootDir.sample(s, uvp + o, level(0.0f)));
        float4 cm = float4(sootDir.sample(s, uvp - o, level(0.0f)));
        bool vp = cp.a > 1e-3f, vm = cm.a > 1e-3f;
        float hp = vp ? log(max(dot(cp.rgb, luma) / cp.a, 1e-5f)) : h0;
        float hm = vm ? log(max(dot(cm.rgb, luma) / cm.a, 1e-5f)) : h0;
        float span = (vp && vm) ? (2.0f * hw[k]) : hw[k];
        g[k] = (vp || vm) ? ((hp - hm) / span) : 0.0f;
    }
    float gl = metal::length(g);
    float cellC = min(hw.x, min(hw.y, hw.z));
    float coh = smoothstep(0.02f, 0.35f, gl * cellC);
    float fbl = metal::length(fallbackDir);
    float3 fb = (fbl > 1e-4f) ? (fallbackDir / fbl) : float3(0.0f, -1.0f, 0.0f);
    float3 dir = (gl > 1e-5f) ? mix(fb, g / gl, coh) : fb;
    float dl = metal::length(dir);
    return float4((dl > 1e-5f) ? (dir / dl) : fb, max(coh, 0.35f));
}
inline float ae_fine_dtau_box(ThermalGrid map, float3 boxC, float3 boxE, float3 p, float3 dir, float sig0, float cell2, float time,
    bool staticVol = false, float shadowDens = 1.0f) {
    float2 ch = ae_box_chord(boxC, boxE, p, dir, cell2 * 10.5f);
    float L = max(0.0f, ch.y - max(0.0f, ch.x));
    if (L < cell2 * 0.25f) return 0.0f;
    const float edges[5] = { 0.0f, 1.0f, 3.0f, 6.0f, 10.5f };
    float tauF = 0.0f, sigEnd = sig0;
    for (int k = 0; k < 4; k++) {
        float e0 = min(edges[k] * cell2, L), e1 = min(edges[k + 1] * cell2, L);
        float w = e1 - e0;
        if (w <= 1e-6f) break;
        float s = ae_thermal_at(map, clamp(ae_box_uv(boxC, boxE, p + dir * (0.5f * (e0 + e1))), 0.0f, 1.0f), time, staticVol).a;
        tauF += s * w;
        sigEnd = s;
    }
    float tauC = 0.5f * (sig0 + sigEnd) * L;
    float hi = (shadowDens == 1.0f) ? 1.6f : (1.6f * max(1.0f, min(shadowDens, 3.0f)));
    return clamp((tauF - tauC) * shadowDens, -0.7f, hi);
}
inline float ae_fine_dtau(ThermalGrid map, constant Camera &cam, float3 p, float3 dir, float sig0, float cell2, float time,
    bool staticVol = false) {
    return ae_fine_dtau_box(map, cam.aerosol.xyz, cam.extent.xyz, p, dir, sig0, cell2, time, staticVol);
}

// Evaluate each advected register before blending. A/B share a seed and a
// rotation, so coincident rest coordinates produce identical lobes.
constexpr sampler ae36_clamp(coord::normalized,address::clamp_to_edge,filter::linear);
constexpr sampler ae36_wrap(coord::normalized,address::repeat,filter::linear);

inline float4 ae36_clock(float4 m, float time, float hy, float restPer = 0.f) {
    float t = mix(m.x,m.y,time);
    // A reset cuts interpolation only for the register whose weight vanishes.
    if (!(restPer >= 8.f)) {
        float ta = ceil(m.x/144.f)==ceil(m.y/144.f) ? time : (ceil(t/144.f)==ceil(m.x/144.f) ? 0.f:1.f);
        float tb = ceil((m.x-72.f)/144.f)==ceil((m.y-72.f)/144.f) ? time :
                   (ceil((t-72.f)/144.f)==ceil((m.x-72.f)/144.f) ? 0.f:1.f);
        return float4(ta,tb,.5f-.5f*cos(t*(2.f*pi/144.f)),max(.22f*m.z,3.6f*hy));
    }
    float per = restPer, halfP = 0.5f * per;
    float ta = ceil(m.x/per)==ceil(m.y/per) ? time : (ceil(t/per)==ceil(m.x/per) ? 0.f:1.f);
    float tb = ceil((m.x-halfP)/per)==ceil((m.y-halfP)/per) ? time :
               (ceil((t-halfP)/per)==ceil((m.x-halfP)/per) ? 0.f:1.f);
    return float4(ta,tb,.5f-.5f*cos(t*(2.f*pi/per)),max(.22f*m.z,3.6f*hy));
}
inline float2 ae36_cell(AeLut lut, float3 p) {
    // Center F1 at its LUT mean; small F2-F1 marks a crease between cells.
    float2 v = lut.sample(ae36_wrap,p,level(0.f)).rg;
    return float2(.5949f-smoothstep(.04f,.88f,v.x),
                  smoothstep(.22f,.59f,v.x)*(1.f-smoothstep(.012f,.14f,v.y)));
}
inline float2 ae36_band(AeLut lut, float3 a, float3 b, float2 foot,
                        float ell, float off, float w, float dr2, float2 sf = float2(1.f)) {
    // Fade each band at its own Nyquist limit, including local stretch.
    float2 f = (1.f-smoothstep(float2(.26f),float2(.50f),foot/ell))*sf;
    if (max(f.x,f.y)<=0.f) return float2(0.f);
    float2 A = ae36_cell(lut,a*(.125f/ell)+off);
    float2 B = ae36_cell(lut,b*(.125f/ell)+off);
    float c = exp(-2.8f*dr2/max(ell*ell,1e-10f));
    float vp = rsqrt(max(.5f,1.f-2.f*w*(1.f-w)*(1.f-c)));
    return mix(f.y*B,f.x*A,w)*float2(vp,1.f);
}
inline float ae36_strength(float curlDetail, float4 look0) {
    uint dm = uint(look0.x + .5f);
    if (dm == 0u) return saturate((curlDetail - .55f) / 1.30f);
    if (dm == 1u) return 0.f;
    return saturate(look0.y * .90f);
}
// x = extinction, y = seam weight, z = shell weight.
inline float3 ae36_field(AeMaps m, float3 p, float3 uv, float4 clk, float seedO,
                         float h, float footprint, float raw, float strength,
                         float4 look0 = float4(0.f, .5f, 1.f, 0.f)) {
    uint dm = uint(look0.x + .5f);
    if (dm == 1u) return float3(raw,0,0);
    float q = raw*h;
    float skin = smoothstep(.0008f,.014f,q)*(1.f-smoothstep(.30f,.85f,q))*strength;
    float baseW = (dm == 0u) ? clk.w : (clk.w / clamp(look0.z, .1f, 8.f));
    if (skin<.001f || footprint>=.25f*baseW) return float3(raw,0,0);
    float4 a = mix(float4(m.ao.sample(ae36_clamp,uv,level(0.f))),
                   float4(m.ac.sample(ae36_clamp,uv,level(0.f))),clk.x);
    float4 b = mix(float4(m.bo.sample(ae36_clamp,uv,level(0.f))),
                   float4(m.bc.sample(ae36_clamp,uv,level(0.f))),clk.y);
    float2 st = max(float2(a.w,b.w),float2(1.f));
    float2 fp = footprint*st;
    if (min(fp.x,fp.y)>=.25f*baseW) return float3(raw,0,0);
    float2 sf = float2(1.f);
    if (dm != 0u || look0.w > 0.f) {
        float sMax = (look0.w > 0.f) ? look0.w : (dm == 2u ? 6.f : (dm == 3u ? 2.2f : 3.f));
        float hi = max(sMax, 1e-3f), lo = min(1.f, hi * .5f);
        sf = 1.f - smoothstep(float2(lo), float2(hi), st);
        if (max(sf.x, sf.y) <= 0.f) return float3(raw,0,0);
    }
    float3 dr = a.xyz-b.xyz;
    float dr2 = dot(dr,dr);
    const float3x3 R = float3x3(float3(.80f,.60f,0),float3(-.36f,.48f,.80f),float3(.48f,-.64f,.60f));
    float3 A = R*(p+a.xyz), B = R*(p+b.xyz);
    float2 g = .49f*ae36_band(m.lut,A,B,fp,.500f*baseW,seedO+.41f,clk.z,dr2,sf);
    A=R*A; B=R*B;
    g += .32f*ae36_band(m.lut,A,B,fp,.261f*baseW,seedO+.63f,clk.z,dr2,sf);
    if (dm != 4u) {
        A=R*A; B=R*B;
        g += .19f*ae36_band(m.lut,A,B,fp,.136f*baseW,seedO+.87f,clk.z,dr2,sf);
    }
    float z = (q-.070f)/(q+.070f), d = 1.65f*g.x;
    float shift = .5f*(smoothstep(-.46f,.46f,z+d)-smoothstep(-.46f,.46f,z-d));
    if (dm == 3u) {
        // Billow: subtle convex micro-billow on the outer rim; never shred or punch holes.
        float gain = clamp(1.f+skin*(.55f*g.x+.45f*shift),.68f,1.45f);
        return float3(raw*gain,skin*g.y*1.15f,skin);
    }
    if (dm == 4u) {
        // Diffuse: soft low-contrast puffiness, zero sharp cellular creases.
        float gain = clamp(1.f+skin*(.30f*g.x),.78f,1.22f);
        return float3(raw*gain,0.f,skin*.5f);
    }
    if (dm == 2u) {
        // Wispy: feathery rim modulation without tearing to static.
        float gain = clamp(1.f+skin*(1.10f*g.x+.75f*shift),.25f,1.75f);
        return float3(raw*gain,skin*g.y*.35f,skin);
    }
    float gain = clamp(1.f+skin*(1.55f*g.x+1.10f*shift),.07f,2.15f);
    return float3(raw*gain,skin*g.y,skin);
}
// Directional micro-relief self-shadowing and Worley crease darkening for an
// advected ae36 shell sample. Returns (multiScale, directScale).
inline float2 ae36_micro_mod(AeMaps m, ThermalGrid map, float3 boxC, float3 boxE,
        float4 clk, float seedO, float3 p, float3 d, float time, float h, float fp,
        float raw, float3 v, float strength, float hot,
        float4 look0 = float4(0.f, .5f, 1.f, 0.f), float shadowDens = 1.f) {
    if (v.z < .001f) return float2(1.f);
    float e = clamp(1.12f*fp,.16f*h,.42f*h);
    float3 p1 = p+e*d, u1 = ae_box_uv(boxC,boxE,p1);
    float r1 = all(u1>=0.f) && all(u1<=1.f) ? thermal_at(map,u1,time).a : 0.f;
    float s1 = ae36_field(m,p1,u1,clk,seedO,h,fp,r1,strength,look0).x;
    float D = v.z*(v.x-s1)/(v.x+s1+.014f/h);
    // The cone already integrates macro extinction. Shadow only the residual.
    float residual = .5f*e*((v.x-raw)+(s1-r1))*shadowDens;
    float shHi = (shadowDens == 1.f) ? .78f : (.78f*max(1.f,min(shadowDens,2.5f)));
    float shadow = exp(-clamp(residual+.36f*max(-D,0.f)*shadowDens,-.20f,shHi));
    float multi = (1.f-.21f*v.y)*(1.f+mix(.42f,.20f,hot)*D);
    float direct = (1.f-.12f*v.y)*clamp(1.f+.93f*D,.36f,1.75f)*shadow;
    return float2(multi, direct);
}
inline float3 ae36_shade(AeMaps m, ThermalGrid map, float3 boxC, float3 boxE, AetherUni au,
        float4 clk, float3 p, float3 uv, float3 rd, float time, float h, float fp,
        float raw, float3 v, float strength, float3 M, float3 H) {
    float4 f = float4(m.flux.sample(ae36_clamp,uv,level(0.f)));
    float3 j = f.xyz/max(f.w,1e-5f);
    float j2 = dot(j,j);
    float3 key = j*rsqrt(max(j2,1e-9f));
    float3 w0 = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
    if (au.ext.meta.x <= 0.5f && (uint(au.mode.y) & 32u) != 0u && dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    AePhase ph = ae_phase_for(au.albedo.w, au.optics.x, w0, au.ext.look2, uint(au.mode.y));
    float mu = dot(rd, key);
    float phase = clamp(4.f*pi*ae_mipsh_phase(mu, ph, .08f), .28f, 10.f);
    float dir = smoothstep(.025f,.48f,j2);
    float hotVis = dir * smoothstep(.02f, .45f, lum(H) / max(lum(H + M), 1e-5f));
    float mPhase = clamp(4.f*pi*ae_wrenninge_phase(mu, ph), .55f, 2.8f);
    float powder = ae_powder(v.x * h * 4.f, mu);
    H *= mix(1.f, phase, dir) * mix(1.f, powder, dir);
    M *= mix(1.f, mPhase, .35f * hotVis) * mix(1.f, powder, .30f * hotVis);
    if (v.z<.001f) return M+H;
    float hot = dir*smoothstep(.025f,.38f,lum(H)/max(lum(H+M),1e-5f));
    float3 d = mix(float3(0,1,0),key,hot);
    float d2 = dot(d,d);
    d = d2>1e-5f ? d*rsqrt(max(d2,1e-5f)) : float3(0,1,0);
    float2 mm = ae36_micro_mod(m,map,boxC,boxE,clk,au.micro.w,p,d,time,h,fp,raw,v,strength,hot,au.ext.look0,au.ext.look1.w);
    return M*mm.x+H*mm.y;
}
inline float3 ae36_guide(ThermalGrid map, float3 u, float3 du, float3 h, float time, float3 fallback) {
    float3 a=float3(1,-1,-1), b=float3(-1,-1,1), c=float3(-1,1,-1), d=float3(1,1,1);
    float3 g = a*thermal_at(map,u+a*du,time).a+b*thermal_at(map,u+b*du,time).a
             + c*thermal_at(map,u+c*du,time).a+d*thermal_at(map,u+d*du,time).a;
    g /= h;
    float g2=dot(g,g);
    return g2>1e-8f ? -g*rsqrt(max(g2,1e-8f)) : fallback;
}

// Pure R3 starts with free flight at the eye. On a shared chord the
// first scatter is a quadrature node; continue that path at bounce one.
__attribute__((noinline)) void ae_walk_box(World scene, device const Object *obj, device const MapBank &bank, uint nLights,
                        ThermalGrid map, ThermalGrid maj, float3 boxC, float3 boxE, AeLightUni au,
                        AePhase phase, float3 w0, ray r, float end, float time, thread uint &rng, int first,
                        bool staticVol, thread float3 &power, thread float3 &radiance,
                        float feather = 0.0f, constant float4 *excl = nullptr, uint exclCount = 0u,
                        float shadowDens = 1.0f, float lightScale = 1.0f) {
    int maxB = clamp(int(au.mode.z + 0.5f), 1, 256);
    float3 rp = r.origin, rd = r.direction;
    float rEnd = end;
    float3 thru = power;
    for (int b = first; b < maxB; ++b) {
        float tHit; float4 cell;
        if (!ae_delta_track_box(map, maj, boxC, boxE, rp, rd, rEnd, time, rng, tHit, cell, staticVol,
                                feather, excl, exclCount)) {
            if (b == 0) return; // Primary escape: continue to geometry or sky.
            // Subsequent escapes already contributed through next-event estimation.
            power = float3(0.0f);
            return;
        }
        float3 xp = rp + rd * tHit;
        if (cell.a > 1e-5f && (uint(au.mode.y) & 32u) == 0u) {
            float emS = ((uint(au.mode.y) & 64u) == 0u && au.pt0Flux.w > 1.0f) ? au.pt0Flux.w : 1.0f;
            if (b == 0 && lightScale != 1.0f) emS *= lightScale;
            radiance += thru * (cell.rgb * emS / cell.a);
        }
        // Relax the phase anisotropy after four scatters.
        float relax = clamp(float(max(b - 3, 0)) / 6.0f, 0.0f, 0.85f);
        float3 nee = ae_nee_box(scene, obj, bank, nLights, map, maj, boxC, boxE, au, phase, xp, rd, time, relax, rng, staticVol,
                                feather, excl, exclCount, shadowDens);
        radiance += thru * w0 * nee;
        thru *= w0;
        // Russian roulette after bounce 4
        if (b >= 4) {
            float q = clamp(max(thru.x, max(thru.y, thru.z)), 0.05f, 0.96f);
            if (ae_u01(rng) > q) { power = float3(0.0f); return; }
            thru /= q;
        }
        rd = ae_phase_sample_p(rd, phase, relax, rng);
        rp = xp;
        rEnd = INFINITY;
    }
    power = float3(0.0f);
}


inline float3 ae_hybrid_residual(ThermalGrid soot, ThermalGrid sootDir, float3 uvp, float3 rd) {
    constexpr sampler haze(coord::normalized, address::clamp_to_edge, filter::linear);
    float3 l0 = float3(soot.sample(haze, uvp, level(0.0f)).rgb);
    if (!is_null_texture(sootDir)) {
        float4 d4 = float4(sootDir.sample(haze, uvp, level(0.0f)));
        float invW = smoothstep(0.0f, 0.015f, d4.a) / max(d4.a, 1e-4f);
        l0 *= invW;
        float3 l1 = d4.xyz * invW;
        float l1m = metal::length(l1);
        if (l1m > 1e-4f) {
            float mu = dot(rd, l1 / l1m);
            float mod = clamp(1.0f + 0.55f * mu * clamp(l1m / max(dot(l0, float3(0.33f)), 1e-3f), 0.0f, 1.0f), 0.45f, 1.85f);
            l0 *= mod;
        }
    }
    return l0;
}

