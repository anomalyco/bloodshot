// Evaluate one active plume's extinction (sigma_t) and total volumetric source
// (emission + sigma_t * in-scattered radiance) at world point wp, accumulating
// into the shared RTE step for overlapping multi-plume intervals.
inline void ae_eval_plume_sample(device const MapBank &bank, device const PlumeGpuDesc &pd, uint idx,
                                 float3 wp, float3 rd, float time, float keep, float T, float cell2,
                                 thread uint &rng, thread float &sigmaSum, thread float3 &srcSum,
                                 thread float3 &nAcc) {
    float3 boxC = pd.center.xyz, boxE = pd.extent.xyz;
    float3 uvp = ae_box_uv(boxC, boxE, wp);
    if (any(uvp < 0.f) || any(uvp > 1.f)) return;
    keep *= ae_box_feather(uvp, pd.extent.w);
    if (keep <= 0.f) return;
    uint base = idx * kPlumeTexPerSlot;
    uint tflags = pd.meta.x;
    int mode = int(pd.mode.x + 0.5f);
    uint sflags = uint(pd.mode.y + 0.5f);
    bool hasMaj = (tflags & kPlumeFlagMaj) != 0u;
    bool grid = mode != 0 && hasMaj;
    if (grid) {
        ThermalGrid maj = bank.plumeTex[base + 3u];
        int3 md = int3(maj.get_width(), maj.get_height(), maj.get_depth());
        int3 mc = clamp(int3(uvp * float3(md)), int3(0), md - 1);
        if (float(maj.read(uint3(mc)).x) <= 1e-5f) return;
    }
    constexpr sampler haze(coord::normalized, address::clamp_to_edge, filter::linear);
    ThermalGrid map = bank.plumeTex[base];
    ThermalGrid soot = bank.plumeTex[base + 1u];
    float emScale = ((sflags & 96u) == 0u && pd.pt0Flux.w > 1.0f) ? pd.pt0Flux.w : 1.0f;
    if (!grid) {
        float4 cv = thermal_at(map, uvp, time);
        if (cv.a > 1e-4f) cv.rgb += float3(soot.sample(haze, uvp, level(0.f)).rgb);
        cv.rgb *= emScale;
        cv *= keep;
        if (cv.a > 0.f || peak(cv.rgb) > 0.f) {
            sigmaSum += cv.a;
            srcSum += cv.rgb;
            nAcc += cv.a * (-rd);
        }
        return;
    }
    bool staticVol = pd.sunRad.w > 0.5f;
    bool steamOnly = (sflags & 32u) != 0u;
    float4 cv = ae_thermal_at(map, uvp, time, staticVol);
    if (cv.a > 1e-4f && (mode == 2 || mode == 5) && pd.optics.y > 0.5f && (sflags & 8u) != 0u) {
        float skin = (1.0f - smoothstep(0.20f, 3.2f, cv.a)) * smoothstep(0.002f, 0.10f, cv.a);
        if (skin > 0.005f) {
            float3 mp = wp / max(cell2 * 2.2f, 0.01f) + float3(0.0f, -pd.optics.w * 0.28f, 0.0f);
            float g1 = ae_fine_g3(mp), g2 = ae_fine_g3(mp * 2.07f + 5.7f);
            float grit = saturate((pd.optics.y - 1.6f) / 1.4f);
            float d0 = (0.68f - g1 * g1) * 0.68f + (0.68f - g2 * g2) * 0.32f;
            if (grit > 0.001f) {
                float g3 = ae_fine_g3(mp * 4.23f + 11.3f);
                d0 = mix(d0, d0 * 0.72f + (0.55f - g3 * g3) * 0.48f, grit);
            }
            float micro = d0 * skin * min(pd.optics.y, mix(1.8f, 2.6f, grit));
            cv.a = max(0.0f, cv.a * clamp(1.0f + micro * mix(0.42f, 0.78f, grit), mix(0.35f, 0.0f, grit), mix(1.38f, 1.65f, grit))
                             - max(0.0f, -micro) * mix(0.12f, 0.32f, grit));
        }
    }
    cv.a *= keep;
    if (!steamOnly) cv.rgb *= keep * emScale;
    if (cv.a <= 1e-4f && (steamOnly || peak(cv.rgb) <= 0.f)) return;
    float3 w0 = clamp(pd.albedo.rgb, float3(0.0f), float3(0.999f));
    if (dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    AePhase phase = ae_phase_prep(pd.albedo.w, pd.optics.x);
    const float3 luma = float3(0.2126f, 0.7152f, 0.0722f);
    float3 l0 = float3(0.0f), N = -rd;
    if (cv.a > 1e-4f && (mode == 3 || mode == 4)) {
        ThermalGrid maj = bank.plumeTex[base + 3u];
        AeLightUni lu = ae_light_from_desc(pd);
        l0 = w0 * ae_nee_box(map, maj, boxC, boxE, lu, phase, wp, rd, time, 0.f, rng, staticVol);
        if (mode == 4 && (tflags & kPlumeFlagSootDir) != 0u) {
            l0 += ae_hybrid_residual(soot, bank.plumeTex[base + 2u], uvp, rd) * emScale;
        } else if (mode == 3) {
            float3 thru = w0, sd = ae_phase_sample_p(rd, phase, 0.f, rng);
            ae_walk_box(map, maj, boxC, boxE, lu, phase, w0, ray(wp, sd, 0.f, INFINITY),
                        INFINITY, time, rng, 1, staticVol, thru, l0);
        }
    } else if (cv.a > 1e-4f && (tflags & kPlumeFlagSootDir) != 0u) {
        ThermalGrid sootDir = bank.plumeTex[base + 2u];
        bool cubic = (mode == 2 || mode == 5);
        float3 sRGB = (cubic ? ae_bspline4(soot, uvp).rgb : float3(soot.sample(haze, uvp, level(0.f)).rgb)) * emScale;
        float4 d4 = cubic ? ae_bspline4(sootDir, uvp) : float4(sootDir.sample(haze, uvp, level(0.f)));
        d4.rgb *= emScale;
        float invW = smoothstep(0.0f, 0.06f, d4.a) / max(d4.a, 1e-4f);
        float sunY = (pd.sunDir.w > 0.5f) ? dot(pd.sunRad.rgb, luma) : 0.0f;
        float sunPh = (pd.sunDir.w > 0.5f)
            ? clamp(ae_phase_eval_p(dot(rd, pd.sunDir.xyz), phase, 0.10f) * 4.0f * pi, 0.28f, 9.0f) : 1.0f;
        float3 cells = float3(map.get_width(), map.get_height(), map.get_depth() / 2);
        float3 hWorld = (2.0f * boxE) / max(cells, float3(1.0f));
        float3 uvH = 1.0f / max(cells, float3(1.0f)), inv2H = 0.5f / hWorld;
        if (mode == 5 && (tflags & (kPlumeFlagR5Ord | kPlumeFlagR5Lut)) == (kPlumeFlagR5Ord | kPlumeFlagR5Lut)) {
            float4 e4 = ae_bspline4(bank.plumeTex[base + 4u], uvp) * invW;
            float3 phiSum = sRGB * invW, pE = d4.rgb * invW;
            float g1 = clamp(pd.skyRad.w, -0.95f, 0.98f);
            float3 sunLs = float3(0.0f), hotDir = float3(0.0f);
            if (sunY > 0.0f) {
                constexpr sampler s1(coord::normalized, address::clamp_to_edge, filter::linear);
                float muS = dot(rd, pd.sunDir.xyz);
                float4 sunPk = bank.plumeLut[idx].sample(s1, clamp(0.5f + 0.5f * muS, 0.0f, 1.0f));
                float sunP1 = ae_phase_eval_p(muS, phase, 0.0f);
                float3 w2 = w0 * w0, w3 = w2 * w0, w4 = w2 * w2;
                sunLs = (w0*(e4.x*sunP1) + w2*(e4.y*sunPk.y) + w3*(e4.z*sunPk.z) + w4*(e4.w*sunPk.w)) * pd.sunRad.rgb;
                hotDir += pd.sunDir.xyz * sunY;
            }
            float phPts = 1.0f / (4.0f * pi), epSum = 0.0f;
            float4 pPos[2] = { pd.pt0Pos, pd.pt1Pos }, pFlx[2] = { pd.pt0Flux, pd.pt1Flux };
            for (int k = 0; k < 2; ++k) if (pPos[k].w > 0.0f) {
                float3 dl = pPos[k].xyz - wp; float d2 = dot(dl, dl);
                float3 ld = dl * rsqrt(max(d2, 1e-6f));
                float ep = dot(pFlx[k].rgb, luma) / (d2 + pPos[k].w);
                phPts = (phPts * epSum + clamp(ae_phase_eval_p(dot(rd, ld), phase, 0.28f), 0.02f, 0.90f) * ep) /
                    max(epSum + ep, 1e-8f);
                epSum += ep; hotDir += ld * ep;
            }
            float hdl = metal::length(hotDir);
            float3 hUnit = (hdl > 1e-5f) ? (hotDir / hdl) : float3(0, 1, 0);
            float pRes = ae_hg(dot(rd, hUnit), pow5(max(g1, 0.f)) * 0.80f);
            float fineMod = 1.0f;
            if (T > 0.015f && cv.a > 0.02f) {
                float3 g3 = -ae_density_grad(map, uvp, uvH, inv2H, time, staticVol);
                float gl = metal::length(g3);
                if (gl > 1e-5f) {
                    float3 nm = mix(-rd, g3 / gl, smoothstep(0.04f, 0.85f, gl * cell2));
                    float nl = metal::length(nm);
                    if (nl > 1e-5f) N = nm / nl;
                }
                if (hdl > 1e-5f)
                    fineMod = exp(-ae_fine_dtau_box(map, boxC, boxE, wp, hUnit, cv.a, cell2, time, staticVol)) *
                        mix(0.84f, 1.16f, 0.5f + 0.5f * dot(N, hUnit));
            }
            float hemi = mix(0.80f, 1.16f, 0.5f + 0.5f * N.y);
            l0 = (sunLs + pE * phPts) * fineMod + w0 * phiSum * (mix(1.0f / (4.0f * pi), pRes, 0.28f) * hemi);
        } else if (mode == 2) {
            float3 lMulti = sRGB * invW, lDir = d4.rgb * invW;
            float phSum = sunY * sunPh, eSum = sunY;
            float3 hotDir = (sunY > 0.0f) ? pd.sunDir.xyz * sunY : float3(0.0f);
            float4 pPos[2] = { pd.pt0Pos, pd.pt1Pos }, pFlx[2] = { pd.pt0Flux, pd.pt1Flux };
            for (int k = 0; k < 2; ++k) if (pPos[k].w > 0.0f) {
                float3 dl = pPos[k].xyz - wp; float d2 = dot(dl, dl);
                float3 ld = dl * rsqrt(max(d2, 1e-6f));
                float ep = dot(pFlx[k].rgb, luma) / (d2 + pPos[k].w);
                float pp = clamp(ae_phase_eval_p(dot(rd, ld), phase, 0.14f) * 4.0f * pi, 0.30f, 8.5f);
                phSum += ep * pp; eSum += ep; hotDir += ld * ep;
            }
            float fireY = (!steamOnly && (sflags & 2048u) != 0u) ? dot(lDir, luma) * 4.0f : 0.0f;
            if (fireY > 1e-5f) {
                float3 fd = float3(boxC.x, boxC.y - 0.65f * boxE.y, boxC.z) - wp;
                hotDir += fd * (rsqrt(max(dot(fd, fd), 1e-4f)) * fireY); eSum += fireY; phSum += fireY;
            }
            float phHot = (eSum > 1e-6f) ? (phSum / eSum) : 1.0f;
            float hdl = metal::length(hotDir);
            float3 hUnit = (hdl > 1e-5f) ? (hotDir / hdl) : float3(0.0f, 1.0f, 0.0f);
            float fineMod = 1.0f;
            if (T > 0.015f && cv.a > 0.02f) {
                float3 g3 = -ae_density_grad(map, uvp, uvH, inv2H, time, staticVol);
                float gl = metal::length(g3);
                if (gl > 1e-5f) {
                    float3 nm = mix(-rd, g3 / gl, smoothstep(0.04f, 0.85f, gl * cell2));
                    float nl = metal::length(nm);
                    if (nl > 1e-5f) N = nm / nl;
                }
                if (eSum > 1e-6f && dot(lDir, luma) > 1e-5f) {
                    float dTau = ae_fine_dtau_box(map, boxC, boxE, wp, hUnit, cv.a, cell2, time, staticVol);
                    fineMod = (fireY > 1e-5f)
                        ? exp(-dTau * 1.55f) * mix(0.42f, 1.48f, 0.5f + 0.5f * dot(N, hUnit))
                        : exp(-dTau * 1.15f) * mix(0.70f, 1.28f, 0.5f + 0.5f * dot(N, hUnit));
                }
                lMulti *= (fireY > 1e-5f) ? mix(1.22f, 0.68f, 0.5f + 0.5f * N.y) : mix(0.82f, 1.14f, 0.5f + 0.5f * N.y);
            }
            l0 = lMulti + lDir * (phHot * fineMod);
        } else {
            l0 = sRGB * invW;
            float3 l1 = d4.xyz * invW;
            float l1m = metal::length(l1);
            if (l1m > 1e-4f) {
                float anisoK = clamp(l1m / max(dot(l0, luma), 1e-3f), 0.0f, 1.0f);
                l0 *= mix(1.0f, sunPh, anisoK * 0.55f);
            }
        }
    }
    if (steamOnly && mode != 3 && mode != 4)
        l0 *= clamp(cv.r, mix(0.76f, 0.58f, saturate((pd.optics.y - 1.6f) / 1.4f)), 1.02f);
    sigmaSum += cv.a;
    srcSum += cv.a * l0 + (steamOnly ? float3(0.0f) : cv.rgb);
    nAcc += cv.a * N;
}

// Front-to-back sub-interval sweep across 2..16 independent plumes (plus optional
// cryo fields). Empty gaps between disjoint boxes are skipped in O(1); overlapping
// intervals sum extinction and source terms per step so occlusion is order-independent.
void thermal_segment_multi(World scene, device const Object *objects, device const MapBank &bank, CryoRay q,
                           ThermalGrid map0, ThermalGrid soot0, ThermalGrid sootDir0,
                           constant AetherUni &au, constant Camera &cam, ray r, float end, float time, float u,
                           uint seed, thread float3 &power, thread float3 &radiance,
                           float pitch, thread float4 *volHit) {
    device const PlumeTable *tbl = plume_table(bank);
    uint count = min(tbl->header.x, kPlumeMax);
    float2 chords[16];
    float cellSize[16];
    uint hitMask = 0u;
    float tAll0 = INFINITY, tAll1 = 0.0f;
    for (uint i = 0u; i < count; ++i) {
        device const PlumeGpuDesc &pd = tbl->slot[i];
        float2 ch = pd.activeCenter.w > 0.5f
            ? ae_box_chord(pd.activeCenter.xyz, pd.activeExtent.xyz, r.origin, r.direction, end)
            : float2(0.f);
        chords[i] = ch;
        if (ch.y > ch.x) {
            hitMask |= 1u << i;
            tAll0 = min(tAll0, ch.x);
            tAll1 = max(tAll1, ch.y);
            ThermalGrid m = bank.plumeTex[i * kPlumeTexPerSlot];
            float3 cells = float3(m.get_width(), m.get_height(), m.get_depth() / 2);
            float3 hw = (2.0f * pd.extent.xyz) / max(cells, float3(1.0f));
            cellSize[i] = min(hw.x, min(hw.y, hw.z));
        } else {
            cellSize[i] = 1.0f;
        }
    }
    bool cold = has_cryo && q.mask != 0;
    if (cold) { tAll0 = min(tAll0, q.span.x); tAll1 = max(tAll1, q.span.y); }
    if ((!hitMask && !cold) || tAll1 <= tAll0) return;
    float t = tAll0, T = 1.0f, tSum = 0.0f, wSum = 0.0f, uj = u;
    float3 light = float3(0.0f), nSum = float3(0.0f);
    uint rng = seed ^ uint(u * 4294967295.0f) ^ 0x9e3779b9u;
    if (rng == 0u) rng = 1u;
    uint exclCount = min(uint(au.gndRad.w), 16u);
    CryoLight cache = {};
    [[unroll(1)]] for (uint seg = 0u; seg < 36u && t < tAll1 && T > 0.0005f; ++seg) {
        uint active = 0u;
        float tNext = tAll1, segCell = INFINITY;
        for (uint bits = hitMask; bits; bits &= bits - 1u) {
            uint i = ctz(bits);
            float2 ch = chords[i];
            if (t < ch.x) tNext = min(tNext, ch.x);
            else if (t < ch.y) {
                active |= 1u << i;
                tNext = min(tNext, ch.y);
                segCell = min(segCell, cellSize[i]);
            }
        }
        bool inCold = false;
        if (cold) {
            if (t < q.span.x) tNext = min(tNext, q.span.x);
            else if (t < q.span.y) { inCold = true; tNext = min(tNext, q.span.y); }
        }
        if (tNext <= t) { t += max(1e-6f, abs(t) * 1e-6f); continue; }
        if (!active && !inCold) { t = tNext; continue; }
        float segLen = tNext - t;
        uint maxSteps = inCold ? 384u : 256u;
        float dsBase = max(active ? segCell * 0.75f : segLen, segLen / float(maxSteps));
        float tc = t;
        uint sub = 0u;
        [[unroll(1)]] for (uint it = 0u; it < maxSteps + 256u && sub < maxSteps && tc < tNext && T > 0.0005f; ++it) {
            if (!inCold) {
                float tSkip = ae_multi_empty_exit(bank, tbl, active, r.origin, r.direction, tc, tNext);
                if (tSkip > tc) { tc = tSkip; continue; }
            }
            float ds = min(tNext - tc, dsBase);
            if (inCold) {
                float cw = cryo_step(q, r.origin + r.direction * tc, q.width + tc * pitch, ds);
                float floorDs = sub < maxSteps / 2u ? max(1e-8f, tc * 1.2e-7f) : (tNext - tc) / float(maxSteps - sub);
                ds = min(tNext - tc, max(cw, floorDs));
            }
            uj = fract(uj + 0.754877666f);
            float tm = tc + ds * (0.25f + 0.5f * uj);
            float3 wp = r.origin + r.direction * tm;
            float keep = (exclCount > 0u) ? volume_exclude_mask(au.excl, exclCount, wp) : 1.0f;
            float sigmaSum = 0.0f;
            float3 srcSum = float3(0.0f), nAcc = float3(0.0f);
            if (keep > 0.0f) {
                for (uint bits = active; bits; bits &= bits - 1u) {
                    uint i = ctz(bits);
                    ae_eval_plume_sample(bank, tbl->slot[i], i, wp, r.direction, time, keep, T,
                                         cellSize[i], rng, sigmaSum, srcSum, nAcc);
                }
            }
            if (inCold) {
                float3 nc = -r.direction;
                float4 cc = cryo_sample(scene, objects, bank, cam, q, map0, soot0, sootDir0,
                                        int(au.mode.x + 0.5f), clamp(au.albedo.rgb, float3(0.f), float3(0.999f)),
                                        r, tm, time, cache, nc, au);
                if (cc.a > 0.0f) { sigmaSum += cc.a; srcSum += cc.rgb; nAcc += cc.a * nc; }
            }
            if (sigmaSum > 1e-6f || peak(srcSum) > 0.0f) {
                float tau = ds * sigmaSum;
                float tr = exp(-tau);
                float absorb = 1.0f - tr;
                float spanInt = (tau < 0.001f) ? ds * (1.0f - 0.5f * tau) : (absorb / max(sigmaSum, 1e-8f));
                light += T * (srcSum * spanInt);
                float wStep = T * absorb;
                if (volHit != nullptr && wStep > 1e-4f) {
                    float tMid = tc + ds * (tau > 1e-3f ? (1.0f / tau - tr / max(absorb, 1e-6f)) : (0.5f - tau / 12.0f));
                    float3 N = sigmaSum > 1e-6f ? (nAcc / sigmaSum) : -r.direction;
                    nSum += N * wStep; tSum += tMid * wStep; wSum += wStep;
                }
                T *= tr;
            }
            tc += ds;
            ++sub;
        }
        t = tNext;
    }
    if (volHit != nullptr && wSum > 0.25f) {
        float nl = metal::length(nSum);
        *volHit = float4(nl > 1e-5f ? nSum / nl : -r.direction, tSum / wSum);
    }
    radiance += power * light;
    power *= T;
}
void thermal_segment(World scene, device const Object *objects, device const MapBank &bank, CryoRay q,
                     ThermalGrid map, ThermalGrid soot, ThermalGrid sootDir, ThermalGrid maj,
                     ThermalGrid r5Ord, texture1d<float,access::sample> r5Lut,
                     constant AetherUni &au, constant Camera &cam, ray r, float end, float time, float u,
                     uint seed, thread float3 &power, thread float3 &radiance,
                     AeMaps mx, float pitch, thread float4 *volHit = nullptr) {
    if (has_thermal && plume_count(bank) > 1u) {
        thermal_segment_multi(scene, objects, bank, q, map, soot, sootDir, au, cam, r, end, time, u, seed,
                              power, radiance, pitch, volHit);
        return;
    }
    if ((uint(au.mode.y)&64u)!=0u) {
        ae_coupled_segment(scene,objects,bank,q,map,soot,sootDir,maj,r5Ord,mx,au,cam,r,end,time,u,seed,
                           power,radiance,volHit);
        return;
    }
    bool cold = has_cryo && q.mask!=0;
    float2 range = has_thermal && !is_null_texture(map) ? air_chord(cam,r.origin,r.direction,end) : float2(0);
    float length = range.y - range.x;
    bool gas = length>0;
    if (!gas && !cold) return;
    int mode = int(au.mode.x + 0.5f);

    // R0: Exact legacy single-scatter dark-soot raymarch (bit-identical for all existing films!)
    float feather = cam.aerosol.w > 0.f ? cam.extent.w : 0.f;
    bool grid = gas && mode!=0 && !is_null_texture(maj);
    if (!cold && !grid) {
        float3 a = grid_uv(cam, r.origin + range.x * r.direction);
        float3 axis = .5f * length * r.direction / cam.extent.xyz;
        float3 cells = float3(map.get_width(), map.get_height(), map.get_depth() / 2);
        uint n = uint(clamp(ceil(peak(abs(axis) * cells) * .81f), 1.f, 256.f));
        float3 delta = axis / float(n);
        float ds = length / float(n);
        float3 light = 0;
        float T = 1;
        uint exclCount = uint(au.gndRad.w);
        [[unroll(1)]] for (uint k = 0; k < n; ++k) {
            float3 pos = a + (float(k) + u) * delta;
            float keep = ae_box_feather(pos, feather);
            if (keep <= 0.f) continue;
            if (exclCount > 0u) {
                float3 wp = r.origin + (range.x + (float(k) + u) * ds) * r.direction;
                keep *= volume_exclude_mask(au.excl, exclCount, wp);
                if (keep <= 0.f) continue;
            }
            float4 cell = thermal_at(map, pos, time);
            constexpr sampler haze(coord::normalized, address::clamp_to_edge, filter::linear);
            if (cell.w > .0001f) cell.xyz += float3(soot.sample(haze, pos, level(0.f)).xyz);
            if (au.pt0Flux.w > 1.f) cell.xyz *= au.pt0Flux.w;
            cell *= keep;
            float tau = ds * cell.a;
            float tr = exp(-tau);
            float span = tau < .001f ? ds * (1 - .5f * tau) : (1 - tr) / max(1e-8f, cell.a);
            light += cell.rgb * (T * span);
            T *= tr;
        }
        radiance += power * light;
        power *= T;
        return;
    }

    float3 w0 = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
    if (dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    constexpr sampler haze(coord::normalized, address::clamp_to_edge, filter::linear);
    uint rng = seed ^ uint(u * 4294967295.0f) ^ 0x9e3779b9u;
    if (rng == 0u) rng = 1u;

    bool staticVol = au.sunRad.w > 0.5f;
    AePhase phase = ae_phase_prep(au.albedo.w, au.optics.x);

    if (!cold && mode == 3) {
        ae_walk(map,maj,cam,au,phase,w0,r,end,time,rng,0,staticVol,power,radiance);
        return;
    }

    // R4 uses delta tracking for the first event, then a directional SH residual.
    if (!cold && mode == 4) {
        float tHit; float4 cell;
        if (!ae_delta_track(map, maj, cam, r.origin, r.direction, end, time, rng, tHit, cell, staticVol)) {
            return; // ray passed cleanly through volume!
        }
        float3 xp = r.origin + r.direction * tHit;
        if (cell.a > 1e-5f && (uint(au.mode.y) & 32u) == 0u) radiance += power * (cell.rgb / cell.a);
        // Exact unbiased 1st-bounce NEE with HG-Draine Mie phase & ratio-tracking shadows
        float3 s1 = ae_nee(map, maj, cam, au, phase, xp, r.direction, time, 0.0f, rng, staticVol);
        radiance += power * w0 * s1;
        // Zero-noise directional L0 + L1 multi-scattering residual (bounces 2..inf)
        radiance += power * ae_hybrid_residual(soot,sootDir,grid_uv(cam,xp),r.direction);
        power = float3(0.0f);
        return;
    }

    // Amanatides-Woo traversal of occupied thermal bricks and clipped cold fields.
    bool steamOnly = grid && (uint(au.mode.y) & 32u) != 0u;
    float emScale = ((uint(au.mode.y) & 96u) == 0u && au.pt0Flux.w > 1.0f) ? au.pt0Flux.w : 1.0f;
    float3 span = gas ? 2.0f * cam.extent.xyz : float3(1);
    float3 cells = gas ? float3(map.get_width(), map.get_height(), map.get_depth() / 2) : float3(1);
    int3 md = grid ? int3(maj.get_width(),maj.get_height(),maj.get_depth()) : int3(ceil(cells/8.f));
    float3 hWorld = span / cells;
    float3 inv2H = 0.5f / hWorld;
    float cell2 = min(hWorld.x, min(hWorld.y, hWorld.z));
    float3 uvH = 1.0f / cells;
    float3 uStart = gas ? clamp(grid_uv(cam,r.origin+r.direction*range.x),1e-5f,1.f-1e-5f) : float3(0);
    int3 cell = clamp(int3(uStart * float3(md)), int3(0), md - 1);
    int3 stepD = select(int3(-1), int3(1), r.direction >= 0.0f);
    float3 csz = span / float3(md);
    float3 nextB = (float3(cell) + select(float3(0.0f), float3(1.0f), r.direction >= 0.0f)) * csz - span * 0.5f + cam.aerosol.xyz;
    float3 tMax = float3(abs(r.direction.x) > 1e-8f ? (nextB.x - r.origin.x) / r.direction.x : INFINITY,
                         abs(r.direction.y) > 1e-8f ? (nextB.y - r.origin.y) / r.direction.y : INFINITY,
                         abs(r.direction.z) > 1e-8f ? (nextB.z - r.origin.z) / r.direction.z : INFINITY);
    float3 tDelta = float3(abs(r.direction.x) > 1e-8f ? abs(csz.x / r.direction.x) : INFINITY,
                           abs(r.direction.y) > 1e-8f ? abs(csz.y / r.direction.y) : INFINITY,
                           abs(r.direction.z) > 1e-8f ? abs(csz.z / r.direction.z) : INFINITY);
    int maxIter = md.x + md.y + md.z + 3 + (cold ? 2 : 0);
    const float3 luma = float3(0.2126f, 0.7152f, 0.0722f);
    float3 light = float3(0.0f), nSum = float3(0.0f);
    float T = 1.0f, t = range.x, tSum = 0.0f, wSum = 0.0f;
    float sunPh = (au.sunDir.w > 0.5f) ? clamp(ae_phase_eval_p(dot(r.direction, au.sunDir.xyz), phase, 0.10f) * 4.0f * pi, 0.28f, 9.0f)
        : 1.0f;
    float sunY = (au.sunDir.w > 0.5f) ? dot(au.sunRad.rgb, luma) : 0.0f;
    float sunP1 = 0.0f;
    float4 sunPk = float4(0.0f);
    if (mode == 5 && sunY > 0.0f && !is_null_texture(r5Lut)) {
        constexpr sampler s1(coord::normalized, address::clamp_to_edge, filter::linear);
        float muS = dot(r.direction, au.sunDir.xyz);
        sunPk = r5Lut.sample(s1, clamp(0.5f + 0.5f * muS, 0.0f, 1.0f));
        sunP1 = ae_phase_eval_p(muS, phase, 0.0f);
    }
    const bool baked36 = true;
    bool v36 = mode==2 && steamOnly && au.micro.z>0.f && !is_null_texture(mx.lut)
               && !is_null_texture(mx.ao) && !is_null_texture(mx.bo)
               && !is_null_texture(mx.ac) && !is_null_texture(mx.bc) && !is_null_texture(mx.flux);
    bool eye36 = v36 && volHit!=nullptr;
    float cut = v36 ? (eye36 ? .001f:.004f) : .0005f;
    float strength = saturate((au.optics.y-.55f)/1.30f);
    float4 clk = eye36 ? ae36_clock(au.micro,time,hWorld.y) : float4(0.f);
    float priorQ = 0.f;
    bool gotN = false, split36 = false;
    float3 guideN = -r.direction;

    // Extend the DDA with at most two intervals outside the grid. Cold
    // occupancy also overrides an empty majorant brick *inside* the grid.
    // All three regions share the same throughput and volume guide.
    CryoLight cache = {};
    float stop = range.y;
    if (cold) {
        t = gas ? min(range.x,q.span.x) : q.span.x;
        stop = max(stop,q.span.y);
    }
    [[unroll(1)]] for (int iter = 0; iter < maxIter && t < stop && T > cut; ++iter) {
        bool inside = gas && t>=range.x && t<range.y;
        float tMin = min(tMax.x, min(tMax.y, tMax.z));
        float tNext = inside ? min(range.y,tMin) : t<range.x ? range.x : stop;
        bool occupied = inside && (!grid || float(maj.read(uint3(cell)).x)>1e-5f);
        bool droplets = cold && t<q.span.y && tNext>q.span.x;
        if ((occupied || droplets) && tNext>t) {
            float tc = occupied ? t : max(t,q.span.x);
            float until = occupied ? tNext : min(tNext,q.span.y);
            float uj = u;
            int budget = droplets ? 384 : 96;
            [[unroll(1)]] for (int sub = 0; sub < budget && tc < until && T > cut; ++sub) {
                bool hi = occupied && eye36 && T>=.12f;
                float wish = cell2*mix(.36f,1.25f,1.f-smoothstep(.02f,.45f,T));
                float edgeDs = clamp(.93f*tc*pitch,.16f*cell2,.32f*cell2);
                if (v36) wish = !eye36 ? 1.25f*cell2 :
                    hi ? (priorQ<.001f ? .56f*cell2 : priorQ>.85f ? .36f*cell2 : edgeDs) :
                         (T>.02f ? .78f : 1.25f)*cell2;
                // Reserve enough distance per step to finish a diagonal brick within the cap.
                float floorDs = v36 ? (until-tc)/float(budget-sub) : 0.f;
                if (droplets) {
                    // Spend the first half freely on thin filaments, even
                    // when the next cold box is many diameters away.
                    floorDs = sub<budget/2 ? max(1e-8f,tc*1.2e-7f) : (until-tc)/float(budget-sub);
                    wish = cryo_step(q,r.origin+r.direction*tc,q.width+tc*pitch,occupied ? wish : until-tc);
                }
                float ds = min(until-tc,max(wish,floorDs));
                uj = fract(uj+.754877666f);
                float jit = .25f+.5f*uj;
                float tm = tc+ds*jit;
                float3 wp = r.origin+r.direction*tm;
                float3 uvp = occupied ? grid_uv(cam,wp) : float3(0);
                float4 cv = occupied ? ae_thermal_at(map,uvp,time,staticVol) : float4(0);
                if (hi && priorQ<.001f && cv.a*cell2>.001f && ds>1.12f*edgeDs) {
                    ds = max(floorDs,edgeDs);
                    tm = tc+ds*jit;
                    wp = r.origin+r.direction*tm;
                    uvp = grid_uv(cam,wp);
                    cv = ae_thermal_at(map,uvp,time,staticVol);
                }
                // Split the first bracketed silhouette crossing; the next step covers the remainder.
                if (hi && !split36 && priorQ<.030f && cv.a*cell2>=.030f) {
                    float qa = cell2*ae_thermal_at(map,grid_uv(cam,r.origin+tc*r.direction),time,staticVol).a;
                    float qb = cell2*ae_thermal_at(map,grid_uv(cam,r.origin+(tc+ds)*r.direction),time,staticVol).a;
                    if (qa<.030f && qb>=.030f) {
                        float mid = tc+.5f*ds;
                        float qm = cell2*ae_thermal_at(map,grid_uv(cam,r.origin+mid*r.direction),time,staticVol).a;
                        ds = max(floorDs,ds*(qm>=.030f ? .25f:.75f));
                        split36=true;
                        tm=tc+ds*jit;
                        wp=r.origin+r.direction*tm;
                        uvp=grid_uv(cam,wp);
                        cv=ae_thermal_at(map,uvp,time,staticVol);
                    }
                }
                float raw = cv.a, fp = max(tm*pitch,ds);
                priorQ = raw*cell2;
                float detail36 = strength*smoothstep(.12f,.23f,T);
                float3 v = float3(raw,0,0);
                if (hi && raw>1e-4f) {
                    v = ae36_field(mx,wp,uvp,clk,au.micro.w,cell2,fp,raw,detail36);
                    cv.a = v.x;
                }
                if (!v36 && cv.a > 1e-4f && (mode == 2 || mode == 5) && au.optics.y > 0.5f && (uint(au.mode.y) & 8u) != 0u) {
                    // Camera-T-independent smooth convex billow skin (1 - g^2 domes, zero spiky abs() fibers or voxel stairs!)
                    float skin = (1.0f - smoothstep(0.20f, 3.2f, cv.a)) * smoothstep(0.002f, 0.10f, cv.a);
                    if (skin > 0.005f) {
                        float3 mp = wp / max(cell2 * 2.2f, 0.01f) + float3(0.0f, -au.optics.w * 0.28f, 0.0f);
                        float g1 = ae_fine_g3(mp), g2 = ae_fine_g3(mp * 2.07f + 5.7f);
                        float grit = saturate((au.optics.y - 1.6f) / 1.4f);
                        float d0 = (0.68f - g1 * g1) * 0.68f + (0.68f - g2 * g2) * 0.32f;
                        if (grit > 0.001f) {
                            float g3 = ae_fine_g3(mp * 4.23f + 11.3f);
                            d0 = mix(d0, d0 * 0.72f + (0.55f - g3 * g3) * 0.48f, grit);
                        }
                        float micro = d0 * skin * min(au.optics.y, mix(1.8f, 2.6f, grit));
                        cv.a = max(0.0f, cv.a * clamp(1.0f + micro * mix(0.42f, 0.78f, grit), mix(0.35f, 0.0f, grit), mix(1.38f, 1.65f, grit))
                                         - max(0.0f, -micro) * mix(0.12f, 0.32f, grit));
                    }
                }
                float keep = (occupied && feather > 0.f) ? ae_box_feather(uvp, feather) : 1.f;
                if (au.gndRad.w > 0.0f && keep > 0.f && (cv.a > 0.0f || (!steamOnly && peak(cv.rgb) > 0.0f)))
                    keep *= volume_exclude_mask(au.excl, uint(au.gndRad.w), wp);
                if (keep < 1.f) { cv.a *= keep; if (!steamOnly) cv.rgb *= keep; }
                if (!steamOnly && emScale > 1.0f) cv.rgb *= emScale;
                float3 nc = -r.direction;
                float4 cc = float4(0);
                if (droplets && tm>=q.span.x && tm<=q.span.y)
                    cc = cryo_sample(scene,objects,bank,cam,q,map,soot,sootDir,mode,w0,r,tm,time,cache,nc,au);
                if (cv.a > 1e-4f || cc.a>0 || (occupied && !grid && peak(cv.rgb)>0)) {
                    float3 l0 = float3(0.0f);
                    float3 N = -r.direction;
                    if (cv.a>1e-4f && !grid) {
                        cv.rgb += float3(soot.sample(haze,uvp,level(0.f)).rgb) * (emScale * keep);
                    } else if (cv.a>1e-4f && (mode==3 || mode==4)) {
                        l0 = w0*ae_nee(map,maj,cam,au,phase,wp,r.direction,time,0.f,rng,staticVol);
                        if (mode==4) l0 += ae_hybrid_residual(soot,sootDir,uvp,r.direction) * emScale;
                        else {
                            float3 thru = w0, rd = ae_phase_sample_p(r.direction,phase,0.f,rng);
                            ae_walk(map,maj,cam,au,phase,w0,ray(wp,rd,0.f,INFINITY),INFINITY,time,rng,1,staticVol,thru,l0);
                        }
                    } else if (cv.a>1e-4f && !is_null_texture(sootDir)) {
                        bool cubic = (mode==2 || mode==5) && (!v36 || (hi && !baked36));
                        float3 sRGB = (cubic ? ae_bspline4(soot,uvp).rgb : float3(soot.sample(haze,uvp,level(0.f)).rgb)) * emScale;
                        float4 d4 = cubic ? ae_bspline4(sootDir,uvp) : float4(sootDir.sample(haze,uvp,level(0.f)));
                        d4.rgb *= emScale;
                        float conf = smoothstep(0.0f, 0.06f, d4.a);
                        float invW = conf / max(d4.a, 1e-4f);
                        if (mode == 5 && !is_null_texture(r5Ord) && !is_null_texture(r5Lut)) {
                            float4 e4 = ae_bspline4(r5Ord, uvp) * invW;
                            float3 phiSum = sRGB * invW;
                            float3 pE = d4.rgb * invW;
                            float g1 = clamp(au.skyRad.w, -0.95f, 0.98f);
                            float3 sunLs = float3(0.0f);
                            float3 hotDir = float3(0.0f);
                            if (sunY > 0.0f) {
                                float3 w2 = w0*w0, w3 = w2*w0, w4 = w2*w2;
                                sunLs = (w0*(e4.x*sunP1) + w2*(e4.y*sunPk.y) + w3*(e4.z*sunPk.z) + w4*(e4.w*sunPk.w)) * au.sunRad.rgb;
                                hotDir += au.sunDir.xyz * sunY;
                            }
                            float phPts = 1.0f / (4.0f * pi), epSum = 0.0f;
                            if (au.pt0Pos.w > 0.0f) {
                                float3 dl = au.pt0Pos.xyz - wp;
                                float d2 = dot(dl, dl);
                                float3 ld = dl * rsqrt(max(d2, 1e-6f));
                                float ep = dot(au.pt0Flux.rgb, luma) / (d2 + au.pt0Pos.w);
                                phPts = (phPts * epSum + clamp(ae_phase_eval_p(dot(r.direction, ld), phase, 0.28f), 0.02f, 0.90f) * ep) /
                                    max(epSum + ep, 1e-8f);
                                epSum += ep; hotDir += ld * ep;
                            }
                            if (au.pt1Pos.w > 0.0f) {
                                float3 dl = au.pt1Pos.xyz - wp;
                                float d2 = dot(dl, dl);
                                float3 ld = dl * rsqrt(max(d2, 1e-6f));
                                float ep = dot(au.pt1Flux.rgb, luma) / (d2 + au.pt1Pos.w);
                                phPts = (phPts * epSum + clamp(ae_phase_eval_p(dot(r.direction, ld), phase, 0.28f), 0.02f, 0.90f) * ep) /
                                    max(epSum + ep, 1e-8f);
                                epSum += ep; hotDir += ld * ep;
                            }
                            float hdl = metal::length(hotDir);
                            float3 hUnit = (hdl > 1e-5f) ? (hotDir / hdl) : float3(0,1,0);
                            float pRes = ae_hg(dot(r.direction, hUnit), pow5(max(g1, 0.f)) * 0.80f);
                            float fineMod = 1.0f;
                            if (T > 0.015f && cv.a > 0.02f) {
                                float3 g3 = -ae_density_grad(map, uvp, uvH, inv2H, time, staticVol);
                                float gl = metal::length(g3);
                                if (gl > 1e-5f) {
                                    float3 nm = mix(-r.direction, g3 / gl, smoothstep(0.04f, 0.85f, gl * cell2));
                                    float nl = metal::length(nm);
                                    if (nl > 1e-5f) N = nm / nl;
                                }
                                if (hdl > 1e-5f)
                                    fineMod = exp(-ae_fine_dtau(map, cam, wp, hUnit, cv.a, cell2, time, staticVol)) *
                                    mix(0.84f, 1.16f, 0.5f + 0.5f * dot(N, hUnit));
                            }
                            float hemi = mix(0.80f, 1.16f, 0.5f + 0.5f * N.y);
                            l0 = (sunLs + pE * phPts) * fineMod + w0 * phiSum * (mix(1.0f / (4.0f * pi), pRes, 0.28f) * hemi);
                        } else if (v36) {
                            if (eye36 && !gotN && priorQ>.026f) {
                                guideN = ae36_guide(map,uvp,.55f*uvH,hWorld,time,-r.direction);
                                gotN = true;
                            }
                            N = guideN;
                            l0 = ae36_shade(mx,map,cam,au,clk,wp,uvp,r.direction,time,cell2,fp,
                                            raw,v,detail36,sRGB*invW,d4.rgb*invW);
                        } else if (mode == 2) {
                            float3 lMulti = sRGB * invW;
                            float3 lDir = d4.rgb * invW;
                            // Per-source HG-Draine phase against hot lights only (never mixed with blue sky!)
                            float phSum = sunY * sunPh, eSum = sunY;
                            float3 hotDir = (sunY > 0.0f) ? au.sunDir.xyz * sunY : float3(0.0f);
                            if (au.pt0Pos.w > 0.0f) {
                                float3 dl = au.pt0Pos.xyz - wp;
                                float d2 = dot(dl, dl), invL = rsqrt(max(d2, 1e-6f));
                                float3 ld = dl * invL;
                                float ep = dot(au.pt0Flux.rgb, luma) / (d2 + au.pt0Pos.w);
                                float pp = clamp(ae_phase_eval_p(dot(r.direction, ld), phase, 0.14f) * 4.0f * pi, 0.30f, 8.5f);
                                phSum += ep * pp;
                                eSum += ep;
                                hotDir += ld * ep;
                            }
                            if (au.pt1Pos.w > 0.0f) {
                                float3 dl = au.pt1Pos.xyz - wp;
                                float d2 = dot(dl, dl), invL = rsqrt(max(d2, 1e-6f));
                                float3 ld = dl * invL;
                                float ep = dot(au.pt1Flux.rgb, luma) / (d2 + au.pt1Pos.w);
                                float pp = clamp(ae_phase_eval_p(dot(r.direction, ld), phase, 0.14f) * 4.0f * pi, 0.30f, 8.5f);
                                phSum += ep * pp;
                                eSum += ep;
                                hotDir += ld * ep;
                            }
                            float fireY = (!steamOnly && (uint(au.mode.y) & 2048u) != 0u) ? dot(lDir, luma) * 4.0f : 0.0f;
                            if (fireY > 1e-5f) {
                                float3 fd = float3(cam.aerosol.x, cam.aerosol.y - 0.65f * cam.extent.y, cam.aerosol.z) - wp;
                                hotDir += fd * (rsqrt(max(dot(fd, fd), 1e-4f)) * fireY); eSum += fireY; phSum += fireY;
                            }
                            float phHot = (eSum > 1e-6f) ? (phSum / eSum) : 1.0f;
                            float hdl = metal::length(hotDir);
                            float3 hUnit = (hdl > 1e-5f) ? (hotDir / hdl) : float3(0.0f, 1.0f, 0.0f);
                            float fineMod = 1.0f;
                            if (T > 0.015f && cv.a > 0.02f) {
                                // Central world-scaled 2x gradient (reliable outward normal)
                                float3 g3 = -ae_density_grad(map, uvp, uvH, inv2H, time, staticVol);
                                float gl = metal::length(g3);
                                float nRel = smoothstep(0.04f, 0.85f, gl * cell2);
                                if (gl > 1e-5f) {
                                    float3 nm = mix(-r.direction, g3 / gl, nRel);
                                    float nl = metal::length(nm);
                                    if (nl > 1e-5f) N = nm / nl;
                                }
                                if (eSum > 1e-6f && dot(lDir, luma) > 1e-5f) {
                                    float dTau = ae_fine_dtau(map, cam, wp, hUnit, cv.a, cell2, time, staticVol);
                                    fineMod = (fireY > 1e-5f)
                                        ? exp(-dTau * 1.55f) * mix(0.42f, 1.48f, 0.5f + 0.5f * dot(N, hUnit))
                                        : exp(-dTau * 1.15f) * mix(0.70f, 1.28f, 0.5f + 0.5f * dot(N, hUnit));
                                }
                                // Sculptural tilt: underside-lit for combusting fire, sky-lit otherwise.
                                lMulti *= (fireY > 1e-5f) ? mix(1.22f, 0.68f, 0.5f + 0.5f * N.y) : mix(0.82f, 1.14f, 0.5f + 0.5f * N.y);
                            }
                            l0 = lMulti + lDir * (phHot * fineMod);
                        } else {
                            l0 = sRGB * invW;
                            float3 l1 = d4.xyz * invW;
                            float l1m = metal::length(l1);
                            if (l1m > 1e-4f) {
                                float anisoK = clamp(l1m / max(dot(l0, luma), 1e-3f), 0.0f, 1.0f);
                                l0 *= mix(1.0f, sunPh, anisoK * 0.55f);
                            }
                        }
                    }
                    if (steamOnly && mode!=3 && mode!=4)
                        l0 *= clamp(cv.r, mix(0.76f, 0.58f, saturate((au.optics.y - 1.6f) / 1.4f)), 1.02f);
                    if (cc.a>0) {
                        // cc.rgb is sigma_c * S_c. Keep thermal emission per
                        // unit length separate; it sees the same combined T.
                        float sigma = cv.a+cc.a;
                        l0 = (cv.a*l0+cc.rgb)/sigma;
                        N = (cv.a*N+cc.a*nc)/sigma;
                        cv.a = sigma;
                    }
                    float tau = ds * cv.a;
                    float tr = exp(-tau);
                    float absorb = 1.0f - tr;
                    float wStep = T * absorb;
                    if (steamOnly) {
                        light += wStep * l0;
                    } else {
                        float spanInt = (tau < 0.001f) ? ds * (1.0f - 0.5f * tau) : (absorb / cv.a);
                        light += T * (l0 * absorb + cv.rgb * spanInt);
                    }
                    if (volHit != nullptr && wStep > 1e-4f) {
                        float tMid = tc + ds * (tau > 1e-3f ? (1.0f / tau - tr / max(absorb, 1e-6f)) : (0.5f - tau / 12.0f));
                        nSum += N * wStep;
                        tSum += tMid * wStep;
                        wSum += wStep;
                    }
                    T *= tr;
                }
                tc += ds;
            }
        }
        t = tNext;
        if (!inside) continue;
        float eps = max(1e-6f, abs(tMin) * 1e-6f);
        if (tMax.x <= tMin + eps) { tMax.x += tDelta.x; cell.x += stepD.x; }
        if (tMax.y <= tMin + eps) { tMax.y += tDelta.y; cell.y += stepD.y; }
        if (tMax.z <= tMin + eps) { tMax.z += tDelta.z; cell.z += stepD.z; }
        if (any(cell < 0) || any(cell >= md)) {
            if (!cold) break;
            t = range.y;
        }
    }
    if (volHit != nullptr && wSum > 0.25f) {
        float nl = metal::length(nSum);
        *volHit = float4(nl > 1e-5f ? nSum / nl : -r.direction, tSum / wSum);
    }
    radiance += power * light;
    power *= T;
}

#endif // AE_PREPASS
