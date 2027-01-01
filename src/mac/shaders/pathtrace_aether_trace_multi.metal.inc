// Evaluate one active plume's extinction (sigma_t) and total volumetric source
// (emission + sigma_t * in-scattered radiance) at world point wp, accumulating
// into the shared RTE step for overlapping multi-plume intervals.
inline void ae_eval_plume_sample(World scene, device const Object *objects, device const MapBank &bank, uint nLights,
                                 device const PlumeGpuDesc &pd, uint idx,
                                 float3 wp, float3 rd, float time, float keep, float T, float cell2,
                                 float fp, bool primary, AeLut lut, constant float4 *excl, uint exclCount,
                                 thread uint &rng, thread float &sigmaSum, thread float3 &srcSum,
                                 thread float3 &nAcc, bool sceneLight = false) {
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
        if (sceneLight && pd.ext.look4.y != 1.f) cv.rgb *= pd.ext.look4.y;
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
    bool comb = !steamOnly && (sflags & 2048u) != 0u;
    const float3 luma = float3(0.2126f, 0.7152f, 0.0722f);
    float3 cells = float3(map.get_width(), map.get_height(), map.get_depth() / 2);
    float3 hWorld = (2.0f * boxE) / max(cells, float3(1.0f));
    float4 cv = ae_thermal_at(map, uvp, time, staticVol);
    bool has36 = mode == 2 && (tflags & kPlumeFlagAe36) != 0u && pd.micro.z > 0.f && !is_null_texture(lut);
    bool hi36 = has36 && primary && T >= 0.12f;
    float raw = cv.a, detail36 = 0.0f;
    float4 clk = float4(0.0f);
    float3 v36 = float3(raw, 0.0f, 0.0f);
    AeMaps mx36 = {};
    // On fire plumes, gate advected ae36 micro-detail strictly to cold, non-emissive smoke.
    if (hi36 && raw > 1e-4f && (steamOnly || dot(cv.rgb, luma) <= 0.0f)) {
        mx36 = AeMaps{bank.plumeTex[base + 4u], bank.plumeTex[base + 5u],
                      bank.plumeTex[base + 6u], bank.plumeTex[base + 7u], lut, {}, {}};
        detail36 = ae36_strength(pd.optics.y, pd.ext.look0) * smoothstep(0.12f, 0.23f, T);
        clk = ae36_clock(pd.micro, time, hWorld.y, pd.ext.meta.z);
        v36 = ae36_field(mx36, wp, uvp, clk, pd.micro.w, cell2, fp, raw, detail36, pd.ext.look0);
        cv.a = v36.x;
    }
    if (!has36 && !comb && (steamOnly || peak(cv.rgb) <= 1e-4f) &&
        cv.a > 1e-4f && (mode == 2 || mode == 5) && pd.optics.y > 0.5f && (sflags & 8u) != 0u) {
        cv.a = ae_skin_noise(cv.a, wp, cell2, max(fp, cell2), pd.optics.y, pd.optics.w, pd.ext.look0);
    }
    cv.a *= keep;
    if (!steamOnly) cv.rgb *= keep * emScale;
    if (cv.a <= 1e-4f && (steamOnly || peak(cv.rgb) <= 0.f)) return;
    float3 w0 = clamp(pd.albedo.rgb, float3(0.0f), float3(0.999f));
    if (pd.ext.meta.x <= 0.5f && steamOnly && dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    AePhase phase = ae_phase_for(pd.albedo.w, pd.optics.x, w0, pd.ext.look2, sflags);
    float3 l0 = float3(0.0f), N = -rd;
    if (cv.a > 1e-4f && (mode == 3 || mode == 4)) {
        ThermalGrid maj = bank.plumeTex[base + 3u];
        AeLightUni lu = ae_light_from_desc(pd);
        l0 = w0 * ae_nee_box(scene, objects, bank, nLights, map, maj, boxC, boxE, lu, phase, wp, rd, time, 0.f, rng, staticVol,
                             pd.extent.w, excl, exclCount, pd.ext.look1.w);
        if (mode == 4 && (tflags & kPlumeFlagSootDir) != 0u) {
            l0 += ae_hybrid_residual(soot, bank.plumeTex[base + 2u], uvp, rd) * emScale;
        } else if (mode == 3) {
            float3 thru = w0, sd = ae_phase_sample_p(rd, phase, 0.f, rng);
            ae_walk_box(scene, objects, bank, nLights, map, maj, boxC, boxE, lu, phase, w0, ray(wp, sd, 0.f, INFINITY),
                        INFINITY, time, rng, 1, staticVol, thru, l0, pd.extent.w, excl, exclCount, pd.ext.look1.w);
        }
    } else if (cv.a > 1e-4f && (tflags & kPlumeFlagSootDir) != 0u) {
        ThermalGrid sootDir = bank.plumeTex[base + 2u];
        bool hiShade = primary && T >= 0.05f;
        bool cubic = (mode == 2 || mode == 5) && hiShade && !has36;
        float3 sRGB = (cubic ? ae_bspline4(soot, uvp).rgb : float3(soot.sample(haze, uvp, level(0.f)).rgb)) * emScale;
        float4 d4 = cubic ? ae_bspline4(sootDir, uvp) : float4(sootDir.sample(haze, uvp, level(0.f)));
        d4.rgb *= emScale;
        float invW = smoothstep(0.0f, 0.06f, d4.a) / max(d4.a, 1e-4f);
        float sunY = (pd.sunDir.w > 0.5f) ? dot(pd.sunRad.rgb, luma) : 0.0f;
        float sunPh = (pd.sunDir.w > 0.5f)
            ? ((mode == 2)
                ? clamp(ae_mipsh_phase(dot(rd, pd.sunDir.xyz), phase, 0.08f) * 4.0f * pi, 0.28f, 10.0f)
                : clamp(ae_phase_eval_p(dot(rd, pd.sunDir.xyz), phase, 0.10f) * 4.0f * pi, 0.28f, 9.0f))
            : 1.0f;
        float3 uvH = 1.0f / max(cells, float3(1.0f)), inv2H = 0.5f / hWorld;
        if (mode == 5 && (tflags & (kPlumeFlagR5Ord | kPlumeFlagR5Lut)) == (kPlumeFlagR5Ord | kPlumeFlagR5Lut)) {
            ThermalGrid r5t = bank.plumeTex[base + 4u];
            float4 e4 = (cubic ? ae_bspline4(r5t, uvp) : float4(r5t.sample(haze, uvp, level(0.f)))) * invW;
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
            if (hiShade && cv.a > 0.02f) {
                float3 g3 = -ae_density_grad(map, uvp, uvH, inv2H, time, staticVol);
                float gl = metal::length(g3);
                if (gl > 1e-5f) {
                    float3 nm = mix(-rd, g3 / gl, smoothstep(0.04f, 0.85f, gl * cell2));
                    float nl = metal::length(nm);
                    if (nl > 1e-5f) N = nm / nl;
                }
                if (hdl > 1e-5f)
                    fineMod = exp(-ae_fine_dtau_box(map, boxC, boxE, wp, hUnit, cv.a, cell2, time, staticVol, pd.ext.look1.w)) *
                        mix(0.84f, 1.16f, 0.5f + 0.5f * dot(N, hUnit));
            }
            float hemi = mix(0.80f, 1.16f, 0.5f + 0.5f * N.y);
            l0 = (sunLs + pE * phPts) * fineMod + w0 * phiSum * (mix(1.0f / (4.0f * pi), pRes, 0.28f) * hemi);
        } else if (mode == 2) {
            float3 lMulti = sRGB * invW, lDir = d4.rgb * invW;
            float dirY = dot(lDir, luma), multiY = dot(lMulti, luma);
            float phSum = sunY * sunPh, eSum = sunY;
            float3 hotDir = (sunY > 0.0f) ? pd.sunDir.xyz * sunY : float3(0.0f);
            float4 pPos[2] = { pd.pt0Pos, pd.pt1Pos }, pFlx[2] = { pd.pt0Flux, pd.pt1Flux };
            for (int k = 0; k < 2; ++k) if (pPos[k].w > 0.0f) {
                float3 dl = pPos[k].xyz - wp; float d2 = dot(dl, dl);
                float3 ld = dl * rsqrt(max(d2, 1e-6f));
                float ep = dot(pFlx[k].rgb, luma) / (d2 + pPos[k].w);
                float pp = clamp(ae_mipsh_phase(dot(rd, ld), phase, 0.12f) * 4.0f * pi, 0.28f, 9.0f);
                phSum += ep * pp; eSum += ep; hotDir += ld * ep;
            }
            float extY = eSum;
            float radToIrr = (4.0f * pi) / max(dot(w0, luma), 0.02f);
            float warmD = comb ? smoothstep(0.20f, 0.60f, (lDir.r - lDir.b) / max(lDir.r + lDir.b, 1e-5f)) : 0.0f;
            float3 fb = float3(pd.activeCenter.x, pd.activeCenter.y - 0.65f * pd.activeExtent.y, pd.activeCenter.z) - wp;
            float fireY = comb ? (dirY * radToIrr * (extY > 1e-6f ? warmD : 1.0f)) : 0.0f;
            if (fireY > 1e-6f) {
                float4 fd = hiShade ? ae_hot_dir_grad(sootDir, uvp, boxE, fb)
                                    : float4(fb * rsqrt(max(dot(fb, fb), 1e-4f)), 0.5f);
                float fPh = clamp(ae_mipsh_phase(dot(rd, fd.xyz), phase, 0.25f) * 4.0f * pi, 0.30f, 6.0f);
                // When direct radiance is strongly warm, external cool light is shadowed here;
                // scale down unattenuated extY so firelight owns the sculpting direction.
                float keepExt = 1.0f - 0.85f * warmD;
                hotDir = hotDir * keepExt + fd.xyz * (fireY * fd.w);
                eSum = eSum * keepExt + fireY;
                phSum = phSum * keepExt + fireY * mix(1.0f, fPh, fd.w);
            }
            float phHot = (eSum > 1e-6f) ? (phSum / eSum) : 1.0f;
            float hdl = metal::length(hotDir);
            float3 hUnit = (hdl > 1e-5f) ? (hotDir / hdl) : float3(0.0f, 1.0f, 0.0f);
            float dirCoh = (eSum > 1e-6f) ? saturate(hdl / eSum) : 0.0f;
            float hotVis = smoothstep(0.0f, 0.40f, dirY / max(dirY + multiY, 1e-5f));
            float fireFrac = comb ? ((extY > 1e-6f ? warmD : 1.0f) * hotVis) : 0.0f;
            float muH = dot(rd, hUnit);
            float powder = ae_powder(cv.a * cell2 * 4.0f, muH);
            float mPhase = clamp(ae_wrenninge_phase(muH, phase) * 4.0f * pi, 0.55f, 2.8f);
            lMulti *= mix(1.0f, mPhase, 0.35f * hotVis * dirCoh) * mix(1.0f, powder, 0.30f * hotVis * dirCoh);
            float fineMod = mix(1.0f, powder, dirCoh);
            float warmM = comb ? smoothstep(0.18f, 0.65f, (lMulti.r - lMulti.b) / max(lMulti.r + lMulti.b, 1e-5f)) : 0.0f;
            if (hiShade && cv.a > 0.02f) {
                float3 g3 = -ae_density_grad(map, uvp, uvH, inv2H, time, staticVol);
                float gl = metal::length(g3);
                if (gl > 1e-5f) {
                    float nRel = smoothstep(0.02f, 0.28f, (gl * cell2) / max(cv.a, 0.02f / cell2));
                    float3 nm = mix(-rd, g3 / gl, nRel);
                    float nl = metal::length(nm);
                    if (nl > 1e-5f) N = nm / nl;
                }
                float dTau = 0.0f;
                bool haveDTau = false;
                if (eSum > 1e-6f && dirY > 1e-5f) {
                    dTau = ae_fine_dtau_box(map, boxC, boxE, wp, hUnit, cv.a, cell2, time, staticVol, pd.ext.look1.w);
                    haveDTau = true;
                    float ndh = 0.5f + 0.5f * dot(N, hUnit);
                    float fExt = exp(-dTau * 1.15f) * mix(0.70f, 1.28f, ndh);
                    float fFire = exp(-dTau * 1.55f) * mix(0.42f, 1.48f, ndh);
                    fineMod *= mix(fExt, fFire, fireFrac);
                }
                float ny = 0.5f + 0.5f * N.y;
                float mTilt = mix(mix(0.82f, 1.14f, ny), mix(1.22f, 0.68f, ny), fireFrac);
                if (warmM > 0.02f) {
                    bool reuseH = haveDTau && fireFrac > 0.25f;
                    float3 mDir = reuseH ? hUnit : (fb * rsqrt(max(dot(fb, fb), 1e-4f)));
                    float dTauM = reuseH ? dTau : ae_fine_dtau_box(map, boxC, boxE, wp, mDir, cv.a, cell2, time, staticVol, pd.ext.look1.w);
                    float mFire = exp(-dTauM * 0.70f) * mix(0.55f, 1.42f, 0.5f + 0.5f * dot(N, mDir));
                    mTilt = mix(mTilt, mFire, warmM);
                }
                lMulti *= mTilt;
            }
            if (has36 && v36.z >= 0.001f) {
                float hot = dirCoh * hotVis;
                float3 ambD = mix(float3(0.0f, 1.0f, 0.0f), float3(0.0f, -1.0f, 0.0f), warmM);
                float3 md36 = mix(ambD, hUnit, hot);
                float md2 = dot(md36, md36);
                md36 = md2 > 1e-5f ? md36 * rsqrt(md2) : float3(0.0f, 1.0f, 0.0f);
                float2 mm = ae36_micro_mod(mx36, map, boxC, boxE, clk, pd.micro.w, wp, md36,
                                           time, cell2, fp, raw, v36, detail36, hot, pd.ext.look0, pd.ext.look1.w);
                lMulti *= mm.x;
                fineMod *= mm.y;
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
    if (steamOnly && mode != 3 && mode != 4) {
        float crLo = (uint(pd.ext.look0.x + 0.5f) == 3u) ? 0.55f
                   : mix(0.76f, 0.58f, saturate((pd.optics.y - 1.6f) / 1.4f));
        l0 *= clamp(cv.r, crLo, 1.02f);
    }
    sigmaSum += cv.a;
    float3 em = steamOnly ? float3(0.0f) : ((sceneLight && pd.ext.look4.y != 1.0f) ? (cv.rgb * pd.ext.look4.y) : cv.rgb);
    srcSum += cv.a * l0 + em;
    nAcc += cv.a * N;
}

// Front-to-back sub-interval sweep across 2..16 independent plumes (plus optional
// cryo fields). Empty gaps between disjoint boxes are skipped in O(1); overlapping
// intervals sum extinction and source terms per step so occlusion is order-independent.
__attribute__((noinline)) void thermal_segment_multi(World scene, device const Object *objects, device const MapBank &bank, CryoRay q,
                           ThermalGrid map0, ThermalGrid soot0, ThermalGrid sootDir0,
                           constant AetherUni &au, constant Camera &cam, ray r, float end, float time, float u,
                           uint seed, thread float3 &power, thread float3 &radiance,
                           float pitch, thread float4 *volHit, AeLut lut = {}, bool sceneLight = false, AirSegment air = {}) {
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
        bool seg36 = false;
        float tNext = tAll1, segCell = INFINITY;
        for (uint bits = hitMask; bits; bits &= bits - 1u) {
            uint i = ctz(bits);
            float2 ch = chords[i];
            if (t < ch.x) tNext = min(tNext, ch.x);
            else if (t < ch.y) {
                active |= 1u << i;
                seg36 = seg36 || (tbl->slot[i].meta.x & kPlumeFlagAe36) != 0u;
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
        bool eye36 = seg36 && volHit != nullptr && !is_null_texture(lut);
        uint maxSteps = (inCold || eye36) ? 384u : 256u;
        float minStepK = (volHit != nullptr) ? 0.36f : 0.75f;
        float tc = t, priorQ = 0.0f;
        uint sub = 0u;
        [[unroll(1)]] for (uint it = 0u; it < maxSteps + 256u && sub < maxSteps && tc < tNext && T > 0.0005f; ++it) {
            if (!inCold) {
                float tSkip = ae_multi_empty_exit(bank, tbl, active, r.origin, r.direction, tc, tNext);
                if (tSkip > tc) { tc = tSkip; priorQ = 0.0f; continue; }
            }
            float wish = active ? segCell * mix(minStepK, 1.25f, 1.0f - smoothstep(0.02f, 0.45f, T)) : (tNext - tc);
            if (eye36 && T >= 0.12f && priorQ >= 0.001f && priorQ <= 0.85f)
                wish = min(wish, clamp(0.93f * tc * pitch, 0.16f * segCell, 0.32f * segCell));
            float floorDs = sub < maxSteps / 2u ? max(1e-8f, tc * 1.2e-7f) : (tNext - tc) / float(maxSteps - sub);
            if (inCold) wish = cryo_step(q, r.origin + r.direction * tc, q.width + tc * pitch, wish);
            float ds = min(tNext - tc, max(wish, floorDs));
            uj = fract(uj + 0.754877666f);
            float tm = tc + ds * (0.25f + 0.5f * uj);
            float3 wp = r.origin + r.direction * tm;
            float keep = (exclCount > 0u) ? volume_exclude_mask(au.excl, exclCount, wp) : 1.0f;
            float sigmaSum = 0.0f;
            float3 srcSum = float3(0.0f), nAcc = float3(0.0f);
            if (keep > 0.0f) {
                for (uint bits = active; bits; bits &= bits - 1u) {
                    uint i = ctz(bits);
                    ae_eval_plume_sample(scene, objects, bank, uint(cam.limits.y), tbl->slot[i], i, wp, r.direction, time, keep, T,
                                         cellSize[i], max(ds, tm * pitch), volHit != nullptr, lut,
                                         au.excl, exclCount, rng, sigmaSum, srcSum, nAcc, sceneLight);
                }
            }
            priorQ = active ? sigmaSum * segCell : 0.0f;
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
                light += T * (srcSum * spanInt) * air_to(air,r,tm);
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
