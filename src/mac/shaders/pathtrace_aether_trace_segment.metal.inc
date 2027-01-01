// Keep the plume segment walk outside path()'s live state (matching
// eval_hetero_segment and coronal_radiance) so its call sites share one body.
__attribute__((noinline)) void thermal_segment(World scene, device const Object *objects, device const MapBank &bank, CryoRay q,
                     ThermalGrid map, ThermalGrid soot, ThermalGrid sootDir, ThermalGrid maj,
                     ThermalGrid r5Ord, texture1d<float,access::sample> r5Lut,
                     constant AetherUni &au, constant Camera &cam, ray r, float end, float time, float u,
                     uint seed, thread float3 &power, thread float3 &radiance,
                     AeMaps mx, float pitch, thread float4 *volHit = nullptr, bool sceneLight = false, AirSegment air = {}) {
    uint pc = has_thermal ? plume_count(bank) : 0u;
    if (pc > 1u) {
        thermal_segment_multi(scene, objects, bank, q, map, soot, sootDir, au, cam, r, end, time, u, seed,
                              power, radiance, pitch, volHit, mx.lut, sceneLight, air);
        return;
    }
    if ((uint(au.mode.y)&64u)!=0u) {
        ae_coupled_segment(scene,objects,bank,q,map,soot,sootDir,maj,r5Ord,mx,au,cam,r,end,time,u,seed,
                           power,radiance,volHit,air);
        return;
    }
    // Single non-coupled plumes with per-plume bounds publish slot 0 so Air3D's
    // camera box stays untouched; read slot 0 here to keep ae36, flux36 and
    // adaptive silhouette stepping active.
    bool ownBox = (pc == 1u);
    float3 boxC = cam.aerosol.xyz, boxE = cam.extent.xyz;
    float feather = cam.aerosol.w > 0.f ? cam.extent.w : 0.f;
    float3 fireBase = float3(boxC.x, boxC.y - 0.65f * boxE.y, boxC.z);
    bool boxLive = true;
    if (ownBox) {
        device const PlumeGpuDesc &pd0 = plume_table(bank)->slot[0];
        boxC = pd0.center.xyz;
        boxE = pd0.extent.xyz;
        feather = pd0.extent.w;
        boxLive = pd0.activeCenter.w > 0.5f;
        fireBase = float3(pd0.activeCenter.x, pd0.activeCenter.y - 0.65f * pd0.activeExtent.y, pd0.activeCenter.z);
    }
    bool cold = has_cryo && q.mask!=0;
    float2 range = (has_thermal && !is_null_texture(map) && boxLive)
        ? (ownBox ? ae_box_chord(boxC, boxE, r.origin, r.direction, end) : air_chord(cam, r.origin, r.direction, end))
        : float2(0);
    float length = range.y - range.x;
    bool gas = length>0;
    if (!gas && !cold) return;
    int mode = int(au.mode.x + 0.5f);

    // R0: Exact legacy single-scatter dark-soot raymarch (bit-identical for all existing films!)
    bool grid = gas && mode!=0 && !is_null_texture(maj);
    if (!cold && !grid) {
        float3 a = ae_box_uv(boxC, boxE, r.origin + range.x * r.direction);
        float3 axis = .5f * length * r.direction / boxE;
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
            if (sceneLight && au.ext.look4.y != 1.f) cell.xyz *= au.ext.look4.y;
            constexpr sampler haze(coord::normalized, address::clamp_to_edge, filter::linear);
            if (cell.w > .0001f) cell.xyz += float3(soot.sample(haze, pos, level(0.f)).xyz);
            if (au.pt0Flux.w > 1.f) cell.xyz *= au.pt0Flux.w;
            cell *= keep;
            float tau = ds * cell.a;
            float tr = exp(-tau);
            float span = tau < .001f ? ds * (1 - .5f * tau) : (1 - tr) / max(1e-8f, cell.a);
            light += cell.rgb * (T * span) * air_to(air,r,range.x+(float(k)+u)*ds);
            T *= tr;
        }
        radiance += power * light;
        power *= T;
        return;
    }

    float3 w0 = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
    if (au.ext.meta.x <= 0.5f && (uint(au.mode.y) & 32u) != 0u && dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    constexpr sampler haze(coord::normalized, address::clamp_to_edge, filter::linear);
    uint rng = seed ^ uint(u * 4294967295.0f) ^ 0x9e3779b9u;
    if (rng == 0u) rng = 1u;

    bool staticVol = au.sunRad.w > 0.5f;
    AePhase phase = ae_phase_for(au.albedo.w, au.optics.x, w0, au.ext.look2, uint(au.mode.y));

    uint exclN = min(uint(au.gndRad.w), 16u);
    uint nLights = uint(cam.limits.y);
    if (!cold && mode == 3) {
        ae_walk_box(scene,objects,bank,nLights,map,maj,boxC,boxE,ae_light_from_uni(au),phase,w0,r,end,time,rng,0,staticVol,
                    power,radiance,feather,au.excl,exclN,au.ext.look1.w,sceneLight ? au.ext.look4.y : 1.0f,air);
        return;
    }

    float emScale = ((uint(au.mode.y) & 96u) == 0u && au.pt0Flux.w > 1.0f) ? au.pt0Flux.w : 1.0f;

    // R4 uses delta tracking for the first event, then a directional SH residual.
    if (!cold && mode == 4) {
        float tHit; float4 cell;
        if (!ae_delta_track_box(map, maj, boxC, boxE, r.origin, r.direction, end, time, rng, tHit, cell, staticVol,
                                feather, au.excl, exclN)) {
            return; // ray passed cleanly through volume!
        }
        float3 xp = r.origin + r.direction * tHit;
        power *= air_to(air,r,tHit);
        if (cell.a > 1e-5f && (uint(au.mode.y) & 32u) == 0u) {
            float emGain = (sceneLight && au.ext.look4.y != 1.0f) ? (emScale * au.ext.look4.y) : emScale;
            radiance += power * (cell.rgb * emGain / cell.a);
        }
        // Exact unbiased 1st-bounce NEE with HG-Draine Mie phase & ratio-tracking shadows
        float3 s1 = ae_nee_box(scene, objects, bank, nLights, map, maj, boxC, boxE, ae_light_from_uni(au), phase, xp, r.direction, time, 0.0f,
                               rng, staticVol, feather, au.excl, exclN, au.ext.look1.w);
        radiance += power * w0 * s1;
        // Zero-noise directional L0 + L1 multi-scattering residual (bounces 2..inf)
        radiance += power * ae_hybrid_residual(soot,sootDir,ae_box_uv(boxC,boxE,xp),r.direction) * emScale;
        power = float3(0.0f);
        return;
    }

    // Amanatides-Woo traversal of occupied thermal bricks and clipped cold fields.
    bool steamOnly = grid && (uint(au.mode.y) & 32u) != 0u;
    float3 span = gas ? 2.0f * boxE : float3(1);
    float3 cells = gas ? float3(map.get_width(), map.get_height(), map.get_depth() / 2) : float3(1);
    int3 md = grid ? int3(maj.get_width(),maj.get_height(),maj.get_depth()) : int3(ceil(cells/8.f));
    float3 hWorld = span / cells;
    float3 inv2H = 0.5f / hWorld;
    float cell2 = min(hWorld.x, min(hWorld.y, hWorld.z));
    float3 uvH = 1.0f / cells;
    float3 uStart = gas ? clamp(ae_box_uv(boxC,boxE,r.origin+r.direction*range.x),1e-5f,1.f-1e-5f) : float3(0);
    int3 cell = clamp(int3(uStart * float3(md)), int3(0), md - 1);
    int3 stepD = select(int3(-1), int3(1), r.direction >= 0.0f);
    float3 csz = span / float3(md);
    float3 nextB = (float3(cell) + select(float3(0.0f), float3(1.0f), r.direction >= 0.0f)) * csz - span * 0.5f + boxC;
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
    float sunPh = (au.sunDir.w > 0.5f)
        ? ((mode == 2)
            ? clamp(ae_mipsh_phase(dot(r.direction, au.sunDir.xyz), phase, 0.08f) * 4.0f * pi, 0.28f, 10.0f)
            : clamp(ae_phase_eval_p(dot(r.direction, au.sunDir.xyz), phase, 0.10f) * 4.0f * pi, 0.28f, 9.0f))
        : 1.0f;
    bool primary = (volHit != nullptr);
    bool comb = grid && !steamOnly && (uint(au.mode.y) & 2048u) != 0u;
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
    bool has36 = mode==2 && au.micro.z>0.f && !is_null_texture(mx.lut)
                 && !is_null_texture(mx.ao) && !is_null_texture(mx.bo)
                 && !is_null_texture(mx.ac) && !is_null_texture(mx.bc) && !is_null_texture(mx.flux);
    bool v36 = has36 && steamOnly && uint(au.ext.look0.x + 0.5f) != 3u;
    bool eye36 = has36 && volHit!=nullptr;
    float cut = has36 ? (eye36 ? .001f:.004f) : .0005f;
    float strength = ae36_strength(au.optics.y, au.ext.look0);
    float4 clk = eye36 ? ae36_clock(au.micro,time,hWorld.y,au.ext.meta.z) : float4(0.f);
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
    // Per-ray step cap for optically thin close-range plumes (matching
    // thermal_segment_multi). The first half marches at full silhouette
    // resolution; past halfway, floorDs widens smoothly across the remaining
    // chord so every occupied brick finishes cleanly without truncating the
    // far side of the flame.
    const int rayCap = primary ? 384 : 192;
    int raySteps = 0;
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
            int budget = droplets ? 384 : min(96, max(rayCap - raySteps, 1));
            [[unroll(1)]] for (int sub = 0; sub < budget && tc < until && T > cut; ++sub) {
                bool hi = occupied && eye36 && T>=.12f;
                float wish = cell2*mix(.36f,1.25f,1.f-smoothstep(.02f,.45f,T));
                float edgeDs = clamp(.93f*tc*pitch,.16f*cell2,.32f*cell2);
                if (has36) wish = !eye36 ? 1.25f*cell2 :
                    hi ? (priorQ<.001f ? .56f*cell2 : priorQ>.85f ? .36f*cell2 : edgeDs) :
                         (T>.02f ? .78f : 1.25f)*cell2;
                // Reserve enough distance per step to finish the brick (and, past
                // half the per-ray cap, the remaining plume chord) without truncation.
                float floorDs = (until-tc)/float(budget-sub);
                if (droplets) {
                    // Spend the first half freely on thin filaments, even
                    // when the next cold box is many diameters away.
                    floorDs = sub<budget/2 ? max(1e-8f,tc*1.2e-7f) : (until-tc)/float(budget-sub);
                    wish = cryo_step(q,r.origin+r.direction*tc,q.width+tc*pitch,occupied ? wish : until-tc);
                } else if (raySteps >= rayCap / 2) {
                    float remSpan = max(range.y - tc, until - tc);
                    floorDs = max(floorDs, remSpan / float(max(rayCap - raySteps, 1)));
                }
                floorDs = min(floorDs, until - tc);
                float ds = min(until-tc,max(wish,floorDs));
                uj = fract(uj+.754877666f);
                float jit = .25f+.5f*uj;
                float tm = tc+ds*jit;
                float3 wp = r.origin+r.direction*tm;
                float3 uvp = occupied ? ae_box_uv(boxC,boxE,wp) : float3(0);
                float4 cv = occupied ? ae_thermal_at(map,uvp,time,staticVol) : float4(0);
                if (hi && priorQ<.001f && cv.a*cell2>.001f && ds>1.12f*edgeDs) {
                    ds = max(floorDs,edgeDs);
                    tm = tc+ds*jit;
                    wp = r.origin+r.direction*tm;
                    uvp = ae_box_uv(boxC,boxE,wp);
                    cv = ae_thermal_at(map,uvp,time,staticVol);
                }
                // Split the first bracketed silhouette crossing; the next step covers the remainder.
                if (hi && !split36 && priorQ<.030f && cv.a*cell2>=.030f) {
                    float qa = cell2*ae_thermal_at(map,ae_box_uv(boxC,boxE,r.origin+tc*r.direction),time,staticVol).a;
                    float qb = cell2*ae_thermal_at(map,ae_box_uv(boxC,boxE,r.origin+(tc+ds)*r.direction),time,staticVol).a;
                    if (qa<.030f && qb>=.030f) {
                        float mid = tc+.5f*ds;
                        float qm = cell2*ae_thermal_at(map,ae_box_uv(boxC,boxE,r.origin+mid*r.direction),time,staticVol).a;
                        ds = max(floorDs,ds*(qm>=.030f ? .25f:.75f));
                        split36=true;
                        tm=tc+ds*jit;
                        wp=r.origin+r.direction*tm;
                        uvp=ae_box_uv(boxC,boxE,wp);
                        cv=ae_thermal_at(map,uvp,time,staticVol);
                    }
                }
                float raw = cv.a, fp = max(tm*pitch,ds);
                priorQ = raw*cell2;
                float detail36 = strength*smoothstep(.12f,.23f,T);
                float3 v = float3(raw,0,0);
                // On fire plumes, gate advected ae36 micro-detail strictly to cold, non-emissive smoke.
                if (hi && raw>1e-4f && (steamOnly || dot(cv.rgb, luma) <= 0.0f)) {
                    v = ae36_field(mx,wp,uvp,clk,au.micro.w,cell2,fp,raw,detail36,au.ext.look0);
                    cv.a = v.x;
                }
                if (!has36 && !comb && (steamOnly || peak(cv.rgb) <= 1e-4f) &&
                    cv.a > 1e-4f && (mode == 2 || mode == 5) && au.optics.y > 0.5f && (uint(au.mode.y) & 8u) != 0u) {
                    cv.a = ae_skin_noise(cv.a, wp, cell2, max(fp, cell2), au.optics.y, au.optics.w, au.ext.look0);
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
                        AeLightUni lu = ae_light_from_uni(au);
                        l0 = w0*ae_nee_box(scene,objects,bank,nLights,map,maj,boxC,boxE,lu,phase,wp,r.direction,time,0.f,rng,staticVol,feather,au.excl,exclN,au.ext.look1.w);
                        if (mode==4) l0 += ae_hybrid_residual(soot,sootDir,uvp,r.direction) * emScale;
                        else {
                            float3 thru = w0, rd = ae_phase_sample_p(r.direction,phase,0.f,rng);
                            ae_walk_box(scene,objects,bank,nLights,map,maj,boxC,boxE,lu,phase,w0,ray(wp,rd,0.f,INFINITY),INFINITY,time,rng,1,staticVol,thru,l0,feather,au.excl,exclN,au.ext.look1.w);
                        }
                    } else if (cv.a>1e-4f && !is_null_texture(sootDir)) {
                        bool hiShade = primary && T >= 0.05f;
                        bool cubic = (mode==2 || mode==5) && hiShade && (!has36 || (hi && !baked36));
                        float3 sRGB = (cubic ? ae_bspline4(soot,uvp).rgb : float3(soot.sample(haze,uvp,level(0.f)).rgb)) * emScale;
                        float4 d4 = cubic ? ae_bspline4(sootDir,uvp) : float4(sootDir.sample(haze,uvp,level(0.f)));
                        d4.rgb *= emScale;
                        float conf = smoothstep(0.0f, 0.06f, d4.a);
                        float invW = conf / max(d4.a, 1e-4f);
                        if (mode == 5 && !is_null_texture(r5Ord) && !is_null_texture(r5Lut)) {
                            float4 e4 = (cubic ? ae_bspline4(r5Ord, uvp) : float4(r5Ord.sample(haze, uvp, level(0.f)))) * invW;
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
                            if (hiShade && cv.a > 0.02f) {
                                float3 g3 = -ae_density_grad(map, uvp, uvH, inv2H, time, staticVol);
                                float gl = metal::length(g3);
                                if (gl > 1e-5f) {
                                    float3 nm = mix(-r.direction, g3 / gl, smoothstep(0.04f, 0.85f, gl * cell2));
                                    float nl = metal::length(nm);
                                    if (nl > 1e-5f) N = nm / nl;
                                }
                                if (hdl > 1e-5f)
                                    fineMod = exp(-ae_fine_dtau_box(map, boxC, boxE, wp, hUnit, cv.a, cell2, time, staticVol, au.ext.look1.w)) *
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
                            l0 = ae36_shade(mx,map,boxC,boxE,au,clk,wp,uvp,r.direction,time,cell2,fp,
                                            raw,v,detail36,sRGB*invW,d4.rgb*invW);
                        } else if (mode == 2) {
                            float3 lMulti = sRGB * invW;
                            float3 lDir = d4.rgb * invW;
                            float dirY = dot(lDir, luma), multiY = dot(lMulti, luma);
                            // Per-source dual-lobe HG / HG-Draine phase against hot lights only (never mixed with blue sky).
                            float phSum = sunY * sunPh, eSum = sunY;
                            float3 hotDir = (sunY > 0.0f) ? au.sunDir.xyz * sunY : float3(0.0f);
                            if (au.pt0Pos.w > 0.0f) {
                                float3 dl = au.pt0Pos.xyz - wp;
                                float d2 = dot(dl, dl), invL = rsqrt(max(d2, 1e-6f));
                                float3 ld = dl * invL;
                                float ep = dot(au.pt0Flux.rgb, luma) / (d2 + au.pt0Pos.w);
                                float pp = clamp(ae_mipsh_phase(dot(r.direction, ld), phase, 0.12f) * 4.0f * pi, 0.28f, 9.0f);
                                phSum += ep * pp; eSum += ep; hotDir += ld * ep;
                            }
                            if (au.pt1Pos.w > 0.0f) {
                                float3 dl = au.pt1Pos.xyz - wp;
                                float d2 = dot(dl, dl), invL = rsqrt(max(d2, 1e-6f));
                                float3 ld = dl * invL;
                                float ep = dot(au.pt1Flux.rgb, luma) / (d2 + au.pt1Pos.w);
                                float pp = clamp(ae_mipsh_phase(dot(r.direction, ld), phase, 0.12f) * 4.0f * pi, 0.28f, 9.0f);
                                phSum += ep * pp; eSum += ep; hotDir += ld * ep;
                            }
                            float extY = eSum;
                            float radToIrr = (4.0f * pi) / max(dot(w0, luma), 0.02f);
                            float warmD = comb ? smoothstep(0.20f, 0.60f, (lDir.r - lDir.b) / max(lDir.r + lDir.b, 1e-5f)) : 0.0f;
                            float hotVis = smoothstep(0.0f, 0.40f, dirY / max(dirY + multiY, 1e-5f));
                            float phHot, dirCoh, fireFrac = 0.0f;
                            float3 hUnit;
                            if (comb && !is_null_texture(mx.flux) && dirY > 0.0f) {
                                // mx.flux already holds the attenuated L1 moment of sun, local, and fire lights.
                                float4 fl = float4(mx.flux.sample(haze, uvp, level(0.0f)));
                                float3 j = fl.xyz / max(fl.w, 1e-5f);
                                float j2 = dot(j, j);
                                hUnit = j2 > 1e-8f ? j * rsqrt(j2) : float3(0.0f, -1.0f, 0.0f);
                                dirCoh = smoothstep(0.01f, 0.40f, j2);
                                float fPh = clamp(ae_mipsh_phase(dot(r.direction, hUnit), phase, mix(0.08f, 0.25f, warmD)) * 4.0f * pi, 0.28f, 10.0f);
                                phHot = mix(1.0f, fPh, dirCoh);
                                fireFrac = (extY > 1e-6f ? warmD : 1.0f) * hotVis;
                                eSum = max(eSum, dirY * radToIrr);
                            } else {
                                float fireY = comb ? (dirY * radToIrr * (extY > 1e-6f ? warmD : 1.0f)) : 0.0f;
                                if (fireY > 1e-6f) {
                                    float3 fb = fireBase - wp;
                                    float4 fd = hiShade ? ae_hot_dir_grad(sootDir, uvp, boxE, fb)
                                                        : float4(fb * rsqrt(max(dot(fb, fb), 1e-4f)), 0.35f);
                                    float fPh = clamp(ae_mipsh_phase(dot(r.direction, fd.xyz), phase, 0.25f) * 4.0f * pi, 0.30f, 6.0f);
                                    hotDir += fd.xyz * (fireY * fd.w);
                                    eSum += fireY;
                                    phSum += fireY * mix(1.0f, fPh, fd.w);
                                }
                                phHot = (eSum > 1e-6f) ? (phSum / eSum) : 1.0f;
                                float hdl = metal::length(hotDir);
                                hUnit = (hdl > 1e-5f) ? (hotDir / hdl) : float3(0.0f, 1.0f, 0.0f);
                                dirCoh = (eSum > 1e-6f) ? saturate(hdl / eSum) : 0.0f;
                                fireFrac = comb ? ((extY > 1e-6f ? warmD : 1.0f) * hotVis) : 0.0f;
                            }
                            float muH = dot(r.direction, hUnit);
                            float powder = ae_powder(cv.a * cell2 * 4.0f, muH);
                            float mPhase = clamp(ae_wrenninge_phase(muH, phase) * 4.0f * pi, 0.55f, 2.8f);
                            lMulti *= mix(1.0f, mPhase, 0.35f * hotVis * dirCoh) * mix(1.0f, powder, 0.30f * hotVis * dirCoh);
                            float fineMod = mix(1.0f, powder, dirCoh);
                            float warmM = comb ? smoothstep(0.18f, 0.65f, (lMulti.r - lMulti.b) / max(lMulti.r + lMulti.b, 1e-5f)) : 0.0f;
                            if (hiShade && cv.a > 0.02f) {
                                // Central world-scaled 2x gradient with dimensionless confidence.
                                float3 g3 = -ae_density_grad(map, uvp, uvH, inv2H, time, staticVol);
                                float gl = metal::length(g3);
                                float nRel = smoothstep(0.02f, 0.28f, (gl * cell2) / max(cv.a, 0.02f / cell2));
                                if (gl > 1e-5f) {
                                    float3 nm = mix(-r.direction, g3 / gl, nRel);
                                    float nl = metal::length(nm);
                                    if (nl > 1e-5f) N = nm / nl;
                                }
                                float dTau = 0.0f;
                                bool haveDTau = false;
                                if (eSum > 1e-6f && dirY > 1e-5f) {
                                    dTau = ae_fine_dtau_box(map, boxC, boxE, wp, hUnit, cv.a, cell2, time, staticVol, au.ext.look1.w);
                                    haveDTau = true;
                                    float ndh = 0.5f + 0.5f * dot(N, hUnit);
                                    float fExt = exp(-dTau * 1.15f) * mix(0.70f, 1.28f, ndh);
                                    float fFire = exp(-dTau * 1.55f) * mix(0.42f, 1.48f, ndh);
                                    fineMod *= mix(fExt, fFire, fireFrac);
                                }
                                // Continuous sculptural tilt: sky-lit for cool multi-scatter,
                                // fine-grid self-shadowed toward the fire core for warm subsurface glow.
                                float ny = 0.5f + 0.5f * N.y;
                                float mTilt = mix(mix(0.82f, 1.14f, ny), mix(1.22f, 0.68f, ny), fireFrac);
                                if (warmM > 0.02f) {
                                    bool reuseH = haveDTau && fireFrac > 0.25f;
                                    float3 fb = fireBase - wp;
                                    float3 mDir = reuseH ? hUnit : (fb * rsqrt(max(dot(fb, fb), 1e-4f)));
                                    float dTauM = reuseH ? dTau : ae_fine_dtau_box(map, boxC, boxE, wp, mDir, cv.a, cell2, time, staticVol, au.ext.look1.w);
                                    float mFire = exp(-dTauM * 0.70f) * mix(0.55f, 1.42f, 0.5f + 0.5f * dot(N, mDir));
                                    mTilt = mix(mTilt, mFire, warmM);
                                }
                                lMulti *= mTilt;
                            }
                            if (has36 && v.z >= 0.001f) {
                                float hot = dirCoh * hotVis;
                                float3 ambD = mix(float3(0.0f, 1.0f, 0.0f), float3(0.0f, -1.0f, 0.0f), warmM);
                                float3 md36 = mix(ambD, hUnit, hot);
                                float md2 = dot(md36, md36);
                                md36 = md2 > 1e-5f ? md36 * rsqrt(md2) : float3(0.0f, 1.0f, 0.0f);
                                float2 mm = ae36_micro_mod(mx, map, boxC, boxE, clk, au.micro.w, wp, md36,
                                                           time, cell2, fp, raw, v, detail36, hot, au.ext.look0, au.ext.look1.w);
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
                    if (steamOnly && mode!=3 && mode!=4) {
                        float crLo = (uint(au.ext.look0.x + 0.5f) == 3u) ? 0.55f
                                   : mix(0.76f, 0.58f, saturate((au.optics.y - 1.6f) / 1.4f));
                        l0 *= clamp(cv.r, crLo, 1.02f);
                    }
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
                    float eyeT = air_to(air,r,tm);
                    if (steamOnly) {
                        light += wStep * l0 * eyeT;
                    } else {
                        float spanInt = (tau < 0.001f) ? ds * (1.0f - 0.5f * tau) : (absorb / cv.a);
                        float3 em = (sceneLight && au.ext.look4.y != 1.0f) ? (cv.rgb * au.ext.look4.y) : cv.rgb;
                        light += T * (l0 * absorb + em * spanInt) * eyeT;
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
                if (!droplets) ++raySteps;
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
