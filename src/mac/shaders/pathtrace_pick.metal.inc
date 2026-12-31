// Single-pixel MetalRT probe for `--pick x,y`: primary hit, exact shading/geometric
// normals, mirror reflection ray, and MIS-weighted per-light (diffuse/specular/coat)
// + environment + 1-bounce indirect attribution. Compiled lazily on demand without
// SPECIALIZE so offline path tracing never pays for it.

constant uint kPickHeaderFloats = 48u;
constant uint kPickLightFloats = 16u;
constant uint kPickMaxLights = 64u;
constant uint kPickLightGrid = 4u; // 4x4 = 16 stratified samples per area/disk/star light
constant uint kPickLightSamples = kPickLightGrid * kPickLightGrid;
constant uint kPickEnvSamples = 32u;
constant uint kPickBsdfSamples = 64u;

static inline float3 pick_fin3(float3 v) {
    return float3(trace_finite(v.x) ? max(0.f, v.x) : 0.f,
                  trace_finite(v.y) ? max(0.f, v.y) : 0.f,
                  trace_finite(v.z) ? max(0.f, v.z) : 0.f);
}

static inline float2 pick_r2(uint i, uint seed) {
    // Low-discrepancy R2 sequence with deterministic per-pixel Cranley-Patterson shift.
    float2 shift = float2(uniform01(seed ^ 0x13579bdfu), uniform01(seed ^ 0x2468ace0u));
    return fract(shift + float(i + 1u) * float2(0.7548776662f, 0.5698402909f));
}

static inline float3 pick_r3(uint i, uint seed) {
    float3 shift = float3(uniform01(seed ^ 0x11223344u),
                          uniform01(seed ^ 0x55667788u),
                          uniform01(seed ^ 0x99aabbccu));
    return fract(shift + float(i + 1u) * float3(0.8191725134f, 0.6710436067f, 0.5497004779f));
}

// Evaluate the exact BSDF and isolate the clearcoat specular lobe from base gloss.
static inline void pick_eval_split(Lobes m, float3 v, float3 l,
                                   thread float3 &diff, thread float3 &spec,
                                   thread float3 &coat, thread float &pdf) {
    Response r = evaluate(m, v, l);
    coat = float3(0.f);
    if (!is_fiber(m) && m.coat > 0.f && (m.ps > 0.f || m.pc > 0.f)) {
        float3 vc = axes_local(m.coatFrame, v);
        float3 lc = axes_local(m.coatFrame, l);
        vc.z = max(1e-5f, vc.z);
        if (lc.z > 0.f) {
            float3 hc = normalize(vc + lc);
            float2 a = float2(m.gloss);
            float dc = ndf(hc, a) * smith(vc, a) / (4.f * vc.z);
            float mu = saturate(dot(vc, hc));
            float3 cf = has_mat_ext ? coat_fresnel_ext(mu, *m.material, m.coat, m.coatParam.w, m.filmNm)
                                    : coat_fresnel(mu, *m.material);
            coat = dc * m.coat * cf * smith(lc, a) * m.coatBoost;
            if (m.fuzzWeight > 0.f) coat *= (1.f - m.fuzzWeight * m.fuzzLtc.z);
        }
    }
    diff = pick_fin3(r.diffuse);
    coat = min(pick_fin3(coat), pick_fin3(r.gloss));
    spec = max(float3(0.f), pick_fin3(r.gloss) - coat);
    pdf = trace_finite(r.pdf) ? max(0.f, r.pdf) : 0.f;
}

// Per-light solid-angle PDF (excluding the scene-wide selection weight lamp.ny.w).
static inline float pick_panel_pdf(device const Object &lamp, float3 point, float3 dir, float dist2) {
    if (studio_backface(lamp, -dir)) return 0.f;
    float projected = abs(dot(dir, lamp.z.xyz)) * lamp.nx.w;
    float density = 1.f;
    if (soft_panel(lamp)) {
        float3 d = point - lamp.origin.xyz;
        density = panel_density(lamp, float2(dot(d, lamp.nx.xyz), dot(d, lamp.ny.xyz)));
    }
    return density * dist2 / max(1e-8f, projected);
}

static inline float pick_angle_deg(float3 a, float3 b) {
    return acos(clamp(dot(a, b), -1.f, 1.f)) * (180.f / pi);
}

kernel void pick_pixel(Tree tree [[buffer(0)]],
#if MOVING
    TieTable order [[buffer(14)]],
#endif
                       device const Vertex *vertices [[buffer(1)]],
                       device const uint *indices [[buffer(2)]],
                       device const Object *objects [[buffer(3)]],
                       constant Camera &cam [[buffer(4)]],
                       device const MapBank &bank [[buffer(6)]],
                       constant uint4 &req [[buffer(8)]],
                       device const float *cdf [[buffer(9)]],
                       device float *out [[buffer(10)]],
                       Dome env [[texture(6)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    const uint px = req.x, py = req.y, w = req.z, h = req.w;
    if (px >= w || py >= h) return;

    const float2 size = float2(w, h);
    const float time = .5f;
    const Lens lens = lens_at(cam, time);
    const float3 d = normalize(film_axis(lens, float2(px, py) + .5f, size));
    const float expv = cam.quality.w;
    out[29] = lens.eye.x;
    out[30] = lens.eye.y;
    out[31] = lens.eye.z;
    out[47] = expv;

    const uint seed = 0x51a7e1du ^ hash32(py * w + px);
    World scene = {tree, objects, {vertices, indices, &bank, seed}};
#if MOVING
    scene.order=order;
#endif
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    auto hit = visible_hit(q, ray(lens.eye, d, 0.f, INFINITY), scene, 1u, time);
    if (hit.type != intersection_type::triangle) {
        out[0] = 0.f;
        out[23] = -d.x;
        out[24] = -d.y;
        out[25] = -d.z;
        out[34] = as_type<float>(~0u);
        return;
    }

    device const Object &o = objects[hit.instance_id];
    device const Vertex *mesh = vertices + o.span.x;
    device const uint *tri = indices + o.span.z + 3u * hit.primitive_id;
    const float2 bc = hit.triangle_barycentric_coord;
    const float2 uv = mesh[tri[0]].uv
                    + (mesh[tri[1]].uv - mesh[tri[0]].uv) * bc.x
                    + (mesh[tri[2]].uv - mesh[tri[0]].uv) * bc.y;
    const float3 pos = lens.eye + d * hit.distance;
    const float3 v = -d;
    const float pitch = hit.distance * (2.f * lens.slope / size.y);
    const Surface surf = filtered_surface(o, mesh, tri, bank, bc, v, time, pitch,
                                          camera_footprint(lens, d, pitch), true);
    const float3 n = surf.frame.n;
    const float3 refl = normalize(reflect(d, n));
    const Lobes m = finish(surf, o, v, bank);
    const float3 origin = is_fiber(m) ? pos : ray_origin_err(pos, surf.geometric, surf.err);
    const uint reflMask = reflected_visibility(o);

    // Exact mirror reflection ray (sees camera-hidden studio lights, silks, bounce cards).
    auto rh = forward_visible_hit(q, ray(origin, refl, 0.f, INFINITY), scene, reflMask, time);
    const bool rHit = rh.type == intersection_type::triangle;
    uint rFlags = 0u;
    uint rDrawId = ~0u;
    float rDist = 0.f;
    if (rHit) {
        device const Object &ro = objects[rh.instance_id];
        rFlags |= 1u;
        if (ro.finish.w > 0.f) rFlags |= 2u;
        if (ro.finish.w > 0.f || (ro.medium.w <= 1.f && peak(ro.emit.rgb) > 0.f)) rFlags |= 4u;
        rDrawId = ro.label.x;
        rDist = rh.distance;
    }

    const uint nLights = uint(cam.limits.y);
    const uint repLights = min(nLights, kPickMaxLights);

    out[0] = 1.f;
    out[1] = pos.x;
    out[2] = pos.y;
    out[3] = pos.z;
    out[4] = n.x;
    out[5] = n.y;
    out[6] = n.z;
    out[7] = surf.geometric.x;
    out[8] = surf.geometric.y;
    out[9] = surf.geometric.z;
    out[10] = hit.distance;
    out[11] = as_type<float>(o.label.x);
    out[12] = as_type<float>(uint(o.finish.z));
    out[13] = as_type<float>(o.label.y);
    out[14] = uv.x; out[15] = uv.y;
    out[16] = surf.base.x;
    out[17] = surf.base.y;
    out[18] = surf.base.z;
    out[19] = surf.rough;
    out[20] = surf.metallic;
    out[21] = o.finish.w == 0.f ? surface_coat(surf, o) : 0.f;
    out[22] = surf.coatRough;
    out[23] = v.x;
    out[24] = v.y;
    out[25] = v.z;
    out[26] = refl.x;
    out[27] = refl.y;
    out[28] = refl.z;
    out[32] = as_type<float>(nLights);
    out[33] = as_type<float>(repLights);
    out[34] = as_type<float>(rDrawId);
    out[35] = as_type<float>(rFlags);
    out[36] = rDist;
    out[46] = rHit ? 0.f : 1.f;

    // Initialize per-light slots and evaluate direct NEE (1 exact for delta, 4x4 stratified for area).
    const float gain = expv > 0.f ? expv : 1.f;
    const bool canShade = o.finish.w <= 0.f;
    for (uint j = 0u; j < repLights; ++j) {
        device const Object &lamp = objects[j];
        device float *slot = out + kPickHeaderFloats + j * kPickLightFloats;
        const uint kind = uint(lamp.finish.w);
        float3 toCenter = (kind == 6u) ? normalize(-lamp.z.xyz) : (lamp.origin.xyz - pos);
        float angleDeg = 180.f;
        if (dot(toCenter, toCenter) > 1e-16f)
            angleDeg = pick_angle_deg(refl, normalize(toCenter));

        bool inRefl = false;
        if (kind == 6u) {
            inRefl = !rHit && lamp.cone.x < 1.f && dot(refl, -lamp.z.xyz) >= lamp.cone.x;
        } else if (kind != 8u && !lamp_is_hidden_field(lamp)) {
            inRefl = rHit && rh.instance_id == j;
        }

        const bool isDelta = (kind == 8u) || (kind == 6u && lamp.cone.x >= 1.f) ||
                             lamp_is_hidden_field(lamp);
        const bool pointDelta = (kind == 8u && !(lamp.lamp.z > 0.f));
        const uint ns = (pointDelta || (kind == 6u && lamp.cone.x >= 1.f)) ? 1u : kPickLightSamples;

        float3 accDiff = 0.f, accSpec = 0.f, accCoat = 0.f;
        float unoccLum = 0.f, visSum = 0.f;
        uint tested = 0u, unblocked = 0u, blocked = 0u;

        if (canShade) {
            for (uint s = 0u; s < ns; ++s) {
                float2 u = float2(.5f);
                if (ns > 1u) {
                    uint sx = s % kPickLightGrid, sy = s / kPickLightGrid;
                    float2 jit = pick_r2(s, seed ^ (j * 0x9e3779b9u));
                    u = (float2(sx, sy) + jit) / float(kPickLightGrid);
                }
                float3 l = 0.f, flux = 0.f;
                float pl = 0.f, dist = 0.f, specScale = 1.f;
                uint ignore = 0u;
                if (kind == 4u) {
                    float3 to = lamp.origin.xyz - origin;
                    float d2 = dot(to, to);
                    if (d2 <= 0.f) continue;
                    float solid = cap_area(sq(lamp.x.x), d2);
                    if (solid <= 0.f) continue;
                    l = cone_direction(to * rsqrt(d2), solid / (2.f * pi), u);
                    if (!receives(m, l)) continue;
                    pl = 1.f / solid;
                    float z = dot(l, to);
                    dist = z - sqrt(max(0.f, z * z - d2 + sq(lamp.x.x)));
                    flux = stellar_flux(lamp, normalize(l * dist - to), l);
                } else if (kind == 8u) {
                    float3 loP = light_origin(m, origin, lamp.origin.xyz - origin);
                    float d2 = 0.f, sgain = 1.f;
                    if (lamp.lamp.z > 0.f) {
                        if (!sample_point_sphere(lamp, loP, u, l, dist, d2, sgain)) continue;
                        float3 loS = light_origin(m, origin, l);
                        if (any(loS != loP)) {
                            if (!sample_point_sphere(lamp, loS, u, l, dist, d2, sgain)) continue;
                        }
                    } else {
                        float3 dd = lamp.origin.xyz - loP;
                        d2 = dot(dd, dd);
                        if (d2 <= 0.f) continue;
                        dist = sqrt(d2);
                        l = dd / dist;
                    }
                    flux = point_flux(lamp, -l, d2, bank) * sgain;
                    specScale = lamp.lamp.w;
                    pl = 1.f;
                    ignore = uint(lamp.cone.w);
                } else if (kind == 6u) {
                    float height = max(0.f, 1.f - lamp.cone.x);
                    l = cone_direction(-lamp.z.xyz, height, u);
                    dist = 1e5f;
                    if (height <= 0.f) { pl = 1.f; flux = lamp.emit.rgb; }
                    else {
                        pl = 1.f / (2.f * pi * height);
                        flux = lamp.emit.rgb / (pi * height * (1.f + lamp.cone.x));
                    }
                } else {
                    float2 puv = sample_panel(lamp, u);
                    float3 pt = lamp.origin.xyz + puv.x * lamp.x.xyz + puv.y * lamp.y.xyz;
                    float3 src = light_origin(m, origin, pt - origin);
                    // Offset the panel endpoint along its geometric normal toward src so
                    // grazing shadow rays cannot self-intersect the tilted emitter under
                    // 1-ULP instance-transform rounding (matching pathtrace_restir.metal.inc).
                    float3 ln = normalize(cross(lamp.x.xyz, lamp.y.xyz));
                    float3 dd = ray_origin(pt, dot(ln, src - pt) >= 0.f ? ln : -ln) - src;
                    float d2 = dot(dd, dd);
                    if (d2 <= 0.f) continue;
                    dist = sqrt(d2);
                    l = dd / dist;
                    if (!receives(m, l)) continue;
                    flux = emitted(lamp, pt, -l, bank, m.footprint / dist);
                    specScale = lamp_specular_scale(lamp);
                    ignore = lamp_ignore(lamp);
                    pl = pick_panel_pdf(lamp, pt, l, d2);
                }
                if (pl <= 0.f || !receives(m, l) || peak(flux) <= 0.f) continue;
                float3 fd, fs, fc;
                float fpdf;
                pick_eval_split(m, v, l, fd, fs, fc, fpdf);
                fs *= specScale;
                fc *= specScale;
                float3 raw = pick_fin3((fd + fs + fc) * (flux / pl));
                float rawL = lum(raw);
                unoccLum += rawL / float(ns);

                float3 lo = light_origin(m, origin, l);
                float start = fiber_exit(scene, objects, m, lo, l, dist, time, 2u);
                float3 tau = visibility(scene, objects, bank, lo, l, dist, time, start, ignore, false);
                float tv = saturate(lum(tau));
                ++tested;
                visSum += tv;
                if (tv > 1e-4f) ++unblocked; else ++blocked;

                if (peak(tau) > 0.f) {
                    float wMis = isDelta ? 1.f : mis(float(ns) * pl, float(kPickBsdfSamples) * fpdf);
                    float3 k = (flux * tau) * (wMis / (pl * float(ns)));
                    accDiff += pick_fin3(fd * k);
                    accSpec += pick_fin3(fs * k);
                    accCoat += pick_fin3(fc * k);
                }
            }
        }

        uint flags = (inRefl ? 1u : 0u)
                   | ((tested > 0u && unblocked == 0u) ? 2u : 0u)
                   | ((unblocked > 0u && blocked > 0u) ? 4u : 0u);
        slot[0] = as_type<float>(j);
        slot[1] = as_type<float>(lamp.label.x);
        slot[2] = as_type<float>(kind);
        slot[3] = as_type<float>(flags);
        slot[4] = angleDeg;
        slot[5] = accDiff.x * gain;
        slot[6] = accDiff.y * gain;
        slot[7] = accDiff.z * gain;
        slot[8] = accSpec.x * gain;
        slot[9] = accSpec.y * gain;
        slot[10] = accSpec.z * gain;
        slot[11] = accCoat.x * gain;
        slot[12] = accCoat.y * gain;
        slot[13] = accCoat.z * gain;
        slot[14] = unoccLum * gain;
        slot[15] = tested > 0u ? (visSum / float(tested)) : 0.f;
    }

    // Environment dome NEE (MIS-paired with BSDF samples below).
    const bool hasDome = cam.env.w > 0.f && !is_null_texture(env) && cdf != nullptr;
    float3 envDiff = 0.f, envSpec = 0.f, indirect = 0.f;
    if (canShade && hasDome) {
        for (uint s = 0u; s < kPickEnvSamples; ++s) {
            float2 u = pick_r2(s, seed ^ 0x7f4a7c15u);
            float3 l = 0.f;
            float pJoint = 0.f;
            float3 flux = env_sample(env, cdf, cam, u, l, pJoint);
            float pDome = pJoint / max(1e-8f, cam.env.w);
            if (pDome <= 0.f || !receives(m, l) || peak(flux) <= 0.f) continue;
            float3 fd, fs, fc;
            float fpdf;
            pick_eval_split(m, v, l, fd, fs, fc, fpdf);
            float3 lo = light_origin(m, origin, l);
            float start = fiber_exit(scene, objects, m, lo, l, 1e5f, time, 2u);
            float3 tau = visibility(scene, objects, bank, lo, l, 1e5f, time, start, 0u, false);
            if (peak(tau) <= 0.f) continue;
            float wMis = mis(float(kPickEnvSamples) * pDome, float(kPickBsdfSamples) * fpdf);
            float3 k = (flux * tau) * (wMis / (pDome * float(kPickEnvSamples)));
            envDiff += pick_fin3(fd * k);
            envSpec += pick_fin3((fs + fc) * k);
        }
    }

    // BSDF-sampled rays: captures sharp specular/coat reflections on area lights,
    // distant disks, HDRI/sky, emissive meshes, and a 1-bounce indirect estimate.
    if (canShade) {
        const float invN = 1.f / float(kPickBsdfSamples);
        for (uint s = 0u; s < kPickBsdfSamples; ++s) {
            float3 r3 = pick_r3(s, seed ^ 0x3c6ef372u);
            float3 wi = scatter(m, v, r3);
            if (!all(isfinite(wi)) || dot(wi, wi) < 1e-12f) continue;
            wi = normalize(wi);
            if (!receives(m, wi)) continue;
            float3 fd, fs, fc;
            float fpdf;
            pick_eval_split(m, v, wi, fd, fs, fc, fpdf);
            if (fpdf <= 1e-12f) continue;
            float3 lo = light_origin(m, origin, wi);
            float start = fiber_exit(scene, objects, m, lo, wi, INFINITY, time, reflMask);
            auto bh = forward_visible_hit(q, ray(lo, wi, start, INFINITY), scene, reflMask, time);
            if (bh.type != intersection_type::triangle) {
                float3 sky = sky_radiance(cam, wi);
                if (hasDome) {
                    float2 euv = env_uv(wi, cam);
                    uint2 esz = uint2(env.get_width(), env.get_height());
                    uint2 exy = min(esz - 1u, uint2(euv * float2(esz)));
                    float pDome = env_pdf(env, cdf, exy, cam) / max(1e-8f, cam.env.w);
                    float wMis = mis(float(kPickBsdfSamples) * fpdf, float(kPickEnvSamples) * pDome);
                    sky += env_L(env, cam, euv) * wMis;
                }
                float3 k = sky * (invN / fpdf);
                envDiff += pick_fin3(fd * k);
                envSpec += pick_fin3((fs + fc) * k);
                // Distant directional disks hit by the BSDF ray.
                for (uint j = 0u; j < repLights; ++j) {
                    device const Object &sun = objects[j];
                    if (sun.finish.w != 6.f || sun.cone.x >= 1.f) continue;
                    if (dot(wi, -sun.z.xyz) < sun.cone.x) continue;
                    float height = 1.f - sun.cone.x;
                    float pl = 1.f / (2.f * pi * height);
                    float3 Le = sun.emit.rgb / (pi * height * (1.f + sun.cone.x));
                    float wMis = mis(float(kPickBsdfSamples) * fpdf, float(kPickLightSamples) * pl);
                    float3 lk = Le * (wMis * invN * gain / fpdf);
                    device float *slot = out + kPickHeaderFloats + j * kPickLightFloats;
                    float3 ad = pick_fin3(fd * lk), as = pick_fin3(fs * lk), ac = pick_fin3(fc * lk);
                    slot[5] += ad.x;
                    slot[6] += ad.y;
                    slot[7] += ad.z;
                    slot[8] += as.x;
                    slot[9] += as.y;
                    slot[10] += as.z;
                    slot[11] += ac.x;
                    slot[12] += ac.y;
                    slot[13] += ac.z;
                    uint fl = as_type<uint>(slot[3]);
                    if (fl & 2u) slot[3] = as_type<float>((fl & ~2u) | 4u);
                }
                continue;
            }

            device const Object &ho = objects[bh.instance_id];
            float3 hp = lo + wi * bh.distance;
            if (ho.finish.w > 0.f) {
                if (bh.instance_id < repLights) {
                    uint kind = uint(ho.finish.w);
                    float3 Le = 0.f;
                    float pl = 0.f;
                    if (kind == 4u) {
                        float3 to = ho.origin.xyz - lo;
                        float solid = cap_area(sq(ho.x.x), dot(to, to));
                        if (solid > 0.f) {
                            pl = 1.f / solid;
                            Le = stellar_flux(ho, normalize(hp - ho.origin.xyz), wi);
                        }
                    } else if (kind != 8u && !lamp_is_hidden_field(ho)) {
                        Le = emitted(ho, hp, -wi, bank, m.footprint / max(bh.distance, 1e-6f));
                        pl = pick_panel_pdf(ho, hp, wi, bh.distance * bh.distance);
                    }
                    if (pl > 0.f && peak(Le) > 0.f) {
                        float wMis = mis(float(kPickBsdfSamples) * fpdf, float(kPickLightSamples) * pl);
                        float3 lk = Le * (wMis * invN * gain / fpdf);
                        float ss = lamp_specular_scale(ho);
                        device float *slot = out + kPickHeaderFloats + bh.instance_id * kPickLightFloats;
                        float3 ad = pick_fin3(fd * lk), as = pick_fin3(fs * (lk * ss)), ac = pick_fin3(fc * (lk * ss));
                        slot[5] += ad.x;
                        slot[6] += ad.y;
                        slot[7] += ad.z;
                        slot[8] += as.x;
                        slot[9] += as.y;
                        slot[10] += as.z;
                        slot[11] += ac.x;
                        slot[12] += ac.y;
                        slot[13] += ac.z;
                        uint fl = as_type<uint>(slot[3]);
                        if (fl & 2u) slot[3] = as_type<float>((fl & ~2u) | 4u);
                    }
                }
                continue;
            }

            float3 thr = (fd + fs + fc) * (invN / fpdf);
            if (ho.medium.w <= 1.f && peak(ho.emit.rgb) > 0.f && ho.pbr.y == 0.f) {
                indirect += pick_fin3(thr * ho.emit.rgb);
                continue;
            }
            if (nLights > 0u || hasDome) {
                float bw = pitch + bh.distance * max(.01f, surf.rough);
                Surface hs = filtered_surface(ho, vertices + ho.span.x,
                                              indices + ho.span.z + 3u * bh.primitive_id,
                                              bank, bh.triangle_barycentric_coord, -wi, time,
                                              bw, cone_footprint(wi, bw), false);
                if (peak(hs.emission) > 0.f) indirect += pick_fin3(thr * hs.emission);
                Lobes hm = finish(hs, ho, -wi, bank);
                float3 hOrig = is_fiber(hm) ? hp : ray_origin_err(hp, hs.geometric, hs.err);
                float3 u3 = pick_r3(s, seed ^ 0xa54ff53au);
                Direct prop = proposal(objects, bank, cam, env, cdf, hOrig, -wi, hm, u3, true);
                float3 pL = prop.f.diffuse + prop.f.gloss;
                if (peak(pL) > 0.f) {
                    float3 plo = light_origin(hm, hOrig, prop.dir);
                    float pst = fiber_exit(scene, objects, hm, plo, prop.dir, prop.distance, time, 2u);
                    float3 ptau = visibility(scene, objects, bank, plo, prop.dir, prop.distance, time, pst, prop.ignore, false);
                    indirect += pick_fin3(thr * pL * ptau);
                }
            }
        }
    }

    out[37] = envDiff.x * gain;
    out[38] = envDiff.y * gain;
    out[39] = envDiff.z * gain;
    out[40] = envSpec.x * gain;
    out[41] = envSpec.y * gain;
    out[42] = envSpec.z * gain;
    out[43] = indirect.x * gain;
    out[44] = indirect.y * gain;
    out[45] = indirect.z * gain;
}
