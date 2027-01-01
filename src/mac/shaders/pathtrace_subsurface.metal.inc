// Christensen & Burley, Approximate Reflectance Profiles for Efficient
// Subsurface Scattering (2015), section 5. Unit albedo radial density:
// 2 pi r R(r) = (exp(-r/d) + exp(-r/3d))/(4d). Integrates to 1,
// mean 2.5d. The entry point keeps the pigment and dielectric reserve.
float3 tissue_radial(float r,float3 d) {
    float3 t=exp(-r/(3*d));
    return .25f*(t+t*t*t)/d;
}
struct SkinPoint { float3 p, n, facet; };
inline bool tissue_metal_reject(float metal, float metal_u) {
    return metal >= 1.f || (metal > 0.f && metal_u < metal);
}
// A unique first hit, never the nearest *matching* hit behind an obstruction.
// Also check oriented normals and the linear tissue mask at the other end.
bool tissue_hit(World scene, device const Object &o, device const Vertex *mesh,
                device const uint *ix, device const MapBank &bank,uint id,
                float3 start,float3 axis,float distance,float time,float pitch,
                float side,float metal_u,thread SkinPoint &out) {
    bool hasMetalMap=o.emit.w>0.f && (o.pbr.x>0.f || o.pbr.z>0.f);
#if SPECIALIZE
    if (has_spheres && sphere_is_hit(scene.spheres, id)) {
        SphereQueryHit sh = sphere_query_closest(scene.spheres, ray(start, -axis, 0.f, distance), 2u, distance, time);
        if (!sh.hit || sh.instance_id != id) return false;
        float3 hp = start - sh.distance * axis;
        float3 unitP = float3(0.f, 1.f, 0.f);
        float3 n = sphere_hit_frame(scene.spheres, sh.primitive_id, time, axis, hp, unitP);
        if (dot(n, axis) * side < .66f) return false;
        if (has_maps && hasMetalMap) {
            float metal = sphere_surface(o, bank, scene.spheres, sh.primitive_id, n, unitP,
                                         axis, pitch, cone_footprint(-axis, pitch)).metallic;
            if (tissue_metal_reject(metal, metal_u)) return false;
        }
        out = SkinPoint{hp, n, n};
        return true;
    }
#endif
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    auto h=visible_hit(q,ray(start,-axis,0.f,distance),scene,2u,time);
    if (h.type==intersection_type::none || h.instance_id!=id) return false;
    float2 b=h.triangle_barycentric_coord;
    Facet f=surface_facet(o,mesh,ix+3*h.primitive_id,b,time);
    if (dot(f.n,axis)*side<.66f || abs(dot(f.geometric,axis))<.66f) return false;
    float3 facet=dot(f.geometric,f.n)>0 ? f.geometric : -f.geometric;
    float3 n=f.n;
    device const MatExt *ext=(has_mat_ext && o.finish.w==0) ? mat_ext_lookup(bank,o.label.x) : nullptr;
    bool hasSssMask=has_mat_ext && ext && (ext->present_bits & kExtSubsurface);
    if (has_maps && (any(o.maps.yz>0) || hasSssMask || hasMetalMap)) {
        float3x3 basis=object_basis(o,time);
        float2 uv=f.a.uv+(f.b.uv-f.a.uv)*b.x+(f.c.uv-f.a.uv)*b.y;
        MapUV tex=map_uv(f.a,f.b,f.c,basis,uv,o.maps.w,-axis,cone_footprint(-axis,pitch));
        if (hasSssMask) {
            float3 lp=float3(f.a.p)+(float3(f.b.p)-float3(f.a.p))*b.x+(float3(f.c.p)-float3(f.a.p))*b.y;
            float3 ln=float3(f.a.n)+(float3(f.b.n)-float3(f.a.n))*b.x+(float3(f.c.n)-float3(f.a.n))*b.y;
            float ln2=dot(ln,ln);
            ln=ln2>1e-20f ? ln*rsqrt(ln2) : float3(0.f,0.f,1.f);
            float invScale=1.f/max(max(length(basis[0]),length(basis[1])),max(length(basis[2]),1e-6f));
            if (mask_sample1(bank,ext->subsurface,MaskCoord{tex,lp,ln,pitch*invScale,o.maps.w})<.5f) return false;
        } else if (o.maps.z>0 && image_map(bank,o.maps.z,tex,false).g<.5f) return false;
        // Gate remote exits by the OpenPBR dielectric fraction (1 - metallic);
        // rejected probes fall back to local reflection at the entry point so
        // partial-metal surfaces stay energy-conserving and conductors never bleed.
        if (hasMetalMap) {
            float metal=o.emit.w;
            if (o.pbr.x>0.f) metal*=image_map(bank,o.pbr.x,tex,false).b;
            if (o.pbr.z>0.f) metal*=image_map(bank,o.pbr.z,tex,false).r;
            if (tissue_metal_reject(metal,metal_u)) return false;
        }
        // Diffuse the irradiance caught by the relief here, not a smooth
        // sheet or the bump under the camera ray. Only the receiving cosine
        // tilts; the chord, projection Jacobian and ray offsets use facets.
        if (o.maps.y>0) {
            Frame frame=tangent_frame(basis,n,f.a,f.b,f.c);
            float3 map=image_map(bank,o.maps.y,tex,false)*2-1;
            float3 delta=(frame.t*map.x+frame.b*(map.y*copysign(1.f,o.pbr.w)))*o.detail.y/max(.1f,map.z);
            float slope=dot(delta,facet);
            if (slope<0) delta*=min(1.f,.8f*dot(n,facet)/(-slope));
            n=normalize(n+delta);
        }
    }
    out=SkinPoint{start-h.distance*axis,n,facet};
    return true;
}

// Bit-level finiteness checks stay intact under MTLMathModeFast.
bool rw_finite1(float x) { return (as_type<uint>(x) & 0x7fffffffu) < 0x7f800000u; }
bool rw_finite3(float3 v) { return all((as_type<uint3>(v) & 0x7fffffffu) < 0x7f800000u); }
float rw_rand(thread uint &state) { state += 0x9e3779b9u; return uniform01(state); }
float3 rw_exp_neg(float3 tau) { return select(exp(-min(tau, float3(80.f))), float3(0.f), tau > 80.f); }

float3 rw_hg_dir(float3 d, float g, float2 u) {
    float mu = abs(g) < 1e-4f
        ? 2.f * u.x - 1.f
        : (1.f + g * g - sq((1.f - g * g) / (1.f - g + 2.f * g * u.x))) / (2.f * g);
    mu = clamp(mu, -1.f, 1.f);
    float2 xy = polar(u.y) * sqrt(max(0.f, 1.f - mu * mu));
    float3 t = basis_x(d);
    return normalize(mu * d + xy.x * t + xy.y * cross(d, t));
}

// Closest boundary crossing on the same instance (backfaces enabled), skipping
// other instances and zero-distance self-intersections.
bool rw_same_instance_hit(World scene, uint id, float3 origin, float3 dir, float t_max,
                          float time, thread float &t_hit, thread uint &prim, thread float2 &bary) {
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    q.set_triangle_cull_mode(triangle_cull_mode::none);
    q.accept_any_intersection(false);
    ray r(origin, dir, 0.f, t_max);
    for (uint skip = 0u; skip < 16u; ++skip) {
        auto h = visible_hit(q, r, scene, 2u, time);
        if (h.type != intersection_type::triangle) return false;
        if (h.instance_id == id && h.distance > 1e-7f) {
            t_hit = h.distance;
            prim = h.primitive_id;
            bary = h.triangle_barycentric_coord;
            return true;
        }
        float adv = h.distance > 0.f ? as_type<float>(as_type<uint>(h.distance) + 1u) : 1e-6f;
        r.min_distance = max(r.min_distance, adv);
        if (r.min_distance > r.max_distance) return false;
    }
    return false;
}

// Volumetric 3D Random-Walk SSS (Chiang et al. 2016 / OpenPBR 1.0).
// Returns perceived throughput including mapped albedo in `gain` (the caller
// replaces `m.kd` with `surf.ao` so pigment is not squared).
SkinPoint tissue_random_walk(World scene, device const Object &o, device const Vertex *mesh,
                             device const uint *ix, device const MapBank &bank, uint id,
                             float3 p, Surface surf, float3 d, float g, float time,
                             float3 u, thread float3 &gain) {
    float3 axis = surf.geometric;
    SkinPoint at = {p, has_maps && o.maps.y > 0 ? surf.frame.n : surf.level, axis};
    float3 A = saturate(surf.base);
    if (all(A <= 0.f) || !rw_finite3(A)) { gain = float3(0.f); return at; }

    // van de Hulst / d'Eon (Hitchhiker's Guide Eq. 53.7) single-scattering
    // albedo inversion, matching OpenPBR 1.0 / Cycles Random-Walk SSS: preserves
    // perceived flat-slab albedo across g while keeping mean free path 1 / sigma_t = d.
    float3 s = 4.09712f + 4.20863f * A - sqrt(max(float3(0.f), 9.59217f + 41.6808f * A + 17.7126f * A * A));
    float3 s2 = saturate(s * s);
    float3 alpha = clamp((1.f - s2) / max(float3(1e-6f), 1.f - g * s2), float3(0.f), float3(0.999999f));
    float3 sigma_t = max(1.f / max(d, float3(1e-5f)), float3(1e-6f));
    float3 sigma_s = alpha * sigma_t;
    if (!rw_finite3(sigma_t) || !rw_finite3(sigma_s)) { gain = float3(0.f); return at; }

    uint rng = hash32(as_type<uint>(u.x) ^ 0xc2b2ae35u)
             ^ hash32(as_type<uint>(u.y) ^ 0x9e3779b9u)
             ^ hash32(as_type<uint>(u.z) ^ 0x85ebca6bu);

    // Step strictly inside the entry facet and launch along a cosine-weighted
    // inward hemisphere (clamped slightly off exact grazing).
    float3 pos = ray_origin_err(p, -axis, surf.err);
    float3 in_n = -axis;
    float3 ex = basis_x(in_n);
    float ur = rw_rand(rng) * 0.9999f;
    float2 disk = polar(rw_rand(rng)) * sqrt(ur);
    float3 dir = normalize(ex * disk.x + cross(in_n, ex) * disk.y + in_n * sqrt(max(1e-6f, 1.f - ur)));

    float3 throughput = float3(1.f);
    const int MAX_WALK_STEPS = 32;
    for (int step = 0; step < MAX_WALK_STEPS; ++step) {
        float wsum = throughput.x + throughput.y + throughput.z;
        if (!(wsum > 1e-20f) || !rw_finite3(throughput)) break;
        float3 pmf = throughput / wsum;

        float uc = rw_rand(rng);
        int ch = uc < pmf.x ? 0 : (uc < pmf.x + pmf.y ? 1 : 2);
        if (pmf[ch] <= 0.f) ch = pmf.x >= pmf.y ? (pmf.x >= pmf.z ? 0 : 2) : (pmf.y >= pmf.z ? 1 : 2);

        float t = -log(max(1e-7f, 1.f - rw_rand(rng))) / sigma_t[ch];
        if (!rw_finite1(t) || !(t > 0.f)) break;

        float t_hit = 0.f;
        uint prim = 0u;
        float2 bary = float2(0.f);
        bool exited = false;
#if SPECIALIZE
        bool spMode = has_spheres && sphere_is_hit(scene.spheres, id);
        if (spMode) {
            SphereQueryHit sh = sphere_query_closest(scene.spheres, ray(pos, dir, 1e-7f, t), 2u, t, time);
            if (sh.hit && sh.instance_id == id) {
                t_hit = sh.distance;
                prim = sh.primitive_id;
                exited = true;
            }
        } else
#endif
        {
            exited = rw_same_instance_hit(scene, id, pos, dir, t, time, t_hit, prim, bary);
        }
        if (exited) {
            float3 tr = rw_exp_neg(sigma_t * t_hit);
            float pdf = dot(pmf, tr);
            if (!(pdf > 1e-30f)) break;
            throughput *= tr / pdf;
            if (!rw_finite3(throughput)) break;
            gain = clamp(throughput, float3(0.f), float3(64.f));

            float3 p_exit = pos + dir * t_hit;
#if SPECIALIZE
            if (spMode) {
                float3 sn = sphere_hit_frame(scene.spheres, prim, time, dir, p_exit);
                float3 facet = dot(sn, dir) >= 0.f ? sn : -sn;
                return SkinPoint{p_exit, facet, facet};
            }
#endif
            Facet f = surface_facet(o, mesh, ix + 3 * prim, bary, time);
            float3 facet = dot(f.geometric, dir) >= 0.f ? f.geometric : -f.geometric;
            float3 n = dot(f.n, facet) >= 0.f ? f.n : -f.n;
            if (has_maps && o.maps.y > 0) {
                float3x3 basis = object_basis(o, time);
                float2 uv = f.a.uv + (f.b.uv - f.a.uv) * bary.x + (f.c.uv - f.a.uv) * bary.y;
                MapUV tex = map_uv(f.a, f.b, f.c, basis, uv, o.maps.w, dir, cone_footprint(dir, surf.footprint));
                Frame frame = tangent_frame(basis, n, f.a, f.b, f.c);
                float3 map = image_map(bank, o.maps.y, tex, false) * 2.f - 1.f;
                float3 delta = (frame.t * map.x + frame.b * (map.y * copysign(1.f, o.pbr.w))) * o.detail.y / max(.1f, map.z);
                float slope = dot(delta, facet);
                if (slope < 0.f) delta *= min(1.f, .8f * dot(n, facet) / (-slope));
                n = normalize(n + delta);
            }
            return SkinPoint{p_exit, n, facet};
        }

        pos += dir * t;
        float3 tr = rw_exp_neg(sigma_t * t);
        float pdf = dot(pmf, sigma_t * tr);
        if (!(pdf > 1e-30f)) break;
        throughput *= (sigma_s * tr) / pdf;
        if (!rw_finite3(throughput)) break;

        if (step >= 4) {
            float q = clamp(peak(throughput), 0.05f, 0.95f);
            if (rw_rand(rng) >= q) break;
            throughput /= q;
        }
        dir = rw_hg_dir(dir, g, float2(rw_rand(rng), rw_rand(rng)));
    }
    gain = float3(0.f);
    return at;
}

SkinPoint tissue_sample(World scene, device const Object &o, device const Vertex *mesh,
                        device const uint *ix, device const MapBank &bank,uint id,
                        float3 p,Surface surf,float time,float3 u,thread float3 &gain) {
    float mm=o.closeZ.w, thin=surf.tissue.y;
    // Ghosh et al. (2008), cheek single-layer diffuse mean free paths in mm.
    float3 d=any(o.media.xyz>0) ? max((mm>0 ? mm : 1.f)*o.media.xyz,float3(1e-5f))
                                : max(mm*float3(2.353f,.879f,.666f)/(3.5f+100*powr(abs(surf.base-.33f),float3(4))),float3(1e-7f));
    if (o.lamp.z <= -1.f) {
        float g = clamp(-o.lamp.z - 2.f, -0.9f, 0.9f);
        return tissue_random_walk(scene, o, mesh, ix, bank, id, p, surf, d, g, time, u, gain);
    }
    float3 axis=surf.geometric;
    float3 x=basis_x(axis);
    // Monotone importance warp for all three profiles. Its long exponential
    // tail covers the largest d; the quadratic packs samples near the origin.
    // Unlike a random channel, one stratified dimension orders *all* radii.
    float a=3*peak(d), k=.82f;
    float survival=(1-u.x)*(1+k*u.x);
    float r=-a*log(survival);
    float dr=a*(1-k+2*k*u.x)/survival;
    float2 xy=polar(u.y)*r;
    SkinPoint at={p,has_maps && o.maps.y>0 ? surf.frame.n : surf.level,axis};
    float reach=.44f*r;
    float3 start=p+x*xy.x+cross(axis,x)*xy.y+axis*reach;
    float minStep=length(ray_origin(p,axis)-p);
    // One tangent-plane chart, one orientation and a bounded slope. Project
    // only onto the same sheet. Missing mass goes back to local reflection
    // at silhouettes, masked contours and distances below ray precision.
    bool hasMetalMap=has_maps && o.emit.w>0.f && (o.pbr.x>0.f || o.pbr.z>0.f);
    uint metalKey=hasMetalMap ? (hash32(as_type<uint>(u.x)^0x9e3779b9u)^hash32(as_type<uint>(u.y)^0x85ebca6bu)) : 0u;
    float metalU=hasMetalMap ? uniform01(metalKey) : 1.f;
    float radius=r, jacobian=1;
    if (reach>minStep && tissue_hit(scene,o,mesh,ix,bank,id,start,axis,2*reach,time,surf.footprint,1,metalU,at)) {
        radius=max(r,length(at.p-p));
        // Area PDF = |N0.N1|/(2 pi r dr/du). Profile uses the 3D chord.
        jacobian=r/(radius*abs(dot(axis,at.facet)));
    }
    gain=tissue_radial(radius,d)*(jacobian*dr);
    // Thin tissue: estimate the opposite-sheet contribution only along a
    // measured interior chord. Share the diffuse budget with the front.
    // A full random walk is unnecessary for the opaque bulk of the face.
    if (thin>.15f) {
        SkinPoint back;
        float3 inside=ray_origin(at.p,-at.facet);
        float backU=hasMetalMap ? uniform01(metalKey^0xc2b2ae35u) : 1.f;
        if (tissue_hit(scene,o,mesh,ix,bank,id,inside,at.facet,12*max(mm,peak(d)),time,surf.footprint,-1,backU,back)) {
            float thickness=length(back.p-at.p);
            float3 transmission=.5f*thin*exp(-thickness/(3*d));
            float probability=peak(transmission);
            if (u.z<probability) {
                gain*=transmission/probability;
                return back;
            }
            gain*=(1-transmission)/(1-probability);
        }
    }
    return at;
}

// Split an SSS entry hit into a surface-reflection event (fuzz + coat + spec)
// at the entry point, or a subsurface-only event attenuated by the entry fuzz
// layer (1 - w_fuzz * E_fuzz(wo)). Bit-identical when fuzz is absent.
inline float tissue_surface_prob(Lobes m) {
    if (has_fuzz && m.pf > 0.f) return clamp(m.ps + m.pc + m.pf, .25f, .9f);
    return (peak(m.f0) > 0 || m.ps > 0 || m.coat > 0) ? clamp(m.ps + m.pc, .25f, .6f) : 0.f;
}
inline void tissue_keep_surface(thread Lobes &m) {
    m.kd = 0;
    m.through = 0.f;
    if (has_fuzz && m.pf > 0.f) {
        float gsum = m.ps + m.pc + m.pf;
        m.ps /= gsum;
        m.pc /= gsum;
        m.pf = max(0.f, 1.f - m.ps - m.pc);
        return;
    }
    float gsum = m.ps + m.pc;
    if (gsum > 0) { m.ps /= gsum; m.pc /= gsum; }
    else { m.ps = 1; m.pc = 0; }
}
