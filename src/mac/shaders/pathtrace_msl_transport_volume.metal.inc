// One observation per camera sample, before turning or entering a solid.
// Spectral paths share the segment, as do orbital quadrature slices.
struct EyeSample { float3 volume, sky, transmittance, matte; };
struct Guide {
    float3 normal, albedo;
    float depth, rough;
    bool spectral;
    uint instance;
    float second;
    uint cover;
    float4 window;
    float metal;
    float3 diffuse, specular;
};
// A rough camera reflection contributes radiance, never the material
// or coverage of the transmitted image. ~0u still means a real escape.
constant uint pane_image=~1u;
struct PrimaryRay { float distance, transmission; };
struct Light { float3 diffuse, glossy; };
void add_light(thread Light &sum, float3 power, float3 diffuse_part) {
    sum.diffuse += power*diffuse_part;
    sum.glossy += power*(1-diffuse_part);
}
// Distance haze over the eye's straight line, `gone` metres of it already behind the ray and `ahead`
// to go: taken out of the light still to come, added to what the eye already has.
void veil(constant TraceExtra &extra,device const Object *objects,uint lights,ray r,float gone,float ahead,bool seen,
          thread float3 &weight,thread Light &result,thread EyeSample &eye,thread PrimaryRay &eyeRay,
          float priorDist,thread float &fogOp,bool eyeSeg) {
    float opacity=0.f;
    float3 haze=analytic_fog(extra,objects,lights,r.origin-gone*r.direction,r.direction,gone+ahead,opacity,priorDist,fogOp);
    if (opacity<=0.f) return;
    float3 add=weight*(opacity*haze);
    result.glossy+=add;
    if (write_volume && seen) eye.volume+=add;
    weight*=1.f-opacity;
    fogOp=min(extra.fog1.w,fogOp+(1.f-fogOp)*opacity);
    if (write_primary && eyeSeg) eyeRay.transmission*=1.f-opacity;
    if (write_transmittance && seen) eye.transmittance*=1.f-opacity;
}
// Bit-level checks stay intact under MTLMathModeFast (unlike isfinite()).
bool finite1(float v) { return (as_type<uint>(v)&0x7fffffffu)<0x7f800000u; }
float3 finite3(float3 v) { return all((as_type<uint3>(v)&0x7fffffffu)<0x7f800000u) ? v : float3(0.f); }
float4 moment(float3 c) { return float4(c,dot(c,c)/3); }
// Use exactly the serial comparison order, including ties and the third peak.
void deposit(constant Camera &cam,Light value,thread float4 &a,thread float4 &b,
             thread float &worst,thread float &second,thread float &third,
             thread Light &brightest,thread Light &runner) {
    float intensity=peak(value.diffuse+value.glossy);
    if (winsorize(cam) && intensity>second) {
        third=second;
        if (intensity>worst) {
            second=worst; runner=brightest;
            worst=intensity; brightest=value;
        } else { second=intensity; runner=value; }
    } else if (winsorize(cam)) third=max(third,intensity);
    a+=moment(value.diffuse);
    b+=moment(value.glossy);
}
// Conservative ray-vs-panel test for solid-glass mirror NEE when the host
// proved every visible non-star emitter is a static unit-square XY panel
// (planar_lights). Rejects only rays that cannot hit any emitter, keeping
// the actual first_hit result bit-identical.
inline bool glass_nee_may_hit(device const Object *objects, uint lightCount, float3 start, float3 dir) {
    for (uint li=0; li<lightCount; ++li) {
        device const Object &lp=objects[li];
        float kw=lp.finish.w;
        if (kw==4.f || kw==6.f || kw==8.f || lamp_is_hidden_field(lp)) continue;
        float3 toO=lp.origin.xyz-start;
        float denom=dot(dir,lp.nz.xyz);
        float num=dot(toO,lp.nz.xyz);
        if (abs(denom)<=1e-12f) {
            if (abs(num)<=1e-3f) return true;
            continue;
        }
        float tl=num/denom;
        if (!finite1(tl)) return true;
        if (tl>-1e-3f) {
            float3 rel=dir*tl-toO;
            if (abs(dot(rel,lp.nx.xyz))<=0.502f && abs(dot(rel,lp.ny.xyz))<=0.502f) return true;
        }
    }
    return false;
}
#if BS_SURFACE_ONLY
struct FlatAcc {
    float4 a, b, normal, base;
    float worst, second, third;
    Light brightest, runner;
    uint first, paneImages;
    bool mixed;
};
inline void flat_deposit(constant Camera &cam, Light value, thread const Guide &g,
                         float eyeCos, uint s, thread FlatAcc &acc) {
    value.diffuse=finite3(value.diffuse);
    value.glossy=finite3(value.glossy);
    bool needAov=write_aov;
    bool needGeo=has_photons || has_volumetrics || write_aov;
    if (needAov || needGeo) {
        uint id=g.instance;
        if ((has_panes || has_glass || has_alpha) && id==pane_image) ++acc.paneImages;
        else {
            if (s==acc.paneImages) acc.first=id;
            acc.mixed=acc.mixed || id!=acc.first;
        }
    }
    if (needGeo) {
        float gd=finite1(g.depth) ? g.depth : 60000.f;
        acc.normal+=float4(finite3(g.normal),clamp(gd*eyeCos,0.f,65000.f));
    }
    if (needAov) {
        float gr=finite1(g.rough) ? g.rough : -1.f;
        acc.base+=float4(finite3(g.albedo),gr);
    }
    deposit(cam,value,acc.a,acc.b,acc.worst,acc.second,acc.third,acc.brightest,acc.runner);
}
#endif

// Seed the active medium stack for a ray whose origin starts inside one or more
// index-matched (ior == 1) Medium3D boxes, using the compact host-built list
// appended after the HeteroMedium records in bank.mediums (zero work when empty).
inline MediumStack init_null_media(device const Object *objects, device const MapBank &bank,
                                   float3 origin, uint mask, float time) {
    MediumStack st = medium_empty();
#if !BS_SURFACE_ONLY
    if (!has_hetero_medium) return st;
    device const uint *tbl = bank.mediums;
    if (!tbl) return st;
    uint n = tbl[1];
    if (n == 0u) return st;
    device const float4 *entries = (device const float4 *)(tbl + tbl[2]);
    for (uint k = 0u; k < n; ++k) {
        float4 lo4 = entries[2u * k];
        float4 hi4 = entries[2u * k + 1u];
        uint inst = as_type<uint>(lo4.w);
        device const Object &o = objects[inst];
        if (mask == 1u && ((uint(o.origin.w) & 1u) == 0u)) continue;
        float3 lo, ld;
        hetero_to_local_ray(o, time, origin, float3(0.f, 0.f, 1.f), lo, ld);
        if (all(lo > lo4.xyz) && all(lo < hi4.xyz))
            medium_push(st, int(inst), uchar(as_type<uint>(hi4.w) & 0xffu));
    }
#else
    (void)objects; (void)bank; (void)origin; (void)mask; (void)time;
#endif
    return st;
}

#if !BS_SURFACE_ONLY
inline float2 null_medium_slab(float hitDist, float3 dir, float3 vPos, float3 vGeo, float3 vNext) {
    float shift = length(vNext - vPos);
    float cosG = max(abs(dot(dir, vGeo)), 0.02f);
    float back = max(0x1p-16f, hitDist * 0x1p-17f);
    float fwd = max(back, (shift / cosG) * 2.f + 0x1p-16f);
    return float2(back, fwd);
}

// Prefer a coplanar or tightly intersecting non-null-medium surface over an
// ior == 1 volume-box face so ray_origin() cannot nudge the ray past a flush
// floor (e.g. y = 0) or leave a hairline seam where a box slices a solid.
inline void resolve_null_medium_hit(World scene, device const Object *objects, TieTable order,
                                    device const Vertex *vertices, device const uint *indices,
                                    device const MapBank &bank, ray r, uint mask, float time,
                                    thread PathHit &hit) {
    if (!has_hetero_medium || hit.instance_id == ~0u) return;
#if SPECIALIZE
    if (has_spheres && sphere_is_hit(scene.spheres, hit.instance_id)) return;
#endif
    device const Object &o = objects[hit.instance_id];
    if (!is_null_medium(bank, o)) return;
    device const Vertex *vm = vertices + o.span.x;
    device const uint *ix = indices + o.span.z + 3 * hit.primitive_id;
    Facet vf = surface_facet(o, vm, ix, hit.triangle_barycentric_coord, time);
    float3 vGeo = dot(vf.geometric, -r.direction) < 0.f ? -vf.geometric : vf.geometric;
    float3 vPos = triangle_hit_pos(o, vm, ix, hit.triangle_barycentric_coord, time);
    float3 vNext = ray_origin(vPos, -vGeo);
    float2 span = null_medium_slab(hit.distance, r.direction, vPos, vGeo, vNext);
    PathHit solid;
    if (null_medium_solid_hit_ordered(scene, objects, order, bank, r.origin, r.direction,
                                      max(r.min_distance, hit.distance - span.x),
                                      min(r.max_distance, hit.distance + span.y),
                                      mask, time, solid)) {
        hit = solid;
    }
}

// Reconcile any other ior == 1 volume-box faces that the ray_origin() step from
// vPrev to vNext jumped across (e.g. touching or overlapping volumes sharing a
// coplanar face). Uses the compact host-built bounds list, so it needs no BVH
// query and works identically for static, moving, and deforming scenes.
inline void cross_coplanar_null_media(device const Object *objects, device const MapBank &bank,
                                      uint skipInst, uint mask, float time,
                                      float3 vPrev, float3 vNext, thread MediumStack &media) {
    device const uint *tbl = bank.mediums;
    if (!tbl || tbl[1] <= 1u) return;
    uint n = tbl[1];
    device const float4 *entries = (device const float4 *)(tbl + tbl[2]);
    for (uint k = 0u; k < n; ++k) {
        float4 lo4 = entries[2u * k];
        uint inst = as_type<uint>(lo4.w);
        if (inst == skipInst) continue;
        device const Object &co = objects[inst];
        if (mask == 1u && ((uint(co.origin.w) & 1u) == 0u)) continue;
        float4 hi4 = entries[2u * k + 1u];
        float3 lp, ln, ld;
        hetero_to_local_ray(co, time, vPrev, float3(0.f, 0.f, 1.f), lp, ld);
        hetero_to_local_ray(co, time, vNext, float3(0.f, 0.f, 1.f), ln, ld);
        bool wasIn = all(lp > lo4.xyz) && all(lp < hi4.xyz);
        bool nowIn = all(ln > lo4.xyz) && all(ln < hi4.xyz);
        if (wasIn != nowIn) {
            if (nowIn) medium_push(media, int(inst), uchar(as_type<uint>(hi4.w) & 0xffu));
            else medium_remove(media, int(inst));
        }
    }
}

// Step straight across an index-matched (ior == 1) volume-box face using the
// geometric normal for both entry/exit classification and the ray offset.
inline ray cross_null_medium(device const Object *objects,
                             device const Vertex *vertices, device const uint *indices,
                             device const MapBank &bank, PathHit hit, device const MatExt &vExt,
                             ray r, uint mask, float time,
                             thread MediumStack &media, thread int &inside) {
    device const Object &o = objects[hit.instance_id];
    device const Vertex *vm = vertices + o.span.x;
    device const uint *ix = indices + o.span.z + 3 * hit.primitive_id;
    Facet vf = surface_facet(o, vm, ix, hit.triangle_barycentric_coord, time);
    float3 vOut = dot(vf.geometric, vf.n) < 0.f ? -vf.geometric : vf.geometric;
    bool vEnter = dot(vOut, -r.direction) >= 0.f;
    float3 vGeo = vEnter ? vOut : -vOut;
    float3 vPos = triangle_hit_pos(o, vm, ix, hit.triangle_barycentric_coord, time);
    float3 vNext = ray_origin(vPos, -vGeo);
    if (vEnter) medium_push(media, int(hit.instance_id), uchar(vExt.dielectric_priority & 0xffu));
    else medium_remove(media, int(hit.instance_id));
    if (null_medium_count(bank) > 1u) {
        float3 vPrev = ray_origin(vPos, vGeo);
        cross_coplanar_null_media(objects, bank, hit.instance_id, mask, time, vPrev, vNext, media);
    }
    inside = medium_top(media);
    return ray(vNext, r.direction, 0.f, INFINITY);
}
#endif
