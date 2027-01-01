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
inline void add_light_g(thread Light &sum, thread LightGroups *lg, uint group, float3 power, float3 diffuse_part) {
    add_light(sum, power, diffuse_part);
    lg_add(lg, group, power);
}
inline void eval_ray_miss(device const MapBank &bank, device const Object *objects, constant Camera &cam,
                          constant TraceExtra &extra,
                          Dome env, device const float *cdf, ray r, float3 sky, bool backdrop,
                          bool terminal, bool primary, uint surfDepth, int inside, uint mask,
                          float last_pdf, bool receiver, bool caustic, uint2 airKey,
                          float3 weight, float3 diffuse_part,
                          thread Light &result, thread EyeSample &eye, thread LightGroups *lg) {
    float3 flux;
    if (terminal) {
        flux=env_miss(env,cdf,cam,r.direction,last_pdf);
    } else if (!surfDepth && primary && backdrop) {
        flux=sky;
    } else {
        float3 domeFlux=env_miss(env,cdf,cam,r.direction,last_pdf);
        if (primary && !surfDepth && mask==1u && extra.envCam.w>0.f) domeFlux*=extra.envCam.rgb;
        flux=sky_radiance(cam,r.direction)+domeFlux;
    }
    float tr=(surfDepth && inside<0) ? air_transmittance_ext(cam,extra,r.origin,r.direction,cam.air.w,airKey) : 1.f;
    if (write_light_groups) lg_add(lg,0u,weight*(flux*tr));
    if (has_lights && has_dir_lights) {
        bool skipC=!studio_mis && has_photons && cam.reuse.z>0 && receiver && caustic;
        float3 lgScale=write_light_groups ? weight*tr : float3(0);
        flux+=use_light_tree(bank) ? distant_disk_tree(bank,objects,r.direction,last_pdf,uint(cam.tuning.w),skipC,lg,lgScale)
                                   : distant_disk(objects,uint(cam.limits.y),r.direction,last_pdf,uint(cam.tuning.w),skipC,lg,lgScale);
    }
    if (surfDepth && inside<0) flux*=tr;
    if (write_sky && primary && !surfDepth && mask==1u) eye.sky=weight*flux;
    add_light(result,weight*flux,diffuse_part);
}
inline float3 eval_mirror_sky(device const MapBank &bank, device const Object *objects, constant Camera &cam,
                              Dome env, device const float *cdf, float3 toward, bool skipPhotonLamp,
                              float3 lgScale, thread LightGroups *lg) {
    float3 envFlux=sky_radiance(cam,toward)+env_miss(env,cdf,cam,toward,0);
    lg_add(lg,0u,lgScale*envFlux);
    float3 disk=(has_lights && has_dir_lights)
        ? (use_light_tree(bank) ? distant_disk_tree(bank,objects,toward,0,0,skipPhotonLamp,lg,lgScale)
                                : distant_disk(objects,uint(cam.limits.y),toward,0,0,skipPhotonLamp,lg,lgScale)) : float3(0.f);
    return envFlux+disk;
}
// First-hit radial normals decorrelate across a subpixel cylinder; carry its
// double-angle screen-space line instead (z=-2 marks it from unit normals).
inline float3 fiber_guide_normal(constant Camera &cam, float time, float3 dir, float3 tangent) {
    Lens lens=lens_at(cam,time);
    float3 t=tangent-dir*(dot(tangent,lens.fwd)/max(.001f,dot(dir,lens.fwd)));
    float2 a=float2(dot(t,lens.right),-dot(t,lens.up));
    return float3(float2(a.x*a.x-a.y*a.y,2*a.x*a.y)/max(.01f,dot(a,a)),-2.f);
}
// Blend the primary denoiser guide continuously toward the plume guide by
// primary plume transmittance so occluded surface edges do not imprint through
// smoke. Aether only writes volHit above 0.25 opacity, so ramp its normal and
// depth in smoothly over [0.25, 0.50] to avoid a step contour.
inline void blend_plume_guide(thread Guide &guide, float4 volHit, float volTr, float3 viewN) {
    float tr = saturate(volTr);
    float op = 1.0f - tr;
    if (!(op > 0.0f)) return;
    bool hasHit = volHit.w > 0.0f && all((as_type<uint4>(volHit) & 0x7fffffffu) < 0x7f800000u);
    float hitW = hasHit ? smoothstep(0.25f, 0.50f, op) : 0.0f;
    float3 volN = viewN;
    if (hitW > 0.0f) {
        float3 vn = mix(viewN, volHit.xyz, hitW);
        float vl2 = dot(vn, vn);
        if (vl2 > 1.0e-8f) volN = vn * rsqrt(vl2);
    }
    guide.albedo = mix(float3(1.0f), guide.albedo, tr);
    bool hadN = dot(guide.normal, guide.normal) > 1.0e-8f;
    float3 bn = mix(volN, guide.normal, tr);
    if (hadN) {
        float bl2 = dot(bn, bn);
        guide.normal = bl2 > 1.0e-8f ? bn * rsqrt(bl2) : volN;
    } else {
        guide.normal = bn;
    }
    if (hitW > 0.0f) guide.depth = mix(guide.depth, volHit.w, hitW * op);
}
// Distance haze over the eye's straight line, `gone` metres of it already behind the ray and `ahead`
// to go: taken out of the light still to come, added to what the eye already has.
void veil(constant TraceExtra &extra,device const Object *objects,uint lights,ray r,float gone,float ahead,bool seen,
          thread float3 &weight,thread Light &result,thread EyeSample &eye,thread PrimaryRay &eyeRay,
          float priorDist,thread float &fogOp,bool eyeSeg,thread LightGroups *lg,
          float3 skyHaze=float3(0.f),float skyBlend=0.f) {
    float opacity=0.f;
    float3 haze=analytic_fog(extra,objects,lights,r.origin-gone*r.direction,r.direction,gone+ahead,opacity,priorDist,fogOp,skyHaze,skyBlend);
    if (opacity<=0.f) return;
    float3 add=weight*(opacity*haze);
    result.glossy+=add;
    lg_add(lg,0u,add);
    if (write_volume && seen) eye.volume+=add;
    weight*=1.f-opacity;
    fogOp=min(extra.fog1.w,fogOp+(1.f-fogOp)*opacity);
    if (write_primary && eyeSeg) eyeRay.transmission*=1.f-opacity;
    if (write_transmittance && seen) eye.transmittance*=1.f-opacity;
}
inline void veil_env(constant TraceExtra &extra,device const Object *objects,constant Camera &cam,
                     Dome env,device const float *cdf,ray r,float gone,float ahead,bool seen,
                     thread float3 &weight,thread Light &result,thread EyeSample &eye,thread PrimaryRay &eyeRay,
                     float priorDist,thread float &fogOp,bool eyeSeg,thread LightGroups *lg) {
    float sb=extra.fog3.y;
    float3 sh=sb>0.f ? fog_horizon_sky(cam,env,cdf,r.direction) : float3(0.f);
    veil(extra,objects,uint(cam.limits.y),r,gone,ahead,seen,weight,result,eye,eyeRay,priorDist,fogOp,eyeSeg,lg,sh,sb);
}
inline void veil_miss(constant TraceExtra &extra,device const Object *objects,constant Camera &cam,
                      Dome env,device const float *cdf,ray r,bool hazy,bool terminal,bool fogPath,
                      int inside,uint mask,float aired,float fogDist,
                      thread float3 &weight,thread Light &result,thread EyeSample &eye,thread PrimaryRay &eyeRay,
                      thread float &fogOp,thread LightGroups *lg) {
    if (!(has_local_light && extra.fog0.x>0.f && extra.fog3.x>0.f)) return;
    if (hazy)
        veil_env(extra,objects,cam,env,cdf,r,max(0.f,aired-fogDist),max(0.f,extra.fog3.x-aired),mask==1u,weight,result,eye,eyeRay,fogDist,fogOp,true,lg);
    else if (!terminal && fogPath && inside<0)
        veil_env(extra,objects,cam,env,cdf,r,0.f,max(0.f,extra.fog3.x-fogDist),false,weight,result,eye,eyeRay,fogDist,fogOp,false,lg);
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
inline bool glass_nee_hit_box(float3 bmin, float3 bmax, float3 start, float3 inv,
                              bool3 parallel, float3 extraPad) {
    float3 a=bmin-start, b=bmax-start;
    float3 pad=extraPad+1e-4f*max(float3(1.f),max(abs(a),abs(b)));
    float3 t0=(a-pad)*inv;
    float3 t1=(b+pad)*inv;
    float3 nearT=select(min(t0,t1),float3(-INFINITY),parallel);
    float3 farT=select(max(t0,t1),float3(INFINITY),parallel);
    return max(0.f,max(nearT.x,max(nearT.y,nearT.z)))<=min(farT.x,min(farT.y,farT.z));
}
inline bool glass_nee_may_hit(device const MapBank &bank, device const Object *objects,
                              uint lightCount, float3 start, float3 dir) {
    if (lightCount>kPanelLoopMax) {
        float2 x=as_type<float2>(objects[0].label.zw);
        float2 y=as_type<float2>(objects[1].label.zw);
        float2 z=as_type<float2>(objects[2].label.zw);
        // A parallel slab can only enlarge the interval.
        bool3 parallel=abs(dir)<1e-20f;
        float3 inv=1.f/select(dir,float3(1.f),parallel);
        if (!glass_nee_hit_box(float3(x.x,y.x,z.x),float3(x.y,y.y,z.y),start,inv,parallel,float3(0.f)))
            return false;
        if (use_light_tree(bank)) {
            device const uint *raw=bank.lightTree;
            device const LightTreeHeader *hdr=reinterpret_cast<device const LightTreeHeader *>(raw);
            // Refine only when every panel is in the tree (no zero-weight light skipped).
            if (hdr->finiteCount==lightCount && hdr->nodeCount>1u) {
                device const LightTreeNode *nodes=reinterpret_cast<device const LightTreeNode *>(raw+16u);
                uint nodeCount=hdr->nodeCount;
                // Stackless pre-order DFS: a subtree with count leaves spans 2*count-1 nodes.
                uint idx=1u;
                [[unroll(1)]] for (uint step=0u; step<64u; ++step) {
                    if (idx>=nodeCount) return false;
                    float3 bmin=nodes[idx].bminFlux.xyz, bmax=nodes[idx].bmaxCosO.xyz;
                    uint cnt=nodes[idx].meta.z;
                    float3 extra=0.002f*(bmax-bmin)+float3(1e-3f);
                    if (glass_nee_hit_box(bmin,bmax,start,inv,parallel,extra)) {
                        if (cnt<=1u) return true;
                        ++idx;
                    } else {
                        idx+=2u*max(cnt,1u)-1u;
                    }
                }
            }
        }
        return true;
    }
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
    float worst, second, third, paneDepth;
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
    bool isPane=(has_panes || has_glass || has_alpha) && g.instance==pane_image;
    if (needAov || needGeo) {
        uint id=g.instance;
        if (isPane) ++acc.paneImages;
        else {
            if (s==acc.paneImages) acc.first=id;
            acc.mixed=acc.mixed || id!=acc.first;
        }
    }
    if (needGeo) {
        float gd=finite1(g.depth) ? g.depth : 60000.f;
        float vz=clamp(gd*eyeCos,0.f,65000.f);
        if (has_panes && has_volumetrics && isPane) {
            if (gd<60000.f) acc.paneDepth=min(acc.paneDepth,vz);
        } else acc.normal+=float4(finite3(g.normal),vz);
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
    if (!has_null_medium_tlas) return st;
    device const uint *tbl = bank.mediums;
    if (!tbl || tbl[3] != 0u) return st;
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
    if (!has_null_medium_tlas || hit.instance_id == ~0u) return;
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

// Walk one heterogeneous-medium interval [t0, t0 + segLen] along `r`, adding
// emission and (at most one) NEE sample, and scattering if delta tracking stops.
// Returns 0 = transmitted, 1 = scattered (continue path loop), 2 = terminated (break).
// Keep the heterogeneous volume walk outside path()'s live state. Inlining it
// can drop individual color channels across a whole SIMD group on Apple M5
// (matching path() in pathtrace_msl_transport.metal.inc and coronal_radiance()).
__attribute__((noinline)) int eval_hetero_segment(
    World scene, device const Object *objects, device const MapBank &bank, constant Camera &cam,
    constant TraceExtra &extra, Dome env, device const float *cdf, ThermalGrid hot, constant CryoSet &cold,
    uint medInst, device const HeteroMedium &hm, float t0, float segLen, float gone,
    uint walkKey, uint randomKey, uint2 airKey, float4 vars, float4 bs, float time, float filterGlossy,
    bool primary, bool terminal, bool hazy, uint surfDepth,
    bool reusePre, thread const Stretch &preW, float3 preWeight, AirSegment air,
    thread ray &r, thread uint &mask, thread float3 &weight, float3 diffuse_part,
    thread Light &result, thread EyeSample &eye, thread PrimaryRay &eyeRay, thread float &fogOp,
    thread float &width, thread float &spread, thread float &minAlpha,
    thread float3 &last_gloss, thread float &last_pdf, thread float &last_dist, thread float3 &fireMirror,
    thread float3 &last_lt_pos, thread float3 &last_lt_n,
    thread bool &guideChain, thread bool &fogPath, thread bool &receiver, thread bool &caustic,
    thread uint &heteroScatters, thread uint &limit, thread LightGroups *lg) {
    device const Object &medium = objects[medInst];
    PhaseLobe baseLobe = phase_lobe(hm, medium, r.direction);
    PhaseLobe lobe = baseLobe;
    bool lit = (hm.meta.w & kMediumLit) != 0u && !studio_mis && !probe_grid(cam);
    bool gather = lit && !terminal && primary && !surfDepth;
    bool canSim = !gather && medium.medium.w == 1.f && hm.emit_color_scale.w <= 0.f;
    float simScale = canSim ? medium_sim_scale(baseLobe, heteroScatters) : 1.f;
    if (simScale < 1.f) { lobe.g = 0.f; lobe.back = 0.f; lobe.share = 0.f; }
    float3 segOrg = r.origin + t0 * r.direction;
    Stretch w;
    if (reusePre) {
        w = preW; weight = preWeight;
    } else {
        float3 lo, ld;
        hetero_to_local_ray(medium, time, segOrg, r.direction, lo, ld);
        float3 medEmit = float3(0);
        w = walk_medium(bank, hm, lo, ld, segLen, walkKey, gather, terminal, hazy,
                        diffuse_part, weight, result.diffuse, result.glossy, r, air, simScale,
                        write_light_groups ? &medEmit : nullptr);
        lg_add(lg, object_light_group(medium), medEmit);
    }
    // Emission was scored at each collision. The continuing path pays
    // once to its own stop; the independent gather below may lie beyond it.
    if (air.extra) {
        float tr=air_to(air,r,t0+(w.stop>=0.f ? w.stop : segLen));
        weight*=tr;
        if (write_transmittance && primary && mask==1u) eye.transmittance*=tr;
        if (write_primary && primary) eyeRay.transmission*=tr;
    }
    float3 eyeOrg = r.origin - gone * r.direction;
    float front = 0.f;
    if (hazy && w.heft > 0.f) {
        // Dark smoke hides the haze behind it, never the haze in front.
        float sb = extra.fog3.y;
        float3 sh = sb > 0.f ? fog_horizon_sky(cam, env, cdf, r.direction) : float3(0.f);
        float3 haze = analytic_fog(extra, objects, uint(cam.limits.y), eyeOrg, r.direction,
                                   gone + t0 + w.mid / w.heft, front, 0.f, 0.f, sh, sb);
        float3 add = w.lost * (front * haze);
        result.glossy += add;
        lg_add(lg, 0u, add);
        if (write_volume && mask == 1u) eye.volume += add;
        add_light_g(result, lg, object_light_group(medium), w.glow * (1.f - front), diffuse_part);
    }
    bool mdGather = w.sum > 0.f;
    bool mdScatter = w.stop >= 0.f && lit && !gather;
    if (w.stop >= 0.f && !gather && hazy)
        veil_env(extra, objects, cam, env, cdf, r, gone, t0 + w.stop, mask == 1u, weight, result, eye, eyeRay, 0.f, fogOp, true, lg);
    uint nextScatters = heteroScatters < hm.meta.z ? heteroScatters + 1u : heteroScatters;
    if (mdGather || mdScatter) {
        World mscene = scene;
        mscene.coverage.within = medInst + 1u;
        float3 mdScale = weight;
        float3 mdPos = segOrg + (mdGather ? w.at : w.stop) * r.direction;
        float mdSim = 1.f, mdRate = 8.f;
        if (mdGather) {
            front = 0.f;
            if (hazy) analytic_fog(extra, objects, uint(cam.limits.y), eyeOrg, r.direction, gone + t0 + w.at, front);
            mdScale = (1.f - front) * w.sum * w.part;
            if (air.extra) mdScale*=air_to(air,r,t0+w.at);
        } else {
            // Match NEE transmittance to the outgoing bounce's scatter scale so MIS stays
            // energy-conserving across the transition into the similarity regime.
            mdSim = canSim ? medium_sim_scale(baseLobe, nextScatters) : 1.f;
            mdRate = kMediumShadowRateMult;
        }
        add_light(result, mdScale * medium_direct(mscene, objects, bank, cam, env, cdf, mdPos,
                  lobe, vars.xyz, time, airKey, hot, cold, mdSim, mdRate, lg, mdScale), diffuse_part);
    }
    if (w.stop < 0.f) return 0;
    float tStop = t0 + w.stop;
    if (gather && hazy)
        veil_env(extra, objects, cam, env, cdf, r, gone, tStop, mask == 1u, weight, result, eye, eyeRay, 0.f, fogOp, true, lg);
    width += tStop * spread;
    spread = max(spread, .35f);
    if (filterGlossy > 0.f) minAlpha = filter_glossy_alpha(minAlpha, .35f, filterGlossy);
    mask = 7u;
    float3 p = segOrg + w.stop * r.direction, d = phase_sample(lobe, bs.xyz);
    r = ray(p, d, 0.f, INFINITY);
    last_gloss = 0;
    last_pdf = lit && !lobe.sealed ? phase_value(lobe, d) : 0.f; last_dist = 0;
    // Fire and cold jets are not sampled above, so the bounce still has to bring their light.
    if (last_pdf > 0.f) fireMirror = 1;
    if (has_light_tree || has_small_light_pick) { last_lt_pos = p; last_lt_n = 0; }
    guideChain = false; fogPath = false;
    receiver = false; caustic = false;
    if (heteroScatters < hm.meta.z) { ++heteroScatters; ++limit; }
    if (lit) {
        // Deep bounces recycle Sobol dimensions. Draw a fresh roulette
        // variate so the survival tests stay independent along the walk.
        bool deep = heteroScatters >= 8u;
        float keep = min(1.f, (deep ? 1.f : 4.f) * peak(weight));
        if ((deep ? uniform01(randomKey ^ 0xbe5466cfu) : bs.w) >= keep) return 2;
        weight /= keep;
    }
    return 1;
}
#endif
