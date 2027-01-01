// Next-event estimation for heterogeneous media. Without it a scattering
// event finds the sun or a lamp only when its phase sample happens to hit it.
#if !BS_SURFACE_ONLY
// Clear glass that lets shadow rays through bends the bounce that follows, so only the lights no bounce
// can find are sampled from inside it: a point, or a sun without a disk.
PhaseLobe phase_lobe(device const HeteroMedium &m,device const Object &box,float3 d) {
    uint flags=m.meta.w;
    return PhaseLobe{d,clamp(m.sigma_a_base_g.w,-.99f,.99f),min(float((flags>>16u)&255u)/255.f,.99f),
                     float((flags>>8u)&255u)/255.f,0.f,box.medium.w!=1.f && has_transparent_shadows(box)};
}
float3 phase_sample(PhaseLobe m,float3 u) {
    return phase_direction(m.d,u.z<m.share ? -m.back : m.g,u.xy);
}
// Keep the first six anisotropic scatters exact for silver linings and rims; beyond that,
// van de Hulst similarity theory maps (sigma_s, sigma_a, g) -> (sigma_s * (1 - g_eff), sigma_a, 0)
// to preserve diffusion length and albedo while stepping 1 / (1 - g_eff) farther.
constant uint kMediumSimScatters=6u;
constant float kMediumShadowRateMult=2.f;
constant float kMediumShadowRoulette=0.05f;
inline float medium_sim_scale(PhaseLobe m,uint scatters) {
    if (scatters<kMediumSimScatters) return 1.f;
    float gEff=(1.f-m.share)*m.g-m.share*m.back;
    return gEff>0.05f ? max(1.f-gEff,0.05f) : 1.f;
}
// Distance along the unnormalised local ray (lo, ld) to the mapping box boundary, or 0 if outside.
inline float medium_box_exit(device const HeteroMedium &m,float3 lo,float3 ld) {
    float3 halfExt=max(m.half_sigma_s.xyz,float3(1e-6f));
    float3 rel=lo-m.center_majorant.xyz;
    if (any(abs(rel)>=halfExt)) return 0.f;
    bool3 flat=abs(ld)<1e-12f;
    float3 inv=1.f/select(ld,float3(1.f),flat);
    float3 t1=(halfExt-rel)*inv, t2=(-halfExt-rel)*inv;
    float3 hi=select(max(t1,t2),float3(INFINITY),flat);
    return max(0.f,min(hi.x,min(hi.y,hi.z)));
}
// Brick-DDA collision step with an optional similarity scatter scale and per-caller
// majorant oversampling multiplier (1.0 for pure delta tracking, >1 for ratio tracking).
inline bool medium_step(thread MediumDDA &d,device const MapBank &bank,device const HeteroMedium &m,
                        float reach,float floorRate,bool emission,float scatterScale,float rateMult,
                        thread uint &key) {
    key=hash32(key+0x9e3779b9u);
    float tau=-precise::log(1.f-(float(key>>9)+.5f)*0x1p-23f);
    for (;;) {
        float span=(d.end-d.t)*d.rate;
        if (d.rate>0.f && tau<span) break;
        if (!(d.end<reach)) return false;
        tau=max(0.f,tau-span);
        d.t=d.end;
        uint3 c=uint3(d.cell);
        float4 upper=float4(bank.volumeBounds[m.meta.x][(c.z*d.dims.y+c.y)*d.dims.x+c.x]);
        float mask=saturate(upper.w);
        float scatter=upper.x*mask*m.half_sigma_s.w*scatterScale;
        float3 absorption=m.sigma_a_base_g.xyz+upper.y*mask*m.sigma_a_scale_frost.xyz;
        float global=max(m.center_majorant.w,1e-6f);
        float bound=scatter+peak(absorption);
        float rate=max(1.002f*bound,min(rateMult*bound,d.budget));
        if (emission && upper.z*mask>0.f) rate=max(rate,d.budget);
        d.rate=rate>0.f ? max(min(rate,global),scatter>0.f ? floorRate : 0.f) : 0.f;
        float edge=reach;
        if (d.next.x<edge) edge=d.next.x;
        if (d.next.y<edge) edge=d.next.y;
        if (d.next.z<edge) edge=d.next.z;
        d.end=edge;
        bool3 crossFace=d.next<=d.end;
        d.cell+=select(int3(0),d.stride,crossFace);
        d.next=select(d.next,d.next+d.delta,crossFace);
        d.next=select(d.next,float3(INFINITY),d.cell==d.last);
    }
    if (!(d.rate>0.f)) return false;
    float nextT=d.t+tau/d.rate;
    d.t=nextT<d.end ? nextT : d.end;
    return d.t<reach;
}
inline float3 medium_transmittance_scaled(device const MapBank &bank,device const HeteroMedium &m,
                                          device const Object &o,float time,float3 origin,float3 dir,
                                          float dist,uint key,float scatterScale,float rateMult) {
    if (!(dist>0.f)) return float3(1.f);
    float3 lo, ld;
    hetero_to_local_ray(o,time,origin,dir,lo,ld);
    float3 tr=float3(1.f);
    uint steps=(m.meta.w&kMediumLit)!=0u ? m.meta.y : min(m.meta.y,256u);
    MediumDDA d=medium_dda(bank,m,lo,ld,dist,steps);
    for (uint i=0u;i<steps;++i) {
        if (!medium_step(d,bank,m,dist,0.f,false,scatterScale,rateMult,key)) break;
        HeteroSample h=hetero_sample(bank,m,lo+d.t*ld);
        tr*=max(1.f-(h.s*scatterScale+h.a)/d.rate,0.f);
        float best=peak(tr);
        if (best<=0.f) return float3(0.f);
        if (best<kMediumShadowRoulette) {
            key=hash32(key+0x6a09e667u);
            if ((key&3u)!=0u) return float3(0.f);
            tr*=4.f;
        }
    }
    return tr;
}
inline float3 analytic_null_media_tau_scaled(World scene,device const Object *objects,device const MapBank &bank,
                                             float3 p,float3 d,float t0,float t1,float time,
                                             uint scaledBox,float scatterScale,float rateMult) {
    float3 tau=float3(1.f);
    float curT=t0;
    uint cap=bank.mediums[1]==1u ? 1u : 16u;
    for (uint seg=0u;seg<cap;++seg) {
        uint inst=0u; float s0=0.f, s1=0.f;
        if (!next_null_box_seg(objects,bank,p,d,2u,time,curT,t1,inst,s0,s1)) break;
        device const Object &o=objects[inst];
        device const HeteroMedium *hm=medium_lookup(bank,o.label.x);
        if (hm) {
            uint skey=hash32(as_type<uint>(p.x)^(as_type<uint>(p.y)*0x9e3779b9u)^
                             (as_type<uint>(p.z)*0x85ebca6bu)^(seg*0x27d4eb2fu)^scene.coverage.key);
            if (inst==scaledBox)
                tau*=medium_transmittance_scaled(bank,*hm,o,time,p+s0*d,d,s1-s0,skey,scatterScale,rateMult);
            else
                tau*=hetero_transmittance(bank,*hm,o,time,p+s0*d,d,s1-s0,skey);
            if (peak(tau)<=0.f) return float3(0.f);
        }
        curT=s1;
    }
    return tau;
}
// Shadow query from inside an open-air (ior == 1) heterogeneous volume. Evaluates the
// enclosing stretch with the same scatterScale as the outgoing phase bounce (keeping MIS
// energy-conserving) and stops before tracing outside the box when transmittance drops to 0.
inline float3 medium_visibility(World scene,device const Object *objects,device const MapBank &bank,
                                float3 p,float3 d,float dist,float time,uint ignore,bool clear_shadow,
                                float scatterScale,float rateMult) {
    if (has_hetero_medium && scene.coverage.within>0u) {
        uint box=scene.coverage.within-1u;
        device const Object &bo=objects[box];
        if (bo.finish.w==0 && bo.medium.w==1.f && analytic_null_media(bank)) {
            float end=before_light(dist);
            if (!has_panes && !ignore && !clear_shadow) {
                if (occluded(scene,p,d,dist,time,0.f)) return float3(0.f);
                return analytic_null_media_tau_scaled(scene,objects,bank,p,d,0.f,end,time,box,scatterScale,rateMult);
            }
            uint sInst=0u; float s0=0.f, s1=0.f;
            device const HeteroMedium *hm=medium_lookup(bank,bo.label.x);
            if (hm && next_null_box_seg(objects,bank,p,d,2u,time,0.f,end,sInst,s0,s1) && sInst==box && s0==0.f) {
                Query test;
                test.assume_geometry_type(geometry_type::triangle);
                auto h=visible_hit(test,ray(p,d,0.f,s1),scene,2u,time);
                uint inst=h.type==intersection_type::none ? ~0u : h.instance_id;
#if SPECIALIZE
                if (has_spheres && sphere_occluded(scene.spheres,ray(p,d,0.f,inst==~0u ? s1 : h.distance),2u,time))
                    inst=0xfffffffeu;
#endif
                if (inst==~0u) {
                    uint skey=hash32(as_type<uint>(p.x)^(as_type<uint>(p.y)*0x9e3779b9u)^
                                     (as_type<uint>(p.z)*0x85ebca6bu)^scene.coverage.key);
                    float3 tau=medium_transmittance_scaled(bank,*hm,bo,time,p,d,s1,skey,scatterScale,rateMult);
                    if (peak(tau)<=0.f || s1>=end) return tau;
                    World out=scene; out.coverage.within=0u;
                    return tau*visibility(out,objects,bank,p,d,dist,time,s1,ignore,clear_shadow);
                }
            }
            World out=scene; out.coverage.within=0u;
            return visibility(out,objects,bank,p,d,dist,time,0.f,ignore,clear_shadow);
        }
        if (has_null_medium_tlas && bo.finish.w==0 && bo.medium.w==1.f) {
            device const HeteroMedium *hm=medium_lookup(bank,bo.label.x);
            if (hm) {
                Query test;
                test.assume_geometry_type(geometry_type::triangle);
                float end=before_light(dist);
                auto h=visible_hit(test,ray(p,d,0.f,end),scene,2u,time);
                uint inst=h.type==intersection_type::none ? ~0u : h.instance_id;
                float hdist=h.type==intersection_type::none ? end : h.distance;
                bool front=h.type==intersection_type::none ? true : h.triangle_front_facing;
                bool isSphere=false;
#if SPECIALIZE
                if (has_spheres) {
                    SphereQueryHit sh=sphere_query_closest(scene.spheres,ray(p,d,0.f,hdist),2u,hdist,time);
                    if (sh.hit) { inst=sh.instance_id; hdist=sh.distance; front=true; isSphere=true; }
                }
#endif
                uint skey=hash32(as_type<uint>(p.x)^(as_type<uint>(p.y)*0x9e3779b9u)^
                                 (as_type<uint>(p.z)*0x85ebca6bu)^scene.coverage.key);
                if (inst==~0u)
                    return end<.9e5f ? medium_transmittance_scaled(bank,*hm,bo,time,p,d,end,skey,scatterScale,rateMult)
                                     : float3(1.f);
                if (!isSphere && is_null_medium(bank,objects[inst])) {
                    float eps=max(0x1p-19f,hdist*0x1p-18f);
                    PathHit sh; bool sf=true;
                    if (null_medium_solid_hit(scene,objects,bank,p,d,max(0.f,hdist-eps),min(end,past_pane(hdist)),2u,time,sh,sf)) {
                        inst=sh.instance_id; hdist=sh.distance; front=sf;
                    }
                }
                if (inst==box && !front) {
                    float3 tau=medium_transmittance_scaled(bank,*hm,bo,time,p,d,hdist,skey,scatterScale,rateMult);
                    if (peak(tau)<=0.f) return float3(0.f);
                    float next=past_pane(hdist);
                    if (next>=end) return tau;
                    World out=scene;
                    out.coverage.within=0u;
                    return tau*visibility(out,objects,bank,p,d,dist,time,next,ignore,clear_shadow);
                }
                device const Object &ho=objects[inst];
                uchar hp=obj_dielectric_priority(bank,ho);
                device const MatExt *se=(has_mat_ext && !isSphere && ho.finish.w==0 && ho.medium.w<=1.f)
                    ? mat_ext_lookup(bank,ho.label.x) : nullptr;
                bool passable=(ignore && ho.finish.w==0 && ((uint(ho.origin.w)>>1u)&255u)==ignore) ||
                    ho.finish.w==-6 || ho.finish.w==-4 ||
                    (!isSphere && ho.finish.w==0 && ho.medium.w==1.f && medium_lookup(bank,ho.label.x)!=nullptr) ||
                    (has_transparent_shadows(ho) && obj_is_dielectric(ho,hp) && ho.lamp.w>0.f) ||
                    (clear_shadow && obj_is_dielectric(ho,hp) && ho.optic.z==0) ||
                    (se && (se->sheer & 0xffffu)!=0u);
                if (!passable) return float3(0.f);
            }
        }
    }
    return visibility(scene,objects,bank,p,d,dist,time,0.f,ignore,clear_shadow);
}
// One straight stretch through a volume. Delta tracking decides where the path scatters, if it does.
// A stretch the eye looks along also gathers: it walks on to the far side and keeps one collision,
// picked in proportion to the light it scatters on, to stand for all of them. Every path then reports
// how much haze it crossed, instead of a few reporting all of it.
struct Stretch {
    float stop;             // metres to the scattering event, or -1 when the path gets through
    float3 tr, part;        // the gather's own transmittance, and the colour of the kept collision
    float sum, at;          // how much light all of them scatter on, and where the kept one lies
    float3 lost, glow;      // swallowed and given off on the way, kept apart when haze lies in front
    float mid, heft;        // where on average, times how much
};
constant float kGatherCollisions=16.f;
Stretch walk_medium(device const MapBank &bank,device const HeteroMedium &m,float3 lo,float3 ld,float reach,uint key,
                    bool gather,bool terminal,bool apart,float3 share,thread float3 &weight,
                    thread float3 &diffuse,thread float3 &glossy,ray r,AirSegment air,float scatterScale=1.f,
                    thread float3 *emitSum=nullptr) {
    Stretch w={-1.f,weight,float3(0),0.f,0.f,float3(0),float3(0),0.f,0.f};
    uint steps=m.meta.y;
    MediumDDA d=medium_dda(bank,m,lo,ld,reach,steps);
    bool emit=m.emit_color_scale.w>0.f;
    // Pure free-flight delta tracking needs no 8x null-collision inflation; keeping the
    // rate independent of reach also lets callers sample a scatter distance before tracing.
    float rateMult=(gather || terminal || emit) ? 8.f : 1.f;
    if (!gather && !terminal && !emit) d.budget=0.f;
    float faint=1e-3f*peak(weight);
    // Thin haze collides too rarely to gather from. Oversample only occupied bricks.
    float floorRate=gather ? min(kGatherCollisions/max(reach,1e-4f),d.budget) : 0.f;
    for (uint i=0u;i<steps;++i) {
        if (!medium_step(d,bank,m,reach,floorRate,emit,scatterScale,rateMult,key)) break;
        float t=d.t, maj=d.rate;
        HeteroSample h=hetero_sample(bank,m,lo+t*ld);
        h.s*=scatterScale;
        if (gather) {
            float3 part=w.tr*(h.s/maj);
            float amount=peak(part);
            if (amount>0.f) {
                key=hash32(key+0x2545f491u);
                w.sum+=amount;
                if ((float(key>>9)+0.5f)*0x1p-23f*w.sum<amount) { w.part=part/amount; w.at=t; }
            }
            w.tr*=max(1.f-(h.s+h.a)/maj,0.f);
            if (w.stop>=0.f) {
                // Past the event only the gather goes on. Roulette ends it without losing light.
                if (peak(w.tr)<=faint) {
                    key=hash32(key+0x6a09e667u);
                    if ((key>>31)!=0u) break;
                    w.tr*=2.f;
                }
                continue;
            }
        }
        float3 glow=weight*(h.e/maj);
        if (emit && air.extra) glow*=air_to(air,r,t);
        if (apart) { w.glow+=glow; w.mid+=t*peak(glow); w.heft+=peak(glow); }
        else {
            diffuse+=glow*share; glossy+=glow*(1-share);
            if (write_light_groups && emitSum) *emitSum+=glow;
        }
        if (!terminal) {
            key=hash32(key+0x85ebca6bu);
            if ((float(key>>9)+0.5f)*0x1p-23f<saturate(h.s/maj)) {
                w.stop=t;
                if (gather) continue;
                break;
            }
        }
        // A null event implies h.s < maj. An absolute epsilon in this
        // denominator would under-absorb in a very thin brick.
        float3 keep=max(1.f-(terminal ? (h.s+h.a)/maj : h.a/(maj-h.s)),0.f);
        if (apart) {
            float3 gone=weight*(1.f-keep);
            if (air.extra) gone*=air_to(air,r,t);
            w.lost+=gone; w.mid+=t*peak(gone); w.heft+=peak(gone);
        }
        weight*=keep;
        if (peak(weight)<=0.f) break;
    }
    return w;
}
// The key light is integrated on its own, like solar() on a surface. One more
// emitter or the dome is weighted against the phase sample that follows.
float3 medium_direct(World scene,device const Object *objects,device const MapBank &bank,constant Camera &cam,
                     Dome env,device const float *cdf,float3 p,PhaseLobe m,float3 u,float time,uint2 airKey,
                     ThermalGrid hot,constant CryoSet &cold,float scatterScale=1.f,
                     float rateMult=kMediumShadowRateMult,
                     thread LightGroups *lg=nullptr,float3 lgScale=float3(0)) {
    float3 sum=0;
    if (key_light(cam) && (!m.sealed || objects[uint(cam.tuning.w)-1].cone.x>=1.f)) {
        device const Object &sun=objects[uint(cam.tuning.w)-1];
        float3 l=cone_direction(-sun.z.xyz,1-sun.cone.x,u.xy);
        float3 tau=medium_visibility(scene,objects,bank,p,l,1e5f,time,0u,false,scatterScale,rateMult)*
                   transmittance(cam,p,l,cam.air.w,airKey+2);
        if (has_thermal && !is_null_texture(hot)) tau*=thermal_shadow_all(bank,hot,cam,p,l,1e5f,time,uniform01(airKey.x));
        if (has_cryo && cold.lo.w>0) tau*=exp(-cryo_tau(cold,p,l,1e5f));
        sum=tau*sun.emit.rgb*(phase_value(m,l)*2/(1+sun.cone.x));
        lg_add(lg,object_light_group(sun),lgScale*sum);
    }
    if (!(runtime_features ? cam.limits.y>0 || cam.env.w>0 : has_lights || has_dome)) return sum;
    Direct pick=proposal(objects,bank,cam,env,cdf,p,float3(0),m,u,false);
    if (pick.f.pdf<=0 || (m.sealed && !pick.alone)) return sum;
    float3 tau=medium_visibility(scene,objects,bank,p,pick.dir,pick.distance,time,pick.ignore,clear_shadows(cam),
                                 scatterScale,rateMult);
    if (peak(tau)<=0) return sum;
    if (pick.star>=0) tau*=photosphere_T(objects[pick.star],cam,p,pick.dir,pick.distance,airKey+4);
    tau*=transmittance(cam,p,pick.dir,pick.distance,airKey+3);
    if (has_thermal && !is_null_texture(hot))
        tau*=thermal_shadow_all(bank,hot,cam,p,pick.dir,pick.distance,time,uniform01(airKey.x^0x13af7u));
    if (has_cryo && cold.lo.w>0) tau*=exp(-cryo_tau(cold,p,pick.dir,pick.distance));
    float3 picked=tau*pick.f.diffuse;
    lg_add(lg,pick.group,lgScale*picked);
    return sum+picked;
}
#endif
