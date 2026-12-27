// The bounding cone samples the solid angle of a unit-sphere mesh, not
// its enclosing square. The actual triangle hit decides visibility.
float cap_area(float radius2, float dist2) {
    float s = saturate(radius2/dist2);
    return 2*pi*s/(1+sqrt(1-s));
}
// Limb darkening of a grey photosphere, with a shorter optical scale at
// blue wavelengths and small temperature differences across convective cells.
float3 stellar_flux(device const Object &lamp, float3 normal, float3 dir) {
    if (lamp.base.y == 0) return lamp.emit.rgb;
    float mu = saturate(-dot(normal,dir));
    float3 centre = 1-float3(.43f,.61f,.78f)*(1-mu);
    float3 opacity = mix(float3(.46f,.087f,.014f),float3(1),
                        smoothstep(float3(.04f,.153f,.198f),float3(.39f,.53f,.625f),float3(mu)));
    float3 p = solar_frame(normal,lamp.base.z);
    float cells = plasma_noise(415*p+.061f*lamp.base.z)-.5f;
    float3 flux = centre*opacity*(1+(.39f-.27f*mu)*cells);
    if (lamp.finish.y>0) {
        // Hot rising cells edged by dark, narrow intergranular lanes.
        // The short wavelengths traverse the longest optical path at the limb.
        float t=lamp.base.z;
        float eddy=plasma_noise(31*p+.047f*t);
        float pores=plasma_noise(128*p+.73f*eddy-.11f*t);
        float convection=.5f*pores+.28f*eddy+.22f*cells;
        float lane=exp(-sq((pores-.48f-.13f*cells)*13.f));
        float heat=clamp(mu+(.34f*(convection-.39f)-.034f*lane)*(1-mu),0.f,1.f);
        float3 rim=mix(float3(.176f,.043f,.0032f),float3(1),
                       smoothstep(float3(.01f,.086f,.24f),float3(.49f,.71f,.89f),float3(heat)));
        float3 active=centre*rim*(1+(.45f-.36f*mu)*cells-.13f*lane);
        flux=mix(flux,active,lamp.finish.y);
    }
    return lamp.emit.rgb*mix(float3(1),flux,lamp.base.y);
}
// The cosine window on a silk falls to zero at both edges. A separable
// tent has an analytic inverse and retains support over the entire panel.
bool soft_panel(device const Object &o) { return o.finish.w==3 || o.finish.w==7; }
float2 sample_panel(device const Object &o, float2 u) {
    if (!soft_panel(o)) return u-.5f;
    float2 v = u*2-1;
    return copysign(.5f*(1-sqrt(max(0.f,1-abs(v)))), v);
}
float panel_density(device const Object &o, float2 uv) {
    if (!soft_panel(o)) return 1.f;
    float2 q = max(0.f,2-4*abs(uv));
    return q.x*q.y;
}
// One-sided studio_light (finish.w == 2) or scrim (finish.w == -3) with cone.x > 0 emits
// only into its +z (+u x v) hemisphere. `outgoing` points from the lamp toward the receiver.
bool studio_backface(device const Object &lamp, float3 outgoing) {
    return (lamp.finish.w == 2 || lamp.finish.w == -3) && lamp.cone.x > 0 && dot(lamp.z.xyz, outgoing) <= 0;
}
float lamp_specular_scale(device const Object &lamp) {
    float k = lamp.finish.w;
    return (k == 1 || k == 2 || k == 3 || k == 7 || k == 8 || k == -3) ? lamp.lamp.w : 1.f;
}
// ScrimOptions.glossy_only (cone.y > 0 on finish.w == -3) suppresses diffuse emission.
float lamp_diffuse_scale(device const Object &lamp) {
    return (lamp.finish.w == -3 && lamp.cone.y > 0) ? 0.f : 1.f;
}
// Emitters omitted from the TLAS (mask 0) have no competing BSDF hit in MIS.
bool lamp_is_hidden_field(device const Object &lamp) {
    float k = lamp.finish.w;
    return (k == 5 && lamp.lamp.w == 2) || ((k == 2 || k == 7) && lamp.lamp.w == 0);
}
float light_pdf(device const Object &lamp, float3 point, float3 dir, float dist2) {
    if (studio_backface(lamp, -dir)) return 0.f;
    float projected = abs(dot(dir,lamp.z.xyz))*lamp.nx.w;
    float density = 1.f;
    if (soft_panel(lamp)) {
        float3 d = point-lamp.origin.xyz;
        density = panel_density(lamp, float2(dot(d,lamp.nx.xyz),dot(d,lamp.ny.xyz)));
    }
    return density*lamp.ny.w*dist2/max(1e-8f,projected);
}
bool occluded(World scene, float3 origin, float3 d, float distance, float time, float start=0) {
    Query test;
    test.assume_geometry_type(geometry_type::triangle);
    test.accept_any_intersection(!has_alpha);
    ray shadow(origin,d,start,before_light(distance));
    if (visible_hit(test,shadow,scene,2u,time).type != intersection_type::none) return true;
#if SPECIALIZE
    if (has_spheres && sphere_occluded(scene.spheres,shadow,2u,time)) return true;
#endif
    return false;
}
// Incoherent glass plate. One Beer traversal is D, interface power R.
// The first exit has power D*(1-R)^2. Every subsequent round trip
// multiplies it by (RD)^2. The reflected branch has an extra RD.
struct PanePower { float3 tau, rho; };
PanePower plate_response(device const Object &o,float ci) {
    DielectricBoundary f=dielectric_boundary(ci,1.f/o.medium.w);
    float3 R=has_film && o.film.x>0 ? coat_fresnel(ci,o) : float3(f.reflectance);
    float3 D=exp(-o.medium.rgb*(o.cone.x/max(.00001f,f.cos_t)));
    float3 T=D*((1-R)*(1-R))/max(float3(1e-8f),1-R*R*D*D);
    return PanePower{T,R*(1+D*T)};
}
// Keep the segment on the same ray. Advancing its lower bound also avoids
// hitting the other triangle on a shared diagonal a second time.
float past_pane(float t) { return t+max(0x1p-19f,t*0x1p-18f); }

// The BSDF accounts for the complete cylinder. If a ray turns inward,
// skip ONLY the nearest, oppositely wound wall of this instance within
// a local chord. Another hair in this mesh presents an entry, not an exit.
// Sweep's outward faces are CCW. At an entry, skip only a back face.
float fiber_exit(World scene,device const Object *objects,Lobes m,float3 p,float3 l,
                 float end,float time,uint mask) {
    if (!is_fiber(m) || dot(l,m.facet)>=0) return 0;
    float reach=3*abs(m.fiberRadius)/max(.01f,length(cross(l,m.frame.b)));
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    auto h=visible_hit(q,ray(p,l,0.f,min(reach,end)),scene,mask,time);
    if (h.type==intersection_type::none || objects+h.instance_id!=m.material ||
        h.triangle_front_facing==(m.fiberRadius>0)) return 0;
    return min(end,past_pane(h.distance));
}

// Directional deep transmittance for the two-stream closure. Count actual
// walls in the same bundle (two per shaft), integrating half the mean
// projected chord pi/2 per wall. Never jump a different object. At the
// work bound, ordinary visibility or the next path vertex takes over.
float fiber_bundle_exit(World scene,device const Object *objects,Lobes m,float3 p,float3 l,
                        float end,float time,uint mask,thread float3 &throughput) {
    float start=fiber_exit(scene,objects,m,p,l,end,time,mask);
    if (!is_fiber(m) || m.strand.globalShare<=0 || m.strand.diffuse<.001f || start>=end) return start;
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    uint walls=0;
    [[unroll(1)]] for (;walls<16;++walls) {
        auto h=visible_hit(q,ray(p,l,start,end),scene,mask,time);
        if (h.type==intersection_type::none || objects+h.instance_id!=m.material) break;
#if SPECIALIZE
        if (has_spheres && sphere_occluded(scene.spheres,ray(p,l,start,h.distance),mask,time)) break;
#endif
        start=min(end,past_pane(h.distance));
        if (start>=end) { ++walls; break; }
    }
    if (walls) {
        float co=sqrt(1-sq(m.strand.sine/1.55f));
        float ci=sqrt(1-sq(dot(l,m.frame.b)/1.55f));
        throughput*=exp(m.strand.optical*(co/ci*(pi/8)*float(walls)));
    }
    return start;
}

// A measured coverage map stays on the plate as the view reverses.
// The negative face was wound with -u. Undo its sign here. Width is
// a world-space cone; point connections use the base level.
float pane_clean(device const Object &o,device const MapBank &bank,float3 p,float ci,float width) {
    float tau=o.lamp.x;
    if (tau<=0) return 1.f;
    if (o.maps.z>0) {
        float3 r=p-o.origin.xyz;
        float2 uv=.5f+float2(o.cone.w*dot(r,o.nx.xyz),-dot(r,o.ny.xyz));
        float footprint=width/max(.054f,ci);
        MapUV st={uv,float2(footprint*length(o.nx.xyz),0),float2(0,footprint*length(o.ny.xyz))};
        tau*=image_map(bank,o.maps.z,st,false).r;
        if (tau<=0) return 1.f;
    }
    return exp(-tau/max(1e-5f,ci));
}

#if !BS_SURFACE_ONLY
// Native 3D heterogeneous solid medium sampling & ratio-tracking shadow transmittance.
// Channel contract: R = scatter, G = absorption, B = emission, A = density/mask in [0, 1].
constexpr sampler kVol3dSampler(coord::normalized, address::clamp_to_edge, filter::linear);
struct HeteroSample {
    float s;
    float3 a, e;
};

inline void hetero_to_local_ray(device const Object &o, float time, float3 origin, float3 dir,
                                thread float3 &lo, thread float3 &ld) {
    float3x3 B = object_basis(o, time);
    float3 org = o.origin.xyz;
#if MOVING
    if (o.closeOrigin.w > 0) org = mix(org, o.closeOrigin.xyz, time);
#endif
    float3 inv = 1.f / max(float3(dot(B[0], B[0]), dot(B[1], B[1]), dot(B[2], B[2])), float3(1e-20f));
    lo = ((origin - org) * B) * inv;
    ld = (dir * B) * inv;
}

inline HeteroSample hetero_sample(device const MapBank &bank, device const HeteroMedium &m, float3 localPos) {
    float3 halfExt = max(m.half_sigma_s.xyz, float3(1e-6f));
    float3 uvw = (localPos - m.center_majorant.xyz) / (2.f * halfExt) + 0.5f;
    float4 v = float4(bank.volumes[m.meta.x].sample(kVol3dSampler, uvw));
    float mask = saturate(v.w);
    HeteroSample h;
    h.s = max(v.x, 0.f) * mask * m.half_sigma_s.w;
    h.a = m.sigma_a_base_g.xyz + max(v.y, 0.f) * mask * m.sigma_a_scale_frost.xyz;
    h.e = max(v.z, 0.f) * mask * m.emit_color_scale.w * m.emit_color_scale.xyz;
    return h;
}

inline float3 hetero_transmittance(device const MapBank &bank, device const HeteroMedium &m,
                                   device const Object &o, float time, float3 origin, float3 dir,
                                   float dist, uint key) {
    if (dist <= 0.f) return float3(1.f);
    float maj = max(m.center_majorant.w, 1e-6f);
    float3 lo, ld;
    hetero_to_local_ray(o, time, origin, dir, lo, ld);
    float3 tr = float3(1.f);
    float t = 0.f;
    uint steps = (m.meta.w & kMediumLit) != 0u ? m.meta.y : min(m.meta.y, 256u);
    for (uint i = 0u; i < steps; ++i) {
        key = hash32(key + 0x9e3779b9u);
        float u = (float(key >> 9) + 0.5f) * 0x1p-23f;
        t -= log(1.f - u) / maj;
        if (t >= dist) break;
        HeteroSample h = hetero_sample(bank, m, lo + t * ld);
        tr *= max(1.f - (h.s + h.a) / maj, 0.f);
        if (max(tr.x, max(tr.y, tr.z)) <= 1e-4f) return float3(0.f);
    }
    return tr;
}
#endif

// BS_DRAW_TRANSPARENT_SHADOWS_BIT (origin.w bit 9) on ordinary instances.
constant uint transparent_shadows_bit=1u<<9;
inline bool has_transparent_shadows(device const Object &o) {
    return o.finish.w==0 && (uint(o.origin.w)&transparent_shadows_bit)!=0u;
}

inline float3 shadow_segment_tau(device const Object &o,device const MapBank &bank,World scene,
                                 float3 p,float3 d,float t0,float t1,float time,uint step) {
    float seg=max(0.f,t1-t0);
    if (seg<=0.f) return float3(1.f);
#if !BS_SURFACE_ONLY
    device const HeteroMedium *hm=(has_hetero_medium && o.finish.w==0) ? medium_lookup(bank,o.label.x) : nullptr;
    if (hm) {
        uint skey=hash32(as_type<uint>(p.x)^(as_type<uint>(p.y)*0x9e3779b9u)^(as_type<uint>(p.z)*0x85ebca6bu)^
            (step*0x27d4eb2fu)^scene.coverage.key);
        return hetero_transmittance(bank,*hm,o,time,p+t0*d,d,seg,skey);
    }
#else
    (void)bank; (void)scene; (void)p; (void)d; (void)time; (void)step;
#endif
    return any(o.medium.rgb>0.f) ? exp(-o.medium.rgb*seg) : float3(1.f);
}

// A lamp inside a volume ends the shadow ray before the far wall, with the last stretch still to pay.
float3 last_stretch(World scene,device const Object *objects,device const MapBank &bank,MediumStack media,
                    float3 p,float3 d,float t0,float t1,float time,uint step) {
#if !BS_SURFACE_ONLY
    int cur=has_hetero_medium && t1<.9e5f ? medium_top(media) : -1;
    if (cur>=0 && objects[cur].finish.w==0 && medium_lookup(bank,objects[cur].label.x)!=nullptr)
        return shadow_segment_tau(objects[cur],bank,scene,p,d,t0,t1,time,step);
#endif
    return 1.f;
}

float3 visibility(World scene,device const Object *objects,device const MapBank &bank,float3 p,float3 d,float dist,
                  float time,float start=0,uint ignore=0,bool clear_shadow=false) {
    if (!has_panes && !has_hetero_medium && !ignore && !clear_shadow)
        return occluded(scene,p,d,dist,time,start) ? float3(0) : float3(1);
    Query test;
    test.assume_geometry_type(geometry_type::triangle);
    float3 tau=1;
    float end=before_light(dist);
    MediumStack media=medium_empty();
    if (has_hetero_medium && scene.coverage.within>0u) {
        uint box=scene.coverage.within-1u;
        medium_push(media,int(box),obj_dielectric_priority(bank,objects[box]));
    }
    float segStart=start;
    uint transHits=0u;
    [[unroll(1)]] for (uint i=0;i<32;++i) {
        auto h=visible_hit(test,ray(p,d,start,end),scene,2u,time);
        uint inst=h.type==intersection_type::none ? ~0u : h.instance_id;
        float hdist=h.type==intersection_type::none ? end : h.distance;
        bool front=h.type==intersection_type::none ? true : h.triangle_front_facing;
        bool isSphere=false;
        float3 sphereN=float3(0.f);
#if SPECIALIZE
        if (has_spheres) {
            SphereQueryHit sh=sphere_query_closest(scene.spheres,ray(p,d,start,hdist),2u,hdist,time);
            if (sh.hit) {
                inst=sh.instance_id;
                hdist=sh.distance;
                float3 hp=p+hdist*d;
                sphereN=sphere_hit_frame(scene.spheres,sh.primitive_id,time,-d,hp);
                front=dot(sphereN,d)<0.f;
                isSphere=true;
            }
        }
#endif
        if (inst==~0u) return tau*last_stretch(scene,objects,bank,media,p,d,segStart,end,time,i);
        device const Object &o=objects[inst];
        uchar hitPrio=obj_dielectric_priority(bank,o);
        if (ignore && o.finish.w==0 && ((uint(o.origin.w)>>1u)&255u)==ignore) {
            start=past_pane(hdist);
            if (start>=end) return tau*last_stretch(scene,objects,bank,media,p,d,segStart,end,time,i);
            continue;
        }
        if (o.finish.w==-6) {
            // The two optical faces of a moving chip share one instance.
            // Pay half of the closed-slab loss at each crossing. The torn
            // edge is real geometry and still cuts a direct connection.
            float3 a=mix(o.x.xyz,o.closeX.xyz,time);
            float3 b=mix(o.y.xyz,o.closeY.xyz,time);
            float ci=saturate(abs(dot(d,normalize(cross(a,b)))));
            tau*=sqrt(plate_response(o,ci).tau);
        } else if (o.finish.w==-4) {
            // Keep the next-event endpoint. A static pane has separately
            // oriented faces; pay its full response once on entry.
            float ci=-dot(d,o.z.xyz);
            if (ci>0) {
                tau*=plate_response(o,ci).tau;
                if (o.lamp.x>0) tau*=pane_clean(o,bank,p+hdist*d,ci,hdist*.0015f);
            }
#if !BS_SURFACE_ONLY
        } else if (has_hetero_medium && o.finish.w==0 && o.medium.w==1.f && medium_lookup(bank,o.label.x)!=nullptr) {
            // Index-matched open-air Vol3D: zero Fresnel loss, attenuate strictly by voxel transmittance.
            int cur=medium_top(media);
            if (cur>=0) tau*=shadow_segment_tau(objects[cur],bank,scene,p,d,segStart,hdist,time,i);
            else if (!front) tau*=shadow_segment_tau(o,bank,scene,p,d,segStart,hdist,time,i);
            if (front) medium_push(media,int(inst),hitPrio);
            else medium_remove(media,int(inst));
            segStart=hdist;
#endif
        } else if (has_transparent_shadows(o) && obj_is_dielectric(o,hitPrio) && o.lamp.w>0.f) {
            if (o.media.w>0.f) {
                if (++transHits>8u) return 0;
                DielectricBoundary b=dielectric_boundary(1.f,1.f/o.medium.w);
                float3 R=(has_film && o.film.x>0 ? coat_fresnel(1.f,o) : float3(b.reflectance))*saturate(o.surface.z);
                float3 T=exp(-o.medium.rgb*o.media.w);
                float3 omR=1.f-R;
                tau*=((omR*omR)*T/max(float3(1.f)-(R*R)*(T*T),float3(1e-6f)))*o.lamp.w;
            } else {
                int cur=medium_top(media), hitId=int(inst);
                bool falseB=medium_false_boundary(media,hitId,hitPrio,front);
                float eta=falseB ? 1.f : medium_eta(objects,media,cur,hitId,hitPrio,o.medium.w,front,false,0.f);
                if (abs(eta-1.f)>=1e-4f) {
                    if (++transHits>8u) return 0;
                    float f0=sq((eta-1.f)/(eta+1.f));
                    float ci=1.f;
                    if (isSphere) ci=abs(dot(d,sphereN));
                    else if (scene.coverage.vertices && scene.coverage.indices) {
                        Facet sf=surface_facet(o,scene.coverage.vertices+o.span.x,
                                               scene.coverage.indices+o.span.z+3*h.primitive_id,
                                               h.triangle_barycentric_coord,time);
                        ci=abs(dot(d,sf.geometric));
                    }
                    float F=min(f0+(1.f-f0)*pow5(1.f-saturate(ci)),0.92f);
                    tau*=1.f-F;
                }
                if (cur>=0) tau*=shadow_segment_tau(objects[cur],bank,scene,p,d,segStart,hdist,time,i);
                else if (!front) tau*=shadow_segment_tau(o,bank,scene,p,d,segStart,hdist,time,i);
                if (front) {
                    medium_push(media,hitId,hitPrio);
                } else {
                    medium_remove(media,hitId);
                    if (!falseB) {
                        tau*=o.lamp.w;
#if !BS_SURFACE_ONLY
                        bool hasHm=has_hetero_medium && medium_lookup(bank,o.label.x)!=nullptr;
#else
                        bool hasHm=false;
#endif
                        if (!hasHm && !any(o.medium.rgb>0.f)) tau*=o.base.rgb;
                    }
                }
                segStart=hdist;
            }
        } else if (clear_shadow && obj_is_dielectric(o,hitPrio) && o.optic.z==0) {
            if (o.finish.w==0 && o.media.w>0) {
                if (o.lamp.w<=0) return 0;
                // For clear shadows evaluate the two-interface
                // Fabry-Perot slab at normal incidence (matching solid clear_shadow's f0
                // convention and staying valid on curved/non-planar thin-wall meshes).
                DielectricBoundary b=dielectric_boundary(1.f,1.f/o.medium.w);
                float3 R=(has_film && o.film.x>0 ? coat_fresnel(1.f,o) : float3(b.reflectance))*saturate(o.surface.z);
                float3 T=exp(-o.medium.rgb*o.media.w);
                float3 omR=1.f-R;
                tau*=((omR*omR)*T/max(float3(1.f)-(R*R)*(T*T),float3(1e-6f)))*o.lamp.w;
            } else {
                float f0=sq((o.medium.w-1)/(o.medium.w+1));
                tau*=1-f0;
                if (!front) {
#if !BS_SURFACE_ONLY
                    device const HeteroMedium *hm=(has_hetero_medium && o.finish.w==0) ? medium_lookup(bank,o.label.x) : nullptr;
                    if (hm) {
                        uint skey=hash32(as_type<uint>(p.x)^(as_type<uint>(p.y)*0x9e3779b9u)^(as_type<uint>(p.z)*0x85ebca6bu)^
                            (i*0x27d4eb2fu)^scene.coverage.key);
                        tau*=hetero_transmittance(bank,*hm,o,time,p+start*d,d,max(0.f,hdist-start),skey);
                    } else
#endif
                    if (any(o.medium.rgb>0)) tau*=exp(-o.medium.rgb*max(0.f,hdist-start));
                    else tau*=o.base.rgb;
                    if (has_hetero_medium && medium_top(media)==int(inst)) { medium_remove(media,int(inst)); segStart=hdist; }
                }
            }
        } else return 0;
        start=past_pane(hdist);
        if (start>=end) return tau*last_stretch(scene,objects,bank,media,p,d,segStart,end,time,i);
    }
    return 0;
}

float3 point_flux(device const Object &light,float3 outgoing,float distance2,device const MapBank &bank) {
    float cone=light.cone.y<0 ? 1.f : smoothstep(light.cone.y,light.cone.x,dot(outgoing,light.z.xyz));
    if (has_maps && light.lamp.y>0) cone*=point_ies_gain(light,outgoing,bank);
    return light.emit.rgb*(cone/(light.cone.z+distance2));
}

// The same projector function is evaluated on shadow samples, BSDF hits
// and in-scattering events. The image lives on the unit focal plane.
float3 emitted(device const Object &lamp, float3 p, float3 outgoing, device const MapBank &bank, float angular) {
    if (studio_backface(lamp, outgoing)) return 0;
    if (lamp.finish.w == 5) {
        float z = dot(lamp.z.xyz,outgoing);
        if (z <= lamp.cone.y) return 0;
        float beam = smoothstep(lamp.cone.y,lamp.cone.x,z);
        float3 lx = normalize(lamp.x.xyz), ly = normalize(lamp.y.xyz);
        float invZ = 1.f/z;
        float2 uv = float2(dot(lx,outgoing),dot(ly,outgoing))*invZ;
        if (lamp.cone.z > 0) {
            float ex = min(.012f, lamp.cone.z*.1f);
            beam *= 1-smoothstep(lamp.cone.z-ex,lamp.cone.z,abs(uv.x));
        }
        if (lamp.cone.w > 0) {
            float ey = min(.012f, lamp.cone.w*.1f);
            beam *= 1-smoothstep(lamp.cone.w-ey,lamp.cone.w,abs(uv.y));
        }
        if (beam <= 0) return 0;
        if (lamp.lamp.y > 0) {
            float radius = sqrt(1-sq(lamp.cone.y))/lamp.cone.y;
            // Differentiate the pinhole projection, including its 1/z.
            // A photon supplies the solid angle of its launch stratum;
            // eye-side transport supplies the receiver's angular width.
            float2 scale=float2(.5f,-.5f)/radius;
            float3 dx=basis_x(outgoing), dy=cross(outgoing,dx);
            float3 u=lx-uv.x*lamp.z.xyz;
            float3 v=ly-uv.y*lamp.z.xyz;
            float2 rate=scale*(angular*invZ);
            MapUV mask={.5f+scale*uv,rate*float2(dot(u,dx),dot(v,dx)),rate*float2(dot(u,dy),dot(v,dy))};
            beam*=image_map(bank,lamp.lamp.y,mask,false).r;
        }
        return lamp.emit.rgb*beam;
    }
    if (lamp.finish.w != 3 && lamp.finish.w != 7) return lamp.emit.rgb;
    float3 d = p-lamp.origin.xyz;
    float2 uv = float2(dot(d,lamp.nx.xyz),dot(d,lamp.ny.xyz));
    float2 window = cos(clamp(uv,-.5f,.5f)*pi);
    return lamp.emit.rgb*sq(window.x*window.y);
}


// Single scattering by a dilute, isotropic surface deposit. A light
// behind the plate sees the far side of the sheet. Step off that face
// before the shadow query so this deposit is never counted twice.
float3 pane_dust(World scene,device const Object *objects,device const MapBank &bank,
                 constant Camera &cam,float3 p,float3 n,float thick,float time,
                 float width,float2 xy) {
    float3 sum=0;
    for (uint j=0;j<uint(cam.limits.y);++j) {
        device const Object &lamp=objects[j];
        if (lamp.lamp.x<=0 || lamp.finish.w==4 || lamp.finish.w==6) continue;
        float3 point=lamp.origin.xyz+(xy.x-.5f)*lamp.x.xyz+(xy.y-.5f)*lamp.y.xyz;
        float3 start=dot(point-p,n)>0 ? ray_origin(p,n) : ray_origin(p-thick*n,-n);
        float3 delta=point-start;
        float dd=dot(delta,delta);
        if (dd<=1e-9f) continue;
        float invDist=rsqrt(dd);
        float3 l=delta*invDist;
        float omega=min(2*pi,abs(dot(lamp.z.xyz,l))*lamp.nx.w/dd);
        float3 light=emitted(lamp,point,-l,bank,width*invDist);
        if (peak(light)<=0) continue;
        sum+=visibility(scene,objects,bank,start,l,dd*invDist,time)*light*(omega*lamp.lamp.x);
    }
    return sum*(.25f/pi);
}

// Connect a primary delta lobe only when its nearest actual reflected hit
// terminates on an emitter. Mask/time and the aperture law match continuation.
// Removing exactly this mass from the lottery avoids counting the lamp twice.
void pane_aperture(World scene,device const Object *objects,TieTable order,device const MapBank &bank,
                   float3 p,float3 mirror,float time,float pitch,float travel,
                   thread float3 &mass,thread float3 &light) {
    PathHit h=first_hit(scene,objects,order,ray(p,mirror,0.f,INFINITY),7u,time);
    if (h.instance_id==~0u) return;
    device const Object &lamp=objects[h.instance_id];
    if (lamp.finish.w==4 || !(lamp.finish.w>0 ||
        (lamp.medium.w<=1 && !lamp.pbr.y && any(lamp.emit.rgb>0)))) return;
    float angle=pitch*(1+travel/max(h.distance,1e-6f));
    light+=mass*emitted(lamp,p+mirror*h.distance,-mirror,bank,angle)*lamp_specular_scale(lamp);
    mass=0;
}

// A skew panel needs its dual vectors, not normalized edge directions.
bool pane_inset(device const Object &o,float3 p) {
    float3 delta=p-o.origin.xyz;
    return all(abs(float2(dot(delta,o.nx.xyz),dot(delta,o.ny.xyz)))<.5f);
}

// A sheet of rolled glass can have slight ripples even when both faces
// are perfectly clear. Model a distribution of locally parallel tangents:
// the two reflections turn by the same slope, the transmitted ray stays
// parallel. Retain the macro prism for the small lateral displacement,
// cut edges, Beer length and Fresnel power. Avoid folding rays through a
// silhouette as the projected width of the slope distribution vanishes.
float3 pane_mirror(device const Object &o,float3 d,float3 n,float2 u) {
    float2 slope=polar(u.y)*(sqrt(-2.f*log(u.x))*o.cone.z);
    float stretch=sqrt(1-.94f*abs(o.optic.x));
    slope*=o.optic.x<0 ? float2(stretch,1/stretch) : float2(1/stretch,stretch);
    float3 x=normalize(o.x.xyz);
    float3 delta=x*slope.x+cross(n,x)*slope.y;
    float mu=-dot(d,n);
    delta*=min(1.f,.45f*mu/max(1e-8f,length(delta)));
    return reflect(d,normalize(n+delta));
}

// Store one unit-throughput volume integral per lane. The representative never
// changes after a mismatch, so subsequent reuse stays within the same ray bounds.
constant uint ae36Reps = 4u;
struct AeMemo {
    float4 lightT, hit, originTime, directionStop;
    uint id;
    bool clip, valid;
};

inline bool ae36_near(float3 o, float3 d, float t, float angle) {
    float3 delta = o + t*d;
    return dot(delta,delta) <= sq(angle*t);
}
inline bool ae36_reuse(thread const AeMemo &m, uint id, bool clip, ray r, float entry,
                       float stop, float pitch, float time, float shutterTicks) {
    if (!m.valid || m.id != id || m.clip != clip) return false;
    if (clip && abs(stop-m.directionStop.w) >= .28f*pitch*stop) return false;
    if (abs(shutterTicks*(time-m.originTime.w)) >= .40f) return false;
    // Bound separation at both ends, including lens and camera motion.
    float3 o = r.origin-m.originTime.xyz, d = r.direction-m.directionStop.xyz;
    float angle = pitch*(clip ? .85f : 1.25f);
    return ae36_near(o,d,entry,angle) && ae36_near(o,d,stop,angle);
}

// A pane consumes no diffuse depth. Carry the apparent distance (glass
// segment / IOR) separately; rebase on the outgoing line for the existing
// hit, cone and guide logic. The next query always starts on the real face.
struct PaneSplit {
    float3 origin, dir, weight;
    float walked;
    bool rough;
};

void pass_panes(World scene,device const Object *objects,TieTable order,thread ray &r,thread PathHit &hit,
                uint depth,thread uint &mask,float time,Net net,uint seed,uint s,thread float3 &weight,thread float &pdf,
                device const MapBank &bank,constant Camera &cam,
#if !BS_SURFACE_ONLY
                ThermalGrid hot,ThermalGrid soot,ThermalGrid sootDir,ThermalGrid majorant,ThermalGrid r5Ord,
                    texture1d<float,access::sample> r5Lut,constant AetherUni &aether,
                AeMaps mx,constant CryoSet &cold,
#endif
                float width,float3 mirrorShare,float pitch,
                thread float3 &specular,thread float3 &volume,thread bool &reflectedPane,float2 fields,
                thread PaneSplit *splits,thread uint &splitCount,thread float4 *volHit = nullptr,
                thread AeMemo *memo = nullptr,thread float3 *eyeVolume = nullptr,
                thread float *transmission = nullptr) {
    float walked=0;
    [[unroll(1)]] for (uint i=0;i<32;++i) {
        float end=hit.instance_id==~0u ? INFINITY : hit.distance;
        float3 before=volume;
        if (has_local_light && fields.y>0 && (!depth || (depth==1 && pdf==0))) {
            float u=nested(net.c,seed+0x391b31u+i*7177u,s).x;
#if !BS_SURFACE_ONLY
            mist_segment(objects,fields,r,end,time,u,weight,volume,aether.excl,uint(aether.gndRad.w));
#else
            mist_segment(objects,fields,r,end,time,u,weight,volume);
#endif
        }
        bool atPane = hit.instance_id!=~0u && objects[hit.instance_id].finish.w==-4.f;
#if !BS_SURFACE_ONLY
        bool thermal = has_thermal && !is_null_texture(hot);
        bool scatter = !depth || pdf==0 || any(mirrorShare>0);
        CryoRay q = {};
        if (has_cryo && scatter) q=cryo_ray(cold,r,end,pitch,width+walked*pitch);
        if (thermal || q.mask) {
            float u=nested(net.c,seed+0x882du+i*5963u,s).w;
            uint vseed = seed ^ (s * 0x85ebca6bu) ^ (i * 0x27d4eb2fu) ^ 0x517cc1b7u;
            // A whole-steam memo cannot represent the order or attenuated
            // sources along a cold chord. Misses still take the original path.
            if (!q.mask && !depth && !i && memo!=nullptr && volHit!=nullptr && (uint(aether.mode.y)&64u)==0u && plume_count(bank)<=1u && aether.micro.z>0.f && !atPane) {
                float2 chord = air_chord(cam,r.origin,r.direction,INFINITY);
                float stop = min(end,chord.y);
                if (stop>chord.x) {
                    bool clip = end<chord.y;
                    if (ae36_reuse(*memo,hit.instance_id,clip,r,chord.x,stop,pitch,time,aether.micro.y-aether.micro.x)) {
                        volume += weight*memo->lightT.rgb;
                        weight *= memo->lightT.a;
                        *volHit = memo->hit;
                    } else {
                        float3 P=1.f, V=0.f;
                        thermal_segment(scene,objects,bank,q,hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,cam,r,end,time,u,vseed,
                                        P,V,mx,pitch,volHit);
                        if (s<ae36Reps) *memo=AeMemo{float4(V,P.x),*volHit,float4(r.origin,time),
                                                     float4(r.direction,stop),hit.instance_id,clip,true};
                        volume += weight*V;
                        weight *= P;
                    }
                }
            } else if (!depth || pdf==0) {
                thermal_segment(scene,objects,bank,q,hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,cam,r,end,time,u,vseed,
                                weight,volume,mx,pitch,(!depth && !i) ? volHit : nullptr);
            } else if (any(mirrorShare>0)) {
                float3 reflected=0;
                thermal_segment(scene,objects,bank,q,hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,cam,r,end,time,u,vseed,
                                weight,reflected,mx,pitch);
                volume+=mirrorShare*reflected;
            } else weight*=thermal_shadow_all(bank,hot,cam,r.origin,r.direction,end,time,u);
        }
        if (has_cryo && !scatter) weight*=exp(-cryo_tau(cold,r.origin,r.direction,end));
#endif
        // Pane highlights share the glossy accumulator. Capture only
        // emission and in-scattering earned on this camera segment.
        if (write_volume && eyeVolume && mask==1u) *eyeVolume+=volume-before;
        // On the first camera segment, weight contains only mist, cryo and thermal extinction.
        if (write_primary && !i && transmission) *transmission*=lum(weight);
        if (!atPane) {
            if (i) {
                r.origin-=walked*r.direction;
                if (hit.instance_id!=~0u) hit.distance+=walked;
            }
            return;
        }
        device const Object &o=objects[hit.instance_id];
        float3 d=r.direction, p=r.origin+hit.distance*d;
        bool entry=dot(d,o.z.xyz)<0;
        float3 n=entry ? o.z.xyz : -o.z.xyz;
        float ci=saturate(-dot(n,d)), inv=1.f/o.medium.w;
        float eta=entry ? inv : o.medium.w;
        DielectricBoundary f=dielectric_boundary(ci,eta);
        // Reciprocity: the air-side cosine identifies the same band of
        // the interference film on the way in and on the way out.
        bool coated=has_film && o.film.x>0 && f.cos_t>0;
        float3 R=coated ? coat_fresnel(entry ? ci : f.cos_t,o) : float3(f.reflectance);
        float3 mirror=reflect(d,n), through=eta*d+(eta*ci-f.cos_t)*n;
        walked+=hit.distance*(entry ? 1.f : inv);
        if (entry && o.lamp.x>0) {
            float width=walked*pitch;
            float clean=pane_clean(o,bank,p,ci,width);
            if (!depth && clean<1) {
                float2 xy=nested(net.a,seed+0x5ce3u+i*173u,s).yz;
                float3 light=pane_dust(scene,objects,bank,cam,p,n,o.cone.x,time,width,xy);
                specular+=weight*(1-clean)*saturate(o.base.rgb)*light;
            }
            weight*=clean;
        }
        if (!entry) weight*=exp(-o.medium.rgb*hit.distance);
        float u=nested(net.c,seed+0x71c29u+depth*257u+i*0x92b5u,s)[(i+1)&3u];
        float leg=entry ? o.cone.x/max(1e-6f,f.cos_t) : 0.f;
        float3 rear=p+leg*through;
        float3 back=rear+leg*reflect(through,n);
        if (entry && o.cone.y>0 && pane_inset(o,rear) && pane_inset(o,back)) {
            if (o.cone.z>0) {
                float2 slope=nested(net.b,seed+0xf2de6u+depth*457u+i*0xb713u,s).zw;
                mirror=pane_mirror(o,d,n,slope);
            }
            // Partition before roulette: front reflection, direct escape,
            // first rear reflection, or still inside after one round trip.
            // The last state continues from the front, heading inward. It
            // retains all higher orders without collapsing their parallax.
            float3 D=exp(-o.medium.rgb*leg);
            float3 front=R, pass=(1-R)*(1-R)*D, ghost=pass*R*D;
            float3 tail=(1-R)*R*R*D*D;
            if (!depth) {
                float3 light=0;
                pane_aperture(scene,objects,order,bank,ray_origin(p,n),mirror,time,pitch,walked,front,light);
                pane_aperture(scene,objects,order,bank,ray_origin(back,n),mirror,time,pitch,walked+2*leg*inv,ghost,light);
                specular+=weight*light;
            }
            float a=peak(front), b=peak(ghost), c=peak(pass), t=peak(tail);
            if (splits && split_glass(cam) && !depth && splitCount<2u && (a+b)>1e-4f && o.cone.z<=0.002f) {
                // Split smooth-pane non-lamp reflections deterministically so both reflection
                // and transmission receive 100% of the pixel's SPP without roulette spikes;
                // rougher panes (o.cone.z > 0.002 rad) keep the pane_image denoiser guide.
                float ab=a+b;
                float u_refl=nested(net.b,seed+0x51a3u+i*3571u,s).x;
                bool second=u_refl*ab>=a;
                splits[splitCount++]=PaneSplit{
                    ray_origin(second ? back : p,n), mirror,
                    weight*(second ? ghost : front)*(ab/max(1e-20f,second ? b : a)),
                    walked+(second ? 2*leg*inv : 0.f),
                    o.cone.z>0.001f
                };
                float ct=c+t;
                if (ct<=1e-20f) {
                    weight=0;
                    hit.instance_id=~0u;
                    return;
                }
                if (u*ct<c || t==0) {
                    weight*=pass*(ct/max(c,1e-20f));
                    r.origin=ray_origin(rear,-n);
                    walked+=leg*inv;
                } else {
                    weight*=tail*(ct/t);
                    r.origin=ray_origin(back,-n);
                    r.direction=through;
                    walked+=2*leg*inv;
                }
            } else {
                float sum=a+b+c+t;
                float pick=u*sum;
                if (pick<a+b) {
                    if (!depth && o.cone.z>0) reflectedPane=true;
                    bool second=pick>=a;
                    weight*=(second ? ghost : front)*(sum/max(1e-20f,second ? b : a));
                    r.origin=ray_origin(second ? back : p,n);
                    r.direction=mirror;
                    if (second) walked+=2*leg*inv;
                    mask=7u;
                    pdf=0;
                } else if (pick<a+b+c || t==0) {
                    weight*=pass*(sum/max(c,1e-20f));
                    r.origin=ray_origin(rear,-n);
                    walked+=leg*inv;
                } else {
                    weight*=tail*(sum/t);
                    r.origin=ray_origin(back,-n);
                    r.direction=through;
                    walked+=2*leg*inv;
                }
            }
        } else {
            // Side face, clipped chord, or a higher internal order: follow
            // the next real interface, including total internal reflection.
            float chance=coated ? saturate(lum(R)) : f.reflectance;
            bool reflectHere=f.cos_t<=0 || u<chance;
            if (coated) weight*=reflectHere ? R/max(chance,1e-8f) : (1-R)/max(1-chance,1e-8f);
            r.direction=normalize(reflectHere ? mirror : through);
            r.origin=ray_origin(p,reflectHere ? n : -n);
            if (reflectHere) mask=7u;
            pdf=0;
        }
        hit=first_hit(scene,objects,order,ray(r.origin,r.direction,0.f,INFINITY),mask,time);
    }
    weight=0;
    hit.instance_id=~0u;
}
float phase_hg(float mu, float g) {
    float d = max(.000001f,1+g*g-2*g*clamp(mu,-1.f,1.f));
    return ((1-g*g)*(.25f/pi))*(rsqrt(d)/d);
}
float3 phase_direction(float3 d, float g, float2 u) {
    float mu = abs(g)<.001f ? 2*u.x-1 : (1+g*g-sq((1-g*g)/(1-g+2*g*u.x)))/(2*g);
    float2 xy = polar(u.y)*sqrt(saturate(1-mu*mu));
    float3 t=basis_x(d);
    return normalize(mu*d+xy.x*t+xy.y*cross(d,t));
}
float3 cone_direction(float3 axis, float height, float2 u) {
    float h = u.x*height;
    float2 xy = polar(u.y)*sqrt(h*(2-h));
    float3 x = basis_x(axis);
    return axis*(1-h)+x*xy.x+cross(axis,x)*xy.y;
}
// Sample a spherical PointLight3D (radius = lamp.lamp.z > 0) uniformly over its visible
// solid-angle cap when outside, or uniformly over its surface when inside. Returns false
// only on a degenerate zero-length segment. `gain` preserves exact unoccluded irradiance.
bool sample_point_sphere(device const Object &lamp, float3 origin, float2 u,
                         thread float3 &l, thread float &dist, thread float &d2, thread float &gain) {
    float3 to = lamp.origin.xyz - origin;
    d2 = dot(to, to);
    float r = lamp.lamp.z;
    float r2 = r * r;
    if (d2 > r2) {
        float s2 = saturate(r2 / d2);
        float h = s2 / (1.f + sqrt(max(0.f, 1.f - s2)));
        l = cone_direction(to * rsqrt(d2), h, u);
        float along = dot(to, l);
        float3 lateral = to - along * l;
        dist = max(0.f, along - sqrt(max(0.f, r2 - dot(lateral, lateral))));
        gain = 2.f / (2.f - h);
        return true;
    }
    float z = 1.f - 2.f * u.x;
    float2 xy = polar(u.y) * sqrt(max(0.f, 1.f - z * z));
    float3 delta = to + r * float3(xy.x, xy.y, z);
    float sd2 = dot(delta, delta);
    if (sd2 <= 1e-12f) return false;
    dist = sqrt(sd2);
    l = delta / dist;
    gain = 1.f;
    return true;
}
// Closed-form exponential + height-falloff distance fog along [start_m, tHit].
// Uses max(u0, u1) and du = |u0 - u1| >= 0 so exp(-du) never overflows in either direction.
float3 analytic_fog(constant TraceExtra &extra, device const Object *objects, uint lightCount,
                    float3 origin, float3 dir, float tHit, thread float &opacity) {
    opacity = 0.f;
    float density = extra.fog0.x, falloff = extra.fog0.y, baseY = extra.fog0.z, t0 = max(0.f, extra.fog0.w);
    float maxOp = extra.fog1.w;
    if (density <= 0.f || maxOp <= 0.f || tHit <= t0) return float3(0.f);
    float len = tHit - t0;
    float tau;
    if (falloff <= 0.f) {
        tau = density * len;
    } else {
        float y0 = origin.y + t0 * dir.y;
        float y1 = origin.y + tHit * dir.y;
        float u0 = -falloff * (y0 - baseY);
        float u1 = -falloff * (y1 - baseY);
        float um = max(u0, u1);
        if (um < -80.f) return float3(0.f);
        float du = abs(u0 - u1);
        float phi = du < 1e-4f ? (1.f - 0.5f * du + du * du * (1.f / 6.f)) : ((1.f - exp(-min(du, 80.f))) / du);
        tau = um > 80.f ? 1e30f : (density * len * exp(um) * phi);
    }
    opacity = tau > 80.f ? maxOp : min(maxOp, 1.f - exp(-max(0.f, tau)));
    if (opacity <= 0.f) return float3(0.f);
    float3 inscatter = extra.fog1.rgb;
    float sunScale = extra.fog2.x;
    if (sunScale > 0.f && has_lights) {
        float g = extra.fog2.y, g2 = g * g;
        for (uint j = 0u; j < lightCount; ++j) {
            device const Object &lamp = objects[j];
            if (lamp.finish.w != 6) continue;
            float mu = dot(dir, normalize(-lamp.z.xyz));
            float denom = max(1e-4f, 1.f + g2 - 2.f * g * mu);
            float hg = (1.f - g2) / (4.f * pi * denom * sqrt(denom));
            inscatter += lamp.emit.rgb * (sunScale * hg);
        }
    }
    return inscatter;
}
float3 sky_radiance(constant Camera &cam, float3 dir) {
    return cam.sky.rgb+cam.dome.rgb*pow(saturate(dir.y),cam.dome.w);
}
float3 distant_disk(device const Object *objects, uint count, float3 dir, float pdf, uint explicitSun, bool skipCaustic = false) {
    float3 sky=0;
    for (uint j=0;j<count;++j) {
        if (pdf>0 && j+1==explicitSun) continue;
        device const Object &sun=objects[j];
        if (sun.finish.w!=6) continue;
        if (skipCaustic && sun.lamp.z>0.f) continue;
        float c=sun.cone.x;
        if (c>=1 || dot(dir,-sun.z.xyz)<c) continue;
        float oneMinusC=1-c;
        float omega=(2*pi)*oneMinusC;
        float balance=pdf>0 ? mis(pdf,sun.ny.w/omega) : 1.f;
        sky+=sun.emit.rgb*(balance/(pi*oneMinusC*(1+c)));
    }
    return sky;
}
