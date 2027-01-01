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
bool soft_panel(device const Object &o) { return has_soft_panels && (o.finish.w==3 || o.finish.w==7); }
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
    return has_one_sided_lights && (lamp.finish.w == 2 || lamp.finish.w == -3) && lamp.cone.x > 0 && dot(lamp.z.xyz, outgoing) <= 0;
}
float lamp_specular_scale(device const Object &lamp) {
    if (!has_light_scale) return 1.f;
    float k = lamp.finish.w;
    return (k == 1 || k == 2 || k == 3 || k == 7 || k == 8 || k == -3) ? lamp.lamp.w : 1.f;
}
// ScrimOptions.glossy_only (cone.y > 0 on finish.w == -3) suppresses diffuse emission.
float lamp_diffuse_scale(device const Object &lamp) {
    return (has_light_scale && lamp.finish.w == -3 && lamp.cone.y > 0) ? 0.f : 1.f;
}
// Emitters omitted from the TLAS (mask 0) have no competing BSDF hit in MIS.
bool lamp_is_hidden_field(device const Object &lamp) {
    float k = lamp.finish.w;
    return (has_spot_lights && k == 5 && lamp.lamp.w == 2) ||
           (has_light_scale && (k == 2 || k == 7) && lamp.lamp.w == 0);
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
#if !BS_SURFACE_ONLY
    if (has_null_medium_tlas && scene.coverage.bank && !analytic_null_media(*scene.coverage.bank)) {
        if (null_medium_occluded(scene,shadow,2u,time)) return true;
    } else
#endif
    if (confirm_any_hit(test,shadow,scene,2u,time,visible_hit(test,shadow,scene,2u,time,true))) return true;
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

__attribute__((noinline)) float cloth_sheer_hit_tau(device const Object &o,device const Vertex *vertices,
                                                    device const uint *indices,uint prim,float2 bc,
                                                    uint sheer,float3 dir,float time,thread float3 &geomOut) {
    Facet sf=surface_facet(o,vertices+o.span.x,indices+o.span.z+3*prim,bc,time);
    geomOut=sf.geometric;
    float3 sn=dot(sf.n,dir)<0.f ? sf.n : -sf.n;
    Frame sfr=tangent_frame(object_basis(o,time),sn,sf.a,sf.b,sf.c);
    return cloth_sheer_tau(sheer,sfr,dir);
}

// Mirror path()'s remaining non-terminal bounce budget (limit - 1 - depth) and 16-crossing
// thinCrossings allowance for interfaces evaluated after `if (terminal) break;`.
inline void shadow_use_crossing(thread uint &rem,thread uint &freeLeft,thread bool &skipped,bool freeOk) {
    if (rem==~0u) return;
    if (rem==0u) { skipped=true; return; }
    if (freeOk && freeLeft>0u) --freeLeft;
    else --rem;
}

// Effective IOR for BSDF bounce-budget matching (kExtIor only; transHits keeps raw o.medium.w
// so it stays mirrored with shadow_solid_within_cap()).
__attribute__((noinline)) float shadow_eff_ior(device const Object &o,device const MapBank &bank,
                                               device const MatExt &ext,device const Vertex *vertices,
                                               device const uint *indices,uint prim,float2 bc,
                                               bool isSphere,float time) {
    MaskCoord mc={};
    if (has_maps && !isSphere && vertices && indices) {
        Facet sf=surface_facet(o,vertices+o.span.x,indices+o.span.z+3*prim,bc,time);
        float2 uv=sf.a.uv+(sf.b.uv-sf.a.uv)*bc.x+(sf.c.uv-sf.a.uv)*bc.y;
        float3 lp=float3(sf.a.p)+(float3(sf.b.p)-float3(sf.a.p))*bc.x+(float3(sf.c.p)-float3(sf.a.p))*bc.y;
        float3 ln=float3(sf.a.n)+(float3(sf.b.n)-float3(sf.a.n))*bc.x+(float3(sf.c.n)-float3(sf.a.n))*bc.y;
        float ln2=dot(ln,ln);
        ln=ln2>1e-20f ? ln*rsqrt(ln2) : float3(0.f,0.f,1.f);
        mc=MaskCoord{MapUV{image_uv(uv,o.maps.w),float2(0),float2(0)},lp,ln,0.f,o.maps.w};
    }
    return max(1.0001f,mask_apply1(bank,ext.ior,o.medium.w,mc));
}

inline void shadow_use_solid(device const Object *objects,device const MapBank &bank,World scene,
                             thread MediumStack &bsdfMedia,uint inst,uchar hitPrio,bool front,
                             uint prim,float2 bc,bool isSphere,float time,
                             thread uint &rem,thread uint &freeLeft,thread bool &skipped) {
    if (rem==~0u) return;
    device const Object &o=objects[inst];
    int hitId=int(inst), cur=medium_top(bsdfMedia);
    bool freeOk=o.media.w==0.f && medium_false_boundary(bsdfMedia,hitId,hitPrio,front);
    if (!freeOk) {
        float effIor=o.medium.w;
        if (has_mat_ext && o.finish.w==0) {
            device const MatExt *ext=mat_ext_lookup(bank,o.label.x);
            if (ext && (ext->present_bits & kExtIor))
                effIor=shadow_eff_ior(o,bank,*ext,scene.coverage.vertices,scene.coverage.indices,prim,bc,isSphere,time);
        }
        float eta=medium_eta(objects,bsdfMedia,cur,hitId,hitPrio,effIor,front,false,0.f);
        freeOk=abs(eta-1.f)<1e-4f;
        if (has_dispersion && freeOk) {
            float dIor=o.optic.z>0.f ? cauchy(effIor,o.optic.z,.45f) : effIor;
            freeOk=abs(medium_eta(objects,bsdfMedia,cur,hitId,hitPrio,dIor,front,true,.45f)-1.f)<1e-4f;
        }
    }
    if (front) medium_push(bsdfMedia,hitId,hitPrio);
    else medium_remove(bsdfMedia,hitId);
    shadow_use_crossing(rem,freeLeft,skipped,freeOk);
}

float3 visibility_skipped(World scene,device const Object *objects,device const MapBank &bank,float3 p,float3 d,float dist,
                          float time,float start,uint ignore,bool clear_shadow,int star,
                          thread bool &skipped,thread float &hitDist,uint remBounces=~0u,uint freeCrossings=16u,
                          thread const MediumStack *startMedia=nullptr) {
    const bool toStar=has_stars && star>=0;
    if (!has_panes && !has_null_medium_tlas && (!has_shadow_groups || !ignore) && !clear_shadow &&
        (!has_hetero_medium || scene.coverage.within==0u)) {
        if (toStar) {
            Query test;
            test.assume_geometry_type(geometry_type::triangle);
            auto hit=forward_visible_hit(test,ray(p,d,start,INFINITY),scene,2u,time);
            if (hit.type==intersection_type::none || hit.instance_id!=uint(star)) return float3(0);
#if SPECIALIZE
            if (has_spheres && sphere_occluded(scene.spheres,ray(p,d,start,hit.distance),2u,time)) return float3(0);
#endif
            hitDist=hit.distance;
#if !BS_SURFACE_ONLY
            if (has_hetero_medium && analytic_null_media(bank))
                return analytic_null_media_tau(scene,objects,bank,p,d,start,hit.distance,time,0u);
#endif
            return float3(1);
        }
        if (occluded(scene,p,d,dist,time,start)) return float3(0);
#if !BS_SURFACE_ONLY
        if (has_hetero_medium && analytic_null_media(bank))
            return analytic_null_media_tau(scene,objects,bank,p,d,start,before_light(dist),time,0u);
#endif
        return float3(1);
    }
    Query test;
    test.assume_geometry_type(geometry_type::triangle);
    float3 tau=1;
    float end=toStar ? INFINITY : before_light(dist);
    MediumStack media=medium_empty();
    if (has_hetero_medium && scene.coverage.within>0u) {
        uint box=scene.coverage.within-1u;
        medium_push(media,int(box),obj_dielectric_priority(bank,objects[box]));
    }
    // Separate transport-equivalent stack for BSDF bounce-budget checks; keep `media`
    // unchanged so transHits and shadow_segment_tau stay mirrored with shadow_solid_within_cap().
    MediumStack bsdfMedia=(remBounces!=~0u) ? (startMedia ? *startMedia : media) : medium_empty();
    float segStart=start;
    uint transHits=0u;
    [[unroll(1)]] for (uint i=0;i<32;++i) {
        auto h=forward_visible_hit(test,ray(p,d,start,end),scene,2u,time);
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
        if (inst==~0u) return toStar ? float3(0) : tau*last_stretch(scene,objects,bank,media,p,d,segStart,end,time,i);
#if !BS_SURFACE_ONLY
        if (has_null_medium_tlas && !isSphere && is_null_medium(bank,objects[inst])) {
            float eps=max(0x1p-19f,hdist*0x1p-18f);
            PathHit sh; bool sf=true;
            if (null_medium_solid_hit(scene,objects,bank,p,d,max(start,hdist-eps),min(end,past_pane(hdist)),2u,time,sh,sf) &&
                !(ignore && objects[sh.instance_id].finish.w==0 && shadow_group_ignored(objects,ignore,(uint(objects[sh.instance_id].origin.w)>>1u)&255u))) {
                inst=sh.instance_id; hdist=sh.distance; front=sf;
                h.primitive_id=sh.primitive_id; h.triangle_barycentric_coord=sh.triangle_barycentric_coord;
            }
        }
#endif
        if (toStar && !isSphere && inst==uint(star)) {
            hitDist=hdist;
            return tau*last_stretch(scene,objects,bank,media,p,d,segStart,hdist,time,i);
        }
        device const Object &o=objects[inst];
        uchar hitPrio=obj_dielectric_priority(bank,o);
        if (ignore && o.finish.w==0 && shadow_group_ignored(objects,ignore,(uint(o.origin.w)>>1u)&255u)) {
            skipped=true;
            start=past_pane(hdist);
            if (start>=end) return toStar ? float3(0) : tau*last_stretch(scene,objects,bank,media,p,d,segStart,end,time,i);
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
            shadow_use_solid(objects,bank,scene,bsdfMedia,inst,hitPrio,front,
                             isSphere ? 0u : h.primitive_id,isSphere ? float2(0) : h.triangle_barycentric_coord,
                             isSphere,time,remBounces,freeCrossings,skipped);
        } else if (o.finish.w==-4) {
            // Keep the next-event endpoint. A static pane has separately
            // oriented faces; pay its full response once on entry.
            float ci=-dot(d,o.z.xyz);
            if (ci>0) {
                tau*=plate_response(o,ci).tau;
                if (o.lamp.x>0) tau*=pane_clean(o,bank,p+hdist*d,ci,hdist*.0015f);
            }
#if !BS_SURFACE_ONLY
        } else if (has_null_medium_tlas && o.finish.w==0 && o.medium.w==1.f && medium_lookup(bank,o.label.x)!=nullptr) {
            // Index-matched open-air Vol3D: zero Fresnel loss, attenuate strictly by voxel transmittance.
            int cur=medium_top(media);
            if (cur>=0) tau*=shadow_segment_tau(objects[cur],bank,scene,p,d,segStart,hdist,time,i);
            else if (!front) tau*=shadow_segment_tau(o,bank,scene,p,d,segStart,hdist,time,i);
            float eps=max(0x1p-19f,hdist*0x1p-18f);
            cross_null_medium_shadow(objects,bank,inst,front,hitPrio,p,d,max(start,hdist-eps),min(end,past_pane(hdist)),time,ignore,media);
            segStart=hdist;
            if (remBounces!=~0u) {
                cross_null_medium_shadow(objects,bank,inst,front,hitPrio,p,d,max(start,hdist-eps),min(end,past_pane(hdist)),time,0u,bsdfMedia);
                if (freeCrossings>0u) --freeCrossings;
                else if (remBounces>0u) --remBounces;
                else skipped=true;
            }
#endif
        } else if (has_transparent_shadows(o) && obj_is_dielectric(o,hitPrio) && o.lamp.w>0.f) {
            if (o.media.w>0.f) {
                if (++transHits>8u) return 0;
                shadow_use_crossing(remBounces,freeCrossings,skipped,true);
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
                shadow_use_solid(objects,bank,scene,bsdfMedia,inst,hitPrio,front,
                                 isSphere ? 0u : h.primitive_id,isSphere ? float2(0) : h.triangle_barycentric_coord,
                                 isSphere,time,remBounces,freeCrossings,skipped);
                if (cur>=0) tau*=shadow_segment_tau(objects[cur],bank,scene,p,d,segStart,hdist,time,i);
                else if (!front) tau*=shadow_segment_tau(o,bank,scene,p,d,segStart,hdist,time,i);
#if !BS_SURFACE_ONLY
                else if (has_hetero_medium && analytic_null_media(bank))
                    tau*=analytic_null_media_tau(scene,objects,bank,p,d,segStart,hdist,time,i);
#endif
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
                shadow_use_crossing(remBounces,freeCrossings,skipped,true);
                // For clear shadows evaluate the two-interface
                // Fabry-Perot slab at normal incidence (matching solid clear_shadow's f0
                // convention and staying valid on curved/non-planar thin-wall meshes).
                DielectricBoundary b=dielectric_boundary(1.f,1.f/o.medium.w);
                float3 R=(has_film && o.film.x>0 ? coat_fresnel(1.f,o) : float3(b.reflectance))*saturate(o.surface.z);
                float3 T=exp(-o.medium.rgb*o.media.w);
                float3 omR=1.f-R;
                tau*=((omR*omR)*T/max(float3(1.f)-(R*R)*(T*T),float3(1e-6f)))*o.lamp.w;
            } else {
                shadow_use_solid(objects,bank,scene,bsdfMedia,inst,hitPrio,front,
                                 isSphere ? 0u : h.primitive_id,isSphere ? float2(0) : h.triangle_barycentric_coord,
                                 isSphere,time,remBounces,freeCrossings,skipped);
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
        } else if (has_mat_ext && !isSphere && o.finish.w==0 && o.medium.w<=1.f &&
                   scene.coverage.vertices && scene.coverage.indices) {
            device const MatExt *se=mat_ext_lookup(bank,o.label.x);
            if (!se || (se->sheer & 0xffffu)==0u) return 0;
            float3 unusedG=0.f;
            float td=cloth_sheer_hit_tau(o,scene.coverage.vertices,scene.coverage.indices,
                                         h.primitive_id,h.triangle_barycentric_coord,se->sheer,d,time,unusedG);
            if (td<=0.f) return 0;
            tau*=td;
            if (peak(tau)<1e-6f) return 0;
            if (remBounces!=~0u) {
                if (freeCrossings>0u) --freeCrossings;
                else skipped=true;
            }
        } else return 0;
        start=past_pane(hdist);
        if (start>=end) return toStar ? float3(0) : tau*last_stretch(scene,objects,bank,media,p,d,segStart,end,time,i);
    }
    return 0;
}
float3 visibility(World scene,device const Object *objects,device const MapBank &bank,float3 p,float3 d,float dist,
                  float time,float start=0,uint ignore=0,bool clear_shadow=false) {
    bool skipped=false;
    float hitDist=dist;
    return visibility_skipped(scene,objects,bank,p,d,dist,time,start,ignore,clear_shadow,-1,skipped,hitDist);
}
