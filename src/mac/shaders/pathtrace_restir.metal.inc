// The domain is the unit cube, including emitter selection. The Jacobian
// into solid angle is in f. A reused sample therefore follows the same point
// on a finite emitter, rather than a direction copied from its old receiver.
struct Direct {
    Response f;
    float3 dir;
    float distance;
    int star;
    uint ignore;
    bool alone; // a point or a parallel beam, which no bounce can find
    float mis_w, diff_w;
    uint group;
};
// A scattering event in a Medium3D takes the place of a surface: no cosine,
// no horizon, a forward lobe and an optional backward one.
struct PhaseLobe { float3 d; float g, back, share, footprint; bool sealed; };
float phase_value(PhaseLobe m,float3 l) {
    float mu=dot(m.d,l), f=phase_hg(mu,m.g);
    return m.share>0 ? mix(f,phase_hg(mu,-m.back),m.share) : f;
}
bool receives(PhaseLobe,float3) { return true; }
float3 light_origin(PhaseLobe,float3 p,float3) { return p; }
float3 light_tree_normal(PhaseLobe) { return float3(0); }
float3 probe_normal(Lobes m) { return m.frame.n; }
float3 probe_normal(PhaseLobe) { return float3(0); }
Response evaluate(PhaseLobe m,float3,float3 l) {
    float f=phase_value(m,l);
    return Response{float3(f),float3(0),f};
}
template <typename Receiver>
Direct proposal(device const Object *objects,device const MapBank &bank,constant Camera &cam,
                Dome env,device const float *cdf,float3 pos,float3 v,Receiver m,float3 u,bool last) {
    Direct dark={Response{float3(0),float3(0),0},float3(0),0,-1,0};
    float3 l,flux;
    float pl,dist;
    float specularScale=1;
    int star=-1;
    uint ignore=0, group=0;
    if (has_dome && u.z<cam.env.w) {
        flux=env_sample(env,cdf,cam,u.xy,l,pl);
        dist=1e5f;
    } else {
        float rest=1-cam.env.w;
        if (cam.limits.y==0 || rest<=0) return dark;
        float pick=(u.z-cam.env.w)/rest;
        uint j=0;
        float p_sel=0;
        uint lightCount=uint(cam.limits.y);
        if (use_light_tree(bank)) {
            if (!light_tree_sample(bank,objects,pos,light_tree_normal(m),pick,j,p_sel)) return dark;
        } else if (has_small_light_pick && lightCount>1u && lightCount<=kSmallLightPickMax) {
            if (!small_light_sample(objects,lightCount,pos,light_tree_normal(m),pick,j,p_sel)) return dark;
        } else {
            uint lo=0, hi=lightCount-1;
            while (lo<hi) {
                uint mid=(lo+hi)>>1;
                if (pick>=objects[mid].nz.w) lo=mid+1;
                else hi=mid;
            }
            j=lo;
            p_sel=objects[j].ny.w;
        }
        if (j+1==uint(cam.tuning.w)) return dark;
        device const Object &lamp=objects[j];
        group=object_light_group(lamp);
        if (has_stars && lamp.finish.w==4) {
            float3 to=lamp.origin.xyz-pos;
            float d2=dot(to,to);
            if (d2<=0) return dark;
            float solid=cap_area(sq(lamp.x.x),d2);
            // A camera filter must not change the emitter. Restrict only
            // the last-event cone, where no competing BSDF path needs its PDF.
            if (last) solid=min(solid,2*pi*lamp.lamp.w);
            l=cone_direction(to*rsqrt(d2),solid/(2*pi),u.xy);
            if (!receives(m,l)) return dark;
            pl=p_sel/solid;
            float z=dot(l,to);
            dist=z-sqrt(max(0.f,z*z-d2+sq(lamp.x.x)));
            flux=stellar_flux(lamp,normalize(l*dist-to),l);
            star=int(j);
        } else if (has_point_lights && lamp.finish.w==8) {
            float3 src=light_origin(m,pos,lamp.origin.xyz-pos);
            float d2=0, gain=1.f;
            if (lamp.lamp.z>0.f) {
                if (!sample_point_sphere(lamp,src,u.xy,l,dist,d2,gain)) return dark;
            } else {
                float3 d=lamp.origin.xyz-src;
                d2=dot(d,d);
                if (d2<=0) return dark;
                dist=sqrt(d2);
                l=d/dist;
            }
            flux=point_flux(lamp,-l,d2,bank)*gain;
            specularScale=lamp.lamp.w;
            pl=p_sel;
            ignore=uint(lamp.cone.w);
            last=true; // A point has no competing BSDF sample.
        } else if (has_dir_lights && lamp.finish.w==6) {
            float height=max(0.f,1-lamp.cone.x);
            l=cone_direction(-lamp.z.xyz,height,u.xy);
            dist=1e5f;
            if (height<=0) {
                pl=p_sel;
                flux=lamp.emit.rgb;
                last=true;
            }
            else {
                pl=p_sel/(2*pi*height);
                flux=lamp.emit.rgb/(pi*height*(1+lamp.cone.x));
            }
        } else {
            float2 uv=sample_panel(lamp,u.xy);
            float3 point=lamp.origin.xyz+uv.x*lamp.x.xyz+uv.y*lamp.y.xyz;
            float3 src=light_origin(m,pos,point-pos);
            // Offset the panel endpoint along its geometric normal toward src so
            // grazing shadow rays cannot self-intersect the tilted emitter under
            // 1-ULP instance-transform rounding (matching the shading-side offset).
            float3 ln=normalize(cross(lamp.x.xyz,lamp.y.xyz));
            float3 delta=ray_origin(point,dot(ln,src-point)>=0.f ? ln : -ln)-src;
            float d2=dot(delta,delta);
            if (d2<=0) return dark;
            dist=sqrt(d2);
            l=delta/dist;
            if (!receives(m,l)) return dark;
            flux=emitted(lamp,point,-l,bank,m.footprint/dist);
            pl=light_pdf_with_pmf(lamp,point,l,d2,p_sel);
            specularScale=lamp_specular_scale(lamp);
            ignore=lamp_ignore(lamp);
            if (lamp_is_hidden_field(lamp)) last=true; // no competing aperture
        }
    }
    if (pl<=0 || !receives(m,l) || peak(flux)<=0) return dark;
    Response f=evaluate(m,v,l);
    f.gloss*=specularScale;
    float w=last ? 1.f : mis(pl,f.pdf);
    float dw=w;
    float3 scale=flux*(w/pl);
    // The volume includes visible sky and indirect diffuse, but explicit
    // finite emitters still need a local shadow. Only GGX continues here.
    float3 diffuse=f.diffuse*scale;
    if (probe_grid(cam)) {
        float pw=probe_weight(cam,pos,probe_normal(m));
        if (pw>0.f) {
            diffuse=u.z<cam.env.w ? diffuse*(1.f-pw) : mix(diffuse,f.diffuse*flux/pl,pw);
            if (u.z>=cam.env.w) dw=mix(w,1.f,pw);
        }
    }
    return Direct{Response{diffuse,f.gloss*scale,pl},l,dist,star,ignore,last,w,dw,group};
}

float target(Direct d) {
    float y=lum(d.f.diffuse+d.f.gloss);
    return (trace_finite(y) && y>1e-6f) ? y : 1e-6f;
}

// A crossing can have two *identical* float distances but opposite normals.
// Metal may return either closest triangle after rebuilding the BVH. Enumerate
// that depth without committing a hit (which could prune the other candidate).
// The narrow ray interval limits traversal only: never merge distinct depths.
auto guide_hit(Pinhole scene,
        device const Object *objects, float3 eye, float3 d, bool temporal, uint mask, float tMin=0.f) {
    PinholeQuery test;
    test.assume_geometry_type(geometry_type::triangle);
    auto hit=visible_hit(test,ray(eye,d,tMin,INFINITY),scene,mask,.5f);
#if DEFORMING
    (void)objects; (void)temporal;
    return hit;
#else
    if (!temporal || hit.type==intersection_type::none) return hit;
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.force_opacity(forced_opacity::non_opaque);
    float delta=hit.distance*0x1p-18f;
    ray slab(eye,d,max(tMin,hit.distance-delta),hit.distance+delta);
    intersection_query<triangle_data,instancing> q(slab,scene.tree,mask,params);
    while (q.next()) {
        if (q.get_candidate_triangle_distance()!=hit.distance) continue;
        uint i=q.get_candidate_instance_id(), p=q.get_candidate_primitive_id();
        uint a=objects[i].label.x, b=objects[hit.instance_id].label.x;
        if (a>b || (a==b && p>=hit.primitive_id)) continue;
        if (has_alpha && !covered(ray_coverage(scene.coverage,slab),objects[i],p,
            q.get_candidate_triangle_barycentric_coord(),q.get_candidate_ray_direction(),.5f)) continue;
        hit.instance_id=i;
        hit.primitive_id=p;
        hit.triangle_barycentric_coord=q.get_candidate_triangle_barycentric_coord();
    }
    return hit;
#endif
}

// A reflection sees the common set and only its owner's private cards.
// A transmission keeps the incoming ray's visibility on both interfaces.
uint reflected_visibility(device const Object &o) {
    return 7u|(4u<<uint(o.closeY.w));
}
// The pinhole path has no Sobol/Fresnel lottery. Follow a smooth reflected
// ray, or Snell transmission through every interface including an exiting
// shell. In a flat mirror P + D*t is the exact virtual point. In a slab
// each segment contributes apparent thickness t/n. For curved surfaces the
// same endpoint in object space lets the temporal pass correct this seed.
struct VirtualGuide {
    float3 point;
    float distance;
    uint tag, object;
    float length;
};
VirtualGuide virtual_guide(Pinhole scene,device const Object *objects,
                           device const Vertex *vertices,device const uint *indices,
                           device const MapBank &bank,constant Camera &cam,uint instance,
                           Surface s,float3 p,float3 incoming,float pitch,float firstDistance) {
    VirtualGuide none={};
    device const Object &front=objects[instance];
    if ((has_holdout && is_holdout(front)) || cam.quality.y<2 || front.finish.w!=0 || (front.medium.w<=1 && any(front.emit.rgb>0)))
        return none;
    // A cylindrical front has no unique virtual mirror endpoint.
    if (has_fiber && s.strand.y!=0) return none;
    bool glass=front.medium.w>1 && front.lamp.w>.5f;
    bool wet=s.water>.25f;
    float rough=surface_coat(s,front)>.2f ? min(front.optic.y,s.rough) : s.rough;
    if (!glass && !wet && rough>=.42f) return none;
    float confidence=glass ? front.lamp.w : wet ? s.water : 1-.56f*smoothstep(.06f,.42f,rough);
    uint mask=1u;
    float3 d=incoming;
    float travel=0, medium=1, physical=0;
    uint key=glass ? 353u : wet ? 359u : 367u;
    [[unroll(1)]] for (uint i=1;i<min(8u,uint(cam.quality.y));++i) {
        device const Object &o=objects[instance];
        float3 n=wet && i==1 ? s.level : s.frame.n;
        if (o.medium.w>1 && o.lamp.w>.5f) {
            float eta=s.entering ? 1/o.medium.w : o.medium.w;
            float ci=saturate(dot(n,-d));
            DielectricBoundary boundary=dielectric_boundary(ci,eta);
            if (boundary.cos_t>0) {
                d=normalize(eta*d+(eta*ci-boundary.cos_t)*n);
                medium=s.entering ? o.medium.w : 1.f;
            } else {
                d=reflect(d,n);
                mask=reflected_visibility(o);
                key^=0x7f4a7c15u;
            }
            key=hash32(key^o.label.x^o.label.y);
        } else {
            d=reflect(d,n);
            mask=reflected_visibility(o);
        }
        p=ray_origin_err(p,dot(n,d)<0 ? -s.geometric : s.geometric,s.err);
        auto hit=guide_hit(scene,objects,p,d,true,mask);
        if (hit.type==intersection_type::none) {
            // At infinity only rotation matters. Reserve a distinct key and
            // keep the outgoing direction as the sky's correspondence.
            uint tag=(hash32(key^0xffffffffu)&0xffffffu) | (uint(255*confidence)<<24);
            return VirtualGuide{d,60000.f,tag,~0u,60000.f};
        }
        travel+=hit.distance/medium;
        physical+=hit.distance;
        p+=hit.distance*d;
        instance=hit.instance_id;
        device const Object &target=objects[instance];
        device const Vertex *mesh=vertices+target.span.x;
        device const uint *tri=indices+target.span.z+3*hit.primitive_id;
        float2 bc=hit.triangle_barycentric_coord;
        if (target.medium.w<=1 || target.lamp.w<=.5f) {
            float3 a=mesh[tri[0]].p, b=mesh[tri[1]].p, c=mesh[tri[2]].p;
#if DEFORMING
            if (target.span.y & kBsTwoPoses) {
                device const Vertex *end=mesh+(target.span.y & kBsCountMask);
                a=mix(a,float3(end[tri[0]].p),.5f);
                b=mix(b,float3(end[tri[1]].p),.5f);
                c=mix(c,float3(end[tri[2]].p),.5f);
            }
#endif
            uint identity=hash32(key^hash32(target.label.x)^target.label.y);
            uint tag=(identity&0xffffffu) | (uint(255*confidence)<<24);
            uint id=target.label.x | (glass ? 0x80000000u : 0u);
            return VirtualGuide{a+(b-a)*bc.x+(c-a)*bc.y,min(travel,59000.f),tag,id,physical};
        }
        float width=pitch*(firstDistance+travel);
        s=filtered_surface(target,mesh,tri,bank,bc,-d,.5f,width,cone_footprint(d,width),false);
    }
    return none;
}

// A-SVGF common-random-number pairs. One pinhole shadow probe per
// 3x3 stratum per stream. Evaluate next tick's reference now and replay
// the previous tick's choices on THIS geometry and light distribution.
// Both streams depend only on this packet, even on a cold seek.
// A pair shares a lattice offset and a per-object direction, not a
// screen-cell seed: the same point can land in a different cell mid-pan.
uint2 gradient_offset(uint tick) {
    uint key=hash32(tick^0x6192u);
    return uint2(key%3u,(key/3u)%3u);
}
uint2 gradient_pixel(uint2 cell,uint tick,uint2 size) {
    return min(size-1,3u*cell+gradient_offset(tick));
}
bool gradient_visible(Pinhole scene,float3 p,float3 l,float dist,int star) {
    PinholeQuery query;
    query.assume_geometry_type(geometry_type::triangle);
    query.accept_any_intersection(!has_alpha && star<0);
    auto hit=visible_hit(query,ray(p,l,0.f,star<0 ? before_light(dist) : INFINITY),scene,2u,.5f,star<0);
    if (star<0) return !confirm_any_hit(query,ray(p,l,0.f,before_light(dist)),scene,2u,.5f,hit);
    if (hit.type==intersection_type::triangle &&
        tri_hit_behind(scene.objects[hit.instance_id],scene.coverage.vertices,
                       scene.coverage.indices,hit.primitive_id,p,l,.5f))
        hit=forward_visible_hit(query,ray(p,l,0.f,INFINITY),scene,2u,.5f);
    return hit.type!=intersection_type::none && hit.instance_id==uint(star);
}
float direct_gradient(Pinhole scene,device const Object *objects,
                      device const MapBank &bank,constant Camera &cam,Dome env,device const float *cdf,
                      float3 p,float3 v,Lobes m,uint k) {
    float3 u=unit_net(owen_seed(k)).xyz;
    Direct a=proposal(objects,bank,cam,env,cdf,p,v,m,u,cam.quality.y==1);
    float y=0;
    if (a.f.pdf>0 && gradient_visible(scene,light_origin(m,p,a.dir),a.dir,a.distance,a.star))
        y=lum(a.f.diffuse+a.f.gloss);
    if (cam.tuning.w>0) {
        device const Object &sun=objects[uint(cam.tuning.w)-1];
        float3 l=cone_direction(-sun.z.xyz,1-sun.cone.x,u.xy);
        if (receives(m,l) && gradient_visible(scene,light_origin(m,p,l),l,INFINITY,-1)) {
            Response f=evaluate(m,v,l);
            y+=lum((f.diffuse+f.gloss)*sun.emit.rgb)*(2/(1+sun.cone.x));
        }
    }
    return y*cam.quality.w;
}
// Primary Air3D depth through Scene3D.pane (keeps anchor/normal/DI on the pane;
// 64 faces match pass_panes' 32-slab cap). Follows dominant reflection; stops when opaque.
float pane_air_depth(Pinhole scene,device const Object *objects,device const MapBank &bank,
                     float3 ro,float3 rd,float cosFwd,uint inst,float t,float pitch) {
    float walked=0.f, thru=1.f;
    uint mask=1u;
    [[unroll(1)]] for (uint i=0;i<64u && objects[inst].finish.w==-4.f;++i) {
        device const Object &po=objects[inst];
        float ci=-dot(rd,po.z.xyz), tMin=past_pane(t);
        if (ci>0.f) {
            PanePower pp=plate_response(po,saturate(ci));
            float clean=po.lamp.x>0.f ? pane_clean(po,bank,ro+rd*t,saturate(ci),(walked+t)*pitch) : 1.f;
            float T=peak(pp.tau)*clean, R=peak(pp.rho)*clean;
            if (R>T && R>max(0.f,1.f-T-R)) {
                ro=ray_origin(ro+rd*t,po.z.xyz); rd=reflect(rd,po.z.xyz);
                walked+=t; thru*=R; mask=7u; tMin=0.f;
            } else if ((thru*=T)<0.01f) break;
        }
        auto h=guide_hit(scene,objects,ro,rd,true,mask,tMin);
        if (h.type==intersection_type::none) return 60000.f;
        inst=h.instance_id; t=h.distance;
    }
    return clamp((walked+t)*cosFwd,0.f,65000.f);
}
// Independent per-pixel streams. The floor on the target preserves support
// across grazing horizons. W=sum(target)/(candidateCount*selectedTarget).
kernel void seed_di(PinholeTree tree [[buffer(0)]],device const Vertex *vertices [[buffer(1)]],
#if DEFORMING
    TieTable order [[buffer(14)]],
#endif
                    device const uint *indices [[buffer(2)]],device const Object *objects [[buffer(3)]],
                    constant Camera &cam [[buffer(4)]],device const MapBank &bank [[buffer(6)]],
                    device const float *cdf [[buffer(9)]],Dome env [[texture(6)]],
                    texture2d<float,access::write> samples [[texture(7)]],
                    texture2d<half,access::write> guides [[texture(8)]],
                    texture2d<float,access::write> anchor [[texture(9)]],
                    texture2d<half,access::write> center [[texture(10)]],
                    texture2d<float,access::write> endpoint [[texture(11)]],
                    texture2d<uint,access::write> signature [[texture(12)]],
                    Keys keys [[texture(13)]], Fast mask [[texture(14)]],
                    texture2d<float,access::write> hitDistance [[texture(15)]],
                    texture2d<float,access::write> reference [[texture(16)]],
                    texture2d<float,access::write> replay [[texture(17)]],
                    uint2 pixel [[thread_position_in_grid]]) {
    uint seed=hash32(pixel.y*center.get_width()+pixel.x+0x92c417u+uint(cam.temporal.x)*0x9e3779b9u);
    Lens lens=lens_at(cam,.5f);
    float2 size=float2(center.get_width(),center.get_height());
    float3 d=normalize(film_axis(lens,float2(pixel)+.5f,size));
    uint2 cell=pixel/3u;
    uint frame=uint(cam.temporal.x);
    bool predict=cam.temporal.y>0 && cam.temporal.w>=0 && all(pixel==gradient_pixel(cell,frame,uint2(size)));
    bool revisit=cam.temporal.y>0 && cam.temporal.w>=0 && all(pixel==gradient_pixel(cell,frame-1u,uint2(size)));
    Pinhole scene={tree,objects,{vertices,indices,&bank,seed}};
#if DEFORMING
    scene.order=order;
#endif
    auto hit=guide_hit(scene,objects,lens.eye,d,cam.temporal.y>0,1u);
    if (hit.type==intersection_type::none) {
        if (cam.temporal.y>0) {
            endpoint.write(float4(0),pixel);
            hitDistance.write(float4(0),pixel);
            if (predict) reference.write(float4(0),cell);
            if (revisit) replay.write(float4(0),cell);
            signature.write(uint4(0),pixel);
            anchor.write(float4(0),pixel);
            center.write(half4(0,0,0,60000),pixel);
        }
        if (cam.reuse.x>0) {
            samples.write(float4(0),pixel);
            guides.write(half4(0),pixel);
        }
        return;
    }
    device const Object &o=objects[hit.instance_id];
    device const Vertex *mesh=vertices+o.span.x;
    device const uint *tri=indices+o.span.z+3*hit.primitive_id;
    float2 bc=hit.triangle_barycentric_coord;
    float pitch=2*lens.slope*hit.distance/size.y;
    Surface surf=filtered_surface(o,mesh,tri,bank,bc,-d,.5f,pitch,camera_footprint(lens,d,pitch),true);
    if (cam.temporal.y>0) {
        // A pinhole hit at the pixel centre and middle of the shutter, not
        // the average of two unrelated surfaces across a silhouette.
        if (cam.temporal.w<0.f) {
            // Deforming symmetric merge: store exact (primitive_id, barycentrics)
            // as non-subnormal IEEE-754 floats; pack_merge_deform unpacks rigid hits.
            float prim=hit.primitive_id<(1u<<24) ? float(hit.primitive_id) : -1.f;
            anchor.write(float4(prim,bc.x,bc.y,float(hit.instance_id+1)),pixel);
        } else {
            float3 a=mesh[tri[0]].p, b=mesh[tri[1]].p, c=mesh[tri[2]].p;
#if DEFORMING
            if (o.span.y & kBsTwoPoses) {
                device const Vertex *end=mesh+(o.span.y & kBsCountMask);
                a=mix(a,float3(end[tri[0]].p),.5f);
                b=mix(b,float3(end[tri[1]].p),.5f);
                c=mix(c,float3(end[tri[2]].p),.5f);
            }
#endif
            anchor.write(float4(a+(b-a)*bc.x+(c-a)*bc.y,hit.instance_id+1),pixel);
        }
        VirtualGuide path=virtual_guide(scene,objects,vertices,indices,bank,cam,hit.instance_id,
                                        surf,lens.eye+d*hit.distance,d,2*lens.slope/size.y,hit.distance);
        endpoint.write(float4(path.point,path.distance),pixel);
        signature.write(uint4(path.tag,path.object,0,0),pixel);
        hitDistance.write(float4(path.length),pixel);
        float cosFwd=dot(d,lens.fwd), z=hit.distance*cosFwd;
        if (has_panes && has_volumetrics && o.finish.w==-4.f && cam.air.x+cam.air.y>0.f)
            z=pane_air_depth(scene,objects,bank,lens.eye,d,cosFwd,hit.instance_id,hit.distance,2*lens.slope/size.y);
        center.write(half4(float4(surf.frame.n,z)),pixel);
    }
    if (o.medium.w>1 || o.finish.w>0 || (has_holdout && is_holdout(o))) {
        if (predict) reference.write(float4(0),cell);
        if (revisit) replay.write(float4(0),cell);
        if (cam.reuse.x==0) return;
        samples.write(float4(0),pixel);
        guides.write(half4(0),pixel);
        return;
    }
    if (!predict && !revisit && cam.reuse.x==0) return;
    if (!has_fiber || surf.strand.y==0) {
        surf.frame=reframe(surf.frame,valid_reflection(surf.geometric,-d,surf.frame.n));
        if (has_maps && o.scatter.w>0)
            surf.coatFrame=reframe(surf.coatFrame,valid_reflection(surf.geometric,-d,surf.coatFrame.n));
        else surf.coatFrame=surf.frame;
    }
    Lobes m=finish(surf,o,-d,bank);
    float3 rawPos=hit.type==intersection_type::triangle ? triangle_hit_pos(o,mesh,tri,bc,.5f) : lens.eye+d*hit.distance;
    if (cam.grid.w>0 && m.ps>0) m.ps=mix(m.ps,1-m.pc,probe_weight(cam,rawPos,surf.frame.n));
    float3 pos=is_fiber(m) ? rawPos : ray_origin_err(rawPos,surf.geometric,surf.err);
    uint probeKey=hash32(o.label.x^o.label.y);
    uint current=hash32(frame^probeKey), previous=hash32((frame-1u)^probeKey);
    if (predict) reference.write(float4(direct_gradient(scene,objects,bank,cam,env,cdf,pos,-d,m,current)),cell);
    if (revisit) replay.write(float4(direct_gradient(scene,objects,bank,cam,env,cdf,pos,-d,m,previous)),cell);
    if (cam.reuse.x==0) return;
    float sum=0, chosen=1;
    float3 y=0;
    uint count=uint(cam.reuse.x);
    float4 low=unit_net((fast_key(mask,pixel,frame)<<24)|(owen_seed(seed)&0xffffffu));
    uint4 key=screen_key(keys,pixel,frame);
    [[unroll(1)]] for (uint i=0;i<count;++i) {
        uint k=seed+i*4u;
        float3 u=i ? float3(uniform01(k),uniform01(k+1u),uniform01(k+2u)) : low.zwx;
        // Clamp below 1 so non-power-of-two counts never round into the else branch at env.w == 1.
        u.z=min((i+u.z)/count,1.f-0x1p-24f);
        float w=target(proposal(objects,bank,cam,env,cdf,pos,-d,m,u,cam.quality.y==1));
        sum+=w;
        float pick=unit_net((key<<24)|(owen_seed(k)&0xffffffu))[i&3u];
        if (i==0 || (i>=4 ? uniform01(k+3u) : pick)*sum<w) { chosen=w; y=u; }
    }
    float denom=float(count)*chosen;
    float weight=(trace_finite(sum) && trace_finite(denom) && denom>0) ? sum/denom : 0.f;
    samples.write(float4(y,weight),pixel);
    guides.write(half4(float4(surf.frame.n,hit.distance)),pixel);
}

// A polished lobe is far narrower than an emitter cluster. Hand its
// central cone to the actual reflected ray. The identical partition on
// both estimators keeps a surface from collecting two images of the fire.
#if !BS_SURFACE_ONLY
float thermal_cone(Lobes m,float3 v,float3 l) {
    if (is_fiber(m)) return 0;
    float slope=min(m.alpha.x,m.alpha.y);
    if (m.coat>0) slope=min(slope,m.gloss);
    float sharp=1-smoothstep(.028f,.103f,slope);
    return sharp*smoothstep(.813f,.956f,dot(reflect(-v,m.frame.n),l));
}
// The emitter is a volume, not a point at the ignition. A sampling cell
// carries total power over its solid angle. The regular geometric visibility
// query keeps each intervening branch and both sides of a pane.
Response fire_sample(World scene,device const Object *objects,device const MapBank &bank,
                        constant Camera &cam,ThermalGrid hot,constant CryoSet &cold,device const CoalLight *lights,
                        float3 pos,float3 v,Lobes m,float3 u,float time,uint2 seed,bool last,
                        constant float4 *excl=nullptr,uint exclCount=0u,bool staticVol=false,uint countHint=0u,float shadowDens=1.f) {
    Response none={float3(0),float3(0),0};
    uint nCoal=countHint>0u ? countHint : coal_count(hot);
    CoalLight glow=coal_pick_ris(lights,nCoal,pos,u.x,hash32(seed.x^0x51f2b3c7u)^seed.y);
    if (peak(glow.power.xyz)<=0) return none;
    float3 offset=glow.center.xyz-pos;
    float radius2=glow.center.w;
    float3 axis=dot(offset,offset)>1e-20f ? normalize(offset) : float3(1,0,0);
    float3 a=basis_x(axis);
    float2 point=polar(u.z)*sqrt(radius2*u.y);
    offset+=point.x*a+point.y*cross(a,axis);
    float3 start=light_origin(m,pos,offset);
    offset+=pos-start;
    float d2=dot(offset,offset);
    if (d2<1e-10f) return none;
    float d=sqrt(d2);
    float3 l=offset/d;
    if (!receives(m,l)) return none;
    float3 filter=visibility(scene,objects,bank,start,l,d,time,fiber_exit(scene,objects,m,start,l,d,time,2u),0u,
        has_glass && has_filter && spatial_filter(cam) && winsorize(cam) && !has_dispersion && !has_photons && uint(cam.quality.y)>=4u);
    if (peak(filter)<=0) return none;
    float through=thermal_shadow_all(bank,hot,cam,start,l,d,time,uniform01(seed.x),excl,exclCount,staticVol,shadowDens);
    if (has_cryo) through*=exp(-cryo_tau(cold,start,l,d));
    float3 flux=filter*glow.power.xyz*through*transmittance(cam,start,l,d,seed)/(d2+radius2);
    Response f=evaluate(m,v,l);
    return Response{f.diffuse*flux,f.gloss*flux*(last ? 1.f : 1-thermal_cone(m,v,l)),0};
}

// Integrate equal-probability strata of the thermal CDF, including the
// axial column entries. Each selected finite disk still carries its own
// inverse PDF. A common random rotation preserves each marginal.
Response fire_incident(World scene,device const Object *objects,device const MapBank &bank,
                        constant Camera &cam,ThermalGrid hot,constant CryoSet &cold,device const CoalLight *lights,
                        float3 pos,float3 v,Lobes m,float3 u,float time,uint2 seed,bool last,uint strata,
                        constant float4 *excl=nullptr,uint exclCount=0u,bool staticVol=false,float shadowDens=1.f) {
    Response sum={float3(0),float3(0),0};
    uint count=max(strata,1u);
    [[unroll(1)]] for (uint j=0;j<count;++j) {
        float3 s=float3((u.x+float(j))/float(count),fract(u.yz+float(j)*float2(.618034f,.414214f)));
        Response f=fire_sample(scene,objects,bank,cam,hot,cold,lights,pos,v,m,s,time,seed+17u*j,last,excl,exclCount,staticVol,0u,shadowDens);
        sum.diffuse+=f.diffuse;
        sum.gloss+=f.gloss;
    }
    return Response{sum.diffuse/float(count),sum.gloss/float(count),0};
}

// Unbiased multi-plume importance sampling (Conty Estevez & Kulla 2018):
// weight each emitting plume by total_power / (dist2_to_active_box + r^2)
// and stratify all primary-hit strata across the combined plume CDF.
Response fire_incident_multi(World scene,device const Object *objects,device const MapBank &bank,
                             constant Camera &cam,device const PlumeTable *pt,uint pc,constant CryoSet &cold,
                             float3 pos,float3 v,Lobes m,float3 u,float time,uint2 seed,bool last,bool primary,
                             constant float4 *excl,uint exclCount) {
    Response sum={float3(0),float3(0),0};
    device const CoalLight *base=reinterpret_cast<device const CoalLight *>(bank.plumeEmbers);
    float cdf[kPlumeMax];
    uint idx[kPlumeMax];
    uint nAct=0u;
    float sumW=0.f;
    bool anyComb=false;
    for (uint pi=0u;pi<pc;++pi) {
        device const PlumeGpuDesc &pd=pt->slot[pi];
        if ((pd.meta.x & kPlumeFlagEmbers)==0u || pd.meta.z==0u) continue;
        float lScale=((uint(pd.mode.y)&32u)==0u) ? pd.ext.look4.y : 1.f;
        float power=base[pd.meta.y+pd.meta.z-1u].power.w;
        if (lScale!=1.f) power*=lScale;
        if (!(power>0.f)) continue;
        float3 bc=pd.activeCenter.w>0.5f ? pd.activeCenter.xyz : pd.center.xyz;
        float3 be=pd.activeCenter.w>0.5f ? pd.activeExtent.xyz : pd.extent.xyz;
        float3 dBox=max(abs(pos-bc)-be,float3(0.f));
        float r2=max(dot(be,be)*(1.f/3.f),1e-4f);
        float w=min(power/(dot(dBox,dBox)+r2),1e35f);
        float next=sumW+w;
        if (next>sumW) {
            idx[nAct]=pi;
            cdf[nAct]=next;
            sumW=next;
            ++nAct;
            if ((uint(pd.mode.y)&2048u)!=0u) anyComb=true;
        }
    }
    if (nAct==0u || !(sumW>0.f)) return sum;
    uint count=(anyComb && primary) ? 4u : 1u;
    [[unroll(1)]] for (uint j=0u;j<count;++j) {
        float uj=min((u.x+float(j))/float(count),0.99999994f);
        float target=uj*sumW;
        uint a=0u;
        while (a+1u<nAct && cdf[a]<=target) ++a;
        float prev=a>0u ? cdf[a-1u] : 0.f;
        float span=cdf[a]-prev;
        float uLocal=(span>1e-3f*sumW) ? clamp((target-prev)/span,0.f,0.99999994f)
                                       : uniform01(hash32(seed.x^0x85ebca6bu^(j*2654435761u)));
        uint pi=idx[a];
        device const PlumeGpuDesc &pd=pt->slot[pi];
        float3 s=float3(uLocal,fract(u.yz+float(j)*float2(.618034f,.414214f)));
        Response f=fire_sample(scene,objects,bank,cam,bank.plumeTex[pi*kPlumeTexPerSlot],cold,
                               base+pd.meta.y,pos,v,m,s,time,seed+17u*j,last,excl,exclCount,false,pd.meta.z);
        float lScale=((uint(pd.mode.y)&32u)==0u) ? pd.ext.look4.y : 1.f;
        float invPmf=sumW/span;
        if (lScale!=1.f) invPmf*=lScale;
        sum.diffuse+=f.diffuse*invPmf;
        sum.gloss+=f.gloss*invPmf;
    }
    return Response{sum.diffuse/float(count),sum.gloss/float(count),0};
}

#endif
// Behind a spatial filter a path keeps its light-sampling weight across clear glass, so the shadow
// ray it is weighed against has to cross that glass too.
bool clear_shadows(constant Camera &cam) {
    return has_glass && has_filter && spatial_filter(cam) && winsorize(cam) && !has_dispersion && !has_photons &&
           uint(cam.quality.y)>=4u;
}
Response direct_light(World scene,device const Object *objects,device const MapBank &bank,
                      constant Camera &cam,Dome env,device const float *cdf,float3 pos,float3 v,
                      Lobes m,float3 random,bool last,float time,uint2 p,uint seed,uint2 airKey,float depth,
                      texture2d<float,access::read> samples,texture2d<half,access::read> guides,
                      thread uint &outGroup,uint remBounces,uint freeCrossings,thread const MediumStack *startMedia
#if !BS_SURFACE_ONLY
                      ,ThermalGrid hot,constant CryoSet &cold,constant float4 *excl=nullptr,uint exclCount=0u,bool staticVol=false,float shadowDens=1.f
#endif
                      ) {
    Direct pick;
    float W=1;
    if (depth>0 && (runtime_features ? cam.reuse.x>0 : has_di)) {
        int2 extent=int2(samples.get_width(),samples.get_height());
        float sum=0,selected=1,count=0;
        float selfWeight=cam.reuse.x/max(1.f,cam.quality.x);
        // Read a frozen initial field, never a neighbour being updated.
        // Weight seeded reservoirs by their candidate count M against the M=1
        // fresh proposal (sharing the single self-reservoir across spp samples).
        [[unroll(1)]] for (uint i=0;i<=uint(cam.reuse.y)+1;++i) {
            float4 u=float4(random,1);
            float mWeight=1;
            if (i>0) {
                int2 q=int2(p);
                if (i>1) {
                    uint idx=hash32(seed+17*i)%168u;
                    if (idx>=84u) ++idx;
                    q+=int2(int(idx%13u)-6,int(idx/13u)-6);
                }
                if (any(q<0) || any(q>=extent)) continue;
                float4 g=float4(guides.read(uint2(q)));
                if (abs(g.w-depth)>.075f*depth || dot(g.xyz,m.frame.n)<.91f) continue;
                u=samples.read(uint2(q));
                if (!trace_finite(u.w) || u.w<=0) continue;
                mWeight=i==1 ? selfWeight : cam.reuse.x;
            }
            Direct candidate=proposal(objects,bank,cam,env,cdf,pos,v,m,u.xyz,last);
            float t=target(candidate), w=t*u.w*mWeight;
            sum+=w;
            count+=mWeight;
            if (i==0 || uniform01(seed+31*i)*sum<w) { pick=candidate; selected=t; }
        }
        float denom=count*selected;
        W=(trace_finite(sum) && trace_finite(denom) && denom>0) ? sum/denom : 0.f;
    } else pick=proposal(objects,bank,cam,env,cdf,pos,v,m,random,last);
    Response none={float3(0),float3(0),0};
    if (pick.f.pdf<=0) return none;
    pos=light_origin(m,pos,pick.dir);
    float3 bundle=1;
    float first=fiber_bundle_exit(scene,objects,m,pos,pick.dir,pick.distance,time,2u,bundle);
    bool skipped=false;
    float starDist=pick.distance;
    float3 filter=visibility_skipped(scene,objects,bank,pos,pick.dir,pick.distance,time,first,pick.ignore,
                                     clear_shadows(cam),has_stars ? pick.star : -1,skipped,starDist,
                                     pick.alone ? ~0u : remBounces,freeCrossings,startMedia);
    if (peak(filter)==0) return none;
    float corona=(has_stars && pick.star>=0) ? photosphere_T(objects[pick.star],cam,pos,pick.dir,starDist,airKey+4) : 1.f;
    // A BSDF continuation ray stops on an ignored shadow_group occluder or past the bounce budget.
    if ((has_shadow_groups || has_glass || has_panes || has_null_medium_tlas) && skipped && !pick.alone) {
        if (pick.diff_w>1e-12f) pick.f.diffuse/=pick.diff_w;
        if (pick.mis_w>1e-12f) pick.f.gloss/=pick.mis_w;
    }
#if !BS_SURFACE_ONLY
    if (has_thermal && !is_null_texture(hot))
        filter*=thermal_shadow_all(bank,hot,cam,pos,pick.dir,pick.distance,time,uniform01(airKey.x^0x13af7u),excl,exclCount,staticVol,shadowDens);
    if (has_cryo) filter*=exp(-cryo_tau(cold,pos,pick.dir,pick.distance));
#endif
    if (write_light_groups) outGroup=pick.group;
    float3 scale=filter*bundle*((W*corona)*transmittance(cam,pos,pick.dir,pick.distance,airKey));
    return Response{pick.f.diffuse*scale,pick.f.gloss*scale,pick.f.pdf};
}
