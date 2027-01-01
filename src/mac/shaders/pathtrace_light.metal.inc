float3 point_flux(device const Object &light,float3 outgoing,float distance2,device const MapBank &bank) {
    float cone=light.cone.y<0 ? 1.f : smoothstep(light.cone.y,light.cone.x,dot(outgoing,light.z.xyz));
    if (has_maps && light.lamp.y>0) cone*=point_ies_gain(light,outgoing,bank);
    return light.emit.rgb*(cone/(light.cone.z+distance2));
}

// The same projector function is evaluated on shadow samples, BSDF hits
// and in-scattering events. The image lives on the unit focal plane.
float3 emitted(device const Object &lamp, float3 p, float3 outgoing, device const MapBank &bank, float angular) {
    if (studio_backface(lamp, outgoing)) return 0;
    if (has_spot_lights && lamp.finish.w == 5) {
        float beam = spot_beam_gain(lamp, outgoing, bank, angular);
        return beam > 0 ? lamp.emit.rgb*beam : 0;
    }
    if (!has_soft_panels || (lamp.finish.w != 3 && lamp.finish.w != 7)) return lamp.emit.rgb;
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
        bool isPoint=lamp.finish.w==8;
        float3 point=isPoint ? lamp.origin.xyz : lamp.origin.xyz+(xy.x-.5f)*lamp.x.xyz+(xy.y-.5f)*lamp.y.xyz;
        float3 start=dot(point-p,n)>0 ? ray_origin(p,n) : ray_origin(p-thick*n,-n);
        float3 delta=point-start;
        float dd=dot(delta,delta);
        if (dd<=1e-9f) continue;
        float invDist=rsqrt(dd);
        float3 l=delta*invDist;
        float3 flux=isPoint ? point_flux(lamp,-l,dd,bank)
                            : emitted(lamp,point,-l,bank,width*invDist)*min(2*pi,abs(dot(lamp.z.xyz,l))*lamp.nx.w/dd);
        if (peak(flux)<=0) continue;
        sum+=visibility(scene,objects,bank,start,l,dd*invDist,time,0,lamp_ignore(lamp))*flux*lamp.lamp.x;
    }
    return sum*(.25f/pi);
}

// Connect a primary delta lobe only when its nearest actual reflected hit
// terminates on an emitter. Mask/time and the aperture law match continuation.
// Removing exactly this mass from the lottery avoids counting the lamp twice.
void pane_aperture(World scene,device const Object *objects,TieTable order,device const MapBank &bank,
                   float3 p,float3 mirror,float time,float pitch,float travel,
                   thread float3 &mass,thread float3 &light,AirSegment air) {
    PathHit h=first_hit(scene,objects,order,ray(p,mirror,0.f,INFINITY),7u,time);
    if (h.instance_id==~0u) return;
    device const Object &lamp=objects[h.instance_id];
    if (lamp.finish.w==4 || !(lamp.finish.w>0 ||
        (lamp.medium.w<=1 && !lamp.pbr.y && any(lamp.emit.rgb>0)))) return;
    float angle=pitch*(1+travel/max(h.distance,1e-6f));
    // This shortcut consumes the reflected branch. The incoming weight
    // covers the lens to the pane; trace only the outgoing lamp leg here.
    float tr=air_to(air,ray(p,mirror,0.f,INFINITY),h.distance);
    light+=mass*emitted(lamp,p+mirror*h.distance,-mirror,bank,angle)*lamp_specular_scale(lamp)*tr;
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

#if !BS_SURFACE_ONLY
inline bool ae_memo_eligible(constant AetherUni &au) {
    return au.micro.z > 0.f ||
           (int(au.mode.x + 0.5f) == 2 && (uint(au.mode.y) & (32u | 64u | 256u)) == 32u &&
            au.ext.look0.x > 0.5f);
}
#endif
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

float3 sky_radiance(constant Camera &cam, float3 dir);
float3 env_miss(texture2d<half,access::sample> image, device const float *cdf, constant Camera &cam, float3 d, float pdf);
inline float3 fog_horizon_sky(constant Camera &cam, texture2d<half,access::sample> env, device const float *cdf, float3 dir) {
    float3 hd=float3(dir.x,max(dir.y,0.f),dir.z);
    float hl=length(hd);
    hd=hl>1e-6f ? hd/hl : float3(0.f,1.f,0.f);
    float3 sky=sky_radiance(cam,hd);
    if (!has_dome || cam.env.w==0) return sky;
    if (dir.y<0.f && hl>1e-6f) {
        float sp=min(-dir.y*1.8f,0.36f);
        if (sp>=1e-4f) {
            // Smooth HDRI horizon azimuthally below y=0 so cloud edges do not extrude as vertical curtains.
            const float wt[5]={0.06f,0.24f,0.40f,0.24f,0.06f};
            float step=sp*0.5f;
            float3 acc=float3(0.f);
            for (int i=0;i<5;++i) {
                float a=float(i-2)*step, ca=cos(a), sa=sin(a);
                float3 rd=float3(hd.x*ca-hd.z*sa,0.f,hd.x*sa+hd.z*ca);
                acc+=wt[i]*env_miss(env,cdf,cam,rd,0.f);
            }
            return sky+acc;
        }
    }
    return sky+env_miss(env,cdf,cam,hd,0.f);
}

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
                thread float *transmission = nullptr,
                constant TraceExtra *fogExtra = nullptr,float fogDist = 0.f,float fogOp = 0.f,
                texture2d<half,access::sample> env = {},device const float *cdf = nullptr,
                thread float *volTr = nullptr,AirSegment eyeAir = {},thread AirSegment *lastAir = nullptr,
                bool deferAir = false) {
    float walked=0;
    bool exterior=true;
    [[unroll(1)]] for (uint i=0;i<32;++i) {
        float end=hit.instance_id==~0u ? INFINITY : hit.distance;
        AirSegment air=eyeAir;
        // Each exterior leg gets the same distance cap as pane_aperture
        // and an explicit split. Glass chords pay only the pane's own Beer.
        if (i) air.reach=cam.air.w;
        if (!exterior) air.extra=nullptr;
        if (i && air.extra) air.key.x=hash32(eyeAir.key.x+i);
        float3 before=volume;
        if (has_local_light && fields.y>0 && (!depth || (depth==1 && pdf==0))) {
            float u=nested(net.c,seed+0x391b31u+i*7177u,s).x;
            float sb=(fogExtra && fogExtra->fog0.x>0.f) ? fogExtra->fog3.y : 0.f;
            float3 sh=sb>0.f ? fog_horizon_sky(cam,env,cdf,r.direction) : float3(0.f);
#if !BS_SURFACE_ONLY
            mist_segment(objects,fields,r,end,time,u,weight,volume,aether.excl,uint(aether.gndRad.w),
                         fogExtra,uint(cam.limits.y),fogDist+walked,fogOp,sh,sb,air);
#else
            mist_segment(objects,fields,r,end,time,u,weight,volume,nullptr,0u,
                         fogExtra,uint(cam.limits.y),fogDist+walked,fogOp,sh,sb,air);
#endif
        }
        bool atPane = hit.instance_id!=~0u && objects[hit.instance_id].finish.w==-4.f;
#if !BS_SURFACE_ONLY
        bool thermal = has_thermal && !is_null_texture(hot);
        bool scatter = !depth || pdf==0 || any(mirrorShare>0);
        CryoRay q = {};
        if (has_cryo && scatter) q=cryo_ray(cold,r,end,pitch,width+walked*pitch);
        if (thermal || q.mask) {
            float preVol = (volTr && !depth) ? lum(weight) : 0.f;
            float u=nested(net.c,seed+0x882du+i*5963u,s).w;
            uint vseed = seed ^ (s * 0x85ebca6bu) ^ (i * 0x27d4eb2fu) ^ 0x517cc1b7u;
            // A whole-steam memo cannot represent the order or attenuated
            // sources along a cold chord. Misses still take the original path.
            if (!air.extra && !q.mask && !depth && !i && memo!=nullptr && volHit!=nullptr && (uint(aether.mode.y)&64u)==0u && plume_count(bank)<=1u && ae_memo_eligible(aether) && !atPane) {
                float2 chord;
                if (plume_count(bank) == 1u) {
                    device const PlumeGpuDesc &pd0 = plume_table(bank)->slot[0];
                    chord = pd0.activeCenter.w > 0.5f
                        ? ae_box_chord(pd0.center.xyz, pd0.extent.xyz, r.origin, r.direction, INFINITY)
                        : float2(0.f);
                } else {
                    chord = air_chord(cam, r.origin, r.direction, INFINITY);
                }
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
                if (has_thermal && plume_count(bank) > 1u)
                    thermal_segment_multi(scene,objects,bank,q,hot,soot,sootDir,aether,cam,r,end,time,u,vseed,
                                          weight,volume,pitch,(!depth && !i) ? volHit : nullptr,mx.lut,depth>0u,air);
                else
                    thermal_segment(scene,objects,bank,q,hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,cam,r,end,time,u,vseed,
                                    weight,volume,mx,pitch,(!depth && !i) ? volHit : nullptr,depth>0u,air);
            } else if (any(mirrorShare>0)) {
                float3 reflected=0;
                thermal_segment(scene,objects,bank,q,hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,cam,r,end,time,u,vseed,
                                weight,reflected,mx,pitch,nullptr,true);
                volume+=mirrorShare*reflected;
            } else weight*=thermal_shadow_all(bank,hot,cam,r.origin,r.direction,end,time,u,nullptr,0u,false,aether.ext.look1.w);
            if (preVol > 1.e-8f) { float postVol = lum(weight); if (postVol < preVol) *volTr *= saturate(postVol / preVol); }
        }
        if (has_cryo && !scatter) weight*=exp(-cryo_tau(cold,r.origin,r.direction,end));
#endif
        // Pane highlights share the glossy accumulator. Capture only
        // emission and in-scattering earned on this camera segment.
        if (write_volume && eyeVolume && mask==1u) *eyeVolume+=volume-before;
        // Sources above used their own distances. Only continuing light
        // crosses the entire segment to this pane, surface or sky.
        if (lastAir && !atPane) {
            // Keep the final leg for volume events and the remaining
            // distance across null boundaries after the ray is rewound.
            *lastAir=air;
            lastAir->start=walked;
        }
        if (air.extra && (atPane || !deferAir)) weight*=air_to(air,r,end);
        if (write_primary && !i && transmission)
            *transmission=air.extra ? lum(weight) : *transmission*lum(weight);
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
        exterior=false;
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
            if (!depth && !(fogExtra && fogExtra->fog0.x>0.f)) {
                float3 light=0;
                AirSegment reflected=eyeAir;
                reflected.reach=cam.air.w;
                reflected.key.x=hash32(air.key.x+1u);
                pane_aperture(scene,objects,order,bank,ray_origin(p,n),mirror,time,pitch,walked,front,light,reflected);
                pane_aperture(scene,objects,order,bank,ray_origin(back,n),mirror,time,pitch,walked+2*leg*inv,ghost,light,reflected);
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
                    exterior=true;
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
                    exterior=true;
                    if (second) walked+=2*leg*inv;
                    mask=7u;
                    pdf=0;
                } else if (pick<a+b+c || t==0) {
                    weight*=pass*(sum/max(c,1e-20f));
                    r.origin=ray_origin(rear,-n);
                    walked+=leg*inv;
                    exterior=true;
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
            exterior=reflectHere==entry;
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
float3 sky_radiance(constant Camera &cam, float3 dir) {
    return cam.sky.rgb+cam.dome.rgb*pow(saturate(dir.y),cam.dome.w);
}
float3 distant_disk(device const Object *objects, uint count, float3 dir, float pdf, uint explicitSun,
                    bool skipCaustic = false, thread LightGroups *lg = nullptr, float3 lgScale = float3(0)) {
    if (!has_dir_lights) return float3(0.f);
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
        float3 part=sun.emit.rgb*(balance/(pi*oneMinusC*(1+c)));
        sky+=part;
        lg_add(lg,object_light_group(sun),lgScale*part);
    }
    return sky;
}
