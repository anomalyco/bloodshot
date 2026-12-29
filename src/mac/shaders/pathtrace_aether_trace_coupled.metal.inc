// -------- Coupled paths (flag 64) --------
// Lane B boundary: unassociated coefficients, world units. r is the
// scattering medium before albedo; a includes absorbers. The majorant
// bounds a, including both shutter endpoints and the interpolation halo.
inline float2 ae_sample_density(ThermalGrid map,float3 uv,float time) {
    return thermal_at(map,uv,time).ra;
}

struct AeBrickRay {
    int3 size, cell, step;
    float3 next, delta;
};
inline AeBrickRay ae_bricks(ThermalGrid maj,constant Camera &cam,float3 p,float3 d,float start) {
    int3 n=int3(maj.get_width(),maj.get_height(),maj.get_depth());
    float3 u=grid_uv(cam,p+d*start)*float3(n);
    int3 cell=clamp(int3(floor(u)),int3(0),n-1);
    int3 step=select(int3(-1),int3(1),d>=0);
    float3 size=(2*cam.extent.xyz)/float3(n);
    float3 face=(float3(cell)+select(float3(0),float3(1),d>=0))*size+cam.aerosol.xyz-cam.extent.xyz;
    float3 next=select((face-p)/d,float3(INFINITY),abs(d)<1e-24f);
    return AeBrickRay{n,cell,step,next,abs(size/d)};
}
inline float ae_brick_end(thread const AeBrickRay &b,float end) {
    return min(end,min(b.next.x,min(b.next.y,b.next.z)));
}
inline bool ae_advance(thread AeBrickRay &b,float t) {
    bool3 hit=b.next<=t;
    b.cell+=select(int3(0),b.step,hit);
    b.next=select(b.next,b.next+b.delta,hit);
    return all(b.cell>=0) && all(b.cell<b.size);
}

// Along a ray the trilinear density is cubic between adjacent texel
// centers. Split there and use two-point Gauss integration for exact Beer
// depth in every ordered segment, including partial intervals.
inline float ae_knot(float3 uv,float3 cells,float3 rate) {
    float3 a=sign(rate)*(uv*cells-.5f);
    float3 step=select(float3(INFINITY),1/abs(rate),abs(rate)>1.e-20f);
    float3 end=(1-fract(a))*step;
    return min(end.x,min(end.y,end.z));
}
inline float2 ae_average(ThermalGrid map,float3 a,float3 b,float time) {
    float2 l=ae_sample_density(map,mix(a,b,.2113248654f),time);
    float2 r=ae_sample_density(map,mix(a,b,.7886751346f),time);
    return .5f*(l+r);
}

// Ratio and delta tracking use the same DDA. No step or null-event budget:
// each outer iteration crosses a face, even for a grazing edge or corner.
// Work in brick-relative optical depth so long camera distances don't eat
// small free flights. A ratio product terminates only at exactly zero.
inline float ae_track(ThermalGrid map,ThermalGrid maj,constant Camera &cam,
                      float3 p,float3 d,float end,float time,thread uint &rng,
                      bool collision,thread float &hit,float unit) {
    float2 range=air_chord(cam,p,d,end);
    if (range.y<=range.x) return collision ? -1.f : 1.f;
    AeBrickRay b=ae_bricks(maj,cam,p,d,range.x);
    float T=1, t=range.x;
    while (t<range.y) {
        float stop=ae_brick_end(b,range.y);
        float2 bounds=unit*float2(maj.read(uint3(b.cell)).xy);
        // Residual ratio tracking: analytically factor the cell minimum
        // out of every shadow. A uniform medium needs no random extinction.
        float lower=collision ? 0.f : bounds.y;
        float m=bounds.x-lower;
        // Dense spray next to a dry ray makes a brick bound orders of
        // magnitude larger than the local rate. Invert optical depth in
        // these bricks instead of sampling millions of null collisions.
        // Exponential flights are memoryless at the next brick boundary.
        if (unit>1 && m*(stop-t)>12.f) {
            float3 cells=float3(map.get_width(),map.get_height(),map.get_depth()/2);
            float3 du=d/(2*cam.extent.xyz);
            float flight=collision ? -log((float(ae_rng(rng)>>9)+.5f)*0x1p-23f) : INFINITY;
            float s=t;
            while (s<stop) {
                float3 uv=grid_uv(cam,p+s*d);
                float knot=ae_knot(uv,cells,du*cells);
                float next=min(stop,s+max(knot,max(1.e-7f,s*2.e-7f)));
                float h=next-s;
                float depth=h*ae_average(map,uv,uv+h*du,time).y;
                if (flight<depth) {
                    float lo=0,hi=h;
                    for (int j=0;j<17;j++) {
                        float mid=.5f*(lo+hi);
                        if (mid*ae_average(map,uv,uv+mid*du,time).y<flight) lo=mid;
                        else hi=mid;
                    }
                    hit=s+.5f*(lo+hi);
                    return 1; // D3 is droplet extinction only. Omega is applied at the hit.
                }
                if (!collision) {
                    T*=exp(-depth);
                    if (T==0) return 0;
                }
                flight-=depth;
                s=next;
            }
        } else if (stop>t) {
            // This branch samples the residual only. The exact dense
            // integral above has already included the minimum.
            if (lower>0) T*=exp(-lower*(stop-t));
            float tau=0;
            while (m>0) {
                tau-=log((float(ae_rng(rng)>>9)+.5f)*0x1p-23f);
                if (tau>=(stop-t)*m) break;
                float s=t+tau/m;
                float2 rho=ae_sample_density(map,grid_uv(cam,p+d*s),time);
                if (collision) {
                    if (ae_u01(rng)*m<rho.y) { hit=s; return rho.x/rho.y; }
                } else {
                    T*=clamp(1-(rho.y-lower)/m,0.f,1.f);
                    if (T==0) return 0;
                }
            }
        }
        if (stop>=range.y || !ae_advance(b,stop)) break;
        t=max(t,stop);
    }
    return collision ? -1.f : T;
}

float3 sky_radiance(constant Camera &,float3);
float2 env_uv(float3,constant Camera &);
float3 env_L(AeDome,constant Camera &,float2);
float3 emitted(device const Object &,float3,float3,device const MapBank &,float);
float3 cone_direction(float3,float,float2);
float cap_area(float,float);
float3 stellar_flux(device const Object &,float3,float3);

inline float ae_other_tau(device const Object *obj,AetherUni au,CryoRay q,float3 p,float3 d,float end,float time) {
    float tau=ae_ex_tau(obj,au,p,d,end,time);
    if (has_cryo && q.set!=nullptr) tau+=cryo_tau(*q.set,p,d,end);
    return tau;
}
inline float3 ae_connection(World scene,device const Object *obj,device const MapBank &bank,
                            ThermalGrid map,ThermalGrid maj,constant Camera &cam,AetherUni au,CryoRay q,
                            float3 p,float3 d,float dist,float time,uint ignore,thread uint &rng) {
    float hit;
    float tr=ae_track(map,maj,cam,p,d,dist,time,rng,false,hit,ae_density_unit(au));
    if (!tr) return 0;
    tr*=exp(-ae_other_tau(obj,au,q,p,d,dist,time));
    return tr*visibility(scene,obj,bank,p,d,dist,time,0,ignore,false);
}

float3 ae_cold_column(World scene,device const Object *obj,device const MapBank &bank,constant Camera &cam,
                      constant CryoSet &set,ThermalGrid map,AetherUni au,float3 p,float3 rd,float time,float g) {
    float3 L=0;
    constexpr uint count=8;
    for (uint i=0;i<min(uint(au.micro.x),4u);++i) {
        AeExhaust e=ae_pose(obj[uint(au.pt0Pos[i])],time);
        for (uint j=0;j<count;++j) {
            float3 u=float3((float(j)+.5f)/count,fract(.618034f*(j+.5f)),fract(.414214f*j));
            float3 x; float invPdf;
            float3 E=ae_column_sample(e,u,x,invPdf)/float(count);
            float3 v=x-p;
            float dist=length(v);
            if (dist<=0) continue;
            float3 d=v/dist;
            float tr=thermal_shadow(map,cam,p,d,dist,time,.5f,nullptr,0u,false,au.ext.look1.w)*exp(-ae_ex_tau(obj,au,p,d,dist,time));
            if (tr<=0) continue;
            E*=visibility(scene,obj,bank,p,d,dist,time,0,0,false);
            L+=E*(tr*cryo_phase(dot(rd,d),g,cryo_tau(set,p,d,dist))/(dist*dist));
        }
    }
    return L;
}

// One conditional sample of each active lamp, including disks, stars,
// projected and windowed panels. No selection PDF or proxy-light ranking.
inline float3 ae_reference_nee(World scene,device const Object *obj,device const MapBank &bank,AeDome env,
                              ThermalGrid map,ThermalGrid maj,constant Camera &cam,AetherUni au,CryoRay q,
                              float3 p,float3 rd,float time,float3 lobes,thread uint &rng) {
    float3 L=0;
    for (uint j=0;j<uint(cam.limits.y);++j) {
        device const Object &light=obj[j];
        if (light.lamp.x<=0) continue;
        float3 E,d; float dist;
        uint ignore=0;
        float2 u=float2(ae_u01(rng),ae_u01(rng));
        if (light.finish.w==6) {
            d=cone_direction(-light.z.xyz,1-light.cone.x,u);
            E=light.emit.rgb*(2/(1+light.cone.x));
            dist=INFINITY;
        } else if (light.finish.w==4) {
            float3 v=light.origin.xyz-p;
            float d2=dot(v,v), r2=light.x.x*light.x.x;
            if (d2<=r2) continue;
            float area=cap_area(r2,d2);
            d=cone_direction(normalize(v),area/(2*pi),u);
            float z=dot(d,v);
            dist=z-sqrt(max(0.f,z*z-d2+r2));
            E=area*stellar_flux(light,normalize(d*dist-v),d);
        } else {
            float3 x=light.origin.xyz;
            if (light.finish.w!=8) x+=light.x.xyz*(u.x-.5f)+light.y.xyz*(u.y-.5f);
            float3 v=x-p;
            float d2=dot(v,v);
            if (d2<=0) continue;
            dist=sqrt(d2); d=v/dist;
            if (light.finish.w==8) {
                E=point_flux(light,-d,d2,bank);
                ignore=uint(light.cone.w);
            } else {
                E=emitted(light,x,-d,bank,0)*(abs(dot(d,light.z.xyz))*light.nx.w/d2);
                ignore=lamp_ignore(light);
            }
        }
        E*=light.lamp.x*ae_dual_hg(dot(rd,d),lobes);
        if (peak(E)>0) L+=E*ae_connection(scene,obj,bank,map,maj,cam,au,q,p,d,dist,time,ignore,rng);
    }
    // Hybrid gets the uniform sky and the environment's angular mean
    // from the Marshak boundary. R3 samples the full dome at each hit.
    bool image=int(au.mode.x)==3 && has_dome && cam.env.w>0;
    if (image || peak(cam.dome.rgb)>0 || (int(au.mode.x)==3 && peak(cam.sky.rgb)>0)) {
        float3 d=ae_sample_phase(rd,lobes,rng);
        float3 sky=int(au.mode.x)==4 ? cam.dome.rgb*pow(saturate(d.y),cam.dome.w) : sky_radiance(cam,d);
        if (image) sky+=env_L(env,cam,env_uv(d,cam));
        L+=sky*ae_connection(scene,obj,bank,map,maj,cam,au,q,p,d,INFINITY,time,0,rng);
    }
    for (uint i=0;i<min(uint(au.micro.x),4u);++i) {
        AeExhaust e=ae_pose(obj[uint(au.pt0Pos[i])],time);
        // Balance profile-weighted volume samples against a phase ray, uniform along the
        // clipped emitter chord. This cancels the 1/r^2 variance singularity
        // when an event falls in or very near the luminous material.
        constexpr int strata=3;
        for (int j=0;j<=strata;++j) {
            float3 d;
            float dist, chord;
            if (j<strata) {
                float3 u=float3((float(j)+ae_u01(rng))/strata,ae_u01(rng),ae_u01(rng));
                float3 x; float invPdf;
                ae_column_sample(e,u,x,invPdf);
                float3 v=x-p;
                dist=length(v);
                if (dist<=0) continue;
                d=v/dist;
                float2 c=ae_ex_span(e,p,d,INFINITY);
                chord=c.y-c.x;
            } else {
                d=ae_sample_phase(rd,lobes,rng);
                float2 c=ae_ex_span(e,p,d,INFINITY);
                chord=c.y-c.x;
                dist=mix(c.x,c.y,ae_u01(rng));
            }
            if (chord<=0) continue;
            float3 x=p+dist*d;
            float3 rel=x-e.origin;
            float z=dot(rel,e.axis), R=ae_radius(e,z/e.len);
            float3 u=(rel-z*e.axis)/R;
            float rim=saturate(1-dot(u,u));
            float phase=ae_dual_hg(dot(rd,d),lobes);
            float pdf=float(strata)*(e.speed>0 ? 1.f : 3*rim*rim)*dist*dist/(pi*R*R*e.len)+phase/chord;
            float3 E=ae_ex_at(e,x).rgb*(phase/pdf);
            L+=E*ae_connection(scene,obj,bank,map,maj,cam,au,q,p,d,dist,time,0,rng);
        }
    }
    return L;
}

// Order textures store power and incoming first moment in separate Z
// bands, each with one or two shutter layers. Ordinary lamps and exhaust
// use separate bands so adding even a very bright lamp cannot steer the
// exhaust phase. Only their scalar residuals are added for diffusion.
// Evaluate each shutter endpoint's phase before interpolation: fading a
// light scales its energy without broadening the angular distribution.
inline float4 ae_layer(ThermalGrid grid,float3 uv,uint plane,uint count) {
    constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::linear);
    float h=.5f*float(count)/float(grid.get_depth());
    uv.z=(clamp(uv.z,h,1-h)+float(plane))/float(count);
    return float4(grid.sample(s,uv,level(0.f)));
}
inline float3 ae_order(ThermalGrid grid,float3 uv,float3 d,float time,float3 lobes,uint layers,uint groups,
                       uint start=0,uint count=2) {
    float3 sum=0;
    for (uint j=start;j<min(groups,start+count);++j) {
        float3 power=0;
        float occupancy=0;
        for (uint t=0;t<layers;++t) {
            uint plane=2*j*layers+t;
            float4 f=ae_layer(grid,uv,plane,2*layers*groups);
            if (f.a<=0) continue;
            float3 m=ae_layer(grid,uv,plane+layers,2*layers*groups).rgb;
            float w=layers==1 ? 1.f : t==0 ? 1-time : time;
            power+=f.rgb*(w*ae_angular(d,m/f.a,lobes));
            occupancy+=w*f.a;
        }
        if (occupancy>0) sum+=power/occupancy;
    }
    return sum;
}
// Separate Beer integrals: direct emission and early collisions use the
// full extinction. The fourth-order flight and isotropic tail use the
// delta-reduced extinction. No early order is also a diffusion source.
inline void ae_sources(AeMaps m,ThermalGrid phi,AetherUni au,float3 uv,float3 d,float time,float3 lobes,
                       float forward,float medium,bool eye,thread float3 &early,thread float3 &tail,
                       thread float3 &beam,thread float3 &first) {
    uint layers=uint(au.pt1Flux.y), groups=uint(au.pt1Flux.z);
    // Never renormalize a trilinear light footprint into a black cell:
    // even a very thin absorbing wall must separate the two hemispheres.
    uint3 n=uint3(phi.get_width(),phi.get_height(),phi.get_depth()/layers);
    uint3 cell=min(uint3(uv*float3(n)),n-1);
    bool open=phi.read(cell).a>0;
    bool close=layers>1 && phi.read(cell+uint3(0,0,n.z)).a>0;
    if (!open && !close) return;
    if (!open || !close) time=open ? 0.f : 1.f;
    bool packets=(uint(au.mode.y)&256u) && au.micro.x>0;
    // The packet cache has two representations of the same collisions.
    // Primary rays see the phase projection. Indirect paths see
    // the zeroth and first moments. Add only one of them for a given ray.
    bool project=packets && eye;
    float3 low=int(au.mode.x)==4 ? float3(0) : ae_order(m.ao,uv,d,time,lobes,layers,groups,project ? 1u : 0u);
    if (project) {
        float4 v=ae_layer(m.ac,uv,0,2*groups*layers);
        if (layers>1) v=mix(v,ae_layer(m.ac,uv,1,2*groups*layers),time);
        if (v.w>0) beam=v.rgb*(medium*au.pt1Flux.x/v.w);
        first=ae_order(m.ao,uv,d,time,lobes,layers,groups,0,1)*(medium*au.pt1Flux.x);
    }
    low+=ae_order(m.bo,uv,d,time,lobes,layers,groups,project ? 1u : 0u)
        +ae_order(m.ac,uv,d,time,lobes,layers,groups,packets ? 1u : 0u);
    float3 high=ae_order(m.bc,uv,d,time,lobes,layers,groups,packets ? 1u : 0u);
    float4 f=ae_layer(phi,uv,0,layers);
    if (layers>1) f=mix(f,ae_layer(phi,uv,1,layers),time);
    if (f.a>0) high+=(au.albedo.rgb-forward)*f.rgb/(4*pi*f.a);
    early=low*(medium*au.pt1Flux.x);
    tail=high*(medium*au.pt1Flux.x);
}

// The primary unscattered solution is integrated separately. Track the
// first real collision to estimate the scattering source only. Later free
// flights terminate at escape; their light connections were sampled by NEE.
inline float3 ae_reference(World scene,device const Object *obj,device const MapBank &bank,AeDome env,
                           ThermalGrid map,ThermalGrid maj,constant Camera &cam,AetherUni au,CryoRay q,
                           ray r,float end,float time,thread uint &rng,
                           thread bool &escape) {
    float3 p=r.origin,d=r.direction,L=0,weight=1,lobes=ae_lobes(au);
    escape=true;
    for (int b=0;b<int(au.mode.z);++b) {
        float t;
        float ratio=ae_track(map,maj,cam,p,d,end,time,rng,true,t,ae_density_unit(au));
        if (ratio<0) break;
        escape=false;
        if (ratio==0 || peak(au.albedo.rgb)==0) break;
        if (b) weight*=visibility(scene,obj,bank,p,d,t,time,0,0,false);
        weight*=ratio*exp(-ae_other_tau(obj,au,q,p,d,t,time));
        if (peak(weight)<=0) break;
        p+=t*d;
        float3 E=ae_reference_nee(scene,obj,bank,env,map,maj,cam,au,q,p,d,time,lobes,rng);
        L+=weight*au.albedo.rgb*E;
        // Hybrid replaces just the first directional order with NEE.
        if (int(au.mode.x)==4) break;
        weight*=au.albedo.rgb;
        if (b>=4) {
            // Keep surviving throughput bounded. Capping p at .95 in a
            // .998-albedo cloud made rare long paths grow exponentially.
            float survive=clamp(peak(weight),.05f,1.f);
            if (ae_u01(rng)>=survive) break;
            weight/=survive;
        }
        d=ae_sample_phase(d,lobes,rng);
        end=INFINITY;
    }
    return L;
}

inline float ae_integral(float h,float sigma,thread float &T) {
    float tau=h*sigma, tr=exp(-tau);
    float w=T*(tau<.001f ? h*(1-.5f*tau+tau*tau/6) : (1-tr)/sigma);
    T*=tr;
    return w;
}

// Partition at every field boundary, including the cone caps above the gas
// domain. Empty bricks can skip density work, never a cold or plasma chord.
inline void ae_coupled_segment(World scene,device const Object *obj,device const MapBank &bank,CryoRay q,
                               ThermalGrid map,ThermalGrid soot,ThermalGrid dir,ThermalGrid maj,
                               ThermalGrid phi,AeMaps mx,AetherUni au,constant Camera &cam,
                               ray r,float end,float time,float u,uint seed,thread float3 &power,
                               thread float3 &radiance,thread float4 *volHit) {
    float2 gas=air_chord(cam,r.origin,r.direction,end);
    bool cold=has_cryo && q.mask, steam=gas.y>gas.x;
    float t=steam ? gas.x : end, finish=gas.y;
    if (cold) { t=min(t,q.span.x); finish=max(finish,q.span.y); }
    float2 support[4];
    uint mask=0;
    for (uint i=0;i<min(uint(au.micro.x),4u);++i) {
        AeExhaust e=ae_pose(obj[uint(au.pt0Pos[i])],time);
        float2 span=ae_ex_span(e,r.origin,r.direction,end);
        support[i]=span;
        if (span.y<=span.x) continue;
        t=min(t,span.x); finish=max(finish,span.y);
        mask|=1u<<i;
    }
    if (t>=finish) return;
    int mode=int(au.mode.x);
    uint rng=hash32(seed^as_type<uint>(u))|1u;
    if (steam && (mode==3 || mode==4)) {
        bool escape;
        radiance+=power*ae_reference(scene,obj,bank,mx.env,map,maj,cam,au,q,r,end,time,rng,escape);
        // Without other media a delta track also estimates transmission.
        if (mode==3 && !mask && !cold) { if (!escape) power=0; return; }
    }

    float3 cells=float3(map.get_width(),map.get_height(),map.get_depth()/2);
    float3 du=r.direction/(2*cam.extent.xyz);
    AeBrickRay b=ae_bricks(maj,cam,r.origin,r.direction,gas.x);
    float3 L=0, lobes=ae_lobes(au);
    float T=1, tailT=1, guide=0, moment=0, forward=ae_forward(au);
    bool project=volHit!=nullptr && (uint(au.mode.y)&256u) && au.micro.x>0 && (mode==4 || mode==5);
    float straight=ae_spike(lobes)*(1-lobes.z)*au.albedo.x;
    float beamT=1;
    CryoLight cache={};
    while (t<finish && tailT>0) {
        bool inGas=steam && t>=gas.x && t<gas.y;
        bool inCold=cold && t>=q.span.x && t<q.span.y;
        bool occupied=inGas && maj.read(uint3(b.cell)).x>0;
        float boundary=inGas ? ae_brick_end(b,gas.y) : finish;
        float stop=steam && t<gas.x ? gas.x : boundary;
        if (cold && t<q.span.y) stop=min(stop,inCold ? q.span.y : q.span.x);
        float ds=INFINITY;
        uint active=0;
        for (uint bits=mask;bits;bits&=bits-1) {
            uint k=ctz(bits);
            float2 c=support[k];
            if (t<c.x) { stop=min(stop,c.x); continue; }
            if (t>=c.y) continue;
            active|=1u<<k;
            stop=min(stop,c.y);
            AeExhaust e=ae_pose(obj[uint(au.pt0Pos[k])],time);
            float cycles=e.cells*(c.y-c.x)*abs(dot(e.axis,r.direction))/e.len;
            ds=min(ds,(c.y-c.x)/((e.speed>0 ? 28 : 16)+6*cycles));
        }
        if (occupied || active || inCold) {
            while (t<stop && tailT>0) {
                float h=inCold ? cryo_step(q,r.origin+t*r.direction,q.width+t*q.pitch,min(ds,stop-t)) : ds;
                float3 start=grid_uv(cam,r.origin+t*r.direction);
                if (occupied) h=min(h,ae_knot(start,cells,du*cells));
                float next=min(stop,t+max(h,max(1.e-7f,t*2.e-7f)));
                h=next-t;
                float mid=t+.5f*h;
                float3 wp=r.origin+mid*r.direction;
                float sigma=0, delta=0, gasSigma=0;
                float3 j=0, tail=0, beam=0, first=0;
                if (occupied) {
                    float3 uv=grid_uv(cam,wp);
                    float2 rho=ae_average(map,start,start+h*du,time);
                    gasSigma=rho.y;
                    sigma=gasSigma;
                    if (mode==2 && rho.x>0) {
                        constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::linear);
                        float4 h0=float4(dir.sample(s,uv,level(0.f)));
                        if (h0.a>0) j=rho.x*(h0.rgb+float3(soot.sample(s,uv,level(0.f)).rgb))/h0.a;
                    } else if (mode!=3 && rho.x>0 && peak(au.albedo.rgb)>0) {
                        ae_sources(mx,phi,au,uv,r.direction,time,lobes,forward,rho.x,project,j,tail,beam,first);
                        delta=rho.x*forward;
                    }
                }
                if (inCold) {
                    float3 n=-r.direction;
                    float4 c=cryo_sample(scene,obj,bank,cam,q,map,soot,dir,5,au.albedo.rgb,r,mid,time,cache,n,au);
                    sigma+=c.a; j+=c.rgb;
                }
                // In R3, stratify j along each clipped chord. Attenuate
                // at the sampled point, not at an interval midpoint. The
                // column extinction is constant between support boundaries.
                bool sample=mode==3 && active;
                float part=sample ? h*ae_u01(rng) : .5f*h;
                float3 emission=0;
                for (uint bits=active;bits;bits&=bits-1) {
                    AeExhaust e=ae_pose(obj[uint(au.pt0Pos[ctz(bits)])],time);
                    emission+=ae_ex_at(e,r.origin+(t+part)*r.direction).rgb;
                    sigma+=e.sigma;
                }
                float prior=T;
                float w=ae_integral(h,sigma,T);
                L+=w*j;
                if (project) {
                    // Sum any number of terminal forward events analytically.
                    // Hybrid already scored the unmodified first collision
                    // with NEE. Only its forward continuations are missing.
                    float r=ae_integral(h,sigma-straight*gasSigma,beamT);
                    L+=r*beam+(mode==4 ? r-w : r)*first;
                }
                if (sample) {
                    float sig=sigma-gasSigma;
                    if (occupied) sig+=ae_average(map,start,start+part*du,time).y;
                    w=prior*h*exp(-part*sig);
                }
                L+=w*emission;
                L+=ae_integral(h,sigma-delta,tailT)*tail;
                moment+=(prior-T)*mid; guide+=prior-T;
                t=next;
            }
        }
        t=max(t,stop);
        if (inGas && t>=boundary && (t>=gas.y || !ae_advance(b,boundary))) steam=false;
    }
    // R5 and Hybrid handle the constant sky through the P1 boundary.
    // Its unresolved forward events transmit with tailT. The surface
    // tracer already contributes T*sky on a miss. Keep the physical T
    // for other sources, surface shading and the transmission AOV.
    if (mode!=3 && end==INFINITY) L+=(tailT-T)*au.skyRad.rgb;
    if (volHit!=nullptr && guide>.25f) *volHit=float4(-r.direction,moment/guide);
    radiance+=power*L;
    power*=T;
}

