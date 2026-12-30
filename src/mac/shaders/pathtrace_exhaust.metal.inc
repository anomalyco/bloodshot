// Coupled Neumann solve. The reference, eye ray and these quadratures all
// use ae_pose, ae_ex_sample and ae_ex_span from pathtrace_aether_trace.
// Optical distances use the storage unit of the density field.
inline float ae_box_exit(float3 uv,float3 du) {
    float3 t=select((1-uv)/du,-uv/du,du<0);
    t=select(t,float3(INFINITY),abs(du)<1.e-20f);
    return min(t.x,min(t.y,t.z));
}

// Integrate a collimated shadow with the base-level field. Growing cone
// steps can jump a single absorbing cell and brighten the whole far side.
inline float ae_direct_tr(constant FireBox &s,constant AetherUni &au,device const Object *obj,
                          Grid density,Skin shape,float3 p,float3 d,float dist) {
    float time=s.solver.z;
    float tau=ae_ex_tau(obj,au,p,d,dist,time);
    float3 uv=(p-s.lo.xyz)/s.span.xyz, du=d/s.span.xyz;
    float extent=min(dist,ae_box_exit(uv,du));
    float3 steps=abs(du)*s.grid.xyz*extent;
    int n=max(1,int(ceil(max(steps.x,max(steps.y,steps.z))*1.25f)));
    float ds=extent/float(n);
    for (int k=0;k<n && tau<24;++k) {
        float3 q=uv+du*((float(k)+.5f)*ds);
        if (shape.read(uint3(q*s.grid.xyz)).x>.99f) return 0;
        float4 rho=float4(density.sample(ae_lin,q,level(0.f)));
        tau+=ds*ae_density_unit(au)*(au.pt1Flux.w>0 && time==0 ? rho.z : rho.x);
    }
    return exp(-tau);
}
inline float ae_y(float3 v) { return dot(v,float3(.2126f,.7152f,.0722f)); }
inline void ae_add_beam(float3 v,float3 d,thread float3 &E,thread float3 &M) {
    E+=v; M+=ae_y(v)*d;
}
inline float3 ae_stratum(uint k,uint n) {
    return float3((float(k)+.5f)/float(n),fract((float(k)+.5f)*.61803399f),
                  fract(float(k)*.41421356f));
}
// The inverse-square integral is finite even inside a stratum. Integrate
// over its equal-volume sphere in the near field (point limit at infinity).
inline float ae_inv_square(float dist,float radius) {
    float x=dist/radius;
    if (x>12) return 1/(dist*dist);
    if (x<.001f) return 3/(radius*radius);
    float q=(1-x*x)*log((1+x)/max(abs(1-x),1.e-7f))/(2*x);
    return 1.5f*(1+q)/(radius*radius);
}
inline float4 ae_incident(constant FireBox &s,constant AetherUni &au,device const Object *obj,
                          device const MapBank &bank,Grid density,Skin shape,float3 p,bool column,thread float3 &axis) {
    float3 E=0, M=0;
    for (uint j=0;j<(column ? 0u : uint(au.micro.w));++j) {
        device const Object &o=obj[j];
        if (o.lamp.x<=0) continue;
        bool sun=o.finish.w==6, point=o.finish.w==8;
        float3 v=sun ? -o.z.xyz : o.origin.xyz-p;
        float d2=dot(v,v);
        if (d2==0) continue;
        float3 d=v*rsqrt(d2);
        float mu=dot(-d,o.z.xyz);
        float g=sun ? 2/(1+o.cone.x) : point ? 1/(d2+o.cone.z) : o.nx.w*abs(mu)/d2;
        if (o.finish.w==5) g=mu>0 ? (o.nx.w*mu/d2)*spot_beam_gain(o,-d,bank) : 0;
        else if (point && o.cone.y>=0) g*=smoothstep(o.cone.y,o.cone.x,mu);
        if (point && o.lamp.y>0 && g>0) g*=point_ies_gain(o,-d,bank);
        // Mean of the separable cos^2(pi*u)*cos^2(pi*v) window over [-0.5, 0.5]^2.
        if (o.finish.w==3 || o.finish.w==7) g*=0.25f;
        if (g<=0 || (o.finish.w==2 && o.cone.x>0 && mu<0)) continue;
        float tr=ae_direct_tr(s,au,obj,density,shape,p,d,sun ? INFINITY : sqrt(d2));
        ae_add_beam(o.emit.rgb*(o.lamp.x*g*tr),d,E,M);
    }
    if (!column && any(au.gndRad.xyz>0)) {
        constexpr int count=12;
        for (int k=0;k<count;++k) {
            float y=1-2*(float(k)+.5f)/float(count), a=2.39996323f*float(k);
            float r=sqrt(1-y*y);
            float3 d=float3(r*cos(a),y,r*sin(a));
            float3 sky=au.gndRad.rgb*pow(saturate(y),au.skyRad.w);
            float tr=ae_direct_tr(s,au,obj,density,shape,p,d,INFINITY);
            ae_add_beam(sky*(tr*4*pi/float(count)),d,E,M);
        }
    }
    for (uint i=0;i<(column ? min(uint(au.micro.x),4u) : 0u);++i) {
        AeExhaust e=ae_pose(obj[uint(au.pt0Pos[i])],s.solver.z);
        constexpr uint count=64;
        for (uint k=0;k<count;++k) {
            float3 u=ae_stratum(k,count);
            float invPdf;
            float3 x, j=ae_column_sample(e,u,x,invPdf)/float(count);
            float3 v=x-p;
            float dist=length(v), R=ae_radius(e,u.x);
            float3 d=dist>0 ? v/dist : e.axis;
            float radius=pow(.75f*R*R*e.len*invPdf/float(count),1.f/3.f);
            float tr=ae_direct_tr(s,au,obj,density,shape,p,d,dist);
            ae_add_beam(j*(ae_inv_square(dist,radius)*tr),d,E,M);
        }
    }
    axis=M/max(ae_y(E),1.e-20f);
    return float4(E*au.albedo.rgb/au.pt1Flux.x,1);
}

inline uint3 ae_plane(uint3 i,uint3 n,constant FireBox &s) {
    return i+uint3(0,0,uint(s.solver.z)*n.z);
}
kernel void ae_coupled_init(constant FireBox &s [[buffer(0)]],constant AetherUni &au [[buffer(1)]],
                            device const Object *obj [[buffer(2)]],
                            device const MapBank &bank [[buffer(6)]],
                            Grid volume [[texture(0)]],Grid density [[texture(1)]],Skin shape [[texture(2)]],
                            Output medium [[texture(3)]],Output order1 [[texture(4)]],
                            uint3 i [[thread_position_in_grid]]) {
    uint3 n=uint3(medium.get_width(),medium.get_height(),medium.get_depth());
    if (any(i>=n)) return;
    uint3 id=ae_plane(i,n,s);
    float3 p=s.lo.xyz+s.span.xyz*(float3(i)+.5f)/float3(n);
    float2 rho=0;
    uint walls=0;
    float3 openCenter=0;
    for (uint k=0;k<64;++k) {
        uint3 q=4u*i+uint3(k%4,k/4%4,k/16);
        rho+=ae_sample_density(volume,q,uint(s.solver.z)).yx;
        if ((k&21u)==0) {
            if (shape.read(q/2u).x>.99f) ++walls;
            else openCenter+=float3(q/2u)+.5f;
        }
    }
    rho*=1.f/64.f;
    // A single stamped floor texel must not black out all eight children.
    // In D3, liquid already excludes the solid. Use the fluid centroid
    // for the shadow origin; direct rays still test each fine obstacle.
    bool impact=(uint(au.mode.y)&256u)!=0;
    bool solid=impact ? walls==8 : walls>0;
    if (impact && walls>0 && !solid)
        p=s.lo.xyz+s.span.xyz*openCenter/(float(8-walls)*s.grid.xyz);
    // A thin absorber may share a coarse voxel with steam. Once its
    // optical depth alone exceeds log(1024), transmission falls below a
    // half-precision relative step. Preserve that barrier under restriction.
    float3 pitch=ae_density_unit(au)*s.span.xyz/float3(n);
    solid=solid || (rho.x-rho.y)*min(pitch.x,min(pitch.y,pitch.z))>=log(1024.f);
    float absorber=0;
    for (uint k=0;k<min(uint(au.micro.x),4u);++k)
        absorber+=ae_ex_at(ae_pose(obj[uint(au.pt0Pos[k])],s.solver.z),p).a;
    medium.write(half4(rho.x,rho.y,solid ? 1.f : 0.f,absorber/ae_density_unit(au)),i);
    uint3 offset=uint3(0,0,n.z*uint(au.pt1Flux.y));
    for (uint j=0;j<uint(au.pt1Flux.z);++j) {
        float4 E=0;
        float3 axis=0;
        if (!solid && rho.y>0 && any(au.albedo.rgb>0))
            E=ae_incident(s,au,obj,bank,density,shape,p,j==0 && au.micro.x>0,axis);
        order1.write(half4(min(E,65000.f)),id+2*j*offset);
        order1.write(half4(float4(axis,E.w)),id+(2*j+1)*offset);
    }
}

// A kernel estimate of incident power and the direction back to its
// source. Smooth collision *counts* and optical mass together. Dividing
// by a nearly dry cell before interpolation creates a halo around spray.
inline void ae_packet_moments(constant FireBox &s,constant AetherUni &au,Grid medium,
                              device const uint *packets,uint3 i,uint3 n,bool eye,
                              thread float3 &E,thread float3 &M) {
    float sigma=0;
    // Reconstruct the diffuse incident field one cell farther out in
    // dense liquid. Keep the footprint small in the thin fringe where
    // the incident field itself carries detail and can vary abruptly.
    float3 h=s.span.xyz/float3(n);
    float depth=float(medium.read(i).y)*ae_density_unit(au)*min(h.x,min(h.y,h.z));
    float blend=eye ? smoothstep(.05f,1.f,depth) : 0;
    float side=mix(eye ? .125f : .25f,.34f,blend);
    float edge=.042f*blend;
    int radius=blend>0 ? 2 : 1;
    for (int z=-radius;z<=radius;++z)
    for (int y=-radius;y<=radius;++y)
    for (int x=-radius;x<=radius;++x) {
        uint3 k=uint3(int3(i)+int3(x,y,z));
        if (any(k>=n)) continue;
        float4 m=float4(medium.read(k));
        if (m.z>0) continue;
        float3 weight=select(select(float3(edge),float3(side),abs(int3(x,y,z))==1),float3(1),int3(x,y,z)==0);
        float w=weight.x*weight.y*weight.z;
        uint base=12*(k.x+n.x*(k.y+n.y*k.z));
        for (uint j=0;j<3;j++) {
            E[j]+=w*(float(packets[base+(eye ? 9 : 0)+j])*0x1p-16f);
            if (!eye) M[j]+=w*((float(packets[base+3+j])-float(packets[base+6+j]))*0x1p-16f);
        }
        sigma+=w*m.y;
    }
    if (!eye) M/=max(ae_y(E),1.e-20f);
    E*=au.albedo.rgb/max(sigma*ae_density_unit(au)*h.x*h.y*h.z,1.e-20f);
}

// A deterministic conditional angular quadrature. Importance sample an HG
// cone and a uniform tail, divide by the actual proposal, then use the
// incoming *voxel's* normalized phase, not the receiver's visibility.
kernel void ae_coupled_gather(constant FireBox &s [[buffer(0)]],constant AetherUni &au [[buffer(1)]],
                              device const uint *packets [[buffer(2)]],
                              Grid medium [[texture(0)]],Grid prev [[texture(1)]],
                              Output dst [[texture(2)]],uint3 i [[thread_position_in_grid]]) {
    uint3 n=uint3(medium.get_width(),medium.get_height(),medium.get_depth());
    uint group=i.z/n.z;
    if (group>=uint(au.pt1Flux.z)) return;
    i.z-=group*n.z;
    uint3 offset=uint3(0,0,n.z*uint(au.pt1Flux.y));
    uint3 id=ae_plane(i,n,s)+2*group*offset;
    uint3 out=s.solver.w==4 ? i+uint3(0,0,group*n.z) : id;
    float4 f=float4(prev.read(id+offset));
    if (f.a==0) {
        dst.write(half4(0,0,0,half(f.a)),out);
        if (s.solver.w!=4) dst.write(half4(0),out+offset);
        return;
    }
    // For a moving D3 cloud store the exhaust remainder (second and
    // subsequent collisions) in its second band. The third holds the
    // phase-resolved eye direction. Neither enters the P1 source.
    if (group==0 && au.micro.x>0 && (uint(au.mode.y)&256u)) {
        float3 E=0,M=0;
        if (s.solver.w<=2) ae_packet_moments(s,au,medium,packets,i,n,s.solver.w==2,E,M);
        if (s.solver.w!=4) {
            dst.write(half4(float4(M,1)),out+offset);
        }
        dst.write(half4(float4(min(E,65000.f),1)),out);
        return;
    }
    float3 uv=(float3(i)+.5f)/float3(n);
    float3 lobes=ae_lobes(au);
    int order=int(s.solver.w);
    float c=length(f.xyz);
    float3 axis=c>0 ? f.xyz/c : float3(0,1,0);
    float3 proposal=float3(saturate(c)*lobes.xy,lobes.z);
    float forward=order==4 ? ae_forward(au) : 0.f;
    float3 sum=0, M=0;
    // Resolve the two lobes independently. Sampling only their mean g
    // misses the narrow forward peak for large droplets. Balance both
    // proposals with a uniform stratum for energy arriving off axis.
    constexpr int count=40, cone=16;
    for (int j=0;j<count;++j) {
        int k=j/cone;
        float u=(float(j%cone)+.5f)/float(k<2 ? cone : count-2*cone);
        float mu=ae_sample_hg_cos(u,k<2 ? proposal[k] : 0.f);
        float3 d=ae_scatter_dir(axis,mu,2.39996323f*(float(j)+.37f*float(order)));
        float pdf=(float(cone)*(ae_hg(mu,proposal.x)+ae_hg(mu,proposal.y))
                   +float(count-2*cone)/(4*pi))/float(count);
        float3 du=d/s.span.xyz;
        float end=ae_box_exit(uv,du);
        float3 rate=abs(du)*float3(n);
        float ds=.75f/max(rate.x,max(rate.y,rate.z));
        float T=1;
        float3 L=0;
        for (float t=0;t<end && T>1.e-5f;t+=ds) {
            float h=min(end-t,ds);
            uint3 q=min(n-1,uint3((uv+du*(t+.5f*h))*float3(n)));
            float4 m=float4(medium.read(q));
            if (m.z>.5f) break;
            float sig=m.x+m.w-m.y*forward;
            if (sig==0) continue;
            float tr=exp(-h*sig*ae_density_unit(au));
            if (m.y>0) {
                uint3 k=ae_plane(q,n,s)+2*group*offset;
                float3 v=float3(prev.read(k+offset).xyz);
                float phase=ae_angular(d,v,lobes);
                L+=float3(prev.read(k).rgb)*(T*(1-tr)*(m.y/sig)*phase);
            }
            T*=tr;
        }
        sum+=L/pdf;
        M+=d*(ae_y(L)/pdf);
    }
    // The fourth-order flight already includes unresolved forward events.
    // The remaining isotropic collisions feed the scalar P1 solve.
    if (order!=4) {
        dst.write(half4(float4(M/max(ae_y(sum),1.e-20f),1)),out+offset);
        sum*=au.albedo.rgb;
    }
    dst.write(half4(min(float4(sum/float(count),1),65000.f)),out);
}

// The full grid feeds the existing cold field and surface connections.
// Store angular integrals separately from high-order fluence. The D3
// camera projection must never enter the omnidirectional receiver CDF.
inline float4 ae_shutter_mean(Grid tex,float3 uv,bool moving,uint channels=1,uint band=0) {
    float w=1.f/((moving ? 2.f : 1.f)*float(channels));
    float h=.5f/(float(tex.get_depth())*w);
    uv.z=w*clamp(uv.z,h,1-h)+float(band)/float(channels);
    float4 a=float4(tex.sample(ae_lin,uv,level(0.f)));
    if (!moving) return a;
    return .5f*(a+float4(tex.sample(ae_lin,uv+float3(0,0,w),level(0.f))));
}
kernel void ae_coupled_pack(constant FireBox &s [[buffer(0)]],constant AetherUni &au [[buffer(1)]],
                            Grid e1 [[texture(0)]],Grid e2 [[texture(1)]],Grid e3 [[texture(2)]],
                            Grid e4 [[texture(3)]],Grid phi [[texture(4)]],Grid body0 [[texture(5)]],
                            Grid body1 [[texture(6)]],Output soot [[texture(7)]],Output outDir [[texture(8)]],
                            uint3 i [[thread_position_in_grid]]) {
    if (any(i>=uint3(s.grid.xyz))) return;
    float3 uv=(float3(i)+.5f)/s.grid.xyz;
    bool moving=au.pt1Flux.y>1;
    uint bands=2*uint(au.pt1Flux.z);
    float3 E=0;
    for (uint k=0;k<bands;k+=2) {
        E+=ae_shutter_mean(e1,uv,moving,bands,k).rgb+ae_shutter_mean(e2,uv,moving,bands,k).rgb;
        if (k!=0 || !(uint(au.mode.y)&256u) || au.micro.x==0)
            E+=ae_shutter_mean(e3,uv,moving,bands,k).rgb+ae_shutter_mean(e4,uv,moving,bands,k).rgb;
    }
    float4 ph=ae_shutter_mean(phi,uv,moving);
    float burnt=mix(voxel(body0,i).y,voxel(body1,i).y,s.clock.y);
    soot.write(half4(float4(min(65000.f,ph.rgb*au.pt1Flux.x),burnt)),i);
    outDir.write(half4(float4(min(65000.f,E*au.pt1Flux.x),ph.a)),i);
}

// R2 diagnostic: project the same shadowed first-order illumination
// into the two input bands of the six-level spectral mip cascade.
kernel void ae_impact_mip(constant FireBox &s [[buffer(0)]],constant AetherUni &au [[buffer(1)]],
                           Grid density [[texture(0)]], Grid direct [[texture(1)]],
                           Output cool [[texture(2)]],Output hot [[texture(3)]],
                           uint3 i [[thread_position_in_grid]]) {
    if (any(i>=uint3(s.grid.xyz))) return;
    float3 uv=(float3(i)+.5f)/s.grid.xyz;
    float sigma=float(density.read(i).w)*ae_density_unit(au);
    float w=1-exp(-sigma*s.span.y/s.grid.y);
    uint bands=2*uint(au.pt1Flux.z);
    float3 C=0,H=0;
    for (uint k=0;k<bands;k+=2) {
        float4 e=ae_shutter_mean(direct,uv,true,bands,k);
        float3 L=e.a>0 ? e.rgb*(au.pt1Flux.x/(4*pi*e.a)) : 0;
        if (k==0 && au.micro.x>0) H+=L; else C+=L;
    }
    cool.write(half4(float4(min(C*w,65000.f),w)),i);
    hot.write(half4(float4(min(H*w,65000.f),1)),i);
}
