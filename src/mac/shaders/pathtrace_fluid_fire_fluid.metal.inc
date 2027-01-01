#include <metal_stdlib>
using namespace metal;

// Three independent state fields. Flow holds velocity and temperature;
// gas holds travelling fuel, soot, heat release and oxygen deficit. The
// final field stays on the solid: preheat, total burn, burn rate, age.
struct FireLight { float4 center, axis, flux; };
struct FireJet { float4 reach, bow, shape; };
struct PlumeExt {
    float4 meta;   // has_ext (0/1), version (0 or 1), 0, 0
    float4 shape0; // source_noise, puff_freq_hz, premix, buoyancy
    float4 shape1; // smoke_weight, dissipation, evaporation, disturbance
    float4 shape2; // shredding, vorticity, baroclinic, flame_lifespan_s
    float4 shape3; // cooling_rate, rad_cooling, soot_yield, curl_scale
    float4 shape4; // rest_period_s, cold_buoyancy, 0, 0
    float4 look0;  // detail (0..4), detail_amp, detail_scale, strain_max
    float4 look1;  // density_toe, density_ceil, density_gamma, shadow_density
    float4 look2;  // anisotropy_back, back_weight, multi_scatter, emit_toe
    float4 look3;  // emit_ceil, emit_gamma, soot_mask_fire, fire_scatter_scale
    float4 look4;  // fire_scatter_tightness, light_scale, core_weight, soot_alpha
};
static_assert(sizeof(PlumeExt) == 176 && alignof(PlumeExt) == 16, "PlumeExt ABI");
struct FireBox {
    float4 lo, span, grid, tip, jet, chemistry, power, clock, sky; // span.w: source breakup
    FireLight lights[8];
    float4 streams; FireJet jets[32];
    float4 trail;
    float4 solver; // x = BS_PLUME_* bitmask, y = render mode, z/w reserved
    PlumeExt ext;
};
static_assert(sizeof(FireBox) == 2288 && __builtin_offsetof(FireBox, ext) == 2112, "FireBox ABI");
using Grid=texture3d<half,access::sample>;
using Output=texture3d<half,access::write>;
using Skin=texture3d<float,access::read>;
constexpr sampler linear_grid(coord::normalized,address::clamp_to_edge,filter::linear);
float4 field(Grid t,float3 p) { return float4(t.sample(linear_grid,p,level(0.f))); }
float4 voxel(Grid t,uint3 i) { return float4(t.read(i)); }
float fire_rand(uint k) {
    k^=k>>16;
    k*=0x7feb352du;
    k^=k>>15;
    k*=0x846ca68bu;
    k^=k>>16;
    return float(k>>8)*0x1p-24f;
}
float local_noise(float3 p) {
    int3 i=int3(floor(p));
    float3 f=fract(p); f=f*f*(3-2*f);
    uint k=uint(i.x)+631u*uint(i.y)+136117u*uint(i.z);
    float2 q;
    for (uint j=0;j<2;++j,k+=136117u) {
        q[j]=mix(mix(fire_rand(k),fire_rand(k+1),f.x),
                 mix(fire_rand(k+631),fire_rand(k+632),f.x),f.y);
    }
    return q.x+(q.y-q.x)*f.z;
}
uint3 bound(int3 i,int3 d) { return uint3(clamp(i,int3(0),d-1)); }
struct Near { uint3 l,r,b,t,f,k; };
Near nearby(uint3 id,float3 n) {
    int3 i=int3(id), d=int3(n);
    int3 x=int3(1,0,0),y=x.zxy,z=x.yzx;
    return Near{bound(i-x,d),bound(i+x,d),bound(i-y,d),bound(i+y,d),bound(i-z,d),bound(i+z,d)};
}
float3 walls(float3 v,uint3 i,constant FireBox &box) {
    return select(v,float3(0),(i==0)|(i+1==uint3(box.grid.xyz)));
}
kernel void empty_fire(Output wind [[texture(0)]],Output gas [[texture(1)]],Output body [[texture(2)]],
                       Output a [[texture(3)]],Output b [[texture(4)]],Output ash [[texture(5)]],
                       uint3 i [[thread_position_in_grid]]) {
    wind.write(0,i);
    gas.write(0,i);
    body.write(0,i);
    a.write(0,i);
    b.write(0,i);
    ash.write(0,i);
}

// Midpoint backtrace. Transport all passive quantities with the same
// velocity; latent heat cannot drift off the smoke as a separate layer.
kernel void predict_fire(constant FireBox &s [[buffer(0)]],Grid wind [[texture(0)]],Grid gas [[texture(1)]],
                         Output u [[texture(2)]],Output q [[texture(3)]],Output spin [[texture(4)]],
                         Grid fromA [[texture(5)]],Grid fromB [[texture(6)]],
                         Output toA [[texture(7)]],Output toB [[texture(8)]],
                         uint3 i [[thread_position_in_grid]]) {
    float3 pos=(float3(i)+.5f)/s.grid.xyz;
    float3 k=s.grid.w/s.span.xyz;
    float3 mid=pos-.5f*k*voxel(wind,i).xyz;
    float3 donor=pos-k*field(wind,mid).xyz;
    // Two staggered rest maps track the same material paths as the gas.
    // Store displacement from the cell centre, so fresh gas and an empty
    // volume both start at zero. Hide each reset under the other map.
    // Negative clock.y carries the outer-step phase during CFL substepping so rest maps reset once per outer tick.
    uint tick=(s.clock.y<0.f ? uint(round(-s.clock.y)) : uint(round(s.clock.x/s.grid.w)))%24u;
    float3 trace=(donor-pos)*s.span.xyz;
    float3 a=tick==0 ? float3(0) : trace+field(fromA,donor).xyz;
    float3 b=tick==12 ? float3(0) : trace+field(fromB,donor).xyz;
    toA.write(half4(float4(a,0)),i);
    toB.write(half4(float4(b,0)),i);
    uint pf=uint(s.solver.x+.5f); bool openOut=((pf&1u)!=0u) && ((pf&2560u)!=0u) && (any(donor<0.f) || any(donor>1.f));
    u.write(half4(openOut ? float4(0) : field(wind,donor)),i);
    q.write(half4(openOut ? float4(0) : field(gas,donor)),i);
    Near n=nearby(i,s.grid.xyz);
    float3 x=voxel(wind,n.r).xyz-voxel(wind,n.l).xyz;
    float3 y=voxel(wind,n.t).xyz-voxel(wind,n.b).xyz;
    float3 z=voxel(wind,n.k).xyz-voxel(wind,n.f).xyz;
    float3 w=.5f*float3(y.z-z.y,z.x-x.z,x.y-y.x);
    spin.write(half4(float4(w,length(w))),i);
}

// Clamp the MacCormack correction to the local donor extrema. Without
// this limiter each hard contact would create new fuel on the next tick.
float4 limited(Grid old,float4 val,float3 donor,float3 size) {
    int3 start=int3(floor(donor*size-.5f));
    float4 lo=INFINITY,hi=-INFINITY;
    for (uint k=0;k<8;++k) {
        int3 step=int3(k&1,(k>>1)&1,k>>2);
        float4 q=voxel(old,bound(start+step,int3(size)));
        lo=min(lo,q); hi=max(hi,q);
    }
    return clamp(val,lo,hi);
}

// Fixed angular source distribution for a short expansion, sampled only
// at ignition. The transported field owns the silhouette thereafter.
// A low mode splits the source, the next modes leave clefts between the
// main streams. The same envelope drives deposition and divergence.
float vent_fraction(float3 ray, float seed) {
    float3 d=ray.yzx+float3(.63f,.47f,.16f)*seed;
    float3 g=sin(4.37f*d+1.32f*sin(6.56f*ray.zxy+seed));
    float e=dot(g,float3(.39f,.27f,.34f));
    float q=local_noise(3.43f*ray+seed+g*.31f);
    float r=local_noise(8.45f*ray+g*.357f+seed)-.5f;
    float s=local_noise(13.17f*ray+g*.483f+seed*2.849f)-.5f;
    float broad=smoothstep(-.42f,.53f,e+.858f*(q-.5f));
    return saturate(broad+.398f*r+.173f*s);
}
float pulse_radius(float3 d,constant FireBox &s) {
    return mix(1.f,.389f+1.064f*vent_fraction(d,float(uint(s.chemistry.w)%87u)),s.span.w);
}
// The hot collar runs round the head, not through a solid ball of
// identical fuel. The swept segment also drives a toroidal velocity:
// outward at the nose, entraining at the shoulder and back along the rim.
float jet_sweep(constant FireBox &s,float3 p,thread float3 &wind,thread float &source) {
    if (dot(p,p)>s.streams.z) return 0;
    float salt=float(uint(s.chemistry.w)%83u);
    float3 grain=3.91f*p+salt;
    float coarse=local_noise(grain)-.5f;
    float fine=local_noise(grain.zxy*2.718f+coarse*2.51f)-.5f;
    float span=1+coarse*.827f+.497f*fine;
    float load=0;
    float3 impulse=0;
    float flow=0;
    uint nJets=min(32u,uint(max(0.f,s.streams.y)));
    for (uint j=0u;j<nJets;++j) {
        FireJet jet=s.jets[j];
        float3 trail=jet.bow.xyz-jet.reach.xyz;
        float u=saturate(dot(p-jet.reach.xyz,trail)/max(.000001f,dot(trail,trail)));
        float3 r=p-mix(jet.reach.xyz,jet.bow.xyz,u);
        float width=jet.reach.w*span;
        float q2=dot(r,r)/max(width*width,1.e-9f);
        if (q2>1.831f) continue;
        float q=sqrt(q2);
        float3 d=jet.shape.xyz;
        float3 scaled=r/max(width,.0001f);
        float along=dot(scaled,d);
        float3 side=scaled-along*d;
        float off=length(side);
        float field=(1-smoothstep(.481f,1.191f,q))*jet.bow.w;
        float skin=exp(-32.f*(q-.699f)*(q-.699f));
        bool fullSteam=(uint(s.solver.x+.5f)&32u)!=0u;
        float lip=field*(fullSteam ? (.82f+.27f*skin) : (.31f+1.48f*skin));
        load=max(load,lip);
        float core=1-smoothstep(.198f,.994f,off);
        float3 ring=(side*(along+.343f)*1.42f-d*(off-.417f))*(fullSteam ? .41f : .82f);
        float3 axis=d*(.22f+.78f*core)+ring+scaled*.512f;
        float carry=min(1.41f,jet.shape.w/max(.1f,s.power.w));
        impulse+=axis*(field*carry);
        flow+=field;
        source=max(source,field*(.271f+.73f*skin));
    }
    if (flow>0) {
        float3 target=impulse*(s.power.w/max(1.f,flow));
        wind=mix(wind,target,saturate(79.f*s.grid.w*flow));
    }
    return min(2.241f,load*(1.071f+coarse*.71f+fine*.455f));
}
// Effective log gas density for interface-only baroclinic torque (hot gas is
// light; particulate smoke is slightly heavier unless cold_buoyancy lifts it).
inline float fire_ln_rho(Grid u, Grid q, uint3 j, float sootK) {
    float t = max(0.f, voxel(u, j).w);
    float sm = max(0.f, voxel(q, j).y);
    return log(max(0.15f, 1.f / (1.f + 1.8f * t) + sootK * sm));
}
inline float3 fire_noise3(float3 p) {
    return float3(local_noise(p),
                  local_noise(p + float3(17.3f, -5.7f, 9.1f)),
                  local_noise(p + float3(-11.9f, 13.7f, -4.3f))) * 2.f - 1.f;
}
inline float3 fire_clamp_dv(float3 dv, float cap) {
    if (!all(trace_finite3(dv))) return float3(0.f);
    float l2 = dot(dv, dv);
    return (l2 > cap * cap) ? (dv * (cap * rsqrt(l2))) : dv;
}
kernel void react_fire(constant FireBox &s [[buffer(0)]],Grid wind [[texture(0)]],Grid gas [[texture(1)]],
                       Grid body [[texture(2)]],Grid u [[texture(3)]],Grid q [[texture(4)]],
                       Grid spin [[texture(5)]],Skin skin [[texture(6)]],
                       Output provisional [[texture(7)]],Output fuel [[texture(8)]],Output surface [[texture(9)]],
                       Grid ashIn [[texture(10)]],Output ashOut [[texture(11)]],Output target [[texture(12)]],
                       uint3 i [[thread_position_in_grid]]) {
    float4 material=skin.read(i);
    if (material.x>.99f) {
        provisional.write(0,i);
        fuel.write(0,i);
        surface.write(0,i);
        ashOut.write(0,i);
        target.write(0,i);
        return;
    }
    float dt=s.grid.w, age=s.clock.x;
    float3 pos=(float3(i)+.5f)/s.grid.xyz;
    float3 p=s.lo.xyz+s.span.xyz*pos;
    float3 k=dt/s.span.xyz;
    float4 adv=voxel(u,i);
    float4 gas1=voxel(q,i);
    float4 old=voxel(wind,i);
    float3 donor=pos-k*field(wind,pos-.5f*k*old.xyz).xyz;
    float3 home=pos+k*field(u,pos+.5f*k*adv.xyz).xyz;
    uint aeFlags=uint(s.solver.x+.5f);
    bool comb=(aeFlags&2048u)!=0u;
    bool advRef=(aeFlags&512u)!=0u;
    float4 fluid=(aeFlags&(4u|512u)) ? adv : limited(wind,adv+.5f*(old-field(u,home)),donor,s.grid.xyz);
    float4 mixgas=(aeFlags&4u) ? gas1 : limited(gas,gas1+.5f*(voxel(gas,i)-field(q,home)),donor,s.grid.xyz);
    float3 v=fluid.xyz;
    float temp=max(0.f,fluid.w), oxygen=1-saturate(mixgas.w);
    float smoke=mixgas.y, vapor=mixgas.x;
    uint tag=uint(s.chemistry.w)+i.x+631u*i.y+136117u*i.z;
    float dry=fire_rand(tag);
    float3 delta=p-s.tip.xyz;
    bool cold=all(s.power.xyz==0);
    float pilot=1-smoothstep(.12f,1.f,length(delta)/s.tip.w);
    if (s.chemistry.z>0) pilot*=1-smoothstep(.68f,1.f,age/s.chemistry.z);

    // Give the collapsing source one finite impulse. The angular envelope
    // breaks spherical symmetry; it does not move with the camera or place
    // any tongues. The pressure solve below has a matching expansion target.
    float burst=s.power.w;
    float front=0;
    float pulse=0;
    if (s.streams.x>0) {
        if (s.streams.y>0) front=jet_sweep(s,delta,v,pulse);
        pilot*=.46f;
    } else if (burst>0 && age<.121f) {
        float r=length(delta);
        float3 outwards=delta*rsqrt(max(1e-6f,dot(delta,delta)));
        // Only a fresh, high-rate burst has an entraining head. It
        // clears the ignition point in the first three ticks; subsequent
        // tongues evolve in the solver. Slow burners keep their pilot.
        float kick=s.span.w;
        float step=age*burst;
        float radius=s.tip.w+step*(.53f+.49f*kick);
        float drive=1-smoothstep(.021f,.12f,age);
        float angle=local_noise(outwards*2.43f+float(uint(s.chemistry.w)%43u));
        float edge=(1-smoothstep(.57f,1.32f,r/radius))*(.31f+1.32f*angle);
        front=drive*edge;
        float speed=burst*front*smoothstep(.018f,.47f,r/radius);
        float3 up=outwards+float3(0,.224f,0);
        if (s.span.w>0 && r<1.73f*radius) {
            float extent=pulse_radius(outwards,s);
            float relative=r/(radius*extent);
            // The shear layer at an opening entrains fresh air from
            // adjacent gaps. Peak deposition is just behind the lip.
            float open=saturate(extent-.239f);
            float zone=1-smoothstep(.71f,1.11f,relative);
            float load=smoothstep(.08f,.63f,relative);
            float stretch=(.13f+1.19f*open)*zone;
            front=mix(front,drive*(.275f+.928f*load)*stretch,s.span.w);
            float speed2=burst*drive*stretch*smoothstep(.03f,.46f,relative);
            speed=mix(speed,speed2,s.span.w);
            float3 roll=cross(outwards,float3(-.39f,.627f,.481f));
            up+=s.span.w*(.357f-.756f*angle)*roll;
        }
        v+=up*(max(0.f,speed-dot(v,outwards))*.723f);
    }
    target.write(half4(pulse),i);
    // Two ignition paths: arrival along connected fuel, or accumulated
    // heat from the gas. The latter can light a detached cluster of leaves.
    float4 solid=voxel(body,i);
    float leaf=material.z, wood=material.y;
    float extent=wood+leaf;
    float ageOn=solid.w;
    float pre=solid.x, spent=solid.y;
    float supply=0;
    if (extent>0 && !cold) {
        float green=saturate(leaf/extent);
        // Nearby patches of the same branch kindle and exhaust together.
        // A dry cluster gives a short pulse. Heartwood lingers.
        float patch=local_noise(4.73f*p+.13f*float(uint(s.chemistry.w)%79u));
        float tau=mix(3.03f,.861f,green)*(.466f+.77f*patch+.426f*dry);
        pre=saturate(pre*exp(-dt*.531f)+dt*(4.8f+7.8f*green)*max(0.f,temp-.306f));
        if (ageOn>0 || age>=material.w || pre>.417f+.386f*dry) {
            ageOn+=dt;
            float rate=(.42f+.58f*oxygen)/tau;
            spent=saturate(spent+dt*rate);
            float front=smoothstep(0.f,.096f,ageOn)*(1-smoothstep(.428f,1.f,spent));
            float load=smoothstep(.008f,.667f,extent);
            float pulse=local_noise(7.2f*p+float3(0,age*3.67f,p.z));
            float air=.337f+.663f*oxygen;
            supply=front*(.138f+.862f*load)*(.382f+1.127f*pulse)*(.73f+.48f*dry)*air;
        }
    }
    surface.write(half4(float4(pre,spent,supply,ageOn)),i);
    // Carry one tracer from every consumed leaf voxel. A surface using
    // that voxel can lift off with the hot gas. Advect along its displaced
    // trajectory, not the original branch, with an RK2 step. Displacement
    // and elapsed time belong to the checkpoint, never to the film frame.
    float4 ash=0;
    if (leaf>0 && spent>.562f) {
        ash=voxel(ashIn,i);
        if (ash.w<1.68f) {
            float3 at=pos+ash.xyz/s.span.xyz;
            float3 mid=at+field(wind,at).xyz*(.5f*k);
            float3 smokeWind=field(wind,mid).xyz;
            float3 drift=smokeWind*.712f+float3(0,.306f-.641f*ash.w,0);
            float3 moved=clamp(at+k*drift,.011f,.989f);
            ash.xyz=(moved-pos)*s.span.xyz;
            ash.w+=dt;
        }
    }
    ashOut.write(half4(ash),i);
    pilot*=1.f-.731f*s.span.w;
    float jetSpd=length(s.jet.xyz);
    // Solver shaping reads strictly from s.ext.shape0..shape4 (never meta/look*,
    // which are stripped from the fluid-sim checkpoint key).
    float srcNoise=s.ext.shape0.x;
    float puffHz=s.ext.shape0.y;
    float premix=s.ext.shape0.z;
    float buoyK=s.ext.shape0.w;
    float turbGate=smoothstep(0.f,.25f,s.jet.w);
    float3 jetTarget=s.jet.xyz*mix(1.f,.39f+.61f*dry,turbGate);
    if (srcNoise>0.f && pilot>0.f) {
        // Continuous animated 3D emitter breakup (active even when burst == 0).
        float rSrc=max(s.tip.w,1e-4f);
        float uSrc=max(jetSpd,comb ? sqrt(max(2.f*rSrc*9.81f,.04f)) : .25f);
        float fSrc=clamp(uSrc/(2.f*rSrc),.25f,12.f);
        float saltS=float(uint(s.chemistry.w)%131u)*.73f;
        float3 qS=(delta/rSrc)*2.15f+float3(saltS,-age*fSrc*.85f,saltS*.57f);
        float n0=local_noise(qS);
        float n1=local_noise(qS.zxy*2.17f+float3(age*fSrc*.43f,-3.7f,1.9f));
        float nSrc=.65f*n0+.35f*n1;
        float env=smoothstep(.18f,.78f,nSrc)*1.85f;
        pilot*=mix(1.f,env,srcNoise);
        float3 jn=fire_noise3(qS+float3(11.3f,0.f,19.7f));
        jetTarget=jetTarget*(1.f+.45f*srcNoise*(2.f*nSrc-1.f))
                 +jn*(.18f*srcNoise*max(jetSpd,.1f*uSrc));
    }
    if (puffHz>0.f && pilot>0.f) {
        pilot*=1.f+.25f*sin(6.2831853f*puffHz*age);
    }
    float baseInj=comb ? 6.2f : 3.7f;
    float injRate=max(baseInj,.65f*jetSpd/max(s.tip.w,1e-3f));
    // Match nozzle mass-flux to exit speed so fast jets do not suffer artificial lean blowoff.
    float fluxK=min(injRate/baseInj,6.f);
    float feed=max(pilot*fluxK,supply)+front*min(s.streams.x>0 ? 1.319f : 1.73f,burst*.288f);
    v=mix(v,jetTarget,1.f-exp(-injRate*pilot*dt));
    float hot=0;
    if (cold) {
        smoke+=dt*8.4f*feed;
    } else {
        // Heat release has a finite residence time. Hot fuel entrains
        // fresh air at its skin; the rich centre can run short of oxygen.
        float lifeSpec=s.ext.shape2.w;
        float coolK=s.ext.shape3.x;
        float radCool=s.ext.shape3.y;
        float sootYield=s.ext.shape3.z;
        float cLife=0.25f;
        float macroK=1.f;
        if (comb) {
            if (lifeSpec>0.f) {
                cLife=max(lifeSpec,0.01f);
            } else {
                cLife=clamp(s.chemistry.x/max(jetSpd*0.58f,0.25f),0.22f,6.f);
                if (s.chemistry.x<0.25f) {
                    // Macro flames accelerate under 14.8 m/s^2 buoyancy to sqrt(2*g*h) well
                    // before 0.22 s; scale residence time by buoyant rise speed and blend
                    // smoothly into the standard formula at 0.25 m (uniform, bit-identical for h >= 0.25 m).
                    float h=max(s.chemistry.x,1e-4f);
                    float uBuoy=sqrt(29.6f*h)*0.28f;
                    float cSmall=clamp(h/max(max(jetSpd*0.58f,uBuoy),0.25f),0.035f,6.f);
                    cLife=mix(cSmall,cLife,smoothstep(0.10f,0.25f,h));
                }
            }
            // For tiny macro flames (cLife < 0.25 s), scale source heating, vapor decay,
            // and O2-deficit relaxation with 1/cLife so the wick core stays hot and the
            // unburned Z ~ 0.44 sheath does not linger. Exact 1.0 for cLife >= 0.25 s.
            if (cLife<0.25f) macroK=min(0.25f/max(cLife,0.035f),8.f);
        }
        float macroDecay=(macroK>1.f) ? (1.f+4.f*(macroK-1.f)) : 1.f;
        vapor=min(1.72f,vapor+dt*12.68f*feed);
        temp+=(macroK>1.f) ? (dt*(7.87f*macroK)*feed) : (dt*7.87f*feed);
        float ignited=smoothstep(.139f,.49f,temp+.442f*feed);
        float rate;
        if (premix>0.f) {
            float o2Eff=mix(oxygen,1.f,premix);
            float burnBoost=1.f+.85f*premix;
            rate=ignited*smoothstep(.088f,.846f,o2Eff)*min(5.1f*burnBoost,12.35f*burnBoost*vapor);
        } else {
            rate=ignited*smoothstep(.088f,.846f,oxygen)*min(5.1f,12.35f*vapor);
        }
        float mass=min(vapor,rate*dt);
        vapor=(vapor-mass)*exp((macroK>1.f) ? (-.38f*macroDecay*dt) : (-.38f*dt));
        float rich=saturate(.91f*vapor+.74f*(1-oxygen));
        if (premix>0.f) rich*=1.f-.85f*premix;
        float life=(lifeSpec>0.f) ? max(lifeSpec,0.01f) : clamp(s.chemistry.x/max(jetSpd,1e-4f),.072f,5.f);
        if (comb) {
            // Exothermic release + semi-implicit Stefan-Boltzmann T^4 radiative cooling
            // (dT/dt = -k*T^4 => T^{n+1} = T^n / (1 + k*dt*(T^n)^3), unconditionally >= 0).
            float linCool=(0.62f+0.28f*temp);
            if (coolK!=1.f) linCool*=coolK;
            temp=min(2.20f,temp+1.75f*mass)*exp(-dt*linCool/cLife);
            float t3=temp*temp*temp;
            temp/=1.f+dt*(0.14f*t3)/cLife;
            if (radCool>0.f) temp/=1.f+dt*radCool*(temp*temp*temp)/cLife;
            float remaining=mixgas.z*exp(-dt*(1.35f+1.45f*oxygen)/cLife);
            hot=max(remaining,saturate(mass/(dt*3.10f)));
            float o2Use=(premix>0.f) ? (.85f*(1.f-.85f*premix)*mass) : (.85f*mass);
            float o2Add=(macroK>1.f) ? ((1-oxygen)*min(dt*(.68f*macroDecay),1.f)) : (dt*(1-oxygen)*.68f);
            oxygen=saturate(oxygen-o2Use+o2Add);
            float sootBorn=mass*(.88f+2.25f*rich);
            if (sootYield!=1.f || premix>0.f) sootBorn*=sootYield*(1.f-premix);
            smoke+=sootBorn;
            smoke*=exp(-dt*0.28f*min(temp,1.2f)*oxygen);
            float lift=14.8f*min(1.75f,temp);
            if (buoyK!=1.f) lift*=buoyK;
            v.y+=dt*(lift-.06f*smoke);
        } else {
            float linCool=(1.21f+.68f*temp);
            if (coolK!=1.f) linCool*=coolK;
            temp=min(1.46f,temp+1.22f*mass)*exp(-dt*linCool/life);
            if (radCool>0.f) temp/=1.f+dt*radCool*(temp*temp*temp)/life;
            float remaining=mixgas.z*exp(-dt*(2.41f+2.45f*oxygen)/life);
            hot=max(remaining,saturate(mass/(dt*4.16f)));
            float o2Use=(premix>0.f) ? (.941f*(1.f-.85f*premix)*mass) : (.941f*mass);
            oxygen=saturate(oxygen-o2Use+dt*(1-oxygen)*.482f);
            float sootBorn=mass*(.184f+.613f*rich);
            if (sootYield!=1.f || premix>0.f) sootBorn*=sootYield*(1.f-premix);
            smoke+=sootBorn;
            smoke*=exp(-dt*.781f*temp*oxygen);
            float lift=8.82f*min(1.139f,temp);
            if (buoyK!=1.f) lift*=buoyK;
            v.y+=dt*(lift-.14f*smoke);
        }
    }
    float smokeWeight=s.ext.shape1.x;
    float coldBuoy=s.ext.shape4.y;
    if ((smokeWeight!=0.f || coldBuoy!=0.f) && smoke>0.f) {
        v.y+=dt*9.81f*(coldBuoy-smokeWeight)*min(smoke,4.f);
    }
    float smokeNext=smoke*exp(-s.ext.shape1.y*dt);
    if (s.ext.shape1.z>0.f) smokeNext=max(0.f,smokeNext-s.ext.shape1.z*dt);
    float4 next=float4(vapor,min(6.f,smokeNext),hot,1-oxygen);
    fuel.write(half4(next),i);

    // Curl confinement restores the small rolls lost to interpolation.
    // Disturbance acts on active gas, never on the quiescent box.
    Near n=nearby(i,s.grid.xyz);
    float vortK=s.ext.shape2.y;
    if (vortK>0.f) {
        float3 g=float3(voxel(spin,n.r).w-voxel(spin,n.l).w,
                        voxel(spin,n.t).w-voxel(spin,n.b).w,
                        voxel(spin,n.k).w-voxel(spin,n.f).w);
        float3 axis=g*rsqrt(max(1e-7f,dot(g,g)));
        float3 confinement=cross(axis,voxel(spin,i).xyz);
        float3 vc=dt*((17.46f+s.span.w*6.18f)*s.jet.w)*((aeFlags&16u) ? .82f : 1.f)*confinement;
        v+=(vortK==1.f) ? vc : (vc*vortK);
    }
    if ((aeFlags&16u) && s.jet.w>0.f) {
        // Emitter-lip Kelvin-Helmholtz shear & Strouhal puffing (Cetegen & Ahmed 1993):
        // entrains inward below the lip, rolls outward above, and drags the outer rim
        // against the jet axis so plumes shed curling vortex rings instead of a flat puff.
        float R=max(s.tip.w,1e-4f);
        float rN=length(delta)/R;
        float active=(s.chemistry.z>0.f) ? (1.f-smoothstep(.68f,1.f,age/s.chemistry.z)) : 1.f;
        if (rN<1.30f && active>0.f) {
            float lip=exp(-12.f*(rN-.78f)*(rN-.78f))*active;
            float3 jDir=(jetSpd>1e-4f) ? (s.jet.xyz/jetSpd) : float3(0.f,1.f,0.f);
            float axial=dot(delta,jDir)/R;
            float3 rad=delta-(axial*R)*jDir;
            float3 rHat=rad*rsqrt(max(1e-8f,dot(rad,rad)));
            float uRef=max(jetSpd,comb ? sqrt(max(2.f*R*9.81f,.04f)) : 0.f);
            float fPuff=(puffHz>0.f) ? puffHz : ((puffHz<0.f) ? 0.f :
                max(.35f*jetSpd/(2.f*R),comb ? 1.5f*rsqrt(max(2.f*R,.02f)) : 0.f));
            float salt=float(uint(s.chemistry.w)%97u)*.37f;
            float az=local_noise(rHat*2.35f+float3(0.f,-age*fPuff*.65f,salt))-.5f;
            float puff=(puffHz<0.f) ? .55f : (.55f+.45f*sin(6.2831853f*fPuff*age+3.1f*az));
            float3 kh=(rHat*(axial-.12f)*1.15f-jDir*(.45f*(.55f+az)))*puff;
            float gain=1.f-exp(-dt*min(uRef/R,60.f));
            v+=kh*(.38f*s.jet.w*lip*uRef*gain);
        }
        if (comb && hot>.009f) {
            // Flame-sheet shear: hot core lifts faster than the cooling rim.
            float rim=(hot-.42f)*saturate(4.f*hot);
            v.y+=dt*7.5f*rim*s.jet.w;
        }
    }
    if (hot+smoke>.009f && !(aeFlags&16u)) {
        float3 world=p*9.28f+float3(.63f,-1.94f,.415f)*age+.437f*float(uint(s.chemistry.w)%97u);
        float3 eddy=cos(world.yzx+.65f*sin(world.zxy))-sin(world.zxy-.544f*cos(world.yzx));
        float3 fine=sin(2.57f*world.zxy+eddy)-cos(2.87f*world.yzx);
        // Shred the reaction interface: a cooler rim overtakes the hot
        // centre. Confinement turns that shear into folds and detached tips.
        float rim=(.69f-hot)*saturate(4.f*hot);
        v.y+=dt*12.31f*rim*s.jet.w;
        if (s.span.w>0) {
            // Break the shear layer at two physical scales. Restrict
            // the impulse to the hot mixture; curl confinement and
            // the pressure projection do the subsequent rolling.
            float3 q=p/max(.01f,s.tip.w)+.312f*float(uint(s.chemistry.w)%47u);
            float3 sw=sin(q.zxy*4.71f+1.18f*cos(q.yzx*2.92f));
            float3 twist=cross(sw,delta*rsqrt(.1f+dot(delta,delta)));
            v+=s.span.w*dt*twist*(36.87f*hot+7.52f*min(smoke,1.f));
        }
        if (s.streams.x>0) {
            // Shred only at the temperature gradient. Keep the cool core
            // slow, and don't push quiet air in the unoccupied domain.
            float3 hotSlope=float3(voxel(u,n.r).w-voxel(u,n.l).w,voxel(u,n.t).w-voxel(u,n.b).w,
                                   voxel(u,n.k).w-voxel(u,n.f).w);
            float border=saturate(6.4f*length(hotSlope));
            float3 dir=hotSlope*rsqrt(max(1e-6f,dot(hotSlope,hotSlope)));
            float3 shear=cross(dir,eddy);
            v+=dt*s.jet.w*border*(shear*10.72f+fine*6.71f);
        }
        v+=dt*s.jet.w*(3.15f*eddy+2.27f*fine)*saturate(1.41f*hot+.21f*smoke);
    }
    float disturb=s.ext.shape1.w;
    float shred=s.ext.shape2.x;
    float baro=s.ext.shape2.z;
    if (disturb>0.f || shred>0.f || baro>0.f) {
        float3 cellH=s.span.xyz/max(s.grid.xyz,float3(1.f));
        float hMin=max(min(cellH.x,min(cellH.y,cellH.z)),1e-5f);
        float rRef=max(s.tip.w,2.f*hMin);
        float vLen=length(v);
        float uRef=max(vLen,max(jetSpd,comb ? sqrt(max(2.f*rRef*9.81f,1e-4f)) : .25f*rRef));
        float freqRef=clamp(uRef/max(2.f*rRef,1e-4f),.5f,12.f);
        float cflDv=.35f*hMin/max(dt,1e-5f);
        if (disturb>0.f) {
            // Edge-masked high-frequency disturbance: active on the plume boundary
            // shell (0.02 < rho < 0.7 or steep |grad(rho)|), zero in empty air & deep core.
            float rhoD=smoke+hot;
            if (rhoD>.005f) {
                float3 gRho=float3(voxel(q,n.r).y-voxel(q,n.l).y,
                                   voxel(q,n.t).y-voxel(q,n.b).y,
                                   voxel(q,n.k).y-voxel(q,n.f).y);
                float shell=smoothstep(.015f,.08f,rhoD)*(1.f-smoothstep(.45f,.75f,rhoD));
                float gShell=smoothstep(.01f,.18f,length(gRho))*smoothstep(.005f,.04f,rhoD);
                float edgeM=max(shell,.65f*gShell);
                if (edgeM>0.f) {
                    float blockSz=max(.24f*rRef,2.2f*hMin);
                    float tauP=clamp(blockSz/max(uRef,1e-3f),.03f,.20f);
                    float pT=age/tauP, p0=floor(pT), pf=smoothstep(0.f,1.f,pT-p0);
                    float saltD=float(uint(s.chemistry.w)%193u)*1.17f;
                    float3 qD=p/blockSz+float3(saltD,-saltD*.61f,saltD*.37f);
                    float3 h0=fire_noise3(qD+float3(0.f,p0*3.17f,p0*1.41f));
                    float3 h1=fire_noise3(qD+float3(0.f,(p0+1.f)*3.17f,(p0+1.f)*1.41f));
                    float3 hv=mix(h0,h1,pf);
                    if (blockSz>=3.f*hMin) {
                        float3 q2=qD.zxy*2.07f+float3(p0*1.93f,-4.1f,2.3f);
                        hv=.68f*hv+.32f*mix(fire_noise3(q2),fire_noise3(q2+float3(1.93f,0.f,0.f)),pf);
                    }
                    float mSpd=.35f+.65f*saturate(vLen/max(.35f*uRef,1e-3f));
                    float3 dv=hv*(dt*disturb*2.8f*uRef*freqRef*edgeM*mSpd);
                    v+=fire_clamp_dv(dv,cflDv);
                }
            }
        }
        if (shred>0.f && temp>.01f) {
            // Temperature-gradient shredding: pinches cool flanks inward (+grad T)
            // and pushes hot cores slightly outward (-grad T) into licking tongues.
            float3 dT=float3(voxel(u,n.r).w-voxel(u,n.l).w,
                             voxel(u,n.t).w-voxel(u,n.b).w,
                             voxel(u,n.k).w-voxel(u,n.f).w);
            float3 gTn=(dT/(2.f*max(cellH,float3(1e-5f))))*rRef;
            float gLen=length(gTn);
            if (gLen>1e-4f) {
                float sT=mix(1.f,-.55f,smoothstep(.30f,.85f,temp));
                float tGate=smoothstep(.02f,.25f,temp)*min(temp,1.5f);
                float gMag=min(gLen,4.f);
                float amp=dt*shred*1.6f*uRef*min(freqRef,10.f)*sT*tGate*(gMag/(1.f+.35f*gMag));
                v+=fire_clamp_dv((gTn/gLen)*amp,cflDv);
            }
        }
        if (baro>0.f && (smoke+temp)>.005f) {
            // Interface-only baroclinic torque: h^2 * curl(grad(ln rho_gas) x g),
            // strictly zero in uniform interiors and empty air, rolling caps into lobes.
            float sootK=(cold && coldBuoy>smokeWeight) ? -.25f : .35f;
            int3 ii=int3(i), dd=int3(s.grid.xyz);
            float lc=fire_ln_rho(u,q,i,sootK);
            float dxx=fire_ln_rho(u,q,n.r,sootK)+fire_ln_rho(u,q,n.l,sootK)-2.f*lc;
            float dzz=fire_ln_rho(u,q,n.k,sootK)+fire_ln_rho(u,q,n.f,sootK)-2.f*lc;
            float dxy=.25f*(fire_ln_rho(u,q,bound(ii+int3(1,1,0),dd),sootK)
                           -fire_ln_rho(u,q,bound(ii+int3(1,-1,0),dd),sootK)
                           -fire_ln_rho(u,q,bound(ii+int3(-1,1,0),dd),sootK)
                           +fire_ln_rho(u,q,bound(ii+int3(-1,-1,0),dd),sootK));
            float dyz=.25f*(fire_ln_rho(u,q,bound(ii+int3(0,1,1),dd),sootK)
                           -fire_ln_rho(u,q,bound(ii+int3(0,-1,1),dd),sootK)
                           -fire_ln_rho(u,q,bound(ii+int3(0,1,-1),dd),sootK)
                           +fire_ln_rho(u,q,bound(ii+int3(0,-1,-1),dd),sootK));
            float3 dv=float3(-dxy,dxx+dzz,-dyz)*(dt*baro*3.5f*9.81f);
            v+=fire_clamp_dv(dv,cflDv);
        }
    }
    float baseDrag=advRef ? .08f : .296f;
    float capSpd=comb ? max(9.5f,1.35f*burst) : (advRef ? max(7.2f,1.25f*burst) : max(4.9f,1.12f*burst));
    capSpd=min(max(capSpd,1.35f*jetSpd),512.f);
    v*=exp(-dt*(baseDrag+5.73f*wood+1.06f*leaf));
    v*=min(1.f,capSpd*rsqrt(max(1e-8f,dot(v,v))));
    bool yCap=(i.y==0u || ((aeFlags&2560u)!=0u && i.y+1u==uint(s.grid.y)));
    float3 vOut=(aeFlags&1u) ? float3(v.x,yCap ? max(v.y,0.f) : v.y,v.z) : walls(v,i,s);
    provisional.write(half4(float4(vOut,temp)),i);
}

// Constant-density projection with a local expansion target from
// combustion. Use reflected normal velocities at walls, Neumann pressure.
// Pressure is in velocity × one-cell units; the box is nearly isotropic.
float wall_sample(Grid u,Skin solid,uint3 j,uint axis,float own) {
    return solid.read(j).x>.99f ? -own : voxel(u,j)[axis];
}
kernel void diverge_fire(constant FireBox &s [[buffer(0)]],Grid u [[texture(0)]],Grid gas [[texture(1)]],
                         Skin shape [[texture(2)]],Output rhs [[texture(3)]],Output p [[texture(4)]],Grid pulse [[texture(5)]],
                         uint3 i [[thread_position_in_grid]]) {
    Near n=nearby(i,s.grid.xyz);
    float3 v=voxel(u,i).xyz;
    float div=wall_sample(u,shape,n.r,0,v.x)-wall_sample(u,shape,n.l,0,v.x)
             +wall_sample(u,shape,n.t,1,v.y)-wall_sample(u,shape,n.b,1,v.y)
             +wall_sample(u,shape,n.k,2,v.z)-wall_sample(u,shape,n.f,2,v.z);
    bool combDiv=(uint(s.solver.x+.5f)&2048u)!=0u;
    float expansion=((combDiv ? .038f : .023f)+.028f*max(s.lo.w,0.f))*voxel(gas,i).z;
    if (s.streams.x>0) {
        expansion+=1.238f*s.power.w*voxel(pulse,i).x*(s.span.y/s.grid.y)/max(.051f,s.tip.w);
    } else if (s.power.w>0 && s.clock.x<.121f) {
        float3 pos=s.lo.xyz+s.span.xyz*((float3(i)+.5f)/s.grid.xyz);
        float size=s.tip.w+(.53f+.49f*s.span.w)*s.power.w*s.clock.x;
        float3 d=pos-s.tip.xyz;
        float len=length(d);
        float reach=1.f;
        if (s.span.w>0 && len<size*1.47f) reach=pulse_radius(d/max(1.e-5f,len),s);
        float fall=(1-smoothstep(.18f,1.f,len/(reach*size)))*reach;
        float drive=1-smoothstep(.021f,.12f,s.clock.x);
        expansion+=1.61f*s.power.w*drive*fall*(s.span.y/s.grid.y)/size;
    }
    rhs.write(half4(.5f*div-expansion),i);
    p.write(0,i);
}
float pressure(Grid p,Skin shape,uint3 j,float own) {
    return shape.read(j).x>.99f ? own : voxel(p,j).x;
}
kernel void poisson_fire(constant FireBox &s [[buffer(0)]],Grid p [[texture(0)]],Grid rhs [[texture(1)]],
                         Skin shape [[texture(2)]],Output dst [[texture(3)]],uint3 i [[thread_position_in_grid]]) {
    Near n=nearby(i,s.grid.xyz);
    float d=voxel(p,i).x;
    float sum=pressure(p,shape,n.l,d)+pressure(p,shape,n.r,d)+pressure(p,shape,n.b,d)
             +pressure(p,shape,n.t,d)+pressure(p,shape,n.f,d)+pressure(p,shape,n.k,d);
    float ans=shape.read(i).x>.99f ? 0.f : (sum-voxel(rhs,i).x)/6;
    dst.write(half4(ans),i);
}
kernel void project_fire(constant FireBox &s [[buffer(0)]],Grid u [[texture(0)]],Grid p [[texture(1)]],
                         Skin shape [[texture(2)]],Output dst [[texture(3)]],uint3 i [[thread_position_in_grid]]) {
    Near n=nearby(i,s.grid.xyz);
    float d=voxel(p,i).x;
    float3 grad=float3(pressure(p,shape,n.r,d)-pressure(p,shape,n.l,d),
                       pressure(p,shape,n.t,d)-pressure(p,shape,n.b,d),
                       pressure(p,shape,n.k,d)-pressure(p,shape,n.f,d));
    float4 wind=voxel(u,i);
    wind.xyz=walls(wind.xyz-.5f*grad,i,s);
    if (shape.read(i).x>.99f) wind=0;
    dst.write(half4(wind),i);
}
