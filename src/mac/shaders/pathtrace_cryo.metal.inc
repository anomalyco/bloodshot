// A cold field owns a world-space support independent of the pyro grid.
// One mask per ray, including the subpixel filter skirt. Only the union box
// is tested on a miss. lo.w indexes the scatterer in objects; hi.w is shape.
struct CryoField { float4 lo, hi, origin, axis, bend, flow, medium; };
struct CryoSet {
    float4 lo, hi;
    CryoField field[32];
};
struct CryoRay {
    constant CryoSet *set;
    float2 span;
    float pitch, width;
    uint mask;
};
struct CryoLight {
    float3 incident;
    float until, g;
};

// Shared with solid light connections in pathtrace_light.
float3 visibility(World,device const Object *,device const MapBank &,float3,float3,float,float,float,uint,bool);
float3 point_flux(device const Object &,float3,float,device const MapBank &);
float phase_hg(float,float);

float2 cryo_clip(float3 lo, float3 hi, ray r, float end, float pad) {
    float3 d = select(r.direction,float3(1e-24f),abs(r.direction)<1e-24f);
    float3 a = (lo-r.origin-pad)/d, b = (hi-r.origin+pad)/d;
    return float2(max(r.min_distance,peak(min(a,b))),min(end,-peak(-max(a,b))));
}

// A jet can grow by at most 1.5 ray-cone widths past its physical
// support. Bound this at its farthest corner, including the skirt itself.
float cryo_pad(float3 lo, float3 hi, ray r, float pitch, float width) {
    float far = length(max(abs(lo-r.origin),abs(hi-r.origin)));
    return 1.5f*(width+pitch*far)/max(.05f,1-1.5f*pitch);
}

CryoRay cryo_ray(constant CryoSet &set, ray r, float end, float pitch, float width) {
    CryoRay q = {&set,float2(end,0),pitch,width,0u};
    if (!has_cryo || !set.lo.w) return q;
    if (set.lo.w>1) {
        float pad = cryo_pad(set.lo.xyz,set.hi.xyz,r,pitch,width);
        float2 box = cryo_clip(set.lo.xyz,set.hi.xyz,r,end,pad);
        if (box.y<=box.x) return q;
    }
    for (uint i=0; i<uint(set.lo.w); ++i) {
        constant CryoField &f = set.field[i];
        // Off-axis fields must not move the quadrature nodes of this jet.
        float skirt = f.hi.w==1 ? cryo_pad(f.lo.xyz,f.hi.xyz,r,pitch,width) : 0.f;
        float2 chord = cryo_clip(f.lo.xyz,f.hi.xyz,r,end,skirt);
        if (chord.y<=chord.x) continue;
        q.mask |= 1u<<i;
        q.span.x = min(q.span.x,chord.x);
        q.span.y = max(q.span.y,chord.y);
    }
    return q;
}

float3 cryo_axis(constant CryoField &f, float t) {
    return t*(f.axis.xyz + (1-t)*f.bend.xyz);
}

// Closest point on a continuous quadratic sweep. Initialize from both
// halves so a steeply bending arm can turn back past the outlet.
float4 cryo_coord(constant CryoField &f, float3 p) {
    float3 v = p-f.origin.xyz, d = f.axis.xyz;
    float t = dot(v,d)/dot(d,d);
    if (f.hi.w==2) return float4(v-t*d,t);
    float3 b = f.bend.xyz;
    if (any(b!=0)) {
        float3 m = .5f*d+.25f*b, n = d-m;
        float u = .5f*saturate(dot(v,m)/max(dot(m,m),1e-12f));
        float w = .5f+.5f*saturate(dot(v-m,n)/max(dot(n,n),1e-12f));
        float3 a0 = v-cryo_axis(f,u), a1 = v-cryo_axis(f,w);
        t = dot(a0,a0)<dot(a1,a1) ? u : w;
        for (uint k=0; k<3; ++k) {
            float3 tangent = d+(1-2*t)*b, r = v-cryo_axis(f,t);
            float h = dot(tangent,tangent)+2*dot(r,b);
            if (h>1e-12f) t = saturate(t+clamp(dot(r,tangent)/h,-.25f,.25f));
        }
    } else t = saturate(t);
    return float4(v-cryo_axis(f,t),t);
}

// Radius-controlled quadrature near a core; take larger steps through
// the mixing sheath and skip the empty space between disjoint fields.
float cryo_step(CryoRay q, float3 p, float footprint, float limit) {
    float ds = limit;
    for (uint bits=q.mask; bits; bits&=bits-1) {
        constant CryoField &f = q.set->field[ctz(bits)];
        float gap = peak(max(f.lo.xyz-p,p-f.hi.xyz))-1.5f*footprint;
        if (gap>ds) continue;
        if (gap>1e-5f) { ds = gap; continue; }
        float4 c = cryo_coord(f,p);
        float h = length(c.xyz);
        float radius = max(footprint, f.origin.w+.18f*c.w*f.bend.w);
        if (f.hi.w==2) {
            h = max(0.f,abs(h-f.origin.w)-f.axis.w*(1+5*f.medium.w));
            radius = f.axis.w;
        }
        ds = min(ds,max(gap,.4f*max(radius,h)));
    }
    return ds;
}

// The sky and light marches use the low-frequency profile. Camera rays
// resolve the advected shear and the smaller tearing eddies independently.
float cryo_density(constant CryoField &f, float3 p, float4 c, float fp, float time, bool detail) {
    bool shell = f.hi.w==2;
    float h = length(c.xyz), u = c.w;
    float turb = f.medium.z, tear = f.medium.w;
    float grow = f.bend.w*u;
    float outer = f.axis.w+grow;
    float r = f.origin.w+.18f*grow;
    if (shell) {
        h -= r;
        if (u<0 || u>1 || h<0 || h>outer*(2+5*tear)) return 0;
    } else if (h>=1.5f*max(outer,fp)) return 0;

    float n = 0, fine = 0;
    if (detail && (turb>0 || tear>0)) {
        float3 q = (shell ? p-f.origin.xyz : p)*f.flow.w + f.flow.xyz;
        float3 w = billow(q,.63f*time);
        float scale = fp*f.flow.w;
        n = (2*plasma_noise(w)-1)*(1-smoothstep(.25f,.65f,scale));
        fine = (2*plasma_noise(w*3.14f+1.8f*n)-1)*(1-smoothstep(.09f,.21f,scale));
    }
    if (shell) {
        float x = h/outer;
        float lip = 1+.45f*turb*n;
        float shard = smoothstep(-.18f,.32f,n+.56f*fine);
        float attached = (1-smoothstep(.05f,lip,x))*(1-tear*shard);
        float lift = .85f + .54f*n + tear*(1.4f+3.5f*shard);
        float threadWeight = (.36f*turb+.62f*tear)*smoothstep(.03f,.52f,n-.47f*fine);
        float strand = threadWeight*exp(-sq((x-lift)*3.4f));
        return f.medium.x*(attached+strand)*max(0.f,1+turb*(.57f*n+.36f*fine));
    }
    // Clamp both transverse widths to a ray-cone pixel. The r/r' factors
    // keep integral sigma dr invariant across the subpixel transition.
    float rc = max(r,fp), rs = max(outer,fp);
    float mixIn = smoothstep(0.f,.25f,u);
    float roll = mixIn*turb*(.7f*n+.3f*fine);
    float core = f.medium.x*(r/rc)*(1-smoothstep(.1f,1.f,h/(rc*(1+.16f*roll))));
    float sheath = f.medium.y*(outer/rs)*(1-smoothstep(.12f,1.f,h/(rs*(1+.5f*roll))));
    sheath *= mix(.16f,1.f,mixIn)*max(0.f,1+roll+tear*mixIn*fine);
    return core*(1-smoothstep(.4f,1.f,u)) + sheath*(1-smoothstep(.72f,1.f,u));
}

// Integrate each light chord separately. Center the first steps at the
// local scatterer even in a very long, oblique field. No box, no taps.
float cryo_tau(constant CryoSet &set, float3 p, float3 d, float end) {
    if (!has_cryo || !set.lo.w) return 0;
    ray r(p,d,0.f,end);
    if (set.lo.w>1) {
        float2 root = cryo_clip(set.lo.xyz,set.hi.xyz,r,end,0.f);
        if (root.y<=root.x) return 0;
    }
    float tau = 0;
    for (uint i=0; i<uint(set.lo.w); ++i) {
        constant CryoField &f = set.field[i];
        float2 bounds = cryo_clip(f.lo.xyz,f.hi.xyz,r,end,0.f);
        float t = bounds.x, column = 0;
        for (int j=0; j<16 && t<bounds.y; ++j) {
            float4 c = cryo_coord(f,p+t*d);
            float radius = f.hi.w==2 ? f.axis.w : f.origin.w;
            float h = length(c.xyz);
            if (f.hi.w==2) h = abs(h-f.origin.w-.5f*radius);
            float ds = min(bounds.y-t, max(.72f*max(radius,h), (bounds.y-t)/(16-j)));
            float3 mid = p+(t+.5f*ds)*d;
            column += ds*cryo_density(f,mid,cryo_coord(f,mid),0.f,0.f,false);
            if (tau+column>=10.f) return 10.f;
            t += ds;
        }
        tau += column;
    }
    return tau;
}

// The attenuated forward droplet lobe and two progressively broader
// orders share the same geometric shadow. No term survives a dark set.
float cryo_phase(float mu, float g, float tau) {
    float primary = .88f*phase_hg(mu,g)+.12f*phase_hg(mu,-.23f);
    float tr = exp(-tau), t2 = sqrt(tr), t4 = sqrt(t2);
    return primary*tr + (1-tr)*(.5f*phase_hg(mu,.5f*g)*t2+.25f*phase_hg(mu,.25f*g)*t4);
}

float3 cryo_incident(World scene, device const Object *objects, device const MapBank &bank,
                     constant Camera &cam, constant CryoSet &set, ThermalGrid hot, ThermalGrid soot,
                     ThermalGrid direction, int mode, float3 omega, float3 p, float3 rd,
                     float time, float g, float3 ambient) {
    bool thermal = has_thermal && !is_null_texture(hot);
    float3 sum = 0;
    for (uint i=0; i<uint(cam.limits.y); ++i) {
        device const Object &light = objects[i];
        bool sun = light.finish.w==6;
        if ((!sun && light.finish.w!=8) || light.lamp.x<=0) continue;
        float3 v = sun ? -light.z.xyz : light.origin.xyz-p;
        float d2 = dot(v,v);
        if (d2<1e-12f) continue;
        float3 to = v*rsqrt(d2);
        float dist = sun ? INFINITY : sqrt(d2);
        float3 E = light.lamp.x*(sun ? light.emit.rgb*(2.f/(1+light.cone.x)) : point_flux(light,-to,d2,bank));
        if (peak(E)<=1e-6f) continue;
        E *= visibility(scene,objects,bank,p,to,dist,time,0,sun ? 0u : uint(light.cone.w),false);
        if (peak(E)<=0) continue;
        if (thermal) E *= thermal_shadow(hot,cam,p,to,dist,time,.5f);
        float tau = cryo_tau(set,p,to,dist);
        sum += E*cryo_phase(dot(rd,to),g,tau);
    }

    // Mean of the cosine-power sky across the upper hemisphere. The
    // lower hemisphere receives only the uniform environment component.
    float3 sky = ambient+.5f*cam.dome.rgb/(1+cam.dome.w);
    float3 indirect = max(sky,0.f);
    if (peak(indirect)>0) {
        float3 up = float3(0,1,0);
        indirect *= visibility(scene,objects,bank,p,up,INFINITY,time,0,0u,false);
        if (thermal) indirect *= thermal_shadow(hot,cam,p,up,INFINITY,time,.5f);
    }
    if (thermal && mode>0 && mode!=3 && !is_null_texture(direction)) {
        float3 uv = grid_uv(cam,p);
        if (all(uv>=0) && all(uv<=1)) {
            constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::linear);
            float3 L0 = float3(soot.sample(s,uv,level(0.f)).rgb);
            float4 H = float4(direction.sample(s,uv,level(0.f)));
            // Filtered irradiance is premultiplied by local occupancy.
            // Only MipSH and P1 encode RGB in the directional texture.
            if (mode==2) L0 += H.rgb;
            if (mode==5) L0 = (omega*L0+H.rgb)/(4*pi);
            indirect += max(L0,0.f)*(smoothstep(0.f,.06f,H.w)/max(H.w,1e-4f));
        }
    }
    if (peak(indirect)>0)
        sum += indirect*exp(-.55f*cryo_tau(set,p,float3(0,1,0),INFINITY));
    return sum;
}

// xyz = extinction-weighted source, w = extinction. Cache incident light
// over at most one local radius along this ray. Recompute the density,
// spectral scattering coefficient and guide at every integration step.
float3 ae_cold_column(World,device const Object *,device const MapBank &,constant Camera &,
                      constant CryoSet &,ThermalGrid,AetherUni,float3,float3,float,float);

float4 cryo_sample(World scene, device const Object *objects, device const MapBank &bank,
                   constant Camera &cam, CryoRay q, ThermalGrid hot, ThermalGrid soot,
                   ThermalGrid direction, int mode, float3 omega, ray r, float t, float time,
                   thread CryoLight &cache, thread float3 &normal,AetherUni au) {
    float3 p = r.origin+t*r.direction;
    float fp = t*q.pitch+q.width;
    float sigma = 0, g = 0, width = INFINITY;
    float3 coeff = 0, gradient = 0;
    for (uint bits=q.mask; bits; bits&=bits-1) {
        constant CryoField &f = q.set->field[ctz(bits)];
        float pad = f.hi.w==1 ? 1.5f*fp : 0.f;
        if (any(p<f.lo.xyz-pad) || any(p>f.hi.xyz+pad)) continue;
        device const Object &o = objects[uint(f.lo.w)];
        float4 c = cryo_coord(f,p);
        float a = cryo_density(f,p,c,fp,o.media.w,true);
        if (a<=0) continue;
        sigma += a;
        coeff += a*o.base.rgb;
        // An isolated field keeps its authored phase exactly.
        g = sigma==a ? o.detail.z : mix(g,o.detail.z,a/sigma);
        gradient += a*c.xyz*rsqrt(max(dot(c.xyz,c.xyz),1e-12f));
        width = min(width,f.hi.w==2 ? f.axis.w : max(fp,f.origin.w+.18f*c.w*f.bend.w));
    }
    if (sigma<=1e-6f) return float4(0);
    if (dot(gradient,gradient)>1e-12f) normal = normalize(gradient);
    if (peak(coeff)<=0) return float4(0,0,0,sigma);
    if (t>=cache.until || abs(g-cache.g)>.02f) {
        float3 ambient=has_thermal && (uint(au.mode.y)&64u) ? au.skyRad.rgb : cam.sky.rgb;
        cache.incident = cryo_incident(scene,objects,bank,cam,*q.set,hot,soot,direction,
                                       mode,omega,p,r.direction,time,g,ambient);
        // The local steam cache vanishes outside wet voxels. A detached
        // condensate stream can still see the luminous column directly.
        if (has_thermal && (uint(au.mode.y)&64u) && au.micro.x>0)
            cache.incident+=ae_cold_column(scene,objects,bank,cam,*q.set,hot,au,p,r.direction,time,g);
        cache.until = t+.77f*width;
        cache.g = g;
    }
    return float4(coeff*cache.incident,sigma);
}
