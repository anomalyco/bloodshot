// AetherVol volumetric ray transport: Jendersie & d'Eon (2023) HG+Draine phase (MIT),
// conservative DDA raymarch (R1/R2), unbiased null-scattering (R3), and hybrid (R4).

// Compiled in both Metal libraries. All transport paths take their pose,
// emission, exact conical support and Beer attenuation from this definition.
#ifdef AE_PREPASS
constant float pi = 3.14159265358979323846f;
struct Object {
    float4 x, y, z, origin, base, emit, medium, finish;
    float4 optic, detail, maps, pbr, coat, film, closeX, closeY, closeZ, closeOrigin, cone, lamp, media, scatter;
    float4 fuzz, surface, aux_maps, spec_tint;
    float4 nx, ny, nz;
    uint4 span, label;
};
static_assert(sizeof(Object) == 496, "Object ABI");
#endif

struct AeExhaust {
    float3 origin, axis, j;
    float r0, r1, len, sigma, core, cells, clock;
    float3 sheath;
    float speed;
};
inline AeExhaust ae_pose(device const Object &o, float time) {
    float4 size = mix(o.cone,o.scatter,time);
    float seed = mix(o.optic.w,o.lamp.x,time);
    return AeExhaust{mix(o.origin.xyz,o.closeOrigin.xyz,time), normalize(mix(o.base.xyz,o.media.xyz,time)),
                     mix(o.emit.xyz,o.medium.xyz,time), size.x,size.y,size.z,size.w,
                     mix(o.base.w,o.emit.w,time),mix(o.detail.y,o.lamp.y,time),
                     fract(.61803399f*seed)-mix(o.detail.w,o.media.w,time),
                     mix(o.fuzz.xyz,o.surface.xyz,time),mix(o.fuzz.w,o.surface.w,time)};
}
inline float ae_radius(AeExhaust e,float z) { return mix(e.r0,e.r1,z); }

// Intersect the axial slab, then solve |p_perp + t*d_perp|² <= (R + t*R')².
// Move the quadratic origin near the nozzle to retain small, distant chords.
// A negative quadratic has just one relevant branch on the positive cone.
inline float2 ae_ex_span(AeExhaust e,float3 p,float3 d,float limit) {
    float3 v=p-e.origin;
    float z=dot(v,e.axis), dz=dot(d,e.axis), lo=0, hi=limit;
    if (abs(dz)<1.e-7f) {
        if (z<0 || z>e.len) return float2(0);
    } else {
        float a=-z/dz, b=(e.len-z)/dz;
        lo=max(0.f,min(a,b)); hi=min(limit,max(a,b));
        if (hi<=lo) return float2(0);
    }
    float h=clamp(-dot(v,d),lo,hi);
    v+=h*d;
    z=dot(v,e.axis);
    float3 a=d-dz*e.axis, b=v-z*e.axis;
    float r=ae_radius(e,z/e.len), k=dz*(e.r1-e.r0)/e.len;
    float A=dot(a,a)-k*k, B=dot(a,b)-k*r, C=dot(b,b)-r*r;
    if (abs(A)<1.e-7f) {
        if (abs(B)<1.e-10f) { if (C>0) return float2(0); }
        else if (B<0) lo=max(lo,h-.5f*C/B);
        else hi=min(hi,h-.5f*C/B);
    } else {
        float disc=B*B-A*C;
        if (disc<0) return A<0 ? float2(lo,hi) : float2(0);
        float q=-B-copysign(sqrt(disc),B);
        float x=h+q/A, y=h+(q!=0 ? C/q : -B/A);
        if (A>0 || k<0) hi=min(hi,A>0 ? max(x,y) : min(x,y));
        if (A>0 || k>0) lo=max(lo,A>0 ? min(x,y) : max(x,y));
    }
    return hi>lo ? float2(lo,hi) : float2(0);
}
inline float ae_ex_tau(device const Object *obj,AetherUni au,float3 p,float3 d,float limit,float time) {
    float tau=0;
    for (uint i=0;i<min(uint(au.micro.x),4u);++i) {
        AeExhaust e=ae_pose(obj[uint(au.pt0Pos[i])],time);
        if (e.sigma>0) {
            float2 t=ae_ex_span(e,p,d,limit);
            tau+=e.sigma*(t.y-t.x);
        }
    }
    return tau;
}
// Nearest filament on an equally spaced ring. The angular distance uses
// the chord, so the inner ring remains smooth at the axis.
inline float ae_flute(float radius,float angle,float ring,float count,float spread) {
    float offset=(fract(angle*(count/(2*pi))+.5f)-.5f)*(2*pi/count);
    float d2=(radius-ring)*(radius-ring)+2*radius*ring*(1-cos(offset));
    return exp(-d2/(spread*spread));
}

// A co-moving mixing layer on a three-ring nozzle cluster. h and shear
// displacement are in throat radii. Oblique shock cells are nearly fixed
// to the nozzle; the helical modes travel with the slower entrained gas.
inline float3 ae_cluster(AeExhaust e,float z,float3 q) {
    float3 x=normalize(cross(abs(e.axis.y)<.95f ? float3(0,1,0) : float3(1,0,0),e.axis));
    float2 p=float2(dot(q,x),dot(q,cross(e.axis,x)));
    float h=z*e.len/e.r0;
    float run=h+e.clock*e.speed/e.r0;
    float w=run+.22f*sin(.91f*run+1.2f*p.y);
    float2 roll=float2(sin(2.2f*w)+.53f*cos(5.41f*run+1.7f*p.y),
                       cos(2.57f*w)+.57f*sin(6.19f*run-1.8f*p.x));
    float mixIn=smoothstep(0.f,1.4f,h);
    float2 v=p-.076f*mixIn*roll;
    float r=length(v), a=atan2(v.y,v.x+1.e-7f);
    float twist=.09f*sin(2.32f*w)+.035f*sin(5.3f*a-3.7f*w);
    float spread=.104f+.018f*min(4.f,h);
    float jets=ae_flute(r,a+twist-pi/20,.75f,20,spread)
              +ae_flute(r,a-.84f*twist,.414f,10,spread)
              +ae_flute(r,a+twist,.16f,3,spread);
    float b=2*pi*z*e.cells+.22f*sin(2*pi*e.clock);
    float shock=e.cells>0 ? .5f+.5f*cos(b)*cos(8*r+.7f*sin(b)) : 1.f;
    float breakup=sin(5*a+3.2f*w)+.66f*cos(9*a-7.3f*run+4*r)
                 +.42f*sin(17*a+12.1f*w+5*r);
    float shear=mixIn*smoothstep(.46f,.76f,r)*breakup;
    float edge=r-.070f*shear;
    float core=1-smoothstep(e.core,max(e.core+.0001f,1.f),z);
    float sharp=exp(-.27f*h);
    // Hot shock emission decays over the first throat radius. The
    // filaments persist farther downstream in the reacting sheath.
    float hot=exp(-1.85f*h)*saturate(.2f+.55f*jets+.25f*shock)
              *(1-smoothstep(.24f,.78f,r));
    float shape=1-smoothstep(.39f,1.f,edge);
    float radiance=shape*shape*(1+sharp*(1.23f*jets+.34f*shock-.55f));
    radiance+=.07f*(1-smoothstep(.68f,1.f,edge))*max(0.f,.7f+shear);
    radiance+=.32f*sharp*jets*exp(-1.8f*h);
    return mix(e.sheath,e.j,hot)*(core*radiance*(1-smoothstep(.925f,1.f,length(p))));
}
inline float3 ae_emission(AeExhaust e,float z,float3 q) {
    if (e.speed>0) return ae_cluster(e,z,q);
    float rr=dot(q,q);
    // Flat axial core, then a smooth falloff. The source owns the spectrum.
    float core=1.f-smoothstep(e.core,max(e.core+.0001f,1.f),z);
    float rim=saturate(1.f-rr);
    float shock=e.cells>0 ? .5f+.5f*cos(2*pi*(z*e.cells+e.clock)) : 1.f;
    return e.j*(rim*rim*core*mix(shock,1.f,rr));
}
inline float4 ae_ex_at(AeExhaust e,float3 p) {
    float3 v=p-e.origin;
    float h=dot(v,e.axis), z=h/e.len;
    if (z<0 || z>1) return float4(0);
    float3 q=(v-h*e.axis)/ae_radius(e,z);
    float rr=dot(q,q);
    return rr<=1 ? float4(ae_emission(e,z,q),e.sigma) : float4(0);
}
// Uniform axial fraction and disk area. The Jacobian here includes neither
// 4pi nor a cosine: j is isotropic radiance per length, integrated over dV.
inline float3 ae_ex_sample(AeExhaust e,float3 u,thread float3 &pos) {
    float R=ae_radius(e,u.x), a=2*pi*u.z;
    float3 x=normalize(cross(abs(e.axis.y)<.95f ? float3(0,1,0) : float3(1,0,0),e.axis));
    float3 q=sqrt(u.y)*(x*cos(a)+cross(e.axis,x)*sin(a));
    pos=e.origin+e.axis*(u.x*e.len)+R*q;
    return ae_emission(e,u.x,q)*(pi*R*R*e.len);
}

inline uint ae_rng(thread uint &s) {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}
inline float ae_u01(thread uint &s) { return float(ae_rng(s) >> 8u) * 0x1p-24f; }

inline float ae_hg(float mu, float g) {
    float d = max(1e-5f, 1.0f + g * g - 2.0f * g * clamp(mu, -1.0f, 1.0f));
    return ((1.0f - g * g) * (0.25f / pi)) * (rsqrt(d) / d);
}
inline float ae_sample_hg_cos(float xi, float g) {
    if (abs(g) < 1e-3f) return 2.0f * xi - 1.0f;
    float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * xi);
    return clamp((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
}

// [Jendersie and d'Eon 2023] SIGGRAPH 2023 Talks (MIT License)
// Analytic HG + Draine approximate Mie scattering phase function for water droplets (fog/clouds/steam).
inline void ae_hg_draine_params(float d_um, thread float &g_hg, thread float &g_d, thread float &a, thread float &w_d) {
    float d = clamp(d_um, 2.0f, 200.0f);
    g_hg = clamp(exp(-0.0990567f / (d - 1.67154f)), 0.05f, 0.992f);
    g_d  = clamp(exp(-2.20679f / (d + 3.91029f) - 0.428934f), 0.05f, 0.95f);
    a    = clamp(exp(3.62489f - 8.29288f / (d + 5.52825f)), 0.05f, 42.0f);
    w_d  = clamp(exp(-0.599085f / (d - 0.641583f) - 0.665888f), 0.0f, 0.95f);
}
inline float ae_eval_draine_norm(float u, float g, float a, float norm) {
    u = clamp(u, -1.0f, 1.0f);
    float d = max(1e-5f, 1.0f + g * g - 2.0f * g * u);
    return (norm * (1.0f + a * u * u)) * (rsqrt(d) / d);
}
inline float ae_sample_draine_cos(float xi, float g, float a) {
    xi = clamp(xi, 1e-5f, 1.0f - 1e-5f);
    if (g < 0.02f || a < 1e-3f) return ae_sample_hg_cos(xi, g);
    float g2 = g * g, g3 = g * g2, g4 = g2 * g2, g6 = g2 * g4;
    float pgp1_2 = (1.0f + g2) * (1.0f + g2);
    float T1a = -a + a * g4;
    float T1a3 = T1a * T1a * T1a;
    float T2 = -1296.0f * (-1.0f + g2) * (a - a * g2) * T1a * (4.0f * g2 + a * pgp1_2);
    float T3 = 3.0f * g2 * (1.0f + g * (-1.0f + 2.0f * xi)) + a * (2.0f + g2 + g3 * (1.0f + 2.0f * g2) * (-1.0f + 2.0f * xi));
    float T4a = 432.0f * T1a3 + T2 + 432.0f * (a - a * g2) * T3 * T3;
    float T4b = -144.0f * a * g2 + 288.0f * a * g4 - 144.0f * a * g6;
    float T4b3 = T4b * T4b * T4b;
    float disc = max(0.0f, -4.0f * T4b3 + T4a * T4a);
    float T4 = T4a + sqrt(disc);
    float T4p3 = copysign(powr(max(abs(T4), 1e-20f), 1.0f / 3.0f), T4);
    if (abs(T4p3) < 1e-10f) return ae_sample_hg_cos(xi, g);
    const float c2 = 1.25992105f; // 2^(1/3)
    float T6 = (2.0f * T1a + (48.0f * c2 * (-(a * g2) + 2.0f * a * g4 - a * g6)) / T4p3 + T4p3 / (3.0f * c2)) / (a - a * g2);
    float T5 = max(1e-6f, 6.0f * (1.0f + g2) + T6);
    float sT5 = sqrt(T5);
    float inner = max(0.0f, 6.0f * (1.0f + g2) - (8.0f * T3) / (a * (-1.0f + g2) * sT5) - T6);
    float r = -0.5f * sT5 + 0.5f * sqrt(inner);
    float mu = (1.0f + g2 - r * r) / (2.0f * g);
    return ((as_type<uint>(mu) & 0x7f800000u) != 0x7f800000u) ? clamp(mu, -1.0f, 1.0f) : ae_sample_hg_cos(xi, g);
}
struct AePhase {
    float gh, gd, a, wd, dNorm, g, gBack, wBack;
    bool useHgd;
};
// Select a canonical 5 um water-droplet HG+Draine fit (Jendersie & d'Eon 2023)
// for high-albedo steam_only plumes with multi_scatter > 0 when neither an
// explicit droplet_um nor an explicit backward HG lobe is set; dark cold soot
// keeps its authored HG anisotropy.
inline float ae_steam_droplet_um(float d_um, float3 w0, float4 look2, bool steamOnly) {
    if (d_um >= 2.0f || !steamOnly || !(look2.z > 0.0f) || look2.y > 0.0f) return d_um;
    return (dot(w0, float3(0.2126f, 0.7152f, 0.0722f)) >= 0.5f) ? 5.0f : d_um;
}
inline AePhase ae_phase_prep(float g_in, float d_um, float g_back = 0.0f, float w_back = 0.0f) {
    float wb = (w_back > 0.0f) ? clamp(w_back, 0.0f, 1.0f) : 0.0f;
    float gb = (wb > 0.0f) ? clamp(g_back, -0.95f, 0.0f) : 0.0f;
    AePhase ph = { 0, 0, 0, 0, 0, clamp(g_in, -0.95f, 0.95f), gb, wb, d_um >= 2.0f };
    if (ph.useHgd) {
        ae_hg_draine_params(d_um, ph.gh, ph.gd, ph.a, ph.wd);
        float g2 = ph.gd * ph.gd;
        ph.dNorm = (1.0f - g2) / (4.0f * (1.0f + ph.a * (1.0f + 2.0f * g2) / 3.0f) * pi);
    }
    return ph;
}
inline AePhase ae_phase_for(float g_in, float d_um, float3 w0, float4 look2, uint sflags) {
    float dEff = ae_steam_droplet_um(d_um, w0, look2, (sflags & 32u) != 0u);
    return ae_phase_prep(g_in, dEff, look2.x, look2.y);
}
inline float ae_phase_eval_p(float mu, AePhase ph, float relax) {
    if (relax >= 0.99f) return 0.25f / pi;
    float p = ph.useHgd ? ((1.0f - ph.wd) * ae_hg(mu, ph.gh) + ph.wd * ae_eval_draine_norm(mu, ph.gd, ph.a, ph.dNorm))
                        : ae_hg(mu, ph.g);
    if (ph.wBack > 0.0f) p = mix(p, ae_hg(mu, ph.gBack), ph.wBack);
    return mix(p, 0.25f / pi, relax);
}
inline float ae_phase_eval(float mu, float g_in, float d_um, float relax) {
    return ae_phase_eval_p(mu, ae_phase_prep(g_in, d_um), relax);
}
// Energy-conserving MipSH phase: keeps Jendersie & d'Eon (2023) HG+Draine for water
// droplets (d_um >= 2), honors explicit dual-lobe HG when back_weight > 0, and
// otherwise uses the legacy first-moment-preserving dual-lobe HG for g > 0.05.
inline float ae_mipsh_phase(float mu, AePhase ph, float relax) {
    if (relax >= 0.99f) return 0.25f / pi;
    if (ph.useHgd || ph.wBack > 0.0f || ph.g <= 0.05f) return ae_phase_eval_p(mu, ph, relax);
    float s = smoothstep(0.05f, 0.45f, ph.g);
    float wBack = 0.18f * s;
    float gBack = -0.28f * s;
    float gFwd = clamp((ph.g - wBack * gBack) / (1.0f - wBack), ph.g, max(ph.g, 0.84f));
    float p = mix(ae_hg(mu, gFwd), ae_hg(mu, gBack), wBack);
    return mix(p, 0.25f / pi, relax);
}
// Wrenninge (2013) multi-octave phase flattening (b = 0.5, c = 0.5, k = 1..3),
// normalized by sum(b^k) so it integrates to 1 over the sphere.
inline float ae_wrenninge_phase(float mu, AePhase ph) {
    float g0 = ph.useHgd ? mix(ph.gh, ph.gd, ph.wd) : ph.g;
    float pf = (4.0f * ae_hg(mu, g0 * 0.50f) + 2.0f * ae_hg(mu, g0 * 0.25f) + ae_hg(mu, g0 * 0.125f)) * (1.0f / 7.0f);
    if (ph.wBack <= 0.0f) return pf;
    float pb = (4.0f * ae_hg(mu, ph.gBack * 0.50f) + 2.0f * ae_hg(mu, ph.gBack * 0.25f) + ae_hg(mu, ph.gBack * 0.125f)) * (1.0f / 7.0f);
    return mix(pf, pb, ph.wBack);
}
// Schneider (2015) Beer-powder crevice contrast: deepens front- and 3/4-lit billow
// edges while keeping backlit silver-lining (mu > 0.35) and thin wisps intact.
inline float ae_powder(float tauLocal, float mu) {
    float p = 1.0f - exp(-2.0f * max(tauLocal, 0.0f));
    float frontLit = smoothstep(0.35f, -0.55f, mu);
    return mix(1.0f, mix(0.68f, 1.14f, p), 0.78f * frontLit);
}
inline float3 ae_scatter_dir(float3 d, float mu, float phi) {
    float st = sqrt(max(0.0f, 1.0f - mu * mu));
    float3 ref = abs(d.y) < 0.95f ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 t = normalize(cross(ref, d));
    float3 b = cross(d, t);
    float cp, sp = sincos(phi, cp);
    return normalize(t * (st * cp) + b * (st * sp) + d * mu);
}
inline float3 ae_phase_sample_p(float3 d, AePhase ph, float relax, thread uint &rng) {
    float u1 = ae_u01(rng), u2 = ae_u01(rng), u3 = ae_u01(rng);
    float mu;
    if (u3 < relax) {
        mu = 2.0f * u1 - 1.0f;
    } else if (ph.wBack > 0.0f && ae_u01(rng) < ph.wBack) {
        mu = ae_sample_hg_cos(u1, ph.gBack);
    } else if (ph.useHgd) {
        float uc = ae_u01(rng);
        mu = (uc < ph.wd) ? ae_sample_draine_cos(u1, ph.gd, ph.a) : ae_sample_hg_cos(u1, ph.gh);
    } else {
        mu = ae_sample_hg_cos(u1, ph.g);
    }
    return ae_scatter_dir(d, mu, 2.0f * pi * u2);
}

// A normalized dual HG phase. The two lobes preserve the requested first
// moment exactly. A droplet diameter instead fits the two water lobes,
// preserving the Draine first moment E[mu (1 + a mu²)] / E[1 + a mu²].
inline float3 ae_lobes(AetherUni au) {
    float dEff = ae_steam_droplet_um(au.optics.x, au.albedo.rgb, au.ext.look2, (uint(au.mode.y) & 32u) != 0u);
    if (dEff>=2) {
        float h,d,a,w;
        ae_hg_draine_params(dEff,h,d,a,w);
        float m=d*(1.f+a*(3.f+2.f*d*d)/5.f)/(1.f+a*(1.f+2.f*d*d)/3.f);
        return float3(h,m,w);
    }
    if (au.ext.look2.y > 0.0f) {
        return float3(clamp(au.albedo.w, -0.95f, 0.95f),
                      clamp(au.ext.look2.x, -0.95f, 0.0f),
                      clamp(au.ext.look2.y, 0.0f, 1.0f));
    }
    float g=au.albedo.w;
    float delta=copysign(min(.07f,min(abs(g)*.25f,.98f-abs(g))),g);
    return float3(g+delta,g-3*delta,.25f);
}
// Normalized density of a dual HG. At each of the four directional
// orders reconstruct the arriving angular distribution from its first
// moment. Convolution with that HG multiplies each lobe's moment by c.
inline float ae_dual_hg(float mu,float3 l) {
    return mix(ae_hg(mu,l.x),ae_hg(mu,l.y),l.z);
}
inline float ae_angular(float3 d,float3 incoming,float3 lobes) {
    float c=length(incoming);
    if (c<=1.e-6f) return 1.f/(4*pi);
    return ae_dual_hg(dot(d,incoming)/c,float3(lobes.xy*saturate(c),lobes.z));
}
inline float3 ae_sample_phase(float3 rd,float3 lobes,thread uint &rng) {
    float g=ae_u01(rng)<lobes.z ? lobes.y : lobes.x;
    float mu=ae_sample_hg_cos(ae_u01(rng),g);
    return ae_scatter_dir(rd,mu,2*pi*ae_u01(rng));
}

// Delta-Eddington closure after order four. HG's second Legendre moment
// is g². Put that fraction into the unresolved forward delta, leaving
// sigma_s' = sigma_s - forward*medium for the isotropic source. Subtract
// the same amount from extinction: absorption and sigma_tr are unchanged.
// A common forward coefficient keeps the RGB transmittance scalar.
inline float ae_forward(AetherUni au) {
    float3 l=ae_lobes(au);
    float f=mix(l.x,l.y,l.z)>0 ? mix(l.x*l.x,l.y*l.y,l.z) : 0.f;
    return f*min(au.albedo.x,min(au.albedo.y,au.albedo.z));
}


// A narrow HG peak contributes g² to the forward delta. The remaining
// lobe has mean cosine (g-g²)/(1-g²). This preserves both total power
// and the transport mean free path. Leave the broad lobe fully resolved.
inline float ae_spike(float3 l) {
    return l.x>.9f ? l.x*l.x : 0.f;
}

// Importance sample disk area proportional to (1-rr)^2. The area
// density is normalized by 3, so a uniform straight core integrates to
// pi*r²*length*j/3 even with a small number of axial strata.
inline float3 ae_column_sample(AeExhaust e,float3 u,thread float3 &x,thread float &invPdf) {
    // Fluted shoulders can carry appreciable power at the rim. Sample
    // those disks uniformly and use this same PDF in the chord MIS.
    if (e.speed>0) { invPdf=1; return ae_ex_sample(e,u,x); }
    float rim=pow(1-u.y,1.f/3.f);
    u.y=1-rim;
    invPdf=1/(3*rim*rim);
    return ae_ex_sample(e,u,x)*invPdf;
}

// D3 keeps coefficients in inverse centimetres for the half-float
// light hierarchy. Positions and the public optics contract stay in scene units.
inline float ae_density_unit(AetherUni au) { return (uint(au.mode.y)&256u) ? 1000.f : 1.f; }

