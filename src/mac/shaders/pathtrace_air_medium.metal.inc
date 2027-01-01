// Advect by curl(A): A is a three-component trigonometric potential. Each
// component of curl omits its own axis, so this flow has zero divergence.
float3 billow(float3 q, float t) {
    float3 p=q*1.51f+float3(.19f,-.14f,.11f)*t;
    float3 v=cos(p.yzx+.73f*sin(p.zxy))-sin(p.zxy-.57f*cos(p.yzx));
    float3 b=q+v*.46f+float3(.13f,-.106f,.048f)*t;
    return b+.18f*sin(b.zxy*3.04f+cos(b.yzx*2.37f+.13f*t));
}
// Positive aerosol.w bounds air and the thermal field together. A
// negative value crops the thermal field only; air is unbounded.
// Even a thin pocket far from the lens gets all the equiangular strata.
float2 air_chord(constant Camera &cam,float3 p,float3 d,float end) {
    if (cam.aerosol.w==0) return end>0 ? float2(0,end) : float2(0.f);
    float3 q=cam.aerosol.xyz-p;
    if (any(abs(d)<1e-24f && abs(q)>cam.extent.xyz)) return float2(0.f);
    float3 direction=select(d,float3(1e-24f),abs(d)<1e-24f);
    float3 a=(q-cam.extent.xyz)/direction;
    float3 b=(q+cam.extent.xyz)/direction;
    float3 lo=min(a,b), hi=max(a,b);
    float start=max(0.f,max(lo.x,max(lo.y,lo.z)));
    float stop=min(end,min(hi.x,min(hi.y,hi.z)));
    return stop>start ? float2(start,stop) : float2(0.f);
}
float density(constant Camera &cam, float3 p) {
    float fade=1;
    if (cam.aerosol.w>0 && cam.extent.w>0) {
        float3 rim=1-abs(p-cam.aerosol.xyz)/cam.extent.xyz;
        float3 f=smoothstep(float3(0),float3(cam.extent.w),rim);
        fade=f.x*f.y*f.z;
    }
    if (cam.dust.y==0) return fade;
    float3 q=billow(p*cam.dust.z,cam.dust.w);
    float f=.59f*plasma_noise(q)+.275f*plasma_noise(q*2.71f)+.135f*plasma_noise(q*6.31f);
    float smoke=.20f+1.40f*smoothstep(.26f,.73f,f)+.42f*exp(-abs(f-.49f)*24);
    return fade*mix(1.f,smoke,cam.dust.y);
}
// Continuum attenuation is independent of the emission quadrature. In
// stellar units the plasma falls off radially with a clumpy K component.
template<bool Plasma>
float extinction_density(constant Camera &cam,float3 q) {
    if (Plasma) {
        float inv=1/max(1.f,dot(q,q));
        return inv*inv*(.5f+plasma_noise(q*6.7f));
    }
    return density(cam,q);
}

// Kettunen et al., 2021, eqs. 31–32, 37–39. A shifted equidistant comb
// integrates the affine endpoint control variate exactly: its SUM over
// the M nodes is (1/2-u)(rho_end-rho_start), regardless of M.
template<bool Plasma>
float comb_transmission(constant Camera &cam,float3 origin,float3 delta,float tau,uint M,uint2 stream) {
    uint seed=stream.x, order=stream.y;
    if (tau<=0 || M==0) return 1;
    tau=min(tau,1e12f);
    float ends=extinction_density<Plasma>(cam,origin+delta)-extinction_density<Plasma>(cam,origin);
    // Bound the deterministic endpoint control variate so (.5-u)*ends cannot
    // push y=-tau*sum/M above +10 and overflow exp(y); E[.5-u]=0 stays exact.
    float maxEnds=20.f*float(M)/tau;
    ends=clamp(ends,-maxEnds,maxEnds);
    // BK roulette, K=c=2. In optically thin air the Taylor residual
    // shrinks quadratically. Reduce its sampling probability, not its
    // weight. Each comb rotation is independent of this draw.
    float survival=clamp(tau*.15f,1.f/64,.1f);
    bool correct=uniform01(order^0x6d2b79f5u)<survival;
    float3 x=0, product=0, series=0;
    [[unroll(1)]] for (uint k=0;;++k) {
        float u=uniform01(seed+0x9e3779b9u*(k+1));
        float sum=(.5f-u)*ends;
        [[unroll(1)]] for (uint i=0;i<M;++i)
            sum+=extinction_density<Plasma>(cam,origin+delta*((i+u)/M));
        float y=-tau*(sum/M);
        if (!correct) return exp(y);
        if (k<2) { x[k]=y; continue; }
        if (k==2) {
            x.z=y;
            // Three cyclic choices of sampled pivot. U means of orders
            // 1 and 2 are (a+b)/2 and ab. Q1=Q2=survival.
            float3 a=x.yzx-x, b=x.zxy-x;
            float scale=.5f/survival;
            product=clamp(scale*a*b,-1e20f,1e20f);
            series=clamp(1+scale*(a+b)+product,-1e20f,1e20f);
        } else {
            // Keep all three pivots for the tail. Each independent new
            // factor has conditional mean -tau_true-pivot. The k in the
            // factorial cancels k/2 from continuation. No biased order cap,
            // no per-ray arrays or factorials, even on a long free flight.
            product=clamp(product*(.5f*(y-x)),-1e20f,1e20f);
            series=clamp(series+product,-1e20f,1e20f);
        }
        if (uniform01((order^0x85ebca6bu)+k)*(k+1)>=2) break;
    }
    return clamp(dot(exp(x),series)/3,-1e12f,1e12f);
}
float air_segment(constant Camera &cam,float3 p,float3 d,float length,uint2 seed,uint taps) {
    if (cam.aerosol.w>0) {
        float2 interval=air_chord(cam,p,d,length);
        p+=d*interval.x;
        length=interval.y-interval.x;
    }
    if (length<=0) return 1;
    float tau=(cam.air.x+cam.air.y)*length;
    if (tau<=0) return 1;
    if (!cam.dust.y && !(cam.aerosol.w>0 && cam.extent.w>0)) return exp(-tau);
    return comb_transmission<false>(cam,p,d*length,tau,taps,seed);
}
float transmittance(constant Camera &cam,float3 p,float3 d,float length,uint2 seed) {
    if (!has_volumetrics || cam.air.x+cam.air.y==0) return 1;
    float dist=min(length,cam.air.w);
    // At most one tap per nominal density period or ~0.045 variable
    // optical depth. Budget from the segment, never from a random pilot.
    float tau=dist*(cam.air.x+cam.air.y);
    uint taps=uint(clamp(ceil(min(dist*cam.dust.z,22*tau*max(cam.dust.y,cam.extent.w))),2.f,8.f));
    return air_segment(cam,p,d,dist,seed,taps);
}
inline float air_billow_fbm(float3 q, float t) {
    float3 b=billow(q,t);
    return .59f*plasma_noise(b)+.275f*plasma_noise(b*2.71f)+.135f*plasma_noise(b*6.31f);
}
// Variance-preserving two-phase periodic crossfade weights and phase times: (t0, t1, w0, w1).
inline float4 loop_phase_weights(float time_s, float loop_hz) {
    float period=1.f/loop_hz;
    float x=time_s*loop_hz;
    float u0=x-floor(x);
    float u1=u0+0.5f;
    u1-=floor(u1);
    float s=sin(pi*u0);
    float w0=s*s, w1=1.f-w0;
    return float4(u0*period,u1*period,w0,w1);
}
inline float air_density_ext(constant Camera &cam,constant TraceExtra &extra,float3 p) {
    if (extra.air0.z==0.f && extra.air1.x==0.f) return density(cam,p);
    float fade=1.f;
    if (cam.aerosol.w>0 && cam.extent.w>0) {
        float3 rim=1-abs(p-cam.aerosol.xyz)/cam.extent.xyz;
        float3 f=smoothstep(float3(0),float3(cam.extent.w),rim);
        fade=f.x*f.y*f.z;
    }
    if (extra.air0.z>0.f) {
        float e=-extra.air0.z*max(0.f,p.y-extra.air0.w);
        if (e<-80.f) return 0.f;
        fade*=exp(e);
    }
    if (cam.dust.y==0 || fade<=0.f) return fade;
    float3 q=p*cam.dust.z;
    float f;
    if (extra.air1.x>0.f) {
        float4 lp=loop_phase_weights(cam.dust.w,extra.air1.x);
        float n0=air_billow_fbm(q,lp.x);
        float n1=air_billow_fbm(q+float3(17.3f,5.7f,-11.9f),lp.y);
        f=saturate(0.5f+(lp.z*(n0-0.5f)+lp.w*(n1-0.5f))/sqrt(lp.z*lp.z+lp.w*lp.w));
    } else {
        f=air_billow_fbm(q,cam.dust.w);
    }
    float smoke=.20f+1.40f*smoothstep(.26f,.73f,f)+.42f*exp(-abs(f-.49f)*24);
    return fade*mix(1.f,smoke,cam.dust.y);
}
inline float air_exp_above_mean(float k,float a,float b) {
    float u0=-k*a, u1=-k*b;
    float um=max(u0,u1);
    if (um<-80.f) return 0.f;
    float du=abs(u0-u1);
    float phi=du<1e-4f ? (1.f-0.5f*du+du*du*(1.f/6.f)) : ((1.f-exp(-min(du,80.f)))/du);
    return exp(um)*phi;
}
inline float air_height_mean(float k,float y0,float y1) {
    if (y0<=0.f && y1<=0.f) return 1.f;
    if (y0>=0.f && y1>=0.f) return air_exp_above_mean(k,y0,y1);
    float s=-y0/(y1-y0);
    if (y0<0.f) return s+(1.f-s)*air_exp_above_mean(k,0.f,y1);
    return s*air_exp_above_mean(k,y0,0.f)+(1.f-s);
}
// Strictly bounded [0, 1] stratified transmittance for the 1-sample-per-texel
// post-denoise scatter_air pass (where unbiased comb_transmission BK roulette
// cannot be averaged across spp and would emit negative or >1 16x16 tiles) and
// for camera samples and extended Air3D modes. Indirect transport and
// measure_transport keep air_segment for ordinary heterogeneous air.
float air_segment_bounded(constant Camera &cam,constant TraceExtra &extra,float3 p,float3 d,float length,uint2 seed,uint taps) {
    if (cam.aerosol.w>0) {
        float2 interval=air_chord(cam,p,d,length);
        p+=d*interval.x;
        length=interval.y-interval.x;
    }
    if (!(length>0.f)) return 1.f;
    float tau=(cam.air.x+cam.air.y)*length;
    if (!(tau>0.f)) return 1.f;
    tau=min(tau,1e12f);
    if (!cam.dust.y && !(cam.aerosol.w>0 && cam.extent.w>0)) {
        if (extra.air0.z>0.f)
            tau*=air_height_mean(extra.air0.z,p.y-extra.air0.w,p.y+d.y*length-extra.air0.w);
        return tau>88.f ? 0.f : exp(-max(0.f,tau));
    }
    uint M=max(taps,8u);
    float u=extra.air1.y>0.f ? 0.5f : uniform01(seed.x);
    float sum=0.f;
    [[unroll(1)]] for (uint i=0;i<M;++i)
        sum+=air_density_ext(cam,extra,p+d*(length*((float(i)+u)/float(M))));
    if (!(sum>0.f)) return 1.f;
    float od=tau*(sum/float(M));
    return od>88.f ? 0.f : exp(-max(0.f,od));
}
float air_segment_ext(constant Camera &cam,constant TraceExtra &extra,float3 p,float3 d,float length,uint2 seed,uint taps) {
    if (extra.air0.z==0.f && extra.air1.x==0.f && extra.air1.y==0.f)
        return air_segment(cam,p,d,length,seed,taps);
    return air_segment_bounded(cam,extra,p,d,length,seed,taps);
}
float air_transmittance_bounded(constant Camera &cam,constant TraceExtra &extra,float3 p,float3 d,float length,uint2 seed) {
    if (!has_volumetrics || cam.air.x+cam.air.y==0) return 1.f;
    float dist=min(length,cam.air.w);
    float tau=dist*(cam.air.x+cam.air.y);
    uint taps=uint(clamp(ceil(min(dist*cam.dust.z,22*tau*max(cam.dust.y,cam.extent.w))),2.f,8.f));
    return air_segment_bounded(cam,extra,p,d,dist,seed,taps);
}
// Source samples share a density rotation and the remaining distance budget
// on this leg. A null extra disables air for already-accounted indirect rays.
struct AirSegment {
    constant Camera *cam;
    constant TraceExtra *extra;
    float reach;
    uint2 key;
    float start; // pass_panes rewinds the returned ray by this distance
};
inline float air_to(AirSegment air,ray r,float t) {
    if (!air.extra) return 1.f;
    return air_transmittance_bounded(*air.cam,*air.extra,r.origin+air.start*r.direction,r.direction,
        clamp(t-air.start,0.f,air.reach),air.key);
}
float air_transmittance_ext(constant Camera &cam,constant TraceExtra &extra,float3 p,float3 d,float length,uint2 seed) {
    if (!has_volumetrics || cam.air.x+cam.air.y==0) return 1;
    if (extra.air0.z==0.f && extra.air1.x==0.f && extra.air1.y==0.f)
        return transmittance(cam,p,d,length,seed);
    return air_transmittance_bounded(cam,extra,p,d,length,seed);
}
// Backtrace a folded sheet in the local frame of a puff. Each planar
// shear and each radius-dependent rotation has unit Jacobian. The three
// neighbouring folds fan apart at the tip and wind around a vortex pair.
float2 eddy(float2 p,float2 axis,float strength) {
    float2 d=p-axis;
    float a=strength/(.065f+dot(d,d));
    float ca; float sa=sincos(a,ca);
    return axis+ca*d+sa*float2(-d.y,d.x);
}
float mist_density(float3 q,float roll,float seed) {
    float core=saturate(1-dot(q,q));
    if (core<=0.f) return 0.f;
    float a=seed+.47f*roll;
    float3 p=q;
    // Small eddies act last in time, first on the way back to the source.
    // Distort the contour as well as the wisps inside it.
    float3 b=float3(q.xy,.033f*q.z)+float3(.018f,-.035f,.04f)*roll;
    float2 curls=.012f*float2(plasma_noise(121*b+seed),plasma_noise(139*b-seed));
    curls+=.032f*float2(plasma_noise(29*b+seed),plasma_noise(31*b-seed));
    curls+=.085f*float2(plasma_noise(9*b+seed),plasma_noise(11*b-seed));
    p.xy+=.811f*(curls-.063f);
    p.xy+=.037f*sin(11*p.yx+cos(7*p.xy+seed)+a)+.008f*sin(53*p.yx+.12f*p.z-a);
    p.x+=.10f*sin(p.y*6+.086f*p.z-a);
    p.y+=.213f*sin(5*p.x+.108f*p.z+seed)+.076f*sin(10*p.x+.38f*p.z+a);
    p.xy=eddy(p.xy,float2(-.32f,.055f+.018f*p.z),.327f+.372f*roll);
    p.xy=eddy(p.xy,float2(.31f,-.053f+.08f*cos(2*a)), -.363f-.352f*roll);
    p.xy+=.067f*sin(15*p.yx+1.7f*sin(6*p.xy+.14f*p.z)+a);
    p.xy=eddy(p.xy,float2(.19f*cos(a),.103f*sin(seed)),.125f+.137f*roll);
    p.xy+=.021f*sin(49*p.yx+1.36f*cos(23*p.xy+seed)+a);
    p.xy+=.007f*cos(119*p.yx+.8f*sin(47*p.xy+seed)+a);
    float w=p.y+.04f*sin(12*p.x+seed)+.019f*p.z;
    // Skip trig and narrow Gaussian exp2 terms once every omitted term is < 2e-8.
    float total=.001f;
    if (abs(w)<=1.30f) {
        float w2=sq(w);
        total+=.187f*exp2(-17.f*w2);
        if (w>-.70f && w<.60f) {
            float wisp=w+.064f+.153f*sin(6.23f*p.x+.06f*p.z+a);
            float wisp2=sq(wisp);
            if (w2<.22f) total+=.479f*exp2(-115.f*w2);
            if (wisp2<.22f) total+=.24f*exp2(-115.f*wisp2);
            if (w>-.37f && w<.21f) {
                float group=.5f+.5f*cos(10*p.x+.39f*p.z-a);
                float edge2=sq(w-.017f-.098f*group);
                float wg2=sq(wisp+.093f*group);
                if (w2<.015f) {
                    total+=1.27f*exp2(-1921.f*w2);
                    if (w2<.0016f) total+=2.98f*exp2(-18300.f*w2);
                }
                if (edge2<.0065f) total+=1.36f*exp2(-4600.f*edge2);
                if (wisp2<.0065f) total+=1.23f*exp2(-4190.f*wisp2);
                if (wg2<.0035f) total+=.91f*exp2(-8230.f*wg2);
            }
        }
    }
    return core*total*exp2(-2.26f*p.z*p.z);
}
// Clip each ray to the actual ellipsoid and to the *next* interface.
// Local distance u maps to world distance via inv. Roots are formed at
// closest approach to avoid subtracting tiny chords from a long eye ray.
inline float volume_exclude_mask(constant float4 *excl,uint count,float3 p) {
    float m=1.f;
    uint n=min(count,16u);
    for (uint k=0u;k<n;++k) {
        uint b=k*4u;
        float3 q=float3(dot(excl[b].xyz,p)+excl[b].w,
                        dot(excl[b+1u].xyz,p)+excl[b+1u].w,
                        dot(excl[b+2u].xyz,p)+excl[b+2u].w);
        float4 e=excl[b+3u];
        float3 out=max(abs(q)-e.xyz,float3(0.f));
        float d2=dot(out,out);
        if (d2<=0.f) return 0.f;
        if (e.w>0.f && d2<e.w*e.w)
            m=min(m,smoothstep(0.f,e.w,sqrt(d2)));
    }
    return m;
}
inline float2 fog_fbm_eval(float3 q, float t, float foot) {
    float3 d = q + float3(0.085f, -0.008f, 0.032f) * t;
    d += 0.46f * (sin(d.zxy * 1.15f + float3(0.04f, -0.03f, 0.025f) * t) + 0.5f * cos(d.yzx * 1.9f - 0.03f * t));
    float vis0 = 1.f - smoothstep(0.55f, 1.65f, foot);
    float vis1 = 1.f - smoothstep(0.55f, 1.65f, foot * 2.13f);
    float vis2 = 1.f - smoothstep(0.55f, 1.65f, foot * 4.37f);
    float o0 = vis0 > 0.f ? mix(0.5f, plasma_noise(d), vis0) : 0.5f;
    float o1 = vis1 > 0.f ? mix(0.5f, plasma_noise(d * 2.13f), vis1) : 0.5f;
    float o2 = vis2 > 0.f ? mix(0.5f, plasma_noise(d * 4.37f), vis2) : 0.5f;
    float ab0 = vis0 > 0.f ? mix(0.5f, plasma_noise(d + float3(0.f, 0.62f, 0.f)), vis0) : 0.5f;
    float ab1 = vis1 > 0.f ? mix(0.5f, plasma_noise(d * 2.13f + float3(0.f, 0.85f, 0.f)), vis1) : 0.5f;
    float above = 0.68f * ab0 + 0.32f * ab1;
    return float2(0.56f * o0 + 0.29f * o1 + 0.15f * o2, above);
}
inline float2 fog_fbm(float3 q, float time_s, float loop_hz, float foot) {
    if (loop_hz <= 0.f) return fog_fbm_eval(q, time_s, foot);
    float4 lp = loop_phase_weights(time_s, loop_hz);
    float2 n0 = fog_fbm_eval(q, lp.x, foot);
    float2 n1 = fog_fbm_eval(q + float3(17.3f, 5.7f, -11.9f), lp.y, foot);
    float inv = 1.f / sqrt(lp.z * lp.z + lp.w * lp.w);
    return saturate(0.5f + (lp.z * (n0 - 0.5f) + lp.w * (n1 - 0.5f)) * inv);
}
inline float fog_log1p(float x) {
    return abs(x) < 1e-3f ? (x * (1.f - x * (0.5f - x * (1.f / 3.f)))) : log(1.f + x);
}
inline float fog_expm1(float x) {
    return abs(x) < 1e-3f ? (x * (1.f + x * (0.5f + x * (1.f / 6.f)))) : (exp(x) - 1.f);
}
inline float fog_analytic_tau(float density, float falloff, float baseY, float3 origin, float3 dir, float ta, float tb) {
    float len = tb - ta;
    if (len <= 0.f) return 0.f;
    if (falloff <= 0.f) return min(density * len, 1e30f);
    float u0 = -falloff * (origin.y + ta * dir.y - baseY);
    float u1 = -falloff * (origin.y + tb * dir.y - baseY);
    float um = max(u0, u1);
    if (um < -80.f) return 0.f;
    if (um > 80.f) return 1e30f;
    float du = abs(u0 - u1);
    float phi = du < 1e-4f ? (1.f - 0.5f * du + du * du * (1.f / 6.f)) : ((1.f - exp(-min(du, 80.f))) / du);
    float base = density * (len * phi);
    if (um > 0.f && base >= 1e30f * exp(-um)) return 1e30f;
    return min(base * exp(um), 1e30f);
}
// Closed-form inverse of fog_analytic_tau(..., t0, t) = target for target in [0, tauTotal].
inline float fog_inv_tau(float density, float falloff, float baseY, float originY, float dirY,
                         float t0, float t1, float tauTotal, float target) {
    if (target <= 0.f) return t0;
    if (target >= tauTotal) return t1;
    if (falloff <= 0.f) return clamp(t0 + target / density, t0, t1);
    float u0 = -falloff * (originY + t0 * dirY - baseY);
    float u1 = -falloff * (originY + t1 * dirY - baseY);
    float a = -falloff * dirY;
    float du = abs(u1 - u0);
    if (du < 1e-4f || abs(a) < 1e-30f) {
        if (max(u0, u1) > 80.f || tauTotal >= 1e30f) return t0;
        return clamp(t0 + (target / tauTotal) * (t1 - t0), t0, t1);
    }
    if (a > 0.f) {
        // Descending into denser fog: exp(u) = exp(u0) + (a / density) * target in log-space
        // so extreme altitudes (u0 << -80) and depths (u1 >> 80) neither underflow nor overflow.
        if (target < 1e-37f) return t0;
        float lc = log(a) + log(target) - log(max(density, 1e-37f));
        if (lc < u0) {
            float d = lc - u0;
            float duT = d < -80.f ? 0.f : fog_log1p(exp(d));
            return clamp(t0 + duT / a, t0, t1);
        }
        float d = u0 - lc;
        float u = lc + (d < -80.f ? 0.f : fog_log1p(exp(d)));
        float t = (u - u0 <= u1 - u) ? (t0 + (u - u0) / a) : (t1 + (u - u1) / a);
        return clamp(t, t0, t1);
    }
    // Ascending out of fog: 1 - exp(-b * (t - t0)) = (target / tauTotal) * (1 - exp(-du)).
    float b = -a;
    if (u0 > 80.f || tauTotal >= 1e30f) {
        if (target < 1e-37f) return t0;
        float d = log(b) + log(target) - log(max(density, 1e-37f)) - u0;
        if (d < -80.f) return t0;
        float r = min(exp(min(d, 0.f)), 1.f - 1e-7f);
        return clamp(t0 - fog_log1p(-r) / b, t0, t1);
    }
    float f = clamp(target / tauTotal, 0.f, 1.f);
    float em = du > 80.f ? 0.f : exp(-du);
    float oneMinusEm = du > 80.f ? 1.f : -fog_expm1(-du);
    float r = f * oneMinusEm;
    float duT = r < 0.5f ? -fog_log1p(-r) : -log(max((1.f - f) + f * em, 1e-37f));
    return clamp(t0 + duT / b, t0, t1);
}
// Closed-form exponential + height-falloff distance fog along [max(0, start_m - priorDist), tHit].
// Uses max(u0, u1) and du = |u0 - u1| >= 0 so exp(-du) never overflows in either direction.
float3 analytic_fog(constant TraceExtra &extra, device const Object *objects, uint lightCount,
                    float3 origin, float3 dir, float tHit, thread float &opacity,
                    float priorDist = 0.f, float priorOp = 0.f,
                    float3 skyHaze = float3(0.f), float skyBlend = 0.f) {
    opacity = 0.f;
    float density = extra.fog0.x, falloff = extra.fog0.y, baseY = extra.fog0.z, t0 = max(0.f, extra.fog0.w - priorDist);
    float maxOp = extra.fog1.w;
    if (extra.fog4.z > 0.f) tHit = min(tHit, max(0.f, extra.fog4.z - priorDist));
    if (density <= 0.f || maxOp <= 0.f || priorOp >= maxOp || tHit <= t0) return float3(0.f);
    float variation = extra.fog3.z;
    float raw, meanShade = 1.f;
    if (variation <= 0.f) {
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
        raw = tau > 80.f ? 1.f : (1.f - exp(-max(0.f, tau)));
    } else {
        float t1 = min(tHit, 1e20f);
        float tauTotal = fog_analytic_tau(density, falloff, baseY, origin, dir, t0, t1);
        if (!(tauTotal > 0.f)) return float3(0.f);
        if (tauTotal <= 1e-6f) {
            raw = 1.f - exp(-tauTotal);
        } else {
            // March in cumulative analytic optical depth so all 24 steps land inside the
            // actual fog mass (even far past 6 / density from an elevated camera) and each
            // segment carries its exact analytic optical depth dtauBase (converging to the
            // closed-form integral as variation -> 0 with no rings or opacity loss).
            const float tauCap = 12.f, tauScale = 0.75f;
            float tauEnd = min(tauTotal, tauCap);
            float L = fog_log1p(tauEnd / tauScale);
            float freq = extra.fog3.w, timeS = extra.fog4.x, loopHz = extra.fog4.y;
            float tr = 1.f, shadeSum = 0.f;
            float tauA = 0.f, ta = t0;
            [[unroll(1)]] for (uint k = 0u; k < 24u; ++k) {
                float tauB = k == 23u ? tauEnd : (tauScale * fog_expm1((float(k + 1u) * (1.f / 24.f)) * L));
                float dtauBase = max(0.f, tauB - tauA);
                float tauMid = 0.5f * (tauA + tauB);
                float tb = max(ta, fog_inv_tau(density, falloff, baseY, origin.y, dir.y, t0, t1, tauTotal, tauB));
                float tMid = clamp(fog_inv_tau(density, falloff, baseY, origin.y, dir.y, t0, t1, tauTotal, tauMid), ta, tb);
                float3 pm = origin + dir * tMid;
                float dtEff = tb - ta;
                if (falloff > 0.f) {
                    float uMid = -falloff * (pm.y - baseY);
                    if (uMid > 80.f) {
                        dtEff = 0.f;
                    } else if (uMid > -80.f) {
                        float sigmaMid = density * exp(uMid);
                        if (sigmaMid > 1e-30f) dtEff = min(dtEff, dtauBase / sigmaMid);
                    }
                }
                // Fade modulation smoothly into the unmodulated analytic tail past tauCap.
                float varEff = variation * (1.f - smoothstep(8.f, tauCap, tauMid));
                float2 ns = fog_fbm(float3(pm.x, pm.y * 2.8f, pm.z) * freq, timeS, loopHz, dtEff * freq * 0.28f);
                float bank = 0.04f + 2.15f * smoothstep(0.28f, 0.72f, ns.x);
                float dtau = clamp(dtauBase * mix(1.f, bank, varEff), 0.f, 80.f);
                float stepTr = exp(-dtau);
                float stepA = 1.f - stepTr;
                float shade = 0.42f + 1.16f * smoothstep(0.22f, 0.78f, 1.f - ns.y);
                float lit = mix(1.f, shade, varEff * 0.90f);
                shadeSum += tr * stepA * lit;
                tr *= stepTr;
                tauA = tauB;
                ta = tb;
                if (tr < 1e-4f) break;
            }
            if (tauTotal > tauEnd && tr >= 1e-4f) {
                float tauTail = tauTotal - tauEnd;
                float tailTr = tauTail > 80.f ? 0.f : exp(-tauTail);
                float tailA = 1.f - tailTr;
                shadeSum += tr * tailA;
                tr *= tailTr;
            }
            raw = 1.f - tr;
            meanShade = raw > 1e-6f ? (shadeSum / raw) : 1.f;
        }
    }
    float rem = 1.f - priorOp;
    float totalOp = min(maxOp, priorOp + rem * raw);
    opacity = rem > 1e-6f ? max(0.f, (totalOp - priorOp) / rem) : 0.f;
    if (opacity <= 0.f) return float3(0.f);
    float3 baseCol = skyBlend > 0.f ? mix(extra.fog1.rgb, skyHaze, skyBlend) : extra.fog1.rgb;
    float3 inscatter = variation > 0.f ? (baseCol * meanShade) : baseCol;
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
float mist_column(device const Object &o,ray r,float end,float time,float phase,
                  constant float4 *excl=nullptr,uint exclCount=0u,thread float *tMid=nullptr) {
    float3 center=mix(o.origin.xyz,o.closeOrigin.xyz,time);
    float3x3 T=float3x3(o.nx.xyz,o.ny.xyz,o.nz.xyz);
    float3 p=(r.origin-center)*T, d=r.direction*T;
    float dd=clamp(dot(d,d),1e-24f,1e38f);
    float inv=rsqrt(dd);
    d*=inv;
    float t=dot(p,d);
    float3 h=p-d*t;
    float k=1-dot(h,h);
    if (k<=0) return 0;
    float sk=sqrt(k), rInv=dd*inv;
    float a=max(-sk,t+r.min_distance*rInv);
    float b=min(sk,t+end*rInv);
    if (b<=a) return 0;
    if (tMid) *tMid=max(0.f,(.5f*(a+b)-t)*inv);
    // Exact integral of (k-u²)² about the interval midpoint.
    float m=sq(.5f*(a+b)), v=sq(.5f*(b-a));
    float smoothMass=sq(k-m)+(2*m-2*k/3.f)*v+.2f*v*v;
    float span=(b-a)*inv;
    if (exclCount>0u) {
        float seed=6.2831853f*fract(o.cone.z*.618034f);
        uint n=o.cone.y ? clamp(uint(ceil(24.f*min(abs(o.cone.y),1.f))),16u,24u) : 16u;
        float invN=1.f/float(n);
        float mass=0;
        [[unroll(1)]] for (uint j=0;j<n;j++) {
            float u=mix(a,b,(float(j)+phase)*invN);
            float3 wp=r.origin+r.direction*((u-t)*inv);
            float keep=volume_exclude_mask(excl,exclCount,wp);
            if (keep<=0.f) continue;
            float sm=sq(k-u*u);
            float val=o.cone.y ? mix(sm,mist_density(h+d*u,o.cone.x,seed),o.cone.y) : sm;
            mass+=val*keep;
        }
        return span*(mass*invN);
    }
    if (!o.cone.y) return span*smoothMass;
    float seed=6.2831853f*fract(o.cone.z*.618034f);
    // Scale stratified tap count with the wisp blend weight; std stays <= the full-weight budget.
    uint n=clamp(uint(ceil(24.f*min(abs(o.cone.y),1.f))),4u,24u);
    float invN=1.f/float(n);
    float mass=0;
    [[unroll(1)]] for (uint j=0;j<n;j++) {
        float u=mix(a,b,(float(j)+phase)*invN);
        mass+=mist_density(h+d*u,o.cone.x,seed);
    }
    return span*mix(smoothMass,mass*invN,o.cone.y);
}
// Optical depths add exactly. For a common incident fill the source
// integral is exact as well; otherwise use its thin-mixture mean.
float3 mist_transmittance(device const Object *objects,float2 fields,ray r,float end,float time,float phase) {
    float3 tau=0;
    for (uint j=0;j<uint(fields.y);++j) {
        device const Object &o=objects[uint(fields.x)+j];
        tau+=o.medium.xyz*mist_column(o,r,end,time,fract(phase+.618034f*j));
    }
    return exp(-tau);
}
void mist_segment(device const Object *objects,float2 fields,ray r,float end,float time,float phase,
                  thread float3 &weight,thread float3 &volume,
                  constant float4 *excl=nullptr,uint exclCount=0u,
                  constant TraceExtra *fogExtra=nullptr,uint lightCount=0u,
                  float fogDist=0.f,float fogOp=0.f,
                  float3 skyHaze=float3(0.f),float skyBlend=0.f,AirSegment air={}) {
    float3 tau=0, source=0;
    for (uint j=0;j<uint(fields.y);++j) {
        device const Object &o=objects[uint(fields.x)+j];
        float tMid=0.f;
        float3 optical=o.medium.xyz*mist_column(o,r,end,time,fract(phase+.618034f*j),excl,exclCount,&tMid);
        float3 src=o.base.xyz;
        // (1-T_m)*mix(S_m, L_f, f_m) + T_m*mix(L_bg, L_f, f_hit) equals exact
        // front-fog, mist, and back-fog compositing without double-counting fog.
        if (fogExtra && fogExtra->fog0.x>0.f && peak(optical)>0.f) {
            float fop=0.f;
            float3 fin=analytic_fog(*fogExtra,objects,lightCount,r.origin,r.direction,tMid,fop,fogDist,fogOp,skyHaze,skyBlend);
            if (fop>0.f) src=mix(src,fin,fop);
        }
        if (air.extra && peak(optical)>0.f) src*=air_to(air,r,tMid);
        tau+=optical;
        source+=optical*src;
    }
    float3 tr=exp(-tau);
    volume+=weight*(1-tr)*source/max(tau,1e-10f);
    weight*=tr;
}
