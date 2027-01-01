#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "air.h"

Chord pt_chord(const float *c,Ray r,float end) {
  if (c[BS_CAM_AIR_BOX_ENABLED]<0) return (Chord){0,lo(end,c[BS_CAM_AIR_DISTANCE])};
  return pt_thermal_chord(c,r,end);
}
Chord pt_thermal_chord(const float *c,Ray r,float end) {
  Chord h={0,lo(end,c[BS_CAM_AIR_DISTANCE])};
  if (c[BS_CAM_AIR_BOX_ENABLED]) {
    V q=load3(c+BS_CAM_AIR_BOX_X)-r.o,size=load3(c+BS_CAM_AIR_BOX_HX);
    for (unsigned k=0;k<3;k++) {
      if (fabsf(r.d[k])<1.e-24f) {
        if (fabsf(q[k])>size[k]) return (Chord){0};
        continue;
      }
      float a=(q[k]-size[k])/r.d[k],b=(q[k]+size[k])/r.d[k];
      h.start=hi(h.start,lo(a,b));
      h.end=lo(h.end,hi(a,b));
    }
  }
  return h;
}
static V vsin(V p) { return v3(sinf(p.x),sinf(p.y),sinf(p.z)); }
static V vcos(V p) { return v3(cosf(p.x),cosf(p.y),cosf(p.z)); }
static inline void vsincos(V p,V *s,V *c) {
#ifdef __GLIBC__
  float sx,cx,sy,cy,sz,cz;
  sincosf(p.x,&sx,&cx);
  sincosf(p.y,&sy,&cy);
  sincosf(p.z,&sz,&cz);
  *s=v3(sx,sy,sz);
  *c=v3(cx,cy,cz);
#else
  *s=vsin(p);
  *c=vcos(p);
#endif
}
static V billow(V q,float t) {
  V p=q*1.51f+v3(.19f,-.14f,.11f)*t;
  V sp,cp;
  vsincos(p,&sp,&cp);
  V v=vcos(p.yzx+.73f*sp.zxy)-vsin(p.zxy-.57f*cp.yzx);
  V b=q+v*.46f+v3(.13f,-.106f,.048f)*t;
  return b+.18f*vsin(b.zxy*3.04f+vcos(b.yzx*2.37f+.13f*t));
}
float pt_density(const float *c,V p) {
  // A null air camera selects the radial stellar cloud, in stellar units.
  if (!c) return (.5f+pt_noise(6.7f*p))/sq(hi(1,dot(p,p)));
  float fade=1;
  if (c[BS_CAM_AIR_BOX_ENABLED]>0 && c[BS_CAM_AIR_BOX_FEATHER]) {
    V rim=1-vabs(p-load3(c+BS_CAM_AIR_BOX_X))/load3(c+BS_CAM_AIR_BOX_HX);
    for (int k=0;k<3;k++)
      fade*=smooth(0,c[BS_CAM_AIR_BOX_FEATHER],rim[k]);
  }
  if (!c[BS_CAM_AIR_VARIATION] || !fade) return fade;
  V q=billow(p*c[BS_CAM_AIR_FREQUENCY],c[BS_CAM_AIR_TIME_S]);
  float f=.59f*pt_noise(q)+.275f*pt_noise(q*2.71f)+.135f*pt_noise(q*6.31f);
  float smoke=.20f+1.40f*smooth(.26f,.73f,f)+.42f*expf(-fabsf(f-.49f)*24);
  return fade*lerp(1,smoke,c[BS_CAM_AIR_VARIATION]);
}

// Shifted comb with endpoint control and an independent roulette decision.
// Merely exponentiating an unbiased optical depth overestimates T. Estimate
// the Taylor remainder around each of three pivots on surviving paths.
// Kettunen et al. (2021) §4; same estimator as pathtrace_air_mac.m.
static float comb_ends(const float *c,V origin,V delta,float tau,unsigned seed,unsigned taps,
                       const float *d0,const float *d1) {
  if (!tau) return 1;
  unsigned order=hash32(seed^0x392c814bu);
  float a=d0 ? *d0 : pt_density(c,origin);
  float b=d1 ? *d1 : pt_density(c,origin+delta);
  float ends=b-a;
  float survival=bound(tau*.15f,1.f/64,.1f);
  bool correct=uniform(order)<survival;
  V pivot=rgb(0),product=rgb(0),series=rgb(0);
  for (unsigned k=0;;k++) {
    float shift=uniform(seed+0x9e3779b9u*(k+1)),sum=(.5f-shift)*ends;
    for (unsigned j=0;j<taps;j++)
      sum+=pt_density(c,origin+delta*((j+shift)/taps));
    float y=sum ? -tau*(sum/taps) : 0;
    if (!correct) return expf(y);
    if (k<2) { pivot[k]=y; continue; }
    if (k==2) {
      pivot.z=y;
      V a=pivot.yzx-pivot,b=pivot.zxy-pivot;
      float scale=.5f/survival;
      product=scale*a*b;
      series=1+scale*(a+b)+product;
    } else {
      product*=.5f*(y-pivot);
      series+=product;
    }
    if (uniform((order^0x85ebca6bu)+k)*(k+1)>=2) break;
  }
  float out=0;
  for (int i=0;i<3;i++) {
    float e=expf(pivot[i]);
    if (e>0) out+=e*series[i];
  }
  return out/3;
}
float pt_comb(const float *c,V origin,V delta,float tau,unsigned seed,unsigned taps) {
  return comb_ends(c,origin,delta,tau,seed,taps,NULL,NULL);
}
// For a homogeneous feather the extinction integrand is piecewise degree
// nine. Split at the six inner faces and integrate each interval exactly
// with a five-point Gauss rule. No random speckle in a held smoke matte.
static float rim_integral(const float *c,V p,V delta) {
  V width=load3(c+BS_CAM_AIR_BOX_HX)*(1-c[BS_CAM_AIR_BOX_FEATHER]),o=load3(c+BS_CAM_AIR_BOX_X)-p;
  float stop[8]={0,1};
  unsigned count=2;
  for (int i=0;i<3;i++)
    if (fabsf(delta[i])>1.e-24f)
      for (int s=-1;s<=1;s+=2) {
    float t=(o[i]+s*width[i])/delta[i];
    if (t<=0 || t>=1) continue;
    unsigned j=count++;
    while (j>0 && stop[j-1]>t) { stop[j]=stop[j-1]; j--; }
    stop[j]=t;
  }
  float total=0;
  for (unsigned j=1;j<count;j++) {
    V m=p+delta*((stop[j]+stop[j-1])*.5f);
    float arc=stop[j]-stop[j-1];
    V a=.269234655f*arc*delta,b=.453089923f*arc*delta;
    total+=arc*(.284444444f*pt_density(c,m)+.239314335f*(pt_density(c,m-a)+pt_density(c,m+a))+
                .118463443f*(pt_density(c,m-b)+pt_density(c,m+b)));
  }
  return total;
}
float pt_air_ends(const float *c,V p,V d,float length,unsigned seed,const float *d0,const float *d1) {
  Chord chord=pt_chord(c,(Ray){p,d},length);
  float span=chord.end-chord.start;
  if (!(span>0)) return 1;
  float tau=(c[BS_CAM_AIR_SIGMA_S]+c[BS_CAM_AIR_SIGMA_A])*span;
  if (!c[BS_CAM_AIR_VARIATION]) {
    if (c[BS_CAM_AIR_BOX_ENABLED]>0 && c[BS_CAM_AIR_BOX_FEATHER]) tau*=rim_integral(c,p+d*chord.start,d*span);
    return expf(-tau);
  }
  unsigned n=bound(ceilf(lo(span*c[BS_CAM_AIR_FREQUENCY],22*tau*hi(c[BS_CAM_AIR_VARIATION],c[BS_CAM_AIR_BOX_FEATHER]))),2,8);
  // Reuse caller-supplied endpoint densities only when the chord matches p and p+d*length bit-for-bit.
  const float *e0=chord.start==0.f ? d0 : NULL;
  const float *e1=(chord.start==0.f && chord.end==length) ? d1 : NULL;
  return comb_ends(c,p+d*chord.start,d*span,tau,seed,n,e0,e1);
}
float pt_air(const float *c,V p,V d,float length,unsigned seed) {
  return pt_air_ends(c,p,d,length,seed,NULL,NULL);
}
static V4 loop_phase_weights(float time_s,float loop_hz) {
  float period=1.f/loop_hz;
  float x=time_s*loop_hz;
  float u0=x-floorf(x);
  float u1=u0+.5f;
  u1-=floorf(u1);
  float s=sinf(PI*u0);
  float w0=s*s,w1=1.f-w0;
  return (V4){u0*period,u1*period,w0,w1};
}
static float air_billow_fbm(V q,float t) {
  V b=billow(q,t);
  return .59f*pt_noise(b)+.275f*pt_noise(b*2.71f)+.135f*pt_noise(b*6.31f);
}
float pt_density_world(const World *w,V p) {
  const float *c=w->c;
  if (w->air0.z==0.f && w->air1.x==0.f) return pt_density(c,p);
  float fade=1.f;
  if (c[BS_CAM_AIR_BOX_ENABLED]>0 && c[BS_CAM_AIR_BOX_FEATHER]) {
    V rim=1-vabs(p-load3(c+BS_CAM_AIR_BOX_X))/load3(c+BS_CAM_AIR_BOX_HX);
    for (int k=0;k<3;k++)
      fade*=smooth(0,c[BS_CAM_AIR_BOX_FEATHER],rim[k]);
  }
  if (w->air0.z>0.f) {
    float e=-w->air0.z*hi(0.f,p.y-w->air0.w);
    if (e<-80.f) return 0.f;
    fade*=expf(e);
  }
  if (!c[BS_CAM_AIR_VARIATION] || fade<=0.f) return fade;
  V q=p*c[BS_CAM_AIR_FREQUENCY];
  float f;
  if (w->air1.x>0.f) {
    V4 lp=loop_phase_weights(c[BS_CAM_AIR_TIME_S],w->air1.x);
    float n0=air_billow_fbm(q,lp.x);
    float n1=air_billow_fbm(q+v3(17.3f,5.7f,-11.9f),lp.y);
    f=sat(.5f+(lp.z*(n0-.5f)+lp.w*(n1-.5f))/sqrtf(lp.z*lp.z+lp.w*lp.w));
  } else {
    f=air_billow_fbm(q,c[BS_CAM_AIR_TIME_S]);
  }
  float smoke=.20f+1.40f*smooth(.26f,.73f,f)+.42f*expf(-fabsf(f-.49f)*24);
  return fade*lerp(1,smoke,c[BS_CAM_AIR_VARIATION]);
}
static float air_exp_above_mean(float k,float a,float b) {
  float u0=-k*a,u1=-k*b,um=hi(u0,u1);
  if (um<-80.f) return 0.f;
  float du=fabsf(u0-u1);
  float phi=du<1.e-4f ? (1.f-.5f*du+du*du*(1.f/6.f)) : ((1.f-expf(-lo(du,80.f)))/du);
  return expf(um)*phi;
}
static float air_height_mean(float k,float y0,float y1) {
  if (y0<=0.f && y1<=0.f) return 1.f;
  if (y0>=0.f && y1>=0.f) return air_exp_above_mean(k,y0,y1);
  float s=-y0/(y1-y0);
  if (y0<0.f) return s+(1.f-s)*air_exp_above_mean(k,0.f,y1);
  return s*air_exp_above_mean(k,y0,0.f)+(1.f-s);
}
float pt_air_world(const World *w,V p,V d,float length,unsigned seed) {
  const float *c=w->c;
  if (w->air0.z==0.f && w->air1.x==0.f && w->air1.y==0.f) return pt_air(c,p,d,length,seed);
  Chord chord=pt_chord(c,(Ray){p,d},length);
  float span=chord.end-chord.start;
  if (!(span>0)) return 1.f;
  float tau=(c[BS_CAM_AIR_SIGMA_S]+c[BS_CAM_AIR_SIGMA_A])*span;
  if (tau<=0.f) return 1.f;
  V start=p+d*chord.start;
  if (!c[BS_CAM_AIR_VARIATION] && !(c[BS_CAM_AIR_BOX_ENABLED]>0 && c[BS_CAM_AIR_BOX_FEATHER])) {
    if (w->air0.z>0.f)
      tau*=air_height_mean(w->air0.z,start.y-w->air0.w,start.y+d.y*span-w->air0.w);
    return expf(-hi(0.f,tau));
  }
  const unsigned M=8u;
  float u=w->air1.y>0.f ? .5f : uniform(seed);
  float sum=0.f;
  for (unsigned i=0;i<M;i++)
    sum+=pt_density_world(w,start+d*(span*(((float)i+u)/(float)M)));
  return expf(-hi(0.f,tau*(sum/(float)M)));
}

// A folded puff lives in ellipsoid coordinates. Invert each shear before
// applying the next one, so the thin threads remain attached to the body.
static V2 eddy(V2 p,V2 axis,float strength) {
  V2 d=p-axis;
  float a=strength/(.065f+sq(d.x)+sq(d.y));
  return axis+cosf(a)*d+sinf(a)*(V2){-d.y,d.x};
}
static V2 sin2(V2 q) { return (V2){sinf(q.x),sinf(q.y)}; }
static V2 cos2(V2 q) { return (V2){cosf(q.x),cosf(q.y)}; }
static float filament(V p,float roll,float seed) {
  float core=sat(1-dot(p,p)),a=seed+.47f*roll;
  V b=v3(p.x,p.y,.033f*p.z)+v3(.018f,-.035f,.04f)*roll;
  V2 curls=.012f*(V2){pt_noise(121*b+seed),pt_noise(139*b-seed)};
  curls+=.032f*(V2){pt_noise(29*b+seed),pt_noise(31*b-seed)};
  curls+=.085f*(V2){pt_noise(9*b+seed),pt_noise(11*b-seed)};
  p.xy+=.811f*(curls-.063f);
  p.xy+=.037f*sin2(11*p.yx+cos2(7*p.xy+seed)+a)+.008f*sin2(53*p.yx+.12f*p.z-a);
  p.x+=.10f*sinf(6*p.y+.086f*p.z-a);
  p.y+=.213f*sinf(5*p.x+.108f*p.z+seed)+.076f*sinf(10*p.x+.38f*p.z+a);
  p.xy=eddy(p.xy,(V2){-.32f,.055f+.018f*p.z},.327f+.372f*roll);
  p.xy=eddy(p.xy,(V2){.31f,-.053f+.08f*cosf(2*a)},-.363f-.352f*roll);
  p.xy+=.067f*sin2(15*p.yx+1.7f*sin2(6*p.xy+.14f*p.z)+a);
  p.xy=eddy(p.xy,(V2){.19f*cosf(a),.103f*sinf(seed)},.125f+.137f*roll);
  p.xy+=.021f*sin2(49*p.yx+1.36f*cos2(23*p.xy+seed)+a);
  p.xy+=.007f*cos2(119*p.yx+.8f*sin2(47*p.xy+seed)+a);
  float u=p.y+.04f*sinf(12*p.x+seed)+.019f*p.z,group=.5f+.5f*cosf(10*p.x+.39f*p.z-a);
  float edge=u-.017f-.098f*group,wisp=u+.064f+.153f*sinf(6.23f*p.x+.06f*p.z+a);
  float body=.187f*exp2f(-17*sq(u))+.479f*exp2f(-115*sq(u))+1.27f*exp2f(-1921*sq(u))+2.98f*exp2f(-18300*sq(u));
  float fringe=1.36f*exp2f(-4600*sq(edge))+1.23f*exp2f(-4190*sq(wisp))+
               .91f*exp2f(-8230*sq(wisp+.093f*group))+.24f*exp2f(-115*sq(wisp));
  return core*(.001f+body+fringe)*exp2f(-2.26f*sq(p.z));
}
static V2 fog_fbm_eval(V q,float t,float foot) {
  V d=q+v3(.085f,-.008f,.032f)*t;
  d+=.46f*(vsin(d.zxy*1.15f+v3(.04f,-.03f,.025f)*t)+.5f*vcos(d.yzx*1.9f-.03f*t));
  float vis0=1.f-smooth(.55f,1.65f,foot);
  float vis1=1.f-smooth(.55f,1.65f,foot*2.13f);
  float vis2=1.f-smooth(.55f,1.65f,foot*4.37f);
  float o0=vis0>0.f ? lerp(.5f,pt_noise(d),vis0) : .5f;
  float o1=vis1>0.f ? lerp(.5f,pt_noise(d*2.13f),vis1) : .5f;
  float o2=vis2>0.f ? lerp(.5f,pt_noise(d*4.37f),vis2) : .5f;
  float ab0=vis0>0.f ? lerp(.5f,pt_noise(d+v3(0.f,.62f,0.f)),vis0) : .5f;
  float ab1=vis1>0.f ? lerp(.5f,pt_noise(d*2.13f+v3(0.f,.85f,0.f)),vis1) : .5f;
  float above=.68f*ab0+.32f*ab1;
  return (V2){.56f*o0+.29f*o1+.15f*o2,above};
}
static V2 fog_fbm(V q,float time_s,float loop_hz,float foot) {
  if (loop_hz<=0.f) return fog_fbm_eval(q,time_s,foot);
  V4 lp=loop_phase_weights(time_s,loop_hz);
  V2 n0=fog_fbm_eval(q,lp.x,foot);
  V2 n1=fog_fbm_eval(q+v3(17.3f,5.7f,-11.9f),lp.y,foot);
  float inv=1.f/sqrtf(lp.z*lp.z+lp.w*lp.w);
  return (V2){sat(.5f+(lp.z*(n0.x-.5f)+lp.w*(n1.x-.5f))*inv),
              sat(.5f+(lp.z*(n0.y-.5f)+lp.w*(n1.y-.5f))*inv)};
}
static float fog_log1p(float x) {
  return fabsf(x)<1.e-3f ? (x*(1.f-x*(.5f-x*(1.f/3.f)))) : logf(1.f+x);
}
static float fog_expm1(float x) {
  return fabsf(x)<1.e-3f ? (x*(1.f+x*(.5f+x*(1.f/6.f)))) : (expf(x)-1.f);
}
static float fog_analytic_tau(float density,float falloff,float base_y,V origin,V dir,float ta,float tb) {
  float len=tb-ta;
  if (len<=0.f) return 0.f;
  if (falloff<=0.f) return lo(density*len,1.e30f);
  float u0=-falloff*(origin.y+ta*dir.y-base_y);
  float u1=-falloff*(origin.y+tb*dir.y-base_y);
  float um=hi(u0,u1);
  if (um<-80.f) return 0.f;
  if (um>80.f) return 1.e30f;
  float du=fabsf(u0-u1);
  float phi=du<1.e-4f ? (1.f-.5f*du+du*du*(1.f/6.f)) : ((1.f-expf(-lo(du,80.f)))/du);
  float base=density*(len*phi);
  if (um>0.f && base>=1.e30f*expf(-um)) return 1.e30f;
  return lo(base*expf(um),1.e30f);
}
// Closed-form inverse of fog_analytic_tau(..., t0, t) = target for target in [0, tau_total].
static float fog_inv_tau(float density,float falloff,float base_y,float origin_y,float dir_y,
                         float t0,float t1,float tau_total,float target) {
  if (target<=0.f) return t0;
  if (target>=tau_total) return t1;
  if (falloff<=0.f) return bound(t0+target/density,t0,t1);
  float u0=-falloff*(origin_y+t0*dir_y-base_y);
  float u1=-falloff*(origin_y+t1*dir_y-base_y);
  float a=-falloff*dir_y;
  float du=fabsf(u1-u0);
  if (du<1.e-4f || fabsf(a)<1.e-30f) {
    if (hi(u0,u1)>80.f || tau_total>=1.e30f) return t0;
    return bound(t0+(target/tau_total)*(t1-t0),t0,t1);
  }
  if (a>0.f) {
    // Descending into denser fog: exp(u) = exp(u0) + (a / density) * target in log-space
    // so extreme altitudes (u0 << -80) and depths (u1 >> 80) neither underflow nor overflow.
    if (target<1.e-37f) return t0;
    float lc=logf(a)+logf(target)-logf(hi(density,1.e-37f));
    if (lc<u0) {
      float d=lc-u0;
      float du_t=d<-80.f ? 0.f : fog_log1p(expf(d));
      return bound(t0+du_t/a,t0,t1);
    }
    float d=u0-lc;
    float u=lc+(d<-80.f ? 0.f : fog_log1p(expf(d)));
    float t=(u-u0<=u1-u) ? (t0+(u-u0)/a) : (t1+(u-u1)/a);
    return bound(t,t0,t1);
  }
  // Ascending out of fog: 1 - exp(-b * (t - t0)) = (target / tau_total) * (1 - exp(-du)).
  float b=-a;
  if (u0>80.f || tau_total>=1.e30f) {
    if (target<1.e-37f) return t0;
    float d=logf(b)+logf(target)-logf(hi(density,1.e-37f))-u0;
    if (d<-80.f) return t0;
    float r=lo(expf(lo(d,0.f)),1.f-1.e-7f);
    return bound(t0-fog_log1p(-r)/b,t0,t1);
  }
  float f=bound(target/tau_total,0.f,1.f);
  float em=du>80.f ? 0.f : expf(-du);
  float one_minus_em=du>80.f ? 1.f : -fog_expm1(-du);
  float r=f*one_minus_em;
  float du_t=r<.5f ? -fog_log1p(-r) : -logf(hi((1.f-f)+f*em,1.e-37f));
  return bound(t0+du_t/b,t0,t1);
}
static V fog_horizon_sky(const World *w,V dir) {
  V hd=v3(dir.x,hi(dir.y,0.f),dir.z);
  float hl=norm(hd);
  hd=hl>1.e-6f ? hd/hl : v3(0.f,1.f,0.f);
  const float *c=w->c;
  V sky=load3(c+BS_CAM_SKY_R);
  if (c[BS_CAM_ZENITH_R] || c[BS_CAM_ZENITH_G] || c[BS_CAM_ZENITH_B])
    sky+=load3(c+BS_CAM_ZENITH_R)*powf(sat(hd.y),c[BS_CAM_DOME_POWER]);
  if (w->dome) {
    float dummy=0.f;
    if (dir.y<0.f && hl>1.e-6f) {
      float sp=lo(-dir.y*1.8f,0.36f);
      if (sp>=1.e-4f) {
        // Smooth HDRI horizon azimuthally below y=0 so cloud edges do not extrude as vertical curtains.
        static const float wt[5]={0.06f,0.24f,0.40f,0.24f,0.06f};
        float step=sp*0.5f;
        V acc=rgb(0);
        for (int i=0;i<5;i++) {
          float a=(float)(i-2)*step,ca=cosf(a),sa=sinf(a);
          V rd=v3(hd.x*ca-hd.z*sa,0.f,hd.x*sa+hd.z*ca);
          acc+=pt_env(w,rd,&dummy)*wt[i];
        }
        return sky+acc;
      }
    }
    sky+=pt_env(w,hd,&dummy);
  }
  return sky;
}
V pt_fog(const World *w,V origin,V dir,float t_hit,float prior_dist,float prior_op,float *step_op) {
  *step_op=0.f;
  float density=w->fog0.x,falloff=w->fog0.y,base_y=w->fog0.z,t0=hi(0.f,w->fog0.w-prior_dist);
  float max_op=w->fog1.w;
  if (w->fog4.z>0.f) t_hit=lo(t_hit,hi(0.f,w->fog4.z-prior_dist));
  if (density<=0.f || max_op<=0.f || prior_op>=max_op || t_hit<=t0) return rgb(0);
  float variation=w->fog3.z,raw,mean_shade=1.f;
  if (variation<=0.f) {
    float len=t_hit-t0,tau;
    if (falloff<=0.f) {
      tau=density*len;
    } else {
      float u0=-falloff*(origin.y+t0*dir.y-base_y);
      float u1=-falloff*(origin.y+t_hit*dir.y-base_y);
      float um=hi(u0,u1);
      if (um<-80.f) return rgb(0);
      float du=fabsf(u0-u1);
      float phi=du<1.e-4f ? (1.f-.5f*du+du*du*(1.f/6.f)) : ((1.f-expf(-lo(du,80.f)))/du);
      tau=um>80.f ? 1.e30f : (density*len*expf(um)*phi);
    }
    raw=tau>80.f ? 1.f : (1.f-expf(-hi(0.f,tau)));
  } else {
    float t1=lo(t_hit,1.e20f);
    float tau_total=fog_analytic_tau(density,falloff,base_y,origin,dir,t0,t1);
    if (!(tau_total>0.f)) return rgb(0);
    if (tau_total<=1.e-6f) {
      raw=1.f-expf(-tau_total);
    } else {
      // March in cumulative analytic optical depth so all 24 steps land inside the
      // actual fog mass (even far past 6 / density from an elevated camera) and each
      // segment carries its exact analytic optical depth dtau_base (converging to the
      // closed-form integral as variation -> 0 with no rings or opacity loss).
      const float tau_cap=12.f,tau_scale=.75f;
      float tau_end=lo(tau_total,tau_cap);
      float L=fog_log1p(tau_end/tau_scale);
      float freq=w->fog3.w,time_s=w->fog4.x,loop_hz=w->fog4.y;
      float tr=1.f,shade_sum=0.f;
      float tau_a=0.f,ta=t0;
      for (unsigned k=0;k<24u;k++) {
        float tau_b=k==23u ? tau_end : (tau_scale*fog_expm1(((float)(k+1u)*(1.f/24.f))*L));
        float dtau_base=hi(0.f,tau_b-tau_a);
        float tau_mid=.5f*(tau_a+tau_b);
        float tb=hi(ta,fog_inv_tau(density,falloff,base_y,origin.y,dir.y,t0,t1,tau_total,tau_b));
        float t_mid=bound(fog_inv_tau(density,falloff,base_y,origin.y,dir.y,t0,t1,tau_total,tau_mid),ta,tb);
        V pm=origin+dir*t_mid;
        float dt_eff=tb-ta;
        if (falloff>0.f) {
          float u_mid=-falloff*(pm.y-base_y);
          if (u_mid>80.f) {
            dt_eff=0.f;
          } else if (u_mid>-80.f) {
            float sigma_mid=density*expf(u_mid);
            if (sigma_mid>1.e-30f) dt_eff=lo(dt_eff,dtau_base/sigma_mid);
          }
        }
        // Fade modulation smoothly into the unmodulated analytic tail past tau_cap.
        float var_eff=variation*(1.f-smooth(8.f,tau_cap,tau_mid));
        V2 ns=fog_fbm(v3(pm.x,pm.y*2.8f,pm.z)*freq,time_s,loop_hz,dt_eff*freq*.28f);
        float bank=.04f+2.15f*smooth(.28f,.72f,ns.x);
        float dtau=bound(dtau_base*lerp(1.f,bank,var_eff),0.f,80.f);
        float step_tr=expf(-dtau);
        float step_a=1.f-step_tr;
        float shade=.42f+1.16f*smooth(.22f,.78f,1.f-ns.y);
        float lit=lerp(1.f,shade,var_eff*.90f);
        shade_sum+=tr*step_a*lit;
        tr*=step_tr;
        tau_a=tau_b;
        ta=tb;
        if (tr<1.e-4f) break;
      }
      if (tau_total>tau_end && tr>=1.e-4f) {
        float tau_tail=tau_total-tau_end;
        float tail_tr=tau_tail>80.f ? 0.f : expf(-tau_tail);
        float tail_a=1.f-tail_tr;
        shade_sum+=tr*tail_a;
        tr*=tail_tr;
      }
      raw=1.f-tr;
      mean_shade=raw>1.e-6f ? (shade_sum/raw) : 1.f;
    }
  }
  float rem=1.f-prior_op;
  float total_op=lo(max_op,prior_op+rem*raw);
  float op=rem>1.e-6f ? hi(0.f,(total_op-prior_op)/rem) : 0.f;
  *step_op=op;
  if (op<=0.f) return rgb(0);
  V base_col=w->fog3.y>0.f ? mix(w->fog1.xyz,fog_horizon_sky(w,dir),w->fog3.y) : w->fog1.xyz;
  V inscatter=variation>0.f ? (base_col*mean_shade) : base_col;
  if (w->fog_sun_inscatter>0.f) {
    float g=w->fog_anisotropy,g2=g*g;
    for (unsigned j=0;j<w->light_count;j++) {
      const Material *lm=&w->objects[w->lights[j]].m;
      if (lm->finish.w!=BS_DRAW_DIRECTIONAL) continue;
      float mu=dot(dir,unit(-lm->z.xyz));
      float denom=hi(1.e-4f,1.f+g2-2.f*g*mu);
      float hg=(1.f-g2)/(4.f*PI*denom*sqrtf(denom));
      inscatter+=lm->emit.xyz*(w->fog_sun_inscatter*hg);
    }
  }
  return inscatter;
}
static float mist_column(const Object *o,Ray r,float end,float time,float phase,float *t_mid) {
  const Material *m=&o->m;
  V p=project(o->dual,r.o-at_time(o,time).o),d=project(o->dual,r.d);
  float inv=1/sqrtf(hi(dot(d,d),1.e-24f));
  d*=inv;
  // Centre the quadratic at closest approach. Clip at the first surface,
  // then integrate (k-u²)² exactly about the midpoint of the visible arc.
  float t=dot(p,d);
  V h=p-d*t;
  float k=1-dot(h,h);
  if (k<=0) return 0;
  float a=hi(-sqrtf(k),t),b=lo(sqrtf(k),t+end/inv);
  if (b<=a) return 0;
  if (t_mid) *t_mid=hi(0.f,(.5f*(a+b)-t)*inv);
  float mid=sq(.5f*(a+b)),v=sq(.5f*(b-a));
  float mass=sq(k-mid)+(2*mid-2*k/3)*v+.2f*v*v;
  float span=(b-a)*inv;
  if (!m->cone.y) return span*mass;
  float seed=m->cone.z*.618034f;
  seed=TAU*(seed-floorf(seed));
  float sum=0;
  for (unsigned j=0;j<24;j++)
    sum+=filament(h+d*lerp(a,b,(j+phase)/24),m->cone.x,seed);
  return span*lerp(mass,sum/24,m->cone.y);
}
enum { MistHitCap=256u, MistStackCap=TreeDepth+4 };
static inline bool mist_box_hit(const Node *nd,Ray r,V inv_d,float end) {
  float t0=0.f,t1=end;
  for (int k=0;k<3;k++) {
    float d=r.d[k];
    if (d==0.f) {
      if (r.o[k]<nd->x[k] || r.o[k]>nd->y[k]) return false;
      continue;
    }
    float id=inv_d[k];
    if (!isfinite(id)) continue;
    float a=(nd->x[k]-r.o[k])*id,b=(nd->y[k]-r.o[k])*id;
    float mn=a<b ? a : b,mx=a>b ? a : b;
    if (mn>t0) t0=mn;
    if (mx<t1) t1=mx;
  }
  return !(t1<0.f || t0>t1*1.000001f);
}
// Collect candidate mist indices in ascending original order so floating-point
// accumulation and per-puff phase offsets stay bit-identical to a linear scan.
// Returns UINT32_MAX when the caller should fall back to scanning 0..w->mists.
static uint32_t mist_collect(const World *w,Ray r,float end,float time,uint32_t hits[MistHitCap]) {
  if (!w->mist_tree.nodes || !(time>=0.f && time<=1.f) || !finite3(r.o) || !finite3(r.d) || isnan(end))
    return UINT32_MAX;
  if (end<=0.f) return 0u;
  V inv_d=v3(r.d.x!=0.f ? 1.f/r.d.x : 0.f,
             r.d.y!=0.f ? 1.f/r.d.y : 0.f,
             r.d.z!=0.f ? 1.f/r.d.z : 0.f);
  const Node *nodes=w->mist_tree.nodes;
  if (!mist_box_hit(&nodes[0],r,inv_d,end)) return 0u;
  const uint32_t *order=w->mist_tree.order;
  uint32_t stack[MistStackCap];
  unsigned sp=0,nhits=0;
  stack[sp++]=0u;
  while (sp) {
    const Node *nd=&nodes[stack[--sp]];
    if (nd->count) {
      if (nd->count>MistHitCap-nhits) return UINT32_MAX;
      for (uint32_t i=0;i<nd->count;i++) hits[nhits++]=order[nd->start+i];
      continue;
    }
    uint32_t left=nd->start,right=left+1u;
    if (mist_box_hit(&nodes[left],r,inv_d,end)) {
      if (sp>=MistStackCap) return UINT32_MAX;
      stack[sp++]=left;
    }
    if (mist_box_hit(&nodes[right],r,inv_d,end)) {
      if (sp>=MistStackCap) return UINT32_MAX;
      stack[sp++]=right;
    }
  }
  for (unsigned i=1;i<nhits;i++) {
    uint32_t key=hits[i];
    unsigned j=i;
    while (j>0 && hits[j-1]>key) { hits[j]=hits[j-1]; j--; }
    hits[j]=key;
  }
  return nhits;
}
V pt_mist_trans(const World *w,Ray r,float end,float time,float phase) {
  uint32_t hits[MistHitCap];
  uint32_t nhits=mist_collect(w,r,end,time,hits);
  if (nhits==0u) return rgb(1.f);
  bool all=nhits==UINT32_MAX;
  unsigned count=all ? w->mists : nhits;
  V tau=rgb(0);
  for (unsigned k=0;k<count;k++) {
    unsigned j=all ? k : hits[k];
    const Object *o=w->objects+w->lights[w->count-1-j];
    float u=phase+.618034f*j;
    tau+=o->m.medium.xyz*mist_column(o,r,end,time,u-floorf(u),NULL);
  }
  return exp3(-tau);
}
void pt_mist(const World *w,Ray r,float end,float time,Net n,unsigned turn,
             float fog_dist,float fog_op,V *weight,V *sum) {
  uint32_t hits[MistHitCap];
  uint32_t nhits=mist_collect(w,r,end,time,hits);
  if (nhits==0u) { *sum+=rgb(0.f); return; }
  bool all=nhits==UINT32_MAX;
  unsigned count=all ? w->mists : nhits;
  V tau=rgb(0),source=rgb(0);
  n.seed+=0x391b31u+7177u*turn;
  float phase=draw(n,0);
  for (unsigned k=0;k<count;k++) {
    unsigned j=all ? k : hits[k];
    const Object *o=w->objects+w->lights[w->count-1-j];
    float u=phase+.618034f*j,t_mid=0.f;
    V optical=o->m.medium.xyz*mist_column(o,r,end,time,u-floorf(u),&t_mid);
    V src=o->m.base.xyz;
    // (1-T_m)*mix(S_m, L_f, f_m) + T_m*mix(L_bg, L_f, f_hit) equals exact
    // front-fog, mist, and back-fog compositing without double-counting fog.
    if (w->fog0.x>0.f && peak(optical)>0.f) {
      float fop=0.f;
      V fin=pt_fog(w,r.o,r.d,t_mid,fog_dist,fog_op,&fop);
      if (fop>0.f) src=mix(src,fin,fop);
    }
    tau+=optical;
    source+=optical*src;
  }
  V trans=exp3(-tau);
  *sum+=*weight*(1-trans)*source/vmax(tau,rgb(1.e-10f));
  *weight*=trans;
}
