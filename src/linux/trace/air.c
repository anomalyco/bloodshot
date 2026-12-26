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
static V billow(V q,float t) {
  V p=q*1.51f+v3(.19f,-.14f,.11f)*t;
  V v=vcos(p.yzx+.73f*vsin(p.zxy))-vsin(p.zxy-.57f*vcos(p.yzx));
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
float pt_comb(const float *c,V origin,V delta,float tau,unsigned seed,unsigned taps) {
  if (!tau) return 1;
  unsigned order=hash32(seed^0x392c814bu);
  float ends=pt_density(c,origin+delta)-pt_density(c,origin);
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
float pt_air(const float *c,V p,V d,float length,unsigned seed) {
  Chord chord=pt_chord(c,(Ray){p,d},length);
  float span=chord.end-chord.start;
  if (!(span>0)) return 1;
  float tau=(c[BS_CAM_AIR_SIGMA_S]+c[BS_CAM_AIR_SIGMA_A])*span;
  if (!c[BS_CAM_AIR_VARIATION]) {
    if (c[BS_CAM_AIR_BOX_ENABLED]>0 && c[BS_CAM_AIR_BOX_FEATHER]) tau*=rim_integral(c,p+d*chord.start,d*span);
    return expf(-tau);
  }
  unsigned n=bound(ceilf(lo(span*c[BS_CAM_AIR_FREQUENCY],22*tau*hi(c[BS_CAM_AIR_VARIATION],c[BS_CAM_AIR_BOX_FEATHER]))),2,8);
  return pt_comb(c,p+d*chord.start,d*span,tau,seed,n);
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
V pt_fog(const World *w,V origin,V dir,float t_hit,float prior_dist,float prior_op,float *step_op) {
  *step_op=0.f;
  float density=w->fog0.x,falloff=w->fog0.y,base_y=w->fog0.z,t0=hi(0.f,w->fog0.w-prior_dist);
  float max_op=w->fog1.w;
  if (density<=0.f || max_op<=0.f || prior_op>=max_op || t_hit<=t0) return rgb(0);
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
  float raw=tau>80.f ? 1.f : (1.f-expf(-hi(0.f,tau)));
  float rem=1.f-prior_op;
  float total_op=lo(max_op,prior_op+rem*raw);
  float op=rem>1.e-6f ? hi(0.f,(total_op-prior_op)/rem) : 0.f;
  *step_op=op;
  if (op<=0.f) return rgb(0);
  V inscatter=w->fog1.xyz;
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
V pt_mist_trans(const World *w,Ray r,float end,float time,float phase) {
  V tau=rgb(0);
  for (unsigned j=0;j<w->mists;j++) {
    const Object *o=w->objects+w->lights[w->count-1-j];
    float u=phase+.618034f*j;
    tau+=o->m.medium.xyz*mist_column(o,r,end,time,u-floorf(u),NULL);
  }
  return exp3(-tau);
}
void pt_mist(const World *w,Ray r,float end,float time,Net n,unsigned turn,
             float fog_dist,float fog_op,V *weight,V *sum) {
  V tau=rgb(0),source=rgb(0);
  n.seed+=0x391b31u+7177u*turn;
  float phase=draw(n,0);
  for (unsigned j=0;j<w->mists;j++) {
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
