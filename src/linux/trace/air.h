// Straight segments through the world-space medium. Geometry clips the
// endpoint, the same pocket clips eye and connector rays, in scene units.
#pragma once
#include "transport.h"

typedef struct { float start,end; } Chord;
static inline bool haze(const float *c) { return c[BS_CAM_AIR_SIGMA_S]>0 || c[BS_CAM_AIR_SIGMA_A]>0; }
static inline V4 catmull(float t) {
  float u=1-t;
  return (V4){-.5f*t*u*u,u*(1+t-1.5f*t*t),t*(1+u-1.5f*u*u),-.5f*u*t*t};
}
#pragma GCC visibility push(hidden)
Chord pt_thermal_chord(const float *c,Ray r,float end);
Chord pt_chord(const float *c,Ray r,float end);
float pt_density(const float *c,V p);
float pt_density_world(const World *w,V p);
float pt_comb(const float *c,V origin,V delta,float tau,unsigned seed,unsigned taps);
float pt_air(const float *c,V p,V d,float length,unsigned seed);
float pt_air_ends(const float *c,V p,V d,float length,unsigned seed,const float *d0,const float *d1);
float pt_air_world(const World *w,V p,V d,float length,unsigned seed);
V pt_fog(const World *w,V origin,V dir,float t_hit,float prior_dist,float prior_op,float *step_op);
static inline void pt_fog_veil(const World *w,Ray r,float gone,float ahead,float prior_dist,
                               bool seen,V *weight,V *sum,float *fog_op,PtMedia *eye,
                               PtLightGroups *lg) {
  float step_op=0.f;
  V fog_in=pt_fog(w,gone>0.f ? r.o-gone*r.d : r.o,r.d,gone+ahead,prior_dist,*fog_op,&step_op);
  if (step_op<=0.f) return;
  V add=*weight*(step_op*fog_in);
  *sum+=add;
  pt_lg_add(lg,0u,add);
  *weight*=1.f-step_op;
  *fog_op=lo(w->fog1.w,*fog_op+(1.f-*fog_op)*step_op);
  if (eye && seen) { eye->volume+=add; eye->transmittance*=1.f-step_op; }
}
static inline void pt_fog_miss(const World *w,Ray r,bool hazy,bool terminal,bool fog_path,
                               bool in_med,bool seen,float gone,float fog_dist,
                               V *weight,V *sum,float *fog_op,PtMedia *eye,PtLightGroups *lg) {
  if (hazy)
    pt_fog_veil(w,r,hi(0.f,gone-fog_dist),hi(0.f,w->fog3.x-gone),fog_dist,seen,weight,sum,fog_op,eye,lg);
  else if (!terminal && fog_path && !in_med)
    pt_fog_veil(w,r,0.f,hi(0.f,w->fog3.x-fog_dist),fog_dist,false,weight,sum,fog_op,NULL,lg);
}
V pt_mist_trans(const World *w,Ray r,float end,float time,float phase);
void pt_mist(const World *w,Ray r,float end,float time,Net n,unsigned turn,
             float fog_dist,float fog_op,V *weight,V *sum);
const char *pt_shafts(Exposure *e);
#pragma GCC visibility pop
