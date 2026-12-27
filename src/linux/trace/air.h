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
float pt_comb(const float *c,V origin,V delta,float tau,unsigned seed,unsigned taps);
float pt_air(const float *c,V p,V d,float length,unsigned seed);
V pt_fog(const World *w,V origin,V dir,float t_hit,float prior_dist,float prior_op,float *step_op);
V pt_mist_trans(const World *w,Ray r,float end,float time,float phase);
void pt_mist(const World *w,Ray r,float end,float time,Net n,unsigned turn,
             float fog_dist,float fog_op,V *weight,V *sum);
const char *pt_shafts(Exposure *e);
#pragma GCC visibility pop
