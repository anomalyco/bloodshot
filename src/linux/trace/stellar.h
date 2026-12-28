#pragma once
#include "transport.h"

static inline float cap_height(const Material *star,V to) {
  float s=sat(sq(star->x.x)/hi(1.e-30f,dot(to,to)));
  return s/(1+sqrtf(1-s));
}
// Inverse of a Gaussian CDF truncated at ±2.58 sigma. Unlike a polar
// footprint this keeps the 1-D strata on a cardinal silhouette.
static inline float pixel_filter(float u,float width) {
  float x=(2*u-1)*.9901f,y=-logf(1-x*x)/.147f,a=2/(PI*.147f)-.0735f*y;
  return .5f+copysignf(width*sqrtf(2*y/(sqrtf(a*a+y)+a)),x);
}
#pragma GCC visibility push(hidden)
V pt_continuum(const Material *m,V normal,V outgoing);
V pt_corona(const World *w,Ray r,float length,float pitch,unsigned s,unsigned strata,unsigned seed,
            PtLightGroups *lg);
float pt_coronal_T(const Material *m,Ray ray,float distance,unsigned key);
unsigned pt_limb(const Exposure *e,unsigned x,unsigned y,unsigned count);
#pragma GCC visibility pop
