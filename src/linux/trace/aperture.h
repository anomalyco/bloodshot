#pragma once
#include "world.h"
// Uniform area picks over a nearby portal produce very rare, very large
// terms: cos(theta)/r^2 changes rapidly as the receiver approaches it.
// Warp the two edges by their angular extent, using the selected strip
// to condition the second. This approximates solid angle without needing
// to invert a spherical quadrilateral. The PDF includes both Jacobians.
typedef struct {
  V u,v;
  float width,height,x,y,z,warp;
} Portal;
static inline bool portal(Portal *l,const Object *o,V p) {
  const Material *m=&o->m;
  V x=m->x.xyz,y=m->y.xyz,d=m->origin.xyz-p;
  float w2=dot(x,x),h2=dot(y,y);
  // Use uniform area except in the near field. Start the angular
  // warp when the longest edge could subtend 90 degrees at the
  // nearest point, reaching full strength by 120 degrees. No jump
  // in animated samples at hand-off.
  float r2=.25f*hi(w2,h2);
  float z=fabsf(dot(m->z.xyz,d));
  if (z*z>=r2 || fabsf(dot(x,y))>1.e-5f*o->area) return false;
  float w=sqrtf(w2),h=sqrtf(h2);
  V u=x/w,v=y/h;
  float a=dot(u,d),b=dot(v,d);
  float d2=z*z+sq(hi(0,fabsf(a)-.5f*w))+sq(hi(0,fabsf(b)-.5f*h));
  if (d2>=r2) return false;
  *l=(Portal){u,v,w,h,a,b,z,lo(1,1.5f*(1-d2/r2))};
  return true;
}
static inline float strip_x(Portal l) {
  float y=hi(0,fabsf(l.y)-.5f*l.height);
  return l.warp/hi(.02f*l.width,sqrtf(l.z*l.z+y*y));
}
static inline float strip_y(Portal l,float x) {
  return l.warp/hi(.02f*l.height,sqrtf(l.z*l.z+x*x));
}
// F(v) = v/(1+k|v|) approximates the angular CDF. For an interval
// not crossing the axis, use the cancellation-free Mobius transform.
static inline float interval(float x,float w,float k,float u,float *density) {
  float a=x-.5f*w,b=x+.5f*w;
  float A=1+k*fabsf(a),B=1+k*fabsf(b);
  if (a>=0 || b<=0) {
    float t=B+u*(A-B);
    *density*=t*t/(A*B);
    return a+u*w*(A/t);
  }
  float low=a/A,delta=b/B-low;
  float q=low+u*delta,den=1-k*fabsf(q);
  *density*=w*den*den/delta;
  return bound(q/den,a,b);
}
static inline float ratio(float x,float w,float k,float v) {
  float a=x-.5f*w,b=x+.5f*w;
  float A=1+k*fabsf(a),B=1+k*fabsf(b);
  float jac=(a>=0 || b<=0) ? A*B : w/(b/B-a/A);
  return jac/sq(1+k*fabsf(v));
}
static inline float portal_density(const Object *o,V p,V ray) {
  Portal l;
  if (!portal(&l,o,p)) return 1;
  float x=dot(ray,l.u),y=dot(ray,l.v);
  return ratio(l.x,l.width,strip_x(l),x)*ratio(l.y,l.height,strip_y(l,x),y);
}
static inline V portal_draw(const Object *o,V p,float a,float b,float *density) {
  const Material *m=&o->m;
  Portal l;
  if (!portal(&l,o,p)) return m->origin.xyz+(a-.5f)*m->x.xyz+(b-.5f)*m->y.xyz;
  float x=interval(l.x,l.width,strip_x(l),a,density);
  float y=interval(l.y,l.height,strip_y(l,x),b,density);
  return m->origin.xyz+(x-l.x)*l.u+(y-l.y)*l.v;
}
