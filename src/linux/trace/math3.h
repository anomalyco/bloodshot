// Vector algebra for the Linux reference path. Only explicitly packed scalar
// arrays cross the FFI or are uploaded; float3 here is 16-byte aligned.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <float.h>

typedef float V __attribute__((ext_vector_type(3)));
typedef float V2 __attribute__((ext_vector_type(2)));
typedef float V4 __attribute__((ext_vector_type(4)));
typedef struct { V x, y, z; } Axes;
typedef struct {
  Axes b;
  V o;
} Pose;
typedef struct { V o, d; } Ray;

#define PI 3.14159265358979323846f
#define TAU (2.f * PI)
#define RAD (PI / 180.f)
static inline float sq(float a) { return a * a; }
static inline float lo(float a, float b) { return a < b ? a : b; }
static inline float hi(float a, float b) { return a > b ? a : b; }
static inline float bound(float x, float a, float b) { return lo(b, hi(a, x)); }
static inline float sat(float x) { return bound(x, 0, 1); }
static inline float smooth(float a, float b, float t) {
  if (a == b) return t >= b ? 1 : 0;
  t = sat((t - a) / (b - a));
  return t * t * (3 - 2 * t);
}
static inline float lerp(float x, float y, float t) { return x + (y-x)*t; }
static inline V v3(float x, float y, float z) { return (V){x,y,z}; }
static inline V rgb(float s) { return v3(s,s,s); }
static inline V load3(const float *a) { return v3(a[0], a[1], a[2]); }
static inline float dot(V a, V b) { V q = a*b; return q.x+q.y+q.z; }
static inline V cross(V a, V b) { return a.yzx*b.zxy-a.zxy*b.yzx; }
static inline float norm(V a) { return sqrtf(dot(a,a)); }
static inline V unit(V a) { return a / sqrtf(hi(1.e-32f, dot(a,a))); }
static inline V mix(V a, V b, float t) { return a + (b-a)*t; }
static inline V vmax(V a, V b) { return (a > b) ? a : b; }
static inline V vmin(V a, V b) { return (a < b) ? a : b; }
static inline V clip(V a) { return vmax(rgb(0), vmin(rgb(1),a)); }
static inline V vabs(V a) { return __builtin_elementwise_abs(a); }
static inline V exp3(V a) { return v3(expf(a.x),expf(a.y),expf(a.z)); }
static inline V sqrt3(V a) { return v3(sqrtf(a.x),sqrtf(a.y),sqrtf(a.z)); }
static inline V pow3(V a,float t) { return v3(powf(a.x,t),powf(a.y,t),powf(a.z,t)); }
static inline float peak(V a) { return hi(a.x,hi(a.y,a.z)); }
static inline float lum(V a) { return dot(a,v3(.2126f,.7152f,.0722f)); }
static inline bool finite3(V a) { return isfinite(a.x) && isfinite(a.y) && isfinite(a.z); }
static inline V reflect(V d, V n) { return d-(2*dot(d,n))*n; }
static inline V mul(Axes b, V v) { return b.x*v.x + b.y*v.y + b.z*v.z; }
static inline V project(Axes b, V v) { return v3(dot(b.x,v),dot(b.y,v),dot(b.z,v)); }
static inline V point(Pose p, V a) { return p.o+mul(p.b,a); }
static inline Axes cofactor(Axes b) {
  return (Axes){cross(b.y,b.z),cross(b.z,b.x),cross(b.x,b.y)};
}
static inline Axes dual(Axes b) {
  Axes n = cofactor(b);
  float k = 1 / dot(n.x,b.x);
  return (Axes){n.x*k,n.y*k,n.z*k};
}
static inline Axes basis(V n) {
  V x = unit(fabsf(n.y) < .99f ? v3(n.z,0,-n.x) : v3(0,n.z,-n.y));
  return (Axes){x,cross(n,x),n};
}
static inline Pose interpolate(Pose a, Pose b, float t) {
  return (Pose){{mix(a.b.x,b.b.x,t),mix(a.b.y,b.b.y,t),mix(a.b.z,b.b.z,t)},mix(a.o,b.o,t)};
}
// Move by ulps on the geometric normal, with an absolute floor near 0.
static inline V offset(V p, V n) {
  for (int k=0; k<3; k++) {
    if (fabsf(p[k]) < 0x1p-5f) p[k] += n[k]*0x1p-16f;
    else {
      uint32_t u;
      float f = p[k];
      memcpy(&u,&f,4);
      u += (int)(256*n[k]) * (f < 0 ? -1 : 1);
      memcpy(&f,&u,4);
      p[k]=f;
    }
  }
  return p;
}
static inline float srgb_decode(float x) {
  return x <= .04045f ? x/12.92f : powf((x+.055f)/1.055f,2.4f);
}
