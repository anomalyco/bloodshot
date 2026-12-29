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
static inline float qdot(V4 a, V4 b) { return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w; }
static inline V4 qunit(V4 q) { return q / sqrtf(hi(1.e-32f, qdot(q,q))); }
static inline bool srt_decompose(Axes m, V *sc, V4 *qo, float *sgn) {
  float sx=norm(m.x), sy=norm(m.y), sz=norm(m.z);
  if (!(sx>1.e-8f && sy>1.e-8f && sz>1.e-8f && isfinite(sx+sy+sz))) return false;
  V c0=m.x/sx, c1=m.y/sy, c2=m.z/sz;
  if (fabsf(dot(c0,c1))>1.e-2f || fabsf(dot(c1,c2))>1.e-2f || fabsf(dot(c0,c2))>1.e-2f) return false;
  float g=dot(c0,cross(c1,c2))<0.f ? -1.f : 1.f;
  if (g<0.f) { c0=-c0; sx=-sx; }
  float tr=c0.x+c1.y+c2.z;
  V4 q;
  if (tr>0.f) {
    float s=sqrtf(tr+1.f)*2.f;
    q=(V4){(c1.z-c2.y)/s,(c2.x-c0.z)/s,(c0.y-c1.x)/s,.25f*s};
  } else if (c0.x>c1.y && c0.x>c2.z) {
    float s=sqrtf(hi(0.f,1.f+c0.x-c1.y-c2.z))*2.f;
    q=(V4){.25f*s,(c1.x+c0.y)/s,(c2.x+c0.z)/s,(c1.z-c2.y)/s};
  } else if (c1.y>c2.z) {
    float s=sqrtf(hi(0.f,1.f+c1.y-c0.x-c2.z))*2.f;
    q=(V4){(c1.x+c0.y)/s,.25f*s,(c2.y+c1.z)/s,(c2.x-c0.z)/s};
  } else {
    float s=sqrtf(hi(0.f,1.f+c2.z-c0.x-c1.y))*2.f;
    q=(V4){(c2.x+c0.z)/s,(c2.y+c1.z)/s,.25f*s,(c0.y-c1.x)/s};
  }
  *sc=v3(sx,sy,sz); *qo=qunit(q); *sgn=g;
  return true;
}
static inline bool srt_valid(Axes a, Axes b) {
  V s0,s1; V4 q0,q1; float g0,g1;
  return srt_decompose(a,&s0,&q0,&g0) && srt_decompose(b,&s1,&q1,&g1) && g0==g1;
}
static inline Axes srt_eval(V4 q0, V4 q1, V s0, V s1, float t) {
  float d=qdot(q0,q1);
  if (d<0.f) { q1=-q1; d=-d; }
  V4 q;
  if (d>.9995f) q=qunit(q0+(q1-q0)*t);
  else {
    float th=acosf(bound(d,-1.f,1.f)), inv=1.f/sinf(th);
    q=q0*(sinf((1.f-t)*th)*inv)+q1*(sinf(t*th)*inv);
  }
  V sc=mix(s0,s1,t);
  float xx=q.x*q.x, yy=q.y*q.y, zz=q.z*q.z, xy=q.x*q.y, xz=q.x*q.z, yz=q.y*q.z;
  float wx=q.w*q.x, wy=q.w*q.y, wz=q.w*q.z;
  return (Axes){
    v3(1.f-2.f*(yy+zz),2.f*(xy+wz),2.f*(xz-wy))*sc.x,
    v3(2.f*(xy-wz),1.f-2.f*(xx+zz),2.f*(yz+wx))*sc.y,
    v3(2.f*(xz+wy),2.f*(yz-wx),1.f-2.f*(xx+yy))*sc.z,
  };
}
static inline Pose srt_pose_key(Pose a, Pose b, float t) {
  V s0,s1; V4 q0,q1; float g0,g1;
  if (!srt_decompose(a.b,&s0,&q0,&g0) || !srt_decompose(b.b,&s1,&q1,&g1)) return a;
  return (Pose){srt_eval(q0,q1,s0,s1,t),mix(a.o,b.o,t)};
}
static inline Pose interpolate_srt(Pose a, Pose b, float t) {
  V s0,s1; V4 q0,q1; float g0,g1;
  if (!srt_decompose(a.b,&s0,&q0,&g0) || !srt_decompose(b.b,&s1,&q1,&g1)) return interpolate(a,b,t);
  if (qdot(q0,q1)<0.f) q1=-q1;
  float u=sat(t)*8.f;
  unsigned k=(unsigned)u; if (k>7u) k=7u;
  float f=u-(float)k;
  Axes m0=srt_eval(q0,q1,s0,s1,(float)k*.125f);
  Axes m1=srt_eval(q0,q1,s0,s1,(float)(k+1u)*.125f);
  return (Pose){{mix(m0.x,m1.x,f),mix(m0.y,m1.y,f),mix(m0.z,m1.z,f)},mix(a.o,b.o,t)};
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
// Keep the ray origin past a large triangle's float32 rounding bound (|v| >> |p|).
static inline V offset_err(V p, V n, float err) {
  V q = offset(p, n);
  return dot(q - p, n) >= err ? q : offset(p + n * err, n);
}
static inline float srgb_decode(float x) {
  return x <= .04045f ? x/12.92f : powf((x+.055f)/1.055f,2.4f);
}
