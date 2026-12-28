// Display optics work on owned floating point planes; no sRGB round trip.
#pragma once
#include "trace/world.h"

#include "bloom.h"
typedef struct {
  Scene scene;
  bool traced,active,stellar;
  Raster sample,sum;
} Negative;

static inline V bs_finite_rgb(V c) {
  return v3(isfinite(c.x) ? c.x : 0.f, isfinite(c.y) ? c.y : 0.f, isfinite(c.z) ? c.z : 0.f);
}
static inline V4 tap(Raster p,int x,int y) {
  if (!p.px || !p.w || !p.h) return (V4){0};
  x=x<0 ? 0 : (unsigned)x<p.w ? x : (int)p.w-1;
  y=y<0 ? 0 : (unsigned)y<p.h ? y : (int)p.h-1;
  return p.px[(size_t)y*p.w+(size_t)x];
}
static inline V4 field(Raster p,float x,float y) {
  if (!p.px || !p.w || !p.h) return (V4){0};
  x=fminf((float)(p.w-1),fmaxf(0.f,x)); y=fminf((float)(p.h-1),fmaxf(0.f,y));
  int i=x,j=y;
  float a=x-i,b=y-j;
  return ((1-a)*tap(p,i,j)+a*tap(p,i+1,j))*(1-b)+((1-a)*tap(p,i,j+1)+a*tap(p,i+1,j+1))*b;
}
typedef struct {
  Raster spread;
  V2 centre,size;
  float rms,flux,core,bundle,scale;
  bool stellar;
} Stop;
#pragma GCC visibility push(hidden)
bool bs_stop(Stop *stop,Raster p,const float *g,bool stellar);
V bs_diffraction(const Stop *s,float u,float v,const float *g);
const char *bs_expose(Negative *film,unsigned w,unsigned h,unsigned flags,float weight,
                      const float *backdrop);
const char *bs_develop(Negative *film,const float *grade,uint32_t seed);
const char *bs_develop_print(Negative *film,const float *grade,uint32_t seed);
#pragma GCC visibility pop
