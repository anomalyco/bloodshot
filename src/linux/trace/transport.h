#pragma once
#include "sampling.h"

typedef struct {
  Axes frame,coat_frame;
  V p,local,geometric,base,emission;
  float rough,coat_rough,metal,water,ao,footprint;
  bool front;
  V level;
  V2 tissue,strand;
} Surface;
#define RibbonRadius 1.e-30f
static inline V pt_fiber_origin(const Surface *s,V d) {
  float bias=0x1p-20f*hi(1,peak(vabs(s->p)));
  return s->p+s->geometric*copysignf(bias,dot(d,s->geometric));
}
typedef struct {
  V tt,trt,tail;
  float fr,offset,step;
} HairChord;
typedef struct {
  V radial,optical,normal,bulk;
  float ratio,variance,sine,cosine,scale,clip,transverse,diffuse;
  unsigned panels;
  V4 weights;
  HairChord hit;
} Fiber;
typedef struct {
  const Material *m;
  Axes frame,coat_frame;
  V view,coat_view,kd,f0,boost,substrate,coat_boost,return_path,fuzz_color,fuzz_ltc;
  V2 alpha;
  float tail,diffuse_rough,fuzz_weight,pf,coat,gloss,ps,pc,through;
  bool fiber;
  Fiber strand;
} Lobes;
typedef struct {
  V diffuse,spec;
  float pdf;
} Response;
typedef struct {
  V direction,radiance;
  float length,pdf,specular_scale;
  bool delta;
  const Object *star;
  unsigned ignore;
} Source;
// The mesh is a handle, not an aperture. A point emits intensity per
// solid angle, independent of the size or normal of its housing.
static inline V pt_point_flux(const Maps *maps,const Material *m,V outgoing,float d2) {
  float cone=m->cone.y<0 ? 1 : smooth(m->cone.y,m->cone.x,dot(outgoing,m->z.xyz));
  if (m->lamp.y>0 && maps) {
    // Match IesProfile.to_map: theta from nadir (+z) in [0,pi] -> v, phi = atan2(y,x) -> u.
    float v=acosf(bound(dot(outgoing,m->z.xyz),-1.f,1.f))/PI;
    float lx=dot(outgoing,m->x.xyz), ly=dot(outgoing,m->y.xyz);
    float u=0.f;
    if (lx*lx+ly*ly>1.e-12f) {
      float phi=atan2f(ly,lx);
      u=phi/TAU+(phi<0.f ? 1.f : 0.f);
    }
    V2 none={0};
    cone*=hi(0.f,pt_tex(maps,m->lamp.y,false,(V2){u,v},none,none).x);
  }
  return m->emit.xyz*(cone/(m->cone.z+d2));
}
typedef struct {
  V normal,tint,local;
  float z,rough,second;
  uint32_t id;
} Guide;
typedef struct {
  unsigned width,height,control;
  World *world;
  Lens lens;
  const float *backdrop;
  V4 *output;
  Guide *guide;
  const uint32_t *budget;
  struct Reservoir *di;
  unsigned fields;
  struct Probe *grid;
  bool oidn_guide;
} Exposure;
static inline float mis(float a,float b) { return 1/(1+sq(b/hi(1.e-30f,a))); }
static inline float fresnel(float ci,float eta,float *ct) {
  ci=sat(ci);
  *ct=sqrtf(sat(1-eta*eta*(1-ci*ci)));
  if (*ct<=0) return 1;
  return .5f*(sq((eta*ci-*ct)/(eta*ci+*ct))+sq((eta*(*ct)-ci)/(eta*(*ct)+ci)));
}
#pragma GCC visibility push(hidden)
void pt_specialize(World *w);
float pt_noise(V p);
V pt_albedo_map(const World *w,Hit hit,Ray ray,float time,float width,Axes frame);
Surface pt_surface(const World *w,Hit hit,Ray ray,float time,float width,Axes frame,bool raster,bool allow_pom);
float pt_fiber_exit(const World *w,const Surface *s,const Material *m,Ray r,float time,
                    float end,unsigned mask);
float pt_fiber_impact(V axis,V view,V r,V edge,float turn);
Fiber pt_fiber(const Surface *s,V view,float n);
Response pt_fiber_eval(const Fiber *f,V axis,V d);
V pt_fiber_scatter(const Fiber *f,V axis,float x,float y,float z);
V pt_diffuse(const World *w,unsigned id,float time,float width,Net n,unsigned key,Surface *s,Lobes *l);
V pt_film(const Material *m,float cosine);
void pt_init_ggx(void);
const void *pt_energy(size_t *n);
const char *pt_gpu(Scene *s,Exposure *e,bool *active);
Lobes pt_finish(const Material *m,const Surface *s,V view);
Response pt_eval(const Lobes *l,V dir);
V pt_scatter(const Lobes *l,float a,float b,float z);
float pt_clean(const World *w,const Object *o,V p,float ci,float width);
float pt_light_pdf(const World *w,const Object *o,Ray r,float dist,uint32_t tri,float time);
bool pt_glint(const World *w,Ray r,float time,Net n,unsigned depth,uint32_t mask,
              float width,float pitch,V *value);
Hit pt_panes(const World *w,Hit h,Ray *r,float time,Net n,unsigned depth,float pitch,
             uint32_t *mask,V *weight,V *sum,float *pdf,V share,bool exterior);
V pt_escaped_direct(const World *w,V d,float pdf);
V pt_escaped(const World *w,V d,float pdf,const float *bg);
V pt_emitted(const World *w,const Object *o,V p,V outgoing);
Source pt_propose(const World *w,V p,float a,float b,float select,bool last,float time);
V pt_visibility_from(const World *w,V p,V d,float length,float time,float start,unsigned ignore);
V pt_visibility(const World *w,V p,V d,float length,float time);
V pt_direct(const World *w,const Surface *s,const Lobes *l,float time,Net n,unsigned depth,bool last);
const char *pt_photons(Exposure *exp);
void pt_filter(const Exposure *exp,V4 *temp);
#pragma GCC visibility pop
