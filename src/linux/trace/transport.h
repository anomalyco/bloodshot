#pragma once
#include "sampling.h"

typedef struct {
  V2 uv,dx,dy;
  V p,n;
  float pitch,scale;
} PtMaskCoord;
typedef struct {
  Axes frame,coat_frame;
  V p,local,geometric,base,emission;
  float rough,coat_rough,coat_widen,metal,water,ao,footprint;
  bool front;
  V level;
  V2 tissue,strand;
  float weft,weft_share,weft_rough;
  V swatch;
  float coat;
  const Maps *maps;
  const BsMatExt *ext;
  PtMaskCoord mask;
  float err;
} Surface;
static inline V pt_offset(const Surface *s,V n) { return offset_err(s->p,n,s->err); }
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
  V view,coat_view,kd,kt,f0,f0_diel,boost,substrate,coat_boost,return_path,fuzz_color,fuzz_ltc;
  V tail,tail_diel,weft_f0,weft_boost;
  V2 alpha,weft_alpha,fwd,weft_tt_scale;
  V4 coat_param;
  float diffuse_rough,fuzz_weight,pf,coat,film_nm,gloss,ps,pc,through,weft_share;
  uint8_t cloth_mode; // 0 = GGX, 1 = microcylinder warp (along V), 2 = weft (along U)
  bool has_kt,fiber;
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
  unsigned ignore,group;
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
// Sample a spherical PointLight3D (radius = m->lamp.z > 0) uniformly over its
// visible solid-angle cap when outside, or uniformly over its surface when
// inside. Mirrors sample_point_sphere in pathtrace_light.metal.inc.
static inline bool pt_sample_point_sphere(const Material *m,V origin,float a,float b,
                                          V *dir,float *dist,float *d2_out,float *gain_out) {
  V to=m->origin.xyz-origin;
  float d2=dot(to,to),r=m->lamp.z,r2=r*r;
  *d2_out=d2;
  if (d2>r2) {
    float s2=sat(r2/d2),h=s2/(1.f+sqrtf(hi(0.f,1.f-s2))),k=a*h;
    V2 ring=disk(b,hi(0.f,k*(2.f-k)));
    V l=mul(basis(to/sqrtf(d2)),v3(ring.x,ring.y,1.f-k));
    float along=dot(to,l);
    V lateral=to-along*l;
    *dir=l;
    *dist=hi(0.f,along-sqrtf(hi(0.f,r2-dot(lateral,lateral))));
    *gain_out=2.f/(2.f-h);
    return true;
  }
  float z=1.f-2.f*a;
  V2 ring=disk(b,hi(0.f,1.f-z*z));
  V delta=to+r*v3(ring.x,ring.y,z);
  float sd2=dot(delta,delta);
  if (sd2<=1.e-12f) return false;
  *dist=sqrtf(sd2);
  *dir=delta/(*dist);
  *gain_out=1.f;
  return true;
}
typedef struct {
  V normal,tint,local;
  float z,rough,second;
  uint32_t id;
} Guide;
enum { PtLightGroupCount=8 };
typedef struct {
  V g[PtLightGroupCount];
} PtLightGroups;
static inline void pt_lg_add(PtLightGroups *lg,unsigned group,V power) {
  if (lg) lg->g[group&7u]+=power;
}
typedef struct {
  V volume,sky,transmittance;
} PtMedia;
typedef struct {
  unsigned width,height,roi_x,roi_y,roi_w,roi_h,control;
  bool cropped;
  World *world;
  Lens lens;
  const float *backdrop;
  V4 *output;
  V4 *glossy;
  bool has_glossy,denoised,shafts_done;
  const V4 *denoised_out,*shafts_out;
  Guide *guide;
  PtMedia *media;
  V *matte;
  bool has_matte;
  PtLightGroups *groups;
  bool has_groups;
  const uint32_t *budget;
  struct Reservoir *di;
  unsigned fields;
  struct Probe *grid;
} Exposure;
static inline bool pt_studio_backface(const Material *m,V outgoing) {
  return (m->finish.w==BS_DRAW_STUDIO_LIGHT || m->finish.w==BS_DRAW_BOUNCE_CARD) &&
         m->cone.x>0 && dot(m->z.xyz,outgoing)<=0;
}
static inline float pt_lamp_specular_scale(const Material *m) {
  float k=m->finish.w;
  return (k==1 || k==2 || k==3 || k==7 || k==8 || k==-3) ? m->lamp.w : 1.f;
}
static inline float pt_lamp_diffuse_scale(const Material *m) {
  return (m->finish.w==BS_DRAW_BOUNCE_CARD && m->cone.y>0) ? 0.f : 1.f;
}
static inline bool pt_lamp_hidden_field(const Material *m) {
  float k=m->finish.w;
  return (k==5 && m->lamp.w==2) || ((k==2 || k==7) && m->lamp.w==0);
}
// Tagged shadow-ignore token: 0 = none, 1..255 = single shadow_group,
// PT_IGNORE_MASK_TAG | obj_idx = light carries a 32-bit ignore_mask in fuzz.xy
// (bit g-1 = shadow_group g for g in 1..=32), unioned with its single ignore.
enum { PT_IGNORE_MASK_TAG = 0x80000000u };
static inline unsigned pt_lamp_ignore_single(const Material *m) {
  float k=m->finish.w;
  if (k==BS_DRAW_SPOT) return ((unsigned)m->origin.w>>1u)&255u;
  return (k==1 || k==2 || k==3 || k==7 || k==8) ? (unsigned)m->cone.w : 0u;
}
static inline uint32_t pt_lamp_ignore_mask(const Material *m) {
  return bs_draw_supports_ignore(m->finish.w)
      ? ((uint32_t)m->fuzz.x | ((uint32_t)m->fuzz.y<<16u)) : 0u;
}
static inline bool pt_lamp_has_ignore(const Material *m) {
  return pt_lamp_ignore_single(m)!=0u || pt_lamp_ignore_mask(m)!=0u;
}
static inline unsigned pt_lamp_ignore(const Material *m,uint32_t id) {
  if (pt_lamp_ignore_mask(m)!=0u) return PT_IGNORE_MASK_TAG|id;
  return pt_lamp_ignore_single(m);
}
static inline bool pt_shadow_group_ignored(const World *w,unsigned ignore,unsigned group) {
  if (!ignore || !group) return false;
  if (!(ignore&PT_IGNORE_MASK_TAG)) return group==ignore;
  const Material *lm=&w->objects[ignore&~PT_IGNORE_MASK_TAG].m;
  if (group==pt_lamp_ignore_single(lm)) return true;
  return group<=32u && ((pt_lamp_ignore_mask(lm)>>(group-1u))&1u)!=0u;
}
static inline float pt_filter_glossy_alpha(float prev,float lobe_alpha,float fg) {
  if (fg<=0.f) return prev;
  float k=fg/(fg+1.f);
  return hi(prev,bound(lobe_alpha*k,0.f,1.f));
}
// Receiver normal for light-tree importance; (0,0,0) when a closure can accept
// light from behind frame.z so no contributing emitter is ever culled.
static inline V pt_light_tree_normal(const Lobes *l) {
  if (l->fiber || l->through>0.f) return rgb(0);
  if (l->coat>0.f && dot(l->coat_frame.z,l->frame.z)<0.9999f) return rgb(0);
  return l->frame.z;
}
static inline float mis(float a,float b) { return 1/(1+sq(b/hi(1.e-30f,a))); }
static inline float fresnel(float ci,float eta,float *ct) {
  ci=sat(ci);
  *ct=sqrtf(sat(1-eta*eta*(1-ci*ci)));
  if (*ct<=0) return 1;
  return .5f*(sq((eta*ci-*ct)/(eta*ci+*ct))+sq((eta*(*ct)-ci)/(eta*(*ct)+ci)));
}
#pragma GCC visibility push(hidden)
void pt_specialize(World *w);
static inline int pt_floor_cell(float v,float *af) {
  if (__builtin_expect(fabsf(v)<0x1p23f,1)) {
    int i=(int)v;
    float f=(float)i;
    if (f>v) { i--; f-=1.f; }
    *af=f;
    return i;
  }
  float f=floorf(v);
  *af=f;
  return (int)bound(f,-2.e9f,2.e9f);
}
static inline float pt_relief_val(V p) {
  float ax,ay,az;
  int x=pt_floor_cell(p.x,&ax),y=pt_floor_cell(p.y,&ay),z=pt_floor_cell(p.z,&az);
  V u=p-v3(ax,ay,az);
  u=u*u*(3-2*u);
  unsigned k=(unsigned)x+379u*(unsigned)y+104729u*(unsigned)z;
  V4 l={uniform(k),uniform(k+1),uniform(k+379),uniform(k+380)};
  k+=104729u;
  V4 h={uniform(k),uniform(k+1),uniform(k+379),uniform(k+380)};
  V4 q=l+u.z*(h-l);
  V2 rows=q.xz+u.x*(q.yw-q.xz);
  return lerp(rows.x,rows.y,u.y)-.5f;
}
static inline float pt_noise(V p) { return pt_relief_val(p)+.5f; }
Surface pt_surface_yarn(const World *w,Hit hit,Ray ray,float time,float width,Axes frame,bool raster,bool allow_pom,float yarn);
Surface pt_surface(const World *w,Hit hit,Ray ray,float time,float width,Axes frame,bool raster,bool allow_pom);
Surface pt_sphere_surface(const World *w,Hit hit,Ray ray,float time,float width,Axes frame,bool raster);
float pt_sheer_hit_tau(const World *w,Hit h,uint32_t sheer,V dir,float time,V *geom_out,V *pos_out);
void pt_weather_ao(const World *w,const BsMatExt *ext,Surface *s,float time,Net n,unsigned key,unsigned depth);
float pt_fiber_exit(const World *w,const Surface *s,const Material *m,Ray r,float time,
                    float end,unsigned mask);
float pt_fiber_impact(V axis,V view,V r,V edge,float turn);
Fiber pt_fiber(const Surface *s,V view,float n);
Response pt_fiber_eval(const Fiber *f,V axis,V d);
V pt_fiber_scatter(const Fiber *f,V axis,float x,float y,float z);
V pt_diffuse(const World *w,unsigned id,float time,float width,Net n,unsigned key,Surface *s,Lobes *l);
V pt_film(const Material *m,float cosine);
void pt_init_ggx(void);
void pt_init_ggx_aniso(void);
const void *pt_energy(size_t *n);
const char *pt_vulkan(Scene *s,Exposure *e,bool force);
const char *pt_gpu(Scene *s,Exposure *e,bool *active);
Lobes pt_finish(const Material *m,const Surface *s,V view);
Response pt_eval(const Lobes *l,V dir);
V pt_eval_coat(const Lobes *l,V dir);
V pt_scatter(const Lobes *l,float a,float b,float z);
bool pt_rough_dielectric(const Material *m,const Surface *s,V in_dir,float eta,
                         float tr_rough,unsigned depth,float u0,float u1,float u2,
                         V *weight,V *out_dir,bool *transmit,bool *tir);
float pt_clean(const World *w,const Object *o,V p,float ci,float width);
float pt_light_pdf(const World *w,const Object *o,Ray r,float dist,V lt_p,V lt_n);
bool pt_glint(const World *w,Ray r,float time,Net n,unsigned depth,uint32_t mask,
              float width,float pitch,V *value,PtLightGroups *lg,V lg_scale);
Hit pt_panes(const World *w,Hit h,Ray *r,float time,Net n,unsigned depth,float pitch,
             uint32_t *mask,V *weight,V *sum,float *pdf,V share,bool exterior,
             float fog_dist,float fog_op,V *eye_vol);
V pt_escaped_direct(const World *w,V d,float pdf,PtLightGroups *lg,V lg_scale);
V pt_escaped(const World *w,V d,float pdf,const float *bg,bool primary,PtLightGroups *lg,V lg_scale);
V pt_emitted(const World *w,const Object *o,V p,V outgoing);
Source pt_propose(const World *w,V p,float a,float b,float select,bool last);
V pt_visibility_from(const World *w,V p,V d,float length,float time,float start,unsigned ignore);
V pt_visibility(const World *w,V p,V d,float length,float time);
V pt_direct(const World *w,const Surface *s,const Lobes *l,float time,Net n,unsigned depth,bool last,
            V *diff_out,unsigned *group_out);
const char *pt_photons(Exposure *exp);
void pt_filter(const Exposure *exp,V4 *temp);
void pt_reveal_apply(const Exposure *exp,const PtReveal *rev);
#pragma GCC visibility pop
