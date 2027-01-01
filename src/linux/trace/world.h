// Scene3D ABI: 20 float4 camera rows then 26 per draw, newest exposure
// first. Local indices and span counts are in vertices, not bytes.
#pragma once
#include "math3.h"
#include <stdlib.h>
#include "../../gpu/pathtrace_camera_abi.h"
#include "../../gpu/pathtrace_draw_abi.h"
#include "../../gpu/pathtrace_mat_ext_abi.h"

enum { TreeDepth=44, CameraWords=BS_CAM_WORDS, DrawWords=BS_DRAW_WORDS, PriorLimit=BS_CAM_MAX_HISTORY, MotionBit=BS_SPAN_MOVING,
       PaintBit=BS_SPAN_PAINT, GroomBit=BS_SPAN_GROOM, CountMask=BS_SPAN_COUNT_MASK,
       Primary=1, Shadow=2, Indirect=4, NearestShadow=Shadow|256, SkipNullMedium=512,
       Generic=2, White=4, Wide=8 };
typedef union {
  float values[DrawWords];
  struct {
    V4 x,y,z,origin,base,emit,medium,finish,optic,detail,maps,pbr,coat,film;
    V4 close_x,close_y,close_z,close_origin,cone,lamp,media,scatter;
    V4 fuzz,surface,aux_maps,spec_tint;
  };
} Material;
static_assert(sizeof(Material) == 4*DrawWords);
// Bits 2..7 are the shared scrim and five private sets. NearestShadow
// selects a traversal mode, so its extra bit must be outside that byte.
static inline uint32_t scrim_bit(const Material *m) { return Indirect<<(uint32_t)m->close_y.w; }
static inline uint32_t reflection_mask(const Material *m) { return Indirect|scrim_bit(m); }
// The sign of pbr.w flips normal Y; its magnitude packs alpha_map and holdout.
static inline bool pt_is_holdout(const Material *m) { return fabsf(m->pbr.w)>(float)BS_DRAW_HOLDOUT_BIT; }
static inline float pt_alpha_binding(const Material *m) {
  float tag=fabsf(m->pbr.w)-1.f;
  return tag>=(float)BS_DRAW_HOLDOUT_BIT ? tag-(float)BS_DRAW_HOLDOUT_BIT : tag;
}
static inline float pt_scatter_rate(const Material *m) {
  return pt_alpha_binding(m)!=0.f ? peak(m->scatter.xyz) : m->optic.w;
}
// Bits 10..12 of origin.w carry the per-light-group AOV index (0..7) on
// instances, lights, and bounce-card scrims (matching MetalRT).
static inline uint32_t pt_light_group(const Material *m) {
  return (m->finish.w>=0.f || m->finish.w==BS_DRAW_BOUNCE_CARD)
      ? (((uint32_t)m->origin.w>>10u)&7u) : 0u;
}
typedef struct {
  float x[3];
  uint32_t start;
  float y[3];
  uint32_t count;
} Node;
static_assert(sizeof(Node)==32);
typedef struct { V min,max; } Box;
typedef struct Packed Packed;
typedef struct {
  Node *nodes;
  uint32_t *order;
  uint32_t used;
  Packed *packed;
  size_t cost;
} Tree;
typedef struct { uint32_t start,count,index,length; } Span;
typedef struct {
  Span span;
  Tree tree;
  float *posed;
  bool flat;
} Mesh;
typedef struct {
  float *vertices;
  uint32_t *indices, *spans;
  uint32_t nv,ni,ns; // dimensions of the immutable Blood input
  uint32_t packed_nv; // float words including the active groom poses
  Mesh *meshes;
  bool deform,grooms;
  uint64_t version,prefix;
} Bank;
typedef struct Facet Facet;
typedef struct {
  Material m;
  const BsMatExt *ext;
  const Facet *facets;
  const Packed *packed;
  Mesh *canopy;
  Pose open,close;
  Axes dual;
  Box box; // world-space AABB saved when building the TLAS
  uint32_t mesh,mask;
  bool moves,null_med;
  float area,pmf,cdf;
} Object;
typedef struct {
  float t,u,v;
  uint32_t id,tri;
} Hit;
static inline Hit miss(float t) { return (Hit){.t=t,.id=UINT32_MAX,.tri=UINT32_MAX}; }
static inline bool found(Hit h) { return h.id!=UINT32_MAX; }
static inline Pose at_time(const Object *o,float t) {
  if (!o->moves) return o->open;
  return o->m.close_origin.w==BS_MOTION_SRT ? interpolate_srt(o->open,o->close,t) : interpolate(o->open,o->close,t);
}
// [open][optional close][optional linear paint + source coordinates].
// Each plane has the same stride and local indices. Check lengths in 64 bits.
static inline uint64_t pose_vertices(uint32_t n) {
  return (n & CountMask)*(n & MotionBit ? 2ull : 1ull);
}
static inline uint64_t bank_vertices(uint32_t n) {
  return pose_vertices(n)+(n & PaintBit ? n & CountMask : 0);
}
static inline V vertex(const float *p, uint32_t count, float t) {
  return (count & MotionBit) ? mix(load3(p),load3(p+8*(count & CountMask)),t) : load3(p);
}
static inline Box node_box(Node n) { return (Box){load3(n.x),load3(n.y)}; }
static inline Box include(Box b,V p) { return (Box){vmin(b.min,p),vmax(b.max,p)}; }
static inline Box empty_box(void) { return (Box){rgb(FLT_MAX),rgb(-FLT_MAX)}; }

typedef struct Maps Maps;
typedef struct Dome Dome;
typedef struct {
  const Bank *bank;
  Maps *maps;
  const float *c;
  Object *objects;
  Facet *cache;
  // Emitter ids grow from the start of lights, mist ids from the end.
  uint32_t count,*lights,light_count,mists;
  float contact_range,contact_loss;
  V4 fog0,fog1,fog3,fog4,air0,air1,env_cam;
  float fog_sun_inscatter,fog_anisotropy;
  Tree tree;
  Tree mist_tree;
  bool panes,glass,dispersion,stellar,softboxes,nested_prio,med_analytic,med_tlas_nulls,alpha,holdout,reveal;
  unsigned pilots;
  const Object *orbit;
  const Material *pilot;
  struct Fire *fire;
  const Dome *dome;
  const struct PtSpheres *spheres;
  uint32_t sphere_clouds;
  const struct PtMediums *mediums;
  struct PtNullVol *null_vols;
  uint32_t null_vol_count;
  void *light_tree;
  float env_p,map_pitch;
} World;
static inline bool pt_is_sphere_hit(const World *w,uint32_t id) {
  return w->spheres && id!=UINT32_MAX && id>=w->count;
}
// Shared guard for straight-through non-dispersive dielectric shadow rays.
static inline bool pt_clear_shadow(const World *w) {
  return w->glass && !w->dispersion && w->c &&
         w->c[BS_CAM_DENOISE_PASSES]>0 && w->c[BS_CAM_HISTORY_COUNT]==0 &&
         w->c[BS_CAM_FIREFLY_LIMIT]>0 && w->c[BS_CAM_PHOTONS]==0 && w->c[BS_CAM_BOUNCES]>=4;
}
typedef struct {
  const float *data;
  uint64_t n;
  uint32_t mesh;
} Patch;

typedef struct {
  uint32_t mode;
  bool planar;
  float radius,edge_width,wire_width,band_width,depth_scale,strength;
  V origin,plane_normal,edge_color,wire_color;
} PtReveal;

typedef struct {
  Bank bank;
  Maps *maps;
  float *packet;
  uint32_t stride;
  unsigned control;
  bool stellar;
  struct TraceBuffers *device;
  uint64_t vk_id; // Stable cache identity, independent of host address reuse.
  struct History *history;
  struct Fire *fire;
  struct PtMatExt *mat_ext;
  struct PtSpheres *spheres;
  struct PtMediums *mediums;
  PtReveal reveal;
} Scene;

typedef struct {
  const float *v;
  const uint32_t *i,*s,*maps;
  const float *p;
                 uint64_t nv,ni,ns,nm,np; } Input;

#pragma GCC visibility push(hidden)
bool pt_groom_valid(const float *box,unsigned records,unsigned count);
const char *pt_grow_guides(Bank *bank,const float *packet,unsigned words);
void pt_packs(World *world);
void pt_free_tree(Tree *tree);
bool pt_build(Tree *tree,const Box *boxes,uint32_t count);
bool pt_mesh(Mesh *mesh,const float *v,const uint32_t *indices);
void pt_set_coverage_key(uint32_t key);
Hit pt_hit(const World *w, Ray r,float time,uint32_t mask,float start,float end);
Hit pt_instance_hit(const World *w,unsigned id,Ray r,float time,float start,float end);
const char *pt_chart(const float *c,uint64_t nc,float *out,uint64_t n);
const char *pt_camera(const float *p);
const char *pt_prepare(Scene *scene,Input in,const Patch *patch,unsigned control);
const char *pt_world(World *world,Scene *scene,const float *p);
void pt_release(World *w);
const char *pt_maps(Maps **maps,const uint32_t *p,uint32_t n);
void pt_retain(Maps *maps);
const char *pt_bind(Maps *maps,const Material *m,bool current);
const char *pt_bind_ref(Maps *maps,uint32_t mask_ref);
const char *pt_maps_flush(Maps *maps);
void pt_maps_discard(Maps *maps);
V pt_tex(const Maps *maps,float binding,bool color,V2 uv,V2 dx,V2 dy);
float pt_tex_a(const Maps *maps,float binding,bool color,V2 uv,V2 dx,V2 dy);
V2 pt_tex_size(const Maps *maps,float binding,bool color);
float pt_tex_level(const Maps *maps,float binding,V2 uv,float lod);
V pt_tex_level3(const Maps *maps,float binding,bool color,V2 uv,float lod);
float pt_tex_level_a(const Maps *maps,float binding,bool color,V2 uv,float lod);
const char *pt_dome(World *w);
const char *pt_light_tree(World *w);
V pt_env(const World *w,V d,float *pdf);
V pt_env_sample(const World *w,float a,float b,V *dir,float *pdf);
const char *pt_mat_ext_pending(const uint32_t *exts,uint64_t nexts,const uint32_t *ext_of_draw,uint64_t ndraws);
void pt_mat_ext_clear_pending(void);
const char *pt_mat_ext_bind_pending(Maps *maps);
void pt_mat_ext_reset(Scene *s);
void pt_mat_ext_commit(Scene *s);
const char *pt_mat_ext_stage(const uint32_t *exts,uint64_t nexts,const uint32_t *ext_of_draw,uint64_t ndraws);
const BsMatExt *pt_mat_ext_lookup(const struct PtMatExt *t,uint32_t draw_id);
uint64_t pt_mat_ext_version(const struct PtMatExt *t);
uint32_t pt_mat_ext_max_medium(const struct PtMatExt *t);
const char *pt_mediums_pending(const uint32_t *mediums,uint64_t nmed);
void pt_mediums_clear_pending(void);
const char *pt_mediums_bind_pending(Maps *maps);
void pt_mediums_reset(Scene *s);
void pt_mediums_commit(Scene *s);
const char *pt_mediums_stage(const uint32_t *mediums,uint64_t nmed);
uint64_t pt_mediums_version(const struct PtMediums *m);
const char *pt_mediums_attach(World *w,const Scene *s);
bool pt_material_validate(const Material *m,char *reason,size_t cap);
const char *pt_spheres_pending(const float *spheres,uint64_t ns,const uint32_t *ext,uint64_t ne,
                               const uint32_t *spans,uint64_t nsp,const float *materials,uint64_t nm);
void pt_spheres_clear_pending(void);
const char *pt_spheres_bind_pending(Maps *maps);
void pt_spheres_reset(Scene *s);
void pt_spheres_commit(Scene *s);
const char *pt_spheres_stage(const float *spheres,uint64_t ns,const uint32_t *ext,uint64_t ne,
                             const uint32_t *spans,uint64_t nsp,const float *materials,uint64_t nm);
uint32_t pt_spheres_cloud_count(const struct PtSpheres *sp);
uint64_t pt_spheres_version(const struct PtSpheres *sp);
void pt_spheres_attach(World *w,const Scene *s,bool *sweep);
void pt_spheres_hit(const struct PtSpheres *sp,uint32_t obj_base,Ray r,float time,
                    uint32_t mask,float start,Hit *h,bool any);
V pt_sphere_hit_frame(const struct PtSpheres *sp,uint32_t prim,float time,V fallback,V *pos);
V pt_sphere_tint(const struct PtSpheres *sp,uint32_t prim);
const char *pt_reveal_pending(const float *p,uint64_t n);
void pt_reveal_clear_pending(void);
void pt_reveal_reset(Scene *s);
void pt_reveal_commit(Scene *s);
const char *pt_reveal_stage(const float *p,uint64_t n);
void pt_set_region(uint32_t x,uint32_t y,uint32_t w,uint32_t h);
const char *pt_render(Scene *s,unsigned w,unsigned h,const float *backdrop,float *out);
const char *pt_pick(Scene *s,const uint32_t *ext_of_draw,uint64_t neod,
                    unsigned w,unsigned h,unsigned px,unsigned py,float *out,uint64_t out_len);
#pragma GCC visibility pop
