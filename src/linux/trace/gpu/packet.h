#pragma once
#include "../../compute.h"
#include "../packet_layout.h"
#include "../maps.h"

enum { PageWidth=8192, MaxPages=8192, FogAirExtWords=16 };
static inline bool pt_has_fog_air_ext(const World *w) {
  return w->fog3.x>0.f || w->fog3.y>0.f || w->fog3.z>0.f || w->fog4.z>0.f ||
         w->air0.y>0.f || w->air0.z>0.f || w->air1.x>0.f || w->air1.y>0.f ||
         w->env_cam.w>0.f;
}
static inline bool pt_mat_ext_full(const BsMatExt *ext) {
  return ext && (ext->present_bits ||
                 (ext->weather_flags&~(uint32_t)BS_WEATHER_TRIPLANAR) ||
                 ext->weave_warp || ext->weft_finish || ext->weft_anisotropy!=0.f ||
                 ext->sheer ||
                 ext->fiber_tt || ext->fiber_tint || ext->diffuse_trans_color);
}
static inline bool pt_has_sheer_cover(const World *w) {
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    if (o->m.finish.w==0.f && o->m.medium.w<=1.f && o->ext &&
        (o->ext->sheer&(uint32_t)BS_MAT_EXT_SHEER_COVER_MASK)!=0u) return true;
  }
  return false;
}
typedef struct {
  Storage buffer;
  WGPUTexture texture;
  WGPUTextureView view;
  size_t capacity,written;
} Table;
typedef struct {
  WGPUTexture texture;
  WGPUTextureView view;
  WGPUSampler sampler;
  unsigned width,height,depth;
} Volume;
typedef struct TraceBuffers {
  Volume volume;
  Storage batch,objects,result,read,aux;
  Table nodes,indices,vertices,atlas;
  uint64_t bank_version,maps_version;
  int sky;
  uint32_t *roots;
  size_t node_count,index_count,pose_word;
} TraceBuffers;

// Exact counts include the cached prefix and each posed mesh instance.
// Keep the sizes on the host; no bounds decision depends on the driver.
typedef struct {
  size_t nodes,words,vertices,sky,texels,light_tree_words,medium_words,vol_words,sphere_nodes,sphere_words,me_words;
  unsigned rows;
  bool paged,mat_ext,fog_air_ext;
} Layout;

#pragma GCC visibility push(hidden)
bool pt_reserve(Compute *g,Table *table,bool paged,size_t bytes);
void pt_write(Compute *g,Table *table,size_t offset,const void *data,size_t bytes);
size_t pt_clusters(const World *w,Batch *batch);
const char *pt_volume(Compute *g,TraceBuffers *b,const World *w,Batch *packet,Extras *extra);
size_t pt_tile(const Exposure *e,Batch *batch);
const char *pt_layout(const Exposure *e,Layout *plan);
const char *pt_pack(Compute *gpu,TraceBuffers *b,const World *w,const Layout *plan,Batch *batch);
#pragma GCC visibility pop
