#pragma once
#include "../../compute.h"
#include "../transport.h"
#include "../maps.h"

enum { PageWidth=8192, MaxPages=8192 };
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
  size_t nodes,words,vertices,sky,texels;
  unsigned rows;
  bool paged;
} Layout;

// film.wgsl.inc. Chunks use aligned uniform offsets, not queue writes to
// one address between commands in a single submission.
typedef struct {
  float camera[CameraWords];
  uint32_t width,height,top,lights,origin,rows,first,end,sky,align,sw,sh,mode;
  float env_p;
  uint32_t backdrop,di_base,di_origin,di_rows,di_fields,cells,iteration,panes;
  uint32_t stellar,draws,orbit,count,coal,clusters;
  V4 domain;
  float map_pitch;
  uint32_t pilots,mists;
  float contact_range,contact_loss;
  float fog_sun_inscatter,fog_anisotropy,fog_pad;
  V4 fog0,fog1;
} Batch;
typedef struct {
  Material m;
  V4 nx,ny,nz;
  uint32_t mesh,mask,span,light;
} DrawPacket;
typedef struct {
  V4 total,normal_z,tint_rough;
  uint32_t id,samples;
  float second,third;
  V4 worst,next;
} Pixel;
static_assert(sizeof(Batch)==512 && offsetof(Batch,sw)==360 && offsetof(Batch,backdrop)==376 && offsetof(Batch,domain)==432 && offsetof(Batch,fog0)==480);
static_assert(sizeof(DrawPacket)==4*DrawWords+64 && sizeof(DrawPacket)==480 && sizeof(Pixel)==96);
#pragma GCC visibility push(hidden)
bool pt_reserve(Compute *g,Table *table,bool paged,size_t bytes);
void pt_write(Compute *g,Table *table,size_t offset,const void *data,size_t bytes);
size_t pt_clusters(const World *w,Batch *batch);
const char *pt_volume(Compute *g,TraceBuffers *b,const World *w,Batch *packet,Extras *extra);
size_t pt_tile(const Exposure *e,Batch *batch);
const char *pt_layout(const Exposure *e,Layout *plan);
const char *pt_pack(Compute *gpu,TraceBuffers *b,const World *w,const Layout *plan,Batch *batch);
#pragma GCC visibility pop
