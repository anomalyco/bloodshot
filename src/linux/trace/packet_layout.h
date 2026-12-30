#pragma once
#include "transport.h"

// Shared by film.wgsl.inc and vk/shaders/frame.glsl. wgpu selects chunks
// by aligned uniform offset. Vulkan overrides the tile via push constants.
typedef struct {
  float camera[CameraWords];
  uint32_t width,height,top,lights,origin,rows,first,end,sky,light_tree,sw,sh,mode;
  float env_p;
  uint32_t backdrop,di_base,di_origin,di_rows,di_fields,cells,iteration,panes;
  uint32_t stellar,draws,orbit,count,coal,clusters;
  V4 domain;
  float map_pitch;
  uint32_t pilots,mists;
  float contact_range,contact_loss;
  float fog_sun_inscatter,fog_anisotropy;
  uint32_t ext_base; // wgpu data[] word offset for (triplanar_scale, specular_aa) pairs (0 = none)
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
static_assert(sizeof(Batch)==512 && offsetof(Batch,light_tree)==356 && offsetof(Batch,sw)==360 && offsetof(Batch,backdrop)==376 && offsetof(Batch,domain)==432 && offsetof(Batch,fog0)==480);
static_assert(sizeof(DrawPacket)==4*DrawWords+64 && sizeof(DrawPacket)==480 && sizeof(Pixel)==96);
