#pragma once
#include "world.h"

typedef struct {
  unsigned width,height,levels;
  uint64_t stamp; // monotonic non-zero generation per decoded mip chain
  V mean;
  bool has_mean;
  V *pixels[15];
  float *alpha[15]; // NULL when every texel is opaque (1.0); always linear
} Mips;
typedef struct {
  const uint32_t *record;
  Mips role[2];
  unsigned active,wanted,prior,pending;
} Image;
struct Dome {
  int source;
  uint32_t width,height;
  V *pixels;
  double *cdf;
  uint64_t stamp; // monotonic non-zero generation per built dome
};
typedef struct {
  const uint32_t *data; // points into Maps.bytes (record + 2)
  V4 *bounds;           // 8^3 brick per-channel maxima with 1-voxel halo
  uint32_t map_index;   // 1-based Geometry3D.maps index (0 = unused)
  uint32_t nx,ny,nz,bx,by,bz;
  uint64_t stamp;       // LRU vol_frame
  uint64_t gen;         // monotonic non-zero generation per uploaded volume
  uint8_t nz_mask;      // bit 0=R, 1=G, 2=B, 3=A
  bool f16;
} PtVol3D;
struct Maps {
  uint64_t version,next_stamp;
  uint32_t *bytes,n,used;
  Image *images;
  uint32_t *pending_ids,pending_count;
  Dome dome;
  PtVol3D *vols;
  uint32_t vol_count;
  uint64_t vol_frame;
};
