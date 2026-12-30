// The history source is a non-recursive exposure at a particular tick, not
// the previous output. Visibility is independent of the jittered estimate.
#pragma once
#include "transport.h"

enum : uint32_t { Gap=UINT32_MAX, Mixed=UINT32_MAX-1, Diffuse=0, Mirror=1, Transmit=2 };
typedef struct {
  V local,displacement;
  unsigned target;
  uint8_t kind,mean_vis;
  uint16_t vis_mask;
  float visibility,flux;
} Echo;
static_assert(sizeof(Echo)==48);
typedef struct {
  float *key;
  V4 *raw;
  Guide *guide;
  Echo *echo;
  Lens lens;
} Slot;
typedef struct {
  Exposure *e;
  Slot *current,*prior;
  const World *past;
  float *mass;
} Merge;

#pragma GCC visibility push(hidden)
const char *pt_raw(Scene *s,Exposure *e);
const char *pt_temporal(Scene *s,Exposure *e,V4 *temp);
uint32_t pt_pixel_budget(const Exposure *e,unsigned x,unsigned y);
void pt_guide_row(void *ctx,unsigned y);
void pt_project_row(void *ctx,unsigned y);
#pragma GCC visibility pop
