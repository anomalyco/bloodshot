#pragma once
#include "transport.h"

typedef struct Probe {
  V4 face[6];
  float variance[8];
} Probe;
#pragma GCC visibility push(hidden)
V pt_probe_albedo(const Lobes *l);
V pt_probe_trans_albedo(const Lobes *l);
V pt_indirect(const Probe *grid,const float *c,V p,V normal,const Lobes *l);
const char *pt_bake(Exposure *e);
static inline float pt_probe_weight(const float *c,V p,V normal) {
  if (!c[BS_CAM_PROBE_ITERS]) return 0.f;
  V coord=(p-load3(c+BS_CAM_PROBE_X))/c[BS_CAM_PROBE_SPACING]+.16f*normal;
  V upper=vmax(rgb(0),load3(c+BS_CAM_PROBE_W)-1.f);
  V clamped=vmin(upper,vmax(rgb(0),coord));
  return 1.f-smooth(.5f,1.5f,norm(coord-clamped));
}
#pragma GCC visibility pop
