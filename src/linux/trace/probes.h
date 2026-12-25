#pragma once
#include "transport.h"

typedef struct Probe {
  V4 face[6];
  float variance[8];
} Probe;
#pragma GCC visibility push(hidden)
V pt_probe_albedo(const Lobes *l);
V pt_indirect(const Probe *grid,const float *c,V p,V normal,float through);
const char *pt_bake(Exposure *e);
#pragma GCC visibility pop
