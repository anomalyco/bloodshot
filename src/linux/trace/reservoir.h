#pragma once
#include "transport.h"

typedef struct Reservoir { V4 uvw,normal; } Reservoir;
typedef struct {
  V origin,dir,flux,diff;
  float distance;
  const Object *star;
  unsigned ignore;
  V full,full_diff;
  unsigned group;
  bool lamp;
} Candidate;

// Use the same number of independent fields, even on a tiled device.
static inline unsigned pt_fields(const Exposure *e) {
  size_t n=(size_t)e->width*e->height;
  return lo(4,lo(e->world->c[BS_CAM_SPP],hi(1,(256<<20)/(sizeof(Reservoir)*n))));
}
// Resample for scene-linear RGB error; don't suppress red and blue gels.
static inline float importance(V flux) { return (flux.x+flux.y+flux.z)*(1.f/3.f); }
#pragma GCC visibility push(hidden)
Candidate pt_proposal(const World *w,const Surface *s,const Lobes *l,V u,bool last);
float pt_seed_target(const World *w,const Surface *s,const Lobes *l,V u,bool last);
V pt_connect(const World *w,Candidate pick,float scale,float time,unsigned seed,
             const Surface *s,const Lobes *l,V *diff_out);
const char *pt_seed_di(Exposure *e);
V pt_reuse(const Exposure *e,unsigned index,const Surface *s,const Lobes *l,float distance,
           float time,Net n,bool last,V *diff_out,unsigned *group_out);
#pragma GCC visibility pop
