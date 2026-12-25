#pragma once
#include "domain.h"

// Simulation work is sliced along z. All active workers participate in
// each barrier; no neighbouring slice is read while it is being written.
typedef struct {
  Fire *f;
  State *before,*after;
  unsigned begin,end,tick;
} Slab;
#pragma GCC visibility push(hidden)
void fire_predict(const Slab *slab);
void fire_react(const Slab *slab);
float fire_reach(const Fire *f,V ray);
void fire_rhs(const Slab *slab);
void fire_pressure(const Slab *slab,unsigned pass);
void fire_project(const Slab *slab);
#pragma GCC visibility pop

typedef struct { unsigned l,r,b,t,f,k; } Near;
static inline Near around(Size3 n,unsigned i,unsigned x,unsigned y,unsigned z) {
  unsigned plane=n.x*n.y;
  return (Near){x ? i-1 : i,x+1<n.x ? i+1 : i,y ? i-n.x : i,y+1<n.y ? i+n.x : i,
                z ? i-plane : i,z+1<n.z ? i+plane : i};
}
static inline V walls(Size3 n,V v,unsigned x,unsigned y,unsigned z) {
  if (!x || x+1==n.x) v.x=0;
  if (!y || y+1==n.y) v.y=0;
  if (!z || z+1==n.z) v.z=0;
  return v;
}
