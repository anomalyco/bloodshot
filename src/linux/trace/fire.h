// A solver belongs to the staged Scene. Its fixed-clock checkpoints are
// independent of the camera, the optical material on the fuel, and lights.
#pragma once
#include "transport.h"

typedef struct Fire Fire;
#pragma GCC visibility push(hidden)
void pt_vent_bounds(float *c,unsigned words);
const char *pt_ignite(Scene *scene,World *w);
void pt_quench(Scene *s);
void pt_flame(const World *w,Ray r,float end,float time,float phase,V share,V *weight,V *sum);
float pt_soot(const World *w,V p,V d,float end,float time,float phase);
V pt_thermal(const World *w,const Surface *s,const Lobes *l,V view,Net n,unsigned depth,float time,bool last,V *diff_out);
float pt_cone(const Lobes *l,V view,V d);
void pt_char(const World *w,const Object *o,Surface *s,float spent);
#pragma GCC visibility pop
