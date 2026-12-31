#include "domain.h"
#include <stdio.h>

void pt_quench(Scene *s) {
  Fire *f=s->fire;
  if (!f) return;
  free(f->key);
  free(f->surface);
  free(f->predicted);
  free(f->rhs);
  free(f->scatter); free(f->lights);
  for (int i=0;i<2;i++) {
    free(f->state[i].block);
    free(f->heat[i]);
  }
  for (int i=0;i<Anchors;i++)
    free(f->saved[i].block);
  free(f); s->fire=NULL;
}
static unsigned cells(float size,float scale) { return bound(4*ceilf(size*scale*.25f),8,176); }
static bool allocate(Fire *f) {
  size_t n=volume(f->box.n),fields=4+f->fuel+f->ash;
  for (int i=0;i<2;i++) {
    State *s=f->state+i;
    s->block=calloc(n,fields*sizeof(V4));
    f->heat[i]=malloc(8*n*sizeof(V4));
    if (!s->block || !f->heat[i]) return false;
    s->wind=s->block;
    s->gas=s->wind+n;
    s->a=s->gas+n;
    s->b=s->a+n;
    if (f->fuel) s->skin=s->b+n;
    if (f->ash) s->ash=s->skin+n;
  }
  f->scatter=malloc(n*sizeof(V4));
  f->lamps=n/64;
  f->lights=malloc(f->lamps*sizeof(Coal));
  f->predicted=malloc(n*4*sizeof(V4));
  f->rhs=malloc(n*3*sizeof(float));
  if (!f->predicted || !f->rhs || !f->scatter || !f->lights) return false;
  f->mixed=f->predicted+n;
  f->spin=f->mixed+n;
  f->motion=f->spin+n;
  f->pressure[0]=f->rhs+n; f->pressure[1]=f->rhs+2*n;
  f->limit=lo(Anchors,(384<<20)/(n*fields*sizeof(V4)));
  return true;
}
// No clock, camera or illumination state in the checkpoint key. Soot is
// an optical density and can be edited independently of its advected mass.
static const char *identify(Scene *s,const World *w,const Material *m) {
  const float *c=w->c;
  Jet jet[BS_BURST_STREAMS];
  unsigned jets=0;
  size_t size=DrawWords+9;
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=w->objects+i;
    if (o->m.finish.w==BS_DRAW_BURST_JET) jet[jets++]=(Jet){o->m.base,o->m.origin,o->m.cone};
    if (!o->m.finish.w && o->m.close_x.w) size+=18;
  }
  size+=jets*sizeof(Jet)/sizeof(float);
  float *key=malloc(size*sizeof(float));
  if (!key) return "cannot allocate Scene3D plume key";
  memcpy(key,m,sizeof *m);
  key[BS_PLUME_SHUTTER_S]=key[BS_PLUME_AGE_S]=key[BS_PLUME_SOOT]=0;
  key[BS_PLUME_RAD_R]=peak(m->emit.xyz)>0 ? 1.f : 0.f;
  key[BS_PLUME_RAD_G]=key[BS_PLUME_RAD_B]=0;
  key[BS_PLUME_ALBEDO_R]=key[BS_PLUME_ALBEDO_G]=key[BS_PLUME_ALBEDO_B]=key[BS_PLUME_ANISOTROPY]=0;
  key[BS_PLUME_GROUND_ALBEDO_R]=key[BS_PLUME_GROUND_ALBEDO_G]=key[BS_PLUME_GROUND_ALBEDO_B]=0;
  key[BS_PLUME_TRAIL_START_S]=key[BS_PLUME_TRAIL_DURATION_S]=key[BS_PLUME_TRAIL_RADIUS]=
    key[BS_PLUME_TRAIL_DOWN_SLOPE]=key[BS_PLUME_TRAIL_EXTINCTION]=0; // optical trail
  memcpy(key+DrawWords,c+BS_CAM_AIR_BOX_X,8*sizeof(float));
  key[DrawWords+7]=0;
  key[DrawWords+8]=jets;
  memcpy(key+DrawWords+9,jet,jets*sizeof(Jet));
  float *out=key+DrawWords+9+jets*sizeof(Jet)/sizeof(float);
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=w->objects+i;
    if (o->m.finish.w || !o->m.close_x.w) continue;
    memcpy(out,o->m.values,16*sizeof(float));
    out[16]=o->m.close_x.w; out[17]=o->m.finish.z;
    out+=18;
  }
  Fire *f=s->fire;
  if (f && f->version==s->bank.version && f->words==size && !memcmp(key,f->key,size*4)) {
    free(key); return NULL;
  }
  pt_quench(s);
  s->fire=f=calloc(1,sizeof *f);
  if (!f) { free(key); return "cannot allocate Scene3D plume"; }
  f->key=key;
  f->version=s->bank.version;
  f->words=size;
  f->base=m->origin.xyz;
  f->velocity=m->base.xyz;
  f->radiance=m->emit.xyz;
  f->radius=.5f*m->x.x; f->height=m->cone.x;
  f->seed=(unsigned)m->cone.w; f->turbulence=m->base.w;
  f->duration=m->lamp.x; f->burst=m->optic.w;
  f->jets=jets;
  memcpy(f->jet,jet,jets*sizeof(Jet));
  f->hz=jets ? 2*TickHz : TickHz;
  f->dt=1.f/f->hz;
  V extent=load3(c+BS_CAM_AIR_BOX_HX),span=2*extent;
  float scale=m->detail.x/peak(span);
  Size3 n={cells(span.x,scale),cells(span.y,scale),cells(span.z,scale)};
  f->box=(Domain){load3(c+BS_CAM_AIR_BOX_X)-extent,span/vec3(n),n};
  f->surface=calloc(volume(n),sizeof(V4));
  const char *err=f->surface ? fire_bed(f,w) : "cannot allocate Scene3D fuel cells";
  if (!err && !allocate(f)) err="cannot allocate Scene3D thermal fields";
  if (err) pt_quench(s);
  return err;
}
const char *pt_ignite(Scene *s,World *w) {
  const Material *m=w->pilot;
  if (!m) return NULL;
  const char *err=identify(s,w,m);
  if (err) goto fail;
  Fire *f=w->fire=s->fire;
  f->radiance=m->emit.xyz;
  f->soot=m->cone.z;
  f->trail=v4(m->medium.xyz,m->detail.w);
  f->slope=m->finish.y;
  f->breakup=m->detail.y;
  bool vent_only=f->slope && !f->soot && !peak(f->radiance);
  unsigned start=f->step;
  for (int j=0;j<2;j++) {
    float age=hi(0,m->cone.y+j*m->optic.y),tick=vent_only ? 0 : age*f->hz;
    unsigned end=ceilf(tick);
    if ((err=fire_advance(f,end))) goto fail;
    Instant at={f->state+((end+1)&1),f->state+(end&1),age,1+tick-end,end};
    if (j && !m->optic.y) memcpy(f->heat[1],f->heat[0],8ull*volume(f->box.n)*sizeof(V4));
    else fire_refine(f,at,j);
    if (f->ash && (err=fire_blades(f,w,at,j))) goto fail;
    if (j && (err=fire_lights(f,at,w))) goto fail;
  }
  if (getenv("BLOODSHOT_GPU_INFO")) {
    Size3 n=f->box.n;
    fprintf(stderr,"trace: CPU plume %ux%ux%u @%u Hz tick %u -> %u, %u anchors, %u clusters, %.7g power\n",
            n.x,n.y,n.z,f->hz,start,f->step,f->limit,f->lamps,f->lights[f->lamps-1].cdf);
  }
  return NULL;
fail:
  w->fire=NULL;
  pt_quench(s);
  return err;
}
