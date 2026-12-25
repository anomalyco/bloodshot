// Linux transport bench, linked into a private test library under target/.
// Same validator, BVHs, atlas, estimators and resolve as canvas.c. This is
// deliberately BELOW the studio ABI: e.g. malformed spans must not reach a
// device binding. No benchmark code or timing hooks in the production host.
#include "gpu/packet.h"

static Scene s;

const char *sensor(const float *v,unsigned nv,const unsigned *i,unsigned ni,
                   const unsigned *r,unsigned nr,const unsigned *m,unsigned nm,
                   const float *p,unsigned np,unsigned w,unsigned h,unsigned control,
                   float *out) {
  Input in={v,i,r,m,p,nv,ni,nr,nm,np};
  const char *err=pt_prepare(&s,in,NULL,control);
  return err ? err : pt_render(&s,w,h,NULL,out);
}
const char *chart(const float *camera,unsigned size,float *out,unsigned words) {
  return pt_chart(camera,size,out,words);
}
// Independently label a pinhole image from the last validated exposure.
// Excludes subpixel, lens, and shutter blur. For analysing which part of a
// frame contributes error; never a path input. Misses are UINT32_MAX.
// For an optional second mask, walk both surfaces of *finite* panes.
// Chief transmitted ray, ignoring dust, ripples and reflected paths. This
// is a region label, not an estimate of the light crossing an interface.
static uint32_t behind(const World *w,Ray r,Hit h) {
  for (int i=0;i<32 && found(h);i++) {
    const Material *m=&w->objects[h.id].m;
    if (m->finish.w!=-4) break;
    V n=m->z.xyz;
    bool front=dot(r.d,n)<0;
    if (!front) n=-n;
    float eta=front ? 1/m->medium.w : m->medium.w;
    float ci=-dot(n,r.d),ct2=1-eta*eta*(1-ci*ci);
    if (!(ct2>0)) return UINT32_MAX;
    r=(Ray){offset(r.o+h.t*r.d,-n),unit(eta*r.d+(eta*ci-sqrtf(ct2))*n)};
    h=pt_hit(w,r,.5f,Primary,0,FLT_MAX);
  }
  return h.id;
}
static const char *labels(unsigned width,unsigned height,uint32_t *out,bool glazing) {
  const float *c=s.packet;
  if (!c) return "shoot an exposure first";
  World w;
  const char *err=pt_world(&w,&s,c);
  if (!err) {
    Lens l=pt_lens(c,.5f);
    for (unsigned y=0;y<height;y++) for (unsigned x=0;x<width;x++) {
      Ray r={l.eye,unit(axis_ray(l,x+.5f,y+.5f,width,height))};
      Hit h=pt_hit(&w,r,.5f,Primary,0,FLT_MAX);
      out[y*width+x]=glazing ? behind(&w,r,h) : h.id;
    }
  }
  pt_release(&w);
  return err;
}

const char *visibility(unsigned width,unsigned height,uint32_t *out) {
  return labels(width,height,out,false);
}
const char *transmission(unsigned width,unsigned height,uint32_t *out) {
  return labels(width,height,out,true);
}

// Mesh cache bytes, excluding any per-frame top-level packets and
// shading caches (freed before sensor() returns).
size_t packet_bytes(void) {
  size_t n=0;
  for (unsigned i=0;i<s.bank.ns/4;i++) {
    Tree *t=&s.bank.meshes[i].tree;
    if (t->packed) n+=t->cost;
  }
  return n;
}

// Paired closest-hit / visibility oracle: same staged meshes and scene.
// Call after a successful render. The shadow contract, when
// there are no panes, explicitly doesn't require a particular blocker.
const char *hits(const float *rays,size_t count,unsigned *out,int packed) {
  if (!s.packet) return "shoot an exposure first";
  World w;
  const char *error=pt_world(&w,&s,s.packet);
  if (!error) {
    if (packed) pt_packs(&w);
    for (size_t i=0;i<count;i++,rays+=10,out+=5) {
      unsigned mask=rays[9];
      Ray r={load3(rays),load3(rays+3)};
      Hit h=pt_hit(&w,r,rays[6],mask,rays[7],rays[8]);
      if (mask==Shadow && !w.panes && found(h)) h=(Hit){0};
      static_assert(sizeof(Hit)==20);
      memcpy(out,&h,sizeof h);
    }
  }
  pt_release(&w);
  return error;
}
