// Direct importance resampling. The frozen reservoir stores proposal
// COORDINATES rather than a light evaluated at the wrong position. Recompute
// BRDF, Jacobian, emitter falloff and MIS weight at the actual path vertex.
#include "reservoir.h"
#include "probes.h"

typedef struct {
  Exposure *e;
  Lens lens;
} Seed;

// A donor with zero response to one of the lights can take millions of
// samples to repay it, even with a positive weight floor. Gate reuse on
// channel and hemisphere support at the surface sample (not on the light
// the guide selected). Pack in z: <.013% relative error vs a 7.5% gate.
enum { SupportMask=1023 };
static inline unsigned support(const Surface *s,const Lobes *l) {
  V base=s->base;
  float cut=.02f*peak(base);
  return (base.x>cut) | ((base.y>cut)<<1) | ((base.z>cut)<<2) |
         ((l->through>.01f)<<3) | ((l->through>.99f)<<4) |
         ((base.x>0)<<5) | ((base.y>0)<<6) | ((base.z>0)<<7) |
         ((l->through>0)<<8) | ((l->through==1)<<9);
}
static inline uint32_t depth_bits(float distance) {
  uint32_t word;
  memcpy(&word,&distance,sizeof word);
  return word;
}
static inline float guide_z(float distance,unsigned code) {
  uint32_t word=(depth_bits(distance)&~SupportMask)|code;
  memcpy(&distance,&word,sizeof word);
  return distance;
}
static void seed_row(void *ptr,unsigned y) {
  Seed *ctx=ptr;
  const Exposure *e=ctx->e;
  const World *w=e->world;
  unsigned count=w->c[BS_CAM_DI_CANDIDATES];
  Lens lens=ctx->lens;
  for (unsigned x=0;x<e->width;x++) {
    if (w->alpha) pt_set_coverage_key(hash32(y*e->width+x+(uint32_t)w->c[BS_CAM_SAMPLE_TICK]*0x9e3779b9u));
    Ray r={lens.eye,unit(axis_ray(lens,x+.5f,y+.5f,e->width,e->height))};
    Hit h=pt_hit(w,r,.5f,Primary,0,FLT_MAX);
    if (!found(h)) continue;
    const Material *m=&w->objects[h.id].m;
    if (m->medium.w>1 || m->finish.w>0 || pt_is_holdout(m) || (!m->pbr.y && peak(m->emit.xyz)>0)) continue;
    Surface s=pt_surface(w,h,r,.5f,2*h.t*lens.slope/e->height,(Axes){lens.right,lens.up,lens.fwd},false,true);
    Lobes l=pt_finish(m,&s,-r.d);
    if (w->c[BS_CAM_PROBE_ITERS] && l.ps>0) l.ps=lerp(l.ps,1-l.pc,pt_probe_weight(w->c,s.p,s.frame.z));
    unsigned pixel=y*e->width+x;
    for (unsigned pass=0;pass<e->fields;pass++) {
      Reservoir *entry=&e->di[pass*e->width*e->height+pixel];
      unsigned seed=hash32(pixel+0x87e15badu+pass*0xb84615cbu+(uint32_t)w->c[BS_CAM_SAMPLE_TICK]*0x9e3779b9u);
      float sum=0,selected=1;
      for (unsigned j=0;j<count;j++) {
        unsigned key=seed+4*j;
        V u=v3(uniform(key),uniform(key+1),(j+uniform(key+2))/count);
        float t=pt_seed_target(w,&s,&l,u,w->c[BS_CAM_BOUNCES]==1);
        t=isnan(t) ? 1.e-14f : bound(t,1.e-14f,1.e30f);
        sum+=t;
        if (!j || uniform(key+3)*sum<t) { entry->uvw.xyz=u; selected=t; }
      }
      entry->uvw.w=(isfinite(sum) && isfinite(selected) && selected>0) ? sum/(count*selected) : 0;
      entry->normal=(V4){s.frame.z.x,s.frame.z.y,s.frame.z.z,guide_z(h.t,support(&s,&l))};
    }
  }
}
const char *pt_seed_di(Exposure *e) {
  if (!e->world->c[BS_CAM_DI_CANDIDATES] || (!e->world->light_count && !e->world->dome)) return NULL;
  size_t n=(size_t)e->width*e->height;
  // Repeating exactly one selection for every path leaves a variance floor.
  // Rotate up to four independent fields; retain a fresh draw at every spp.
  e->fields=pt_fields(e);
  e->di=calloc(n*e->fields,sizeof(Reservoir));
  if (!e->di) return "cannot allocate Scene3D direct-light reservoirs";
  Seed ctx={e,pt_lens(e->world->c,.5f)};
  bs_rows(e->height,seed_row,&ctx);
  return NULL;
}
V pt_reuse(const Exposure *e,unsigned pixel,const Surface *s,const Lobes *l,float distance,
           float time,Net n,bool last,V *diff_out,unsigned *group_out) {
  if (diff_out) *diff_out=rgb(0);
  if (group_out) *group_out=0u;
  const World *w=e->world;
  unsigned seed=hash32(n.seed+n.sample*2039u+0x3701f5cdu);
  unsigned extras=(unsigned)w->c[BS_CAM_DI_NEIGHBOURS]+1;
  int width=e->width,height=e->height;
  Reservoir *field=e->di+(n.sample%e->fields)*width*height;
  Candidate pick={0},fresh={0};
  float sum=0,selected=1;
  // Give two full rounds to spatial reuse, then fade over two rounds.
  // Give a fixed guide field finite total influence as SPP rises, without
  // consulting radiance, the selected light or any future sample budget.
  float round=n.sample/e->fields;
  float decay=1/(1+sq(hi(0,round-1)*.5f));
  // Deterministic cutoff independent of radiance/samples: preserves unbiasedness.
  if (decay<1.e-4f) extras=0;
  // Weight seeded reservoirs by their candidate count M against the M=1 fresh draw.
  float reuse=decay*w->c[BS_CAM_DI_CANDIDATES];
  unsigned code=extras ? support(s,l) : 0;
  float count=0,extra=0;
  for (unsigned j=0;j<=extras;j++) {
    V u;
    float factor=1;
    V normal=s->frame.z;
    if (!j) {
      u=v3(draw(n,5),draw(n,6),draw(n,7));
    } else {
      int index=pixel;
      if (j>1) {
        unsigned key=hash32(seed+17*j);
        int a=(int)(pixel%width)+(int)(key%13)-6;
        int b=(int)(pixel/width)+(int)((key>>16)%13)-6;
        if (a<0 || a>=width || b<0 || b>=height) continue;
        index=b*width+a;
      }
      Reservoir r=field[index];
      if (!(r.uvw.w>0 && isfinite(r.uvw.w)) || (depth_bits(r.normal.w)&SupportMask)!=code ||
          !(fabsf(r.normal.w-distance)<=.075f*distance) ||
          !(dot(r.normal.xyz,s->frame.z)>=.91f)) continue;
      u=r.uvw.xyz; factor=r.uvw.w*reuse;
      normal=r.normal.xyz;
      // Partition of unity in proposal coordinates. Transfer this donor's
      // share *behind* its horizon to the independent draw. Evaluate the
      // same mask on both coordinates, at the receiver, never substitute
      // a fresh sample because the selected pilot itself has zero flux.
      if (!l->fiber && !l->through && dot(normal,fresh.dir)<=0) extra+=reuse;
    }
    Candidate item=pt_proposal(w,s,l,u,last);
    if (!j) fresh=item;
    else if (!l->fiber && !l->through && dot(normal,item.dir)<=0) factor=0;
    float t=importance(item.flux),weight=factor*t;
    sum+=weight;
    if (!j || uniform(seed+31*j)*sum<weight) { pick=item; selected=t; }
    count+=j ? reuse : 1;
  }
  if (extra>0) {
    float t=importance(fresh.flux),weight=extra*t;
    sum+=weight;
    if (uniform(seed+2)*sum<weight) { pick=fresh; selected=t; }
  }
  if (!(sum>0 && selected>0 && isfinite(sum) && isfinite(selected))) return rgb(0);
  if (group_out) *group_out=pick.group;
  return pt_connect(w,pick,sum/(count*selected),time,seed+1,s,l,diff_out);
}
