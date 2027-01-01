// Mid-shutter, mid-pixel pinhole paths for *correspondence*, never colour.
#include "history.h"
#include "fuzz.h"
#include "mat_ext.h"

// Follow the principal transmitted ray. Carry apparent displacement in the
// front instance's frame. A plane parallel stack of thickness D contributes
// D / n to the paraxial depth, not D or the depth of its outer surface.
static void transmitted(const World *w,Ray r,Hit h,Surface s,Guide *g,Echo *b) {
  Ray primary=r;
  float z=h.t;
  Pose pose=at_time(w->objects+h.id,.5f);
  for (unsigned j=0;j<8;j++) {
    float ior=w->objects[h.id].m.medium.w;
    if (ior<=1) {
      b->local=s.local;
      b->target=h.id;
      b->displacement=project(dual(pose.b),primary.o+primary.d*z-s.p);
      return;
    }
    float eta=s.front ? 1/ior : ior,ci=sat(-dot(s.frame.z,r.d)),ct;
    fresnel(ci,eta,&ct);
    if (ct<=0) return;
    r=(Ray){pt_offset(&s,-s.geometric),unit(eta*r.d+(eta*ci-ct)*s.frame.z)};
    h=pt_hit(w,r,.5f,Primary,0,FLT_MAX);
    if (!found(h)) return;
    z+=h.t*(s.front ? 1/ior : 1);
    g->second+=h.t;
    s=pt_surface(w,h,r,.5f,0,basis(r.d),false,false);
  }
}
static void reflected(const World *w,Ray r,Surface s,Guide *g,Echo *b) {
  Ray ray={pt_offset(&s,s.geometric),reflect(r.d,g->normal)};
  Hit h=pt_hit(w,ray,.5f,reflection_mask(&w->objects[g->id].m),0,FLT_MAX);
  if (!found(h)) return;
  g->second=h.t;
  Pose pose=at_time(w->objects+h.id,.5f);
  b->target=h.id;
  b->local=project(dual(pose.b),ray.o+ray.d*h.t-pose.o);
}
static bool same_probe(Source a,Source b) {
  return a.ignore==b.ignore && a.length==b.length &&
         a.direction.x==b.direction.x && a.direction.y==b.direction.y &&
         a.direction.z==b.direction.z;
}
static bool probe_visibility(const World *w,const Surface *s,const Lobes *l,
                             V p,V bp,Source t,float u,float v,float choose,float *out) {
  if (t.pdf<=0) return false;
  float nd=dot(s->frame.z,t.direction);
  if (nd>0) {
    *out=lum(pt_visibility_from(w,p,t.direction,t.length,.5f,0,t.ignore));
    return true;
  }
  if (l->through>0 && nd<0) {
    Source back=pt_propose(w,bp,u,v,choose,false);
    if (back.pdf>0 && dot(s->frame.z,back.direction)<0) {
      *out=lum(pt_visibility_from(w,bp,back.direction,back.length,.5f,0,back.ignore));
      return true;
    }
  }
  return false;
}
// Matched first-bounce lighting probe. Re-evaluate a fixed quadrature in
// the same light coordinates every tick. Only the change of this proxy is
// used; the absolute radiance and all fine detail come from the path samples.
static void lighting(const World *w,const Surface *s,const Material *m,V view,Echo *b) {
  if (!w->light_count || m->finish.w>0 || peak(s->emission)>0) return;
  Lobes l=pt_finish(m,s,view);
  V p=pt_offset(s,s->geometric);
  V bp=l.through>0 ? pt_offset(s,-s->geometric) : p;
  float choose=(1+w->env_p)*.5f;
  Source center=pt_propose(w,p,.5f,.5f,choose,false);
  // Probe a deterministic pattern across finite emitters (including hidden-field
  // panels and finite-radius spherical point lights, which report delta=true)
  // so blockers crossing only the outer aperture still invalidate stale history.
  static const float rect_taps[13][2]={
    {.5f,.5f},
    {.05f,.05f},{.5f,.05f},{.95f,.05f},
    {.05f,.5f},            {.95f,.5f},
    {.05f,.95f},{.5f,.95f},{.95f,.95f},
    {.25f,.25f},{.75f,.25f},{.25f,.75f},{.75f,.75f},
  };
  static const float polar_taps[13][2]={
    {0.f,0.f},
    {.45f,0.f},{.45f,.25f},{.45f,.5f},{.45f,.75f},
    {.92f,0.f},{.92f,.125f},{.92f,.25f},{.92f,.375f},
    {.92f,.5f},{.92f,.625f},{.92f,.75f},{.92f,.875f},
  };
  Source edge0=pt_propose(w,p,0.f,0.f,choose,false);
  // Also test the 0.92 outer ring: a tiny soft directional light (e.g. 0.02 deg,
  // cos = 1 - 2^-24) rounds u=0.5 back to the axis while u=0.92 stays off-axis.
  bool point_like=same_probe(center,edge0) &&
                  same_probe(edge0,pt_propose(w,p,.92f,0.f,choose,false));
  bool polar=!point_like && same_probe(edge0,pt_propose(w,p,0.f,.5f,choose,false));
  const float (*taps)[2]=polar ? polar_taps : rect_taps;
  unsigned n_taps=point_like ? 1u : 13u,vis_n=0;
  float vis_sum=0;
  uint16_t mask=0;
  for (unsigned k=0;k<n_taps;k++) {
    float u=taps[k][0],v=taps[k][1];
    Source t=k==0 ? (polar ? edge0 : center) : pt_propose(w,p,u,v,choose,false);
    float val=0;
    if (probe_visibility(w,s,&l,p,bp,t,u,v,choose,&val)) {
      // Keep the exact center tap separate so a narrow translucent blocker
      // cannot be diluted below the 0.12 threshold by the 13-tap mean.
      if (k==0) b->visibility=val;
      vis_sum+=val;
      vis_n++;
      if (val>.5f) mask|=(uint16_t)(1u<<k);
    }
  }
  if (vis_n) b->mean_vis=(uint8_t)(sat(vis_sum/(float)vis_n)*255.f+.5f);
  b->vis_mask=mask;
  if (center.delta && w->light_count==1) return;
  // Gauss-Legendre on the area light, stratified emitter selection. This
  // estimates low-frequency change; a narrow highlight can miss all taps.
  if (l.ps>0 && s->rough<.32f) return;
  const float x[]={.069431844f,.330009478f,.669990522f,.930568156f};
  const float weight[]={.173927423f,.326072577f,.326072577f,.173927423f};
  for (int j=0;j<4;j++)
    for (int i=0;i<4;i++) {
    float selector=w->env_p+(1-w->env_p)*((((4*j+i)*7)%16+.5f)/16);
    Source t=pt_propose(w,p,x[i],x[j],selector,false);
    if (t.pdf<=0) continue;
    Response f=pt_eval(&l,t.direction);
    float v=lum((f.diffuse+f.spec*t.specular_scale)*t.radiance)/t.pdf;
    if (v>0) b->flux+=v*weight[i]*weight[j];
  }
}
static Guide pinpoint(const Exposure *e,Ray r,Lens l,Hit h,Echo *b) {
  const World *w=e->world;
  const Material *m=&w->objects[h.id].m;
  Surface s=pt_surface(w,h,r,.5f,2*l.slope*h.t/e->height,(Axes){l.right,l.up,l.fwd},false,true);
  Guide g={.id=h.id,.z=h.t*dot(l.fwd,r.d),.normal=s.frame.z,.local=s.local,
           .tint=rgb(1),.rough=s.rough};
  if (m->medium.w>1 && m->lamp.w>.5f) {
    b->kind=Transmit;
    g.rough=0;
    transmitted(w,r,h,s,&g,b);
  } else if (s.water>.01f || (s.metal>.25f && s.rough<.25f)) {
    b->kind=Mirror;
    if (s.water>.01f) { g.normal=m->scatter.w ? s.coat_frame.z : s.geometric; g.rough=0; }
    reflected(w,r,s,&g,b);
  } else {
    if (!m->finish.w && !peak(s.emission)) {
      V ga=pt_guide_diffuse_base(m,&s);
      if (s.ao<1.f) ga*=lerp(s.ao,1.f,s.metal);
      float fw=pt_fuzz_weight(m,&s);
      if (fw>0.f) {
        float ef=fuzz_ltc(hi(1.e-5f,sat(dot(-r.d,s.frame.z))),bound(pt_fuzz_rough(m,&s),.01f,1.f)).z;
        ga=mix(ga,pt_fuzz_color(m,&s)*s.ao,sat(sat(fw)*ef));
      }
      g.tint=vmax(ga,rgb(.002f));
    }
    lighting(w,&s,m,-r.d,b);
  }
  return g;
}
void pt_guide_row(void *ctx,unsigned y) {
  Merge *m=ctx;
  const Exposure *e=m->e;
  Slot *slot=m->current;
  Lens l=slot->lens;
  for (unsigned x=0;x<e->width;x++) {
    unsigned p=y*e->width+x;
    Echo b={.target=Gap};
    Ray r={l.eye,unit(axis_ray(l,x+.5f,y+.5f,e->width,e->height))};
    Hit h=pt_hit(e->world,r,.5f,Primary,0,FLT_MAX);
    slot->guide[p]=found(h) ? pinpoint(e,r,l,h,&b) :
                     (Guide){.id=Gap,.tint=rgb(1),.rough=-1,.z=60000};
    slot->echo[p]=b;
  }
}
// Decide the budget without consulting jittered samples. Conditioning a
// change of sample count on their visibility biases the final coverage.
uint32_t pt_pixel_budget(const Exposure *e,unsigned x,unsigned y) {
  const float *c=e->world->c;
  unsigned w=e->width,p=w*y+x;
  const Guide g=e->guide[p];
  const Material *m=g.id==Gap ? NULL : &e->world->objects[g.id].m;
  bool polished=m && m->emit.w>.75f && g.rough<.35f;
  uint32_t n=c[BS_CAM_SPP];
  if (c[BS_CAM_OPAQUE_SPP] && !polished && (!m || m->medium.w<=1)) n=lo(n,c[BS_CAM_OPAQUE_SPP]);
  if (c[BS_CAM_EDGE_BUDGET]>n) {
    unsigned offsets[4]={x ? p-1:p,x+1<w ? p+1:p,y ? p-w:p,y+1<e->height ? p+w:p};
    for (unsigned i=0;i<4;i++) {
      Guide h=e->guide[offsets[i]];
      V dn=g.normal-h.normal;
      if (g.id!=h.id || (polished && dot(dn,dn)>.008f)) return c[BS_CAM_EDGE_BUDGET];
    }
  }
  return n;
}
