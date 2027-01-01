#include "domain.h"
#include "../air.h"

static inline V4 field(const Fire *f,V p,float t) {
  Size3 n=f->box.n,full={2*n.x,2*n.y,2*n.z};
  return tween(f->heat[0],f->heat[1],stencil(full,2*p+.5f),t);
}
float pt_soot(const World *w,V p,V d,float end,float time,float phase) {
  Chord h=pt_thermal_chord(w->c,(Ray){p,d},end);
  if (h.end<=h.start) return 1;
  const Fire *f=w->fire;
  float step=(h.end-h.start)/9,mass=0;
  V start=grid(f->box,p+d*(h.start+step*phase)),delta=step*d/f->box.pitch;
  for (int i=0;i<9;i++)
    mass+=field(f,start+i*delta,time).w;
  return expf(-mass*step);
}
// Emission over one step integrates to E*(1-T)/sigma, approaching E*ds
// as sigma goes to zero. Integrate each segment on the real ray, BEFORE
// a pane can rebase the apparent ray to the other side of its front face.
void pt_flame(const World *w,Ray r,float end,float time,float phase,V share,V *weight,V *sum) {
  Chord h=pt_thermal_chord(w->c,r,end);
  if (h.end<=h.start) return;
  if (peak(share)<=0) {
    *weight*=pt_soot(w,r.o,r.d,end,time,phase);
    return;
  }
  const Fire *f=w->fire;
  float length=h.end-h.start;
  V start=grid(f->box,r.o+h.start*r.d),axis=length*r.d/f->box.pitch;
  unsigned n=bound(ceilf(peak(vabs(axis))*1.62f),1,144);
  V step=axis/n,light=rgb(0);
  float ds=length/n,t=1;
  for (unsigned j=0;j<n;j++) {
    V p=start+(j+phase)*step;
    V4 c=field(f,p,time);
    if (c.w>.0001f) c.xyz+=sample4(f->scatter,stencil(f->box.n,p)).xyz;
    float tau=ds*c.w,tr=expf(-tau);
    float span=tau<.001f ? ds*(1-.5f*tau) : (1-tr)/hi(1.e-8f,c.w);
    light+=c.xyz*(t*span);
    t*=tr;
  }
  *sum+=*weight*(share*light);
  *weight*=t;
}
float pt_cone(const Lobes *l,V view,V d) {
  float slope=lo(l->alpha.x,l->alpha.y);
  if (l->coat>0) slope=lo(slope,l->gloss);
  return (1-smooth(.028f,.103f,slope))*smooth(.813f,.956f,dot(reflect(-view,l->frame.z),d));
}
V pt_thermal(const World *w,const Surface *s,const Lobes *l,V view,Net n,unsigned depth,float time,bool last,V *diff_out) {
  if (diff_out) *diff_out=rgb(0);
  const Fire *f=w->fire;
  if (!f || !f->lamps) return rgb(0);
  unsigned lo=0,right=f->lamps-1,dim=BounceDims+1+depth*BounceDims;
  float total=f->lights[right].cdf;
  if (!(total>0)) return rgb(0);
  float u=draw(n,dim)*total;
  while (lo<right) {
    unsigned j=(lo+right)/2;
    if (f->lights[j].cdf<=u) lo=j+1; else right=j;
  }
  Coal q=f->lights[lo];
  V flux=q.power*(total/hi(1.e-20f,q.power.x+q.power.y+q.power.z));
  if (peak(flux)<=0) return rgb(0);
  V d=q.center-s->p;
  Axes frame=basis(unit(d+v3(1.e-6f,0,0)));
  V2 point=disk(draw(n,dim+2),q.radius2*draw(n,dim+1));
  d+=point.x*frame.x+point.y*frame.y;
  V p=l->fiber ? pt_fiber_origin(s,d) :
    pt_offset(s,l->through && dot(d,s->frame.z)<0 ? -s->geometric : s->geometric);
  d+=s->p-p;
  float d2=dot(d,d),length=sqrtf(d2);
  if (d2<1.e-10f) return rgb(0);
  d/=length;
  if (!l->fiber && !l->through && dot(d,s->frame.z)<=0 && !(l->coat>0 && dot(d,s->coat_frame.z)>0)) return rgb(0);
  float start=l->fiber ? pt_fiber_exit(w,s,l->m,(Ray){p,d},time,length,Shadow) : 0;
  V filter=pt_visibility_from(w,p,d,length,time,start,0);
  if (peak(filter)<=0) return rgb(0);
  float t=pt_soot(w,p,d,length,time,draw(n,dim+3));
  if (haze(w->c)) t*=pt_air(w->c,p,d,length,hash32(n.seed+n.sample*53+dim));
  Response r=pt_eval(l,d);
  // The central lobe of a mirror is resolved by the actual continuation.
  // Partition power between that estimator and these coarser clusters.
  V scale=flux*filter*(t/(d2+q.radius2));
  if (diff_out) *diff_out=r.diffuse*scale;
  return (r.diffuse+r.spec*(last ? 1 : 1-pt_cone(l,view,d)))*scale;
}
