// Stamp the actual rest mesh into the simulation domain. A minimum-time
// front travels along 26-connected fuel. Independent heating in the solver
// can also light disconnected fuel, but obstacles cannot carry a front.
#include "domain.h"

typedef struct {
  V4 *cell;
  unsigned *slot,*heap,used;
} Bed;
static void set(Bed *b,unsigned i,unsigned id) {
  b->slot[id]=i; b->heap[i]=id;
}
static void earlier(Bed *b,unsigned id,float t) {
  if (b->cell[id].w<=t) return;
  unsigned i=b->slot[id];
  if (!i) i=++b->used;
  b->cell[id].w=t;
  while (i>1 && b->cell[b->heap[i/2]].w>t) { set(b,i,b->heap[i/2]); i/=2; }
  set(b,i,id);
}
static unsigned pop(Bed *b) {
  unsigned first=b->heap[1],last=b->heap[b->used--],i=1;
  while (2*i<=b->used) {
    unsigned k=2*i;
    if (k<b->used && b->cell[b->heap[k+1]].w<b->cell[b->heap[k]].w) k++;
    if (b->cell[b->heap[k]].w>=b->cell[last].w) break;
    set(b,i,b->heap[k]); i=k;
  }
  set(b,i,last); b->slot[first]=0;
  return first;
}
static void fronts(Fire *f,Bed *b) {
  Domain box=f->box;
  Size3 n=box.n;
  for (unsigned j=0;j<volume(n);j++) {
    V4 c=b->cell[j];
    b->cell[j].w=FLT_MAX;
    if (c.y+c.z<=0 || c.x>=1) continue;
    float d=norm(center(box,j)-f->base);
    if (f->radius>0 && d<=f->radius && peak(f->radiance)>0) earlier(b,j,.09f*d/f->radius);
  }
  while (b->used) {
    unsigned j=pop(b);
    for (int k=-1;k<=1;k++)
      for (int y=-1;y<=1;y++)
        for (int x=-1;x<=1;x++) {
      unsigned a=j%n.x+x,d=j/n.x%n.y+y,e=j/(n.x*n.y)+k;
      if (a>=n.x || d>=n.y || e>=n.z) continue;
      unsigned id=index3(n,a,d,e);
      V4 c=b->cell[id];
      if (c.w<=b->cell[j].w || c.x>=1 || c.y+c.z<=0) continue;
      V step=box.pitch*v3(x,y,k);
      float distance=norm(step),speed=c.z>c.y ? .83f : .49f;
      float drag=(1.23f-.52f*(step.y/distance))*(1.19f+.76f*rand1(f->seed^id));
      earlier(b,id,b->cell[j].w+distance*drag/speed);
    }
  }
}
static void stamp(Fire *f,V a,V b,V c,unsigned kind) {
  Size3 n=f->box.n;
  V u=b-a,v=c-a;
  float area=.5f*norm(cross(u,v));
  if (!(area>0) || peak(-vmax(a,vmax(b,c)))>0 || peak(vmin(a,vmin(b,c))-vec3(n))>=0) return;
  float reach=hi(norm(u-v),hi(norm(u),norm(v)));
  unsigned m=bound(ceilf(1.76f*reach),1,768),slot=kind<3 ? kind-1 : 2;
  float weight=2*area/((m+1)*(m+2));
  for (unsigned i=0;i<=m;i++)
    for (unsigned j=0;j<=m-i;j++) {
    V p=a+(u*i+v*j)/(float)m;
    if (!(p.x>=0 && p.y>=0 && p.z>=0 && p.x<n.x && p.y<n.y && p.z<n.z)) continue;
    V4 *q=f->surface+index3(n,p.x,p.y,p.z);
    (*q)[slot]=kind==1 ? 1 : sat((*q)[slot]+weight);
  }
}
const char *fire_bed(Fire *f,const World *w) {
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=w->objects+i;
    if (o->m.finish.w || !o->m.close_x.w) continue;
    unsigned kind=o->m.close_x.w;
    f->fuel|=kind>=2; f->ash|=kind==4;
    Span s=w->bank->meshes[o->mesh].span;
    const float *v=w->bank->vertices+8*s.start;
    const uint32_t *ix=w->bank->indices+s.index;
    for (unsigned j=0;j<s.length;j+=3) {
      V p[3];
      for (int k=0;k<3;k++)
        p[k]=grid(f->box,point(o->open,load3(v+8*ix[j+k])))+.5f;
      stamp(f,p[0],p[1],p[2],kind);
    }
  }
  if (!f->fuel) return NULL;
  unsigned n=volume(f->box.n);
  Bed bed={f->surface,calloc(n,4),malloc((n+1)*4),0};
  if (bed.slot && bed.heap) fronts(f,&bed);
  bool ok=bed.slot && bed.heap;
  free(bed.slot); free(bed.heap);
  return ok ? NULL : "Scene3D ignition time allocation failed";
}
