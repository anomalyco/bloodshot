// Diffuse-only irradiance field. Each Jacobi iteration reads the completed
// previous field. No dependence on worker order or earlier frame requests.
#include "probes.h"
#include "air.h"
#include "reservoir.h"
typedef struct {
  const World *w;
  const Probe *prev;
  Probe *next;
} Lattice;

static V gather(const Probe *grid,const float *c,V p,V normal) {
  V coord=(p-load3(c+BS_CAM_PROBE_X))/c[BS_CAM_PROBE_SPACING]+.16f*normal;
  V at=vmin(load3(c+BS_CAM_PROBE_W)-1.0001f,vmax(rgb(0),coord));
  V cell=__builtin_elementwise_floor(at),frac=at-cell;
  unsigned width=c[BS_CAM_PROBE_W],height=c[BS_CAM_PROBE_H];
  V sum=rgb(0);
  float total=0;
  for (unsigned k=0;k<8;k++) {
    V bit=v3(k&1,(k>>1)&1,k>>2),q=cell+bit,weights=(bit>0) ? frac : 1-frac;
    unsigned index=(unsigned)q.x+width*((unsigned)q.y+height*(unsigned)q.z);
    const Probe *probe=grid+index;
    V delta=(coord-q)*c[BS_CAM_PROBE_SPACING];
    float distance=hi(.00001f,norm(delta));
    V direction=delta/distance,light=rgb(0);
    float mean=0,second=0;
    for (int j=0;j<3;j++) {
      int a=2*j+(normal[j]<0),b=2*j+(direction[j]<0);
      light+=sq(normal[j])*probe->face[a].xyz;
      mean+=sq(direction[j])*probe->face[b].w;
      second+=sq(direction[j])*probe->variance[b];
    }
    float var=hi(sq(.035f*c[BS_CAM_PROBE_SPACING]),second-sq(mean));
    float tail=var/(var+sq(hi(0,distance-mean)));
    float facing=sat(.5f-.5f*dot(normal,direction));
    float weight=weights.x*weights.y*weights.z*(.016f+sq(facing))*tail*tail*tail;
    sum+=weight*light;
    total+=weight;
  }
  return sum/hi(.001f,total);
}
V pt_indirect(const Probe *grid,const float *c,V p,V normal,const Lobes *l) {
  V kd=pt_probe_albedo(l);
  V front=(1-l->through)*gather(grid,c,p,normal);
  if (!l->through) return kd*front;
  V back=l->through*gather(grid,c,p,-normal);
  if (l->has_kt) return kd*front+pt_probe_trans_albedo(l)*back;
  return kd*(front+back);
}
static V background(const World *w,V direction) {
  const float *c=w->c;
  V sky=load3(c+BS_CAM_SKY_R)+load3(c+BS_CAM_ZENITH_R)*powf(sat(direction.y),c[BS_CAM_DOME_POWER]);
  // Finite emitters (including the directional disc) already have an
  // explicit connection at the receiver. The dome is integrated here.
  float pdf;
  if (w->dome) sky+=pt_env(w,direction,&pdf);
  return sky;
}
static V received(const Lattice *lattice,Ray r,Hit hit,float time,unsigned seed) {
  const World *w=lattice->w;
  if (!found(hit)) return background(w,r.d);
  const Material *m=&w->objects[hit.id].m;
  if (m->finish.w>0 || m->medium.w>1) return rgb(0);
  if (!m->pbr.y && peak(m->emit.xyz)>0) return m->emit.xyz;
  Surface s=pt_surface(w,hit,r,time,.125f*hit.t,basis(r.d),false,false);
  Lobes l=pt_finish(m,&s,-r.d);
  V value=s.emission;
  if (w->light_count) {
    V kd=pt_probe_albedo(&l);
    if (l.has_kt) l.kt=pt_probe_trans_albedo(&l);
    l.kd=kd;
    l.substrate=rgb(1);
    l.ps=0;
    l.pc=0;
    l.coat=0;
    l.fuzz_weight=0;
    l.pf=0;
    V u=v3(uniform(seed+1),uniform(seed+2),w->env_p+(1-w->env_p)*uniform(seed+3));
    value+=pt_connect(w,pt_proposal(w,&s,&l,u,true),1-w->env_p,time,seed+331,&s,&l,NULL);
  }
  if (lattice->prev) value+=pt_indirect(lattice->prev,w->c,s.p,s.frame.z,&l);
  return value;
}
static void cell(void *ptr,unsigned index) {
  Lattice *grid=ptr;
  const World *w=grid->w;
  const float *c=w->c;
  unsigned width=c[BS_CAM_PROBE_W],height=c[BS_CAM_PROBE_H];
  V q=v3(index%width,(index/width)%height,index/(width*height));
  V origin=load3(c+BS_CAM_PROBE_X)+c[BS_CAM_PROBE_SPACING]*q;
  Probe probe={0};
  float mass[6]={0};
  for (unsigned i=0;i<64;i++) {
    float y=(i+.5f)/32-1;
    V2 radial=disk(.618033989f*i+uniform(index),1-y*y);
    Ray r={origin,v3(radial.x,y,radial.y)};
    unsigned seed=hash32(64*index+i);
    float time=uniform(seed);
    Hit h=pt_hit(w,r,time,Indirect,0,FLT_MAX);
    float dist=lo(h.t,2.5f*c[BS_CAM_PROBE_SPACING]);
    V v=received(grid,r,h,time,seed);
    if (haze(c) && peak(v)>0) v*=pt_air(c,r.o,r.d,h.t,seed+61);
    for (int a=0;a<3;a++) {
      unsigned side=2*a+(r.d[a]<0);
      float weight=fabsf(r.d[a]);
      probe.face[side]+=weight*(V4){v.x,v.y,v.z,dist};
      probe.variance[side]+=weight*sq(dist);
      mass[side]+=weight;
    }
  }
  for (int i=0;i<6;i++) {
    probe.face[i]/=mass[i];
    probe.variance[i]/=mass[i];
  }
  grid->next[index]=probe;
}
const char *pt_bake(Exposure *e) {
  const float *c=e->world->c;
  if (!c[BS_CAM_PROBE_ITERS]) return NULL;
  unsigned count=c[BS_CAM_PROBE_W]*c[BS_CAM_PROBE_H]*c[BS_CAM_PROBE_D];
  Probe *a=malloc(count*sizeof(Probe)),*b=c[BS_CAM_PROBE_ITERS]>1 ? malloc(count*sizeof(Probe)) : NULL;
  if (!a || (c[BS_CAM_PROBE_ITERS]>1 && !b)) {
    free(a);
    free(b);
    return "cannot allocate Scene3D diffuse probe grid";
  }
  for (unsigned j=0;j<(unsigned)c[BS_CAM_PROBE_ITERS];j++) {
    Lattice l={e->world,j ? b : NULL,a};
    bs_rows(count,cell,&l);
    Probe *t=b;
    b=a;
    a=t;
  }
  free(a); e->grid=b;
  return NULL;
}
