// Constant-density projection, Neumann pressure at obstacles. The right
// hand side includes a transient divergence target for an expanding source.
#include "clock.h"

static inline float wall(const Fire *f,unsigned j,unsigned axis,float v) {
  return f->surface[j].x>.99f ? -v : f->motion[j][axis];
}
static inline float pressure(const Fire *f,const float *p,unsigned j,float center) {
  return f->surface[j].x>.99f ? center : p[j];
}
void fire_rhs(const Slab *s) {
  Fire *f=s->f;
  Size3 n=f->box.n;
  float age=f->dt*s->tick,drive=1-smooth(.021f,.12f,age);
  float radius=f->radius+(.53f+.49f*f->breakup)*f->burst*age;
  for (unsigned z=s->begin;z<s->end;z++)
    for (unsigned y=0;y<n.y;y++)
      for (unsigned x=0;x<n.x;x++) {
    unsigned i=index3(n,x,y,z);
    Near h=around(n,i,x,y,z);
    V v=f->motion[i].xyz;
    float div=wall(f,h.r,0,v.x)-wall(f,h.l,0,v.x)+wall(f,h.t,1,v.y)-wall(f,h.b,1,v.y)
             +wall(f,h.k,2,v.z)-wall(f,h.f,2,v.z);
    float expansion=.023f*s->after->gas[i].z;
    if (f->jets) {
      expansion+=1.238f*f->burst*f->rhs[i]*f->box.pitch.y/hi(.051f,f->radius);
    } else if (f->burst>0 && drive>0 && radius>0) {
      V p=center(f->box,i)-f->base;
      float d=norm(p),reach=1;
      if (f->breakup && d<radius*1.47f) reach=fire_reach(f,p/hi(1.e-5f,d));
      float fall=(1-smooth(.18f,1,d/(reach*radius)))*reach;
      expansion+=1.61f*f->burst*drive*fall*f->box.pitch.y/radius;
    }
    f->rhs[i]=.5f*div-expansion;
    f->pressure[0][i]=0;
  }
}
void fire_pressure(const Slab *s,unsigned pass) {
  Fire *f=s->f;
  Size3 n=f->box.n;
  unsigned plane=n.x*n.y;
  const float *restrict p=f->pressure[pass&1];
  const float *restrict rhs=f->rhs;
  const V4 *restrict surf=f->surface;
  float *restrict out=f->pressure[1-(pass&1)];
  for (unsigned z=s->begin;z<s->end;z++) {
    bool zin=z>0 && z+1<n.z;
    for (unsigned y=0;y<n.y;y++) {
      unsigned row=(z*n.y+y)*n.x;
      if (zin && y>0 && y+1<n.y && n.x>=2) {
        if (surf[row].x>.99f) out[row]=0;
        else {
          float v=p[row];
          float sum=(surf[row+1].x>.99f ? v : p[row+1])+v
                   +(surf[row+n.x].x>.99f ? v : p[row+n.x])+(surf[row-n.x].x>.99f ? v : p[row-n.x])
                   +(surf[row-plane].x>.99f ? v : p[row-plane])+(surf[row+plane].x>.99f ? v : p[row+plane]);
          out[row]=(sum-rhs[row])/6;
        }
        for (unsigned x=1;x+1<n.x;x++) {
          unsigned i=row+x;
          if (surf[i].x>.99f) { out[i]=0; continue; }
          float v=p[i];
          float sum=(surf[i+1].x>.99f ? v : p[i+1])+(surf[i-1].x>.99f ? v : p[i-1])
                   +(surf[i+n.x].x>.99f ? v : p[i+n.x])+(surf[i-n.x].x>.99f ? v : p[i-n.x])
                   +(surf[i-plane].x>.99f ? v : p[i-plane])+(surf[i+plane].x>.99f ? v : p[i+plane]);
          out[i]=(sum-rhs[i])/6;
        }
        unsigned e=row+n.x-1;
        if (surf[e].x>.99f) out[e]=0;
        else {
          float v=p[e];
          float sum=v+(surf[e-1].x>.99f ? v : p[e-1])
                   +(surf[e+n.x].x>.99f ? v : p[e+n.x])+(surf[e-n.x].x>.99f ? v : p[e-n.x])
                   +(surf[e-plane].x>.99f ? v : p[e-plane])+(surf[e+plane].x>.99f ? v : p[e+plane]);
          out[e]=(sum-rhs[e])/6;
        }
      } else for (unsigned x=0;x<n.x;x++) {
        unsigned i=row+x;
        if (surf[i].x>.99f) { out[i]=0; continue; }
        Near h=around(n,i,x,y,z);
        float v=p[i];
        float sum=pressure(f,p,h.r,v)+pressure(f,p,h.l,v)+pressure(f,p,h.t,v)+pressure(f,p,h.b,v)
                 +pressure(f,p,h.f,v)+pressure(f,p,h.k,v);
        out[i]=(sum-rhs[i])/6;
      }
    }
  }
}
void fire_project(const Slab *s) {
  Fire *f=s->f;
  Size3 n=f->box.n;
  unsigned plane=n.x*n.y;
  const float *restrict p=f->pressure[0];
  const V4 *restrict surf=f->surface;
  const V4 *restrict mot=f->motion;
  V4 *restrict aw=s->after->wind;
  for (unsigned z=s->begin;z<s->end;z++) {
    bool zin=z>0 && z+1<n.z;
    for (unsigned y=0;y<n.y;y++) {
      unsigned row=(z*n.y+y)*n.x;
      if (zin && y>0 && y+1<n.y && n.x>=2) {
        for (unsigned x=0;x<n.x;x+=n.x-1) {
          unsigned i=row+x;
          if (surf[i].x>.99f) { aw[i]=(V4){0}; continue; }
          Near h=around(n,i,x,y,z);
          float d=p[i];
          V grad=v3(pressure(f,p,h.r,d)-pressure(f,p,h.l,d),pressure(f,p,h.t,d)-pressure(f,p,h.b,d),
                    pressure(f,p,h.k,d)-pressure(f,p,h.f,d));
          V4 wind=mot[i];
          wind.xyz=walls(n,wind.xyz-.5f*grad,x,y,z);
          aw[i]=wind;
        }
        for (unsigned x=1;x+1<n.x;x++) {
          unsigned i=row+x;
          if (surf[i].x>.99f) { aw[i]=(V4){0}; continue; }
          float d=p[i];
          V grad=v3((surf[i+1].x>.99f ? d : p[i+1])-(surf[i-1].x>.99f ? d : p[i-1]),
                    (surf[i+n.x].x>.99f ? d : p[i+n.x])-(surf[i-n.x].x>.99f ? d : p[i-n.x]),
                    (surf[i+plane].x>.99f ? d : p[i+plane])-(surf[i-plane].x>.99f ? d : p[i-plane]));
          V4 wind=mot[i];
          wind.xyz-=.5f*grad;
          aw[i]=wind;
        }
      } else for (unsigned x=0;x<n.x;x++) {
        unsigned i=row+x;
        if (surf[i].x>.99f) { aw[i]=(V4){0}; continue; }
        Near h=around(n,i,x,y,z);
        float d=p[i];
        V grad=v3(pressure(f,p,h.r,d)-pressure(f,p,h.l,d),pressure(f,p,h.t,d)-pressure(f,p,h.b,d),
                  pressure(f,p,h.k,d)-pressure(f,p,h.f,d));
        V4 wind=mot[i];
        wind.xyz=walls(n,wind.xyz-.5f*grad,x,y,z);
        aw[i]=wind;
      }
    }
  }
}
