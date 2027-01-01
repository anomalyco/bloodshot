// Each cluster owns the integral over an 8³ block, averaged over the
// shutter. A second, coarser reduction illuminates the smoke itself.
#include "domain.h"

typedef struct { const Object *object; V emit; } FireLamp;
typedef struct {
  Fire *f;
  Instant at;
  const World *w;
  Size3 n,tiles;
  Coal *coarse;
  unsigned active_coarse;
  float soot_step;
  FireLamp key[8];
} Light;
static inline float sum3(V p) { return p.x+p.y+p.z; }
static void cluster(void *ptr,unsigned z) {
  Light *s=ptr;
  Fire *f=s->f;
  V pitch=.5f*f->box.pitch;
  Size3 n=s->n;
  for (unsigned y=0;y<n.y;y++)
    for (unsigned x=0;x<n.x;x++) {
    V energy=rgb(0),pos=rgb(0);
    for (int k=0;k<8;k++)
      for (int j=0;j<8;j++) {
      unsigned first=((8*z+k)*8*n.y+8*y+j)*8*n.x+8*x;
      for (int i=0;i<8;i++) {
        V q=.5f*(f->heat[0][first+i].xyz+f->heat[1][first+i].xyz);
        pos+=sum3(q)*(v3(i,j,k)+.5f);
        energy+=q;
      }
    }
    V center=f->box.o+pitch*(v3(x,y,z)*8+pos/hi(1.e-14f,sum3(energy)));
    V power=energy*(pitch.x*pitch.y*pitch.z);
    f->lights[index3(n,x,y,z)]=(Coal){center,power,5.6f*dot(pitch,pitch),sum3(power)};
  }
}
static void coarsen(Light *s) {
  Size3 n=s->n,t=s->tiles;
  for (unsigned z=0;z<t.z;z++)
    for (unsigned y=0;y<t.y;y++)
      for (unsigned x=0;x<t.x;x++) {
    V power=rgb(0),pos=rgb(0);
    float square=0,mass=0;
    for (unsigned k=6*z;k<6*z+6 && k<n.z;k++)
      for (unsigned j=6*y;j<6*y+6 && j<n.y;j++)
      for (unsigned i=6*x;i<6*x+6 && i<n.x;i++) {
        Coal c=s->f->lights[index3(n,i,j,k)];
        if (!(c.cdf>0)) continue;
        power+=c.power;
        pos+=c.center*c.cdf;
        mass+=c.cdf;
        square+=c.cdf*(dot(c.center,c.center)+c.radius2);
      }
    pos/=hi(1.e-12f,mass);
    s->coarse[index3(t,x,y,z)]=(Coal){pos,power,hi(0,square/hi(1.e-12f,mass)-dot(pos,pos)),mass};
  }
}
static inline float sample_y(const V4 *v,Stencil s) {
  const V4 *a=v+s.i,*b=a+s.z;
  V t=s.f;
  float lo=lerp(lerp(a[0].y,a[s.x].y,t.x),lerp(a[s.y].y,a[s.y+s.x].y,t.x),t.y);
  float hi=lerp(lerp(b[0].y,b[s.x].y,t.x),lerp(b[s.y].y,b[s.y+s.x].y,t.x),t.y);
  return lerp(lo,hi,t.z);
}
static float shadow_up(const Light *s,unsigned x,unsigned y,unsigned z,float sky_h) {
  Domain box=s->f->box;
  const V4 *gas=s->at.now->gas;
  float step_y=(sky_h/box.pitch.y)/7;
  unsigned col=z*box.n.y*box.n.x+x;
  float max_y=(float)(box.n.y-1),amount=0;
  for (unsigned j=0;j<7;j++) {
    float qy=y+step_y*(j+.5f);
    if (-qy<.5f && qy-box.n.y<-.5f) {
      float cy=lo(max_y,hi(qy,0));
      unsigned iy=(unsigned)cy;
      float fy=cy-iy;
      float a=gas[col+iy*box.n.x].y;
      float b=iy+1<box.n.y ? gas[col+(iy+1)*box.n.x].y : a;
      amount+=lerp(a,b,fy);
    }
  }
  return expf(-amount*s->soot_step*sky_h);
}
static float shadow_len(const Light *s,V p,V dir,float dist) {
  Domain box=s->f->box;
  V step=(dir/box.pitch)/7;
  float amount=0;
  for (unsigned j=0;j<7;j++) {
    V q=p+step*(j+.5f);
    if (peak(-q)<.5f && peak(q-vec3(box.n))<-.5f)
      amount+=sample_y(s->at.now->gas,stencil(box.n,q));
  }
  return expf(-amount*s->soot_step*dist);
}
static float vent_transmission(const Fire *f,V p,V d) {
  Size3 n=f->box.n,full={2*n.x,2*n.y,2*n.z};
  float dist=norm(d),stop=lo(dist,19*f->trail.z);
  V axis=d*(stop/hi(.0001f,dist))/f->box.pitch;
  float depth=0;
  for (unsigned i=0;i<8;i++) {
    float u=(i+.5f)*.125f;
    V q=p+axis*sq(u)+.5f;
    if (peak(-q)<0 && peak(q-vec3(n))<0)
      depth+=sample4(f->heat[1],stencil(full,2*q-.5f)).w*(u*.25f);
  }
  return expf(-depth*stop);
}
static void illuminate(void *ptr,unsigned z) {
  Light *s=ptr;
  Fire *f=s->f;
  State *a=s->at.previous,*b=s->at.now;
  Domain box=f->box;
  bool has_trail=f->trail.w>0 && s->at.time>f->trail.x;
  float strength=lerp(.0194f,.0337f,f->breakup);
  float fill_k=lerp(.109f,.035f,f->breakup)/(4*PI);
  V amb=load3(s->w->c+8);
  V pale=(f->slope ? v3(.96f,.97f,.98f) : v3(.77f,.85f,.93f))/(4*PI*strength);
  for (unsigned y=0;y<box.n.y;y++) {
    float sky_h=box.pitch.y*(box.n.y-y-.5f);
    for (unsigned x=0;x<box.n.x;x++) {
      unsigned i=index3(box.n,x,y,z);
      float soot=f->soot*lerp(a->gas[i].y,b->gas[i].y,s->at.blend);
      float burnt=f->fuel ? lerp(a->skin[i].y,b->skin[i].y,s->at.blend) : 0;
      V light=rgb(0);
      V q=v3(x,y,z);
      float ash=has_trail ? fire_trail(f,q+.5f,s->at.time) : 0;
      if (soot+ash>.00035f) {
        V p=box.o+(q+.5f)*box.pitch;
        float sky=shadow_up(s,x,y,z,sky_h);
        light=amb*lerp(.22f+.27f*sky,.189f+.741f*sky,f->breakup);
        for (unsigned j=0;j<8 && s->key[j].object;j++) {
          const Object *o=s->key[j].object;
          V d=o->open.o-p;
          float d2=dot(d,d),dist=sqrtf(hi(d2,1.e-9f));
          if (o->m.finish.w==8) {
            V flux=pt_point_flux(s->w->maps,&o->m,-d/dist,d2);
            if (peak(flux)>0) {
              float vis=f->slope ? vent_transmission(f,q,d) : shadow_len(s,q,d,d2>=1.e-9f ? dist : sqrtf(d2));
              light+=flux*(o->m.lamp.x*vis*strength);
            }
            continue;
          }
          float mu=-dot(o->open.b.z,d)/dist;
          float beam=o->m.finish.w==5 ? hi(mu,0)*smooth(o->m.cone.y,o->m.cone.x,mu)
                    : (o->m.finish.w==2 && o->m.cone.x>0 ? hi(mu,0) : 1);
          if (beam>0) {
            float vis=f->slope ? vent_transmission(f,q,d) : shadow_len(s,q,d,d2>=1.e-9f ? dist : sqrtf(d2));
            light+=s->key[j].emit*(o->m.lamp.x*o->area*beam/(d2+o->area))*vis*strength;
          }
        }
        V fill=rgb(0);
        for (unsigned j=0;j<s->active_coarse;j++) {
          Coal c=s->coarse[j];
          V d=c.center-p;
          float d2=dot(d,d);
          fill+=c.power*(shadow_len(s,q,d,sqrtf(d2))/(d2+c.radius2+.0051f));
        }
        light=(light+fill*fill_k)*(soot+ash*pale);
      }
      f->scatter[i]=v4(vmin(light,rgb(65000)),burnt);
    }
  }
}
const char *fire_lights(Fire *f,Instant at,const World *w) {
  Size3 dims=f->box.n,n={dims.x/4,dims.y/4,dims.z/4},tiles={(n.x+5)/6,(n.y+5)/6,(n.z+5)/6};
  Light s={.f=f,.at=at,.w=w,.n=n,.tiles=tiles};
  s.coarse=malloc(volume(tiles)*sizeof(Coal));
  if (!s.coarse) return "cannot allocate Scene3D thermal sources";
  s.soot_step=f->soot/7;
  bs_rows(n.z,cluster,&s);
  coarsen(&s);
  for (unsigned i=0;i<volume(tiles);i++)
    if (!(s.coarse[i].cdf<1.e-7f)) s.coarse[s.active_coarse++]=s.coarse[i];
  float acc=0;
  for (unsigned i=0;i<f->lamps;i++) {
    acc+=f->lights[i].cdf;
    f->lights[i].cdf=acc;
  }
  float ranked[8]={0};
  for (unsigned i=0;i<w->light_count;i++) {
    const Object *o=w->objects+w->lights[i];
    if (o->m.finish.w==6 || o->m.lamp.x<=0) continue;
    FireLamp lamp={o,o->m.emit.xyz};
    if (o->m.finish.w==BS_DRAW_SOFTBOX && o->m.pbr.y>0)
      lamp.emit*=pt_color_mean(w->maps,o->m.pbr.y);
    float power=o->area*peak(lamp.emit)*o->m.lamp.x;
    for (int j=0;j<8 && power>0;j++) if (power>ranked[j]) {
      FireLamp other=s.key[j];
      s.key[j]=lamp;
      lamp=other;
      float weaker=ranked[j];
      ranked[j]=power;
      power=weaker;
    }
  }
  bs_rows(dims.z,illuminate,&s);
  free(s.coarse);
  return NULL;
}
