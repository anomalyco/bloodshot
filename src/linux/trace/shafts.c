// Single scattering. Sample a light's solid angle along the VIEW ray, then
// query the same moving occluders and pane throughput as a surface path.
// This is a separate, half-resolution pass. Extinction on both the surface
// estimator and the air-light connector is still evaluated at full fidelity.
#include "air.h"
typedef struct {
  Exposure *e;
  Lens lens;
  V4 *fog;
  unsigned w,h,vx0,vy0,vx1,vy1;
} Fog;
static inline float fract(float x) { return x-floorf(x); }
static float phase(float mu,float g) {
  float a=hi(1.e-10f,1+g*g-2*g*bound(mu,-1,1));
  return (1-g*g)/(4*PI*a*sqrtf(a));
}
static V scatter(const World *w,Ray ray,Chord chord,unsigned seed) {
  const float *c=w->c;
  unsigned n=(unsigned)c[BS_CAM_AIR_STEPS];
  V sum=rgb(0);
  float shift=uniform(seed);
  for (unsigned j=0;j<w->light_count;j++) {
    const Object *o=&w->objects[w->lights[j]];
    const Material *m=&o->m;
    if (!m->lamp.x || m->finish.w==4) continue;
    bool sun=m->finish.w==6,point=m->finish.w==8;
    V to=m->origin.xyz-ray.o;
    float mid=dot(ray.d,to);
    float radius=point ? sqrtf(m->cone.z) : .35f*sqrtf(o->area);
    float d=hi(norm(to-ray.d*mid),hi(.001f,radius));
    float start=atanf((chord.start-mid)/d),span=atanf((chord.end-mid)/d)-start;
    unsigned key=hash32(seed+j*13);
    V2 base={(key&65535u)+.5f,(key>>16)+.5f};
    base/=65536;
    for (unsigned k=0;k<n;k++) {
      float u=(k+fract(shift+.618033989f*k+.381966f*j))/n;
      float jac=chord.end-chord.start,t=chord.start+jac*u;
      if (c[BS_CAM_AIR_EQUIANGULAR]>0 && !sun && span>1.e-6f) {
        float a=tanf(start+u*span);
        t=bound(mid+d*a,chord.start,chord.end);
        jac=span*d*(1+a*a);
      }
      V p=ray.o+ray.d*t,flux,direction;
      float distance;
      float x=fract(base.x+.754877666f*k),y=fract(base.y+.569840296f*k);
      if (sun) {
        direction=sphere_cap(-m->z.xyz,m->cone.x,x,y);
        flux=m->emit.xyz*(2/(1+m->cone.x));
        distance=FLT_MAX;
      } else {
        V at=m->origin.xyz;
        if (!point) at+=(x-.5f)*m->x.xyz+(y-.5f)*m->y.xyz;
        V delta=at-p;
        distance=norm(delta);
        if (distance<1.e-8f) continue;
        direction=delta/distance;
        if (point) flux=pt_point_flux(w->maps,m,-direction,dot(delta,delta));
        else {
          flux=pt_emitted(w,o,at,-direction);
          flux*=lo(TAU,fabsf(dot(m->z.xyz,direction))*o->area/sq(distance));
        }
        if (peak(flux)<=0) continue;
      }
      unsigned ignore=pt_lamp_ignore(m);
      flux*=pt_visibility_from(w,p,direction,distance,uniform(key+k),0,ignore);
      if (peak(flux)<=0) continue;
      unsigned path=hash32(key+k+0x321a);
      if (w->mists) {
        flux*=pt_mist_trans(w,ray,t,.5f,uniform(path^0x51a7u));
        if (peak(flux)<=0) continue;
      }
      float eye=pt_air(c,ray.o,ray.d,t,path);
      float mass=c[BS_CAM_AIR_SIGMA_S]*pt_density(c,p)*eye*jac/n;
      float through=pt_air(c,p,direction,distance,path^0x36184du);
      sum+=flux*(m->lamp.x*phase(dot(direction,ray.d),c[BS_CAM_AIR_G])*mass*through);
    }
  }
  return sum;
}
static void shoot(void *ptr,unsigned row_idx) {
  Fog *f=ptr;
  unsigned y=f->vy0+row_idx;
  const World *w=f->e->world;
  for (unsigned x=f->vx0;x<f->vx1;x++) {
    unsigned i=y*f->w+x;
    Ray r={f->lens.eye,unit(axis_ray(f->lens,x*2+.5f,y*2+.5f,f->e->width,f->e->height))};
    Hit h=pt_hit(w,r,.5f,Primary,0,w->c[BS_CAM_AIR_DISTANCE]);
    Chord chord=pt_chord(w->c,r,h.t);
    V v=rgb(0);
    if (chord.start<chord.end)
      v=scatter(w,r,chord,hash32(i+(uint32_t)w->c[BS_CAM_SAMPLE_TICK]*0x9e3779b9u));
    f->fog[i]=(V4){v.x,v.y,v.z,h.t};
  }
}
static void composite(void *ptr,unsigned row_idx) {
  Fog *f=ptr;
  Exposure *e=f->e;
  unsigned y=e->roi_y+row_idx;
  const float *c=e->world->c;
  for (unsigned x=e->roi_x;x<e->roi_x+e->roi_w;x++) {
    V sum=rgb(0);
    float mass=0;
    if (!c[BS_CAM_AIR_BILATERAL]) sum=f->fog[f->w*(y/2)+x/2].xyz;
    else {
      Ray ray={f->lens.eye,unit(axis_ray(f->lens,x+.5f,y+.5f,e->width,e->height))};
      Hit h=pt_hit(e->world,ray,.5f,Primary,0,c[BS_CAM_AIR_DISTANCE]);
      for (int j=-2;j<=2;j++)
        for (int i=-2;i<=2;i++) {
        int a=(int)x/2+i,b=(int)y/2+j;
        if (a<0 || b<0 || a>=(int)f->w || b>=(int)f->h) continue;
        V4 value=f->fog[b*f->w+a];
        float range=hi(.001f,.035f*h.t);
        float k=exp2f(-.44f*(sq(a-.5f*x)+sq(b-.5f*y))-sq((h.t-value.w)/range));
        sum+=k*value.xyz;
        mass+=k;
      }
      if (mass>1.e-7f) sum/=mass;
      else {
        Chord chord=pt_chord(c,ray,h.t);
        if (chord.start<chord.end) sum=scatter(e->world,ray,chord,hash32(y*e->width+x));
      }
    }
    V add=sum*c[BS_CAM_EXPOSURE];
    e->output[y*e->width+x].xyz+=add;
    if (e->media) e->media[y*e->width+x].volume+=add;
  }
}
const char *pt_shafts(Exposure *e) {
  const World *w=e->world;
  if (!w->c[BS_CAM_AIR_SIGMA_S]) return NULL;
  bool active=false;
  for (unsigned j=0;j<w->light_count;j++)
    active|=w->objects[w->lights[j]].m.lamp.x>0;
  if (!active) return NULL;
  Fog fog={.e=e,.lens=pt_lens(w->c,.5f),.w=(e->width+1)/2,.h=(e->height+1)/2};
  fog.vx0=e->roi_x/2; fog.vy0=e->roi_y/2;
  fog.vx1=(e->roi_x+e->roi_w+1)/2; if (fog.vx1>fog.w) fog.vx1=fog.w;
  fog.vy1=(e->roi_y+e->roi_h+1)/2; if (fog.vy1>fog.h) fog.vy1=fog.h;
  fog.fog=e->cropped ? calloc((size_t)fog.w*fog.h,sizeof(V4)) : malloc(sizeof(V4)*fog.w*fog.h);
  if (!fog.fog) return "cannot allocate air scattering pass";
  bs_rows(fog.vy1-fog.vy0,shoot,&fog);
  bs_rows(e->roi_h,composite,&fog);
  free(fog.fog);
  return NULL;
}
