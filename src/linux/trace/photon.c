// Forward transport from explicitly tagged apertures. Keep the caustic
// outside both the history and the outlier filter. Quantize once, *after*
// camera projection: Q28 addition with saturation commutes, float splats do not.
#include "air.h"
#include <stdatomic.h>

typedef _Atomic uint64_t Bin;
typedef struct {
  Exposure *e;
  Bin *bins;
  V4 *geo;
  V *horizontal;
  unsigned source,axis;
} Focus;
static void deposit(Bin *p,float value) {
  const uint64_t limit=1ull<<60;
  if (!(value>0)) return;
  uint64_t n=(uint64_t)((double)lo(value,0x1p32f)*0x1p28+.5);
  uint64_t old=atomic_load_explicit(p,memory_order_relaxed);
  while (old<limit && n && !atomic_compare_exchange_weak_explicit(p,&old,
      old+n>limit ? limit : old+n,memory_order_relaxed,memory_order_relaxed)) {}
}
static void connect(Focus *f,Hit h,const Surface *s,V incident,float time,unsigned key,V flux) {
  Exposure *e=f->e;
  const World *w=e->world;
  const float *c=w->c;
  Lens lens=pt_lens(c,time);
  V eye=lens.eye;
  if (lens.radius) eye=pt_primary(lens,c,0,0,e->width,e->height,(Net){key+411,0,true}).o;
  V delta=s->p-eye,n=s->frame.z,view=-unit(delta);
  float z=dot(delta,lens.fwd),nv=dot(n,view),nl=dot(n,incident);
  if (z<=0 || nv<=0 || nl<=0) return;
  // Project through the sampled pupil to the focus plane, then back to
  // the virtual sensor. Camera-side visibility is at the *same* time.
  V image=lens.radius ? delta+(eye-lens.eye)*(z/lens.focus) : delta;
  float pitch=2*lens.slope*z/e->height;
  float x=.5f*e->width+dot(image,lens.right)/pitch;
  float y=.5f*e->height-dot(image,lens.up)/pitch;
  if (!(x>=0 && x<e->width && y>=0 && y<e->height)) return;
  Hit seen=pt_hit(w,(Ray){eye,-view},time,Primary,0,FLT_MAX);
  if (seen.id!=h.id || fabsf(seen.t-norm(delta))>.0005f*seen.t) return;
  if (haze(c)) flux*=pt_air(c,eye,-view,seen.t,key+233);
  Lobes l=pt_finish(&w->objects[h.id].m,s,view);
  Response response=pt_eval(&l,incident);
  // pt_eval includes nl, already present in the density of arrivals.
  float area=sq(pitch)*dot(-view,lens.fwd)/nv;
  V result=(response.diffuse+response.spec)*flux*(c[BS_CAM_EXPOSURE]/(hi(.002f,nl)*area));
  Bin *bin=f->bins+3*((unsigned)y*e->width+(unsigned)x);
  for (int i=0;i<3;i++)
    deposit(bin+i,result[i]);
}
static void photon(Focus *f,unsigned id) {
  const World *w=f->e->world;
  const Object *o=w->objects+f->source;
  const Material *lamp=&o->m;
  unsigned key=hash32(id+f->source*0x9e3779b9u+(unsigned)w->c[BS_CAM_SAMPLE_TICK]*0x805f6fabu),band=id%3;
  float time=uniform(key+3),count=w->c[BS_CAM_PHOTONS];
  V p=point(o->open,v3(uniform(key)-.5f,uniform(key+1)-.5f,0)),axis=lamp->z.xyz;
  float a=(id+.5f)/count,b=(((id*0x9e3779b9u+f->source*0x21ac7315u)>>9)+.5f)*0x1p-23f;
  float cosine=lamp->cone.y,solid=TAU*(1-cosine),r=sqrtf(1-sq(cosine))/cosine;
  float x=lamp->cone.z>0 ? lo(r,lamp->cone.z) : r,y=lamp->cone.w>0 ? lo(r,lamp->cone.w) : r;
  V d;
  if (cosine>0 && 4*x*y<solid) {
    d=unit(axis+unit(lamp->x.xyz)*((2*a-1)*x)+unit(lamp->y.xyz)*((2*b-1)*y));
    solid=4*x*y*sq(dot(axis,d))*dot(axis,d);
  } else d=sphere_cap(axis,cosine,a,b);
  V flux=pt_emitted(w,o,p,d)*(o->area*dot(axis,d)*solid/count);
  Ray ray={offset(p,axis),d};
  const Material *inside=NULL;
  bool through=false,spectral=false;
  float u=uniform(key+19);
  float lambda=band==0 ? .600f+.070f*u : band==1 ? .510f+.090f*u : .425f+.085f*u;
  if (w->alpha) pt_coverage_key(key);
  for (unsigned depth=0;depth<12 && peak(flux)>0;depth++) {
    Hit h=pt_hit(w,ray,time,Indirect,0,FLT_MAX);
    if (!found(h)) return;
    const Material *m=&w->objects[h.id].m;
    if (m->finish.w>0) return;
    if (inside) {
      V ss=(inside->scatter.x==inside->scatter.y && inside->scatter.y==inside->scatter.z) ? rgb(scatter_rate(inside)) : inside->scatter.xyz;
      flux*=exp3(-(inside->medium.xyz+ss)*h.t);
    }
    else if (haze(w->c)) flux*=pt_air(w->c,ray.o,ray.d,h.t,key+541*depth);
    Surface s=pt_surface(w,h,ray,time,h.t*sqrtf(solid/count),basis(ray.d),false,false);
    if (m->medium.w<=1 || m->lamp.w<=0) {
      if (through && !inside && !(w->holdout && is_holdout(m))) connect(f,h,&s,-ray.d,time,key,flux);
      return;
    }
    if (!spectral && m->optic.z>0) {
      V hero=rgb(0);
      hero[band]=3;
      flux*=hero;
      spectral=true;
    }
    float ior=m->medium.w+m->optic.z*(1/sq(lambda)-1/sq(.5876f));
    float eta=s.front ? 1/ior : ior,ci=sat(-dot(s.frame.z,ray.d)),ct;
    float loss=fresnel(ci,eta,&ct);
    if (ct<=0) ray=(Ray){offset(s.p,s.geometric),reflect(ray.d,s.frame.z)};
    else {
      flux*=(1-loss)*(s.front ? m->lamp.w : 1);
      ray=(Ray){offset(s.p,-s.geometric),unit(eta*ray.d+(eta*ci-ct)*s.frame.z)};
      through=true;
      inside=s.front ? m : NULL;
    }
  }
}
static void launch(void *ptr,unsigned group) {
  Focus *f=ptr;
  unsigned stop=lo(group*128+128,f->e->world->c[BS_CAM_PHOTONS]);
  for (unsigned j=group*128;j<stop;j++)
    photon(f,j);
}
static void guide(void *ptr,unsigned y) {
  Focus *f=ptr;
  Exposure *e=f->e;
  Lens l=pt_lens(e->world->c,.5f);
  if (e->world->alpha) pt_coverage_key(0u);
  for (unsigned x=0;x<e->width;x++) {
    Ray r={l.eye,unit(axis_ray(l,x+.5f,y+.5f,e->width,e->height))};
    Hit h=pt_hit(e->world,r,.5f,Primary,0,FLT_MAX);
    V4 g={0,0,0,60000};
    if (found(h)) {
      g.xyz=pt_surface(e->world,h,r,.5f,0,basis(r.d),false,false).frame.z;
      g.w=h.t*dot(r.d,l.fwd);
    }
    f->geo[y*e->width+x]=g;
  }
}
static void gather(void *ptr,unsigned y) {
  Focus *f=ptr;
  Exposure *e=f->e;
  for (unsigned x=0;x<e->width;x++) {
    unsigned p=y*e->width+x;
    V4 g=f->geo[p];
    V sum=rgb(0);
    float total=0;
    for (int i=-5;i<=5;i++) {
      unsigned a=f->axis ? x : x+i,b=f->axis ? y+i : y;
      if (a>=e->width || b>=e->height) continue;
      unsigned q=b*e->width+a;
      V4 h=f->geo[q];
      V d=h.xyz-g.xyz;
      float weight=exp2f(-.209f*i*i-lo(30,fabsf(h.w-g.w)/hi(.0001f,.009f*g.w)+12*dot(d,d)));
      if (f->axis) sum+=weight*f->horizontal[q];
      else {
        Bin *bin=f->bins+3*q;
        sum+=(weight*0x1p-28f)*v3(bin[0],bin[1],bin[2]);
      }
      total+=weight;
    }
    if (f->axis) e->output[p].xyz+=sum/total;
    else f->horizontal[p]=sum/total;
  }
}
const char *pt_photons(Exposure *e) {
  const World *w=e->world;
  if (!w->c[BS_CAM_PHOTONS] || !w->glass) return NULL;
  Focus f={.e=e};
  size_t n=(size_t)e->width*e->height;
  const char *err=NULL;
  for (unsigned j=0;j<w->light_count;j++) {
    f.source=w->lights[j];
    const Material *m=&w->objects[f.source].m;
    if (m->finish.w!=5 || !m->lamp.z) continue;
    if (!f.bins) {
      f.bins=calloc(n,3*sizeof(Bin));
      f.geo=malloc(n*sizeof(V4)); f.horizontal=malloc(n*sizeof(V));
      if (!f.bins || !f.geo || !f.horizontal) { err="cannot allocate Scene3D photon grid"; break; }
    }
    bs_rows(((unsigned)w->c[BS_CAM_PHOTONS]+127)/128,launch,&f);
  }
  if (!err && f.bins) {
    bs_rows(e->height,guide,&f);
    for (f.axis=0;f.axis<2;f.axis++)
      bs_rows(e->height,gather,&f);
  }
  free(f.geo);
  free(f.horizontal);
  free(f.bins);
  return err;
}
