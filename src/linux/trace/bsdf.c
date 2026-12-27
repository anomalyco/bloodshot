// The GGX sampler, white-furnace integral, MIS density and evaluator share
// the same visible normal distribution and separable Smith shadowing.
#include "probes.h"
#include "fuzz.h"
#ifdef _WIN32
#include "../../win/compat.h"
#else
#include <pthread.h>
#endif

static inline float fifth(float x) { return sq(sq(x))*x; }
static inline V2 slopes(float alpha,float aspect) {
  return (V2){hi(.0004f,alpha/aspect),hi(.0004f,alpha*aspect)};
}
static inline float smith(V v,V2 a) {
  return 2*v.z/hi(1.e-7f,v.z+sqrtf(sq(v.x*a.x)+sq(v.y*a.y)+sq(v.z)));
}
static inline V visible(V v,V2 a,V2 p) {
  v=unit(v3(v.x*a.x,v.y*a.y,v.z));
  V t=v.z<.99999f ? unit(v3(-v.y,v.x,0)) : v3(1,0,0);
  p.y=lerp(sqrtf(sat(1-p.x*p.x)),p.y,.5f*(1+v.z));
  V h=t*p.x+cross(v,t)*p.y+v*sqrtf(sat(1-p.x*p.x-p.y*p.y));
  return unit(v3(h.x*a.x,h.y*a.y,hi(0,h.z)));
}
static inline float density(V v,V h,V2 a) {
  float d=1/(PI*a.x*a.y*sq(sq(h.x/a.x)+sq(h.y/a.y)+sq(h.z)));
  return d*smith(v,a)/(4*hi(1.e-6f,v.z));
}

// Compact 4D LUT. Only initialized for worlds with a real specular lobe.
enum { Rows=28, Stretch=10, Headings=5, Samples=512 };
static V2 lut[Stretch*Headings][Rows][Rows],points[Samples];
static void slice(void *unused,unsigned k) {
  (void)unused;
  float aspect=lerp(1,sqrtf(.08f),(k/Headings)/(Stretch-1.f));
  float heading=(k%Headings)/(Headings-1.f);
  for (unsigned j=0;j<Rows;j++) {
    float rough=j/(Rows-1.f);
    V2 a=slopes(rough*rough,aspect);
    for (unsigned x=0;x<Rows;x++) {
      float z=hi(.0001f,sq(x/(Rows-1.f)));
      V v=v3(sqrtf((1-z*z)*heading),sqrtf((1-z*z)*(1-heading)),z);
      V2 total={0,0};
      for (unsigned i=0;i<Samples;i++) {
        V h=visible(v,a,points[i]),l=reflect(-v,h);
        if (l.z>0) total+=smith(l,a)*(V2){1,fifth(1-sat(dot(v,h)))};
      }
      lut[k][j][x]=total/Samples;
    }
  }
}
static void initialize(void) {
  for (unsigned j=0;j<Samples;j++)
    points[j]=disk((j+.5f)/Samples,((__builtin_bitreverse32(j)>>23)+.5f)/Samples);
  bs_rows(Stretch*Headings,slice,NULL);
}
void pt_init_ggx(void) {
  static pthread_once_t once=PTHREAD_ONCE_INIT;
  pthread_once(&once,initialize);
}
const void *pt_energy(size_t *n) {
  pt_init_ggx();
  *n=sizeof lut;
  return lut;
}
static inline V2 mix2(V2 a,V2 b,float t) { return a+(b-a)*t; }
static inline V2 tap(unsigned k,float u,float v) {
  int x=lo(Rows-2,u),y=lo(Rows-2,v);
  V2 a=mix2(lut[k][y][x],lut[k][y][x+1],u-x);
  V2 b=mix2(lut[k][y+1][x],lut[k][y+1][x+1],u-x);
  return mix2(a,b,v-y);
}
static V2 energy(V v,float rough,float aniso) {
  float x=sqrtf(sat(v.z))*(Rows-1),y=sat(rough)*(Rows-1);
  if (!aniso) return tap(0,x,y);
  float aspect=sqrtf(1-.92f*fabsf(aniso));
  float s=sat((1-aspect)/(1-sqrtf(.08f)))*(Stretch-1);
  float t=sat(sq(aniso<0 ? v.y : v.x)/hi(1.e-7f,sq(v.x)+sq(v.y)))*(Headings-1);
  unsigned i=lo(s,Stretch-2),j=lo(t,Headings-2),k=i*Headings+j;
  V2 a=mix2(tap(k,x,y),tap(k+1,x,y),t-j);
  V2 b=mix2(tap(k+Headings,x,y),tap(k+Headings+1,x,y),t-j);
  return mix2(a,b,s-i);
}

static inline float normal_r(float n) { return sq((1-n)/(1+n)); }
static inline float transmitted(float mu,float n) { return sqrtf(hi(1.e-8f,1-(1-mu*mu)/sq(n))); }
static inline float airy(float a,float b,float cphase,float weight) {
  float a2=sq(a),b2=sq(b),ab2=sq(a*b);
  float mean=a2+sq(1-a2)*b2/hi(1.e-8f,1-ab2);
  float z=2*a*b*cphase;
  return sat(lerp(mean,(a2+b2+z)/hi(1.e-8f,1+ab2+z),weight));
}
V pt_film(const Material *m,float mu) {
  float nc=((m->finish.w==0 && m->finish.x>0) || m->medium.w<=1) ? m->coat.w : m->medium.w;
  float c0=hi(1.e-5f,sat(mu));
  if (!m->film.x) { float ct; return rgb(fresnel(c0,1/nc,&ct)); }
  float nf=m->film.y,c1=transmitted(c0,nf),c2=transmitted(c0,nc);
  float as=(c0-nf*c1)/(c0+nf*c1),bs=(nf*c1-nc*c2)/(nf*c1+nc*c2);
  float ap=(nf*c0-c1)/(nf*c0+c1),bp=(nc*c1-nf*c2)/(nc*c1+nf*c2);
  V wave=TAU*nf*c1/v3(610,550,460),color;
  float var=sq(m->film.z)+sq(m->film.x)*(.0016f+sq(sq(m->optic.y)*(1-c1)));
  for (int j=0;j<3;j++) {
    float cphase=cosf(2*wave[j]*m->film.x),vis=expf(-2*sq(wave[j])*var);
    color[j]=.5f*(airy(as,bs,cphase,vis)+airy(ap,bp,cphase,vis));
  }
  return color;
}
static V coat_path(const Material *m,float mu) {
  if (peak(1-m->coat.xyz)==0) return rgb(1);
  return pow3(m->coat.xyz,.5f/transmitted(mu,m->coat.w));
}
V pt_probe_albedo(const Lobes *l) {
  V kd=l->kd*l->substrate;
  if (l->coat>0) kd*=mix(rgb(1),l->return_path*coat_path(l->m,2.f/3),l->coat);
  if (l->fuzz_weight>0.f) kd*=1.f-l->fuzz_weight*l->fuzz_ltc.z;
  return kd;
}
static V return_path(const Material *m,float mu,V albedo,V fraction) {
  float n=m->coat.w,ct;
  float hemi=hi(0,logf((10893*n-1438.2f)/(-774.4f*n*n+10212*n+1)));
  float kr=1-(1-hemi)/(n*n),ks=fresnel(mu,1/n,&ct);
  V k=kr+(ks-kr)*fraction;
  return (1-k)/vmax(rgb(1.e-6f),1-k*albedo*m->coat.xyz*m->coat.xyz);
}
Lobes pt_finish(const Material *m,const Surface *s,V view) {
  bool inst=m->finish.w==0;
  Lobes l={.m=m,.frame=s->frame,.coat_frame=s->coat_frame,.view=project(s->frame,view),
           .coat_view=project(s->coat_frame,view),.kd=s->base,.substrate=rgb(1),
           .diffuse_rough=inst ? sat(m->surface.y) : 0.f};
  l.view.z=hi(l.view.z,.00001f);
  l.coat_view.z=hi(l.coat_view.z,.00001f);
  if (s->strand.y) {
    float n=m->optic.x>0 ? hi(.10f,m->optic.x) : .30f;
    l.fiber=true; l.strand=pt_fiber(s,view,n);
    l.kd=rgb(0);
    l.ps=1;
    l.gloss=s->rough;
    l.alpha=(V2){s->rough,n};
    return l;
  }
  l.coat=m->finish.w==0 ? m->finish.x : 0;
  l.through=m->finish.w==0 ? hi(0.f,m->lamp.z) : 0;
  float coat_rough=s->coat_rough;
  // Widen waxy clearcoat over large ray footprints on thin foliage to prevent sparkle.
  if (l.coat>0 && l.through>0 && s->footprint>0) {
    float fp=sat(s->footprint*18.f);
    coat_rough=sqrtf(sat(coat_rough*coat_rough+fp*fp*.14f));
  }
  float rough=s->rough,alpha=rough*rough,aniso=s->weft!=0.f ? s->weft : m->optic.x;
  // Relief the coat shares with the base has widened the base already.
  if (l.coat>0) alpha=sqrtf(lo(1,sq(alpha)+2*l.coat*hi(0.f,sq(sq(coat_rough))-s->coat_widen)));
  l.alpha=slopes(alpha,sqrtf(1-.92f*fabsf(aniso)));
  if (aniso<0) l.alpha=l.alpha.yx;
  if (m->finish.w<0) return l;
  float sw=inst ? hi(0.f,m->surface.z) : 1.f;
  V st=inst ? clip(m->spec_tint.xyz) : rgb(1.f);
  float f0_raw=lerp(normal_r(m->film.w),normal_r(m->film.w/m->coat.w),l.coat);
  float dielectric=lo(1.f,f0_raw*sw);
  float wet_scale=1-.94f*s->water;
  V diel_f0=vmin(rgb(1.f),dielectric*st);
  l.tail_diel=lo(1.f,sw*sat(25*f0_raw));
  l.f0_diel=diel_f0*wet_scale;
  l.tail=lerp(l.tail_diel,1.f,s->metal);
  l.f0=mix(diel_f0,s->base,s->metal)*wet_scale;
  l.kd*=(1-s->metal)*s->ao;
  float under=peak(l.kd);
  if (peak(l.f0) || l.coat || l.tail) {
    l.pc=.15f*l.coat;
    l.ps=(1-l.pc)*bound(peak(l.f0)/(peak(l.f0)+peak(l.kd)+1.e-6f),.16f,1);
    V2 e=energy(l.view,sqrtf(alpha),aniso);
    l.boost=1+l.f0*((1-e.x)/hi(.0001f,e.x));
    V albedo=l.boost*(l.f0*e.x+(1-l.f0)*(l.tail*e.y));
    // Only the dielectric share sits above the (1 - metallic) diffuse substrate.
    V diel_boost=1+l.f0_diel*((1-e.x)/hi(.0001f,e.x));
    V diel_albedo=diel_boost*(l.f0_diel*e.x+(1-l.f0_diel)*(l.tail_diel*e.y));
    l.substrate=clip(1-diel_albedo);
    if (s->metal>0.f && s->metal<1.f)
      l.substrate=vmin(l.substrate,clip((1-albedo)/(1-s->metal)));
    V coat_r=rgb(0),trans=rgb(1);
    if (l.coat>0) {
      l.gloss=hi(.0004f,sq(coat_rough));
      V2 ec=energy(l.coat_view,coat_rough,0);
      V fc=pt_film(m,1);
      l.coat_boost=1+fc*((1-ec.x)/hi(.0001f,ec.x));
      V refl=clip(l.coat_boost*(fc*ec.x+(1-fc)*ec.y));
      V base=clip(albedo+l.substrate*l.kd);
      V fraction=clip(albedo/vmax(base,rgb(1.e-6f)))*(1-alpha);
      l.return_path=(1-refl)*return_path(m,l.coat_view.z,base,fraction)*coat_path(m,l.coat_view.z);
      coat_r=l.coat*refl;
      trans=mix(rgb(1),l.return_path,l.coat);
    }
    float wc=peak(coat_r),ws=peak(trans*albedo),wd=peak(trans*l.substrate*l.kd),wt=wc+ws+wd;
    under=wt;
    if (wt>1.e-6f) {
      l.pc=l.coat>0 ? bound(wc/wt,l.coat*lerp(.25f,.05f,coat_rough),.95f) : 0;
      l.ps=ws<=1.e-6f ? 0 : (1-l.pc)*(wd<=1.e-6f ? 1 : bound(ws/hi(ws+wd,1.e-6f),lerp(.25f,.05f,sqrtf(alpha)),.98f));
    } else {
      l.pc=0; l.ps=0;
    }
  }
  if (inst && m->fuzz.w>0.f) {
    float fw=sat(m->fuzz.w);
    V ltc=fuzz_ltc(l.view.z,bound(m->surface.x,.01f,1.f));
    if (ltc.x>=1.e-5f && ltc.z>=1.e-5f) {
      V fc=clip(m->fuzz.xyz);
      l.fuzz_weight=fw;
      l.fuzz_color=fc;
      l.fuzz_ltc=ltc;
      float wf=fw*ltc.z*peak(fc);
      float wu=(1.f-fw*ltc.z)*under;
      if (wf>1.e-6f) {
        float pf=wu<=1.e-6f ? 1.f : bound(wf/(wf+wu),.05f*fw,.95f);
        l.pf=pf;
        float keep=1.f-pf;
        l.pc*=keep; l.ps*=keep;
      }
    }
  }
  return l;
}
// OpenPBR 1.0 / Portsmouth et al. 2024 EON rough diffuse (BRDF * nl).
// Singularity-free Fujii G(mu) and analytic cancellation of (1 - E_f)/(1 - E_avg).
static float eon_g(float mu) {
  float m=sat(mu);
  float s=sqrtf(hi(0.f,1.f-m*m));
  float t1=s*(acosf(m)-m*s);
  float t2=(2.f/3.f)*s*(m*(1.f+s+s*s)/(1.f+s)-1.f);
  return (t1+t2)/PI;
}
static V eon_diffuse(V rho,float rough,V l,V v,float nl,float nv) {
  if (rough<=0.f) return rho*(nl/PI);
  float r=sat(rough);
  const float c1=.5f-2.f/(3.f*PI);
  const float c2=2.f/3.f-28.f/(15.f*PI);
  float af=1.f/(1.f+c1*r);
  float s=l.x*v.x+l.y*v.y;
  float t=s>0.f ? hi(1.e-6f,hi(nl,nv)) : 1.f;
  V f_ss=(rho/PI)*(af*hi(0.f,1.f+r*s/t));
  float e_avg=af*(1.f+c2*r);
  float dv=hi(0.f,c1-eon_g(nv));
  float dl=hi(0.f,c1-eon_g(nl));
  V rho_ms=(rho*rho)*e_avg/vmax(rgb(1.e-7f),1.f-rho*(1.f-e_avg));
  V f_ms=(rho_ms/PI)*(af*r*dv*dl/(c1-c2));
  return (f_ss+f_ms)*nl;
}
static float phase(float mu,float g) {
  float d=1+g*g-2*g*mu;
  return (1-g*g)/(d*sqrtf(d));
}
static V rock(const Lobes *l,V d) {
  float nv=l->view.z,nl=d.z,cosine=bound(dot(d,l->view),-1,1);
  float r2=l->alpha.x,a=1-.5f*r2/(r2+.33f),b=.45f*r2/(r2+.09f);
  float rough=a+b*hi(0,cosine-nv*nl)/hi(nl,nv);
  if (l->m->finish.w!=-2) return l->kd*(nl/PI)*rough;
  float opposition=1.32f/(1+sqrtf((1-cosine)/hi(1.e-6f,1+cosine))/.066f);
  float p=.79f*phase(cosine,.355f)+.21f*phase(cosine,-.32f);
  V gamma=sqrt3(1-vmin(l->kd,rgb(.76f)));
  V h=(1+2*nl)*(1+2*nv)/((1+2*nl*gamma)*(1+2*nv*gamma));
  float dust=1+.44f*fifth(1-nv)*sat(-cosine);
  return l->kd*(dust*nl/(4*PI*(nl+nv)))*(p*(1+opposition)+(h-1)*rough);
}
Response pt_eval(const Lobes *l,V dir) {
  if (l->fiber) return pt_fiber_eval(&l->strand,l->frame.y,dir);
  V d=project(l->frame,dir),v=l->view;
  V dc_dir=l->coat ? project(l->coat_frame,dir) : d;
  float nl=d.z,nlc=dc_dir.z;
  if (nl<=0 && !l->through && !(l->coat && nlc>0)) return (Response){0};
  V coat=rgb(1);
  if (l->coat) coat=mix(coat,l->return_path*coat_path(l->m,hi(1.e-5f,fabsf(nlc))),l->coat);
  float pf=l->pf>0.f ? lo(l->pf,hi(0.f,1.f-l->ps-l->pc)) : 0.f;
  float pd=hi(0.f,1.f-l->ps-l->pc-pf);
  Response r={0};
  if (nl>0 || l->through) {
    float diffuse=(nl<0 ? l->through : 1-l->through)*(fabsf(nl)/PI);
    r.pdf=diffuse*pd;
    if (nl<=0 || !l->ps) {
      if (l->m->finish.w<0) r.diffuse=rock(l,d);
      else if (nl>0 && l->diffuse_rough>0.f) {
        r.diffuse=eon_diffuse(l->kd,l->diffuse_rough,d,v,nl,v.z)*l->substrate*coat*(1-l->through);
      } else {
        V kd=l->kd*l->substrate;
        // Energy-conserving Beer-Lambert chromatic enrichment for backlit lamina.
        if (nl<0 && l->through>0) kd*=pow3(clip(l->kd/hi(peak(l->kd),1.e-4f)),.42f);
        r.diffuse=kd*coat*diffuse;
      }
    } else {
      V h=unit(v+d);
      float vh=sat(dot(v,h));
      float p5=fifth(1-vh);
      V f=mix(l->f0,rgb(1),l->tail*p5);
      V fd=mix(l->f0_diel,rgb(1),l->tail_diel*p5);
      V diff_scale=vmin(1-fd,l->substrate);
      float pdf=density(v,h,l->alpha);
      r.pdf+=l->ps*pdf;
      r.diffuse=l->diffuse_rough>0.f
          ? eon_diffuse(l->kd,l->diffuse_rough,d,v,nl,v.z)*diff_scale*coat*(1-l->through)
          : l->kd*diff_scale*diffuse*coat;
      r.spec=pdf*f*smith(d,l->alpha)*l->boost*coat;
      if (!l->m->finish.w && l->m->cone.w==8 && !(l->fuzz_weight>0.f)) {
        // A convex blend under the coat. Charlie NDF, Neubelt visibility.
        float power=2/(1+sqrtf(l->alpha.x*l->alpha.y));
        float pile=(2+power)*powf(sat(1-h.z*h.z),.5f*power)/TAU;
        float w=.187f*sat(l->m->finish.y)*(1-l->m->emit.w),nv=v.z;
        r.diffuse*=1-w;
        r.spec=mix(r.spec,coat*(pile*nl/(4*(nl+nv-nl*nv))),w);
      }
    }
  }
  if (l->coat && (l->ps || l->pc) && nlc>0) {
    V vc=l->coat_view,hc=unit(vc+dc_dir);
    V2 axis={l->gloss,l->gloss};
    float dc=density(vc,hc,axis);
    r.spec+=dc*l->coat*pt_film(l->m,sat(dot(vc,hc)))*smith(dc_dir,axis)*l->coat_boost;
    r.pdf+=l->pc*dc;
  }
  if (l->fuzz_weight>0.f) {
    float att=1.f-l->fuzz_weight*l->fuzz_ltc.z;
    r.diffuse*=att;
    r.spec*=att;
    if (nl>0.f) {
      float df=fuzz_eval_ltc(v,d,l->fuzz_ltc.x,l->fuzz_ltc.y);
      r.spec+=l->fuzz_color*(l->fuzz_weight*l->fuzz_ltc.z*df);
      r.pdf+=pf*df;
    }
  }
  return r;
}
V pt_scatter(const Lobes *l,float a,float b,float z) {
  if (l->fiber) return pt_fiber_scatter(&l->strand,l->frame.y,a,b,z);
  V2 xy=disk(a,b);
  float pf=l->pf>0.f ? lo(l->pf,hi(0.f,1.f-l->ps-l->pc)) : 0.f;
  if (pf>0.f && z>=1.f-pf) {
    return mul(l->frame,fuzz_sample_ltc(l->view,xy,sqrtf(hi(0.f,1.f-b)),l->fuzz_ltc.x,l->fuzz_ltc.y));
  }
  if (z>=l->ps+l->pc) {
    float side=z<(1.f-pf)-l->through*hi(0.f,1.f-pf-l->ps-l->pc) ? 1 : -1;
    return mul(l->frame,v3(xy.x,xy.y,side*sqrtf(1-b)));
  }
  bool coat=l->coat>0 && z<l->pc;
  Axes f=coat ? l->coat_frame : l->frame;
  V v=coat ? l->coat_view : l->view;
  V2 ax=coat ? (V2){l->gloss,l->gloss} : l->alpha;
  return mul(f,reflect(-v,visible(v,ax,xy)));
}
