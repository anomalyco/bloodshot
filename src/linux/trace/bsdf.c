// The GGX sampler, white-furnace integral, MIS density and evaluator share
// the same visible normal distribution and separable Smith shadowing.
#include "probes.h"
#include "fuzz.h"
#include "mat_ext.h"
#include "cloth_microcyl.h"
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
// Isotropic materials only ever read lut[0]; defer slices 1..49 until a world
// (or GPU LUT upload) actually needs anisotropic GGX energy.
static void init_iso(void) {
  for (unsigned j=0;j<Samples;j++)
    points[j]=disk((j+.5f)/Samples,((__builtin_bitreverse32(j)>>23)+.5f)/Samples);
  slice(NULL,0);
}
static void slice_aniso(void *unused,unsigned k) { slice(unused,k+1u); }
static void init_aniso(void) {
  pt_init_ggx();
  bs_rows(Stretch*Headings-1u,slice_aniso,NULL);
}
void pt_init_ggx(void) {
  static pthread_once_t once=PTHREAD_ONCE_INIT;
  pthread_once(&once,init_iso);
}
void pt_init_ggx_aniso(void) {
  static pthread_once_t once=PTHREAD_ONCE_INIT;
  pthread_once(&once,init_aniso);
}
const void *pt_energy(size_t *n) {
  pt_init_ggx_aniso();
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
  pt_init_ggx_aniso();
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
static V film_ext(const Material *m,float mu,float coat_w,float coat_ior,float film_nm) {
  float nc=((m->finish.w==0 && coat_w>0) || m->medium.w<=1) ? coat_ior : m->medium.w;
  float c0=hi(1.e-5f,sat(mu));
  if (!film_nm) { float ct; return rgb(fresnel(c0,1/nc,&ct)); }
  float nf=m->film.y,c1=transmitted(c0,nf),c2=transmitted(c0,nc);
  float as=(c0-nf*c1)/(c0+nf*c1),bs=(nf*c1-nc*c2)/(nf*c1+nc*c2);
  float ap=(nf*c0-c1)/(nf*c0+c1),bp=(nc*c1-nf*c2)/(nc*c1+nf*c2);
  V wave=TAU*nf*c1/v3(610,550,460),color;
  float var=sq(m->film.z)+sq(film_nm)*(.0016f+sq(sq(m->optic.y)*(1-c1)));
  for (int j=0;j<3;j++) {
    float cphase=cosf(2*wave[j]*film_nm),vis=expf(-2*sq(wave[j])*var);
    color[j]=.5f*(airy(as,bs,cphase,vis)+airy(ap,bp,cphase,vis));
  }
  return color;
}
V pt_film(const Material *m,float mu) {
  return film_ext(m,mu,m->finish.x,m->coat.w,m->film.x);
}
static V coat_path(V4 cp,float mu) {
  if (peak(1-cp.xyz)==0) return rgb(1);
  return pow3(cp.xyz,.5f/transmitted(mu,cp.w));
}
V pt_probe_albedo(const Lobes *l) {
  V kd=l->kd*l->substrate;
  if (l->coat>0) kd*=mix(rgb(1),l->return_path*coat_path(l->coat_param,2.f/3),l->coat);
  if (l->fuzz_weight>0.f) {
    float fr=l->fuzz_weight*l->fuzz_ltc.z;
    kd=kd*(1.f-fr)+l->fuzz_color*fr;
  }
  return kd;
}
V pt_probe_trans_albedo(const Lobes *l) {
  V kt=l->kt*l->substrate;
  if (l->coat>0) kt*=mix(rgb(1),l->return_path*coat_path(l->coat_param,2.f/3),l->coat);
  if (l->fuzz_weight>0.f) kt*=1.f-l->fuzz_weight*l->fuzz_ltc.z;
  return kt;
}
static V return_path(V4 cp,float mu,V albedo,V fraction) {
  float n=cp.w,ct;
  float hemi=hi(0,logf((10893*n-1438.2f)/(-774.4f*n*n+10212*n+1)));
  float kr=1-(1-hemi)/(n*n),ks=fresnel(mu,1/n,&ct);
  V k=kr+(ks-kr)*fraction;
  return (1-k)/vmax(rgb(1.e-6f),1-k*albedo*cp.xyz);
}
Lobes pt_finish(const Material *m,const Surface *s,V view) {
  bool inst=m->finish.w==0;
  Lobes l={.m=m,.frame=s->frame,.coat_frame=s->coat_frame,.view=project(s->frame,view),
           .kd=s->base,.substrate=rgb(1),
           .weft_boost=rgb(1),.diffuse_rough=inst ? sat(m->surface.y) : 0.f};
  l.view.z=hi(l.view.z,.00001f);
  l.coat_view=l.view;
  if (s->strand.y) {
    float n=m->optic.x>0 ? hi(.10f,m->optic.x) : .30f;
    l.fiber=true; l.strand=pt_fiber(s,view,n);
    l.kd=rgb(0);
    l.ps=1;
    l.gloss=s->rough;
    l.alpha=(V2){s->rough,n};
    return l;
  }
  const BsMatExt *ext=inst ? s->ext : NULL;
  uint32_t eb=ext ? ext->present_bits : 0u;
  l.coat=inst ? s->coat : 0;
  if (l.coat>0.f && m->scatter.w!=0.f) {
    l.coat_view=project(s->coat_frame,view);
    l.coat_view.z=hi(l.coat_view.z,.00001f);
  }
  l.through=inst ? hi(0.f,m->lamp.z) : 0;
  float sw=inst ? hi(0.f,m->surface.z) : 1.f;
  V st=inst ? clip(m->spec_tint.xyz) : rgb(1.f);
  float base_ior=m->film.w,film_nm=m->film.x,aniso=m->optic.x;
  V4 coat_param=m->coat;
  if (eb) {
    if (eb&(1u<<BS_MAT_EXT_DIFFUSE_ROUGHNESS))
      l.diffuse_rough=sat(pt_mask_apply1(s->maps,ext->slots[BS_MAT_EXT_DIFFUSE_ROUGHNESS],l.diffuse_rough,s->mask));
    if (eb&(1u<<BS_MAT_EXT_SPECULAR_WEIGHT))
      sw=hi(0.f,pt_mask_apply1(s->maps,ext->slots[BS_MAT_EXT_SPECULAR_WEIGHT],sw,s->mask));
    if (eb&(1u<<BS_MAT_EXT_SPECULAR_TINT))
      st=clip(pt_mask_apply3(s->maps,ext->slots[BS_MAT_EXT_SPECULAR_TINT],st,s->mask));
    if (eb&(1u<<BS_MAT_EXT_BASE_IOR))
      base_ior=bound(pt_mask_apply1(s->maps,ext->slots[BS_MAT_EXT_BASE_IOR],base_ior,s->mask),1.f,3.f);
    if (eb&(1u<<BS_MAT_EXT_COAT_COLOR))
      coat_param.xyz=clip(pt_mask_apply3(s->maps,ext->slots[BS_MAT_EXT_COAT_COLOR],coat_param.xyz,s->mask));
    if (eb&(1u<<BS_MAT_EXT_COAT_IOR))
      coat_param.w=bound(pt_mask_apply1(s->maps,ext->slots[BS_MAT_EXT_COAT_IOR],coat_param.w,s->mask),1.f,3.f);
    if (eb&(1u<<BS_MAT_EXT_FILM_THICKNESS_NM))
      film_nm=bound(pt_mask_apply1(s->maps,ext->slots[BS_MAT_EXT_FILM_THICKNESS_NM],film_nm,s->mask),0.f,1.e6f);
    if (eb&(1u<<BS_MAT_EXT_ANISOTROPY))
      aniso=bound(pt_mask_apply1(s->maps,ext->slots[BS_MAT_EXT_ANISOTROPY],aniso,s->mask),-1.f,1.f);
    if ((eb&(1u<<BS_MAT_EXT_DIFFUSE_TRANSMISSION)) && m->lamp.z>=0.f)
      l.through=sat(pt_mask_apply1(s->maps,ext->slots[BS_MAT_EXT_DIFFUSE_TRANSMISSION],l.through,s->mask));
  }
  bool dual_weave=s->weft_share>0.f;
  bool pure_weft=s->weft!=0.f && !dual_weave;
  if (pure_weft) aniso=s->weft;
  bool has_fiber_cloth=ext && (ext->fiber_tt&0x00ff00ffu)!=0u;
  if (ext && (ext->sheer&0xff000000u)!=0u) {
    V4 sh=pt_unpack_unorm4x8(ext->sheer);
    l.fwd=(V2){lo(sh.z,0.9f),sh.w};
  }
  l.coat_param=coat_param;
  l.film_nm=film_nm;
  float coat_rough=s->coat_rough;
  // Widen waxy clearcoat over large ray footprints on thin foliage to prevent sparkle.
  if (l.coat>0 && l.through>0 && s->footprint>0) {
    float fp=sat(s->footprint*18.f);
    coat_rough=sqrtf(sat(coat_rough*coat_rough+fp*fp*.14f));
  }
  float rough=s->rough,alpha=rough*rough;
  // Relief the coat shares with the base has widened the base already.
  float coat_add=l.coat>0 ? 2*l.coat*hi(0.f,sq(sq(coat_rough))-s->coat_widen) : 0.f;
  if (l.coat>0) alpha=sqrtf(lo(1,sq(alpha)+coat_add));
  if (aniso==0.f) {
    float a=hi(.0004f,alpha);
    l.alpha=(V2){a,a};
  } else {
    l.alpha=slopes(alpha,sqrtf(1-.92f*fabsf(aniso)));
    if (aniso<0) l.alpha=l.alpha.yx;
  }
  float weft_a=alpha;
  if (dual_weave) {
    weft_a=sq(s->weft_rough);
    if (l.coat>0) weft_a=sqrtf(lo(1,sq(weft_a)+coat_add));
    l.weft_alpha=slopes(weft_a,sqrtf(1-.92f*fabsf(s->weft)));
    if (s->weft<0) l.weft_alpha=l.weft_alpha.yx;
  }
  if (m->finish.w<0) return l;
  float f0_base=normal_r(base_ior);
  float f0_raw=l.coat>0.f ? lerp(f0_base,normal_r(base_ior/coat_param.w),l.coat) : f0_base;
  float dielectric=lo(1.f,f0_raw*sw);
  float wet_scale=1-.94f*s->water;
  V diel_f0=vmin(rgb(1.f),dielectric*st);
  float tail_s=lo(1.f,sw*sat(25*f0_raw));
  float d0=dielectric*wet_scale;
  l.f0_diel=diel_f0*wet_scale;
  // OpenPBR specular_color tints the full dielectric Fresnel (F0 and F90):
  // f0_diel + (1 - f0_diel) * tail_diel * p5 == st * (d0 + (1 - d0) * tail_s * p5).
  l.tail_diel=(st.x==1.f && st.y==1.f && st.z==1.f) ? rgb(tail_s)
      : (tail_s*(1.f-d0))*st/vmax(rgb(1.f)-l.f0_diel,rgb(1.e-6f));
  l.tail=mix(l.tail_diel,rgb(1.f),s->metal);
  l.f0=mix(diel_f0,s->base,s->metal)*wet_scale;
  if (dual_weave) {
    l.weft_share=s->weft_share;
    l.weft_f0=l.f0;
    if (s->metal>0.f && ext) {
      V wt=pt_unpack_unorm4x8(ext->weft_finish).xyz;
      V even=mix(wt,rgb(1.f),1.f-s->weft_share);
      V base_w=clip(s->base/vmax(even,rgb(1.e-4f)));
      l.f0=mix(diel_f0,base_w,s->metal)*wet_scale;
      l.weft_f0=mix(diel_f0,base_w*wt,s->metal)*wet_scale;
    }
  }
  l.kd*=(1-s->metal)*s->ao;
  if (ext && (ext->diffuse_trans_color>>24u)==1u) {
    l.kt=pt_unpack_unorm4x8(ext->diffuse_trans_color).xyz*((1-s->metal)*s->ao);
    l.has_kt=true;
  }
  V diff_w=(l.has_kt && l.through>0.f) ? mix(l.kd,l.kt,l.through) : l.kd;
  float under=peak(diff_w);
  if (peak(l.f0) || l.coat || peak(l.tail) || has_fiber_cloth) {
    float r_alpha=sqrtf(alpha);
    V albedo=rgb(0);
    if (has_fiber_cloth) {
      // Dual-lobe microcylinder R + TT: crisp Fresnel-scaled R above a
      // broad, dye-tinted internal TT lobe; exact unit-integral layering.
      V4 ft=pt_unpack_unorm4x8(ext->fiber_tt);
      float tt_w=ft.x,tt_rough=hi(0.04f,ft.y),r_w=ft.z;
      float p5v=fifth(1.f-sat(l.view.z));
      V e_rd=clip(r_w*(l.f0_diel+(rgb(1.f)-l.f0_diel)*(l.tail_diel*p5v)));
      V e_r=clip(r_w*(l.f0+(rgb(1.f)-l.f0)*(l.tail*p5v)));
      V tint=pt_unpack_unorm4x8(ext->fiber_tint).xyz;
      V weft_tint=ext->weave_warp!=0u ? pt_unpack_unorm4x8(ext->weft_finish).xyz : rgb(1.f);
      if (pure_weft) tint*=weft_tint;
      V tt_base=(rgb(1.f)-e_rd)*((1.f-s->metal)*tt_w*s->ao);
      float r_rough=sqrtf(alpha);
      // Reuse GGX-only Lobes slots (never read outside bsdf.c), matching MetalRT:
      // f0_diel=eR, boost=eTt, weft_alpha=R scale, tail_diel=(TT scale, pR),
      // weft_boost=weft eTt, weft_f0=(weft R scale, weft pR).
      V4 sc=pt_cloth_microcyl_scales(r_rough,hi(tt_rough,r_rough),aniso);
      V e_tt=tt_base*tint;
      l.cloth_mode=aniso<0.f ? 2u : 1u;
      l.f0_diel=e_r;
      l.boost=e_tt;
      l.weft_alpha=sc.xy;
      l.tail_diel=v3(sc.z,sc.w,pt_cloth_microcyl_pr(peak(e_r),peak(e_tt)));
      albedo=e_r+e_tt;
      if (dual_weave) {
        float wr_rough=sqrtf(weft_a);
        V4 wsc=pt_cloth_microcyl_scales(wr_rough,hi(tt_rough,wr_rough),s->weft);
        V we_tt=tt_base*(tint*weft_tint);
        l.weft_boost=we_tt;
        l.weft_f0=v3(wsc.x,wsc.y,pt_cloth_microcyl_pr(peak(e_r),peak(we_tt)));
        l.weft_tt_scale=wsc.zw;
        albedo=mix(albedo,e_r+we_tt,l.weft_share);
      }
      l.substrate=clip((rgb(1.f)-e_rd)*(1.f-tt_w));
    } else {
      V2 e=energy(l.view,r_alpha,aniso);
      l.boost=1+l.f0*((1-e.x)/hi(.0001f,e.x));
      albedo=l.boost*(l.f0*e.x+(1-l.f0)*(l.tail*e.y));
      // Only the dielectric share sits above the (1 - metallic) diffuse substrate.
      V diel_boost=1+l.f0_diel*((1-e.x)/hi(.0001f,e.x));
      V diel_albedo=diel_boost*(l.f0_diel*e.x+(1-l.f0_diel)*(l.tail_diel*e.y));
      if (dual_weave) {
        V2 ef=energy(l.view,sqrtf(weft_a),s->weft);
        l.weft_boost=1+l.weft_f0*((1-ef.x)/hi(.0001f,ef.x));
        V albedo_f=l.weft_boost*(l.weft_f0*ef.x+(1-l.weft_f0)*(l.tail*ef.y));
        V diel_boost_f=1+l.f0_diel*((1-ef.x)/hi(.0001f,ef.x));
        V diel_albedo_f=diel_boost_f*(l.f0_diel*ef.x+(1-l.f0_diel)*(l.tail_diel*ef.y));
        albedo=mix(albedo,albedo_f,l.weft_share);
        diel_albedo=mix(diel_albedo,diel_albedo_f,l.weft_share);
      }
      l.substrate=clip(1-diel_albedo);
      if (s->metal>0.f && s->metal<1.f)
        l.substrate=vmin(l.substrate,clip((1-albedo)/(1-s->metal)));
    }
    V coat_r=rgb(0),trans=rgb(1);
    if (l.coat>0) {
      l.gloss=hi(.0004f,sq(coat_rough));
      V2 ec=energy(l.coat_view,coat_rough,0);
      V fc=film_ext(m,1,l.coat,coat_param.w,film_nm);
      l.coat_boost=1+fc*((1-ec.x)/hi(.0001f,ec.x));
      V refl=clip(l.coat_boost*(fc*ec.x+(1-fc)*ec.y));
      V base=clip(albedo+l.substrate*l.kd);
      V fraction=clip(albedo/vmax(base,rgb(1.e-6f)))*(1-alpha);
      l.return_path=(1-refl)*return_path(coat_param,l.coat_view.z,base,fraction)*coat_path(coat_param,l.coat_view.z);
      coat_r=l.coat*refl;
      trans=mix(rgb(1),l.return_path,l.coat);
    }
    float wc=peak(coat_r),ws=peak(trans*albedo),wd=peak(trans*l.substrate*diff_w),wt=wc+ws+wd;
    under=wt;
    if (wt>1.e-6f) {
      l.pc=l.coat>0 ? bound(wc/wt,l.coat*lerp(.25f,.05f,coat_rough),.95f) : 0;
      l.ps=ws<=1.e-6f ? 0 : (1-l.pc)*(wd<=1.e-6f ? 1 : bound(ws/hi(ws+wd,1.e-6f),lerp(.25f,.05f,r_alpha),.98f));
    } else {
      l.pc=0; l.ps=0;
    }
    if (has_fiber_cloth && l.ps==0.f && l.pc==0.f) {
      l.kd*=l.substrate;
      if (l.has_kt) l.kt*=l.substrate;
      l.substrate=rgb(1.f);
    }
  }
  float fw_raw=inst ? pt_fuzz_weight(m,s) : 0.f;
  if (inst && fw_raw>0.f) {
    float fw=sat(fw_raw);
    V ltc=fuzz_ltc(l.view.z,bound(pt_fuzz_rough(m,s),.01f,1.f));
    if (ltc.x>=1.e-5f && ltc.z>=1.e-5f) {
      V fc=pt_fuzz_color(m,s)*s->ao;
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
  if (l->coat) coat=mix(coat,l->return_path*coat_path(l->coat_param,hi(1.e-5f,fabsf(nlc))),l->coat);
  float pf=l->pf>0.f ? lo(l->pf,hi(0.f,1.f-l->ps-l->pc)) : 0.f;
  float pd=hi(0.f,1.f-l->ps-l->pc-pf);
  Response r={0};
  if (nl>0 || l->through) {
    float diffuse=(nl<0 && l->fwd.y>0.f)
        ? l->through*lerp(-nl/PI,pt_cloth_hg_hemi_pdf(v,d,l->fwd.x),l->fwd.y)
        : (nl<0 ? l->through : 1-l->through)*(fabsf(nl)/PI);
    r.pdf=diffuse*pd;
    if (nl<=0 || !l->ps) {
      if (l->m->finish.w<0) r.diffuse=rock(l,d);
      else if (nl>0 && l->diffuse_rough>0.f) {
        r.diffuse=eon_diffuse(l->kd,l->diffuse_rough,d,v,nl,v.z)*l->substrate*coat*(1-l->through);
      } else {
        V kd=l->kd*l->substrate;
        if (nl<0 && l->through>0) {
          if (l->has_kt) kd=l->kt*l->substrate;
          // Energy-conserving Beer-Lambert chromatic enrichment for backlit lamina.
          else kd*=pow3(clip(l->kd/hi(peak(l->kd),1.e-4f)),.42f);
        }
        r.diffuse=kd*coat*diffuse;
      }
    } else {
      V h=unit(v+d),diff_scale,gloss;
      float pdf;
      if (l->cloth_mode!=0u) {
        gloss=pt_cloth_microcyl_eval(v,d,l->cloth_mode==2u,
            (V4){l->weft_alpha.x,l->weft_alpha.y,l->tail_diel.x,l->tail_diel.y},
            l->f0_diel,l->boost,l->tail_diel.z,&pdf);
        if (l->weft_share>0.f) {
          float dw=0.f;
          V gw=pt_cloth_microcyl_eval(v,d,true,
              (V4){l->weft_f0.x,l->weft_f0.y,l->weft_tt_scale.x,l->weft_tt_scale.y},
              l->f0_diel,l->weft_boost,l->weft_f0.z,&dw);
          gloss=mix(gloss,gw,l->weft_share);
          pdf=lerp(pdf,dw,l->weft_share);
        }
        diff_scale=l->substrate;
      } else {
        float vh=sat(dot(v,h));
        float p5=fifth(1-vh);
        V f=l->f0+(rgb(1)-l->f0)*(l->tail*p5);
        V fd=l->f0_diel+(rgb(1)-l->f0_diel)*(l->tail_diel*p5);
        diff_scale=vmin(1-fd,l->substrate);
        pdf=density(v,h,l->alpha);
        gloss=pdf*f*smith(d,l->alpha)*l->boost;
        if (l->weft_share>0.f) {
          float dw=density(v,h,l->weft_alpha);
          V fw=l->weft_f0+(rgb(1)-l->weft_f0)*(l->tail*p5);
          gloss=mix(gloss,dw*fw*smith(d,l->weft_alpha)*l->weft_boost,l->weft_share);
          pdf=lerp(pdf,dw,l->weft_share);
        }
      }
      r.pdf+=l->ps*pdf;
      r.diffuse=l->diffuse_rough>0.f
          ? eon_diffuse(l->kd,l->diffuse_rough,d,v,nl,v.z)*diff_scale*coat*(1-l->through)
          : l->kd*diff_scale*diffuse*coat;
      r.spec=gloss*coat;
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
    r.spec+=dc*l->coat*film_ext(l->m,sat(dot(vc,hc)),l->coat,l->coat_param.w,l->film_nm)*smith(dc_dir,axis)*l->coat_boost;
    r.pdf+=l->pc*dc;
  }
  if (l->fuzz_weight>0.f) {
    float att=1.f-l->fuzz_weight*l->fuzz_ltc.z;
    r.diffuse*=att;
    r.spec*=att;
    if (nl>0.f) {
      float df=fuzz_eval_ltc(v,d,l->fuzz_ltc.x,l->fuzz_ltc.y);
      r.diffuse+=l->fuzz_color*(l->fuzz_weight*l->fuzz_ltc.z*df);
      r.pdf+=pf*df;
    }
  }
  return r;
}
V pt_eval_coat(const Lobes *l,V dir) {
  if (l->fiber || !(l->coat>0.f) || (!l->ps && !l->pc)) return rgb(0);
  V dc_dir=project(l->coat_frame,dir);
  if (dc_dir.z<=0.f) return rgb(0);
  V vc=l->coat_view,hc=unit(vc+dc_dir);
  V2 axis={l->gloss,l->gloss};
  float dc=density(vc,hc,axis);
  V c=dc*l->coat*film_ext(l->m,sat(dot(vc,hc)),l->coat,l->coat_param.w,l->film_nm)*smith(dc_dir,axis)*l->coat_boost;
  if (l->fuzz_weight>0.f) c*=1.f-l->fuzz_weight*l->fuzz_ltc.z;
  return c;
}
V pt_scatter(const Lobes *l,float a,float b,float z) {
  if (l->fiber) return pt_fiber_scatter(&l->strand,l->frame.y,a,b,z);
  V2 xy=disk(a,b);
  float pf=l->pf>0.f ? lo(l->pf,hi(0.f,1.f-l->ps-l->pc)) : 0.f;
  if (pf>0.f && z>=1.f-pf) {
    return mul(l->frame,fuzz_sample_ltc(l->view,xy,sqrtf(hi(0.f,1.f-b)),l->fuzz_ltc.x,l->fuzz_ltc.y));
  }
  if (z>=l->ps+l->pc) {
    float pd=hi(0.f,1.f-pf-l->ps-l->pc);
    float side=z<(1.f-pf)-l->through*pd ? 1 : -1;
    if (side<0.f && l->fwd.y>0.f) {
      float span=l->through*pd;
      if (z-((1.f-pf)-span)<l->fwd.y*span)
        return mul(l->frame,pt_cloth_hg_hemi_sample(l->view,l->fwd.x,(V2){a,b}));
    }
    return mul(l->frame,v3(xy.x,xy.y,side*sqrtf(1-b)));
  }
  bool coat=l->coat>0 && z<l->pc;
  if (l->cloth_mode!=0u && !coat) {
    float u=bound((z-l->pc)/hi(l->ps,1.e-7f),0.f,0.9999999f);
    bool use_weft=false;
    if (l->weft_share>0.f) {
      float ws=1.f-l->weft_share;
      if (u>=ws) { use_weft=true; u=(u-ws)/hi(l->weft_share,1.e-7f); }
      else u/=hi(ws,1.e-7f);
    }
    V2 r_sc=use_weft ? l->weft_f0.xy : l->weft_alpha;
    V2 t_sc=use_weft ? l->weft_tt_scale : l->tail_diel.xy;
    float pr=use_weft ? l->weft_f0.z : l->tail_diel.z;
    V ll=pt_cloth_microcyl_sample(l->view,use_weft || l->cloth_mode==2u,u<pr ? r_sc : t_sc,(V2){a,b});
    return mul(l->frame,ll);
  }
  Axes f=coat ? l->coat_frame : l->frame;
  V v=coat ? l->coat_view : l->view;
  V2 ax=coat ? (V2){l->gloss,l->gloss}
      : ((l->weft_share>0.f && z>=l->pc+l->ps*(1.f-l->weft_share)) ? l->weft_alpha : l->alpha);
  return mul(f,reflect(-v,visible(v,ax,xy)));
}
// Isotropic GGX VNDF rough dielectric scatter (mirrors pathtrace_msl_transport_scatter.metal.inc).
bool pt_rough_dielectric(const Material *m,const Surface *s,V in_dir,float eta,
                         float tr_rough,unsigned depth,float u0,float u1,float u2,
                         V *weight,V *out_dir,bool *transmit,bool *tir) {
  float alpha=hi(1.e-4f,tr_rough*tr_rough);
  V2 a={alpha,alpha};
  V v=-in_dir,lv=project(s->frame,v);
  if (lv.z<=1.e-6f) return false;
  V lh=visible(lv,a,disk(u0,sat(u1)));
  V h=unit(mul(s->frame,lh));
  float vh=dot(v,h);
  if (vh<=1.e-6f) return false;
  vh=lo(vh,1.f);
  float ct,fr_raw=fresnel(vh,eta,&ct);
  V rho=ct>0.f ? (m->film.x>0 ? pt_film(m,s->front ? vh : ct) : rgb(fr_raw)) : rgb(1.f);
  float fr=bound((rho.x+rho.y+rho.z)*(1.f/3.f),0.f,1.f);
  float p=depth<4u ? hi(fr,.15f) : fr;
  bool is_tir=false;
  if (fr<=1.e-6f) p=0.f;
  else if (fr>=1.f-1.e-6f || ct<=0.f) { p=1.f; is_tir=ct<=0.f; }
  bool do_reflect=p>=1.f || (p>0.f && u2<p);
  V out;
  if (do_reflect) {
    out=unit(reflect(in_dir,h));
    V lo_v=project(s->frame,out);
    if (lo_v.z<=0.f || dot(out,s->geometric)<=0.f) return false;
    *weight*=(rho/p)*smith(lo_v,a);
  } else {
    out=unit(eta*in_dir+(eta*vh-ct)*h);
    V lo_v=project(s->frame,out);
    if (lo_v.z>=0.f || dot(out,s->geometric)>=0.f || dot(out,-h)<=0.f) return false;
    *weight*=((rgb(1.f)-rho)/hi(1.f-p,1.e-6f))*smith(v3(lo_v.x,lo_v.y,-lo_v.z),a);
  }
  if (!(peak(*weight)>0.f)) return false;
  *out_dir=out;
  *transmit=!do_reflect;
  *tir=is_tir;
  return true;
}
