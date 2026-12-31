// Private homogeneous-medium and dielectric interface helpers for integrate.c.
// Kept inline so the reference path loop retains identical codegen and stays
// well below the 750-line native file budget.
#pragma once
#include "mat_ext.h"
#include "medium.h"

// Advance through a homogeneous interior medium up to `dist`. Returns true when
// an in-volume scattering event redirects `r` (caller continues the path loop).
static inline bool pt_step_medium(
    const Material *inside,float dist,bool terminal,Net n,unsigned key,float fg,
    Ray *r,V *weight,V *sum,float *width,float *spread,float *min_alpha,
    V *last_gloss,bool *receiver,bool *fog_path,float *pdf,
    V *last_lt_pos,V *last_lt_n,unsigned *mask,PtLightGroups *lg) {
  float flight=dist;
  V sigma_a=inside->medium.xyz,sigma_s=inside->scatter.xyz;
  if (sigma_s.x!=sigma_s.y || sigma_s.y!=sigma_s.z) {
    V sigma_t=sigma_a+sigma_s,tr_d=exp3(-sigma_t*dist);
    if (peak(inside->emit.xyz)>0 && !inside->pbr.y) {
      V integral=(sigma_t>1.e-6f) ? (1-tr_d)/vmax(sigma_t,rgb(1.e-6f)) : rgb(dist);
      V em=*weight*inside->emit.xyz*integral;
      *sum+=em;
      pt_lg_add(lg,pt_light_group(inside),em);
    }
    if (terminal) {
      *weight*=tr_d;
    } else {
      V cw=vmax(*weight,rgb(0));
      float wsum=cw.x+cw.y+cw.z;
      V cc=wsum>1.e-12f ? cw/wsum : rgb(1.f/3.f);
      // key+4 is unused when inside!=NULL (depth>=1 after glass/medium continuation skips pt_thermal);
      // keep key+11 dedicated to the surface continuation residual so no-scatter doesn't bias it.
      float u_ch=uniform((n.seed+key+0x9e3779b9u*n.sample)^0x6b2f91d3u);
      float u_t=bound(draw(n,key+4),1.e-6f,1.f-1.e-6f);
      float st_k=(u_ch<cc.x || (cc.y<=0 && cc.z<=0)) ? sigma_t.x :
                 ((u_ch<cc.x+cc.y || cc.z<=0) ? sigma_t.y : sigma_t.z);
      float t=st_k>0 ? -logf(u_t)/st_k : dist;
      if (t<dist) {
        flight=t;
        V tr=exp3(-sigma_t*t);
        *weight*=(sigma_s*tr)/hi(dot(cc,sigma_t*tr),1.e-20f);
      } else {
        *weight*=tr_d/hi(dot(cc,tr_d),1.e-20f);
      }
    }
  } else {
    float sr=pt_scatter_rate(inside);
    if (sr>0) flight=lo(flight,-logf(draw(n,key+4))/sr);
    V beer=exp3(-sigma_a*flight);
    if (peak(inside->emit.xyz)>0 && !inside->pbr.y) {
      V integral=(sigma_a>1.e-6f) ? (1-beer)/vmax(sigma_a,rgb(1.e-6f)) : rgb(flight);
      V em=*weight*inside->emit.xyz*integral;
      *sum+=em;
      pt_lg_add(lg,pt_light_group(inside),em);
    }
    *weight*=beer;
  }
  if (flight>=dist) return false;
  float a=draw(n,key+8),phase=inside->detail.z;
  float mu=fabsf(phase)<.001f ? 2*a-1 : (1+phase*phase-sq((1-phase*phase)/(1-phase+2*phase*a)))/(2*phase);
  V2 p=disk(draw(n,key+9),sat(1-mu*mu));
  *r=(Ray){r->o+flight*r->d,mul(basis(r->d),v3(p.x,p.y,mu))};
  *width+=flight*(*spread); *spread=hi(*spread,.35f);
  if (fg>0.f) *min_alpha=pt_filter_glossy_alpha(*min_alpha,.35f,fg);
  *last_gloss=rgb(0);
  *receiver=false;
  *fog_path=false;
  *pdf=0; *last_lt_pos=r->o; *last_lt_n=rgb(0); *mask=Indirect;
  return true;
}

typedef struct {
  Ray r;
  V weight;
  float width;
  uint32_t mask;
  bool active;
} PtGlassSplit;

// Only a surface proposal followed exclusively by shadow-passable transmission
// can duplicate a lamp sample. Thin sheets keep their own straight-ray MIS.
typedef enum { NoLampProposal, SurfaceProposal, CoveredLamp } LampPath;

static inline bool explicit_filter(const Material *m) {
  return m->finish.w==BS_DRAW_INSTANCE && ((uint32_t)m->origin.w&BS_DRAW_TRANSPARENT_SHADOWS_BIT) && m->lamp.w>0;
}

static inline bool lamp_filter(const World *w,const Material *m) {
  return m->finish.w==BS_DRAW_OPTICAL_SHELL || explicit_filter(m) ||
      (pt_clear_shadow(w) && m->medium.w>1 && m->optic.z==0);
}

// Replay only after the lamp is known: its ignore group affects insertion
// order and capacity, including the null boxes at the proposal origin.
typedef enum { ShadowGroup, ShadowBlock, ShadowExit, ShadowEnter } ShadowEvent;
typedef struct { uint32_t id:30, event:2; float distance; } ShadowCrossing;
typedef struct {
  unsigned steps, n;
  uint32_t phase_box;
  Ray ray;
  ShadowCrossing crossings[32];
} ShadowHits;

static inline void shadow_reset(ShadowHits *hits,Ray ray,uint32_t phase_box) {
  hits->steps=hits->n=0;
  hits->phase_box=phase_box;
  hits->ray=ray;
}

static inline unsigned shadow_group(const Material *m) {
  return ((unsigned)m->origin.w>>1)&255u;
}

static inline void shadow_cross(ShadowHits *hits,uint32_t id,ShadowEvent event,float distance) {
  if (hits->n<32) hits->crossings[hits->n++]=(ShadowCrossing){id,event,distance};
}

static inline bool shadow_overflow(const World *w,const ShadowHits *hits,float time,unsigned ignore,LampPath *lamp) {
  // Visibility needs one final traversal to establish a clear path.
  if (hits->steps>=32) return true;
  if (!hits->n) return false;
  // Surface visibility never inherits the physical dielectric stack.
  // Only a refractive phase proposal also supplies a `within` object.
  Ray r=hits->ray;
  PtMediumStack st={0};
  if (w->med_tlas_nulls) st=pt_init_null_media(w,r.o,Shadow,time,ignore);
  if (hits->phase_box) {
    uint32_t box=hits->phase_box-1;
    if (!w->objects[box].null_med) pt_medium_push(&st,box,pt_obj_prio(w->objects+box));
  }
  unsigned count=0;
  for (unsigned i=0;i<hits->n;i++) {
    ShadowCrossing c=hits->crossings[i];
    const Object *o=w->objects+c.id;
    const Material *m=&o->m;
    if (ignore && ignore==shadow_group(m)) {
      if (*lamp!=NoLampProposal) *lamp=CoveredLamp;
      continue;
    }
    if (c.event==ShadowBlock) return true;
    if (c.event==ShadowGroup) continue;
    bool front=c.event==ShadowEnter;
    uint8_t prio=pt_obj_prio(o);
    if (w->med_tlas_nulls && o->null_med) {
      float t=c.distance,eps=hi(0x1p-19f,t*0x1p-18f);
      pt_cross_null_medium_shadow(w,c.id,front,r.o,r.d,hi(0,t-eps),t+eps,time,ignore,&st);
    } else if (!explicit_filter(m)) {
      if (!front && pt_medium_top(&st)==(int32_t)c.id) pt_medium_remove(&st,c.id);
    } else if (m->media.w>0) ++count;
    else {
      if (!pt_medium_false_boundary(&st,c.id,prio,front) &&
          fabsf(pt_medium_eta(w->objects,&st,c.id,prio,m->medium.w,front,0.f)-1.f)>=1.e-4f) ++count;
      pt_medium_step(w->objects,&st,c.id,prio,front);
    }
    if (count>8) return true;
  }
  return false;
}

// Evaluate a thin-wall, rough (GGX VNDF), or smooth dielectric boundary.
// Returns true to continue tracing `r`, or false to terminate the path.
static inline bool pt_step_glass(
    const World *w,const Object *o,const Surface *s,uint32_t hit_id,uint8_t hit_prio,
    uint32_t hit_eb,float eff_ior,float time,Net n,unsigned key,unsigned depth,
    unsigned *thin_cross,unsigned *limit,uint32_t bounce,float width,float fg,
    PtMediumStack *media,const Material **inside,Ray *r,V *weight,V *sum,
    float *lambda,float *spread,float *min_alpha,unsigned *mask,
    V *last_gloss,bool *receiver,bool *caustic,float *pdf,float hit_t,float *last_dist,
    bool *guide_chain,bool *guide_skip,PtLightGroups *lg,PtGlassSplit *gsplit,LampPath *lamp) {
  const Material *m=&o->m;
  if (m->finish.w==BS_DRAW_INSTANCE && m->media.w>0) {
    float eta=1/eff_ior,ci=sat(fabsf(dot(r->d,s->frame.z))),ct_raw;
    float sw=m->surface.z;
    if (hit_eb&(1u<<BS_MAT_EXT_SPECULAR_WEIGHT))
      sw=pt_mask_apply1(w->maps,o->ext->slots[BS_MAT_EXT_SPECULAR_WEIGHT],sw,s->mask);
    float bare=fresnel(ci,eta,&ct_raw),ct=hi(ct_raw,.1f);
    V R=(m->film.x>0 ? pt_film(m,ci) : rgb(bare))*sat(sw);
    V T=exp3(-m->medium.xyz*(m->media.w/ct));
    V omR=rgb(1)-R;
    V denom=vmax(rgb(1)-(R*R)*(T*T),rgb(1.e-6f));
    V r_slab=R+(omR*omR*R)*(T*T)/denom;
    V t_slab=(omR*omR)*T/denom;
    V refl=reflect(r->d,s->frame.z),light;
    bool skip_photon=*receiver && w->c[BS_CAM_PHOTONS]>0;
    if (!*inside && !skip_photon && depth+1<*limit && depth<4 && peak(r_slab)>1.e-7f &&
        pt_glint(w,(Ray){pt_offset(s,s->geometric),refl},time,n,depth,bounce,width,*spread,&light,
                 lg,lg ? *weight*r_slab : rgb(0))) {
      *sum+=*weight*r_slab*light;
      r_slab=rgb(0);
    }
    if (gsplit && !gsplit->active && !depth && depth+1<*limit && w->c[BS_CAM_SPLIT_GLASS]>0 &&
        m->close_y.w==0 && peak(r_slab)>1.e-4f) {
      *gsplit=(PtGlassSplit){{pt_offset(s,s->geometric),refl},*weight*r_slab,width,bounce,true};
      r_slab=rgb(0);
    }
    float rr=peak(r_slab),tt=peak(t_slab),rt=rr+tt;
    if (rt<=1.e-12f) return false;
    bool transmit=rr==0.f || (tt>0.f && draw(n,key+7)*rt>=rr);
    V d=r->d;
    if (transmit) {
      *weight*=(t_slab/tt)*rt;
      bool cs=lamp_filter(w,m);
      if (cs && *pdf>0.f) *last_dist+=hit_t;
      else { if (!cs) *caustic=true; *pdf=0; *last_dist=0.f; }
      if (*thin_cross<16u) { ++(*thin_cross); ++(*limit); }
    } else {
      *lamp=NoLampProposal;
      *weight*=(r_slab/rr)*rt;
      d=refl;
      *mask=bounce;
      *last_gloss=rgb(1);
      if (w->c[BS_CAM_PHOTONS]>0) *caustic=*caustic || *receiver;
      else *receiver=false;
      if (*guide_chain) *guide_skip=true;
      *guide_chain=false;
      *pdf=0; *last_dist=0.f;
    }
    *r=(Ray){pt_offset(s,transmit ? -s->geometric : s->geometric),d};
    return true;
  }
  float ior=eff_ior;
  bool spectral=m->optic.z>0 && !*lambda;
  int band=(n.sample+hash32(n.seed+31)%3)%3;
  if (m->optic.z>0) {
    if (spectral) {
      float u=uniform(n.seed+47*(n.sample/3));
      *lambda=band==0 ? .600f+.070f*u : band==1 ? .510f+.090f*u : .425f+.085f*u;
    }
    ior+=m->optic.z*(1/sq(*lambda)-1/sq(.5876f));
  }
  float eta=w->nested_prio
      ? pt_medium_eta(w->objects,media,(int32_t)hit_id,hit_prio,ior,s->front,*lambda)
      : (s->front ? 1/ior : ior);
  float tr_rough=m->finish.w==0 ? m->lamp.y : 0.f;
  if (hit_eb&(1u<<BS_MAT_EXT_TRANSMISSION_ROUGHNESS))
    tr_rough=sat(pt_mask_apply1(w->maps,o->ext->slots[BS_MAT_EXT_TRANSMISSION_ROUGHNESS],tr_rough,s->mask));
  V d;
  bool transmit=false,tir=false;
  if (tr_rough>0.f) {
    if (!pt_rough_dielectric(m,s,r->d,eta,tr_rough,depth,
                             draw(n,key+8),draw(n,key+9),draw(n,key+7),
                             weight,&d,&transmit,&tir))
      return false;
    if (transmit) {
      if (spectral) {
        V hero=rgb(0);
        hero[band]=3;
        *weight*=hero;
      }
      *inside=w->nested_prio ? pt_medium_step(w->objects,media,(int32_t)hit_id,hit_prio,s->front) : (s->front ? m : NULL);
      *caustic=true;
      *spread*=eta;
    }
    if (tr_rough>0.06f) *guide_chain=false;
    float tr_alpha=hi(1.e-4f,tr_rough*tr_rough);
    *spread=hi(*spread,tr_alpha);
    if (fg>0.f) *min_alpha=pt_filter_glossy_alpha(*min_alpha,tr_alpha,fg);
  } else {
    float ci=sat(-dot(s->frame.z,r->d)),ct;
    float f=fresnel(ci,eta,&ct);
    d=reflect(r->d,s->frame.z);
    tir=!(ct>0);
    if (ct>0) {
      V rho=m->film.x>0 ? pt_film(m,s->front ? ci : ct) : rgb(f);
      f=(rho.x+rho.y+rho.z)/3.f;
      float chance=f;
      V light;
      if (!*inside && depth+1<*limit && depth<4 &&
          pt_glint(w,(Ray){pt_offset(s,s->geometric),d},time,n,depth,bounce,width,*spread,&light,
                   lg,lg ? *weight*rho : rgb(0))) {
        *sum+=*weight*rho*light;
        chance=0;
      }
      if (draw(n,key+7)<chance) *weight*=rho/chance;
      else {
        transmit=true;
        *weight*=(rgb(1)-rho)/(1-chance);
        d=unit(eta*r->d+(eta*ci-ct)*s->frame.z);
        if (spectral) {
          V hero=rgb(0);
          hero[band]=3;
          *weight*=hero;
        }
        *inside=w->nested_prio ? pt_medium_step(w->objects,media,(int32_t)hit_id,hit_prio,s->front) : (s->front ? m : NULL);
        *caustic=true;
        *spread*=eta;
      }
    }
  }
  if (transmit) {
    // Index-matched nested-dielectric transitions do not bend the ray; grant a
    // bounded free crossing matching MetalRT.
    if (w->nested_prio && fabsf(eta-1.f)<1.e-4f && *thin_cross<16u) { ++(*thin_cross); ++(*limit); }
  } else {
    *mask=bounce; *last_gloss=rgb(1); if (spectral) *lambda=0;
    if (!tir) { *receiver=false; if (*guide_chain) *guide_skip=true; }
    *guide_chain=false;
  }
  *lamp=transmit && *lamp!=NoLampProposal ? CoveredLamp : NoLampProposal;
  *r=(Ray){pt_offset(s,transmit ? -s->geometric : s->geometric),d};
  *pdf=0;
  return true;
}

// Primary-ray holdout matte: keep front media/mist and reveal only the supplied
// backdrop plate (plus optional straight print ink), hiding emission and rear geometry.
static inline V pt_holdout_backing(const World *w,const Material *m,Hit h,Ray r,Lens lens,
                                   float time,float width,const float *bg,V weight,PtMedia *eye) {
  V backing=(bg ? load3(bg) : rgb(0.f))*(1.f-m->lamp.x);
  if (eye) eye->sky=weight*backing;
  if (m->lamp.x>0.f) {
    V ink=m->cone.xyz;
    if (m->maps.x>0.f && !pt_is_sphere_hit(w,h.id)) {
      Surface hs=pt_surface(w,h,r,time,width,(Axes){lens.right,lens.up,lens.fwd},true,false);
      ink*=hs.base/vmax(m->base.xyz,rgb(1.e-5f));
    }
    backing+=negative(ink)*(m->lamp.x/hi(1.e-5f,w->c[BS_CAM_EXPOSURE]));
  }
  return backing;
}

// Mirror MetalRT's smoothCover test: forward denoiser/AOV guides through smooth
// clear solid dielectrics, thin-wall glass, and optical shells; bumped, weathered,
// normal-mapped, or frosted glass (transmission_roughness > 0.06) keeps its own.
static inline bool pt_guide_smooth_cover(const World *w,const Object *o,const Surface *s,
                                         uint32_t hit_eb,bool clear_glass,bool *bumped_out) {
  if (!clear_glass) { *bumped_out=false; return false; }
  const Material *m=&o->m;
  float tr=m->finish.w==0 ? m->lamp.y : 0.f;
  if (hit_eb&(1u<<BS_MAT_EXT_TRANSMISSION_ROUGHNESS))
    tr=sat(pt_mask_apply1(w->maps,o->ext->slots[BS_MAT_EXT_TRANSMISSION_ROUGHNESS],tr,s->mask));
  bool bumped=(m->maps.y>0.f && (m->detail.y>0.f || (hit_eb&(1u<<BS_MAT_EXT_NORMAL_STRENGTH)))) ||
              m->finish.y>0.f || m->z.w>0.f ||
              (o->ext && (o->ext->weather_flags&BS_WEATHER_MOTTLE) && o->ext->mottle[2]>0.f) ||
              tr>0.06f;
  *bumped_out=bumped;
  return !bumped && (m->finish.w==BS_DRAW_OPTICAL_SHELL || m->finish.w==BS_DRAW_INSTANCE);
}
