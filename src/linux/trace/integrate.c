// Deterministic reference path. One worker owns a pixel through all of its
// samples, including the adaptive decision and the variance reduction.
#include "history.h"
#include "aov.h"
#include "print.h"
#include "air.h"
#include "stellar.h"
#include "fire.h"
#include "reservoir.h"
#include "probes.h"
#include "fuzz.h"
#include "mat_ext.h"
#ifdef _WIN32
#include "../../win/compat.h"
#else
#include <pthread.h>
#endif

// Reflected directions sampled on the way to the first surface are not
// additional silhouettes of the underlying image. Their radiance belongs
// in the estimator, not the transmitted-surface coverage mask.
static const uint32_t PaneImage=UINT32_MAX-2;
// Two CPU variants from one estimator. A one-event exposure in clear
// air without transmissive volumes needn't carry a medium or indirect
// state through the primary loop. Dispatch only after DI/grid setup.
static inline V valid_reflection(V ng,V v,V n) {
  V r=2*dot(v,n)*n-v;
  float rng=dot(r,ng),vng=hi(0,dot(v,ng)),thresh=lo(.08f,vng);
  if (rng>=thresh) return n;
  V proj=r-ng*rng;
  float plen=sqrtf(dot(proj,proj));
  V rn=plen>1.e-6f ? proj*(sqrtf(hi(0,1-thresh*thresh))/plen)+ng*thresh : ng;
  V h=v+rn;
  return dot(h,h)>1.e-8f ? unit(h) : ng;
}

static inline __attribute__((always_inline)) V path(
    bool simple,const Exposure *e,unsigned pixel,Ray r,Lens lens,float time,
    Net n,const float *bg,Guide *g,unsigned count,float *meter,V *diff_out,PtMedia *eye) {
  const World *w=e->world;
  const float *c=w->c;
  bool split=diff_out!=NULL;
  V sum=rgb(0),weight=rgb(1),last_gloss=rgb(0);
  V diff=rgb(0),diff_part=rgb(0),sum_after_0=rgb(0);
  V fire_share=rgb(1);
  unsigned mask=Primary;
  float start=0;
  const float fg=c[BS_CAM_IN_FILTER_GLOSSY];
  float pdf=0,lambda=0,spread=2*lens.slope/e->height,width=0,min_alpha=0;
  V last_lt_pos=rgb(0),last_lt_n=rgb(0);
  float fog_dist=0.f,fog_op=0.f;
  const Material *inside=NULL;
  PtMediumStack media={0}; unsigned thin_cross=0; float last_dist=0.f;
  bool receiver=false,caustic=false,fog_path=true;
  unsigned limit=simple ? 1 : (unsigned)c[BS_CAM_BOUNCES];
  for (unsigned depth=0;depth<=limit;depth++) {
    bool terminal=depth==limit;
    unsigned key=depth*BounceDims;
    Hit h=pt_hit(w,r,time,mask,start,FLT_MAX);
    start=0;
    if (!simple && !depth && w->stellar) {
      unsigned strata=c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_ADAPTIVE_ERROR] || c[BS_CAM_OPAQUE_SPP] ? 1 : count;
      V cor=pt_corona(w,r,h.t,spread,n.sample,strata,hash32(n.seed+n.sample));
      sum+=cor;
      if (eye) eye->volume+=cor;
    }
    if (!simple && !inside && w->fire) {
      V before=sum;
      pt_flame(w,r,h.t,time,draw(n,key+BounceDims),pdf ? fire_share : rgb(1),&weight,&sum);
      if (eye && !depth) eye->volume+=sum-before;
    }
    if (!simple && !inside && haze(c)) weight*=pt_air(c,r.o,r.d,h.t,hash32(n.seed+n.sample*53+key));
    if (w->panes || w->mists)
      h=pt_panes(w,h,&r,time,n,depth,spread,&mask,&weight,&sum,&pdf,fire_share,!inside,fog_dist,fog_op,
                 (eye && !depth) ? &eye->volume : NULL);
    if (!depth && mask==Indirect) { g->id=PaneImage; last_gloss=rgb(1); }
    if (eye && !depth && mask==Primary) eye->transmittance=weight;
    if (!found(h)) {
      V esc=weight*(terminal ? pt_escaped_direct(w,r.d,pdf) : pt_escaped(w,r.d,pdf,depth ? NULL : bg));
      sum+=esc;
      if (eye && !depth && mask==Primary) eye->sky=esc;
      break;
    }
    const Object *o=w->objects+h.id;
    const Material *m=&o->m;
    if (!depth) {
      if (g->id!=PaneImage) g->id=h.id;
      g->z=h.t*dot(r.d,lens.fwd);
    } else if (depth==1) g->second=h.t;
    if (!terminal && fog_path && !inside && w->fog0.x>0.f) {
      float step_op=0.f;
      V fog_in=pt_fog(w,r.o,r.d,h.t,fog_dist,fog_op,&step_op);
      if (step_op>0.f) {
        V add=weight*(step_op*fog_in);
        sum+=add;
        weight*=1.f-step_op;
        if (eye && !depth && mask==Primary) { eye->volume+=add; eye->transmittance*=1.f-step_op; }
        fog_op=lo(w->fog1.w,fog_op+(1.f-fog_op)*step_op);
      }
      fog_dist+=h.t;
    }
    if (inside) {
      float flight=h.t;
      V sigma_a=inside->medium.xyz,sigma_s=inside->scatter.xyz;
      if (sigma_s.x!=sigma_s.y || sigma_s.y!=sigma_s.z) {
        V sigma_t=sigma_a+sigma_s,tr_d=exp3(-sigma_t*h.t);
        if (peak(inside->emit.xyz)>0 && !inside->pbr.y) {
          V integral=(sigma_t>1.e-6f) ? (1-tr_d)/vmax(sigma_t,rgb(1.e-6f)) : rgb(h.t);
          sum+=weight*inside->emit.xyz*integral;
        }
        if (terminal) {
          weight*=tr_d;
        } else {
          V cw=vmax(weight,rgb(0));
          float wsum=cw.x+cw.y+cw.z;
          V cc=wsum>1.e-12f ? cw/wsum : rgb(1.f/3.f);
          // key+4 is unused when inside!=NULL (depth>=1 after glass/medium continuation skips pt_thermal);
          // keep key+11 dedicated to the surface continuation residual so no-scatter doesn't bias it.
          float u_ch=uniform((n.seed+key+0x9e3779b9u*n.sample)^0x6b2f91d3u);
          float u_t=bound(draw(n,key+4),1.e-6f,1.f-1.e-6f);
          float st_k=(u_ch<cc.x || (cc.y<=0 && cc.z<=0)) ? sigma_t.x :
                     ((u_ch<cc.x+cc.y || cc.z<=0) ? sigma_t.y : sigma_t.z);
          float t=st_k>0 ? -logf(u_t)/st_k : h.t;
          if (t<h.t) {
            flight=t;
            V tr=exp3(-sigma_t*t);
            weight*=(sigma_s*tr)/hi(dot(cc,sigma_t*tr),1.e-20f);
          } else {
            weight*=tr_d/hi(dot(cc,tr_d),1.e-20f);
          }
        }
      } else {
        if (inside->optic.w>0) flight=lo(flight,-logf(draw(n,key+4))/inside->optic.w);
        V beer=exp3(-sigma_a*flight);
        if (peak(inside->emit.xyz)>0 && !inside->pbr.y) {
          V integral=(sigma_a>1.e-6f) ? (1-beer)/vmax(sigma_a,rgb(1.e-6f)) : rgb(flight);
          sum+=weight*inside->emit.xyz*integral;
        }
        weight*=beer;
      }
      if (flight<h.t) {
        float a=draw(n,key+8),phase=inside->detail.z;
        float mu=fabsf(phase)<.001f ? 2*a-1 : (1+phase*phase-sq((1-phase*phase)/(1-phase+2*phase*a)))/(2*phase);
        V2 p=disk(draw(n,key+9),sat(1-mu*mu));
        r=(Ray){r.o+flight*r.d,mul(basis(r.d),v3(p.x,p.y,mu))};
        width+=flight*spread; spread=hi(spread,.35f);
        if (fg>0.f) min_alpha=pt_filter_glossy_alpha(min_alpha,.35f,fg);
        last_gloss=rgb(0);
        receiver=false;
        fog_path=false;
        pdf=0; last_lt_pos=r.o; last_lt_n=rgb(0); mask=Indirect;
        continue;
      }
    }
    if (m->finish.w>0 || (!terminal && m->medium.w<=1 && !m->pbr.y && peak(m->emit.xyz)>0)) {
      // The explicit forward estimator owns E→opaque→transmission(s)→spot.
      if (receiver && caustic && !inside && ((m->finish.w==BS_DRAW_SPOT && m->lamp.z && c[BS_CAM_PHOTONS]) ||
          (w->glass && !w->dispersion && c[BS_CAM_DENOISE_PASSES]>0 && c[BS_CAM_HISTORY_COUNT]==0 &&
          c[BS_CAM_FIREFLY_LIMIT]>0 && c[BS_CAM_PHOTONS]==0 && c[BS_CAM_BOUNCES]>=4))) break;
      float ratio=1;
      if (pdf>0 && m->finish.w>0 && m->finish.w!=4) {
        Ray lr=last_dist>0.f ? (Ray){r.o-r.d*last_dist,r.d} : r;
        ratio=mis(pdf,pt_light_pdf(w,o,lr,last_dist>0.f ? h.t+last_dist : h.t,last_lt_pos,last_lt_n));
      }
      if (m->finish.w==4) {
        float omega=TAU*cap_height(m,m->origin.xyz-r.o);
        if (pdf>0) ratio=mis(pdf,(1-w->env_p)*o->pmf/hi(1.e-20f,omega));
        if (!depth) ratio*=m->base.x;
        float ct=pt_coronal_T(m,r,h.t,hash32(n.seed+n.sample*53+key)+4);
        ratio*=ct;
        if (eye && !depth && mask==Primary) eye->transmittance*=ct;
      }
      V flux=pt_emitted(w,o,r.o+h.t*r.d,-r.d);
      float ss=pt_lamp_specular_scale(m),ds=pt_lamp_diffuse_scale(m);
      if (ss<1.f || ds<1.f) flux*=rgb(ds)+(ss-ds)*last_gloss;
      V emitted=weight*flux*ratio;
      if (!depth && m->finish.w==4 && g->id!=PaneImage) *meter+=dot(emitted,v3(.6f,.32f,.08f));
      sum+=emitted;
      if (split && depth==1 && (ss<1.f || ds<1.f) && peak(diff_part)>0) {
        V dp=(diff_part*ds)/vmax(diff_part*ds+(rgb(1)-diff_part)*ss,rgb(1.e-10f));
        diff+=emitted*dp; sum_after_0+=emitted;
      }
      break;
    }
    if (terminal) break;
    width+=spread*h.t;
    Axes frame=depth ? basis(r.d) : (Axes){lens.right,lens.up,lens.fwd};
    float yarn=(o->ext && o->ext->weave_warp) ? uniform((n.seed+key+0x9e3779b9u*n.sample)^0x2f6e2b1du) : -1.f;
    Surface s=pt_surface_yarn(w,h,r,time,width,frame,!depth && mask==Primary,depth<2,yarn);
    uint8_t hit_prio=(!simple && w->nested_prio) ? pt_obj_prio(o) : 0u;
    bool solid=!simple && (w->nested_prio ? pt_obj_is_dielectric(o,hit_prio) : m->medium.w>1);
    if (solid && w->nested_prio && m->media.w==0.f &&
        pt_medium_false_boundary(&media,(int32_t)h.id,hit_prio,s.front)) {
      inside=pt_medium_step(w->objects,&media,(int32_t)h.id,hit_prio,s.front);
      if (pdf>0.f) last_dist+=h.t;
      if (thin_cross<16u) { ++thin_cross; ++limit; }
      r=(Ray){offset(s.p,-s.geometric),r.d};
      continue;
    }
    if (!solid && m->medium.w<=1 && s.strand.y==0) {
      s.frame.z=valid_reflection(s.geometric,-r.d,s.frame.z);
      V tx=s.frame.x-s.frame.z*dot(s.frame.x,s.frame.z);
      s.frame.x=dot(tx,tx)>1.e-16f ? unit(tx) : basis(s.frame.z).x;
      V b=cross(s.frame.z,s.frame.x);
      s.frame.y=dot(b,s.frame.y)<0 ? -b : b;
      if (m->scatter.w) {
        s.coat_frame.z=valid_reflection(s.geometric,-r.d,s.coat_frame.z);
        V ctx=s.coat_frame.x-s.coat_frame.z*dot(s.coat_frame.x,s.coat_frame.z);
        s.coat_frame.x=dot(ctx,ctx)>1.e-16f ? unit(ctx) : basis(s.coat_frame.z).x;
        V cb=cross(s.coat_frame.z,s.coat_frame.x);
        s.coat_frame.y=dot(cb,s.coat_frame.y)<0 ? -cb : cb;
      } else s.coat_frame=s.frame;
    }
    if (m->pbr.y || o->canopy) {
      V em=s.emission;
      float ss=1.f,ds=1.f;
      if (m->finish.w==-3) {
        if (pt_studio_backface(m,-r.d)) em=rgb(0);
        else {
          ss=m->lamp.w; ds=pt_lamp_diffuse_scale(m);
          if (ss<1.f || ds<1.f) em*=rgb(ds)+(ss-ds)*last_gloss;
        }
      }
      V emitted=weight*em;
      sum+=emitted;
      if (split && depth==1 && (ss<1.f || ds<1.f) && peak(diff_part)>0) {
        V dp=(diff_part*ds)/vmax(diff_part*ds+(rgb(1)-diff_part)*ss,rgb(1.e-10f));
        diff+=emitted*dp; sum_after_0+=emitted;
      }
    }
    if (m->finish.w==-3 && m->pbr.y) break;
    // One stratified ordinate partitions the continuation budget. Each
    // time we take the residual branch we must renormalise its interval
    // before testing against the next probability (including roulette).
    float residual=draw(n,key+11);
    float clear=solid ? m->lamp.w : 0;
    bool glass=solid && (w->nested_prio
        ? (clear>=1.f || (!s.front && inside) || pt_medium_has(&media,(int32_t)h.id) || residual<clear)
        : (inside || residual<clear));
    if (o->ext && (o->ext->weather_flags&BS_WEATHER_AO) && depth<2u && !solid && s.strand.y==0.f)
      pt_weather_ao(w,o->ext,&s,time,n,key,depth);
    if (!depth) {
      g->normal=s.frame.z; g->local=s.local;
      if (glass) g->tint=rgb(1);
      else {
        V ga=s.base;
        if (s.ao<1.f) ga*=lerp(s.ao,1.f,s.metal);
        if (m->finish.w==0 && m->fuzz.w>0.f) {
          float ef=fuzz_ltc(hi(1.e-5f,sat(dot(-r.d,s.frame.z))),bound(m->surface.x,.01f,1.f)).z;
          ga=mix(ga,clip(m->fuzz.xyz),sat(sat(m->fuzz.w)*ef));
        }
        if (o->ext && o->ext->weave_warp && peak(s.swatch)>0.f) ga*=s.swatch;
        g->tint=vmax(ga,rgb(.002f));
      }
      g->rough=glass ? -.5f : s.rough;
      if (m->finish.w==0 && m->lamp.x>0) {
        V ink=m->cone.xyz;
        if (m->maps.x) ink*=s.base/vmax(m->base.xyz,rgb(1.e-5f));
        sum+=negative(ink)*(m->lamp.x/hi(1.e-5f,c[BS_CAM_EXPOSURE]));
        if (m->lamp.x>=1) break;
        weight*=1-m->lamp.x;
      }
    }
    // A transmission keeps the incoming mask, including on the way out.
    uint32_t bounce=reflection_mask(m);
    if (glass) {
      if (m->finish.w==BS_DRAW_INSTANCE && m->media.w>0) {
        float eta=1/m->medium.w,ci=sat(fabsf(dot(r.d,s.frame.z))),ct_raw;
        float R=fresnel(ci,eta,&ct_raw)*sat(m->surface.z),ct=hi(ct_raw,.1f);
        V T=exp3(-m->medium.xyz*(m->media.w/ct));
        V denom=vmax(rgb(1)-rgb(R*R)*(T*T),rgb(1.e-6f));
        V r_slab=rgb(R)+rgb(sq(1-R)*R)*(T*T)/denom;
        V t_slab=rgb(sq(1-R))*T/denom;
        float p=peak(r_slab)<=0.f ? 0.f : bound(peak(r_slab)/hi(peak(r_slab)+peak(t_slab),1.e-6f),.05f,.95f);
        bool transmit=draw(n,key+7)>=p;
        V d=r.d;
        if (transmit) {
          weight*=t_slab/(1-p);
          caustic=true;
        } else {
          weight*=r_slab/p;
          d=reflect(r.d,s.frame.z);
          mask=bounce;
          last_gloss=rgb(1);
          receiver=false;
        }
        r=(Ray){offset(s.p,transmit ? -s.geometric : s.geometric),d};
        pdf=0;
        continue;
      }
      float ior=m->medium.w;
      bool spectral=m->optic.z>0 && !lambda;
      int band=(n.sample+hash32(n.seed+31)%3)%3;
      if (m->optic.z>0) {
        if (spectral) {
          float u=uniform(n.seed+47*(n.sample/3));
          lambda=band==0 ? .600f+.070f*u : band==1 ? .510f+.090f*u : .425f+.085f*u;
        }
        ior+=m->optic.z*(1/sq(lambda)-1/sq(.5876f));
      }
      float eta=w->nested_prio ? pt_medium_eta(w->objects,&media,(int32_t)h.id,hit_prio,ior,s.front,lambda) : (s.front ? 1/ior : ior);
      float ci=sat(-dot(s.frame.z,r.d)),ct;
      float f=fresnel(ci,eta,&ct);
      V d=reflect(r.d,s.frame.z);
      bool transmit=false;
      if (ct>0) {
        V rho=m->film.x>0 ? pt_film(m,s.front ? ci : ct) : rgb(f);
        f=(rho.x+rho.y+rho.z)/3.f;
        float chance=f;
        V light;
        if (!inside && depth+1<limit && depth<4 &&
            pt_glint(w,(Ray){offset(s.p,s.geometric),d},time,n,depth,bounce,width,spread,&light)) {
          sum+=weight*rho*light;
          chance=0;
        }
        if (draw(n,key+7)<chance) weight*=rho/chance;
        else {
          transmit=true;
          weight*=(rgb(1)-rho)/(1-chance);
          d=unit(eta*r.d+(eta*ci-ct)*s.frame.z);
          if (spectral) {
            V hero=rgb(0);
            hero[band]=3;
            weight*=hero;
          }
          inside=w->nested_prio ? pt_medium_step(w->objects,&media,(int32_t)h.id,hit_prio,s.front) : (s.front ? m : NULL);
          caustic=true;
          spread*=eta;
        }
      }
      if (!transmit) { mask=bounce; last_gloss=rgb(1); if (spectral) lambda=0; }
      if (!transmit && ct>0) receiver=false;
      r=(Ray){offset(s.p,transmit ? -s.geometric : s.geometric),d};
      pdf=0;
      continue;
    }
    if (clear>0) residual=(residual-clear)/(1-clear);
    mask=bounce;
    if (depth && fg>0.f && min_alpha>0.f && m->medium.w<=1) {
      float fg_rough=sqrtf(min_alpha);
      s.rough=hi(s.rough,fg_rough);
      s.coat_rough=hi(s.coat_rough,fg_rough);
    }
    Lobes l=pt_finish(m,&s,-r.d);
    if (!depth && w->contact_range && m->cone.w!=6 && peak(l.kd)>0) {
      // Cosine visibility is local to the incoming diffuse field. Keep
      // the BRDF sampling dimensions and the specular response intact.
      Net probe=n;
      probe.seed+=0x7ebf5b1du;
      float radius=draw(probe,1);
      V2 d=disk(draw(probe,0),radius);
      V dir=mul(basis(s.geometric),v3(d.x,d.y,sqrtf(1-radius)));
      Ray contact={offset(s.p,s.geometric),dir};
      if (found(pt_hit(w,contact,time,Shadow,0,w->contact_range))) l.kd*=1-w->contact_loss;
    }
    if ((m->close_z.w>0 || peak(m->media.xyz)>0) && s.front) weight*=pt_diffuse(w,h.id,time,width,n,key,&s,&l);
    float water=0;
    V water_n=m->scatter.w ? s.coat_frame.z : s.geometric;
    if (s.water>0) {
      float ct;
      water=s.water*fresnel(-dot(r.d,water_n),1/1.333f,&ct);
    }
    V cached=rgb(0);
    float probe_w=(!simple && e->grid) ? pt_probe_weight(c,s.p,s.frame.z) : 0.f;
    if (probe_w>0.f) {
      if (l.ps>0) l.ps=lerp(l.ps,1-l.pc,probe_w);
      cached=pt_probe_albedo(&l)*pt_indirect(e->grid,c,s.p,s.frame.z,l.through)*probe_w;
    }
    bool has_direct=w->light_count>0 || w->env_p>0;
    bool final_mis=depth>0 && depth+1==limit && has_direct && (l.ps+l.pc)>0 && probe_w<1.f && !w->fire;
    bool last=simple || (depth+1==limit && !final_mis);
    bool reuse=!simple && e->di && !depth && (!c[BS_CAM_HISTORY_COUNT] || s.metal<.75f);
    bool primary_split=split && !depth && g->id!=PaneImage;
    V d_direct=rgb(0),d_fire=rgb(0);
    V *dd=primary_split ? &d_direct : NULL;
    V direct=reuse ? pt_reuse(e,pixel,&s,&l,h.t,time,n,last,dd) : pt_direct(w,&s,&l,time,n,depth,last,dd);
    if (!simple && w->fire) direct+=pt_thermal(w,&s,&l,-r.d,n,depth,time,last,primary_split ? &d_fire : NULL);
    sum+=weight*(1-water)*(direct+cached);
    if (primary_split) diff+=weight*(1-water)*(d_direct+d_fire+cached);
    if (last) break;
    if (water>0) {
      float p=lo(.95f,hi(water,.56f*s.water));
      if (residual<p) {
        weight*=water/p;
        r=(Ray){offset(s.p,s.geometric),reflect(r.d,water_n)};
        last_gloss=rgb(1);
        pdf=0;
        continue;
      }
      residual=(residual-p)/(1-p);
      weight*=(1-water)/(1-p);
    }
    if (probe_w>=1.f && !l.ps) break;
    receiver=!depth;
    float z=draw(n,key+10);
    V d=pt_scatter(&l,draw(n,key+8),draw(n,key+9),z);
    V ref_n=(l.coat>0 && z<l.pc) ? s.coat_frame.z : s.frame.z;
    bool back=dot(d,ref_n)<0 || (!l.fiber && !l.through && dot(d,s.geometric)<=0);
    if (back && !l.fiber && (!l.through || z<l.ps+l.pc)) break;
    Response f=pt_eval(&l,d);
    pdf=f.pdf; last_dist=0.f;
    if (!(pdf>1.e-9f)) break;
    if (w->light_tree) {
      last_lt_pos=l.fiber ? s.p : offset(s.p,s.geometric);
      last_lt_n=pt_light_tree_normal(&l);
    }
    if (probe_w>0.f) f.diffuse*=1.f-probe_w;
    if (w->fire) fire_share=pt_cone(&l,-r.d,d)*f.spec/vmax(rgb(1.e-12f),f.diffuse+f.spec);
    V total=f.diffuse+f.spec;
    last_gloss=f.spec/vmax(rgb(1.e-10f),total);
    if (primary_split) {
      diff_part=f.diffuse/vmax(rgb(1.e-10f),total);
      sum_after_0=sum;
    }
    weight*=total/pdf;
    if (!(peak(weight)>0)) break;
    if (depth>=2) {
      float survive=lo(.96f,sqrtf(peak(weight)));
      if (residual>=survive) break;
      weight/=survive;
    }
    float br=z<l.pc ? l.gloss : z<l.ps+l.pc ? sq(s.rough) : 1;
    fog_path=fog_path && z<l.ps+l.pc && br<.25f;
    spread=hi(spread,.32f*br);
    if (fg>0.f) min_alpha=pt_filter_glossy_alpha(min_alpha,br,fg);
    if (l.fiber) {
      r=(Ray){pt_fiber_origin(&s,d),d};
      start=pt_fiber_exit(w,&s,m,r,time,FLT_MAX,mask);
    } else r=(Ray){offset(s.p,back ? -s.geometric : s.geometric),d};
  }
  if (split) {
    V d=diff+(sum-sum_after_0)*diff_part;
    *diff_out=finite3(sum) ? vmin(vmax(d,rgb(0)),vmax(sum,rgb(0))) : d;
  }
  return sum;
}

// A lottery in sample zero cannot decide its own weight. Keep full
// paths for a vitreous first hit at either shoulder of a moving exposure
// (one central pinhole ray when static). Pilots never contribute colour.
static unsigned budget(const Exposure *e,unsigned x,unsigned y) {
  if (e->budget) return e->budget[y*e->width+x];
  const World *w=e->world;
  unsigned full=w->c[BS_CAM_SPP],cap=w->c[BS_CAM_OPAQUE_SPP];
  if (!cap || cap>=full) return full;
  for (unsigned i=0;i<w->pilots;i++) {
    float t=w->pilots==1 ? .5f : .125f+i*.75f;
    Lens l=w->c[BS_CAM_CLOSE_TAN_HALF_FOV] ? pt_lens(w->c,t) : e->lens;
    Ray r={l.eye,unit(axis_ray(l,x+.5f,y+.5f,e->width,e->height))};
    Hit h=pt_hit(w,r,t,Primary,0,FLT_MAX);
    if (found(h) && w->objects[h.id].m.medium.w>1) return full;
  }
  return cap;
}
static V4 moment(V x) {
  V c=vmin(vmax(x,rgb(-1.e16f)),rgb(1.e16f));
  return (V4){x.x,x.y,x.z,dot(c,c)/3};
}
static inline __attribute__((always_inline)) void pixels(void *ptr,unsigned y,bool simple) {
  Exposure *e=ptr;
  const float *c=e->world->c;
  for (unsigned x=0;x<e->width;x++) {
    unsigned pixel=y*e->width+x;
    Net n={hash32(pixel+(uint32_t)c[BS_CAM_SAMPLE_TICK]*0x9e3779b9u),0,(e->control&White)!=0};
    const float *bg=e->backdrop ? e->backdrop+4*pixel : NULL;
    unsigned count=budget(e,x,y);
    if (e->world->stellar && !c[BS_CAM_HISTORY_COUNT]) count=pt_limb(e,x,y,count);
    bool split=e->glossy!=NULL,want_media=e->media!=NULL,want_matte=e->matte!=NULL;
    V4 total={0},gtotal={0};
    PtMedia msum={0};
    V matte_sum=rgb(0);
    float meter=0;
    float mean=0,m2=0,third=0;
    V worst=rgb(0),next=rgb(0),worst_d=rgb(0),next_d=rgb(0);
    Guide guide={.id=PaneImage};
    unsigned guide_n=0,second_n=0;
    bool mixed=false;
    for (;n.sample<count;n.sample++) {
      float t=draw(n,c[BS_CAM_LENS_RADIUS] || c[BS_CAM_CLOSE_LENS_RADIUS] ? 4 : 2);
      Lens l=c[BS_CAM_CLOSE_TAN_HALF_FOV] ? pt_lens(c,t) : e->lens;
      float u=draw(n,0),v=draw(n,1);
      if (e->world->orbit) { u=pixel_filter(u,.4165f); v=pixel_filter(v,.4165f); }
      Ray r=pt_primary(l,c,x+u,y+v,e->width,e->height,n);
      Guide g={.tint=rgb(1),.rough=-1,.id=UINT32_MAX,.z=60000};
      V dval=rgb(0);
      PtMedia eye={0};
      V value=path(simple,e,pixel,r,l,t,n,bg,&g,count,&meter,split ? &dval : NULL,want_media ? &eye : NULL);
      if (want_media) {
        if (finite3(eye.volume)) msum.volume+=eye.volume;
        if (finite3(eye.sky)) msum.sky+=eye.sky;
        if (finite3(eye.transmittance)) msum.transmittance+=eye.transmittance;
      }
      if (want_matte && g.id<e->world->count) {
        const BsMatExt *me=e->world->objects[g.id].ext;
        if (me && me->matte_group) {
          uint32_t mg=me->matte_group;
          matte_sum+=v3(mg==1u ? 1.f : 0.f,mg==2u ? 1.f : 0.f,mg==3u ? 1.f : 0.f);
        }
      }
      if (guide.id==PaneImage) {
        guide=g;
        if (g.id!=PaneImage) { guide_n=1; if (g.second>0) second_n=1; }
      } else if (g.id!=PaneImage) {
        mixed|=g.id!=guide.id;
        // Average primary surface guides over all transmitted samples of the
        // pixel, lens and shutter footprint (matching MetalRT) so DOF and
        // motion blur do not freeze depth/normal/roughness at sample zero.
        if (e->guide && !e->budget && c[BS_CAM_DENOISE_PASSES]) {
          float inv=1.f/(float)++guide_n;
          guide.tint+=(g.tint-guide.tint)*inv;
          guide.normal+=(g.normal-guide.normal)*inv;
          guide.z+=(g.z-guide.z)*inv;
          guide.rough+=(g.rough-guide.rough)*inv;
          if (g.second>0) guide.second+=(g.second-guide.second)*(1.f/(float)++second_n);
        }
      }
      if (c[BS_CAM_FIREFLY_LIMIT] && peak(value)>third) {
        V v=value,vd=dval;
        if (peak(v)>peak(worst)) {
          V tmp=worst; worst=v; v=tmp;
          if (split) { V td=worst_d; worst_d=vd; vd=td; }
        }
        if (peak(v)>peak(next)) {
          V tmp=next; next=v; v=tmp;
          if (split) { V td=next_d; next_d=vd; vd=td; }
        }
        third=peak(v);
      }
      if (split) { total+=moment(dval); gtotal+=moment(value-dval); }
      else total+=moment(value);
      if (c[BS_CAM_ADAPTIVE_ERROR]>0 && guide.rough>=0 &&
          (!c[BS_CAM_HISTORY_COUNT] || !c[BS_CAM_EDGE_BUDGET] || count<c[BS_CAM_EDGE_BUDGET])) {
        float a=n.sample+1,delta=lum(value)-mean;
        mean+=delta/a;
        m2+=delta*(lum(value)-mean);
        if (a>=c[BS_CAM_MIN_SPP] && n.sample%4==3 && m2<=n.sample*a*sq(c[BS_CAM_ADAPTIVE_ERROR]*hi(.004f,mean))) {
          count=n.sample+1; break;
        }
      }
    }
    if (c[BS_CAM_FIREFLY_LIMIT] && count>=4) {
      float knee=hi(c[BS_CAM_FIREFLY_LIMIT],4*third);
      for (int i=0;i<2;i++) {
        V v=i ? next : worst;
        if (peak(v)>knee) {
          float f=knee/peak(v),sc=f*(2-f);
          if (split) {
            V vd=i ? next_d : worst_d,vg=v-vd;
            total+=moment(vd*sc)-moment(vd);
            gtotal+=moment(vg*sc)-moment(vg);
          } else total+=moment(v*sc)-moment(v);
        }
      }
    }
    float expv=c[BS_CAM_EXPOSURE],denom=hi(1,(float)count-1);
    total/=count;
    total.w=hi(0,total.w-dot(total.xyz,total.xyz)/3)/denom;
    total*=expv; total.w*=expv;
    if (split) {
      gtotal/=count;
      gtotal.w=hi(0,gtotal.w-dot(gtotal.xyz,gtotal.xyz)/3)/denom;
      gtotal*=expv; gtotal.w*=expv;
      e->glossy[pixel]=gtotal;
    } else if (e->world->stellar && !c[BS_CAM_DENOISE_PASSES]) {
      total.w=meter*expv/count;
    }
    e->output[pixel]=total;
    if (want_media) {
      float scale=expv/count;
      e->media[pixel]=(PtMedia){msum.volume*scale,msum.sky*scale,clip(msum.transmittance/count)};
    }
    if (want_matte) e->matte[pixel]=clip(matte_sum/count);
    if (e->guide) {
      if (e->budget) { mixed|=e->guide[pixel].id!=guide.id; guide=e->guide[pixel]; }
      if (mixed) { guide.id=Mixed; guide.tint=rgb(1); }
      e->guide[pixel]=guide;
    }
  }
}
static void direct_row(void *ptr,unsigned y) { pixels(ptr,y,true); }
static void row(void *ptr,unsigned y) { pixels(ptr,y,false); }
const char *pt_raw(Scene *s,Exposure *e) {
  bool dispatched=false;
  e->has_glossy=false;
  e->has_matte=false;
  const char *err=pt_gpu(s,e,&dispatched);
  if (!err && !dispatched) {
    if (!(e->control&Generic)) pt_specialize(e->world);
    err=pt_bake(e);
    if (!err) err=pt_seed_di(e);
    const World *w=e->world;
    bool simple=!err && !(e->control&Generic) && w->c[BS_CAM_BOUNCES]==1 && !w->glass && !w->fire &&
                !e->di && !e->grid && !w->panes && !w->stellar && !haze(w->c);
    if (!err) {
      bs_rows(e->height,simple ? direct_row : row,e);
      if (e->glossy) e->has_glossy=true;
      if (e->matte) e->has_matte=true;
    }
    free(e->di); e->di=NULL;
    free(e->grid); e->grid=NULL;
  }
  return err;
}
typedef struct {
  V4 *output,*glossy,*tmp;
  Guide *guide;
  size_t out_cap,glossy_cap,guide_cap,tmp_cap;
  bool busy;
} PlateScratch;
static pthread_key_t plate_key;
static pthread_once_t plate_once=PTHREAD_ONCE_INIT;
static bool plate_key_ok;
static void plate_drop(void *ptr) {
  PlateScratch *ps=ptr;
  if (!ps) return;
  free(ps->output);
  free(ps->glossy);
  free(ps->guide);
  free(ps->tmp);
  free(ps);
}
static void plate_init(void) { plate_key_ok=pthread_key_create(&plate_key,plate_drop)==0; }
static PlateScratch *plate_acquire(size_t n) {
  if (n>2097152) return NULL; // cap persistent TLS cache at ~2M pixels (1080p)
  pthread_once(&plate_once,plate_init);
  if (!plate_key_ok) return NULL;
  PlateScratch *ps=pthread_getspecific(plate_key);
  if (!ps) {
    ps=calloc(1,sizeof *ps);
    if (!ps || pthread_setspecific(plate_key,ps)!=0) { free(ps); return NULL; }
  }
  if (ps->busy) return NULL;
  ps->busy=true;
  return ps;
}
static void *plate_grow(void *cur,size_t *cap,size_t bytes) {
  if (*cap<bytes) {
    void *p=malloc(bytes);
    if (!p) return NULL;
    free(cur); *cap=bytes;
    return p;
  }
  return cur;
}
const char *pt_render(Scene *s,unsigned w,unsigned h,const float *backdrop,float *out) {
  if (!w || !h || (uint64_t)w*h>33554432 || !out) return "invalid Scene3D dimensions";
  const float *c=s->packet;
  if (s->fire) {
    bool active=false;
    for (unsigned k=CameraWords;k<s->stride;k+=DrawWords)
      active|=c[k+BS_DRAW_KIND_SLOT]==BS_DRAW_PLUME;
    if (!active) pt_quench(s);
  }
  if (c[BS_CAM_HISTORY_COUNT] && backdrop) return "temporal exposures need the environment for background";
  World world;
  const char *error=pt_world(&world,s,c);
  size_t n=(size_t)w*h;
  Exposure e={.world=&world,.width=w,.height=h,.control=s->control,.backdrop=backdrop};
  V4 *tmp=NULL;
  PlateScratch *ps=NULL;
  bool owned=true;
  PtAov aov={0};
  if (!error) error=pt_aov_begin(&aov,(unsigned)c[BS_CAM_DENOISE_PASSES],w,h);
  if (error) goto done;
  bool need_denoise=c[BS_CAM_DENOISE_PASSES]!=0;
  bool filter_here=need_denoise && !c[BS_CAM_HISTORY_COUNT];
  bool need_guide=filter_here || (aov.mask&PtAovGuides)!=0;
  bool need_media=(aov.mask&PtAovMedia)!=0;
  bool need_matte=(aov.mask&PtAovMatte)!=0;
  if ((ps=plate_acquire(n))) {
    owned=false;
    void *po=plate_grow(ps->output,&ps->out_cap,sizeof(V4)*n);
    if (po) ps->output=po;
    e.output=po;
    if (need_guide) {
      void *pg=plate_grow(ps->guide,&ps->guide_cap,sizeof(Guide)*n);
      if (pg) ps->guide=pg;
      e.guide=pg;
    }
    if (need_denoise) {
      void *pg=plate_grow(ps->glossy,&ps->glossy_cap,sizeof(V4)*n);
      if (pg) ps->glossy=pg;
      e.glossy=pg;
      void *pt=plate_grow(ps->tmp,&ps->tmp_cap,sizeof(V4)*2*n);
      if (pt) ps->tmp=pt;
      tmp=pt;
    }
  } else {
    e.output=malloc(sizeof(V4)*n);
    if (need_guide) e.guide=malloc(sizeof(Guide)*n);
    if (need_denoise) { e.glossy=malloc(sizeof(V4)*n); tmp=malloc(sizeof(V4)*2*n); }
  }
  if (need_media) e.media=malloc(sizeof(PtMedia)*n);
  if (need_matte) e.matte=malloc(sizeof(V)*n);
  if (!e.output || (need_guide && !e.guide) || (need_media && !e.media) || (need_matte && !e.matte) || (need_denoise && (!e.glossy || !tmp))) {
    error="Scene3D plate allocation failed"; goto done;
  }
  for (unsigned j=0;j<world.count;j++) {
    const Material *m=&world.objects[j].m;
    if (!m->finish.w && (m->film.w!=1 || m->emit.w || m->finish.x || m->base.w>0 || m->pbr.z!=0)) { pt_init_ggx(); break; }
  }
  pt_init_samples();
  s->stellar=world.stellar && !c[BS_CAM_DENOISE_PASSES];
  e.lens=pt_lens(c,0);
  error=c[BS_CAM_HISTORY_COUNT] ? pt_temporal(s,&e,tmp) : pt_raw(s,&e);
  if (error) goto done;
  uint32_t tick=(uint32_t)c[BS_CAM_SAMPLE_TICK];
  if ((aov.mask&PtAovDefault) && (error=pt_aov_write(&aov,PtAovDefault,&e,tick))) goto done;
  if (filter_here) pt_filter(&e,tmp);
  if ((error=pt_photons(&e))) goto done;
  if ((error=pt_shafts(&e))) goto done;
  if ((aov.mask&(PtAovMedia|PtAovMatte)) && (error=pt_aov_write(&aov,PtAovMedia|PtAovMatte,&e,tick))) goto done;
  for (size_t j=0;j<n;j++) {
    V4 v=e.output[j];
    if (!finite3(v.xyz) || !isfinite(v.w)) { error="non-finite Scene3D sample"; goto done; }
    for (int k=0;k<4;k++)
      out[4*j+k]=bound(v[k],0,65000);
  }
done:
  free(e.media);
  free(e.matte);
  if (ps) ps->busy=false;
  else if (owned) {
    free(e.output);
    free(e.glossy);
    free(e.guide);
    free(tmp);
  }
  pt_release(&world);
  return error;
}
