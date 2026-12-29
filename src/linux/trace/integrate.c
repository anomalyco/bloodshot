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
#include "integrate_medium.h"
#include "medium.h"
#ifdef _WIN32
#include "../../win/compat.h"
#else
#include <pthread.h>
#endif
#include "integrate_plate.h"

// Reflected directions sampled on the way to the first surface are not
// additional silhouettes of the underlying image. Their radiance belongs
// in the estimator, not the transmitted-surface coverage mask.
static const uint32_t PaneImage=UINT32_MAX-2;
// Two CPU variants from one estimator. A one-event exposure in clear
// air without transmissive volumes needn't carry a medium or indirect
// state through the primary loop. Dispatch only after DI/grid setup.
static inline __attribute__((always_inline)) V path(
    bool simple,const Exposure *e,unsigned pixel,Ray r,Lens lens,float time,
    Net n,const float *bg,Guide *g,unsigned count,float *meter,V *diff_out,
    PtMedia *eye,PtLightGroups *lg) {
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
  PtMediumStack media={0}; unsigned thin_cross=0,sheer_skip=0,med_scatters=0;
  float last_dist=0.f,sheer_z=0.f,apparent=0.f;
  V guide_tint=rgb(1.f);
  bool receiver=false,caustic=false,fog_path=true,keep_glass_n=false;
  bool guide_chain=!simple && e->guide && !c[BS_CAM_DENOISE_PASSES] && !c[BS_CAM_HISTORY_COUNT];
  if (w->alpha) pt_set_coverage_key(hash32(n.seed+n.sample*0x85ebca6bu));
  unsigned limit=simple ? 1 : (unsigned)c[BS_CAM_BOUNCES];
  if (!simple && w->med_tlas_nulls) {
    media=pt_init_null_media(w,r.o,mask,time);
    int32_t top=pt_medium_top(&media);
    if (top>=0) inside=&w->objects[top].m;
  }
  PtMedPath mp={&r,&mask,&weight,&sum,&width,&spread,&min_alpha,&last_gloss,&pdf,&last_dist,
                &fire_share,&last_lt_pos,&last_lt_n,&receiver,&caustic,&fog_path,&guide_chain,
                &med_scatters,&limit,&fog_op,eye,lg,0.f,false};
  PtGlassSplit gsplit={0};
  for (unsigned branch=0;branch<2;branch++) {
  if (branch) {
    if (simple || !gsplit.active) break;
    r=gsplit.r; weight=gsplit.weight; mask=gsplit.mask; width=gsplit.width;
    spread=2*lens.slope/e->height; min_alpha=0; pdf=0; lambda=0; start=0;
    last_gloss=rgb(1); fire_share=rgb(1); last_dist=0.f; fog_dist=0.f; fog_op=0.f;
    inside=NULL; media=(PtMediumStack){0}; thin_cross=0; sheer_skip=0; med_scatters=0;
    receiver=false; caustic=false; fog_path=false; guide_chain=false;
    limit=(unsigned)c[BS_CAM_BOUNCES]; n.seed^=0x5bd1e995u;
  }
  for (unsigned depth=branch;depth<=limit;depth++) {
    bool terminal=depth==limit;
    unsigned key=depth*BounceDims;
    Hit h=pt_hit(w,r,time,mask,start,FLT_MAX);
    start=0;
    if (!simple && !depth && w->stellar) {
      unsigned strata=c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_ADAPTIVE_ERROR] || c[BS_CAM_OPAQUE_SPP] ? 1 : count;
      V cor=pt_corona(w,r,h.t,spread,n.sample,strata,hash32(n.seed+n.sample),lg);
      sum+=cor;
      if (eye) eye->volume+=cor;
    }
    if (!simple && !inside && w->fire) {
      V before=sum;
      pt_flame(w,r,h.t,time,draw(n,key+BounceDims),pdf ? fire_share : rgb(1),&weight,&sum);
      pt_lg_add(lg,0u,sum-before);
      if (eye && !depth) eye->volume+=sum-before;
    }
    if (!simple && !inside && haze(c)) weight*=pt_air_world(w,r.o,r.d,h.t,hash32(n.seed+n.sample*53+key));
    bool first_surf=depth==sheer_skip;
    bool hazy=w->fog0.x>0.f && first_surf;
    if (w->panes || w->mists) {
      V before=sum;
      h=pt_panes(w,h,&r,time,n,depth,spread,&mask,&weight,&sum,&pdf,fire_share,!inside,
                 hazy ? sheer_z : fog_dist,fog_op,(eye && !depth) ? &eye->volume : NULL);
      pt_lg_add(lg,0u,sum-before);
    }
    if (!simple && w->med_tlas_nulls && found(h)) pt_resolve_null_medium_hit(w,r,mask,time,&h);
    if (first_surf && mask==Indirect) { g->id=PaneImage; last_gloss=rgb(1); }
    if (mask!=Primary) guide_chain=false;
    mp.gone=sheer_z; mp.hazy=hazy;
    if (!simple && w->med_analytic && !inside) {
      int act=pt_walk_analytic_media(w,found(h) ? h.t : INFINITY,time,n,key,fg,first_surf,terminal,&mp);
      if (act==1) continue;
      if (act==2) break;
    }
    if (eye && first_surf && mask==Primary) eye->transmittance=weight;
    if (!found(h)) {
      if (w->fog0.x>0.f && w->fog3.x>0.f) pt_fog_miss(w,r,hazy,terminal,fog_path,inside!=NULL,mask==Primary,sheer_z,fog_dist,&weight,&sum,&fog_op,eye,lg);
      V esc=weight*(terminal ? pt_escaped_direct(w,r.d,pdf,lg,weight)
                             : pt_escaped(w,r.d,pdf,first_surf ? bg : NULL,lg,weight));
      sum+=esc;
      if (eye && first_surf && mask==Primary) eye->sky=esc;
      break;
    }
    const Object *o=w->objects+h.id;
    const Material *m=&o->m;
    if (guide_chain) apparent+=h.t/(inside ? inside->medium.w : 1.f);
    if (first_surf) {
      if (g->id!=PaneImage) g->id=h.id;
      g->z=(sheer_z+h.t)*dot(r.d,lens.fwd);
    } else if (!branch && depth==sheer_skip+1) g->second=h.t;
    if (inside) {
      int32_t top=(!simple && w->mediums) ? pt_medium_top(&media) : -1;
      const BsMedium3D *hm=top>=0 ? pt_medium_of_obj(w,&w->objects[top]) : NULL;
      if (hm) {
        uint32_t rkey=hash32(n.seed+key+0x9e3779b9u*n.sample);
        int act=pt_eval_hetero_segment(w,(uint32_t)top,hm,0.f,h.t,time,n,key,rkey^0x51a7c3e5u,rkey,
                                       fg,first_surf,terminal,true,&mp);
        if (act==1) { if (first_surf && g->id!=PaneImage) g->id=UINT32_MAX; continue; }
        if (act==2) break;
      } else if (pt_step_medium(inside,h.t,terminal,n,key,fg,&r,&weight,&sum,&width,&spread,
                                &min_alpha,&last_gloss,&receiver,&fog_path,&pdf,
                                &last_lt_pos,&last_lt_n,&mask,lg)) {
        guide_chain=false;
        continue;
      } else if (guide_chain && peak(inside->medium.xyz)>0.f)
        guide_tint*=exp3(-inside->medium.xyz*h.t);
    }
    if (w->holdout && first_surf && mask==Primary && pt_is_holdout(m)) {
      V hb=weight*pt_holdout_backing(w,m,h,r,lens,time,width+spread*h.t,bg,weight,eye);
      sum+=hb;
      pt_lg_add(lg,0u,hb);
      break;
    }
    if (!simple && w->med_tlas_nulls && !pt_is_sphere_hit(w,h.id) && o->null_med) {
      if (first_surf) { if (g->id!=PaneImage) g->id=UINT32_MAX; ++sheer_skip; sheer_z+=h.t; }
      width+=spread*h.t;
      if (pdf>0.f) last_dist+=h.t;
      r=pt_cross_null_medium(w,h,r,mask,time,&media,&inside);
      if (thin_cross<16u) { ++thin_cross; ++limit; }
      continue;
    }
    if (hazy) {
      pt_fog_veil(w,r,sheer_z,h.t,0.f,mask==Primary,&weight,&sum,&fog_op,eye,lg);
      fog_dist=sheer_z+h.t;
    } else if (!terminal && fog_path && !inside && w->fog0.x>0.f) {
      pt_fog_veil(w,r,0.f,h.t,fog_dist,false,&weight,&sum,&fog_op,NULL,lg);
      fog_dist+=h.t;
    }
    // Angle-dependent unscattered sheer-cloth gap transmission T_delta(theta, phi).
    if (!simple && w->panes && m->finish.w==0 && m->medium.w<=1.f && !pt_is_sphere_hit(w,h.id) &&
        o->ext && (o->ext->sheer&BS_MAT_EXT_SHEER_COVER_MASK)!=0u && thin_cross<16u) {
      V sg_raw,hp;
      float td=pt_sheer_hit_tau(w,h,o->ext->sheer,r.d,time,&sg_raw,&hp);
      if (td>0.f && uniform((n.seed+key+0x9e3779b9u*n.sample)^0x6d2b79f5u)<td) {
        if (first_surf) {
          if (g->id!=PaneImage) g->id=UINT32_MAX;
          ++sheer_skip;
          sheer_z+=h.t;
        }
        width+=spread*h.t;
        if (pdf>0.f) last_dist+=h.t;
        V sg=dot(sg_raw,r.d)<0.f ? sg_raw : -sg_raw;
        r=(Ray){offset(hp,-sg),r.d};
        ++thin_cross; ++limit;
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
        float omega=TAU*cap_height(m,m->origin.xyz-(r.o-r.d*last_dist));
        if (pdf>0) ratio=mis(pdf,(1-w->env_p)*o->pmf/hi(1.e-20f,omega));
        if (!depth) ratio*=m->base.x;
        float ct=pt_coronal_T(m,r,h.t,hash32(n.seed+n.sample*53+key)+4);
        ratio*=ct;
        if (eye && !depth && mask==Primary) eye->transmittance*=ct;
      }
      V flux=pt_emitted(w,o,r.o+h.t*r.d,-r.d);
      if (pt_is_sphere_hit(w,h.id)) flux*=pt_sphere_tint(w->spheres,h.tri);
      float ss=pt_lamp_specular_scale(m),ds=pt_lamp_diffuse_scale(m);
      if (ss<1.f || ds<1.f) flux*=rgb(ds)+(ss-ds)*last_gloss;
      V emitted=weight*flux*ratio;
      if (!depth && m->finish.w==4 && g->id!=PaneImage) *meter+=dot(emitted,v3(.6f,.32f,.08f));
      sum+=emitted;
      pt_lg_add(lg,pt_light_group(m),emitted);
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
      r=(Ray){pt_offset(&s,-s.geometric),r.d};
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
    if (m->pbr.y || o->canopy || (solid && m->finish.w==0 && m->media.w>0 && peak(m->emit.xyz)>0)) {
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
      pt_lg_add(lg,pt_light_group(m),emitted);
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
    uint32_t hit_eb=(m->finish.w==0 && o->ext) ? o->ext->present_bits : 0u;
    float clear=solid ? m->lamp.w : 0,eff_ior=m->medium.w;
    if (solid && hit_eb) {
      if (hit_eb&(1u<<BS_MAT_EXT_TRANSMISSION))
        clear=sat(pt_mask_apply1(w->maps,o->ext->slots[BS_MAT_EXT_TRANSMISSION],clear,s.mask));
      if (hit_eb&(1u<<BS_MAT_EXT_IOR))
        eff_ior=hi(1.0001f,pt_mask_apply1(w->maps,o->ext->slots[BS_MAT_EXT_IOR],eff_ior,s.mask));
    }
    if (!simple && w->mediums && solid && s.front && o->ext && o->ext->medium_id>0u)
      clear*=pt_medium_skin_frost(w,o,s.p,s.geometric,time);
    bool glass=solid && (w->nested_prio
        ? (clear>=1.f || (!s.front && inside) || pt_medium_has(&media,(int32_t)h.id) || residual<clear)
        : (inside || residual<clear));
    if (o->ext && (o->ext->weather_flags&BS_WEATHER_AO) && depth<2u && !solid && s.strand.y==0.f)
      pt_weather_ao(w,o->ext,&s,time,n,key,depth);
    bool glass_bumped=false;
    bool smooth_cover=guide_chain && pt_guide_smooth_cover(w,o,&s,hit_eb,solid && clear>=1.f,&glass_bumped);
    if (first_surf || (guide_chain && !smooth_cover)) {
      if (!keep_glass_n) g->normal=s.frame.z;
      if (first_surf && glass_bumped) keep_glass_n=true;
      g->local=s.local;
      if (!first_surf) { g->z=apparent; if (g->id!=PaneImage) g->id=h.id; }
      if (glass) g->tint=rgb(1);
      else {
        V ga=s.base;
        if (s.ao<1.f) ga*=lerp(s.ao,1.f,s.metal);
        if (m->finish.w==0) {
          float fw=pt_fuzz_weight(m,&s);
          if (fw>0.f) {
            float ef=fuzz_ltc(hi(1.e-5f,sat(dot(-r.d,s.frame.z))),bound(pt_fuzz_rough(m,&s),.01f,1.f)).z;
            ga=mix(ga,pt_fuzz_color(m,&s)*s.ao,sat(sat(fw)*ef));
          }
        }
        if (o->ext && o->ext->weave_warp && peak(s.swatch)>0.f) ga*=s.swatch;
        if (!first_surf && guide_chain) ga*=guide_tint;
        g->tint=vmax(ga,rgb(.002f));
      }
      g->rough=glass ? -.5f : s.rough;
      if (first_surf && m->finish.w==0 && m->lamp.x>0) {
        V ink=m->cone.xyz;
        if (m->maps.x) ink*=s.base/vmax(m->base.xyz,rgb(1.e-5f));
        V stamp=negative(ink)*(m->lamp.x/hi(1.e-5f,c[BS_CAM_EXPOSURE]));
        sum+=stamp;
        pt_lg_add(lg,0u,stamp);
        if (m->lamp.x>=1) break;
        weight*=1-m->lamp.x;
      }
    }
    if (!smooth_cover) guide_chain=false;
    // A transmission keeps the incoming mask, including on the way out.
    uint32_t bounce=reflection_mask(m);
    if (glass) {
      bool guide_skip=false;
      if (!pt_step_glass(w,o,&s,h.id,hit_prio,hit_eb,eff_ior,time,n,key,depth,&thin_cross,&limit,bounce,
                         width,fg,&media,&inside,&r,&weight,&sum,&lambda,&spread,&min_alpha,
                         &mask,&last_gloss,&receiver,&caustic,&pdf,h.t,&last_dist,&guide_chain,&guide_skip,lg,
                         (!simple && !branch) ? &gsplit : NULL))
        break;
      if (guide_skip) g->id=PaneImage;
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
      Ray contact={pt_offset(&s,s.geometric),dir};
      if (found(pt_hit(w,contact,time,Shadow,0,w->contact_range))) l.kd*=1-w->contact_loss;
    }
    if ((m->close_z.w>0 || peak(m->media.xyz)>0) && s.front) {
      weight*=pt_diffuse(w,h.id,time,width,n,key,&s,&l);
      if (m->lamp.z<=-1.f && !(peak(weight)>0.f)) break;
    }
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
    bool final_mis=depth>sheer_skip && depth+1==limit && has_direct && (l.ps+l.pc)>0 && probe_w<1.f && !w->fire;
    bool last=simple || (depth+1==limit && !final_mis);
    bool reuse=!simple && e->di && !depth && (!c[BS_CAM_HISTORY_COUNT] || s.metal<.75f);
    bool primary_split=split && first_surf && g->id!=PaneImage;
    V d_direct=rgb(0),d_fire=rgb(0);
    V *dd=primary_split ? &d_direct : NULL;
    unsigned d_group=0u;
    V direct=reuse ? pt_reuse(e,pixel,&s,&l,h.t,time,n,last,dd,lg ? &d_group : NULL)
                   : pt_direct(w,&s,&l,time,n,depth,last,dd,lg ? &d_group : NULL);
    V lamp_d=direct,fire_d=rgb(0);
    if (!simple && w->fire) {
      fire_d=pt_thermal(w,&s,&l,-r.d,n,depth,time,last,primary_split ? &d_fire : NULL);
      direct+=fire_d;
    }
    sum+=weight*(1-water)*(direct+cached);
    if (lg) {
      V ws=weight*(1-water);
      pt_lg_add(lg,d_group,ws*lamp_d);
      if (peak(fire_d)>0 || peak(cached)>0) pt_lg_add(lg,0u,ws*(fire_d+cached));
    }
    if (primary_split) diff+=weight*(1-water)*(d_direct+d_fire+cached);
    if (last) break;
    if (water>0) {
      float p=lo(.95f,hi(water,.56f*s.water));
      if (residual<p) {
        weight*=water/p;
        r=(Ray){pt_offset(&s,s.geometric),reflect(r.d,water_n)};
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
      last_lt_pos=l.fiber ? s.p : pt_offset(&s,s.geometric);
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
    } else r=(Ray){pt_offset(&s,back ? -s.geometric : s.geometric),d};
  }
  }
  if (split) {
    V d=diff+(sum-sum_after_0)*diff_part;
    *diff_out=finite3(sum) ? vmin(vmax(d,rgb(0)),vmax(sum,rgb(0))) : d;
  }
  return sum;
}

static inline __attribute__((always_inline)) void pixels(void *ptr,unsigned y,bool simple) {
  Exposure *e=ptr;
  const float *c=e->world->c;
  unsigned x0=e->roi_x,x1=x0+e->roi_w;
  for (unsigned x=x0;x<x1;x++) {
    unsigned pixel=y*e->width+x;
    Net n={hash32(pixel+(uint32_t)c[BS_CAM_SAMPLE_TICK]*0x9e3779b9u),0,(e->control&White)!=0};
    const float *bg=e->backdrop ? e->backdrop+4*pixel : NULL;
    unsigned count=budget(e,x,y);
    if (e->world->stellar && !c[BS_CAM_HISTORY_COUNT]) count=pt_limb(e,x,y,count);
    bool split=e->glossy!=NULL,want_media=e->media!=NULL,want_matte=e->matte!=NULL,want_groups=e->groups!=NULL;
    V4 total={0},gtotal={0};
    PtMedia msum={0};
    PtLightGroups gsum;
    if (want_groups) memset(&gsum,0,sizeof gsum);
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
      PtLightGroups slg;
      if (want_groups) memset(&slg,0,sizeof slg);
      V value=path(simple,e,pixel,r,l,t,n,bg,&g,count,&meter,split ? &dval : NULL,
                   want_media ? &eye : NULL,want_groups ? &slg : NULL);
      if (want_groups)
        for (unsigned k=0;k<PtLightGroupCount;k++)
          if (finite3(slg.g[k])) gsum.g[k]+=slg.g[k];
      if (want_media) {
        if (finite3(eye.volume)) msum.volume+=eye.volume;
        if (finite3(eye.sky)) msum.sky+=eye.sky;
        if (finite3(eye.transmittance)) msum.transmittance+=eye.transmittance;
      }
      if (want_matte && g.id<e->world->count+e->world->sphere_clouds) {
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
        // pixel, lens and shutter footprint (matching MetalRT) so DOF, motion
        // blur and denoise_passes=0 AOV exports do not freeze at sample zero.
        if (e->guide && !e->budget) {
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
    if (want_groups) {
      float scale=expv/count;
      for (unsigned k=0;k<PtLightGroupCount;k++) e->groups[pixel].g[k]=gsum.g[k]*scale;
    }
    if (e->guide) {
      if (e->budget) {
        float sec=guide.second;
        mixed|=e->guide[pixel].id!=guide.id; guide=e->guide[pixel];
        if (!mixed && !(guide.second>0) && sec>0) guide.second=sec;
      }
      if (mixed) { guide.id=Mixed; guide.tint=rgb(1); }
      e->guide[pixel]=guide;
    }
  }
}
static void direct_row(void *ptr,unsigned y) { Exposure *e=ptr; pixels(e,e->roi_y+y,true); }
static void row(void *ptr,unsigned y) { Exposure *e=ptr; pixels(e,e->roi_y+y,false); }
const char *pt_raw(Scene *s,Exposure *e) {
  bool dispatched=false;
  e->has_glossy=false;
  e->has_matte=false;
  e->has_groups=false;
  const char *err=pt_gpu(s,e,&dispatched);
  if (dispatched) plate_roi_reset(e);
  if (!err && !dispatched) {
    if (!(e->control&Generic)) pt_specialize(e->world);
    err=pt_bake(e);
    if (!err) err=pt_seed_di(e);
    const World *w=e->world;
    bool simple=!err && !(e->control&Generic) && w->c[BS_CAM_BOUNCES]==1 && !w->glass && !w->fire &&
                !e->di && !e->grid && !w->panes && !w->mediums && !w->stellar && !haze(w->c);
    if (!err) {
      if (e->cropped) plate_clear_roi(e);
      bs_rows(e->roi_h,simple ? direct_row : row,e);
      if (e->glossy) e->has_glossy=true;
      if (e->matte) e->has_matte=true;
      if (e->groups) e->has_groups=true;
    }
    free(e->di); e->di=NULL;
    free(e->grid); e->grid=NULL;
  }
  return err;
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
  Exposure e={.world=&world,.width=w,.height=h,.roi_w=w,.roi_h=h,.control=s->control,.backdrop=backdrop};
  V4 *tmp=NULL;
  PlateScratch *ps=NULL;
  bool owned=true;
  PtAov aov={0};
  if (!error) error=pt_aov_begin(&aov,(unsigned)c[BS_CAM_DENOISE_PASSES],w,h);
  if (error) goto done;
  bool need_denoise=c[BS_CAM_DENOISE_PASSES]!=0;
  bool filter_here=need_denoise && !c[BS_CAM_HISTORY_COUNT];
  bool need_guide=filter_here || s->reveal.mode!=0u || (aov.mask&PtAovGuides)!=0;
  bool need_media=(aov.mask&PtAovMedia)!=0;
  bool need_matte=(aov.mask&PtAovMatte)!=0;
  bool need_groups=(aov.mask&PtAovLightGroups)!=0;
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
  if (need_groups) e.groups=malloc(sizeof(PtLightGroups)*n);
  if (!e.output || (need_guide && !e.guide) || (need_media && !e.media) || (need_matte && !e.matte) || (need_groups && !e.groups) || (need_denoise && (!e.glossy || !tmp))) {
    error="Scene3D plate allocation failed"; goto done;
  }
  for (unsigned j=0;j<world.count+world.sphere_clouds;j++) {
    const Material *m=&world.objects[j].m;
    const BsMatExt *me=world.objects[j].ext;
    if (!m->finish.w && (m->film.w!=1 || m->emit.w || m->finish.x || m->base.w>0 || m->pbr.z!=0 ||
                         (me && me->present_bits))) { pt_init_ggx(); break; }
  }
  pt_init_samples();
  s->stellar=world.stellar && !c[BS_CAM_DENOISE_PASSES];
  e.lens=pt_lens(c,0);
  plate_resolve_roi(&e,&world,c);
  error=c[BS_CAM_HISTORY_COUNT] ? pt_temporal(s,&e,tmp) : pt_raw(s,&e);
  if (error) goto done;
  uint32_t tick=(uint32_t)c[BS_CAM_SAMPLE_TICK];
  if ((aov.mask&PtAovDefault) && (error=pt_aov_write(&aov,PtAovDefault,&e,tick))) goto done;
  if (filter_here) pt_filter(&e,tmp);
  if ((error=pt_photons(&e))) goto done;
  if ((error=pt_shafts(&e))) goto done;
  if ((aov.mask&(PtAovMedia|PtAovMatte|PtAovLightGroups)) && (error=pt_aov_write(&aov,PtAovMedia|PtAovMatte|PtAovLightGroups,&e,tick))) goto done;
  if (s->reveal.mode) pt_reveal_apply(&e,&s->reveal);
  for (size_t j=0;j<n;j++) {
    V4 v=e.output[j];
    if (!finite3(v.xyz) || !isfinite(v.w)) { error="non-finite Scene3D sample"; goto done; }
    for (int k=0;k<4;k++)
      out[4*j+k]=bound(v[k],0,65000);
  }
done:
  free(e.media);
  free(e.matte);
  free(e.groups);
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
