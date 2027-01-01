#include "air.h"
#include "aperture.h"
#include "stellar.h"
#include "fire.h"
#include "reservoir.h"
#include "probes.h"
#include "medium.h"
#include "light_pick.h"
static inline void lt_fill_finite(const Object *o,uint32_t obj_id,BsLightTreeInput *out) {
  const Material *m=&o->m;
  const float pi=bs_lt_pi(),kind=m->finish.w,energy=lt_emit_energy(m->emit.xyz);
  *out=(BsLightTreeInput){.light_idx=obj_id};
  V z=m->z.xyz;
  float zlen=norm(z);
  bool valid_z=zlen>1.e-12f && isfinite(zlen);
  if (valid_z) z/=zlen;
  V c=m->origin.xyz;
  if (kind==BS_DRAW_POINT_LIGHT) {
    float r=fmaxf(0.f,m->lamp.z);
    out->bmin[0]=c.x-r; out->bmin[1]=c.y-r; out->bmin[2]=c.z-r;
    out->bmax[0]=c.x+r; out->bmax[1]=c.y+r; out->bmax[2]=c.z+r;
    out->flux=energy;
    if (m->cone.y<0.f || !valid_z) {
      out->axis[2]=1.f;
      out->theta_o=pi;
      out->theta_e=0.5f*pi;
      out->flags=BS_LIGHT_TREE_FLAG_OMNI;
    } else {
      out->axis[0]=z.x; out->axis[1]=z.y; out->axis[2]=z.z;
      out->theta_e=fminf(pi,acosf(bs_lt_clampf(m->cone.y,0.f,1.f))+1.e-4f);
    }
  } else {
    // Rectangular aperture: origin + u*x + v*y, u,v in [-0.5, 0.5].
    V h=0.5f*(vabs(m->x.xyz)+vabs(m->y.xyz));
    out->bmin[0]=c.x-h.x; out->bmin[1]=c.y-h.y; out->bmin[2]=c.z-h.z;
    out->bmax[0]=c.x+h.x; out->bmax[1]=c.y+h.y; out->bmax[2]=c.z+h.z;
    float flux=o->area*energy;
    if (kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK) flux*=0.25f;
    out->flux=flux;
    if (!valid_z) {
      out->axis[2]=1.f;
      out->theta_o=pi;
      out->theta_e=0.5f*pi;
      out->flags=BS_LIGHT_TREE_FLAG_OMNI;
    } else if (kind==BS_DRAW_SPOT) {
      out->axis[0]=z.x; out->axis[1]=z.y; out->axis[2]=z.z;
      float theta_e=fminf(pi,acosf(bs_lt_clampf(m->cone.y,-1.f,1.f))+1.e-4f);
      out->flux*=pt_spot_door_tighten(m,NULL,&theta_e);
      out->theta_e=theta_e;
    } else {
      out->axis[0]=z.x; out->axis[1]=z.y; out->axis[2]=z.z;
      out->theta_e=0.5f*pi;
      bool one_sided=(kind==BS_DRAW_STUDIO_LIGHT && m->cone.x>0.f);
      if (!one_sided) out->flags=BS_LIGHT_TREE_FLAG_TWO_SIDED;
    }
  }
  if (!isfinite(out->flux) || out->flux<=0.f) out->flux=1.e-20f;
  else if (out->flux>1.e30f) out->flux=1.e30f;
}
const char *pt_light_tree(World *w) {
  w->light_tree=NULL;
  BsLightTreeMode mode=BS_LIGHT_TREE_MODE_AUTO;
  if (!bs_light_tree_parse_env(&mode,NULL,0)) return "BLOODSHOT_LIGHT_TREE must be auto, 0, or 1";
  if (mode==BS_LIGHT_TREE_MODE_OFF || !w->light_count) return NULL;
  const float rest=1.f-w->env_p;
  if (!(rest>0.f)) return NULL;
  uint32_t finite_count=0u,distant_count=0u;
  double dist_sum=0.0,fin_sum=0.0;
  for (uint32_t j=0u;j<w->light_count;++j) {
    const Object *o=&w->objects[w->lights[j]];
    const float wt=o->pmf;
    if (!(wt>0.f)) continue;
    const float kind=o->m.finish.w;
    if (kind==BS_DRAW_DIRECTIONAL || kind==BS_DRAW_STAR) {
      ++distant_count; dist_sum+=(double)wt;
    } else {
      ++finite_count; fin_sum+=(double)wt;
    }
  }
  const uint32_t min_finite=(mode==BS_LIGHT_TREE_MODE_ON) ? 1u : BS_LIGHT_TREE_AUTO_MIN;
  if (finite_count<min_finite || !(fin_sum>0.0)) return NULL;
  const double all_sum=dist_sum+fin_sum;
  const float p_dist_cond=distant_count>0u ? (float)(dist_sum/all_sum) : 0.f;
  if (!(p_dist_cond<1.f)) return NULL;
  const float p_fin_joint=(float)((double)rest*(1.0-(double)p_dist_cond));
  if (!(p_fin_joint>0.f)) return NULL;
  // Index order_of_light by object id so BSDF-hit MIS lookups stay O(1).
  const size_t buf_bytes=bs_light_tree_buffer_size(finite_count,w->count,distant_count,NULL,NULL);
  if (!buf_bytes) return "Scene3D light tree size overflow";
  BsLightTreeInput *inputs=malloc((size_t)finite_count*sizeof *inputs);
  BsLightTreeDistant *distant=distant_count>0u ? malloc((size_t)distant_count*sizeof *distant) : NULL;
  void *buf=malloc(buf_bytes);
  if (!inputs || (distant_count>0u && !distant) || !buf) {
    free(inputs); free(distant); free(buf);
    return "Scene3D light tree allocation failed";
  }
  uint32_t fi=0u,di=0u;
  double run=0.0;
  for (uint32_t j=0u;j<w->light_count;++j) {
    const uint32_t obj_id=w->lights[j];
    const Object *o=&w->objects[obj_id];
    const float wt=o->pmf;
    if (!(wt>0.f)) continue;
    const float kind=o->m.finish.w;
    if (kind==BS_DRAW_DIRECTIONAL || kind==BS_DRAW_STAR) {
      run+=(double)wt;
      distant[di].light_idx=obj_id;
      distant[di].cdf=(di+1u==distant_count) ? 1.f : (float)(run/dist_sum);
      ++di;
    } else {
      lt_fill_finite(o,obj_id,&inputs[fi++]);
    }
  }
  bool ok=bs_light_tree_build(inputs,finite_count,distant,distant_count,
                              w->count,p_dist_cond,p_fin_joint,buf,buf_bytes);
  free(inputs); free(distant);
  if (!ok) { free(buf); return "Scene3D light tree build failed"; }
  w->light_tree=buf;
  return NULL;
}
static const Object *lt_sample(const World *w,V p,V n,float u,float *out_pmf) {
  const uint32_t *raw=(const uint32_t *)w->light_tree;
  const BsLightTreeHeader *hdr=(const BsLightTreeHeader *)raw;
  u=bs_lt_clampf(u,0.f,1.f-0x1p-24f);
  if (hdr->distant_count>0u && u<hdr->p_distant_cond) {
    float ud=fminf(u/hdr->p_distant_cond,1.f-0x1p-24f);
    const BsLightTreeDistant *dist=(const BsLightTreeDistant *)(raw+hdr->distant_offset);
    uint32_t left=0u,right=hdr->distant_count-1u;
    while (left<right) {
      uint32_t mid=(left+right)>>1;
      if (ud>=dist[mid].cdf) left=mid+1u; else right=mid;
    }
    const Object *o=&w->objects[dist[left].light_idx];
    float pmf=o->pmf*(1.f-w->env_p);
    if (!(pmf>0.f)) return NULL;
    *out_pmf=pmf;
    return o;
  }
  if (hdr->p_distant_cond>0.f) {
    float pf=1.f-hdr->p_distant_cond;
    if (pf<=0.f) return NULL;
    u=fminf((u-hdr->p_distant_cond)/pf,1.f-0x1p-24f);
  }
  const float pv[3]={p.x,p.y,p.z},nv[3]={n.x,n.y,n.z};
  uint32_t idx=0u;
  float pmf=0.f;
  if (!bs_lt_sample_finite(raw,pv,nv,u,&idx,&pmf)) return NULL;
  pmf*=hdr->p_finite_joint;
  if (!(pmf>0.f)) return NULL;
  *out_pmf=pmf;
  return &w->objects[idx];
}
static float lt_pmf(const World *w,const Object *o,V p,V n) {
  const BsLightTreeHeader *hdr=(const BsLightTreeHeader *)w->light_tree;
  const float pv[3]={p.x,p.y,p.z},nv[3]={n.x,n.y,n.z};
  return hdr->p_finite_joint*bs_lt_pmf_finite(w->light_tree,pv,nv,(uint32_t)(o-w->objects));
}
static inline V add_distant_disks(const World *w,V sky,V d,float pdf,PtLightGroups *lg,V lg_scale) {
  if (w->light_tree) {
    const uint32_t *raw=(const uint32_t *)w->light_tree;
    const BsLightTreeHeader *hdr=(const BsLightTreeHeader *)raw;
    const BsLightTreeDistant *dist=(const BsLightTreeDistant *)(raw+hdr->distant_offset);
    for (uint32_t j=0u;j<hdr->distant_count;++j) {
      const Object *o=&w->objects[dist[j].light_idx];
      const Material *m=&o->m;
      float k=m->cone.x;
      if (m->finish.w!=6 || k>=1 || -dot(d,m->z.xyz)<k) continue;
      float p=(1-w->env_p)*o->pmf/(TAU*(1-k));
      V part=m->emit.xyz*((pdf>0 ? mis(pdf,p) : 1)/(PI*(1-k)*(1+k)));
      sky+=part;
      pt_lg_add(lg,pt_light_group(m),lg_scale*part);
    }
    return sky;
  }
  for (unsigned j=0;j<w->light_count;j++) {
    const Object *o=&w->objects[w->lights[j]];
    const Material *m=&o->m;
    float k=m->cone.x;
    if (m->finish.w!=6 || k>=1 || -dot(d,m->z.xyz)<k) continue;
    float p=(1-w->env_p)*o->pmf/(TAU*(1-k));
    V part=m->emit.xyz*((pdf>0 ? mis(pdf,p) : 1)/(PI*(1-k)*(1+k)));
    sky+=part;
    pt_lg_add(lg,pt_light_group(m),lg_scale*part);
  }
  return sky;
}

V pt_escaped_direct(const World *w,V d,float pdf,PtLightGroups *lg,V lg_scale) {
  V sky=rgb(0);
  if (w->dome) {
    float p;
    V e=pt_env(w,d,&p);
    sky+=e*(pdf>0 ? mis(pdf,p) : 1);
  }
  pt_lg_add(lg,0u,lg_scale*sky);
  return add_distant_disks(w,sky,d,pdf,lg,lg_scale);
}
V pt_escaped(const World *w,V d,float pdf,const float *bg,PtLightGroups *lg,V lg_scale) {
  const float *c=w->c;
  V sky=bg ? load3(bg) : load3(c+BS_CAM_SKY_R);
  if (!bg && (c[BS_CAM_ZENITH_R] || c[BS_CAM_ZENITH_G] || c[BS_CAM_ZENITH_B]))
    sky+=load3(c+BS_CAM_ZENITH_R)*powf(sat(d.y),c[BS_CAM_DOME_POWER]);
  if (!bg && w->dome) {
    float p;
    V e=pt_env(w,d,&p);
    sky+=e*(pdf>0 ? mis(pdf,p) : 1);
  }
  pt_lg_add(lg,0u,lg_scale*sky);
  return add_distant_disks(w,sky,d,pdf,lg,lg_scale);
}
V pt_emitted(const World *w,const Object *o,V p,V outgoing) {
  const Material *m=&o->m;
  if (pt_studio_backface(m,outgoing)) return rgb(0);
  if (m->finish.w==BS_DRAW_SOFTBOX && m->pbr.y) {
    // Inverse basis preserves skew. Mesh3D.panel has +Y up, image rows run down.
    V q=project(o->dual,p-m->origin.xyz);
    V2 uv={.5f+q.x,.5f-q.y},none={0};
    return m->emit.xyz*pt_tex(w->maps,m->pbr.y,true,uv,none,none);
  }
  if (m->finish.w==5) {
    float z=dot(m->z.xyz,outgoing);
    if (z<=m->cone.y) return rgb(0);
    float beam=smooth(m->cone.y,m->cone.x,z);
    float x=dot(unit(m->x.xyz),outgoing)/z,y=dot(unit(m->y.xyz),outgoing)/z;
    if (m->cone.z>0) { float e=lo(.012f,m->cone.z*.1f); beam*=1-smooth(m->cone.z-e,m->cone.z,fabsf(x)); }
    if (m->cone.w>0) { float e=lo(.012f,m->cone.w*.1f); beam*=1-smooth(m->cone.w-e,m->cone.w,fabsf(y)); }
    if (m->lamp.y) {
      float radius=sqrtf(1-sq(m->cone.y))/m->cone.y;
      V2 uv=.5f+(V2){x,-y}*(.5f/radius),none={0};
      beam*=pt_tex(w->maps,m->lamp.y,false,uv,none,none).x;
    }
    return m->emit.xyz*beam;
  }
  if (m->finish.w==3 || m->finish.w==7) {
    V q=project(o->dual,p-m->origin.xyz);
    return m->emit.xyz*sq(cosf(PI*q.x)*cosf(PI*q.y));
  }
  if (m->finish.w==4) return pt_continuum(m,unit(p-m->origin.xyz),outgoing);
  return m->emit.xyz;
}
static float uniform_pdf(const Object *o,float pick,V d,float dist) {
  return pick*sq(dist)/hi(1.e-15f,fabsf(dot(d,o->m.z.xyz))*o->area);
}
static inline float finite_light_pmf(const World *w,const Object *o,V lt_p,V lt_n) {
  if (w->light_tree) return lt_pmf(w,o,lt_p,lt_n);
  if (pt_small_light_active(w)) return small_light_pmf(w,o,lt_p,lt_n);
  return (1-w->env_p)*o->pmf;
}
float pt_light_pdf(const World *w,const Object *o,Ray r,float dist,V lt_p,V lt_n) {
  if (pt_studio_backface(&o->m,-r.d)) return 0;
  float pick=finite_light_pmf(w,o,lt_p,lt_n);
  return uniform_pdf(o,pick,r.d,dist)*portal_density(o,r.o,r.d*dist);
}
static const Object *emitter(const World *w,float select) {
  unsigned left=0,right=w->light_count-1;
  while (left<right) {
    unsigned mid=(left+right)/2;
    if (w->objects[w->lights[mid]].cdf>select) right=mid; else left=mid+1;
  }
  return w->objects+w->lights[left];
}
static inline const Object *pick_emitter(const World *w,V lt_p,V lt_n,float u,float *pick) {
  if (w->light_tree) return lt_sample(w,lt_p,lt_n,u,pick);
  if (pt_small_light_active(w)) return small_light_sample(w,lt_p,lt_n,u,pick);
  const Object *o=emitter(w,u);
  *pick=o->pmf*(1-w->env_p);
  return o;
}
static Source panel(const Object *o,float pick,V p,float a,float b,V *at) {
  Source light={.specular_scale=pt_lamp_specular_scale(&o->m),.delta=pt_lamp_hidden_field(&o->m),
                .ignore=pt_lamp_ignore(&o->m),.group=pt_light_group(&o->m)};
  float density=1;
  *at=portal_draw(o,p,a,b,&density);
  V d=*at-p;
  light.length=norm(d);
  if (light.length<1.e-8f) return light;
  light.direction=d/light.length;
  if (pt_studio_backface(&o->m,-light.direction)) return light;
  light.pdf=uniform_pdf(o,pick,light.direction,light.length)*density;
  light.radiance=o->m.emit.xyz;
  return light;
}
static Source propose(const World *w,V p,V lt_p,V lt_n,float a,float b,float select,bool last,bool seed) {
  Source light={.length=FLT_MAX,.specular_scale=1};
  if (select<w->env_p || w->env_p==1) {
    light.radiance=pt_env_sample(w,a,b,&light.direction,&light.pdf);
    return light;
  }
  if (!w->light_count) return light;
  float u=(select-w->env_p)/(1-w->env_p),pick=0;
  const Object *o=pick_emitter(w,lt_p,lt_n,u,&pick);
  if (!o) return light;
  const Material *m=&o->m;
  light.group=pt_light_group(m);
  if (m->finish.w==8) {
    float d2=0.f,gain=1.f;
    if (m->lamp.z>0.f) {
      if (!pt_sample_point_sphere(m,p,a,b,&light.direction,&light.length,&d2,&gain)) return light;
    } else {
      V to=m->origin.xyz-p;
      d2=dot(to,to);
      if (d2<=0) return light;
      light.length=sqrtf(d2);
      light.direction=to/light.length;
    }
    light.radiance=pt_point_flux(w->maps,m,-light.direction,d2)*gain;
    light.specular_scale=m->lamp.w;
    light.pdf=pick;
    light.delta=true;
    light.ignore=(unsigned)m->cone.w;
  } else if (m->finish.w==6) {
    float cosine=m->cone.x;
    light.direction=-m->z.xyz;
    light.delta=cosine>=1;
    if (!light.delta) light.direction=sphere_cap(light.direction,cosine,a,b);
    light.radiance=m->emit.xyz*(2/(1+cosine));
    light.pdf=light.delta ? pick : pick/(TAU*(1-cosine));
    if (!light.delta) light.radiance/=TAU*(1-cosine);
  } else if (m->finish.w==4) {
    V d=m->origin.xyz-p;
    float height=cap_height(m,d);
    if (last) height=lo(m->lamp.w,height);
    light.star=o;
    float k=a*height;
    V2 ring=disk(b,k*(2-k));
    light.direction=mul(basis(unit(d)),v3(ring.x,ring.y,1-k));
    float along=dot(d,light.direction);
    V lateral=d-along*light.direction;
    light.length=along-sqrtf(hi(0,sq(m->x.x)-dot(lateral,lateral)));
    light.radiance=pt_emitted(w,o,p+light.direction*light.length,-light.direction);
    light.pdf=pick/hi(1.e-20f,TAU*height);
  } else {
    V at;
    light=panel(o,pick,p,a,b,&at);
    if (light.length<1.e-8f) return light;
    light.radiance=pt_emitted(w,o,at,-light.direction);
    // Partly open the beam when seeding. No change to actual radiance.
    if (seed && m->finish.w==5) light.radiance=mix(light.radiance,m->emit.xyz,.5f);
  }
  return light;
}
Source pt_propose(const World *w,V p,float a,float b,float select,bool last) {
  return propose(w,p,p,rgb(0),a,b,select,last,false);
}
static float endpoint(float t) { return t*(1-0x1p-18f); }
// Closed-slab power, including internal returns. Camera and reflected
// paths still trace the actual faces and cut edge of a flying chip.
static V plate(const Material *m,float ci) {
  float ct;
  V r=rgb(fresnel(ci,1/m->medium.w,&ct));
  if (m->film.x) r=pt_film(m,ci);
  V beer=exp3(-m->medium.xyz*(m->cone.x/hi(1.e-6f,ct)));
  return beer*(1-r)*(1-r)/vmax(rgb(1.e-8f),1-r*r*beer*beer);
}
V pt_visibility(const World *w,V p,V d,float length,float time) {
  return pt_visibility_from(w,p,d,length,time,0,0);
}
static V visibility_skipped(const World *w,V p,V d,float length,float time,float start,
                            unsigned ignore,uint32_t within,uint32_t seed,
                            const Object *star,bool *skipped,float *hit_t) {
  float end=star ? FLT_MAX : endpoint(length);
  bool clear_shadow=pt_clear_shadow(w);
  const bool has_med=w->mediums!=NULL;
  PtMediumStack media={0};
  float seg_start=start;
  if (has_med) {
    if (within>0u) {
      uint32_t box=within-1u;
      pt_medium_push(&media,(int32_t)box,pt_obj_prio(&w->objects[box]));
    } else if (w->med_tlas_nulls) {
      media=pt_init_null_media(w,p+start*d,Shadow,time);
    }
  }
  V tau=rgb(1);
  unsigned trans_hits=0;
  for (unsigned k=0;k<32;k++) {
    Hit h=pt_hit(w,(Ray){p,d},time,(star || ignore) ? NearestShadow : Shadow,start,end);
    if (!found(h))
      return star ? rgb(0) : ((has_med || media.n>0) ? tau*pt_medium_last_stretch(w,&media,p,d,seg_start,end,time,k,seed) : tau);
    if (w->med_tlas_nulls && !pt_is_sphere_hit(w,h.id) && w->objects[h.id].null_med)
      pt_null_medium_shadow_solid(w,p,d,start,end,time,ignore,&h);
    const Object *o=w->objects+h.id;
    if (star && o==star && !pt_is_sphere_hit(w,h.id)) {
      if (hit_t) *hit_t=h.t;
      return (has_med || media.n>0) ? tau*pt_medium_last_stretch(w,&media,p,d,seg_start,h.t,time,k,seed) : tau;
    }
    const Material *m=&o->m;
    if (ignore && !m->finish.w && (((unsigned)m->origin.w>>1)&255u)==ignore) {
      // A source inside its own housing still sees every other caster.
      if (skipped) *skipped=true;
    } else if (m->finish.w==-6) {
      // Both broad faces share one instance. Pay half the optical
      // depth at each crossing, using the normal at this shutter time.
      Axes b=at_time(o,time).b;
      float ci=sat(fabsf(dot(d,unit(cross(b.x,b.y)))));
      tau*=sqrt3(plate(m,ci));
    } else if (m->finish.w==-4) {
      float ci=-dot(d,m->z.xyz);
      if (ci>0) {
        tau*=plate(m,ci);
        if (m->lamp.x) tau*=pt_clean(w,o,p+h.t*d,ci,0);
      }
    } else if (w->med_tlas_nulls && !pt_is_sphere_hit(w,h.id) && o->null_med) {
      bool front=pt_null_medium_front(w,h,d,time);
      int32_t cur=pt_medium_top(&media);
      if (cur>=0) tau*=pt_shadow_segment_tau(w,&w->objects[cur],p,d,seg_start,h.t,time,k,seed);
      else if (!front) tau*=pt_shadow_segment_tau(w,o,p,d,seg_start,h.t,time,k,seed);
      float eps=hi(0x1p-19f,h.t*0x1p-18f);
      pt_cross_null_medium_shadow(w,h.id,front,p,d,hi(start,h.t-eps),lo(end,h.t+eps),time,ignore,&media);
      seg_start=h.t;
      if (peak(tau)<=0.f) return rgb(0);
    } else if (m->finish.w==BS_DRAW_INSTANCE && ((uint32_t)m->origin.w&BS_DRAW_TRANSPARENT_SHADOWS_BIT) &&
               pt_obj_is_dielectric(o,pt_obj_prio(o)) && m->lamp.w>0) {
      if (m->media.w>0) {
        if (++trans_hits>8) return rgb(0);
        float f0=sq((m->medium.w-1)/(m->medium.w+1));
        V R=(m->film.x>0 ? pt_film(m,1.f) : rgb(f0))*sat(m->surface.z);
        V T=exp3(-m->medium.xyz*m->media.w);
        V omR=rgb(1)-R;
        tau*=((omR*omR)*T/vmax(rgb(1)-(R*R)*(T*T),rgb(1.e-6f)))*m->lamp.w;
      } else {
        Surface sf=pt_surface(w,h,(Ray){p,d},time,0,(Axes){0},false,false);
        uint8_t hit_prio=pt_obj_prio(o);
        int32_t cur=pt_medium_top(&media),hit_id=(int32_t)h.id;
        bool false_b=pt_medium_false_boundary(&media,hit_id,hit_prio,sf.front);
        float eta=false_b ? 1.f : pt_medium_eta(w->objects,&media,hit_id,hit_prio,m->medium.w,sf.front,0.f);
        if (fabsf(eta-1.f)>=1.e-4f) {
          if (++trans_hits>8) return rgb(0);
          float f0=sq((eta-1.f)/(eta+1.f));
          float omc=1-sat(fabsf(dot(d,sf.geometric)));
          float F=lo(f0+(1-f0)*sq(sq(omc))*omc,.92f);
          tau*=1-F;
        }
        if (cur>=0) tau*=pt_shadow_segment_tau(w,&w->objects[cur],p,d,seg_start,h.t,time,k,seed);
        else if (!sf.front) tau*=pt_shadow_segment_tau(w,o,p,d,seg_start,h.t,time,k,seed);
        else if (has_med && w->med_analytic) tau*=pt_analytic_null_tau(w,p,d,seg_start,h.t,time,k,seed);
        if (sf.front) {
          pt_medium_push(&media,hit_id,hit_prio);
        } else {
          pt_medium_remove(&media,hit_id);
          if (!false_b) {
            tau*=m->lamp.w;
            bool has_hm=has_med && pt_medium_of_obj(w,o)!=NULL;
            if (!has_hm && peak(m->medium.xyz)<=0.f) tau*=m->base.xyz;
          }
        }
        seg_start=h.t;
        if (peak(tau)<=0.f) return rgb(0);
      }
    } else if (clear_shadow && m->medium.w>1 && m->optic.z==0) {
      float f0=sq((m->medium.w-1)/(m->medium.w+1));
      if (m->finish.w==BS_DRAW_INSTANCE && m->media.w>0) {
        if (m->lamp.w<=0) return rgb(0);
        // Normal-incidence two-interface Fabry-Perot slab, matching Metal visibility().
        V R=(m->film.x>0 ? pt_film(m,1.f) : rgb(f0))*sat(m->surface.z);
        V T=exp3(-m->medium.xyz*m->media.w);
        V omR=rgb(1)-R;
        tau*=((omR*omR)*T/vmax(rgb(1)-(R*R)*(T*T),rgb(1.e-6f)))*m->lamp.w;
      } else {
        tau*=1-f0;
        bool front=pt_surface(w,h,(Ray){p,d},time,0,(Axes){0},false,false).front;
        if (!front) {
          if (has_med && pt_medium_of_obj(w,o))
            tau*=pt_shadow_segment_tau(w,o,p,d,start,h.t,time,k,seed);
          else if (peak(m->medium.xyz)>0) tau*=exp3(-m->medium.xyz*hi(0,h.t-start));
          else tau*=m->base.xyz;
          if (has_med && pt_medium_top(&media)==(int32_t)h.id) {
            pt_medium_remove(&media,(int32_t)h.id);
            seg_start=h.t;
          }
        }
      }
    } else if (m->finish.w==0 && m->medium.w<=1.f && !pt_is_sphere_hit(w,h.id) &&
               o->ext && (o->ext->sheer&BS_MAT_EXT_SHEER_COVER_MASK)!=0u) {
      float td=pt_sheer_hit_tau(w,h,o->ext->sheer,d,time,NULL,NULL);
      if (td<=0.f) return rgb(0);
      tau*=td;
      if (peak(tau)<1.e-6f) return rgb(0);
    } else return rgb(0);
    start=h.t+hi(0x1p-19f,h.t*0x1p-18f);
    if (start>=end)
      return star ? rgb(0) : ((has_med || media.n>0) ? tau*pt_medium_last_stretch(w,&media,p,d,seg_start,end,time,k,seed) : tau);
  }
  return rgb(0);
}
V pt_visibility_med(const World *w,V p,V d,float length,float time,float start,
                    unsigned ignore,uint32_t within,uint32_t seed,bool *skipped) {
  return visibility_skipped(w,p,d,length,time,start,ignore,within,seed,NULL,skipped,NULL);
}
V pt_visibility_from(const World *w,V p,V d,float length,float time,float start,unsigned ignore) {
  return visibility_skipped(w,p,d,length,time,start,ignore,0u,0u,NULL,NULL,NULL);
}
static inline Source source(bool panels,const World *w,V p,V lt_p,V lt_n,V u,bool last,bool seed) {
  if (panels) {
    V at;
    float pick=0;
    const Object *o=pick_emitter(w,lt_p,lt_n,u.z,&pick);
    if (!o) return (Source){0};
    return panel(o,pick,p,u.x,u.y,&at);
  }
  return propose(w,p,lt_p,lt_n,u.x,u.y,u.z,last,seed);
}
static inline __attribute__((always_inline)) Candidate select_light(
    bool panels,const World *w,const Surface *s,const Lobes *l,V u,bool last,bool seed) {
  // Keep one light-tree query point across translucent-sheet flips so NEE and
  // BSDF-hit MIS evaluate the exact same selection PMF.
  V lt_p=l->fiber ? s->p : pt_offset(s,s->geometric);
  V lt_n=(w->light_tree || pt_small_light_active(w)) ? pt_light_tree_normal(l) : rgb(0);
  V p=lt_p;
  Source light=source(panels,w,p,lt_p,lt_n,u,last,seed);
  if (l->through && dot(l->frame.z,light.direction)<0) {
    p=pt_offset(s,-s->geometric);
    light=source(panels,w,p,lt_p,lt_n,u,last,seed);
  }
  if (!(light.pdf>0) || peak(light.radiance)<=0) return (Candidate){0};
  if (l->fiber) p=pt_fiber_origin(s,light.direction);
  Response f=pt_eval(l,light.direction);
  f.spec*=light.specular_scale;
  // Inside the grid, probes replace diffuse continuation and own diffuse
  // environment light; outside, blend smoothly back to path-traced MIS.
  float probe_w=w->c[BS_CAM_PROBE_ITERS] ? pt_probe_weight(w->c,s->p,s->frame.z) : 0.f;
  if (probe_w>0.f && u.z<w->env_p) f.diffuse*=1.f-probe_w;
  float balance=last || light.delta ? 1 : mis(light.pdf,f.pdf);
  float diff_w=balance;
  V fcos=(balance/light.pdf)*(f.diffuse+f.spec);
  V dcos=(balance/light.pdf)*f.diffuse;
  if (probe_w>0.f && u.z>=w->env_p && !last && !light.delta) {
    diff_w=lerp(balance,1.f,probe_w);
    dcos=diff_w*f.diffuse/light.pdf;
    fcos=(diff_w*f.diffuse+balance*f.spec)/light.pdf;
  }
  V flux=light.radiance*fcos;
  return (Candidate){p,light.direction,flux,light.radiance*dcos,light.length,light.star,light.ignore,balance,diff_w,light.group};
}
static Candidate candidate(const World *w,const Surface *s,const Lobes *l,V u,bool last,bool seed) {
  return select_light(false,w,s,l,u,last,seed);
}
Candidate pt_proposal(const World *w,const Surface *s,const Lobes *l,V u,bool last) {
  return candidate(w,s,l,u,last,false);
}
float pt_seed_target(const World *w,const Surface *s,const Lobes *l,V u,bool last) {
  return importance(candidate(w,s,l,u,last,true).flux);
}
V pt_connect(const World *w,Candidate pick,float scale,float time,unsigned seed,
             const Surface *s,const Lobes *l,V *diff_out) {
  if (diff_out) *diff_out=rgb(0);
  if (peak(pick.flux)<=0) return rgb(0);
  V v;
  Ray r={pick.origin,pick.dir};
  float start=l->fiber ? pt_fiber_exit(w,s,l->m,r,time,pick.distance,Shadow) : 0;
  bool skipped=false;
  float star_t=pick.distance;
  v=visibility_skipped(w,pick.origin,pick.dir,pick.distance,time,start,pick.ignore,0u,seed,
                       pick.star,&skipped,&star_t);
  if (pick.star) {
    if (peak(v)<=0) return rgb(0);
    v*=pt_coronal_T(&pick.star->m,r,star_t,seed+4);
  }
  // A BSDF continuation ray stops on an ignored shadow_group occluder, so NEE owns the full weight.
  if (skipped && peak(v)>0) {
    if (pick.diff_w==pick.mis_w) {
      if (pick.mis_w>1.e-12f && pick.mis_w<1.f) {
        pick.flux/=pick.mis_w;
        pick.diff/=pick.mis_w;
      }
    } else {
      V spec=pick.flux-pick.diff;
      if (pick.diff_w>1.e-12f && pick.diff_w<1.f) pick.diff/=pick.diff_w;
      if (pick.mis_w>1.e-12f && pick.mis_w<1.f) spec/=pick.mis_w;
      pick.flux=pick.diff+spec;
    }
  }
  if (haze(w->c) && peak(v)>0) v*=pt_air(w->c,pick.origin,pick.dir,pick.distance,seed);
  if (w->fire && peak(v)>0) v*=pt_soot(w,pick.origin,pick.dir,pick.distance,time,uniform(seed+47));
  if (diff_out) *diff_out=v*pick.diff*scale;
  return v*pick.flux*scale;
}
V pt_direct(const World *w,const Surface *s,const Lobes *l,float time,Net n,unsigned depth,bool last,
            V *diff_out,unsigned *group_out) {
  if (diff_out) *diff_out=rgb(0);
  if (group_out) *group_out=0u;
  if (!w->light_count && !w->dome) return rgb(0);
  unsigned dim=5+depth*BounceDims;
  V u=v3(draw(n,dim),draw(n,dim+1),draw(n,dim+2));
  // Uniform-emission softboxes in clear air. All panel warps, PDFs,
  // MIS and shadow boundaries stay the same; no transmittance queries.
  if (w->softboxes && !l->fiber) {
    Candidate pick=select_light(true,w,s,l,u,last,false);
    if (peak(pick.flux)<=0) return rgb(0);
    Hit h=pt_hit(w,(Ray){pick.origin,pick.dir},time,Shadow,0,endpoint(pick.distance));
    V vis=rgb(found(h) ? 0 : 1);
    if (diff_out) *diff_out=vis*pick.diff;
    if (group_out) *group_out=pick.group;
    return vis*pick.flux;
  }
  Candidate pick=pt_proposal(w,s,l,u,last);
  if (group_out) *group_out=pick.group;
  return pt_connect(w,pick,1,time,hash32(n.seed+n.sample*53+dim),s,l,diff_out);
}
