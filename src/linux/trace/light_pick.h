// Conservative, unbiased local importance picking for small emitter counts
// (2..16 lights) when the SAOH light tree is inactive. Mirrors
// src/mac/shaders/pathtrace_light_tree.metal.inc so away-facing spotlights,
// one-sided studio panels, and distant high-power lamps cannot starve weak
// local lights. Above PT_SMALL_LIGHT_PICK_MAX, forced-off
// BLOODSHOT_LIGHT_TREE=0 stays on the O(log N) global CDF.
#pragma once

#include "world.h"
#include "../../gpu/light_tree.h"

enum { PT_SMALL_LIGHT_PICK_MAX = 16u };

static inline bool pt_small_light_active(const World *w) {
  return w->light_count>1u && w->light_count<=PT_SMALL_LIGHT_PICK_MAX;
}

static inline bool pt_is_distant_light(const Object *o) {
  float kind=o->m.finish.w;
  return kind==BS_DRAW_STAR || kind==BS_DRAW_DIRECTIONAL;
}

static inline float lt_emit_energy(V e) {
  float r=fmaxf(0.f,e.x),g=fmaxf(0.f,e.y),b=fmaxf(0.f,e.z);
  float l=0.2126f*r+0.7152f*g+0.0722f*b;
  float pk=fmaxf(r,fmaxf(g,b));
  // Blend luminance and peak so saturated emitters stay well sampled.
  return 0.5f*(l+pk);
}

// Tighten a Spot3D bounding cone to its barn-door rectangle corner (exact, zero
// false pruning) and return the Cauchy-Schwarz sqrt(opening_fraction) flux
// multiplier normalized against the tightened cone so shrinkage is not
// double-counted inside the beam.
static inline float pt_spot_door_tighten(const Material *m,float *cos_e_io,float *theta_e_io) {
  float cos_e=m->cone.y;
  if (!((m->cone.z>0.f || m->cone.w>0.f) && cos_e>0.f)) return 1.f;
  float tan_r=sqrtf(fmaxf(0.f,1.f-cos_e*cos_e))/cos_e;
  float dx=m->cone.z>0.f ? fminf(m->cone.z,tan_r) : tan_r;
  float dy=m->cone.w>0.f ? fminf(m->cone.w,tan_r) : tan_r;
  float corner2=dx*dx+dy*dy;
  if (!isfinite(corner2)) return 1.f;
  float s=sqrtf(1.f+corner2);
  float rect=(4.f/PI)*atanf((dx*dy)/s);
  float bound_omega=2.f*(1.f-cos_e);
  if (corner2<tan_r*tan_r) {
    if (cos_e_io) *cos_e_io=fmaxf(*cos_e_io,1.f/s);
    if (theta_e_io) *theta_e_io=fminf(*theta_e_io,atanf(sqrtf(corner2))+1.e-4f);
    bound_omega=2.f*corner2/(s*(1.f+s));
  }
  if (bound_omega>0.f) return sqrtf(fmaxf(1.e-4f,fminf(1.f,rect/bound_omega)));
  return 1.f;
}

// Strictly conservative local importance weight for a finite emitter at (p, n).
// Returns 0 only when the emitter is disabled or cannot contribute to (p, n).
static inline float small_light_weight(const Object *o,V p,V n) {
  if (!(o->pmf>0.f)) return 0.f;
  const Material *m=&o->m;
  float energy=lt_emit_energy(m->emit.xyz);
  if (!(energy>0.f)) return 0.f;

  float kind=m->finish.w;
  V to_c=m->origin.xyz-p;
  float d2c=dot(to_c,to_c);
  float dc=sqrtf(d2c);
  bool has_n=dot(n,n)>0.25f;
  V z=rgb(0.f);
  float r=0.f,r2=0.f,flux=0.f,d2eff=1.f;
  bool omni=true,two=false,has_cone=false;
  float cos_e=-1.f,cos_outer=-1.f,cos_in=1.f;
  if (kind==BS_DRAW_POINT_LIGHT) {
    r=fmaxf(0.f,m->lamp.z);
    r2=r*r;
    flux=energy;
    d2eff=fmaxf(d2c+fmaxf(0.f,m->cone.z),fmaxf(0.25f*r2,1.e-4f));
    float scale_eps=1.e-5f*fmaxf(1.f,dc+r);
    if (has_n && dot(n,to_c)+r<=-scale_eps) return 0.f;
    if (m->cone.y>=0.f) {
      z=m->z.xyz;
      float z2=dot(z,z);
      if (z2>1.e-24f && isfinite(z2)) {
        z*=1.f/sqrtf(z2);
        has_cone=true;
        omni=false;
        cos_outer=m->cone.y;
        cos_e=cos_outer;
        cos_in=m->cone.x;
        if (-dot(z,to_c)+r<=-scale_eps) return 0.f;
      }
    }
  } else {
    V lx=m->x.xyz,ly=m->y.xyz;
    V dp=lx+ly,dm=lx-ly;
    r2=0.25f*fmaxf(dot(dp,dp),dot(dm,dm));
    r=sqrtf(r2);
    flux=o->area*energy*((kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK) ? 0.25f : 1.f);
    d2eff=fmaxf(d2c,fmaxf(0.25f*r2,1.e-4f));
    float scale_eps=1.e-5f*fmaxf(1.f,dc+r);
    if (has_n) {
      float ext_n=0.5f*(fabsf(dot(n,lx))+fabsf(dot(n,ly)));
      if (dot(n,to_c)+ext_n<=-scale_eps) return 0.f;
    }
    z=m->z.xyz;
    float z2=dot(z,z);
    bool valid_z=z2>1.e-24f && isfinite(z2);
    if (valid_z) z*=1.f/sqrtf(z2);
    bool is_spot=valid_z && kind==BS_DRAW_SPOT;
    bool one_sided=valid_z && kind==BS_DRAW_STUDIO_LIGHT && m->cone.x>0.f;
    omni=!valid_z;
    two=valid_z && !is_spot && !one_sided;
    has_cone=is_spot;
    cos_e=is_spot ? m->cone.y : 0.f;
    if (is_spot) {
      cos_outer=m->cone.y;
      cos_in=m->cone.x;
      flux*=pt_spot_door_tighten(m,&cos_e,NULL);
    }
    if ((is_spot || one_sided) && cos_e>=0.f) {
      float ext_z=0.5f*(fabsf(dot(z,lx))+fabsf(dot(z,ly)));
      if (-dot(z,to_c)+ext_z<=-scale_eps) return 0.f;
    }
  }

  float emit_f=1.f,recv_f=1.f;
  if (d2c>r2*1.0002f && d2c>1.e-20f) {
    float inv_dc=1.f/dc;
    V wi=to_c*inv_dc;
    bool has_r=r>0.f;
    float sin_u=0.f,cos_u=1.f;
    if (has_r) {
      sin_u=fminf(1.f,r*inv_dc);
      cos_u=sqrtf(fmaxf(0.f,1.f-sin_u*sin_u));
    }
    if (!omni) {
      float cos_t=-dot(z,wi);
      if (two) cos_t=fabsf(cos_t);
      cos_t=bs_lt_clampf(cos_t,-1.f,1.f);
      float cos_tp=has_r ? bs_lt_cos_sub(sqrtf(fmaxf(0.f,1.f-cos_t*cos_t)),cos_t,sin_u,cos_u) : cos_t;
      if (cos_tp<=cos_e-2.e-4f) return 0.f;
      if (has_cone) {
        float beam=cos_in>cos_outer ? smooth(cos_outer,cos_in,cos_tp+2.e-4f) : 1.f;
        emit_f=(kind==BS_DRAW_POINT_LIGHT ? 1.f : fmaxf(cos_tp,1.e-4f))*fmaxf(beam,1.e-4f);
      } else {
        emit_f=fmaxf(cos_tp,1.e-4f);
      }
    }
    if (has_n) {
      float cos_i=bs_lt_clampf(dot(n,wi),-1.f,1.f);
      float cos_ip=has_r ? bs_lt_cos_sub(sqrtf(fmaxf(0.f,1.f-cos_i*cos_i)),cos_i,sin_u,cos_u) : cos_i;
      if (cos_ip<=-2.e-4f) return 0.f;
      recv_f=fmaxf(cos_ip,1.e-4f);
    }
  }
  float imp=(flux*emit_f*recv_f)/d2eff;
  // Bit-level check stays intact under fast-math; 1e28 leaves headroom for a 16-way sum.
  uint32_t bits=0u;
  memcpy(&bits,&imp,sizeof bits);
  if (bits>=0x80000000u || bits==0u || bits>0x7f800000u) return 0.f;
  return bits==0x7f800000u ? 1.e28f : bs_lt_clampf(imp,1.e-28f,1.e28f);
}

// Keeps distant emitters (stars, directional disks) at their exact stored joint
// PMF `o->pmf * (1 - env_p)` so add_distant_disks() and star BSDF-hit MIS stay
// unchanged, while redistributing the finite-emitter mass by small_light_weight().
static inline const Object *small_light_sample(const World *w,V p,V n,float u,float *out_pmf) {
  const float rest=1.f-w->env_p;
  if (!(rest>0.f)) return NULL;
  const unsigned count=w->light_count;
  float ws[PT_SMALL_LIGHT_PICK_MAX];
  float dist_mass=0.f,fin_mass=0.f,w_sum_raw=0.f;
  unsigned active=0u,last_active=0u;
  for (unsigned k=0u;k<count;++k) {
    ws[k]=0.f;
    const Object *o=&w->objects[w->lights[k]];
    float pmf=o->pmf;
    if (!(pmf>0.f)) continue;
    if (pt_is_distant_light(o)) { dist_mass+=pmf; continue; }
    fin_mass+=pmf;
    float wt=small_light_weight(o,p,n);
    if (wt>0.f) { ws[k]=wt; w_sum_raw+=wt; ++active; last_active=k; }
  }
  float all_mass=dist_mass+fin_mass;
  if (!(all_mass>0.f)) return NULL;
  u=bs_lt_clampf(u,0.f,1.f-0x1p-24f);
  float p_dist_cond=dist_mass>0.f ? (dist_mass/all_mass) : 0.f;
  if (dist_mass>0.f && u<p_dist_cond) {
    float target=(u/p_dist_cond)*dist_mass,run=0.f;
    const Object *chosen=NULL;
    for (unsigned k=0u;k<count;++k) {
      const Object *o=&w->objects[w->lights[k]];
      float pmf=o->pmf;
      if (!(pmf>0.f) || !pt_is_distant_light(o)) continue;
      chosen=o;
      run+=pmf;
      if (target<run) break;
    }
    if (!chosen) return NULL;
    float out=chosen->pmf*rest;
    if (!(out>0.f)) return NULL;
    *out_pmf=out;
    return chosen;
  }
  if (active==0u || !(w_sum_raw>0.f) || !(fin_mass>0.f)) return NULL;
  float pf=1.f-p_dist_cond;
  if (!(pf>0.f)) return NULL;
  float p_fin_joint=rest*pf;
  if (!(p_fin_joint>0.f)) return NULL;
  if (active==1u) { *out_pmf=p_fin_joint; return &w->objects[w->lights[last_active]]; }
  float uf=p_dist_cond>0.f ? fminf((u-p_dist_cond)/pf,1.f-0x1p-24f) : u;
  // Additive floor on strictly active lights matches the light tree's 1e-6 support clamp.
  float floor_w=1.e-6f*w_sum_raw;
  float w_sum=w_sum_raw+(float)active*floor_w;
  float target=uf*w_sum,run=0.f,chosen_w=0.f;
  unsigned chosen=last_active;
  for (unsigned k=0u;k<count;++k) {
    float wt=ws[k];
    if (!(wt>0.f)) continue;
    float we=wt+floor_w;
    chosen=k; chosen_w=we;
    run+=we;
    if (target<run) break;
  }
  float out=p_fin_joint*(chosen_w/w_sum);
  if (!(out>0.f)) return NULL;
  *out_pmf=out;
  return &w->objects[w->lights[chosen]];
}

static inline float small_light_pmf(const World *w,const Object *target_o,V p,V n) {
  const float rest=1.f-w->env_p;
  if (!(rest>0.f) || !(target_o->pmf>0.f) || pt_is_distant_light(target_o)) return 0.f;
  const unsigned count=w->light_count;
  float dist_mass=0.f,fin_mass=0.f,w_sum_raw=0.f,w_target=0.f;
  unsigned active=0u;
  for (unsigned k=0u;k<count;++k) {
    const Object *o=&w->objects[w->lights[k]];
    float pmf=o->pmf;
    if (!(pmf>0.f)) continue;
    if (pt_is_distant_light(o)) { dist_mass+=pmf; continue; }
    fin_mass+=pmf;
    float wt=small_light_weight(o,p,n);
    if (wt>0.f) {
      w_sum_raw+=wt;
      ++active;
      if (o==target_o) w_target=wt;
    }
  }
  if (!(w_target>0.f) || active==0u || !(w_sum_raw>0.f) || !(fin_mass>0.f)) return 0.f;
  float all_mass=dist_mass+fin_mass;
  if (!(all_mass>0.f)) return 0.f;
  float p_dist_cond=dist_mass>0.f ? (dist_mass/all_mass) : 0.f;
  float pf=1.f-p_dist_cond;
  if (!(pf>0.f)) return 0.f;
  float p_fin_joint=rest*pf;
  if (!(p_fin_joint>0.f)) return 0.f;
  if (active==1u) return p_fin_joint;
  float floor_w=1.e-6f*w_sum_raw;
  float w_sum=w_sum_raw+(float)active*floor_w;
  float out=p_fin_joint*((w_target+floor_w)/w_sum);
  return out>0.f ? out : 0.f;
}