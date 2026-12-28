// Stage owned, validated packets before Blood releases its slices. Reuse is
// always by bytes, including the sampled suffix (never by address or tick).
#include "fire.h"
#include "maps.h"
#include <stdarg.h>
#include <stdio.h>

static bool integer(float x,float a,float b) {
  return x>=a && x<=b && x==floorf(x);
}
static bool all_finite(const float *p,size_t n) {
  for (size_t j=0;j<n;j++)
    if (!isfinite(p[j])) return false;
  return true;
}
static bool paint_valid(const float *paint,uint32_t n) {
  for (uint32_t j=0;j<n;j++) {
    const float *p=paint+8*j;
    if (!(p[0]>=0.f && p[0]<=1.f && p[1]>=0.f && p[1]<=1.f && p[2]>=0.f && p[2]<=1.f)) return false;
    if (!(p[6]>=-1.f && p[6]<=1.f && p[7]>=-1.f && p[7]<=1.f)) return false;
  }
  return true;
}
static void clear(Bank *b) {
  if (b->meshes)
    for (size_t j=0;j<b->ns/4;j++)
      pt_free_tree(&b->meshes[j].tree);
  free(b->vertices);
  free(b->spans);
  free(b->indices);
  free(b->meshes);
}
static const char *geometry(Bank *b,Input in,const Patch *pose) {
  if (!in.v || !in.i || !in.s || !in.nv || !in.ni || !in.ns || in.nv%8 || in.ns%4 ||
      in.nv>UINT32_MAX || in.ni>UINT32_MAX || in.ns>UINT32_MAX)
    return "Scene3D needs interleaved vertices, local indices and mesh ranges";
  uint32_t nv=in.nv, ni=in.ni, ns=in.ns, last=ns/4-1;
  const uint32_t *s=in.s;
  uint64_t cut=8ull*s[ns-4];
  if (cut>=nv) return "invalid Scene3D final mesh";
  const float *tail=pose ? pose->data : in.v+cut;
  bool disjoint=8ull*bank_vertices(s[ns-3])==nv-cut;
  if (pose && ((s[ns-3]&(MotionBit|PaintBit|GroomBit)) || !tail || last!=pose->mesh ||
               pose->n!=nv-cut || pose->n>256*8 || s[ns-1]>512*3))
    return "sampled pose must replace the entire final mesh";
  bool same=b->nv==nv && b->ni==ni && b->ns==ns && !memcmp(b->spans,s,4ull*ns) &&
            !memcmp(b->indices,in.i,4ull*ni) && !memcmp(b->vertices,in.v,4*cut);
  if (disjoint) for (size_t k=0;k<ns-4;k+=4) {
    uint64_t count=bank_vertices(s[k+1]);
    if (s[k]+count>cut/8) disjoint=false;
  }
  if (pose && !disjoint) return "overlapping Scene3D sampled mesh";
  if (same && !memcmp(b->vertices+cut,tail,4*(nv-cut))) return NULL;
  if ((!same && !all_finite(in.v,cut)) || !all_finite(tail,nv-cut)) return "non-finite Scene3D vertex";
  if (same && disjoint && !(s[ns-3]&GroomBit)) {
    if ((s[ns-3]&PaintBit) && !paint_valid(tail+8*pose_vertices(s[ns-3]),s[ns-3]&CountMask))
      return "Scene3D paint outside [0,1]";
    Mesh m={.span=b->meshes[last].span};
    if (!pt_mesh(&m,tail,in.i)) return "cannot rebuild Scene3D pose";
    pt_free_tree(&b->meshes[last].tree);
    b->meshes[last]=m;
    memcpy(b->vertices+cut,tail,4*(nv-cut));
    b->version++;
    return NULL;
  }
  Bank next={.nv=nv,.packed_nv=nv,.ni=ni,.ns=ns,.version=b->version+1,.prefix=b->version+1};
  next.vertices=malloc(nv*4ull);
  next.indices=malloc(ni*4ull);
  next.spans=malloc(ns*4ull);
  next.meshes=calloc(ns/4,sizeof(Mesh));
  if (!next.vertices || !next.indices || !next.spans || !next.meshes) goto oom;
  memcpy(next.vertices,in.v,4*cut);
  memcpy(next.vertices+cut,tail,4*(nv-cut));
  memcpy(next.indices,in.i,ni*4ull);
  memcpy(next.spans,in.s,ns*4ull);
  for (size_t k=0;k<ns;k+=4) {
    uint32_t n=s[k+1]&CountMask;
    bool pair=(s[k+1]&MotionBit)!=0;
    next.deform|=pair;
    if (s[k+1]&GroomBit) {
      if (pair || (s[k+1]&PaintBit) || s[k]+(uint64_t)n>nv/8 || s[k+2]+(uint64_t)s[k+3]>ni ||
          !pt_groom_valid(next.vertices+8*s[k],n,s[k+3])) {
        clear(&next); return "invalid Scene3D hair guide tape";
      }
      next.grooms=true;
      continue;
    }
    if (!n || s[k]+bank_vertices(s[k+1])>nv/8 || !s[k+3] || s[k+3]%3 ||
        s[k+2]+(uint64_t)s[k+3]>ni) {
      clear(&next); return "invalid Scene3D triangle range";
    }
    for (size_t j=s[k+2];j<s[k+2]+(size_t)s[k+3];j++) if (in.i[j]>=n) {
      clear(&next); return "Scene3D index outside mesh";
    }
    if ((s[k+1]&PaintBit) && !paint_valid(next.vertices+8*(s[k]+pose_vertices(s[k+1])),n)) {
      clear(&next); return "Scene3D paint outside [0,1]";
    }
    Mesh *m=next.meshes+k/4;
    m->span=(Span){s[k],s[k+1],s[k+2],s[k+3]};
    if (!pt_mesh(m,next.vertices+8*s[k],in.i)) goto oom;
  }
  clear(b);
  *b=next;
  return NULL;
oom:
  clear(&next); return "Scene3D mesh allocation failed";
}

static bool lens_valid(const float *c) {
  V a=load3(c+BS_CAM_TARGET_X)-load3(c), b=load3(c+BS_CAM_CLOSE_TARGET_X)-load3(c+BS_CAM_CLOSE_EYE_X);
  V d=b-a;
  float t=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? sat(-dot(a,d)/hi(dot(d,d),1.e-32f)) : 0;
  V axis=a+t*d;
  return dot(axis,axis)>1.e-20f && c[BS_CAM_TAN_HALF_FOV]>0 && c[BS_CAM_FOCUS]>0 && c[BS_CAM_LENS_RADIUS]>=0 &&
         c[BS_CAM_CLOSE_TAN_HALF_FOV]>=0 && c[BS_CAM_CLOSE_FOCUS]>0 && c[BS_CAM_CLOSE_LENS_RADIUS]>=0 &&
         (c[BS_CAM_BLADES]==0 || integer(c[BS_CAM_BLADES],3,64));
}
const char *pt_camera(const float *p) {
  if (!lens_valid(p) || !integer(p[BS_CAM_SPP],1,1024) || !integer(p[BS_CAM_BOUNCES],1,32) || !integer(p[BS_CAM_DENOISE_PASSES],0,6) ||
      p[BS_CAM_EXPOSURE]<0 || p[BS_CAM_FIREFLY_LIMIT]<0 || !integer(p[BS_CAM_IN_EDGE_SPP],0,1024) ||
      !integer(p[BS_CAM_OPAQUE_SPP],0,1024) || !integer(p[BS_CAM_MIN_SPP],1,1024) ||
      p[BS_CAM_PHI_N]<=0 || p[BS_CAM_PHI_Z]<=0 || p[BS_CAM_ADAPTIVE_ERROR]<0 ||
      p[BS_CAM_IN_FILTER_GLOSSY]<0 || p[BS_CAM_IN_FILTER_GLOSSY]>10 || p[BS_CAM_DOME_POWER]<=0 ||
      p[BS_CAM_AIR_SIGMA_S]<0 || p[BS_CAM_AIR_SIGMA_A]<0 || fabsf(p[BS_CAM_AIR_G])>=1 ||
      p[BS_CAM_AIR_DISTANCE]<=0 || !integer(p[BS_CAM_AIR_STEPS],1,256) ||
      p[BS_CAM_AIR_VARIATION]<0 || p[BS_CAM_AIR_VARIATION]>1 || p[BS_CAM_AIR_FREQUENCY]<=0 ||
      !integer(p[BS_CAM_HDRI_SOURCE],-2,2048) || p[BS_CAM_HDRI_STRENGTH]<0 || p[BS_CAM_HDRI_PROB]<=0 || p[BS_CAM_HDRI_PROB]>=1 ||
      !integer(p[BS_CAM_DI_CANDIDATES],0,64) || !integer(p[BS_CAM_DI_NEIGHBOURS],0,8) || !integer(p[BS_CAM_PHOTONS],0,1<<23))
    return "invalid Scene3D camera or trace settings";
  if (!integer(p[BS_CAM_SAMPLE_TICK],0,16777215) || !integer(p[BS_CAM_EDGE_BUDGET],0,1024) ||
      !integer(p[BS_CAM_HISTORY_COUNT],0,PriorLimit+1) ||
      (p[BS_CAM_HISTORY_COUNT] && (!integer(p[BS_CAM_DENOISE_PASSES],1,6) || p[BS_CAM_TEMPORAL_GAMMA]<=0 || p[BS_CAM_TEMPORAL_GAMMA]>8)) ||
      p[BS_CAM_HISTORY_EXTRA]>p[BS_CAM_SAMPLE_TICK] ||
      (p[BS_CAM_HISTORY_EXTRA] && p[BS_CAM_HISTORY_EXTRA]>=p[BS_CAM_HISTORY_COUNT]))
    return "invalid Scene3D temporal settings";
  if (!integer(p[BS_CAM_AIR_BOX_ENABLED],0,1)) return "invalid Scene3D air selection";
  if (p[BS_CAM_AIR_BOX_ENABLED] && (p[BS_CAM_AIR_BOX_HX]<=0 || p[BS_CAM_AIR_BOX_HY]<=0 || p[BS_CAM_AIR_BOX_HZ]<=0 ||
      p[BS_CAM_AIR_BOX_FEATHER]<0 || p[BS_CAM_AIR_BOX_FEATHER]>1))
    return "invalid Scene3D air box";
  if (!integer(p[BS_CAM_PROBE_ITERS],0,4) || (p[BS_CAM_PROBE_ITERS] && (p[BS_CAM_PROBE_SPACING]<=0 ||
      !integer(p[BS_CAM_PROBE_W],2,64) || !integer(p[BS_CAM_PROBE_H],2,64) ||
      !integer(p[BS_CAM_PROBE_D],2,64)))) return "invalid Scene3D probe lattice";
  return NULL;
}
static float v_min3(V a) { return -peak(-a); }
static bool nonnegative(V a) { return v_min3(a)>=0; }
__attribute__((format(printf, 3, 4)))
static bool mat_fail(char *reason, size_t cap, const char *fmt, ...) {
  if (reason && cap > 0) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(reason, cap, fmt, ap);
    va_end(ap);
  }
  return false;
}
bool pt_material_validate(const Material *m, char *reason, size_t cap) {
  float kind=m->finish.w;
  if (!integer(kind,BS_DRAW_KIND_MIN,BS_DRAW_KIND_MAX))
    return mat_fail(reason,cap,"kind=%g out of integer [%d, %d]",kind,BS_DRAW_KIND_MIN,BS_DRAW_KIND_MAX);
  float alpha_bind=pt_alpha_binding(m);
  if (!integer(alpha_bind,0,9*4096-1))
    return mat_fail(reason,cap,"invalid alpha_map binding");
  if (alpha_bind && !(m->optic.w>=0 && m->optic.w<=1))
    return mat_fail(reason,cap,"alpha_cutoff=%g out of [0, 1]",m->optic.w);
  if (!integer(m->close_y.w,0,5))
    return mat_fail(reason,cap,"reflection_set=%g out of integer [0, 5]",m->close_y.w);
  if (kind==BS_DRAW_CRYO) return mat_fail(reason,cap,"Scene3D cryo fields require the Metal backend");
  if (kind==BS_DRAW_MIST) {
    if (m->cone.y!=sat(m->cone.y))
      return mat_fail(reason,cap,"mist folds=%g out of [0, 1]",m->cone.y);
    if (!nonnegative(m->base.xyz))
      return mat_fail(reason,cap,"mist source has negative component (%g)",v_min3(m->base.xyz));
  }
  if (kind==BS_DRAW_OPTICAL_SHELL) {
    if (m->medium.w<=1)
      return mat_fail(reason,cap,"optical_shell ior=%g must be > 1",m->medium.w);
    if (m->cone.x<=0)
      return mat_fail(reason,cap,"optical_shell thickness=%g must be > 0",m->cone.x);
    if (m->lamp.w!=1)
      return mat_fail(reason,cap,"optical_shell transmission=%g must be 1",m->lamp.w);
  }
  bool sss = kind!=BS_DRAW_PLUME && (m->close_z.w>0 || peak(m->media.xyz)>0);
  if (m->close_z.w<0)
    return mat_fail(reason,cap,"subsurface=%g must be >= 0",m->close_z.w);
  if (sss) {
    if (kind!=BS_DRAW_INSTANCE)
      return mat_fail(reason,cap,"subsurface requires ordinary instance (kind=%g)",kind);
    if (m->cone.w==6)
      return mat_fail(reason,cap,"subsurface cannot combine with fiber");
    if (m->medium.w>1 && m->lamp.w>=1)
      return mat_fail(reason,cap,"subsurface cannot combine with full dielectric transmission (ior=%g, transmission=%g)",
          m->medium.w,m->lamp.w);
    if (m->lamp.z>0)
      return mat_fail(reason,cap,"subsurface cannot combine with diffuse_transmission");
    if (m->emit.w>0)
      return mat_fail(reason,cap,"subsurface cannot combine with metallic=%g",m->emit.w);
    if (m->pbr.x>0)
      return mat_fail(reason,cap,"subsurface cannot combine with metallic_roughness_map");
    if (m->pbr.z>0)
      return mat_fail(reason,cap,"subsurface cannot combine with metallic_map");
    if (m->x.w>0)
      return mat_fail(reason,cap,"subsurface cannot combine with wetness=%g",m->x.w);
  }
  if (m->z.w!=sat(m->z.w))
    return mat_fail(reason,cap,"weathering=%g out of [0, 1]",m->z.w);
  if (m->x.w!=sat(m->x.w))
    return mat_fail(reason,cap,"wetness=%g out of [0, 1]",m->x.w);
  if (!nonnegative(m->coat.xyz) || peak(m->coat.xyz)>1)
    return mat_fail(reason,cap,"coat_color=(%g, %g, %g) out of [0, 1]",m->coat.x,m->coat.y,m->coat.z);
  if (m->coat.w<1 || m->coat.w>3)
    return mat_fail(reason,cap,"coat_ior=%g out of [1, 3]",m->coat.w);
  if (m->film.w<1 || m->film.w>3)
    return mat_fail(reason,cap,"base_ior=%g out of [1, 3]",m->film.w);
  if (m->film.x<0 || m->film.x>1e6f)
    return mat_fail(reason,cap,"film_thickness_nm=%g out of [0, 1e6]",m->film.x);
  if (m->film.y<1 || m->film.y>4)
    return mat_fail(reason,cap,"film_ior=%g out of [1, 4]",m->film.y);
  if (m->film.z<0)
    return mat_fail(reason,cap,"film_sigma_nm=%g must be >= 0",m->film.z);
  if (kind==BS_DRAW_INSTANCE) {
    if (!integer(m->origin.w,0,1023))
      return mat_fail(reason,cap,"shadow_group/camera_visible/transparent_shadows tag=%g out of integer [0, 1023]",m->origin.w);
    if (m->lamp.x>1)
      return mat_fail(reason,cap,"print_mix=%g out of [0, 1]",m->lamp.x);
    if (!isfinite(m->lamp.y) || !(m->lamp.y>=0 && m->lamp.y<=1))
      return mat_fail(reason,cap,"transmission_roughness=%g out of [0, 1]",m->lamp.y);
    if (!nonnegative(m->cone.xyz))
      return mat_fail(reason,cap,"print_color has negative component (%g)",v_min3(m->cone.xyz));
    if (!nonnegative(m->fuzz.xyz) || peak(m->fuzz.xyz)>1)
      return mat_fail(reason,cap,"fuzz_color=(%g, %g, %g) out of [0, 1]",m->fuzz.x,m->fuzz.y,m->fuzz.z);
    if (!(m->fuzz.w>=0 && m->fuzz.w<=1))
      return mat_fail(reason,cap,"fuzz_weight=%g out of [0, 1]",m->fuzz.w);
    if (!(m->surface.x>=0 && m->surface.x<=1))
      return mat_fail(reason,cap,"fuzz_roughness=%g out of [0, 1]",m->surface.x);
    if (!(m->surface.y>=0 && m->surface.y<=1))
      return mat_fail(reason,cap,"diffuse_roughness=%g out of [0, 1]",m->surface.y);
    if (!(m->surface.z>=0))
      return mat_fail(reason,cap,"specular_weight=%g must be >= 0",m->surface.z);
    if (!(m->surface.w>=0))
      return mat_fail(reason,cap,"coat_normal_strength=%g must be >= 0",m->surface.w);
    if (!(m->aux_maps.w>=0))
      return mat_fail(reason,cap,"height_scale=%g must be >= 0",m->aux_maps.w);
    if (!nonnegative(m->spec_tint.xyz) || peak(m->spec_tint.xyz)>1)
      return mat_fail(reason,cap,"specular_tint=(%g, %g, %g) out of [0, 1]",m->spec_tint.x,m->spec_tint.y,m->spec_tint.z);
    if (!(m->spec_tint.w>=0 && m->spec_tint.w<=1))
      return mat_fail(reason,cap,"ao_strength=%g out of [0, 1]",m->spec_tint.w);
  }
  if (kind==BS_DRAW_PANE) {
    if (m->medium.w<=1)
      return mat_fail(reason,cap,"pane ior=%g must be > 1",m->medium.w);
    if (m->cone.x<=0)
      return mat_fail(reason,cap,"pane thickness=%g must be > 0",m->cone.x);
    if (!(m->cone.z>=0 && m->cone.z<=.087267f))
      return mat_fail(reason,cap,"pane slope_rms_rad=%g out of [0, 0.087267]",m->cone.z);
  }
  if (kind==BS_DRAW_REGOLITH) {
    if (m->cone.x<=0)
      return mat_fail(reason,cap,"regolith radius=%g must be > 0",m->cone.x);
    if (m->cone.y<0)
      return mat_fail(reason,cap,"regolith max_relief=%g must be >= 0",m->cone.y);
    if (m->lamp.y) {
      if (m->cone.y<=0)
        return mat_fail(reason,cap,"surveyed_regolith max_relief=%g must be > 0 with detail map",m->cone.y);
      if (m->lamp.x<=0 || m->lamp.w<=0)
        return mat_fail(reason,cap,"surveyed_regolith size=(%g, %g) must be > 0",m->lamp.x,m->lamp.w);
      if (m->cone.z<0 || m->cone.w<0)
        return mat_fail(reason,cap,"surveyed_regolith uv=(%g, %g) must be >= 0",m->cone.z,m->cone.w);
      if (m->cone.z+m->lamp.x>1 || m->cone.w+m->lamp.w>1)
        return mat_fail(reason,cap,"surveyed_regolith uv rect exceeds [0, 1] (end=(%g, %g))",m->cone.z+m->lamp.x,m->cone.w+m->lamp.w);
    }
  }
  if (kind==BS_DRAW_STAR) {
    if (m->x.x<=0)
      return mat_fail(reason,cap,"star radius=%g must be > 0",m->x.x);
    if (!nonnegative(m->cone.xyz) || m->cone.w<0)
      return mat_fail(reason,cap,"star corona has negative component (%g)",lo(v_min3(m->cone.xyz),m->cone.w));
  }
  if (kind==BS_DRAW_SPOT && !(m->cone.x>m->cone.y && m->cone.y>0 && m->cone.x<=1))
    return mat_fail(reason,cap,"spot cone cos(inner)=%g, cos(outer)=%g must satisfy 0 < cos(outer) < cos(inner) <= 1",m->cone.x,m->cone.y);
  if (kind==BS_DRAW_POINT_LIGHT) {
    if (!(m->cone.z>0))
      return mat_fail(reason,cap,"point_light softening2=%g must be > 0",m->cone.z);
    if (!(m->lamp.z>=0))
      return mat_fail(reason,cap,"point_light radius=%g must be >= 0",m->lamp.z);
    if (!integer(m->cone.w,0,255))
      return mat_fail(reason,cap,"point_light ignore=%g out of integer [0, 255]",m->cone.w);
    if (m->cone.y>=0 && !(m->cone.y<m->cone.x && m->cone.x<=1))
      return mat_fail(reason,cap,"point_light cone inner_cos=%g, outer_cos=%g must satisfy outer_cos < inner_cos <= 1",m->cone.x,m->cone.y);
  }
  if ((kind==BS_DRAW_SOFTBOX || kind==BS_DRAW_STUDIO_LIGHT ||
       kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK) && !integer(m->cone.w,0,255))
    return mat_fail(reason,cap,"panel_light ignore=%g out of integer [0, 255]",m->cone.w);
  if (kind==BS_DRAW_DIRECTIONAL && !(m->cone.x>0 && m->cone.x<=1))
    return mat_fail(reason,cap,"directional cos(radius)=%g out of (0, 1]",m->cone.x);
  if (!(fabsf(m->optic.x)<=1))
    return mat_fail(reason,cap,"anisotropy=%g out of [-1, 1]",m->optic.x);
  if (m->optic.y!=sat(m->optic.y))
    return mat_fail(reason,cap,"%s=%g out of [0, 1]",kind==BS_DRAW_PLUME ? "plume shutter_s" : "coat_roughness",m->optic.y);
  if (!(m->optic.z>=0 && m->optic.z<=.1f))
    return mat_fail(reason,cap,"dispersion=%g out of [0, 0.1]",m->optic.z);
  if (!(m->optic.w>=0))
    return mat_fail(reason,cap,"%s=%g must be >= 0",
        kind==BS_DRAW_PLUME ? "plume burst" : (kind==BS_DRAW_STAR ? "corona extinction" : "sigma_s"),m->optic.w);
  if (!(fabsf(m->detail.z)<1))
    return mat_fail(reason,cap,"phase_g=%g out of (-1, 1)",m->detail.z);
  if (m->base.w!=sat(m->base.w))
    return mat_fail(reason,cap,"%s=%g out of [0, 1]",
        kind==BS_DRAW_PLUME ? "plume turbulence" : (kind==BS_DRAW_BURST_JET ? "burst_jet taper" : "roughness"),m->base.w);
  if (m->emit.w!=sat(m->emit.w))
    return mat_fail(reason,cap,"metallic=%g out of [0, 1]",m->emit.w);
  if (m->finish.x!=sat(m->finish.x))
    return mat_fail(reason,cap,"clearcoat=%g out of [0, 1]",m->finish.x);
  if (!nonnegative(m->medium.xyz))
    return mat_fail(reason,cap,"%s has negative component (%g)",kind==BS_DRAW_PLUME ? "plume trail" : "sigma_a",v_min3(m->medium.xyz));
  if (!nonnegative(m->emit.xyz))
    return mat_fail(reason,cap,"emission has negative component (%g)",v_min3(m->emit.xyz));
  if (kind==BS_DRAW_PLUME) {
    if (m->detail.x==BS_PLUME_EXCLUDE_BOX)
      return mat_fail(reason,cap,"Scene3D volume exclusion boxes require the Metal backend");
    if (m->scatter.x!=0 || m->scatter.y!=0 || m->scatter.z!=0 || m->scatter.w!=0 ||
        (m->detail.x>0 && (m->fuzz.w!=0 || m->surface.x!=0 || m->surface.y!=0)))
      return mat_fail(reason,cap,"Scene3D plume extended solver/render/curl/droplet fields require the Metal backend");
    if (!finite3(m->media.xyz) || !isfinite(m->media.w) ||
        v_min3(m->media.xyz)<0.f || peak(m->media.xyz)>0.999f ||
        m->media.w<-0.95f || m->media.w>0.95f)
      return mat_fail(reason,cap,"Scene3D plume albedo must be in [0, 0.999] and anisotropy in [-0.95, 0.95]");
    if (m->detail.x>0 && (!finite3(m->fuzz.xyz) || v_min3(m->fuzz.xyz)<0.f || peak(m->fuzz.xyz)>1.f))
      return mat_fail(reason,cap,"Scene3D plume ground_albedo must be in [0, 1]");
  }
  if (kind!=BS_DRAW_PLUME && (!nonnegative(m->media.xyz) || !(m->media.w>=0))) {
    if (!(m->media.w>=0))
      return mat_fail(reason,cap,"thin_thickness=%g must be >= 0",m->media.w);
    return mat_fail(reason,cap,"subsurface_radius has negative component (%g)",v_min3(m->media.xyz));
  }
  if (!nonnegative(m->scatter.xyz))
    return mat_fail(reason,cap,"sigma_s has negative component (%g)",v_min3(m->scatter.xyz));
  if (!(m->lamp.x>=0))
    return mat_fail(reason,cap,"%s=%g must be >= 0",
        kind==BS_DRAW_INSTANCE ? "print_mix" : (kind==BS_DRAW_PANE ? "pane residue optical_depth" : "scatter"),m->lamp.x);
  if (!(m->lamp.w>=0) || !(m->lamp.w<=1 || (kind==BS_DRAW_SPOT && m->lamp.w==2))) {
    if (kind==BS_DRAW_POINT_LIGHT || kind==BS_DRAW_SOFTBOX || kind==BS_DRAW_STUDIO_LIGHT ||
        kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK || kind==BS_DRAW_BOUNCE_CARD)
      return mat_fail(reason,cap,"specular_scale=%g out of [0, 1]",m->lamp.w);
    return mat_fail(reason,cap,kind==BS_DRAW_SPOT ? "spot visibility mode=%g must be in [0, 1] or 2" :
        "transmission=%g out of [0, 1]",m->lamp.w);
  }
  if (m->lamp.z && kind!=BS_DRAW_SPOT && kind!=BS_DRAW_DIRECTIONAL && kind!=BS_DRAW_POINT_LIGHT) {
    if (kind!=BS_DRAW_INSTANCE)
      return mat_fail(reason,cap,"diffuse_transmission=%g requires ordinary instance (kind=%g)",m->lamp.z,kind);
    if (m->lamp.z<0) {
      if (!sss || !bs_sss_random_walk_valid(m->lamp.z))
        return mat_fail(reason,cap,"diffuse_transmission=%g out of [0, 1]",m->lamp.z);
    } else {
      if (m->lamp.z!=sat(m->lamp.z))
        return mat_fail(reason,cap,"diffuse_transmission=%g out of [0, 1]",m->lamp.z);
      if (!(m->medium.w<=1))
        return mat_fail(reason,cap,"diffuse_transmission=%g cannot combine with ior=%g > 1",m->lamp.z,m->medium.w);
    }
  }
  return true;
}

// det(A + tD) is cubic. Check its extrema as well as the endpoints so an
// interpolated singularity cannot be hidden between valid key poses.
static bool invertible(Axes a,Axes b) {
  Axes d={b.x-a.x,b.y-a.y,b.z-a.z};
  double f=dot(a.x,cross(a.y,a.z)), end=dot(b.x,cross(b.y,b.z));
  if (!(fabs(f)>1e-12 && fabs(end)>1e-12 && f*end>0 && isfinite(f+end))) return false;
  double r=dot(d.x,cross(d.y,d.z));
  double p=dot(d.x,cross(a.y,a.z))+dot(a.x,cross(d.y,a.z))+dot(a.x,cross(a.y,d.z));
  double q=end-f-r-p;
  double roots[2];
  int nroots=0;
  if (fabs(r)>1e-18) {
    double disc=q*q-3*r*p;
    if (disc>=0) {
      double t1=(-q-copysign(sqrt(disc),q))/(3*r);
      roots[nroots++]=t1;
      if (fabs(t1)>1e-18) roots[nroots++]=p/(3*r*t1);
      else if (fabs(q)>1e-18) roots[nroots++]=-2*q/(3*r);
    }
  } else if (fabs(q)>1e-18) {
    roots[nroots++]=-p/(2*q);
  }
  for (int i=0;i<nroots;i++) {
    double t=roots[i];
    if (t>0 && t<1) {
      double det=f+t*(p+t*(q+t*r));
      if (!(det*f>0 && fabs(det)>1e-12)) return false;
    }
  }
  return true;
}
const char *pt_prepare(Scene *s,Input in,const Patch *pose,unsigned control) {
  pt_mat_ext_reset(s);
  pt_spheres_reset(s);
  pt_mediums_reset(s);
  const float *p=in.p;
  if (!p || in.np<CameraWords+DrawWords || in.np>UINT32_MAX || !integer(p[BS_CAM_HISTORY_EXTRA],0,PriorLimit) ||
      !all_finite(p,in.np)) return "invalid or non-finite Scene3D exposure packet";
  if (control && ((control&~(White|Wide|Generic)) || p[BS_CAM_HISTORY_COUNT])) return "controls need a spatial Scene3D packet";
  unsigned records=1+(unsigned)p[BS_CAM_HISTORY_EXTRA];
  unsigned stride=in.np/records;
  if (in.np%records || stride<CameraWords+DrawWords || (stride-CameraWords)%DrawWords)
    return "inconsistent Scene3D exposure sizes";
  if (pose && (p[BS_CAM_HISTORY_COUNT] || p[BS_CAM_CLOSE_TAN_HALF_FOV] || p[BS_CAM_HISTORY_EXTRA]))
    return "sampled mesh needs a single spatial pose";
  const char *err=geometry(&s->bank,in,pose);
  if (err) return err;
  if (in.nm>UINT32_MAX || (in.nm && !in.maps)) return "invalid Scene3D image bank";
  if ((err=pt_maps(&s->maps,in.maps,in.nm))) return err;
  for (unsigned age=0;age<records;age++) {
    const float *c=p+age*stride;
    if ((err=pt_camera(c))) return err;
    if (age && (c[BS_CAM_SAMPLE_TICK]!=p[BS_CAM_SAMPLE_TICK]-age || c[BS_CAM_HISTORY_COUNT]<=0 || c[BS_CAM_HISTORY_EXTRA]))
      return "expected consecutive raw Scene3D history";
    if (s->bank.deform && (c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_DI_CANDIDATES]))
      return "shutter meshes require spatial paths without guide reuse";
    bool plume=false,contact=false,fog=false,burst=false;
    unsigned jets=0;
    for (unsigned k=CameraWords;k<stride;k+=DrawWords) {
      const float *q=c+k;
      if (!integer(q[BS_DRAW_MESH_SLOT],0,s->bank.ns/4-1)) return "invalid Scene3D mesh id";
      if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_FOG && (s->bank.spans[4*(unsigned)q[BS_DRAW_MESH_SLOT]+1]&GroomBit)) {
        if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_INSTANCE || q[BS_DRAW_FIRE_SLOT]) return "Scene3D groom requires a non-burning surface";
        if (c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_DI_CANDIDATES] || p[BS_CAM_HISTORY_EXTRA])
          return "grooms require spatial paths without guide reuse";
      }
      if (pose && q[BS_DRAW_MOTION_SLOT]) return "cannot combine sampled and moving poses";
      Material m;
      memcpy(&m,q,sizeof m);
      char why[256];
      if (!pt_material_validate(&m, why, sizeof why)) {
        static _Thread_local char msg[384];
        unsigned obj = (k - CameraWords) / DrawWords;
        snprintf(msg, sizeof msg, "invalid Scene3D material, image or beam (object %u: %s)", obj, why);
        return msg;
      }
      if ((err=pt_bind(s->maps,&m,age==0))) return err;
      if (!m.finish.w && !integer(m.close_x.w,0,4)) return "invalid Scene3D fire material";
      if (!m.finish.w && m.close_x.w==4 && (s->bank.meshes[(unsigned)q[BS_DRAW_MESH_SLOT]].span.count&PaintBit))
        return "Scene3D burning foliage requires unpainted blades";
      if (m.finish.w==BS_DRAW_CONTACT_SHADOWS) {
        if (contact || m.cone.x<=0 || m.cone.y!=sat(m.cone.y)) return "invalid Scene3D contact shadow";
        contact=true;
      }
      if (m.finish.w==BS_DRAW_FOG) {
        if (fog || m.cone.x<0 || m.cone.y<0 || m.cone.w<0 || m.lamp.x<0 ||
            m.lamp.w!=sat(m.lamp.w) || !(fabsf(m.detail.z)<1) || !nonnegative(m.emit.xyz))
          return "invalid Scene3D fog settings";
        fog=true;
      }
      if (m.finish.w==BS_DRAW_BURST_JET) {
        if (++jets>BS_BURST_STREAMS || m.cone.x<=0 || m.cone.y<0 || m.cone.z<=m.cone.y ||
            m.cone.w<=0 || m.cone.w>8 || dot(m.base.xyz,m.base.xyz)<1.e-8f)
          return "invalid Scene3D burst stream, gain, reach or time";
      }
      if (m.finish.w==BS_DRAW_PLUME) {
        burst=m.optic.w>0;
        if (plume) return "Scene3D expects one plume per bounded domain";
        if (m.detail.y!=sat(m.detail.y)) return "invalid Scene3D burst breakup";
        if (m.finish.y!=sat(m.finish.y) || (m.finish.y && sq(m.base.x)+sq(m.base.z)<1.e-8f))
          return "invalid Scene3D vent drop or horizontal launch velocity";
        if (m.detail.w<0 || (m.detail.w && (!m.medium.y || !m.medium.z)))
          return "invalid Scene3D smoke trail duration, radius or extinction";
        if ((!c[BS_CAM_AIR_BOX_ENABLED] && !m.finish.y) || m.x.x<=0 || m.cone.x<=0 || m.cone.z<0 || m.optic.w>9 || m.base.y<=0 ||
            m.detail.x<24 || m.detail.x>176 || m.cone.y+m.optic.y>240 || !integer(m.cone.w,0,65535))
          return "invalid Scene3D plume: need bounded air, positive height, radius and rise, 24-176 cells";
        plume=true;
      }
      Axes oa={m.x.xyz,m.y.xyz,m.z.xyz}, ob={m.close_x.xyz,m.close_y.xyz,m.close_z.xyz};
      if (m.close_origin.w==BS_MOTION_SRT) {
        if (!srt_valid(oa,ob))
          return "Scene3D moving_instance_trs requires orthogonal (shear-free) transforms with matching handedness";
      } else if (!invertible(oa,ob)) {
        return "singular Scene3D transform";
      }
    }
    if (jets && !burst) return "Scene3D streams require a burst plume";
    if (plume) for (unsigned k=CameraWords;k<stride;k+=DrawWords) {
      const float *q=c+k;
      if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_INSTANCE || !q[BS_DRAW_FIRE_SLOT]) continue;
      Span span=s->bank.meshes[(unsigned)q[BS_DRAW_MESH_SLOT]].span;
      if (q[BS_DRAW_MOTION_SLOT] || (span.count&MotionBit)) return "Scene3D fuel and obstacles require fixed geometry";
      if (q[BS_DRAW_FIRE_SLOT]==4 && (span.count%5 || span.length!=12ull*(span.count/5)))
        return "Scene3D foliage needs consecutive Mesh3D.leaf blades";
    }
  }
  if ((err=pt_mat_ext_bind_pending(s->maps))) return err;
  if ((err=pt_spheres_bind_pending(s->maps))) return err;
  if ((err=pt_mediums_bind_pending(s->maps))) return err;
  if (s->bank.grooms && (err=pt_grow_guides(&s->bank,p,stride))) return err;
  float *packet=realloc(s->packet,in.np*4);
  if (!packet) return "cannot stage Scene3D packet";
  pt_retain(s->maps);
  memcpy(packet,p,in.np*4);
  for (unsigned i=0;i<records;i++)
    pt_vent_bounds(packet+i*stride,stride);
  s->packet=packet;
  s->stride=stride;
  s->control=control;
  pt_mat_ext_commit(s);
  pt_spheres_commit(s);
  pt_mediums_commit(s);
  return NULL;
}

static Box box_transform(Box b,Pose p) {
  V h=.5f*(b.max-b.min),c=point(p,.5f*(b.max+b.min));
  V r=h.x*vabs(p.b.x)+h.y*vabs(p.b.y)+h.z*vabs(p.b.z);
  return (Box){c-r,c+r};
}
const char *pt_world(World *w,Scene *s,const float *c) {
  uint32_t count=(s->stride-CameraWords)/DrawWords;
  *w=(World){.bank=&s->bank,.maps=s->maps,.c=c,.count=count};
  // Jitter already integrates a film pixel. Prefilter the remaining
  // stratum (two samples per axis), not another whole film pixel per ray.
  // The angular pitch multiplies forward depth, not slant distance. Keep
  // the old cone as a cap at low spp. Use a conservative fixed bound for
  // opaque/adaptive, independent of the jittered sample and stopping time.
  if (s->maps->used) {
    float floor=c[BS_CAM_SPP];
    if (c[BS_CAM_OPAQUE_SPP]) floor=lo(floor,c[BS_CAM_OPAQUE_SPP]);
    if (c[BS_CAM_ADAPTIVE_ERROR]) floor=lo(floor,c[BS_CAM_MIN_SPP]);
    w->map_pitch=2/sqrtf(floor);
  }
  uint32_t sp_clouds=c==s->packet ? pt_spheres_cloud_count(s->spheres) : 0u;
  w->objects=calloc((size_t)count+sp_clouds,sizeof(Object));
  w->lights=malloc(4ull*count);
  Box *boxes=malloc(count*sizeof(Box));
  if (!w->objects || !w->lights || !boxes) goto oom;
  bool sweep=c[BS_CAM_CLOSE_TAN_HALF_FOV] || s->bank.deform;
  double total=0;
  for (uint32_t j=0;j<count;j++)
    w->stellar|=c[CameraWords+j*DrawWords+BS_DRAW_KIND_SLOT]==BS_DRAW_STAR;
  for (uint32_t j=0;j<count;j++) {
    Object *o=w->objects+j;
    Material *m=&o->m;
    memcpy(m,c+CameraWords+j*DrawWords,sizeof *m);
    int kind=m->finish.w;
    if (s->mat_ext && kind==BS_DRAW_INSTANCE) o->ext=pt_mat_ext_lookup(s->mat_ext,j);
    o->open=(Pose){{m->x.xyz,m->y.xyz,m->z.xyz},m->origin.xyz};
    o->close=(Pose){{m->close_x.xyz,m->close_y.xyz,m->close_z.xyz},m->close_origin.xyz};
    o->moves=m->close_origin.w>0;
    sweep|=o->moves;
    o->dual=dual(o->open.b);
    o->mesh=(uint32_t)m->finish.z;
    bool hidden=kind==BS_DRAW_STUDIO_LIGHT || kind==BS_DRAW_SILK || (kind==BS_DRAW_SPOT && m->lamp.w>0);
    bool field=kind==BS_DRAW_FOG || kind==BS_DRAW_POINT_LIGHT || kind==BS_DRAW_DIRECTIONAL || kind==BS_DRAW_PLUME ||
               kind==BS_DRAW_BURST_JET || kind==BS_DRAW_MIST || kind==BS_DRAW_CONTACT_SHADOWS ||
               (kind==BS_DRAW_SPOT && m->lamp.w==2) ||
               ((kind==BS_DRAW_STUDIO_LIGHT || kind==BS_DRAW_SILK) && m->lamp.w==0);
    if (kind==BS_DRAW_MIST) w->lights[count-1-w->mists++]=j;
    if (kind==BS_DRAW_CONTACT_SHADOWS) { w->contact_range=m->cone.x; w->contact_loss=m->cone.y; }
    if (kind==BS_DRAW_FOG) {
      w->fog0=m->cone;
      w->fog1=(V4){m->emit.x,m->emit.y,m->emit.z,m->lamp.w};
      w->fog_sun_inscatter=m->lamp.x;
      w->fog_anisotropy=m->detail.z;
    }
    if (kind==BS_DRAW_INSTANCE && !((uint32_t)m->origin.w&1u)) hidden=true;
    o->mask=field ? 0 : kind==BS_DRAW_BOUNCE_CARD ? scrim_bit(m) : hidden ? Shadow|Indirect : Primary|Shadow|Indirect;
    bool panel_light=kind==BS_DRAW_SOFTBOX || kind==BS_DRAW_STUDIO_LIGHT ||
                     kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK;
    if (panel_light && m->cone.y>0.f) o->mask&=~(uint32_t)Shadow;
    Box local=node_box(w->bank->meshes[o->mesh].tree.nodes[0]);
    boxes[j]=box_transform(local,o->open);
    if (o->moves) {
      if (m->close_origin.w==BS_MOTION_SRT) {
        for (int k=1;k<BS_MOTION_SRT_KEYS;k++) {
          Box kb=box_transform(local,srt_pose_key(o->open,o->close,(float)k/(float)(BS_MOTION_SRT_KEYS-1)));
          boxes[j]=include(include(boxes[j],kb.min),kb.max);
        }
      } else {
        Box end=box_transform(local,o->close);
        boxes[j]=include(include(boxes[j],end.min),end.max);
      }
    }
    if (kind==BS_DRAW_REGOLITH && m->medium.w<=1) w->orbit=o;
    if (kind==BS_DRAW_PLUME) w->pilot=m;
    w->alpha|=pt_alpha_binding(m)!=0.f;
    w->holdout|=pt_is_holdout(m);
    w->glass|=m->medium.w>1;
    if (o->ext && o->ext->dielectric_priority>0u) {
      w->nested_prio=true;
      if (m->medium.w==1.f && m->media.w==0.f) w->glass=true;
    }
    w->panes|=kind==BS_DRAW_PANE || kind==BS_DRAW_OPTICAL_SHELL ||
              (kind==BS_DRAW_INSTANCE && ((uint32_t)m->origin.w&BS_DRAW_TRANSPARENT_SHADOWS_BIT)) ||
              (o->ext && (o->ext->sheer&BS_MAT_EXT_SHEER_COVER_MASK)!=0u);
    w->dispersion|=m->optic.z>0;
    if (kind>0 && peak(m->emit.xyz)>0) {
      o->area=norm(cross(m->x.xyz,m->y.xyz))*(kind==BS_DRAW_STAR ? PI : 1);
      float pmf=(float)sqrt((double)o->area*peak(m->emit.xyz));
      if (kind==BS_DRAW_SPOT) {
        float omega=2.f*(1.f-m->cone.y);
        if ((m->cone.z>0.f || m->cone.w>0.f) && m->cone.y>0.f) {
          float r=sqrtf(hi(0.f,1.f-m->cone.y*m->cone.y))/m->cone.y;
          float dx=m->cone.z>0.f ? lo(m->cone.z,r) : r;
          float dy=m->cone.w>0.f ? lo(m->cone.w,r) : r;
          float rect=(4.f/PI)*atanf((dx*dy)/sqrtf(1.f+dx*dx+dy*dy));
          omega=lo(omega,rect);
        }
        pmf*=sqrtf(hi(.0001f,omega));
      }
      if (kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK) pmf*=0.5f;
      if (pmf>0 && w->stellar && kind!=BS_DRAW_DIRECTIONAL)
        pmf/=hi(sqrtf(o->area),norm(m->origin.xyz-load3(c+BS_CAM_TARGET_X)));
      if (pmf>0 && isfinite(pmf)) {
        o->pmf=pmf;
        total+=pmf;
        w->lights[w->light_count++]=j;
      }
    }
  }
  if (sp_clouds) pt_spheres_attach(w,s,&sweep);
  if (!w->nested_prio && w->glass) {
    uint32_t solid_diel=0;
    for (uint32_t j=0;j<count+sp_clouds;j++) {
      const Object *o=w->objects+j;
      if (o->mask && o->m.finish.w!=BS_DRAW_PANE && o->m.medium.w>1.f && o->m.media.w==0.f && ++solid_diel>=2u) {
        w->nested_prio=true;
        break;
      }
    }
  }
  if (s->mat_ext || s->mediums) {
    const char *merr=pt_mediums_attach(w,s);
    if (merr) { free(boxes); return merr; }
  }
  if (w->glass && c[BS_CAM_OPAQUE_SPP] && c[BS_CAM_OPAQUE_SPP]<c[BS_CAM_SPP] && !c[BS_CAM_HISTORY_COUNT])
    w->pilots=sweep ? 2 : 1;
  if (!w->stellar || sp_clouds || w->mediums || w->alpha || w->holdout || count!=w->light_count+1 || c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_OPAQUE_SPP] ||
      c[BS_CAM_ADAPTIVE_ERROR] || c[BS_CAM_DENOISE_PASSES] || c[BS_CAM_BOUNCES]!=1 ||
      c[BS_CAM_AIR_SIGMA_S] || c[BS_CAM_AIR_SIGMA_A] || c[BS_CAM_PHOTONS] || c[BS_CAM_FIREFLY_LIMIT])
    w->orbit=NULL;
  if (w->pilot) {
    const char *err=pt_ignite(s,w);
    if (err) { free(boxes); return err; }
    for (unsigned j=0;j<count;j++) if (w->objects[j].canopy) {
      const Object *o=w->objects+j;
      boxes[j]=box_transform(node_box(o->canopy->tree.nodes[0]),o->open);
    }
  }
  if (!pt_build(&w->tree,boxes,count)) goto oom;
  free(boxes);
  if (total>0 && !w->stellar && w->light_count>1) {
    unsigned sun=w->light_count,n_sun=0;
    bool has_dir=false;
    for (unsigned j=0;j<w->light_count;j++) {
      const Object *o=w->objects+w->lights[j];
      if (o->m.finish.w==BS_DRAW_DIRECTIONAL && o->pmf>0) {
        has_dir=true;
        if (o->m.cone.x>0.9995f) { sun=j; n_sun++; }
      }
    }
    // Put finite emitters in the same sqrt(irradiance) units as a directional
    // light so a large, dim, distant panel does not starve the sun (unbiased).
    if (has_dir) {
      V target=load3(c+BS_CAM_TARGET_X);
      double scaled=0;
      for (unsigned j=0;j<w->light_count;j++) {
        Object *o=w->objects+w->lights[j];
        if (o->m.finish.w!=BS_DRAW_DIRECTIONAL) {
          float dist=hi(1.e-6f,hi(sqrtf(o->area),norm(o->m.origin.xyz-target)));
          o->pmf/=dist;
        }
        scaled+=o->pmf;
      }
      total=scaled;
    }
    // Keep a single small directional sun from being starved by intense local
    // lights (matches MetalRT; unbiased because sampling and MIS read o->pmf).
    if (n_sun==1 && total>0) {
      Object *so=w->objects+w->lights[sun];
      double rest=total-so->pmf,floor_w=rest*(0.35/0.65);
      if (rest>0 && so->pmf<floor_w) {
        so->pmf=(float)floor_w;
        total=rest+so->pmf;
      }
    }
  }
  if (total>0) {
    float sum=0;
    for (unsigned j=0;j<w->light_count;j++) {
      Object *o=w->objects+w->lights[j];
      o->pmf=(float)(o->pmf/total);
      sum+=o->pmf;
      o->cdf=j+1==w->light_count ? 1 : sum;
    }
  } else {
    w->light_count=0;
  }
  const char *err=pt_dome(w);
  return err ? err : pt_light_tree(w);
oom:
  free(boxes); return "cannot build Scene3D instance hierarchy";
}
void pt_release(World *w) {
  if (w->pilot && w->objects) for (unsigned j=0;j<w->count;j++) {
    Mesh *m=w->objects[j].canopy;
    if (m) {
      pt_free_tree(&m->tree);
      free(m->posed);
      free(m);
    }
  }
  pt_free_tree(&w->tree);
  free(w->null_vols);
  free(w->light_tree);
  free(w->cache);
  free(w->lights);
  free(w->objects);
}
