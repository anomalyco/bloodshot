// Material and transform validation helpers for Scene3D staging.
// Included solely by src/linux/trace/scene.c (mirrors src/mac/pathtrace_material_mac.m).
#pragma once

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
  if (kind==BS_DRAW_PLUME && m->detail.x==BS_PLUME_EXT)
    return mat_fail(reason,cap,"Scene3D plume extended shape/look fields require the Metal backend");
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
    if (m->lamp.z==BS_SSS_RW_DT_CONFLICT)
      return mat_fail(reason,cap,"subsurface_random_walk cannot combine with diffuse_transmission");
    if (m->emit.w>=1.f && !(m->pbr.x>0) && !(m->pbr.z>0))
      return mat_fail(reason,cap,"subsurface cannot combine with metallic=%g",m->emit.w);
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
    float base_tag=m->origin.w>=(float)BS_DRAW_CAMERA_ONLY_BIT ? m->origin.w-(float)BS_DRAW_CAMERA_ONLY_BIT : m->origin.w;
    if (!integer(base_tag,0,BS_DRAW_ORIGIN_TAG_MAX))
      return mat_fail(reason,cap,"shadow_group/camera_visible/transparent_shadows/light_group/camera_only tag=%g out of integer [0, 8191] (plus optional camera_only bit 262144; light_group must be 0..7)",m->origin.w);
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
  if (bs_draw_supports_ignore(kind) && (!integer(m->fuzz.x,0,65535) || !integer(m->fuzz.y,0,65535)))
    return mat_fail(reason,cap,"light ignore_mask=(%g, %g) out of integer [0, 65535]",m->fuzz.x,m->fuzz.y);
  if ((kind>0 || kind==BS_DRAW_BOUNCE_CARD) && !integer(m->origin.w,0,BS_DRAW_ORIGIN_TAG_MAX))
    return mat_fail(reason,cap,"light_group tag=%g out of integer [0, 8191] (light_group must be 0..7)",m->origin.w);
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
        (m->detail.x>0 && (m->fuzz.w!=0 || m->surface.x!=0 || m->surface.y!=0 || m->surface.z!=0 || m->surface.w!=0 ||
            m->aux_maps.x!=0 || m->aux_maps.y!=0 || m->aux_maps.z!=0 || m->aux_maps.w!=0 ||
            m->spec_tint.x!=0 || m->spec_tint.y!=0 || m->spec_tint.z!=0 || m->spec_tint.w!=0)))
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

static double det3_d(const double x[3],const double y[3],const double z[3]) {
  return x[0]*(y[1]*z[2]-y[2]*z[1])+x[1]*(y[2]*z[0]-y[0]*z[2])+x[2]*(y[0]*z[1]-y[1]*z[0]);
}

// det(A + tD) is cubic. Evaluate coefficients in double (matching MetalRT) and
// check its extrema as well as the endpoints so float rounding cannot hide a
// mid-shutter singularity between valid key poses.
static bool invertible(Axes a,Axes b) {
  const double ax[3]={a.x.x,a.x.y,a.x.z}, ay[3]={a.y.x,a.y.y,a.y.z}, az[3]={a.z.x,a.z.y,a.z.z};
  const double bx[3]={b.x.x,b.x.y,b.x.z}, by[3]={b.y.x,b.y.y,b.y.z}, bz[3]={b.z.x,b.z.y,b.z.z};
  const double dx[3]={bx[0]-ax[0],bx[1]-ax[1],bx[2]-ax[2]};
  const double dy[3]={by[0]-ay[0],by[1]-ay[1],by[2]-ay[2]};
  const double dz[3]={bz[0]-az[0],bz[1]-az[1],bz[2]-az[2]};
  double f=det3_d(ax,ay,az), end=det3_d(bx,by,bz);
  if (!(fabs(f)>1e-12 && fabs(end)>1e-12 && f*end>0 && isfinite(f+end))) return false;
  double r=det3_d(dx,dy,dz);
  double p=det3_d(dx,ay,az)+det3_d(ax,dy,az)+det3_d(ax,ay,dz);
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
