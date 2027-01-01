// Private analytic ray-sphere/ellipsoid BVH traversal and equirectangular PBR
// surface evaluation, included solely by src/linux/trace/spheres.c.
#pragma once

static inline uint32_t sp_find_cloud(const PtSphereCloud *clouds, uint32_t n, uint32_t prim) {
  if (n <= 1u) return 0u;
  uint32_t l = 0u, r = n - 1u;
  while (l < r) {
    const uint32_t mid = (l + r + 1u) >> 1;
    if (clouds[mid].first <= prim) l = mid;
    else r = mid - 1u;
  }
  return l;
}

// Precision-safe Hearn-Baker / RT Gems I Ch. 7 ray-sphere intersection.
static inline bool sp_intersect_roots(V origin, V dir, V center, float radius,
                                      float min_t, float max_t, float *out_t) {
  const V f = origin - center;
  const float a = dot(dir, dir);
  if (a <= 0.f) return false;
  const float inv_a = 1.f / a;
  const float b = -dot(f, dir);
  const V qc = f + (b * inv_a) * dir;
  const float r2 = radius * radius;
  const float disc = r2 - dot(qc, qc);
  if (disc < 0.f) return false;
  const float c = dot(f, f) - r2;
  const float q = b + copysignf(sqrtf(a * disc), b);
  float t0, t1;
  if (q == 0.f) {
    const float rt = sqrtf(hi(0.f, disc * inv_a));
    t0 = -rt;
    t1 = rt;
  } else {
    t0 = c / q;
    t1 = q * inv_a;
  }
  if (t0 > t1) { const float tmp = t0; t0 = t1; t1 = tmp; }
  if (t0 > min_t && t0 <= max_t) { *out_t = t0; return true; }
  if (t1 > min_t && t1 <= max_t) { *out_t = t1; return true; }
  return false;
}

static inline bool sp_intersect_ext(V origin, V dir, V4 pr, V4 e0, V axis, float time,
                                    float min_t, float max_t, float *out_t) {
  const V center = pr.xyz + e0.xyz * (time - 0.5f);
  const float k = e0.w;
  if (k == 1.f) return sp_intersect_roots(origin, dir, center, pr.w, min_t, max_t, out_t);
  // Map x -> x + (1/k - 1) * dot(x, axis) * axis so the spheroid becomes a
  // sphere of radius pr.w while preserving world-space ray parameter t.
  const float s = (1.f / k) - 1.f;
  const V f = origin - center;
  const V fs = f + (s * dot(f, axis)) * axis;
  const V ds = dir + (s * dot(dir, axis)) * axis;
  return sp_intersect_roots(fs, ds, rgb(0.f), pr.w, min_t, max_t, out_t);
}

static inline float sp_slab_entry(V o, V inv, float start, const Node *n, float end) {
  const V a = (load3(n->x) - o) * inv, b = (load3(n->y) - o) * inv;
  const float tnear = hi(start, peak(vmin(a, b)));
  const float tfar = lo(end, -peak(-vmax(a, b)));
  return tnear <= tfar ? tnear : INFINITY;
}

void pt_spheres_hit(const PtSpheres *sp, uint32_t obj_base, Ray r, float time,
                    uint32_t mask, float start, Hit *h, bool any) {
  if (!sp || !sp->tree.used || !sp->tree.nodes || !(sp->union_mask & mask) || h->t <= start)
    return;
  const V inv = 1.f / ((vabs(r.d) > 1.e-30f) ? r.d : rgb(1.e-30f));
  const Tree *tree = &sp->tree;
  const float root = sp_slab_entry(r.o, inv, start, tree->nodes, h->t);
  if (!(root <= h->t)) return;
  struct { unsigned node; float t; } stack[TreeDepth + 1];
  unsigned top = 1u;
  stack[0].node = 0u;
  stack[0].t = root;
  const bool mixed = sp->mixed_mask;
  const bool has_ext = sp->has_ext;
  while (top) {
    --top;
    const unsigned ni = stack[top].node;
    if (stack[top].t > h->t) continue;
    const Node *n = tree->nodes + ni;
    if (!n->count) {
      unsigned i = n->start;
      float a = sp_slab_entry(r.o, inv, start, tree->nodes + i, h->t);
      float b = sp_slab_entry(r.o, inv, start, tree->nodes + i + 1u, h->t);
      if (a < b) { const float tmp = a; a = b; b = tmp; ++i; }
      if (a <= h->t) { stack[top].node = i; stack[top].t = a; ++top; }
      if (b <= h->t) { stack[top].node = i + (i & 1u ? 1u : (unsigned)-1); stack[top].t = b; ++top; }
      continue;
    }
    for (unsigned j = 0; j < n->count; ++j) {
      const uint32_t prim = tree->order[n->start + j];
      uint32_t ci = 0u;
      if (mixed) {
        ci = sp_find_cloud(sp->clouds, sp->cloud_count, prim);
        if (!(sp->clouds[ci].mask & mask)) continue;
      }
      const V4 pr = sp->pos_r[prim];
      if (!(pr.w > 0.f)) continue;
      float t = 0.f;
      const bool hit = has_ext
          ? sp_intersect_ext(r.o, r.d, pr, sp->ext0[prim], sp->ext1[prim].xyz, time, start, h->t, &t)
          : sp_intersect_roots(r.o, r.d, pr.xyz, pr.w, start, h->t, &t);
      if (!hit) continue;
      if (!mixed) ci = sp_find_cloud(sp->clouds, sp->cloud_count, prim);
      const uint32_t id = obj_base + ci;
      if (t == h->t && (id > h->id || (id == h->id && prim >= h->tri))) continue;
      *h = (Hit){t, 0.f, 0.f, id, prim};
      if (any) return;
    }
  }
}

static inline V sp_outward_normal(V center, V pos, V fallback) {
  const V dp = pos - center;
  const float l2 = dot(dp, dp);
  return l2 > 0.f ? dp / sqrtf(l2) : fallback;
}

static inline V sp_hit_frame(const PtSpheres *sp, uint32_t prim, float time,
                             V fallback, V *pos, V *unit_p) {
  const V4 pr = sp->pos_r[prim];
  if (!sp->has_ext) {
    const V n = sp_outward_normal(pr.xyz, *pos, fallback);
    *pos = pr.xyz + n * pr.w;
    if (unit_p) *unit_p = n;
    return n;
  }
  const V4 e0 = sp->ext0[prim];
  const V center = pr.xyz + e0.xyz * (time - 0.5f);
  const float k = e0.w;
  if (k == 1.f) {
    const V n = sp_outward_normal(center, *pos, fallback);
    *pos = center + n * pr.w;
    if (unit_p) *unit_p = n;
    return n;
  }
  const V u = sp->ext1[prim].xyz;
  const float inv_k = 1.f / k;
  const V dp = *pos - center;
  const float dp_u = dot(dp, u);
  const V q = (dp - dp_u * u) + (dp_u * inv_k) * u;
  const float ql2 = dot(q, q);
  const V qn = ql2 > 0.f ? q / sqrtf(ql2) : fallback;
  const float qn_u = dot(qn, u);
  const V qn_perp = qn - qn_u * u;
  *pos = center + pr.w * (qn_perp + (qn_u * k) * u);
  if (unit_p) *unit_p = qn;
  const V ng = qn_perp + (qn_u * inv_k) * u;
  const float nl2 = dot(ng, ng);
  return nl2 > 0.f ? ng / sqrtf(nl2) : fallback;
}

V pt_sphere_hit_frame(const PtSpheres *sp, uint32_t prim, float time, V fallback, V *pos) {
  return sp_hit_frame(sp, prim, time, fallback, pos, NULL);
}

static inline V sp_tint(const PtSpheres *sp, uint32_t prim) {
  if (!sp->has_ext) return rgb(1.f);
  const uint32_t bits = sp->tint[prim];
  if (bits == 0xFFFFFFFFu) return rgb(1.f);
  return v3((float)(bits & 0xFFu),
            (float)((bits >> 8u) & 0xFFu),
            (float)((bits >> 16u) & 0xFFu)) * (1.f / 255.f);
}
V pt_sphere_tint(const PtSpheres *sp, uint32_t prim) { return sp_tint(sp, prim); }

static inline V sp_quat_rot(V4 q, V v) {
  const V t = 2.f * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

static inline Axes sp_reframe(Axes f, V n) {
  V t = f.x - n * dot(f.x, n);
  t = dot(t, t) > 1.e-16f ? unit(t) : basis(n).x;
  const V b = cross(n, t);
  return (Axes){t, b * copysignf(1.f, dot(b, f.y)), n};
}

Surface pt_sphere_surface(const World *w, Hit h, Ray r, float time,
                          float width, Axes frame, bool raster) {
  const PtSpheres *sp = w->spheres;
  const Object *o = w->objects + h.id;
  const Material *m = &o->m;
  const V view = -r.d;
  V pos = r.o + r.d * h.t;
  V unit_p;
  const V out_n = sp_hit_frame(sp, h.tri, time, view, &pos, &unit_p);
  const bool front = dot(out_n, view) >= 0.f;
  const V n = front ? out_n : -out_n;
  const V tint = sp_tint(sp, h.tri);
  const V local = project(o->dual, pos - o->open.o);
  const BsMatExt *ext = o->ext;
  const uint32_t ext_bits = ext ? ext->present_bits : 0u;
  const bool has_ext_uv = ext && (ext_bits != 0u || ext->weave_warp != 0u);
  const bool has_weather = ext &&
      (ext->weather_flags & (BS_WEATHER_MOTTLE | BS_WEATHER_TOP | BS_WEATHER_GRIME)) != 0u;
  const bool keep_ext = ext_bits != 0u || (ext && (ext->sheer || ext->fiber_tt || ext->diffuse_trans_color));
  const bool any_map = m->maps.x > 0.f || m->maps.y > 0.f || m->maps.z > 0.f ||
                       m->pbr.x > 0.f || m->pbr.y > 0.f || m->pbr.z > 0.f ||
                       m->scatter.w > 0.f || m->aux_maps.x > 0.f || m->aux_maps.y > 0.f;
  if (!sp->has_rot && !any_map && !has_ext_uv && !has_weather) {
    const Axes f = basis(n);
    return (Surface){
      f, f, pos, local, n, clip(m->base.xyz * tint), m->emit.xyz * tint,
      sat(m->base.w), sat(m->optic.y), 0.f, m->emit.w, sat(m->x.w), 1.f,
      width, front, n, {1.f, 0.f}, {0.f, 0.f}, 0.f, 0.f, 0.f, rgb(1.f),
      m->finish.x, keep_ext ? w->maps : NULL, keep_ext ? ext : NULL, {0}, 0.f
    };
  }

  // Map the un-stretched unit-sphere point (identical to out_n when stretch == 1)
  // into cloud-local space, then sphere-local via conj(q), matching Mesh3D.sphere
  // UVs while keeping the geometric normal for shading and triplanar weights.
  const bool stretched = sp->has_ext && sp->ext0[h.tri].w != 1.f;
  const float inv_scale = 1.f / sqrtf(hi(dot(m->x.xyz, m->x.xyz), 1.e-12f));
  const V ux = m->x.xyz * inv_scale, uy = m->y.xyz * inv_scale, uz = m->z.xyz * inv_scale;
  const V p_cloud = v3(dot(ux, unit_p), dot(uy, unit_p), dot(uz, unit_p));
  const V4 q = sp->has_rot ? sp->rot[h.tri] : (V4){0.f, 0.f, 0.f, 1.f};
  const V pl = sp->has_rot ? sp_quat_rot((V4){-q.x, -q.y, -q.z, q.w}, p_cloud) : p_cloud;

  // Equirectangular frame matching Mesh3D.sphere (lathe): x = cos(a), z = -sin(a),
  // u = a / (2*pi) (+X -> 0, -Z -> 0.25, -X -> 0.5, +Z -> 0.75), v = 1 - acos(y) / pi.
  const float r2 = pl.x * pl.x + pl.z * pl.z;
  const float sin_theta = sqrtf(r2);
  const V t_local = r2 > 1.e-12f ? v3(pl.z, 0.f, -pl.x) * (1.f / sin_theta) : v3(1.f, 0.f, 0.f);
  const V b_local = cross(pl, t_local);
  const V t_cloud = sp->has_rot ? sp_quat_rot(q, t_local) : t_local;
  const V b_cloud = sp->has_rot ? sp_quat_rot(q, b_local) : b_local;
  const V tu = ux * t_cloud.x + uy * t_cloud.y + uz * t_cloud.z;
  const V bu = ux * b_cloud.x + uy * b_cloud.y + uz * b_cloud.z;
  V tw = tu, bw = bu;
  if (stretched) {
    const V axis = sp->ext1[h.tri].xyz;
    const float k = sp->ext0[h.tri].w;
    const float ta = dot(tw, axis), ba = dot(bw, axis);
    tw = (tw - ta * axis) + (ta * k) * axis;
    bw = (bw - ba * axis) + (ba * k) * axis;
  }
  tw -= n * dot(tw, n);
  const float tl2 = dot(tw, tw);
  tw = tl2 > 1.e-16f ? tw / sqrtf(tl2) : basis(n).x;
  V b = cross(n, tw);
  if (dot(b, bw) < 0.f) b = -b;
  Axes f = {tw, b, n};
  Axes coat_frame = f;

  V base = m->base.xyz * tint;
  float rough = m->base.w;
  float coat_rough = m->optic.y;
  float metallic = m->emit.w;
  V emission = m->emit.xyz * tint;
  float ao = 1.f;
  float eff_coat = m->finish.x;
  float eff_norm = m->detail.y, eff_coat_norm = m->surface.w;
  float eff_ao = sat(m->spec_tint.w);
  float weft = 0.f, weft_share = 0.f, weft_rough = 0.f;
  V delta = rgb(0.f);
  V2 tissue = {1.f, 0.f};
  PtMaskCoord mc = {0};

  if (any_map || has_ext_uv) {
    float u = 0.f;
    if (r2 > 1.e-12f) {
      const float phi = atan2f(-pl.z, pl.x);
      u = phi * (0.5f / PI) + (phi < 0.f ? 1.f : 0.f);
    }
    const float v = 1.f - acosf(bound(pl.y, -1.f, 1.f)) * (1.f / PI);
    float map_width = width;
    if (raster && w->map_pitch) map_width *= lo(1.f, w->map_pitch * hi(0.f, dot(r.d, frame.z)));
    const V fdx = frame.x * map_width, fdy = frame.y * map_width;
    const float inv_ndv = 1.f / hi(dot(n, view), 0.1f);
    V dpx = fdx - view * (dot(fdx, n) * inv_ndv);
    V dpy = fdy - view * (dot(fdy, n) * inv_ndv);
    V dt = tw, db = b;
    if (stretched) {
      const V axis = sp->ext1[h.tri].xyz;
      const float inv_k = 1.f / sp->ext0[h.tri].w;
      const float xa = dot(dpx, axis), ya = dot(dpy, axis);
      dpx = (dpx - xa * axis) + (xa * inv_k) * axis;
      dpy = (dpy - ya * axis) + (ya * inv_k) * axis;
      dt = tu;
      db = bu;
    }
    const float inv_r = 1.f / hi(sp->pos_r[h.tri].w, 1.e-6f);
    const float du_scale = inv_r / (TAU * hi(sin_theta, 0.02f));
    const float dv_scale = inv_r * (1.f / PI);
    const float sc = m->maps.w;
    const V2 uv = {bound(u * sc, -1.e30f, 1.e30f), bound(1.f - v * sc, -1.e30f, 1.e30f)};
    const V2 dx = {bound(sc * dot(dpx, dt) * du_scale, -1.e4f, 1.e4f),
                   bound(-sc * dot(dpx, db) * dv_scale, -1.e4f, 1.e4f)};
    const V2 dy = {bound(sc * dot(dpy, dt) * du_scale, -1.e4f, 1.e4f),
                   bound(-sc * dot(dpy, db) * dv_scale, -1.e4f, 1.e4f)};
    if (has_ext_uv) {
      V nl = pl;
      if (stretched) {
        const V n_cloud = v3(dot(ux, out_n), dot(uy, out_n), dot(uz, out_n));
        nl = sp->has_rot ? sp_quat_rot((V4){-q.x, -q.y, -q.z, q.w}, n_cloud) : n_cloud;
      }
      mc = (PtMaskCoord){uv, dx, dy, local, nl, width * inv_scale, sc};
      if (ext_bits & (1u << BS_MAT_EXT_CLEARCOAT))
        eff_coat = sat(pt_mask_apply1(w->maps, ext->slots[BS_MAT_EXT_CLEARCOAT], eff_coat, mc));
      if (ext->weave_warp) {
        const V4 wf = pt_unpack_unorm4x8(ext->weft_finish);
        const float cover = sat(pt_mask_sample1(w->maps, ext->weave_warp, mc));
        if (cover <= 1.e-5f) {
          base *= wf.xyz; rough = wf.w; weft = -hi(ext->weft_anisotropy, 1.e-6f);
        } else if (cover < 1.f - 1.e-5f) {
          base *= mix(wf.xyz, rgb(1.f), cover);
          weft = -hi(ext->weft_anisotropy, 1.e-6f);
          weft_share = 1.f - cover;
          weft_rough = wf.w;
        }
      }
      if (ext_bits & (1u << BS_MAT_EXT_AO_STRENGTH))
        eff_ao = sat(pt_mask_apply1(w->maps, ext->slots[BS_MAT_EXT_AO_STRENGTH], eff_ao, mc));
      if (ext_bits & (1u << BS_MAT_EXT_NORMAL_STRENGTH))
        eff_norm = hi(0.f, pt_mask_apply1(w->maps, ext->slots[BS_MAT_EXT_NORMAL_STRENGTH], eff_norm, mc));
      if (ext_bits & (1u << BS_MAT_EXT_COAT_NORMAL_STRENGTH))
        eff_coat_norm = hi(0.f, pt_mask_apply1(w->maps, ext->slots[BS_MAT_EXT_COAT_NORMAL_STRENGTH], eff_coat_norm, mc));
    }

    if (any_map) {
      if (m->maps.x > 0.f) base *= pt_tex(w->maps, m->maps.x, true, uv, dx, dy);
      if (m->maps.z > 0.f) {
        const V fm = pt_tex(w->maps, m->maps.z, false, uv, dx, dy);
        rough *= fm.x;
        if (weft_share > 0.f) weft_rough *= fm.x;
        tissue = fm.yz;
      }
      float orm_ao = 0.f;
      if (m->pbr.x > 0.f) {
        const V orm = pt_tex(w->maps, m->pbr.x, false, uv, dx, dy);
        orm_ao = orm.x;
        rough *= orm.y;
        if (weft_share > 0.f) weft_rough *= orm.y;
        metallic *= orm.z;
      }
      if (m->pbr.y > 0.f) emission *= pt_tex(w->maps, m->pbr.y, true, uv, dx, dy);
      if (m->pbr.z > 0.f) metallic *= pt_tex(w->maps, m->pbr.z, false, uv, dx, dy).x;
      if (m->aux_maps.x > 0.f) coat_rough *= pt_tex(w->maps, m->aux_maps.x, false, uv, dx, dy).x;
      if (m->aux_maps.y > 0.f) {
        const float ao_tex = m->aux_maps.y == m->pbr.x ? orm_ao
            : pt_tex(w->maps, m->aux_maps.y, false, uv, dx, dy).x;
        ao = lerp(1.f, sat(ao_tex), eff_ao);
      }

      const float flip_y = copysignf(1.f, m->pbr.w);
      if (m->maps.y > 0.f) {
        V nm = pt_tex(w->maps, m->maps.y, false, uv, dx, dy) * 2.f - 1.f;
        const float nlen = norm(nm);
        nm.y *= flip_y;
        delta = (f.x * nm.x + f.y * nm.y) * (eff_norm / hi(0.1f, nm.z));
        if (nlen > 0.05f && nlen < 0.999f) {
          const float k = lo(eff_norm, 1.5f);
          const float var = ((1.f - nlen) / nlen) * k * k;
          rough = sqrtf(sat(rough * rough + var));
          if (weft_share > 0.f) weft_rough = sqrtf(sat(weft_rough * weft_rough + var));
          if (!(m->scatter.w > 0.f)) coat_rough = sqrtf(sat(coat_rough * coat_rough + var));
        }
      }
      if (m->scatter.w > 0.f) {
        V cn = pt_tex(w->maps, m->scatter.w, false, uv, dx, dy) * 2.f - 1.f;
        const float cnlen = norm(cn);
        cn.y *= flip_y;
        V cd = (f.x * cn.x + f.y * cn.y) * (eff_coat_norm / hi(0.1f, cn.z));
        if (cnlen > 0.05f && cnlen < 0.999f) {
          const float ck = lo(eff_coat_norm, 1.5f);
          coat_rough = sqrtf(sat(coat_rough * coat_rough + ((1.f - cnlen) / cnlen) * ck * ck));
        }
        const float cs = dot(cd, view);
        if (cs < 0.f) cd *= lo(1.f, 0.8f * dot(n, view) / (-cs));
        coat_frame = sp_reframe(f, unit(n + cd));
      }
    }
    if (ext_bits & (1u << BS_MAT_EXT_SUBSURFACE))
      tissue = (V2){sat(pt_mask_sample1(w->maps, ext->slots[BS_MAT_EXT_SUBSURFACE], mc)), 0.f};
  }

  const bool keep = keep_ext || weft_share > 0.f;
  Surface s = {
    f, coat_frame, pos, local, n, base, emission,
    rough, coat_rough, 0.f, metallic, sat(m->x.w), ao,
    width, front, n, tissue, {0.f, 0.f}, weft, weft_share, weft_rough, rgb(1.f),
    eff_coat, keep ? w->maps : NULL, keep ? ext : NULL, mc, 0.f
  };
  if (has_weather) {
    const float weave_pre = s.rough;
    pt_apply_weather(ext, pos, n, width, &s, &delta);
    if (s.weft_share > 0.f) s.weft_rough = sat(s.weft_rough + (s.rough - weave_pre));
  }
  if (any_map || has_weather) {
    const float slope = dot(delta, view);
    if (slope < 0.f) delta *= lo(1.f, 0.8f * dot(n, view) / (-slope));
    if (dot(delta, delta) > 0.f) f = sp_reframe(f, unit(n + delta));
    if (!(m->scatter.w > 0.f)) coat_frame = f;
    s.frame = f;
    s.coat_frame = coat_frame;
  }
  s.base = clip(s.base);
  s.rough = sat(s.rough);
  s.coat_rough = sat(s.coat_rough);
  s.metal = sat(s.metal);
  return s;
}
