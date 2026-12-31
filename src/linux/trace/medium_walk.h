// Null-scattering transport (8^3 brick DDA, delta tracking, ratio tracking,
// dual-lobe Henyey-Greenstein phase, and NEE) for heterogeneous Medium3D.
// Included solely by src/linux/trace/medium.c.
#pragma once

static inline bool null_box_span(const Object *o, V bmin, V bmax, V origin, V dir,
                                 float time, float t_min, float t_max,
                                 float *out0, float *out1) {
  V lo_p, ld;
  hetero_to_local_ray(o, time, origin, dir, &lo_p, &ld);
  float enter = t_min, exit_t = t_max;
  for (int a = 0; a < 3; ++a) {
    if (fabsf(ld[a]) < 1.e-12f) {
      if (lo_p[a] <= bmin[a] || lo_p[a] >= bmax[a]) return false;
      continue;
    }
    const float inv = 1.f / ld[a];
    const float ta = (bmin[a] - lo_p[a]) * inv, tb = (bmax[a] - lo_p[a]) * inv;
    enter = hi(enter, lo(ta, tb));
    exit_t = lo(exit_t, hi(ta, tb));
  }
  if (!(exit_t > enter)) return false;
  *out0 = enter;
  *out1 = exit_t;
  return true;
}

void pt_cross_null_medium_shadow(const World *w, uint32_t hit_id, bool enter,
                                 V p, V d, float t_prev, float t_next,
                                 float time, unsigned ignore, PtMediumStack *media) {
  if (w->null_vol_count <= 1u) {
    if (enter) pt_medium_push(media, (int32_t)hit_id, pt_obj_prio(&w->objects[hit_id]));
    else pt_medium_remove(media, (int32_t)hit_id);
    return;
  }
  // Remove exiting boxes before pushing entering ones in outermost-first
  // null_vols order so coplanar ties are independent of draw/BVH order and
  // exits free stack slots before new entries are inserted.
  for (uint32_t pass = 0u; pass < 2u; ++pass) {
    for (uint32_t k = 0u; k < w->null_vol_count; ++k) {
      const PtNullVol nv = w->null_vols[k];
      bool now_in = false;
      if (nv.inst == hit_id) {
        now_in = enter;
      } else {
        const Object *co = &w->objects[nv.inst];
        if (!(co->mask & Shadow)) continue;
        if (ignore && (((uint32_t)co->m.origin.w >> 1u) & 255u) == ignore) continue;
        float s0 = 0.f, s1 = 0.f;
        if (!null_box_span(co, nv.bmin, nv.bmax, p, d, time, -INFINITY, INFINITY, &s0, &s1))
          continue;
        const bool was_in = s0 <= t_prev && t_prev < s1;
        now_in = s0 <= t_next && t_next < s1;
        if (was_in == now_in) continue;
      }
      if (pass == 0u && !now_in) pt_medium_remove(media, (int32_t)nv.inst);
      else if (pass == 1u && now_in) pt_medium_push(media, (int32_t)nv.inst, (uint8_t)nv.prio);
    }
  }
}

static bool next_null_box_seg(const World *w, V origin, V dir, uint32_t mask, float time,
                              float cur_t, float t_end,
                              uint32_t *out_inst, float *out_t0, float *out_t1) {
  if (!(t_end > cur_t)) return false;
  const uint32_t n = w->null_vol_count;
  const PtNullVol *entries = w->null_vols;
  if (n == 1u) {
    const uint32_t inst = entries[0].inst;
    const Object *o = &w->objects[inst];
    if (mask == Primary && ((uint32_t)o->m.origin.w & 1u) == 0u) return false;
    if (!null_box_span(o, entries[0].bmin, entries[0].bmax, origin, dir, time,
                       cur_t, t_end, out_t0, out_t1))
      return false;
    *out_inst = inst;
    return true;
  }
  for (uint32_t pass = 0u; pass < 2u; ++pass) {
    bool have = false;
    uint32_t best_inst = 0u;
    float best_enter = -1.f, best_exit = t_end, next_enter = t_end;
    for (uint32_t k = 0u; k < n; ++k) {
      const uint32_t inst = entries[k].inst;
      const Object *o = &w->objects[inst];
      if (mask == Primary && ((uint32_t)o->m.origin.w & 1u) == 0u) continue;
      float s0, s1;
      if (!null_box_span(o, entries[k].bmin, entries[k].bmax, origin, dir, time,
                         0.f, t_end, &s0, &s1))
        continue;
      if (s1 <= cur_t) continue;
      if (s0 <= cur_t) {
        if (!have || s0 >= best_enter) {
          have = true; best_inst = inst; best_enter = s0; best_exit = s1;
        }
      } else if (s0 < next_enter) {
        next_enter = s0;
      }
    }
    if (have) {
      *out_inst = best_inst;
      *out_t0 = cur_t;
      *out_t1 = lo(best_exit, next_enter);
      return *out_t1 > *out_t0;
    }
    if (!(next_enter < t_end)) return false;
    cur_t = next_enter;
  }
  return false;
}

typedef struct {
  float s;
  V a, e;
} HeteroSample;

typedef struct {
  V d;
  float g, back, share;
  bool sealed;
} PhaseLobe;

typedef struct {
  int cell[3], stride[3], last[3];
  uint32_t dim_x, dim_y;
  float next[3], delta[3];
  float t, end, rate, budget;
} MediumDDA;

typedef struct {
  float stop;
  V tr, part;
  float sum, at;
  V lost, glow;
  float mid, heft;
} Stretch;

static const uint32_t kMedSimScatters = 6u;
static const float kMedShadowRateMult = 2.f;
static const float kMedShadowRoulette = 0.05f;
static const float kMedGatherCollisions = 16.f;

static inline uint32_t med_f32_bits(float x) {
  uint32_t u = 0u;
  memcpy(&u, &x, sizeof u);
  return u;
}

static inline uint32_t med_shadow_key(V p, uint32_t step, uint32_t seed) {
  return hash32(med_f32_bits(p.x) ^ (med_f32_bits(p.y) * 0x9e3779b9u) ^
                (med_f32_bits(p.z) * 0x85ebca6bu) ^ (step * 0x27d4eb2fu) ^ seed);
}

static inline V4 vol3d_fetch(const PtVol3D *v, uint32_t x, uint32_t y, uint32_t z) {
  const size_t idx = ((size_t)z * v->ny + y) * v->nx + x;
  if (v->f16) {
    const uint32_t a = v->data[2u * idx], b = v->data[2u * idx + 1u];
    return (V4){med_f16_to_f32((uint16_t)(a & 0xffffu)),
                med_f16_to_f32((uint16_t)(a >> 16)),
                med_f16_to_f32((uint16_t)(b & 0xffffu)),
                med_f16_to_f32((uint16_t)(b >> 16))};
  }
  const uint32_t w = v->data[idx];
  const float inv = 1.f / 255.f;
  return (V4){(float)(w & 255u) * inv, (float)((w >> 8) & 255u) * inv,
              (float)((w >> 16) & 255u) * inv, (float)((w >> 24) & 255u) * inv};
}

static inline V4 vol3d_sample(const PtVol3D *v, V uvw) {
  const float fx = bound(sat(uvw.x) * (float)v->nx - 0.5f, 0.f, (float)(v->nx - 1u));
  const float fy = bound(sat(uvw.y) * (float)v->ny - 0.5f, 0.f, (float)(v->ny - 1u));
  const float fz = bound(sat(uvw.z) * (float)v->nz - 0.5f, 0.f, (float)(v->nz - 1u));
  const uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy, z0 = (uint32_t)fz;
  const uint32_t x1 = x0 + 1u < v->nx ? x0 + 1u : x0;
  const uint32_t y1 = y0 + 1u < v->ny ? y0 + 1u : y0;
  const uint32_t z1 = z0 + 1u < v->nz ? z0 + 1u : z0;
  const float tx = fx - (float)x0, ty = fy - (float)y0, tz = fz - (float)z0;
  const V4 c000 = vol3d_fetch(v, x0, y0, z0), c100 = vol3d_fetch(v, x1, y0, z0);
  const V4 c010 = vol3d_fetch(v, x0, y1, z0), c110 = vol3d_fetch(v, x1, y1, z0);
  const V4 c001 = vol3d_fetch(v, x0, y0, z1), c101 = vol3d_fetch(v, x1, y0, z1);
  const V4 c011 = vol3d_fetch(v, x0, y1, z1), c111 = vol3d_fetch(v, x1, y1, z1);
  const V4 c00 = c000 + (c100 - c000) * tx, c10 = c010 + (c110 - c010) * tx;
  const V4 c01 = c001 + (c101 - c001) * tx, c11 = c011 + (c111 - c011) * tx;
  const V4 c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
  return c0 + (c1 - c0) * tz;
}

static inline HeteroSample hetero_sample(const PtVol3D *vol, const BsMedium3D *m, V local_pos) {
  const V half_ext = vmax(load3(m->half_extent), rgb(1.e-6f));
  const V uvw = (local_pos - load3(m->center)) / (2.f * half_ext) + 0.5f;
  const V4 v = vol3d_sample(vol, uvw);
  const float mask = sat(v.w);
  return (HeteroSample){
    .s = hi(v.x, 0.f) * mask * m->sigma_s_scale,
    .a = load3(m->sigma_a_base) + hi(v.y, 0.f) * mask * load3(m->sigma_a_scale),
    .e = hi(v.z, 0.f) * mask * m->emit_scale * load3(m->emit_color),
  };
}

static inline float phase_hg(float mu, float g) {
  const float d = hi(1.e-6f, 1.f + g * g - 2.f * g * bound(mu, -1.f, 1.f));
  return ((1.f - g * g) * (0.25f / PI)) / (d * sqrtf(d));
}

static inline V phase_direction(V d, float g, float ux, float uy) {
  const float mu = fabsf(g) < 0.001f
      ? 2.f * ux - 1.f
      : (1.f + g * g - sq((1.f - g * g) / (1.f - g + 2.f * g * ux))) / (2.f * g);
  const V2 xy = disk(uy, sat(1.f - mu * mu));
  return unit(mul(basis(d), v3(xy.x, xy.y, mu)));
}

static inline PhaseLobe phase_lobe(const BsMedium3D *m, const Object *box, V d) {
  const uint32_t flags = m->flags;
  const bool trans_sh = box->m.finish.w == BS_DRAW_INSTANCE &&
                        ((uint32_t)box->m.origin.w & BS_DRAW_TRANSPARENT_SHADOWS_BIT) != 0u;
  return (PhaseLobe){
    .d = d,
    .g = bound(m->phase_g, -0.99f, 0.99f),
    .back = lo((float)((flags >> BS_MEDIUM_BACK_G_SHIFT) & 255u) / 255.f, 0.99f),
    .share = (float)((flags >> BS_MEDIUM_BACK_WEIGHT_SHIFT) & 255u) / 255.f,
    .sealed = box->m.medium.w != 1.f && trans_sh,
  };
}

static inline float phase_value(PhaseLobe m, V l) {
  const float mu = dot(m.d, l), f = phase_hg(mu, m.g);
  return m.share > 0.f ? lerp(f, phase_hg(mu, -m.back), m.share) : f;
}

static inline V phase_sample(PhaseLobe m, V u) {
  return phase_direction(m.d, u.z < m.share ? -m.back : m.g, u.x, u.y);
}

static inline float medium_sim_scale(PhaseLobe m, uint32_t scatters) {
  if (scatters < kMedSimScatters) return 1.f;
  const float g_eff = (1.f - m.share) * m.g - m.share * m.back;
  return g_eff > 0.05f ? hi(1.f - g_eff, 0.05f) : 1.f;
}

static inline MediumDDA medium_dda(const PtVol3D *vol, const BsMedium3D *m,
                                   V lo_p, V ld, float reach, uint32_t steps) {
  const int sz[3] = {(int)vol->nx, (int)vol->ny, (int)vol->nz};
  const int high[3] = {(sz[0] - 1) / 8, (sz[1] - 1) / 8, (sz[2] - 1) / 8};
  MediumDDA d = {0};
  d.budget = 0.25f * (float)steps / hi(reach, 1.e-4f);
  d.dim_x = (uint32_t)high[0] + 1u;
  d.dim_y = (uint32_t)high[1] + 1u;
  for (int a = 0; a < 3; ++a) {
    const float inv = 0.5f / hi(m->half_extent[a], 1.e-6f);
    const float scale = (float)sz[a] * 0.125f;
    const float org = ((lo_p[a] - m->center[a]) * inv + 0.5f) * scale;
    const float slope = ld[a] * inv * scale;
    const bool fwd = slope > 0.f;
    d.cell[a] = (int)bound(org, 0.f, (float)high[a]);
    d.last[a] = fwd ? high[a] : 0;
    d.stride[a] = fwd ? 1 : -1;
    const float face = (float)d.cell[a] + (fwd ? 1.f : 0.f);
    const float inv_slope = slope == 0.f ? 1.f : 1.f / slope;
    d.delta[a] = fabsf(inv_slope);
    d.next[a] = (d.cell[a] == d.last[a] || slope == 0.f)
        ? INFINITY : hi((face - org) * inv_slope, 0.f);
  }
  return d;
}

static inline bool medium_step(MediumDDA *d, const PtVol3D *vol, const BsMedium3D *m,
                               float reach, float floor_rate, bool emission,
                               float scatter_scale, float rate_mult, uint32_t *key) {
  *key = hash32(*key + 0x9e3779b9u);
  float tau = -logf(1.f - ((float)(*key >> 9) + 0.5f) * 0x1p-23f);
  while (tau >= (d->end - d->t) * d->rate) {
    if (d->end >= reach) return false;
    tau = hi(0.f, tau - (d->end - d->t) * d->rate);
    d->t = d->end;
    const size_t bi = ((size_t)(uint32_t)d->cell[2] * d->dim_y + (uint32_t)d->cell[1]) * d->dim_x +
                      (uint32_t)d->cell[0];
    const V4 upper = vol->bounds[bi];
    const float mask = sat(upper.w);
    const float scatter = upper.x * mask * m->sigma_s_scale * scatter_scale;
    const V absorption = load3(m->sigma_a_base) + upper.y * mask * load3(m->sigma_a_scale);
    const float global = hi(m->majorant, 1.e-6f);
    const float bnd = scatter + peak(absorption);
    float rate = hi(1.002f * bnd, lo(rate_mult * bnd, d->budget));
    if (emission && upper.z * mask > 0.f) rate = hi(rate, d->budget);
    d->rate = rate > 0.f ? hi(lo(rate, global), scatter > 0.f ? floor_rate : 0.f) : 0.f;
    const float edge = lo(d->next[0], lo(d->next[1], d->next[2]));
    d->end = lo(edge, reach);
    for (int a = 0; a < 3; ++a) {
      if (d->next[a] <= d->end) {
        d->cell[a] += d->stride[a];
        d->next[a] = d->cell[a] == d->last[a] ? INFINITY : d->next[a] + d->delta[a];
      }
    }
  }
  if (!(d->rate > 0.f)) return false;
  d->t = lo(d->end, d->t + tau / d->rate);
  return d->t < reach;
}

static V hetero_transmittance_scaled(const World *w, const BsMedium3D *m, const Object *o,
                                     float time, V origin, V dir, float dist, uint32_t key,
                                     float scatter_scale, float rate_mult, float roulette) {
  if (!(dist > 0.f)) return rgb(1.f);
  const PtVol3D *vol = &w->maps->vols[m->vol_slot];
  V lo_p, ld;
  hetero_to_local_ray(o, time, origin, dir, &lo_p, &ld);
  V tr = rgb(1.f);
  const uint32_t steps = (m->flags & BS_MEDIUM_LIT) != 0u
      ? m->max_steps : (m->max_steps < 256u ? m->max_steps : 256u);
  MediumDDA d = medium_dda(vol, m, lo_p, ld, dist, steps);
  for (uint32_t i = 0u; i < steps; ++i) {
    if (!medium_step(&d, vol, m, dist, 0.f, false, scatter_scale, rate_mult, &key)) break;
    const HeteroSample h = hetero_sample(vol, m, lo_p + d.t * ld);
    tr *= vmax(rgb(1.f) - (rgb(h.s * scatter_scale) + h.a) / d.rate, rgb(0.f));
    const float best = peak(tr);
    if (best <= 0.f) return rgb(0.f);
    if (best < roulette) {
      key = hash32(key + 0x6a09e667u);
      if ((key & 3u) != 0u) return rgb(0.f);
      tr *= 4.f;
    }
  }
  return tr;
}

static V analytic_null_tau_scaled(const World *w, V p, V d, float t0, float t1, float time,
                                  uint32_t step, uint32_t seed, uint32_t scaled_box,
                                  float scatter_scale, float rate_mult) {
  V tau = rgb(1.f);
  float cur_t = t0;
  const uint32_t cap = w->null_vol_count == 1u ? 1u : 16u;
  for (uint32_t seg = 0u; seg < cap; ++seg) {
    uint32_t inst = 0u;
    float s0 = 0.f, s1 = 0.f;
    if (!next_null_box_seg(w, p, d, Shadow, time, cur_t, t1, &inst, &s0, &s1)) break;
    const Object *o = &w->objects[inst];
    const BsMedium3D *hm = pt_medium_of_obj(w, o);
    if (hm) {
      const uint32_t skey = med_shadow_key(p, step + seg, seed);
      if (inst == scaled_box)
        tau *= hetero_transmittance_scaled(w, hm, o, time, p + s0 * d, d, s1 - s0, skey,
                                           scatter_scale, rate_mult, kMedShadowRoulette);
      else
        tau *= hetero_transmittance_scaled(w, hm, o, time, p + s0 * d, d, s1 - s0, skey,
                                           1.f, 8.f, 0.025f);
      if (peak(tau) <= 0.f) return rgb(0.f);
    }
    cur_t = s1;
  }
  return tau;
}

V pt_analytic_null_tau(const World *w, V p, V d, float t0, float t1,
                       float time, uint32_t step, uint32_t seed) {
  return analytic_null_tau_scaled(w, p, d, t0, t1, time, step, seed, UINT32_MAX, 1.f, 8.f);
}

V pt_shadow_segment_tau(const World *w, const Object *o, V p, V d, float t0, float t1,
                        float time, uint32_t step, uint32_t seed) {
  const float seg = hi(0.f, t1 - t0);
  if (seg <= 0.f) return rgb(1.f);
  const BsMedium3D *hm = pt_medium_of_obj(w, o);
  if (hm) {
    const uint32_t skey = med_shadow_key(p, step, seed);
    return hetero_transmittance_scaled(w, hm, o, time, p + t0 * d, d, seg, skey, 1.f, 8.f, 0.025f);
  }
  return peak(o->m.medium.xyz) > 0.f ? exp3(-o->m.medium.xyz * seg) : rgb(1.f);
}

V pt_medium_last_stretch(const World *w, const PtMediumStack *media, V p, V d,
                         float t0, float t1, float time, uint32_t step, uint32_t seed) {
  const int32_t top = pt_medium_top(media);
  if (top >= 0) {
    if (t1 < 0.9e5f)
      return pt_shadow_segment_tau(w, &w->objects[top], p, d, t0, t1, time, step, seed);
  } else if (w->med_analytic) {
    return pt_analytic_null_tau(w, p, d, t0, t1, time, step, seed);
  }
  return rgb(1.f);
}

static V medium_visibility(const World *w, uint32_t box, V p, V d, float dist, float time,
                           unsigned ignore, float scatter_scale, float rate_mult,
                           uint32_t seed, bool *skipped, bool lamp) {
  const Object *bo = &w->objects[box];
  const float end = dist * (1.f - 0x1p-18f);
  const bool clear_shadow = pt_clear_shadow(w);
  if (bo->m.finish.w == BS_DRAW_INSTANCE && bo->m.medium.w == 1.f && w->med_analytic) {
    if (!w->panes && !ignore && !clear_shadow) {
      if (found(pt_hit(w, (Ray){p, d}, time, Shadow, 0.f, end))) return rgb(0.f);
      return analytic_null_tau_scaled(w, p, d, 0.f, end, time, 0u, seed, box, scatter_scale, rate_mult);
    }
    uint32_t s_inst = 0u;
    float s0 = 0.f, s1 = 0.f;
    const BsMedium3D *hm = pt_medium_of_obj(w, bo);
    if (hm && next_null_box_seg(w, p, d, Shadow, time, 0.f, end, &s_inst, &s0, &s1) &&
        s_inst == box && s0 == 0.f) {
      if (!found(pt_hit(w, (Ray){p, d}, time, NearestShadow, 0.f, s1))) {
        const V tau = hetero_transmittance_scaled(w, hm, bo, time, p, d, s1,
            med_shadow_key(p, 0u, seed), scatter_scale, rate_mult, kMedShadowRoulette);
        if (peak(tau) <= 0.f || s1 >= end) return tau;
        return tau * pt_visibility_med(w, p, d, dist, time, s1, ignore, 0u, seed, skipped, lamp);
      }
    }
    return pt_visibility_med(w, p, d, dist, time, 0.f, ignore, 0u, seed, skipped, lamp);
  }
  if (w->med_tlas_nulls && bo->m.finish.w == BS_DRAW_INSTANCE && bo->m.medium.w == 1.f) {
    const BsMedium3D *hm = pt_medium_of_obj(w, bo);
    if (hm) {
      Hit h = pt_hit(w, (Ray){p, d}, time, NearestShadow, 0.f, end);
      const uint32_t skey = med_shadow_key(p, 0u, seed);
      if (!found(h))
        return end < 0.9e5f
            ? hetero_transmittance_scaled(w, hm, bo, time, p, d, end, skey,
                                          scatter_scale, rate_mult, kMedShadowRoulette)
            : rgb(1.f);
      if (!pt_is_sphere_hit(w, h.id) && w->objects[h.id].null_med)
        pt_null_medium_shadow_solid(w, p, d, 0.f, end, time, ignore, &h);
      if (h.id == box && !pt_null_medium_front(w, h, d, time)) {
        const V tau = hetero_transmittance_scaled(w, hm, bo, time, p, d, h.t, skey,
                                                  scatter_scale, rate_mult, kMedShadowRoulette);
        if (peak(tau) <= 0.f) return rgb(0.f);
        const float next = h.t + hi(0x1p-19f, h.t * 0x1p-18f);
        if (next >= end) return tau;
        return tau * pt_visibility_med(w, p, d, dist, time, next, ignore, 0u, seed, skipped, lamp);
      }
      const Object *ho = &w->objects[h.id];
      const uint8_t hp = pt_obj_prio(ho);
      const bool passable =
          (ignore && ho->m.finish.w == 0.f && (((unsigned)ho->m.origin.w >> 1) & 255u) == ignore) ||
          ho->m.finish.w == -6.f || ho->m.finish.w == -4.f ||
          (!pt_is_sphere_hit(w, h.id) && ho->null_med) ||
          (ho->m.finish.w == 0.f && ((uint32_t)ho->m.origin.w & BS_DRAW_TRANSPARENT_SHADOWS_BIT) &&
           pt_obj_is_dielectric(ho, hp) && ho->m.lamp.w > 0.f) ||
          (clear_shadow && pt_obj_is_dielectric(ho, hp) && ho->m.optic.z == 0.f) ||
          (!pt_is_sphere_hit(w, h.id) && ho->m.finish.w == 0.f && ho->m.medium.w <= 1.f &&
           ho->ext && (ho->ext->sheer & BS_MAT_EXT_SHEER_COVER_MASK) != 0u);
      if (!passable) return rgb(0.f);
    }
    // A passable hit precedes the box exit. Initialize all enclosing null
    // media at the scatter point so their priorities survive that exit.
    return pt_visibility_med(w, p, d, dist, time, 0.f, ignore, 0u, seed, skipped, lamp);
  }
  return pt_visibility_med(w, p, d, dist, time, 0.f, ignore, box + 1u, seed, skipped, lamp);
}

static Stretch walk_medium(const PtVol3D *vol, const BsMedium3D *m, V lo_p, V ld,
                           float reach, uint32_t key, bool gather, bool terminal, bool apart,
                           V *weight, V *sum, float scatter_scale, V *emit_sum) {
  Stretch st = {.stop = -1.f, .tr = *weight};
  const uint32_t steps = m->max_steps;
  MediumDDA d = medium_dda(vol, m, lo_p, ld, reach, steps);
  const bool emit = m->emit_scale > 0.f;
  const float rate_mult = (gather || terminal || emit) ? 8.f : 1.f;
  if (!gather && !terminal && !emit) d.budget = 0.f;
  const float faint = 1.e-3f * peak(*weight);
  const float floor_rate = gather ? lo(kMedGatherCollisions / hi(reach, 1.e-4f), d.budget) : 0.f;
  for (uint32_t i = 0u; i < steps; ++i) {
    if (!medium_step(&d, vol, m, reach, floor_rate, emit, scatter_scale, rate_mult, &key)) break;
    const float t = d.t, maj = d.rate;
    HeteroSample h = hetero_sample(vol, m, lo_p + t * ld);
    h.s *= scatter_scale;
    if (gather) {
      const V part = st.tr * (h.s / maj);
      const float amount = peak(part);
      if (amount > 0.f) {
        key = hash32(key + 0x2545f491u);
        st.sum += amount;
        if (((float)(key >> 9) + 0.5f) * 0x1p-23f * st.sum < amount) {
          st.part = part / amount;
          st.at = t;
        }
      }
      st.tr *= vmax(rgb(1.f) - (rgb(h.s) + h.a) / maj, rgb(0.f));
      if (st.stop >= 0.f) {
        if (peak(st.tr) <= faint) {
          key = hash32(key + 0x6a09e667u);
          if ((key >> 31) != 0u) break;
          st.tr *= 2.f;
        }
        continue;
      }
    }
    if (emit) {
      const V glow = *weight * (h.e / maj);
      if (apart) { st.glow += glow; st.mid += t * peak(glow); st.heft += peak(glow); }
      else { *sum += glow; if (emit_sum) *emit_sum += glow; }
    }
    if (!terminal) {
      key = hash32(key + 0x85ebca6bu);
      if (((float)(key >> 9) + 0.5f) * 0x1p-23f < sat(h.s / maj)) {
        st.stop = t;
        if (gather) continue;
        break;
      }
    }
    const V loss = terminal ? (rgb(h.s) + h.a) / maj
                            : (maj > h.s ? h.a / (maj - h.s) : rgb(1.f));
    const V keep = vmax(rgb(1.f) - loss, rgb(0.f));
    if (apart) {
      const V gone = *weight * (rgb(1.f) - keep);
      st.lost += gone; st.mid += t * peak(gone); st.heft += peak(gone);
    }
    *weight *= keep;
    if (peak(*weight) <= 0.f) break;
  }
  return st;
}

static V medium_direct(const World *w, uint32_t box, V p, PhaseLobe lobe, V u, float time,
                       uint32_t seed, float scatter_scale, float rate_mult, unsigned *group_out) {
  if (group_out) *group_out = 0u;
  if (!w->light_count && !w->dome) return rgb(0.f);
  const Source light = pt_propose(w, p, u.x, u.y, u.z, false);
  if (!(light.pdf > 0.f) || peak(light.radiance) <= 0.f) return rgb(0.f);
  if (lobe.sealed && !light.delta) return rgb(0.f);
  const float pv = phase_value(lobe, light.direction);
  if (!(pv > 0.f)) return rgb(0.f);
  float balance = light.delta ? 1.f : mis(light.pdf, pv);
  bool skipped = false;
  V tau = medium_visibility(w, box, p, light.direction, light.length, time,
                            light.ignore, scatter_scale, rate_mult, seed, &skipped, u.z >= w->env_p);
  if (peak(tau) <= 0.f) return rgb(0.f);
  if (skipped) balance = 1.f;
  if (light.star) tau *= pt_coronal_T(&light.star->m, (Ray){p, light.direction}, light.length, seed + 4u);
  if (haze(w->c)) tau *= pt_air(w->c, p, light.direction, light.length, seed + 3u);
  if (w->fire) tau *= pt_soot(w, p, light.direction, light.length, time, uniform(seed ^ 0x13af7u));
  if (group_out) *group_out = light.group;
  return tau * light.radiance * (pv * balance / light.pdf);
}

int pt_eval_hetero_segment(const World *w, uint32_t med_inst, const BsMedium3D *hm,
                           float t0, float seg_len, float time, Net n, unsigned key,
                           uint32_t walk_key, uint32_t rkey, float fg,
                           bool first_surf, bool terminal, bool primary_seg,
                           PtMedPath *mp) {
  if (!(seg_len > 0.f)) return 0;
  const Object *medium = &w->objects[med_inst];
  const PtVol3D *vol = &w->maps->vols[hm->vol_slot];
  const PhaseLobe base_lobe = phase_lobe(hm, medium, mp->r->d);
  PhaseLobe lobe = base_lobe;
  const bool lit = (hm->flags & BS_MEDIUM_LIT) != 0u && w->c[BS_CAM_PROBE_ITERS] == 0.f;
  const bool gather = lit && !terminal && first_surf && *mp->mask == Primary;
  const bool can_sim = !gather && medium->m.medium.w == 1.f && hm->emit_scale <= 0.f;
  const float sim_scale = can_sim ? medium_sim_scale(base_lobe, *mp->scatters) : 1.f;
  if (sim_scale < 1.f) { lobe.g = 0.f; lobe.back = 0.f; lobe.share = 0.f; }
  const V seg_org = mp->r->o + t0 * mp->r->d;
  V lo_p, ld;
  hetero_to_local_ray(medium, time, seg_org, mp->r->d, &lo_p, &ld);
  const bool hazy = mp->hazy;
  const float gone = mp->gone;
  const unsigned med_group = mp->lg ? pt_light_group(&medium->m) : 0u;
  V med_emit = rgb(0.f);
  const Stretch st = walk_medium(vol, hm, lo_p, ld, seg_len, walk_key, gather, terminal, hazy,
                                 mp->weight, mp->sum, sim_scale, mp->lg ? &med_emit : NULL);
  pt_lg_add(mp->lg, med_group, med_emit);
  const V eye_org = gone > 0.f ? mp->r->o - gone * mp->r->d : mp->r->o;
  if (hazy && st.heft > 0.f) {
    // Dark smoke hides the haze behind it, never the haze in front.
    float front = 0.f;
    const V fog_in = pt_fog(w, eye_org, mp->r->d, gone + t0 + st.mid / st.heft, 0.f, 0.f, &front);
    const V add = st.lost * (front * fog_in);
    const V glow = st.glow * (1.f - front);
    *mp->sum += add + glow;
    pt_lg_add(mp->lg, 0u, add);
    pt_lg_add(mp->lg, med_group, glow);
    if (mp->eye && *mp->mask == Primary) mp->eye->volume += add;
  }
  const bool md_gather = st.sum > 0.f;
  const bool md_scatter = st.stop >= 0.f && lit && !gather;
  if (st.stop >= 0.f && !gather && hazy)
    pt_fog_veil(w, *mp->r, gone, t0 + st.stop, 0.f, *mp->mask == Primary,
                mp->weight, mp->sum, mp->fog_op, mp->eye, mp->lg);
  const uint32_t next_scatters = *mp->scatters < hm->max_scatters ? *mp->scatters + 1u : *mp->scatters;
  if (md_gather || md_scatter) {
    const V u = primary_seg
        ? v3(draw(n, key + 5u), draw(n, key + 6u), draw(n, key + 7u))
        : v3(uniform(walk_key ^ 0x1b873593u), uniform(walk_key ^ 0x85ebca6bu),
             uniform(walk_key ^ 0xc2b2ae35u));
    V md_scale = *mp->weight;
    if (md_gather) {
      float front = 0.f;
      if (hazy) (void)pt_fog(w, eye_org, mp->r->d, gone + t0 + st.at, 0.f, 0.f, &front);
      md_scale = (1.f - front) * st.sum * st.part;
    }
    const V md_pos = seg_org + (md_gather ? st.at : st.stop) * mp->r->d;
    const float md_sim = md_gather ? 1.f : (can_sim ? medium_sim_scale(base_lobe, next_scatters) : 1.f);
    const float md_rate = md_gather ? 8.f : kMedShadowRateMult;
    const uint32_t sseed = hash32(walk_key ^ 0x7f4a7c15u);
    unsigned md_group = 0u;
    const V md = md_scale * medium_direct(w, med_inst, md_pos, lobe, u, time, sseed, md_sim, md_rate,
                                          mp->lg ? &md_group : NULL);
    *mp->sum += md;
    pt_lg_add(mp->lg, md_group, md);
  }
  if (st.stop < 0.f) return 0;
  const float t_stop = t0 + st.stop;
  if (gather && hazy)
    pt_fog_veil(w, *mp->r, gone, t_stop, 0.f, *mp->mask == Primary,
                mp->weight, mp->sum, mp->fog_op, mp->eye, mp->lg);
  *mp->width += t_stop * (*mp->spread);
  *mp->spread = hi(*mp->spread, 0.35f);
  if (fg > 0.f) *mp->min_alpha = pt_filter_glossy_alpha(*mp->min_alpha, 0.35f, fg);
  *mp->mask = Indirect;
  const V bs = v3(draw(n, key + 8u), draw(n, key + 9u), draw(n, key + 10u));
  const V p = seg_org + st.stop * mp->r->d;
  const V d = phase_sample(lobe, bs);
  *mp->r = (Ray){p, d};
  *mp->last_gloss = rgb(0.f);
  *mp->pdf = (lit && !lobe.sealed) ? phase_value(lobe, d) : 0.f;
  *mp->last_dist = 0.f;
  if (*mp->pdf > 0.f) *mp->fire_share = rgb(1.f);
  *mp->last_lt_pos = p;
  *mp->last_lt_n = rgb(0.f);
  *mp->guide_chain = false;
  *mp->fog_path = false;
  *mp->receiver = false;
  *mp->caustic = false;
  if (*mp->scatters < hm->max_scatters) { ++(*mp->scatters); ++(*mp->limit); }
  if (lit) {
    const bool deep = *mp->scatters >= 8u;
    const float keep = lo(1.f, (deep ? 1.f : 4.f) * peak(*mp->weight));
    const float u_rr = deep ? uniform(rkey ^ 0xbe5466cfu) : draw(n, key + 11u);
    if (u_rr >= keep) return 2;
    *mp->weight /= keep;
  }
  return 1;
}

int pt_walk_analytic_media(const World *w, float seg_end, float time, Net n, unsigned key,
                           float fg, bool first_surf, bool terminal, PtMedPath *mp) {
  float cur_t = 0.f;
  const uint32_t cap = w->null_vol_count == 1u ? 1u : 16u;
  const uint32_t rkey = hash32(n.seed + key + 0x9e3779b9u * n.sample);
  for (uint32_t seg = 0u; seg < cap; ++seg) {
    uint32_t inst = 0u;
    float s0 = 0.f, s1 = 0.f;
    if (!next_null_box_seg(w, mp->r->o, mp->r->d, *mp->mask, time, cur_t, seg_end, &inst, &s0, &s1))
      break;
    const BsMedium3D *hm = pt_medium_of_obj(w, &w->objects[inst]);
    if (hm) {
      const uint32_t wk = seg == 0u ? (rkey ^ 0x51a7c3e5u)
                                    : hash32(rkey ^ (seg * 0x9e3779b9u) ^ 0x51a7c3e5u);
      const int act = pt_eval_hetero_segment(w, inst, hm, s0, s1 - s0, time, n, key, wk, rkey,
                                             fg, first_surf, terminal, seg == 0u, mp);
      if (act != 0) return act;
    }
    cur_t = s1;
  }
  return 0;
}

float pt_medium_skin_frost(const World *w, const Object *o, V pos, V geo, float time) {
  const BsMedium3D *hm = pt_medium_of_obj(w, o);
  if (!hm || hm->skin_frost <= 0.f) return 1.f;
  V lp, ln;
  hetero_to_local_ray(o, time, pos, geo, &lp, &ln);
  const float min_half = lo(hm->half_extent[0], lo(hm->half_extent[1], hm->half_extent[2]));
  const float ln_len = norm(ln);
  if (ln_len > 1.e-8f) lp -= (ln / ln_len) * (0.012f * min_half);
  const HeteroSample hs = hetero_sample(&w->maps->vols[hm->vol_slot], hm, lp);
  const float maj = hi(hm->majorant, 1.e-6f);
  const float frost = sat(hm->skin_frost * smooth(0.15f * maj, 0.9f * maj, hs.s));
  return 1.f - frost;
}
