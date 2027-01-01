// Shared CPU helpers for BsMatExt evaluation on Linux/Windows:
//   - 8-slot priority-sorted nested dielectric stack (Schmidt & Budge 2002)
//   - world-space triplanar PBR map and normal-delta sampling
//   - scalar and RGB MaskRef sampling (R/G/B and linear A, invert, replace, sRGB, triplanar, mesh_uv)
//   - layered world-space procedural weathering (mottle, grime/streaks, top)
// Mirrors src/mac/shaders/pathtrace_{msl_common,texture_maps,procedural}.metal.inc.
#pragma once
#include "transport.h"

enum { PtMediumStackCap = 8 };

typedef struct {
  int32_t id[PtMediumStackCap];
  uint8_t prio[PtMediumStackCap];
  int n;
} PtMediumStack;

static inline uint8_t pt_obj_prio(const Object *o) {
  return (o->ext && o->m.finish.w == 0.f) ? (uint8_t)(o->ext->dielectric_priority & 0xffu) : 0u;
}

static inline bool pt_obj_is_dielectric(const Object *o, uint8_t prio) {
  return o->m.medium.w > 1.f ||
         (prio > 0u && o->m.finish.w == 0.f && o->m.medium.w == 1.f && o->m.media.w == 0.f);
}

static inline int32_t pt_medium_top(const PtMediumStack *st) {
  return st->n > 0 ? st->id[st->n - 1] : -1;
}

static inline uint8_t pt_medium_top_prio(const PtMediumStack *st) {
  return st->n > 0 ? st->prio[st->n - 1] : 0u;
}

static inline bool pt_medium_has(const PtMediumStack *st, int32_t obj) {
  for (int i = st->n - 1; i >= 0; --i)
    if (st->id[i] == obj) return true;
  return false;
}

static inline void pt_medium_push(PtMediumStack *st, int32_t obj, uint8_t prio) {
  if (pt_medium_has(st, obj)) return;
  int pos = st->n;
  while (pos > 0 && st->prio[pos - 1] > prio) --pos;
  if (st->n < PtMediumStackCap) {
    for (int j = st->n; j > pos; --j) {
      st->id[j] = st->id[j - 1];
      st->prio[j] = st->prio[j - 1];
    }
    st->id[pos] = obj;
    st->prio[pos] = prio;
    ++st->n;
  } else if (pos == 0) {
    return;
  } else if (prio > st->prio[0]) {
    for (int j = 0; j + 1 < pos; ++j) {
      st->id[j] = st->id[j + 1];
      st->prio[j] = st->prio[j + 1];
    }
    st->id[pos - 1] = obj;
    st->prio[pos - 1] = prio;
  } else {
    st->id[PtMediumStackCap - 1] = obj;
    st->prio[PtMediumStackCap - 1] = prio;
  }
}

static inline int32_t pt_medium_remove(PtMediumStack *st, int32_t obj) {
  for (int i = st->n - 1; i >= 0; --i) {
    if (st->id[i] == obj) {
      for (int j = i; j + 1 < st->n; ++j) {
        st->id[j] = st->id[j + 1];
        st->prio[j] = st->prio[j + 1];
      }
      --st->n;
      return pt_medium_top(st);
    }
  }
  return pt_medium_top(st);
}

static inline int32_t pt_medium_after_remove(const PtMediumStack *st, int32_t obj) {
  for (int i = st->n - 1; i >= 0; --i)
    if (st->id[i] == obj)
      return i == st->n - 1 ? (st->n >= 2 ? st->id[st->n - 2] : -1) : st->id[st->n - 1];
  return pt_medium_top(st);
}

static inline bool pt_medium_false_boundary(const PtMediumStack *st, int32_t hit_id,
                                            uint8_t hit_prio, bool entering) {
  if (st->n <= 0) return false;
  return entering ? (hit_prio < st->prio[st->n - 1]) : (st->id[st->n - 1] != hit_id);
}

static inline const Material *pt_medium_step(const Object *objects, PtMediumStack *st,
                                             int32_t hit_id, uint8_t hit_prio, bool entering) {
  if (entering) pt_medium_push(st, hit_id, hit_prio);
  else pt_medium_remove(st, hit_id);
  int32_t top = pt_medium_top(st);
  return top >= 0 ? &objects[top].m : NULL;
}

static inline float pt_obj_ior(const Object *o, float lambda) {
  return (o->m.optic.z > 0.f && lambda > 0.f)
      ? o->m.medium.w + o->m.optic.z * (1.f / sq(lambda) - 1.f / sq(.5876f))
      : o->m.medium.w;
}

static inline float pt_medium_eta(const Object *objects, const PtMediumStack *st,
                                  int32_t hit_id, uint8_t hit_prio, float ior,
                                  bool entering, float lambda) {
  int32_t inside = pt_medium_top(st);
  if (entering) {
    if (inside < 0) return 1.f / ior;
    if (hit_prio < pt_medium_top_prio(st)) return 1.f;
    float n_from = pt_obj_ior(&objects[inside], lambda);
    return n_from == ior ? 1.f : n_from / ior;
  }
  int32_t outer = pt_medium_after_remove(st, hit_id);
  if (outer < 0) return ior;
  if (inside >= 0 && inside == outer && inside != hit_id) return 1.f;
  float n_to = pt_obj_ior(&objects[outer], lambda);
  return ior == n_to ? 1.f : ior / n_to;
}

static inline V2 pt_image_uv(V2 uv, float scale) {
  return (V2){bound(uv.x * scale, -1.e30f, 1.e30f),
              bound(-uv.y * scale + 1.f, -1.e30f, 1.e30f)};
}

static inline V pt_tri_weights(V n) {
  V w = vabs(n);
  w = w * w;
  w = w * w;
  float ws = w.x + w.y + w.z;
  return ws > 1.e-12f ? w / ws : v3(0.f, 0.f, 1.f);
}

static inline float pt_tri_kept(V n) {
  V w = pt_tri_weights(n);
  return (w.x > 1.e-4f ? w.x : 0.f) + (w.y > 1.e-4f ? w.y : 0.f) + (w.z > 1.e-4f ? w.z : 0.f);
}

static inline V pt_tri_map(const Maps *maps, float ref, V wp, V n,
                           float scale, float pitch, bool color) {
  V w = pt_tri_weights(n);
  V sg = v3(n.x < 0.f ? -1.f : 1.f, n.y < 0.f ? -1.f : 1.f, n.z < 0.f ? -1.f : 1.f);
  V2 dims = pt_tex_size(maps, ref, color);
  float lod = hi(0.f, log2f(hi(pitch * scale * hi(dims.x, dims.y), 1.e-6f)));
  V acc = rgb(0.f);
  if (w.x > 1.e-4f) acc += w.x * pt_tex_level3(maps, ref, color, pt_image_uv((V2){-sg.x * wp.z, wp.y}, scale), lod);
  if (w.y > 1.e-4f) acc += w.y * pt_tex_level3(maps, ref, color, pt_image_uv((V2){wp.x, -sg.y * wp.z}, scale), lod);
  if (w.z > 1.e-4f) acc += w.z * pt_tex_level3(maps, ref, color, pt_image_uv((V2){sg.z * wp.x, wp.y}, scale), lod);
  return acc;
}

static inline V pt_tri_normal_delta(const Maps *maps, float ref, V wp, V n,
                                    float scale, float pitch, float flip_y,
                                    float strength, float *out_nlen) {
  V w = pt_tri_weights(n);
  V sg = v3(n.x < 0.f ? -1.f : 1.f, n.y < 0.f ? -1.f : 1.f, n.z < 0.f ? -1.f : 1.f);
  V2 dims = pt_tex_size(maps, ref, false);
  float lod = hi(0.f, log2f(hi(pitch * scale * hi(dims.x, dims.y), 1.e-6f)));
  V d = rgb(0.f);
  float len_acc = 0.f;
  if (w.x > 1.e-4f) {
    V tn = pt_tex_level3(maps, ref, false, pt_image_uv((V2){-sg.x * wp.z, wp.y}, scale), lod) * 2.f - 1.f;
    len_acc += w.x * norm(tn);
    V2 sl = (V2){tn.x, tn.y * flip_y} * (strength / hi(.1f, tn.z));
    d += w.x * v3(0.f, sl.y, -sg.x * sl.x);
  }
  if (w.y > 1.e-4f) {
    V tn = pt_tex_level3(maps, ref, false, pt_image_uv((V2){wp.x, -sg.y * wp.z}, scale), lod) * 2.f - 1.f;
    len_acc += w.y * norm(tn);
    V2 sl = (V2){tn.x, tn.y * flip_y} * (strength / hi(.1f, tn.z));
    d += w.y * v3(sl.x, 0.f, -sg.y * sl.y);
  }
  if (w.z > 1.e-4f) {
    V tn = pt_tex_level3(maps, ref, false, pt_image_uv((V2){sg.z * wp.x, wp.y}, scale), lod) * 2.f - 1.f;
    len_acc += w.z * norm(tn);
    V2 sl = (V2){tn.x, tn.y * flip_y} * (strength / hi(.1f, tn.z));
    d += w.z * v3(sg.z * sl.x, sl.y, 0.f);
  }
  *out_nlen = len_acc;
  return d - n * dot(n, d);
}

static inline V4 pt_unpack_unorm4x8(uint32_t u) {
  return (V4){(u & 255u) / 255.f, ((u >> 8) & 255u) / 255.f,
              ((u >> 16) & 255u) / 255.f, ((u >> 24) & 255u) / 255.f};
}

static inline void pt_mask_uv(uint32_t ref, PtMaskCoord mc, V2 *uv, V2 *dx, V2 *dy) {
  *uv = mc.uv; *dx = mc.dx; *dy = mc.dy;
  if ((ref & BS_MASK_MESH_UV_BIT) && mc.scale != 1.f && fabsf(mc.scale) > 1.e-12f) {
    // Undo image_uv's uv_scale around (0, 1) to sample raw 1.0 mesh UVs.
    float inv = 1.f / mc.scale;
    *uv = (*uv - (V2){0.f, 1.f}) * inv + (V2){0.f, 1.f};
    *dx *= inv;
    *dy *= inv;
  }
}

static inline V pt_mask_sample3(const Maps *maps, uint32_t ref, PtMaskCoord mc) {
  float binding = (float)(ref & BS_MASK_BIND_MASK);
  bool srgb = (ref & BS_MASK_SRGB_BIT) != 0u;
  if (ref & BS_MASK_TRIPLANAR_BIT) {
    V w = pt_tri_weights(mc.n);
    V2 dims = pt_tex_size(maps, binding, srgb);
    float lod = hi(0.f, log2f(hi(mc.pitch * fabsf(mc.scale) * hi(dims.x, dims.y), 1.e-6f)));
    V c = rgb(0.f);
    if (w.x > 1.e-4f) c += w.x * pt_tex_level3(maps, binding, srgb, pt_image_uv((V2){mc.p.z, mc.p.y}, mc.scale), lod);
    if (w.y > 1.e-4f) c += w.y * pt_tex_level3(maps, binding, srgb, pt_image_uv((V2){mc.p.x, mc.p.z}, mc.scale), lod);
    if (w.z > 1.e-4f) c += w.z * pt_tex_level3(maps, binding, srgb, pt_image_uv((V2){mc.p.x, mc.p.y}, mc.scale), lod);
    return c;
  }
  V2 uv, dx, dy;
  pt_mask_uv(ref, mc, &uv, &dx, &dy);
  return pt_tex(maps, binding, srgb, uv, dx, dy);
}

static inline float pt_mask_sample1(const Maps *maps, uint32_t ref, PtMaskCoord mc) {
  uint32_t ch = (ref >> BS_MASK_CHAN_SHIFT) & 3u;
  float v;
  if (ch == 3u) {
    float binding = (float)(ref & BS_MASK_BIND_MASK);
    bool srgb = (ref & BS_MASK_SRGB_BIT) != 0u;
    if (ref & BS_MASK_TRIPLANAR_BIT) {
      V w = pt_tri_weights(mc.n);
      V2 dims = pt_tex_size(maps, binding, srgb);
      float lod = hi(0.f, log2f(hi(mc.pitch * fabsf(mc.scale) * hi(dims.x, dims.y), 1.e-6f)));
      v = 0.f;
      if (w.x > 1.e-4f) v += w.x * pt_tex_level_a(maps, binding, srgb, pt_image_uv((V2){mc.p.z, mc.p.y}, mc.scale), lod);
      if (w.y > 1.e-4f) v += w.y * pt_tex_level_a(maps, binding, srgb, pt_image_uv((V2){mc.p.x, mc.p.z}, mc.scale), lod);
      if (w.z > 1.e-4f) v += w.z * pt_tex_level_a(maps, binding, srgb, pt_image_uv((V2){mc.p.x, mc.p.y}, mc.scale), lod);
    } else {
      V2 uv, dx, dy;
      pt_mask_uv(ref, mc, &uv, &dx, &dy);
      v = pt_tex_a(maps, binding, srgb, uv, dx, dy);
    }
  } else {
    V c = pt_mask_sample3(maps, ref, mc);
    v = ch == 0u ? c.x : (ch == 1u ? c.y : c.z);
  }
  return (ref & BS_MASK_INVERT_BIT) ? (1.f - v) : v;
}

static inline float pt_mask_apply1(const Maps *maps, uint32_t ref, float base, PtMaskCoord mc) {
  float v = pt_mask_sample1(maps, ref, mc);
  return (ref & BS_MASK_REPLACE_BIT) ? v : (base * v);
}

static inline V pt_mask_apply3(const Maps *maps, uint32_t ref, V base, PtMaskCoord mc) {
  V v = pt_mask_sample3(maps, ref, mc);
  if (ref & BS_MASK_INVERT_BIT) v = rgb(1.f) - v;
  return (ref & BS_MASK_REPLACE_BIT) ? v : (base * v);
}

static inline float pt_fuzz_weight(const Material *m, const Surface *s) {
  float fw = m->fuzz.w;
  if (s->ext && (s->ext->present_bits & (1u << BS_MAT_EXT_FUZZ_WEIGHT)))
    fw = sat(pt_mask_apply1(s->maps, s->ext->slots[BS_MAT_EXT_FUZZ_WEIGHT], fw, s->mask));
  return fw;
}

static inline float pt_fuzz_rough(const Material *m, const Surface *s) {
  float fr = m->surface.x;
  if (s->ext && (s->ext->present_bits & (1u << BS_MAT_EXT_FUZZ_ROUGHNESS)))
    fr = sat(pt_mask_apply1(s->maps, s->ext->slots[BS_MAT_EXT_FUZZ_ROUGHNESS], fr, s->mask));
  return fr;
}

static inline V pt_fuzz_color(const Material *m, const Surface *s) {
  V fc = clip(m->fuzz.xyz);
  if (s->ext && (s->ext->present_bits & (1u << BS_MAT_EXT_FUZZ_COLOR)))
    fc = clip(pt_mask_apply3(s->maps, s->ext->slots[BS_MAT_EXT_FUZZ_COLOR], fc, s->mask));
  return fc;
}

static inline V pt_guide_diffuse_base(const Material *m, const Surface *s) {
  V ga = s->base;
  if (m->finish.w == 0.f && s->strand.y == 0.f && s->ext &&
      (s->ext->diffuse_trans_color >> 24u) == 1u && m->lamp.z >= 0.f) {
    float through = m->lamp.z;
    if (s->ext->present_bits & (1u << BS_MAT_EXT_DIFFUSE_TRANSMISSION))
      through = sat(pt_mask_apply1(s->maps, s->ext->slots[BS_MAT_EXT_DIFFUSE_TRANSMISSION], through, s->mask));
    float w = through * (1.f - s->metal);
    if (w > 0.f) ga = mix(ga, pt_unpack_unorm4x8(s->ext->diffuse_trans_color).xyz, w);
  }
  return ga;
}

static inline float pt_plasma_hash(uint32_t k) {
  k ^= k >> 16;
  k *= 0x7feb352du;
  k ^= k >> 15;
  k *= 0x846ca68bu;
  return (float)(k >> 8) * 0x1p-24f;
}

static inline V4 pt_rock_noise(V q) {
  q = v3(bound(q.x, -2.e9f, 2.e9f), bound(q.y, -2.e9f, 2.e9f), bound(q.z, -2.e9f, 2.e9f));
  V a = __builtin_elementwise_floor(q), f = q - a;
  V u = f * f * (3.f - 2.f * f), du = 6.f * f * (1.f - f);
  uint32_t k = (uint32_t)(int)a.x + 379u * (uint32_t)(int)a.y + 104729u * (uint32_t)(int)a.z;
  V4 z0 = {pt_plasma_hash(k), pt_plasma_hash(k + 1u),
           pt_plasma_hash(k + 379u), pt_plasma_hash(k + 380u)};
  k += 104729u;
  V4 z1 = {pt_plasma_hash(k), pt_plasma_hash(k + 1u),
           pt_plasma_hash(k + 379u), pt_plasma_hash(k + 380u)};
  V4 z = z1 - z0, v = z0 + u.z * z;
  V2 row = v.xz + u.x * (v.yw - v.xz);
  V2 dz = z.xz + u.x * (z.yw - z.xz);
  return (V4){du.x * lerp(v.y - v.x, v.w - v.z, u.y),
              du.y * (row.y - row.x),
              du.z * lerp(dz.x, dz.y, u.y),
              lerp(row.x, row.y, u.y) - .5f};
}

static inline float pt_plasma_noise(V p) {
  p = v3(bound(p.x, -2.e9f, 2.e9f), bound(p.y, -2.e9f, 2.e9f), bound(p.z, -2.e9f, 2.e9f));
  V a = __builtin_elementwise_floor(p), f = p - a;
  f = f * f * (3.f - 2.f * f);
  uint32_t k = (uint32_t)(int)a.x + 379u * (uint32_t)(int)a.y + 104729u * (uint32_t)(int)a.z;
  V4 z0 = {pt_plasma_hash(k), pt_plasma_hash(k + 1u),
           pt_plasma_hash(k + 379u), pt_plasma_hash(k + 380u)};
  k += 104729u;
  V4 z1 = {pt_plasma_hash(k), pt_plasma_hash(k + 1u),
           pt_plasma_hash(k + 379u), pt_plasma_hash(k + 380u)};
  V4 v = z0 + f.z * (z1 - z0);
  V2 u = v.xz + f.x * (v.yw - v.xz);
  return lerp(u.x, u.y, f.y);
}

static inline void pt_apply_weather(const BsMatExt *ext, V wp, V n, float pitch,
                                    Surface *s, V *bump) {
  const uint32_t wf = ext->weather_flags;
  const float sc = hi(ext->mottle[3], 1.e-4f);
  if (wf & BS_WEATHER_MOTTLE) {
    V q = wp * sc;
    float fp = pitch * sc;
    float f0 = 1.f - smooth(.25f, .9f, fp);
    float f1 = 1.f - smooth(.25f, .9f, fp * 3.17f);
    float f2 = 1.f - smooth(.25f, .9f, fp * 11.3f);
    V4 n0 = f0 > 0.f ? pt_rock_noise(q) : (V4){0};
    V4 n1 = f1 > 0.f ? pt_rock_noise(q.yzx * 3.17f + .65f * n0.w).zxyw : (V4){0};
    V4 n2 = f2 > 0.f ? pt_rock_noise(q.zxy * 11.3f + .45f * n1.w).yzxw : (V4){0};
    float val = f0 * .55f * n0.w + f1 * .30f * n1.w + f2 * .15f * n2.w;
    if (ext->mottle[0] > 0.f) {
      V shift = rgb(1.f) + ext->mottle[0] * (rgb(1.15f * val) + v3(.08f, .01f, -.09f) * (f0 * n0.w));
      s->base = clip(s->base * vmax(rgb(.12f), shift));
    }
    if (ext->mottle[1] > 0.f)
      s->rough = sat(s->rough + ext->mottle[1] * (.65f * val + .25f * f1 * n1.w));
    if (ext->mottle[2] > 0.f) {
      V grad = f0 * .35f * n0.xyz + f1 * .45f * n1.xyz + f2 * .55f * n2.xyz;
      *bump -= ext->mottle[2] * (grad - n * dot(n, grad));
      float mb = lo(ext->mottle[2], 1.5f);
      float unres = (1.f - f2 * f2) * .04f * mb * mb;
      s->rough = sqrtf(sat(s->rough * s->rough + unres));
    }
  }
  if (wf & BS_WEATHER_GRIME) {
    float base_mask = 0.f;
    if (ext->grime[3] > 0.f && ext->weather_params[2] > 0.f) {
      float h = (wp.y - ext->grime_base_y) / hi(ext->weather_params[2], 1.e-4f);
      float gn = .65f * pt_rock_noise(wp * v3(1.8f, .9f, 1.8f) * sc).w
               + .35f * pt_rock_noise(wp * v3(6.1f, 2.7f, 6.1f) * sc).w;
      base_mask = ext->grime[3] * (1.f - smooth(0.f, 1.f, h + .55f * gn));
    }
    float streak_mask = 0.f;
    if (ext->weather_params[3] > 0.f) {
      float wall = smooth(.15f, .65f, 1.f - fabsf(n.y));
      if (wall > 0.f) {
        V sq_p = wp * v3(6.5f, .38f, 6.5f) * hi(ext->streak_scale, 1.e-4f);
        float s0 = pt_plasma_noise(sq_p);
        float s1 = pt_plasma_noise(sq_p * v3(2.7f, 1.6f, 2.7f) + v3(0.f, 1.3f * s0, 0.f));
        float drip = smooth(.46f, .78f, .62f * s0 + .38f * s1);
        streak_mask = ext->weather_params[3] * wall * drip;
      }
    }
    float gm = sat(base_mask + streak_mask * (1.f - base_mask));
    if (gm > 0.f) {
      s->base = mix(s->base, load3(ext->grime), gm);
      s->rough = lerp(s->rough, hi(s->rough, .86f), gm * .75f);
      s->metal *= 1.f - .85f * gm;
    }
  }
  if (wf & BS_WEATHER_TOP) {
    V up_raw = n + *bump;
    float up_len2 = dot(up_raw, up_raw);
    V up_n = up_len2 > 1.e-12f ? up_raw / sqrtf(up_len2) : n;
    float tn = .6f * pt_rock_noise(wp * (2.3f * sc) + v3(13.7f, 0.f, 7.1f)).w
             + .4f * pt_rock_noise(wp * (8.9f * sc)).w;
    float tm = ext->top[3] * smooth(ext->top_threshold - .18f, ext->top_threshold + .18f, up_n.y + .42f * tn);
    if (tm > 0.f) {
      s->base = mix(s->base, load3(ext->top), tm);
      s->rough = lerp(s->rough, ext->weather_params[1], tm);
      s->metal *= 1.f - tm;
      *bump *= 1.f - .35f * tm;
    }
  }
}
