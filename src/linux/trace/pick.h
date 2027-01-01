// Single-pixel CPU probe for `--pick x,y`: primary hit, exact shading/geometric
// normals, mirror reflection ray, and MIS-weighted per-light (diffuse/specular/coat)
// + environment + 1-bounce indirect attribution. Mirrors
// src/mac/shaders/pathtrace_pick.metal.inc using the shared CPU tracer.
#pragma once
#include "aperture.h"
#include "fire.h"
#include "reservoir.h"
#include "stellar.h"

enum {
  PtPickHeaderFloats = 48u,
  PtPickLightFloats = 16u,
  PtPickMaxLights = 64u,
  PtPickLightGrid = 4u,
  PtPickLightSamples = PtPickLightGrid * PtPickLightGrid,
  PtPickEnvSamples = 32u,
  PtPickBsdfSamples = 64u,
};

static inline float pick_as_f32(uint32_t u) {
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint32_t pick_as_u32(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return u;
}

static inline float pick_fract(float x) { return x - floorf(x); }

static inline V pick_fin3(V v) {
  return v3(isfinite(v.x) ? hi(0.f, v.x) : 0.f,
            isfinite(v.y) ? hi(0.f, v.y) : 0.f,
            isfinite(v.z) ? hi(0.f, v.z) : 0.f);
}

static inline V2 pick_r2(uint32_t i, uint32_t seed) {
  float k = (float)(i + 1u);
  return (V2){
    pick_fract(uniform(seed ^ 0x13579bdfu) + k * 0.7548776662f),
    pick_fract(uniform(seed ^ 0x2468ace0u) + k * 0.5698402909f),
  };
}

static inline V pick_r3(uint32_t i, uint32_t seed) {
  float k = (float)(i + 1u);
  return v3(
    pick_fract(uniform(seed ^ 0x11223344u) + k * 0.8191725134f),
    pick_fract(uniform(seed ^ 0x55667788u) + k * 0.6710436067f),
    pick_fract(uniform(seed ^ 0x99aabbccu) + k * 0.5497004779f)
  );
}

static inline float pick_angle_deg(V a, V b) {
  return acosf(bound(dot(a, b), -1.f, 1.f)) * (180.f / PI);
}

static inline bool pick_receives(const Lobes *l, V dir) {
  return l->fiber || l->through > 0.f || dot(l->frame.z, dir) > 0.f ||
         (l->coat > 0.f && dot(l->coat_frame.z, dir) > 0.f);
}

static inline V pick_light_origin(const Surface *s, const Lobes *l, V origin, V dir) {
  if (l->fiber) return pt_fiber_origin(s, dir);
  if (l->through > 0.f && dot(l->frame.z, dir) < 0.f) return pt_offset(s, -s->geometric);
  return origin;
}

static inline void pick_eval_split(const Lobes *l, V dir, V *diff, V *spec, V *coat, float *pdf) {
  Response r = pt_eval(l, dir);
  V rs = pick_fin3(r.spec);
  V rc = vmin(pick_fin3(pt_eval_coat(l, dir)), rs);
  *diff = pick_fin3(r.diffuse);
  *coat = rc;
  *spec = vmax(rgb(0.f), rs - rc);
  *pdf = isfinite(r.pdf) ? hi(0.f, r.pdf) : 0.f;
}

static inline float pick_panel_pdf(const Object *lamp, V origin, V dir, float dist) {
  if (pt_studio_backface(&lamp->m, -dir)) return 0.f;
  float projected = fabsf(dot(dir, lamp->m.z.xyz)) * lamp->area;
  return portal_density(lamp, origin, dir * dist) * sq(dist) / hi(1.e-15f, projected);
}

// Matches bs_material_id / bs_material_id_ext in src/mac/pathtrace_material_mac.m.
static uint32_t pick_material_id(const Material *m, uint32_t ext_id, const BsMatExt *ext) {
  const float *p = m->values;
  uint32_t key = 2166136261u;
  for (unsigned i = 0; i < DrawWords; ++i) {
    if (i < 16u && i % 4u != 3u) continue;
    if (i >= BS_DRAW_CLOSE_OFFSET && i < BS_DRAW_CLOSE_OFFSET + 16u) {
      if (i != BS_DRAW_CLOSE_OFFSET + 7u && !(i == BS_DRAW_CLOSE_OFFSET + 11u && p[i] > 0.f))
        continue;
    }
    uint32_t bits;
    memcpy(&bits, p + i, sizeof(bits));
    key = (key ^ bits) * 16777619u;
  }
  if (!ext_id || !ext) return key;
  key = (key ^ (0x9e3779b9u ^ ext_id)) * 16777619u;
  const uint8_t *raw = (const uint8_t *)ext;
  for (unsigned i = 0; i < BS_MAT_EXT_WORDS; ++i) {
    uint32_t word;
    memcpy(&word, raw + (size_t)i * sizeof(word), sizeof(word));
    key = (key ^ word) * 16777619u;
  }
  return key;
}

static inline V2 pick_hit_uv(const World *w, const Object *o, Hit h, const Surface *surf) {
  if (pt_is_sphere_hit(w, h.id)) return surf->mask.uv;
  const Mesh *mesh = o->canopy ? o->canopy : w->bank->meshes + o->mesh;
  const Span span = mesh->span;
  const uint32_t *tri = w->bank->indices + span.index + 3u * h.tri;
  const float *verts = mesh->posed ? mesh->posed : w->bank->vertices + 8u * span.start;
  const float *a = verts + 8u * tri[0];
  const float *b = verts + 8u * tri[1];
  const float *c = verts + 8u * tri[2];
  return (V2){
    a[6] + (b[6] - a[6]) * h.u + (c[6] - a[6]) * h.v,
    a[7] + (b[7] - a[7]) * h.u + (c[7] - a[7]) * h.v,
  };
}

static inline void pick_add_slot(float *slot, V ad, V as, V ac) {
  slot[5] += ad.x; slot[6] += ad.y; slot[7] += ad.z;
  slot[8] += as.x; slot[9] += as.y; slot[10] += as.z;
  slot[11] += ac.x; slot[12] += ac.y; slot[13] += ac.z;
  uint32_t fl = pick_as_u32(slot[3]);
  if (fl & 2u) slot[3] = pick_as_f32((fl & ~2u) | 4u);
}

static void pick_eval_lights(const World *w, const Surface *surf, const Lobes *m,
                             V pos, V origin, V refl, bool r_hit, uint32_t r_obj,
                             bool can_shade, float gain, float time, uint32_t seed,
                             uint32_t rep_lights, float *out) {
  for (uint32_t j = 0u; j < rep_lights; ++j) {
    const uint32_t lid = w->lights[j];
    const Object *lamp = &w->objects[lid];
    const Material *lm = &lamp->m;
    float *slot = out + PtPickHeaderFloats + j * PtPickLightFloats;
    const uint32_t kind = (uint32_t)lm->finish.w;
    V to_center = kind == 6u ? unit(-lm->z.xyz) : (lm->origin.xyz - pos);
    float angle_deg = dot(to_center, to_center) > 1.e-16f ? pick_angle_deg(refl, unit(to_center)) : 180.f;

    bool in_refl = false;
    if (kind == 6u) {
      in_refl = !r_hit && lm->cone.x < 1.f && dot(refl, -lm->z.xyz) >= lm->cone.x;
    } else if (kind != 8u && !pt_lamp_hidden_field(lm)) {
      in_refl = r_hit && r_obj == lid;
    }

    const bool is_delta = (kind == 8u) || (kind == 6u && lm->cone.x >= 1.f) || pt_lamp_hidden_field(lm);
    const bool point_delta = (kind == 8u && !(lm->lamp.z > 0.f));
    const uint32_t ns = (point_delta || (kind == 6u && lm->cone.x >= 1.f)) ? 1u : PtPickLightSamples;

    V acc_diff = rgb(0.f), acc_spec = rgb(0.f), acc_coat = rgb(0.f);
    float unocc_lum = 0.f, vis_sum = 0.f;
    uint32_t tested = 0u, unblocked = 0u, blocked = 0u;

    if (can_shade) {
      for (uint32_t s = 0u; s < ns; ++s) {
        V2 u = {0.5f, 0.5f};
        if (ns > 1u) {
          uint32_t sx = s % PtPickLightGrid, sy = s / PtPickLightGrid;
          V2 jit = pick_r2(s, seed ^ (j * 0x9e3779b9u));
          u = (V2){((float)sx + jit.x) / (float)PtPickLightGrid,
                   ((float)sy + jit.y) / (float)PtPickLightGrid};
        }
        V l = rgb(0.f), flux = rgb(0.f);
        float pl = 0.f, dist = 0.f, spec_scale = 1.f;
        unsigned ignore = 0u;
        if (kind == 4u) {
          V to = lm->origin.xyz - origin;
          float d2 = dot(to, to);
          if (d2 <= 0.f) continue;
          float height = cap_height(lm, to);
          float solid = TAU * height;
          if (solid <= 0.f) continue;
          float k = u.x * height;
          V2 ring = disk(u.y, hi(0.f, k * (2.f - k)));
          l = mul(basis(to / sqrtf(d2)), v3(ring.x, ring.y, 1.f - k));
          if (!pick_receives(m, l)) continue;
          pl = 1.f / solid;
          float along = dot(l, to);
          V lateral = to - along * l;
          dist = along - sqrtf(hi(0.f, sq(lm->x.x) - dot(lateral, lateral)));
          flux = pt_emitted(w, lamp, origin + l * dist, -l);
        } else if (kind == 8u) {
          V lo_p = pick_light_origin(surf, m, origin, lm->origin.xyz - origin);
          float d2 = 0.f, sgain = 1.f;
          if (lm->lamp.z > 0.f) {
            if (!pt_sample_point_sphere(lm, lo_p, u.x, u.y, &l, &dist, &d2, &sgain)) continue;
            V lo_s = pick_light_origin(surf, m, origin, l);
            if (lo_s.x != lo_p.x || lo_s.y != lo_p.y || lo_s.z != lo_p.z) {
              if (!pt_sample_point_sphere(lm, lo_s, u.x, u.y, &l, &dist, &d2, &sgain)) continue;
            }
          } else {
            V dd = lm->origin.xyz - lo_p;
            d2 = dot(dd, dd);
            if (d2 <= 0.f) continue;
            dist = sqrtf(d2);
            l = dd / dist;
          }
          flux = pt_point_flux(w->maps, lm, -l, d2) * sgain;
          spec_scale = lm->lamp.w;
          pl = 1.f;
          ignore = pt_lamp_ignore(lm, lid);
        } else if (kind == 6u) {
          float cosine = lm->cone.x;
          float height = hi(0.f, 1.f - cosine);
          l = -lm->z.xyz;
          dist = 1.e5f;
          if (height <= 0.f) {
            pl = 1.f;
            flux = lm->emit.xyz;
          } else {
            l = sphere_cap(l, cosine, u.x, u.y);
            pl = 1.f / (TAU * height);
            flux = lm->emit.xyz / (PI * height * (1.f + cosine));
          }
        } else {
          float density = 1.f;
          V pt = portal_draw(lamp, origin, u.x, u.y, &density);
          V lo_p = pick_light_origin(surf, m, origin, pt - origin);
          if (lo_p.x != origin.x || lo_p.y != origin.y || lo_p.z != origin.z) {
            density = 1.f;
            pt = portal_draw(lamp, lo_p, u.x, u.y, &density);
          }
          V dd = pt - lo_p;
          float d2 = dot(dd, dd);
          if (d2 <= 1.e-16f) continue;
          dist = sqrtf(d2);
          l = dd / dist;
          if (pt_studio_backface(lm, -l) || !pick_receives(m, l)) continue;
          flux = pt_emitted(w, lamp, pt, -l);
          spec_scale = pt_lamp_specular_scale(lm);
          ignore = pt_lamp_ignore(lm, lid);
          pl = density * d2 / hi(1.e-15f, fabsf(dot(l, lm->z.xyz)) * lamp->area);
        }
        if (pl <= 0.f || !pick_receives(m, l) || peak(flux) <= 0.f) continue;
        V fd, fs, fc;
        float fpdf;
        pick_eval_split(m, l, &fd, &fs, &fc, &fpdf);
        fs *= spec_scale;
        fc *= spec_scale;
        unocc_lum += lum(pick_fin3((fd + fs + fc) * (flux / pl))) / (float)ns;

        V lo_p = pick_light_origin(surf, m, origin, l);
        float start = m->fiber ? pt_fiber_exit(w, surf, m->m, (Ray){lo_p, l}, time, dist, Shadow) : 0.f;
        V tau = pt_visibility_from(w, lo_p, l, dist, time, start, ignore);
        float tv = sat(lum(tau));
        ++tested;
        vis_sum += tv;
        if (tv > 1.e-4f) ++unblocked; else ++blocked;

        if (peak(tau) > 0.f) {
          float w_mis = is_delta ? 1.f : mis((float)ns * pl, (float)PtPickBsdfSamples * fpdf);
          V k = (flux * tau) * (w_mis / (pl * (float)ns));
          acc_diff += pick_fin3(fd * k);
          acc_spec += pick_fin3(fs * k);
          acc_coat += pick_fin3(fc * k);
        }
      }
    }

    uint32_t flags = (in_refl ? 1u : 0u)
                   | ((tested > 0u && unblocked == 0u) ? 2u : 0u)
                   | ((unblocked > 0u && blocked > 0u) ? 4u : 0u);
    slot[0] = pick_as_f32(j);
    slot[1] = pick_as_f32(lid);
    slot[2] = pick_as_f32(kind);
    slot[3] = pick_as_f32(flags);
    slot[4] = angle_deg;
    slot[5] = acc_diff.x * gain; slot[6] = acc_diff.y * gain; slot[7] = acc_diff.z * gain;
    slot[8] = acc_spec.x * gain; slot[9] = acc_spec.y * gain; slot[10] = acc_spec.z * gain;
    slot[11] = acc_coat.x * gain; slot[12] = acc_coat.y * gain; slot[13] = acc_coat.z * gain;
    slot[14] = unocc_lum * gain;
    slot[15] = tested > 0u ? (vis_sum / (float)tested) : 0.f;
  }
}

static void pick_eval_env_and_bsdf(const World *w, const Surface *surf, const Lobes *m,
                                   V origin, uint32_t refl_mask, float pitch, float gain,
                                   float time, uint32_t seed, uint32_t rep_lights, float *out) {
  const float *c = w->c;
  const bool has_dome = w->dome != NULL && w->env_p > 0.f;
  V env_diff = rgb(0.f), env_spec = rgb(0.f), indirect = rgb(0.f);

  if (has_dome) {
    for (uint32_t s = 0u; s < PtPickEnvSamples; ++s) {
      V2 u = pick_r2(s, seed ^ 0x7f4a7c15u);
      V l = rgb(0.f);
      float p_joint = 0.f;
      V flux = pt_env_sample(w, u.x, u.y, &l, &p_joint);
      float p_dome = p_joint / hi(1.e-8f, w->env_p);
      if (p_dome <= 0.f || !pick_receives(m, l) || peak(flux) <= 0.f) continue;
      V fd, fs, fc;
      float fpdf;
      pick_eval_split(m, l, &fd, &fs, &fc, &fpdf);
      V lo_p = pick_light_origin(surf, m, origin, l);
      float start = m->fiber ? pt_fiber_exit(w, surf, m->m, (Ray){lo_p, l}, time, 1.e5f, Shadow) : 0.f;
      V tau = pt_visibility_from(w, lo_p, l, 1.e5f, time, start, 0u);
      if (peak(tau) <= 0.f) continue;
      float w_mis = mis((float)PtPickEnvSamples * p_dome, (float)PtPickBsdfSamples * fpdf);
      V k = (flux * tau) * (w_mis / (p_dome * (float)PtPickEnvSamples));
      env_diff += pick_fin3(fd * k);
      env_spec += pick_fin3((fs + fc) * k);
    }
  }

  const float inv_n = 1.f / (float)PtPickBsdfSamples;
  for (uint32_t s = 0u; s < PtPickBsdfSamples; ++s) {
    V r3 = pick_r3(s, seed ^ 0x3c6ef372u);
    V wi = pt_scatter(m, r3.x, r3.y, r3.z);
    if (!finite3(wi) || dot(wi, wi) < 1.e-12f) continue;
    wi = unit(wi);
    if (!pick_receives(m, wi)) continue;
    V fd, fs, fc;
    float fpdf;
    pick_eval_split(m, wi, &fd, &fs, &fc, &fpdf);
    if (fpdf <= 1.e-12f) continue;
    V lo_p = pick_light_origin(surf, m, origin, wi);
    Ray br = {lo_p, wi};
    float start = m->fiber ? pt_fiber_exit(w, surf, m->m, br, time, FLT_MAX, refl_mask) : 0.f;
    Hit bh = pt_hit(w, br, time, refl_mask, start, FLT_MAX);
    if (!found(bh)) {
      V sky = load3(c + BS_CAM_SKY_R);
      if (c[BS_CAM_ZENITH_R] || c[BS_CAM_ZENITH_G] || c[BS_CAM_ZENITH_B])
        sky += load3(c + BS_CAM_ZENITH_R) * powf(sat(wi.y), c[BS_CAM_DOME_POWER]);
      if (has_dome) {
        float p_joint = 0.f;
        V el = pt_env(w, wi, &p_joint);
        float p_dome = p_joint / hi(1.e-8f, w->env_p);
        sky += el * mis((float)PtPickBsdfSamples * fpdf, (float)PtPickEnvSamples * p_dome);
      }
      V k = sky * (inv_n / fpdf);
      env_diff += pick_fin3(fd * k);
      env_spec += pick_fin3((fs + fc) * k);
      for (uint32_t j = 0u; j < rep_lights; ++j) {
        const Material *sun = &w->objects[w->lights[j]].m;
        if (sun->finish.w != 6.f || sun->cone.x >= 1.f) continue;
        if (dot(wi, -sun->z.xyz) < sun->cone.x) continue;
        float height = 1.f - sun->cone.x;
        float pl = 1.f / (TAU * height);
        V le = sun->emit.xyz / (PI * height * (1.f + sun->cone.x));
        float w_mis = mis((float)PtPickBsdfSamples * fpdf, (float)PtPickLightSamples * pl);
        V lk = le * (w_mis * inv_n * gain / fpdf);
        pick_add_slot(out + PtPickHeaderFloats + j * PtPickLightFloats,
                      pick_fin3(fd * lk), pick_fin3(fs * lk), pick_fin3(fc * lk));
      }
      continue;
    }

    const Object *ho = &w->objects[bh.id];
    const Material *hm = &ho->m;
    V hp = lo_p + wi * bh.t;
    if (hm->finish.w > 0.f) {
      uint32_t slot_idx = rep_lights;
      for (uint32_t j = 0u; j < rep_lights; ++j) {
        if (w->lights[j] == bh.id) { slot_idx = j; break; }
      }
      if (slot_idx < rep_lights) {
        uint32_t kind = (uint32_t)hm->finish.w;
        V le = rgb(0.f);
        float pl = 0.f;
        if (kind == 4u) {
          float solid = TAU * cap_height(hm, hm->origin.xyz - lo_p);
          if (solid > 0.f) {
            pl = 1.f / solid;
            le = pt_emitted(w, ho, hp, -wi);
          }
        } else if (kind != 8u && !pt_lamp_hidden_field(hm)) {
          le = pt_emitted(w, ho, hp, -wi);
          pl = pick_panel_pdf(ho, lo_p, wi, bh.t);
        }
        if (pl > 0.f && peak(le) > 0.f) {
          float w_mis = mis((float)PtPickBsdfSamples * fpdf, (float)PtPickLightSamples * pl);
          V lk = le * (w_mis * inv_n * gain / fpdf);
          float ss = pt_lamp_specular_scale(hm);
          pick_add_slot(out + PtPickHeaderFloats + slot_idx * PtPickLightFloats,
                        pick_fin3(fd * lk), pick_fin3(fs * (lk * ss)), pick_fin3(fc * (lk * ss)));
        }
      }
      continue;
    }

    V thr = (fd + fs + fc) * (inv_n / fpdf);
    if (hm->medium.w <= 1.f && peak(hm->emit.xyz) > 0.f && hm->pbr.y == 0.f) {
      indirect += pick_fin3(thr * hm->emit.xyz);
      continue;
    }
    if (w->light_count > 0u || has_dome) {
      float bw = pitch + bh.t * hi(0.01f, surf->rough);
      Surface hs = pt_surface(w, bh, br, time, bw, basis(wi), false, false);
      if (peak(hs.emission) > 0.f) indirect += pick_fin3(thr * hs.emission);
      Lobes hl = pt_finish(hm, &hs, -wi);
      V u3 = pick_r3(s, seed ^ 0xa54ff53au);
      Candidate prop = pt_proposal(w, &hs, &hl, u3, true);
      if (peak(prop.flux) > 0.f) {
        V hit_l = pt_connect(w, prop, 1.f, time, seed ^ (s * 0x85ebca6bu), &hs, &hl, NULL);
        indirect += pick_fin3(thr * hit_l);
      }
    }
  }

  out[37] = env_diff.x * gain; out[38] = env_diff.y * gain; out[39] = env_diff.z * gain;
  out[40] = env_spec.x * gain; out[41] = env_spec.y * gain; out[42] = env_spec.z * gain;
  out[43] = indirect.x * gain; out[44] = indirect.y * gain; out[45] = indirect.z * gain;
}

const char *pt_pick(Scene *s, const uint32_t *ext_of_draw, uint64_t neod,
                    unsigned w, unsigned h, unsigned px, unsigned py,
                    float *out, uint64_t out_len) {
  const uint64_t need = (uint64_t)PtPickHeaderFloats + (uint64_t)PtPickMaxLights * PtPickLightFloats;
  if (!s || !out || out_len < need || !w || !h || px >= w || py >= h)
    return "invalid Scene3D pick bounds or output buffer";
  memset(out, 0, (size_t)need * sizeof(float));

  const float *c = s->packet;
  if (s->fire) {
    bool active = false;
    for (unsigned k = CameraWords; k < s->stride; k += DrawWords)
      active |= c[k + BS_DRAW_KIND_SLOT] == BS_DRAW_PLUME;
    if (!active) pt_quench(s);
  }

  World world;
  const char *err = pt_world(&world, s, c);
  if (err) {
    pt_release(&world);
    return err;
  }
  if (world.count == 0u && world.sphere_clouds == 0u) {
    pt_release(&world);
    return NULL;
  }

  for (unsigned j = 0; j < world.count + world.sphere_clouds; ++j) {
    const Object *jo = &world.objects[j];
    const Material *jm = &jo->m;
    if (jm->finish.w) continue;
    const BsMatExt *me = jo->ext;
    const bool painted = j < world.count &&
        ((jo->canopy ? jo->canopy : &world.bank->meshes[jo->mesh])->span.count & PaintBit) != 0u;
    if ((jm->film.w != 1.f && jm->surface.z > 0.f) || jm->emit.w || jm->finish.x ||
        jm->pbr.x != 0.f || jm->pbr.z != 0.f || painted || (me && me->present_bits)) {
      pt_init_ggx();
      break;
    }
  }
  pt_init_samples();

  const float time = 0.5f;
  const Lens lens = pt_lens(c, time);
  const V d = unit(axis_ray(lens, (float)px + 0.5f, (float)py + 0.5f, (int)w, (int)h));
  const float expv = c[BS_CAM_EXPOSURE];
  out[29] = lens.eye.x; out[30] = lens.eye.y; out[31] = lens.eye.z;
  out[47] = expv;

  const uint32_t seed = 0x51a7e1du ^ hash32(py * w + px);
  if (world.alpha) pt_set_coverage_key(seed);
  const Ray primary = {lens.eye, d};
  Hit hit = pt_hit(&world, primary, time, Primary, 0.f, FLT_MAX);
  if (!found(hit)) {
    out[0] = 0.f;
    out[23] = -d.x; out[24] = -d.y; out[25] = -d.z;
    out[34] = pick_as_f32(~0u);
    pt_release(&world);
    return NULL;
  }

  const Object *o = &world.objects[hit.id];
  const V pos = lens.eye + d * hit.t;
  const V v = -d;
  const float pitch = hit.t * (2.f * lens.slope / (float)h);
  const Axes cam_axes = {lens.right, lens.up, lens.fwd};
  const Surface surf = pt_surface(&world, hit, primary, time, pitch, cam_axes, true, true);
  const V2 uv = pick_hit_uv(&world, o, hit, &surf);
  const V n = surf.frame.z;
  const V refl = unit(reflect(d, n));
  const Lobes m = pt_finish(&o->m, &surf, v);
  const V origin = m.fiber ? pos : offset_err(pos, surf.geometric, surf.err);
  const uint32_t refl_mask = reflection_mask(&o->m);

  Hit rh = pt_hit(&world, (Ray){origin, refl}, time, refl_mask, 0.f, FLT_MAX);
  const bool r_hit = found(rh);
  uint32_t r_flags = 0u, r_draw_id = ~0u;
  float r_dist = 0.f;
  if (r_hit) {
    const Material *rm = &world.objects[rh.id].m;
    r_flags |= 1u;
    if (rm->finish.w > 0.f) r_flags |= 2u;
    if (rm->finish.w > 0.f || (rm->medium.w <= 1.f && peak(rm->emit.xyz) > 0.f)) r_flags |= 4u;
    r_draw_id = rh.id;
    r_dist = rh.t;
  }

  const uint32_t n_lights = world.light_count;
  const uint32_t rep_lights = n_lights < PtPickMaxLights ? n_lights : PtPickMaxLights;
  const uint32_t ext_id = (ext_of_draw && hit.id < neod) ? ext_of_draw[hit.id] : 0u;

  out[0] = 1.f;
  out[1] = pos.x; out[2] = pos.y; out[3] = pos.z;
  out[4] = n.x; out[5] = n.y; out[6] = n.z;
  out[7] = surf.geometric.x; out[8] = surf.geometric.y; out[9] = surf.geometric.z;
  out[10] = hit.t;
  out[11] = pick_as_f32(hit.id);
  out[12] = pick_as_f32((uint32_t)o->m.finish.z);
  out[13] = pick_as_f32(pick_material_id(&o->m, ext_id, o->ext));
  out[14] = uv.x; out[15] = uv.y;
  out[16] = surf.base.x; out[17] = surf.base.y; out[18] = surf.base.z;
  out[19] = surf.rough;
  out[20] = surf.metal;
  out[21] = o->m.finish.w == 0.f ? surf.coat : 0.f;
  out[22] = surf.coat_rough;
  out[23] = v.x; out[24] = v.y; out[25] = v.z;
  out[26] = refl.x; out[27] = refl.y; out[28] = refl.z;
  out[32] = pick_as_f32(n_lights);
  out[33] = pick_as_f32(rep_lights);
  out[34] = pick_as_f32(r_draw_id);
  out[35] = pick_as_f32(r_flags);
  out[36] = r_dist;
  out[46] = r_hit ? 0.f : 1.f;

  const float gain = expv > 0.f ? expv : 1.f;
  const bool can_shade = o->m.finish.w <= 0.f;
  pick_eval_lights(&world, &surf, &m, pos, origin, refl, r_hit, rh.id,
                   can_shade, gain, time, seed, rep_lights, out);
  if (can_shade)
    pick_eval_env_and_bsdf(&world, &surf, &m, origin, refl_mask, pitch, gain,
                           time, seed, rep_lights, out);

  pt_release(&world);
  return NULL;
}
