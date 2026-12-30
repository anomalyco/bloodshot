// Validated analytic SphereCloud3D storage, binned-SAH BVH traversal, and
// equirectangular PBR shading for the Linux/Windows CPU path tracer.
// Mirrors src/mac/pathtrace_spheres_mac.m and
// src/mac/shaders/pathtrace_spheres.metal.inc (zero cost when absent).
#include "transport.h"
#include <stdio.h>

#pragma GCC visibility push(hidden)

enum { PtSphereMaxClouds = 4096 };

typedef struct {
  uint32_t first, count, mask;
} PtSphereCloud;

typedef struct {
  V x, y, z, origin;
  float scale;
  bool ident;
} PtSphereXform;

typedef struct PtSpheres {
  V4 *pos_r;          // world-space (cx, cy, cz, radius); radius <= 0 marks overflowed entry
  V4 *ext0;           // optional world-space (vel.xyz, stretch)
  V4 *ext1;           // optional world-space unit (axis.xyz, 0)
  uint32_t *tint;     // optional packed linear RGBA8 tint
  V4 *rot;            // optional normalized cloud-local Hamilton quat (qx, qy, qz, qw)
  PtSphereCloud *clouds;
  Material *mats;
  Tree tree;
  uint32_t total, cloud_count, union_mask;
  bool mixed_mask, has_ext, has_rot, any_vel;
  uint64_t version;
} PtSpheres;

static _Thread_local PtSpheres *pending_sp;
static _Thread_local bool pending_sp_set;
static _Thread_local Scene *last_sp_scene;
static _Thread_local uint64_t sp_seq;

static inline uint32_t sp_f32_bits(float v) {
  uint32_t b;
  memcpy(&b, &v, sizeof b);
  return b;
}

static inline float sp_u32_f32(uint32_t b) {
  float v;
  memcpy(&v, &b, sizeof v);
  return v;
}

static inline bool sp_finite_bits(uint32_t b) {
  return (b & 0x7f800000u) < 0x7f800000u;
}

static void sp_free(PtSpheres *t) {
  if (!t) return;
  pt_free_tree(&t->tree);
  free(t->pos_r);
  free(t->ext0);
  free(t->ext1);
  free(t->tint);
  free(t->rot);
  free(t->clouds);
  free(t->mats);
  free(t);
}

static const char *sp_check_xform(const Material *m, PtSphereXform *out) {
  const V x = m->x.xyz, y = m->y.xyz, z = m->z.xyz, tr = m->origin.xyz;
  const float lx = norm(x), ly = norm(y), lz = norm(z);
  if (!(lx > 1.e-6f) || !(ly > 1.e-6f) || !(lz > 1.e-6f) || !isfinite(lx + ly + lz))
    return "SphereCloud3D requires a non-singular transform";
  const float tol = 1.e-3f * lx;
  if (fabsf(lx - ly) > tol || fabsf(lx - lz) > tol)
    return "SphereCloud3D requires a uniform scale transform";
  const float inv = 1.f / lx;
  const V ux = x * inv, uy = y * inv, uz = z * inv;
  if (fabsf(dot(ux, uy)) > 1.e-3f || fabsf(dot(uy, uz)) > 1.e-3f || fabsf(dot(uz, ux)) > 1.e-3f)
    return "SphereCloud3D requires an orthogonal transform (no shear)";
  const bool ident = (lx == 1.f &&
                      x.x == 1.f && x.y == 0.f && x.z == 0.f &&
                      y.x == 0.f && y.y == 1.f && y.z == 0.f &&
                      z.x == 0.f && z.y == 0.f && z.z == 1.f &&
                      tr.x == 0.f && tr.y == 0.f && tr.z == 0.f);
  *out = (PtSphereXform){x, y, z, tr, lx, ident};
  return NULL;
}

static const char *sp_validate_entries(const float *spheres, const uint32_t *ext,
                                       const uint32_t *rot_src, uint32_t first, uint32_t cnt,
                                       bool has_ext, bool has_rot) {
  const float *src = spheres + (uint64_t)first * 4u;
  for (uint32_t i = 0; i < cnt; ++i) {
    const float r = src[(size_t)i * 4u + 3u];
    if (!sp_finite_bits(sp_f32_bits(src[(size_t)i * 4u + 0u])) ||
        !sp_finite_bits(sp_f32_bits(src[(size_t)i * 4u + 1u])) ||
        !sp_finite_bits(sp_f32_bits(src[(size_t)i * 4u + 2u])) ||
        !sp_finite_bits(sp_f32_bits(r)) || !(r > 0.f))
      return "SphereCloud3D sphere has non-finite coordinate or radius <= 0";
  }
  if (has_ext) {
    const uint32_t *es = ext + (uint64_t)first * 8u;
    for (uint32_t i = 0; i < cnt; ++i) {
      const uint32_t *e = es + (size_t)i * 8u;
      bool fin = true;
      for (uint32_t k = 0; k < 7u; ++k) fin &= sp_finite_bits(e[k]);
      const float stretch = sp_u32_f32(e[3]);
      const double ax = sp_u32_f32(e[4]), ay = sp_u32_f32(e[5]), az = sp_u32_f32(e[6]);
      const double al2 = ax * ax + ay * ay + az * az;
      if (!fin || !(stretch >= 1.e-4f && stretch <= 1.e4f) || !(al2 > 1.e-12) || !isfinite(al2))
        return "SphereCloud3D ext has non-finite field, invalid stretch, or zero axis";
    }
  }
  if (has_rot) {
    const uint32_t *rs = rot_src + (uint64_t)first * 4u;
    for (uint32_t i = 0; i < cnt; ++i) {
      const uint32_t *q = rs + (size_t)i * 4u;
      if (!sp_finite_bits(q[0]) || !sp_finite_bits(q[1]) ||
          !sp_finite_bits(q[2]) || !sp_finite_bits(q[3]))
        return "SphereCloud3D rotation has non-finite component";
    }
  }
  return NULL;
}

static void sp_pack_cloud(PtSpheres *t, Box *boxes, const PtSphereXform *xf,
                          const float *spheres, const uint32_t *ext, const uint32_t *rot_src,
                          uint32_t src_first, uint32_t dst_first, uint32_t cnt) {
  const float *src = spheres + (uint64_t)src_first * 4u;
  const uint32_t *es = t->has_ext ? ext + (uint64_t)src_first * 8u : NULL;
  const uint32_t *rs = t->has_rot ? rot_src + (uint64_t)src_first * 4u : NULL;
  for (uint32_t i = 0; i < cnt; ++i) {
    const uint32_t dst = dst_first + i;
    V c = v3(src[(size_t)i * 4u + 0u], src[(size_t)i * 4u + 1u], src[(size_t)i * 4u + 2u]);
    float r = src[(size_t)i * 4u + 3u];
    if (!xf->ident) {
      c = xf->x * c.x + xf->y * c.y + xf->z * c.z + xf->origin;
      r *= xf->scale;
    }
    bool ok = finite3(c) && isfinite(r) && r > 0.f;
    V bmin = c - rgb(r), bmax = c + rgb(r);
    if (t->has_ext) {
      const uint32_t *e = es + (size_t)i * 8u;
      V vel = v3(sp_u32_f32(e[0]), sp_u32_f32(e[1]), sp_u32_f32(e[2]));
      const float k = sp_u32_f32(e[3]);
      V a = v3(sp_u32_f32(e[4]), sp_u32_f32(e[5]), sp_u32_f32(e[6]));
      if (!xf->ident) {
        vel = xf->x * vel.x + xf->y * vel.y + xf->z * vel.z;
        a = xf->x * a.x + xf->y * a.y + xf->z * a.z;
      }
      const float al2 = dot(a, a);
      a = (al2 > 0.f && isfinite(al2)) ? a / sqrtf(al2) : v3(0.f, 1.f, 0.f);
      t->ext0[dst] = (V4){vel.x, vel.y, vel.z, k};
      t->ext1[dst] = (V4){a.x, a.y, a.z, 0.f};
      t->tint[dst] = e[7];
      if (vel.x != 0.f || vel.y != 0.f || vel.z != 0.f) t->any_vel = true;
      if (ok) {
        // Exact, cancellation-free spheroid half-extent: r * sqrt((1 - u_i^2) + k^2 * u_i^2).
        const V u2 = a * a;
        const V h = r * sqrt3(vmax(rgb(0.f), rgb(1.f) - u2) + (k * k) * u2);
        const V half_v = 0.5f * vabs(vel);
        const V pad = h * 1.e-5f + half_v * 1.e-6f;
        bmin = c - half_v - h - pad;
        bmax = c + half_v + h + pad;
        ok = finite3(vel) && isfinite(k) && k > 0.f && finite3(a);
      }
    }
    if (t->has_rot) {
      const uint32_t *rq = rs + (size_t)i * 4u;
      V4 q = {sp_u32_f32(rq[0]), sp_u32_f32(rq[1]), sp_u32_f32(rq[2]), sp_u32_f32(rq[3])};
      const float qm = hi(hi(fabsf(q.x), fabsf(q.y)), hi(fabsf(q.z), fabsf(q.w)));
      if (qm > 1.e-6f && isfinite(qm)) {
        const V4 qs = q * (1.f / qm);
        q = qs / sqrtf(qdot(qs, qs));
      } else {
        q = (V4){0.f, 0.f, 0.f, 1.f};
      }
      t->rot[dst] = q;
    }
    if (ok && finite3(bmin) && finite3(bmax)) {
      t->pos_r[dst] = (V4){c.x, c.y, c.z, r};
      boxes[dst] = (Box){bmin, bmax};
    } else {
      // Degenerate/overflowed after transform: skip cleanly during traversal.
      t->pos_r[dst] = (V4){0.f, 0.f, 0.f, 0.f};
      boxes[dst] = (Box){rgb(0.f), rgb(0.f)};
    }
  }
}

static const char *sp_parse(const float *spheres, uint64_t ns,
                            const uint32_t *ext, uint64_t ne,
                            const uint32_t *spans, uint64_t nsp,
                            const float *materials, uint64_t nm,
                            PtSpheres **out) {
  if (out) *out = NULL;
  if (ns == 0u && ne == 0u && nsp == 0u && nm == 0u) return NULL;
  if ((ns > 0u && !spheres) || (ne > 0u && !ext) || (nsp > 0u && !spans) || (nm > 0u && !materials))
    return "invalid SphereCloud3D slice";
  if ((ns % 4u) != 0u || (nsp % 2u) != 0u)
    return "SphereCloud3D expects 4 floats per sphere and 2 u32s per span";
  const uint64_t raw_spheres = ns / 4u;
  const uint64_t raw_clouds = nsp / 2u;
  if (raw_spheres > (uint64_t)UINT32_MAX / 16u)
    return "SphereCloud3D sphere count overflow";
  const bool has_ext = raw_spheres > 0u && (ne == raw_spheres * 8u || ne == raw_spheres * 12u);
  const bool has_rot = raw_spheres > 0u && (ne == raw_spheres * 4u || ne == raw_spheres * 12u);
  if (ne != 0u && !has_ext && !has_rot)
    return "SphereCloud3D ext expects 0, 4, 8, or 12 u32s per sphere";
  const uint32_t *rot_src = has_rot ? (ext + (has_ext ? raw_spheres * 8u : 0u)) : NULL;
  if (raw_clouds > UINT64_MAX / (uint64_t)DrawWords || nm != raw_clouds * (uint64_t)DrawWords)
    return "SphereCloud3D material count does not match span count";
  if (raw_clouds > PtSphereMaxClouds)
    return "SphereCloud3D exceeds maximum cloud count";
  if (raw_clouds == 0u || raw_spheres == 0u) {
    for (uint64_t c = 0; c < raw_clouds; ++c) {
      if (spans[c * 2u] != 0u || spans[c * 2u + 1u] != 0u)
        return "SphereCloud3D span outside empty sphere buffer";
    }
    return NULL;
  }

  Material *tmp_mats = calloc((size_t)raw_clouds, sizeof *tmp_mats);
  PtSphereCloud *tmp_clouds = calloc((size_t)raw_clouds, sizeof *tmp_clouds);
  PtSphereXform *tmp_xforms = calloc((size_t)raw_clouds, sizeof *tmp_xforms);
  uint32_t *tmp_src_first = calloc((size_t)raw_clouds, sizeof *tmp_src_first);
  if (!tmp_mats || !tmp_clouds || !tmp_xforms || !tmp_src_first) {
    free(tmp_mats); free(tmp_clouds); free(tmp_xforms); free(tmp_src_first);
    return "SphereCloud3D metadata allocation failed";
  }

  uint32_t out_clouds = 0u, total_packed = 0u, union_mask = 0u, first_mask = 0u;
  bool mixed_mask = false;
  const char *err = NULL;
  static _Thread_local char msg[384];

  for (uint64_t c = 0; c < raw_clouds; ++c) {
    const uint32_t first = spans[c * 2u];
    const uint32_t cnt = spans[c * 2u + 1u];
    if ((uint64_t)first > raw_spheres || (uint64_t)cnt > raw_spheres - (uint64_t)first) {
      err = "SphereCloud3D span outside sphere buffer";
      break;
    }
    const float *rec = materials + c * (uint64_t)DrawWords;
    for (unsigned k = 0; k < DrawWords; ++k) {
      if (!isfinite(rec[k])) { err = "non-finite SphereCloud3D material parameter"; break; }
    }
    if (err) break;
    Material m;
    memcpy(&m, rec, sizeof m);
    if (m.finish.w != (float)BS_DRAW_INSTANCE) {
      err = "SphereCloud3D material must be an ordinary instance";
      break;
    }
    if (m.close_x.w != 0.f) {
      err = "SphereCloud3D does not support burning/fire surface modes";
      break;
    }
    if (m.cone.w == 6.f) {
      err = "SphereCloud3D does not support fiber materials";
      break;
    }
    const float tag = fabsf(m.pbr.w) - 1.f;
    const float alpha_bind = tag >= BS_DRAW_HOLDOUT_BIT ? tag - BS_DRAW_HOLDOUT_BIT : tag;
    if (alpha_bind != 0.f) {
      err = "SphereCloud3D does not support alpha_map";
      break;
    }
    char why[256];
    if (!pt_material_validate(&m, why, sizeof why)) {
      snprintf(msg, sizeof msg, "invalid SphereCloud3D material (cloud %llu: %s)",
               (unsigned long long)c, why);
      err = msg;
      break;
    }
    PtSphereXform xf;
    if ((err = sp_check_xform(&m, &xf))) break;
    if (cnt == 0u) continue;
    if ((err = sp_validate_entries(spheres, ext, rot_src, first, cnt, has_ext, has_rot))) break;
    if ((uint64_t)total_packed + (uint64_t)cnt > (uint64_t)UINT32_MAX / 16u) {
      err = "SphereCloud3D packed sphere count overflow";
      break;
    }
    const uint32_t mask = ((uint32_t)m.origin.w & 1u) ? 0xffu : 0xfeu;
    if (out_clouds == 0u) first_mask = mask;
    else if (mask != first_mask) mixed_mask = true;
    union_mask |= mask;

    tmp_mats[out_clouds] = m;
    tmp_clouds[out_clouds] = (PtSphereCloud){total_packed, cnt, mask};
    tmp_xforms[out_clouds] = xf;
    tmp_src_first[out_clouds] = first;
    total_packed += cnt;
    ++out_clouds;
  }

  if (err || !out || out_clouds == 0u) {
    free(tmp_mats); free(tmp_clouds); free(tmp_xforms); free(tmp_src_first);
    return err;
  }
  if ((uint64_t)total_packed > SIZE_MAX / (2u * sizeof(Node)) ||
      (uint64_t)total_packed > SIZE_MAX / sizeof(Box)) {
    free(tmp_mats); free(tmp_clouds); free(tmp_xforms); free(tmp_src_first);
    return "SphereCloud3D sphere count overflow";
  }

  PtSpheres *t = calloc(1, sizeof *t);
  Box *boxes = malloc((size_t)total_packed * sizeof *boxes);
  if (!t || !boxes) {
    free(boxes); sp_free(t);
    free(tmp_mats); free(tmp_clouds); free(tmp_xforms); free(tmp_src_first);
    return "SphereCloud3D buffer allocation failed";
  }
  t->total = total_packed;
  t->cloud_count = out_clouds;
  t->union_mask = union_mask;
  t->mixed_mask = mixed_mask;
  t->has_ext = has_ext;
  t->has_rot = has_rot;
  t->pos_r = malloc((size_t)total_packed * sizeof *t->pos_r);
  if (has_ext) {
    t->ext0 = malloc((size_t)total_packed * sizeof *t->ext0);
    t->ext1 = malloc((size_t)total_packed * sizeof *t->ext1);
    t->tint = malloc((size_t)total_packed * sizeof *t->tint);
  }
  if (has_rot) t->rot = malloc((size_t)total_packed * sizeof *t->rot);
  t->clouds = malloc((size_t)out_clouds * sizeof *t->clouds);
  t->mats = malloc((size_t)out_clouds * sizeof *t->mats);
  if (!t->pos_r || (has_ext && (!t->ext0 || !t->ext1 || !t->tint)) ||
      (has_rot && !t->rot) || !t->clouds || !t->mats) {
    free(boxes); sp_free(t);
    free(tmp_mats); free(tmp_clouds); free(tmp_xforms); free(tmp_src_first);
    return "SphereCloud3D buffer allocation failed";
  }
  memcpy(t->clouds, tmp_clouds, (size_t)out_clouds * sizeof *t->clouds);
  memcpy(t->mats, tmp_mats, (size_t)out_clouds * sizeof *t->mats);
  for (uint32_t c = 0; c < out_clouds; ++c) {
    sp_pack_cloud(t, boxes, &tmp_xforms[c], spheres, ext, rot_src,
                  tmp_src_first[c], tmp_clouds[c].first, tmp_clouds[c].count);
  }
  free(tmp_mats); free(tmp_clouds); free(tmp_xforms); free(tmp_src_first);

  const bool built = pt_build(&t->tree, boxes, total_packed);
  free(boxes);
  if (!built) {
    sp_free(t);
    return "SphereCloud3D BVH build failed";
  }
  t->version = ++sp_seq ? sp_seq : ++sp_seq;
  *out = t;
  return NULL;
}

static bool sp_mat_has_any_map(const Material *m) {
  return m->maps.x != 0.f || m->maps.y != 0.f || m->maps.z != 0.f || m->y.w != 0.f ||
         m->pbr.x != 0.f || m->pbr.y != 0.f || m->pbr.z != 0.f || m->scatter.w != 0.f ||
         m->aux_maps.x != 0.f || m->aux_maps.y != 0.f || m->aux_maps.z != 0.f;
}

static const char *sp_bind(Maps *maps, const PtSpheres *t, bool *bound_any) {
  if (bound_any) *bound_any = false;
  if (!t) return NULL;
  for (uint32_t c = 0; c < t->cloud_count; ++c) {
    const Material *m = &t->mats[c];
    if (!sp_mat_has_any_map(m)) continue;
    if (!maps) return "unknown Scene3D map";
    const char *err = pt_bind(maps, m, true);
    if (err) return err;
    if (bound_any) *bound_any = true;
  }
  return NULL;
}

void pt_spheres_clear_pending(void) {
  sp_free(pending_sp);
  pending_sp = NULL;
  pending_sp_set = false;
}

const char *pt_spheres_pending(const float *spheres, uint64_t ns,
                               const uint32_t *ext, uint64_t ne,
                               const uint32_t *spans, uint64_t nsp,
                               const float *materials, uint64_t nm) {
  pt_spheres_clear_pending();
  PtSpheres *parsed = NULL;
  const char *err = sp_parse(spheres, ns, ext, ne, spans, nsp, materials, nm, &parsed);
  if (err) return err;
  pending_sp = parsed;
  pending_sp_set = true;
  return NULL;
}

const char *pt_spheres_bind_pending(Maps *maps) {
  if (!pending_sp_set || !pending_sp) return NULL;
  return sp_bind(maps, pending_sp, NULL);
}

void pt_spheres_reset(Scene *s) {
  if (s->spheres) {
    sp_free(s->spheres);
    s->spheres = NULL;
  }
  if (last_sp_scene == s) last_sp_scene = NULL;
}

void pt_spheres_commit(Scene *s) {
  if (pending_sp_set) {
    s->spheres = pending_sp;
    pending_sp = NULL;
    pending_sp_set = false;
  } else {
    last_sp_scene = s;
  }
}

const char *pt_spheres_stage(const float *spheres, uint64_t ns,
                             const uint32_t *ext, uint64_t ne,
                             const uint32_t *spans, uint64_t nsp,
                             const float *materials, uint64_t nm) {
  if (last_sp_scene && last_sp_scene->spheres) {
    sp_free(last_sp_scene->spheres);
    last_sp_scene->spheres = NULL;
  }
  const char *err = sp_parse(spheres, ns, ext, ne, spans, nsp, materials, nm,
                             last_sp_scene ? &last_sp_scene->spheres : NULL);
  if (err || !last_sp_scene || !last_sp_scene->spheres) return err;
  bool bound_any = false;
  err = sp_bind(last_sp_scene->maps, last_sp_scene->spheres, &bound_any);
  if (!err && bound_any) err = pt_maps_flush(last_sp_scene->maps);
  if (err) {
    pt_maps_discard(last_sp_scene->maps);
    sp_free(last_sp_scene->spheres);
    last_sp_scene->spheres = NULL;
    return err;
  }
  if (bound_any) pt_retain(last_sp_scene->maps);
  return NULL;
}

uint32_t pt_spheres_cloud_count(const PtSpheres *sp) {
  return sp ? sp->cloud_count : 0u;
}

uint64_t pt_spheres_version(const PtSpheres *sp) {
  return sp ? sp->version : 0ull;
}

void pt_spheres_attach(World *w, const Scene *s, bool *sweep) {
  const PtSpheres *sp = s->spheres;
  if (!sp || !sp->cloud_count) return;
  w->spheres = sp;
  w->sphere_clouds = sp->cloud_count;
  if (sweep && sp->any_vel) *sweep = true;
  for (uint32_t c = 0; c < sp->cloud_count; ++c) {
    const uint32_t ord = w->count + c;
    Object *o = w->objects + ord;
    o->m = sp->mats[c];
    // Preserve the 9 PBR maps sampled by pt_sphere_surface; clear height/POM and water mask.
    o->m.aux_maps.z = 0.f;
    o->m.aux_maps.w = 0.f;
    o->m.y.w = 0.f;
    if (s->mat_ext) o->ext = pt_mat_ext_lookup(s->mat_ext, ord);
    o->open = (Pose){{o->m.x.xyz, o->m.y.xyz, o->m.z.xyz}, o->m.origin.xyz};
    o->close = o->open;
    o->dual = dual(o->open.b);
    o->mask = sp->clouds[c].mask;
    o->moves = false;
    w->glass |= o->m.medium.w > 1.f;
    w->holdout |= pt_is_holdout(&o->m);
    if (o->ext && o->ext->dielectric_priority > 0u) {
      w->nested_prio = true;
      if (o->m.medium.w == 1.f && o->m.media.w == 0.f) w->glass = true;
    }
    w->panes |= ((uint32_t)o->m.origin.w & BS_DRAW_TRANSPARENT_SHADOWS_BIT) != 0u;
    w->dispersion |= o->m.medium.w > 1.f && o->m.optic.z > 0.f;
  }
}

#include "spheres_shade.h"

#pragma GCC visibility pop
