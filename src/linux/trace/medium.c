// Validated Vol3D cache, Medium3D side-table storage, and index-matched
// (ior == 1) null-medium boundary handling for the Linux/Windows CPU tracer.
// Mirrors src/mac/pathtrace_medium_mac.m, src/mac/pathtrace_medium_box.h, and
// bs_maps_upload_vol3d in src/mac/pathtrace_texture_mac.m.
#include "medium.h"
#include "maps.h"
#include "air.h"
#include "fire.h"
#include "stellar.h"
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

typedef struct PtMediums {
  BsMedium3D *recs;
  uint32_t count;
  bool active, lit, bound;
  uint64_t version;
} PtMediums;

static _Thread_local PtMediums *pending_med;
static _Thread_local bool pending_set;
static _Thread_local Scene *last_prepared;

static inline float med_f16_to_f32(uint16_t h) {
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t frac = h & 0x03ffu, bits;
  if (!exp) {
    if (!frac) return 0.f;
    int32_t e = 113;
    while (!(frac & 0x0400u)) { frac <<= 1; --e; }
    bits = ((uint32_t)e << 23) | ((frac & 0x03ffu) << 13);
  } else if (exp == 0x1fu) {
    bits = 0x7f800000u | (frac << 13);
  } else {
    bits = ((exp + (127u - 15u)) << 23) | (frac << 13);
  }
  bits |= ((uint32_t)h & 0x8000u) << 16;
  float out;
  memcpy(&out, &bits, sizeof out);
  return out;
}

static inline bool med_finite_nonneg3(const float v[3]) {
  return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]) &&
         v[0] >= 0.f && v[1] >= 0.f && v[2] >= 0.f;
}

// Conservative across trilinear neighbours: check global per-channel nonzero
// bits (R=scatter, G=absorption, B=emission, A=mask) before multiplying by A.
static bool med_is_active(const BsMedium3D *m, uint8_t nz) {
  if (m->sigma_a_base[0] > 0.f || m->sigma_a_base[1] > 0.f || m->sigma_a_base[2] > 0.f)
    return true;
  if ((nz & 8u) == 0u) return false;
  if (m->sigma_s_scale > 0.f && (nz & 1u) != 0u) return true;
  if ((m->sigma_a_scale[0] > 0.f || m->sigma_a_scale[1] > 0.f || m->sigma_a_scale[2] > 0.f) &&
      (nz & 2u) != 0u) return true;
  if (m->emit_scale > 0.f &&
      (m->emit_color[0] > 0.f || m->emit_color[1] > 0.f || m->emit_color[2] > 0.f) &&
      (nz & 4u) != 0u) return true;
  return false;
}

static void med_free(PtMediums *t) {
  if (!t) return;
  free(t->recs);
  free(t);
}

static uint64_t med_hash_bytes(uint64_t h, const void *data, size_t n) {
  const uint8_t *p = data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

static const char *med_parse(const uint32_t *mediums, uint64_t nwords, PtMediums **out) {
  if (out) *out = NULL;
  if (nwords > 0u && !mediums) return "invalid Scene3D Medium3D slice";
  if (nwords == 0u) return NULL;
  if ((nwords % BS_MEDIUM_WORDS) != 0u) return "invalid Scene3D Medium3D record stride";
  const uint64_t count64 = nwords / BS_MEDIUM_WORDS;
  if (count64 > BS_MEDIUM_MAX_COUNT) return "oversized Scene3D Medium3D side-table";
  const uint32_t mcount = (uint32_t)count64;
  for (uint32_t i = 0u; i < mcount; ++i) {
    BsMedium3D m;
    memcpy(&m, mediums + (size_t)i * BS_MEDIUM_WORDS, sizeof m);
    if (!isfinite(m.center[0]) || !isfinite(m.center[1]) || !isfinite(m.center[2]))
      return "non-finite Scene3D Medium3D center";
    if (!isfinite(m.half_extent[0]) || !isfinite(m.half_extent[1]) || !isfinite(m.half_extent[2]) ||
        m.half_extent[0] <= 0.f || m.half_extent[1] <= 0.f || m.half_extent[2] <= 0.f)
      return "invalid Scene3D Medium3D half_extent";
    if (!isfinite(m.majorant) || m.majorant <= 0.f ||
        !isfinite(m.sigma_s_scale) || m.sigma_s_scale < 0.f ||
        !isfinite(m.emit_scale) || m.emit_scale < 0.f ||
        !med_finite_nonneg3(m.sigma_a_base) ||
        !med_finite_nonneg3(m.sigma_a_scale) ||
        !med_finite_nonneg3(m.emit_color))
      return "invalid Scene3D Medium3D optical coefficient";
    if (!isfinite(m.phase_g) || m.phase_g < -0.99f || m.phase_g > 0.99f)
      return "Scene3D Medium3D phase_g out of [-0.99, 0.99]";
    if (!isfinite(m.skin_frost) || m.skin_frost < 0.f || m.skin_frost > 1.f)
      return "Scene3D Medium3D skin_frost out of [0, 1]";
    if (m.vol_slot == 0u || m.vol_slot > BS_MAP_MAX_COUNT)
      return "invalid Scene3D Medium3D volume index";
    if (m.max_steps == 0u || m.max_steps > BS_MEDIUM_MAX_STEPS ||
        m.max_scatters > BS_MEDIUM_MAX_SCATTERS)
      return "Scene3D Medium3D step or scatter cap out of range";
    if (m.flags & ~(uint32_t)BS_MEDIUM_FLAGS_VALID)
      return "Scene3D Medium3D reserved flags nonzero";
  }
  if (!out) return NULL;
  PtMediums *t = calloc(1, sizeof *t);
  if (!t) return "Scene3D Medium3D buffer allocation failed";
  const size_t bytes = (size_t)mcount * sizeof(BsMedium3D);
  t->recs = malloc(bytes);
  if (!t->recs) { free(t); return "Scene3D Medium3D buffer allocation failed"; }
  memcpy(t->recs, mediums, bytes);
  t->count = mcount;
  uint64_t h = 14695981039346656037ull;
  h = med_hash_bytes(h, &mcount, sizeof mcount);
  h = med_hash_bytes(h, t->recs, bytes);
  t->version = h ? h : 1ull;
  *out = t;
  return NULL;
}

static V4 *build_vol_bounds(const uint32_t *data, uint32_t nx, uint32_t ny, uint32_t nz,
                            bool f16, uint32_t bx, uint32_t by, uint32_t bz) {
  const size_t total = (size_t)bx * by * bz;
  V4 *bounds = malloc(total * sizeof(V4));
  if (!bounds) return NULL;
  const float inv255 = 1.f / 255.f;
  for (uint32_t cz = 0u; cz < bz; ++cz) {
    const uint32_t z0 = cz > 0u ? cz * 8u - 1u : 0u;
    const uint32_t z1 = cz * 8u + 8u < nz ? cz * 8u + 8u : nz - 1u;
    for (uint32_t cy = 0u; cy < by; ++cy) {
      const uint32_t y0 = cy > 0u ? cy * 8u - 1u : 0u;
      const uint32_t y1 = cy * 8u + 8u < ny ? cy * 8u + 8u : ny - 1u;
      for (uint32_t cx = 0u; cx < bx; ++cx) {
        const uint32_t x0 = cx > 0u ? cx * 8u - 1u : 0u;
        const uint32_t x1 = cx * 8u + 8u < nx ? cx * 8u + 8u : nx - 1u;
        V4 up = {0.f, 0.f, 0.f, 0.f};
        if (f16) {
          // Non-negative finite IEEE-754 binary16 values are ordered by their raw 15-bit magnitude.
          uint32_t mr = 0u, mg = 0u, mb = 0u, ma = 0u;
          for (uint32_t z = z0; z <= z1; ++z)
            for (uint32_t y = y0; y <= y1; ++y) {
              const uint32_t *row = data + 2u * (((size_t)z * ny + y) * nx + x0);
              for (uint32_t x = x0; x <= x1; ++x, row += 2) {
                const uint32_t r = row[0] & 0x7fffu, g = (row[0] >> 16) & 0x7fffu;
                const uint32_t b = row[1] & 0x7fffu, a = (row[1] >> 16) & 0x7fffu;
                if (r > mr) mr = r;
                if (g > mg) mg = g;
                if (b > mb) mb = b;
                if (a > ma) ma = a;
              }
            }
          up = (V4){med_f16_to_f32((uint16_t)mr), med_f16_to_f32((uint16_t)mg),
                    med_f16_to_f32((uint16_t)mb), med_f16_to_f32((uint16_t)ma)};
        } else {
          uint32_t mr = 0u, mg = 0u, mb = 0u, ma = 0u;
          for (uint32_t z = z0; z <= z1; ++z)
            for (uint32_t y = y0; y <= y1; ++y) {
              const uint32_t *row = data + ((size_t)z * ny + y) * nx + x0;
              for (uint32_t x = x0; x <= x1; ++x, ++row) {
                const uint32_t w = *row;
                const uint32_t r = w & 255u, g = (w >> 8) & 255u;
                const uint32_t b = (w >> 16) & 255u, a = (w >> 24) & 255u;
                if (r > mr) mr = r;
                if (g > mg) mg = g;
                if (b > mb) mb = b;
                if (a > ma) ma = a;
              }
            }
          up = (V4){(float)mr * inv255, (float)mg * inv255,
                    (float)mb * inv255, (float)ma * inv255};
        }
        bounds[((size_t)cz * by + cy) * bx + cx] = up;
      }
    }
  }
  return bounds;
}

static const char *upload_vol3d(Maps *maps, uint32_t map_index, uint32_t *out_slot, uint8_t *out_nz) {
  if (!maps || !map_index || map_index > maps->used)
    return "invalid Scene3D 3D volume map index";
  for (uint32_t j = 0u; j < maps->vol_count; ++j) {
    if (maps->vols[j].map_index == map_index) {
      maps->vols[j].stamp = maps->vol_frame;
      *out_slot = j;
      *out_nz = maps->vols[j].nz_mask;
      return NULL;
    }
  }
  const uint32_t *rec = maps->images[map_index - 1u].record;
  const uint32_t raw = rec[0], h1 = rec[1];
  if ((raw & BS_MAP_VOL3D_BIT) == 0u)
    return "Scene3D Medium3D volume is not a 3D volume record";
  if (!maps->vols) {
    maps->vols = calloc(BS_VOL3D_MAX_COUNT, sizeof(PtVol3D));
    if (!maps->vols) return "Scene3D 3D volume allocation failed";
  }
  uint32_t slot = maps->vol_count;
  if (slot >= BS_VOL3D_MAX_COUNT) {
    uint32_t oldest = BS_VOL3D_MAX_COUNT;
    for (uint32_t j = 0u; j < maps->vol_count; ++j) {
      if (maps->vols[j].stamp < maps->vol_frame &&
          (oldest == BS_VOL3D_MAX_COUNT || maps->vols[j].stamp < maps->vols[oldest].stamp))
        oldest = j;
    }
    if (oldest >= BS_VOL3D_MAX_COUNT)
      return "Scene3D exceeds 64 active 3D volumes in one frame";
    slot = oldest;
  }
  const uint32_t nx = raw & ~(uint32_t)BS_MAP_FLAGS_MASK;
  const uint32_t ny = h1 & BS_VOL3D_HEIGHT_MASK;
  const uint32_t nz = (h1 >> BS_VOL3D_DEPTH_SHIFT) & BS_VOL3D_DEPTH_MASK;
  const bool f16 = (h1 & BS_VOL3D_F16_BIT) != 0u;
  const uint32_t *data = rec + 2;
  const size_t vx = (size_t)nx * ny * nz;
  uint8_t nz_mask = 0u;
  if (f16) {
    const size_t words = 2u * vx;
    for (size_t k = 0u; k < words; ++k) {
      const uint32_t word = data[k];
      const unsigned base = (unsigned)((k & 1u) << 1);
      for (int lane = 0; lane < 2; ++lane) {
        const uint32_t hb = (word >> (lane * 16)) & 0xffffu;
        if ((hb & 0x7c00u) == 0x7c00u) return "invalid Scene3D Vol3D RGBA16F non-finite voxel";
        if ((hb & 0x8000u) && (hb & 0x7fffu)) return "invalid Scene3D Vol3D RGBA16F negative voxel";
        if (hb & 0x7fffu) nz_mask |= (uint8_t)(1u << (base + (unsigned)lane));
      }
    }
  } else {
    uint32_t any = 0u;
    for (size_t k = 0u; k < vx; ++k) any |= data[k];
    if (any & 0x000000ffu) nz_mask |= 1u;
    if (any & 0x0000ff00u) nz_mask |= 2u;
    if (any & 0x00ff0000u) nz_mask |= 4u;
    if (any & 0xff000000u) nz_mask |= 8u;
  }
  const uint32_t bx = (nx + 7u) / 8u, by = (ny + 7u) / 8u, bz = (nz + 7u) / 8u;
  V4 *bounds = build_vol_bounds(data, nx, ny, nz, f16, bx, by, bz);
  if (!bounds) return "Scene3D volume bounds allocation failed";
  free(maps->vols[slot].bounds);
  maps->vols[slot] = (PtVol3D){
    .data = data, .bounds = bounds, .map_index = map_index,
    .nx = nx, .ny = ny, .nz = nz, .bx = bx, .by = by, .bz = bz,
    .stamp = maps->vol_frame, .nz_mask = nz_mask, .f16 = f16,
  };
  if (slot == maps->vol_count) ++maps->vol_count;
  *out_slot = slot;
  *out_nz = nz_mask;
  return NULL;
}

static const char *med_bind(Maps *maps, PtMediums *t) {
  if (!t || t->bound) return NULL;
  if (!maps) return "invalid Scene3D 3D volume map index";
  ++maps->vol_frame;
  bool active = false, lit = false;
  for (uint32_t i = 0u; i < t->count; ++i) {
    uint32_t slot = 0u;
    uint8_t nz = 0u;
    const char *err = upload_vol3d(maps, t->recs[i].vol_slot, &slot, &nz);
    if (err) return err;
    t->recs[i].vol_slot = slot;
    if (med_is_active(&t->recs[i], nz)) {
      active = true;
      lit = lit || (t->recs[i].flags & BS_MEDIUM_LIT) != 0u;
    }
  }
  t->active = active;
  t->lit = lit;
  t->bound = true;
  return NULL;
}

const char *pt_mediums_pending(const uint32_t *mediums, uint64_t nmed) {
  pt_mediums_clear_pending();
  PtMediums *parsed = NULL;
  const char *err = med_parse(mediums, nmed, &parsed);
  if (err) return err;
  pending_med = parsed;
  pending_set = true;
  return NULL;
}

void pt_mediums_clear_pending(void) {
  med_free(pending_med);
  pending_med = NULL;
  pending_set = false;
}

const char *pt_mediums_bind_pending(Maps *maps) {
  if (!pending_set || !pending_med) return NULL;
  return med_bind(maps, pending_med);
}

void pt_mediums_reset(Scene *s) {
  if (s->mediums) { med_free(s->mediums); s->mediums = NULL; }
  if (last_prepared == s) last_prepared = NULL;
}

void pt_mediums_commit(Scene *s) {
  if (pending_set) {
    s->mediums = pending_med;
    pending_med = NULL;
    pending_set = false;
  } else {
    last_prepared = s;
  }
}

const char *pt_mediums_stage(const uint32_t *mediums, uint64_t nmed) {
  if (last_prepared && last_prepared->mediums) {
    med_free(last_prepared->mediums);
    last_prepared->mediums = NULL;
  }
  const char *err = med_parse(mediums, nmed, last_prepared ? &last_prepared->mediums : NULL);
  if (err || !last_prepared || !last_prepared->mediums) return err;
  err = med_bind(last_prepared->maps, last_prepared->mediums);
  if (err) {
    med_free(last_prepared->mediums);
    last_prepared->mediums = NULL;
    return err;
  }
  return NULL;
}

uint64_t pt_mediums_version(const PtMediums *m) {
  return m ? m->version : 0ull;
}

const BsMedium3D *pt_medium_of_obj(const World *w, const Object *o) {
  if (!w->mediums || !o || o < w->objects || o >= w->objects + w->count) return NULL;
  if (o->m.finish.w != BS_DRAW_INSTANCE || !o->ext) return NULL;
  const uint32_t id = o->ext->medium_id;
  if (!id || id > w->mediums->count) return NULL;
  return &w->mediums->recs[id - 1u];
}

static inline bool basis_is_orthogonal(Axes b) {
  const float lx = norm(b.x), ly = norm(b.y), lz = norm(b.z);
  if (lx <= 1.e-6f || ly <= 1.e-6f || lz <= 1.e-6f) return false;
  return fabsf(dot(b.x, b.y)) <= 1.e-4f * lx * ly &&
         fabsf(dot(b.y, b.z)) <= 1.e-4f * ly * lz &&
         fabsf(dot(b.z, b.x)) <= 1.e-4f * lz * lx;
}

static inline bool v_eq(V a, V b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

static Box exact_mesh_bounds(const Bank *bank, uint32_t mesh_id) {
  const Span sp = bank->meshes[mesh_id].span;
  if (sp.count & GroomBit) return node_box(bank->meshes[mesh_id].tree.nodes[0]);
  const float *vb = bank->vertices + 8ull * sp.start;
  const uint32_t *ib = bank->indices + sp.index;
  Box b = empty_box();
  for (uint32_t k = 0u; k < sp.length; ++k) {
    const float *p = vb + 8ull * ib[k];
    b = include(b, load3(p));
    if (sp.count & MotionBit) b = include(b, load3(p + 8ull * (sp.count & CountMask)));
  }
  return b;
}

static bool is_analytic_null_box(const Object *o, const Bank *bank, V bmin, V bmax) {
  const BsMatExt *ext = o->ext;
  if (pt_is_holdout(&o->m) || pt_alpha_binding(&o->m) != 0.f) return false;
  if (ext->dielectric_priority != 0u || ext->matte_group != 0u) return false;
  if ((((uint32_t)o->m.origin.w >> 1u) & 255u) != 0u) return false;
  const Span sp = bank->meshes[o->mesh].span;
  if ((sp.count & (MotionBit | GroomBit)) != 0u || sp.length != 36u) return false;
  if (!basis_is_orthogonal(o->open.b)) return false;
  if (o->moves) {
    if (o->m.close_origin.w == BS_MOTION_SRT) {
      if (!basis_is_orthogonal(o->close.b)) return false;
    } else if (!v_eq(o->close.b.x, o->open.b.x) || !v_eq(o->close.b.y, o->open.b.y) ||
               !v_eq(o->close.b.z, o->open.b.z)) {
      return false;
    }
  }
  const V e = bmax - bmin;
  if (e.x <= 1.e-6f || e.y <= 1.e-6f || e.z <= 1.e-6f) return false;
  const float *vb = bank->vertices + 8ull * sp.start;
  const uint32_t *ib = bank->indices + sp.index;
  const V tol = e * 1.e-5f;
  float area[6] = {0};
  uint8_t corners[6] = {0}, tris[6] = {0};
  for (uint32_t t = 0u; t < 12u; ++t) {
    V p[3];
    uint32_t on_lo = 7u, on_hi = 7u;
    uint8_t tmask = 0u;
    for (uint32_t c = 0u; c < 3u; ++c) {
      p[c] = load3(vb + 8ull * ib[t * 3u + c]);
      uint32_t code = 0u;
      for (int a = 0; a < 3; ++a) {
        const bool is_lo = fabsf(p[c][a] - bmin[a]) <= tol[a];
        const bool is_hi = fabsf(p[c][a] - bmax[a]) <= tol[a];
        if (!is_lo && !is_hi) return false;
        if (!is_lo) on_lo &= ~(1u << a);
        if (!is_hi) on_hi &= ~(1u << a);
        if (is_hi) code |= 1u << a;
      }
      tmask |= (uint8_t)(1u << code);
    }
    const uint32_t faces = on_lo | (on_hi << 3u);
    if (!faces || (faces & (faces - 1u)) != 0u) return false;
    const int f = __builtin_ctz(faces);
    area[f] += 0.5f * norm(cross(p[1] - p[0], p[2] - p[0]));
    corners[f] |= tmask;
    ++tris[f];
  }
  const float want[3] = {e.y * e.z, e.x * e.z, e.x * e.y};
  for (int f = 0; f < 6; ++f) {
    const float wf = want[f % 3];
    if (tris[f] != 2u || __builtin_popcount(corners[f]) != 4 || fabsf(area[f] - wf) > 1.e-4f * wf)
      return false;
  }
  return true;
}

static float null_vol_world_volume(const World *w, PtNullVol nv) {
  const Object *o = &w->objects[nv.inst];
  const V e = vmax(nv.bmax - nv.bmin, rgb(0.f));
  const float det = fabsf(dot(o->open.b.x, cross(o->open.b.y, o->open.b.z)));
  return e.x * e.y * e.z * det;
}

const char *pt_mediums_attach(World *w, const Scene *s) {
  const uint32_t mcount = s->mediums ? s->mediums->count : 0u;
  if (pt_mat_ext_max_medium(s->mat_ext) > mcount)
    return "Scene3D MatExt medium_id out of range";
  if (!mcount) return NULL;
  bool active = s->mediums->active;
  if (!active) {
    for (uint32_t i = 0u; i < w->count; ++i) {
      const Object *o = &w->objects[i];
      if (o->m.finish.w != BS_DRAW_INSTANCE || !o->ext || !o->ext->medium_id) continue;
      const bool overrides_shell = o->m.medium.w != 1.f &&
          (peak(o->m.medium.xyz) > 0.f || pt_scatter_rate(&o->m) > 0.f || peak(o->m.scatter.xyz) > 0.f ||
           (!o->m.pbr.y && peak(o->m.emit.xyz) > 0.f) ||
           o->m.base.x != 1.f || o->m.base.y != 1.f || o->m.base.z != 1.f);
      if (o->ext->dielectric_priority > 0u || overrides_shell) { active = true; break; }
    }
  }
  if (!active && !(s->control & Generic)) {
    for (uint32_t i = 0u; i < w->count; ++i) {
      Object *o = &w->objects[i];
      if (o->m.finish.w == BS_DRAW_INSTANCE && o->m.medium.w == 1.f &&
          o->ext && o->ext->medium_id > 0u)
        o->mask = 0u;
    }
    return NULL;
  }
  w->mediums = s->mediums;
  w->nested_prio = true;
  uint32_t n_vol = 0u;
  for (uint32_t i = 0u; i < w->count; ++i) {
    const Object *o = &w->objects[i];
    if (o->m.finish.w == BS_DRAW_INSTANCE && o->m.medium.w == 1.f &&
        o->ext && o->ext->medium_id > 0u)
      ++n_vol;
  }
  if (!n_vol) return NULL;
  PtNullVol *nulls = malloc((size_t)n_vol * sizeof *nulls);
  if (!nulls) return "Scene3D Medium3D instance index allocation failed";
  bool analytic = n_vol <= 8u && !(s->control & Generic) && !w->pilot && !w->mists &&
                  w->c[BS_CAM_AIR_SIGMA_S] <= 0.f && w->c[BS_CAM_AIR_SIGMA_A] <= 0.f;
  for (uint32_t i = 0u; analytic && i < w->count; ++i) {
    const Material *m = &w->objects[i].m;
    if (m->finish.w == BS_DRAW_PANE || m->finish.w == BS_DRAW_OPTICAL_SHELL ||
        (m->finish.w == BS_DRAW_INSTANCE && m->close_x.w != 0.f))
      analytic = false;
  }
  uint32_t k = 0u;
  for (uint32_t i = 0u; i < w->count && k < n_vol; ++i) {
    const Object *o = &w->objects[i];
    if (o->m.finish.w != BS_DRAW_INSTANCE || o->m.medium.w != 1.f ||
        !o->ext || !o->ext->medium_id) continue;
    const Box b = exact_mesh_bounds(w->bank, o->mesh);
    nulls[k++] = (PtNullVol){b.min, b.max, i, o->ext->dielectric_priority & 0xffu};
    if (analytic && !is_analytic_null_box(o, w->bank, b.min, b.max)) analytic = false;
  }
  // Sort outermost (largest world-space box volume) first, tie-breaking by
  // ascending draw ordinal so equal-priority nested boxes match LIFO order.
  for (uint32_t a = 1u; a < k; ++a) {
    const PtNullVol cur = nulls[a];
    const float vol_a = null_vol_world_volume(w, cur);
    uint32_t b = a;
    while (b > 0u) {
      const float vol_b = null_vol_world_volume(w, nulls[b - 1u]);
      if (vol_b > vol_a || (vol_b == vol_a && nulls[b - 1u].inst <= cur.inst)) break;
      nulls[b] = nulls[b - 1u];
      --b;
    }
    nulls[b] = cur;
  }
  w->null_vols = nulls;
  w->null_vol_count = k;
  if (analytic) {
    for (uint32_t a = 0u; a < k; ++a) w->objects[nulls[a].inst].mask = 0u;
    w->med_analytic = true;
  } else {
    for (uint32_t a = 0u; a < k; ++a) w->objects[nulls[a].inst].null_med = true;
    w->med_tlas_nulls = true;
    w->panes = true;
  }
  return NULL;
}

static inline void hetero_to_local_ray(const Object *o, float time, V origin, V dir,
                                       V *lo_out, V *ld_out) {
  const Pose pose = at_time(o, time);
  const Axes inv = o->moves ? dual(pose.b) : o->dual;
  *lo_out = project(inv, origin - pose.o);
  *ld_out = project(inv, dir);
}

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

static inline bool inside_box(V p, V bmin, V bmax) {
  return p.x > bmin.x && p.y > bmin.y && p.z > bmin.z &&
         p.x < bmax.x && p.y < bmax.y && p.z < bmax.z;
}

PtMediumStack pt_init_null_media(const World *w, V origin, uint32_t mask, float time) {
  PtMediumStack st = {0};
  if (!w->med_tlas_nulls) return st;
  for (uint32_t k = 0u; k < w->null_vol_count; ++k) {
    const PtNullVol nv = w->null_vols[k];
    const Object *o = &w->objects[nv.inst];
    if (mask == Primary && ((uint32_t)o->m.origin.w & 1u) == 0u) continue;
    V lp, ld;
    hetero_to_local_ray(o, time, origin, v3(0.f, 0.f, 1.f), &lp, &ld);
    if (inside_box(lp, nv.bmin, nv.bmax))
      pt_medium_push(&st, (int32_t)nv.inst, (uint8_t)nv.prio);
  }
  return st;
}

static void tri_outward_frame(const World *w, Hit h, float time, V *pos_out, V *n_out) {
  const Object *o = &w->objects[h.id];
  const Mesh *mesh = o->canopy ? o->canopy : &w->bank->meshes[o->mesh];
  const Span sp = mesh->span;
  const float *vb = mesh->posed ? mesh->posed : w->bank->vertices + 8ull * sp.start;
  const uint32_t *ix = w->bank->indices + sp.index + 3ull * h.tri;
  const V a = vertex(vb + 8ull * ix[0], sp.count, time);
  const V b = vertex(vb + 8ull * ix[1], sp.count, time);
  const V c = vertex(vb + 8ull * ix[2], sp.count, time);
  const float bw = 1.f - h.u - h.v;
  const Pose pose = at_time(o, time);
  const Axes inv = o->moves ? dual(pose.b) : o->dual;
  const V wa = point(pose, a), wb = point(pose, b), wc = point(pose, c);
  V g = unit(cross(wb - wa, wc - wa));
  const V na = vertex(vb + 8ull * ix[0] + 3, sp.count, time);
  const V nb = vertex(vb + 8ull * ix[1] + 3, sp.count, time);
  const V nc = vertex(vb + 8ull * ix[2] + 3, sp.count, time);
  const V sn = mul(inv, bw * na + h.u * nb + h.v * nc);
  if (dot(g, sn) < 0.f) g = -g;
  if (pos_out) *pos_out = bw * wa + h.u * wb + h.v * wc;
  *n_out = g;
}

bool pt_null_medium_front(const World *w, Hit h, V dir, float time) {
  V n_out;
  tri_outward_frame(w, h, time, NULL, &n_out);
  return dot(n_out, -dir) >= 0.f;
}

void pt_resolve_null_medium_hit(const World *w, Ray r, uint32_t mask, float time, Hit *h) {
  if (!found(*h) || pt_is_sphere_hit(w, h->id) || !w->objects[h->id].null_med) return;
  V v_pos, v_out;
  tri_outward_frame(w, *h, time, &v_pos, &v_out);
  const V v_geo = dot(v_out, -r.d) < 0.f ? -v_out : v_out;
  const V v_next = offset(v_pos, -v_geo);
  const float shift = norm(v_next - v_pos);
  const float cos_g = hi(fabsf(dot(r.d, v_geo)), 0.02f);
  const float back = hi(0x1p-16f, h->t * 0x1p-17f);
  const float fwd = hi(back, (shift / cos_g) * 2.f + 0x1p-16f);
  const Hit sh = pt_hit(w, r, time, mask | SkipNullMedium, hi(0.f, h->t - back), h->t + fwd);
  if (found(sh)) *h = sh;
}

void pt_null_medium_shadow_solid(const World *w, V p, V d, float start, float end,
                                 float time, unsigned ignore, Hit *h) {
  const float eps = hi(0x1p-19f, h->t * 0x1p-18f);
  const Hit sh = pt_hit(w, (Ray){p, d}, time, NearestShadow | SkipNullMedium,
                        hi(start, h->t - eps), lo(end, h->t + eps));
  if (!found(sh)) return;
  const Object *so = &w->objects[sh.id];
  if (ignore && so->m.finish.w == 0.f && (((unsigned)so->m.origin.w >> 1) & 255u) == ignore)
    return;
  *h = sh;
}

Ray pt_cross_null_medium(const World *w, Hit h, Ray r, uint32_t mask, float time,
                         PtMediumStack *media, const Material **inside) {
  V v_pos, v_out;
  tri_outward_frame(w, h, time, &v_pos, &v_out);
  const bool enter = dot(v_out, -r.d) >= 0.f;
  const V v_geo = enter ? v_out : -v_out;
  const V v_next = offset(v_pos, -v_geo);
  const uint8_t prio = pt_obj_prio(&w->objects[h.id]);
  if (enter) pt_medium_push(media, (int32_t)h.id, prio);
  else pt_medium_remove(media, (int32_t)h.id);
  if (w->null_vol_count > 1u) {
    const V v_prev = offset(v_pos, v_geo);
    for (uint32_t k = 0u; k < w->null_vol_count; ++k) {
      const PtNullVol nv = w->null_vols[k];
      if (nv.inst == h.id) continue;
      const Object *co = &w->objects[nv.inst];
      if (mask == Primary && ((uint32_t)co->m.origin.w & 1u) == 0u) continue;
      V lp, ln, ld;
      hetero_to_local_ray(co, time, v_prev, v3(0.f, 0.f, 1.f), &lp, &ld);
      hetero_to_local_ray(co, time, v_next, v3(0.f, 0.f, 1.f), &ln, &ld);
      const bool was_in = inside_box(lp, nv.bmin, nv.bmax);
      const bool now_in = inside_box(ln, nv.bmin, nv.bmax);
      if (was_in != now_in) {
        if (now_in) pt_medium_push(media, (int32_t)nv.inst, (uint8_t)nv.prio);
        else pt_medium_remove(media, (int32_t)nv.inst);
      }
    }
  }
  const int32_t top = pt_medium_top(media);
  *inside = top >= 0 ? &w->objects[top].m : NULL;
  return (Ray){v_next, r.d};
}

#include "medium_walk.h"

#pragma GCC visibility pop
