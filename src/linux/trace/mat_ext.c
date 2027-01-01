// Validated per-draw MatExt side-table storage for the Linux/Windows path
// tracer. Mirrors bs_trace_mat_ext_parse in src/mac/pathtrace_material_mac.m
// (binds slots[23] and weave_warp masks; medium_id resolves via medium.c).
#include "transport.h"
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

typedef struct PtMatExt {
  BsMatExt *recs;
  uint32_t *ext_of_draw;
  uint32_t ext_count, draw_count, max_medium_id;
  uint64_t version;
} PtMatExt;

static _Thread_local PtMatExt *pending_ext;
static _Thread_local bool pending_set;
static _Thread_local Scene *last_prepared;

static inline bool me_ge0(float v) { return isfinite(v) && v >= 0.f; }
static inline bool me_in(float v, float lo, float hi) { return isfinite(v) && v >= lo && v <= hi; }

static void me_free(PtMatExt *t) {
  if (!t) return;
  free(t->recs);
  free(t->ext_of_draw);
  free(t);
}

static uint64_t me_hash_bytes(uint64_t h, const void *data, size_t n) {
  const uint8_t *p = data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

static const char *me_parse(const uint32_t *exts, uint64_t nexts,
                            const uint32_t *ext_of_draw, uint64_t ndraws,
                            PtMatExt **out) {
  if (out) *out = NULL;
  if ((nexts > 0u && !exts) || (ndraws > 0u && !ext_of_draw))
    return "invalid Scene3D MatExt slice";
  if (nexts == 0u && ndraws == 0u) return NULL;
  if ((nexts % BS_MAT_EXT_WORDS) != 0u)
    return "invalid Scene3D MatExt record stride";
  const uint64_t ext_count64 = nexts / BS_MAT_EXT_WORDS;
  if (ext_count64 > BS_MAT_EXT_MAX_COUNT || ndraws > (uint64_t)UINT32_MAX - 16u)
    return "oversized Scene3D MatExt side-table";
  const uint32_t ext_count = (uint32_t)ext_count64;
  const uint32_t draw_count = (uint32_t)ndraws;
  for (uint32_t d = 0; d < draw_count; ++d) {
    if (ext_of_draw[d] > ext_count)
      return "Scene3D MatExt draw index out of range";
  }
  if (ext_count == 0u) return NULL;

  uint32_t max_medium_id = 0u;
  for (uint32_t i = 0; i < ext_count; ++i) {
    BsMatExt e;
    memcpy(&e, exts + (size_t)i * BS_MAT_EXT_WORDS, sizeof e);
    if ((e.present_bits & ~(uint32_t)BS_MAT_EXT_PRESENT_MASK) != 0u)
      return "Scene3D MatExt reserved present_bits set";
    if (e.medium_id > BS_MEDIUM_MAX_COUNT)
      return "Scene3D MatExt medium_id out of range";
    if (e.medium_id > max_medium_id) max_medium_id = e.medium_id;
    if (e.matte_group > BS_MATTE_GROUP_MAX)
      return "Scene3D MatExt matte_group out of range (expected 0..3)";
    if (e.dielectric_priority > BS_DIELECTRIC_PRIORITY_MAX)
      return "Scene3D MatExt dielectric_priority out of range (expected 0..255)";
    if ((e.weather_flags & ~(uint32_t)BS_WEATHER_VALID_MASK) != 0u)
      return "Scene3D MatExt reserved weather_flags set";
    if (!me_ge0(e.triplanar_scale))
      return "Scene3D MatExt triplanar_scale must be finite and >= 0";
    if (!me_in(e.ao[0], 0, 1) || !me_in(e.ao[1], 0, 1) || !me_in(e.ao[2], 0, 1) || !me_in(e.ao[3], 0, 1) ||
        !me_in(e.mottle[0], 0, 1) || !me_in(e.mottle[1], 0, 1) || !me_ge0(e.mottle[2]) || !me_ge0(e.mottle[3]) ||
        !me_in(e.top[0], 0, 1) || !me_in(e.top[1], 0, 1) || !me_in(e.top[2], 0, 1) || !me_in(e.top[3], 0, 1) ||
        !me_in(e.grime[0], 0, 1) || !me_in(e.grime[1], 0, 1) || !me_in(e.grime[2], 0, 1) || !me_in(e.grime[3], 0, 1) ||
        !me_ge0(e.weather_params[0]) || !me_in(e.weather_params[1], 0, 1) ||
        !me_ge0(e.weather_params[2]) || !me_in(e.weather_params[3], 0, 1) ||
        !isfinite(e.grime_base_y) || !me_in(e.top_threshold, -1, 1) || !me_ge0(e.streak_scale))
      return "Scene3D MatExt weathering parameter out of range";
    const uint32_t want_weather =
        ((e.ao[3] > 0.f && e.weather_params[0] > 0.f) ? BS_WEATHER_AO : 0u) |
        ((e.mottle[0] > 0.f || e.mottle[1] > 0.f || e.mottle[2] > 0.f) ? BS_WEATHER_MOTTLE : 0u) |
        ((e.top[3] > 0.f) ? BS_WEATHER_TOP : 0u) |
        (((e.grime[3] > 0.f && e.weather_params[2] > 0.f) || e.weather_params[3] > 0.f) ? BS_WEATHER_GRIME : 0u) |
        ((e.triplanar_scale > 0.f) ? BS_WEATHER_TRIPLANAR : 0u) |
        (e.weather_flags & BS_WEATHER_WETNESS_MESH_UV);
    if (e.weather_flags != want_weather)
      return "Scene3D MatExt weather_flags mismatch";
    if ((want_weather & (BS_WEATHER_MOTTLE | BS_WEATHER_TOP | BS_WEATHER_GRIME)) && !(e.mottle[3] > 0.f))
      return "Scene3D MatExt weathering scale must be > 0";
    if (e.weather_params[3] > 0.f && !(e.streak_scale > 0.f))
      return "Scene3D MatExt weathering streak_scale must be > 0";
    if (!bs_mask_ref_valid(e.weave_warp))
      return "invalid Scene3D Weave warp mask";
    if (!me_in(e.weft_anisotropy, 0, 1) || !me_in(e.specular_aa, 0, 1))
      return "Scene3D MatExt weft_anisotropy or specular_aa out of [0, 1]";
    if (!bs_mat_ext_cloth_valid(&e))
      return "Scene3D MatExt reserved cloth bits set";
    if (!bs_mat_ext_dt_color_valid(&e))
      return "Scene3D MatExt diffuse_transmission_color out of [0, 1]";
    uint32_t actual = 0u;
    for (unsigned k = 0; k < BS_MAT_EXT_SLOTS; ++k) {
      const uint32_t ref = e.slots[k];
      if (!bs_mask_ref_valid(ref))
        return "invalid Scene3D Mask3D reference";
      if (ref) actual |= (1u << k);
    }
    if (actual != e.present_bits)
      return "Scene3D MatExt present_bits mismatch";
  }

  if (!out || draw_count == 0u) return NULL;
  if ((uint64_t)ext_count > SIZE_MAX / sizeof(BsMatExt) ||
      (uint64_t)draw_count > SIZE_MAX / sizeof(uint32_t))
    return "oversized Scene3D MatExt side-table";
  PtMatExt *t = calloc(1, sizeof *t);
  if (!t) return "Scene3D MatExt buffer allocation failed";
  const size_t rec_bytes = (size_t)ext_count * sizeof(BsMatExt);
  const size_t draw_bytes = (size_t)draw_count * sizeof(uint32_t);
  t->recs = malloc(rec_bytes);
  t->ext_of_draw = malloc(draw_bytes);
  if (!t->recs || !t->ext_of_draw) {
    me_free(t);
    return "Scene3D MatExt buffer allocation failed";
  }
  memcpy(t->recs, exts, rec_bytes);
  memcpy(t->ext_of_draw, ext_of_draw, draw_bytes);
  t->ext_count = ext_count;
  t->draw_count = draw_count;
  t->max_medium_id = max_medium_id;
  uint64_t h = 14695981039346656037ull;
  h = me_hash_bytes(h, &ext_count, sizeof ext_count);
  h = me_hash_bytes(h, &draw_count, sizeof draw_count);
  h = me_hash_bytes(h, t->ext_of_draw, draw_bytes);
  h = me_hash_bytes(h, t->recs, rec_bytes);
  t->version = h ? h : 1ull;
  *out = t;
  return NULL;
}

const char *pt_mat_ext_pending(const uint32_t *exts, uint64_t nexts,
                               const uint32_t *ext_of_draw, uint64_t ndraws) {
  pt_mat_ext_clear_pending();
  PtMatExt *parsed = NULL;
  const char *err = me_parse(exts, nexts, ext_of_draw, ndraws, &parsed);
  if (err) return err;
  pending_ext = parsed;
  pending_set = true;
  return NULL;
}

static const char *me_bind_one(Maps *maps, uint32_t ref, bool *bound_any) {
  if (!ref) return NULL;
  if (!maps) return "unknown Scene3D map";
  const char *err = pt_bind_ref(maps, ref);
  if (err) return err;
  if (bound_any) *bound_any = true;
  return NULL;
}

static const char *me_bind(Maps *maps, const PtMatExt *t, bool *bound_any) {
  if (bound_any) *bound_any = false;
  if (!t) return NULL;
  for (uint32_t i = 0; i < t->ext_count; ++i) {
    const BsMatExt *e = &t->recs[i];
    for (unsigned k = 0; k < BS_MAT_EXT_SLOTS; ++k) {
      const char *err = me_bind_one(maps, e->slots[k], bound_any);
      if (err) return err;
    }
    const char *err = me_bind_one(maps, e->weave_warp, bound_any);
    if (err) return err;
  }
  return NULL;
}

void pt_mat_ext_clear_pending(void) {
  me_free(pending_ext);
  pending_ext = NULL;
  pending_set = false;
}

const char *pt_mat_ext_bind_pending(Maps *maps) {
  if (!pending_set || !pending_ext) return NULL;
  return me_bind(maps, pending_ext, NULL);
}

void pt_mat_ext_reset(Scene *s) {
  if (s->mat_ext) {
    me_free(s->mat_ext);
    s->mat_ext = NULL;
  }
  if (last_prepared == s) last_prepared = NULL;
}

void pt_mat_ext_commit(Scene *s) {
  if (pending_set) {
    s->mat_ext = pending_ext;
    pending_ext = NULL;
    pending_set = false;
  } else {
    last_prepared = s;
  }
}

const char *pt_mat_ext_stage(const uint32_t *exts, uint64_t nexts,
                             const uint32_t *ext_of_draw, uint64_t ndraws) {
  if (last_prepared && last_prepared->mat_ext) {
    me_free(last_prepared->mat_ext);
    last_prepared->mat_ext = NULL;
  }
  const char *err = me_parse(exts, nexts, ext_of_draw, ndraws,
                             last_prepared ? &last_prepared->mat_ext : NULL);
  if (err || !last_prepared || !last_prepared->mat_ext) return err;
  bool bound_any = false;
  err = me_bind(last_prepared->maps, last_prepared->mat_ext, &bound_any);
  if (!err && bound_any) err = pt_maps_flush(last_prepared->maps);
  if (err) {
    pt_maps_discard(last_prepared->maps);
    me_free(last_prepared->mat_ext);
    last_prepared->mat_ext = NULL;
    return err;
  }
  if (bound_any) pt_retain(last_prepared->maps);
  return NULL;
}

const BsMatExt *pt_mat_ext_lookup(const PtMatExt *t, uint32_t draw_id) {
  if (!t || draw_id >= t->draw_count) return NULL;
  const uint32_t id = t->ext_of_draw[draw_id];
  if (id == 0u || id > t->ext_count) return NULL;
  return &t->recs[id - 1u];
}

uint64_t pt_mat_ext_version(const PtMatExt *t) {
  return t ? t->version : 0ull;
}

uint32_t pt_mat_ext_max_medium(const PtMatExt *t) {
  return t ? t->max_medium_id : 0u;
}

void pt_weather_ao(const World *w, const BsMatExt *ext, Surface *s,
                   float time, Net n, unsigned key, unsigned depth) {
  const float ao_str = ext->ao[3], ao_rad = ext->weather_params[0];
  const unsigned rays = depth == 0u ? 2u : 1u;
  const V org = pt_offset(s, s->geometric);
  const Axes b = basis(s->geometric);
  const unsigned rkey = n.seed + key + 0x9e3779b9u * n.sample;
  float hits = 0.f;
  for (unsigned k = 0u; k < rays; ++k) {
    const unsigned rk = hash32(rkey ^ (0x3c6ef372u + k * 0x9e3779b9u));
    const float u1 = uniform(rk), u2 = uniform(rk + 0x85ebca6bu);
    const V2 d = disk(u2, u1);
    const V ad = mul(b, v3(d.x, d.y, sqrtf(hi(0.f, 1.f - u1))));
    const V vis = pt_visibility(w, org, ad, ao_rad, time);
    if (vis.x < 1.f || vis.y < 1.f || vis.z < 1.f)
      hits += 1.f - sat(lum(vis));
  }
  const float occ = (hits / (float)rays) * ao_str;
  if (occ > 0.f) {
    s->base = mix(s->base, s->base * load3(ext->ao), occ);
    s->rough = lerp(s->rough, hi(s->rough, .92f), occ * .75f);
    s->metal *= 1.f - .65f * occ;
  }
}

#pragma GCC visibility pop
