// Packs deduplicated BsMatExt records and a per-draw (mesh + SphereCloud3D)
// absolute-word-offset lookup table into the existing wgpu data[] stream
// immediately before the optional FogAirExtWords block and batch->ext_base.
// A single trailing word at ext_base - (fog_air_ext ? 13 : 1) holds the table
// start offset, keeping Batch at 512 B, 0 new bindings, and existing
// (triplanar_scale, specular_aa), FogAirExt, and Medium3D offsets unchanged.
// Included solely by packet.c.
#pragma once

static inline const char *pt_mat_ext_unsupported(const BsMatExt *ext, bool visible,
                                                 bool has_med, bool is_sphere) {
  // pt_mediums_attach clears mask on optically inactive ior==1 null-medium boxes;
  // active Medium3D runs on wgpu for meshes only (packet_medium.h packs 0..w->count
  // and medium.wgsl.inc returns 0 for spheres). Reject visible sphere medium_id
  // explicitly and guard any still-visible mesh medium_id without w->mediums.
  // Sheer cloth gap porosity (cover_warp / cover_weft) stays gated until
  // visibilityMed in pane.wgsl.inc gains sheer shadow-ray attenuation.
  if (!ext) return NULL;
  if (is_sphere && visible && ext->medium_id)
    return "Scene3D SphereCloud3D medium_id is unsupported on wgpu";
  if ((!has_med && visible && ext->medium_id) ||
      (ext->sheer & (uint32_t)BS_MAT_EXT_SHEER_COVER_MASK) != 0u)
    return "Scene3D MatExt is unsupported on wgpu";
  return NULL;
}

static inline bool pt_mat_ext_basic(const Object *o) {
  const BsMatExt *ext = o->m.finish.w == 0.f ? o->ext : NULL;
  return ext && (((ext->weather_flags & BS_WEATHER_TRIPLANAR) && ext->triplanar_scale > 0.f) ||
                 ext->specular_aa > 0.f);
}

static inline size_t pt_me_ptr_hash(const BsMatExt *p, size_t mask) {
  uint64_t x = (uint64_t)(uintptr_t)p >> 4u;
  x ^= x >> 30u;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27u;
  return (size_t)x & mask;
}

typedef struct {
  const BsMatExt *ptr;
  uint32_t slot; // 0-based unique record index
} PtMeSlot;

static const char *pt_me_dedup(const World *w, uint64_t total_draws,
                               uint32_t *out_count, uint32_t *dst_words,
                               uint32_t base_abs) {
  *out_count = 0u;
  uint64_t active = 0ull;
  for (uint64_t j = 0; j < total_draws; j++) {
    const Object *o = w->objects + j;
    if (o->m.finish.w == 0.f && pt_mat_ext_full(o->ext)) active++;
  }
  if (!active) return NULL;
  uint64_t want = active < BS_MAT_EXT_MAX_COUNT ? active : BS_MAT_EXT_MAX_COUNT;
  size_t cap = 16u;
  while ((uint64_t)cap < want * 2ull) cap <<= 1u;
  PtMeSlot *tab = calloc(cap, sizeof *tab);
  if (!tab) return "cannot allocate Scene3D MatExt table";
  size_t mask = cap - 1u;
  uint32_t unique = 0u;
  uint32_t rec_base_rel = (uint32_t)total_draws;
  for (uint64_t j = 0; j < total_draws; j++) {
    const Object *o = w->objects + j;
    const BsMatExt *ext = (o->m.finish.w == 0.f && pt_mat_ext_full(o->ext)) ? o->ext : NULL;
    if (!ext) {
      if (dst_words) dst_words[j] = 0u;
      continue;
    }
    size_t h = pt_me_ptr_hash(ext, mask);
    while (tab[h].ptr && tab[h].ptr != ext) h = (h + 1u) & mask;
    if (!tab[h].ptr) {
      if (unique >= BS_MAT_EXT_MAX_COUNT) {
        free(tab);
        return "Scene3D MatExt exceeds a 128 MiB wgpu binding";
      }
      tab[h].ptr = ext;
      tab[h].slot = unique;
      if (dst_words) {
        memcpy(dst_words + (size_t)rec_base_rel + (size_t)unique * BS_MAT_EXT_WORDS,
               ext, sizeof *ext);
      }
      unique++;
    }
    if (dst_words) {
      dst_words[j] = base_abs + rec_base_rel + tab[h].slot * (uint32_t)BS_MAT_EXT_WORDS;
    }
  }
  free(tab);
  *out_count = unique;
  return NULL;
}

static const char *pt_mat_ext_size(const World *w, uint64_t total_draws, size_t *out_words) {
  *out_words = 0u;
  uint32_t unique = 0u;
  const char *err = pt_me_dedup(w, total_draws, &unique, NULL, 0u);
  if (err || !unique) return err;
  uint64_t rec_words = (uint64_t)unique * (uint64_t)BS_MAT_EXT_WORDS;
  if (total_draws > UINT64_MAX - 1ull || rec_words > UINT64_MAX - (total_draws + 1ull))
    return "Scene3D MatExt exceeds a 128 MiB wgpu binding";
  uint64_t words = total_draws + rec_words + 1ull;
  if (words > BS_STORAGE_LIMIT / 4u)
    return "Scene3D MatExt exceeds a 128 MiB wgpu binding";
  *out_words = (size_t)words;
  return NULL;
}

static const char *pt_mat_ext_pack(const World *w, Stream *s, size_t expected_words) {
  if (!expected_words) return NULL;
  uint64_t total_draws = (uint64_t)w->count + w->sphere_clouds;
  uint32_t base_abs = (uint32_t)(s->offset + s->nw);
  uint32_t unique = 0u;
  const char *err = pt_me_dedup(w, total_draws, &unique, s->words + s->nw, base_abs);
  if (err) return err;
  size_t used = (size_t)total_draws + (size_t)unique * BS_MAT_EXT_WORDS;
  if (used + 1u != expected_words) return "cannot pack Scene3D MatExt";
  s->words[s->nw + used] = base_abs;
  s->nw += expected_words;
  return NULL;
}

static void pt_ext_basic_pack(const World *w, Stream *s, bool has_basic) {
  for (unsigned j = 0; j < w->count; j++) {
    const Object *o = w->objects + j;
    const BsMatExt *ext = (has_basic && o->m.finish.w == 0.f) ? o->ext : NULL;
    float tri = (ext && (ext->weather_flags & BS_WEATHER_TRIPLANAR)) ? ext->triplanar_scale : 0.f;
    float aa = ext ? ext->specular_aa : 0.f;
    memcpy(s->words + s->nw++, &tri, sizeof tri);
    memcpy(s->words + s->nw++, &aa, sizeof aa);
  }
}
