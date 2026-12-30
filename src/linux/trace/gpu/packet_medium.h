// Packs Medium3D records, PtNullVol bounds, and referenced Vol3D descriptors
// into the existing wgpu data[] stream immediately after the per-draw
// (triplanar_scale, specular_aa) pairs at batch->ext_base + 2 * w->count.
// Vol3D voxel and 8^3 brick-bound payloads are streamed directly to the
// 4-word-aligned tail of b->indices (no host staging copy) and reused across
// exposures when their monotonic PtVol3D.gen and residency slot are unchanged.
// Zero Batch layout growth and zero new GPU bindings. Included solely by packet.c.
#pragma once
#include "../medium.h"
#include "../../../gpu/pathtrace_map_abi.h"

enum {
  PtMedHdrWords = 8u,
  PtMedRecWords = BS_MEDIUM_WORDS,
  PtMedNullWords = 8u,
  PtMedVolWords = 8u,
  PtMedFlagAnalytic = 1u,
  PtMedFlagTlasNulls = 2u,
  PtVolCacheSlots = 4u,
};
static_assert(sizeof(BsMedium3D) == PtMedRecWords * 4u);
static_assert(sizeof(V4) == 16u);

typedef struct {
  uint64_t gen;
  const void *data, *bounds;
  size_t data_off, bounds_off, dwords, bwords;
} PtVolEntry;
typedef struct {
  const TraceBuffers *owner;
  const void *backing;
  const Maps *maps;
  uint64_t bank_version, used_tick;
  PtVolEntry slots[BS_VOL3D_MAX_COUNT];
  bool paged, valid;
} PtVolSnap;
typedef struct {
  uint64_t tick;
  PtVolSnap slots[PtVolCacheSlots];
} PtVolCache;

static pthread_once_t pt_vol_once = PTHREAD_ONCE_INIT;
static pthread_key_t pt_vol_key;
static bool pt_vol_key_ok;
static void pt_vol_init_key(void) {
  pt_vol_key_ok = pthread_key_create(&pt_vol_key, free) == 0;
}
// Per-thread LRU keyed by TraceBuffers (mirrors AtlasCache) and validated
// against non-zero b->bank_version so dispatch.c's error reset or a fresh
// zeroed TraceBuffers always forces a full upload. Non-medium scenes pass
// create=false so they never allocate cache state.
static PtVolSnap *pt_vol_snap_get(const TraceBuffers *b, bool create) {
  pthread_once(&pt_vol_once, pt_vol_init_key);
  if (!pt_vol_key_ok) return NULL;
  PtVolCache *c = pthread_getspecific(pt_vol_key);
  if (!c) {
    if (!create) return NULL;
    c = calloc(1, sizeof *c);
    if (!c) return NULL;
    if (pthread_setspecific(pt_vol_key, c) != 0) { free(c); return NULL; }
  }
  PtVolSnap *pick = c->slots;
  for (unsigned i = 0; i < PtVolCacheSlots; i++) {
    PtVolSnap *s = c->slots + i;
    if (s->owner == b) { s->used_tick = ++c->tick; return s; }
    if (s->used_tick < pick->used_tick) pick = s;
  }
  if (!create) return NULL;
  *pick = (PtVolSnap){ .owner = b, .used_tick = ++c->tick };
  return pick;
}
static const void *pt_indices_backing(const TraceBuffers *b, bool paged) {
  return paged ? (const void *)b->indices.view : (const void *)b->indices.buffer.handle;
}
static bool pt_vol_snap_ok(const PtVolSnap *snap, const void *backing, bool replace,
                           bool paged, uint64_t prev_bank, const Maps *maps) {
  return snap && snap->valid && !replace && prev_bank != 0u &&
         snap->bank_version == prev_bank && snap->paged == paged &&
         backing != NULL && snap->backing == backing &&
         (!maps || snap->maps == maps);
}
static bool pt_vol_same(const PtVolEntry *a, const PtVolEntry *b) {
  return a->gen != 0u && a->gen == b->gen &&
         a->data == b->data && a->bounds == b->bounds &&
         a->data_off == b->data_off && a->bounds_off == b->bounds_off &&
         a->dwords == b->dwords && a->bwords == b->bwords;
}
static void pt_vol_note_prefix(const TraceBuffers *b, bool replace, bool paged,
                               uint64_t prev_bank, uint64_t next_bank, size_t prefix_end) {
  PtVolSnap *snap = pt_vol_snap_get(b, false);
  if (!snap) return;
  const void *backing = pt_indices_backing(b, paged);
  if (!pt_vol_snap_ok(snap, backing, replace, paged, prev_bank, NULL) || next_bank == 0u) {
    snap->valid = false;
    return;
  }
  for (uint32_t s = 0u; s < BS_VOL3D_MAX_COUNT; s++)
    if (snap->slots[s].gen && snap->slots[s].data_off < prefix_end)
      snap->slots[s].gen = 0u;
  snap->bank_version = next_bank;
}
// Keep every pt_write offset and byte count 16-byte aligned for paged RGBA32Uint.
static void pt_vol_write_words(Compute *g, Table *t, size_t off_words,
                               const void *src, size_t words) {
  size_t bulk = words & ~(size_t)3u;
  if (bulk) pt_write(g, t, off_words * 4u, src, bulk * 4u);
  size_t rem = words - bulk;
  if (rem) {
    uint32_t tail[4] = {0};
    memcpy(tail, (const uint32_t *)src + bulk, rem * 4u);
    pt_write(g, t, (off_words + bulk) * 4u, tail, sizeof tail);
  }
}

static bool pt_med_slot_used(const BsMedium3D *recs, uint32_t count, uint32_t slot) {
  for (uint32_t i = 0u; i < count; i++)
    if (recs[i].vol_slot == slot) return true;
  return false;
}

static const char *pt_medium_words(const World *w, size_t *out_meta, size_t *out_vol) {
  *out_meta = 0;
  *out_vol = 0;
  if (!w->mediums) return NULL;
  uint32_t med_count = 0u;
  const BsMedium3D *recs = pt_mediums_recs(w->mediums, &med_count);
  if (!recs || !med_count) return NULL;
  const Maps *maps = w->maps;
  if (!maps || !maps->vols || !maps->vol_count)
    return "Scene3D Medium3D volume bank is missing";
  for (uint32_t i = 0u; i < med_count; i++) {
    uint32_t slot = recs[i].vol_slot;
    if (slot >= maps->vol_count) return "Scene3D Medium3D volume slot out of range";
    const PtVol3D *v = &maps->vols[slot];
    if (!v->data || !v->bounds || !v->nx || !v->ny || !v->nz || !v->bx || !v->by || !v->bz)
      return "Scene3D Medium3D volume data is missing";
  }
  uint32_t vol_count = maps->vol_count;
  size_t meta = PtMedHdrWords;
  meta = sat_add_sz(meta, w->count);
  meta = sat_add_sz(meta, (uint64_t)med_count * PtMedRecWords);
  meta = sat_add_sz(meta, (uint64_t)w->null_vol_count * PtMedNullWords);
  meta = sat_add_sz(meta, (uint64_t)vol_count * PtMedVolWords);
  size_t vol = 0;
  for (uint32_t s = 0u; s < vol_count; s++) {
    if (!pt_med_slot_used(recs, med_count, s)) continue;
    const PtVol3D *v = &maps->vols[s];
    uint64_t vox = (uint64_t)v->nx * v->ny * v->nz;
    uint64_t dwords = v->f16 ? (vox > UINT64_MAX / 2u ? UINT64_MAX : vox * 2u) : vox;
    uint64_t dalign = dwords > UINT64_MAX - 3u ? UINT64_MAX : (dwords + 3u) & ~3ull;
    uint64_t bricks = (uint64_t)v->bx * v->by * v->bz;
    uint64_t bwords = bricks > UINT64_MAX / 4u ? UINT64_MAX : bricks * 4u;
    vol = sat_add_sz(vol, dalign);
    vol = sat_add_sz(vol, bwords);
  }
  if (sat_add_sz(meta, vol) > (size_t)UINT32_MAX)
    return "Scene3D Medium3D volumes exceed wgpu 32-bit word addressing";
  *out_meta = meta;
  *out_vol = vol;
  return NULL;
}

static size_t pt_medium_pack(Compute *g, TraceBuffers *b, const World *w,
                             uint32_t *dst, size_t abs_base, size_t vol_base,
                             bool replace, bool paged,
                             uint64_t prev_bank, uint64_t next_bank) {
  uint32_t med_count = 0u;
  const BsMedium3D *recs = pt_mediums_recs(w->mediums, &med_count);
  const Maps *maps = w->maps;
  uint32_t vol_count = maps->vol_count;
  uint32_t null_count = w->null_vol_count;
  size_t obj_rel = PtMedHdrWords;
  size_t recs_rel = obj_rel + w->count;
  size_t nulls_rel = recs_rel + (size_t)med_count * PtMedRecWords;
  size_t vols_rel = nulls_rel + (size_t)null_count * PtMedNullWords;
  size_t meta_words = vols_rel + (size_t)vol_count * PtMedVolWords;

  uint32_t flags = (w->med_analytic ? PtMedFlagAnalytic : 0u) |
                   (w->med_tlas_nulls ? PtMedFlagTlasNulls : 0u);
  dst[0] = flags;
  dst[1] = med_count;
  dst[2] = null_count;
  dst[3] = vol_count;
  dst[4] = (uint32_t)(abs_base + obj_rel);
  dst[5] = (uint32_t)(abs_base + recs_rel);
  dst[6] = (uint32_t)(abs_base + nulls_rel);
  dst[7] = (uint32_t)(abs_base + vols_rel);

  for (uint32_t j = 0u; j < w->count; j++) {
    const Object *o = &w->objects[j];
    uint32_t mid = (o->m.finish.w == BS_DRAW_INSTANCE && o->ext) ? o->ext->medium_id : 0u;
    if (mid > med_count) mid = 0u;
    dst[obj_rel + j] = mid | (o->null_med ? 0x80000000u : 0u);
  }
  memcpy(dst + recs_rel, recs, (size_t)med_count * sizeof(BsMedium3D));
  for (uint32_t k = 0u; k < null_count; k++) {
    const PtNullVol nv = w->null_vols[k];
    uint32_t *nd = dst + nulls_rel + (size_t)k * PtMedNullWords;
    float box[6] = {nv.bmin.x, nv.bmin.y, nv.bmin.z, nv.bmax.x, nv.bmax.y, nv.bmax.z};
    memcpy(nd + 0, box, 12);
    nd[3] = nv.inst;
    memcpy(nd + 4, box + 3, 12);
    nd[7] = nv.prio;
  }
  const void *backing = pt_indices_backing(b, paged);
  PtVolSnap *snap = pt_vol_snap_get(b, true);
  bool snap_ok = pt_vol_snap_ok(snap, backing, replace, paged, prev_bank, maps);
  PtVolEntry next_slots[BS_VOL3D_MAX_COUNT] = {0};
  size_t cur = vol_base;
  for (uint32_t s = 0u; s < vol_count; s++) {
    uint32_t *vd = dst + vols_rel + (size_t)s * PtMedVolWords;
    if (!pt_med_slot_used(recs, med_count, s)) {
      memset(vd, 0, PtMedVolWords * 4u);
      continue;
    }
    const PtVol3D *v = &maps->vols[s];
    size_t dwords = (size_t)v->nx * v->ny * v->nz * (v->f16 ? 2u : 1u);
    size_t bwords = (size_t)v->bx * v->by * v->bz * 4u;
    size_t data_off = cur;
    cur += (dwords + 3u) & ~(size_t)3u;
    size_t bounds_off = cur;
    cur += bwords;
    vd[0] = v->nx; vd[1] = v->ny; vd[2] = v->nz; vd[3] = v->f16 ? 1u : 0u;
    vd[4] = v->bx; vd[5] = v->by;
    vd[6] = (uint32_t)data_off;
    vd[7] = (uint32_t)bounds_off;
    PtVolEntry entry = {
      .gen = v->gen, .data = v->data, .bounds = v->bounds,
      .data_off = data_off, .bounds_off = bounds_off,
      .dwords = dwords, .bwords = bwords,
    };
    bool hit = snap_ok && s < BS_VOL3D_MAX_COUNT && pt_vol_same(&snap->slots[s], &entry);
    if (!hit) {
      pt_vol_write_words(g, &b->indices, data_off, v->data, dwords);
      pt_write(g, &b->indices, bounds_off * 4u, v->bounds, bwords * 4u);
    }
    if (s < BS_VOL3D_MAX_COUNT) next_slots[s] = entry;
  }
  if (snap) {
    memcpy(snap->slots, next_slots, sizeof next_slots);
    snap->backing = backing;
    snap->maps = maps;
    snap->bank_version = next_bank;
    snap->paged = paged;
    snap->valid = backing != NULL && next_bank != 0u;
  }
  return meta_words;
}
