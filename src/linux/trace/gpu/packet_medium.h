// Packs Medium3D records, PtNullVol bounds, and referenced Vol3D voxel/brick
// tables into the existing wgpu data[] stream immediately after the per-draw
// (triplanar_scale, specular_aa) pairs at batch->ext_base + 2 * w->count.
// Zero Batch layout growth and zero new GPU bindings. Included solely by packet.c.
#pragma once
#include "../medium.h"

enum {
  PtMedHdrWords = 8u,
  PtMedRecWords = BS_MEDIUM_WORDS,
  PtMedNullWords = 8u,
  PtMedVolWords = 8u,
  PtMedFlagAnalytic = 1u,
  PtMedFlagTlasNulls = 2u,
};
static_assert(sizeof(BsMedium3D) == PtMedRecWords * 4u);
static_assert(sizeof(V4) == 16u);

static bool pt_med_slot_used(const BsMedium3D *recs, uint32_t count, uint32_t slot) {
  for (uint32_t i = 0u; i < count; i++)
    if (recs[i].vol_slot == slot) return true;
  return false;
}

static const char *pt_medium_words(const World *w, size_t *out_words) {
  *out_words = 0;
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
  size_t total = PtMedHdrWords;
  total = sat_add_sz(total, w->count);
  total = sat_add_sz(total, (uint64_t)med_count * PtMedRecWords);
  total = sat_add_sz(total, (uint64_t)w->null_vol_count * PtMedNullWords);
  total = sat_add_sz(total, (uint64_t)vol_count * PtMedVolWords);
  for (uint32_t s = 0u; s < vol_count; s++) {
    if (!pt_med_slot_used(recs, med_count, s)) continue;
    const PtVol3D *v = &maps->vols[s];
    uint64_t vox = (uint64_t)v->nx * v->ny * v->nz;
    uint64_t dwords = v->f16 ? (vox > UINT64_MAX / 2u ? UINT64_MAX : vox * 2u) : vox;
    uint64_t bricks = (uint64_t)v->bx * v->by * v->bz;
    uint64_t bwords = bricks > UINT64_MAX / 4u ? UINT64_MAX : bricks * 4u;
    total = sat_add_sz(total, dwords);
    total = sat_add_sz(total, bwords);
  }
  if (total > (size_t)UINT32_MAX)
    return "Scene3D Medium3D volumes exceed wgpu 32-bit word addressing";
  *out_words = total;
  return NULL;
}

static size_t pt_medium_pack(const World *w, uint32_t *dst, size_t abs_base) {
  uint32_t med_count = 0u;
  const BsMedium3D *recs = pt_mediums_recs(w->mediums, &med_count);
  const Maps *maps = w->maps;
  uint32_t vol_count = maps->vol_count;
  uint32_t null_count = w->null_vol_count;
  size_t obj_rel = PtMedHdrWords;
  size_t recs_rel = obj_rel + w->count;
  size_t nulls_rel = recs_rel + (size_t)med_count * PtMedRecWords;
  size_t vols_rel = nulls_rel + (size_t)null_count * PtMedNullWords;
  size_t cur = vols_rel + (size_t)vol_count * PtMedVolWords;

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
    float b[6] = {nv.bmin.x, nv.bmin.y, nv.bmin.z, nv.bmax.x, nv.bmax.y, nv.bmax.z};
    memcpy(nd + 0, b, 12);
    nd[3] = nv.inst;
    memcpy(nd + 4, b + 3, 12);
    nd[7] = nv.prio;
  }
  for (uint32_t s = 0u; s < vol_count; s++) {
    uint32_t *vd = dst + vols_rel + (size_t)s * PtMedVolWords;
    if (!pt_med_slot_used(recs, med_count, s)) {
      memset(vd, 0, PtMedVolWords * 4u);
      continue;
    }
    const PtVol3D *v = &maps->vols[s];
    size_t dwords = (size_t)v->nx * v->ny * v->nz * (v->f16 ? 2u : 1u);
    size_t bwords = (size_t)v->bx * v->by * v->bz * 4u;
    vd[0] = v->nx; vd[1] = v->ny; vd[2] = v->nz; vd[3] = v->f16 ? 1u : 0u;
    vd[4] = v->bx; vd[5] = v->by;
    vd[6] = (uint32_t)(abs_base + cur);
    memcpy(dst + cur, v->data, dwords * 4u);
    cur += dwords;
    vd[7] = (uint32_t)(abs_base + cur);
    memcpy(dst + cur, v->bounds, bwords * 4u);
    cur += bwords;
  }
  return cur;
}
