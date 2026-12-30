// Packs analytic SphereCloud3D BVH nodes and per-sphere payloads into the
// existing wgpu nodes[] and data[] streams with zero Batch growth and zero new
// bindings. The 8-word header offset is stored in objects[w->count].mesh
// (the first appended sphere-cloud DrawPacket). Included solely by packet.c.
#pragma once
#include "../spheres.h"

enum {
  PtSpHdrWords = 8u,
  PtSpFlagMixed = 1u,
  PtSpFlagExt = 2u,
  PtSpFlagRot = 4u,
};

static const char *pt_spheres_size(const World *w, size_t *out_nodes, size_t *out_words) {
  *out_nodes = 0;
  *out_words = 0;
  const PtSpheres *sp = w->spheres;
  if (!sp || !sp->cloud_count) return NULL;
  uint64_t used = sp->tree.used;
  uint64_t total = sp->total;
  uint64_t clouds = sp->cloud_count;
  uint64_t per = 4ull + (sp->has_ext ? 8ull : 0ull) + (sp->has_rot ? 4ull : 0ull);
  if (total > UINT64_MAX / per || clouds > UINT64_MAX / 2ull)
    return "Scene3D SphereCloud3D exceeds a 128 MiB wgpu binding";
  uint64_t leaf_words = used ? (used + 1ull) / 2ull + total : 0ull;
  uint64_t payload = total * per;
  uint64_t cloud_words = clouds * 2ull;
  if (leaf_words > UINT64_MAX - PtSpHdrWords ||
      cloud_words > UINT64_MAX - (leaf_words + PtSpHdrWords) ||
      payload > UINT64_MAX - (leaf_words + PtSpHdrWords + cloud_words))
    return "Scene3D SphereCloud3D exceeds a 128 MiB wgpu binding";
  uint64_t words = leaf_words + PtSpHdrWords + cloud_words + payload;
  if (used > BS_STORAGE_LIMIT / sizeof(Node) || words > BS_STORAGE_LIMIT / 4u)
    return "Scene3D SphereCloud3D exceeds a 128 MiB wgpu binding";
  *out_nodes = (size_t)used;
  *out_words = (size_t)words;
  return NULL;
}

static void pt_spheres_pack(const World *w, Stream *s, DrawPacket *draws) {
  const PtSpheres *sp = w->spheres;
  if (!sp || !sp->cloud_count) return;
  uint32_t root = UINT32_MAX;
  if (sp->tree.used) {
    root = (uint32_t)(s->base + s->nn);
    append(s, &sp->tree, w->bank, NULL);
  }
  size_t hdr_rel = s->nw;
  uint32_t hdr_abs = (uint32_t)(s->offset + hdr_rel);
  s->nw += PtSpHdrWords;
  uint32_t clouds_off = (uint32_t)(s->offset + s->nw);
  for (uint32_t c = 0u; c < sp->cloud_count; c++) {
    s->words[s->nw++] = sp->clouds[c].first;
    s->words[s->nw++] = sp->clouds[c].mask;
  }
  uint32_t pos_off = (uint32_t)(s->offset + s->nw);
  memcpy(s->words + s->nw, sp->pos_r, (size_t)sp->total * sizeof(V4));
  s->nw += (size_t)sp->total * 4u;
  uint32_t ext_off = 0u;
  if (sp->has_ext) {
    ext_off = (uint32_t)(s->offset + s->nw);
    for (uint32_t i = 0u; i < sp->total; i++) {
      uint32_t *ed = s->words + s->nw + (size_t)i * 8u;
      memcpy(ed, &sp->ext0[i], 16u);
      memcpy(ed + 4u, &sp->ext1[i], 12u);
      ed[7] = sp->tint[i];
    }
    s->nw += (size_t)sp->total * 8u;
  }
  uint32_t rot_off = 0u;
  if (sp->has_rot) {
    rot_off = (uint32_t)(s->offset + s->nw);
    memcpy(s->words + s->nw, sp->rot, (size_t)sp->total * sizeof(V4));
    s->nw += (size_t)sp->total * 4u;
  }
  uint32_t flags = (sp->mixed_mask ? PtSpFlagMixed : 0u) |
                   (sp->has_ext ? PtSpFlagExt : 0u) |
                   (sp->has_rot ? PtSpFlagRot : 0u);
  uint32_t *h = s->words + hdr_rel;
  h[0] = root;
  h[1] = sp->cloud_count;
  h[2] = sp->union_mask;
  h[3] = flags;
  h[4] = clouds_off;
  h[5] = pos_off;
  h[6] = ext_off;
  h[7] = rot_off;
  for (uint32_t c = 0u; c < sp->cloud_count; c++)
    draws[w->count + c].mesh = hdr_abs;
}
