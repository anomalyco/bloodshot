// Multi-mesh DynamicMesh3D (PATCH_MULTI_TAG) parser and incremental bank
// updater, included by scene.c. Mirrors src/mac/pathtrace_dyn.h and
// src/geometry/mesh/patch3d.blood using portable C23 for Linux and Windows.
#pragma once

static const uint32_t PatchWindowTag = 0xFFFFFFFDu;
static const uint32_t PatchMultiTag = 0xFFFFFFFEu;
static const uint32_t PatchMultiMagic = 0x424D4431u;

typedef struct {
  uint32_t mesh;
  const float *data;
  uint32_t words;
} PatchRec;

static inline uint32_t patch_u32(const float *p, uint64_t idx) {
  uint32_t u = 0;
  memcpy(&u, p + idx, sizeof u);
  return u;
}

static inline const PatchRec *find_patch(const PatchRec *recs, uint32_t nrec, uint32_t mesh) {
  for (uint32_t r = 0; r < nrec; r++)
    if (recs[r].mesh == mesh) return &recs[r];
  return NULL;
}

static const char *parse_multi_patch(const Patch *pose, const uint32_t *s, uint32_t ns,
                                     uint32_t nv, PatchRec *out, uint32_t *out_count) {
  *out_count = 0;
  if (!s || !out || ns < 4 || ns % 4 || !nv || nv % 8)
    return "invalid Scene3D mesh range";
  if (!pose->data || pose->n < 4)
    return "invalid Scene3D dynamic mesh packet";
  uint32_t magic = patch_u32(pose->data, 0);
  uint32_t nrec = patch_u32(pose->data, 1);
  uint32_t rsvd = patch_u32(pose->data, 3);
  if (magic != PatchMultiMagic || nrec == 0 || nrec > BS_DYN_MESH_MAX_PER_FRAME || rsvd != 0)
    return "invalid Scene3D dynamic mesh header";
  uint32_t mesh_count = ns / 4;
  uint64_t at = 4;
  for (uint32_t r = 0; r < nrec; r++) {
    if (pose->n - at < 4) return "truncated Scene3D dynamic mesh record";
    uint32_t mid = patch_u32(pose->data, at);
    uint32_t vcount = patch_u32(pose->data, at + 1);
    uint32_t poses = patch_u32(pose->data, at + 2);
    uint32_t rr = patch_u32(pose->data, at + 3);
    at += 4;
    if ((rr & ~1u) != 0 || mid >= mesh_count || (poses != 1u && poses != 2u))
      return "invalid Scene3D dynamic mesh record";
    for (uint32_t q = 0; q < r; q++)
      if (out[q].mesh == mid) return "duplicate Scene3D dynamic mesh writer";
    uint64_t base = 4ull * mid;
    uint32_t tag = s[base + 1u], icount = s[base + 3u];
    bool pair = (tag & MotionBit) != 0;
    bool painted = (tag & PaintBit) != 0;
    if ((tag & GroomBit) || painted != ((rr & 1u) != 0) || pair != (poses == 2u) ||
        (tag & CountMask) != vcount || vcount == 0 || vcount > BS_DYN_MESH_MAX_VERTS ||
        icount == 0 || icount > BS_DYN_MESH_MAX_INDICES || icount % 3u)
      return "Scene3D dynamic mesh does not match bank layout";
    uint64_t words = ((uint64_t)poses + (painted ? 1u : 0u)) * (uint64_t)vcount * 8ull;
    uint64_t first_w = 8ull * s[base];
    if (words > pose->n - at || first_w > nv || words > nv - first_w)
      return "Scene3D dynamic mesh payload out of range";
    out[r] = (PatchRec){ .mesh = mid, .data = pose->data + at, .words = (uint32_t)words };
    at += words;
  }
  if (at != pose->n) return "trailing data in Scene3D dynamic mesh packet";
  *out_count = nrec;
  return NULL;
}

static const char *multi_patch_layout(const uint32_t *s, uint32_t ns, uint32_t nv,
                                      const PatchRec *recs, uint32_t nrec, bool *contiguous_out) {
  uint32_t mesh_count = ns / 4;
  bool contiguous = true;
  uint64_t cursor = 0;
  for (uint32_t m = 0; m < mesh_count; m++) {
    uint64_t sv = bank_vertices(s[4ull * m + 1]);
    if (s[4ull * m] != cursor || sv > nv / 8 - cursor) { contiguous = false; break; }
    cursor += sv;
  }
  if (cursor != nv / 8) contiguous = false;
  if (!contiguous) {
    for (uint32_t r = 0; r < nrec; r++) {
      uint32_t pm = recs[r].mesh;
      uint64_t a0 = s[4ull * pm], a1 = a0 + bank_vertices(s[4ull * pm + 1]);
      for (uint32_t m = 0; m < mesh_count; m++) {
        if (m == pm) continue;
        uint64_t b0 = s[4ull * m], b1 = b0 + bank_vertices(s[4ull * m + 1]);
        if (a0 < b1 && b0 < a1) return "Scene3D sampled vertices overlap another mesh";
      }
    }
  }
  *contiguous_out = contiguous;
  return NULL;
}

// Update only meshes whose effective bytes changed (including reverting an
// omitted dynamic mesh back to its rest pose in in.v). Validates and builds
// every dirty BVH before mutating b so any error leaves the resident bank intact.
static const char *update_multi_in_place(Bank *b, Input in, const PatchRec *recs,
                                         uint32_t nrec, bool *handled) {
  *handled = false;
  const uint32_t *s = in.s;
  uint32_t mesh_count = (uint32_t)(in.ns / 4);
  uint32_t *dirty = malloc((size_t)mesh_count * sizeof(uint32_t));
  if (!dirty) return "Scene3D mesh allocation failed";
  uint32_t ndirty = 0;
  for (uint32_t m = 0; m < mesh_count; m++) {
    const PatchRec *pr = find_patch(recs, nrec, m);
    uint64_t first_w = 8ull * s[4ull * m];
    uint64_t words = 8ull * bank_vertices(s[4ull * m + 1]);
    const float *src = pr ? pr->data : in.v + first_w;
    if (memcmp(b->vertices + first_w, src, (size_t)(4ull * words)) != 0) {
      if (s[4ull * m + 1] & GroomBit) { free(dirty); return NULL; }
      dirty[ndirty++] = m;
    }
  }
  *handled = true;
  if (!ndirty) { free(dirty); return NULL; }
  for (uint32_t d = 0; d < ndirty; d++) {
    uint32_t m = dirty[d], tag = s[4ull * m + 1];
    uint64_t first_w = 8ull * s[4ull * m], words = 8ull * bank_vertices(tag);
    const PatchRec *pr = find_patch(recs, nrec, m);
    const float *src = pr ? pr->data : in.v + first_w;
    if (!all_finite(src, (size_t)words)) { free(dirty); return "non-finite Scene3D vertex"; }
    if ((tag & PaintBit) && !paint_valid(src + 8ull * pose_vertices(tag), tag & CountMask)) {
      free(dirty);
      return "Scene3D paint outside [0,1]";
    }
  }
  Mesh *built = calloc(ndirty, sizeof(Mesh));
  if (!built) { free(dirty); return "Scene3D mesh allocation failed"; }
  for (uint32_t d = 0; d < ndirty; d++) {
    uint32_t m = dirty[d];
    const PatchRec *pr = find_patch(recs, nrec, m);
    const float *src = pr ? pr->data : in.v + 8ull * s[4ull * m];
    built[d].span = b->meshes[m].span;
    if (!pt_mesh(&built[d], src, in.i)) {
      for (uint32_t q = 0; q < d; q++) pt_free_tree(&built[q].tree);
      free(built);
      free(dirty);
      return "cannot rebuild Scene3D pose";
    }
  }
  uint32_t last = mesh_count - 1;
  bool prefix_dirty = false;
  for (uint32_t d = 0; d < ndirty; d++) {
    uint32_t m = dirty[d];
    uint64_t first_w = 8ull * s[4ull * m], words = 8ull * bank_vertices(s[4ull * m + 1]);
    const PatchRec *pr = find_patch(recs, nrec, m);
    const float *src = pr ? pr->data : in.v + first_w;
    if (m != last) prefix_dirty = true;
    pt_free_tree(&b->meshes[m].tree);
    b->meshes[m] = built[d];
    memcpy(b->vertices + first_w, src, (size_t)(4ull * words));
  }
  b->version++;
  // Advance prefix when any non-final mesh changed so wgpu packet.c re-uploads
  // the full bank instead of taking its final-mesh-only tail update path.
  if (prefix_dirty) b->prefix = b->version;
  free(built);
  free(dirty);
  return NULL;
}
