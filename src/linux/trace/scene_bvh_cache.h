// Byte-exact BVH-reuse matcher for Scene3D bank replacement, included solely
// by src/linux/trace/scene.c. Mesh.tree (including Packed) and Mesh.flat are
// strictly mesh-local, so shifted bank offsets reuse them verbatim.
#pragma once

static inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
static inline uint32_t load_u32(const void *p) {
  uint32_t u;
  memcpy(&u, p, sizeof u);
  return u;
}
// Cheap O(1) bucket key for reordered meshes. Every candidate is still
// verified byte-for-byte in mesh_bytes_equal before its BVH is reused.
static uint64_t mesh_sig(uint32_t count, uint32_t length, const float *v, const uint32_t *ix) {
  uint64_t vw = 8ull * bank_vertices(count);
  uint64_t h = mix64(((uint64_t)count << 32) | length);
  if (vw) {
    uint64_t p[4] = {0, vw / 3, (2 * vw) / 3, vw - 1};
    for (unsigned k = 0; k < 4; k++) h = mix64(h ^ load_u32(v + p[k]));
  }
  if (length) {
    uint32_t q[3] = {0, length / 2, length - 1};
    for (unsigned k = 0; k < 3; k++) h = mix64(h ^ ix[q[k]]);
  }
  return h;
}
static bool mesh_bytes_equal(const Bank *old, uint32_t o, const float *nv_buf,
                             const uint32_t *ni_buf, Span sp) {
  const uint32_t *os = old->spans + 4ull * o;
  if ((os[1] & GroomBit) || os[1] != sp.count || os[3] != sp.length) return false;
  if (!old->meshes[o].tree.used || !old->meshes[o].tree.nodes) return false;
  uint64_t vbytes = 32ull * bank_vertices(sp.count);
  uint64_t ibytes = 4ull * sp.length;
  return !memcmp(old->indices + os[2], ni_buf + sp.index, (size_t)ibytes) &&
         !memcmp(old->vertices + 8ull * os[0], nv_buf + 8ull * sp.start, (size_t)vbytes);
}
// Match each range-checked non-groom mesh in `next` to at most one byte-identical
// non-groom mesh in `old`, storing its index in `donor[m]` (or UINT32_MAX).
// Mesh.tree (including Packed) and Mesh.flat are strictly mesh-local, so shifted
// bank offsets reuse them verbatim; `old` stays untouched until commit.
static bool match_reusable_meshes(const Bank *old, const Bank *next, uint32_t *donor) {
  uint32_t old_n = old->ns / 4, new_n = next->ns / 4;
  for (uint32_t m = 0; m < new_n; m++) donor[m] = UINT32_MAX;
  uint8_t *claimed = calloc(old_n, 1);
  if (!claimed) return false;
  uint32_t unclaimed = 0;
  for (uint32_t o = 0; o < old_n; o++) {
    if (!(old->spans[4ull * o + 1] & GroomBit) &&
        old->meshes[o].tree.used && old->meshes[o].tree.nodes)
      unclaimed++;
    else
      claimed[o] = 1;
  }
  uint32_t misses = 0;
  // Pass 1: same-slot fast path for topology changes anywhere in the bank.
  for (uint32_t m = 0; m < new_n; m++) {
    const uint32_t *ms = next->spans + 4ull * m;
    if (ms[1] & GroomBit) continue;
    Span sp = {ms[0], ms[1], ms[2], ms[3]};
    if (m < old_n && !claimed[m] &&
        mesh_bytes_equal(old, m, next->vertices, next->indices, sp)) {
      donor[m] = m;
      claimed[m] = 1;
      unclaimed--;
    } else {
      misses++;
    }
  }
  // Pass 2: sample-hashed lookup for inserted, removed, or reordered meshes.
  if (misses && unclaimed) {
    size_t cap = 16;
    while (cap < (size_t)unclaimed * 2 && cap < (1u << 24)) cap <<= 1;
    uint32_t *head = malloc(cap * sizeof(uint32_t));
    uint32_t *link = malloc((size_t)old_n * sizeof(uint32_t));
    if (!head || !link) { free(head); free(link); free(claimed); return false; }
    memset(head, 0xff, cap * sizeof(uint32_t));
    size_t mask = cap - 1;
    for (uint32_t o = 0; o < old_n; o++) {
      if (claimed[o]) continue;
      const uint32_t *os = old->spans + 4ull * o;
      size_t slot = (size_t)mesh_sig(os[1], os[3], old->vertices + 8ull * os[0],
                                     old->indices + os[2]) & mask;
      link[o] = head[slot];
      head[slot] = o;
    }
    enum { MaxProbes = 32 };
    for (uint32_t m = 0; m < new_n && unclaimed; m++) {
      if (donor[m] != UINT32_MAX) continue;
      const uint32_t *ms = next->spans + 4ull * m;
      if (ms[1] & GroomBit) continue;
      Span sp = {ms[0], ms[1], ms[2], ms[3]};
      size_t slot = (size_t)mesh_sig(sp.count, sp.length, next->vertices + 8ull * sp.start,
                                     next->indices + sp.index) & mask;
      uint32_t *prev = &head[slot];
      unsigned probes = 0;
      while (*prev != UINT32_MAX && probes < MaxProbes) {
        uint32_t o = *prev;
        if (mesh_bytes_equal(old, o, next->vertices, next->indices, sp)) {
          donor[m] = o;
          *prev = link[o];
          unclaimed--;
          break;
        }
        prev = &link[o];
        probes++;
      }
    }
    free(head);
    free(link);
  }
  free(claimed);
  return true;
}
