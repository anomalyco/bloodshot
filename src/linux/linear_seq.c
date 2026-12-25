// Pure C23 resident EXR sequence cache, canonical SHA-256, and BT.709 BGRA8 converter.
// Compiled on Linux and, unchanged, on Windows with clang-cl (paths, identity and IO come
// from src/win/media_shared.h there).
#define _GNU_SOURCE
#include "linear_seq.h"
#include "rows.h"

#if !defined(_WIN32)
#include "../plate_ipc.h"
#endif

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/stat.h>
#endif

#include "linear_seq_internal.h"

BsLinuxSeqCache *bs_linux_seq_create(uint32_t width, uint32_t height, size_t budget_bytes) {
  if (!width || !height || width > 8192 || height > 8192 || (uint64_t)width * height > 8192ull * 4320ull)
    return NULL;
  BsLinuxSeqCache *c = calloc(1, sizeof *c);
  if (!c) return NULL;
  c->width = width;
  c->height = height;
  c->frame_bytes = (uint64_t)width * height * 8u;
  uint64_t budget = budget_bytes ? (uint64_t)budget_bytes : 512ull * 1024 * 1024;
  c->budget = budget > c->frame_bytes ? budget : c->frame_bytes;
  uint64_t frames = c->budget / c->frame_bytes;
  c->capacity = (uint32_t)(frames > SEQ_MAX_ENTRIES ? SEQ_MAX_ENTRIES : frames);
  uint32_t table_size = 64;
  while (table_size < c->capacity * 2) table_size <<= 1;
  c->entries = calloc(c->capacity, sizeof(SeqEntry));
  c->table = malloc((size_t)table_size * sizeof(int32_t));
  if (!c->entries || !c->table) {
    free(c->entries);
    free(c->table);
    free(c);
    return NULL;
  }
  for (uint32_t i = 0; i < table_size; i++)
    c->table[i] = -1;
  c->table_mask = table_size - 1;
  return c;
}

void bs_linux_seq_destroy(BsLinuxSeqCache *c) {
  if (!c) return;
  for (uint32_t i = 0; i < BS_LINUX_SEQ_SLOTS; i++)
    seq_free_slot(&c->slots[i]);
  for (uint32_t i = 0; i < c->entry_count; i++)
    free(c->entries[i].pixels);
  free(c->entries);
  free(c->table);
  free(c);
}

static bool seq_check_layer(const char *layer, char out[SEQ_LAYER_CAP], char *err, size_t cap) {
  const char *s = layer ? layer : "";
  size_t n = strlen(s);
  if (n >= SEQ_LAYER_CAP) return seq_fail(err, cap, "sequence layer name exceeds 128 bytes");
  memcpy(out, s, n + 1);
  return true;
}

bool bs_linux_seq_bind_still(BsLinuxSeqCache *c, uint32_t slot, const char *path,
                             const char *layer, char *err, size_t cap) {
  if (!c || slot >= BS_LINUX_SEQ_SLOTS || !path || !bs_linear_path_absolute(path) ||
      strlen(path) >= BS_LINEAR_PATH_MAX)
    return seq_fail(err, cap, "invalid linear EXR still slot or path");
  SeqSlot next = {.kind = SEQ_STILL, .count = 1};
  if (!seq_check_layer(layer, next.layer, err, cap)) return false;
  snprintf(next.head, BS_LINEAR_PATH_MAX, "%s", path);
  if (!seq_evict_slot(c, slot))
    return seq_fail(err, cap, "linear EXR slot %u has active frames in use", slot);
  seq_free_slot(&c->slots[slot]);
  c->slots[slot] = next;
  return true;
}

bool bs_linux_seq_bind_pattern(BsLinuxSeqCache *c, uint32_t slot, const char *pattern,
                               int64_t frame_origin, uint64_t count, const char *layer,
                               char *err, size_t cap) {
  if (!c || slot >= BS_LINUX_SEQ_SLOTS || !pattern || !bs_linear_path_absolute(pattern) ||
      !seq_range_ok(frame_origin, count))
    return seq_fail(err, cap, "invalid linear EXR sequence pattern or range");
  SeqSlot next = {.kind = SEQ_PATTERN, .origin = frame_origin, .count = count};
  if (!seq_check_layer(layer, next.layer, err, cap)) return false;
  bool ok = strchr(pattern, '%') ? seq_parse_printf(&next, pattern, err, cap)
                                 : seq_parse_hash(&next, pattern, err, cap);
  if (!ok) return false;
  if (next.unsigned_conv && frame_origin < 0)
    return seq_fail(err, cap, "unsigned pattern specifier requires non-negative frame_origin");
  char sample[BS_LINEAR_PATH_MAX];
  if (!seq_resolve(&next, slot, 0, sample, err, cap) ||
      !seq_resolve(&next, slot, count - 1, sample, err, cap))
    return false;
  if (!seq_evict_slot(c, slot))
    return seq_fail(err, cap, "linear EXR slot %u has active frames in use", slot);
  seq_free_slot(&c->slots[slot]);
  c->slots[slot] = next;
  return true;
}

bool bs_linux_seq_bind_list(BsLinuxSeqCache *c, uint32_t slot, const char *paths_nl,
                            size_t len, const char *layer, char *err, size_t cap) {
  if (!c || slot >= BS_LINUX_SEQ_SLOTS || !paths_nl || !len)
    return seq_fail(err, cap, "invalid linear EXR sequence list");
  SeqSlot next = {.kind = SEQ_LIST};
  if (!seq_check_layer(layer, next.layer, err, cap)) return false;
  size_t count = 0;
  for (size_t i = 0; i < len; ) {
    size_t start = i;
    while (i < len && paths_nl[i] != '\n') i++;
    size_t plen = i - start;
    if (i < len && paths_nl[i] == '\n') i++;
    if (!plen) {
      if (i == len && count > 0) break;
      seq_free_slot(&next);
      return seq_fail(err, cap, "empty path in EXR sequence list");
    }
    if (plen >= BS_LINEAR_PATH_MAX || !bs_linear_path_absolute_n(paths_nl + start, plen)) {
      seq_free_slot(&next);
      return seq_fail(err, cap, "invalid path in EXR sequence list");
    }
    char **grown = realloc(next.paths, (count + 1) * sizeof(char *));
    char *copy = malloc(plen + 1);
    if (!grown || !copy) {
      free(copy);
      if (grown) next.paths = grown;
      seq_free_slot(&next);
      return seq_fail(err, cap, "cannot allocate EXR sequence list");
    }
    memcpy(copy, paths_nl + start, plen);
    copy[plen] = '\0';
    next.paths = grown;
    next.paths[count++] = copy;
    next.path_count = count;
  }
  if (!count) return seq_fail(err, cap, "empty EXR sequence list");
  next.count = count;
  if (!seq_evict_slot(c, slot)) {
    seq_free_slot(&next);
    return seq_fail(err, cap, "linear EXR slot %u has active frames in use", slot);
  }
  seq_free_slot(&c->slots[slot]);
  c->slots[slot] = next;
  return true;
}

#if !defined(_WIN32)
// A stream-plate sequence has no local paths: the plate bridge owns the files and names each one in its reply.
bool bs_linux_seq_bind_stream(BsLinuxSeqCache *c, uint32_t slot, uint32_t index,
                            int64_t frame_origin, uint64_t count, const char *layer,
                            char *err, size_t cap) {
  if (!c || slot >= BS_LINUX_SEQ_SLOTS || index > BS_PLATE_MAX_INDEX || !seq_range_ok(frame_origin, count))
    return seq_fail(err, cap, "invalid stream sequence slot, index or frame range");
  SeqSlot next = {.kind = SEQ_STREAM, .origin = frame_origin, .count = count, .stream_index = index};
  if (!seq_check_layer(layer, next.layer, err, cap)) return false;
  if (!seq_evict_slot(c, slot))
    return seq_fail(err, cap, "linear EXR slot %u has active frames in use", slot);
  seq_free_slot(&c->slots[slot]);
  c->slots[slot] = next;
  return true;
}
#endif

const BsHalf *bs_linux_seq_fetch(BsLinuxSeqCache *c, uint32_t slot, uint64_t picture,
                                 char *err, size_t cap) {
  if (!c || slot >= BS_LINUX_SEQ_SLOTS || c->slots[slot].kind == SEQ_UNBOUND) {
    seq_fail(err, cap, "linear EXR slot %u is unbound", slot);
    return NULL;
  }
  const SeqSlot *bound = &c->slots[slot];
  if (picture >= bound->count) {
    seq_fail(err, cap, "picture %llu outside sequence slot %u", (unsigned long long)picture, slot);
    return NULL;
  }
  int32_t *cell = seq_cell(c, slot, picture);
  SeqEntry *entry = (cell && *cell >= 0 && c->entries[*cell].alive) ? &c->entries[*cell] : NULL;
  char path[BS_LINEAR_PATH_MAX] = {0};
  SeqIdentity id = {0};
  uint64_t generation = 0;
  bool hit;
#if !defined(_WIN32)
  if (bound->kind == SEQ_STREAM) {
    BsPlateAnswer answer = {0};
    if (!bs_plate_fetch(bound->stream_index, picture, entry ? entry->generation : 0, &answer, err, cap))
      return NULL;
    hit = answer.kind == BS_PLATE_HIT;
    if (!hit && entry && entry->in_use) {
      seq_fail(err, cap, "live picture changed during composition");
      return NULL;
    }
    generation = answer.generation;
    if (!hit) memcpy(path, answer.path, strlen(answer.path) + 1);
  } else
#endif
  {
    if (!seq_resolve(bound, slot, picture, path, err, cap)) return NULL;
#if defined(_WIN32)
    if (!bs_media_identity(path, &id)) {
      seq_fail(err, cap, "sequence frame %s is missing, not a regular file, or a link", path);
      return NULL;
    }
#else
    struct stat st;
    if (lstat(path, &st) != 0) {
      seq_fail(err, cap, "sequence frame %s: %s", path, strerror(errno));
      return NULL;
    }
    if (!S_ISREG(st.st_mode)) {
      seq_fail(err, cap, "sequence frame %s is not a regular file", path);
      return NULL;
    }
    id = (SeqIdentity){(int64_t)st.st_dev, (int64_t)st.st_ino, (int64_t)st.st_size,
                      (int64_t)st.st_mtim.tv_sec, (int64_t)st.st_mtim.tv_nsec,
                      (int64_t)st.st_ctim.tv_sec, (int64_t)st.st_ctim.tv_nsec};
#endif
    hit = entry && memcmp(&entry->identity, &id, sizeof id) == 0;
  }
  if (hit && entry && entry->pixels) {
    c->stats.hits++;
    entry->last_tick = ++c->tick;
    entry->in_use = true;
    return entry->pixels;
  }
  // The stack borrows pixels until end_frame. A dirty reload in the
  // middle of that stack would invalidate a previous layer's pointer.
  if (entry && entry->in_use) {
    seq_fail(err, cap, "EXR changed while composing; retry the frame");
    return NULL;
  }
  if (!path[0]) { // a hit without a resident plate leaves no path to decode
    seq_fail(err, cap, "sequence slot %u has no resident picture %llu", slot, (unsigned long long)picture);
    return NULL;
  }
  BsLinearExrInfo info = {0};
  if (!bs_linear_exr_probe_layer(path, bound->layer, &info, err, cap) ||
      !plate_check(&info, err, cap))
    return NULL;
  if (info.width != c->width || info.height != c->height) {
    seq_fail(err, cap, "EXR plate is %ux%u, expected %ux%u", info.width, info.height, c->width, c->height);
    return NULL;
  }
  BsHalf *decoded = malloc((size_t)c->frame_bytes);
  if (!decoded) {
    seq_fail(err, cap, "cannot allocate EXR frame");
    return NULL;
  }
  if (!bs_linear_exr_read_layer_into(path, bound->layer, &info, decoded,
                                     (size_t)c->width * 8u, (size_t)c->frame_bytes, err, cap)) {
    free(decoded);
    return NULL;
  }
  if (entry) {
    free(entry->pixels);
    entry->pixels = decoded;
    entry->identity = id;
    entry->generation = generation;
    entry->last_tick = ++c->tick;
    entry->in_use = true;
    c->stats.dirty_reloads++;
    return entry->pixels;
  }
  while (c->stats.resident_bytes + c->frame_bytes > c->budget && seq_evict_one(c)) {}
  c->stats.misses++;
  int32_t fresh = c->stats.resident_bytes + c->frame_bytes > c->budget ? -1 : seq_take_index(c);
  if (fresh < 0) {
    free(decoded);
    seq_fail(err, cap, "linear EXR cache budget exhausted by active layers");
    return NULL;
  }
  if ((uint64_t)c->tombstones + c->stats.resident_frames + 1 >= ((uint64_t)c->table_mask + 1) / 2)
    seq_rehash(c);
  cell = seq_cell(c, slot, picture);
  if (!cell) {
    seq_rehash(c);
    cell = seq_cell(c, slot, picture);
  }
  c->entries[fresh] = (SeqEntry){
      .alive = true, .in_use = true, .slot = slot, .picture = picture,
      .last_tick = ++c->tick, .bytes = c->frame_bytes, .identity = id, .generation = generation, .pixels = decoded,
  };
  if (cell) {
    if (*cell == -2 && c->tombstones > 0) c->tombstones--;
    *cell = fresh;
  }
  c->stats.resident_frames++;
  c->stats.resident_bytes += c->frame_bytes;
  return c->entries[fresh].pixels;
}

void bs_linux_seq_end_frame(BsLinuxSeqCache *c) {
  if (!c) return;
  for (uint32_t i = 0; i < c->entry_count; i++)
    if (c->entries[i].alive) c->entries[i].in_use = false;
}

BsLinuxCacheStats bs_linux_seq_stats(const BsLinuxSeqCache *c) {
  return c ? c->stats : (BsLinuxCacheStats){0};
}

uint64_t bs_linux_seq_count(const BsLinuxSeqCache *c, uint32_t slot) {
  return (!c || slot >= BS_LINUX_SEQ_SLOTS || c->slots[slot].kind == SEQ_UNBOUND)
             ? 0
             : c->slots[slot].count;
}

static float oetf709(float x) {
  if (!(x > 0.0f)) return 0.0f;
  if (x >= 1.0f) return 1.0f;
  return x < 0.0180539685f ? 4.5f * x : 1.0992968268f * powf(x, 0.45f) - 0.0992968268f;
}

static uint8_t u8_code(float x) {
  float c = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
  return (uint8_t)(c * 255.0f + 0.5f);
}

typedef struct {
  const BsHalf *src;
  uint8_t *dst;
  unsigned stride, x, y, w, h, out_w, out_h;
  bool transparent;
} Crop;

static void display_row(void *ctx, unsigned y) {
  const Crop *job = ctx;
  const BsHalf *src = job->src;
  uint8_t *dst_bgra = job->dst;
  unsigned crop_x = job->x, crop_y = job->y, crop_w = job->w, crop_h = job->h;
  unsigned dst_w = job->out_w, dst_h = job->out_h, src_w = job->stride;
  bool transparent = job->transparent;
  bool nearest = crop_w == dst_w && crop_h == dst_h;
  for (uint32_t x = 0; x < dst_w; x++) {
    float v[4];
    if (nearest) {
      const BsHalf *p = src + ((size_t)(crop_y + y) * src_w + (crop_x + x)) * 4;
      for (int c = 0; c < 4; c++)
        v[c] = bs_float_from_half(p[c]);
    } else {
      float px = ((float)x + 0.5f) * (float)crop_w / (float)dst_w + (float)crop_x - 0.5f;
      float py = ((float)y + 0.5f) * (float)crop_h / (float)dst_h + (float)crop_y - 0.5f;
      int fx = (int)floorf(px), fy = (int)floorf(py);
      float tx = px - (float)fx, ty = py - (float)fy;
      int minx = (int)crop_x, maxx = (int)(crop_x + crop_w - 1);
      int miny = (int)crop_y, maxy = (int)(crop_y + crop_h - 1);
      int x0 = fx < minx ? minx : (fx > maxx ? maxx : fx);
      int x1 = fx + 1 < minx ? minx : (fx + 1 > maxx ? maxx : fx + 1);
      int y0 = fy < miny ? miny : (fy > maxy ? maxy : fy);
      int y1 = fy + 1 < miny ? miny : (fy + 1 > maxy ? maxy : fy + 1);
      const BsHalf *a = src + ((size_t)y0 * src_w + x0) * 4;
      const BsHalf *b = src + ((size_t)y0 * src_w + x1) * 4;
      const BsHalf *c0 = src + ((size_t)y1 * src_w + x0) * 4;
      const BsHalf *d = src + ((size_t)y1 * src_w + x1) * 4;
      for (int k = 0; k < 4; k++) {
        float top = bs_float_from_half(a[k]) * (1.0f - tx) + bs_float_from_half(b[k]) * tx;
        float bot = bs_float_from_half(c0[k]) * (1.0f - tx) + bs_float_from_half(d[k]) * tx;
        v[k] = top * (1.0f - ty) + bot * ty;
      }
    }
    float r = isfinite(v[0]) ? v[0] : 0.0f;
    float g = isfinite(v[1]) ? v[1] : 0.0f;
    float b = isfinite(v[2]) ? v[2] : 0.0f;
    float alpha = 1.0f;
    if (transparent) {
      float a = isfinite(v[3]) ? v[3] : 0.0f;
      if (a > 0.0f) {
        r /= a;
        g /= a;
        b /= a;
      }
      else { r = g = b = 0.0f; }
      alpha = a < 0.0f ? 0.0f : (a > 1.0f ? 1.0f : a);
    }
    uint8_t *out = dst_bgra + ((size_t)y * dst_w + x) * 4;
    out[0] = u8_code(oetf709(b));
    out[1] = u8_code(oetf709(g));
    out[2] = u8_code(oetf709(r));
    out[3] = u8_code(alpha);
  }
}

bool bs_linux_linear_to_bgra8(const BsHalf *src, uint32_t src_w, uint32_t src_h,
                              bool transparent, uint32_t crop_x, uint32_t crop_y,
                              uint32_t crop_w, uint32_t crop_h, uint32_t dst_w, uint32_t dst_h,
                              uint8_t *dst_bgra, size_t dst_cap, char *err, size_t cap) {
  if (!src || src_w > 4096 || src_h > 4096 || !crop_w || !crop_h || (uint64_t)crop_x + crop_w > src_w ||
      (uint64_t)crop_y + crop_h > src_h || !dst_w || !dst_h || !dst_bgra)
    return seq_fail(err, cap, "invalid BGRA8 conversion bounds");
  uint64_t area = (uint64_t)dst_w * dst_h;
  if (area > dst_cap / 4u) return seq_fail(err, cap, "BGRA8 buffer too small");
  Crop job = {src, dst_bgra, src_w, crop_x, crop_y, crop_w, crop_h, dst_w, dst_h, transparent};
  if (area >= 16384) bs_rows(dst_h, display_row, &job);
  else for (unsigned y = 0; y < dst_h; ++y)
    display_row(&job, y);
  return true;
}
