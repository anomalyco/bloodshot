// Private cache state, eviction and pattern parsers for linear_seq.c.
#pragma once

enum {
  SEQ_LAYER_CAP = 129,
  SEQ_MAX_HASH = 12,
  SEQ_MAX_ENTRIES = 4096,
};

typedef enum { SEQ_UNBOUND = 0, SEQ_STILL, SEQ_PATTERN, SEQ_LIST, SEQ_STREAM } SeqKind;

typedef struct {
  SeqKind kind;
  char layer[SEQ_LAYER_CAP];
  char head[BS_LINEAR_PATH_MAX];
  char tail[BS_LINEAR_PATH_MAX];
  int64_t origin;
  uint64_t count;
  uint32_t stream_index; // SEQ_STREAM: the project host's source index, not the slot
  uint32_t hash_width;
  bool unsigned_conv;
  char **paths;
  size_t path_count;
} SeqSlot;

#if defined(_WIN32)
// Volume serial + NTFS file index + size + last-write/creation time: lstat()'s identity.
typedef BsMediaFileId SeqIdentity;
#else
typedef struct {
  int64_t dev, ino, size, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
} SeqIdentity;
#endif

typedef struct {
  bool alive, in_use;
  uint32_t slot;
  uint64_t picture, last_tick, bytes, generation; // generation: SEQ_STREAM plate on disk
  SeqIdentity identity;
  BsHalf *pixels;
} SeqEntry;

struct BsLinuxSeqCache {
  uint32_t width, height;
  uint64_t frame_bytes, budget, tick;
  BsLinuxCacheStats stats;
  SeqSlot slots[BS_LINUX_SEQ_SLOTS];
  SeqEntry *entries;
  uint32_t entry_count, capacity;
  int32_t *table;
  uint32_t table_mask, tombstones;
};

static const BsLinearExrInfo rec709 = {
    .color_interop_id = "lin_rec709_scene",
    .has_chromaticities = true,
    .chromaticities = {.64f, .33f, .30f, .60f, .15f, .06f, .3127f, .3290f},
};

__attribute__((format(printf, 3, 4)))
static bool seq_fail(char *err, size_t cap, const char *fmt, ...) {
  if (err && cap) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
  }
  return false;
}

static bool plate_check(const BsLinearExrInfo *info, char *err, size_t cap) {
  if (info->color_interop_id[0] &&
      strcmp(info->color_interop_id, rec709.color_interop_id))
    return seq_fail(err, cap, "EXR plate colorInteropID must be lin_rec709_scene or absent");
  if (info->has_chromaticities) {
    for (int i = 0; i < 8; i++) {
      if (!(fabsf(info->chromaticities[i] - rec709.chromaticities[i]) <= 0.00005f))
        return seq_fail(err, cap, "EXR plate chromaticities must match Rec.709 primaries and D65");
    }
  }
  return true;
}

static uint32_t seq_hash(uint32_t slot, uint64_t picture) {
  uint64_t h = (picture ^ ((uint64_t)slot << 56)) * 0x9E3779B97F4A7C15ull;
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ull;
  return (uint32_t)(h ^ (h >> 32));
}

static int32_t *seq_cell(BsLinuxSeqCache *c, uint32_t slot, uint64_t picture) {
  int32_t *hole = NULL;
  for (uint32_t i = seq_hash(slot, picture) & c->table_mask, step = 0; step <= c->table_mask;
       step++, i = (i + 1) & c->table_mask) {
    int32_t v = c->table[i];
    if (v == -1) return hole ? hole : &c->table[i];
    if (v == -2) {
      if (!hole) hole = &c->table[i];
      continue;
    }
    SeqEntry *e = (uint32_t)v < c->entry_count && c->entries[v].alive ? &c->entries[v] : NULL;
    if (!e) {
      c->table[i] = -2;
      c->tombstones++;
      if (!hole) hole = &c->table[i];
      continue;
    }
    if (e->slot == slot && e->picture == picture) return &c->table[i];
  }
  return hole;
}

static void seq_rehash(BsLinuxSeqCache *c) {
  uint32_t size = c->table_mask + 1;
  uint32_t need = (uint32_t)(c->stats.resident_frames * 2 + 16);
  while (size < need) size <<= 1;
  int32_t *fresh = malloc((size_t)size * sizeof(int32_t));
  if (!fresh) return;
  for (uint32_t i = 0; i < size; i++)
    fresh[i] = -1;
  uint32_t mask = size - 1;
  for (uint32_t idx = 0; idx < c->entry_count; idx++) {
    if (!c->entries[idx].alive) continue;
    for (uint32_t i = seq_hash(c->entries[idx].slot, c->entries[idx].picture) & mask, step = 0;
         step <= mask; step++, i = (i + 1) & mask) {
      if (fresh[i] == -1) {
        fresh[i] = (int32_t)idx;
        break;
      }
    }
  }
  free(c->table);
  c->table = fresh;
  c->table_mask = mask;
  c->tombstones = 0;
}

static bool seq_evict_one(BsLinuxSeqCache *c) {
  int32_t victim = -1;
  for (uint32_t i = 0; i < c->entry_count; i++) {
    SeqEntry *e = &c->entries[i];
    if (e->alive && !e->in_use && (victim < 0 || e->last_tick < c->entries[victim].last_tick))
      victim = (int32_t)i;
  }
  if (victim < 0) return false;
  SeqEntry *e = &c->entries[victim];
  int32_t *cell = seq_cell(c, e->slot, e->picture);
  if (cell && *cell >= 0) {
    *cell = -2;
    c->tombstones++;
  }
  c->stats.resident_bytes -= e->bytes;
  c->stats.resident_frames -= 1;
  c->stats.evictions += 1;
  free(e->pixels);
  *e = (SeqEntry){0};
  return true;
}

static bool seq_evict_slot(BsLinuxSeqCache *c, uint32_t slot) {
  for (uint32_t i = 0; i < c->entry_count; i++) {
    const SeqEntry *e = &c->entries[i];
    if (e->alive && e->slot == slot && e->in_use) return false;
  }
  for (uint32_t i = 0; i < c->entry_count; i++) {
    SeqEntry *e = &c->entries[i];
    if (!e->alive || e->slot != slot) continue;
    int32_t *cell = seq_cell(c, e->slot, e->picture);
    if (cell && *cell >= 0) {
      *cell = -2;
      c->tombstones++;
    }
    c->stats.resident_bytes -= e->bytes;
    c->stats.resident_frames -= 1;
    free(e->pixels);
    *e = (SeqEntry){0};
  }
  return true;
}

static void seq_free_slot(SeqSlot *s) {
  if (s->paths) {
    for (size_t i = 0; i < s->path_count; i++)
      free(s->paths[i]);
    free(s->paths);
  }
  *s = (SeqSlot){0};
}

static int32_t seq_take_index(BsLinuxSeqCache *c) {
  for (uint32_t i = 0; i < c->entry_count; i++)
    if (!c->entries[i].alive) return (int32_t)i;
  if (c->entry_count >= c->capacity) return -1;
  return (int32_t)c->entry_count++;
}

static bool seq_range_ok(int64_t origin, uint64_t count) {
  if (!count) return false;
  uint64_t span = count - 1;
  return span <= (uint64_t)INT64_MAX && (origin <= 0 || (int64_t)span <= INT64_MAX - origin);
}

static bool seq_resolve(const SeqSlot *s, uint32_t index, uint64_t picture,
                        char path[BS_LINEAR_PATH_MAX], char *err, size_t cap) {
  int length = -1;
  switch (s->kind) {
  case SEQ_STILL:
    length = snprintf(path, BS_LINEAR_PATH_MAX, "%s", s->head);
    break;
  case SEQ_PATTERN: {
    if (picture >= s->count)
      return seq_fail(err, cap, "sequence slot %u has no picture %llu", index, (unsigned long long)picture);
    int64_t value = s->origin + (int64_t)picture;
    if (s->hash_width) {
      uint64_t mag = value < 0 ? (uint64_t)(-(value + 1)) + 1u : (uint64_t)value;
      length = snprintf(path, BS_LINEAR_PATH_MAX, "%s%s%0*llu%s", s->head, value < 0 ? "-" : "",
                        (int)s->hash_width, (unsigned long long)mag, s->tail);
    } else if (s->unsigned_conv) {
      length = snprintf(path, BS_LINEAR_PATH_MAX, s->head, (unsigned long long)value);
    } else {
      length = snprintf(path, BS_LINEAR_PATH_MAX, s->head, (long long)value);
    }
    break;
  }
  case SEQ_LIST:
    if (picture >= (uint64_t)s->path_count)
      return seq_fail(err, cap, "sequence slot %u has no picture %llu", index, (unsigned long long)picture);
    length = snprintf(path, BS_LINEAR_PATH_MAX, "%s", s->paths[picture]);
    break;
  default:
    return seq_fail(err, cap, "sequence slot %u is not bound", index);
  }
  if (length < 0 || (size_t)length >= BS_LINEAR_PATH_MAX)
    return seq_fail(err, cap, "sequence frame path exceeds the path limit");
  if (!bs_linear_path_absolute(path))
    return seq_fail(err, cap, "sequence frame path is not absolute");
  return true;
}

static bool seq_parse_printf(SeqSlot *s, const char *pattern, char *err, size_t cap) {
  size_t n = strlen(pattern), at = SIZE_MAX;
  for (size_t i = 0; i < n; i++) {
    if (pattern[i] != '%') continue;
    if (i + 1 < n && pattern[i + 1] == '%') { i++; continue; }
    if (at != SIZE_MAX) return seq_fail(err, cap, "sequence pattern has more than one %% conversion");
    at = i;
  }
  if (at == SIZE_MAX) return seq_fail(err, cap, "sequence pattern has no frame number");
  size_t i = at + 1, digits = 0;
  while (i < n && strchr("-+ 0#", pattern[i])) i++;
  while (i < n && pattern[i] >= '0' && pattern[i] <= '9') {
    if (++digits > 4) return seq_fail(err, cap, "sequence pattern width too wide");
    i++;
  }
  if (i < n && pattern[i] == '.') {
    i++;
    digits = 0;
    while (i < n && pattern[i] >= '0' && pattern[i] <= '9') {
      if (++digits > 4) return seq_fail(err, cap, "sequence pattern precision too wide");
      i++;
    }
  }
  size_t spec = i;
  if (i < n && strchr("hljztL", pattern[i])) {
    char lench = pattern[i++];
    if (i < n && pattern[i] == lench && (lench == 'h' || lench == 'l')) i++;
  }
  if (i >= n) return seq_fail(err, cap, "sequence pattern ends inside format specifier");
  char conv = pattern[i];
  if (!strchr("diuoxX", conv))
    return seq_fail(err, cap, "sequence pattern conversion %%%c is not an integer", conv);
  if (memchr(pattern + at, '#', spec - at) && !strchr("oxX", conv))
    return seq_fail(err, cap, "sequence pattern cannot pad %%#%c", conv);
  s->unsigned_conv = !strchr("di", conv);
  if (!s->unsigned_conv && !memchr(pattern + at + 1, '.', spec - at - 1) &&
      !memchr(pattern + at + 1, '-', spec - at - 1) && !memchr(pattern + at + 1, '+', spec - at - 1) &&
      !memchr(pattern + at + 1, ' ', spec - at - 1)) {
    size_t wpos = at + 1;
    bool zpad = (wpos < spec && pattern[wpos] == '0');
    if (zpad) wpos++;
    unsigned long width = 0;
    bool all_digits = true;
    for (size_t k = wpos; k < spec; k++) {
      if (pattern[k] < '0' || pattern[k] > '9') { all_digits = false; break; }
      width = width * 10 + (unsigned long)(pattern[k] - '0');
    }
    if (all_digits && (zpad || width == 0) && width <= 64) {
      size_t hlen = 0, tlen = 0;
      for (size_t k = 0; k < at; k++) {
        if (hlen + 1 >= BS_LINEAR_PATH_MAX) return seq_fail(err, cap, "sequence pattern exceeds the path limit");
        s->head[hlen++] = pattern[k];
        if (pattern[k] == '%' && k + 1 < at && pattern[k + 1] == '%') k++;
      }
      s->head[hlen] = '\0';
      for (size_t k = i + 1; k < n; k++) {
        if (tlen + 1 >= BS_LINEAR_PATH_MAX) return seq_fail(err, cap, "sequence pattern exceeds the path limit");
        s->tail[tlen++] = pattern[k];
        if (pattern[k] == '%' && k + 1 < n && pattern[k + 1] == '%') k++;
      }
      s->tail[tlen] = '\0';
      s->hash_width = width ? (uint32_t)width : 1u;
      return true;
    }
  }
  if (spec + 3 + (n - i) > BS_LINEAR_PATH_MAX) return seq_fail(err, cap, "sequence pattern exceeds the path limit");
  memcpy(s->head, pattern, spec);
  s->head[spec] = 'l';
  s->head[spec + 1] = 'l';
  s->head[spec + 2] = conv;
  memcpy(s->head + spec + 3, pattern + i + 1, n - i);
  return true;
}

static bool seq_parse_hash(SeqSlot *s, const char *pattern, char *err, size_t cap) {
  size_t n = strlen(pattern), at = SIZE_MAX, run = 0;
  for (size_t i = 0; i < n; i++) {
    if (pattern[i] != '#') continue;
    size_t end = i;
    while (end < n && pattern[end] == '#') end++;
    if (run) return seq_fail(err, cap, "sequence pattern has more than one # run");
    at = i;
    run = end - i;
    i = end - 1;
  }
  if (!run || run > (size_t)SEQ_MAX_HASH)
    return seq_fail(err, cap, "sequence pattern # run must be 1..12 digits");
  if (at >= BS_LINEAR_PATH_MAX || n - (at + run) >= BS_LINEAR_PATH_MAX)
    return seq_fail(err, cap, "sequence pattern exceeds the path limit");
  memcpy(s->head, pattern, at);
  s->head[at] = '\0';
  memcpy(s->tail, pattern + at + run, n - (at + run) + 1);
  s->hash_width = (uint32_t)run;
  return true;
}
