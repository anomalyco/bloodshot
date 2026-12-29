// External image-slot upload cache for bloodshot_video_bind (shared by Linux
// and Windows). Included only by src/linux/video.c; other TUs that overwrite
// or destroy external slots call the two hidden invalidation hooks below.
//
// Target namespaces are disjoint and can overlap numerically:
//   - is_high == true:  thread-local 4x canvas handle (monotonic generation).
//   - is_high == false: process-wide ui_host_table handle ((gen << 32) | idx),
//                       ABA-safe across window close/reopen.
// Each decoded picture is keyed by (reader_id, frame_gen, turn, w, h) where
// reader_id is globally monotonic across opens and frame_gen is monotonic per
// reader (0 means uncacheable, such as a live interactive take).
#ifndef BLOODSHOT_LINUX_VIDEO_BIND_CACHE_H
#define BLOODSHOT_LINUX_VIDEO_BIND_CACHE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif

enum { BS_VIDEO_EXT_SLOTS = 64, BS_VIDEO_HOST_CAP = 16 };

typedef struct {
  uint64_t target;
  uint64_t reader_id;
  uint64_t frame_gen;
  uint64_t result;
  uint64_t seq;
  uint32_t turn;
  uint32_t w;
  uint32_t h;
} BsVideoBindEntry;

typedef struct {
  uint64_t host;
  uint64_t last_use;
  BsVideoBindEntry slots[BS_VIDEO_EXT_SLOTS];
} BsVideoHostBinds;

#if defined(_WIN32)
static SRWLOCK g_bs_bind_mu = SRWLOCK_INIT;
static inline void bs_bind_lock(void) { AcquireSRWLockExclusive(&g_bs_bind_mu); }
static inline void bs_bind_unlock(void) { ReleaseSRWLockExclusive(&g_bs_bind_mu); }
#else
static pthread_mutex_t g_bs_bind_mu = PTHREAD_MUTEX_INITIALIZER;
static inline void bs_bind_lock(void) { pthread_mutex_lock(&g_bs_bind_mu); }
static inline void bs_bind_unlock(void) { pthread_mutex_unlock(&g_bs_bind_mu); }
#endif

static _Atomic uint64_t g_bs_video_reader_seq = 0;
static _Thread_local BsVideoBindEntry g_bs_high_binds[BS_VIDEO_EXT_SLOTS];
static BsVideoHostBinds g_bs_host_binds[BS_VIDEO_HOST_CAP];
static uint64_t g_bs_bind_seq = 0;

static inline uint64_t bs_video_next_reader_id(void) {
  return atomic_fetch_add_explicit(&g_bs_video_reader_seq, 1,
                                   memory_order_relaxed) +
         1u;
}

static inline bool bs_bind_matches(const BsVideoBindEntry *e, uint64_t target,
                                   uint64_t reader_id, uint64_t frame_gen,
                                   uint32_t turn, uint32_t w, uint32_t h) {
  return e->result && e->target == target && e->reader_id == reader_id &&
         e->frame_gen == frame_gen && e->turn == turn && e->w == w &&
         e->h == h;
}

static BsVideoHostBinds *bs_bind_find_host_locked(uint64_t host, bool create) {
  BsVideoHostBinds *victim = &g_bs_host_binds[0];
  for (unsigned i = 0; i < BS_VIDEO_HOST_CAP; i++) {
    BsVideoHostBinds *b = &g_bs_host_binds[i];
    if (b->host == host)
      return b;
    if (!b->host) {
      if (victim->host)
        victim = b;
    } else if (victim->host && b->last_use < victim->last_use) {
      victim = b;
    }
  }
  if (!create)
    return NULL;
  *victim = (BsVideoHostBinds){.host = host, .last_use = ++g_bs_bind_seq};
  return victim;
}

static uint64_t bs_video_bind_lookup(bool is_high, uint64_t target,
                                     uint32_t slot, uint64_t reader_id,
                                     uint64_t frame_gen, uint32_t turn,
                                     uint32_t w, uint32_t h) {
  if (!target || !slot || slot > BS_VIDEO_EXT_SLOTS || !reader_id || !frame_gen)
    return 0;
  if (is_high) {
    const BsVideoBindEntry *e = &g_bs_high_binds[slot - 1];
    return bs_bind_matches(e, target, reader_id, frame_gen, turn, w, h)
               ? e->result
               : 0;
  }
  bs_bind_lock();
  BsVideoHostBinds *b = bs_bind_find_host_locked(target, false);
  uint64_t hit = 0;
  if (b) {
    const BsVideoBindEntry *e = &b->slots[slot - 1];
    if (bs_bind_matches(e, target, reader_id, frame_gen, turn, w, h)) {
      b->last_use = ++g_bs_bind_seq;
      hit = e->result;
    }
  }
  bs_bind_unlock();
  return hit;
}

// Clear any prior binding before uploading. For host targets, returns a token
// so a concurrent upload or invalidation on another thread prevents recording
// a stale winner once the unlocked GPU upload returns.
static uint64_t bs_video_bind_begin(bool is_high, uint64_t target,
                                    uint32_t slot) {
  if (!target || !slot || slot > BS_VIDEO_EXT_SLOTS)
    return 0;
  if (is_high) {
    g_bs_high_binds[slot - 1] = (BsVideoBindEntry){0};
    return 1;
  }
  bs_bind_lock();
  BsVideoHostBinds *b = bs_bind_find_host_locked(target, true);
  uint64_t token = ++g_bs_bind_seq;
  b->last_use = token;
  b->slots[slot - 1] = (BsVideoBindEntry){.target = target, .seq = token};
  bs_bind_unlock();
  return token;
}

static void bs_video_bind_record(bool is_high, uint64_t target, uint32_t slot,
                                 uint64_t token, uint64_t reader_id,
                                 uint64_t frame_gen, uint32_t turn, uint32_t w,
                                 uint32_t h, uint64_t result) {
  if (!target || !slot || slot > BS_VIDEO_EXT_SLOTS || !token || !reader_id ||
      !frame_gen || !result)
    return;
  BsVideoBindEntry entry = {
      .target = target,
      .reader_id = reader_id,
      .frame_gen = frame_gen,
      .result = result,
      .seq = token,
      .turn = turn,
      .w = w,
      .h = h,
  };
  if (is_high) {
    // 4x targets are strictly thread-local; bloodshot_canvas_4x_image clears
    // the slot during our own upload, so record directly once it succeeds.
    g_bs_high_binds[slot - 1] = entry;
    return;
  }
  bs_bind_lock();
  BsVideoHostBinds *b = bs_bind_find_host_locked(target, false);
  if (b) {
    if (b->slots[slot - 1].seq == token) {
      b->last_use = ++g_bs_bind_seq;
      entry.seq = b->last_use;
      b->slots[slot - 1] = entry;
    } else {
      // Another upload or invalidation overlapped ours; drop the cached winner
      // because the unlocked GPU uploads may have landed in either order.
      b->slots[slot - 1] = (BsVideoBindEntry){.seq = ++g_bs_bind_seq};
    }
  }
  bs_bind_unlock();
}

static void bs_video_bind_invalidate_reader(uint64_t reader_id) {
  if (!reader_id)
    return;
  for (unsigned s = 0; s < BS_VIDEO_EXT_SLOTS; s++)
    if (g_bs_high_binds[s].reader_id == reader_id)
      g_bs_high_binds[s] = (BsVideoBindEntry){0};
  bs_bind_lock();
  for (unsigned i = 0; i < BS_VIDEO_HOST_CAP; i++) {
    BsVideoHostBinds *b = &g_bs_host_binds[i];
    if (!b->host)
      continue;
    for (unsigned s = 0; s < BS_VIDEO_EXT_SLOTS; s++)
      if (b->slots[s].reader_id == reader_id)
        b->slots[s] = (BsVideoBindEntry){.seq = ++g_bs_bind_seq};
  }
  bs_bind_unlock();
}

#pragma GCC visibility push(hidden)
void bs_video_bind_invalidate_slot(bool is_high, uint64_t target,
                                   uint32_t slot) {
  if (!target || !slot || slot > BS_VIDEO_EXT_SLOTS)
    return;
  if (is_high) {
    if (g_bs_high_binds[slot - 1].target == target)
      g_bs_high_binds[slot - 1] = (BsVideoBindEntry){0};
    return;
  }
  bs_bind_lock();
  BsVideoHostBinds *b = bs_bind_find_host_locked(target, false);
  if (b)
    b->slots[slot - 1] = (BsVideoBindEntry){.seq = ++g_bs_bind_seq};
  bs_bind_unlock();
}

void bs_video_bind_invalidate_high(uint64_t target) {
  if (!target)
    return;
  for (unsigned s = 0; s < BS_VIDEO_EXT_SLOTS; s++)
    if (g_bs_high_binds[s].target == target)
      g_bs_high_binds[s] = (BsVideoBindEntry){0};
}
#pragma GCC visibility pop

#endif
