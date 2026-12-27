// Content-addressed SLRU BLAS cache and compaction counters for MetalRT.
#import "pathtrace_blas_cache.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

// Content-addressed, generation-tracked SLRU BLAS cache for immutable static
// and two-pose shared-memory meshes. Two-pose motion BLASes carry a tighter
// sub-cap so streaming shutter sequences evict cleanly without thrashing the
// protected static bank. GPU-private buffers (groom/foliage) skip caching.
enum {
    BsBlasCacheCap = 256,
    BsBlasCacheMaxMotion = 16,
};
static const NSUInteger kBlasCacheMaxTotal = 192u << 20;
static const NSUInteger kBlasCacheMaxProtected = 160u << 20;
static const NSUInteger kBlasCacheMaxMotion = 32u << 20;
static const NSUInteger kBlasCacheMaxInput = 32u << 20;

typedef struct {
    bool used, protectedSeg, ready, pair;
    uint32_t usage;
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    id<MTLDevice> dev;
    BsAccel accel;
    __weak id<MTLCommandBuffer> buildCb;
    NSUInteger accelBytes;
    uint64_t n, count, tick, gen;
} BsBlasEntry;

static pthread_mutex_t g_blas_mu = PTHREAD_MUTEX_INITIALIZER;
static BsBlasEntry g_blas_cache[BsBlasCacheCap];
static uint64_t g_blas_clock = 0, g_blas_gen = 0, g_blas_evictions = 0;
static NSUInteger g_blas_total = 0, g_blas_prot_total = 0;
static NSUInteger g_blas_motion_total = 0, g_blas_motion_count = 0;
static uint64_t g_blas_compacted_count = 0, g_blas_compact_before = 0, g_blas_compact_after = 0;

bool bs_blas_cache_disabled(void) {
    const char *v = getenv("BLOODSHOT_NO_BLAS_CACHE");
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

bool bs_blas_cache_digest(id<MTLBuffer> vb, NSUInteger offset, NSUInteger n,
                              id<MTLBuffer> ib, NSUInteger off, NSUInteger count,
                              bool pair, uint32_t usage, uint8_t out[CC_SHA256_DIGEST_LENGTH]) {
    if (!vb || !ib || vb.storageMode != MTLStorageModeShared || ib.storageMode != MTLStorageModeShared)
        return false;
    const uint8_t *vptr = (const uint8_t *)vb.contents, *iptr = (const uint8_t *)ib.contents;
    const NSUInteger vstride = pair ? 64u : 32u;
    if (!vptr || !iptr || n > kBlasCacheMaxInput / vstride || count > kBlasCacheMaxInput / 4u)
        return false;
    const NSUInteger vbytes = n * vstride, ibytes = count * 4u;
    if (offset > vb.length || vbytes > vb.length - offset) return false;
    if (off > ib.length / 4u || ibytes > ib.length - off * 4u) return false;
    if (vbytes > kBlasCacheMaxInput - ibytes) return false;
    const uint64_t tag = pair ? 0x424d424c41533032ull : 0x424d424c41533031ull;
    const uint64_t hdr[4] = { (uint64_t)n, (uint64_t)count, (uint64_t)usage, tag };
    CC_SHA256_CTX ctx;
    if (!CC_SHA256_Init(&ctx) || !CC_SHA256_Update(&ctx, hdr, (CC_LONG)sizeof(hdr))) return false;
    if (vbytes && !CC_SHA256_Update(&ctx, vptr + offset, (CC_LONG)vbytes)) return false;
    if (ibytes && !CC_SHA256_Update(&ctx, iptr + off * 4u, (CC_LONG)ibytes)) return false;
    return CC_SHA256_Final(out, &ctx) != 0;
}

static void blas_cache_clear_slot_locked(int slot, BsAccel __strong *released) {
    BsBlasEntry *e = &g_blas_cache[slot];
    if (!e->used) return;
    g_blas_total -= e->accelBytes;
    if (e->protectedSeg) g_blas_prot_total -= e->accelBytes;
    if (e->pair) { g_blas_motion_total -= e->accelBytes; --g_blas_motion_count; }
    *released = e->accel;
    e->accel = nil;
    e->dev = nil;
    e->buildCb = nil;
    e->used = e->protectedSeg = e->ready = e->pair = false; e->accelBytes = 0;
    e->gen = ++g_blas_gen;
}

static int blas_cache_evict_locked(bool probationOnly, bool motionOnly, BsAccel __strong *released) {
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < BsBlasCacheCap; ++i) {
        if (!g_blas_cache[i].used) continue;
        if (probationOnly && g_blas_cache[i].protectedSeg) continue;
        if (motionOnly && !g_blas_cache[i].pair) continue;
        if (g_blas_cache[i].tick < oldest) { oldest = g_blas_cache[i].tick; victim = i; }
    }
    if (victim >= 0) { ++g_blas_evictions; blas_cache_clear_slot_locked(victim, released); }
    return victim;
}

BsAccel bs_blas_cache_lookup(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
                                 const uint8_t digest[CC_SHA256_DIGEST_LENGTH],
                                 NSUInteger n, NSUInteger count, bool pair, uint32_t usage) {
    BsAccel hit = nil, stale = nil;
    pthread_mutex_lock(&g_blas_mu);
    for (int i = 0; i < BsBlasCacheCap; ++i) {
        BsBlasEntry *e = &g_blas_cache[i];
        if (!e->used || e->dev != dev || e->n != (uint64_t)n ||
            e->count != (uint64_t)count || e->pair != pair || e->usage != usage ||
            memcmp(e->digest, digest, CC_SHA256_DIGEST_LENGTH) != 0) continue;
        if (!e->ready) {
            id<MTLCommandBuffer> owner = e->buildCb;
            if (!owner) { blas_cache_clear_slot_locked(i, &stale); break; }
            if (owner != cb) {
                MTLCommandBufferStatus st = owner.status;
                const bool faulted = st == MTLCommandBufferStatusError ||
                                     (st == MTLCommandBufferStatusCompleted && owner.error != nil);
                if (faulted) blas_cache_clear_slot_locked(i, &stale);
                if (st != MTLCommandBufferStatusCompleted || faulted) break;
                e->ready = true;
                e->buildCb = nil;
            }
        }
        e->tick = ++g_blas_clock;
        if (!e->protectedSeg && e->ready && e->accelBytes <= kBlasCacheMaxProtected) {
            e->protectedSeg = true;
            g_blas_prot_total += e->accelBytes;
            while (g_blas_prot_total > kBlasCacheMaxProtected) {
                int demote = -1;
                uint64_t oldest = UINT64_MAX;
                for (int j = 0; j < BsBlasCacheCap; ++j) {
                    if (j == i || !g_blas_cache[j].used || !g_blas_cache[j].protectedSeg) continue;
                    if (g_blas_cache[j].tick < oldest) { oldest = g_blas_cache[j].tick; demote = j; }
                }
                if (demote < 0) break;
                g_blas_cache[demote].protectedSeg = false;
                g_blas_prot_total -= g_blas_cache[demote].accelBytes;
            }
        }
        hit = e->accel;
        break;
    }
    pthread_mutex_unlock(&g_blas_mu);
    stale = nil;
    return hit;
}

void bs_blas_cache_store(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
                             const uint8_t digest[CC_SHA256_DIGEST_LENGTH],
                             NSUInteger n, NSUInteger count, bool pair, uint32_t usage,
                             BsAccel accel, NSUInteger accelBytes) {
    if (!accel || accelBytes == 0 || accelBytes > kBlasCacheMaxEntry || accelBytes > kBlasCacheMaxTotal) return;
    if (pair && accelBytes > kBlasCacheMaxMotion) return;
    BsAccel evicted[BsBlasCacheCap];
    int evictedCount = 0;
    pthread_mutex_lock(&g_blas_mu);
    int slot = -1;
    for (int i = 0; i < BsBlasCacheCap; ++i) {
        BsBlasEntry *e = &g_blas_cache[i];
        if (!e->used) { if (slot < 0) slot = i; continue; }
        if (e->dev == dev && e->n == (uint64_t)n && e->count == (uint64_t)count &&
            e->pair == pair && e->usage == usage &&
            memcmp(e->digest, digest, CC_SHA256_DIGEST_LENGTH) == 0) {
            blas_cache_clear_slot_locked(i, &evicted[evictedCount++]);
            slot = i;
            break;
        }
    }
    while (pair && (g_blas_motion_count >= BsBlasCacheMaxMotion ||
                    g_blas_motion_total + accelBytes > kBlasCacheMaxMotion) &&
           evictedCount < BsBlasCacheCap) {
        int v = blas_cache_evict_locked(true, true, &evicted[evictedCount]);
        if (v < 0) v = blas_cache_evict_locked(false, true, &evicted[evictedCount]);
        if (v < 0) break;
        if (slot < 0) slot = v;
        ++evictedCount;
    }
    while (g_blas_total + accelBytes > kBlasCacheMaxTotal && evictedCount < BsBlasCacheCap) {
        int v = blas_cache_evict_locked(true, false, &evicted[evictedCount]);
        if (v < 0) v = blas_cache_evict_locked(false, false, &evicted[evictedCount]);
        if (v < 0) break;
        if (slot < 0) slot = v;
        ++evictedCount;
    }
    if (slot < 0 && evictedCount < BsBlasCacheCap) {
        slot = blas_cache_evict_locked(true, false, &evicted[evictedCount]);
        if (slot < 0) slot = blas_cache_evict_locked(false, false, &evicted[evictedCount]);
        if (slot >= 0) ++evictedCount;
    }
    uint64_t storedGen = 0;
    int storedSlot = -1;
    if (slot >= 0 && g_blas_total + accelBytes <= kBlasCacheMaxTotal &&
        (!pair || (g_blas_motion_count < BsBlasCacheMaxMotion &&
                   g_blas_motion_total + accelBytes <= kBlasCacheMaxMotion))) {
        BsBlasEntry *e = &g_blas_cache[slot];
        e->used = true;
        e->protectedSeg = false;
        e->ready = (cb == nil);
        e->pair = pair;
        memcpy(e->digest, digest, CC_SHA256_DIGEST_LENGTH);
        e->dev = dev;
        e->accel = accel;
        e->buildCb = cb;
        e->accelBytes = accelBytes;
        e->n = (uint64_t)n;
        e->count = (uint64_t)count;
        e->usage = usage;
        e->tick = ++g_blas_clock; e->gen = ++g_blas_gen;
        g_blas_total += accelBytes;
        if (pair) { g_blas_motion_total += accelBytes; ++g_blas_motion_count; }
        storedGen = e->gen; storedSlot = slot;
    }
    pthread_mutex_unlock(&g_blas_mu);
    if (storedSlot >= 0 && cb) {
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            BsAccel drop = nil;
            bool ok = done.status == MTLCommandBufferStatusCompleted && done.error == nil;
            pthread_mutex_lock(&g_blas_mu);
            BsBlasEntry *e = &g_blas_cache[storedSlot];
            if (e->used && e->gen == storedGen) {
                if (ok) { e->ready = true; e->buildCb = nil; }
                else { blas_cache_clear_slot_locked(storedSlot, &drop); }
            }
            pthread_mutex_unlock(&g_blas_mu);
            drop = nil;
        }];
    }
    for (int i = 0; i < evictedCount; ++i)
        evicted[i] = nil;
}

void bs_blas_cache_record_compact(uint64_t beforeBytes, uint64_t afterBytes) {
    pthread_mutex_lock(&g_blas_mu);
    ++g_blas_compacted_count;
    g_blas_compact_before += beforeBytes;
    g_blas_compact_after += afterBytes;
    pthread_mutex_unlock(&g_blas_mu);
}

void bs_blas_cache_stats(uint64_t out5[5], uint64_t *cmpCount,
                         uint64_t *cmpBefore, uint64_t *cmpAfter) {
    uint64_t used = 0;
    pthread_mutex_lock(&g_blas_mu);
    for (int i = 0; i < BsBlasCacheCap; ++i)
        if (g_blas_cache[i].used) ++used;
    out5[0] = used; out5[1] = (uint64_t)g_blas_total;
    out5[2] = (uint64_t)g_blas_motion_count; out5[3] = (uint64_t)g_blas_motion_total;
    out5[4] = g_blas_evictions;
    if (cmpCount) *cmpCount = g_blas_compacted_count;
    if (cmpBefore) *cmpBefore = g_blas_compact_before;
    if (cmpAfter) *cmpAfter = g_blas_compact_after;
    pthread_mutex_unlock(&g_blas_mu);
}

#pragma GCC visibility pop
