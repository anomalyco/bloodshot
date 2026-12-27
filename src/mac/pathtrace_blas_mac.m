// One descriptor path for static and two-pose assets, including surfaces
// deformed by a solver during this exposure.
#import "pathtrace_internal.h"
#import "pathtrace_blas_compact.h"
#import <CommonCrypto/CommonDigest.h>
#include <pthread.h>
#include <stdint.h>
#pragma GCC visibility push(hidden)

#include "pathtrace_blas_pool.h"

// Content-addressed, generation-tracked SLRU BLAS cache for immutable static
// and two-pose shared-memory meshes. Two-pose motion BLASes carry a tighter
// sub-cap so streaming shutter sequences evict cleanly without thrashing the
// protected static bank. GPU-private buffers (groom/foliage) skip caching.
enum {
    BsBlasCacheCap = 256,
    BsBlasCacheMinTris = 64,
    BsBlasCacheMaxMotion = 16,
};
static const NSUInteger kBlasCacheMaxEntry = 32u << 20;
static const NSUInteger kBlasCacheMaxTotal = 192u << 20;
static const NSUInteger kBlasCacheMaxProtected = 160u << 20;
static const NSUInteger kBlasCacheMaxMotion = 32u << 20;
static const NSUInteger kBlasCacheMaxInput = 32u << 20;
// Skip compaction on small static meshes so tiny props avoid an extra GPU sync.
static const NSUInteger kBlasCompactMinBytes = 256u << 10;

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

static inline bool blas_cache_disabled(void) {
    const char *v = getenv("BLOODSHOT_NO_BLAS_CACHE");
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

static bool blas_cache_digest(id<MTLBuffer> vb, NSUInteger offset, NSUInteger n,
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

static BsAccel blas_cache_lookup(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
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

static void blas_cache_store(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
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

// Reusable per-command-buffer MTLFence pool ordering BLAS/TLAS builds and refits
// ahead of subsequent TLAS builds, refits, and compute encoders in the same CB.
enum { BsAsFenceCap = 4 };
static pthread_mutex_t g_fence_mu = PTHREAD_MUTEX_INITIALIZER;
static id<MTLDevice> g_fence_dev[BsAsFenceCap];
static id<MTLFence> g_fence_obj[BsAsFenceCap];
static __weak id<MTLCommandBuffer> g_fence_cb[BsAsFenceCap];
static uint64_t g_fence_tick[BsAsFenceCap];
static uint64_t g_fence_clock = 0;

static id<MTLFence> as_fence_acquire(id<MTLCommandBuffer> cb, bool *hadPrior, char *err, size_t cap) {
    *hadPrior = false;
    id<MTLDevice> dev = cb.device;
    pthread_mutex_lock(&g_fence_mu);
    int freeSlot = -1, emptySlot = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < BsAsFenceCap; ++i) {
        id<MTLCommandBuffer> owner = g_fence_cb[i];
        if (owner == cb && g_fence_obj[i] && g_fence_dev[i] == dev) {
            *hadPrior = true;
            g_fence_tick[i] = ++g_fence_clock;
            id<MTLFence> hit = g_fence_obj[i];
            pthread_mutex_unlock(&g_fence_mu);
            return hit;
        }
        if (!g_fence_obj[i]) {
            if (emptySlot < 0) emptySlot = i;
        } else if (owner_free(owner, cb) && g_fence_dev[i] == dev && g_fence_tick[i] < oldest) {
            oldest = g_fence_tick[i];
            freeSlot = i;
        }
    }
    if (freeSlot >= 0) {
        g_fence_cb[freeSlot] = cb;
        g_fence_tick[freeSlot] = ++g_fence_clock;
        id<MTLFence> hit = g_fence_obj[freeSlot];
        pthread_mutex_unlock(&g_fence_mu);
        return hit;
    }
    pthread_mutex_unlock(&g_fence_mu);

    id<MTLFence> fresh = [dev newFence];
    if (!fresh) {
        if (err && cap) bs_err_set(err, cap, "Scene3D acceleration structure fence allocation failed");
        return nil;
    }
    fresh.label = @"bloodshot.as";
    pthread_mutex_lock(&g_fence_mu);
    int slot = -1;
    oldest = UINT64_MAX;
    for (int i = 0; i < BsAsFenceCap; ++i) {
        if (!g_fence_obj[i]) { slot = i; break; }
        if (owner_free(g_fence_cb[i], cb) && g_fence_tick[i] < oldest) {
            oldest = g_fence_tick[i];
            slot = i;
        }
    }
    if (slot < 0) {
        slot = 0;
        for (int i = 1; i < BsAsFenceCap; ++i)
            if (g_fence_tick[i] < g_fence_tick[slot]) slot = i;
    }
    g_fence_dev[slot] = dev;
    g_fence_obj[slot] = fresh;
    g_fence_cb[slot] = cb;
    g_fence_tick[slot] = ++g_fence_clock;
    pthread_mutex_unlock(&g_fence_mu);
    return fresh;
}

void bs_trace_accel_wait(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> ce) {
    if (!cb || !ce) return;
    id<MTLFence> fence = nil;
    pthread_mutex_lock(&g_fence_mu);
    for (int i = 0; i < BsAsFenceCap; ++i) {
        if (g_fence_cb[i] == cb && g_fence_obj[i] && g_fence_dev[i] == cb.device) {
            fence = g_fence_obj[i];
            break;
        }
    }
    pthread_mutex_unlock(&g_fence_mu);
    if (fence) [ce waitForFence:fence];
}

static BsAccel bs_trace_build_opt(id<MTLCommandBuffer> cb, MTLAccelerationStructureDescriptor *desc,
                                  bool directIfCacheable, NSUInteger *outBytes, char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
    if (!cb || !desc) {
        if (err && cap) bs_err_set(err, cap, "Scene3D acceleration structure descriptor unavailable");
        return nil;
    }
    const bool isTlas = [desc isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]];
    const char *what = isTlas ? "Scene3D TLAS" : "Scene3D BLAS";
    id<MTLDevice> dev = cb.device;
    if (!dev) {
        if (err && cap) snprintf(err, cap, "%s device unavailable", what);
        return nil;
    }
    MTLAccelerationStructureSizes size = [dev accelerationStructureSizesWithDescriptor:desc];
    const NSUInteger sz = size.accelerationStructureSize;
    if (outBytes) *outBytes = sz;
    // Allocate cached BLASes directly so they never pin a transient pooled MTLHeap.
    BsAccel as = (directIfCacheable && sz > 0 && sz <= kBlasCacheMaxEntry)
        ? [dev newAccelerationStructureWithSize:sz]
        : pool_acquire_accel(dev, cb, sz);
    id<MTLBuffer> scratch = pool_acquire_scratch(dev, cb, size.buildScratchBufferSize);
    if (!as || !scratch) {
        if (err && cap) snprintf(err, cap, "%s allocation failed", what);
        return nil;
    }
    bool hadPrior = false;
    id<MTLFence> fence = as_fence_acquire(cb, &hadPrior, err, cap);
    if (!fence) return nil;
    id<MTLAccelerationStructureCommandEncoder> enc = bs_metal_accel(cb, what, err, cap);
    if (!enc) return nil;
    if (hadPrior && isTlas) [enc waitForFence:fence];
    [enc buildAccelerationStructure:as descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
    [enc updateFence:fence];
    [enc endEncoding];
    return as;
}

BsAccel bs_trace_build(id<MTLCommandBuffer> cb, MTLAccelerationStructureDescriptor *desc,
                       char *err, size_t cap) {
    return bs_trace_build_opt(cb, desc, false, NULL, err, cap);
}

MTLAccelerationStructureUsage bs_trace_blas_default_usage(bool pair) {
    if (pair) return MTLAccelerationStructureUsagePreferFastBuild;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *))
        return MTLAccelerationStructureUsagePreferFastIntersection;
#endif
    return MTLAccelerationStructureUsageNone;
}

static MTLPrimitiveAccelerationStructureDescriptor *bs_blas_desc(
    id<MTLBuffer> vb, NSUInteger offset, NSUInteger n, id<MTLBuffer> ib,
    NSUInteger off, NSUInteger count, bool pair, MTLAccelerationStructureUsage usage) {
    MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    if (pair) {
        MTLMotionKeyframeData *a = [MTLMotionKeyframeData data], *b = [MTLMotionKeyframeData data];
        a.buffer = vb; a.offset = offset;
        b.buffer = vb; b.offset = offset + n * 32;
        MTLAccelerationStructureMotionTriangleGeometryDescriptor *geo =
            [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
        geo.vertexBuffers = @[a, b];
        geo.vertexStride = 32;
        geo.vertexFormat = MTLAttributeFormatFloat3;
        geo.indexBuffer = ib;
        geo.indexBufferOffset = off * 4;
        geo.indexType = MTLIndexTypeUInt32;
        geo.triangleCount = count / 3; geo.opaque = YES;
        desc.motionKeyframeCount = 2;
        desc.motionStartTime = 0;
        desc.motionEndTime = 1;
        desc.geometryDescriptors = @[geo];
    } else {
        MTLAccelerationStructureTriangleGeometryDescriptor *geo =
            [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geo.vertexBuffer = vb; geo.vertexBufferOffset = offset;
        geo.vertexStride = 32; geo.vertexFormat = MTLAttributeFormatFloat3;
        geo.indexBuffer = ib;
        geo.indexBufferOffset = off * 4;
        geo.indexType = MTLIndexTypeUInt32;
        geo.triangleCount = count / 3; geo.opaque = YES;
        desc.geometryDescriptors = @[geo];
    }
    desc.usage = usage;
    return desc;
}

BsAccel bs_trace_blas_into(id<MTLCommandBuffer> cb, id<MTLBuffer> vb, NSUInteger offset, NSUInteger n,
                           id<MTLBuffer> ib, NSUInteger off, NSUInteger count, bool pair,
                           MTLAccelerationStructureUsage usage, BsAccel srcRefit,
                           BsAccel __strong *dstSlot, NSUInteger *outBytes, bool *outRefitted,
                           char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
    if (outRefitted) *outRefitted = false;
    id<MTLDevice> dev = cb ? cb.device : nil;
    if (!dev) {
        if (err && cap) bs_err_set(err, cap, "Scene3D BLAS device unavailable");
        return nil;
    }
    MTLPrimitiveAccelerationStructureDescriptor *desc = bs_blas_desc(vb, offset, n, ib, off, count, pair, usage);
    MTLAccelerationStructureSizes sizes = [dev accelerationStructureSizesWithDescriptor:desc];
    const NSUInteger sz = sizes.accelerationStructureSize;
    if (outBytes) *outBytes = sz;
    if (sz == 0) {
        if (err && cap) bs_err_set(err, cap, "Scene3D BLAS size is zero");
        return nil;
    }
    BsAccel dst = dstSlot ? *dstSlot : nil;
    bool oversize = dst && dst.size > (16u << 20) && dst.size > sz * 4u;
    if (!dst || dst.device != dev || dst.size < sz || oversize) {
        dst = [dev newAccelerationStructureWithSize:sz];
        if (!dst) {
            if (err && cap) bs_err_set(err, cap, "Scene3D BLAS allocation failed");
            return nil;
        }
    }
    const bool doRefit = srcRefit && srcRefit.device == dev && dst.size >= srcRefit.size;
    const NSUInteger scratchNeed = doRefit ? sizes.refitScratchBufferSize : sizes.buildScratchBufferSize;
    id<MTLBuffer> scratch = pool_acquire_scratch(dev, cb, scratchNeed);
    if (!scratch) {
        if (err && cap) bs_err_set(err, cap, "Scene3D BLAS scratch allocation failed");
        return nil;
    }
    bool hadPrior = false;
    id<MTLFence> fence = as_fence_acquire(cb, &hadPrior, err, cap);
    if (!fence) return nil;
    id<MTLAccelerationStructureCommandEncoder> enc = bs_metal_accel(cb, "Scene3D BLAS", err, cap);
    if (!enc) return nil;
    if (hadPrior && doRefit) [enc waitForFence:fence];
    if (doRefit) {
        [enc refitAccelerationStructure:srcRefit descriptor:desc destination:dst
                          scratchBuffer:scratch scratchBufferOffset:0];
        if (outRefitted) *outRefitted = true;
    } else {
        [enc buildAccelerationStructure:dst descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
    }
    [enc updateFence:fence];
    [enc endEncoding];
    if (dstSlot) *dstSlot = dst;
    return dst;
}

// Builds a cacheable, non-refittable static BLAS on standalone command buffers
// and compacts it before returning, so the caller's uncommitted (not-yet-enqueued)
// command buffer is never waited on and the uncompacted BLAS is freed at once.
static BsAccel bs_trace_build_compacted(id<MTLCommandQueue> queue, id<MTLDevice> dev,
                                        MTLPrimitiveAccelerationStructureDescriptor *desc,
                                        MTLAccelerationStructureSizes sizes,
                                        NSUInteger *outBytes, char *err, size_t cap) {
    const NSUInteger sz = sizes.accelerationStructureSize;
    BsAccel result = nil;
    NSUInteger finalBytes = sz;
    @autoreleasepool {
        id<MTLCommandBuffer> buildCb = [queue commandBuffer];
        BsAccel raw = buildCb ? [dev newAccelerationStructureWithSize:sz] : nil;
        id<MTLBuffer> scratch = raw ? pool_acquire_scratch(dev, buildCb, sizes.buildScratchBufferSize) : nil;
        id<MTLBuffer> sizeBuf = scratch
            ? [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared]
            : nil;
        if (!buildCb || !raw || !scratch || !sizeBuf) {
            if (err && cap) bs_err_set(err, cap, "Scene3D BLAS allocation failed");
            return nil;
        }
        memset(sizeBuf.contents, 0, sizeof(uint32_t));
        id<MTLAccelerationStructureCommandEncoder> enc = bs_metal_accel(buildCb, "Scene3D BLAS", err, cap);
        if (!enc) return nil;
        [enc buildAccelerationStructure:raw descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
        [enc writeCompactedAccelerationStructureSize:raw toBuffer:sizeBuf offset:0];
        [enc endEncoding];
        if (!bs_metal_finish(buildCb, "Scene3D BLAS", err, cap)) return nil;

        uint32_t compact32 = 0;
        memcpy(&compact32, sizeBuf.contents, sizeof(compact32));
        const NSUInteger compactSz = (NSUInteger)compact32;
        if (compactSz == 0 || compactSz >= sz) {
            result = raw;
        } else {
            BsAccel compact = [dev newAccelerationStructureWithSize:compactSz];
            if (!compact) {
                result = raw;
            } else {
                id<MTLCommandBuffer> copyCb = [queue commandBuffer];
                if (!copyCb) {
                    if (err && cap) bs_err_set(err, cap, "Scene3D BLAS compaction command buffer unavailable");
                    return nil;
                }
                id<MTLAccelerationStructureCommandEncoder> cenc =
                    bs_metal_accel(copyCb, "Scene3D BLAS compact", err, cap);
                if (!cenc) return nil;
                [cenc copyAndCompactAccelerationStructure:raw toAccelerationStructure:compact];
                [cenc endEncoding];
                if (!bs_metal_finish(copyCb, "Scene3D BLAS compact", err, cap)) return nil;
                pthread_mutex_lock(&g_blas_mu);
                ++g_blas_compacted_count;
                g_blas_compact_before += (uint64_t)sz;
                g_blas_compact_after += (uint64_t)compactSz;
                pthread_mutex_unlock(&g_blas_mu);
                result = compact;
                finalBytes = compactSz;
            }
        }
    }
    if (outBytes) *outBytes = finalBytes;
    return result;
}

bool bs_trace_blas_wants_compact(id<MTLDevice> dev, id<MTLBuffer> vb, NSUInteger offset,
                                 NSUInteger n, id<MTLBuffer> ib, NSUInteger off,
                                 NSUInteger count) {
    const MTLAccelerationStructureUsage u = bs_trace_blas_default_usage(false);
    if (!dev || (u & MTLAccelerationStructureUsageRefit) != 0 || blas_cache_disabled()) return false;
    MTLPrimitiveAccelerationStructureDescriptor *desc = bs_blas_desc(vb, offset, n, ib, off, count, false, u);
    const NSUInteger sz = [dev accelerationStructureSizesWithDescriptor:desc].accelerationStructureSize;
    return sz >= kBlasCompactMinBytes && sz <= kBlasCacheMaxEntry * 2u;
}

BsAccel bs_trace_blas_static_compact(id<MTLCommandBuffer> cb, id<MTLBuffer> vb,
                                     NSUInteger offset, NSUInteger n, id<MTLBuffer> ib,
                                     NSUInteger off, NSUInteger count, bool *outReady,
                                     char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
    if (outReady) *outReady = false;
    id<MTLDevice> dev = cb ? cb.device : nil;
    const MTLAccelerationStructureUsage u = bs_trace_blas_default_usage(false);
    MTLPrimitiveAccelerationStructureDescriptor *desc = bs_blas_desc(vb, offset, n, ib, off, count, false, u);
    if (dev && (u & MTLAccelerationStructureUsageRefit) == 0 && !blas_cache_disabled() &&
        cb.status == MTLCommandBufferStatusNotEnqueued && cb.commandQueue != nil) {
        MTLAccelerationStructureSizes sizes = [dev accelerationStructureSizesWithDescriptor:desc];
        if (sizes.accelerationStructureSize >= kBlasCompactMinBytes &&
            sizes.accelerationStructureSize <= kBlasCacheMaxEntry * 2u) {
            BsAccel built = bs_trace_build_compacted(cb.commandQueue, dev, desc, sizes, NULL, err, cap);
            if (built && outReady) *outReady = true;
            return built;
        }
    }
    return bs_trace_build_opt(cb, desc, true, NULL, err, cap);
}

BsAccel bs_trace_blas(id<MTLCommandBuffer> cb,id<MTLBuffer> vb,NSUInteger offset,NSUInteger n,
                      id<MTLBuffer> ib,NSUInteger off,NSUInteger count,bool pair,
                      char *err,size_t cap) {
    if (err && cap) err[0] = '\0';
    const MTLAccelerationStructureUsage u = bs_trace_blas_default_usage(pair);
    MTLPrimitiveAccelerationStructureDescriptor *desc = bs_blas_desc(vb, offset, n, ib, off, count, pair, u);
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    const uint32_t usage = (uint32_t)u;
    id<MTLDevice> dev = cb ? cb.device : nil;
    bool cacheable = dev && count >= (NSUInteger)BsBlasCacheMinTris * 3u && !blas_cache_disabled() &&
                     blas_cache_digest(vb, offset, n, ib, off, count, pair, usage, digest);
    if (cacheable) {
        BsAccel hit = blas_cache_lookup(dev, cb, digest, n, count, pair, usage);
        if (hit) return hit;
    }
    NSUInteger accelBytes = 0;
    BsAccel built = nil;
    id<MTLCommandBuffer> storeCb = cb;
    const bool canCompact = cacheable && !pair && (u & MTLAccelerationStructureUsageRefit) == 0 &&
                            cb.status == MTLCommandBufferStatusNotEnqueued && cb.commandQueue != nil;
    if (canCompact) {
        MTLAccelerationStructureSizes sizes = [dev accelerationStructureSizesWithDescriptor:desc];
        if (sizes.accelerationStructureSize >= kBlasCompactMinBytes &&
            sizes.accelerationStructureSize <= kBlasCacheMaxEntry * 2u) {
            built = bs_trace_build_compacted(cb.commandQueue, dev, desc, sizes, &accelBytes, err, cap);
            storeCb = nil;
        }
    }
    if (!built && storeCb == cb)
        built = bs_trace_build_opt(cb, desc, cacheable, &accelBytes, err, cap);
    if (built && cacheable) blas_cache_store(dev, storeCb, digest, n, count, pair, usage, built, accelBytes);
    return built;
}

BLOODSHOT_EXPORT uint64_t bloodshot_trace_blas_stats(uint64_t *out, uint64_t len) {
    if (!out || len < 12u) return 0u;
    uint64_t used = 0, cmpCount = 0, cmpBefore = 0, cmpAfter = 0;
    pthread_mutex_lock(&g_blas_mu);
    for (int i = 0; i < BsBlasCacheCap; ++i)
        if (g_blas_cache[i].used) ++used;
    out[0] = used; out[1] = (uint64_t)g_blas_total;
    out[2] = (uint64_t)g_blas_motion_count; out[3] = (uint64_t)g_blas_motion_total;
    out[4] = g_blas_evictions;
    cmpCount = g_blas_compacted_count;
    cmpBefore = g_blas_compact_before;
    cmpAfter = g_blas_compact_after;
    pthread_mutex_unlock(&g_blas_mu);
    pthread_mutex_lock(&g_pool_mu);
    out[5] = (uint64_t)g_scratch_total; out[6] = (uint64_t)g_heap_total;
    pthread_mutex_unlock(&g_pool_mu);
    bs_trace_dyn_stats(&out[7], &out[8], &out[9], &out[10]);
    id<MTLDevice> dev = bs_metal_device();
    out[11] = dev ? (uint64_t)dev.currentAllocatedSize : 0u;
    if (len >= 17u) {
        bs_groom_stats(&out[12], &out[13], &out[14]);
        bs_trace_tlas_stats(&out[15], &out[16]);
    }
    if (len >= 20u) {
        out[17] = cmpCount;
        out[18] = cmpBefore;
        out[19] = cmpAfter;
    }
    return 1u;
}

#include "pathtrace_ties.h"

BsMeshMeta bs_trace_mesh_meta(const float *v, NSUInteger n, const uint32_t *idx, NSUInteger count, bool pair) {
    return tie_mesh_meta(v, n, idx, count, pair);
}

bool bs_trace_has_ties(const BsMeshMeta *meta, NSUInteger meshCount, const BsObject *objects, NSUInteger count) {
    return tie_has_ties(meta, meshCount, objects, count);
}

static void tie_set_v(float *v, uint32_t i, float x, float y, float z) {
    v[i*8] = x;
    v[i*8+1] = y;
    v[i*8+2] = z;
}

static bool tie_pair_self(const float p[6][3], bool flip_b) {
    float v[6 * 8] = {0};
    for (uint32_t i = 0; i < 6; ++i)
        tie_set_v(v, i, p[i][0], p[i][1], p[i][2]);
    const uint32_t idx[6] = { 0, 1, 2, 3, flip_b ? 5u : 4u, flip_b ? 4u : 5u };
    return bs_trace_mesh_meta(v, 6, idx, 6, false).selfTies;
}

static BsObject tie_ident_obj(float kind, float lamp_w, uint32_t mesh) {
    BsObject o = {0};
    o.x = o.nx = simd_make_float4(1, 0, 0, 0);
    o.y = o.ny = simd_make_float4(0, 1, 0, 0);
    o.z = o.nz = simd_make_float4(0, 0, 1, 0);
    o.finish.z = (float)mesh;
    o.finish.w = kind;
    o.lamp.w = lamp_w;
    return o;
}

// Direct unit probe for gpu_pathtrace_tests_ties.blood (no GPU required).
BLOODSHOT_EXPORT uint64_t bloodshot_trace_ties_probe(uint64_t *out, uint64_t len) {
    if (!out || len < 16u) return 0u;
    // 0: 16-segment flat disk fan (XZ plane, Y-dominant) -> no tie.
    float fanV[17 * 8] = {0};
    uint32_t fanI[16 * 3];
    for (uint32_t j = 0; j < 16; ++j) {
        float a = (float)j * (float)(2.0 * M_PI / 16.0);
        tie_set_v(fanV, j + 1, cosf(a), 0.0f, sinf(a));
        fanI[j*3] = 0;
        fanI[j*3+1] = j + 1;
        fanI[j*3+2] = (j + 1) % 16 + 1;
    }
    out[0] = bs_trace_mesh_meta(fanV, 17, fanI, 48, false).selfTies ? 1u : 0u;
    // 1: 12-segment flat annulus (YZ plane, X-dominant) -> no tie.
    float ringV[24 * 8] = {0};
    uint32_t ringI[24 * 3];
    for (uint32_t j = 0; j < 12; ++j) {
        float a = (float)j * (float)(2.0 * M_PI / 12.0);
        tie_set_v(ringV, 2*j, 0.25f, 0.5f*cosf(a), 0.5f*sinf(a));
        tie_set_v(ringV, 2*j+1, 0.25f, cosf(a), sinf(a));
        uint32_t n = (j + 1) % 12;
        ringI[j*6+0] = 2*j;
        ringI[j*6+1] = 2*j+1;
        ringI[j*6+2] = 2*n+1;
        ringI[j*6+3] = 2*j;
        ringI[j*6+4] = 2*n+1;
        ringI[j*6+5] = 2*n;
    }
    out[1] = bs_trace_mesh_meta(ringV, 24, ringI, 72, false).selfTies ? 1u : 0u;
    // 2: disjoint triangles with overlapping AABBs -> no tie.
    const float disj[6][3] = {{0,0,0},{1,0,0},{0,1,0},{1,1,0},{0.1f,1,0},{1,0.1f,0}};
    out[2] = tie_pair_self(disj, false) ? 1u : 0u;
    // 3: shared edge, opposite sides (100 m scale) -> no tie.
    const float adj[6][3] = {{0,0,0},{100,0,0},{0,100,0},{100,0,0},{100,100,0},{0,100,0}};
    out[3] = tie_pair_self(adj, false) ? 1u : 0u;
    // 4: shared edge, same side -> tie.
    const float sameSide[6][3] = {{0,0,0},{1,0,0},{0,1,0},{0,0,0},{1,0,0},{0.5f,0.5f,0}};
    out[4] = tie_pair_self(sameSide, false) ? 1u : 0u;
    // 5: back-to-back identical (s < 0) -> tie.
    const float same[6][3] = {{0,0,0},{1,0,0},{0,1,0},{0,0,0},{1,0,0},{0,1,0}};
    out[5] = tie_pair_self(same, true) ? 1u : 0u;
    // 6: 1 mm scale partial overlap, opposite winding -> tie.
    const float mm[6][3] = {{0,0,0},{1e-3f,0,0},{0,1e-3f,0},{2e-4f,2e-4f,0},{1.2e-3f,2e-4f,0},{2e-4f,1.2e-3f,0}};
    out[6] = tie_pair_self(mm, true) ? 1u : 0u;
    // 7: 1 mm triangle contained inside 100 m triangle -> tie.
    const float nest[6][3] = {{0,0,0},{100,0,0},{0,100,0},{1,1,0},{1.001f,1,0},{1,1.001f,0}};
    out[7] = tie_pair_self(nest, false) ? 1u : 0u;
    // 8: 100 m scale disjoint diagonal pair with overlapping AABBs -> no tie.
    const float bigDisj[6][3] = {{0,0,0},{100,0,0},{0,100,0},{100,100,0},{1,100,0},{100,1,0}};
    out[8] = tie_pair_self(bigDisj, false) ? 1u : 0u;
    // 9..12: bs_trace_has_ties emitter filtering on duplicate flat panel & self-tie dummy mesh.
    BsMeshMeta metas[2] = {
        { .bmin = {-1,-1,0}, .bmax = {1,1,0}, .normal = {0,0,1}, .offset = 0, .selfTies = false, .isFlat = true },
        { .bmin = {-1,-1,0}, .bmax = {1,1,0}, .normal = {0,0,1}, .offset = 0, .selfTies = true, .isFlat = true },
    };
    BsObject inv[5] = {
        tie_ident_obj(BS_DRAW_INSTANCE, 0, 0),
        tie_ident_obj(BS_DRAW_DIRECTIONAL, 0, 0),
        tie_ident_obj(BS_DRAW_POINT_LIGHT, 0, 1),
        tie_ident_obj(BS_DRAW_SPOT, 2, 0),
        tie_ident_obj(BS_DRAW_OPTICAL_SHELL, 0, 0),
    };
    out[9] = bs_trace_has_ties(metas, 2, inv, 5) ? 1u : 0u;
    BsObject visSpot[2] = { tie_ident_obj(BS_DRAW_INSTANCE, 0, 0), tie_ident_obj(BS_DRAW_SPOT, 0, 0) };
    out[10] = bs_trace_has_ties(metas, 2, visSpot, 2) ? 1u : 0u;
    BsObject flagSpot[2] = { tie_ident_obj(BS_DRAW_INSTANCE, 0, 0), tie_ident_obj(BS_DRAW_SPOT, 1, 0) };
    out[11] = bs_trace_has_ties(metas, 2, flagSpot, 2) ? 1u : 0u;
    BsObject dupInst[2] = { tie_ident_obj(BS_DRAW_INSTANCE, 0, 0), tie_ident_obj(BS_DRAW_INSTANCE, 0, 0) };
    out[12] = bs_trace_has_ties(metas, 2, dupInst, 2) ? 1u : 0u;
    // 13: tilted plane (1,1,1)/sqrt(3) overlapping Star-of-David, opposite winding -> tie.
    const float star[6][3] = {{1,0,-1},{-1,1,0},{0,-1,1},{-1,0,1},{1,-1,0},{0,1,-1}};
    out[13] = tie_pair_self(star, true) ? 1u : 0u;
    // 14: 1,000 m triangles overlapping by 0.5 mm across x = 0 -> tie (tol capped at 1e-4 m).
    const float kmOver[6][3] = {{-1000,0,0},{0,-500,0},{0,500,0},{-0.0005f,0,0},{1000,-500,0},{1000,500,0}};
    out[14] = tie_pair_self(kmOver, false) ? 1u : 0u;
    // 15: 1,000 m shared edge on opposite sides -> no tie.
    const float kmAdj[6][3] = {{-1000,0,0},{0,-500,0},{0,500,0},{0,500,0},{0,-500,0},{1000,0,0}};
    out[15] = tie_pair_self(kmAdj, false) ? 1u : 0u;
    return 1u;
}

#pragma GCC visibility pop