#pragma once
// Internal scratch-buffer and MTLHeap pools for pathtrace_blas_mac.m.
// Concurrency-preserving pools for private BLAS/TLAS scratch buffers and
// tracked automatic MTLHeaps. Never hand the same scratch buffer or tracked
// heap to two builds in the same command buffer (or an in-flight earlier one):
// Metal tracks hazards at buffer/heap granularity and would serialize
// independent BLAS builds on the GPU.
enum {
    BsScratchPoolCap = 32,
    BsHeapPoolCap = 16,
};
static const NSUInteger kScratchMinCap = 16u << 10;
static const NSUInteger kScratchMaxEntry = 128u << 20;
static const NSUInteger kScratchMaxTotal = 192u << 20;
static const NSUInteger kHeapMinCap = 64u << 10;
static const NSUInteger kHeapMaxAlloc = 64u << 20;
static const NSUInteger kHeapMaxTotal = 192u << 20;
static const NSUInteger kOversizeGuard = 4u << 20;

static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_pool_clock = 0;

static id<MTLDevice> g_scratch_dev[BsScratchPoolCap];
static id<MTLBuffer> g_scratch_buf[BsScratchPoolCap];
static __weak id<MTLCommandBuffer> g_scratch_owner[BsScratchPoolCap];
static uint64_t g_scratch_tick[BsScratchPoolCap];
static NSUInteger g_scratch_total = 0;

static id<MTLDevice> g_heap_dev[BsHeapPoolCap];
static id<MTLHeap> g_heap_buf[BsHeapPoolCap];
static __weak id<MTLCommandBuffer> g_heap_owner[BsHeapPoolCap];
static uint64_t g_heap_tick[BsHeapPoolCap];
static NSUInteger g_heap_total = 0;

static inline bool owner_free(id<MTLCommandBuffer> owner, id<MTLCommandBuffer> current) {
    if (!owner) return true;
    if (owner == current) return false;
    MTLCommandBufferStatus st = owner.status;
    return st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError;
}

static NSUInteger pool_round_cap(NSUInteger want, NSUInteger minCap, NSUInteger maxCap) {
    if (want >= maxCap) return maxCap;
    if (want <= minCap) return minCap;
    if (want <= (8u << 20)) {
        NSUInteger cap = minCap;
        while (cap < want && cap < maxCap) cap <<= 1;
        return MIN(cap, maxCap);
    }
    NSUInteger padded = want + (want >> 3);
    if (padded < want || padded >= maxCap) return maxCap;
    const NSUInteger step = 1u << 20;
    NSUInteger cap = (padded + step - 1u) & ~(step - 1u);
    return MIN(cap, maxCap);
}

static id<MTLBuffer> pool_acquire_scratch(id<MTLDevice> dev, id<MTLCommandBuffer> cb, NSUInteger need) {
    const NSUInteger want = MAX((NSUInteger)256u, need);
    if (want > kScratchMaxEntry)
        return [dev newBufferWithLength:want options:MTLResourceStorageModePrivate];

    const NSUInteger cap = pool_round_cap(want, kScratchMinCap, kScratchMaxEntry);
    pthread_mutex_lock(&g_pool_mu);
    int best = -1;
    NSUInteger bestLen = NSUIntegerMax;
    bool hasEmpty = false;
    for (int i = 0; i < BsScratchPoolCap; ++i) {
        if (!g_scratch_buf[i]) { hasEmpty = true; continue; }
        id<MTLCommandBuffer> owner = g_scratch_owner[i];
        if (!owner_free(owner, cb)) continue;
        if (owner) g_scratch_owner[i] = nil;
        if (g_scratch_dev[i] != dev) continue;
        NSUInteger len = g_scratch_buf[i].length;
        if (len >= want && len < bestLen) {
            bestLen = len;
            best = i;
        }
    }
    // Avoid tying up a huge scratch buffer for a tiny build when a smaller slot fits.
    bool avoidOversize = best >= 0 && bestLen > want * 16u && bestLen >= kOversizeGuard &&
                         hasEmpty && g_scratch_total + cap <= kScratchMaxTotal;
    if (best >= 0 && !avoidOversize) {
        g_scratch_owner[best] = cb;
        g_scratch_tick[best] = ++g_pool_clock;
        id<MTLBuffer> hit = g_scratch_buf[best];
        pthread_mutex_unlock(&g_pool_mu);
        return hit;
    }
    pthread_mutex_unlock(&g_pool_mu);

    id<MTLBuffer> fresh = [dev newBufferWithLength:cap options:MTLResourceStorageModePrivate];
    if (!fresh) return nil;

    id<MTLBuffer> evicted[BsScratchPoolCap];
    int evictedCount = 0;
    pthread_mutex_lock(&g_pool_mu);
    if (cap <= kScratchMaxTotal) {
        bool keep = true;
        while (g_scratch_total + cap > kScratchMaxTotal) {
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < BsScratchPoolCap; ++i) {
                if (!g_scratch_buf[i]) continue;
                id<MTLCommandBuffer> owner = g_scratch_owner[i];
                if (!owner_free(owner, cb)) continue;
                if (owner) g_scratch_owner[i] = nil;
                if (g_scratch_tick[i] < oldest) { oldest = g_scratch_tick[i]; victim = i; }
            }
            if (victim < 0) { keep = false; break; }
            g_scratch_total -= g_scratch_buf[victim].length;
            evicted[evictedCount++] = g_scratch_buf[victim];
            g_scratch_buf[victim] = nil;
            g_scratch_dev[victim] = nil;
            g_scratch_owner[victim] = nil;
            g_scratch_tick[victim] = 0;
        }
        if (keep) {
            int slot = -1;
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < BsScratchPoolCap; ++i) {
                if (!g_scratch_buf[i]) { slot = i; break; }
                id<MTLCommandBuffer> owner = g_scratch_owner[i];
                if (!owner_free(owner, cb)) continue;
                if (owner) g_scratch_owner[i] = nil;
                if (g_scratch_tick[i] < oldest) { oldest = g_scratch_tick[i]; slot = i; }
            }
            if (slot >= 0) {
                if (g_scratch_buf[slot]) {
                    g_scratch_total -= g_scratch_buf[slot].length;
                    evicted[evictedCount++] = g_scratch_buf[slot];
                }
                g_scratch_dev[slot] = dev;
                g_scratch_buf[slot] = fresh;
                g_scratch_owner[slot] = cb;
                g_scratch_tick[slot] = ++g_pool_clock;
                g_scratch_total += fresh.length;
            }
        }
    }
    pthread_mutex_unlock(&g_pool_mu);
    for (int i = 0; i < evictedCount; ++i)
        evicted[i] = nil;
    return fresh;
}

static BsAccel pool_acquire_accel(id<MTLDevice> dev, id<MTLCommandBuffer> cb, NSUInteger sz) {
    if (sz == 0 || sz > kHeapMaxAlloc)
        return [dev newAccelerationStructureWithSize:sz];

    if (@available(macOS 13.0, *)) {
        MTLSizeAndAlign sa = [dev heapAccelerationStructureSizeAndAlignWithSize:sz];
        if (sa.size == 0 || sa.size > kHeapMaxAlloc)
            return [dev newAccelerationStructureWithSize:sz];
        NSUInteger cap = pool_round_cap(sa.size, kHeapMinCap, kHeapMaxAlloc);
        if (sa.align > 1u && (sa.align & (sa.align - 1u)) == 0u) {
            NSUInteger aligned = (cap + sa.align - 1u) & ~(sa.align - 1u);
            if (aligned >= cap && aligned <= kHeapMaxTotal) cap = aligned;
        }
        if (cap < sa.size) cap = sa.size;

        pthread_mutex_lock(&g_pool_mu);
        int best = -1;
        NSUInteger bestSize = NSUIntegerMax;
        bool hasEmpty = false;
        for (int i = 0; i < BsHeapPoolCap; ++i) {
            id<MTLHeap> h = g_heap_buf[i];
            if (!h) { hasEmpty = true; continue; }
            id<MTLCommandBuffer> owner = g_heap_owner[i];
            if (!owner_free(owner, cb)) continue;
            if (owner) g_heap_owner[i] = nil;
            if (g_heap_dev[i] != dev) continue;
            if ([h maxAvailableSizeWithAlignment:sa.align] < sa.size) continue;
            NSUInteger hs = h.size;
            if (hs < bestSize) {
                bestSize = hs;
                best = i;
            }
        }
        bool avoidOversize = best >= 0 && bestSize > sa.size * 16u && bestSize >= kOversizeGuard &&
                             hasEmpty && g_heap_total + cap <= kHeapMaxTotal;
        if (best >= 0 && !avoidOversize) {
            BsAccel hit = [g_heap_buf[best] newAccelerationStructureWithSize:sz];
            if (hit) {
                g_heap_owner[best] = cb;
                g_heap_tick[best] = ++g_pool_clock;
                pthread_mutex_unlock(&g_pool_mu);
                return hit;
            }
        }
        // Only create a new pooled heap when a slot or empty victim can hold it.
        bool canPool = cap <= kHeapMaxTotal && hasEmpty && g_heap_total + cap <= kHeapMaxTotal;
        if (!canPool && cap <= kHeapMaxTotal) {
            NSUInteger reclaimable = 0;
            bool hasFreeEmptyHeap = false;
            for (int i = 0; i < BsHeapPoolCap; ++i) {
                id<MTLHeap> h = g_heap_buf[i];
                if (!h) continue;
                id<MTLCommandBuffer> owner = g_heap_owner[i];
                if (!owner_free(owner, cb) || h.usedSize != 0) continue;
                hasFreeEmptyHeap = true;
                reclaimable += h.size;
            }
            canPool = (hasEmpty || hasFreeEmptyHeap) && g_heap_total - reclaimable + cap <= kHeapMaxTotal;
        }
        pthread_mutex_unlock(&g_pool_mu);

        if (canPool) {
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
            hd.type = MTLHeapTypeAutomatic;
            hd.storageMode = MTLStorageModePrivate;
            hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
            hd.size = cap;
            id<MTLHeap> fresh = [dev newHeapWithDescriptor:hd];
            BsAccel as = fresh ? [fresh newAccelerationStructureWithSize:sz] : nil;
            if (as) {
                id<MTLHeap> evicted[BsHeapPoolCap];
                int evictedCount = 0;
                const NSUInteger fsize = fresh.size;
                pthread_mutex_lock(&g_pool_mu);
                bool keep = fsize <= kHeapMaxTotal;
                while (keep && g_heap_total + fsize > kHeapMaxTotal) {
                    int victim = -1;
                    uint64_t oldest = UINT64_MAX;
                    for (int i = 0; i < BsHeapPoolCap; ++i) {
                        id<MTLHeap> h = g_heap_buf[i];
                        if (!h) continue;
                        id<MTLCommandBuffer> owner = g_heap_owner[i];
                        if (!owner_free(owner, cb) || h.usedSize != 0) continue;
                        if (g_heap_tick[i] < oldest) { oldest = g_heap_tick[i]; victim = i; }
                    }
                    if (victim < 0) { keep = false; break; }
                    g_heap_total -= g_heap_buf[victim].size;
                    evicted[evictedCount++] = g_heap_buf[victim];
                    g_heap_buf[victim] = nil;
                    g_heap_dev[victim] = nil;
                    g_heap_owner[victim] = nil;
                    g_heap_tick[victim] = 0;
                }
                if (keep) {
                    int slot = -1;
                    uint64_t oldest = UINT64_MAX;
                    for (int i = 0; i < BsHeapPoolCap; ++i) {
                        id<MTLHeap> h = g_heap_buf[i];
                        if (!h) { slot = i; break; }
                        id<MTLCommandBuffer> owner = g_heap_owner[i];
                        if (!owner_free(owner, cb) || h.usedSize != 0) continue;
                        if (g_heap_tick[i] < oldest) { oldest = g_heap_tick[i]; slot = i; }
                    }
                    if (slot >= 0) {
                        if (g_heap_buf[slot]) {
                            g_heap_total -= g_heap_buf[slot].size;
                            evicted[evictedCount++] = g_heap_buf[slot];
                        }
                        g_heap_dev[slot] = dev;
                        g_heap_buf[slot] = fresh;
                        g_heap_owner[slot] = cb;
                        g_heap_tick[slot] = ++g_pool_clock;
                        g_heap_total += fsize;
                    }
                }
                pthread_mutex_unlock(&g_pool_mu);
                for (int i = 0; i < evictedCount; ++i)
                    evicted[i] = nil;
                return as;
            }
        }
    }
    return [dev newAccelerationStructureWithSize:sz];
}
