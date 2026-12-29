// Bounded LRU pool for private, hazard-tracked 3D Metal scratch textures and
// exact FlowMap checkpoint blit helpers. Header-only; all helpers are hidden
// and internal to pathtrace_aether_mac.m and pathtrace_plume_mac.m.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#pragma once
#import "plume_internal.h"
#include <stdio.h>
#include <stdlib.h>

#pragma GCC visibility push(hidden)

enum { BsTex3PoolMaxEntries = 192 };

typedef struct {
    id<MTLTexture> tex;
    uint32_t w, h, d, mips;
    MTLPixelFormat fmt;
    MTLTextureUsage usage;
    uint64_t bytes;
    uint64_t lastUsed;
} BsTex3PoolEntry;

typedef struct {
    const char *tag;
    id<MTLDevice> dev;
    BsTex3PoolEntry items[BsTex3PoolMaxEntries];
    unsigned count;
    unsigned maxEntries;
    uint64_t bytes;
    uint64_t maxBytesCap;
    uint64_t minBytesFloor;
    unsigned wsDiv;
    uint64_t clock;
    uint64_t hits, misses, allocBytes;
} BsTex3Pool;

static inline uint64_t bs_tex3_fmt_bpp(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm: return 2u;
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG16Float: return 4u;
        case MTLPixelFormatRGBA16Float: return 8u;
        case MTLPixelFormatRGBA32Float: return 16u;
        default: return 16u;
    }
}

static inline uint64_t bs_tex3_bytes(id<MTLTexture> t) {
    uint64_t b = (uint64_t)t.allocatedSize;
    if (b > 0u) return b;
    uint64_t bpp = bs_tex3_fmt_bpp(t.pixelFormat), sum = 0u;
    uint64_t w = t.width, h = t.height, d = t.depth;
    for (NSUInteger m = 0; m < t.mipmapLevelCount; ++m) {
        sum += w * h * d * bpp;
        w = w > 1u ? (w >> 1u) : 1u;
        h = h > 1u ? (h >> 1u) : 1u;
        d = d > 1u ? (d >> 1u) : 1u;
    }
    return sum;
}

static inline uint64_t bs_tex3_pool_budget(const BsTex3Pool *p, id<MTLDevice> dev) {
    uint64_t cap = p->maxBytesCap ? p->maxBytesCap : (1536ull << 20);
    uint64_t floorB = p->minBytesFloor ? p->minBytesFloor : (256ull << 20);
    unsigned div = p->wsDiv ? p->wsDiv : 16u;
    uint64_t ws = dev ? (uint64_t)dev.recommendedMaxWorkingSetSize : 0u;
    if (!ws) return cap;
    uint64_t b = ws / div;
    if (b < floorB) b = floorB;
    return b < cap ? b : cap;
}

static inline void bs_tex3_pool_clear(BsTex3Pool *p) {
    if (p->tag && p->dev && (p->hits || p->misses) && getenv("BLOODSHOT_GPU_INFO")) {
        fprintf(stderr, "plume: pool %s hits=%llu misses=%llu alloc_bytes=%llu parked_bytes=%llu metal_bytes=%llu\n",
                p->tag, (unsigned long long)p->hits, (unsigned long long)p->misses,
                (unsigned long long)p->allocBytes, (unsigned long long)p->bytes,
                (unsigned long long)p->dev.currentAllocatedSize);
    }
    for (unsigned i = 0; i < p->count; ++i)
        p->items[i] = (BsTex3PoolEntry){0};
    p->count = 0u;
    p->bytes = 0u;
    p->clock = 0u;
    p->hits = 0u; p->misses = 0u; p->allocBytes = 0u;
    p->dev = nil;
}

static inline void bs_tex3_pool_remove(BsTex3Pool *p, unsigned idx) {
    p->bytes = p->bytes >= p->items[idx].bytes ? (p->bytes - p->items[idx].bytes) : 0u;
    unsigned last = p->count - 1u;
    if (idx != last) p->items[idx] = p->items[last];
    p->items[last] = (BsTex3PoolEntry){0};
    p->count = last;
}

static inline void bs_tex3_pool_evict_lru(BsTex3Pool *p) {
    if (!p->count) return;
    unsigned pick = 0u;
    uint64_t oldest = p->items[0].lastUsed;
    for (unsigned i = 1u; i < p->count; ++i) {
        if (p->items[i].lastUsed < oldest) { oldest = p->items[i].lastUsed; pick = i; }
    }
    bs_tex3_pool_remove(p, pick);
}

static inline void bs_tex3_pool_park(BsTex3Pool *p, id<MTLTexture> t) {
    if (!t || !p->dev || t.device != p->dev) return;
    if (t.storageMode != MTLStorageModePrivate || t.textureType != MTLTextureType3D) return;
    uint64_t budget = bs_tex3_pool_budget(p, p->dev);
    uint64_t tb = bs_tex3_bytes(t);
    if (tb > budget) return;
    unsigned cap = (p->maxEntries && p->maxEntries <= BsTex3PoolMaxEntries)
        ? p->maxEntries : BsTex3PoolMaxEntries;
    while (p->count > 0u && (p->count >= cap || p->bytes + tb > budget))
        bs_tex3_pool_evict_lru(p);
    p->items[p->count++] = (BsTex3PoolEntry){
        .tex = t,
        .w = (uint32_t)t.width, .h = (uint32_t)t.height, .d = (uint32_t)t.depth,
        .mips = (uint32_t)t.mipmapLevelCount, .fmt = t.pixelFormat, .usage = t.usage,
        .bytes = tb, .lastUsed = ++p->clock,
    };
    p->bytes += tb;
}

static inline id<MTLTexture> bs_tex3_new_private(id<MTLDevice> dev, NSUInteger w, NSUInteger h,
                                                 NSUInteger d, MTLPixelFormat fmt, NSUInteger mips,
                                                 MTLTextureUsage usage) {
    MTLTextureDescriptor *desc = [MTLTextureDescriptor new];
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = fmt;
    desc.width = w;
    desc.height = h;
    desc.depth = d;
    desc.mipmapLevelCount = mips;
    desc.storageMode = MTLStorageModePrivate;
    desc.hazardTrackingMode = MTLHazardTrackingModeTracked;
    desc.usage = usage;
    return [dev newTextureWithDescriptor:desc];
}

// Direct (unpooled) private 3D texture helper for persistent per-slot state and checkpoints.
static inline bool bs_tex3_ensure_private(id<MTLTexture> __strong *out, NSUInteger w, NSUInteger h,
                                          NSUInteger d, MTLPixelFormat fmt, NSUInteger mips,
                                          bool *changed) {
    if (w < 1u) w = 1u;
    if (h < 1u) h = 1u;
    if (d < 1u) d = 1u;
    if (mips < 1u) mips = 1u;
    id<MTLDevice> dev = bs_metal_device();
    if (!dev) return false;
    const MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> t = *out;
    if (t && t.device == dev && t.width == w && t.height == h && t.depth == d &&
        t.pixelFormat == fmt && t.mipmapLevelCount == mips && t.usage == usage)
        return true;
    id<MTLTexture> nt = bs_tex3_new_private(dev, w, h, d, fmt, mips, usage);
    if (!nt) return false;
    *out = nt;
    if (changed) *changed = true;
    return true;
}

// Pooled private 3D texture acquire: parks the previous *out on mismatch and
// reuses the most-recently-used idle texture matching (w, h, d, fmt, mips, usage).
static inline bool bs_tex3_pool_acquire(BsTex3Pool *p, id<MTLTexture> __strong *out,
                                        NSUInteger w, NSUInteger h, NSUInteger d,
                                        MTLPixelFormat fmt, NSUInteger mips, MTLTextureUsage usage) {
    if (w < 1u) w = 1u;
    if (h < 1u) h = 1u;
    if (d < 1u) d = 1u;
    if (mips < 1u) mips = 1u;
    id<MTLDevice> dev = bs_metal_device();
    if (!dev) return false;
    if (p->dev != dev) {
        bs_tex3_pool_clear(p);
        p->dev = dev;
    }
    id<MTLTexture> cur = *out;
    if (cur && cur.device == dev && cur.width == w && cur.height == h && cur.depth == d &&
        cur.pixelFormat == fmt && cur.mipmapLevelCount == mips && cur.usage == usage)
        return true;
    if (cur) {
        *out = nil;
        bs_tex3_pool_park(p, cur);
    }
    unsigned best = p->count;
    uint64_t newest = 0u;
    for (unsigned i = 0u; i < p->count; ++i) {
        const BsTex3PoolEntry *e = &p->items[i];
        if (e->w == w && e->h == h && e->d == d && e->mips == mips &&
            e->fmt == fmt && e->usage == usage && (best == p->count || e->lastUsed > newest)) {
            best = i;
            newest = e->lastUsed;
        }
    }
    if (best < p->count) {
        id<MTLTexture> hit = p->items[best].tex;
        bs_tex3_pool_remove(p, best);
        p->hits++;
        *out = hit;
        return true;
    }
    id<MTLTexture> nt = bs_tex3_new_private(dev, w, h, d, fmt, mips, usage);
    if (!nt && p->count > 0u) {
        bs_tex3_pool_clear(p);
        p->dev = dev;
        nt = bs_tex3_new_private(dev, w, h, d, fmt, mips, usage);
    }
    if (!nt) return false;
    p->misses++;
    p->allocBytes += bs_tex3_bytes(nt);
    *out = nt;
    return true;
}

static inline bool bs_tex3_blit_list(id<MTLCommandBuffer> cb, const char *label,
                                     id<MTLTexture> __unsafe_unretained const *src,
                                     id<MTLTexture> __unsafe_unretained const *dst,
                                     unsigned count, MTLSize sz, char *err, size_t cap) {
    id<MTLBlitCommandEncoder> bl = bs_metal_blit(cb, label, err, cap);
    if (!bl) return false;
    for (unsigned i = 0u; i < count; ++i) {
        [bl copyFromTexture:src[i] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:sz toTexture:dst[i] destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    [bl endEncoding];
    return true;
}

// Exact FlowMap register checkpoint: 2 staggered snapshots (snapF/snapG), the
// single active ping-pong bank of (dGas, dFlow), and 1 (or 2, for exact
// zero-step pre-shutter-close restore) bank of (texA, texB).
typedef struct {
    id<MTLTexture> snapF[2], snapG[2], dGas[2], dFlow[2], texA[2], texB[2];
    bool hasBothTex;
} BsAetherFmSnap;

static inline bool bs_aether_fm_snap_save(id<MTLCommandBuffer> cb, BsAetherFmSnap *dst,
                                          id<MTLTexture> const snapF[2], id<MTLTexture> const snapG[2],
                                          id<MTLTexture> const dGas[2][2], id<MTLTexture> const dFlow[2][2],
                                          id<MTLTexture> const texA[2], id<MTLTexture> const texB[2],
                                          uint32_t r, int tick, bool bothTex, char *err, size_t cap) {
    NSUInteger w = snapF[0].width, h = snapF[0].height, d = snapF[0].depth;
    const MTLPixelFormat fmt = MTLPixelFormatRGBA16Float;
    for (int k = 0; k < 2; ++k) {
        if (!bs_tex3_ensure_private(&dst->snapF[k], w, h, d, fmt, 1, NULL) ||
            !bs_tex3_ensure_private(&dst->snapG[k], w, h, d, fmt, 1, NULL) ||
            !bs_tex3_ensure_private(&dst->dGas[k], w, h, d, fmt, 1, NULL) ||
            !bs_tex3_ensure_private(&dst->dFlow[k], w, h, d, fmt, 1, NULL)) goto oom;
    }
    int nTex = bothTex ? 2 : 1;
    for (int k = 0; k < nTex; ++k) {
        if (!bs_tex3_ensure_private(&dst->texA[k], w, h, d, fmt, 1, NULL) ||
            !bs_tex3_ensure_private(&dst->texB[k], w, h, d, fmt, 1, NULL)) goto oom;
    }
    int p = tick & 1;
    id<MTLTexture> __unsafe_unretained from[12] = {
        snapF[0], snapF[1], snapG[0], snapG[1],
        dGas[0][r], dGas[1][r], dFlow[0][r], dFlow[1][r],
        texA[p], texB[p], texA[1 - p], texB[1 - p],
    };
    id<MTLTexture> __unsafe_unretained to[12] = {
        dst->snapF[0], dst->snapF[1], dst->snapG[0], dst->snapG[1],
        dst->dGas[0], dst->dGas[1], dst->dFlow[0], dst->dFlow[1],
        dst->texA[0], dst->texB[0], dst->texA[1], dst->texB[1],
    };
    if (!bs_tex3_blit_list(cb, "AetherVol flowmap save", from, to, bothTex ? 12u : 10u,
                           MTLSizeMake(w, h, d), err, cap)) return false;
    dst->hasBothTex = bothTex;
    return true;
oom:
    bs_err_set(err, cap, "AetherVol: flow-map checkpoint allocation failed");
    return false;
}

static inline bool bs_aether_fm_snap_restore(id<MTLCommandBuffer> cb, const BsAetherFmSnap *src,
                                             id<MTLTexture> const snapF[2], id<MTLTexture> const snapG[2],
                                             id<MTLTexture> const dGas[2][2], id<MTLTexture> const dFlow[2][2],
                                             id<MTLTexture> const texA[2], id<MTLTexture> const texB[2],
                                             int tick, bool bothTex, char *err, size_t cap) {
    if (!src->snapF[0] || (bothTex && !src->hasBothTex)) {
        bs_err_set(err, cap, "AetherVol: missing flow-map checkpoint");
        return false;
    }
    int p = tick & 1;
    id<MTLTexture> __unsafe_unretained from[12] = {
        src->snapF[0], src->snapF[1], src->snapG[0], src->snapG[1],
        src->dGas[0], src->dGas[1], src->dFlow[0], src->dFlow[1],
        src->texA[0], src->texB[0], src->texA[1], src->texB[1],
    };
    id<MTLTexture> __unsafe_unretained to[12] = {
        snapF[0], snapF[1], snapG[0], snapG[1],
        dGas[0][0], dGas[1][0], dFlow[0][0], dFlow[1][0],
        texA[p], texB[p], texA[1 - p], texB[1 - p],
    };
    return bs_tex3_blit_list(cb, "AetherVol flowmap restore", from, to, bothTex ? 12u : 10u,
                             MTLSizeMake(snapF[0].width, snapF[0].height, snapF[0].depth), err, cap);
}

#pragma GCC visibility pop
