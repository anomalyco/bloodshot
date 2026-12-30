// Included by pathtrace_strips.h (and standalone by the strip-pacing unit test).
// Alpha-cutout initial strip budgets, 2D tile shaping, GPU-time interactivity
// pacing, and bounded subdivide-and-retry on transient Metal preemption errors.
// Fixed/scalar tiles use absolute pixel coordinates and full-frame Sobol IDs,
// so 2D subdivision and retries remain bit-identical to unsplit dispatches.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

enum {
    BsPaceMinDim     = 16u,
    BsPaceMinTilePx  = BsPaceMinDim * BsPaceMinDim,
    BsPaceSoftMinHw  = 16384u,
    BsPaceSoftMinSw  = 4096u,
    BsPaceMaxRetries = 64u,
    BsPaceStackCap   = 128u,
    BsPaceSlowUs     = 2000u,
    BsPaceRetryUs    = 5000u,
};

typedef struct {
    uint32_t x, y, w, h;
} BsStripRect;

typedef struct {
    uint64_t geomGen;
    uint32_t count, spp, bounces;
    bool volume;
} BsStripPaceKey;

typedef struct {
    bool valid;
    BsStripPaceKey key;
    uint64_t maxPx;
} BsStripPaceMemo;

static BsStripPaceMemo g_stripPaceMemo;

static inline bool bs_strip_pace_key_eq(const BsStripPaceKey *a, const BsStripPaceKey *b) {
    return a->geomGen == b->geomGen && a->count == b->count &&
           a->spp == b->spp && a->bounces == b->bounces && a->volume == b->volume;
}

static inline uint64_t bs_strip_pace_lookup(const BsStripPaceKey *key) {
    if (!key || !g_stripPaceMemo.valid) return 0ull;
    return bs_strip_pace_key_eq(&g_stripPaceMemo.key, key) ? g_stripPaceMemo.maxPx : 0ull;
}

static inline void bs_strip_pace_record(const BsStripPaceKey *key, uint64_t maxPx) {
    if (!key || maxPx == 0ull) return;
    if (maxPx < BsPaceMinTilePx) maxPx = BsPaceMinTilePx;
    if (g_stripPaceMemo.valid && bs_strip_pace_key_eq(&g_stripPaceMemo.key, key)) {
        if (maxPx < g_stripPaceMemo.maxPx) g_stripPaceMemo.maxPx = maxPx;
    } else {
        g_stripPaceMemo = (BsStripPaceMemo){ .valid = true, .key = *key, .maxPx = maxPx };
    }
}

// Tighten the initial ray-segment budget when alpha_map cutout instances are
// present (they force non-opaque candidate evaluation). Normal scenes
// (alphaCount == 0) and light Apple9+ scenes (< 64) keep their full budget.
static inline uint64_t bs_strip_alpha_budget(uint64_t budget, bool hardwareRT, uint32_t alphaCount) {
    if (alphaCount == 0u) return budget;
    uint64_t cap = budget;
    if (!hardwareRT) {
        if (alphaCount >= 1024u) cap = 64u << 10;
        else if (alphaCount >= 256u) cap = 128u << 10;
        else if (alphaCount >= 64u) cap = 256u << 10;
        else cap = 512u << 10;
    } else if (alphaCount >= 1024u) {
        cap = 1u << 20;
    } else if (alphaCount >= 256u) {
        cap = 4u << 20;
    } else if (alphaCount >= 64u) {
        cap = 16u << 20;
    }
    return cap < budget ? cap : budget;
}

// Keep full-width 8-row-aligned strips when at least 8 rows fit. Below that,
// choose compact 2D tiles with 16-px-aligned widths so 8x4 / 16x8 / 32x2
// threadgroups stay occupied and multi-lane cohorts (lanes 2..16, rounded to
// 32 threads) never spill into an adjacent column tile.
static inline void bs_strip_shape_2d(uint64_t pixels, uint32_t gw, uint32_t gh,
                                     uint32_t *outCols, uint32_t *outRows) {
    if (gw == 0u) gw = 1u;
    if (gh == 0u) gh = 1u;
    if (pixels >= (uint64_t)gw * 8ull) {
        uint32_t rows = (uint32_t)(pixels / gw);
        if (rows >= 8u) rows &= ~7u;
        *outCols = gw;
        *outRows = rows > 0u ? rows : 1u;
        return;
    }
    const uint32_t rows = (gh >= 16u && pixels >= 256ull && pixels < 1024ull) ? 16u
                        : (gh >= 8u ? 8u : gh);
    const uint64_t cols = pixels / rows;
    if (cols >= gw) {
        const uint32_t r = (uint32_t)(pixels / gw);
        *outCols = gw;
        *outRows = r > 0u ? r : 1u;
        return;
    }
    uint32_t c = (uint32_t)cols & ~15u;
    if (c < BsPaceMinDim) c = BsPaceMinDim;
    *outCols = c < gw ? c : gw;
    *outRows = rows;
}

static inline bool bs_strip_can_split(BsStripRect r) {
    return r.w > BsPaceMinDim || r.h > BsPaceMinDim;
}

// Halve along the longer axis. Interior horizontal splits stay 16-px-aligned so
// (span * lanes) is always a multiple of 32 for lanes in {2, 4, 8, 16}.
static inline bool bs_strip_split(BsStripRect r, BsStripRect *a, BsStripRect *b) {
    if (!bs_strip_can_split(r)) return false;
    if (r.w >= r.h && r.w > BsPaceMinDim) {
        uint32_t left = (r.w / 2u) & ~15u;
        if (left < BsPaceMinDim) left = BsPaceMinDim;
        if (left >= r.w) left = r.w - 1u;
        *a = (BsStripRect){ r.x, r.y, left, r.h };
        *b = (BsStripRect){ r.x + left, r.y, r.w - left, r.h };
        return true;
    }
    uint32_t top = r.h / 2u;
    if (top >= 8u) top &= ~7u;
    if (top == 0u) top = 1u;
    *a = (BsStripRect){ r.x, r.y, r.w, top };
    *b = (BsStripRect){ r.x, r.y + top, r.w, r.h - top };
    return true;
}

static inline bool bs_strip_text_is_interactivity(const char *s) {
    if (!s || !s[0]) return false;
    return strcasestr(s, "Impacting Interactivity") != NULL ||
           strcasestr(s, "ImpactingInteractivity") != NULL;
}

// True only for transient GPU watchdog/interactivity preemptions. Never retry
// memory faults, invalid resources, revoked access, OOM, or stack overflows.
static inline bool bs_strip_error_is_preemption(NSError *err) {
    for (int depth = 0; err && depth < 4; ++depth) {
        NSString *dom = err.domain;
        const NSInteger code = err.code;
        if ([dom isEqualToString:MTLCommandBufferErrorDomain]) {
            if (code == (NSInteger)MTLCommandBufferErrorTimeout) return true;
            if (code == (NSInteger)MTLCommandBufferErrorPageFault ||
                code == (NSInteger)MTLCommandBufferErrorAccessRevoked ||
                code == (NSInteger)MTLCommandBufferErrorNotPermitted ||
                code == (NSInteger)MTLCommandBufferErrorOutOfMemory ||
                code == (NSInteger)MTLCommandBufferErrorInvalidResource ||
                code == (NSInteger)MTLCommandBufferErrorMemoryless ||
                code == 11 /* MTLCommandBufferErrorDeviceRemoved */ ||
                code == (NSInteger)MTLCommandBufferErrorStackOverflow)
                return false;
            if (bs_strip_text_is_interactivity(err.localizedDescription.UTF8String) ||
                bs_strip_text_is_interactivity(err.localizedFailureReason.UTF8String))
                return true;
        } else if (dom && [dom rangeOfString:@"IOGPU" options:NSCaseInsensitiveSearch].location != NSNotFound) {
            if (bs_strip_text_is_interactivity(err.localizedDescription.UTF8String) ||
                bs_strip_text_is_interactivity(err.localizedFailureReason.UTF8String))
                return true;
        }
        id under = err.userInfo[NSUnderlyingErrorKey];
        err = [under isKindOfClass:[NSError class]] ? (NSError *)under : nil;
    }
    return false;
}

static inline double bs_strip_gpu_ms(id<MTLCommandBuffer> cb) {
    if (!cb) return 0.0;
    const double t0 = cb.GPUStartTime, t1 = cb.GPUEndTime;
    return (t0 > 0.0 && t1 > t0) ? (t1 - t0) * 1000.0 : 0.0;
}

typedef struct {
    uint32_t rx, ry, rw, rh;
    uint32_t curX, curY, bandEndY;
    uint32_t cols, rows, rowCap;
    uint64_t maxPx, softMinPx, lastSlowPx;
    double targetMs, slowMs, maxCbMs, lastSlowMs;
    bool alignGrid, canShrink, throttled, atFloor, simPageFault;
    uint32_t simLeft, retries, shrinks, tiles;
    uint32_t minW, minH;
    uint32_t top;
    BsStripRect stack[BsPaceStackCap];
} BsStripPacer;

static inline void bs_strip_pacer_apply_px(BsStripPacer *p, uint64_t px) {
    if (px < BsPaceMinTilePx) px = BsPaceMinTilePx;
    if (px >= p->maxPx) return;
    p->maxPx = px;
    bs_strip_shape_2d(p->maxPx, p->rw, p->rh, &p->cols, &p->rows);
    if (p->rowCap > 0u && p->rows > p->rowCap) p->rows = p->rowCap;
}

static inline void bs_strip_pacer_init(BsStripPacer *p, uint32_t rx, uint32_t ry,
                                       uint32_t rw, uint32_t rh, uint32_t cols, uint32_t rows,
                                       uint32_t rowCap, bool hardwareRT, uint32_t alphaCount,
                                       bool alignGrid, uint64_t memoPx) {
    *p = (BsStripPacer){
        .rx = rx, .ry = ry, .rw = rw, .rh = rh,
        .curX = rx, .curY = ry, .bandEndY = ry,
        .cols = cols > 0u ? cols : 1u,
        .rows = rows > 0u ? rows : 1u,
        .rowCap = alignGrid ? 0u : rowCap,
        .softMinPx = hardwareRT ? BsPaceSoftMinHw : BsPaceSoftMinSw,
        .targetMs = hardwareRT ? 250.0 : 150.0,
        .slowMs = hardwareRT ? (alphaCount >= 64u ? 250.0 : 500.0) : 200.0,
        .alignGrid = alignGrid,
        .canShrink = !alignGrid,
        .minW = rw, .minH = rh,
    };
    if (p->rowCap > 0u && p->rows > p->rowCap) p->rows = p->rowCap;
    p->maxPx = (uint64_t)p->cols * (uint64_t)p->rows;
    if (p->canShrink && memoPx > 0ull && memoPx < p->maxPx) {
        bs_strip_pacer_apply_px(p, memoPx);
        p->throttled = true;
    }
    const char *maxEnv = getenv("BLOODSHOT_TEST_STRIP_MAX_PX");
    if (p->canShrink && maxEnv && maxEnv[0] != '\0') {
        char *end = NULL;
        unsigned long long v = strtoull(maxEnv, &end, 10);
        if (end && *end == '\0' && v > 0ull) bs_strip_pacer_apply_px(p, (uint64_t)v);
    }
    const char *simEnv = getenv("BLOODSHOT_TEST_STRIP_PREEMPT");
    if (simEnv && simEnv[0] != '\0') {
        if (strcmp(simEnv, "pagefault") == 0) {
            p->simLeft = 1u;
            p->simPageFault = true;
        } else {
            char *end = NULL;
            unsigned long v = strtoul(simEnv, &end, 10);
            if (end && *end == '\0' && v > 0ul) p->simLeft = (uint32_t)(v > 1000ul ? 1000ul : v);
        }
    }
}

static inline NSError *bs_strip_pacer_sim_error(BsStripPacer *p) {
    if (!p || p->simLeft == 0u) return nil;
    --p->simLeft;
    if (p->simPageFault) {
        return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                   code:MTLCommandBufferErrorPageFault
                               userInfo:@{ NSLocalizedDescriptionKey: @"Simulated page fault" }];
    }
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                               code:MTLCommandBufferErrorInternal
                           userInfo:@{ NSLocalizedDescriptionKey:
                               @"Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)" }];
}

static inline bool bs_strip_pacer_has_next(const BsStripPacer *p) {
    return p->top > 0u || p->curY < p->ry + p->rh;
}

static inline BsStripRect bs_strip_pacer_next(BsStripPacer *p) {
    BsStripRect r;
    if (p->top > 0u) {
        r = p->stack[--p->top];
    } else {
        const uint32_t endX = p->rx + p->rw, endY = p->ry + p->rh;
        if (p->curX == p->rx) {
            const uint32_t stepY = p->alignGrid ? (p->rows - (p->curY % p->rows)) : p->rows;
            const uint32_t remY = endY - p->curY;
            p->bandEndY = p->curY + (stepY < remY ? stepY : remY);
        }
        const uint32_t stepX = p->alignGrid ? (p->cols - (p->curX % p->cols)) : p->cols;
        const uint32_t remX = endX - p->curX;
        const uint32_t tw = stepX < remX ? stepX : remX;
        r = (BsStripRect){ p->curX, p->curY, tw, p->bandEndY - p->curY };
        p->curX += tw;
        if (p->curX >= endX) { p->curX = p->rx; p->curY = p->bandEndY; }
    }
    if (p->canShrink) {
        while ((uint64_t)r.w * (uint64_t)r.h > p->maxPx &&
               p->top < BsPaceStackCap && bs_strip_can_split(r)) {
            BsStripRect a, b;
            if (!bs_strip_split(r, &a, &b)) break;
            p->stack[p->top++] = b;
            r = a;
        }
    }
    ++p->tiles;
    if (r.w < p->minW) p->minW = r.w;
    if (r.h < p->minH) p->minH = r.h;
    return r;
}

// Returns true when the completed strip exceeded slowMs and the caller should
// briefly yield to WindowServer and persist p->maxPx. Proactive shrinking stops
// at softMinPx or once a >=40% smaller tile saves <20% GPU time (the single-
// thread latency floor), so heavy scenes do not starve GPU occupancy; actual
// preemptions still subdivide all the way down to 16x16 in requeue_split.
static inline bool bs_strip_pacer_note_ms(BsStripPacer *p, uint64_t donePx, double gpuMs) {
    if (gpuMs > p->maxCbMs) p->maxCbMs = gpuMs;
    if (!p->canShrink || gpuMs <= p->slowMs || donePx == 0ull) return false;
    p->throttled = true;
    if (p->atFloor || p->maxPx <= p->softMinPx) return true;
    if (p->lastSlowPx > 0ull && donePx * 5ull <= p->lastSlowPx * 3ull &&
        gpuMs >= p->lastSlowMs * 0.8) {
        p->atFloor = true;
        return true;
    }
    double scale = p->targetMs / gpuMs;
    if (scale > 0.5) scale = 0.5;
    if (scale < 0.125) scale = 0.125;
    const uint64_t prev = p->maxPx;
    uint64_t next = (uint64_t)((double)donePx * scale);
    if (next < p->softMinPx) next = p->softMinPx;
    bs_strip_pacer_apply_px(p, next);
    if (p->maxPx < prev) {
        ++p->shrinks;
        p->lastSlowPx = donePx;
        p->lastSlowMs = gpuMs;
    }
    return true;
}

// Subdivide a preempted tile and push both halves onto the LIFO stack (left/top
// runs first). Returns false when the tile is already at the minimum size, the
// retry budget is exhausted, or the stack is full.
static inline bool bs_strip_pacer_requeue_split(BsStripPacer *p, BsStripRect r) {
    if (!p->canShrink || p->retries >= BsPaceMaxRetries || p->top + 2u > BsPaceStackCap)
        return false;
    BsStripRect a, b;
    if (!bs_strip_split(r, &a, &b)) return false;
    ++p->retries;
    p->stack[p->top++] = b;
    p->stack[p->top++] = a;
    const uint64_t halfPx = ((uint64_t)r.w * (uint64_t)r.h) / 2ull;
    const uint64_t prev = p->maxPx;
    bs_strip_pacer_apply_px(p, halfPx);
    if (p->maxPx < prev) ++p->shrinks;
    p->throttled = true;
    return true;
}

// Choose wave-0 (sliceCols, sliceRows) so each command buffer stays within
// cbCap ray segments. Column slicing only engages when a single row exceeds
// cbCap (sliceRows == 1), keeping every slice contiguous in the tile's
// row-major adaptive scratch buffers at offset sy * tw + sx.
static inline void bs_adapt_w0_slice(uint32_t tw, uint32_t th, uint64_t pxRays,
                                     uint64_t cbCap, bool splitWaves,
                                     uint32_t *outCols, uint32_t *outRows) {
    uint32_t cols = tw, rows = th;
    const uint64_t maxPx = cbCap / MAX(1ull, pxRays);
    if (splitWaves && (uint64_t)tw * (uint64_t)th > maxPx) {
        if (maxPx >= (uint64_t)tw) {
            rows = (uint32_t)(maxPx / MAX(1u, tw));
            if (rows >= 2u) rows &= ~1u;
        } else {
            rows = 1u;
            cols = maxPx >= 8ull ? (uint32_t)(maxPx & ~7ull) : (uint32_t)MAX(1ull, maxPx);
        }
    }
    *outCols = cols;
    *outRows = rows;
}
