// Included by pathtrace_strips.h. A fixed surface trace can spend its
// command-buffer budget on fewer samples instead of ever smaller grids.
// One tile owns the same FP32 prefix across all passes; only advance it
// after checking the command buffer and its destination receipt.
#pragma once

#include <dlfcn.h>

typedef struct {
    id<MTLBuffer> prefix;
    BsStripRect tile;
    uint32_t start, step, spp, passes;
} BsSamplePass;

// Query the GPU core count for `dev` via public IOKit (already loaded by
// Metal.framework) so dense moving-groom tiles scale with both core count and
// system-level cache capacity without adding a manifest framework dependency.
static uint32_t bs_gpu_core_count(id<MTLDevice> dev) {
    static uint64_t cachedId = 0;
    static uint32_t cachedCores = 0;
    static bool cachedValid = false;
    if (!dev) return 0u;
    const uint64_t regId = dev.registryID;
    if (cachedValid && cachedId == regId) return cachedCores;
    typedef CFMutableDictionaryRef (*MatchIdFn)(uint64_t);
    typedef uint32_t (*GetServiceFn)(uint32_t, CFDictionaryRef);
    typedef CFTypeRef (*CopyPropFn)(uint32_t, CFStringRef, CFAllocatorRef, uint32_t);
    typedef int (*ReleaseFn)(uint32_t);
    // Return 0 when unknown so unrecognized large-SLC GPUs stay on the default schedule.
    uint32_t cores = 0u;
    MatchIdFn matchId = (MatchIdFn)dlsym(RTLD_DEFAULT, "IORegistryEntryIDMatching");
    GetServiceFn getSvc = (GetServiceFn)dlsym(RTLD_DEFAULT, "IOServiceGetMatchingService");
    CopyPropFn copyProp = (CopyPropFn)dlsym(RTLD_DEFAULT, "IORegistryEntryCreateCFProperty");
    ReleaseFn relObj = (ReleaseFn)dlsym(RTLD_DEFAULT, "IOObjectRelease");
    if (matchId && getSvc && copyProp && relObj) {
        CFMutableDictionaryRef dict = matchId(regId);
        if (dict) {
            const uint32_t svc = getSvc(0u, dict);
            if (svc) {
                CFTypeRef val = copyProp(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0u);
                if (val) {
                    int32_t n = 0;
                    if (CFGetTypeID(val) == CFNumberGetTypeID() &&
                        CFNumberGetValue((CFNumberRef)val, kCFNumberSInt32Type, &n) && n > 0)
                        cores = (uint32_t)n;
                    CFRelease(val);
                }
                (void)relObj(svc);
            }
        }
    }
    cachedId = regId;
    cachedCores = cores;
    cachedValid = true;
    return cores;
}

// A dense 2-keyframe moving groom builds a multi-hundred-MiB motion BLAS.
// On smaller-SLC GPUs (<= 24 cores), full-width strips or 256K-pixel
// sample-pass tiles spill the system-level cache; 128x64 tiles keep the active
// BVH slice cache-resident. Larger-SLC GPUs (> 24 cores) and unknown devices
// (0) stay on the existing sample-pass schedule.
static bool bs_groom_motion_tile(id<MTLDevice> dev, uint32_t *outCols, uint32_t *outRows) {
    const uint32_t cores = bs_gpu_core_count(dev);
    if (cores == 0u || cores > 24u) return false;
    *outCols = 128u;
    *outRows = 64u;
    return true;
}

static bool sample_pass_init(BsSamplePass *p, id<MTLDevice> dev, BsStripGrid *g,
                             uint32_t w, uint32_t h, uint32_t spp, uint32_t bounces,
                             bool groom, bool denseMovingGroom, char *err, size_t cap) {
    // Leave software traversal and the dedicated cutout budgets alone.
    if (!g->hardwareRT || g->alphaCount) return true;
    uint32_t tw = 0u, th = 0u;
    if (denseMovingGroom && bs_groom_motion_tile(dev, &tw, &th)) {
        g->cols = MIN(w, tw);
        g->rows = MIN(h, th);
        const uint32_t b = MAX(1u, bounces);
        const uint64_t budgetStep = g->budget / MAX(1ull, (uint64_t)g->cols * g->rows * b);
        const uint32_t step = (uint32_t)MAX(1ull, MIN(32ull, MIN((uint64_t)(512u / b), budgetStep)));
        // At or below one step, run the compact tiles straight through the
        // pipelined strip ring with no prefix buffer or per-pass sync;
        // pathtrace_strips.h still isolates single-tile frames for retry.
        if (spp <= step) return true;
        const NSUInteger n = (NSUInteger)g->cols * g->rows;
        p->prefix = [dev newBufferWithLength:n * AdaptStateBytes options:MTLResourceStorageModePrivate];
        if (!p->prefix) return error(err, cap, "Scene3D sample prefix allocation failed");
        p->step = step;
        p->spp = spp;
        return true;
    }
    const uint32_t step = groom ? 4u : 8u;
    // Keep single-dispatch exposures and already wide strips on the
    // original schedule. Paying for a prefix there can cost more than it
    // saves. Only split below half the scratch pixel cap.
    const uint64_t oldPixels = g->budget / (spp * bounces);
    if (spp <= step || (uint64_t)w * h <= oldPixels || oldPixels >= (128u << 10)) return true;
    const uint64_t budget = groom ? 16u << 20 : 32u << 20;
    // At most 44 MiB of tile-local moments, independent of film size or spp.
    const uint64_t pixels = MIN(256u << 10, budget / (step * bounces));
    bs_strip_shape_2d(pixels, w, h, &g->cols, &g->rows);
    const NSUInteger n = (NSUInteger)g->cols * MIN(h, g->rows);
    p->prefix = [dev newBufferWithLength:n * AdaptStateBytes options:MTLResourceStorageModePrivate];
    if (!p->prefix) return error(err, cap, "Scene3D sample prefix allocation failed");
    p->step = step;
    p->spp = spp;
    return true;
}

static void sample_pass_bind(BsSamplePass *p, id<MTLComputeCommandEncoder> ce, BsStripRect rect) {
    p->tile = rect;
    ++p->passes;
    const uint32_t batch[2] = { p->start, MIN(p->start + p->step, p->spp) };
    [ce setBytes:batch length:sizeof(batch) atIndex:7];
    [ce setBuffer:p->prefix offset:0 atIndex:30];
}

static bool sample_pass_complete(BsSamplePass *p, BsStripPacer *pace, BsStripRect rect, double ms) {
    if (p->prefix) {
        p->start += p->step;
        if (p->start >= p->spp) p->start = 0;
        // Spend fewer samples first. At one sample the spatial pacer still
        // applies to subsequent tiles. Never reshape a live prefix.
        if (ms > pace->slowMs && p->step > 1u) {
            p->step /= 2u;
            pace->maxCbMs = MAX(pace->maxCbMs, ms);
            return true;
        }
    }
    return bs_strip_pacer_note_ms(pace, (uint64_t)rect.w * rect.h, ms);
}