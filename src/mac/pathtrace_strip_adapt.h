// Included by pathtrace_strips.h after g_strips and pathtrace_strip_pace.h.
// Multi-wave adaptive-sampling scratch buffers, wave schedule, and sub-buffer
// command-buffer rolling (with GPU-time tracking for watchdog observability).
#pragma once

static const char kAdaptSharedMsl[] = {
#embed "shaders/pathtrace_adapt_shared.metal.inc"
};
static const char kAdaptStepMsl[] = {
#embed "shaders/pathtrace_adapt_step.metal.inc"
};

static void adapt_release_scratch(void) {
    g_strips.adaptState = g_strips.adaptErr = g_strips.adaptTag = nil;
    g_strips.adaptAlive = g_strips.adaptList = nil;
    g_strips.adaptCap = 0;
}

static bool adapt_ensure(id<MTLDevice> dev, NSUInteger slot, NSUInteger n, char *err, size_t cap) {
    if (g_strips.adaptDev != dev) {
        g_strips.adaptDev = dev;
        g_strips.adaptStepPSO = nil;
        adapt_release_scratch();
        for (NSUInteger i = 0; i < AdaptRing; ++i) g_strips.adaptQueue[i] = nil;
    }
    if (!g_strips.adaptStepPSO) {
        NSString *src = [@[
            @"#include <metal_stdlib>\nusing namespace metal;\n#define BS_ADAPT_STANDALONE 1\n",
            bs_trace_finite_msl(),
            bs_embed_msl(kAdaptSharedMsl, sizeof(kAdaptSharedMsl)),
            bs_embed_msl(kAdaptStepMsl, sizeof(kAdaptStepMsl)),
        ] componentsJoinedByString:@"\n"];
        g_strips.adaptStepPSO = bs_metal_compile_pipeline(src, @"adapt_step", err, cap);
        if (!g_strips.adaptStepPSO) return false;
        if (g_strips.adaptStepPSO.threadExecutionWidth != 32)
            return error(err, cap, "Scene3D adaptive compaction requires 32-wide SIMD groups");
    }
    if (!g_strips.adaptQueue[slot]) {
        g_strips.adaptQueue[slot] = [dev newBufferWithLength:AdaptMaxWaves * 16u options:MTLResourceStorageModeShared];
        if (!g_strips.adaptQueue[slot]) return error(err, cap, "Scene3D adaptive queue allocation failed");
    }
    NSUInteger need = MAX((NSUInteger)1, n);
    if (g_strips.adaptCap < need) {
        adapt_release_scratch();
        const MTLResourceOptions priv = MTLResourceStorageModePrivate;
        g_strips.adaptState = [dev newBufferWithLength:need * AdaptStateBytes options:priv];
        g_strips.adaptErr = [dev newBufferWithLength:need * sizeof(float) options:priv];
        g_strips.adaptTag = [dev newBufferWithLength:need * sizeof(uint32_t) options:priv];
        g_strips.adaptAlive = [dev newBufferWithLength:need * sizeof(uint8_t) options:priv];
        g_strips.adaptList = [dev newBufferWithLength:2u * need * sizeof(simd_uint2) options:priv];
        if (!g_strips.adaptState || !g_strips.adaptErr || !g_strips.adaptTag ||
            !g_strips.adaptAlive || !g_strips.adaptList) {
            adapt_release_scratch();
            return error(err, cap, "Scene3D adaptive state buffer allocation failed");
        }
        g_strips.adaptCap = need;
    }
    return true;
}

static uint32_t adapt_build_waves(uint32_t spp, uint32_t minSpp, uint32_t *starts, uint32_t *ends) {
    // Default Trace3D.min_spp (8) leaves only 4 samples in the half-buffer.
    // Floor default (<= 8) budgets to max(16, ceil(sqrt(spp))) while keeping
    // explicit higher min_spp values rounded up to a 16-sample boundary.
    uint32_t autoMin = (uint32_t)ceilf(sqrtf((float)spp));
    if (autoMin < 16u) autoMin = 16u;
    uint32_t effMin = minSpp <= 8u ? autoMin : minSpp;
    uint32_t w0 = (effMin + 15u) & ~15u;
    if (w0 > spp) w0 = spp;
    uint32_t n = 0, cur = 0, next = w0;
    while (cur < spp && n < AdaptMaxWaves) {
        starts[n] = cur;
        ends[n] = next;
        ++n;
        cur = next;
        uint32_t step = cur < 16u ? 8u : cur < 64u ? 16u : cur < 128u ? 32u : cur < 256u ? 64u : cur < 512u ? 128u : 256u;
        next = cur + step;
        if (next > spp || n + 1u == AdaptMaxWaves) next = spp;
    }
    return n;
}

static void adapt_tally_slot(NSUInteger slot, NSUInteger tileN, uint32_t nw,
                             const uint32_t *ws, const uint32_t *we,
                             uint64_t *wavePx, uint64_t *totSamples) {
    const uint32_t *q = (const uint32_t *)g_strips.adaptQueue[slot].contents;
    wavePx[0] += tileN;
    *totSamples += (uint64_t)tileN * (we[0] - ws[0]);
    for (uint32_t k = 1u; k < nw; ++k) {
        uint32_t cnt = q[k * 4u + 3u];
        wavePx[k] += cnt;
        *totSamples += (uint64_t)cnt * (we[k] - ws[k]);
    }
}

static void bind_adapt_buffers(id<MTLComputeCommandEncoder> ce, NSUInteger slot, NSUInteger elemOff) {
    [ce setBuffer:g_strips.adaptQueue[slot] offset:0 atIndex:16];
    [ce setBuffer:g_strips.adaptList offset:0 atIndex:17];
    [ce setBuffer:g_strips.adaptState offset:elemOff * AdaptStateBytes atIndex:25];
    [ce setBuffer:g_strips.adaptErr offset:elemOff * sizeof(float) atIndex:26];
    [ce setBuffer:g_strips.adaptTag offset:elemOff * sizeof(uint32_t) atIndex:27];
    [ce setBuffer:g_strips.adaptAlive offset:elemOff * sizeof(uint8_t) atIndex:29];
}

static inline bool adapt_wait_sub(id<MTLCommandBuffer> cb, double *maxCbMs, char *err, size_t cap) {
    if (!bs_metal_wait(cb, "Scene3D adaptive slice", err, cap)) return false;
    if (maxCbMs) *maxCbMs = MAX(*maxCbMs, bs_strip_gpu_ms(cb));
    return true;
}

// Commit an intermediate adaptive slice/wave command buffer with at most one prior
// sub-buffer in flight so the GPU stays busy while every buffer is error-checked.
static id<MTLCommandBuffer> adapt_roll_cb(id<MTLCommandBuffer> cb, id<MTLCommandBuffer> __strong *prev,
                                          bool syncStrips, double *maxCbMs, char *err, size_t cap) {
    [cb commit];
    id<MTLCommandBuffer> waitCb = *prev;
    *prev = cb;
    if (waitCb && !adapt_wait_sub(waitCb, maxCbMs, err, cap)) return nil;
    if (syncStrips) {
        *prev = nil;
        if (!adapt_wait_sub(cb, maxCbMs, err, cap)) return nil;
    }
    id<MTLCommandBuffer> next = [bs_metal_queue() commandBuffer];
    if (!next) bs_err_set(err, cap, "Scene3D strip command buffer unavailable");
    return next;
}

// Bound each indirect tail-wave command buffer to a 4-sample-aligned sub-batch
// so worst-case (all-alive) waves stay under the per-CB ray budget while keeping
// the 4-lane ordered FP32 reduction bit-identical.
static inline uint32_t adapt_tail_step(uint32_t waveLen, uint64_t tilePx, uint64_t bounces,
                                       uint64_t cbCap, bool splitWaves) {
    const uint64_t pxBounces = MAX(1ull, tilePx * bounces);
    if (!splitWaves || pxBounces * waveLen <= cbCap) return waveLen;
    return (uint32_t)MAX(4ull, (cbCap / pxBounces) & ~3ull);
}
