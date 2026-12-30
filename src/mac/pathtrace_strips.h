// Included by pathtrace_exec_mac.m. Oversized path grids span command buffers;
// a completed buffer and a frame hash cannot establish that its last rows
// were written. Bracket each dispatch (tiled or single-dispatch) with four
// negative RGBA16F corner marks in the actual destination. Read them back
// before a filter can cover up a missed dispatch. An all-black or unchanged shot is valid.
#pragma once

#include <time.h>
#include "../gpu/pathtrace_overrides.h"
#include "pathtrace_strip_pace.h"

enum { StampStride = 256, StampCols = 16, StampRows = 3, StampMax = StampCols * StampRows, StripRing = 3, SingleSlots = 2 };
enum { AdaptRing = 2, AdaptMaxWaves = 16, AdaptStateBytes = 176, AdaptMaxPixels = 524288, AdaptCbRays = 12u << 20 };
enum { MaxHwStripPixels = 4u << 20, HeavyStripPixels = 2u << 20 };
typedef struct {
    uint32_t tileW, tileH, waveStart, waveEnd;
    uint32_t inQ, outQ, inOff, outOff;
    uint32_t outFlags, pad0;
    float exposure, fireflyLimit, adaptiveError, pad1, pad2, pad3;
} BsAdaptParams;
static_assert(sizeof(BsAdaptParams) == 64);

typedef struct {
    id<MTLBuffer> stamp;
    bool pending[SingleSlots];
    MTLRegion pendingTile[SingleSlots];
    id<MTLDevice> edgesDev;
    id<MTLBuffer> edges[StripRing];
    id<MTLDevice> adaptDev;
    id<MTLComputePipelineState> adaptStepPSO;
    // One tracked private scratch set serves sequential strips on bs_metal_queue();
    // only the tiny CPU-visible indirect/counter queues are ringed per in-flight strip.
    id<MTLBuffer> adaptState, adaptErr, adaptTag, adaptAlive, adaptList;
    id<MTLBuffer> adaptQueue[AdaptRing];
    NSUInteger adaptCap;
} BsStripState;
static BsStripState g_strips;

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

#include "pathtrace_strip_receipt.h"

static uint32_t strip_count_alpha(const BsTrace *frame) {
    if (!frame || !frame->objects || frame->count == 0u) return 0u;
    const BsObject *list = (const BsObject *)frame->objects.contents;
    uint32_t n = 0u;
    for (NSUInteger i = 0; i < frame->count; ++i) {
        const BsObject *m = list + i;
        if (m->finish.w == BS_DRAW_LENS || m->finish.w == BS_DRAW_CRYO || m->finish.w == BS_DRAW_FOG)
            continue;
        if (bs_alpha_binding(m) != 0.f) ++n;
    }
    return n;
}

static void strip_drain_wait(id<MTLCommandBuffer> __strong *ringCb, NSUInteger head,
                             NSUInteger pending, NSUInteger depth, char *err, size_t cap) {
    for (NSUInteger k=0;k<pending;++k) {
        NSUInteger s=(head+k)%depth;
        id<MTLCommandBuffer> cb = ringCb[s];
        ringCb[s]=nil;
        if (!cb) continue;
        const bool needErr = err && cap > 0u && err[0] == '\0';
        (void)bs_metal_wait(cb, "Scene3D tiled dispatch", needErr ? err : NULL, needErr ? cap : 0u);
    }
}

typedef struct {
    uint32_t cols, rows, numWaves, alphaCount;
    uint64_t budget;
    bool hardwareRT, adaptWave;
    uint32_t waveStart[AdaptMaxWaves], waveEnd[AdaptMaxWaves];
} BsStripGrid;

static BsStripGrid trace_strip_dims(id<MTLDevice> dev, const BsTrace *frame, bool volume,
                                    unsigned lanes, uint32_t rw, uint32_t fullW) {
    const float *c = frame->camera;
    BsStripGrid g = {0};
    uint64_t rays = volume ? (uint64_t)c[BS_CAM_AIR_STEPS] * MAX(1u,(uint32_t)c[BS_CAM_GPU_LIGHT_COUNT])
                           : (uint64_t)MAX(c[BS_CAM_SPP],c[BS_CAM_EDGE_BUDGET]) * (uint32_t)c[BS_CAM_BOUNCES];
    g.hardwareRT = [dev supportsFamily:MTLGPUFamilyApple9];
    // On software traversal the orbital edge costs at least 64 samples per pixel,
    // plus shadow queries for the star and optional second disk. Never drop a sample.
    if (!g.hardwareRT && !volume && !c[BS_CAM_HISTORY_COUNT] && c[BS_CAM_GPU_OCCULTER_AA]>0)
        rays = MAX(64ull,rays) * (c[BS_CAM_GPU_SUN_INDEX]>0 ? 3u : 2u);
    g.adaptWave = !volume && lanes == 4u && c[BS_CAM_HISTORY_COUNT] == 0 &&
                  c[BS_CAM_ADAPTIVE_ERROR] > 0 && c[BS_CAM_MIN_SPP] < c[BS_CAM_SPP];
    // Keep 128M for volume (no MaxHwStripPixels cap) and multi-wave adaptive (3x3
    // window clamps to strip tiles); restore 512M on fixed/scalar paths for high-spp occupancy.
    const uint64_t hwBudget = (!volume && !g.adaptWave) ? (512u << 20) : (128u << 20);
    g.budget = g.hardwareRT ? hwBudget : (frame->deforming ? 256u << 10 : 2u << 20);
    if (!g.hardwareRT && (c[BS_CAM_AIR_BOX_ENABLED]>0 || frame->plume)) g.budget=MIN(g.budget,512u<<10);
    if (frame->groomIndices) g.budget=g.hardwareRT ? 4u<<20 : 64u<<10;
    g.alphaCount = volume ? 0u : strip_count_alpha(frame);
    g.budget = bs_strip_alpha_budget(g.budget, g.hardwareRT, g.alphaCount);
    if (g.adaptWave)
        g.numWaves = adapt_build_waves((uint32_t)c[BS_CAM_SPP], (uint32_t)c[BS_CAM_MIN_SPP], g.waveStart, g.waveEnd);
    uint64_t pixels = MAX(1ull, g.budget / MAX(rays, 1ull));
    if (!volume && g.hardwareRT && pixels > MaxHwStripPixels) pixels = MaxHwStripPixels;
    if (g.adaptWave && g.numWaves > 1u && pixels > AdaptMaxPixels) pixels = AdaptMaxPixels;
    if (frame->viewerBatch && viewerInterruptible) pixels = MIN(pixels, 256u << 10);
    const bool alignGrid = g.adaptWave && g.numWaves > 1u;
    const uint32_t gw = alignGrid ? fullW : rw;
    if (alignGrid) {
        g.cols = pixels >= gw ? gw : ((uint32_t)MAX(32ull, pixels) & ~31u);
        g.rows = (uint32_t)MAX(1ull, pixels / MAX(1u, gw));
        if (g.rows >= 8u) g.rows &= ~7u;
    } else {
        bs_strip_shape_2d(pixels, gw, 16u, &g.cols, &g.rows);
    }
    return g;
}

#include "pathtrace_sample_pass.h"

static id<MTLComputeCommandEncoder> open_trace_encoder(
    id<MTLCommandBuffer> cb, const char *what, id<MTLComputePipelineState> pipeline,
    BsTraceProgram *program, Accel tree, BsTrace *frame, const BsTraceExtra *traceExtra,
    id<MTLTexture> dst, id<MTLTexture> backdrop, bool volume, bool firstTile,
    simd_uint2 start, simd_uint2 origin, simd_uint2 full, char *err, size_t cap) {
    const float *c = frame->camera;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, what, err, cap);
    if (!ce) return nil;
    [ce setComputePipelineState:pipeline];
    if (!volume) {
        if (program.order) [ce setIntersectionFunctionTable:program.order atBufferIndex:14];
        if (frame->spheres.totalCount > 0u) bs_trace_spheres_bind(ce, frame, program);
    }
    bind_scene(cb, ce, tree, frame);
    if (volume) {
        [ce setBytes:&start length:sizeof(start) atIndex:8];
        [ce setBytes:traceExtra length:sizeof(*traceExtra) atIndex:13];
        [ce setBytes:&frame->localLight length:sizeof(frame->localLight) atIndex:15];
        [ce setTexture:guide atIndex:0];
        [ce setTexture:dst atIndex:1];
        return ce;
    }
    simd_uint2 tg[3] = { start, origin, full };
    [ce setBytes:tg length:sizeof(tg) atIndex:8];
    [ce setTexture:dst atIndex:0];
    if (!program.surfaceOnly) bs_fire_bind(ce, frame);
    if (frame->aovMask & BsAovMedia) bs_trace_aov_bind(ce, frame->aovMask, 28);
    if (frame->aovMask & BsAovLightGroups) bs_trace_aov_bind_groups(ce, frame->aovMask, 32);
    [ce setBytes:traceExtra length:sizeof(*traceExtra) atIndex:13];
    [ce setBytes:&frame->localLight length:sizeof(frame->localLight) atIndex:15];
    [ce setTexture:guide atIndex:1];
    [ce setTexture:albedo atIndex:2];
    if (frame->primary) [ce setTexture:frame->primary atIndex:16];
    if (c[BS_CAM_PHOTONS] > 0 || (frame->control & BsControlGeneric)) {
        id<MTLBuffer> ch = c[BS_CAM_PHOTONS] > 0 ? bs_photon_hash_buffer() : nil;
        if (ch) [ce setBuffer:ch offset:0 atIndex:10];
        else { const simd_uint4 empty = {0}; [ce setBytes:&empty length:sizeof(empty) atIndex:10]; }
    }
    if (c[BS_CAM_PROBE_ITERS] > 0) [ce setBuffer:probes[(unsigned)c[BS_CAM_PROBE_ITERS]%2] offset:0 atIndex:11];
    else if (frame->control & BsControlGeneric) {
        const simd_float4 black[8] = {};
        [ce setBytes:black length:sizeof(black) atIndex:11];
    }
    if (c[BS_CAM_DI_CANDIDATES] > 0) {
        [ce setTexture:reservoirs atIndex:7];
        [ce setTexture:diGuide atIndex:8];
    }
    if (c[BS_CAM_DENOISE_PASSES] > 0) {
        [ce setTexture:glossy[0] atIndex:4];
        [ce setTexture:features.idPair atIndex:10];
        [ce setTexture:features.hitDistance atIndex:15];
        if (frame->studioMIS) [ce setTexture:features.specularAlbedo atIndex:17];
    } else if (frame->aovMask & BsAovDefault) {
        [ce setTexture:nil atIndex:4]; [ce setTexture:nil atIndex:5];
        [ce setTexture:features.idPair atIndex:10];
        [ce setTexture:nil atIndex:15]; [ce setTexture:nil atIndex:17];
    }
    if (c[BS_CAM_HISTORY_COUNT] > 0) [ce setTexture:features.localPoint atIndex:9];
    if (c[BS_CAM_DENOISE_PASSES] > 0 && (c[BS_CAM_SPLIT_GLASS] > 0 || c[BS_CAM_GPU_SUN_INDEX] > 0))
        [ce setTexture:glints atIndex:5];
    // The crop blit clears the backing buffer. Declare the same resource
    // on its first texture writer so Metal can order the two encoders.
    if (firstTile) {
        if (dst.buffer) [ce useResource:dst.buffer usage:MTLResourceUsageWrite];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    }
    [ce setTexture:backdrop atIndex:3];
    return ce;
}

static void bind_adapt_buffers(id<MTLComputeCommandEncoder> ce, NSUInteger slot, NSUInteger elemOff) {
    [ce setBuffer:g_strips.adaptQueue[slot] offset:0 atIndex:16];
    [ce setBuffer:g_strips.adaptList offset:0 atIndex:17];
    [ce setBuffer:g_strips.adaptState offset:elemOff * AdaptStateBytes atIndex:25];
    [ce setBuffer:g_strips.adaptErr offset:elemOff * sizeof(float) atIndex:26];
    [ce setBuffer:g_strips.adaptTag offset:elemOff * sizeof(uint32_t) atIndex:27];
    [ce setBuffer:g_strips.adaptAlive offset:elemOff * sizeof(uint8_t) atIndex:29];
}

// Commit an intermediate adaptive slice/wave command buffer with at most one prior
// sub-buffer in flight so the GPU stays busy while every buffer is error-checked.
static id<MTLCommandBuffer> adapt_roll_cb(id<MTLCommandBuffer> cb, id<MTLCommandBuffer> __strong *prev,
                                          bool syncStrips, char *err, size_t cap) {
    [cb commit];
    id<MTLCommandBuffer> waitCb = *prev;
    *prev = cb;
    if (waitCb && !bs_metal_wait(waitCb, "Scene3D adaptive slice", err, cap)) return nil;
    if (syncStrips) {
        *prev = nil;
        if (!bs_metal_wait(cb, "Scene3D adaptive slice", err, cap)) return nil;
    }
    id<MTLCommandBuffer> next = [bs_metal_queue() commandBuffer];
    if (!next) bs_err_set(err, cap, "Scene3D strip command buffer unavailable");
    return next;
}

// Keep long BVH traversals below the interactive GPU watchdog. Initial tiles
// are bounded by potential ray segments (tightened for alpha_map cutouts);
// non-adaptive strips also shrink into 2D tiles when measured GPU time runs
// slow and subdivide-and-retry on transient preemption. Only the grid origin
// changes between strips; absolute Sobol pixel IDs span the whole exposure.
static id<MTLCommandBuffer> trace_strips_at(id<MTLCommandBuffer> cb, Accel tree, BsTrace *frame,
                                           id<MTLTexture> dst, id<MTLTexture> backdrop, bool volume,
                                           BsTraceRegion roi, simd_uint2 origin, simd_uint2 full,
                                           char *err, size_t cap) {
    const float *c = frame->camera;
    unsigned moving = bs_traversal(frame);
    BsTraceProgram *program=volume ? nil : bs_trace_pipeline(frame,err,cap);
    id<MTLComputePipelineState> pipeline=volume ? march[moving] : program.state;
    if (!pipeline) return nil;
    unsigned lanes=volume ? 1 : bs_trace_lanes(frame);
    const char *what = volume ? "Scene3D single scatter" : "Scene3D paths";
    const uint32_t w = full.x, h = full.y;
    const uint32_t maxX = (uint32_t)MIN((uint64_t)w, (uint64_t)origin.x + dst.width);
    const uint32_t maxY = (uint32_t)MIN((uint64_t)h, (uint64_t)origin.y + dst.height);
    uint32_t rx = origin.x, ry = origin.y, rw = maxX - origin.x, rh = maxY - origin.y;
    const bool isAdaptWave = !volume && lanes == 4u && c[BS_CAM_HISTORY_COUNT] == 0 &&
                             c[BS_CAM_ADAPTIVE_ERROR] > 0 && c[BS_CAM_MIN_SPP] < c[BS_CAM_SPP];
    if (roi.w > 0u && roi.h > 0u && roi.x >= origin.x && roi.y >= origin.y && roi.x < maxX && roi.y < maxY) {
        rx = roi.x; ry = roi.y;
        rw = MIN(roi.w, maxX - rx); rh = MIN(roi.h, maxY - ry);
        // Multi-lane non-adaptive dispatches round thread width up to 32; align rw so
        // trailing lanes stay inside tile.size.width (and the refine queue capacity).
        if (!volume && !isAdaptWave && lanes > 1u && lanes <= 32u) {
            const uint32_t align = 32u / lanes;
            rw = MIN((rw + align - 1u) & ~(align - 1u), maxX - rx);
        }
    }
    const bool cropped = rx > 0u || ry > 0u || rw < w || rh < h;
    BsStripGrid sg = trace_strip_dims(cb.device, frame, volume, lanes, rw, w);
    BsSamplePass pass = {};
    if (program.flatLoop && !sample_pass_init(&pass, cb.device, &sg, rw, rh, (uint32_t)c[BS_CAM_SPP],
            (uint32_t)c[BS_CAM_BOUNCES], frame->groomIndices != nil, err, cap)) return nil;
    const bool adaptWave = sg.adaptWave;
    const uint32_t numWaves = sg.numWaves;
    const uint32_t *waveStart = sg.waveStart, *waveEnd = sg.waveEnd;
    const uint64_t adaptCbCap = sg.hardwareRT ? MIN(sg.budget, (uint64_t)AdaptCbRays) : sg.budget;
    const bool interruptible = frame->viewerBatch && viewerInterruptible;
    if (!volume && !adaptWave && g_strips.adaptCap > 0) adapt_release_scratch();
    // Multi-wave adapt_step clamps its 3x3 window to each tile; align crop splits to (0, 0).
    const bool alignGrid = adaptWave && numWaves > 1u;
    uint32_t rowCap = 0u;
    const char *bandEnv = (!volume && !alignGrid) ? getenv("BLOODSHOT_TRACE_BAND_ROWS") : NULL;
    if (bandEnv && bandEnv[0] != '\0' &&
        !bs_trace_parse_u32_env("BLOODSHOT_TRACE_BAND_ROWS", bandEnv, 2, 16384, &rowCap, err, cap))
        return nil;
    const BsStripPaceKey paceKey = {
        geomGen, (uint32_t)frame->count, (uint32_t)c[BS_CAM_SPP], (uint32_t)c[BS_CAM_BOUNCES], volume
    };
    BsStripPacer pacer;
    bs_strip_pacer_init(&pacer, rx, ry, rw, rh, sg.cols, sg.rows, rowCap, sg.hardwareRT,
                        sg.alphaCount, alignGrid, alignGrid ? 0ull : bs_strip_pace_lookup(&paceKey));
    const char *syncEnv = getenv("BLOODSHOT_SYNC_STRIPS");
    const bool syncStrips = syncEnv && syncEnv[0]!='\0' && strcmp(syncEnv,"0")!=0;
    const bool canRetry = !frame->viewerBatch && !adaptWave;
    const bool isolateCb = canRetry && (syncStrips || sg.alphaCount >= 64u ||
                           (!sg.hardwareRT && sg.alphaCount > 0u) || pacer.simLeft > 0u);
    const bool tiled = pass.prefix || (alignGrid ? sg.cols - (rx % sg.cols) : pacer.cols) < rw ||
                       (alignGrid ? sg.rows - (ry % sg.rows) : pacer.rows) < rh || isolateCb;
    auto traceExtra = frame->extra;
    static_assert(sizeof(traceExtra) == 128, "TraceExtra ABI");
    float filterGlossy = frame->extra.fog2.z;
    if (!volume && !bs_trace_filter_glossy_env(&filterGlossy, err, cap)) return nil;
    traceExtra.fog2.z = filterGlossy;
    const bool gpuInfo = !volume && getenv("BLOODSHOT_GPU_INFO") != NULL;
    struct timespec infoT0 = {0}, infoT1 = {0};
    if (gpuInfo) {
        static __weak id<MTLComputePipelineState> lastLoggedPso;
        if (pipeline && pipeline != lastLoggedPso) {
            lastLoggedPso = pipeline;
            fprintf(stderr, "trace: pso max_threads=%lu simd_width=%lu tg_mem=%lu tier=%s flat=%d\n",
                    (unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
                    (unsigned long)pipeline.threadExecutionWidth,
                    (unsigned long)pipeline.staticThreadgroupMemoryLength,
                    program.surfaceOnly ? "surface" : "full",
                    program.flatLoop ? 1 : 0);
        }
        clock_gettime(CLOCK_MONOTONIC, &infoT0);
    }
    uint64_t adaptWavePx[AdaptMaxWaves] = {}, adaptTotSamples = 0;
    const NSUInteger singleIdx = volume ? 1u : 0u;
    // A failed pass can leave a partial prefix. Keep just one in flight
    // so retry can replay both spatial children from sample zero.
    NSUInteger depth = syncStrips || pass.prefix ? 1 : StripRing;
    if (interruptible) depth = MIN(depth, 2u);
    if (adaptWave && depth > AdaptRing) depth = AdaptRing;
    if (tiled && (uint64_t)pacer.cols * (uint64_t)pacer.rows >= HeavyStripPixels) depth = MIN(depth, 2u);
    // Finish prior setup work (TLAS, halo restore, crop clear) before any
    // retryable trace tile so a preempted tile CB can be re-run cleanly.
    if (tiled && canRetry && cb) {
        if (!bs_metal_finish(cb, "Scene3D setup", err, cap)) return nil;
        cb = nil;
    }
    id<MTLCommandBuffer> ringCb[StripRing] = {}, prevSubCb = nil;
    MTLRegion ringTile[StripRing] = {};
    BsStripRect ringRect[StripRing] = {};
    NSUInteger head = 0, pending = 0;
    bool didSplitAdapt = false;
    while (true) {
        const bool hasMore = pass.start || bs_strip_pacer_has_next(&pacer);
        const NSUInteger maxFlight = pacer.throttled ? 1u : depth;
        if (tiled && pending > 0 && (!hasMore || pending >= maxFlight)) {
            id<MTLCommandBuffer> doneCb = ringCb[head];
            MTLRegion doneTile = ringTile[head];
            BsStripRect doneRect = ringRect[head];
            NSUInteger doneSlot = head;
            ringCb[head] = nil;
            head = (head + 1u) % depth;
            --pending;
            bool preempted = false;
            double gpuMs = 0.0;
            if (!strip_verify_paced(doneCb, doneTile, doneSlot, &pacer, &preempted, &gpuMs, err, cap)) {
                if (!preempted || !canRetry) goto fail;
                BsStripRect failed[StripRing] = { doneRect };
                NSUInteger nFailed = 1u;
                while (pending > 0) {
                    id<MTLCommandBuffer> oCb = ringCb[head];
                    MTLRegion oTile = ringTile[head];
                    BsStripRect oRect = ringRect[head];
                    NSUInteger oSlot = head;
                    ringCb[head] = nil;
                    head = (head + 1u) % depth;
                    --pending;
                    bool oPre = false;
                    char oErr[256] = "";
                    if (!strip_verify_paced(oCb, oTile, oSlot, &pacer, &oPre, NULL, oErr, sizeof(oErr))) {
                        if (!oPre) { bs_err_set(err, cap, oErr); goto fail; }
                        failed[nFailed++] = oRect;
                    }
                }
                pass.start = 0;
                head = 0u;
                for (NSUInteger fi = nFailed; fi > 0u; --fi)
                    if (!bs_strip_pacer_requeue_split(&pacer, failed[fi - 1u])) goto fail;
                if (err && cap > 0u) err[0] = '\0';
                bs_strip_pace_record(&paceKey, pacer.maxPx);
                usleep(BsPaceRetryUs);
                continue;
            }
            if (sample_pass_complete(&pass, &pacer, doneRect, gpuMs)) {
                bs_strip_pace_record(&paceKey, pacer.maxPx);
                usleep(BsPaceSlowUs);
            }
            if (adaptWave && gpuInfo)
                adapt_tally_slot(doneSlot, doneTile.size.width * doneTile.size.height, numWaves, waveStart, waveEnd,
                    adaptWavePx, &adaptTotSamples);
            continue;
        }
        if (!hasMore) break;
        const BsStripRect rect = pass.start ? pass.tile : bs_strip_pacer_next(&pacer);
        const uint32_t x = rect.x, y = rect.y, nx = rect.x + rect.w, ny = rect.y + rect.h;
        if (interruptible && tiled && !cb) {
            struct pollfd input = { .fd = 0, .events = POLLIN };
            if (poll(&input, 1, 0) > 0 && (input.revents & POLLIN)) {
                viewerCancelled = true;
                bs_err_set(err, cap, "viewer exposure interrupted");
                goto fail;
            }
        }
        if (!cb) {
            cb = [bs_metal_queue() commandBuffer];
            if (!cb) { bs_err_set(err,cap,"Scene3D strip command buffer unavailable"); goto fail; }
        }
        const NSUInteger slot = (head+pending)%depth;
        const NSUInteger markSlot = tiled ? slot : (StripRing + singleIdx);
        MTLRegion tile = MTLRegionMake2D(x-origin.x,y-origin.y,nx-x,ny-y);
        if (!strip_mark(cb,dst,tile,markSlot,false,err,cap)) goto fail;
        id<MTLComputeCommandEncoder> ce = open_trace_encoder(
            cb, what, pipeline, program, tree, frame, &traceExtra, dst, backdrop,
            volume, x == rx && y == ry, simd_make_uint2(x, y), origin, full, err, cap);
        if (!ce) goto fail;
        // Each queue holds at most one entry per pixel. Packed 32-wide work
        // avoids making a whole SIMD group follow one expensive silhouette.
        // The two grids use the same shader and the same absolute sample IDs.
        bool refine=!volume && frame->studioMIS && c[BS_CAM_EDGE_BUDGET]>c[BS_CAM_SPP];
        id<MTLBuffer> edges=nil;
        if (!volume && frame->studioMIS) {
            NSUInteger n=refine ? tile.size.width*tile.size.height : 1;
            NSUInteger need=32+2*n*sizeof(simd_uint2);
            if (g_strips.edgesDev!=cb.device) {
                g_strips.edgesDev=cb.device;
                for (NSUInteger si=0;si<StripRing;++si)
                    g_strips.edges[si]=nil;
            }
            if (!g_strips.edges[slot] || g_strips.edges[slot].length<need) {
                g_strips.edges[slot]=[cb.device newBufferWithLength:need options:MTLResourceStorageModeShared];
            }
            edges=g_strips.edges[slot];
            if (!edges) { [ce endEncoding]; bs_err_set(err,cap,"Scene3D sample queue unavailable"); goto fail; }
            // MTLDispatchThreadgroupsIndirectArguments followed by pixel count.
            const uint32_t empty[8]={0,1,1,0,0,1,1,0};
            memcpy(edges.contents,empty,sizeof(empty));
            [ce setBuffer:edges offset:0 atIndex:16];
            [ce setBuffer:edges offset:32 atIndex:17];
        }
        if (adaptWave) {
            const NSUInteger tw = tile.size.width, th = tile.size.height, tn = tw * th;
            if (!adapt_ensure(cb.device, slot, numWaves > 1u ? tn : 1u, err, cap)) { [ce endEncoding]; goto fail; }
            uint32_t *qInit = (uint32_t *)g_strips.adaptQueue[slot].contents;
            for (uint32_t k = 0; k < AdaptMaxWaves; ++k) {
                qInit[k * 4u + 0u] = 0u;
                qInit[k * 4u + 1u] = 1u;
                qInit[k * 4u + 2u] = 1u;
                qInit[k * 4u + 3u] = 0u;
            }
            bind_adapt_buffers(ce, slot, 0u);
            const bool needFilter = c[BS_CAM_DENOISE_PASSES] > 0;
            const bool needGlint = needFilter && (c[BS_CAM_SPLIT_GLASS] > 0 || c[BS_CAM_GPU_SUN_INDEX] > 0);
            const bool needAov = needFilter || ((frame->aovMask & BsAovDefault) != 0);
            const bool needGeo = needAov || c[BS_CAM_PHOTONS] > 0 || c[BS_CAM_AIR_SIGMA_S] > 0 || c[BS_CAM_AIR_SIGMA_A] > 0;
            const uint32_t baseFlags = (needFilter ? 1u : 0u) | (needGlint ? 2u : 0u) | (needAov ? 4u : 0u) |
                                       (needGeo ? 8u : 0u) | (c[BS_CAM_FIREFLY_LIMIT] > 0 ? 16u : 0u) |
                                       (waveEnd[0] >= 16u ? 32u : 0u);
            const NSUInteger width = (tw * 4u + 31u) & ~(NSUInteger)31u;
            const uint64_t bounces = MAX(1u, (uint32_t)c[BS_CAM_BOUNCES]);
            const uint64_t w0Rays = (uint64_t)tn * (waveEnd[0] - waveStart[0]) * bounces;
            const bool splitWaves = numWaves > 1u && (uint64_t)tn * (uint32_t)c[BS_CAM_SPP] * bounces > adaptCbCap;
            NSUInteger sliceRows = th;
            if (splitWaves && w0Rays > adaptCbCap && th > 1u) {
                const uint64_t slices = (w0Rays + adaptCbCap - 1u) / adaptCbCap;
                sliceRows = (NSUInteger)MAX(1ull, ((uint64_t)th + slices - 1u) / slices);
                if (sliceRows >= 2u && sliceRows < th) sliceRows = (sliceRows + 1u) & ~(NSUInteger)1u;
            }
            if (splitWaves) didSplitAdapt = true;
            for (uint32_t k = 0; k < numWaves; ++k) {
                const bool isFirst = (k == 0u), isFinal = (k + 1u == numWaves);
                BsAdaptParams ap = {
                    .tileW = (uint32_t)tw, .tileH = (uint32_t)th,
                    .waveStart = waveStart[k], .waveEnd = waveEnd[k],
                    .inQ = k, .outQ = k + 1u,
                    .inOff = (k & 1u) ? 0u : (uint32_t)tn,
                    .outOff = (k & 1u) ? (uint32_t)tn : 0u,
                    .outFlags = baseFlags | (isFinal ? 64u : 0u) | (isFirst ? 128u : 0u),
                    .exposure = c[BS_CAM_EXPOSURE],
                    .fireflyLimit = c[BS_CAM_FIREFLY_LIMIT],
                    .adaptiveError = c[BS_CAM_ADAPTIVE_ERROR],
                };
                if (!isFirst && splitWaves) {
                    [ce endEncoding];
                    if (!(cb = adapt_roll_cb(cb, &prevSubCb, syncStrips, err, cap))) goto fail;
                    ce = open_trace_encoder(cb, what, pipeline, program, tree, frame, &traceExtra, dst, backdrop,
                                            false, false, simd_make_uint2(x, y), origin, full, err, cap);
                    if (!ce) goto fail;
                    bind_adapt_buffers(ce, slot, 0u);
                } else if (!isFirst) {
                    [ce setComputePipelineState:pipeline];
                }
                if (isFirst && sliceRows < th) {
                    // Wave 0 has no cross-pixel reads: slice rows across command buffers
                    // into the same tile scratch so adapt_step sees the exact full tile.
                    for (NSUInteger sy = 0; sy < th; sy += sliceRows) {
                        const NSUInteger sh = MIN(sliceRows, th - sy);
                        if (sy > 0u) {
                            [ce endEncoding];
                            if (!(cb = adapt_roll_cb(cb, &prevSubCb, syncStrips, err, cap))) goto fail;
                            ce = open_trace_encoder(cb, what, pipeline, program, tree, frame, &traceExtra, dst, backdrop,
                                                    false, false, simd_make_uint2(x, y + (uint32_t)sy), origin, full, err, cap);
                            if (!ce) goto fail;
                            bind_adapt_buffers(ce, slot, sy * tw);
                        }
                        ap.tileH = (uint32_t)sh;
                        [ce setBytes:&ap length:sizeof(ap) atIndex:28];
                        [ce dispatchThreads:MTLSizeMake(width, sh, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                    }
                    simd_uint2 tg[3] = { simd_make_uint2(x, y), origin, full };
                    [ce setBytes:tg length:sizeof(tg) atIndex:8];
                    bind_adapt_buffers(ce, slot, 0u);
                    ap.tileH = (uint32_t)th;
                    [ce setBytes:&ap length:sizeof(ap) atIndex:28];
                } else if (isFirst) {
                    [ce setBytes:&ap length:sizeof(ap) atIndex:28];
                    [ce dispatchThreads:MTLSizeMake(width, th, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                } else {
                    [ce setBytes:&ap length:sizeof(ap) atIndex:28];
                    [ce dispatchThreadgroupsWithIndirectBuffer:g_strips.adaptQueue[slot] indirectBufferOffset:16u * k
                                         threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                if (!isFinal) {
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [ce setComputePipelineState:g_strips.adaptStepPSO];
                    [ce dispatchThreadgroups:MTLSizeMake((tw + 15u) / 16u, (th + 7u) / 8u, 1)
                       threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
                    if (!splitWaves) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
        } else {
            if (pass.prefix) sample_pass_bind(&pass, ce, rect);
            MTLSize group=lanes==1 ? ((!volume && program.flatLoop) ? MTLSizeMake(8,4,1) : MTLSizeMake(16,8,1))
                                   : MTLSizeMake(32,2,1);
            NSUInteger span=tile.size.width;
            NSUInteger width=lanes==1 ? span : (span*lanes+31)&~(NSUInteger)31;
            [ce dispatchThreads:MTLSizeMake(width,tile.size.height,1) threadsPerThreadgroup:group];
            if (refine) {
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                for (uint32_t list=0;list<2;++list) {
                    simd_uint2 more[3]={simd_make_uint2(list,UINT32_MAX),origin,full};
                    [ce setBytes:more length:sizeof(more) atIndex:8];
                    [ce dispatchThreadgroupsWithIndirectBuffer:edges indirectBufferOffset:16*list
                                         threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                }
            }
        }
        [ce endEncoding];
        if (!strip_mark(cb,dst,tile,markSlot,true,err,cap)) goto fail;
        if (tiled) {
            [cb commit];
            ringCb[slot] = cb;
            ringTile[slot] = tile;
            ringRect[slot] = rect;
            ++pending;
            cb = nil;
            if (prevSubCb) {
                id<MTLCommandBuffer> waitCb = prevSubCb;
                prevSubCb = nil;
                if (!bs_metal_wait(waitCb, "Scene3D adaptive slice", err, cap)) goto fail;
            }
        }
    }
    const MTLRegion fullTile = MTLRegionMake2D(rx - origin.x, ry - origin.y, rw, rh);
    if (tiled) {
        cb = [bs_metal_queue() commandBuffer];
        if (!cb) { bs_err_set(err,cap,"Scene3D strip command buffer unavailable"); return nil; }
    } else if (syncStrips || gpuInfo || didSplitAdapt) {
        [cb commit];
        if (prevSubCb) {
            id<MTLCommandBuffer> waitCb = prevSubCb;
            prevSubCb = nil;
            if (!bs_metal_wait(waitCb, "Scene3D adaptive slice", err, cap)) {
                (void)bs_metal_wait(cb, "Scene3D tiled dispatch", NULL, 0u);
                return nil;
            }
        }
        if (!strip_verify(cb, fullTile, StripRing + singleIdx, err, cap)) return nil;
        if (adaptWave && gpuInfo) adapt_tally_slot(0, (NSUInteger)rw * (NSUInteger)rh, numWaves, waveStart, waveEnd, adaptWavePx, &adaptTotSamples);
        cb = [bs_metal_queue() commandBuffer];
        if (!cb) { bs_err_set(err,cap,"Scene3D command buffer unavailable"); return nil; }
    } else {
        g_strips.pending[singleIdx] = true;
        g_strips.pendingTile[singleIdx] = fullTile;
    }
    if (gpuInfo) {
        clock_gettime(CLOCK_MONOTONIC, &infoT1);
        double ms = (infoT1.tv_sec - infoT0.tv_sec) * 1000.0 + (infoT1.tv_nsec - infoT0.tv_nsec) * 1e-6;
        char regBuf[64] = "";
        if (cropped) snprintf(regBuf, sizeof(regBuf), " region=%ux%u+%u+%u", rw, rh, rx, ry);
        if (adaptWave) {
            uint64_t totalPx = (uint64_t)rw * (uint64_t)rh;
            fprintf(stderr, "trace: adaptive %ux%u%s spp=%.0f min=%.0f tol=%.4f avg=%.2f trace_ms=%.1f waves=[",
                    w, h, regBuf, c[BS_CAM_SPP], c[BS_CAM_MIN_SPP], c[BS_CAM_ADAPTIVE_ERROR],
                    totalPx ? (double)adaptTotSamples / (double)totalPx : 0.0, ms);
            for (uint32_t k = 0; k < numWaves; ++k)
                fprintf(stderr, "%s%u:%llu", k ? " " : "", waveEnd[k], (unsigned long long)adaptWavePx[k]);
            fprintf(stderr, "]\n");
        } else {
            fprintf(stderr, "trace: fixed %ux%u%s spp=%.0f lanes=%u trace_ms=%.1f\n",
                    w, h, regBuf, c[BS_CAM_SPP], lanes, ms);
        }
        if (pass.prefix) fprintf(stderr, "trace: sample passes=%u step=%u\n", pass.passes, pass.step);
        if (pass.prefix || pacer.tiles > 1u || pacer.retries > 0u || pacer.shrinks > 0u)
            fprintf(stderr, "trace: pace tiles=%u shrinks=%u retries=%u max_cb_ms=%.2f min_tile=%ux%u\n",
                    pacer.tiles, pacer.shrinks, pacer.retries, pacer.maxCbMs, pacer.minW, pacer.minH);
    }
    // The final tile has the same completion boundary as all the others.
    // A one-dispatch frame still shares a buffer with its post passes.
    return cb;
fail:
    if (prevSubCb) {
        const bool needErr = err && cap > 0u && err[0] == '\0';
        (void)bs_metal_wait(prevSubCb, "Scene3D adaptive slice", needErr ? err : NULL, needErr ? cap : 0u);
        prevSubCb = nil;
    }
    strip_drain_wait(ringCb,head,pending,depth,err,cap);
    return nil;
}

static id<MTLCommandBuffer> trace_strips(id<MTLCommandBuffer> cb, Accel tree, BsTrace *frame,
                                        id<MTLTexture> dst, id<MTLTexture> backdrop, bool volume,
                                        BsTraceRegion roi, char *err, size_t cap) {
    return trace_strips_at(cb, tree, frame, dst, backdrop, volume, roi,
                           simd_make_uint2(0u, 0u),
                           simd_make_uint2((uint32_t)dst.width, (uint32_t)dst.height),
                           err, cap);
}
