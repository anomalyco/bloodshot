// Included by pathtrace_strips.h. A fixed surface trace can spend its
// command-buffer budget on fewer samples instead of ever smaller grids.
// One tile owns the same FP32 prefix across all passes; only advance it
// after checking the command buffer and its destination receipt.
#pragma once

typedef struct {
    id<MTLBuffer> prefix;
    BsStripRect tile;
    uint32_t start, step, spp, passes;
} BsSamplePass;

static bool sample_pass_init(BsSamplePass *p, id<MTLDevice> dev, BsStripGrid *g,
                             uint32_t w, uint32_t h, uint32_t spp, uint32_t bounces,
                             bool groom, char *err, size_t cap) {
    // Leave software traversal and the dedicated cutout budgets alone.
    if (!g->hardwareRT || g->alphaCount) return true;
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
