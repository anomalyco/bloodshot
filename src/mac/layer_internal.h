// LayerComp's shared GPU structs, plan and kernel dispatchers (internal to src/mac).
#ifndef BLOODSHOT_LAYER_INTERNAL_H
#define BLOODSHOT_LAYER_INTERNAL_H

#import "canvas_internal.h"
#import "fx_internal.h"
#include <stddef.h>

#pragma GCC visibility push(hidden)

enum { BS_LY_MAX_TAPS = 64 };
enum { LY_NORMAL, LY_BLEND, LY_SAVE, LY_MASK, LY_MASK_BLEND, LY_LINEAR, LY_LINEAR_MASK, LY_LINEAR_GLOW, LY_KERNELS };

typedef struct {
    float m[4];      // inverse 2x2, row-major: output px offset -> layer px offset
    float at[4];     // anchor x, y; anchor + translation x, y
    float op[4];     // opacity, blurred, exact (identity), output px per layer px at the edge
    float valid[4];  // layer px rect [x0, y0, x1, y1) that may be sampled
    uint32_t d[4];   // width, height, region x0, region y0
    uint32_t s[4];   // frame buffer stride in pixels, LayerBlend code, matte mode, linear dst keeps 0..1
    uint32_t roi[4]; // matte origin and size in canvas pixels
} BsLayerGpu;

_Static_assert(sizeof(BsLayerGpu) == 112, "BsLayerGpu must be 112 bytes");
_Static_assert(offsetof(BsLayerGpu, at) == 16, "at offset");
_Static_assert(offsetof(BsLayerGpu, op) == 32, "op offset");
_Static_assert(offsetof(BsLayerGpu, valid) == 48, "valid offset");
_Static_assert(offsetof(BsLayerGpu, d) == 64, "d offset");
_Static_assert(offsetof(BsLayerGpu, s) == 80, "s offset");
_Static_assert(offsetof(BsLayerGpu, roi) == 96, "roi offset");

typedef struct {
    float dir[4];    // dx, dy, centre weight, paired tap count
    uint32_t d[4];   // width, height, region x0, region y0
} BsLayerBlurGpu;

_Static_assert(sizeof(BsLayerBlurGpu) == 32, "BsLayerBlurGpu must be 32 bytes");
_Static_assert(offsetof(BsLayerBlurGpu, d) == 16, "d offset");

typedef struct {
    BsLayerGpu gpu;
    unsigned kernel;
    BsMatte *matte;
    bool blurred;
    float w0;
    long reach;
    int ntaps;
    float taps[2 * BS_LY_MAX_TAPS];
    long vx0, vy0, vx1, vy1;
    long rx0, ry0, rx1, ry1;
} BsLayerPlan;

typedef struct {
    id<MTLComputePipelineState> blur;
    id<MTLComputePipelineState> comp[LY_KERNELS];
    id<MTLTexture> a, b;
} BsLayerState;

static inline long ly_clampl(long v, long lo, long hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

NSString *bs_layer_msl(void);
bool bs_layer_ensure_pipelines(BsLayerState *st, unsigned kernel, char *err_buf, size_t err_cap);
bool bs_layer_encode_plan(
    const BsLayerState *st,
    id<MTLCommandBuffer> cb,
    id<MTLTexture> layer_srgb, id<MTLTexture> linear_dst,
    id<MTLBuffer> frame_buf, uint32_t stride_px,
    uint32_t width, uint32_t height,
    const BsLayerPlan *plan,
    bool need_layer_barrier, id<MTLBuffer> glow_ink,
    char *err_buf,
    size_t err_cap
);

#pragma GCC visibility pop

#endif
