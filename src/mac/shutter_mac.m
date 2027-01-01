#import "metal_shared.h"
// The GPU shutter: motion-blur sub-frames summed in linear light on the post-pass canvas
// (canvas_mac.m), one compute pass per sub-frame on that flush's own command buffer:
//
//   `bs_blur_accum`          adds a sub-frame (weighted, in linear light) to an RGBA32F
//                            accumulator and tracks each pixel's luma range.
//   `bs_blur_accum_resolve`  adds the last sub-frame and encodes the sum to sRGB, TPDF-dithered
//                            where the pixel moved or is dark: a luma range of 2 codes, or any
//                            change at all in a dark pixel (its luma code, or only its colour, as
//                            a wine plume's red moves under a held luma code).
//
// While a dithered sum is open, `bs_blur_dither_phase` counts the sub-frames already in it, so a
// pass that dithers its own sub-frame (InkWater) moves its dither on each one: the sum averages
// it away and the resolve dithers the frame once, instead of a screen-static pattern riding
// every sub-frame and the resolve's TPDF stacking on top of it.
//
// `bloodshot_shutter_step_slice` runs one sub-frame of a sum over a tight BGRA8 frame, for the
// GPU tests.
//
// The sRGB decode and the 16-bit linear-to-sRGB encode are exact tables in device buffers, so a
// static pixel resolves to the code it started as, bit for bit.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"

#include <math.h>
#include <pthread.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

typedef struct {
    uint32_t width;
    uint32_t height;
    float weight;
    uint32_t flags; // BS_BLUR_*
} BsBlurParams;

static NSString *bs_msl_shutter_blur_local(void) {
    static const char k_msl[] = {
#embed "shaders/shutter_blur_local.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static pthread_mutex_t g_blur_mu = PTHREAD_MUTEX_INITIALIZER;
static id<MTLComputePipelineState> g_blur_accum_pso = nil;
static id<MTLComputePipelineState> g_blur_resolve_pso = nil;
static id<MTLBuffer> g_blur_srgb_lut_buf = nil;
static id<MTLBuffer> g_blur_lin_lut_buf = nil;
static id<MTLTexture> g_blur_view_src = nil;
static id<MTLTexture> g_blur_view_unorm = nil;
// The open sum: sub-frames encoded into it so far, and whether its resolve dithers.
static uint32_t g_blur_summed = 0u;
static bool g_blur_sum_dithers = false;

uint32_t bs_blur_dither_phase(void) {
    pthread_mutex_lock(&g_blur_mu);
    const uint32_t phase = g_blur_sum_dithers ? g_blur_summed : 0u;
    pthread_mutex_unlock(&g_blur_mu);
    return phase;
}

// Records that a sub-frame with `flags` was encoded (`ok`) or failed, which abandons the sum.
static void blur_note_step(uint32_t flags, bool ok) {
    pthread_mutex_lock(&g_blur_mu);
    if (!ok || (flags & BS_BLUR_LAST) != 0u) {
        g_blur_summed = 0u;
        g_blur_sum_dithers = false;
    } else {
        if ((flags & BS_BLUR_FIRST) != 0u) g_blur_summed = 0u;
        g_blur_summed += 1u;
        g_blur_sum_dithers = (flags & BS_BLUR_DITHER) != 0u;
    }
    pthread_mutex_unlock(&g_blur_mu);
}

void bs_blur_end_phase(void) {
    blur_note_step(BS_BLUR_LAST, true);
}

// The shared prelude (metal_shared.m) once, in front of the shutter's kernels.
static NSString *blur_msl(void) {
    static NSString *src = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ src = [bs_metal_msl_common() stringByAppendingString:bs_msl_shutter_blur_local()]; });
    return src;
}

static bool blur_ensure_locked(char *err_buf, size_t err_cap) {
    if (g_blur_resolve_pso && g_blur_lin_lut_buf) return true;
    if (!g_blur_srgb_lut_buf) {
        float srgb_lut[256];
        for (uint32_t i = 0u; i < 256u; i++) {
            const double c = (double)i / 255.0;
            srgb_lut[i] = (float)((c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4));
        }
        g_blur_srgb_lut_buf = [bs_metal_device() newBufferWithBytes:srgb_lut length:sizeof(srgb_lut) options:MTLResourceStorageModeShared];
    }
    if (!g_blur_lin_lut_buf) {
        static uint8_t lin_lut[65536];
        for (uint32_t i = 0u; i < 65536u; i++) {
            const double lin = (double)i / 65535.0;
            const double s = (lin <= 0.0031308) ? (lin * 12.92) : (1.055 * pow(lin, 1.0 / 2.4) - 0.055);
            int v = (int)floor(s * 255.0 + 0.5);
            if (v < 0) v = 0;
            if (v > 255) v = 255;
            lin_lut[i] = (uint8_t)v;
        }
        g_blur_lin_lut_buf = [bs_metal_device() newBufferWithBytes:lin_lut length:sizeof(lin_lut) options:MTLResourceStorageModeShared];
    }
    if (!g_blur_srgb_lut_buf || !g_blur_lin_lut_buf) {
        bs_err_set(err_buf, err_cap, "failed allocating the shutter's sRGB LUT Metal buffers");
        return false;
    }
    if (!g_blur_accum_pso) g_blur_accum_pso = bs_metal_compile_pipeline(blur_msl(), @"bs_blur_accum", err_buf, err_cap);
    if (g_blur_accum_pso && !g_blur_resolve_pso) {
        g_blur_resolve_pso = bs_metal_compile_pipeline(blur_msl(), @"bs_blur_accum_resolve", err_buf, err_cap);
    }
    return g_blur_resolve_pso != nil;
}

bool bs_blur_encode_step(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> src,
    id<MTLTexture> accum_tex,
    id<MTLTexture> minmax_tex,
    id<MTLTexture> resolve_dst_unorm,
    uint32_t width,
    uint32_t height,
    float weight,
    uint32_t flags,
    bool need_barrier,
    char *err_buf,
    size_t err_cap
) {
    const bool is_last = (flags & BS_BLUR_LAST) != 0u;
    if (!cb || !src || !accum_tex || !minmax_tex || (is_last && !resolve_dst_unorm)) {
        bs_err_set(err_buf, err_cap, "missing Metal texture in bs_blur_encode_step");
        blur_note_step(flags, false);
        return false;
    }
    pthread_mutex_lock(&g_blur_mu);
    const bool ready = blur_ensure_locked(err_buf, err_cap);
    id<MTLTexture> src_unorm = nil;
    if (ready) {
        if (src.pixelFormat == MTLPixelFormatBGRA8Unorm) {
            src_unorm = src;
        } else if (src == g_blur_view_src && g_blur_view_unorm) {
            src_unorm = g_blur_view_unorm;
        } else {
            // The kernels read 0..255 codes and decode them through the exact table, not the hardware.
            src_unorm = [src newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
            if (src_unorm) { g_blur_view_src = src; g_blur_view_unorm = src_unorm; }
        }
    }
    pthread_mutex_unlock(&g_blur_mu);
    if (ready && !src_unorm) bs_err_set(err_buf, err_cap, "failed viewing a shutter sub-frame as BGRA8Unorm");
    id<MTLComputeCommandEncoder> ce = (ready && src_unorm) ? bs_metal_compute(cb, "shutter sub-frame", err_buf, err_cap) : nil;
    blur_note_step(flags, ce != nil);
    if (!ce) return false;
    const BsBlurParams params = { .width = width, .height = height, .weight = weight, .flags = flags };
    if (need_barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:is_last ? g_blur_resolve_pso : g_blur_accum_pso];
    [ce setTexture:src_unorm atIndex:0];
    [ce setTexture:accum_tex atIndex:1];
    [ce setTexture:minmax_tex atIndex:2];
    if (is_last) [ce setTexture:resolve_dst_unorm atIndex:3];
    [ce setBytes:&params length:sizeof(params) atIndex:0];
    [ce setBuffer:g_blur_srgb_lut_buf offset:0 atIndex:1];
    if (is_last) [ce setBuffer:g_blur_lin_lut_buf offset:0 atIndex:2];
    return bs_metal_dispatch(ce, width, height);
}

// The test sum's frames and open-sum state, kept between its sub-frames under `g_blur_slice_mu`.
static pthread_mutex_t g_blur_slice_mu = PTHREAD_MUTEX_INITIALIZER;
static BsSharedTex g_blur_slice_src;
static BsSharedTex g_blur_slice_dst;
static id<MTLTexture> g_blur_slice_accum = nil;
static id<MTLTexture> g_blur_slice_minmax = nil;
static bool g_blur_slice_active = false;
static uint32_t g_blur_slice_w = 0u;
static uint32_t g_blur_slice_h = 0u;

static bool blur_slice_tex_ok(const BsSharedTex *t, uint32_t w, uint32_t h) {
    return t->buf && t->tex && t->tex.width == w && t->tex.height == h
        && t->tex.pixelFormat == MTLPixelFormatBGRA8Unorm;
}

static bool blur_slice_ensure(uint32_t w, uint32_t h, bool first) {
    const bool sized = g_blur_slice_accum && g_blur_slice_accum.width == w && g_blur_slice_accum.height == h
        && g_blur_slice_minmax && g_blur_slice_minmax.width == w && g_blur_slice_minmax.height == h
        && blur_slice_tex_ok(&g_blur_slice_src, w, h)
        && blur_slice_tex_ok(&g_blur_slice_dst, w, h);
    if (!first || sized) return sized;
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (!g_blur_slice_accum || g_blur_slice_accum.width != w || g_blur_slice_accum.height != h) {
        g_blur_slice_accum = bs_metal_texture(MTLPixelFormatRGBA32Float, w, h, rw, 1u);
    }
    if (!g_blur_slice_minmax || g_blur_slice_minmax.width != w || g_blur_slice_minmax.height != h) {
        g_blur_slice_minmax = bs_metal_texture(MTLPixelFormatRG8Uint, w, h, rw, 1u);
    }
    return g_blur_slice_accum && g_blur_slice_minmax
        && bs_shared_tex_ensure(&g_blur_slice_src, MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderRead)
        && bs_shared_tex_ensure(&g_blur_slice_dst, MTLPixelFormatBGRA8Unorm, w, h, rw)
        && g_blur_slice_src.buf && g_blur_slice_dst.buf;
}

// Adds the tight BGRA8 frame `bgra` (`width x height`) to the test shutter sum at `weight`, its
// place in the sum in `flags` (BS_BLUR_*): the first starts it, the last resolves it into `out`
// (same size). Returns 1 on success, 0 on bad slices, a sub-frame outside a sum or a GPU failure.
BLOODSHOT_EXPORT uint64_t bloodshot_shutter_step_slice(
    const uint8_t *bgra_ptr,
    uint64_t bgra_len,
    uint32_t width,
    uint32_t height,
    float weight,
    uint32_t flags,
    uint8_t *out_ptr,
    uint64_t out_len
) {
    if (width == 0u || height == 0u || width > 16384u || height > 16384u) return 0uLL;
    const uint64_t need = (uint64_t)width * (uint64_t)height * 4uLL;
    const bool is_first = (flags & BS_BLUR_FIRST) != 0u;
    const bool is_last = (flags & BS_BLUR_LAST) != 0u;
    if (!bgra_ptr || bgra_len < need || (is_last && (!out_ptr || out_len < need))) return 0uLL;
    char err[BS_ERR_CAP];
    pthread_mutex_lock(&g_blur_slice_mu);
    if (!is_first && (!g_blur_slice_active || g_blur_slice_w != width || g_blur_slice_h != height)) {
        pthread_mutex_unlock(&g_blur_slice_mu);
        return 0uLL;
    }
    uint64_t ok = 0uLL;
    @autoreleasepool {
        if (blur_slice_ensure(width, height, is_first)) {
            const MTLRegion all = MTLRegionMake2D(0, 0, width, height);
            bs_shared_tex_upload(&g_blur_slice_src, bgra_ptr, all);
            id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
            if (bs_blur_encode_step(cb, g_blur_slice_src.tex, g_blur_slice_accum, g_blur_slice_minmax,
                                    is_last ? g_blur_slice_dst.tex : nil, width, height, weight, flags, false, err, sizeof(err))
                && bs_metal_finish(cb, "shutter command buffer failed", err, sizeof(err))) {
                if (is_last) bs_shared_tex_download(&g_blur_slice_dst, out_ptr, all);
                ok = 1uLL;
            }
        }
    }
    if (ok && !is_last) {
        g_blur_slice_active = true;
        g_blur_slice_w = width;
        g_blur_slice_h = height;
    } else {
        if (!ok) blur_note_step(flags, false);
        g_blur_slice_active = false;
        g_blur_slice_w = 0u;
        g_blur_slice_h = 0u;
    }
    pthread_mutex_unlock(&g_blur_slice_mu);
    return ok;
}
