// Frame readback (BGRA preview and scene-linear negative EXR export) and auxiliary resource/slice
// uploads (LUTs, surfaces, lens cards, particles, puppet warp) for the post-pass GPU canvas.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "canvas_raster.h"
#import "negative_exr.h"

#include "../gpu/color_transfer_abi.h"
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_read_preview(uint8_t *out, uint64_t len, uint32_t w, uint32_t h,
                                                        uint32_t dst_w, uint32_t dst_h, uint32_t x, uint32_t y,
                                                        uint32_t crop_w, uint32_t crop_h) {
    const MTLRegion crop = MTLRegionMake2D(x, y, crop_w, crop_h);
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = !g_replay.draw && !g_cv.linear_receipt && g_cv.step_ok && g_cv.frame.buf &&
              g_cv.width == w && g_cv.height == h && bs_cv_submit_locked();
    if (!ok) bs_cv_fail("GPU canvas has no completed frame to read");
    else ok = bs_dual_tex_download(&g_cv.frame, out, len, dst_w, dst_h, crop, bs_cv_err, sizeof(bs_cv_err));
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_read_bgra(uint8_t *out, uint64_t len, uint32_t w, uint32_t h) {
    return bloodshot_canvas_read_preview(out, len, w, h, w, h, 0, 0, w, h);
}

static inline uint16_t cv_unit_to_u16(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 1.0f) return 65535u;
    return (uint16_t)(v * 65535.0f + 0.5f);
}

static inline void cv_store_u16_le(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)(v >> 8);
}

// Unpremultiplies in linear light (no colour under alpha 0, matching film_444) and
// encodes with the shared IEC 61966-2-1 sRGB OETF (matching film_bgra's sf_to_srgb).
static inline void cv_encode_rgba16(uint8_t *dst, float r, float g, float b, float a) {
    const float alpha = !(a > 0.0f) ? 0.0f : (a >= 1.0f ? 1.0f : a);
    const uint16_t a16 = cv_unit_to_u16(alpha);
    uint16_t r16 = 0u, g16 = 0u, b16 = 0u;
    if (a16 > 0u) {
        const float sr = alpha < 1.0f ? r / alpha : r;
        const float sg = alpha < 1.0f ? g / alpha : g;
        const float sb = alpha < 1.0f ? b / alpha : b;
        r16 = cv_unit_to_u16(bs_lin_to_srgb(sr));
        g16 = cv_unit_to_u16(bs_lin_to_srgb(sg));
        b16 = cv_unit_to_u16(bs_lin_to_srgb(sb));
    }
    cv_store_u16_le(dst + 0, r16);
    cv_store_u16_le(dst + 2, g16);
    cv_store_u16_le(dst + 4, b16);
    cv_store_u16_le(dst + 6, a16);
}

// Exact 0-ULP lookup table for all 65,536 IEEE-754 binary16 bit patterns when alpha >= 1.0.
static const uint16_t *cv_f16_srgb_lut(void) {
    static uint16_t lut[65536];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (uint32_t bits = 0u; bits < 65536u; ++bits) {
            const uint16_t hbits = (uint16_t)bits;
            _Float16 hv;
            memcpy(&hv, &hbits, sizeof hv);
            lut[bits] = cv_unit_to_u16(bs_lin_to_srgb((float)hv));
        }
    });
    return lut;
}

static void cv_encode_rgba16_f16_row(uint8_t *dst_row, const uint8_t *src_row, uint32_t w, const uint16_t *lut) {
    for (uint32_t x = 0u; x < w; ++x) {
        uint16_t px[4];
        memcpy(px, src_row + (size_t)x * 8u, sizeof px);
        uint8_t *dst = dst_row + (size_t)x * 8u;
        const uint16_t ab = px[3];
        // IEEE-754 binary16: [0x3c00, 0x7c00] is [+1.0, +Inf]; 0 and > 0x7c00 are +0, NaN, or negative.
        if (ab >= 0x3c00u && ab <= 0x7c00u) {
            cv_store_u16_le(dst + 0, lut[px[0]]);
            cv_store_u16_le(dst + 2, lut[px[1]]);
            cv_store_u16_le(dst + 4, lut[px[2]]);
            cv_store_u16_le(dst + 6, 65535u);
        } else if (ab == 0u || ab > 0x7c00u) {
            memset(dst, 0, 8u);
        } else {
            _Float16 hf[4];
            memcpy(hf, px, sizeof hf);
            cv_encode_rgba16(dst, (float)hf[0], (float)hf[1], (float)hf[2], (float)hf[3]);
        }
    }
}

static void cv_encode_rgba16_rows(uint8_t *out, const uint8_t *base, NSUInteger stride,
                                  uint32_t w, uint32_t y0, uint32_t y1, bool is_f32, const uint16_t *lut) {
    for (uint32_t y = y0; y < y1; ++y) {
        uint8_t *dst_row = out + (uint64_t)y * (uint64_t)w * 8u;
        const uint8_t *src_row = base + (NSUInteger)y * stride;
        if (is_f32) {
            const float *row = (const float *)src_row;
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t i = (size_t)x * 4u;
                cv_encode_rgba16(dst_row + (size_t)x * 8u, row[i], row[i + 1], row[i + 2], row[i + 3]);
            }
        } else {
            cv_encode_rgba16_f16_row(dst_row, src_row, w, lut);
        }
    }
}

// Reused across synchronous RGBA16 readbacks under bs_cv_mu; strictly capped at 8 MiB.
// cv_negative_locked stays uncached because canvas_mac.m has no close export and a
// full-frame RGBA32F shutter buffer is 32 MiB at 1080p (127 MiB at 4K).
static id<MTLBuffer> g_rgba16_stage = nil;

static bool cv_read_rgba16_locked(uint8_t *out, uint64_t len, uint32_t w, uint32_t h) {
    char *err = bs_cv_err;
    const size_t cap = sizeof(bs_cv_err);
    if (!out || !w || !h || (uint64_t)w * h > len / 8u) {
        bs_cv_fail("GPU canvas output RGBA16 slice too small");
        return false;
    }
    if (g_replay.draw || g_cv.linear_receipt || !g_cv.film_ready || !bs_cv_completed_locked() ||
        g_cv.width != w || g_cv.height != h || !bs_cv_submit_locked()) {
        bs_cv_fail("GPU canvas has no completed 16-bit float frame to read");
        return false;
    }
    id<MTLTexture> src = bs_film_finished(&g_cv);
    if (!src || src.width != w || src.height != h) {
        bs_cv_fail("GPU canvas float frame texture is unavailable");
        return false;
    }
    const MTLPixelFormat fmt = src.pixelFormat;
    const bool is_f32 = fmt == MTLPixelFormatRGBA32Float;
    if (!is_f32 && fmt != MTLPixelFormatRGBA16Float) {
        bs_cv_fail("GPU canvas float frame has an unsupported pixel format");
        return false;
    }
    const NSUInteger bpp = is_f32 ? 16u : 8u;
    const NSUInteger stride = (bpp * (NSUInteger)w + 255u) & ~(NSUInteger)255u;
    if (stride == 0u || (uint64_t)h > UINT64_MAX / (uint64_t)stride) {
        bs_cv_fail("GPU canvas RGBA16 readback size overflow");
        return false;
    }
    // Cap the shared staging buffer at 8 MiB so 4K/8K readbacks avoid a second full-frame
    // allocation (63 MiB RGBA16F / 127 MiB RGBA32F at 4K) while keeping each GPU blit large.
    const NSUInteger max_stage_bytes = 8u * 1024u * 1024u;
    const NSUInteger fit_rows = max_stage_bytes / stride;
    const uint32_t chunk_rows = fit_rows == 0u ? 1u : (fit_rows < (NSUInteger)h ? (uint32_t)fit_rows : h);
    const NSUInteger stage_bytes = stride * (NSUInteger)chunk_rows;
    id<MTLDevice> dev = bs_metal_device();
    id<MTLBuffer> stage = nil;
    if (dev && stage_bytes <= max_stage_bytes) {
        // bs_shared_buf_ensure allocates exact length (no doubling) and clears on OOM,
        // but does not check device identity.
        if (g_rgba16_stage && g_rgba16_stage.device != dev) g_rgba16_stage = nil;
        if (bs_shared_buf_ensure(&g_rgba16_stage, (uint64_t)stage_bytes)) stage = g_rgba16_stage;
    } else if (dev) {
        stage = [dev newBufferWithLength:stage_bytes options:MTLResourceStorageModeShared];
    }
    if (!stage) {
        bs_cv_fail("cannot allocate 16-bit float canvas readback");
        return false;
    }
    const uint8_t *base = (const uint8_t *)stage.contents;
    const uint16_t *lut = is_f32 ? NULL : cv_f16_srgb_lut();
    const uint32_t strip_rows = 32u;
    for (uint32_t y_base = 0u; y_base < h; y_base += chunk_rows) {
        const uint32_t rows = h - y_base < chunk_rows ? h - y_base : chunk_rows;
        id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
        id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "float canvas RGBA16", err, cap);
        if (!blit) return false;
        [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, y_base, 0)
                   sourceSize:MTLSizeMake(w, rows, 1) toBuffer:stage destinationOffset:0
        destinationBytesPerRow:stride destinationBytesPerImage:0];
        [blit endEncoding];
        if (!bs_metal_finish(cb, "float canvas RGBA16 readback failed", err, cap)) return false;
        uint8_t *dst_base = out + (uint64_t)y_base * (uint64_t)w * 8u;
        const size_t strips = ((size_t)rows + strip_rows - 1u) / strip_rows;
        if (strips > 1u && (uint64_t)w * rows >= 65536u) {
            dispatch_apply(strips, DISPATCH_APPLY_AUTO, ^(size_t s) {
                const uint32_t y0 = (uint32_t)(s * strip_rows);
                const uint32_t y1 = y0 + strip_rows < rows ? y0 + strip_rows : rows;
                cv_encode_rgba16_rows(dst_base, base, stride, w, y0, y1, is_f32, lut);
            });
        } else {
            cv_encode_rgba16_rows(dst_base, base, stride, w, 0u, rows, is_f32, lut);
        }
    }
    return true;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_read_rgba16(uint8_t *out, uint64_t len, uint32_t w, uint32_t h) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool { ok = cv_read_rgba16_locked(out, len, w, h); }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

// Snapshot the same shutter that just fed cinema.
// This drain and (for the private 32f sum) blit are strictly on demand.
static bool cv_negative_locked(uint32_t w, uint32_t h, const uint8_t *path, uint64_t n) {
    char *err = bs_cv_err;
    const size_t cap = sizeof(bs_cv_err);
    if (!g_cv.negative_ready || !g_cv.step_ok || !g_cv.linear || g_cv.width != w || g_cv.height != h ||
        !bs_cv_submit_locked()) {
        bs_cv_fail("no completed scene-linear plate to export");
        return false;
    }
    if (!g_cv.blur_on) {
        const BsSharedTex *p = &g_cv.exposure.plate;
        return bs_save_negative(path, n, w, h, p->buf.contents, p->bpr, false, err, cap);
    }
    const NSUInteger stride = ((NSUInteger)16 * w + 255u) & ~(NSUInteger)255u;
    id<MTLBuffer> sum = [bs_metal_device() newBufferWithLength:stride * h options:MTLResourceStorageModeShared];
    if (!sum) {
        bs_cv_fail("cannot allocate linear shutter readback");
        return false;
    }
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "linear shutter", err, cap);
    if (!blit) return false;
    [blit copyFromTexture:g_cv.blur_accum sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1) toBuffer:sum destinationOffset:0
    destinationBytesPerRow:stride destinationBytesPerImage:0];
    [blit endEncoding];
    return bs_metal_finish(cb, "linear shutter readback failed", err, cap) &&
           bs_save_negative(path, n, w, h, sum.contents, stride, true, err, cap);
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_negative(uint32_t w, uint32_t h, const uint8_t *path, uint64_t n) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok;
    @autoreleasepool { ok = cv_negative_locked(w, h, path, n); }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_luts(const float *words, uint64_t len) {
    pthread_mutex_lock(&bs_cv_mu);
    // Slot indices no longer identify the same tables.
    g_replay.background = (BsBackground){0};
    bs_fx_filtered_reset(&g_cv.fx.picture, false);
    const bool ok = bs_fx_set_luts(&g_cv.fx, words, len, bs_cv_err, sizeof(bs_cv_err));
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_surfaces(const float *words, uint64_t len) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok;
    @autoreleasepool {
        ok = bs_fx_set_surfaces(&g_cv.fx, words, len, bs_cv_err, sizeof(bs_cv_err));
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

// A child canvas binds its own numbered sources after canvas_begin, before the base flush.
BLOODSHOT_EXPORT uint64_t bloodshot_canvas_card_source(uint32_t slot, const uint8_t *path, uint64_t len) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        if (slot && slot <= BS_CARD_SOURCES && path && len && len <= 4095u && !memchr(path, 0, (size_t)len)) {
            NSString *name = [[NSString alloc] initWithBytes:path length:(NSUInteger)len encoding:NSUTF8StringEncoding];
            ok = name.length != 0;
            if (ok) g_cv.cards.source[slot - 1] = name;
        }
        if (!ok) bs_err_set(bs_cv_err, sizeof(bs_cv_err), "invalid lens card source slot or path");
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_cards(const float *p, uint64_t n) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok;
    @autoreleasepool {
        ok = bs_cards_prepare(&g_cv.cards, p, n, bs_cv_err, sizeof(bs_cv_err));
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

// Queue a slice on the armed base or layer; the offscreen flush consumes it on its own buffer.
BLOODSHOT_EXPORT uint64_t bloodshot_canvas_particles(const void *instances, uint64_t count,
                                                     const float *camera, uint64_t camera_len, float streak_s,
                                                     uint32_t additive, uint64_t capacity,
                                                     const BsParticleEmitter *emitter, uint64_t emitter_count) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        if (g_cv.mode != BS_CV_BASE && g_cv.mode != BS_CV_LAYER) {
            bs_cv_fail("particle draw requires an armed base or layer");
        } else {
            ok = bs_particles_upload(&g_cv.particles, instances, count, camera, camera_len, streak_s,
                                     additive, capacity, emitter, emitter_count, bs_cv_err, sizeof(bs_cv_err));
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

// This layer only. No geometry or transient handles enter the fixed effect packet.
BLOODSHOT_EXPORT uint64_t bloodshot_canvas_puppet(const float *vertices, uint64_t n,
                                                  const uint32_t *indices, uint64_t count) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        if (g_cv.mode != BS_CV_LAYER) {
            bs_cv_fail("puppet warp requires an armed layer");
        } else {
            ok = bs_puppet_upload(&g_cv.puppet, vertices, n, indices, count, bs_cv_err, sizeof(bs_cv_err));
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}
