// Frame readback (BGRA preview and scene-linear negative EXR export) and auxiliary resource/slice
// uploads (LUTs, surfaces, lens cards, particles, puppet warp) for the post-pass GPU canvas.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "canvas_raster.h"
#import "negative_exr.h"

#include <pthread.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_read_preview(uint8_t *out, uint64_t len, uint32_t w, uint32_t h,
                                                        uint32_t dst_w, uint32_t dst_h, uint32_t x, uint32_t y,
                                                        uint32_t crop_w, uint32_t crop_h) {
    const MTLRegion crop = MTLRegionMake2D(x, y, crop_w, crop_h);
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = !g_replay.draw && g_cv.step_ok && g_cv.frame.buf && g_cv.width == w && g_cv.height == h &&
              bs_cv_submit_locked();
    if (!ok) bs_cv_fail("GPU canvas has no completed frame to read");
    else ok = bs_dual_tex_download(&g_cv.frame, out, len, dst_w, dst_h, crop, bs_cv_err, sizeof(bs_cv_err));
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_read_bgra(uint8_t *out, uint64_t len, uint32_t w, uint32_t h) {
    return bloodshot_canvas_read_preview(out, len, w, h, w, h, 0, 0, w, h);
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

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_aov_map(uint32_t slot, uint32_t width, uint32_t height,
                                                   uint32_t channels, const uint8_t *pixels,
                                                   uint64_t len) {
    // The clear form (all-zero geometry) always succeeds so callers can drain slots.
    if (width == 0u && height == 0u && channels == 0u && len == 0uLL && slot < 16u) return 1uLL;
    (void)pixels;
    pthread_mutex_lock(&bs_cv_mu);
    bs_cv_fail("AOV map slots are not yet implemented on macOS");
    pthread_mutex_unlock(&bs_cv_mu);
    return 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_fx_stats(uint32_t reset, uint64_t *out, uint64_t cap) {
    (void)reset;
    if (cap > 0uLL && !out) return 0uLL;
    if (cap > 0uLL && cap < 6uLL) return 0uLL;
    if (cap >= 6uLL) {
        for (uint64_t i = 0uLL; i < 6uLL; i++) out[i] = 0uLL;
    }
    return 1uLL;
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
