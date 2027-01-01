// The native 4x offscreen Metal host for the post-pass canvas: owns its own handle table,
// post-pass callback, direct PNG still readback and shutter raster replay queue.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "canvas_raster.h"
#import "../vendor/ui/ui_host_table.h"

#include <pthread.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// WindowShell exposes only 1x/2x. Its underlying Metal renderer takes the backing scale
// independently of point size, keeping CoreText's optical sizes, shaping and clipping intact.
static UiHostTable g_4x = UI_HOST_TABLE_INIT;

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_4x_open(uint32_t w_pt, uint32_t h_pt) {
    @autoreleasepool {
        UiMetal *m = ui_metal_create(NULL, w_pt, h_pt, 4.0f, true);
        if (!m) return 0;
        ui_metal_set_post_pass(m, bs_canvas_post_pass, NULL);
        uint64_t handle = ui_host_table_alloc(&g_4x, m);
        if (!handle) ui_metal_destroy(m);
        return handle;
    }
}

BLOODSHOT_EXPORT void bloodshot_canvas_4x_close(uint64_t handle) {
    UiMetal *m = ui_host_table_release(&g_4x, handle, NULL);
    if (m) {
        pthread_mutex_lock(&bs_cv_mu);
        if (g_replay.owner == handle) {
            if (g_cv.scale == 4.0f && (g_cv.av_handle || g_replay.batch || g_cv.mode != BS_CV_IDLE)) {
                g_cv.step_ok = false;
                bs_cv_end_frame_locked(false);
            }
            g_replay = (BsReplay){0};
        }
        pthread_mutex_unlock(&bs_cv_mu);
        ui_metal_destroy(m);
    }
}

// Image slots and font faces are part of the raster identity.
static void cv_invalidate_rasters(uint64_t handle) {
    pthread_mutex_lock(&bs_cv_mu);
    if (g_replay.owner == handle) g_replay.base.len = g_replay.layer.len = 0;
    pthread_mutex_unlock(&bs_cv_mu);
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_4x_font(
    uint64_t handle, uint32_t slot, const uint8_t *spec, uint64_t len, uint32_t weight
) {
    UI_HOST_BORROW(UiMetal, m, &g_4x, handle);
    @autoreleasepool {
        cv_invalidate_rasters(handle);
        return m && ui_metal_register_face(m, slot, spec, len, weight);
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_4x_image(
    uint64_t handle, uint32_t slot, const uint8_t *rgba, uint64_t len, uint32_t w, uint32_t h
) {
    UI_HOST_BORROW(UiMetal, m, &g_4x, handle);
    @autoreleasepool {
        cv_invalidate_rasters(handle);
        return m ? ui_metal_upload_image(m, slot, rgba, len, w, h) : 0;
    }
}

bool bs_canvas_4x_bind_video(uint64_t handle, uint64_t slot, CVPixelBufferRef pixels, uint32_t flags) {
    UI_HOST_BORROW(UiMetal, m, &g_4x, handle);
    return m && slot != 0 && slot <= UI_MAX_EXTERNAL && pixels &&
        ui_metal_set_external(m, (uint32_t)slot, ExternalSource_PixelBuffer, pixels, flags);
}

bool bs_canvas_4x_bind_texture(uint64_t handle, uint64_t slot, id<MTLTexture> tex, uint32_t flags) {
    UI_HOST_BORROW(UiMetal, m, &g_4x, handle);
    return m && slot != 0 && slot <= UI_MAX_EXTERNAL && tex &&
        ui_metal_set_external(m, (uint32_t)slot, ExternalSource_MetalTexture, (__bridge void *)tex, flags);
}

// Save flat stills directly, avoiding the post-pass canvas and a second full-size surface.
BLOODSHOT_EXPORT uint64_t bloodshot_canvas_4x_png(uint64_t handle, const uint8_t *path, uint64_t len) {
    UI_HOST_BORROW(UiMetal, m, &g_4x, handle);
    char name[4096];
    if (!m || !path || !len || len >= sizeof(name) || memchr(path, 0, len)) return 0;
    memcpy(name, path, len);
    name[len] = '\0';
    @autoreleasepool {
        return ui_metal_screenshot(m, name);
    }
}

// Only the first sample records. Match all borrowed bytes, including slice
// boundaries and the text table. Never defer a pass reading mutable CPU uploads:
// particles, puppet, large stamp buffers, icons and external images stay synchronous.
static bool cv_replay_locked(const void **data, const size_t *sizes, const ImageInst *images, uint64_t nm) {
    if (!g_cv.blur_on || g_cv.trace.active || g_cv.linear || (g_cv.mode != BS_CV_BASE && g_cv.mode != BS_CV_LAYER)
        || g_cv.particles.count || g_cv.puppet.count || (g_cv.mode == BS_CV_LAYER && g_cv.fx.count)
        || g_cv.sh_count * BS_SH_STRIDE * sizeof(float) > BS_SH_INLINE_BYTES
        || (uint64_t)g_cv.width * g_cv.height > 3840u * 2160u) return false;
    BsRaster *r = g_cv.mode == BS_CV_BASE ? &g_replay.base : &g_replay.layer;
    const bool first = (g_cv.blur_flags & BS_BLUR_FIRST) != 0u;
    if (first ? r->len != 0 : r->len == 0) return false;
    const size_t n = bs_raster_key(r->key, sizeof(r->key), first, data, sizes, BS_KEY_PARTS);
    if (!n) return false;
    if (first) {
        for (uint64_t i = 0; i < nm; i++)
            if (images[i].image & UI_IMAGE_EXTERNAL) return false;
        g_replay.record = r;
        r->len = n;
        return false;
    }
    if (n != r->len || !r->tex || r->tex.width != g_cv.width || r->tex.height != g_cv.height) return false;
    if (!g_replay.batch) g_replay.batch = [g_replay.queue commandBuffer];
    if (!g_replay.batch) return false;
    g_cv.step_ok = bs_cv_encode_flush(g_replay.batch, g_cv.mode, r->tex);
    g_cv.mode = BS_CV_IDLE;
    if (!g_cv.step_ok) {
        bs_cv_fail("4x GPU canvas replay encode failed");
        bs_cv_take_batch_locked();
    } else if (++g_replay.passes == BS_BATCH_PASSES) {
        bs_cv_submit_locked();
    }
    return true;
}

// The same offscreen submission as WindowShell. The canvas checks that each armed
// pass reached its post-pass hook; ui_metal_render_frame returns timing, not status.
BLOODSHOT_EXPORT void bloodshot_canvas_4x_flush(
    uint64_t handle, const QuadInst *quads, uint64_t nq, const TriInst *tris, uint64_t nt,
    const IconRun *icons, uint64_t ni, const TextRun *runs, uint64_t nr,
    const uint8_t *text, uint64_t len, const StrokeInst *strokes, uint64_t ns,
    const ImageInst *images, uint64_t nm, const ClipRect *clips, uint64_t nc
) {
    UI_HOST_BORROW(UiMetal, m, &g_4x, handle);
    if (!m || (nq | nt | ni | nr | ns | nm | nc) > UINT32_MAX) return;
    @autoreleasepool {
        pthread_mutex_lock(&bs_cv_mu);
        if (handle != g_replay.owner) {
            if (!bs_cv_submit_locked()) {
                pthread_mutex_unlock(&bs_cv_mu);
                return;
            }
            g_replay = (BsReplay){ .owner = handle };
        }
        if (!(nq | nt | ni | nr | ns | nm | nc) && bs_cv_try_empty_scene3d_base_locked()) {
            pthread_mutex_unlock(&bs_cv_mu);
            return;
        }
        if (!(nt | ni | nr | ns | nc) && nm == 1 && images && (!nq || quads) &&
            bs_cv_try_deep_video_sync_locked(quads, nq, images)) {
            pthread_mutex_unlock(&bs_cv_mu);
            return;
        }
        const size_t sizes[BS_KEY_PARTS] = {sizeof(sizes), nq * sizeof(*quads), nt * sizeof(*tris),
            nr * sizeof(*runs), len, ns * sizeof(*strokes), nm * sizeof(*images), nc * sizeof(*clips)};
        const void *data[BS_KEY_PARTS] = {sizes, quads, tris, runs, text, strokes, images, clips};
        if (!ni && cv_replay_locked(data, sizes, images, nm)) {
            pthread_mutex_unlock(&bs_cv_mu);
            return;
        }
        // Commit before UI encodes its next draw on this same queue. Its wait
        // normally covers both; a dropped draw or timeout still needs a drain.
        id<MTLCommandBuffer> batch = bs_cv_take_batch_locked();
        [batch commit];
        pthread_mutex_unlock(&bs_cv_mu);
        ui_metal_render_frame(m, quads, (uint32_t)nq, tris, (uint32_t)nt, icons, (uint32_t)ni,
            runs, (uint32_t)nr, text, len, strokes, (uint32_t)ns, images, (uint32_t)nm,
            clips, (uint32_t)nc, 0.0f, UI_METAL_FRAME_OFFSCREEN);
        char batch_err[BS_ERR_CAP] = {0};
        const bool batch_ok = !batch || bs_metal_wait(batch, "4x GPU canvas batch failed", batch_err, sizeof(batch_err));
        pthread_mutex_lock(&bs_cv_mu);
        if (!g_replay.draw || !bs_cv_completed_locked() || !batch_ok) {
            bs_cv_fail(batch_err[0] ? batch_err : "4x GPU canvas submission failed");
            g_cv.step_ok = false;
            if (g_replay.record) g_replay.record->len = 0;
        }
        g_replay.record = NULL;
        pthread_mutex_unlock(&bs_cv_mu);
    }
}
