// Child composition slots and native shutter batching (background, filtered-prefix and still
// caches) for the post-pass GPU canvas.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "canvas_raster.h"

#include <pthread.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// The player renders a child before it starts the parent's exposure. Give each
// child a private canvas, including its LUTs, matte routes and shutter scratch.
// Keep the completed sRGB texture resident and bind it as premultiplied ink.
BsCanvas bs_cv_canvases[BS_COMP_MAX + 1];
static BsReplay g_replays_buf[BS_COMP_MAX + 1];
BsReplay *const bs_cv_replays = g_replays_buf;
uint32_t bs_cv_selected;

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_select(uint32_t slot) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = slot <= BS_COMP_MAX && (slot == 0 || (bs_cv_selected == 0 &&
        !g_cv.av_handle && g_cv.mode == BS_CV_IDLE && !g_replay.batch && !g_replay.inflight && !g_replay.draw));
    if (ok) bs_cv_selected = slot;
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT void bloodshot_canvas_release_children(void) {
    pthread_mutex_lock(&bs_cv_mu);
    bs_cv_selected = 0;
    for (unsigned i = 1; i <= BS_COMP_MAX; ++i) {
        if (bs_cv_replays[i].inflight) {
            char err[BS_ERR_CAP];
            if (!bs_metal_wait(bs_cv_replays[i].inflight, "GPU canvas child shutter batch failed", err, sizeof(err))) {
                bs_cv_fail(err);
            }
        }
        bs_cv_canvases[i] = (BsCanvas){0};
        bs_cv_replays[i] = (BsReplay){0};
    }
    pthread_mutex_unlock(&bs_cv_mu);
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_bind_child(uint32_t child, uint64_t host, uint64_t slot) {
    pthread_mutex_lock(&bs_cv_mu);
    id<MTLTexture> texture = child && child <= BS_COMP_MAX && bs_cv_selected == 0
        ? bs_cv_canvases[child].frame.srgb : nil;
    pthread_mutex_unlock(&bs_cv_mu);
    return texture && blood_mac_set_external_texture(host, slot, ExternalSource_MetalTexture,
        (uintptr_t)(__bridge void *)texture, UI_EXT_PREMULTIPLIED);
}

// Native draws and the 4x replay path share the same eight-pass limit, abort on
// restart and final output drain.
id<MTLCommandBuffer> bs_cv_take_batch_locked(void) {
    id<MTLCommandBuffer> cb = g_replay.batch;
    g_replay.batch = nil;
    g_replay.passes = 0;
    return cb;
}

static void cv_filtered_commit_locked(void);

static bool cv_wait_cb(id<MTLCommandBuffer> cb) {
    if (!cb) return true;
    char err[BS_ERR_CAP];
    if (bs_metal_wait(cb, "GPU canvas shutter batch failed", err, sizeof(err))) return true;
    bs_cv_fail(err);
    g_cv.step_ok = false;
    g_replay.stills.coverage = (MTLRegion){0};
    return false;
}

// UI draws run on another queue. Drain both buffers even if the first failed.
bool bs_cv_submit_locked(void) {
    id<MTLCommandBuffer> cb = bs_cv_take_batch_locked();
    [cb commit];
    const bool ok = cv_wait_cb(g_replay.inflight);
    g_replay.inflight = nil;
    return cv_wait_cb(cb) && ok;
}

// An abandoned exposure may have submitted work before a later arm failed.
void bs_cv_discard_locked(void) {
    // A failed or abandoned shutter never reaches the last tap's phase reset.
    if (g_cv.blur_on && !g_cv.deep) bs_blur_end_phase();
    bs_cv_take_batch_locked();
    (void)cv_wait_cb(g_replay.inflight);
    g_replay.inflight = nil;
    g_replay.stills.coverage = (MTLRegion){0};
    if (g_cv.fx.picture.active >= 0) {
        g_cv.fx.picture.keep = 0;
        cv_filtered_commit_locked();
    }
}

static bool cv_batchable(const QuadInst *quads, uint64_t nq, const TriInst *tris, uint64_t nt, uint64_t other) {
    if (!g_cv.blur_on || g_cv.trace.count || g_cv.linear || g_cv.scale != 1.0f || g_cv.tails || g_cv.sh_count || other ||
        (g_cv.mode != BS_CV_BASE && g_cv.mode != BS_CV_LAYER && g_cv.mode != BS_CV_ADJUST) ||
        (uint64_t)g_cv.width * g_cv.height > 3840u * 2160u ||
        (g_cv.mode == BS_CV_LAYER && (g_cv.mesh.count || g_cv.puppet.count))) return false;

    // GPU emitters bind copied parameters. CPU particles, like meshes and puppets,
    // reuse shared uploads which the next arm is free to overwrite.
    for (uint32_t i = 0; i < g_cv.particles.count; ++i) {
        if (!g_cv.particles.draws[i].emitter.count) return false;
    }
    // Quads must fit inline. Bound the combined geometry to 1024 triangles' worth.
    if ((nq && !quads) || (nt && !tris)) return false;
    const size_t budget = 1024 * sizeof(*tris);
    if (nq > BS_SH_INLINE_BYTES / sizeof(*quads) || nt > (budget - nq * sizeof(*quads)) / sizeof(*tris)) return false;
    for (uint64_t i = 0; i < nq; ++i) {
        // Bit 5 (UI_FLAG_CLIP_INDEX = 32) indexes the UI clip table, which bs_batch_raster omits.
        if (quads[i].flags & (BS_UI_OVERLAY | 32u)) return false;
    }
    for (uint64_t i = 0; i < nt; ++i) {
        if (tris[i].meta[0] != UINT32_MAX || (tris[i].meta[1] & BS_UI_OVERLAY)) return false;
    }
    return true;
}

// The native draws use one ordered queue. Let Metal execute up to one batch
// ahead of the CPU; the next submit still observes any earlier GPU failure.
static bool cv_kick_batch_locked(void) {
    id<MTLCommandBuffer> cb = bs_cv_take_batch_locked();
    if (!cb) return true;
    [cb commit];
    id<MTLCommandBuffer> prev = g_replay.inflight;
    g_replay.inflight = cb;
    return cv_wait_cb(prev);
}

// Restore on the same queue as the current shutter. Its snapshot can still be
// in this batch: a separate synchronous copy would read the previous frame.
BLOODSHOT_EXPORT uint64_t bloodshot_canvas_background(const QuadInst *base, uint64_t nb, const QuadInst *layer,
                                                  uint64_t nq, const TriInst *tris, uint64_t nt,
                                                  const float *params, uint64_t np, const ImageInst *images,
                                                  uint64_t ni, const uint64_t *picture, uint64_t nk,
                                                  const float *effects, uint64_t ne) {
    pthread_mutex_lock(&bs_cv_mu);
    bool hit = false;
    @autoreleasepool {
        const bool first = (g_cv.blur_flags & BS_BLUR_FIRST) != 0;
        if (g_cv.blur_on && g_cv.mode == BS_CV_BASE && g_cv.scale == 1 && !g_cv.av.straight_alpha
            && !g_cv.tails && !g_cv.sh_count && !g_cv.is_final
            && bs_background_match(&g_replay.background, g_replay.batch, g_replay.inflight, first,
                                   &g_cv, base, nb, layer, nq, tris, nt, params, np,
                                   images, ni, picture, nk, effects, ne)) {
            id<MTLCommandBuffer> cb = g_replay.batch ?: [bs_metal_queue() commandBuffer];
            // If encoding the optional blit fails, both original passes run instead.
            if (cb && bs_background_copy(cb, &g_cv, true)) {
                g_cv.linear = false; // restored raster skips the base flush
                g_replay.batch = cb;
                g_cv.mode = BS_CV_IDLE;
                g_cv.step_ok = ++g_replay.passes < BS_BATCH_PASSES || cv_kick_batch_locked();
                hit = true;
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return hit;
}

static bool cv_filtered_ready(const BsFilteredSlot *s) {
    return s->valid && s->texture && s->draw &&
        (s->draw == g_replay.batch || s->draw == g_replay.inflight ||
         s->draw.status == MTLCommandBufferStatusCompleted);
}

static void cv_filtered_commit_locked(void) {
    BsFiltered *pool = &g_cv.fx.picture;
    if (pool->active >= 0 && pool->active < BS_FILTERED_SLOTS) {
        BsFilteredSlot *s = &pool->slots[pool->active];
        if (g_cv.step_ok && pool->keep && s->draw) {
            s->valid = true;
        } else {
            s->len = 0;
            s->draw = nil;
            s->valid = false;
            if ((unsigned)pool->active + 1 == pool->count) pool->count--;
        }
    }
    pool->keep = 0;
    pool->active = -1;
}

// Lookup or arm a bounded RGBA32F filtered-prefix slot for this exposure.
// The caller sets resume only when it actually submits a hit.
static id<MTLTexture> cv_filtered_probe_locked(const void **data, const size_t *sizes, unsigned parts, uint32_t end) {
    if (g_replay.background.record && g_cv.ly_params[BS_LY_MATTE] >= 0) return nil;
    BsFiltered *pool = &g_cv.fx.picture;
    uint8_t tmp[2048];
    const size_t len = bs_raster_key(tmp, sizeof(tmp), true, data, sizes, parts);
    if (!len) return nil;
    for (unsigned i = 0; i < pool->count; ++i) {
        BsFilteredSlot *s = &pool->slots[i];
        if (s->len == len && !memcmp(s->key, tmp, len) && cv_filtered_ready(s)) return s->texture;
    }
    if (!(g_cv.blur_flags & BS_BLUR_FIRST) || (g_cv.blur_flags & BS_BLUR_LAST) ||
        pool->count >= BS_FILTERED_SLOTS) return nil;
    // Same format and dimensions for every slot. Count Metal's actual tiled
    // allocation, not width*height: a single UHD texture occupies 128.5 MiB.
    if (pool->count && (pool->count + 1) * pool->slots[0].texture.allocatedSize > BS_FILTERED_BYTES) return nil;
    BsFilteredSlot *s = &pool->slots[pool->count];
    if (!bs_canvas_texture_ensure(&g_cv, &s->texture, BS_CANVAS_FILTERED) ||
        (pool->count + 1) * s->texture.allocatedSize > BS_FILTERED_BYTES) {
        s->texture = nil;
        return nil;
    }
    memcpy(s->key, tmp, len);
    s->len = len;
    s->valid = false;
    s->draw = nil;
    pool->active = (int)pool->count;
    pool->keep = end;
    pool->count++;
    return nil;
}

static bool cv_filtered_locked(uint64_t source, uint64_t picture, uint32_t orientation,
                               const ImageInst *image, const QuadInst *quad, uint64_t nq) {
    if (g_cv.mode != BS_CV_LAYER || !g_cv.blur_on || g_cv.scale != 1 || g_cv.tails ||
        g_cv.sh_count || g_cv.mesh.count || g_cv.puppet.count || g_cv.particles.count ||
        (uint64_t)g_cv.width * g_cv.height > 3840u * 2160u) return false;
    BsFxStack *fx = &g_cv.fx;
    const uint32_t end = bs_fx_picture_prefix(fx);
    if (!end) return false;
    const uint64_t hdr[] = {1uLL, source, picture, orientation, g_cv.width, g_cv.height, end, nq};
    const void *data[] = {hdr, image, quad, fx->words, fx->amount};
    const size_t sizes[] = {sizeof(hdr), sizeof(*image), nq * sizeof(*quad),
                            end * sizeof(fx->words[0]), end * sizeof(fx->amount[0])};
    id<MTLTexture> tex = cv_filtered_probe_locked(data, sizes, 5, end);
    if (!tex) return false;
    if (!g_replay.batch) g_replay.batch = [bs_metal_queue() commandBuffer];
    if (!g_replay.batch) return false;
    fx->picture.resume = end;
    g_cv.step_ok = bs_cv_encode_flush(g_replay.batch, BS_CV_LAYER, tex);
    g_cv.mode = BS_CV_IDLE;
    if (!g_cv.step_ok) { bs_cv_take_batch_locked(); g_replay.stills.coverage = (MTLRegion){0}; }
    else if (++g_replay.passes == BS_BATCH_PASSES) cv_kick_batch_locked();
    return true;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_filtered(uint64_t source, uint64_t picture, uint32_t orientation,
                                                const ImageInst *image, uint64_t ni, const QuadInst *quad, uint64_t nq) {
    pthread_mutex_lock(&bs_cv_mu);
    bool handled;
    @autoreleasepool {
        handled = ni == 1 && image && nq <= 8 && (!nq || quad) &&
            cv_filtered_locked(source, picture, orientation, image, quad, nq);
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return handled;
}

static bool cv_batch_target_locked(void) {
    id<MTLTexture> old = g_cv.batch_target;
    const bool ok = bs_canvas_texture_ensure(&g_cv, &g_cv.batch_target, BS_CANVAS_RASTER);
    if (g_cv.batch_target != old) g_replay.stills.coverage = (MTLRegion){0};
    return ok;
}

static bool cv_still_restore(id<MTLCommandBuffer> cb, const BsStillRaster *s) {
    const MTLRegion roi = s->region;
    if (roi.size.width == g_cv.width && roi.size.height == g_cv.height)
        return bs_cv_encode_flush(cb, BS_CV_LAYER, s->tex);
    if (!cv_batch_target_locked()) return false;
    // Successive same-size masks overwrite the only non-clear rectangle.
    if (memcmp(&g_replay.stills.coverage, &roi, sizeof(roi)) &&
        !bs_batch_raster(cb, g_cv.batch_target, NULL, 0, NULL, 0, bs_cv_err, sizeof(bs_cv_err))) return false;
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "shutter matte", bs_cv_err, sizeof(bs_cv_err));
    if (!blit) return false;
    [blit copyFromTexture:s->tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:roi.size
                toTexture:g_cv.batch_target destinationSlice:0 destinationLevel:0 destinationOrigin:roi.origin];
    [blit endEncoding];
    g_replay.stills.coverage = (MTLRegion){0};
    if (!bs_cv_encode_flush(cb, BS_CV_LAYER, g_cv.batch_target)) return false;
    g_replay.stills.coverage = roi;
    return true;
}

void bs_cv_reset_replay(bool release) {
    g_replay.base.len = g_replay.layer.len = 0;
    g_replay.background = (BsBackground){0};
    bs_stills_reset(&g_replay.stills, release);
}

void bs_cv_replay_owner(uint64_t host, uint32_t width, uint32_t height, uint32_t tails) {
    if ((tails & BS_TAIL_LENS) || width != g_cv.width || height != g_cv.height || host != g_replay.stills.host) {
        g_replay.background = (BsBackground){0};
        bs_stills_reset(&g_replay.stills, true);
        bs_fx_filtered_reset(&g_cv.fx.picture, true);
        g_replay.stills.host = host;
    }
}

// A child composition shown at its own size, alone on its layer. Its finished frame is still in
// floats, so lay that on the parent instead of drawing the rounded copy through the UI.
static id<MTLTexture> cv_child_picture(const QuadInst *quads, uint64_t nq, const ImageInst *image, uint64_t child) {
    static const float full_uv[4] = {0, 0, 1, 1};
    static const uint64_t bound[3] = {1, 1, 0};  // an external picture; which one is `child`
    const float full[4] = {0, 0, (float)g_cv.width, (float)g_cv.height};
    const bool is_exr = (child >> 32) == 1u;
    if ((bs_cv_selected && !is_exr) || !g_cv.deep || g_cv.mode != BS_CV_LAYER || g_cv.scale != 1.0f ||
        !child || (!is_exr && child > BS_COMP_MAX) || !(image->image & UI_IMAGE_EXTERNAL) || g_cv.fx.picture.active >= 0 ||
            g_cv.sh_count || g_cv.mesh.count || g_cv.puppet.count || g_cv.particles.count ||
        !bs_still_only(image, quads, nq, bound, 3) ||
        memcmp(&image->rect, full, sizeof(full)) || memcmp(&image->uv, full_uv, sizeof(full_uv))) return nil;
    static const float none[4];
    if (memcmp(&image->clip, none, sizeof(none)) && memcmp(&image->clip, full, sizeof(full))) return nil;
    for (unsigned i = 0; i < 4; ++i)
        if (image->tint[i] != 1) return nil;
    id<MTLTexture> t = is_exr ? bs_exr_plate_bound_tex((uint32_t)child) : bs_film_finished(&bs_cv_canvases[child]);
    return t.width == g_cv.width && t.height == g_cv.height ? t : nil;
}

// A >8-bit video plate bound as linear, premultiplied RGBA16Float on a deep canvas,
// alone on the base pass or a pre-comp layer. Bypass pkg/ui's BGRA8Unorm_sRGB target
// so 10..16-bit precision survives into compositing, effects, shutter and CinemaGrade.
static id<MTLTexture> cv_deep_video_picture(const QuadInst *quads, uint64_t nq,
                                            const ImageInst *image, bool *exact) {
    static const uint64_t bound[3] = {1, 1, 0};
    if (!g_cv.deep || !image || !(image->image & UI_IMAGE_EXTERNAL) || g_cv.scale <= 0.0f ||
        g_cv.sh_count || g_cv.particles.count) return nil;
    if (g_cv.mode == BS_CV_BASE) {
        if (g_cv.trace.count || g_cv.cards.count || g_cv.cards.flat || g_cv.exr_handle) return nil;
    } else if (g_cv.mode == BS_CV_LAYER) {
        if (g_cv.mesh.count || g_cv.puppet.count) return nil;
    } else {
        return nil;
    }
    if (!bs_still_only(image, quads, nq, bound, 3)) return nil;
    id<MTLTexture> t = bs_film_video_bound_tex(image->image & ~UI_IMAGE_EXTERNAL);
    if (!t) return nil;
    static const float full_uv[4] = {0, 0, 1, 1};
    static const float none[4] = {0, 0, 0, 0};
    const float full[4] = {0, 0, (float)g_cv.width / g_cv.scale, (float)g_cv.height / g_cv.scale};
    bool unit_tint = true;
    for (unsigned i = 0; i < 4; ++i)
        if ((float)image->tint[i] != 1.0f) unit_tint = false;
    *exact = unit_tint && t.width == g_cv.width && t.height == g_cv.height &&
        !memcmp(&image->rect, full, sizeof(full)) &&
        !memcmp(&image->uv, full_uv, sizeof(full_uv)) &&
        (!memcmp(&image->clip, none, sizeof(none)) || !memcmp(&image->clip, full, sizeof(full)));
    return t;
}

static bool cv_encode_deep_video_locked(id<MTLCommandBuffer> cb, uint32_t mode,
                                        id<MTLTexture> tex, const ImageInst *image, bool exact) {
    id<MTLTexture> src = tex;
    if (!exact) {
        id<MTLTexture> dst = mode == BS_CV_BASE ? g_cv.film : g_cv.film_layer;
        if (!bs_film_sample_plate(&g_cv, cb, tex, dst, image, bs_cv_err, sizeof(bs_cv_err))) return false;
        src = dst;
    }
    return bs_cv_encode_flush(cb, mode, src);
}

bool bs_cv_try_deep_video_sync_locked(const QuadInst *quads, uint64_t nq, const ImageInst *image) {
    bool exact = false;
    id<MTLTexture> tex = cv_deep_video_picture(quads, nq, image, &exact);
    if (!tex) return false;
    const uint32_t mode = g_cv.mode;
    g_cv.mode = BS_CV_IDLE;
    if (!bs_cv_submit_locked()) return true;
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    if (!cb) {
        bs_cv_fail("GPU canvas command buffer unavailable");
        g_cv.step_ok = false;
        return true;
    }
    if (!cv_encode_deep_video_locked(cb, mode, tex, image, exact)) {
        bs_cv_fail("GPU canvas deep video encode failed");
        g_cv.step_ok = false;
        return true;
    }
    char err[BS_ERR_CAP];
    g_cv.step_ok = bs_metal_finish(cb, "GPU canvas deep video flush failed", err, sizeof(err));
    if (!g_cv.step_ok) bs_cv_fail(err);
    return true;
}

// A Scene3D base pass with no 2D UI primitives or particles only needs a transparent
// overlay. Encode it directly on the canvas queue so pkg/ui never opens a Metal raster
// render pass just to clear the offscreen target to zero. Returns true when consumed,
// including on failure so a failed pass is never hidden by a fallback UI draw.
bool bs_cv_try_empty_scene3d_base_locked(void) {
    if (g_cv.mode != BS_CV_BASE || g_cv.trace.count == 0 || g_cv.particles.count) return false;
    g_cv.mode = BS_CV_IDLE;
    if (!bs_cv_submit_locked()) return true;
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    if (!cb) {
        bs_cv_fail("GPU canvas command buffer unavailable");
        g_cv.step_ok = false;
        return true;
    }
    if (!bs_cv_encode_flush(cb, BS_CV_BASE, nil)) {
        bs_cv_fail("GPU canvas base encode failed");
        g_cv.step_ok = false;
        return true;
    }
    char err[BS_ERR_CAP];
    g_cv.step_ok = bs_metal_finish(cb, "GPU canvas flush failed", err, sizeof(err));
    if (!g_cv.step_ok) bs_cv_fail(err);
    return true;
}

// Return zero only to request a synchronous UI draw. A failed batch is consumed:
// its missing passes must fail the frame, never be hidden by a successful fallback.
BLOODSHOT_EXPORT uint64_t bloodshot_canvas_try_batch(const QuadInst *quads, uint64_t nq,
                                                const TriInst *tris, uint64_t nt,
                                                const ImageInst *images, uint64_t nm, uint64_t other,
                                                const uint64_t *picture, uint64_t nk) {
    pthread_mutex_lock(&bs_cv_mu);
    bool handled = true;
    @autoreleasepool {
        const bool bad_slices = (nq && !quads) || (nt && !tris) || (nm && !images) || (nk && !picture);
        id<MTLTexture> child = !bad_slices && nm == 1 && !nt && !other && nk == 3 && !picture[0] && !picture[1]
            ? cv_child_picture(quads, nq, images, picture[2]) : nil;
        bool deep_exact = false;
        id<MTLTexture> deep_video = !bad_slices && !child && nm == 1 && !nt && !other
            ? cv_deep_video_picture(quads, nq, images, &deep_exact) : nil;
        const bool native = child || deep_video || (!bad_slices && cv_batchable(quads, nq, tris, nt, other));
        const bool still = native && !child && !deep_video && nm == 1 && !nt && !g_cv.particles.count && g_cv.mode == BS_CV_LAYER &&
            bs_still_only(images, quads, nq, picture, nk);
        const BsStillRaster *hit = still ? bs_still_lookup(&g_replay.stills, images, picture) : NULL;
        if (!bad_slices && !nq && !nt && !nm && !other && bs_cv_try_empty_scene3d_base_locked()) {
            // Consumed directly on the canvas queue (g_cv.mode is already BS_CV_IDLE).
        } else if (!native || (nm && !hit && !child && !deep_video)) {
            if (bad_slices) bs_err_set(bs_cv_err, sizeof(bs_cv_err), "invalid GPU canvas batch slice");
            // The UI uses its own queue. Finish our writes before its hook reads them.
            handled = !bs_cv_submit_locked();
            if (!handled && still && (g_cv.blur_flags & BS_BLUR_FIRST) && !(g_cv.blur_flags & BS_BLUR_LAST))
                bs_still_arm(&g_replay.stills, images, picture, g_cv.width, g_cv.height);
        } else {
            // An adjustment reads the stack so far, never the layer raster.
            const bool adjust = g_cv.mode == BS_CV_ADJUST;
            if (!g_replay.batch) g_replay.batch = [bs_metal_queue() commandBuffer];
            id<MTLCommandBuffer> cb = g_replay.batch;
            if (child) {
                g_cv.step_ok = cb && bs_cv_encode_flush(cb, BS_CV_LAYER, child);
            } else if (deep_video) {
                g_cv.step_ok = cb && cv_encode_deep_video_locked(cb, g_cv.mode, deep_video, images, deep_exact);
                if (g_cv.mode == BS_CV_LAYER && g_cv.fx.picture.active >= 0) cv_filtered_commit_locked();
            } else if (hit) {
                g_cv.step_ok = cb && cv_still_restore(cb, hit);
                if (g_cv.fx.picture.active >= 0) cv_filtered_commit_locked();
            } else {
                id<MTLTexture> cached = nil;
                uint32_t end = 0;
                if (!adjust && g_cv.mode == BS_CV_LAYER && g_cv.fx.count && !g_cv.particles.count) {
                    end = bs_fx_picture_prefix(&g_cv.fx);
                    if (end) {
                        const uint64_t hdr[] = {2uLL, g_cv.width, g_cv.height, end, nq, nt};
                        const void *data[] = {hdr, quads, tris, g_cv.fx.words, g_cv.fx.amount};
                        const size_t sizes[] = {sizeof(hdr), nq * sizeof(*quads), nt * sizeof(*tris),
                                                end * sizeof(g_cv.fx.words[0]), end * sizeof(g_cv.fx.amount[0])};
                        cached = cv_filtered_probe_locked(data, sizes, 5, end);
                    }
                }
                if (cached) {
                    g_cv.fx.picture.resume = end;
                    g_cv.step_ok = cb && bs_cv_encode_flush(cb, BS_CV_LAYER, cached);
                } else {
                    if (!adjust) g_replay.stills.coverage = (MTLRegion){0};
                    g_cv.step_ok = cb && (adjust || (cv_batch_target_locked() &&
                        bs_batch_raster(cb, g_cv.batch_target, quads, nq, tris, nt, bs_cv_err, sizeof(bs_cv_err)))) &&
                        bs_cv_encode_flush(cb, g_cv.mode, g_cv.batch_target);
                    if (g_cv.fx.picture.active >= 0) cv_filtered_commit_locked();
                }
            }
            if (!g_cv.step_ok) {
                bs_cv_fail("GPU canvas batch encode failed");
                bs_cv_take_batch_locked();
                g_replay.stills.coverage = (MTLRegion){0};
            } else if (++g_replay.passes == BS_BATCH_PASSES) {
                cv_kick_batch_locked();
            }
        }
        if (handled) g_cv.mode = BS_CV_IDLE;
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return handled;
}

// Offscreen present returns a duration, even on timeout. Drain a late draw before
// another queue touches the canvas or the caller releases an external texture.
BLOODSHOT_EXPORT void bloodshot_canvas_ui_done(void) {
    pthread_mutex_lock(&bs_cv_mu);
    if (!g_replay.draw || !bs_cv_completed_locked()) {
        bs_cv_fail("GPU canvas UI submission did not complete");
        g_cv.step_ok = false;
        g_cv.mode = BS_CV_IDLE;
    }
    if (g_cv.fx.picture.active >= 0) cv_filtered_commit_locked();
    pthread_mutex_unlock(&bs_cv_mu);
}
