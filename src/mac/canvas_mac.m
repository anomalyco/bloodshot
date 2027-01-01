// The GPU-resident post-pass canvas. Native shutter batches and pkg/ui's Metal post-pass hook
// (`blood_mac_set_post_pass`) both feed bs_cv_encode_flush with a command buffer and render target:
//
// Begin selects an AVAssetWriter IOSurface or a readback canvas and the shutter sample.
// Arm the base (ShaderStamp), visible layers (stamps, effects, LayerComp) and MacroLens HUD.
// Finish runs any remaining tails: MacroLens, shutter, CinemaGrade, and the final transfer
// into the pixel buffer, converting to straight alpha only for transparent ProRes.
//
// The tails run on the last flush's own command buffer (`is_final`), so a frame costs no extra
// commit, and a base flush with nothing to add feeds them the render target itself. The canvas is
// a `BsDualTex`: BGRA8Unorm and BGRA8Unorm_sRGB views over one shared buffer. A deep canvas
// (project frames) composites in floats instead and has its own tails (canvas_film_mac.m).
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "canvas_raster.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// What `bloodshot_canvas_arm_layer` returns.
enum { BS_ARM_FAILED = 0u, BS_ARM_FLUSH = 1u, BS_ARM_SKIP = 2u };

pthread_mutex_t bs_cv_mu = PTHREAD_MUTEX_INITIALIZER;
char bs_cv_err[BS_ERR_CAP];

// Records `msg` unless an earlier failure of this frame already explains it.
void bs_cv_fail(const char *msg) {
    if (bs_cv_err[0] == '\0') bs_err_set(bs_cv_err, sizeof(bs_cv_err), msg);
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_last_error(uint8_t *out_ptr, uint64_t out_len) {
    pthread_mutex_lock(&bs_cv_mu);
    const uint64_t n = bs_err_copy(bs_cv_err, sizeof(bs_cv_err), out_ptr, out_len);
    pthread_mutex_unlock(&bs_cv_mu);
    return n;
}

// The offscreen UI flush has a finite wait; its post-pass hook reports
// encoding, not completion. A long scatter can still be writing the frame
// when the flush returns. Observe the actual submission before another
// layer, a shutter tap, CPU readback or the encoder can take the surface.
bool bs_cv_completed_locked(void) {
    id<MTLCommandBuffer> cb = g_replay.draw;
    if (!cb) return g_cv.step_ok;
    g_replay.draw = nil;
    char err[BS_ERR_CAP];
    if (!bs_metal_wait(cb, "GPU canvas flush failed", err, sizeof(err))) {
        bs_cv_fail(err);
        g_cv.step_ok = false;
    }
    return g_cv.step_ok;
}

void bs_cv_end_frame_locked(bool ok) {
    if (g_replay.draw) ok = bs_cv_completed_locked() && ok;
    if (!ok) g_cv.step_ok = false;
    if (g_cv.av_handle != 0uLL) bs_av_mark_captured(g_cv.av_handle, ok);
    g_cv.av_handle = 0uLL;
    g_cv.av = (BsAvTarget){0};
    g_cv.isolation.active = g_cv.isolation.armed = 0;
    g_cv.mattes.count = 0;  // also called by begin, including after an aborted sample
    g_cv.linear_receipt = false;
    g_cv.av_linear_receipt = false;
    g_cv.deep_active = false;
    g_cv.mode = BS_CV_IDLE;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_begin(uint64_t av_handle, uint32_t blur_on, float blur_weight, uint32_t blur_flags) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        if (!blur_on || (blur_flags & BS_BLUR_FIRST)) {
            bs_cv_discard_locked();
            bs_cv_reset_replay(!blur_on);
            bs_fx_filtered_reset(&g_cv.fx.picture, !blur_on);
            g_replay.lens.source = nil;
        }
        bs_cv_end_frame_locked(false);
        bs_cv_err[0] = '\0';
        g_cv.step_ok = false;
        g_cv.tails_done = false;
        g_cv.negative_ready = false;
        g_cv.film_ready = false;
        g_cv.film_graded = false;
        const bool deep = (blur_flags & BS_CANVAS_DEEP) != 0u;
        const bool torn = blur_on && !(blur_flags & BS_BLUR_FIRST) && deep != g_cv.deep;
        if (torn) bs_cv_fail("a shutter cannot change canvas between its samples");
        g_cv.trace = (BsTrace){0};
        g_cv.trace_input = (BsScene3DInput){0};
        g_cv.cards = (BsCards){0};
        g_cv.exr_handle = 0;
        bs_exr_plate_clear_bound();
        bs_film_video_clear_bound();
        g_cv.blur_on = blur_on != 0u;
        g_cv.blur_weight = blur_weight;
        g_cv.blur_flags = blur_flags;
        g_cv.deep = deep;
        g_cv.deep_active = deep && !torn;
        ok = !torn;
        if (ok && av_handle != 0uLL && (ok = bs_av_stage_target(av_handle, &g_cv.av, bs_cv_err, sizeof(bs_cv_err)))) {
            g_cv.av_handle = av_handle;
            if ((g_cv.av.output != BS_OUT_BGRA8) != deep) {
                bs_cv_fail(deep ? "the float canvas needs an encoder opened for it"
                                : "this encoder takes only frames from the float canvas");
                bs_cv_end_frame_locked(false);
                ok = false;
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

static bool cv_ensure_textures(uint32_t w, uint32_t h) {
    if (!bs_dual_tex_ensure(&g_cv.frame, w, h) || (!g_cv.deep && !bs_dual_tex_ensure(&g_cv.alt, w, h))) {
        bs_cv_fail("failed allocating GPU canvas frame textures");
        return false;
    }
    if (g_cv.blur_on && !g_cv.deep && !(g_cv.blur_minmax && g_cv.blur_accum.width == w && g_cv.blur_accum.height == h)) {
        const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        g_cv.blur_accum = bs_metal_texture(bs_canvas_format(BS_CANVAS_SUM), w, h, bs_canvas_usage(BS_CANVAS_SUM), 1u);
        g_cv.blur_minmax = g_cv.blur_accum ? bs_metal_texture(MTLPixelFormatRG8Uint, w, h, rw, 1u) : nil;
        if (!g_cv.blur_minmax) {
            bs_cv_fail("failed allocating GPU canvas shutter textures");
            return false;
        }
    }
    if ((g_cv.av.dst && (g_cv.av.dst.width != w || g_cv.av.dst.height != h)) ||
        (g_cv.av.yuv_buf && (g_cv.av.yuv_w != w || g_cv.av.yuv_h != h))) {
        bs_cv_fail("AVAssetWriter IOSurface size differs from the GPU canvas");
        return false;
    }
    return true;
}

static bool cv_valid_rects(const float *rects_ptr, uint64_t rects_len, uint32_t rect_count) {
    if (rect_count <= (uint32_t)BS_SH_MAX_RECTS && (rect_count == 0u || (rects_ptr && rects_len >= (uint64_t)rect_count * BS_SH_STRIDE))) {
        return true;
    }
    bs_cv_fail("invalid ShaderStamp rect slice for the GPU canvas");
    return false;
}

static void cv_arm_locked(uint32_t mode, bool is_final, const float *rects_ptr, uint32_t rect_count) {
    g_cv.particles.count = 0;
    g_cv.puppet.count = 0;
    g_cv.sh_count = rect_count;
    if (rect_count > 0u) memcpy(g_cv.sh_rects, rects_ptr, (size_t)rect_count * BS_SH_STRIDE * sizeof(float));
    g_cv.is_final = is_final;
    g_cv.step_ok = false;
    g_cv.mode = mode;
}

static bool cv_arm_base(const BsCanvasBaseSpec *s) {
    const bool valid_scale = s->scale == 1.0f || s->scale == 2.0f || s->scale == 4.0f;
    const bool valid_size = s->width != 0u && s->height != 0u && s->width <= 16384u && s->height <= 16384u;
    // A 4x target already owns its hook; its WindowShell is for text measurement only.
    if (s->ui_host != 0uLL && valid_size && valid_scale && s->scale != 4.0f)
        blood_mac_set_post_pass(s->ui_host, bs_canvas_post_pass, NULL);
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        if (s->ui_host == 0uLL || !valid_size)
            bs_cv_fail("invalid ui_host or size in canvas_arm_base (expected 1..16384)");
        else if (!valid_scale)
            bs_cv_fail("invalid canvas scale in canvas_arm_base (expected 1, 2, or 4)");
        else if ((s->tails & BS_TAIL_LENS) != 0u && (!s->lens_ptr || s->lens_len < (uint64_t)BS_LP_COUNT))
            bs_cv_fail("MacroLens params shorter than 16 floats in canvas_arm_base");
        else if ((s->tails & BS_TAIL_CINEMA) != 0u && (!s->cinema_ptr ||
                 (s->cinema_len != BS_CINEMA_SLOTS && s->cinema_len != BS_PRINT_SLOTS)))
            bs_cv_fail("CinemaGrade expects 46 floats or 52 with Metal print optics");
        else if (cv_valid_rects(s->rects_ptr, s->rects_len, s->rect_count) && cv_ensure_textures(s->width, s->height)) {
            bs_cv_replay_owner(s->ui_host, s->width, s->height, s->tails);
            g_cv.width = s->width; g_cv.height = s->height;
            g_cv.scale = s->scale; g_cv.tails = s->tails;
            if ((s->tails & BS_TAIL_LENS) != 0u) memcpy(g_cv.lens_params, s->lens_ptr, sizeof(g_cv.lens_params));
            memset(g_cv.cinema_params, 0, sizeof(g_cv.cinema_params));
            g_cv.cinema_params[BS_CINEMA_STAR] = BS_CINEMA_STAR_INHERIT;
            g_cv.cinema_params[BS_CINEMA_HAL_TINT_R] = BS_CINEMA_HAL_TINT_INHERIT;
            g_cv.cinema_params[BS_CINEMA_HAL_TINT_G] = BS_CINEMA_HAL_TINT_INHERIT;
            g_cv.cinema_params[BS_CINEMA_HAL_TINT_B] = BS_CINEMA_HAL_TINT_INHERIT;
            g_cv.cinema_params[BS_CINEMA_SATURATION] = 1.0f;
            if ((s->tails & BS_TAIL_CINEMA) != 0u)
                memcpy(g_cv.cinema_params, s->cinema_ptr, s->cinema_len * sizeof(float));
            g_cv.cinema_seed = s->cinema_seed;
            ok = !g_cv.deep || bs_film_prepare(&g_cv, bs_cv_err, sizeof(bs_cv_err));
            if (ok) cv_arm_locked(BS_CV_BASE, s->is_final, s->rects_ptr, s->rect_count);
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_arm_base(
    uint64_t ui_host, uint32_t width, uint32_t height, float scale,
    const float *rects_ptr, uint64_t rects_len, uint32_t rect_count, uint32_t tails, uint32_t is_final,
    const float *lens_ptr, uint64_t lens_len, const float *cinema_ptr, uint64_t cinema_len, uint32_t cinema_seed
) {
    const BsCanvasBaseSpec spec = {
        .ui_host = ui_host, .width = width, .height = height, .scale = scale,
        .rects_ptr = rects_ptr, .rects_len = rects_len, .rect_count = rect_count,
        .tails = tails, .is_final = is_final != 0u, .lens_ptr = lens_ptr, .lens_len = lens_len,
        .cinema_ptr = cinema_ptr, .cinema_len = cinema_len, .cinema_seed = cinema_seed,
    };
    return cv_arm_base(&spec) ? 1uLL : 0uLL;
}

static bool cv_effects_locked(const float *words, uint64_t len) {
    if (!bs_fx_set(&g_cv.fx, words, len, bs_cv_err, sizeof(bs_cv_err))) return false;
    if (!g_cv.fx.surfaces.armed || g_cv.scale == 1) return true;
    bs_cv_fail("surface inserts require a 1x project canvas");
    return false;
}

// Arms one pre-comp layer flush. Returns BS_ARM_FLUSH (flush it), BS_ARM_SKIP (it shows nothing:
// skip the flush) or BS_ARM_FAILED.
BLOODSHOT_EXPORT uint64_t bloodshot_canvas_arm_layer(
    uint32_t has_fb_bounds,
    const float *fb_bounds_ptr, uint64_t fb_bounds_len,
    const float *rects_ptr, uint64_t rects_len, uint32_t rect_count,
    const float *layer_params_ptr, uint64_t layer_params_len,
    const float *effects_ptr, uint64_t effects_len,
    const TriInst *mesh_ptr, uint64_t mesh_len,
    uint32_t isolation, const float *outer_ptr, uint64_t outer_len,
    uint32_t is_final
) {
    pthread_mutex_lock(&bs_cv_mu);
    uint64_t res = BS_ARM_FAILED;
    @autoreleasepool {
        long box[4];
        MTLRegion copy_reg;
        g_cv.mesh.count = 0;
        if (!bs_cv_completed_locked()) {
            bs_cv_fail("previous GPU canvas flush did not complete");
        } else if (isolation && (!outer_ptr || outer_len != BS_LY_COUNT || outer_ptr[BS_LY_MATTE] != 0)) {
            bs_cv_fail("invalid isolated parent pose");
        } else if (!layer_params_ptr || layer_params_len < (uint64_t)BS_LY_COUNT) {
            bs_cv_fail("LayerComp params shorter than 16 floats in canvas_arm_layer");
        } else if (!bs_layer_valid_route(layer_params_ptr[BS_LY_MATTE])) {
            bs_cv_fail("invalid LayerComp matte route");
        } else if (has_fb_bounds != 0u && (!fb_bounds_ptr || fb_bounds_len < 4uLL)) {
            bs_cv_fail("fb_bounds shorter than 4 floats in canvas_arm_layer");
        } else if (!cv_effects_locked(effects_ptr, effects_len)
                   || !cv_valid_rects(rects_ptr, rects_len, rect_count)
                   || (mesh_len && !bs_mesh_upload(&g_cv.mesh, mesh_ptr, mesh_len, g_cv.scale, bs_cv_err, sizeof(bs_cv_err)))) {
            // The failing validator recorded why.
        } else if (g_cv.fx.reads_backdrop && layer_params_ptr[BS_LY_MATTE] < 0) {
            bs_cv_fail("light_wrap requires a painter layer, not a matte producer");
        } else if (!bs_canvas_layer_box(g_cv.width, g_cv.height, g_cv.scale, g_cv.fx.count != 0,
                                        has_fb_bounds != 0u, fb_bounds_ptr, rects_ptr, rect_count, &g_cv.fx.sparse, box)
                   || !bs_layer_plan_bounds(g_cv.width, g_cv.height, box[0], box[1], box[2], box[3], layer_params_ptr, &copy_reg)) {
            if (g_replay.background.record) g_replay.background = (BsBackground){0};
            res = BS_ARM_SKIP;
        } else if (rect_count > 0u && !bs_dual_tex_ensure(&g_cv.layer, g_cv.width, g_cv.height)) {
            bs_cv_fail("failed allocating the GPU canvas layer texture");
        } else {
            g_cv.ly_bx0 = box[0]; g_cv.ly_by0 = box[1];
            g_cv.ly_bx1 = box[2]; g_cv.ly_by1 = box[3];
            g_cv.ly_copy_reg = copy_reg;
            g_cv.isolation.armed = isolation;
            if (isolation) memcpy(g_cv.isolation.armed_pose, outer_ptr, sizeof(g_cv.isolation.armed_pose));
            memcpy(g_cv.ly_params, layer_params_ptr, sizeof(g_cv.ly_params));
            cv_arm_locked(BS_CV_LAYER, is_final != 0u, rects_ptr, rect_count);
            res = BS_ARM_FLUSH;
        }
    }
    if (res == BS_ARM_FAILED) g_cv.step_ok = false;
    pthread_mutex_unlock(&bs_cv_mu);
    return res;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_mesh_complete(void) {
    pthread_mutex_lock(&bs_cv_mu);
    g_cv.step_ok = bs_mesh_complete(&g_cv.mesh, bs_cv_err, sizeof(bs_cv_err)) && g_cv.step_ok;
    const bool ok = g_cv.step_ok;
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_arm_adjustment(
    float strength, int32_t route, const float *clear, uint64_t clear_len,
    const float *effects, uint64_t effects_len, uint32_t is_final
) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    if (!bs_cv_completed_locked() || g_cv.mode != BS_CV_IDLE) {
        bs_cv_fail("previous GPU canvas flush did not complete");
    } else if (!(strength > 0 && strength <= 1) || route < 0 || !bs_layer_valid_route((float)route)
               || !clear || clear_len != 4 || !effects_len) {
        bs_cv_fail("invalid canvas adjustment");
    } else if (!cv_effects_locked(effects, effects_len)) {
        // The effect validator recorded why.
    } else if (g_cv.fx.reads_backdrop) {
        bs_cv_fail("light_wrap requires a painter layer, not an adjustment");
    } else {
        g_cv.adjust_strength = strength;
        g_cv.adjust_route = (uint32_t)route;
        memcpy(g_cv.adjust_clear, clear, sizeof(g_cv.adjust_clear));
        cv_arm_locked(BS_CV_ADJUST, is_final != 0, NULL, 0);
        ok = true;
    }
    if (!ok) g_cv.step_ok = false;
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

// Arms the MacroLens HUD flush, always a frame's last.
BLOODSHOT_EXPORT uint64_t bloodshot_canvas_arm_hud(void) {
    pthread_mutex_lock(&bs_cv_mu);
    const bool ok = bs_cv_completed_locked();
    if (ok) {
        cv_arm_locked(BS_CV_HUD, true, NULL, 0u);
    } else {
        bs_cv_fail("previous GPU canvas flush did not complete");
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_finish(void) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        const bool blur_last = g_cv.blur_on && (g_cv.blur_flags & BS_BLUR_LAST) != 0u;
        const bool emits = !g_cv.blur_on || blur_last;
        const bool has_work = g_cv.linear || g_cv.isolation.active || (g_cv.tails & BS_TAIL_LENS) != 0u || g_cv.blur_on
            || (emits && ((g_cv.tails & BS_TAIL_CINEMA) != 0u || g_cv.av.dst != nil || g_cv.av.yuv_buf != nil || g_cv.deep));
        if (!bs_cv_completed_locked()) {
            bs_cv_fail("GPU canvas flush did not complete");
        } else if (g_cv.tails_done || !has_work) {
            ok = !emits || bs_cv_submit_locked();
        } else {
            // A skipped final layer still owes the shutter its tails.
            if (!g_replay.batch) g_replay.batch = [bs_metal_queue() commandBuffer];
            ok = g_replay.batch && bs_cv_encode_tails(g_replay.batch, nil, nil) && bs_cv_submit_locked();
        }
        if (ok && g_cv.linear_receipt && !bs_cv_verify_linear_receipt(&g_cv.frame, g_cv.width, g_cv.height)) {
            ok = false;
        }
        if (ok && g_cv.av_linear_receipt &&
            !bs_av_linear_receipt(g_cv.av_handle, g_cv.width, g_cv.height, true, bs_cv_err, sizeof(bs_cv_err))) {
            ok = false;
        }
        if (!ok) {
            g_cv.step_ok = false;
            g_replay.lens = (BsLensCache){0};
            bs_cv_discard_locked();
        }
        if (!ok || emits) bs_cv_reset_replay(!ok);
        bs_cv_end_frame_locked(ok);
        g_cv.negative_ready = ok && emits && g_cv.linear;
        g_cv.film_ready = ok && emits && g_cv.deep;
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}
