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
#import "pathtrace_oidn.h"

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

static bool cv_blit(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to, MTLRegion reg) {
    char err[BS_ERR_CAP];
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "GPU canvas", err, sizeof(err));
    if (!blit) {
        bs_cv_fail(err);
        return false;
    }
    [blit copyFromTexture:from sourceSlice:0 sourceLevel:0 sourceOrigin:reg.origin sourceSize:reg.size
                toTexture:to destinationSlice:0 destinationLevel:0 destinationOrigin:reg.origin];
    [blit endEncoding];
    return true;
}

// Snapshot before any post work. A failed optional allocation just disables reuse.
static bool cv_record_locked(id<MTLCommandBuffer> cb, id<MTLTexture> src) {
    BsRaster *r = g_replay.record;
    if (!r) return true;
    g_replay.queue = cb.commandQueue;
    if (!r->tex || r->tex.width != src.width || r->tex.height != src.height) {
        r->tex = bs_metal_texture(src.pixelFormat, g_cv.width, g_cv.height,
                                  MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView, 1u);
    }
    if (!r->tex) {
        r->len = 0;
        return true;
    }
    return cv_blit(cb, src, r->tex, MTLRegionMake2D(0, 0, g_cv.width, g_cv.height));
}

static bool cv_encode_shader(id<MTLCommandBuffer> cb, const BsDualTex *t) {
    if (g_cv.sh_count == 0u) return true;
    // An ink stamp can read the current linear exposure for transmitted
    // light. A flat canvas never inherits the previous frame's plate.
    id<MTLTexture> plate = g_cv.linear ? g_cv.exposure.plate.tex : nil;
    return bs_shader_encode_buf(cb, t->buf, plate, (uint32_t)(t->bpr / 4u), g_cv.width, g_cv.height, g_cv.scale,
                                g_cv.sh_rects, g_cv.sh_count, bs_cv_err, sizeof(bs_cv_err));
}

// A pass wrote `dst`: the frame is now in the pixel buffer, or in `alt`, which becomes the canvas.
static void cv_wrote(id<MTLTexture> dst, id<MTLTexture> av_dst, id<MTLTexture> __strong *cur, bool *in_av) {
    if (dst == av_dst) {
        *in_av = true;
        return;
    }
    const BsDualTex t = g_cv.frame;
    g_cv.frame = g_cv.alt;
    g_cv.alt = t;
    *cur = nil;
}

static void cv_mark_linear_receipt(const BsDualTex *t, uint32_t w, uint32_t h) {
    uint8_t *base = (uint8_t *)t->buf.contents;
    const uint32_t xs[2] = { 0u, w - 1u };
    const uint32_t ys[2] = { 0u, h - 1u };
    for (unsigned yi = 0u; yi < 2u; ++yi)
        for (unsigned xi = 0u; xi < 2u; ++xi)
            base[(size_t)ys[yi] * t->bpr + (size_t)xs[xi] * 4u + 3u] = 0u;
}

static bool cv_verify_linear_receipt(const BsDualTex *t, uint32_t w, uint32_t h) {
    const uint8_t *base = (const uint8_t *)t->buf.contents;
    const uint32_t xs[2] = { 0u, w - 1u };
    const uint32_t ys[2] = { 0u, h - 1u };
    for (unsigned yi = 0u; yi < 2u; ++yi) {
        for (unsigned xi = 0u; xi < 2u; ++xi) {
            if (base[(size_t)ys[yi] * t->bpr + (size_t)xs[xi] * 4u + 3u] != 255u) {
                if (!bs_cv_err[0]) {
                    snprintf(bs_cv_err, sizeof(bs_cv_err),
                             "GPU canvas linear resolve left (%u,%u) unwritten (%ux%u)",
                             xs[xi], ys[yi], w, h);
                }
                return false;
            }
        }
    }
    return true;
}

static bool cv_select_isolation(id<MTLCommandBuffer> cb, uint32_t group) {
    return bs_isolation_select(&g_cv, group, cb, bs_cv_err, sizeof(bs_cv_err));
}

// The tails, in order: MacroLens, the shutter, CinemaGrade, then the copy into the encoder's
// pixel buffer if no pass wrote there. `base` (an sRGB render target) is the picture when given,
// else `g_cv.frame` is; `hud` is MacroLens's upright HUD. Each pass writes the pixel buffer
// directly when it is the frame's last, else `g_cv.alt`, which becomes the frame.
static bool cv_encode_tails(id<MTLCommandBuffer> cb, id<MTLTexture> base, id<MTLTexture> hud) {
    if (g_cv.isolation.active && !cv_select_isolation(cb, 0)) return false;
    if (g_cv.deep) {
        g_cv.tails_done = bs_film_tails(&g_cv, cb, bs_cv_err, sizeof(bs_cv_err));
        return g_cv.tails_done;
    }
    const uint32_t w = g_cv.width, h = g_cv.height;
    const bool blur_last = g_cv.blur_on && (g_cv.blur_flags & BS_BLUR_LAST) != 0u;
    const bool emits = !g_cv.blur_on || blur_last;  // this pass ends with the finished frame
    const bool run_lens = (g_cv.tails & BS_TAIL_LENS) != 0u;
    const bool run_cinema = emits && (g_cv.tails & BS_TAIL_CINEMA) != 0u;
    // Keep premultiplied light through every effect. Only the final transfer into a
    // transparent ProRes buffer converts to straight alpha.
    id<MTLTexture> av_dst = emits && !g_cv.av.straight_alpha ? g_cv.av.dst : nil;
    id<MTLTexture> cur = base;  // nil: g_cv.frame
    bool in_av = false;
    BsLensCache *cache = run_lens && g_cv.blur_on ? &g_replay.lens : NULL;
    if (!cache && g_replay.lens.mid) g_replay.lens = (BsLensCache){0};
    if (run_lens) {
        id<MTLTexture> dst = (av_dst && !g_cv.linear && !g_cv.blur_on && !run_cinema) ? av_dst : g_cv.alt.unorm;
        if (!bs_lens_encode_tex(cb, cur ?: g_cv.frame.srgb, hud, dst, w, h, g_cv.lens_params, cur == nil,
                                cache, g_cv.blur_flags, bs_cv_err, sizeof(bs_cv_err))) return false;
        cv_wrote(dst, av_dst, &cur, &in_av);
    }
    if (g_cv.linear) {
        id<MTLTexture> plate = g_cv.exposure.plate.tex;
        id<MTLTexture> ink = cur ? cur : g_cv.frame.srgb;
        if (g_cv.blur_on) {
            if (!bs_exposure_add(cb, &g_cv.exposure, ink, g_cv.blur_accum, g_cv.blur_weight,
                                 (g_cv.blur_flags & BS_BLUR_FIRST) != 0, bs_cv_err, sizeof(bs_cv_err))) return false;
            plate = g_cv.blur_accum;
            ink = g_cv.exposure.ink_sum;
        }
        if (emits) {
            id<MTLTexture> dst = av_dst ? av_dst : g_cv.alt.unorm;
            // cinema_resolve with CN_LINEAR=1 writes alpha 255 to every pixel of a 1-mip BGRA8 target.
            // Seed the four corners to alpha 0 while the target is idle so finish catches a partial dispatch.
            const bool idle = w > 0u && h > 0u && !g_replay.batch && !g_replay.inflight;
            const bool mark = idle && dst == g_cv.alt.unorm && !run_lens;
            const bool mark_av = idle && dst == av_dst && dst.mipmapLevelCount == 1u &&
                                 bs_av_linear_receipt(g_cv.av_handle, w, h, false, NULL, 0);
            if (mark) cv_mark_linear_receipt(&g_cv.alt, w, h);
            bool separated = g_cv.trace.count && !g_cv.trace.camera[65] && g_cv.trace.camera[66] > 0;
            if (!bs_cinema_encode_tex(cb, plate, ink, dst, w, h, g_cv.cinema_params, g_cv.cinema_seed,
                                      separated, NULL, bs_cv_err, sizeof(bs_cv_err))) return false;
            cv_wrote(dst, av_dst, &cur, &in_av);
            if (mark) g_cv.linear_receipt = true;
            if (mark_av) g_cv.av_linear_receipt = true;
        }
    } else if (g_cv.blur_on) {
        id<MTLTexture> dst = !blur_last ? nil : ((av_dst && !run_cinema) ? av_dst : g_cv.alt.unorm);
        if (!bs_blur_encode_step(cb, cur ? cur : g_cv.frame.unorm, g_cv.blur_accum, g_cv.blur_minmax, dst, w, h,
                                 g_cv.blur_weight, g_cv.blur_flags, cur == nil, bs_cv_err, sizeof(bs_cv_err))) return false;
        if (dst) cv_wrote(dst, av_dst, &cur, &in_av);
    }
    if (run_cinema && !g_cv.linear) {
        id<MTLTexture> dst = av_dst ? av_dst : g_cv.alt.unorm;
        bool noop = false;
        if (!bs_cinema_encode_tex(cb, cur ? cur : g_cv.frame.srgb, nil, dst, w, h, g_cv.cinema_params,
                                  g_cv.cinema_seed, false, &noop, bs_cv_err, sizeof(bs_cv_err))) return false;
        if (!noop) cv_wrote(dst, av_dst, &cur, &in_av);
    }

    const MTLRegion all = MTLRegionMake2D(0, 0, w, h);
    if (emits && (g_cv.av.dst || g_cv.av.yuv_buf) && !in_av) {
        // Straight-alpha lookup, YUV420P conversion, and raw copy all read the stored sRGB bytes.
        static struct { id<MTLTexture> src, unorm; } s_out_view;
        id<MTLTexture> from = g_cv.frame.unorm;
        if (cur) {
            if (cur.pixelFormat == MTLPixelFormatBGRA8Unorm) {
                from = cur;
            } else if (cur == s_out_view.src && s_out_view.unorm) {
                from = s_out_view.unorm;
            } else {
                from = [cur newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
                if (from) { s_out_view.src = cur; s_out_view.unorm = from; }
            }
        }
        if (!from) {
            bs_cv_fail("failed creating GPU canvas output view");
            return false;
        }
        if (g_cv.av.yuv_buf) {
            if (!bs_av_encode_yuv420p(cb, from, g_cv.av.yuv_buf, w, h, g_cv.av.yuv_frame, cur == nil, bs_cv_err, sizeof(bs_cv_err)))
                return false;
        } else if (g_cv.av.straight_alpha) {
            if (!bs_av_encode_straight(cb, from, g_cv.av.dst, cur == nil, bs_cv_err, sizeof(bs_cv_err))) return false;
        } else if (!cv_blit(cb, from, av_dst, all)) return false;
    } else if (emits && !g_cv.av.dst && !g_cv.av.yuv_buf && cur) {
        // The frame is read back from the canvas.
        if (!cv_blit(cb, cur, g_cv.frame.srgb, all)) return false;
    }
    g_cv.tails_done = true;
    return true;
}

static bool cv_denoise_plate(id<MTLCommandBuffer> cb, id<MTLTexture> tex, uint32_t w, uint32_t h) {
    if (!bs_trace_oidn_ready(false, bs_cv_err, sizeof(bs_cv_err))) return false;
    id<MTLCommandBuffer> out = bs_oidn_filter_rgba16f(cb, tex, nil, nil, tex,
                                                      0u, 0u, w, h, true,
                                                      bs_cv_err, sizeof(bs_cv_err));
    if (!out) return false;
    bool ok = bs_metal_finish(out, "CustomShader OIDN denoise", bs_cv_err, sizeof(bs_cv_err));
    return bs_trace_oidn_finish(ok ? bs_cv_err : NULL, ok ? sizeof(bs_cv_err) : 0u) && ok;
}

bool bs_cv_encode_flush(id<MTLCommandBuffer> cb, uint32_t mode, id<MTLTexture> src) {
    if (g_cv.particles.count && !bs_particles_encode(&g_cv.particles, cb, src, g_cv.scale, bs_cv_err, sizeof(bs_cv_err))) return false;
    switch (mode) {
    case BS_CV_BASE: {
        BsLinearStamps plate, post;
        bs_custom_split_linear(g_cv.sh_rects, &g_cv.sh_count, &plate, &post);
        bool traced = g_cv.trace.count > 0;
        bool cards = g_cv.cards.count > 0;
        if (post.count && !traced) {
            bs_cv_fail("custom shader: texture(10) requires Scene3D on the base pass");
            return false;
        }
        if (!post.count) g_cv.primary = nil;
        else if (g_cv.primary.width != g_cv.width || g_cv.primary.height != g_cv.height) {
            g_cv.primary = bs_metal_texture(MTLPixelFormatRG32Float, g_cv.width, g_cv.height,
                                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1);
            if (!g_cv.primary) { bs_cv_fail("Scene3D primary texture unavailable"); return false; }
        }
        g_cv.trace.primary = g_cv.primary;
        if (g_cv.cards.flat) {
            if (plate.count || traced || cards || g_cv.sh_count || !g_cv.is_final || g_cv.deep) {
                bs_cv_fail("a straight cut needs its own base exposure on the 8-bit canvas");
                return false;
            }
            g_cv.linear = false;
            if (!bs_cut_encode(cb,&g_cv.cards,g_cv.frame.unorm,bs_cv_err,sizeof(bs_cv_err))) return false;
            return cv_encode_tails(cb,nil,nil);
        }
        bool exr = g_cv.exr_handle != 0;
        bool linear = plate.count > 0 || traced || cards || exr;
        if (g_cv.blur_on && !(g_cv.blur_flags & BS_BLUR_FIRST) && g_cv.linear != linear) {
            bs_cv_fail("keep the HDR plate active for every sample of a shutter");
            return false;
        }
        g_cv.linear = linear;
        BsExposure *base = traced ? &g_cv.backdrop : &g_cv.exposure;
        // A long path trace (or OIDN, which consumes its input command buffer) can outlive
        // pkg/ui's two-second offscreen wait. Finish the independent linear plate before
        // handing the flush back to UI. The overlay and grade stay on the original command buffer.
        id<MTLCommandBuffer> scene = (traced || plate.denoise) ? [bs_metal_queue() commandBuffer] : cb;
        if (!scene) { bs_cv_fail("Scene3D plate command buffer unavailable"); return false; }
        if (exr && !bs_exr_plate_expose(scene, base, g_cv.exr_handle, g_cv.exr_picture, g_cv.exr_gain,
                                        g_cv.width, g_cv.height, bs_cv_err, sizeof(bs_cv_err))) return false;
        if (exr && plate.count) {
            // Preserve the EXR plate already blitted into base->plate instead of zeroing it.
            if (!bs_custom_encode_buf(&(BsCustomEncodeSpec){
                    .cb = scene, .img_buf = base->plate.buf, .linear = true,
                    .stride_px = (uint32_t)(base->plate.bpr / 8),
                    .width = g_cv.width, .height = g_cv.height, .scale = g_cv.scale,
                    .rects = plate.rects, .count = plate.count,
                    .err_buf = bs_cv_err, .err_cap = sizeof(bs_cv_err) })) return false;
        } else if (!exr && (plate.count || (cards && !traced)) &&
                   !bs_exposure_open(scene, base, g_cv.width, g_cv.height, g_cv.scale,
                                     plate.rects, plate.count, bs_cv_err, sizeof(bs_cv_err))) return false;
        if (plate.denoise) {
            if (!cv_denoise_plate(scene, base->plate.tex, g_cv.width, g_cv.height)) return false;
            if (traced) {
                scene = [bs_metal_queue() commandBuffer];
                if (!scene) { bs_cv_fail("Scene3D plate command buffer unavailable"); return false; }
            }
        }
        BsSharedTex *hdr = &g_cv.exposure.plate;
        if (traced) g_cv.trace.postHalo = bs_cv_trace_post_halo(&g_cv);
        if (traced && !bs_trace_render(scene, &g_cv.trace, hdr, (plate.count || exr) ? base->plate.tex : nil,
                                       g_cv.width, g_cv.height, bs_cv_err, sizeof(bs_cv_err))) return false;
        if (post.count) {
            id<MTLCommandBuffer> post_cb = post.denoise ? [bs_metal_queue() commandBuffer] : cb;
            if (!post_cb) { bs_cv_fail("custom shader post command buffer unavailable"); return false; }
            if (!bs_custom_encode_buf(&(BsCustomEncodeSpec){
                    .cb = post_cb, .img_buf = hdr->buf, .linear = true, .primary = g_cv.primary, .stride_px = (uint32_t)(hdr->bpr / 8),
                    .width = g_cv.width, .height = g_cv.height, .scale = g_cv.scale, .rects = post.rects, .count = post.count,
                    .err_buf = bs_cv_err, .err_cap = sizeof(bs_cv_err) })) return false;
            if (post.denoise && !cv_denoise_plate(post_cb, hdr->tex, g_cv.width, g_cv.height)) return false;
        }
        if (cards && !bs_cards_encode(cb, &g_cv.cards, g_cv.exposure.plate.tex,
                                      bs_cv_err, sizeof(bs_cv_err))) return false;
        const MTLRegion all = MTLRegionMake2D(0, 0, g_cv.width, g_cv.height);
        if (g_cv.sh_count == 0u) {
            if (g_cv.is_final && !g_cv.deep) return cv_encode_tails(cb, src, nil);
            if (!g_cv.deep && !cv_blit(cb, src, g_cv.frame.srgb, all)) return false;
        } else {
            if (!cv_blit(cb, src, g_cv.frame.srgb, all) || !cv_encode_shader(cb, &g_cv.frame)) return false;
            src = g_cv.frame.srgb;
        }
        if (g_cv.deep && !bs_film_load(&g_cv, cb, src, bs_cv_err, sizeof(bs_cv_err))) return false;
        break;
    }
    case BS_CV_LAYER: {
        if (g_cv.mesh.count && !bs_mesh_encode(&g_cv.mesh, cb, src, bs_cv_err, sizeof(bs_cv_err))) return false;
        id<MTLTexture> lay = src;
        if (g_cv.sh_count > 0u) {
            if (!cv_blit(cb, src, g_cv.layer.srgb, g_cv.ly_copy_reg) || !cv_encode_shader(cb, &g_cv.layer)) return false;
            lay = g_cv.layer.srgb;
        }
        bool barrier = g_cv.sh_count > 0u;
        // Effects read the raster as it is: decoding it first is worth under half a code to them, in
        // the darkest colours only, and costs every shutter sample another full-size texture.
        if (g_cv.deep && !g_cv.fx.count && lay.pixelFormat == bs_canvas_format(BS_CANVAS_UI)) {
            if (!bs_film_layer(&g_cv, cb, lay, bs_cv_err, sizeof(bs_cv_err))) return false;
            lay = g_cv.film_layer;
            barrier = false;
        }
        // Finish the previous range (or clear this one) before any backdrop reader.
        // Hidden coverage has no painter position and must not close an open range.
        const bool paint = g_cv.ly_params[BS_LY_MATTE] >= 0;
        if (paint && !cv_select_isolation(cb, g_cv.isolation.armed)) return false;
        const bool grouped = paint && g_cv.isolation.armed;
        id<MTLTexture> dst = grouped ? g_cv.isolation.surface : g_cv.deep ? g_cv.film : nil;
        id<MTLBuffer> glow_ink = nil;
        long bx0 = g_cv.ly_bx0, by0 = g_cv.ly_by0, bx1 = g_cv.ly_bx1, by1 = g_cv.ly_by1;
        if (g_cv.fx.count) {
            long fx_box[4];
            bool has_fx_box = false;
            id<MTLTexture> result = bs_fx_encode(&g_cv.fx, cb, lay, paint ? (dst ?: g_cv.frame.srgb) : nil,
                                                  g_cv.ly_params, barrier, bs_canvas_shutter_glow(&g_cv, src) ? &glow_ink : NULL,
                                                  !g_cv.puppet.count ? fx_box : NULL, &has_fx_box,
                                                  bs_cv_err, sizeof(bs_cv_err));
            if (!result) return false;
            barrier = barrier && result == lay;  // identity stack: LayerComp is still the first reader
            lay = result;
            if (has_fx_box) {
                bx0 = fx_box[0];
                by0 = fx_box[1];
                bx1 = fx_box[2];
                by1 = fx_box[3];
            }
        }
        if (g_cv.puppet.count) {
            lay = bs_puppet_encode(&g_cv.puppet, cb, lay, g_cv.scale, bs_cv_err, sizeof(bs_cv_err));
            if (!lay) return false;
            barrier = false;
        }
        // A read of the sRGB view must finish before LayerComp writes its backing buffer.
        barrier = barrier || g_cv.fx.reads_backdrop;
        if (!bs_layer_encode_buf(&g_cv.mattes, cb, lay, dst, g_cv.deep && !grouped ? nil : g_cv.frame.buf, (uint32_t)(g_cv.frame.bpr / 4u),
                                 g_cv.width, g_cv.height,
                                 bx0, by0, bx1, by1, g_cv.ly_params, barrier,
                                 glow_ink, bs_cv_err, sizeof(bs_cv_err))) return false;
        if (paint) bs_background_save(&g_replay.background, cb, &g_cv);
        break;
    }
    case BS_CV_ADJUST:
        if (!cv_select_isolation(cb, 0) || !bs_canvas_adjustment(&g_cv, cb, bs_cv_err, sizeof(bs_cv_err))) return false;
        break;
    case BS_CV_HUD:
        return cv_encode_tails(cb, nil, src);
    }
    return !g_cv.is_final || cv_encode_tails(cb, nil, nil);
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

void bs_canvas_post_pass(void *ctx, void *mtl_device, void *mtl_cmd_buf, void *mtl_target_tex,
                         uint32_t w_pt, uint32_t h_pt, float scale) {
    (void)ctx;
    (void)mtl_device;
    (void)w_pt;
    (void)h_pt;
    pthread_mutex_lock(&bs_cv_mu);
    const uint32_t mode = g_cv.mode;
    g_cv.mode = BS_CV_IDLE;
    if (mode != BS_CV_IDLE) {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLTexture> src = (__bridge id<MTLTexture>)mtl_target_tex;
        g_replay.draw = cb;
        if (!cb || !src || src.width != g_cv.width || src.height != g_cv.height) {
            bs_cv_fail("GPU canvas target size mismatch in Metal post-pass");
        } else {
            if (scale == 1.0f && mode == BS_CV_LAYER) bs_still_save(&g_replay.stills, cb, src);
            g_cv.step_ok = (scale != 4.0f || cv_record_locked(cb, src)) && bs_cv_encode_flush(cb, mode, src);
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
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
        g_cv.cards = (BsCards){0};
        g_cv.exr_handle = 0;
        bs_exr_plate_clear_bound();
        g_cv.blur_on = blur_on != 0u;
        g_cv.blur_weight = blur_weight;
        g_cv.blur_flags = blur_flags;
        g_cv.deep = deep;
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
            bs_cv_fail("CinemaGrade expects 42 floats or 48 with Metal print optics");
        else if (cv_valid_rects(s->rects_ptr, s->rects_len, s->rect_count) && cv_ensure_textures(s->width, s->height)) {
            bs_cv_replay_owner(s->ui_host, s->width, s->height, s->tails);
            g_cv.width = s->width; g_cv.height = s->height;
            g_cv.scale = s->scale; g_cv.tails = s->tails;
            if ((s->tails & BS_TAIL_LENS) != 0u) memcpy(g_cv.lens_params, s->lens_ptr, sizeof(g_cv.lens_params));
            memset(g_cv.cinema_params, 0, sizeof(g_cv.cinema_params));
            g_cv.cinema_params[BS_CINEMA_STAR] = BS_CINEMA_STAR_INHERIT;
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
            ok = g_replay.batch && cv_encode_tails(g_replay.batch, nil, nil) && bs_cv_submit_locked();
        }
        if (ok && g_cv.linear_receipt && !cv_verify_linear_receipt(&g_cv.frame, g_cv.width, g_cv.height)) {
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
