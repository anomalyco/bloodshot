// GPU flush encoding, tail passes (MacroLens, shutter, CinemaGrade, final
// transfer), linear resolve receipts, and the Metal post-pass hook for the
// post-pass canvas (canvas_mac.m). All state is under bs_cv_mu.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "canvas_raster.h"
#import "pathtrace_oidn.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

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

// Zeroes the shared BGRA8 backing buffer with a blit so an empty base overlay never starts a
// raster render pass (and never retains ink from an earlier frame).
static bool cv_clear_frame(id<MTLCommandBuffer> cb, const BsDualTex *t, uint32_t h) {
    char err[BS_ERR_CAP];
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "GPU canvas clear", err, sizeof(err));
    if (!blit) {
        bs_cv_fail(err);
        return false;
    }
    [blit fillBuffer:t->buf range:NSMakeRange(0, t->bpr * (NSUInteger)h) value:0];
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

bool bs_cv_verify_linear_receipt(const BsDualTex *t, uint32_t w, uint32_t h) {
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
bool bs_cv_encode_tails(id<MTLCommandBuffer> cb, id<MTLTexture> base, id<MTLTexture> hud) {
    if (g_cv.isolation.active && !cv_select_isolation(cb, 0)) return false;
    if (g_cv.blur_on) {
        BsShutterGrade *grade = g_cv.linear ? &g_cv.hdr_grade : &g_cv.flat_grade;
        grade->first = !grade->seen;
        grade->seen = true;
        grade->weight += g_cv.blur_weight;
        grade->separated = g_cv.trace.count && !g_cv.trace.camera[65] && g_cv.trace.camera[66] > 0;
        memcpy(grade->params, g_cv.cinema_params, sizeof(grade->params));
        grade->seed = g_cv.cinema_seed;
        if (grade->first && g_cv.hdr_grade.seen && g_cv.flat_grade.seen) {
            // The prefix is already summed. Keep blur_accum scene-linear for negative export.
            if (!bs_canvas_texture_ensure(&g_cv, &g_cv.flat_sum, BS_CANVAS_SUM)) {
                bs_cv_fail("failed allocating mixed shutter sum");
                return false;
            }
            if (g_cv.linear) {
                id<MTLTexture> prefix = g_cv.blur_accum;
                g_cv.blur_accum = g_cv.flat_sum;
                g_cv.flat_sum = prefix;
            }
        }
    }
    if (g_cv.deep) {
        g_cv.tails_done = bs_film_tails(&g_cv, cb, hud, bs_cv_err, sizeof(bs_cv_err));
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
    const bool mixed = g_cv.hdr_grade.seen && g_cv.flat_grade.seen;
    if (mixed) {
        if (!bs_film_mixed(&g_cv, cb, cur ?: g_cv.frame.srgb, !cur, bs_cv_err, sizeof(bs_cv_err))) return false;
        in_av = g_cv.av.output == BS_OUT_RGB48;
        cur = nil; // other targets transfer from frame as usual
    } else if (g_cv.linear) {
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
    if (run_cinema && !g_cv.linear && !mixed) {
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
    if (g_cv.particles.count && (!src || !bs_particles_encode(&g_cv.particles, cb, src, g_cv.scale, bs_cv_err, sizeof(bs_cv_err)))) return false;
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
            return bs_cv_encode_tails(cb,nil,nil);
        }
        bool exr = g_cv.exr_handle != 0;
        bool linear = plate.count > 0 || traced || cards || exr;
        g_cv.linear = linear;
        BsExposure *base = traced ? &g_cv.backdrop : &g_cv.exposure;
        const bool has_backdrop = plate.count > 0 || exr || plate.denoise;
        const bool mutates_plate = post.count > 0 || cards;
        if (!traced && (linear || plate.denoise)) bs_cv_scene3d_cache_invalidate(&g_cv);
        uint8_t trace_key[32] = {0};
        bool trace_cacheable = false, trace_hit = false;
        if (traced) {
            g_cv.trace.postHalo = bs_cv_trace_post_halo(&g_cv);
            trace_cacheable = bs_cv_scene3d_cache_key(&g_cv, has_backdrop, mutates_plate,
                                                      g_cv.width, g_cv.height, trace_key);
            trace_hit = trace_cacheable && bs_cv_scene3d_cache_hit(&g_cv, trace_key, g_cv.width, g_cv.height);
            if (trace_hit && getenv("BLOODSHOT_GPU_INFO") != NULL)
                fprintf(stderr, "scene3d: cache hit %ux%u\n", g_cv.width, g_cv.height);
        }
        // A long path trace (or OIDN, which consumes its input command buffer) can outlive
        // pkg/ui's two-second offscreen wait. Finish the independent linear plate before
        // handing the flush back to UI. The overlay and grade stay on the original command buffer.
        const bool need_scene_cb = (traced && !trace_hit) || plate.denoise;
        id<MTLCommandBuffer> scene = need_scene_cb ? [bs_metal_queue() commandBuffer] : cb;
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
        if (traced && !trace_hit) {
            bs_cv_scene3d_cache_invalidate(&g_cv);
            bs_trace_oidn_set_dof(bs_trace_has_dof(&g_cv.trace));
            const bool traced_ok = bs_trace_render(scene, &g_cv.trace, hdr,
                                                   (plate.count || exr) ? base->plate.tex : nil,
                                                   g_cv.width, g_cv.height, bs_cv_err, sizeof(bs_cv_err));
            bs_trace_oidn_set_dof(false);
            if (!traced_ok) return false;
            if (trace_cacheable) bs_cv_scene3d_cache_store(&g_cv, trace_key, g_cv.width, g_cv.height);
        }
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
        if (!src && !cv_clear_frame(cb, &g_cv.frame, g_cv.height)) return false;
        if (g_cv.sh_count == 0u) {
            if (g_cv.is_final && !g_cv.deep) return bs_cv_encode_tails(cb, src, nil);
            if (!g_cv.deep && src && !cv_blit(cb, src, g_cv.frame.srgb, all)) return false;
        } else {
            if ((src && !cv_blit(cb, src, g_cv.frame.srgb, all)) || !cv_encode_shader(cb, &g_cv.frame)) return false;
            src = g_cv.frame.srgb;
        }
        if (g_cv.deep && !bs_film_load(&g_cv, cb, src ?: g_cv.frame.unorm, bs_cv_err, sizeof(bs_cv_err))) return false;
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
        return bs_cv_encode_tails(cb, nil, src);
    }
    return !g_cv.is_final || bs_cv_encode_tails(cb, nil, nil);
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

#pragma GCC visibility pop
