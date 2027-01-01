// The float canvas. A project frame composites in linear light at 16 bits a channel, its shutter
// samples add up in 32, and nothing is rounded until the frame leaves: once, with noise under one
// code, straight into the layout its reader takes (`BsOutput`). An 8-bit canvas rounds after every
// layer, which erases fine grain and leaves steps in dark ramps.
//
// `BsCanvas.deep` turns it on, per frame. It carries layers, groups, mattes, effects, adjustments,
// scene-linear plates (Scene3D/EXR), MacroLens, the shutter and CinemaGrade.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "../vendor/ui/mac/ui_abi.h"
#import <IOSurface/IOSurface.h>

#include <math.h>
#include <pthread.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

enum { FILM_LOAD, FILM_SUM, FILM_BGRA, FILM_420, FILM_444, FILM_LINEARIZE, FILM_PLATE, FILM_RGB48, FILM_KERNELS };

// Serialized by the canvas lock.
static id<MTLComputePipelineState> film_pipeline(unsigned kernel, char *err, size_t cap) {
    static const char k_msl[] = {
#embed "shaders/canvas_film.metal.inc"
    };
    static NSString *const names[FILM_KERNELS] = {
        @"film_load", @"film_sum", @"film_bgra", @"film_420", @"film_444", @"film_linearize", @"film_plate", @"film_rgb48"
    };
    static id<MTLComputePipelineState> pipes[FILM_KERNELS];
    static NSString *source;
    if (!source) source = [bs_metal_msl_common() stringByAppendingString:bs_embed_msl(k_msl, sizeof(k_msl))];
    if (!pipes[kernel]) pipes[kernel] = bs_metal_compile_pipeline(source, names[kernel], err, cap);
    return pipes[kernel];
}

static bool film_pass(id<MTLCommandBuffer> cb, unsigned kernel, id<MTLTexture> src, id<MTLTexture> dst, id<MTLTexture> chroma,
                      const void *params, size_t bytes, NSUInteger w, NSUInteger h, char *err, size_t cap) {
    id<MTLComputePipelineState> pipe = film_pipeline(kernel, err, cap);
    id<MTLComputeCommandEncoder> ce = pipe ? bs_metal_compute(cb, "float canvas", err, cap) : nil;
    if (!ce) return false;
    if (kernel == FILM_LOAD && src.buffer)
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:pipe];
    [ce setTexture:src atIndex:0];
    [ce setTexture:dst atIndex:1];
    if (chroma) [ce setTexture:chroma atIndex:2];
    if (bytes) [ce setBytes:params length:bytes atIndex:0];
    return bs_metal_dispatch(ce, w, h);
}

bool bs_film_prepare(BsCanvas *cv, char *err, size_t cap) {
    if (cv->tails & ~(BS_TAIL_LENS | BS_TAIL_CINEMA)) {
        bs_err_set(err, cap, "unsupported tail pass on the float canvas");
        return false;
    }
    cv->film_graded = false;
    // The 8-bit shutter keeps a second texture beside the same sum: never leave it at another size.
    if (cv->blur_on) cv->blur_minmax = nil;
    if (bs_canvas_texture_ensure(cv, &cv->film, BS_CANVAS_GROUP) &&
        bs_canvas_texture_ensure(cv, &cv->film_layer, BS_CANVAS_GROUP) &&
        (!cv->blur_on || bs_canvas_texture_ensure(cv, &cv->blur_accum, BS_CANVAS_SUM))) return true;
    bs_err_set(err, cap, "failed allocating the float canvas");
    return false;
}

// Decodes `region` of an 8-bit raster into the same place in `dst`.
static bool film_decode(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst, MTLRegion region, char *err, size_t cap) {
    static struct {
        uint32_t origin[4];
        float light[256];
    } u;
    if (u.light[255] == 0.0f) {
        for (unsigned i = 0; i < 256; ++i) {
            const double v = i / 255.0;
            u.light[i] = (float)(v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4));
        }
    }
    u.origin[0] = (uint32_t)region.origin.x;
    u.origin[1] = (uint32_t)region.origin.y;
    id<MTLTexture> codes = src.pixelFormat == MTLPixelFormatBGRA8Unorm
        ? src
        : [src newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
    if (!codes) {
        bs_err_set(err, cap, "failed viewing an 8-bit raster's codes");
        return false;
    }
    return film_pass(cb, FILM_LOAD, codes, dst, nil, &u, sizeof(u), region.size.width, region.size.height, err, cap);
}

bool bs_film_load(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src, char *err, size_t cap) {
    if (src == cv->film) return true;
    if (src.pixelFormat == MTLPixelFormatRGBA16Float) {
        if (src.width != cv->width || src.height != cv->height) {
            bs_err_set(err, cap, "float base plate size mismatch");
            return false;
        }
        id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "float canvas base plate", err, cap);
        if (!blit) return false;
        [blit copyFromTexture:src toTexture:cv->film];
        [blit endEncoding];
        return true;
    }
    if (src == cv->frame.srgb) src = cv->frame.unorm;
    return film_decode(cb, src, cv->film, MTLRegionMake2D(0, 0, cv->width, cv->height), err, cap);
}

bool bs_film_layer(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src, char *err, size_t cap) {
    return film_decode(cb, src, cv->film_layer, cv->ly_copy_reg, err, cap);
}

// Linear, premultiplied RGBA16Float video plates bound for the active deep canvas frame.
// Guarded by bs_cv_mu; cleared in bloodshot_canvas_begin.
static id<MTLTexture> g_video_bound_tex[UI_MAX_EXTERNAL];

bool bs_canvas_deep_active(void) {
    pthread_mutex_lock(&bs_cv_mu);
    const bool active = g_cv.deep_active;
    pthread_mutex_unlock(&bs_cv_mu);
    return active;
}

void bs_film_video_clear_bound(void) {
    for (size_t i = 0; i < UI_MAX_EXTERNAL; ++i) g_video_bound_tex[i] = nil;
}

void bs_film_video_set_bound(uint32_t slot, id<MTLTexture> tex) {
    if (!slot || slot > UI_MAX_EXTERNAL) return;
    pthread_mutex_lock(&bs_cv_mu);
    g_video_bound_tex[slot - 1u] = tex;
    pthread_mutex_unlock(&bs_cv_mu);
}

id<MTLTexture> bs_film_video_bound_tex(uint32_t slot) {
    if (!slot || slot > UI_MAX_EXTERNAL) return nil;
    return g_video_bound_tex[slot - 1u];
}

static bool film_video_is_bound_locked(__unsafe_unretained id<MTLTexture> tex) {
    for (size_t i = 0; i < UI_MAX_EXTERNAL; ++i) {
        __unsafe_unretained id<MTLTexture> bound = g_video_bound_tex[i];
        if (bound == tex) return true;
    }
    return false;
}

// Reuses a ring slot only when it matches, is absent from g_video_bound_tex, and is solely owned
// by the ring (retain count 1: no in-flight command buffer or pkg/ui external retain).
// Lock order: caller's @synchronized(reader) -> bs_cv_mu.
static id<MTLTexture> film_video_acquire_dst(id<MTLDevice> dev, uint32_t w, uint32_t h,
                                             id<MTLTexture> __strong *ring, uint32_t ring_len,
                                             uint32_t *ring_next) {
    const MTLPixelFormat fmt = MTLPixelFormatRGBA16Float;
    const MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    const bool pooled = ring && ring_len && ring_next;
    if (pooled) {
        const uint32_t start = *ring_next % ring_len;
        pthread_mutex_lock(&bs_cv_mu);
        for (uint32_t k = 0; k < ring_len; ++k) {
            const uint32_t i = (start + k) % ring_len;
            // __unsafe_unretained avoids an ARC retain inflating CFGetRetainCount.
            __unsafe_unretained id<MTLTexture> cand = ring[i];
            if (!cand || cand.device != dev || cand.pixelFormat != fmt ||
                cand.width != w || cand.height != h || (cand.usage & usage) != usage) continue;
            if (film_video_is_bound_locked(cand)) continue;
            if (CFGetRetainCount((__bridge CFTypeRef)cand) != 1) continue;
            id<MTLTexture> hit = ring[i];
            pthread_mutex_unlock(&bs_cv_mu);
            *ring_next = (i + 1u) % ring_len;
            return hit;
        }
        pthread_mutex_unlock(&bs_cv_mu);
    }
    id<MTLTexture> fresh = bs_metal_texture(fmt, w, h, usage, 1u);
    if (fresh && pooled) {
        const uint32_t start = *ring_next % ring_len;
        uint32_t slot = start;
        for (uint32_t k = 0; k < ring_len; ++k) {
            const uint32_t i = (start + k) % ring_len;
            if (!ring[i]) { slot = i; break; }
        }
        ring[slot] = fresh;
        *ring_next = (slot + 1u) % ring_len;
    }
    return fresh;
}

id<MTLTexture> bs_film_video_linearize(CVPixelBufferRef pixels, uint32_t flags,
                                       id<MTLTexture> __strong *ring, uint32_t ring_len,
                                       uint32_t *ring_next, char *err, size_t cap) {
    id<MTLDevice> dev = bs_metal_device();
    IOSurfaceRef surf = pixels ? CVPixelBufferGetIOSurface(pixels) : NULL;
    if (!dev || !surf || CVPixelBufferGetPixelFormatType(pixels) != kCVPixelFormatType_64RGBALE) {
        bs_err_set(err, cap, "expected an IOSurface-backed 64RGBALE video frame");
        return nil;
    }
    const size_t w = CVPixelBufferGetWidth(pixels), h = CVPixelBufferGetHeight(pixels);
    if (!w || !h || w > 16384u || h > 16384u) {
        bs_err_set(err, cap, "deep video frame dimensions out of range");
        return nil;
    }
    pthread_mutex_lock(&bs_cv_mu);
    id<MTLComputePipelineState> pipe = film_pipeline(FILM_LINEARIZE, err, cap);
    pthread_mutex_unlock(&bs_cv_mu);
    if (!pipe) return nil;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Unorm
                                                                                width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> src = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
    id<MTLTexture> dst = src ? film_video_acquire_dst(dev, (uint32_t)w, (uint32_t)h, ring, ring_len, ring_next) : nil;
    if (!dst) {
        bs_err_set(err, cap, "failed allocating RGBA16Float video plate texture");
        return nil;
    }
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = cb ? bs_metal_compute(cb, "deep video linearize", err, cap) : nil;
    if (!ce) return nil;
    [ce setComputePipelineState:pipe];
    [ce setTexture:src atIndex:0];
    [ce setTexture:dst atIndex:1];
    [ce setBytes:&flags length:sizeof(flags) atIndex:0];
    if (!bs_metal_dispatch(ce, w, h)) return nil;
    // Finish before returning: pkg/ui's fallback path samples `dst` on its own queue.
    return bs_metal_finish(cb, "deep video linearize failed", err, cap) ? dst : nil;
}

bool bs_film_sample_plate(const BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src,
                          id<MTLTexture> dst, const ImageInst *image, char *err, size_t cap) {
    struct {
        float rect[4], clip[4], uv[4], tint[4], inv_scale, pad[3];
    } u = {
        .rect = { image->rect[0], image->rect[1], image->rect[2], image->rect[3] },
        .clip = { image->clip[0], image->clip[1], image->clip[2], image->clip[3] },
        .uv = { image->uv[0], image->uv[1], image->uv[2], image->uv[3] },
        .tint = { (float)image->tint[0], (float)image->tint[1], (float)image->tint[2], (float)image->tint[3] },
        .inv_scale = 1.0f / cv->scale,
    };
    return film_pass(cb, FILM_PLATE, src, dst, nil, &u, sizeof(u), cv->width, cv->height, err, cap);
}

id<MTLTexture> bs_film_finished(const BsCanvas *cv) {
    if (!cv->film_ready) return nil;
    if (cv->hdr_grade.seen && cv->flat_grade.seen) return cv->flat_sum;
    if (cv->film_graded) return cv->film_layer;
    return cv->blur_on ? cv->blur_accum : cv->film;
}

static bool film_output(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src, char *err, size_t cap) {
    const BsAvTarget *av = &cv->av;
    const NSUInteger w = cv->width, h = cv->height;
    switch (av->dst ? av->output : BS_OUT_BGRA8) {
    case BS_OUT_420_8:
    case BS_OUT_420_10: {
        const uint32_t depth = av->output == BS_OUT_420_8 ? 8u : 10u;
        return film_pass(cb, FILM_420, src, av->dst, av->chroma, &depth, sizeof(depth), w / 2u, h / 2u, err, cap);
    }
    case BS_OUT_444_16: {
        const uint32_t straight = av->straight_alpha;
        return film_pass(cb, FILM_444, src, av->dst, nil, &straight, sizeof(straight), w, h, err, cap);
    }
    case BS_OUT_RGB48:
        if (!av->signal) {
            bs_err_set(err, cap, "missing RGB48 signal texture for the float canvas");
            return false;
        }
        return film_pass(cb, FILM_RGB48, src, av->signal, nil, NULL, 0u, w, h, err, cap);
    case BS_OUT_BGRA8: break;
    }
    // A child composition is laid on its parent as premultiplied ink. Any other reader may divide
    // by alpha, which would magnify noise added to a translucent pixel.
    const uint32_t premultiplied = cv != &bs_cv_canvases[0];
    return film_pass(cb, FILM_BGRA, src, av->dst ?: cv->frame.unorm, nil, &premultiplied, sizeof(premultiplied), w, h, err, cap);
}

static bool film_sum(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst,
                     float weight, bool first, char *err, size_t cap) {
    const struct { float weight; uint32_t first; } u = { weight, first };
    return film_pass(cb, FILM_SUM, src, dst, nil, &u, sizeof(u), dst.width, dst.height, err, cap);
}

// A flat tap is already display light. Treating it as title coverage would leak
// radiance through transparent pixels and attenuate the plate twice under AgX.
bool bs_film_mixed(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src, bool barrier, char *err, size_t cap) {
    BsShutterGrade *hdr = &cv->hdr_grade, *flat = &cv->flat_grade;
    const uint32_t w = cv->width, h = cv->height;
    if (cv->linear) {
        if (!bs_exposure_add(cb, &cv->exposure, src, cv->blur_accum, cv->blur_weight, hdr->first, err, cap)) return false;
    } else {
        if (cv->deep) {
            if (!film_sum(cb, src, cv->flat_sum, cv->blur_weight, flat->first, err, cap)) return false;
        } else if (!bs_blur_encode_step(cb, src, cv->flat_sum, cv->blur_minmax, nil, w, h,
                                        cv->blur_weight, flat->first ? BS_BLUR_FIRST : 0u, barrier, err, cap)) return false;
    }
    if (!(cv->blur_flags & BS_BLUR_LAST)) return true;
    if (!cv->deep) bs_blur_end_phase();
    if (!(hdr->weight > 0 && flat->weight > 0) || !isfinite(hdr->weight) || !isfinite(flat->weight)) {
        bs_err_set(err, cap, "invalid mixed shutter weights");
        return false;
    }
    if (!bs_canvas_texture_ensure(cv, &cv->film, BS_CANVAS_GROUP) ||
        !bs_canvas_texture_ensure(cv, &cv->film_layer, BS_CANVAS_GROUP)) {
        bs_err_set(err, cap, "failed allocating mixed shutter grade textures");
        return false;
    }
    // Normalize each conditional exposure before nonlinear grading, then restore
    // its original kernel mass. A no-op flat grade can keep its exact 32-bit sum.
    bool noop = false;
    if (!film_sum(cb, cv->flat_sum, cv->film, 1 / flat->weight, true, err, cap) ||
        !bs_cinema_encode_tex(cb, cv->film, nil, cv->film_layer, w, h, flat->params, flat->seed, false, &noop, err, cap) ||
        (!noop && !film_sum(cb, cv->film_layer, cv->flat_sum, flat->weight, true, err, cap))) return false;

    // Reuse the consumed title texture for the developed plate. The weighted
    // radiance in blur_accum remains available for a scene-linear EXR read.
    id<MTLTexture> ink = cv->exposure.ink_sum;
    if (!film_sum(cb, cv->blur_accum, cv->film, 1 / hdr->weight, true, err, cap) ||
        !film_sum(cb, ink, cv->film_layer, 1 / hdr->weight, true, err, cap) ||
        !bs_cinema_encode_tex(cb, cv->film, cv->film_layer, ink, w, h, hdr->params, hdr->seed, hdr->separated, NULL, err, cap) ||
        !film_sum(cb, ink, cv->flat_sum, hdr->weight, false, err, cap)) return false;
    // A shallow RGB48 target normally defers grading until capture. Both sides
    // are already graded here, so write Rec.709 directly before any BGRA8 rounding.
    if (cv->av.signal) cv->av.output = BS_OUT_RGB48;
    if (cv->deep || cv->av.signal) return film_output(cv, cb, cv->flat_sum, err, cap);
    const uint32_t premultiplied = cv != &bs_cv_canvases[0];
    return film_pass(cb, FILM_BGRA, cv->flat_sum, cv->frame.unorm, nil, &premultiplied, sizeof(premultiplied), w, h, err, cap);
}

bool bs_film_tails(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> hud, char *err, size_t cap) {
    if ((cv->tails & BS_TAIL_LENS) != 0u) {
        // All layers are done, so film_layer is free; swap so cv->film holds the linear lensed
        // picture and film_layer stays free for CinemaGrade without aliasing or extra allocation.
        if (!bs_lens_encode_tex(cb, cv->film, hud, cv->film_layer, cv->width, cv->height,
                                cv->lens_params, false, NULL, cv->blur_flags, err, cap)) {
            return false;
        }
        id<MTLTexture> tmp = cv->film;
        cv->film = cv->film_layer;
        cv->film_layer = tmp;
    }
    if (cv->hdr_grade.seen && cv->flat_grade.seen)
        return bs_film_mixed(cv, cb, cv->film, false, err, cap);
    if (cv->linear) {
        id<MTLTexture> plate = cv->exposure.plate.tex;
        id<MTLTexture> ink = cv->film;
        if (cv->blur_on) {
            if (!bs_exposure_add(cb, &cv->exposure, ink, cv->blur_accum, cv->blur_weight,
                                 (cv->blur_flags & BS_BLUR_FIRST) != 0u, err, cap)) return false;
            if (!(cv->blur_flags & BS_BLUR_LAST)) return true;
            plate = cv->blur_accum;
            ink = cv->exposure.ink_sum;
        }
        const bool separated = cv->trace.count && !cv->trace.camera[65] && cv->trace.camera[66] > 0;
        // All layers are done, so film_layer is free to hold the linear RGBA16Float graded frame.
        if (!bs_cinema_encode_tex(cb, plate, ink, cv->film_layer, cv->width, cv->height,
                                  cv->cinema_params, cv->cinema_seed, separated, NULL, err, cap)) {
            return false;
        }
        cv->film_graded = true;
        return film_output(cv, cb, cv->film_layer, err, cap);
    }
    id<MTLTexture> src = cv->film;
    if (cv->blur_on) {
        if (!film_sum(cb, cv->film, cv->blur_accum, cv->blur_weight, (cv->blur_flags & BS_BLUR_FIRST) != 0u, err, cap)) return false;
        if (!(cv->blur_flags & BS_BLUR_LAST)) return true;
        src = cv->blur_accum;
    }
    cv->film_graded = false;
    if ((cv->tails & BS_TAIL_CINEMA) != 0u) {
        bool noop = false;
        // All layers are done, so film_layer is free to hold the linear RGBA16Float graded frame.
        if (!bs_cinema_encode_tex(cb, src, nil, cv->film_layer, cv->width, cv->height,
                                  cv->cinema_params, cv->cinema_seed, false, &noop, err, cap)) {
            return false;
        }
        if (!noop) {
            src = cv->film_layer;
            cv->film_graded = true;
        }
    }
    return film_output(cv, cb, src, err, cap);
}
