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

#include <math.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

enum { FILM_LOAD, FILM_SUM, FILM_BGRA, FILM_420, FILM_444, FILM_RGB48, FILM_KERNELS };

// Serialized by the canvas lock.
static id<MTLComputePipelineState> film_pipeline(unsigned kernel, char *err, size_t cap) {
    static const char k_msl[] = {
#embed "shaders/canvas_film.metal.inc"
    };
    static NSString *const names[FILM_KERNELS] = { @"film_load", @"film_sum", @"film_bgra", @"film_420", @"film_444", @"film_rgb48" };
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
    if (src == cv->frame.srgb) src = cv->frame.unorm;
    return film_decode(cb, src, cv->film, MTLRegionMake2D(0, 0, cv->width, cv->height), err, cap);
}

bool bs_film_layer(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src, char *err, size_t cap) {
    return film_decode(cb, src, cv->film_layer, cv->ly_copy_reg, err, cap);
}

id<MTLTexture> bs_film_finished(const BsCanvas *cv) {
    if (!cv->film_ready) return nil;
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
        const struct {
            float weight;
            uint32_t first;
        } u = { cv->blur_weight, (cv->blur_flags & BS_BLUR_FIRST) != 0u };
        if (!film_pass(cb, FILM_SUM, cv->film, cv->blur_accum, nil, &u, sizeof(u), cv->width, cv->height, err, cap)) return false;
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
