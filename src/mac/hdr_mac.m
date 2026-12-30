#import "metal_shared.h"
// A custom half4 kernel exposes the scene plate. Keep the overlay out of the optics and
// accumulate both shutter integrals in linear light. The last resolve does the only encode.
#import "canvas_internal.h"
#include <math.h>

#pragma GCC visibility push(hidden)

static id<MTLComputePipelineState> g_add, g_peaks, g_blades, g_scatter;
static id<MTLTexture> g_psf[2];
static const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

bool bs_exposure_open(id<MTLCommandBuffer> cb, BsExposure *e, uint32_t w, uint32_t h,
                      float scale, const float *rects, uint32_t count, char *err, size_t cap) {
    if (!e || w == 0u || h == 0u) {
        bs_err_set(err, cap, "invalid exposure plate dimensions");
        return false;
    }
    if (!bs_shared_tex_ensure(&e->plate, MTLPixelFormatRGBA16Float, w, h, rw)) {
        bs_err_set(err, cap, "failed allocating RGBA16F scene plate");
        return false;
    }
    id<MTLBlitCommandEncoder> clear = bs_metal_blit(cb, "clear exposure", err, cap);
    if (!clear) return false;
    [clear fillBuffer:e->plate.buf range:NSMakeRange(0, e->plate.bpr * h) value:0];
    [clear endEncoding];
    const BsCustomEncodeSpec spec = {
        .cb = cb, .img_buf = e->plate.buf, .linear = true,
        .stride_px = (uint32_t)(e->plate.bpr / 8), .width = w, .height = h,
        .scale = scale, .rects = rects, .count = count, .err_buf = err, .err_cap = cap,
    };
    return bs_custom_encode_buf(&spec);
}

static NSString *bs_msl_hdr_exposure(void) {
    static const char k_msl[] = {
#embed "shaders/hdr_exposure.metal.inc"
    };
    static dispatch_once_t once;
    static NSString *s;
    dispatch_once(&once, ^{ s = bs_embed_msl(k_msl, sizeof(k_msl)); });
    return s;
}

static bool ensure_half(id<MTLTexture> __strong *slot, NSUInteger w, NSUInteger h, char *err, size_t cap) {
    if (w == 0 || h == 0) {
        bs_err_set(err, cap, "invalid zero-sized exposure texture");
        return false;
    }
    if (*slot && (*slot).width == w && (*slot).height == h) return true;
    *slot = bs_metal_texture(MTLPixelFormatRGBA16Float, (uint32_t)w, (uint32_t)h, rw, 1);
    if (!*slot) bs_err_set(err, cap, "failed allocating half-float exposure intermediate");
    return *slot != nil;
}

bool bs_exposure_add(id<MTLCommandBuffer> cb, BsExposure *e, id<MTLTexture> ink, id<MTLTexture> sum,
                     float weight, bool first, char *err, size_t cap) {
    if (!e || !e->plate.tex || !ink || !sum) {
        bs_err_set(err, cap, "missing exposure shutter texture");
        return false;
    }
    if (!isfinite(weight)) {
        bs_err_set(err, cap, "non-finite exposure shutter weight");
        return false;
    }
    if (e->plate.tex.width != sum.width || e->plate.tex.height != sum.height ||
        ink.width != sum.width || ink.height != sum.height) {
        bs_err_set(err, cap, "mismatched exposure shutter texture size");
        return false;
    }
    if (!g_add) g_add = bs_metal_compile_pipeline(bs_msl_hdr_exposure(), @"integrate", err, cap);
    if (!g_add || !ensure_half(&e->ink_sum, sum.width, sum.height, err, cap)) return false;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "HDR shutter", err, cap);
    if (!ce) return false;
    const float k[] = { weight, first ? 1.0f : 0.0f };
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:g_add];
    [ce setTexture:e->plate.tex atIndex:0];
    [ce setTexture:ink atIndex:1];
    [ce setTexture:sum atIndex:2];
    [ce setTexture:e->ink_sum atIndex:3];
    [ce setBytes:k length:sizeof(k) atIndex:0];
    return bs_metal_dispatch(ce, sum.width, sum.height);
}

static id<MTLTexture> g_moment_levels[5];
static id<MTLComputePipelineState> g_moments;

static unsigned prepare_moments(NSUInteger sw, NSUInteger sh, char *err, size_t cap) {
    if (!g_moments) g_moments = bs_metal_compile_pipeline(bs_msl_hdr_exposure(), @"aperture_moments", err, cap);
    if (!g_moments) return 0;
    for (unsigned i = 0; i < 5; i++) {
        sw = (sw + 15) / 16;
        sh = (sh + 15) / 16;
        if (!g_moment_levels[i] || g_moment_levels[i].width != sw || g_moment_levels[i].height != sh) {
            g_moment_levels[i] = bs_metal_texture(MTLPixelFormatRGBA32Float, (uint32_t)sw, (uint32_t)sh, rw, 1);
            if (!g_moment_levels[i]) {
                bs_err_set(err, cap, "failed allocating aperture moments");
                return 0;
            }
        }
        if (sw == 1 && sh == 1) return i + 1;
    }
    bs_err_set(err, cap, "sensor dimensions exceed moment pyramid");
    return 0;
}

id<MTLTexture> bs_aperture_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src, float stretch,
                                  bool separated_star,
                                  id<MTLTexture> __strong *focus, char *err, size_t cap) {
    if (!src || !focus || src.width == 0 || src.height == 0) {
        bs_err_set(err, cap, "missing aperture source texture");
        return nil;
    }
    const float cyl_stretch = (isfinite(stretch) && stretch > 0.0f) ? stretch : 0.0f;
    if (!g_peaks) g_peaks = bs_metal_compile_pipeline(bs_msl_hdr_exposure(), @"peaks", err, cap);
    if (!g_peaks) return nil;
    if (!g_blades) g_blades = bs_metal_compile_pipeline(bs_msl_hdr_exposure(), @"blades", err, cap);
    if (!g_blades) return nil;
    if (separated_star && !g_scatter) {
        g_scatter = bs_metal_compile_pipeline(bs_msl_hdr_exposure(), @"scatter", err, cap);
        if (!g_scatter) return nil;
    }
    const NSUInteger w = (src.width + 1) / 2, h = (src.height + 1) / 2;
    if (!ensure_half(&g_psf[0], w, h, err, cap) || !ensure_half(&g_psf[1], w, h, err, cap)) return nil;
    const unsigned mcount = prepare_moments(src.width, src.height, err, cap);
    if (!mcount) return nil;

    // Keep peaks, scatter, diffraction, and moment reduction in one serial
    // compute encoder; g_psf and g_moment_levels are tracked private textures.
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "aperture highlights", err, cap);
    if (!ce) return nil;
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    const MTLSize grid = MTLSizeMake(w, h, 1), group = MTLSizeMake(16, 16, 1);
    const uint32_t stellar = separated_star;
    [ce setComputePipelineState:g_peaks];
    [ce setBytes:&stellar length:sizeof(stellar) atIndex:0];
    [ce setTexture:src atIndex:0];
    [ce setTexture:g_psf[0] atIndex:1];
    [ce dispatchThreads:grid threadsPerThreadgroup:group];

    const float radius = fmaxf(4.0f, 42.0f * (float)h / 540.0f);
    unsigned i = 0;
    if (separated_star) {
        // A third of the longitudinal scale in RMS width: each pass
        // adds d*d/2 per axis and successive variances fall by four.
        [ce setComputePipelineState:g_scatter];
        for (float d = radius * .4f; d > .5f; d *= .5f) {
            [ce setTexture:g_psf[i] atIndex:0];
            i ^= 1;
            [ce setTexture:g_psf[i] atIndex:1];
            [ce setBytes:&d length:sizeof(d) atIndex:0];
            [ce dispatchThreads:grid threadsPerThreadgroup:group];
        }
    }
    [ce setComputePipelineState:g_blades];
    for (float step = 1; step < 4 * radius; step *= 3) {
        const float k[4] = { step, expf(-step/radius), expf(-step/(radius*(2+cyl_stretch))) };
        [ce setTexture:g_psf[i] atIndex:0];
        i ^= 1;
        [ce setTexture:g_psf[i] atIndex:1];
        [ce setBytes:k length:sizeof(k) atIndex:0];
        [ce dispatchThreads:grid threadsPerThreadgroup:group];
    }
    [ce setComputePipelineState:g_moments];
    id<MTLTexture> m = src;
    for (unsigned j = 0; j < mcount; j++) {
        id<MTLTexture> dst = g_moment_levels[j];
        const uint32_t first = j ? 0u : separated_star ? 2u : 1u;
        [ce setTexture:m atIndex:0];
        [ce setTexture:dst atIndex:1];
        [ce setBytes:&first length:sizeof(first) atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake(dst.width, dst.height, 1) threadsPerThreadgroup:group];
        m = dst;
    }
    [ce endEncoding];
    *focus = m;
    return g_psf[i];
}

NSString *bs_film_msl(void) {
    static const char k_msl[] = {
#embed "shaders/hdr_film.metal.inc"
    };
    static dispatch_once_t once;
    static NSString *s;
    dispatch_once(&once, ^{ s = bs_embed_msl(k_msl, sizeof(k_msl)); });
    return s;
}
