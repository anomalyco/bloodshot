// Optional CinemaGrade lens. Dual-Kawase down and up filters run on private RGBA16F levels,
// from half size to at most 1/128. RGB is additive radiance; A carries a broader, red-sensitive
// stock response, not opacity. No mip is read while being written.
#import "cinema_internal.h"
#include <math.h>

#pragma GCC visibility push(hidden)

enum { BS_BLOOM_LEVELS = 7 };
static id<MTLTexture> g_down[BS_BLOOM_LEVELS], g_up[BS_BLOOM_LEVELS - 1];
static id<MTLComputePipelineState> g_extract, g_reduce, g_expand;

static NSString *bs_msl_bloom(void) {
    static const char k_msl[] = {
#embed "shaders/bloom.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static bool ensure_level(id<MTLTexture> __strong *tex, uint32_t w, uint32_t h, char *err, size_t cap) {
    if ((*tex).width == w && (*tex).height == h) return true;
    *tex = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h,
                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1u);
    if (!*tex) bs_err_set(err, cap, "failed allocating CinemaGrade bloom pyramid");
    return *tex != nil;
}

static void encode_step(id<MTLComputeCommandEncoder> ce, id<MTLComputePipelineState> pipe,
                        id<MTLTexture> from, id<MTLTexture> to, id<MTLTexture> detail,
                        const float *params, size_t param_count, MTLBarrierScope barrier) {
    [ce memoryBarrierWithScope:barrier];
    [ce setComputePipelineState:pipe];
    [ce setTexture:from atIndex:0];
    [ce setTexture:to atIndex:1];
    if (detail) [ce setTexture:detail atIndex:2];
    if (params) [ce setBytes:params length:param_count * sizeof(float) atIndex:0];
    [ce dispatchThreads:MTLSizeMake(to.width, to.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

// This path carries the full (unthresholded) negative to the final
// graded resolve. Each level owns one separable scratch image, reused
// during reconstruction. Cache by size like the legacy bloom path.
enum { PSF_LEVELS = 9 };
typedef struct { id<MTLTexture> temp, low, up; } PsfLevel;
typedef struct {
    PsfLevel levels[PSF_LEVELS];
    id<MTLComputePipelineState> down, up;
} PsfPyramid;

static bool psf_texture(id<MTLTexture> __strong *tex, uint32_t w, uint32_t h, char *err, size_t cap) {
    if ((*tex).width == w && (*tex).height == h) return true;
    *tex = bs_metal_texture(MTLPixelFormatRGBA32Float, w, h,
                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1);
    if (!*tex) bs_err_set(err, cap, "failed allocating floating point lens pyramid");
    return *tex != nil;
}

static id<MTLTexture> psf_encode(PsfPyramid *lens, id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                 float fraction, float beta, float core, char *err, size_t cap) {
    if (fraction == 0) return src;
    if (!lens->up) {
        static const char code[] = {
#embed "shaders/bloom_optics.metal.inc"
        };
        NSString *s = bs_embed_msl(code, sizeof(code));
        lens->down = bs_metal_compile_pipeline(s, @"psf_reduce", err, cap);
        if (!lens->down) return nil;
        lens->up = bs_metal_compile_pipeline(s, @"psf_expand", err, cap);
        if (!lens->up) return nil;
    }
    // Gaussian scale mixture of the Moffat profile (1+r²/α²)^(-β).
    // With t=α²/(2σ²) the mass per log σ is proportional to t^(β-1) e^-t.
    // B8 + cell averaging has variance (8+1)/4 on each trip. Summing
    // both directions over the octaves gives (9/6)(4^level - 1).
    const double alpha = 4.0 * src.height / 1080.0;
    double mass[PSF_LEVELS], total = 0;
    const float horizontal[4] = {0,1}, vertical[4] = {1,1};
    // Allocate every pyramid level before opening the encoder so an allocation
    // failure can never leave an active encoder on cb.
    uint32_t lw = (uint32_t)src.width, lh = (uint32_t)src.height;
    unsigned n = 0;
    while (n < PSF_LEVELS && (lw > 1 || lh > 1)) {
        PsfLevel *p = &lens->levels[n];
        const uint32_t nw = (lw+1)/2, nh = (lh+1)/2;
        if (!psf_texture(&p->temp, nw, lh, err, cap) ||
            !psf_texture(&p->low, nw, nh, err, cap) ||
            !psf_texture(&p->up, lw, lh, err, cap)) return nil;
        lw = nw;
        lh = nh;
        const double v = 1.5 * ((1u << (2*(n+1))) - 1);
        const double a = alpha*alpha / (2*v);
        mass[n] = pow(a,beta-1) * exp(-a);
        total += mass[n++];
        if (core == 1) break;
    }
    if (!n) return src;
    // Keep all separable down/up passes in one serial compute encoder: one
    // initial buffer+texture barrier for src, then texture-only barriers
    // between dependent passes (including p->temp reuse).
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "CinemaGrade pyramid", err, cap);
    if (!ce) return nil;
    id<MTLTexture> t = src;
    for (unsigned i = 0; i < n; ++i) {
        PsfLevel *p = &lens->levels[i];
        MTLBarrierScope first = i == 0 ? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures) : MTLBarrierScopeTextures;
        encode_step(ce, lens->down, t, p->temp, nil, horizontal, 4u, first);
        encode_step(ce, lens->down, p->temp, p->low, nil, vertical, 4u, MTLBarrierScopeTextures);
        t = p->low;
    }
    // Work with normalized remaining mass at every step. The core is the
    // first round trip; avoid multiplying very dim wings into half precision.
    for (unsigned i = 0; i < n; ++i)
        mass[i] *= (1.0-core)/total;
    mass[0] += core;
    double tail = mass[n-1];
    while (n) {
        PsfLevel *p = &lens->levels[--n];
        id<MTLTexture> detail = n ? lens->levels[n-1].low : src;
        const double sum = n ? tail + mass[n-1] : tail;
        const float mix[4] = {0, (float)(tail/sum), n ? 0 : fraction};
        encode_step(ce, lens->up, t, p->temp, t, vertical, 4u, MTLBarrierScopeTextures);
        encode_step(ce, lens->up, p->temp, p->up, detail, mix, 4u, MTLBarrierScopeTextures);
        t = p->up;
        tail = sum;
    }
    [ce endEncoding];
    return t;
}

id<MTLTexture> bs_optical_psf_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                     float fraction, float beta, float core, char *err, size_t cap) {
    static PsfPyramid lens;
    return psf_encode(&lens, cb, src, fminf(1.0f, fmaxf(0.0f, fraction)),
                      fminf(BS_CINEMA_OPTICAL_WING_MAX, fmaxf(BS_CINEMA_OPTICAL_WING_MIN, beta)),
                      fminf(1.0f, fmaxf(0.0f, core)), err, cap);
}

id<MTLTexture> bs_bloom_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                               float threshold, float knee, float hal_threshold, float hal_knee,
                               float sigma, float stretch, float hal_spread, char *err, size_t cap) {
    if (!g_extract) g_extract = bs_metal_compile_pipeline(bs_msl_bloom(), @"bloom_extract", err, cap);
    if (!g_extract) return nil;
    if (!g_reduce) g_reduce = bs_metal_compile_pipeline(bs_msl_bloom(), @"bloom_reduce", err, cap);
    if (!g_reduce) return nil;
    if (!g_expand) g_expand = bs_metal_compile_pipeline(bs_msl_bloom(), @"bloom_expand", err, cap);
    if (!g_expand) return nil;

    // Fade the deepest octave in continuously so a keyframed radius never pops.
    const float rgb_depth = fminf(log2f(fmaxf(2.0f, sigma)), BS_BLOOM_LEVELS - 1);
    const float hs = isfinite(hal_spread) ? fminf(fmaxf(hal_spread, 0.0f), 1.0f) : 0.0f;
    const float hal_depth = hs > 0.0f
        ? fminf(log2f(fmaxf(2.0f, sigma * (1.0f + 3.0f * hs))), BS_BLOOM_LEVELS - 1) : rgb_depth;
    const float depth = fmaxf(rgb_depth, hal_depth);
    uint32_t w = ((uint32_t)src.width + 1u) / 2u, h = ((uint32_t)src.height + 1u) / 2u;
    if (!ensure_level(&g_down[0], w, h, err, cap)) return nil;
    const bool linear = src.pixelFormat == MTLPixelFormatRGBA16Float || src.pixelFormat == MTLPixelFormatRGBA32Float;
    const bool sep_hal = hal_threshold > 0.0f;
    const float key[8] = {
        threshold, knee, linear ? 1.0f : 0.0f, sep_hal ? 1.0f : 0.0f,
        sep_hal ? hal_threshold : 0.0f, sep_hal ? hal_knee : 0.0f, 0.0f, 0.0f,
    };
    int n = 0;
    while (n < depth && (w > 1 || h > 1)) {
        if (!ensure_level(&g_up[n], w, h, err, cap)) return nil;
        w = (w + 1u) / 2u;
        h = (h + 1u) / 2u;
        if (!ensure_level(&g_down[n+1], w, h, err, cap)) return nil;
        ++n;
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "CinemaGrade pyramid", err, cap);
    if (!ce) return nil;
    encode_step(ce, g_extract, src, g_down[0], nil, key, 8u, MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
    for (int i = 0; i < n; ++i)
        encode_step(ce, g_reduce, g_down[i], g_down[i+1], nil, NULL, 0u, MTLBarrierScopeTextures);
    id<MTLTexture> tail = g_down[n];
    const float hmix = hs > 0.0f ? (0.94f + 0.035f * hs) : 0.94f;
    while (n > 0) {
        --n;
        const float rw = fminf(fmaxf(rgb_depth - n, 0.0f), 1.0f);
        const float hw = hs > 0.0f ? fminf(fmaxf(hal_depth - n, 0.0f), 1.0f) : rw;
        const float mix[4] = { rw, stretch, hw, hmix };
        encode_step(ce, g_expand, tail, g_up[n], g_down[n], mix, 4u, MTLBarrierScopeTextures);
        tail = g_up[n];
    }
    [ce endEncoding];
    return tail;
}

// Linear optical bench for gpu_optics_tests. It uses the production lens
// kernels with a separate scratch set, preserving very faint wings for CPU
// integration. Do not view-transform or quantize these measurements.
BLOODSHOT_EXPORT uint64_t bloodshot_optics_linear(float *rgba, uint64_t len, uint32_t w, uint32_t h,
                                              const float *params, uint64_t count) {
    if (!rgba || !w || !h || w > 16384 || h > 16384 || len != (uint64_t)w*h*4 ||
        !params || count != (uint64_t)BS_CINEMA_SLOTS ||
        !(params[BS_CINEMA_OPTICAL_ENABLED] > 0.5f) ||
        !(params[BS_CINEMA_OPTICAL_VEILING] > 0.0f && params[BS_CINEMA_OPTICAL_VEILING] <= 1.0f) ||
        !(params[BS_CINEMA_OPTICAL_WING_POWER] >= BS_CINEMA_OPTICAL_WING_MIN &&
          params[BS_CINEMA_OPTICAL_WING_POWER] <= BS_CINEMA_OPTICAL_WING_MAX) ||
        !(params[BS_CINEMA_OPTICAL_CORE_WEIGHT] >= 0.0f && params[BS_CINEMA_OPTICAL_CORE_WEIGHT] <= 1.0f)) return 0;
    if (w == 1 && h == 1) return 1;
    @autoreleasepool {
        BsSharedTex plate = {0};
        if (!bs_shared_tex_ensure(&plate,MTLPixelFormatRGBA16Float,w,h,MTLTextureUsageShaderRead)) return 0;
        const size_t row = w*4;
        for (unsigned y=0; y<h; ++y) {
            _Float16 *p = (_Float16 *)((uint8_t *)plate.buf.contents + plate.bpr*y);
            for (size_t i=0; i<row; ++i)
                p[i] = rgba[y*row+i];
        }
        PsfPyramid lens = {0};
        char err[BS_ERR_CAP] = {0};
        id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
        id<MTLTexture> image = psf_encode(&lens, cb, plate.tex, params[BS_CINEMA_OPTICAL_VEILING],
            params[BS_CINEMA_OPTICAL_WING_POWER], params[BS_CINEMA_OPTICAL_CORE_WEIGHT], err, sizeof(err));
        size_t stride = (row*sizeof(float)+255) & ~(size_t)255;
        id<MTLBuffer> buf = [bs_metal_device() newBufferWithLength:stride*h options:MTLResourceStorageModeShared];
        if (!image || !buf) return 0;
        id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb,"optical bench",err,sizeof(err));
        if (!blit) return 0;
        [blit copyFromTexture:image sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(w,h,1) toBuffer:buf destinationOffset:0
       destinationBytesPerRow:stride destinationBytesPerImage:0];
        [blit endEncoding];
        if (!bs_metal_finish(cb,"optical bench",err,sizeof(err))) return 0;
        for (unsigned y=0; y<h; ++y)
            memcpy(rgba+y*row,(uint8_t *)buf.contents+stride*y,row*sizeof(float));
        return 1;
    }
}
