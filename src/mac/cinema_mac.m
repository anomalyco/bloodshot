// CinemaGrade: the last Metal post-pass of bloodshot on Apple Silicon. It films the finished
// frame (after the shader stamps, the pre-comp layers and MacroLens) the way a cinema camera
// would: light blooms off bright ink, the film base throws a warm halation back, the lens splits
// colour toward the corners and falls off by the cosine-fourth law, and the stock has grain.
//
//   Slot 15 >= 1 replaces passes 1–5 with bloom_mac.m's half-resolution HDR pyramid.
//   Pass 1 `cinema_extract`     A 4x4 box downsample into a quarter-resolution RGBA16F texture,
//                               keeping only what is brighter than the bloom threshold (by its
//                               brightest channel, so saturated #FF2A2A blooms like white).
//   Pass 2/3 `cinema_blur` (x2) A separable Gaussian with paired bilinear taps: the bloom's core.
//   Pass 4/5 `cinema_blur` (x2) The core blurred again to twice its sigma: the long tail of a
//                               real lens's point spread, and the film base's halation.
//   Pass 6 `cinema_resolve`     Per output pixel, in linear light: radial chromatic dispersion
//                               (R sampled inward so it lands outward, B the reverse, G and the
//                               centre untouched), the ambient key light screened over the frame,
//                               bloom (core + tail) and warm halation (tail) added, cosine-fourth
//                               vignette, then sRGB, the printed sheet's ink speckle (multiply)
//                               and paper tooth (screen) pinned to the frame, luminance-weighted
//                               monochrome grain and white-noise TPDF dither.
//
// Slot layout, clamp limits, and `BsCinemaGpu` live in `src/gpu/cinema_abi.h` (46 floats,
// matching `CinemaGrade.gpu_params` in `src/shading/grade/cinema.blood`).
//
// A block with every strength at zero returns without touching the frame. The device, queue and
// pipeline compiler are the shared runtime's (metal_shared.h); the library is compiled once and
// the size-keyed textures and the output buffer are reused across frames: a warm call allocates
// no texture, buffer or pipeline. Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "cinema_internal.h"
#import "hdr_internal.h"
#include "../gpu/cinema_abi.h"
#include "../gpu/color_transfer_abi.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// Paired bilinear taps a side: a 3-sigma kernel reaching 96 quarter-resolution pixels.
enum { BS_CN_MAX_TAPS = 48 };

// Largest Gaussian sigma in quarter-resolution pixels (the halation pass runs at sqrt(3) x bloom).
static const float kBsCinemaMaxSigmaQ = 32.0f;

typedef struct {
    float dir[4];     // dx, dy, centre weight, paired tap count
    uint32_t d[4];    // quarter width, quarter height, unused
    float taps[2 * BS_CN_MAX_TAPS];  // (offset, weight) pairs
} BsCinemaBlurGpu;

static NSString *bs_msl_cinema(void) {
    static const char k_msl[] = {
#embed "shaders/cinema.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static pthread_mutex_t g_cn_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_cn_err[BS_ERR_CAP];
static id<MTLComputePipelineState> g_cn_extract = nil;
static id<MTLComputePipelineState> g_cn_blur = nil;
static id<MTLComputePipelineState> g_cn_resolve[8];
static id<MTLComputePipelineState> g_cn_tooth_pso = nil;
static BsSharedTex g_cn_src;
static BsSharedTex g_cn_dst;
static id<MTLTexture> g_cn_qa = nil;
static id<MTLTexture> g_cn_qb = nil;
static id<MTLTexture> g_cn_qc = nil;
static id<MTLTexture> g_cn_ea = nil;
static id<MTLTexture> g_cn_eb = nil;
static id<MTLTexture> g_cn_tooth = nil;
static uint64_t g_cn_gpu_ns = 0uLL;

// Copies the last CinemaGrade error into `out` and returns the number of bytes written.
BLOODSHOT_EXPORT uint64_t bloodshot_cinema_last_error(uint8_t *out_ptr, uint64_t out_len) {
    pthread_mutex_lock(&g_cn_mu);
    const uint64_t n = bs_err_copy(g_cn_err, sizeof(g_cn_err), out_ptr, out_len);
    pthread_mutex_unlock(&g_cn_mu);
    return n;
}

// GPU execution time of the last completed CinemaGrade command buffer, in nanoseconds.
BLOODSHOT_EXPORT uint64_t bloodshot_cinema_last_gpu_ns(void) {
    pthread_mutex_lock(&g_cn_mu);
    const uint64_t ns = g_cn_gpu_ns;
    pthread_mutex_unlock(&g_cn_mu);
    return ns;
}

static bool cn_ensure_pipelines(bool gaussian, unsigned key) {
    // The plate resolve contains AgX, diffraction, title coverage and
    // spectrally tinted lens ghosts. They do not apply to display ink.
    // Specialize these branches and the expensive print-tooth lattice so a
    // flat frame doesn't inherit their register or instruction footprint.
    static NSString *source[8];
    if (!source[key]) {
        NSString *m = [bs_msl_cinema() stringByReplacingOccurrencesOfString:@"// FILM" withString:bs_film_msl()];
        source[key] = [NSString stringWithFormat:@"#define CN_FLOAT_OUT %u\n#define CN_LINEAR %u\n#define CN_TOOTH %u\n%@%@",
            (key >> 2) & 1u, (key >> 1) & 1u, key & 1u, bs_metal_msl_common(), m];
    }
    NSString *program = source[key];
    if (!g_cn_resolve[key]) g_cn_resolve[key] = bs_metal_compile_pipeline(program, @"cinema_resolve", g_cn_err, sizeof(g_cn_err));
    if (!g_cn_resolve[key] || !bs_metal_queue()) return false;
    if ((key & 1u) && !g_cn_tooth_pso) {
        g_cn_tooth_pso = bs_metal_compile_pipeline(program, @"cinema_tooth_bake", g_cn_err, sizeof(g_cn_err));
        if (!g_cn_tooth_pso) return false;
    }
    if (!gaussian) return true;
    if (!g_cn_extract) g_cn_extract = bs_metal_compile_pipeline(program, @"cinema_extract", g_cn_err, sizeof(g_cn_err));
    if (g_cn_extract && !g_cn_blur) g_cn_blur = bs_metal_compile_pipeline(program, @"cinema_blur", g_cn_err, sizeof(g_cn_err));
    return g_cn_extract && g_cn_blur;
}

// The frame is uploaded into unified memory and the graded frame is written by the resolve
// kernel straight into a shared buffer (both sides of the round trip are memcpys); the three
// quarter-resolution bloom textures keep the GPU's layout.
static bool cn_ensure_quarter(uint32_t qw, uint32_t qh) {
    if (g_cn_qc && g_cn_qa.width == qw && g_cn_qa.height == qh) return true;
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    g_cn_qa = bs_metal_texture(MTLPixelFormatRGBA16Float, qw, qh, rw, 1u);
    g_cn_qb = g_cn_qa ? bs_metal_texture(MTLPixelFormatRGBA16Float, qw, qh, rw, 1u) : nil;
    g_cn_qc = g_cn_qb ? bs_metal_texture(MTLPixelFormatRGBA16Float, qw, qh, rw, 1u) : nil;
    if (!g_cn_qc) bs_err_set(g_cn_err, sizeof(g_cn_err), "failed allocating CinemaGrade quarter textures");
    return g_cn_qc != nil;
}

// Eighth-resolution scratch pair allocated only when halation_spread pushes tail_sigma past
// kBsCinemaMaxSigmaQ (32 qpx), keeping a full 3-sigma Gaussian inside BS_CN_MAX_TAPS (48).
static bool cn_ensure_eighth(uint32_t ew, uint32_t eh) {
    if (g_cn_eb && g_cn_ea.width == ew && g_cn_ea.height == eh) return true;
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    g_cn_ea = bs_metal_texture(MTLPixelFormatRGBA16Float, ew, eh, rw, 1u);
    g_cn_eb = g_cn_ea ? bs_metal_texture(MTLPixelFormatRGBA16Float, ew, eh, rw, 1u) : nil;
    if (!g_cn_eb) bs_err_set(g_cn_err, sizeof(g_cn_err), "failed allocating CinemaGrade eighth textures");
    return g_cn_eb != nil;
}

static bool cn_ensure_textures(uint32_t w, uint32_t h) {
    if (bs_shared_tex_ensure(&g_cn_src, MTLPixelFormatBGRA8Unorm_sRGB, w, h, MTLTextureUsageShaderRead)
        && bs_shared_tex_ensure(&g_cn_dst, MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderWrite)) {
        return true;
    }
    bs_err_set(g_cn_err, sizeof(g_cn_err), "failed allocating CinemaGrade shared textures");
    return false;
}

static inline float cn_clamp(float v, float lo, float hi) {
    if (!isfinite(v)) return lo;
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float cn_clamp_s(float v, float lo, float hi) {
    if (!isfinite(v)) return 0.0f;
    return v < lo ? lo : (v > hi ? hi : v);
}

// Smooth continuous knee around 1.0 for a dedicated halation threshold so practical lamps
// above ~1.3 halate warmly without pulling in matte plaster or jumping at the 1.0 boundary.
static inline void cn_halation_knee(float raw, bool linear, float *out_th, float *out_knee) {
    if (!linear) {
        const float th = bs_srgb_to_lin(cn_clamp(raw, 0.0f, 1.0f));
        *out_th = fmaxf(th, 1.0e-6f);
        *out_knee = fmaxf(th * 0.5f, 1.0e-4f);
        return;
    }
    const float v = cn_clamp(raw, 0.0f, BS_CINEMA_THRESHOLD_MAX);
    const float base = v <= 1.0f ? bs_srgb_to_lin(v) : v;
    const float u = cn_clamp((v - 0.65f) / (1.25f - 0.65f), 0.0f, 1.0f);
    const float t = u * u * (3.0f - 2.0f * u);
    const float knee_frac = 0.5f + (0.08f - 0.5f) * t;
    const float knee = fmaxf(base * knee_frac, 1.0e-4f);
    *out_th = fmaxf(base + knee * t, 1.0e-6f);
    *out_knee = knee;
}

// Fills `b` for one separable Gaussian pass of `sigma` quarter-resolution px along (dx, dy).
static void cn_fill_blur(BsCinemaBlurGpu *b, float sigma, float dx, float dy, uint32_t qw, uint32_t qh) {
    float w0 = 1.0f;
    long reach = 0;
    const int n = bs_gauss_taps(sigma, BS_CN_MAX_TAPS, b->taps, &w0, &reach);
    b->dir[0] = dx;
    b->dir[1] = dy;
    b->dir[2] = w0;
    b->dir[3] = (float)n;
    b->d[0] = qw;
    b->d[1] = qh;
    b->d[2] = 0u;
    b->d[3] = 0u;
}

static void cn_encode_blur(
    id<MTLComputeCommandEncoder> ce,
    id<MTLTexture> from,
    id<MTLTexture> to,
    const BsCinemaBlurGpu *b,
    uint32_t qw,
    uint32_t qh
) {
    [ce setTexture:from atIndex:0];
    [ce setTexture:to atIndex:1];
    [ce setBytes:b length:sizeof(*b) atIndex:0];
    [ce dispatchThreads:MTLSizeMake(qw, qh, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
}

// `params_ptr` must point to a full `BS_CINEMA_SLOTS` (46-float) block.
static bool cn_prepare_gpu(
    const float *params_ptr,
    uint32_t width,
    uint32_t height,
    uint32_t grain_seed,
    BsCinemaGpu *out_g,
    bool *out_glow,
    bool linear
) {
    const bool optical = linear && params_ptr[BS_CINEMA_OPTICAL_ENABLED] > 0.5f;
    const float opt_veil = optical ? cn_clamp(params_ptr[BS_CINEMA_OPTICAL_VEILING], 0.0f, 1.0f) : 0.0f;
    const float opt_ev = optical
        ? cn_clamp_s(params_ptr[BS_CINEMA_OPTICAL_EXPOSURE_EV], -BS_CINEMA_OPTICAL_EV_MAX, BS_CINEMA_OPTICAL_EV_MAX) : 0.0f;
    const float opt_curve = optical ? cn_clamp(params_ptr[BS_CINEMA_OPTICAL_SENSOR_CURVE], 0.0f, 1.0f) : 0.0f;
    const float bloom = optical ? 0.0f : cn_clamp(params_ptr[BS_CINEMA_BLOOM], 0.0f, BS_CINEMA_BLOOM_MAX);
    const float halation = optical ? 0.0f : cn_clamp(params_ptr[BS_CINEMA_HALATION], 0.0f, BS_CINEMA_HALATION_MAX);
    const float ca = cn_clamp(params_ptr[BS_CINEMA_CA], 0.0f, BS_CINEMA_CA_DEVICE_MAX);
    const float vignette = cn_clamp(params_ptr[BS_CINEMA_VIGNETTE], 0.0f, BS_CINEMA_VIGNETTE_MAX);
    const float grain = cn_clamp(params_ptr[BS_CINEMA_GRAIN], 0.0f, BS_CINEMA_GRAIN_MAX);
    const float amb = cn_clamp(params_ptr[BS_CINEMA_AMB_STRENGTH], 0.0f, BS_CINEMA_AMB_MAX);
    const float ar = cn_clamp(params_ptr[BS_CINEMA_AMB_R], 0.0f, BS_CINEMA_AMB_MAX) * amb;
    const float ag = cn_clamp(params_ptr[BS_CINEMA_AMB_G], 0.0f, BS_CINEMA_AMB_MAX) * amb;
    const float ab = cn_clamp(params_ptr[BS_CINEMA_AMB_B], 0.0f, BS_CINEMA_AMB_MAX) * amb;
    float tooth = cn_clamp(params_ptr[BS_CINEMA_TOOTH], 0.0f, BS_CINEMA_TOOTH_MAX);
    if (tooth <= BS_CINEMA_TOOTH_MIN) tooth = 0.0f;
    const float veil = (linear && !optical) ? cn_clamp(params_ptr[BS_CINEMA_VEIL], 0.0f, 1.0f) : 0.0f;
    const float coating = (linear && !optical) ? cn_clamp(params_ptr[BS_CINEMA_COATING], 0.0f, 1.0f) : 0.0f;
    const float raw_star = isfinite(params_ptr[BS_CINEMA_STAR])
        ? params_ptr[BS_CINEMA_STAR] : BS_CINEMA_STAR_INHERIT;
    const float star = (linear && !optical)
        ? (raw_star >= 0.0f ? cn_clamp(raw_star, 0.0f, BS_CINEMA_STAR_MAX) : bloom) : 0.0f;
    const float sat_k = isfinite(params_ptr[BS_CINEMA_SATURATION])
        ? cn_clamp(params_ptr[BS_CINEMA_SATURATION], 0.0f, BS_CINEMA_SATURATION_MAX) : 1.0f;
    const bool custom_hal = isfinite(params_ptr[BS_CINEMA_HAL_TINT_R]) && params_ptr[BS_CINEMA_HAL_TINT_R] >= 0.0f;
    const float htr = custom_hal ? cn_clamp(params_ptr[BS_CINEMA_HAL_TINT_R], 0.0f, BS_CINEMA_HAL_TINT_MAX) : BS_CINEMA_HAL_TINT_INHERIT;
    const float htg = custom_hal ? cn_clamp(params_ptr[BS_CINEMA_HAL_TINT_G], 0.0f, BS_CINEMA_HAL_TINT_MAX) : BS_CINEMA_HAL_TINT_INHERIT;
    const float htb = custom_hal ? cn_clamp(params_ptr[BS_CINEMA_HAL_TINT_B], 0.0f, BS_CINEMA_HAL_TINT_MAX) : BS_CINEMA_HAL_TINT_INHERIT;
    const bool glow = bloom > 0.0f || halation > 0.0f || veil > 0.0f || coating > 0.0f || star > 0.0f;
    const bool lit = ar > 0.0f || ag > 0.0f || ab > 0.0f;
    if (!linear && !glow && !lit && ca <= 0.0f && vignette <= 0.0f && grain <= 0.0f && tooth <= 0.0f && sat_k == 1.0f) return false;
    const uint32_t qw = (width + 3u) / 4u;
    const uint32_t qh = (height + 3u) / 4u;
    // Above display white the threshold is the low edge of a scene-linear
    // knee. Do not let the prefilter collect ordinary diffuse surfaces.
    const float threshold = params_ptr[BS_CINEMA_THRESHOLD];
    const bool hdr_cut = linear && threshold > 1.0f;
    const float th = hdr_cut ? threshold : bs_srgb_to_lin(cn_clamp(threshold, 0.0f, 1.0f));
    const float knee = fmaxf(th * (hdr_cut ? 0.08f : 0.5f), 1.0e-4f);
    float hal_th = 0.0f, hal_knee = 0.0f;
    if (isfinite(params_ptr[BS_CINEMA_HAL_THRESHOLD]) && params_ptr[BS_CINEMA_HAL_THRESHOLD] > 0.0f) {
        cn_halation_knee(params_ptr[BS_CINEMA_HAL_THRESHOLD], linear, &hal_th, &hal_knee);
    }
    uint32_t hal_knee_bits = 0u;
    memcpy(&hal_knee_bits, &hal_knee, sizeof(hal_knee_bits));
    const float contrast = (linear && params_ptr[BS_CINEMA_CONTRAST] > 0.0f)
        ? cn_clamp(params_ptr[BS_CINEMA_CONTRAST], BS_CINEMA_CONTRAST_MIN, BS_CINEMA_CONTRAST_MAX) : 1.0f;
    const float agx_ocio = (linear && params_ptr[BS_CINEMA_AGX_OCIO] > 0.5f) ? 1.0f : 0.0f;
    const float radius = cn_clamp(params_ptr[BS_CINEMA_AMB_RADIUS], BS_CINEMA_AMB_RADIUS_MIN, BS_CINEMA_AMB_RADIUS_MAX);
    *out_glow = glow;
    *out_g = (BsCinemaGpu){
        .bloom = { hdr_cut ? th + knee : th, knee, bloom, halation },
        .optics = { ca, 1.0f / sqrtf(1.0f - vignette) - 1.0f, grain, tooth },
        .amb = { ar, ag, ab, 1.0f / (radius * radius) },
        .pos = {
            cn_clamp(params_ptr[BS_CINEMA_AMB_U], -BS_CINEMA_AMB_POS_MAX, BS_CINEMA_AMB_POS_MAX),
            cn_clamp(params_ptr[BS_CINEMA_AMB_V], -BS_CINEMA_AMB_POS_MAX, BS_CINEMA_AMB_POS_MAX),
            (float)width / (float)height,
            glow ? cn_clamp(params_ptr[BS_CINEMA_PYRAMID], 0.0f, BS_CINEMA_PYRAMID_MAX) : 0.0f,
        },
        .stock = { linear ? cn_clamp(params_ptr[BS_CINEMA_STOCK], 0.0f, 1.0f) : 0.0f,
                   veil, coating,
                   linear ? cn_clamp(params_ptr[BS_CINEMA_DIFFUSION], 0.0f, 1.0f) : 0.0f },
        .look = { contrast, agx_ocio, hal_th, star },
        .d = { width, height, grain_seed, linear ? 1u : 0u },
        .q = { qw, qh, 0u, hal_knee_bits },
        .film0 = {
            cn_clamp(params_ptr[BS_CINEMA_GRAIN_SIZE], 0.0f, BS_CINEMA_GRAIN_SIZE_MAX),
            cn_clamp(params_ptr[BS_CINEMA_GRAIN_CHROMA], 0.0f, 1.0f),
            linear ? cn_clamp(params_ptr[BS_CINEMA_MTF_SOFT], 0.0f, BS_CINEMA_MTF_SOFT_MAX) : 0.0f,
            linear ? cn_clamp(params_ptr[BS_CINEMA_CORNER_SOFT], 0.0f, BS_CINEMA_CORNER_SOFT_MAX) : 0.0f,
        },
        .film1 = {
            linear ? cn_clamp_s(params_ptr[BS_CINEMA_DISTORT_K1], -BS_CINEMA_DISTORT_K1_MAX, BS_CINEMA_DISTORT_K1_MAX) : 0.0f,
            linear ? cn_clamp(params_ptr[BS_CINEMA_TOE_LIFT], 0.0f, BS_CINEMA_TOE_LIFT_MAX) : 0.0f,
            linear ? cn_clamp_s(params_ptr[BS_CINEMA_TOE_WARMTH], -1.0f, 1.0f) : 0.0f,
            linear ? cn_clamp(params_ptr[BS_CINEMA_SUB_SAT], 0.0f, BS_CINEMA_SUB_SAT_MAX) : 0.0f,
        },
        .film2 = {
            linear ? cn_clamp_s(params_ptr[BS_CINEMA_PRINT_WARMTH], -1.0f, 1.0f) : 0.0f,
            cn_clamp(params_ptr[BS_CINEMA_HAL_SPREAD], 0.0f, 1.0f),
            linear ? cn_clamp(params_ptr[BS_CINEMA_GATE_WEAVE], 0.0f, BS_CINEMA_GATE_WEAVE_MAX) : 0.0f,
            linear ? cn_clamp(params_ptr[BS_CINEMA_FLICKER], 0.0f, BS_CINEMA_FLICKER_MAX) : 0.0f,
        },
        .camera = { optical ? 1.0f : 0.0f, opt_veil, opt_ev, opt_curve },
        .chroma = { htr, htg, htb, sat_k },
    };
    return true;
}

static bool cn_encode_locked(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> src_srgb,
    id<MTLTexture> ink,
    id<MTLTexture> dst_unorm,
    const BsCinemaGpu *g,
    bool glow,
    float sigma_param,
    float opt_wing,
    float opt_core,
    char *err_buf,
    size_t err_cap
) {
    const uint32_t width = g->d[0], height = g->d[1], qw = g->q[0], qh = g->q[1];
    const bool optical = g->camera[0] > 0.5f;
    const bool pyramid = !optical && g->pos[3] >= 1.0f;
    const bool gaussian = !optical && glow && !pyramid;
    const float sigma = gaussian ? cn_clamp(sigma_param * 0.25f, 0.8f, kBsCinemaMaxSigmaQ / 1.7320508f) : 0.0f;
    const float tail_sigma = !gaussian ? 0.0f : (g->film2[1] > 0.0f
        ? fminf(sigma * 1.7320508f * (1.0f + g->film2[1]), kBsCinemaMaxSigmaQ * 2.0f)
        : sigma * 1.7320508f);
    const bool eighth_tail = gaussian && tail_sigma > kBsCinemaMaxSigmaQ;
    const uint32_t ew = (qw + 1u) / 2u, eh = (qh + 1u) / 2u;
    const bool use_tooth = g->optics[3] > 0.0f;
    const bool float_out = dst_unorm.pixelFormat == MTLPixelFormatRGBA16Float
                        || dst_unorm.pixelFormat == MTLPixelFormatRGBA32Float;
    const unsigned variant = (float_out ? 4u : 0u) | (ink ? 2u : 0u) | (use_tooth ? 1u : 0u);
    if (!cn_ensure_pipelines(gaussian, variant) || (gaussian && !cn_ensure_quarter(qw, qh))
        || (eighth_tail && !cn_ensure_eighth(ew, eh))) {
        if (err_buf != g_cn_err) bs_err_set(err_buf, err_cap, g_cn_err);
        return false;
    }
    id<MTLTexture> tooth_tex = g_cn_tooth;
    bool bake_tooth = false;
    if (use_tooth && (!tooth_tex || tooth_tex.width != width || tooth_tex.height != height)) {
        tooth_tex = bs_metal_texture(MTLPixelFormatRG16Unorm, width, height,
                                     MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1u);
        if (!tooth_tex) {
            bs_err_set(err_buf, err_cap, "failed allocating CinemaGrade print-tooth texture");
            return false;
        }
        bake_tooth = true;
    }
    // Bind valid read-only textures even on the no-glow branch.
    id<MTLTexture> light = src_srgb, tail = src_srgb, spikes = src_srgb;
    id<MTLComputeCommandEncoder> re = nil;
    if (optical) {
        if (g->camera[1] > 0.0f) {
            light = bs_optical_psf_encode(cb, src_srgb, g->camera[1], opt_wing, opt_core, err_buf, err_cap);
            if (!light) return false;
        }
        re = bs_metal_compute(cb, "CinemaGrade", err_buf, err_cap);
        if (!re) return false;
        if (ink) [re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    } else if (pyramid) {
        float hal_knee = 0.0f;
        memcpy(&hal_knee, &g->q[3], sizeof(hal_knee));
        light = bs_bloom_encode(cb, src_srgb, g->bloom[0], g->bloom[1], g->look[2], hal_knee,
                                cn_clamp(sigma_param, 0.0f, 256.0f), g->pos[3] - 1.0f, g->film2[1], err_buf, err_cap);
        if (!light) return false;
        if (ink && (g->look[3] > 0.0f || g->stock[1] > 0.0f || g->stock[2] > 0.0f)) {
            spikes = bs_aperture_encode(cb, src_srgb, g->pos[3] - 1, g->q[2] != 0u, &tail, err_buf, err_cap);
            if (!spikes) return false;
        }
        re = bs_metal_compute(cb, "CinemaGrade", err_buf, err_cap);
        if (!re) return false;
        if (ink) [re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    } else if (gaussian) {
        light = g_cn_qa;
        tail = eighth_tail ? g_cn_eb : g_cn_qc;
        // Keep extract, all four separable blurs and resolve in one compute encoder
        // separated by texture barriers to cut encoder overhead without changing a bit.
        re = bs_metal_compute(cb, "CinemaGrade", err_buf, err_cap);
        if (!re) return false;
        [re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        [re setComputePipelineState:g_cn_extract];
        [re setTexture:src_srgb atIndex:0];
        [re setTexture:g_cn_qa atIndex:1];
        [re setBytes:g length:sizeof(*g) atIndex:0];
        [re dispatchThreads:MTLSizeMake(qw, qh, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [re memoryBarrierWithScope:MTLBarrierScopeTextures];

        BsCinemaBlurGpu b;
        [re setComputePipelineState:g_cn_blur];
        cn_fill_blur(&b, sigma, 1.0f, 0.0f, qw, qh);
        cn_encode_blur(re, g_cn_qa, g_cn_qb, &b, qw, qh);
        b.dir[0] = 0.0f;
        b.dir[1] = 1.0f;
        cn_encode_blur(re, g_cn_qb, g_cn_qa, &b, qw, qh);

        if (eighth_tail) {
            // g_cn_qa is already blurred with sigma > 9.2 qpx; one 1/8-res pass covers the full
            // 3-sigma tail (<= 32 eighth-res px) in the same normalized [0, 1] UV frame as quv.
            cn_fill_blur(&b, tail_sigma * 0.5f, 1.0f, 0.0f, ew, eh);
            cn_encode_blur(re, g_cn_qa, g_cn_ea, &b, ew, eh);
            b.dir[0] = 0.0f;
            b.dir[1] = 1.0f;
            cn_encode_blur(re, g_cn_ea, g_cn_eb, &b, ew, eh);
        } else {
            cn_fill_blur(&b, tail_sigma, 1.0f, 0.0f, qw, qh);
            cn_encode_blur(re, g_cn_qa, g_cn_qb, &b, qw, qh);
            b.dir[0] = 0.0f;
            b.dir[1] = 1.0f;
            cn_encode_blur(re, g_cn_qb, g_cn_qc, &b, qw, qh);
        }
    } else {
        re = bs_metal_compute(cb, "CinemaGrade", err_buf, err_cap);
        if (!re) return false;
        [re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    }
    if (bake_tooth) {
        [re setComputePipelineState:g_cn_tooth_pso];
        [re setTexture:tooth_tex atIndex:0];
        [re dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [re memoryBarrierWithScope:MTLBarrierScopeTextures];
        g_cn_tooth = tooth_tex;
    }
    [re setComputePipelineState:g_cn_resolve[variant]];
    [re setTexture:src_srgb atIndex:0];
    [re setTexture:light atIndex:1];
    [re setTexture:tail atIndex:2];
    [re setTexture:dst_unorm atIndex:3];
    [re setTexture:ink ?: src_srgb atIndex:4];
    [re setTexture:spikes atIndex:5];
    [re setTexture:use_tooth ? g_cn_tooth : src_srgb atIndex:6];
    [re setBytes:g length:sizeof(*g) atIndex:0];
    return bs_metal_dispatch(re, width, height);
}

bool bs_cinema_encode_tex(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> src_srgb,
    id<MTLTexture> ink,
    id<MTLTexture> dst_unorm,
    uint32_t width,
    uint32_t height,
    const float *params,
    uint32_t grain_seed,
    bool separated_star,
    bool *out_noop,
    char *err_buf,
    size_t err_cap
) {
    if (out_noop) *out_noop = false;
    if (width == 0u || height == 0u) {
        if (out_noop) *out_noop = true;
        return true;
    }
    if (!params || !dst_unorm) {
        bs_err_set(err_buf, err_cap, "CinemaGrade params or destination texture is NULL");
        return false;
    }
    BsCinemaGpu g;
    bool glow = false;
    // The linear negative gets exactly one dispersion, one halation and
    // one set of spikes. Display-referred canvases keep the portable grade.
    float prefix[BS_CINEMA_SLOTS];
    const bool print = ink && (params[BS_PRINT_CA]>0 || params[BS_PRINT_HALATION]>0 || params[BS_PRINT_DIFFRACTION]>0);
    if (print) {
        memcpy(prefix,params,sizeof(prefix));
        if (params[BS_PRINT_CA]>0) prefix[BS_CINEMA_CA]=0;
        if (params[BS_PRINT_HALATION]>0) prefix[BS_CINEMA_HALATION]=0;
        if (params[BS_PRINT_DIFFRACTION]>0) prefix[BS_CINEMA_STAR]=0;
    }
    if (!cn_prepare_gpu(print ? prefix : params, width, height, grain_seed, &g, &glow, ink != nil)) {
        if (out_noop) *out_noop = true;
        return true;
    }
    const float opt_wing = cn_clamp(params[BS_CINEMA_OPTICAL_WING_POWER], BS_CINEMA_OPTICAL_WING_MIN, BS_CINEMA_OPTICAL_WING_MAX);
    const float opt_core = cn_clamp(params[BS_CINEMA_OPTICAL_CORE_WEIGHT], 0.0f, 1.0f);
    pthread_mutex_lock(&g_cn_mu);
    g.q[2] = separated_star ? 1u : 0u;
    if (ink && glow) g.pos[3] = fmaxf(1.0f, g.pos[3]);
    if (print) src_srgb = bs_print_encode(cb,src_srgb,params,err_buf,err_cap);
    const bool ok = src_srgb && cn_encode_locked(cb, src_srgb, ink, dst_unorm, &g, glow,
        params[BS_CINEMA_SIGMA], opt_wing, opt_core, err_buf, err_cap);
    pthread_mutex_unlock(&g_cn_mu);
    if (ok && getenv("BLOODSHOT_GPU_INFO") != NULL) {
        const bool linear = ink != nil;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status != MTLCommandBufferStatusCompleted) return;
            const double dt = done.GPUEndTime - done.GPUStartTime;
            const double ms = dt > 0.0 ? dt * 1.0e3 : 0.0;
            pthread_mutex_lock(&g_cn_mu);
            g_cn_gpu_ns = dt > 0.0 ? (uint64_t)(dt * 1.0e9) : 0uLL;
            pthread_mutex_unlock(&g_cn_mu);
            fprintf(stderr, "cinema: grade %ux%u %s grade_ms=%.2f\n",
                    width, height, linear ? "linear" : "display", ms);
        }];
    }
    return ok;
}

// Grades the finished frame `bgra` in place (tight premultiplied BGRA8, `width x height`) through
// the 46-float block `params` with film grain seeded by `grain_seed`. Returns 1 on success, also
// when every strength is zero (the frame is then left byte for byte as it was). Blood lowers each
// `[T]` / `mut [T]` argument to `(T *ptr, uint64_t len)`.
BLOODSHOT_EXPORT uint64_t bloodshot_cinema_post_slice(
    uint8_t *bgra_ptr,
    uint64_t bgra_len,
    uint32_t width,
    uint32_t height,
    const float *params_ptr,
    uint64_t params_len,
    uint32_t grain_seed
) {
    if (width == 0u || height == 0u) return 1uLL;
    const uint64_t need = (width <= 16384u && height <= 16384u) ? (uint64_t)width * (uint64_t)height * 4uLL : 0uLL;
    pthread_mutex_lock(&g_cn_mu);
    uint64_t ok = 0uLL;
    @autoreleasepool {
        if (!need) {
            bs_err_set(g_cn_err, sizeof(g_cn_err), "CinemaGrade frame dimensions exceed 16384");
        } else if (!bgra_ptr || bgra_len < need) {
            bs_err_set(g_cn_err, sizeof(g_cn_err), "CinemaGrade BGRA slice shorter than width * height * 4");
        } else if (!params_ptr || params_len != (uint64_t)BS_CINEMA_SLOTS) {
            bs_err_set(g_cn_err, sizeof(g_cn_err), "CinemaGrade params slice must be 46 floats");
        } else {
            BsCinemaGpu g;
            bool glow = false;
            if (!cn_prepare_gpu(params_ptr, width, height, grain_seed, &g, &glow, false)) {
                ok = 1uLL;
            } else if (cn_ensure_textures(width, height)) {
                const MTLRegion reg = MTLRegionMake2D(0, 0, width, height);
                bs_shared_tex_upload(&g_cn_src, bgra_ptr, reg);
                id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
                const bool encoded = cn_encode_locked(cb, g_cn_src.tex, nil, g_cn_dst.tex, &g, glow,
                    params_ptr[BS_CINEMA_SIGMA], 0.0f, 0.0f, g_cn_err, sizeof(g_cn_err));
                if (encoded && bs_metal_finish(cb, "CinemaGrade command buffer failed", g_cn_err, sizeof(g_cn_err))) {
                    const double dt = cb.GPUEndTime - cb.GPUStartTime;
                    g_cn_gpu_ns = dt > 0.0 ? (uint64_t)(dt * 1.0e9) : 0uLL;
                    if (getenv("BLOODSHOT_GPU_INFO") != NULL) {
                        fprintf(stderr, "cinema: grade %ux%u slice grade_ms=%.2f\n",
                                width, height, dt > 0.0 ? dt * 1.0e3 : 0.0);
                    }
                    bs_shared_tex_download(&g_cn_dst, bgra_ptr, reg);
                    ok = 1uLL;
                }
            }
        }
    }
    pthread_mutex_unlock(&g_cn_mu);
    return ok;
}
