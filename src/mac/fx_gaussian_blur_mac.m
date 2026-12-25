// Normalised, separable Gaussian. The horizontal pass always filters the original pixels;
// only the *outputs* of a wide convolution are spaced apart. No pre-decimation, so neither
// tiny highlights nor the exact clamp/transparent extension at the texture edge are lost.
#import "fx_internal.h"

#include <math.h>

#pragma GCC visibility push(hidden)

enum { MAX_PAIRS = 188, TG_MAX_REACH = 24 }; // ceil(3 * 250 / 2) = 375 pixels on either side.

typedef struct {
    uint32_t vertical, transparent, step, pairs, ox, oy;
    float centre;
    float taps[MAX_PAIRS * 2];
} BsGaussian;

typedef struct {
    uint32_t transparent, reach, ox, oy, w, h;
    float centre;
    float weights[TG_MAX_REACH];
} BsGaussianTg;

static NSString *bs_msl_fx_gaussian_blur_gaussian(void) {
    static const char k_msl[] = {
#embed "shaders/fx_gaussian_blur_gaussian.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static void fill_gauss_tg(BsGaussianTg *u, float sigma, bool transparent, long reach) {
    const double inv = 1.0 / (2.0 * (double)sigma * (double)sigma);
    double sum = 1.0;
    for (long i = 1; i <= reach; i++)
        sum += 2.0 * exp(-(double)(i * i) * inv);
    u->transparent = transparent ? 1u : 0u;
    u->reach = (uint32_t)reach;
    u->centre = (float)(1.0 / sum);
    for (long i = 1; i <= reach; i++)
        u->weights[i - 1] = (float)(exp(-(double)(i * i) * inv) / sum);
}

static bool run_gauss_tg(BsFx *fx, id<MTLComputePipelineState> p_blur, id<MTLComputePipelineState> p_tgh,
                         id<MTLComputePipelineState> p_tgv, const BsGaussian *uh_base, float sigma,
                         bool transparent, long reach, uint32_t ox, uint32_t hy0, uint32_t vy0,
                         NSUInteger rw, NSUInteger hh, NSUInteger vh) {
    id<MTLTexture> src0 = fx->src;
    id<MTLTexture> mid = bs_fx_target(fx);
    if (!mid) return false;
    fx->src = mid;
    id<MTLTexture> dst = bs_fx_target(fx);
    if (!dst) { fx->src = src0; return false; }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(fx->cb, "fx_gaussian", fx->err, fx->cap);
    if (!ce) { fx->src = src0; return false; }
    if (fx->barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    fx->barrier = false;
    BsGaussianTg tgu = {0};
    fill_gauss_tg(&tgu, sigma, transparent, reach);
    tgu.ox = ox; tgu.w = (uint32_t)rw;
    if (src0.pixelFormat == MTLPixelFormatRGBA32Float) {
        tgu.oy = hy0; tgu.h = (uint32_t)hh;
        [ce setComputePipelineState:p_tgh];
        [ce setTexture:src0 atIndex:0];
        [ce setTexture:mid atIndex:1];
        [ce setBytes:&tgu length:sizeof(tgu) atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake((rw + 31u) / 32u, (hh + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        BsGaussian uh = *uh_base;
        uh.ox = ox; uh.oy = hy0;
        [ce setComputePipelineState:p_blur];
        [ce setTexture:src0 atIndex:0];
        [ce setTexture:mid atIndex:1];
        [ce setBytes:&uh length:sizeof(uh) atIndex:0];
        [ce dispatchThreads:MTLSizeMake(rw, hh, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
    tgu.oy = vy0; tgu.h = (uint32_t)vh;
    [ce setComputePipelineState:p_tgv];
    [ce setTexture:mid atIndex:0];
    [ce setTexture:dst atIndex:1];
    [ce setBytes:&tgu length:sizeof(tgu) atIndex:0];
    [ce dispatchThreadgroups:MTLSizeMake((rw + 7u) / 8u, (vh + 31u) / 32u, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 32, 1)];
    [ce endEncoding];
    fx->src = dst;
    return true;
}

bool bs_fx_gaussian_blur(BsFx *fx, const float *p) {
    const float sigma = fminf(p[1], 250.0f) * 0.5f;
    // Below this the first neighbour has weight < 2e-22. Avoid a 0/0 paired offset.
    if (sigma < 0.1f) return true;
    const NSUInteger w = fx->src.width, h = fx->src.height;
    // Four or more grid points per sigma. Remove the reconstruction filter's variance
    // (step^2 / 3) from the convolution. For tiny textures use exact full-size passes.
    const uint32_t step = (w >= 8 && h >= 8 && sigma >= 8) ? (uint32_t)(sigma / 4) : 1;
    const NSUInteger gw = step == 1 ? w : (w - 1 + step - 1) / step + 3;
    const NSUInteger gh = step == 1 ? h : (h - 1 + step - 1) / step + 3;
    const float smooth = step == 1 ? sigma : sqrtf(sigma * sigma - step * step / 3.0f);
    BsGaussian u = { .transparent = p[2] != 0, .step = step };
    long reach;
    u.pairs = (uint32_t)bs_gauss_taps(smooth, MAX_PAIRS, u.taps, &u.centre, &reach);
    static id<MTLComputePipelineState> blur, reconstruct, tg_h, tg_v;
    const bool use_tg = step == 1 && reach <= TG_MAX_REACH;
    if (use_tg) {
        NSString *msl = bs_msl_fx_gaussian_blur_gaussian();
        const bool need_h = fx->src.pixelFormat == MTLPixelFormatRGBA32Float;
        if (need_h && !tg_h) tg_h = bs_metal_compile_pipeline(msl, @"fx_gaussian_tg_h", fx->err, fx->cap);
        if (!need_h && !blur) blur = bs_metal_compile_pipeline(msl, @"fx_gaussian", fx->err, fx->cap);
        if (!tg_v) tg_v = bs_metal_compile_pipeline(msl, @"fx_gaussian_tg_v", fx->err, fx->cap);
        if ((need_h ? !tg_h : !blur) || !tg_v) return false;
    }
    if (step == 1 && fx->has_bounds && fx->can_crop_final) {
        const long W = (long)w, H = (long)h;
        const long bx0 = fx->bounds[0], by0 = fx->bounds[1], bx1 = fx->bounds[2], by1 = fx->bounds[3];
        if (bx1 > bx0 && by1 > by0) {
            const long pad = reach + 2;
            const long ox0 = bx0 > pad ? bx0 - pad : 0;
            const long oy0 = by0 > pad ? by0 - pad : 0;
            const long ox1 = bx1 + pad < W ? bx1 + pad : W;
            const long oy1 = by1 + pad < H ? by1 + pad : H;
            // Pad V-pass write rect by LayerComp's maximum Catmull-Rom read halo (6 px),
            // and H-pass vertically by V-pass's full Gaussian tap footprint so zero stale pixels are ever read.
            const long halo = 6;
            const long vx0 = ox0 > halo ? ox0 - halo : 0;
            const long vy0 = oy0 > halo ? oy0 - halo : 0;
            const long vx1 = ox1 + halo < W ? ox1 + halo : W;
            const long vy1 = oy1 + halo < H ? oy1 + halo : H;
            const long hy0 = vy0 > pad ? vy0 - pad : 0;
            const long hy1 = vy1 + pad < H ? vy1 + pad : H;
            if ((vx1 - vx0) * (hy1 - hy0) < W * H / 2) {
                bool ok;
                if (use_tg) {
                    ok = run_gauss_tg(fx, blur, tg_h, tg_v, &u, smooth, p[2] != 0, reach,
                                      (uint32_t)vx0, (uint32_t)hy0, (uint32_t)vy0,
                                      (NSUInteger)(vx1 - vx0), (NSUInteger)(hy1 - hy0), (NSUInteger)(vy1 - vy0));
                } else {
                    u.ox = (uint32_t)vx0; u.oy = (uint32_t)hy0;
                    ok = bs_fx_pass(fx, &blur, bs_msl_fx_gaussian_blur_gaussian(), @"fx_gaussian", &u, sizeof(u),
                        (NSUInteger)(vx1 - vx0), (NSUInteger)(hy1 - hy0));
                    if (ok) {
                        u.vertical = 1; u.oy = (uint32_t)vy0;
                        ok = bs_fx_pass(fx, &blur, bs_msl_fx_gaussian_blur_gaussian(), @"fx_gaussian", &u, sizeof(u),
                            (NSUInteger)(vx1 - vx0), (NSUInteger)(vy1 - vy0));
                    }
                }
                if (!ok) return false;
                fx->bounds[0] = ox0;
                fx->bounds[1] = oy0;
                fx->bounds[2] = ox1;
                fx->bounds[3] = oy1;
                return true;
            }
        }
    }
    fx->has_bounds = false;
    if (use_tg) {
        return run_gauss_tg(fx, blur, tg_h, tg_v, &u, smooth, p[2] != 0, reach, 0, 0, 0, w, h, h);
    }
    if (!bs_fx_pass(fx, &blur, bs_msl_fx_gaussian_blur_gaussian(), @"fx_gaussian", &u, sizeof(u), gw, h)) return false;
    u.vertical = 1;
    if (!bs_fx_pass(fx, &blur, bs_msl_fx_gaussian_blur_gaussian(), @"fx_gaussian", &u, sizeof(u), gw, gh)) return false;
    return step == 1 || bs_fx_pass(fx, &reconstruct, bs_msl_fx_gaussian_blur_gaussian(), @"fx_reconstruct", &step, sizeof(step), w, h);
}
