// Shared by the two CinemaGrade paths. The caller holds g_cn_mu throughout encoding;
// Metal retains each generation of the size-keyed textures until the command buffer retires.
#pragma once
#import "metal_shared.h"
#include "../gpu/cinema_abi.h"

// Optional Metal-only tail on a canvas grade; never part of BsCinemaGpu.
enum {
    BS_PRINT_HALATION = BS_CINEMA_SLOTS,
    BS_PRINT_CA,
    BS_PRINT_DIFFRACTION,
    BS_PRINT_BLADES,
    BS_PRINT_ANGLE,
    BS_PRINT_THRESHOLD,
    BS_PRINT_SLOTS
};
static_assert(BS_PRINT_SLOTS == 48, "Metal cinema packet");

// Scene-linear optical filtration, before the view transform and title composite.
id<MTLTexture> bs_print_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                const float *params, char *err, size_t cap);

// Returns the reconstructed half-resolution linear RGB bloom + film scatter in A, or nil on error.
id<MTLTexture> bs_bloom_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                               float threshold, float knee, float hal_threshold, float hal_knee,
                               float sigma, float stretch, float hal_spread, char *err, size_t cap);

// Runs the normalized float32 optical PSF pyramid for CinemaGrade's physical camera model.
id<MTLTexture> bs_optical_psf_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                     float fraction, float beta, float core, char *err, size_t cap);
