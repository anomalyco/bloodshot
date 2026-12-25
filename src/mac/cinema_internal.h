// Shared by the two CinemaGrade paths. The caller holds g_cn_mu throughout encoding;
// Metal retains each generation of the size-keyed textures until the command buffer retires.
#pragma once
#import "metal_shared.h"
#include "../gpu/cinema_abi.h"

// Returns the reconstructed half-resolution linear RGB bloom + film scatter in A, or nil on error.
id<MTLTexture> bs_bloom_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                               float threshold, float knee, float hal_threshold, float hal_knee,
                               float sigma, float stretch, float hal_spread, char *err, size_t cap);

// Runs the normalized float32 optical PSF pyramid for CinemaGrade's physical camera model.
id<MTLTexture> bs_optical_psf_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                     float fraction, float beta, float core, char *err, size_t cap);
