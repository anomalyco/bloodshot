// HDR plate support. Canvas owns the plate and shutter; CinemaGrade owns the PSF intermediates.
#pragma once
#import "metal_shared.h"

typedef struct {
    BsSharedTex plate;
    id<MTLTexture> ink_sum;
} BsExposure;

bool bs_exposure_open(id<MTLCommandBuffer> cb, BsExposure *e, uint32_t w, uint32_t h,
                      float scale, const float *rects, uint32_t count, char *err, size_t cap);
bool bs_exposure_add(id<MTLCommandBuffer> cb, BsExposure *e, id<MTLTexture> ink, id<MTLTexture> sum,
                     float weight, bool first, char *err, size_t cap);

// Caller holds CinemaGrade's encoding lock. Three pairs of opposing blades and a cylinder.
id<MTLTexture> bs_aperture_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src, float stretch,
                                  bool separated_star,
                                  id<MTLTexture> __strong *focus, char *err, size_t cap);
NSString *bs_film_msl(void);
