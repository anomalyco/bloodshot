// Internal linear Rec.709 plate interchange. Missing tags are the caller's declaration
// of linear Rec.709/D65. No color conversion or alpha arithmetic takes place here.
#ifndef BLOODSHOT_LINEAR_PLATE_H
#define BLOODSHOT_LINEAR_PLATE_H

#import <Metal/Metal.h>

#include "linear_exr.h"

bool bs_linear_plate_check(const BsLinearExrInfo *info, char *err, size_t cap);

// Top-down, associated RGBA16Float on bs_metal_device(), shared and shader-readable.
// A NULL layer reads the default top-level channels; a name selects one layer of a
// multi-layer file, whose `name.R`, `name.G`, `name.B` and `name.A` channels are
// packed back into RGBA order by the codec.
id<MTLTexture> bs_linear_plate_read(const char *path, uint32_t width, uint32_t height, char *err, size_t cap);
id<MTLTexture> bs_linear_plate_read_layer(const char *path, const char *layer, uint32_t width, uint32_t height,
                                          char *err, size_t cap);

// Borrows a ready 2D texture for the duration of the call. Writes level zero as a
// new, uncompressed EXR with both the scene-linear ID and Rec.709/D65 xy coordinates.
bool bs_linear_plate_write(const char *path, id<MTLTexture> src, char *err, size_t cap);

// Digests the canonical rows of `src`: every top-down row of width * 8 packed HALF
// words, with Metal's row padding left out, as 64 lowercase hex digits and a NUL.
// A shared buffer-backed texture is hashed in place; anything else is blitted once
// into shared storage first. False leaves `hex` empty.
bool bs_linear_plate_sha256(id<MTLTexture> src, char hex[65], char *err, size_t cap);

#endif
