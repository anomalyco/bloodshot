#ifndef BLOODSHOT_LINEAR_CAMERA_H
#define BLOODSHOT_LINEAR_CAMERA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __OBJC__
@protocol MTLTexture;
typedef id<MTLTexture> BsLinearCameraTexture;
#else
typedef void *BsLinearCameraTexture; // borrowed Metal texture
#endif

typedef struct BsLinearCamera BsLinearCamera;
typedef struct {
    uint32_t width, height; // upright pixels
    uint32_t frame_count;   // visible pictures in presentation order
} BsLinearCameraInfo;

// Local, opaque, progressive 10-bit HEVC with Rec.709 primaries, transfer and matrix.
// One owner per reader; serialize calls and close even after a read failure.
BsLinearCamera *bs_linear_camera_open(const char *path, BsLinearCameraInfo *info, char *err, size_t cap);

// Metadata only. Every visible picture i must start at i * den/num from clip
// zero and last den/num seconds. Whole hidden preroll is allowed. A mismatch
// leaves the reader usable and does not advance it.
bool bs_linear_camera_matches_rate(BsLinearCamera *camera, uint32_t num, uint32_t den, char *err, size_t cap);

// Zero-based exact picture, no end hold. dst is the caller's upright, shader-writable
// RGBA16Float 2D texture on bs_metal_device(). On success GPU work is complete:
// associated linear Rec.709, opacity in [0,1], signed RGB and headroom intact.
// On failure discard dst. err is an optional caller-owned UTF-8 diagnostic buffer.
bool bs_linear_camera_read(BsLinearCamera *camera, uint64_t frame, float opacity,
                           BsLinearCameraTexture dst, char *err, size_t cap);
void bs_linear_camera_close(BsLinearCamera *camera);

#endif
