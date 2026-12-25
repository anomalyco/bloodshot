#ifndef BLOODSHOT_LINEAR_OPTICAL_H
#define BLOODSHOT_LINEAR_OPTICAL_H

#import "metal_shared.h"

typedef struct {
    float strength;        // Fraction of isolated light scattered, 0..1.
    float radius;          // One-axis RMS spread in canvas pixels, 0..256.
    float threshold, knee; // Linear Rec.709 Y, 0..65504; knee half-width, 0..threshold.
    float tint[3];         // Per-channel scattering fractions, 0..1.
} BsOpticalGlow;

enum { BS_OPTICAL_LEVELS = 10 };
typedef struct {
    id<MTLTexture> level[BS_OPTICAL_LEVELS];
} BsOpticalField;

bool bs_optical_valid(BsOpticalGlow g);

// In place on bs_sim_encode's signed, associated RGBA16Float output, before
// either writer. Alpha is untouched, including for light at zero coverage.
// Start with a zeroed field per renderer and reuse it on the same queue.
bool bs_optical_encode(id<MTLCommandBuffer> cb, id<MTLTexture> frame, BsOpticalGlow g,
                       BsOpticalField *field, char *err, size_t cap);

#endif
