#ifndef BLOODSHOT_PLANE_TRACK_H
#define BLOODSHOT_PLANE_TRACK_H

#include <stdint.h>

typedef struct BsPlaneTrack BsPlaneTrack;

enum {
    BS_PLANE_OK = 0,
    BS_PLANE_NO_TEXTURE = 1,
    BS_PLANE_TOO_FEW = 2,
    BS_PLANE_WEAK = 3,
    BS_PLANE_DEGENERATE = 4,
    BS_PLANE_OUTSIDE = 5,
    BS_PLANE_INVALID = 6,
};

// 96..8192 per side, <= 16777216 pixels. In-frame ROI at least 64x64.
// Optional support replaces the ROI for matching only: 3..32 strictly convex
// vertices in either winding, area >=4096 px^2, within [0,width] x [0,height].
// Edges must be >=1e-4 px and nonincident vertices >1e-8 px inside each edge.
// polygon_len counts doubles (x,y pairs, no repeated closing vertex); 0 uses
// the ROI. The polygon is copied. Invalid geometry or allocation failure: NULL.
BsPlaneTrack *bloodshot_plane_create(uint64_t width, uint64_t height,
                                        uint64_t x, uint64_t y, uint64_t w, uint64_t h,
                                        uint64_t reference, const double *polygon, uint64_t polygon_len);

// Seed at reference, then consecutive absolute indices in one direction per handle.
// Borrowed disjoint slices: exactly width*height top-down gray bytes, >=4 uint64_t
// and >=10 doubles. Invalid calls consume nothing and leave output untouched.
// meta = matches, inliers, anchor used, promoted for next step (0 or 1).
// values = confidence, RMS px, a,b,tx,c,d,ty,p,q (reference -> current pixel
// centers; h33=1). Loss consumes the frame and zeros values. A textureless
// reference stays lost; later non-seed losses allow automatic reacquisition.
uint64_t bloodshot_plane_step(BsPlaneTrack *track, uint64_t frame,
                                 const uint8_t *gray, uint64_t gray_len,
                                 uint64_t *meta, uint64_t meta_len,
                                 double *values, uint64_t values_len);

// Release once per handle. NULL is allowed.
void bloodshot_plane_free(BsPlaneTrack *track);

#endif
