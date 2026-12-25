#ifndef BLOODSHOT_SURFACE_TRACK_H
#define BLOODSHOT_SURFACE_TRACK_H

#include <stdint.h>

typedef struct BsSurfaceTrack BsSurfaceTrack;

enum {
    BS_SURFACE_INVALID = 0,
    BS_SURFACE_REFERENCE = 1,
    BS_SURFACE_TRACKED = 2,
    BS_SURFACE_LOST = 3,
};

// meta[1], in v1 reason order below. NONE maps to JSON null.
enum {
    BS_SURFACE_NONE = 0,
    BS_SURFACE_WEAK_SUPPORT = 1,
    BS_SURFACE_PLANAR_DEGENERATE = 2,
    BS_SURFACE_PLANAR_FOLD = 3,
    BS_SURFACE_TEXTURE = 4,
    BS_SURFACE_SINGULAR = 5,
    BS_SURFACE_FOLD = 6,
};

// One sequential stream per handle. Fixed top-down frame, <=8192 per side,
// <=16777216 pixels. The ROI spans pixel centers (x,y) to (x+w,y+h), both
// inside the frame; w,h >=128. Axis is 5 or 9. Invalid or out of memory: NULL.
BsSurfaceTrack *bloodshot_surface_create(uint64_t width, uint64_t height,
                                            uint64_t x, uint64_t y, uint64_t w, uint64_t h,
                                            uint64_t axis);

// Slices are borrowed, disjoint, with lengths in elements. Gray is exactly
// width*height tightly packed bytes. For N=axis*axis the output minima are:
//   meta[4]       = local frame (zero-based), reason, matches, inliers
//   stats[2]      = support, min_area_ratio
//   xy[2*N]       = absolute x0,y0,x1,y1,... in zero-based pixel centers
//   confidence[N] = observed support per vertex in [0,1]
// Vertices are row-major, top to bottom, cell diagonal TL to BR. The first
// successful call returns REFERENCE; copy its xy for the fixed reference grid.
// TRACKED and LOST also consume a frame. LOST zeros xy, confidence and area;
// serialize vertices and min_area_ratio as null, never reuse the last mesh.
// INVALID (null, wrong extent, short output or 10000 frames already consumed)
// leaves the stream and all outputs untouched.
uint64_t bloodshot_surface_step(BsSurfaceTrack *track, const uint8_t *gray, uint64_t gray_len,
                                   uint64_t *meta, uint64_t meta_len, double *stats, uint64_t stats_len,
                                   double *xy, uint64_t xy_len, double *confidence, uint64_t confidence_len);

// Release once, after the final step. NULL is allowed.
void bloodshot_surface_free(BsSurfaceTrack *track);

#endif
