#ifndef BLOODSHOT_CYLINDER_TRACK_H
#define BLOODSHOT_CYLINDER_TRACK_H

#include "surface_track.h"

typedef struct BsCylinderTrack BsCylinderTrack;

// Frame 129..8192 per side, <=16777216 pixels. The artwork spans pixel centers
// (x,y)..(x+w,y+h), with w,h >= axis-1 (axis 5 or 9). The wall, not the artwork,
// supplies the tracking texture. params is borrowed for this call, exactly:
//   top_x, top_y, top_radius, bottom_x, bottom_y, bottom_radius,
//   rim_degrees (clockwise from +x), interior [0.40,0.94], max_gap (integer 0..8).
// Wall section centers must be in-frame and >=40 px apart.
// Each apparent radius is in [14,width+height] px.
// The transverse and axial directions must have signed sine >=0.45, taper
// |r1-r0|/(r1+r0) <=0.40. Art must fit between sections, within 97% half-width.
// Invalid spec or allocation failure: NULL.
BsCylinderTrack *bloodshot_cylinder_create(uint64_t width, uint64_t height,
                                              uint64_t x, uint64_t y, uint64_t w, uint64_t h,
                                              uint64_t axis, const double *params, uint64_t params_len);

// Same slices, statuses, reasons and 10000-frame limit as bloodshot_surface_step.
// Matches/inliers count textured/accepted wall tiles (up to 24). A textureless
// seed returns LOST/TEXTURE. After a failed seed or more than max_gap consecutive
// losses, subsequent frames return LOST/WEAK_SUPPORT until a new handle is seeded.
uint64_t bloodshot_cylinder_step(BsCylinderTrack *track, const uint8_t *gray, uint64_t gray_len,
                                    uint64_t *meta, uint64_t meta_len, double *stats, uint64_t stats_len,
                                    double *xy, uint64_t xy_len, double *confidence, uint64_t confidence_len);

void bloodshot_cylinder_free(BsCylinderTrack *track);

#endif
