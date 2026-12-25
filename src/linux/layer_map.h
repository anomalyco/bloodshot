// An authored pose becomes one device-pixel inverse for the plate compositor
// and both wgpu canvases. The forward basis is only needed to crop a matte.
#pragma once
#include <math.h>
#include <stdint.h>

typedef struct {
  float xx, xy, yx, yy;
  double det;
} BsLayerBasis;

static inline bool bs_layer_pose(const float *p) {
  for (unsigned i = 0; i < 15; ++i)
    if (!isfinite(p[i])) return false;
  return p[14] == 0 || p[14] == 1;
}

static inline bool bs_layer_map(float *p, BsLayerBasis *forward) {
  float xx = p[10], xy = p[11], yx = p[12], yy = p[13];
  if (!p[14]) {
    float a = p[4] * .017453292519943295f, c = cosf(a), s = sinf(a);
    float sx = p[2], sy = p[3];
    if (fabsf(sx) < .001f) sx = sx < 0 ? -.001f : .001f;
    if (fabsf(sy) < .001f) sy = sy < 0 ? -.001f : .001f;
    xx = c*sx; xy = -s*sy;
    yx = s*sx; yy = c*sy;
  }
  p[7] = fminf(1, fmaxf(p[7], 0));
  if (p[8] < .3f) p[8] = 0;
  if (p[9] != truncf(p[9]) || p[9] < 1 || p[9] > 8) p[9] = 0;
  const double det = (double)xx*yy - (double)xy*yx;
  const float peak = fmaxf(fmaxf(fabsf(xx),fabsf(xy)),fmaxf(fabsf(yx),fabsf(yy)));
  if (!det || peak > 1e30f || peak > fabs(det)*1e30) {
    p[7] = 0;
    return false;
  }
  if (forward) *forward = (BsLayerBasis){xx, xy, yx, yy, det};
  // An identity basis must sample exact centres even with a far-away pivot.
  if (xx == 1 && yy == 1 && !xy && !yx) p[5] = p[6] = 0;
  p[10] = yy/det; p[11] = -xy/det;
  p[12] = -yx/det; p[13] = xx/det;
  // The affine tag is free after inversion. The smaller singular value
  // converts distance to the frame edge to output pixels (ly_make_plan).
  p[14] = 2 * fabs(det) / (hypot((double)xx + yy, (double)xy - yx) +
                           hypot((double)xx - yy, (double)xy + yx));
  return true;
}
