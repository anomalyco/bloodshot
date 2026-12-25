// Per-canvas, per-tap routing. Hidden producers write packed half2 coverage
// into bounded GPU storage, not a picture of a previous foreground. Reuse a
// slot across taps only after dropping its tag and fully rewriting its ROI.
#include "layer_map.h"

typedef struct {
  WGPUBuffer pixels;
  uint32_t tag, box[4];
} Matte;
typedef struct {
  Matte saved[64];
  uint32_t count;
  uint64_t bytes;
  WGPUBuffer empty, current, isolated;
} Routes;

enum {
  InGroup = 256, StartGroup = 512, FoldGroup = 1024,
  Adjustment = 4096,
  TapFlags = 1 | 2 | 4 | 32 | 128,
};

static void forget_slot(Routes *r, unsigned i) {
  Matte *m = &r->saved[i];
  if (m->pixels) {
    r->bytes -= wgpuBufferGetSize(m->pixels);
    wgpuBufferRelease(m->pixels);
    m->pixels = NULL;
  }
}
static void release_routes(Routes *r) {
  for (unsigned i = 0; i < 64; ++i)
    forget_slot(r, i);
  if (r->empty) wgpuBufferRelease(r->empty);
  if (r->isolated) wgpuBufferRelease(r->isolated);
  *r = (Routes){0};
}
static bool route_valid(float r) {
  return r >= -4194303 && r <= 16777215 && (r <= 0 || r >= 4) && truncf(r) == r;
}
static bool packet(const float *p, uint64_t len) {
  return p && len >= 16 && route_valid(p[15]) && bs_layer_pose(p);
}

static void inverse(float *p, float scale, uint32_t w, uint32_t h,
                    const float *bounds, uint32_t *box) {
  BsLayerBasis m;
  if (!bs_layer_map(p, &m) || !bounds || !box) return;
  for (int i = 0; i < 4; ++i)
    if (!isfinite(bounds[i])) return;
  if (!isfinite(scale) || !(scale > 0)) return;
  const float peak = fmaxf(fmaxf(fabsf(m.xx), fabsf(m.xy)),
                           fmaxf(fabsf(m.yx), fabsf(m.yy)));
  // Only shrink the matte allocation for well-conditioned, bounded
  // unfiltered ink. Pad for reconstruction and roundoff in both spaces.
  if (peak > 256 || peak*peak > fabs(m.det)*1024 ||
      fabsf(p[0])+fabsf(p[1])+fabsf(p[5])+fabsf(p[6]) > 65536) return;
  if (bounds[2] <= bounds[0] || bounds[3] <= bounds[1] || !w || !h) {
    box[0] = box[1] = box[2] = box[3] = 0;
    return;
  }
  double loX = INFINITY, loY = INFINITY, hiX = -INFINITY, hiY = -INFINITY;
  for (int i = 0; i < 4; ++i) {
    double u = (double)bounds[i & 2]*scale - p[5] + ((i&2) ? 2 : -2);
    double v = (double)bounds[1+2*(i&1)]*scale - p[6] + ((i&1) ? 2 : -2);
    double x = (double)m.xx*u + (double)m.xy*v + p[5] + p[0];
    double y = (double)m.yx*u + (double)m.yy*v + p[6] + p[1];
    if (!isfinite(x) || !isfinite(y)) return;
    loX = fmin(loX, x); hiX = fmax(hiX, x);
    loY = fmin(loY, y); hiY = fmax(hiY, y);
  }
  double x0 = fmin(fmax(0.0, floor(loX - 4.0)), (double)w);
  double y0 = fmin(fmax(0.0, floor(loY - 4.0)), (double)h);
  double x1 = fmin(fmax(0.0, ceil(hiX + 4.0)), (double)w);
  double y1 = fmin(fmax(0.0, ceil(hiY + 4.0)), (double)h);
  if (x1 <= x0 || y1 <= y0) {
    box[0] = box[1] = box[2] = box[3] = 0;
    return;
  }
  box[0] = (uint32_t)x0;
  box[1] = (uint32_t)y0;
  box[2] = (uint32_t)(x1 - x0);
  box[3] = (uint32_t)(y1 - y0);
}
