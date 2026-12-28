// Scene-linear RGB plus an independent halation response in alpha. The
// caller owns the half-resolution output, including the odd edge texels.
#pragma once
#include <math.h>
#include <stdbool.h>
#include "../gpu/cinema_abi.h"
typedef float BloomPixel __attribute__((ext_vector_type(4)));
typedef struct {
  BloomPixel *px;
  unsigned w,h;
} Raster;

// Smooth continuous knee around 1.0 for a dedicated halation threshold (slot 22).
// Mirrors cn_halation_knee in src/mac/cinema_mac.m.
static inline void bs_halation_knee(float raw, bool linear, float *out_th, float *out_knee) {
  if (!linear) {
    float c = isfinite(raw) ? fminf(1.f, fmaxf(0.f, raw)) : 0.f;
    float th = c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
    *out_th = fmaxf(th, 1.0e-6f);
    *out_knee = fmaxf(th * 0.5f, 1.0e-4f);
    return;
  }
  float v = isfinite(raw) ? fminf(BS_CINEMA_THRESHOLD_MAX, fmaxf(0.f, raw)) : 0.f;
  float base = v <= 1.f ? (v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f)) : v;
  float u = fminf(1.f, fmaxf(0.f, (v - 0.65f) / (1.25f - 0.65f)));
  float t = u * u * (3.f - 2.f * u);
  float knee_frac = 0.5f + (0.08f - 0.5f) * t;
  float knee = fmaxf(base * knee_frac, 1.0e-4f);
  *out_th = fmaxf(base + knee * t, 1.0e-6f);
  *out_knee = knee;
}
// Optional scene-linear print-optics tail on a canvas grade; mirrors
// src/mac/cinema_internal.h and is never part of BsCinemaGpu.
enum {
  BS_PRINT_HALATION = BS_CINEMA_SLOTS,
  BS_PRINT_CA,
  BS_PRINT_DIFFRACTION,
  BS_PRINT_BLADES,
  BS_PRINT_ANGLE,
  BS_PRINT_THRESHOLD,
  BS_PRINT_SLOTS
};
_Static_assert(BS_PRINT_SLOTS == 48, "print cinema packet");

#pragma GCC visibility push(hidden)
bool bs_bloom(Raster *light, Raster src, const float *grade, bool linear);
// Applies optional 48-float scene-linear print optics without mutating src.
// Leaves out->px NULL on a no-op (all print strengths zero); caller frees out->px.
bool bs_print_linear(Raster *out, Raster src, const float *params);
#pragma GCC visibility pop
