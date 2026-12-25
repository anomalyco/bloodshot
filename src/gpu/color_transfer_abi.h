// Single C/Obj-C contract for sRGB transfer and AgX view-transform constants
// (legacy Troy Sobotka AgX polynomial and Blender 5.2.2 LTS OCIO AgX Base Rec.1886).
//
// Included directly by C/Obj-C consumers (`src/mac/cinema_mac.m`, `src/linux/optics.h`),
// and mirrored in Blood (`src/color/color.blood`, `src/gpu/cinema_math.blood`),
// MSL (`src/mac/shaders/metal_shared.metal.inc`, `src/mac/shaders/hdr_film.metal.inc`),
// and WGSL (`src/linux/display.wgsl.inc`) (checked by `tools/layouts/constants.blood`).
//
// Constants are unsuffixed full-precision literals so `double` callers preserve
// full precision; `float` helpers cast each constant explicitly at compile time.
#pragma once

// IEC 61966-2-1 sRGB transfer parameters.
// `BS_SRGB_LIN_KNEE` / `BS_SRGB_SIG_KNEE` are the rounded IEC display cutoffs
// used across C, Metal, and WGSL (branch gap ~2.85e-8). `BS_SRGB_EXACT_LIN_KNEE`
// is the exact C0 branch intersection (used by `bloodshot.color.Transfer.Srgb` for
// strictly invertible `f64` round-trips).
#define BS_SRGB_LIN_KNEE 0.0031308
#define BS_SRGB_SIG_KNEE 0.04045
#define BS_SRGB_EXACT_LIN_KNEE 0.00313066844250063
#define BS_SRGB_SLOPE 12.92
#define BS_SRGB_SCALE 1.055
#define BS_SRGB_OFFSET 0.055
#define BS_SRGB_GAMMA 2.4

// Legacy AgX base view (Troy Sobotka): column-major 3x3 Rec.709 inset/outset,
// 16.5-stop log allocation pivoted at 10/16.5 (~0.18 grey), degree-6 sigmoid fit,
// and display-linear 2.2 EOTF.
#define BS_AGX_INSET_C0_R 0.84247906
#define BS_AGX_INSET_C0_G 0.04232824
#define BS_AGX_INSET_C0_B 0.04237565
#define BS_AGX_INSET_C1_R 0.07843360
#define BS_AGX_INSET_C1_G 0.87846864
#define BS_AGX_INSET_C1_B 0.07843360
#define BS_AGX_INSET_C2_R 0.07922375
#define BS_AGX_INSET_C2_G 0.07916613
#define BS_AGX_INSET_C2_B 0.87914297

#define BS_AGX_OUTSET_C0_R 1.196879
#define BS_AGX_OUTSET_C0_G (-0.05289685)
#define BS_AGX_OUTSET_C0_B (-0.05297164)
#define BS_AGX_OUTSET_C1_R (-0.09802088)
#define BS_AGX_OUTSET_C1_G 1.151903
#define BS_AGX_OUTSET_C1_B (-0.09804345)
#define BS_AGX_OUTSET_C2_R (-0.09902974)
#define BS_AGX_OUTSET_C2_G (-0.09896118)
#define BS_AGX_OUTSET_C2_B 1.151074

#define BS_AGX_LOG2_FLOOR 1.0e-7
#define BS_AGX_LOG2_OFFSET 12.47393
#define BS_AGX_LOG2_RANGE 16.5
#define BS_AGX_LOG2_PIVOT_NUM 10.0
#define BS_AGX_GAMMA 2.2

#define BS_AGX_POLY_C6 15.5
#define BS_AGX_POLY_C5 (-40.14)
#define BS_AGX_POLY_C4 31.96
#define BS_AGX_POLY_C3 (-6.868)
#define BS_AGX_POLY_C2 0.4298
#define BS_AGX_POLY_C1 0.1191
#define BS_AGX_POLY_C0 (-0.00232)

// Blender 5.2.2 LTS OCIO `AgX Base Rec.1886` -> display-linear Rec.709.
// Combined Linear Rec.709 -> Rec.2020 -> AgX Log rotated inset (column-major).
#define BS_AGX_OCIO_INSET_C0_R 0.544812996
#define BS_AGX_OCIO_INSET_C0_G 0.140415538
#define BS_AGX_OCIO_INSET_C0_B 0.088811903
#define BS_AGX_OCIO_INSET_C1_R 0.373796137
#define BS_AGX_OCIO_INSET_C1_G 0.754143246
#define BS_AGX_OCIO_INSET_C1_B 0.178885106
#define BS_AGX_OCIO_INSET_C2_R 0.081390866
#define BS_AGX_OCIO_INSET_C2_G 0.105441215
#define BS_AGX_OCIO_INSET_C2_B 0.732302991

// Combined unrotated Rec.2020 outset -> Linear Rec.709 (column-major).
#define BS_AGX_OCIO_OUTSET_C0_R 1.964894029
#define BS_AGX_OCIO_OUTSET_C0_G (-0.299309079)
#define BS_AGX_OCIO_OUTSET_C0_B (-0.164356444)
#define BS_AGX_OCIO_OUTSET_C1_R (-0.856007909)
#define BS_AGX_OCIO_OUTSET_C1_G 1.326391892
#define BS_AGX_OCIO_OUTSET_C1_B (-0.238207402)
#define BS_AGX_OCIO_OUTSET_C2_R (-0.108886120)
#define BS_AGX_OCIO_OUTSET_C2_G (-0.027082813)
#define BS_AGX_OCIO_OUTSET_C2_B 1.402563846

#define BS_AGX_OCIO_LOG2_FLOOR 1.0e-10
// Exact `10.0 - log2(0.18)` so 18% grey lands on the 10/16.5 pivot.
#define BS_AGX_OCIO_LOG2_OFFSET 12.473931188332412
#define BS_AGX_OCIO_LOG2_CLAMP 10.0
#define BS_AGX_OCIO_GAMMA 2.4

// Piecewise power-sigmoid (pivot x = 10/16.5, y = 0.18^(1/2.4), slope = 2.4, powers = 1.5).
#define BS_AGX_OCIO_CURVE_XP 0.6060606060606061
#define BS_AGX_OCIO_CURVE_YP 0.4894370895738783
#define BS_AGX_OCIO_CURVE_SLOPE_LO (-0.5656756066543746)
#define BS_AGX_OCIO_CURVE_SLOPE_HI 0.7151982862790444
#define BS_AGX_OCIO_CURVE_SLOPE 2.4
#define BS_AGX_OCIO_HUE_KEEP 0.4

// Lower sRGB guard-rail luminance weights (CIE 2015 D65) and soft-blend exponent.
#define BS_AGX_OCIO_LUM_R 0.210351141
#define BS_AGX_OCIO_LUM_G 0.649797770
#define BS_AGX_OCIO_LUM_B 0.139851089
#define BS_AGX_OCIO_GUARD_POWER 0.08

#ifndef __METAL_VERSION__
#include <math.h>

// IEC 61966-2-1 sRGB EOTF (signal -> linear). Caller clamps if desired.
static inline float bs_srgb_to_lin(float c) {
    return c <= (float)BS_SRGB_SIG_KNEE
        ? c / (float)BS_SRGB_SLOPE
        : powf((c + (float)BS_SRGB_OFFSET) / (float)BS_SRGB_SCALE, (float)BS_SRGB_GAMMA);
}

// IEC 61966-2-1 sRGB OETF (linear -> signal), clamped to [0, 1] with NaN -> 0.
static inline float bs_lin_to_srgb(float c) {
    if (!(c > 0.0f)) return 0.0f;
    if (c >= 1.0f) return 1.0f;
    return c <= (float)BS_SRGB_LIN_KNEE
        ? c * (float)BS_SRGB_SLOPE
        : (float)BS_SRGB_SCALE * powf(c, 1.0f / (float)BS_SRGB_GAMMA) - (float)BS_SRGB_OFFSET;
}
#endif
