// Single C/Obj-C (and MSL-compatible) layout contract for `CinemaGrade`'s
// 46-float parameter block (`CinemaGrade.gpu_params` in src/shading/grade/cinema.blood)
// and Metal's 13-float4 (208-byte) `BsCinemaGpu` uniform buffer.
//
// Shared by src/mac/ (Metal), src/linux/ (CPU/WGSL), and src/win/ (WGSL),
// mirroring `src/shading/grade/cinema.blood` and `src/mac/shaders/cinema.metal.inc`
// (checked by `tools/layouts/constants.blood`).
#pragma once

#ifndef __METAL_VERSION__
#include <stddef.h>
#include <stdint.h>
#endif

// Exact parameter block width produced by `CinemaGrade.gpu_params`.
enum {
    BS_CINEMA_SLOTS = 46,
};

enum BsCinemaSlot {
    // Base block (0..15), device pixels for sigma and CA.
    BS_CINEMA_THRESHOLD = 0,
    BS_CINEMA_SIGMA = 1,
    BS_CINEMA_BLOOM = 2,
    BS_CINEMA_HALATION = 3,
    BS_CINEMA_CA = 4,
    BS_CINEMA_VIGNETTE = 5,
    BS_CINEMA_GRAIN = 6,
    BS_CINEMA_AMB_R = 7,
    BS_CINEMA_AMB_G = 8,
    BS_CINEMA_AMB_B = 9,
    BS_CINEMA_AMB_STRENGTH = 10,
    BS_CINEMA_AMB_U = 11,
    BS_CINEMA_AMB_V = 12,
    BS_CINEMA_AMB_RADIUS = 13,
    BS_CINEMA_TOOTH = 14,
    BS_CINEMA_PYRAMID = 15,
    // Linear-plate stock block (16..19).
    BS_CINEMA_STOCK = 16,
    BS_CINEMA_VEIL = 17,
    BS_CINEMA_COATING = 18,
    BS_CINEMA_DIFFUSION = 19,
    // Look block (20..23).
    BS_CINEMA_CONTRAST = 20,
    BS_CINEMA_AGX_OCIO = 21,
    BS_CINEMA_HAL_THRESHOLD = 22,
    BS_CINEMA_STAR = 23,
    // 35mm optical finishing block (24..35; all default 0.0).
    BS_CINEMA_GRAIN_SIZE = 24,
    BS_CINEMA_GRAIN_CHROMA = 25,
    BS_CINEMA_MTF_SOFT = 26,
    BS_CINEMA_CORNER_SOFT = 27,
    BS_CINEMA_DISTORT_K1 = 28,
    BS_CINEMA_TOE_LIFT = 29,
    BS_CINEMA_TOE_WARMTH = 30,
    BS_CINEMA_SUB_SAT = 31,
    BS_CINEMA_PRINT_WARMTH = 32,
    BS_CINEMA_HAL_SPREAD = 33,
    BS_CINEMA_GATE_WEAVE = 34,
    BS_CINEMA_FLICKER = 35,
    // Physical optical camera block (36..41; linear plates only, non-overloaded).
    BS_CINEMA_OPTICAL_ENABLED = 36,
    BS_CINEMA_OPTICAL_VEILING = 37,
    BS_CINEMA_OPTICAL_WING_POWER = 38,
    BS_CINEMA_OPTICAL_CORE_WEIGHT = 39,
    BS_CINEMA_OPTICAL_EXPOSURE_EV = 40,
    BS_CINEMA_OPTICAL_SENSOR_CURVE = 41,
    // Halation tint and post-transform saturation block (42..45).
    // HAL_TINT_R < 0 inherits each backend's stock warm-red emulsion tint.
    BS_CINEMA_HAL_TINT_R = 42,
    BS_CINEMA_HAL_TINT_G = 43,
    BS_CINEMA_HAL_TINT_B = 44,
    BS_CINEMA_SATURATION = 45,
};

// Shared clamp limits and inherit sentinels mirrored in src/shading/grade/cinema.blood.
#define BS_CINEMA_THRESHOLD_MAX 65504.0f
#define BS_CINEMA_BLOOM_MAX 4.0f
#define BS_CINEMA_HALATION_MAX 4.0f
#define BS_CINEMA_CA_DEVICE_MAX 64.0f
#define BS_CINEMA_VIGNETTE_MAX 0.9f
#define BS_CINEMA_GRAIN_MAX 1.0f
#define BS_CINEMA_AMB_MAX 4.0f
#define BS_CINEMA_AMB_POS_MAX 4.0f
#define BS_CINEMA_AMB_RADIUS_MIN 0.02f
#define BS_CINEMA_AMB_RADIUS_MAX 16.0f
#define BS_CINEMA_TOOTH_MIN 0.001f
#define BS_CINEMA_TOOTH_MAX 2.0f
#define BS_CINEMA_PYRAMID_MAX 7.0f
#define BS_CINEMA_CONTRAST_MIN 0.25f
#define BS_CINEMA_CONTRAST_MAX 4.0f
#define BS_CINEMA_STAR_MAX 4.0f
#define BS_CINEMA_STAR_INHERIT (-1.0f)
#define BS_CINEMA_GRAIN_SIZE_MAX 12.0f
#define BS_CINEMA_MTF_SOFT_MAX 4.0f
#define BS_CINEMA_CORNER_SOFT_MAX 6.0f
#define BS_CINEMA_DISTORT_K1_MAX 0.25f
#define BS_CINEMA_TOE_LIFT_MAX 0.15f
#define BS_CINEMA_SUB_SAT_MAX 0.6f
#define BS_CINEMA_GATE_WEAVE_MAX 4.0f
#define BS_CINEMA_FLICKER_MAX 0.05f
#define BS_CINEMA_OPTICAL_WING_MIN 1.01f
#define BS_CINEMA_OPTICAL_WING_MAX 6.0f
#define BS_CINEMA_OPTICAL_EV_MAX 16.0f
#define BS_CINEMA_HAL_TINT_MAX 4.0f
#define BS_CINEMA_HAL_TINT_INHERIT (-1.0f)
#define BS_CINEMA_SATURATION_MAX 4.0f

// Matches MSL `struct BsCinemaGpu` row-for-row (13 packed 16-byte rows, 208 bytes).
#ifdef __METAL_VERSION__
struct BsCinemaGpu {
    float4 bloom;
    float4 optics;
    float4 amb;
    float4 pos;
    float4 stock;
    float4 look;
    uint4 d;
    uint4 q;
    float4 film0;
    float4 film1;
    float4 film2;
    float4 camera;
    float4 chroma;
};

static_assert(sizeof(BsCinemaGpu) == 208, "BsCinemaGpu must be 208 bytes");
static_assert(__builtin_offsetof(BsCinemaGpu, d) == 96, "d offset");
static_assert(__builtin_offsetof(BsCinemaGpu, q) == 112, "q offset");
static_assert(__builtin_offsetof(BsCinemaGpu, film0) == 128, "film0 offset");
static_assert(__builtin_offsetof(BsCinemaGpu, camera) == 176, "camera offset");
static_assert(__builtin_offsetof(BsCinemaGpu, chroma) == 192, "chroma offset");
#else
typedef struct {
    float bloom[4];   // threshold (linear), knee (linear), bloom intensity, halation intensity
    float optics[4];  // ca px at the corner, vignette k^2, grain, print tooth
    float amb[4];     // ambient rgb * strength (linear), 1 / radius^2 (frame heights)
    float pos[4];     // ambient u, v; aspect (w / h); pyramid (1 + stretch)
    float stock[4];   // optional linear-plate optics and print
    float look[4];    // log contrast, agx_ocio (0/1), halation threshold (<=0 inherit), star intensity
    uint32_t d[4];    // width, height, grain seed, linear plate
    uint32_t q[4];    // quarter width, quarter height, separate stellar exposure, halation knee (f32 bits)
    float film0[4];   // grain_size_px (1080p ref), grain_chroma, mtf_softness_px, corner_softness_px
    float film1[4];   // distortion_k1, toe_lift (sRGB), toe_warmth, subtractive_sat
    float film2[4];   // print_warmth, halation_spread, gate_weave_px, exposure_flicker
    float camera[4];  // optical_enabled (0/1), veiling_fraction, exposure_ev, sensor_curve
    float chroma[4];  // halation tint linear rgb (r < 0 inherits stock warm red), saturation (1 = identity)
} BsCinemaGpu;

_Static_assert(BS_CINEMA_SLOTS == BS_CINEMA_SATURATION + 1, "BS_CINEMA_SLOTS must match last slot");
_Static_assert(sizeof(BsCinemaGpu) == 208, "BsCinemaGpu must be 208 bytes");
_Static_assert(offsetof(BsCinemaGpu, optics) == 16, "optics offset");
_Static_assert(offsetof(BsCinemaGpu, amb) == 32, "amb offset");
_Static_assert(offsetof(BsCinemaGpu, pos) == 48, "pos offset");
_Static_assert(offsetof(BsCinemaGpu, stock) == 64, "stock offset");
_Static_assert(offsetof(BsCinemaGpu, look) == 80, "look offset");
_Static_assert(offsetof(BsCinemaGpu, d) == 96, "d offset");
_Static_assert(offsetof(BsCinemaGpu, q) == 112, "q offset");
_Static_assert(offsetof(BsCinemaGpu, film0) == 128, "film0 offset");
_Static_assert(offsetof(BsCinemaGpu, film1) == 144, "film1 offset");
_Static_assert(offsetof(BsCinemaGpu, film2) == 160, "film2 offset");
_Static_assert(offsetof(BsCinemaGpu, camera) == 176, "camera offset");
_Static_assert(offsetof(BsCinemaGpu, chroma) == 192, "chroma offset");
#endif
