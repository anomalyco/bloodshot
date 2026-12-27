// Single C/Obj-C layout contract for Scene3D's 20-float4 (80-float) camera and
// trace-settings header. Shared by src/mac/ (MetalRT) and src/linux/trace/
// (CPU/WGSL), matching src/gpu/scene3d.blood rows 0..19, scene3d_cam_abi.blood,
// and MSL `struct Camera` in src/mac/pathtrace_msl_mac.m.
//
// Aliased slots where the host rewrites an input parameter into a derived GPU
// field are named explicitly (`BS_CAM_IN_*` vs `BS_CAM_GPU_*`).
#pragma once

#include <stddef.h>

enum {
    BS_CAM_ROWS = 20,
    BS_CAM_WORDS = BS_CAM_ROWS * 4,
    BS_CAM_CLOSE_OFFSET = 11 * 4,
    BS_CAM_MAX_HISTORY = 12,
};

enum BsCamSlot {
    // Row 0: eye.xyz, tan(fov_y / 2)
    BS_CAM_EYE_X = 0,
    BS_CAM_EYE_Y = 1,
    BS_CAM_EYE_Z = 2,
    BS_CAM_TAN_HALF_FOV = 3,
    // Row 1: target.xyz, focus_distance
    BS_CAM_TARGET_X = 4,
    BS_CAM_TARGET_Y = 5,
    BS_CAM_TARGET_Z = 6,
    BS_CAM_FOCUS = 7,
    // Row 2: sky.rgb, lens_radius
    BS_CAM_SKY_R = 8,
    BS_CAM_SKY_G = 9,
    BS_CAM_SKY_B = 10,
    BS_CAM_LENS_RADIUS = 11,
    // Row 3: quality (spp, bounces, denoise_passes, exposure)
    BS_CAM_SPP = 12,
    BS_CAM_BOUNCES = 13,
    BS_CAM_DENOISE_PASSES = 14,
    BS_CAM_EXPOSURE = 15,
    // Row 4: limits (firefly_limit, in_edge_spp / gpu_light_count, opaque_spp, min_spp)
    BS_CAM_FIREFLY_LIMIT = 16,
    BS_CAM_IN_EDGE_SPP = 17,
    BS_CAM_GPU_LIGHT_COUNT = 17,
    BS_CAM_OPAQUE_SPP = 18,
    BS_CAM_MIN_SPP = 19,
    // Row 5: tuning (phi_n, phi_z, adaptive_error, in_filter_glossy / gpu_sun_index)
    BS_CAM_PHI_N = 20,
    BS_CAM_PHI_Z = 21,
    // Metal keeps the two denoiser inputs on the host. The GPU projection
    // uses their slots for the sensor shift, including picks and history.
    BS_CAM_GPU_SHIFT_X = BS_CAM_PHI_N,
    BS_CAM_GPU_SHIFT_Y = BS_CAM_PHI_Z,
    BS_CAM_ADAPTIVE_ERROR = 22,
    BS_CAM_IN_FILTER_GLOSSY = 23,
    BS_CAM_GPU_SUN_INDEX = 23,
    // Row 6: dome (zenith.rgb, dome_power)
    BS_CAM_ZENITH_R = 24,
    BS_CAM_ZENITH_G = 25,
    BS_CAM_ZENITH_B = 26,
    BS_CAM_DOME_POWER = 27,
    // Row 7: air (sigma_s, sigma_a, g, distance)
    BS_CAM_AIR_SIGMA_S = 28,
    BS_CAM_AIR_SIGMA_A = 29,
    BS_CAM_AIR_G = 30,
    BS_CAM_AIR_DISTANCE = 31,
    // Row 8: dust (steps, variation, frequency, time_s)
    BS_CAM_AIR_STEPS = 32,
    BS_CAM_AIR_VARIATION = 33,
    BS_CAM_AIR_FREQUENCY = 34,
    BS_CAM_AIR_TIME_S = 35,
    // Row 9: env (source, strength, rotation, probability). On Metal an input
    // source n + 0.5 selects map n with linear filtering (GPU source -2-n).
    BS_CAM_HDRI_SOURCE = 36,
    BS_CAM_HDRI_STRENGTH = 37,
    BS_CAM_HDRI_ROTATION = 38,
    BS_CAM_HDRI_PROB = 39,
    // Row 10: reuse (candidates, neighbours, photons, air_bilateral)
    BS_CAM_DI_CANDIDATES = 40,
    BS_CAM_DI_NEIGHBOURS = 41,
    BS_CAM_PHOTONS = 42,
    BS_CAM_AIR_BILATERAL = 43,
    // Row 11: closeEye.xyz, close tan(fov_y / 2)
    BS_CAM_CLOSE_EYE_X = 44,
    BS_CAM_CLOSE_EYE_Y = 45,
    BS_CAM_CLOSE_EYE_Z = 46,
    BS_CAM_CLOSE_TAN_HALF_FOV = 47,
    // Row 12: closeTarget.xyz, close focus_distance
    BS_CAM_CLOSE_TARGET_X = 48,
    BS_CAM_CLOSE_TARGET_Y = 49,
    BS_CAM_CLOSE_TARGET_Z = 50,
    BS_CAM_CLOSE_FOCUS = 51,
    // Row 13: shutter (close lens_radius, air_equiangular, split_glass, edge_budget)
    BS_CAM_CLOSE_LENS_RADIUS = 52,
    BS_CAM_AIR_EQUIANGULAR = 53,
    BS_CAM_SPLIT_GLASS = 54,
    BS_CAM_EDGE_BUDGET = 55,
    // Row 14: lattice (probe origin.xyz, spacing)
    BS_CAM_PROBE_X = 56,
    BS_CAM_PROBE_Y = 57,
    BS_CAM_PROBE_Z = 58,
    BS_CAM_PROBE_SPACING = 59,
    // Row 15: grid (probe width, height, depth, iterations)
    BS_CAM_PROBE_W = 60,
    BS_CAM_PROBE_H = 61,
    BS_CAM_PROBE_D = 62,
    BS_CAM_PROBE_ITERS = 63,
    // Row 16: temporal (tick, history_count, gamma / coverage_filter / gpu_occulter_aa, extra)
    BS_CAM_SAMPLE_TICK = 64,
    BS_CAM_HISTORY_COUNT = 65,
    BS_CAM_TEMPORAL_GAMMA = 66,
    BS_CAM_IN_COVERAGE_FILTER = 66,
    BS_CAM_GPU_OCCULTER_AA = 66,
    BS_CAM_HISTORY_EXTRA = 67,
    // Row 17: bank (open_roll_deg, close_roll_deg, blades, blade_angle_deg)
    BS_CAM_OPEN_ROLL_DEG = 68,
    BS_CAM_CLOSE_ROLL_DEG = 69,
    BS_CAM_BLADES = 70,
    BS_CAM_BLADE_ANGLE_DEG = 71,
    // Row 18: aerosol (air_box center.xyz, enabled)
    BS_CAM_AIR_BOX_X = 72,
    BS_CAM_AIR_BOX_Y = 73,
    BS_CAM_AIR_BOX_Z = 74,
    BS_CAM_AIR_BOX_ENABLED = 75,
    // Row 19: extent (air_box half_size.xyz, feather)
    BS_CAM_AIR_BOX_HX = 76,
    BS_CAM_AIR_BOX_HY = 77,
    BS_CAM_AIR_BOX_HZ = 78,
    BS_CAM_AIR_BOX_FEATHER = 79,
};

typedef struct { float x, y, z, w; } BsCamVec4;

// Matches MSL `struct Camera` row-for-row (20 packed float4s, 320 bytes).
typedef struct {
    BsCamVec4 eye, target, sky, quality, limits, tuning, dome, air, dust, env;
    BsCamVec4 reuse, closeEye, closeTarget, shutter, lattice, grid, temporal;
    BsCamVec4 bank, aerosol, extent;
} BsCamera;

_Static_assert(sizeof(BsCamVec4) == 4 * sizeof(float), "BsCamVec4 must be 16 bytes");
_Static_assert(sizeof(BsCamera) == BS_CAM_WORDS * sizeof(float), "BsCamera must be 320 bytes");
_Static_assert(offsetof(BsCamera, quality) == BS_CAM_SPP * sizeof(float), "quality row");
_Static_assert(offsetof(BsCamera, limits) == BS_CAM_FIREFLY_LIMIT * sizeof(float), "limits row");
_Static_assert(offsetof(BsCamera, tuning) == BS_CAM_PHI_N * sizeof(float), "tuning row");
_Static_assert(offsetof(BsCamera, air) == BS_CAM_AIR_SIGMA_S * sizeof(float), "air row");
_Static_assert(offsetof(BsCamera, env) == BS_CAM_HDRI_SOURCE * sizeof(float), "env row");
_Static_assert(offsetof(BsCamera, reuse) == BS_CAM_DI_CANDIDATES * sizeof(float), "reuse row");
_Static_assert(BS_CAM_CLOSE_OFFSET == BS_CAM_CLOSE_EYE_X, "BS_CAM_CLOSE_OFFSET must match closeEye row");
_Static_assert(offsetof(BsCamera, closeEye) == BS_CAM_CLOSE_EYE_X * sizeof(float), "closeEye row");
_Static_assert(offsetof(BsCamera, shutter) == BS_CAM_CLOSE_LENS_RADIUS * sizeof(float), "shutter row");
_Static_assert(offsetof(BsCamera, grid) == BS_CAM_PROBE_W * sizeof(float), "grid row");
_Static_assert(offsetof(BsCamera, temporal) == BS_CAM_SAMPLE_TICK * sizeof(float), "temporal row");
_Static_assert(offsetof(BsCamera, bank) == BS_CAM_OPEN_ROLL_DEG * sizeof(float), "bank row");
_Static_assert(offsetof(BsCamera, extent) == BS_CAM_AIR_BOX_HX * sizeof(float), "extent row");
