// Single C/Obj-C layout contract for Scene3D's 26-float4 (104-float) draw-record
// stream. Shared by src/mac/ (MetalRT) and src/linux/trace/ (CPU/WGSL), matching
// INST_WORDS = 104 in src/gpu/scene3d_abi.blood, BsObject's first 26 rows in
// src/mac/pathtrace_internal.h, and union Material in src/linux/trace/world.h.
#pragma once

#include <math.h>
#include <stddef.h>

enum {
    BS_BURST_STREAMS = 32,
    BS_DRAW_ROWS = 26,
    BS_DRAW_WORDS = 104,
    BS_DRAW_MESH_SLOT = 30,
    BS_DRAW_KIND_SLOT = 31,
    BS_DRAW_CLOSE_OFFSET = 56,
    BS_DRAW_FIRE_SLOT = 59,
    BS_DRAW_MOTION_SLOT = 71,
    BS_DRAW_CTL_OFFSET = 72,
    BS_DRAW_MEDIA_OFFSET = 80,
    BS_DRAW_SCATTER_OFFSET = 84,
    BS_DRAW_FUZZ_OFFSET = 88,
    BS_DRAW_SURFACE_OFFSET = 92,
    BS_DRAW_AUX_MAPS_OFFSET = 96,
    BS_DRAW_SPEC_TINT_OFFSET = 100,
    BS_DRAW_HOLDOUT_BIT = 1 << 16, // abs(pbr.w) - 1 = alpha map binding + optional holdout bit
    BS_DRAW_TRANSPARENT_SHADOWS_BIT = 1 << 9, // origin.w bit 9 on BS_DRAW_INSTANCE (tinted dielectric shadows)
    BS_DRAW_DIFFUSE_TRANSMISSION_SLOT = 78, // row 19 / lamp.z
};

// Motion mode stored in BS_DRAW_MOTION_SLOT (row 17 / closeOrigin.w).
enum BsMotionMode {
    BS_MOTION_STATIC = 0,
    BS_MOTION_AFFINE = 1,
    BS_MOTION_ROLLING = 2,
    BS_MOTION_SRT = 3,
    BS_MOTION_SRT_KEYS = 9, // 8 equal piecewise-linear SLERP segments (t=0.5 is exact key 4)
};

// High tag bits on `Geometry3D.spans[mesh * 4 + 1]` (local vertex count).
// Paint follows the pose(s); a guide tape (groom) is mutually exclusive with both.
// Mirrored in src/gpu/mesh3d.blood (SPAN_*) and
// src/mac/shaders/pathtrace_reveal.metal.inc (kBm*), checked by tools/layouts/constants.blood.
enum {
    BS_SPAN_GROOM = (1u << 29),
    BS_SPAN_PAINT = (1u << 30),
    BS_SPAN_MOVING = (1u << 31),
    BS_SPAN_COUNT_MASK = (BS_SPAN_GROOM - 1u),
};

// Per-mesh limits for Patch3D (sampled_instance) and DynamicMesh3D.
// Mirrored in src/geometry/mesh/patch3d.blood (DYN_MESH_MAX_*).
enum {
    BS_DYN_MESH_MAX_VERTS = 2097152u,
    BS_DYN_MESH_MAX_TRIS = 4194304u,
    BS_DYN_MESH_MAX_INDICES = 12582912u,
    BS_DYN_MESH_MAX_PER_FRAME = 256u,
};

// Slot 78 (row 19 / lamp.z) holds diffuse_transmission in [0, 1] on ordinary
// instances. Because subsurface cannot combine with diffuse_transmission,
// negative values in [-2.9, -1.1] encode opt-in 3D Random-Walk SSS as
// -(2.0 + anisotropy) with Henyey-Greenstein anisotropy in [-0.9, 0.9].
static inline bool bs_sss_random_walk_valid(float lamp_z) {
    return lamp_z >= -2.9f && lamp_z <= -1.1f;
}

// Paint3D word 7 (metallic_delta) holds [-1, 1] on ordinary painted meshes.
// Values in [2.0, 3.0] encode per-vertex coverage alpha as (2.0 + alpha) with
// metallic_delta == 0 (glTF 2.0 VEC4 COLOR_0 on MASK/BLEND primitives).
static inline bool bs_paint_word7_valid(float w7) {
    return (w7 >= -1.f && w7 <= 1.f) || (w7 >= 2.f && w7 <= 3.f);
}
static inline float bs_paint_vertex_alpha(float w7) {
    return w7 >= 2.f ? (w7 - 2.f) : 1.f;
}
static inline float bs_paint_metallic_delta(float w7) {
    return w7 >= 2.f ? 0.f : w7;
}

// Draw-record kind stored in slot BS_DRAW_KIND_SLOT (row 7 / finish.w).
// Negative tags are special non-emitting geometry or field handles; zero is an
// ordinary surface instance; positive tags are sampled emitters.
enum BsDrawKind {
    BS_DRAW_LENS = -12,           // MetalRT only: cat's-eye, squeeze, tilt.xy, shift.xy at CTL
    BS_DRAW_FOG = -11,            // Trace3D.fog (analytic exponential/height distance fog)
    BS_DRAW_CRYO = -10,           // Scene3D.cryo_jet / cryo_shell (lit droplet field)
    BS_DRAW_CONTACT_SHADOWS = -9, // Scene3D.contact_shadows (screen-local AO handle)
    BS_DRAW_MIST = -8,            // Scene3D.mist (ellipsoidal spray field handle)
    BS_DRAW_BURST_JET = -7,       // Scene3D.burst stream trajectory handle
    BS_DRAW_OPTICAL_SHELL = -6,   // Scene3D.optical_shell / moving_glass
    BS_DRAW_PLUME = -5,           // Scene3D.plume (pyro fluid domain source handle)
    BS_DRAW_PANE = -4,            // Scene3D.pane (finite parallel plate face/edge)
    BS_DRAW_BOUNCE_CARD = -3,     // Scene3D.bounce_card or Scene3D.scrim
    BS_DRAW_REGOLITH = -2,        // Scene3D.regolith / surveyed_regolith
    BS_DRAW_TERRAIN = -1,         // Scene3D.terrain
    BS_DRAW_INSTANCE = 0,         // Scene3D.instance / moving_instance / rolling_sphere
    BS_DRAW_SOFTBOX = 1,          // Scene3D.softbox
    BS_DRAW_STUDIO_LIGHT = 2,     // Scene3D.studio_light (camera-hidden softbox)
    BS_DRAW_DIFFUSER = 3,         // Scene3D.diffuser (cosine-squared emitter)
    BS_DRAW_STAR = 4,             // Scene3D.star (spherical emitter + corona)
    BS_DRAW_SPOT = 5,             // Scene3D.spot / Scene3D.project
    BS_DRAW_DIRECTIONAL = 6,      // Scene3D.directional (distant disk)
    BS_DRAW_SILK = 7,             // Scene3D.silk / Scene3D.haze_light
    BS_DRAW_POINT_LIGHT = 8,      // Scene3D.point_light
#if defined(__APPLE__)
    BS_DRAW_KIND_MIN = BS_DRAW_LENS,
#else
    BS_DRAW_KIND_MIN = BS_DRAW_FOG,
#endif
    BS_DRAW_KIND_MAX = BS_DRAW_POINT_LIGHT,
};

// Named float-slot indices inside a BS_DRAW_PLUME (104-float) record.
enum BsDrawPlumeSlot {
    BS_PLUME_DIAMETER_X = 0,
    BS_PLUME_DIAMETER_Y = 5,
    BS_PLUME_BASE_X = 12,
    BS_PLUME_BASE_Y = 13,
    BS_PLUME_BASE_Z = 14,
    BS_PLUME_VEL_X = 16,
    BS_PLUME_VEL_Y = 17,
    BS_PLUME_VEL_Z = 18,
    BS_PLUME_TURBULENCE = 19,
    BS_PLUME_RAD_R = 20,
    BS_PLUME_RAD_G = 21,
    BS_PLUME_RAD_B = 22,
    BS_PLUME_TRAIL_START_S = 24,
    BS_PLUME_TRAIL_DURATION_S = 25,
    BS_PLUME_TRAIL_RADIUS = 26,
    BS_PLUME_TRAIL_DOWN_SLOPE = 29,
    BS_PLUME_SHUTTER_S = 33,
    BS_PLUME_BURST = 35,
    BS_PLUME_RESOLUTION = 36,
    BS_PLUME_BREAKUP = 37,
    BS_PLUME_TRAIL_EXTINCTION = 39,
    BS_PLUME_HEIGHT = 72,
    BS_PLUME_AGE_S = 73,
    BS_PLUME_SOOT = 74,
    BS_PLUME_SEED = 75,
    BS_PLUME_DURATION_S = 76,
    BS_PLUME_LOOP_PERIOD_S = 77,
    BS_PLUME_LOOP_BLEND_S = 78,
    BS_PLUME_ALBEDO_R = 80,
    BS_PLUME_ALBEDO_G = 81,
    BS_PLUME_ALBEDO_B = 82,
    BS_PLUME_ANISOTROPY = 83,
    BS_PLUME_SOLVER_FLAGS = 84,
    BS_PLUME_RENDER_MODE = 85,
    BS_PLUME_CURL_DETAIL = 86,
    BS_PLUME_DROPLET_UM = 87,
    BS_PLUME_GROUND_ALBEDO_R = 88,
    BS_PLUME_GROUND_ALBEDO_G = 89,
    BS_PLUME_GROUND_ALBEDO_B = 90,
    BS_PLUME_SETTLING_SPEED = 91,
    BS_PLUME_EXPANSION = 92,
    BS_PLUME_FLAME_TEMP_K = 93,
    BS_PLUME_CHEMILUMINESCENCE = 94,
    BS_PLUME_VISCOSITY = 95,
    BS_PLUME_BOUNDS_X = 96,
    BS_PLUME_BOUNDS_Y = 97,
    BS_PLUME_BOUNDS_Z = 98,
    BS_PLUME_BOUNDS_ENABLED = 99,
    BS_PLUME_BOUNDS_HX = 100,
    BS_PLUME_BOUNDS_HY = 101,
    BS_PLUME_BOUNDS_HZ = 102,
    BS_PLUME_BOUNDS_FEATHER = 103,
};

// Hidden BS_DRAW_PLUME subrecords. Resolution is otherwise positive.
// Exhaust: origins 12/68, unit axes 16/80, radiances 20/24, r0/r1/L/sigma 72/84,
// core 19/23, Mach count 37/77, clock 39/83, seed 35/76 (open/close).
// Steam box: center 12, half sizes 16, medium/absorber coefficients 72/73.
// Exclude box: affine pose 0..15, local half sizes 16..18, outer feather 72,
//   solver-side solid flag 73 (0/1), linear velocity 88..90, angular velocity 92..94.
// Plume ext (-4): optional companion record emitted immediately after its owning
//   BS_DRAW_PLUME only when PlumeShape3D or PlumeLook3D differs from defaults.
//   Slot 36 = BS_PLUME_EXT (-4), slot 37 = BS_PLUME_EXT_VERSION (1).
//   Slots 0..35, 38..39, 46..71 retain neutral defaults (slot 47 = 1.0 normal_y_sign).
//   Shape (solver-affecting, hashed into fluid-sim checkpoint key; 18 floats):
//     40..43 (maps)   = shape0: source_noise, puff_freq_hz, premix, buoyancy
//     72..75 (cone)   = shape1: smoke_weight, dissipation, evaporation, disturbance
//     76..79 (lamp)   = shape2: shredding, vorticity, baroclinic, flame_lifespan_s
//     80..83 (media)  = shape3: cooling_rate, rad_cooling, soot_yield, curl_scale
//     44..45 (pbr.xy) = shape4.xy: rest_period_s, cold_buoyancy (46 reserved = 0)
//   Look (refine/shading-only, excluded from fluid-sim checkpoint key; 20 floats):
//     84..87 (scatter)   = look0: detail (0..4), detail_amp, detail_scale, strain_max
//     88..91 (fuzz)      = look1: density_toe, density_ceil, density_gamma, shadow_density
//     92..95 (surface)   = look2: anisotropy_back, back_weight, multi_scatter, emit_toe
//     96..99 (aux_maps)  = look3: emit_ceil, emit_gamma, soot_mask_fire, fire_scatter_scale
//     100..103 (spec_tint) = look4: fire_scatter_tightness, light_scale, core_weight, soot_alpha
enum {
    BS_PLUME_EXHAUST = -1, BS_PLUME_STEAM_BOX = -2, BS_PLUME_EXCLUDE_BOX = -3,
    BS_PLUME_EXT = -4,
    BS_PLUME_EXT_VERSION = 1,
    BS_EXHAUST_MAX = 4, BS_STEAM_BOX_MAX = 8, BS_EXCLUDE_BOX_MAX = 16,
    BS_PLUME_MAX = 16,
};

// Shared periodic Plume3D sampling schedule for a single shutter endpoint.
// Pre-rolls to (period + blend) so the incoming branch starts at >= period
// (already developed), then applies a C^1 raised-cosine partition of unity
// (w_a + w_b == 1) over the final `blend` seconds of [0, period) so mean
// emission and extinction are conserved and t = k * period + u matches t = u.
typedef struct {
    float age_a;
    float age_b;
    float weight_b;
} BsPlumeLoopSample;

static inline BsPlumeLoopSample bs_plume_loop_sample(float raw_age, float period, float blend) {
    if (!(period > 0.f)) {
        float a = raw_age > 0.f ? raw_age : 0.f;
        return (BsPlumeLoopSample){ a, a, 0.f };
    }
    const double p = (double)period;
    const double b = blend > 0.f ? ((double)blend < p ? (double)blend : p) : 0.0;
    double u = fmod((double)raw_age, p);
    if (u < 0.0) u += p;
    if (u >= p) u = 0.0;
    const double start = p + b;
    const double age_a = start + u;
    if (b > 0.0 && u > p - b) {
        double s = (u - (p - b)) / b;
        if (s > 1.0) s = 1.0;
        const double w_b = 0.5 * (1.0 - cos(3.14159265358979323846 * s));
        return (BsPlumeLoopSample){ (float)age_a, (float)(u + b), (float)w_b };
    }
    return (BsPlumeLoopSample){ (float)age_a, (float)age_a, 0.f };
}

enum BsPlumeDetailMode {
    BS_PLUME_DETAIL_AUTO = 0,
    BS_PLUME_DETAIL_LAMINAR = 1,
    BS_PLUME_DETAIL_WISPY = 2,
    BS_PLUME_DETAIL_BILLOW = 3,
    BS_PLUME_DETAIL_DIFFUSE = 4,
    BS_PLUME_DETAIL_MAX = 4,
};

// Named float-slot indices inside a BS_PLUME_EXT (-4) companion record.
enum BsPlumeExtSlot {
    BS_PEXT_VERSION = 37,
    // shape0 (maps, 40..43)
    BS_PEXT_SOURCE_NOISE = 40,
    BS_PEXT_PUFF_FREQ_HZ = 41,
    BS_PEXT_PREMIX = 42,
    BS_PEXT_BUOYANCY = 43,
    // shape4.xy (pbr.xy, 44..45; 46 reserved = 0, 47 = 1.0 normal_y_sign)
    BS_PEXT_REST_PERIOD_S = 44,
    BS_PEXT_COLD_BUOYANCY = 45,
    BS_PEXT_RESERVED_46 = 46,
    // shape1 (cone, 72..75)
    BS_PEXT_SMOKE_WEIGHT = 72,
    BS_PEXT_DISSIPATION = 73,
    BS_PEXT_EVAPORATION = 74,
    BS_PEXT_DISTURBANCE = 75,
    // shape2 (lamp, 76..79)
    BS_PEXT_SHREDDING = 76,
    BS_PEXT_VORTICITY = 77,
    BS_PEXT_BAROCLINIC = 78,
    BS_PEXT_FLAME_LIFESPAN_S = 79,
    // shape3 (media, 80..83)
    BS_PEXT_COOLING_RATE = 80,
    BS_PEXT_RAD_COOLING = 81,
    BS_PEXT_SOOT_YIELD = 82,
    BS_PEXT_CURL_SCALE = 83,
    // look0 (scatter, 84..87)
    BS_PEXT_DETAIL = 84,
    BS_PEXT_DETAIL_AMP = 85,
    BS_PEXT_DETAIL_SCALE = 86,
    BS_PEXT_STRAIN_MAX = 87,
    // look1 (fuzz, 88..91)
    BS_PEXT_DENSITY_TOE = 88,
    BS_PEXT_DENSITY_CEIL = 89,
    BS_PEXT_DENSITY_GAMMA = 90,
    BS_PEXT_SHADOW_DENSITY = 91,
    // look2 (surface, 92..95)
    BS_PEXT_ANISOTROPY_BACK = 92,
    BS_PEXT_BACK_WEIGHT = 93,
    BS_PEXT_MULTI_SCATTER = 94,
    BS_PEXT_EMIT_TOE = 95,
    // look3 (aux_maps, 96..99)
    BS_PEXT_EMIT_CEIL = 96,
    BS_PEXT_EMIT_GAMMA = 97,
    BS_PEXT_SOOT_MASK_FIRE = 98,
    BS_PEXT_FIRE_SCATTER_SCALE = 99,
    // look4 (spec_tint, 100..103)
    BS_PEXT_FIRE_SCATTER_TIGHTNESS = 100,
    BS_PEXT_LIGHT_SCALE = 101,
    BS_PEXT_CORE_WEIGHT = 102,
    BS_PEXT_SOOT_ALPHA = 103,
};

enum BsPlumeSolverFlag {
    BS_PLUME_OPEN_BOUNDS = 1,
    BS_PLUME_MULTIGRID = 2,
    BS_PLUME_FLOW_MAP = 4,
    BS_PLUME_WORLEY_CAULI = 8,
    BS_PLUME_SCALE_INVARIANT = 16,
    BS_PLUME_STEAM_ONLY = 32,
    BS_PLUME_COUPLED = 64,
    BS_PLUME_VAPOR = 128,
    BS_PLUME_IMPACT = 256,
    BS_PLUME_ADVECT_REFLECT = 512,
    BS_PLUME_WAVELET_TURB = 1024,
    BS_PLUME_COMBUSTION = 2048,
    BS_PLUME_SOLVER_MASK = 4095,
};

enum BsPlumeRenderMode {
    BS_PLUME_RENDER_LEGACY = 0,
    BS_PLUME_RENDER_MIP_CONE = 1,
    BS_PLUME_RENDER_MIP_SH = 2,
    BS_PLUME_RENDER_NULL_SCATTER = 3,
    BS_PLUME_RENDER_HYBRID = 4,
    BS_PLUME_RENDER_NEUMANN_P1 = 5,
    BS_PLUME_RENDER_MAX = 5,
};

// Named extended float-slot indices inside a BS_DRAW_FOG (104-float) record.
// Core fog fields stay in emit.xyz (20..22), detail.z (38), CTL+0..4 (72..76), CTL+7 (79).
enum BsDrawFogSlot {
    BS_FOG_SKY_DISTANCE_M = BS_DRAW_MEDIA_OFFSET,
    BS_FOG_SKY_BLEND = BS_DRAW_MEDIA_OFFSET + 1,
    BS_FOG_VARIATION = BS_DRAW_MEDIA_OFFSET + 2,
    BS_FOG_FREQUENCY = BS_DRAW_MEDIA_OFFSET + 3,
    BS_FOG_TIME_S = BS_DRAW_SCATTER_OFFSET,
    BS_FOG_LOOP_HZ = BS_DRAW_SCATTER_OFFSET + 1,
    BS_FOG_AIR_LOBE_G = BS_DRAW_FUZZ_OFFSET,
    BS_FOG_AIR_LOBE_WEIGHT = BS_DRAW_FUZZ_OFFSET + 1,
    BS_FOG_AIR_HEIGHT_FALLOFF = BS_DRAW_FUZZ_OFFSET + 2,
    BS_FOG_AIR_BASE_Y = BS_DRAW_FUZZ_OFFSET + 3,
    BS_FOG_AIR_LOOP_HZ = BS_DRAW_SURFACE_OFFSET,
    BS_FOG_AIR_FIREFLY = BS_DRAW_SURFACE_OFFSET + 1,
};

// Named float-slot indices inside a BS_DRAW_BURST_JET (104-float) record.
enum BsDrawBurstJetSlot {
    BS_JET_BOW_X = 12,
    BS_JET_BOW_Y = 13,
    BS_JET_BOW_Z = 14,
    BS_JET_REACH_X = 16,
    BS_JET_REACH_Y = 17,
    BS_JET_REACH_Z = 18,
    BS_JET_TAPER = 19,
    BS_JET_RADIUS = 72,
    BS_JET_START_S = 73,
    BS_JET_STOP_S = 74,
    BS_JET_GAIN = 75,
};

// Wire-exact 104-float (416-byte) layout of a BS_DRAW_PLUME record.
// Mirrors PlumePacket3D in src/gpu/scene3d_abi.blood.
typedef struct {
    float diameter_x, pad_r0[3];
    float pad_r1_x, diameter_y, pad_r1_zw[2];
    float pad_r2_xy[2], scale_z, pad_r2_w;
    float base_x, base_y, base_z, camera_visible;
    float velocity_x, velocity_y, velocity_z, turbulence;
    float radiance_r, radiance_g, radiance_b, pad_r5_w;
    float trail_start_s, trail_duration_s, trail_radius, pad_r6_w;
    float pad_r7_x, trail_down_slope, mesh_index, kind;
    float pad_r8_x, shutter_s, pad_r8_z, burst;
    float resolution, breakup, pad_r9_z, trail_extinction;
    float pad_maps[3], uv_scale;
    float pad_pbr[3], normal_y_sign;
    float coat_color[3], coat_ior;
    float film_thickness_nm, film_ior, film_sigma_nm, base_ior;
    float close_diameter_x, pad_r14[3];
    float pad_r15_x, close_diameter_y, pad_r15_zw[2];
    float pad_r16_xy[2], close_scale_z, pad_r16_w;
    float close_base_x, close_base_y, close_base_z, motion_mode;
    float height, age_s, soot, seed;
    float duration_s, pad_r19_yz[2], transmission;
    float media[4];
    float scatter[4];
    float ext[16];
} BsDrawPlume;

// Wire-exact 104-float (416-byte) layout of a BS_DRAW_BURST_JET record.
// Mirrors BurstJetPacket3D in src/gpu/scene3d_abi.blood.
typedef struct {
    float basis_x[4];
    float basis_y[4];
    float basis_z[4];
    float bow_x, bow_y, bow_z, camera_visible;
    float reach_x, reach_y, reach_z, taper;
    float pad_r5[4];
    float pad_r6[4];
    float pad_r7[2], mesh_index, kind;
    float pad_r8_x, coat_roughness, pad_r8_zw[2];
    float texture_scale, normal_strength, pad_r9_zw[2];
    float pad_maps[3], uv_scale;
    float pad_pbr[3], normal_y_sign;
    float coat_color[3], coat_ior;
    float film_thickness_nm, film_ior, film_sigma_nm, base_ior;
    float close_basis_x[4];
    float close_basis_y[4];
    float close_basis_z[4];
    float close_bow_x, close_bow_y, close_bow_z, motion_mode;
    float radius, start_s, stop_s, gain;
    float pad_r19_xyz[3], transmission;
    float media[4];
    float scatter[4];
    float ext[16];
} BsDrawBurstJet;

_Static_assert(BS_DRAW_WORDS == 104, "BS_DRAW_WORDS must be 104");
_Static_assert(BS_DRAW_ROWS * 4 == BS_DRAW_WORDS, "BS_DRAW_WORDS must equal 26 float4 rows");
_Static_assert(BS_DRAW_CLOSE_OFFSET == 56, "BS_DRAW_CLOSE_OFFSET must be row 14");
_Static_assert(BS_DRAW_CTL_OFFSET == 72, "BS_DRAW_CTL_OFFSET must be row 18");
_Static_assert(BS_DRAW_MEDIA_OFFSET == 80, "BS_DRAW_MEDIA_OFFSET must be row 20");
_Static_assert(BS_DRAW_SCATTER_OFFSET == 84, "BS_DRAW_SCATTER_OFFSET must be row 21");
_Static_assert(BS_DRAW_FUZZ_OFFSET == 88, "BS_DRAW_FUZZ_OFFSET must be row 22");
_Static_assert(BS_DRAW_SURFACE_OFFSET == 92, "BS_DRAW_SURFACE_OFFSET must be row 23");
_Static_assert(BS_DRAW_AUX_MAPS_OFFSET == 96, "BS_DRAW_AUX_MAPS_OFFSET must be row 24");
_Static_assert(BS_DRAW_SPEC_TINT_OFFSET == 100, "BS_DRAW_SPEC_TINT_OFFSET must be row 25");
_Static_assert(sizeof(BsDrawPlume) == BS_DRAW_WORDS * sizeof(float), "BsDrawPlume must be 416 bytes");
_Static_assert(sizeof(BsDrawBurstJet) == BS_DRAW_WORDS * sizeof(float), "BsDrawBurstJet must be 416 bytes");
_Static_assert(offsetof(BsDrawPlume, ext) == BS_DRAW_FUZZ_OFFSET * sizeof(float), "plume ext slot");
_Static_assert(offsetof(BsDrawBurstJet, ext) == BS_DRAW_FUZZ_OFFSET * sizeof(float), "burst jet ext slot");
_Static_assert(offsetof(BsDrawPlume, media) == BS_DRAW_MEDIA_OFFSET * sizeof(float), "plume media slot");
_Static_assert(offsetof(BsDrawPlume, scatter) == BS_DRAW_SCATTER_OFFSET * sizeof(float), "plume scatter slot");
_Static_assert(offsetof(BsDrawBurstJet, media) == BS_DRAW_MEDIA_OFFSET * sizeof(float), "burst jet media slot");
_Static_assert(offsetof(BsDrawBurstJet, scatter) == BS_DRAW_SCATTER_OFFSET * sizeof(float), "burst jet scatter slot");
_Static_assert(offsetof(BsDrawPlume, kind) == BS_DRAW_KIND_SLOT * sizeof(float), "plume kind slot");
_Static_assert(offsetof(BsDrawPlume, trail_down_slope) == BS_PLUME_TRAIL_DOWN_SLOPE * sizeof(float), "plume slope slot");
_Static_assert(offsetof(BsDrawPlume, shutter_s) == BS_PLUME_SHUTTER_S * sizeof(float), "plume shutter slot");
_Static_assert(offsetof(BsDrawPlume, resolution) == BS_PLUME_RESOLUTION * sizeof(float), "plume resolution slot");
_Static_assert(offsetof(BsDrawPlume, height) == BS_PLUME_HEIGHT * sizeof(float), "plume height slot");
_Static_assert(offsetof(BsDrawPlume, duration_s) == BS_PLUME_DURATION_S * sizeof(float), "plume duration slot");
_Static_assert(offsetof(BsDrawBurstJet, kind) == BS_DRAW_KIND_SLOT * sizeof(float), "burst jet kind slot");
_Static_assert(offsetof(BsDrawBurstJet, bow_x) == BS_JET_BOW_X * sizeof(float), "burst jet bow slot");
_Static_assert(offsetof(BsDrawBurstJet, reach_x) == BS_JET_REACH_X * sizeof(float), "burst jet reach slot");
_Static_assert(offsetof(BsDrawBurstJet, radius) == BS_JET_RADIUS * sizeof(float), "burst jet radius slot");

#ifndef __METAL_VERSION__
_Static_assert(BS_SPAN_GROOM == 0x20000000u, "BS_SPAN_GROOM must be bit 29");
_Static_assert(BS_SPAN_PAINT == 0x40000000u, "BS_SPAN_PAINT must be bit 30");
_Static_assert(BS_SPAN_MOVING == 0x80000000u, "BS_SPAN_MOVING must be bit 31");
_Static_assert(BS_SPAN_COUNT_MASK == 0x1fffffffu, "BS_SPAN_COUNT_MASK must cover bits 0..28");
_Static_assert((BS_SPAN_GROOM | BS_SPAN_PAINT | BS_SPAN_MOVING | BS_SPAN_COUNT_MASK) == 0xffffffffu,
               "span tag bits and count mask must cover all 32 bits");
_Static_assert((BS_SPAN_GROOM & BS_SPAN_PAINT) == 0u &&
               (BS_SPAN_GROOM & BS_SPAN_MOVING) == 0u &&
               (BS_SPAN_GROOM & BS_SPAN_COUNT_MASK) == 0u &&
               (BS_SPAN_PAINT & BS_SPAN_MOVING) == 0u &&
               (BS_SPAN_PAINT & BS_SPAN_COUNT_MASK) == 0u &&
               (BS_SPAN_MOVING & BS_SPAN_COUNT_MASK) == 0u,
               "span tag bits and count mask must be pairwise disjoint");
_Static_assert(BS_DYN_MESH_MAX_INDICES == BS_DYN_MESH_MAX_TRIS * 3u,
               "BS_DYN_MESH_MAX_INDICES must equal 3 * BS_DYN_MESH_MAX_TRIS");
_Static_assert(BS_DYN_MESH_MAX_VERTS <= BS_SPAN_COUNT_MASK,
               "BS_DYN_MESH_MAX_VERTS must fit in BS_SPAN_COUNT_MASK");
#endif
