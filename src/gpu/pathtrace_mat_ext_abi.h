// Single C/Obj-C layout contract for Scene3D's deduplicated `MatExt`
// per-parameter texture-mask side-table and packed 32-bit `MaskRef` entries.
//
// Keeps `BsObject` / MSL `Object` strictly at 496 bytes (`BS_DRAW_WORDS = 104`).
// Mirrors `src/gpu/material_masks.blood` and `MatExt` in
// `src/mac/shaders/pathtrace_texture_maps.metal.inc`.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "pathtrace_map_abi.h"

// Packed 32-bit `MaskRef` bit layout (0 = unbound):
//   bits  0..11: 1-based map index (1..BS_MAP_MAX_COUNT; 0 = unbound)
//   bits 12..15: wrap mode (0..BS_MAP_BIND_MODES - 1; matches Map3D.binding())
//   bits 16..17: channel (R=0, G=1, B=2, A=3)
//   bit  18:     invert (1 - x)
//   bit  19:     replace (0 = multiply scalar, 1 = direct/replace)
//   bit  20:     srgb (sample sRGB-decoded view for RGB color masks)
//   bit  21:     triplanar (object-space projection, no UV unwrap required)
//   bit  22:     mesh_uv (sample unscaled 1.0 mesh UVs; mutually exclusive with bit 21)
//   bits 23..31: reserved (must be 0)
enum {
    BS_MASK_INDEX_MASK    = BS_MAP_BIND_MASK,
    BS_MASK_WRAP_SHIFT    = BS_MAP_BIND_SHIFT,
    BS_MASK_WRAP_MASK     = (0xfu << BS_MASK_WRAP_SHIFT),
    BS_MASK_BIND_MASK     = (BS_MASK_INDEX_MASK | BS_MASK_WRAP_MASK),
    BS_MASK_CHAN_SHIFT    = 16u,
    BS_MASK_CHAN_MASK     = (3u << BS_MASK_CHAN_SHIFT),
    BS_MASK_INVERT_BIT    = (1u << 18),
    BS_MASK_REPLACE_BIT   = (1u << 19),
    BS_MASK_SRGB_BIT      = (1u << 20),
    BS_MASK_TRIPLANAR_BIT = (1u << 21),
    BS_MASK_MESH_UV_BIT   = (1u << 22),
    BS_MASK_VALID_MASK    = (BS_MASK_BIND_MASK | BS_MASK_CHAN_MASK |
                             BS_MASK_INVERT_BIT | BS_MASK_REPLACE_BIT |
                             BS_MASK_SRGB_BIT | BS_MASK_TRIPLANAR_BIT |
                             BS_MASK_MESH_UV_BIT),
};

// Slot indices in `BsMatExt.slots[]` (and bit positions in `present_bits`).
enum BsMatExtSlot {
    BS_MAT_EXT_CLEARCOAT              = 0,
    BS_MAT_EXT_COAT_IOR               = 1,
    BS_MAT_EXT_COAT_NORMAL_STRENGTH   = 2,
    BS_MAT_EXT_COAT_COLOR             = 3,
    BS_MAT_EXT_SPECULAR_WEIGHT        = 4,
    BS_MAT_EXT_SPECULAR_TINT          = 5,
    BS_MAT_EXT_BASE_IOR               = 6,
    BS_MAT_EXT_NORMAL_STRENGTH        = 7,
    BS_MAT_EXT_DIFFUSE_ROUGHNESS      = 8,
    BS_MAT_EXT_FUZZ_WEIGHT            = 9,
    BS_MAT_EXT_FUZZ_ROUGHNESS         = 10,
    BS_MAT_EXT_FUZZ_COLOR             = 11,
    BS_MAT_EXT_ANISOTROPY             = 12,
    BS_MAT_EXT_FILM_THICKNESS_NM      = 13,
    BS_MAT_EXT_SUBSURFACE             = 14,
    BS_MAT_EXT_DIFFUSE_TRANSMISSION   = 15,
    BS_MAT_EXT_TRANSMISSION           = 16,
    BS_MAT_EXT_TRANSMISSION_ROUGHNESS = 17,
    BS_MAT_EXT_IOR                    = 18,
    BS_MAT_EXT_WEAR                   = 19,
    BS_MAT_EXT_WEATHERING             = 20,
    BS_MAT_EXT_AO_STRENGTH            = 21,
    BS_MAT_EXT_HEIGHT_SCALE           = 22,
    BS_MAT_EXT_SLOTS                  = 23,
};

// Bit flags stored in `BsMatExt.weather_flags` (0 = no procedural weathering/triplanar).
enum {
    BS_WEATHER_AO           = (1u << 0), // short-range ray-traced crevice AO
    BS_WEATHER_MOTTLE       = (1u << 1), // 3-octave 3D noise albedo/roughness/micro-bump
    BS_WEATHER_TOP          = (1u << 2), // up-normal dust/moss/snow deposit
    BS_WEATHER_GRIME        = (1u << 3), // world-height base grime and vertical rain streaks
    BS_WEATHER_TRIPLANAR       = (1u << 4), // world-space triplanar PBR map sampling
    BS_WEATHER_WETNESS_MESH_UV = (1u << 5), // keep wetness_map in unscaled 1.0 mesh UVs
    BS_WEATHER_SURFACE_MASK    = (BS_WEATHER_AO | BS_WEATHER_MOTTLE | BS_WEATHER_TOP | BS_WEATHER_GRIME),
    BS_WEATHER_VALID_MASK      = (BS_WEATHER_SURFACE_MASK | BS_WEATHER_TRIPLANAR | BS_WEATHER_WETNESS_MESH_UV),
};

enum {
    BS_MAT_EXT_PRESENT_MASK = ((1u << BS_MAT_EXT_SLOTS) - 1u),
    BS_MAT_EXT_WORDS        = 60u, // 240 bytes (15 x 16B): masks + medium/matte + triplanar/weathering + weave + cloth
    BS_MAT_EXT_HEADER_WORDS = 4u,  // drawCount, extCount, extOffsetWords, reserved
    BS_MAT_EXT_MAX_COUNT    = 65536u,
    BS_MATTE_GROUP_MAX      = 3u,  // 0 = none, 1 = R, 2 = G, 3 = B
    BS_DIELECTRIC_PRIORITY_MAX = 255u, // 0 = default (LIFO ties), 1..255 = higher wins
    BS_MAT_EXT_SHEER_COVER_MASK         = 0x0000ffffu, // cover_warp | (cover_weft << 8); 0 = opaque
    BS_MAT_EXT_FIBER_TT_RESERVED_MASK   = 0xff000000u, // byte 3 of fiber_tt must be 0
    BS_MAT_EXT_FIBER_TINT_RESERVED_MASK = 0xff000000u, // byte 3 of fiber_tint must be 0
    BS_MAT_EXT_DT_COLOR_SET             = 0x01000000u, // byte 3 == 1 when diffuse_trans_color is set
    BS_MEDIUM_WORDS         = 24u, // 6 x 16-byte rows (96 bytes)
    BS_MEDIUM_HEADER_WORDS  = 4u,  // count, 0, 0, 0
    BS_MEDIUM_MAX_COUNT     = 1024u,
    BS_MEDIUM_MAX_STEPS     = 4096u,
    BS_MEDIUM_MAX_SCATTERS  = 256u,
};

// `BsMedium3D.flags` layout.
enum {
    BS_MEDIUM_LIT               = (1u << 0), // connect every scattering event to the lights
    BS_MEDIUM_BACK_WEIGHT_SHIFT = 8u,        // unorm8 share of the backward phase lobe
    BS_MEDIUM_BACK_G_SHIFT      = 16u,       // unorm8 magnitude of its anisotropy
    BS_MEDIUM_FLAGS_VALID       = 0x00ffff01u,
};

// Bit flags matching `BsMatExt.present_bits`.
enum {
    BS_MAT_EXT_BIT_CLEARCOAT         = (1u << BS_MAT_EXT_CLEARCOAT),
    BS_MAT_EXT_BIT_FUZZ_WEIGHT       = (1u << BS_MAT_EXT_FUZZ_WEIGHT),
    BS_MAT_EXT_BIT_FILM_THICKNESS_NM = (1u << BS_MAT_EXT_FILM_THICKNESS_NM),
    BS_MAT_EXT_BIT_SUBSURFACE        = (1u << BS_MAT_EXT_SUBSURFACE),
    BS_MAT_EXT_BIT_WEAR              = (1u << BS_MAT_EXT_WEAR),
    BS_MAT_EXT_BIT_WEATHERING        = (1u << BS_MAT_EXT_WEATHERING),
    BS_MAT_EXT_BIT_HEIGHT_SCALE      = (1u << BS_MAT_EXT_HEIGHT_SCALE),
};

typedef struct {
    uint32_t present_bits;
    uint32_t slots[BS_MAT_EXT_SLOTS];
    uint32_t medium_id;       // 1-based index into Medium3D side-table (0 = none)
    uint32_t matte_group;     // 0 = none, 1 = R, 2 = G, 3 = B (BLOODSHOT_AOV=matte)
    float triplanar_scale;    // tiles per world-space scene unit (0 = UV sampling)
    uint32_t weather_flags;   // BS_WEATHER_* bitmask (0 = inactive)
    float ao[4];              // rgb = ao_color, w = ao_strength
    float mottle[4];          // x = mottle, y = roughness_breakup, z = micro_bump, w = scale
    float top[4];             // rgb = top_color, w = top_amount
    float grime[4];           // rgb = grime_color, w = grime_amount
    float weather_params[4];  // x = ao_radius, y = top_roughness, z = grime_height, w = streak_amount
    float grime_base_y;       // world-space Y floor elevation for base grime
    float top_threshold;      // upward normal n.y threshold in [-1, 1]
    float streak_scale;       // vertical rain-streak spatial frequency multiplier
    uint32_t dielectric_priority; // 0..255 nested-dielectric priority (higher wins); bits 8..31 must be 0
    uint32_t weave_warp;      // MaskRef of the warp-on-top coverage (0 = not woven)
    uint32_t weft_finish;     // unorm8x4, low byte first: rgb = weft tint, a = weft roughness
    float weft_anisotropy;    // [0, 1] highlight stretch across weft yarns (along V)
    float specular_aa;        // [0, 1] share of filtered normal variance added to alpha^2 (0 = legacy)
    uint32_t sheer;           // unorm8x4: cover_warp, cover_weft, forward_g, forward_weight (0 = off)
    uint32_t fiber_tt;        // unorm8x4: tt_weight, tt_roughness, r_weight, reserved=0 (0 = off)
    uint32_t fiber_tint;      // unorm8x4: rgb = linear TT dye tint, a = reserved=0
    uint32_t diffuse_trans_color; // unorm8x4: rgb = linear tint, a = 1 when set (0 = use albedo)
} BsMatExt;

// Heterogeneous 3D solid medium record (mirrors `Medium3D` in `src/gpu/tex3d.blood`
// and `HeteroMedium` in `src/mac/shaders/pathtrace_texture_maps.metal.inc`).
// On the wire, `vol_slot` is a 1-based `Geometry3D.maps` index pointing to a
// `BS_MAP_VOL3D_BIT` record; the host resolves it to a 0-based `MapBank.volumes`
// slot before uploading to the GPU.
typedef struct {
    float center[3];
    float majorant;
    float half_extent[3];
    float sigma_s_scale;
    float sigma_a_base[3];
    float phase_g;
    float sigma_a_scale[3];
    float skin_frost;
    float emit_color[3];
    float emit_scale;
    uint32_t vol_slot;
    uint32_t max_steps;
    uint32_t max_scatters;
    uint32_t flags; // BS_MEDIUM_LIT | back-lobe weight and g (unorm8 each)
} BsMedium3D;

static inline bool bs_mask_ref_valid(uint32_t ref) {
    if (ref == 0u) return true;
    if ((ref & ~(uint32_t)BS_MASK_VALID_MASK) != 0u) return false;
    if ((ref & BS_MASK_TRIPLANAR_BIT) && (ref & BS_MASK_MESH_UV_BIT)) return false;
    const uint32_t idx = ref & BS_MASK_INDEX_MASK;
    const uint32_t wrap = (ref & BS_MASK_WRAP_MASK) >> BS_MASK_WRAP_SHIFT;
    return idx >= 1u && idx <= BS_MAP_MAX_COUNT && wrap < BS_MAP_BIND_MODES;
}

static inline bool bs_mat_ext_cloth_valid(const BsMatExt *e) {
    return (e->fiber_tt & BS_MAT_EXT_FIBER_TT_RESERVED_MASK) == 0u &&
           (e->fiber_tint & BS_MAT_EXT_FIBER_TINT_RESERVED_MASK) == 0u;
}

static inline bool bs_mat_ext_dt_color_valid(const BsMatExt *e) {
    return e->diffuse_trans_color == 0u || (e->diffuse_trans_color >> 24u) == 1u;
}

_Static_assert(BS_MASK_VALID_MASK == 0x007fffffu, "BS_MASK_VALID_MASK must cover bits 0..22");
_Static_assert(BS_MAT_EXT_SLOTS == 23, "BS_MAT_EXT_SLOTS must be 23");
_Static_assert(BS_MAT_EXT_WORDS == 60u, "BS_MAT_EXT_WORDS must be 60");
_Static_assert(sizeof(BsMatExt) == BS_MAT_EXT_WORDS * sizeof(uint32_t), "BsMatExt must be 240 bytes");
_Static_assert(sizeof(BsMatExt) % 16u == 0u, "BsMatExt must be 16-byte aligned");
_Static_assert(offsetof(BsMatExt, slots) == 4u, "BsMatExt.slots offset");
_Static_assert(offsetof(BsMatExt, medium_id) == 96u, "BsMatExt.medium_id offset");
_Static_assert(offsetof(BsMatExt, matte_group) == 100u, "BsMatExt.matte_group offset");
_Static_assert(offsetof(BsMatExt, triplanar_scale) == 104u, "BsMatExt.triplanar_scale offset");
_Static_assert(offsetof(BsMatExt, weather_flags) == 108u, "BsMatExt.weather_flags offset");
_Static_assert(offsetof(BsMatExt, ao) == 112u, "BsMatExt.ao offset");
_Static_assert(offsetof(BsMatExt, mottle) == 128u, "BsMatExt.mottle offset");
_Static_assert(offsetof(BsMatExt, top) == 144u, "BsMatExt.top offset");
_Static_assert(offsetof(BsMatExt, grime) == 160u, "BsMatExt.grime offset");
_Static_assert(offsetof(BsMatExt, weather_params) == 176u, "BsMatExt.weather_params offset");
_Static_assert(offsetof(BsMatExt, grime_base_y) == 192u, "BsMatExt.grime_base_y offset");
_Static_assert(offsetof(BsMatExt, top_threshold) == 196u, "BsMatExt.top_threshold offset");
_Static_assert(offsetof(BsMatExt, streak_scale) == 200u, "BsMatExt.streak_scale offset");
_Static_assert(offsetof(BsMatExt, dielectric_priority) == 204u, "BsMatExt.dielectric_priority offset");
_Static_assert(offsetof(BsMatExt, weave_warp) == 208u, "BsMatExt.weave_warp offset");
_Static_assert(offsetof(BsMatExt, weft_finish) == 212u, "BsMatExt.weft_finish offset");
_Static_assert(offsetof(BsMatExt, weft_anisotropy) == 216u, "BsMatExt.weft_anisotropy offset");
_Static_assert(offsetof(BsMatExt, specular_aa) == 220u, "BsMatExt.specular_aa offset");
_Static_assert(offsetof(BsMatExt, sheer) == 224u, "BsMatExt.sheer offset");
_Static_assert(offsetof(BsMatExt, fiber_tt) == 228u, "BsMatExt.fiber_tt offset");
_Static_assert(offsetof(BsMatExt, fiber_tint) == 232u, "BsMatExt.fiber_tint offset");
_Static_assert(offsetof(BsMatExt, diffuse_trans_color) == 236u, "BsMatExt.diffuse_trans_color offset");
_Static_assert(sizeof(BsMedium3D) == BS_MEDIUM_WORDS * sizeof(uint32_t), "BsMedium3D must be 96 bytes");
_Static_assert(sizeof(BsMedium3D) % 16u == 0u, "BsMedium3D must be 16-byte aligned");
_Static_assert(offsetof(BsMedium3D, vol_slot) == 80u, "BsMedium3D.vol_slot offset");
