// Single C/Obj-C layout contract for `Geometry3D.maps` bank caps, width-word
// format flags, and packed `Map3D.binding()` floats.
//
// Shared by src/linux/trace/maps.c (CPU/WGSL) and src/mac/pathtrace_texture_mac.m
// (MetalRT), mirroring `MAP_*` in src/gpu/mesh3d.blood (checked by
// tools/layouts/constants.blood).
#pragma once

#include <stdint.h>

// Bank capacity, per-axis side cap, and per-map texel caps.
// RGBA8 and RG16 slope store 1 word/texel; RGBA16 normal and RGBA16F HDR
// ("wide") store 2 words/texel, so both texel caps bound a map to 256 MiB.
enum {
    BS_MAP_MAX_COUNT = 2048u,
    BS_MAP_MAX_DIM = 16384u,
    BS_MAP_MAX_TEXELS = 67108864u,
    BS_MAP_MAX_WIDE_TEXELS = 33554432u,
};

// Width-word (`record[0]`) valid width bits (0..15) and format flag bits.
// Flags are mutually exclusive; width 0 (with all flag bits 0) tags an encoded
// PNG/JPEG view whose byte length is stored in `record[1]`.
// Callers must strip `BS_MAP_FLAGS_MASK` (`raw & ~(uint32_t)BS_MAP_FLAGS_MASK`)
// before testing `w > BS_MAP_MAX_DIM` so reserved bits 21..31 are rejected
// rather than silently masked off.
// For `BS_MAP_VOL3D_BIT`, `record[0]` stores `nx | BS_MAP_VOL3D_BIT` and
// `record[1]` packs `ny` (bits 0..15), `nz` (bits 16..30), and `BS_VOL3D_F16_BIT`
// (bit 31: 0 = RGBA8Unorm, 1 = RGBA16Float).
enum {
    BS_MAP_SLOPE_BIT = (1u << 16),
    BS_MAP_NORM16_BIT = (1u << 17),
    BS_MAP_HDR16_BIT = (1u << 18),
    BS_MAP_R16_BIT = (1u << 19),
    BS_MAP_VOL3D_BIT = (1u << 20),
    BS_MAP_WIDTH_MASK = (BS_MAP_SLOPE_BIT - 1u),
    BS_MAP_FLAGS_MASK = (BS_MAP_SLOPE_BIT | BS_MAP_NORM16_BIT | BS_MAP_HDR16_BIT | BS_MAP_R16_BIT | BS_MAP_VOL3D_BIT),
    BS_MAP_WIDE_FLAGS = (BS_MAP_NORM16_BIT | BS_MAP_HDR16_BIT),
};

// 3D volume texture caps and `record[1]` packing for `BS_MAP_VOL3D_BIT`.
// Total voxels still obey `BS_MAP_MAX_TEXELS` (RGBA8) / `BS_MAP_MAX_WIDE_TEXELS`
// (RGBA16F), preserving the 256 MiB per-record byte cap.
enum {
    BS_VOL3D_MAX_COUNT = 64u,
    BS_VOL3D_MAX_DIM = 512u,
    BS_VOL3D_HEIGHT_MASK = 0xffffu,
    BS_VOL3D_DEPTH_SHIFT = 16u,
    BS_VOL3D_DEPTH_MASK = 0x7fffu,
    BS_VOL3D_F16_BIT = (1u << 31),
};

// Packed `Map3D.binding()` encoding stored in material f32 slots:
//   binding = (float)(index + (address_mode << BS_MAP_BIND_SHIFT))
// where `index` is 1-based (`1..BS_MAP_MAX_COUNT`) and `address_mode` is
// `0..BS_MAP_BIND_MODES - 1` (3x3 repeat / clamp / mirror wrap modes).
// Zero means unbound.
enum {
    BS_MAP_BIND_SHIFT = 12u,
    BS_MAP_BIND_MASK = ((1u << BS_MAP_BIND_SHIFT) - 1u),
    BS_MAP_BIND_MODES = 9u,
    BS_MAP_BIND_MAX = (BS_MAP_BIND_MODES * (1u << BS_MAP_BIND_SHIFT)),
};

_Static_assert(BS_MAP_MAX_COUNT == 2048u, "BS_MAP_MAX_COUNT must be 2048");
_Static_assert(BS_MAP_MAX_DIM == 16384u, "BS_MAP_MAX_DIM must be 16384");
_Static_assert((uint64_t)BS_MAP_MAX_TEXELS == UINT64_C(67108864),
               "BS_MAP_MAX_TEXELS must be 67108864");
_Static_assert((uint64_t)BS_MAP_MAX_WIDE_TEXELS == UINT64_C(33554432),
               "BS_MAP_MAX_WIDE_TEXELS must be 33554432");
_Static_assert((uint64_t)BS_MAP_MAX_WIDE_TEXELS <= (uint64_t)BS_MAP_MAX_TEXELS,
               "BS_MAP_MAX_WIDE_TEXELS must not exceed BS_MAP_MAX_TEXELS");
_Static_assert((uint64_t)BS_MAP_MAX_TEXELS * 4u == (uint64_t)BS_MAP_MAX_WIDE_TEXELS * 8u,
               "standard and wide texel caps must share the same byte budget");
_Static_assert(BS_MAP_WIDTH_MASK == 0xffffu, "BS_MAP_WIDTH_MASK must cover bits 0..15");
_Static_assert(BS_MAP_MAX_DIM <= BS_MAP_WIDTH_MASK,
               "BS_MAP_MAX_DIM must fit inside BS_MAP_WIDTH_MASK");
_Static_assert(BS_MAP_SLOPE_BIT == 0x10000u, "BS_MAP_SLOPE_BIT must be bit 16");
_Static_assert(BS_MAP_NORM16_BIT == 0x20000u, "BS_MAP_NORM16_BIT must be bit 17");
_Static_assert(BS_MAP_HDR16_BIT == 0x40000u, "BS_MAP_HDR16_BIT must be bit 18");
_Static_assert(BS_MAP_R16_BIT == 0x80000u, "BS_MAP_R16_BIT must be bit 19");
_Static_assert(BS_MAP_VOL3D_BIT == 0x100000u, "BS_MAP_VOL3D_BIT must be bit 20");
_Static_assert(BS_MAP_FLAGS_MASK == 0x1f0000u, "BS_MAP_FLAGS_MASK must cover bits 16..20");
_Static_assert(BS_MAP_WIDE_FLAGS == 0x60000u, "BS_MAP_WIDE_FLAGS must cover bits 17..18");
_Static_assert((BS_MAP_SLOPE_BIT & BS_MAP_NORM16_BIT) == 0u &&
               (BS_MAP_SLOPE_BIT & BS_MAP_HDR16_BIT) == 0u &&
               (BS_MAP_SLOPE_BIT & BS_MAP_R16_BIT) == 0u &&
               (BS_MAP_SLOPE_BIT & BS_MAP_VOL3D_BIT) == 0u &&
               (BS_MAP_NORM16_BIT & BS_MAP_HDR16_BIT) == 0u &&
               (BS_MAP_NORM16_BIT & BS_MAP_R16_BIT) == 0u &&
               (BS_MAP_NORM16_BIT & BS_MAP_VOL3D_BIT) == 0u &&
               (BS_MAP_HDR16_BIT & BS_MAP_R16_BIT) == 0u &&
               (BS_MAP_HDR16_BIT & BS_MAP_VOL3D_BIT) == 0u &&
               (BS_MAP_R16_BIT & BS_MAP_VOL3D_BIT) == 0u,
               "map width-word flag bits must be pairwise disjoint");
_Static_assert(BS_VOL3D_MAX_DIM <= BS_VOL3D_HEIGHT_MASK &&
               BS_VOL3D_MAX_DIM <= BS_VOL3D_DEPTH_MASK,
               "BS_VOL3D_MAX_DIM must fit in packed record[1] fields");
_Static_assert((BS_MAP_WIDTH_MASK & BS_MAP_FLAGS_MASK) == 0u,
               "map width mask and flag mask must be disjoint");
_Static_assert(BS_MAP_BIND_SHIFT == 12u, "BS_MAP_BIND_SHIFT must be 12");
_Static_assert(BS_MAP_BIND_MASK == 4095u, "BS_MAP_BIND_MASK must be 4095");
_Static_assert(BS_MAP_BIND_MODES == 9u, "BS_MAP_BIND_MODES must be 9");
_Static_assert(BS_MAP_BIND_MAX == 36864u, "BS_MAP_BIND_MAX must be 36864");
_Static_assert(BS_MAP_MAX_COUNT <= BS_MAP_BIND_MASK,
               "BS_MAP_MAX_COUNT must fit in the 1-based binding index field");
_Static_assert(BS_MAP_BIND_MAX <= (1u << 24),
               "all packed map bindings must be exact in IEEE-754 float");
_Static_assert((uint64_t)BS_MAP_MAX_DIM * (uint64_t)BS_MAP_MAX_DIM <= UINT32_MAX,
               "max dimension product must fit in uint32_t");
