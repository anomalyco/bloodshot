// Raw, gamma-free PNG decoding helpers for Linux media and Scene3D maps.
// Unlike libpng's simplified PNG_FORMAT_RGBA / PNG_FORMAT_LINEAR_RGB_ALPHA API
// (which gamma-encodes untagged 16-bit PNGs on 16->8 and premultiplies or
// linearizes sRGB-tagged 16-bit PNGs on 16-bit output), these helpers preserve
// exact stored code values and straight alpha without applying any transfer
// function. Callers apply sRGB decoding strictly on colour-role surfaces.
#pragma once

#include "../mac/linear_exr.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
  BS_IMAGE_MAX_DIM = 65536u,
  BS_IMAGE_MAX_PIXELS = 33554432u,
  BS_PNG_GAMA_LINEAR_FIXED = 100000u,
};

typedef struct {
  uint16_t *pixels;      // host-endian, tightly packed, straight alpha; caller frees
  uint32_t width;
  uint32_t height;
  uint8_t channels;      // 1 = R16, 4 = RGBA16
  uint8_t src_bit_depth; // original IHDR bit depth (1, 2, 4, 8, or 16)
  uint8_t src_color_type;
  bool has_srgb;
  bool has_gama;
  uint32_t gama_fixed;   // PNG gAMA * 100000 when has_gama is true
} BsPng16;

// Exact nearest-integer scaling of [0, 65535] -> [0, 255] (65535 = 255 * 257;
// 257 is odd so there are no half-way ties). Never applies gamma.
static inline uint8_t bs_png_u16_to_u8(uint16_t v) {
  return (uint8_t)(((uint32_t)v + 128u) / 257u);
}

static inline bool bs_png16_is_explicit_linear(const BsPng16 *im) {
  return im && !im->has_srgb && im->has_gama &&
         im->gama_fixed == BS_PNG_GAMA_LINEAR_FIXED;
}

#pragma GCC visibility push(hidden)
// Decode a PNG from memory into host-endian R16 (channels=1) or RGBA16
// (channels=4) without dropping the lower 8 bits and without any gamma or
// premultiplication transform. want_channels: 0 = auto (1 for opaque gray,
// else 4), 1 = R16 (fails closed on non-gray or tRNS), 4 = RGBA16.
// Sources with bit_depth <= 8 expand losslessly to 16-bit via v * 257.
bool bs_png_decode_u16(const uint8_t *data, size_t size, unsigned want_channels,
                       uint32_t max_dim, uint64_t max_pixels, BsPng16 *out,
                       char *err, size_t err_cap);

// Decode a PNG from memory into straight-alpha RGBA8 preserving raw stored
// code values (no gamma conversion). 16-bit channels scale via bs_png_u16_to_u8.
bool bs_png_decode_rgba8_raw(const uint8_t *data, size_t size,
                             uint32_t max_dim, uint64_t max_pixels,
                             uint8_t **out_rgba, uint32_t *out_w,
                             uint32_t *out_h, char *err, size_t err_cap);

// Read a regular PNG file (<= 128 MiB), decode into R16/RGBA16, and apply any
// PNG eXIf orientation tag (1..8) while retaining all 16 bits per channel.
bool bs_png_load_u16_file(const char *path, unsigned want_channels,
                          BsPng16 *out, char *err, size_t err_cap);

// Convert a decoded R16/RGBA16 buffer into IEEE-754 binary16 (BsHalf) linear
// [0, 1] values. When is_srgb_color is true, IEC 61966-2-1 sRGB->linear is
// applied strictly to RGB (never alpha); passing is_srgb_color=true for R16
// fails closed so single-channel data passes cannot be gamma-decoded.
// Note: binary16 has an 11-bit significand; keep BsPng16 for lossless u16 data.
bool bs_png16_to_f16_linear(const BsPng16 *in, bool is_srgb_color,
                            BsHalf *out, size_t out_samples);
#pragma GCC visibility pop

// Linux-only FFI companion to bloodshot_image_open_slice preserving full
// 16-bit R16/RGBA16 samples (read out via bloodshot_image_copy_slice and
// released via bloodshot_image_close). Requires cap >= 4:
//   meta[0]=width, meta[1]=height, meta[2]=byte_len, meta[3]=channels (1|4),
//   meta[4]=src_bit_depth (if cap>=5),
//   meta[5]=flags: bit0=has_srgb, bit1=has_gama, bit2=explicit_linear_gama (if cap>=6).
uint64_t bloodshot_image_open16_slice(const uint8_t *path, uint64_t len,
                                      uint32_t want_channels,
                                      uint64_t *meta, uint64_t cap);
