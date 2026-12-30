// Shared Linux libpng helper: decode a PNG (1..16-bit, any color type, optional tRNS/gAMA/sRGB)
// from memory into associated linear-sRGB RGBA16F with EXIF orientation applied, without
// libpng's simplified-API 16-bit gamma-table truncation.
#ifndef BLOODSHOT_LINUX_PNG_LINEAR_H
#define BLOODSHOT_LINUX_PNG_LINEAR_H

#include "../gpu/color_transfer_abi.h"
#include "../mac/linear_exr.h"
#include <math.h>
#include <png.h>
#include <setjmp.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const uint8_t *data;
  size_t size;
  size_t pos;
} BsPngMemReader;

static void bs_png_mem_read(png_structp png, png_bytep out, size_t n) {
  BsPngMemReader *r = (BsPngMemReader *)png_get_io_ptr(png);
  if (!r || n > r->size - r->pos) png_error(png, "truncated PNG");
  memcpy(out, r->data + r->pos, n);
  r->pos += n;
}

static void bs_png_quiet_err(png_structp png, png_const_charp msg) {
  (void)msg;
  png_longjmp(png, 1);
}

static void bs_png_quiet_warn(png_structp png, png_const_charp msg) {
  (void)png;
  (void)msg;
}

static inline size_t bs_oriented_pixel_index(unsigned x, unsigned y, unsigned w,
                                             unsigned h, unsigned turn) {
  unsigned a = turn == 2 || turn == 3 || turn == 7 || turn == 8 ? w - 1 - x : x;
  unsigned b = turn == 3 || turn == 4 || turn == 6 || turn == 7 ? h - 1 - y : y;
  return turn < 5 ? (size_t)b * w + a : (size_t)a * h + b;
}

static inline float bs_png_to_linear(float v, bool use_srgb, float inv_gamma) {
  if (!(v > 0.0f)) return 0.0f;
  if (v >= 1.0f) return 1.0f;
  return use_srgb ? bs_srgb_to_lin(v) : powf(v, inv_gamma);
}

static BsHalf *bs_png_decode_linear_rgba16f(const uint8_t *data, size_t size,
                                            unsigned turn, uint64_t max_pixels,
                                            uint32_t *out_w, uint32_t *out_h) {
  if (!data || size < 8 || png_sig_cmp(data, 0, 8) || !turn || turn > 8)
    return NULL;
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL,
                                           bs_png_quiet_err, bs_png_quiet_warn);
  if (!png) return NULL;
  png_infop info = png_create_info_struct(png);
  if (!info) {
    png_destroy_read_struct(&png, NULL, NULL);
    return NULL;
  }
  // Pointers assigned after setjmp must survive libpng's error longjmp.
  uint8_t *volatile raw = NULL;
  png_bytep *volatile rows = NULL;
  BsPngMemReader reader = {data, size, 0};
  if (setjmp(png_jmpbuf(png))) {
    free(raw);
    free(rows);
    png_destroy_read_struct(&png, &info, NULL);
    return NULL;
  }
  png_set_read_fn(png, &reader, bs_png_mem_read);
  png_set_user_limits(png, 16384u, 16384u);
  png_read_info(png, info);
  png_uint_32 w = 0, h = 0;
  int depth = 0, color = 0, interlace = 0;
  png_get_IHDR(png, info, &w, &h, &depth, &color, &interlace, NULL, NULL);
  if (!w || !h || w > 16384u || h > 16384u || (uint64_t)w * h > max_pixels)
    png_error(png, "oversized PNG");

  int srgb_intent = 0;
  double file_gamma = 0.0;
  bool use_srgb = true;
  float inv_gamma = 1.0f;
  if (png_get_sRGB(png, info, &srgb_intent) == PNG_INFO_sRGB) {
    use_srgb = true;
  } else if (png_get_gAMA(png, info, &file_gamma) == PNG_INFO_gAMA &&
             file_gamma > 0.01 && file_gamma < 100.0) {
    // Treat ~1/2.2 (0.45455) as sRGB; honor other explicit gAMA chunks (e.g. 1.0 linear).
    if (fabs(file_gamma - 0.45455) > 0.001) {
      use_srgb = false;
      inv_gamma = (float)(1.0 / file_gamma);
    }
  }

  if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
  if (color == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(png);
  if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
  if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA)
    png_set_gray_to_rgb(png);
  png_set_filler(png, 0xffffu, PNG_FILLER_AFTER);
  (void)png_set_interlace_handling(png);
  png_read_update_info(png, info);

  const bool is16 = png_get_bit_depth(png, info) == 16;
  const size_t bpp = is16 ? 8u : 4u;
  const size_t row_bytes = (size_t)w * bpp;
  if (png_get_rowbytes(png, info) != row_bytes) png_error(png, "unexpected PNG row stride");
  raw = malloc(row_bytes * (size_t)h);
  rows = malloc((size_t)h * sizeof(png_bytep));
  if (!raw || !rows) png_error(png, "out of memory");
  for (png_uint_32 y = 0; y < h; y++) rows[y] = raw + (size_t)y * row_bytes;
  png_read_image(png, rows);
  png_read_end(png, NULL);
  free(rows);
  rows = NULL;

  png_destroy_read_struct(&png, &info, NULL);
  BsHalf *out = malloc((size_t)w * (size_t)h * 4u * sizeof(BsHalf));
  if (!out) { free(raw); return NULL; }
  const float scale = is16 ? (1.0f / 65535.0f) : (1.0f / 255.0f);
  for (unsigned y = 0; y < h; y++) {
    const uint8_t *row = raw + (size_t)y * row_bytes;
    for (unsigned x = 0; x < w; x++) {
      float r, g, b, a;
      if (is16) {
        const uint8_t *s = row + (size_t)x * 8u;
        r = (float)(((uint32_t)s[0] << 8) | s[1]) * scale;
        g = (float)(((uint32_t)s[2] << 8) | s[3]) * scale;
        b = (float)(((uint32_t)s[4] << 8) | s[5]) * scale;
        a = (float)(((uint32_t)s[6] << 8) | s[7]) * scale;
      } else {
        const uint8_t *s = row + (size_t)x * 4u;
        r = (float)s[0] * scale;
        g = (float)s[1] * scale;
        b = (float)s[2] * scale;
        a = (float)s[3] * scale;
      }
      BsHalf *d = out + bs_oriented_pixel_index(x, y, w, h, turn) * 4u;
      d[0] = bs_half_from_float(bs_png_to_linear(r, use_srgb, inv_gamma) * a);
      d[1] = bs_half_from_float(bs_png_to_linear(g, use_srgb, inv_gamma) * a);
      d[2] = bs_half_from_float(bs_png_to_linear(b, use_srgb, inv_gamma) * a);
      d[3] = bs_half_from_float(a);
    }
  }
  free(raw);
  *out_w = turn < 5 ? w : h;
  *out_h = turn < 5 ? h : w;
  return out;
}

#endif
