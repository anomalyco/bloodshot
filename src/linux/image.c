#define _GNU_SOURCE
#include "image.h"
#include "../mac/err_shared.h"
#include <cairo/cairo.h>
#include <libexif/exif-data.h>
#include <math.h>
#include <png.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static _Thread_local struct {
  uint8_t *data;
  uint64_t len, id;
} images[64];
static _Thread_local uint64_t next = 64;
static _Thread_local char error[BS_ERROR_CAP];

uint64_t bloodshot_media_last_error(uint8_t *p, uint64_t n) {
  if (!error[0])
    bs_err_set(error, sizeof error, "unsupported Linux media operation");
  uint64_t size = bs_err_copy(error, sizeof error, p, n);
  error[0] = 0;
  return size;
}
uint64_t bs_linux_error(const char *);

static void set_err(char *err, size_t cap, const char *msg) {
  if (err && cap)
    bs_err_set(err, cap, msg && msg[0] ? msg : "invalid, truncated or oversized PNG");
}

static uint64_t store_bytes(uint8_t *pixels, uint32_t w, uint32_t h,
                            uint64_t bpp, uint64_t *meta) {
  for (unsigned i = 0; i < 64; i++) {
    if (images[i].data)
      continue;
    images[i].data = pixels;
    images[i].len = bpp * (uint64_t)w * (uint64_t)h;
    images[i].id = next + i;
    next += 64;
    meta[0] = w;
    meta[1] = h;
    meta[2] = images[i].len;
    return images[i].id;
  }
  free(pixels);
  return bs_linux_error("image slot limit");
}

static unsigned orientation(const uint8_t *data, size_t size) {
  unsigned result = 1;
  if (size < 20 || png_sig_cmp(data, 0, 8))
    return 0;
  for (size_t pos = 8; pos <= size - 12;) {
    uint32_t n = png_get_uint_32(data + pos);
    if (n > size - pos - 12)
      return 0;
    const uint8_t *tag = data + pos + 4;
    if (!memcmp(tag, "IEND", 4))
      return n ? 0 : result;
    if (!memcmp(tag, "eXIf", 4) && n <= 65535) {
      // PNG eXIf starts at the TIFF header. libexif expects the APP1 prefix.
      uint8_t *block = malloc(n + 6);
      if (!block)
        return 0;
      memcpy(block, "Exif\0\0", 6);
      memcpy(block + 6, tag + 4, n);
      ExifData *ex = exif_data_new_from_data(block, n + 6);
      free(block);
      if (ex) {
        ExifEntry *e = exif_data_get_entry(ex, EXIF_TAG_ORIENTATION);
        if (e && e->data && e->size >= 2)
          result = exif_get_short(e->data, exif_data_get_byte_order(ex));
        exif_data_unref(ex);
      }
    }
    pos += (size_t)12 + n;
  }
  return 0;
}

typedef struct {
  const uint8_t *data;
  size_t size;
  size_t pos;
  char *err;
  size_t err_cap;
} PngMem;

typedef struct {
  uint8_t *raw;
  png_bytep *rows;
  uint32_t width, height;
  uint8_t out_channels, out_bit_depth;
  uint8_t src_bit_depth, src_color_type;
  bool has_srgb, has_gama;
  uint32_t gama_fixed;
} PngRaw;

static void png_mem_read(png_structp png, png_bytep dst, png_size_t n) {
  PngMem *m = png_get_io_ptr(png);
  if (!m || n > m->size - m->pos)
    png_error(png, "truncated PNG stream");
  memcpy(dst, m->data + m->pos, n);
  m->pos += n;
}

static void png_err_cb(png_structp png, png_const_charp msg) {
  PngMem *m = png_get_error_ptr(png);
  if (m)
    set_err(m->err, m->err_cap, msg);
  png_longjmp(png, 1);
}

static void png_warn_cb(png_structp png, png_const_charp msg) {
  (void)png;
  (void)msg;
}

// Keep all heap allocations in caller-owned `out` so nothing modified inside
// the setjmp frame is read after longjmp.
static bool png_decode_jmp(png_structp png, png_infop info, PngMem *mem,
                           unsigned want_channels, uint32_t max_dim,
                           uint64_t max_pixels, PngRaw *out) {
  if (setjmp(png_jmpbuf(png)))
    return false;

  png_set_user_limits(png, max_dim, max_dim);
  png_set_chunk_malloc_max(png, 64u * 1024u * 1024u);
  png_set_read_fn(png, mem, png_mem_read);
  png_read_info(png, info);

  png_uint_32 w = 0, h = 0;
  int bd = 0, ct = 0, interlace = 0;
  if (!png_get_IHDR(png, info, &w, &h, &bd, &ct, &interlace, NULL, NULL) ||
      !w || !h || w > max_dim || h > max_dim ||
      (uint64_t)w * (uint64_t)h > max_pixels) {
    set_err(mem->err, mem->err_cap, "invalid, truncated or oversized PNG");
    return false;
  }
  if (bd != 1 && bd != 2 && bd != 4 && bd != 8 && bd != 16) {
    set_err(mem->err, mem->err_cap, "unsupported PNG bit depth");
    return false;
  }

  int intent = 0;
  bool has_srgb = png_get_sRGB(png, info, &intent) == PNG_INFO_sRGB;
  png_fixed_point gf = 0;
  bool has_gama =
      png_get_gAMA_fixed(png, info, &gf) == PNG_INFO_gAMA && gf > 0;
  bool has_trns = png_get_valid(png, info, PNG_INFO_tRNS) != 0;
  bool src_gray_only = (ct == PNG_COLOR_TYPE_GRAY && !has_trns);

  unsigned out_ch = want_channels ? want_channels : (src_gray_only ? 1u : 4u);
  if (out_ch == 1u && !src_gray_only) {
    set_err(mem->err, mem->err_cap,
            "R16 PNG decode requires single-channel grayscale PNG without tRNS");
    return false;
  }

  // Structural transforms only: NEVER call png_set_gamma, png_set_alpha_mode,
  // png_set_strip_16, or png_set_scale_16 so stored code values and straight
  // alpha pass through untouched for both untagged and sRGB/gAMA-tagged PNGs.
  if (ct == PNG_COLOR_TYPE_PALETTE)
    png_set_palette_to_rgb(png);
  if (ct == PNG_COLOR_TYPE_GRAY && bd < 8)
    png_set_expand_gray_1_2_4_to_8(png);
  if (has_trns)
    png_set_tRNS_to_alpha(png);
  if (out_ch == 4u) {
    if (ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA)
      png_set_gray_to_rgb(png);
    if (!(ct & PNG_COLOR_MASK_ALPHA) && !has_trns)
      png_set_filler(png, 0xFFFFu, PNG_FILLER_AFTER);
  }
  unsigned out_bd = bd == 16 ? 16u : 8u;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  if (out_bd == 16u)
    png_set_swap(png);
#endif
  (void)png_set_interlace_handling(png);
  png_read_update_info(png, info);

  size_t sample_bytes = out_bd == 16u ? 2u : 1u;
  if ((size_t)w > SIZE_MAX / (out_ch * sample_bytes)) {
    set_err(mem->err, mem->err_cap, "oversized PNG row");
    return false;
  }
  size_t rowbytes = (size_t)w * out_ch * sample_bytes;
  if (rowbytes > SIZE_MAX / (size_t)h ||
      png_get_channels(png, info) != out_ch ||
      png_get_bit_depth(png, info) != out_bd ||
      png_get_rowbytes(png, info) != rowbytes) {
    set_err(mem->err, mem->err_cap, "unexpected decoded PNG layout");
    return false;
  }

  out->raw = malloc(rowbytes * (size_t)h);
  out->rows = malloc(sizeof(png_bytep) * (size_t)h);
  if (!out->raw || !out->rows) {
    set_err(mem->err, mem->err_cap, "out of memory decoding PNG");
    return false;
  }
  for (uint32_t y = 0; y < h; y++)
    out->rows[y] = out->raw + (size_t)y * rowbytes;

  png_read_image(png, out->rows);
  png_read_end(png, NULL);

  out->width = w;
  out->height = h;
  out->out_channels = (uint8_t)out_ch;
  out->out_bit_depth = (uint8_t)out_bd;
  out->src_bit_depth = (uint8_t)bd;
  out->src_color_type = (uint8_t)ct;
  out->has_srgb = has_srgb;
  out->has_gama = has_gama;
  out->gama_fixed = has_gama ? (uint32_t)gf : 0u;
  return true;
}

static bool png_decode_raw(const uint8_t *data, size_t size,
                           unsigned want_channels, uint32_t max_dim,
                           uint64_t max_pixels, PngRaw *out, char *err,
                           size_t err_cap) {
  *out = (PngRaw){0};
  if (err && err_cap)
    err[0] = 0;
  if (!data || size < 8 || png_sig_cmp(data, 0, 8) || !max_dim || !max_pixels ||
      (want_channels != 0u && want_channels != 1u && want_channels != 4u)) {
    set_err(err, err_cap, "invalid, truncated or oversized PNG");
    return false;
  }
  PngMem mem = {.data = data, .size = size, .pos = 0, .err = err, .err_cap = err_cap};
  png_structp png =
      png_create_read_struct(PNG_LIBPNG_VER_STRING, &mem, png_err_cb, png_warn_cb);
  if (!png) {
    set_err(err, err_cap, "cannot initialize libpng reader");
    return false;
  }
  png_infop info = png_create_info_struct(png);
  if (!info) {
    png_destroy_read_struct(&png, NULL, NULL);
    set_err(err, err_cap, "cannot initialize libpng info");
    return false;
  }
  bool ok = png_decode_jmp(png, info, &mem, want_channels, max_dim, max_pixels, out);
  png_destroy_read_struct(&png, &info, NULL);
  free(out->rows);
  out->rows = NULL;
  if (!ok) {
    free(out->raw);
    *out = (PngRaw){0};
    if (err && err_cap && !err[0])
      set_err(err, err_cap, "invalid, truncated or oversized PNG");
  }
  return ok;
}

bool bs_png_decode_u16(const uint8_t *data, size_t size, unsigned want_channels,
                       uint32_t max_dim, uint64_t max_pixels, BsPng16 *out,
                       char *err, size_t err_cap) {
  if (!out) {
    set_err(err, err_cap, "null PNG16 output");
    return false;
  }
  *out = (BsPng16){0};
  PngRaw raw;
  if (!png_decode_raw(data, size, want_channels, max_dim, max_pixels, &raw, err,
                      err_cap))
    return false;
  uint16_t *pixels = NULL;
  if (raw.out_bit_depth == 16u) {
    pixels = (uint16_t *)raw.raw;
  } else {
    size_t samples = (size_t)raw.width * (size_t)raw.height * raw.out_channels;
    pixels = samples <= SIZE_MAX / sizeof(uint16_t)
                 ? malloc(samples * sizeof(uint16_t))
                 : NULL;
    if (!pixels) {
      free(raw.raw);
      set_err(err, err_cap, "out of memory expanding PNG to 16-bit");
      return false;
    }
    for (size_t i = 0; i < samples; i++)
      pixels[i] = (uint16_t)((uint32_t)raw.raw[i] * 257u);
    free(raw.raw);
  }
  *out = (BsPng16){
      .pixels = pixels,
      .width = raw.width,
      .height = raw.height,
      .channels = raw.out_channels,
      .src_bit_depth = raw.src_bit_depth,
      .src_color_type = raw.src_color_type,
      .has_srgb = raw.has_srgb,
      .has_gama = raw.has_gama,
      .gama_fixed = raw.gama_fixed,
  };
  return true;
}

bool bs_png_decode_rgba8_raw(const uint8_t *data, size_t size,
                             uint32_t max_dim, uint64_t max_pixels,
                             uint8_t **out_rgba, uint32_t *out_w,
                             uint32_t *out_h, char *err, size_t err_cap) {
  if (!out_rgba || !out_w || !out_h) {
    set_err(err, err_cap, "null PNG RGBA8 output");
    return false;
  }
  *out_rgba = NULL;
  *out_w = *out_h = 0;
  PngRaw raw;
  if (!png_decode_raw(data, size, 4u, max_dim, max_pixels, &raw, err, err_cap))
    return false;
  uint8_t *pixels = NULL;
  if (raw.out_bit_depth == 8u) {
    pixels = raw.raw;
  } else {
    size_t samples = (size_t)raw.width * (size_t)raw.height * 4u;
    pixels = malloc(samples);
    if (!pixels) {
      free(raw.raw);
      set_err(err, err_cap, "out of memory converting PNG16 to RGBA8");
      return false;
    }
    const uint16_t *src = (const uint16_t *)raw.raw;
    for (size_t i = 0; i < samples; i++)
      pixels[i] = bs_png_u16_to_u8(src[i]);
    free(raw.raw);
  }
  *out_rgba = pixels;
  *out_w = raw.width;
  *out_h = raw.height;
  return true;
}

static bool rotate_pixels(uint8_t **pixels, uint32_t *w_io, uint32_t *h_io,
                          size_t bpp, unsigned turn) {
  if (turn == 1u)
    return true;
  uint32_t w = *w_io, h = *h_io;
  size_t count = (size_t)w * (size_t)h;
  if (count > SIZE_MAX / bpp)
    return false;
  uint8_t *rot = malloc(count * bpp);
  if (!rot)
    return false;
  const uint8_t *src = *pixels;
  for (uint32_t y = 0; y < h; y++) {
    for (uint32_t x = 0; x < w; x++) {
      uint32_t a =
          (turn == 2 || turn == 3 || turn == 7 || turn == 8) ? w - 1 - x : x;
      uint32_t b =
          (turn == 3 || turn == 4 || turn == 6 || turn == 7) ? h - 1 - y : y;
      size_t dst_i = turn < 5 ? (size_t)b * w + a : (size_t)a * h + b;
      size_t src_i = (size_t)y * w + x;
      memcpy(rot + bpp * dst_i, src + bpp * src_i, bpp);
    }
  }
  free(*pixels);
  *pixels = rot;
  if (turn >= 5u) {
    *w_io = h;
    *h_io = w;
  }
  return true;
}

static uint8_t *read_png_file(const char *name, size_t *out_size,
                              unsigned *out_turn, char *err, size_t err_cap) {
  *out_size = 0;
  *out_turn = 0;
  FILE *file = fopen(name, "rb");
  if (!file) {
    set_err(err, err_cap, "cannot open image");
    return NULL;
  }
  struct stat st;
  if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      st.st_size > 128 * 1024 * 1024) {
    fclose(file);
    set_err(err, err_cap, "expected a regular image up to 128 MiB");
    return NULL;
  }
  size_t size = (size_t)st.st_size;
  uint8_t *data = malloc(size);
  unsigned turn =
      data && fread(data, 1, size, file) == size ? orientation(data, size) : 0;
  fclose(file);
  if (!turn || turn > 8) {
    free(data);
    set_err(err, err_cap, "invalid, truncated or oversized PNG");
    return NULL;
  }
  *out_size = size;
  *out_turn = turn;
  return data;
}

bool bs_png_load_u16_file(const char *path, unsigned want_channels,
                          BsPng16 *out, char *err, size_t err_cap) {
  if (!out) {
    set_err(err, err_cap, "null PNG16 output");
    return false;
  }
  *out = (BsPng16){0};
  if (!path || !path[0]) {
    set_err(err, err_cap, "empty image path");
    return false;
  }
  size_t size = 0;
  unsigned turn = 0;
  uint8_t *data = read_png_file(path, &size, &turn, err, err_cap);
  if (!data)
    return false;
  bool ok = bs_png_decode_u16(data, size, want_channels, BS_IMAGE_MAX_DIM,
                              BS_IMAGE_MAX_PIXELS, out, err, err_cap);
  free(data);
  if (!ok)
    return false;
  uint8_t *bytes = (uint8_t *)out->pixels;
  if (!rotate_pixels(&bytes, &out->width, &out->height,
                     (size_t)out->channels * sizeof(uint16_t), turn)) {
    free(out->pixels);
    *out = (BsPng16){0};
    set_err(err, err_cap, "out of memory rotating PNG16");
    return false;
  }
  out->pixels = (uint16_t *)bytes;
  return true;
}

static inline double srgb_to_linear_f64(double c) {
  return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

bool bs_png16_to_f16_linear(const BsPng16 *in, bool is_srgb_color,
                            BsHalf *out, size_t out_samples) {
  if (!in || !in->pixels || !out || !in->width || !in->height ||
      (in->channels != 1u && in->channels != 4u))
    return false;
  if (is_srgb_color && in->channels == 1u)
    return false;
  size_t count = (size_t)in->width * (size_t)in->height;
  if (count > SIZE_MAX / in->channels || out_samples < count * in->channels)
    return false;
  if (!is_srgb_color) {
    size_t total = count * in->channels;
    for (size_t i = 0; i < total; i++)
      out[i] = bs_half_from_double((double)in->pixels[i] / 65535.0);
    return true;
  }
  for (size_t i = 0; i < count; i++) {
    const uint16_t *s = in->pixels + 4u * i;
    BsHalf *d = out + 4u * i;
    d[0] = bs_half_from_double(srgb_to_linear_f64((double)s[0] / 65535.0));
    d[1] = bs_half_from_double(srgb_to_linear_f64((double)s[1] / 65535.0));
    d[2] = bs_half_from_double(srgb_to_linear_f64((double)s[2] / 65535.0));
    d[3] = bs_half_from_double((double)s[3] / 65535.0);
  }
  return true;
}

uint64_t bloodshot_image_open_slice(const uint8_t *path, uint64_t len,
                                       uint64_t *meta, uint64_t cap) {
  if (!path || !len || len >= 4096 || memchr(path, 0, len) || !meta || cap < 3)
    return 0;
  char name[4096];
  memcpy(name, path, len);
  name[len] = 0;
  size_t size = 0;
  unsigned turn = 0;
  uint8_t *data = read_png_file(name, &size, &turn, error, sizeof error);
  if (!data)
    return 0;
  uint8_t *pixels = NULL;
  uint32_t w = 0, h = 0;
  bool ok = bs_png_decode_rgba8_raw(data, size, BS_IMAGE_MAX_DIM,
                                    BS_IMAGE_MAX_PIXELS, &pixels, &w, &h,
                                    error, sizeof error);
  free(data);
  if (!ok)
    return 0;
  if (!rotate_pixels(&pixels, &w, &h, 4u, turn)) {
    free(pixels);
    return bs_linux_error("out of memory rotating PNG");
  }
  return store_bytes(pixels, w, h, 4ull, meta);
}

uint64_t bloodshot_image_open16_slice(const uint8_t *path, uint64_t len,
                                         uint32_t want_channels,
                                         uint64_t *meta, uint64_t cap) {
  if (!path || !len || len >= 4096 || memchr(path, 0, len) || !meta || cap < 4)
    return 0;
  char name[4096];
  memcpy(name, path, len);
  name[len] = 0;
  BsPng16 im = {0};
  if (!bs_png_load_u16_file(name, want_channels, &im, error, sizeof error))
    return 0;
  uint64_t id = store_bytes((uint8_t *)im.pixels, im.width, im.height,
                            2ull * (uint64_t)im.channels, meta);
  if (!id)
    return 0;
  meta[3] = im.channels;
  if (cap >= 5)
    meta[4] = im.src_bit_depth;
  if (cap >= 6)
    meta[5] = (im.has_srgb ? 1ull : 0ull) | (im.has_gama ? 2ull : 0ull) |
              (bs_png16_is_explicit_linear(&im) ? 4ull : 0ull);
  return id;
}

// Linux font and drawn equivalents, not system SF symbol artwork. Keep the
// tint straight; the UI sampler handles conversion and premultiplication.
uint64_t bloodshot_sfsymbol_open_slice(const uint8_t *name, uint64_t len,
                                          const float *p, uint64_t n,
                                          uint64_t *meta, uint64_t cap) {
  if (!name || !len || !p || n < 7 || !meta || cap < 3)
    return bs_linux_error("invalid SF Symbol name, parameter or metadata slice");
  const char *glyph = len == 9 && !memcmp(name, "checkmark", 9)   ? "✓"
                      : len == 9 && !memcmp(name, "bolt.fill", 9) ? "ϟ"
                      : len == 9 && !memcmp(name, "star.fill", 9) ? "★"
                                                                  : NULL;
  bool drop = len == 9 && !memcmp(name, "drop.fill", 9);
  if (!glyph && !drop)
    return bs_linux_error("symbol has no Linux equivalent");
  for (int i = 0; i < 7; i++)
    if (!isfinite(p[i]))
      return bs_linux_error("non-finite SF Symbol parameter");
  int side = lroundf(fminf(512, fmaxf(4, p[0])) * fminf(8, fmaxf(1, p[2])));
  cairo_surface_t *surface =
      cairo_image_surface_create(CAIRO_FORMAT_A8, side, side);
  cairo_t *c = cairo_create(surface);
  if (drop) {
    cairo_save(c);
    cairo_scale(c, side, side);
    cairo_move_to(c, .5, .08);
    cairo_curve_to(c, .43, .25, .176, .428, .176, .617);
    cairo_curve_to(c, .176, 1.025, .824, 1.025, .824, .617);
    cairo_curve_to(c, .824, .428, .57, .25, .5, .08);
    cairo_close_path(c);
    cairo_restore(c);
  } else {
    cairo_select_font_face(c, "DejaVu Sans", CAIRO_FONT_SLANT_NORMAL,
                           CAIRO_FONT_WEIGHT_NORMAL);
    cairo_set_font_size(c, side * .96);
    cairo_text_extents_t box;
    cairo_text_extents(c, glyph, &box);
    cairo_move_to(c, (side - box.width) / 2 - box.x_bearing,
                  (side - box.height) / 2 - box.y_bearing);
    cairo_text_path(c, glyph);
  }
  cairo_set_source_rgba(c, 1, 1, 1, 1);
  cairo_fill_preserve(c);
  cairo_set_line_join(c, CAIRO_LINE_JOIN_ROUND);
  cairo_set_line_width(c, side * .014 * fminf(8, fmaxf(0, p[1])));
  cairo_stroke(c);
  cairo_surface_flush(surface);
  const uint8_t *alpha = cairo_image_surface_get_data(surface);
  int stride = cairo_image_surface_get_stride(surface);
  bool cairo_ok = cairo_status(c) == CAIRO_STATUS_SUCCESS &&
                  cairo_surface_status(surface) == CAIRO_STATUS_SUCCESS &&
                  alpha && stride >= side;
  uint8_t *pixels =
      cairo_ok ? malloc(4ull * (size_t)side * (size_t)side) : NULL;
  if (pixels) {
    uint8_t tint[4];
    for (int i = 0; i < 4; i++)
      tint[i] = lroundf(255 * fminf(1, fmaxf(0, p[i + 3])));
    for (int y = 0; y < side; y++)
      for (int x = 0; x < side; x++) {
        uint8_t *q = pixels + 4 * (y * side + x);
        memcpy(q, tint, 3);
        q[3] = (alpha[y * stride + x] * tint[3] + 127) / 255;
      }
  }
  cairo_destroy(c);
  cairo_surface_destroy(surface);
  if (!pixels)
    return bs_linux_error(cairo_ok ? "out of memory rasterising SF Symbol"
                                   : "cannot rasterise SF Symbol");
  return store_bytes(pixels, (uint32_t)side, (uint32_t)side, 4ull, meta);
}
uint64_t bloodshot_image_copy_slice(uint64_t id, uint8_t *out,
                                       uint64_t cap) {
  unsigned i = id % 64;
  if (!id || !out || images[i].id != id)
    return 0;
  size_t n = cap < images[i].len ? cap : images[i].len;
  memcpy(out, images[i].data, n);
  return n;
}
void bloodshot_image_close(uint64_t id) {
  unsigned i = id % 64;
  if (images[i].id == id) {
    free(images[i].data);
    images[i].data = NULL;
    images[i].id = 0;
  }
}
uint64_t bs_linux_error(const char *s) {
  bs_err_set(error, sizeof error, s);
  return 0;
}
