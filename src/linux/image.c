#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include <png.h>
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
#include <cairo/cairo.h>
#include <libexif/exif-data.h>
#include <math.h>

static uint64_t store(uint8_t *pixels, uint32_t w, uint32_t h, uint64_t *meta) {
  for (unsigned i = 0; i < 64; i++) {
    if (images[i].data)
      continue;
    images[i].data = pixels;
    images[i].len = 4ull * w * h;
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
uint64_t bloodshot_image_open_slice(const uint8_t *path, uint64_t len,
                                       uint64_t *meta, uint64_t cap) {
  if (!path || !len || len >= 4096 || memchr(path, 0, len) || !meta || cap < 3)
    return 0;
  char name[4096];
  memcpy(name, path, len);
  name[len] = 0;
  FILE *file = fopen(name, "rb");
  if (!file)
    return bs_linux_error("cannot open image");
  struct stat st;
  if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      st.st_size > 128 * 1024 * 1024) {
    fclose(file);
    return bs_linux_error("expected a regular image up to 128 MiB");
  }
  size_t size = st.st_size;
  uint8_t *data = malloc(size);
  unsigned turn =
      data && fread(data, 1, size, file) == size ? orientation(data, size) : 0;
  fclose(file);
  png_image im = {.version = PNG_IMAGE_VERSION};
  uint8_t *pixels = NULL, *rot = NULL;
  if (!turn || turn > 8 || !png_image_begin_read_from_memory(&im, data, size))
    goto bad;
  im.format = PNG_FORMAT_RGBA;
  // Treat untagged 16-bit PNGs (no sRGB/gAMA chunk) as sRGB, matching macOS
  // ImageIO and Windows WIC; explicit sRGB and gAMA chunks stay respected.
  im.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;
  unsigned w = im.width, h = im.height;
  if (!w || !h || (uint64_t)w * h > 33554432)
    goto bad;
  pixels = malloc(4ull * w * h);
  if (!pixels || !png_image_finish_read(&im, NULL, pixels, 0, NULL))
    goto bad;
  if (turn != 1) {
    rot = malloc(4ull * w * h);
    if (!rot)
      goto bad;
    for (unsigned y = 0; y < h; y++)
      for (unsigned x = 0; x < w; x++) {
        unsigned a =
            turn == 2 || turn == 3 || turn == 7 || turn == 8 ? w - 1 - x : x;
        unsigned b =
            turn == 3 || turn == 4 || turn == 6 || turn == 7 ? h - 1 - y : y;
        size_t i = turn < 5 ? b * w + a : a * h + b;
        memcpy(rot + 4 * i, pixels + 4 * (y * w + x), 4);
      }
    free(pixels);
    pixels = rot;
  }
  free(data);
  png_image_free(&im);
  return store(pixels, turn < 5 ? w : h, turn < 5 ? h : w, meta);
bad:
  bs_err_set(error, sizeof error,
             im.message[0] ? im.message
                           : "invalid, truncated or oversized PNG");
  free(data);
  free(pixels);
  png_image_free(&im);
  return 0;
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
  return store(pixels, side, side, meta);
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
