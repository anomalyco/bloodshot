// Stored-deflate (uncompressed) 8-bit straight-alpha RGBA PNG writer for Windows.
// Avoids a zlib dependency when saving resolved stills; static helpers only.
#pragma once
#ifdef _WIN32
#include "../gpu/color_transfer_abi.h"
#include "media_shared.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t win_crc(const uint8_t *p, size_t n, uint32_t crc) {
  crc = ~crc;
  while (n--) {
    crc ^= *p++;
    for (unsigned k = 0; k < 8; k++)
      crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
  }
  return ~crc;
}
static uint32_t win_adler(const uint8_t *p, size_t n, uint32_t sum) {
  uint32_t a = sum & 0xFFFFu, b = sum >> 16;
  while (n--) {
    a = (a + *p++) % 65521u;
    b = (b + a) % 65521u;
  }
  return (b << 16) | a;
}
static bool win_put(FILE *f, const void *p, size_t n) {
  return !n || fwrite(p, 1, n, f) == n;
}
static bool win_be32(FILE *f, uint32_t v) {
  uint8_t b[4] = {v >> 24, v >> 16, v >> 8, v};
  return win_put(f, b, 4);
}
static bool win_chunk(FILE *f, const char *type, const uint8_t *data,
                      uint32_t n) {
  uint32_t crc = win_crc((const uint8_t *)type, 4, 0);
  if (n)
    crc = win_crc(data, n, crc);
  return win_be32(f, n) && win_put(f, type, 4) && win_put(f, data, n) &&
         win_be32(f, crc);
}
// The resolved BGRA8UnormSrgb canvas stores sRGB(linear * alpha). Undo the
// transfer before dividing by alpha, clamp to [0, 1], and re-encode straight
// sRGB (matching src/mac/avwriter_mac.m and src/host/capture/capture_png.blood).
static uint8_t win_unpremul_u8(uint8_t c, uint8_t a) {
  if (a == 255u)
    return c;
  if (a == 0u || c == 0u)
    return 0u;
  const double s = (double)c / 255.0;
  const double premul =
      s <= BS_SRGB_SIG_KNEE
          ? s / BS_SRGB_SLOPE
          : pow((s + BS_SRGB_OFFSET) / BS_SRGB_SCALE, BS_SRGB_GAMMA);
  const double lin = premul / ((double)a / 255.0);
  if (lin >= 1.0)
    return 255u;
  if (!(lin > 0.0))
    return 0u;
  const double e =
      lin <= BS_SRGB_LIN_KNEE
          ? lin * BS_SRGB_SLOPE
          : BS_SRGB_SCALE * pow(lin, 1.0 / BS_SRGB_GAMMA) - BS_SRGB_OFFSET;
  if (e >= 1.0)
    return 255u;
  if (!(e > 0.0))
    return 0u;
  return (uint8_t)(e * 255.0 + 0.5);
}
// A straight-alpha 8-bit RGBA PNG with stored (uncompressed) deflate blocks, so
// saving a still needs no zlib header on Windows (matching windows-c-syntax).
// When is_bgra is true, rows are premultiplied BGRA8UnormSrgb; otherwise rows
// are already straight-alpha sRGB RGBA8. Zero-alpha RGB is always cleared.
static bool win_png_pixels(const char *path, const uint8_t *px, uint32_t w,
                           uint32_t h, bool is_bgra) {
  // PNG limits both IHDR dimensions and single-chunk lengths to 2^31 - 1.
  // Validate all sizes before opening the file so bad inputs never truncate it.
  const uint32_t png_max = 0x7FFFFFFFu;
  if (!path || !px || !w || !h || w > png_max || h > png_max)
    return false;
  if ((size_t)w > (SIZE_MAX - 1u) / 4u)
    return false;
  size_t row_bytes = (size_t)w * 4u;
  size_t row_size = row_bytes + 1u;
  if ((size_t)h > SIZE_MAX / row_size)
    return false;
  size_t total = row_size * (size_t)h;
  size_t blocks = (total - 1u) / 65535u + 1u;
  // 2-byte zlib header + 5-byte header per stored block + 4-byte Adler-32.
  if (blocks > ((size_t)png_max - 6u) / 5u)
    return false;
  size_t overhead = 6u + 5u * blocks;
  if (total > (size_t)png_max - overhead)
    return false;
  uint32_t idat = (uint32_t)(total + overhead);
  // The target paths Blood hands us are UTF-8; open through UTF-16 so a name or
  // a non-ASCII folder still saves.
  wchar_t wpath[BS_MEDIA_WIDE_MAX];
  if (!bs_media_path_wide(path, wpath))
    return false;
  uint8_t *row = malloc(row_size);
  uint8_t *block = malloc(65535);
  if (!row || !block) {
    free(block);
    free(row);
    return false;
  }
  FILE *f = NULL;
  if (_wfopen_s(&f, wpath, L"wb") != 0 || !f) {
    free(block);
    free(row);
    return false;
  }
  static const uint8_t signature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  uint8_t ihdr[13] = {w >> 24, w >> 16, w >> 8, w,
                      h >> 24, h >> 16, h >> 8, h, 8, 6, 0, 0, 0};
  static const uint8_t srgb[1] = {0};
  bool ok = win_put(f, signature, 8) &&
            win_chunk(f, "IHDR", ihdr, 13) &&
            win_chunk(f, "sRGB", srgb, 1);
  uint32_t crc = win_crc((const uint8_t *)"IDAT", 4, 0);
  if (ok)
    ok = win_be32(f, idat) && win_put(f, "IDAT", 4) &&
         win_put(f, "\x78\x01", 2);
  crc = win_crc((const uint8_t *)"\x78\x01", 2, crc);
  uint32_t adler = win_adler((const uint8_t *)"", 0, 1);
  uint32_t y = 0;
  size_t at = 0;
  for (size_t left = total; ok && left;) {
    uint32_t take = left < 65535u ? (uint32_t)left : 65535u;
    for (uint32_t filled = 0; filled < take;) {
      if (at == 0) {
        row[0] = 0;
        const uint8_t *src_row = px + (size_t)y * row_bytes;
        for (uint32_t x = 0; x < w; x++) {
          size_t off = (size_t)x * 4u;
          const uint8_t *p = src_row + off;
          uint8_t a = p[3];
          if (a == 0u) {
            row[1u + off] = 0u;
            row[2u + off] = 0u;
            row[3u + off] = 0u;
          } else if (!is_bgra) {
            row[1u + off] = p[0];
            row[2u + off] = p[1];
            row[3u + off] = p[2];
          } else if (a == 255u) {
            row[1u + off] = p[2];
            row[2u + off] = p[1];
            row[3u + off] = p[0];
          } else {
            row[1u + off] = win_unpremul_u8(p[2], a);
            row[2u + off] = win_unpremul_u8(p[1], a);
            row[3u + off] = win_unpremul_u8(p[0], a);
          }
          row[4u + off] = a;
        }
      }
      size_t rem = row_size - at;
      uint32_t chunk = (size_t)(take - filled) < rem ? take - filled
                                                     : (uint32_t)rem;
      memcpy(block + filled, row + at, chunk);
      filled += chunk;
      at += chunk;
      if (at == row_size) {
        adler = win_adler(row, row_size, adler);
        at = 0;
        y++;
      }
    }
    uint8_t head[5] = {left == take ? 1 : 0, take & 0xFF, (take >> 8) & 0xFF,
                       0, 0};
    head[3] = ~head[1];
    head[4] = ~head[2];
    crc = win_crc(head, 5, crc);
    crc = win_crc(block, take, crc);
    ok = win_put(f, head, 5) && win_put(f, block, take);
    left -= take;
  }
  if (ok) {
    uint8_t tail[4] = {adler >> 24, adler >> 16, adler >> 8, adler};
    crc = win_crc(tail, 4, crc);
    ok = win_put(f, tail, 4) && win_be32(f, crc);
  }
  if (ok)
    ok = win_chunk(f, "IEND", NULL, 0);
  free(block);
  free(row);
  if (fclose(f) != 0)
    ok = false;
  if (!ok)
    DeleteFileW(wpath);
  return ok;
}
static inline bool win_png(const char *path, const uint8_t *bgra, uint32_t w,
                           uint32_t h) {
  return win_png_pixels(path, bgra, w, h, true);
}
#endif
