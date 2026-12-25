// Stored-deflate (uncompressed) 8-bit straight-alpha RGBA PNG writer for Windows.
// Avoids a zlib dependency when saving resolved stills; static helpers only.
#pragma once
#ifdef _WIN32
#include "media_shared.h"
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
  crc = win_crc(data, n, crc);
  return win_be32(f, n) && win_put(f, type, 4) && win_put(f, data, n) &&
         win_be32(f, crc);
}
// A straight-alpha 8-bit RGBA PNG with stored (uncompressed) deflate blocks, so
// saving a still needs no zlib on Windows. Rows come from the resolved texture.
static bool win_png(const char *path, const uint8_t *bgra, uint32_t w,
                    uint32_t h) {
  // The target paths Blood hands us are UTF-8; open through UTF-16 so a name or
  // a non-ASCII folder still saves.
  wchar_t wpath[BS_MEDIA_WIDE_MAX];
  FILE *f = NULL;
  if (!bs_media_path_wide(path, wpath) || _wfopen_s(&f, wpath, L"wb") != 0 || !f)
    return false;
  static const uint8_t signature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  uint8_t ihdr[13] = {w >> 24, w >> 16, w >> 8, w,
                      h >> 24, h >> 16, h >> 8, h, 8, 6, 0, 0, 0};
  uint32_t row_size = 4u * w + 1u;
  uint64_t total = (uint64_t)row_size * h;
  uint32_t blocks =
      (uint32_t)((total + 65534u) / 65535u);
  uint32_t idat = 2u + 5u * blocks + (uint32_t)total + 4u;
  uint8_t *row = malloc(row_size);
  uint8_t *block = malloc(65535);
  static const uint8_t srgb[1] = {0};
  bool ok = row && block && win_put(f, signature, 8) &&
            win_chunk(f, "IHDR", ihdr, 13) &&
            win_chunk(f, "sRGB", srgb, 1);
  uint32_t crc = win_crc((const uint8_t *)"IDAT", 4, 0);
  if (ok)
    ok = win_be32(f, idat) && win_put(f, "IDAT", 4) &&
         win_put(f, "\x78\x01", 2);
  crc = win_crc((const uint8_t *)"\x78\x01", 2, crc);
  uint32_t adler = win_adler((const uint8_t *)"", 0, 1);
  uint32_t y = 0, at = 0;
  for (uint64_t left = total; ok && left;) {
    uint32_t take = left < 65535u ? (uint32_t)left : 65535u;
    for (uint32_t filled = 0; filled < take;) {
      if (at == 0) {
        row[0] = 0;
        for (uint32_t x = 0; x < w; x++) {
          const uint8_t *p = bgra + 4ull * ((uint64_t)y * w + x);
          row[1 + 4u * x] = p[2];
          row[2 + 4u * x] = p[1];
          row[3 + 4u * x] = p[0];
          row[4 + 4u * x] = p[3];
        }
      }
      uint32_t chunk = take - filled < row_size - at ? take - filled
                                                     : row_size - at;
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
  fclose(f);
  return ok;
}
#endif
