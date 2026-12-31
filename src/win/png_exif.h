// Portable C23 EXIF orientation parser shared by src/win/image.c (PNG) and
// src/linux/image.c (PNG and, through jpeg_read.h, JPEG).
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// ── PNG eXIf orientation (1..8) ───────────────────────────────────────────────────────────
static uint32_t bs_be32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) |
         p[3];
}
static uint16_t bs_tiff16(const uint8_t *p, bool le) {
  return le ? (uint16_t)(p[0] | (p[1] << 8)) : (uint16_t)((p[0] << 8) | p[1]);
}
static uint32_t bs_tiff32(const uint8_t *p, bool le) {
  return le ? ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24))
            : bs_be32(p);
}
// The IFD0 orientation tag as stored, or 1 (upright) when there is none. Callers
// reject values outside 1..8, including 0 for a tag that isn't one SHORT.
static unsigned bs_tiff_orientation(const uint8_t *t, size_t n) {
  if (n < 8) return 1;
  bool le;
  if (t[0] == 'I' && t[1] == 'I')
    le = true;
  else if (t[0] == 'M' && t[1] == 'M')
    le = false;
  else
    return 1;
  if (bs_tiff16(t + 2, le) != 42u) return 1;
  uint32_t ifd = bs_tiff32(t + 4, le);
  if ((size_t)ifd > n || n - (size_t)ifd < 2u) return 1;
  uint16_t count = bs_tiff16(t + ifd, le);
  size_t at = (size_t)ifd + 2u;
  for (uint16_t i = 0; i < count && at + 12u <= n; i++, at += 12u) {
    uint16_t tag = bs_tiff16(t + at, le);
    if (tag != 0x0112u) continue;
    uint16_t type = bs_tiff16(t + at + 2u, le);
    uint32_t num = bs_tiff32(t + at + 4u, le);
    if (type != 3u || num != 1u) return 0;
    return bs_tiff16(t + at + 8u, le);
  }
  return 1;
}
static bool bs_is_png(const uint8_t *d, size_t n) {
  static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  return n >= 8 && !memcmp(d, sig, 8);
}
static unsigned bs_png_orientation(const uint8_t *d, size_t n) {
  if (n < 20) return 0; // truncated header, as libpng rejects
  unsigned result = 1;
  for (size_t pos = 8; pos + 12 <= n;) {
    uint32_t len = bs_be32(d + pos);
    if (len > n - pos - 12u) return 0;
    const uint8_t *tag = d + pos + 4;
    if (!memcmp(tag, "eXIf", 4) && len <= 65535u) {
      result = bs_tiff_orientation(tag + 4, len);
    } else if (!memcmp(tag, "IEND", 4)) {
      return len ? 0 : result;
    }
    pos += 12u + len;
  }
  return 0; // no IEND: a truncated PNG, never a silent upright decode
}
