// Lossless 8-bit straight-alpha sRGB RGBA PNG encoder for Linux, matching
// pkg/ui/linux/wgpu_linux.c write_png byte-for-byte (PNG Sub filter + RFC 1951
// single-block fixed-Huffman deflate, stored-block fallback, perceptual sRGB).
// Uses zlib's crc32/adler32 (already linked on Linux) for identical checksums.
#ifndef BLOODSHOT_LINUX_PNG_WRITE_H
#define BLOODSHOT_LINUX_PNG_WRITE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

static void bs_png_put_be32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v >> 24);
  p[1] = (uint8_t)(v >> 16);
  p[2] = (uint8_t)(v >> 8);
  p[3] = (uint8_t)v;
}

static bool bs_png_write_chunk(FILE *fp, const char *type, const uint8_t *data,
                               uint32_t len) {
  uint8_t head[8], tail[4];
  bs_png_put_be32(head, len);
  memcpy(head + 4, type, 4);
  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, head + 4, 4u);
  if (len > 0u) crc = crc32(crc, data, (uInt)len);
  bs_png_put_be32(tail, (uint32_t)crc);
  return fwrite(head, 1, 8, fp) == 8 &&
         (len == 0u || fwrite(data, 1, len, fp) == len) &&
         fwrite(tail, 1, 4, fp) == 4;
}

typedef struct {
  uint8_t *out;
  size_t cap, len;
  uint32_t bits, nbits;
  bool full;
} BsPngBitW;

static void bs_png_bw_put(BsPngBitW *bw, uint32_t val, uint32_t n) {
  if (bw->full) return;
  bw->bits |= val << bw->nbits;
  bw->nbits += n;
  while (bw->nbits >= 8u) {
    if (bw->len >= bw->cap) {
      bw->full = true;
      bw->nbits = 0u;
      bw->bits = 0u;
      return;
    }
    bw->out[bw->len++] = (uint8_t)bw->bits;
    bw->bits >>= 8u;
    bw->nbits -= 8u;
  }
}

static void bs_png_bw_huff(BsPngBitW *bw, uint32_t code, uint32_t n) {
  uint32_t rev = 0u;
  for (uint32_t i = 0u; i < n; i++) rev = (rev << 1u) | ((code >> i) & 1u);
  bs_png_bw_put(bw, rev, n);
}

static void bs_png_bw_sym(BsPngBitW *bw, uint32_t sym) {
  if (sym <= 143u) bs_png_bw_huff(bw, 0x30u + sym, 8u);
  else if (sym <= 255u) bs_png_bw_huff(bw, 0x190u + (sym - 144u), 9u);
  else if (sym <= 279u) bs_png_bw_huff(bw, sym - 256u, 7u);
  else bs_png_bw_huff(bw, 0xC0u + (sym - 280u), 8u);
}

static size_t bs_png_deflate_fixed(const uint8_t *src, size_t n, uint8_t *out,
                                   size_t cap, uint32_t adler) {
  static const uint16_t lbase[29] = {
      3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static const uint8_t lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                   2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static const uint16_t dbase[30] = {
      1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
      33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
      1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static const uint8_t dext[30] = {0, 0, 0,  0,  1,  1,  2,  2,  3,  3,
                                   4, 4, 5,  5,  6,  6,  7,  7,  8,  8,
                                   9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  enum { HASH_BITS = 14, HASH_SIZE = 1 << HASH_BITS, HASH_MASK = HASH_SIZE - 1 };
  if (cap < 10u) return 0u;
  uint32_t *ht = calloc((size_t)HASH_SIZE, sizeof(uint32_t));
  if (!ht) return 0u;
  out[0] = 0x78u;
  out[1] = 0x01u;
  BsPngBitW bw = {.out = out + 2, .cap = cap - 6u};
  bs_png_bw_put(&bw, 3u, 3u); // BFINAL=1, BTYPE=01 (fixed Huffman)
  size_t i = 0u;
  while (i < n && !bw.full) {
    size_t best_len = 0u, best_dist = 0u;
    if (i + 3u <= n) {
      uint32_t h = ((uint32_t)src[i] << 16u) | ((uint32_t)src[i + 1u] << 8u) |
                   src[i + 2u];
      h = (h * 0x1E35A7BDu) >> (32u - HASH_BITS);
      uint32_t prev1 = ht[h & HASH_MASK];
      ht[h & HASH_MASK] = (uint32_t)(i + 1u);
      if (prev1 > 0u) {
        size_t p = (size_t)(prev1 - 1u);
        size_t dist = i - p;
        if (dist >= 1u && dist <= 32768u && src[p] == src[i] &&
            src[p + 1u] == src[i + 1u] && src[p + 2u] == src[i + 2u]) {
          size_t lim = n - i;
          if (lim > 258u) lim = 258u;
          size_t ml = 3u;
          while (ml < lim && src[p + ml] == src[i + ml]) ml++;
          best_len = ml;
          best_dist = dist;
        }
      }
    }
    if (best_len >= 3u) {
      uint32_t li = 0u;
      while (li < 28u && best_len >= (size_t)lbase[li + 1u]) li++;
      bs_png_bw_sym(&bw, 257u + li);
      if (lext[li]) bs_png_bw_put(&bw, (uint32_t)(best_len - lbase[li]), lext[li]);
      uint32_t di = 0u;
      while (di < 29u && best_dist >= (size_t)dbase[di + 1u]) di++;
      bs_png_bw_huff(&bw, di, 5u);
      if (dext[di]) bs_png_bw_put(&bw, (uint32_t)(best_dist - dbase[di]), dext[di]);
      i += best_len;
    } else {
      bs_png_bw_sym(&bw, src[i++]);
    }
  }
  free(ht);
  bs_png_bw_sym(&bw, 256u);
  if (bw.nbits > 0u) bs_png_bw_put(&bw, 0u, 8u - bw.nbits);
  if (bw.full) return 0u;
  size_t total = 2u + bw.len;
  bs_png_put_be32(out + total, adler);
  return total + 4u;
}

static bool bs_encode_rgba_png_file(const char *path, const uint8_t *rgba,
                                    uint32_t w, uint32_t h) {
  if (!path || !rgba || w == 0u || h == 0u || (size_t)w > (SIZE_MAX - 1u) / 4u)
    return false;
  size_t bpr = (size_t)w * 4u, row = bpr + 1u;
  if ((size_t)h > SIZE_MAX / row) return false;
  size_t raw_len = row * (size_t)h;
  if (raw_len > 0x7FFFFFFFu) return false;
  size_t blocks = (raw_len + 65534u) / 65535u;
  size_t z_cap = 2u + raw_len + blocks * 5u + 4u;
  if (z_cap > 0x7FFFFFFFu) return false;
  uint8_t *raw = malloc(raw_len);
  uint8_t *z = malloc(z_cap);
  if (!raw || !z) {
    free(raw);
    free(z);
    return false;
  }
  for (uint32_t y = 0u; y < h; y++) {
    uint8_t *dst = raw + (size_t)y * row;
    const uint8_t *src = rgba + (size_t)y * bpr;
    dst[0] = 1u;
    memcpy(dst + 1u, src, 4u);
    for (size_t x = 4u; x < bpr; x++)
      dst[1u + x] = (uint8_t)(src[x] - src[x - 4u]);
  }
  uint32_t adler = (uint32_t)adler32(adler32(0L, Z_NULL, 0), raw, (uInt)raw_len);
  size_t o = bs_png_deflate_fixed(raw, raw_len, z, z_cap, adler);
  if (o == 0u) {
    z[0] = 0x78u;
    z[1] = 0x01u;
    o = 2u;
    size_t left = raw_len, pos = 0u;
    while (left > 0u) {
      uint16_t n = (uint16_t)(left > 65535u ? 65535u : left);
      z[o++] = left <= 65535u ? 1u : 0u;
      uint16_t nn = (uint16_t)~n;
      z[o++] = (uint8_t)n;
      z[o++] = (uint8_t)(n >> 8u);
      z[o++] = (uint8_t)nn;
      z[o++] = (uint8_t)(nn >> 8u);
      memcpy(z + o, raw + pos, n);
      o += n;
      pos += n;
      left -= n;
    }
    bs_png_put_be32(z + o, adler);
    o += 4u;
  }
  free(raw);
  FILE *fp = fopen(path, "wb");
  bool ok = fp != NULL;
  if (ok) {
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    static const uint8_t srgb_intent[1] = {0};
    uint8_t ihdr[13] = {0};
    bs_png_put_be32(ihdr, w);
    bs_png_put_be32(ihdr + 4, h);
    ihdr[8] = 8u;
    ihdr[9] = 6u;
    ok = fwrite(sig, 1, 8, fp) == 8 &&
         bs_png_write_chunk(fp, "IHDR", ihdr, 13u) &&
         bs_png_write_chunk(fp, "sRGB", srgb_intent, 1u) &&
         bs_png_write_chunk(fp, "IDAT", z, (uint32_t)o) &&
         bs_png_write_chunk(fp, "IEND", NULL, 0u);
    ok = fclose(fp) == 0 && ok;
  }
  free(z);
  return ok;
}

#endif
