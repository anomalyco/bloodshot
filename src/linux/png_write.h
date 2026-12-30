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

static const uint8_t bs_png_rev8[256] = {
    0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0,
    0x08, 0x88, 0x48, 0xc8, 0x28, 0xa8, 0x68, 0xe8, 0x18, 0x98, 0x58, 0xd8, 0x38, 0xb8, 0x78, 0xf8,
    0x04, 0x84, 0x44, 0xc4, 0x24, 0xa4, 0x64, 0xe4, 0x14, 0x94, 0x54, 0xd4, 0x34, 0xb4, 0x74, 0xf4,
    0x0c, 0x8c, 0x4c, 0xcc, 0x2c, 0xac, 0x6c, 0xec, 0x1c, 0x9c, 0x5c, 0xdc, 0x3c, 0xbc, 0x7c, 0xfc,
    0x02, 0x82, 0x42, 0xc2, 0x22, 0xa2, 0x62, 0xe2, 0x12, 0x92, 0x52, 0xd2, 0x32, 0xb2, 0x72, 0xf2,
    0x0a, 0x8a, 0x4a, 0xca, 0x2a, 0xaa, 0x6a, 0xea, 0x1a, 0x9a, 0x5a, 0xda, 0x3a, 0xba, 0x7a, 0xfa,
    0x06, 0x86, 0x46, 0xc6, 0x26, 0xa6, 0x66, 0xe6, 0x16, 0x96, 0x56, 0xd6, 0x36, 0xb6, 0x76, 0xf6,
    0x0e, 0x8e, 0x4e, 0xce, 0x2e, 0xae, 0x6e, 0xee, 0x1e, 0x9e, 0x5e, 0xde, 0x3e, 0xbe, 0x7e, 0xfe,
    0x01, 0x81, 0x41, 0xc1, 0x21, 0xa1, 0x61, 0xe1, 0x11, 0x91, 0x51, 0xd1, 0x31, 0xb1, 0x71, 0xf1,
    0x09, 0x89, 0x49, 0xc9, 0x29, 0xa9, 0x69, 0xe9, 0x19, 0x99, 0x59, 0xd9, 0x39, 0xb9, 0x79, 0xf9,
    0x05, 0x85, 0x45, 0xc5, 0x25, 0xa5, 0x65, 0xe5, 0x15, 0x95, 0x55, 0xd5, 0x35, 0xb5, 0x75, 0xf5,
    0x0d, 0x8d, 0x4d, 0xcd, 0x2d, 0xad, 0x6d, 0xed, 0x1d, 0x9d, 0x5d, 0xdd, 0x3d, 0xbd, 0x7d, 0xfd,
    0x03, 0x83, 0x43, 0xc3, 0x23, 0xa3, 0x63, 0xe3, 0x13, 0x93, 0x53, 0xd3, 0x33, 0xb3, 0x73, 0xf3,
    0x0b, 0x8b, 0x4b, 0xcb, 0x2b, 0xab, 0x6b, 0xeb, 0x1b, 0x9b, 0x5b, 0xdb, 0x3b, 0xbb, 0x7b, 0xfb,
    0x07, 0x87, 0x47, 0xc7, 0x27, 0xa7, 0x67, 0xe7, 0x17, 0x97, 0x57, 0xd7, 0x37, 0xb7, 0x77, 0xf7,
    0x0f, 0x8f, 0x4f, 0xcf, 0x2f, 0xaf, 0x6f, 0xef, 0x1f, 0x9f, 0x5f, 0xdf, 0x3f, 0xbf, 0x7f, 0xff,
};

typedef struct {
  uint8_t *restrict out;
  size_t cap, len;
  uint64_t bits;
  uint32_t nbits;
  bool full;
} BsPngBitW;

static inline void bs_png_bw_flush32(BsPngBitW *bw) {
  if (bw->nbits < 32u) return;
  if (bw->len + 4u <= bw->cap) {
    uint32_t w = (uint32_t)bw->bits;
    bw->out[bw->len + 0u] = (uint8_t)w;
    bw->out[bw->len + 1u] = (uint8_t)(w >> 8u);
    bw->out[bw->len + 2u] = (uint8_t)(w >> 16u);
    bw->out[bw->len + 3u] = (uint8_t)(w >> 24u);
    bw->len += 4u;
    bw->bits >>= 32u;
    bw->nbits -= 32u;
    return;
  }
  while (bw->nbits >= 8u) {
    if (bw->len >= bw->cap) {
      bw->full = true;
      bw->bits = 0u;
      bw->nbits = 0u;
      return;
    }
    bw->out[bw->len++] = (uint8_t)bw->bits;
    bw->bits >>= 8u;
    bw->nbits -= 8u;
  }
}

static inline void bs_png_bw_add(BsPngBitW *bw, uint32_t val, uint32_t n) {
  bw->bits |= (uint64_t)val << bw->nbits;
  bw->nbits += n;
}

static inline void bs_png_bw_lit(BsPngBitW *bw, uint8_t b) {
  if (b <= 143u) {
    bs_png_bw_add(bw, bs_png_rev8[0x30u + b], 8u);
  } else {
    bs_png_bw_add(bw, ((uint32_t)bs_png_rev8[b] << 1u) | 1u, 9u);
  }
  bs_png_bw_flush32(bw);
}

static inline void bs_png_bw_len(BsPngBitW *bw, uint32_t li) {
  uint32_t sym = 257u + li;
  if (sym <= 279u) bs_png_bw_add(bw, (uint32_t)bs_png_rev8[sym - 256u] >> 1u, 7u);
  else bs_png_bw_add(bw, bs_png_rev8[0xC0u + (sym - 280u)], 8u);
}

static inline void bs_png_bw_finish(BsPngBitW *bw) {
  if (bw->full) return;
  bs_png_bw_add(bw, 0u, 7u); // symbol 256 (end of block)
  if (bw->nbits & 7u) bw->nbits += 8u - (bw->nbits & 7u);
  while (bw->nbits >= 8u) {
    if (bw->len >= bw->cap) {
      bw->full = true;
      return;
    }
    bw->out[bw->len++] = (uint8_t)bw->bits;
    bw->bits >>= 8u;
    bw->nbits -= 8u;
  }
}

static inline uint32_t bs_png_bit_width32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
  return v == 0u ? 0u : 32u - (uint32_t)__builtin_clz(v);
#else
  uint32_t n = 0u;
  while (v != 0u) { v >>= 1u; n++; }
  return n;
#endif
}

static inline uint32_t bs_png_ctz64(uint64_t v) {
  if (v == 0u) return 64u;
#if defined(__GNUC__) || defined(__clang__)
  return (uint32_t)__builtin_ctzll((unsigned long long)v);
#else
  uint32_t n = 0u;
  while ((v & 1u) == 0u) { v >>= 1u; n++; }
  return n;
#endif
}

static inline uint32_t bs_png_dist_code(uint32_t dist) {
  uint32_t d = dist - 1u;
  if (d < 4u) return d;
  uint32_t b = bs_png_bit_width32(d) - 1u;
  return (b << 1u) | ((d >> (b - 1u)) & 1u);
}

static inline size_t bs_png_match_len(const uint8_t *a, const uint8_t *b,
                                      size_t lim) {
  size_t ml = 3u;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  while (ml + 8u <= lim) {
    uint64_t va, vb;
    memcpy(&va, a + ml, 8u);
    memcpy(&vb, b + ml, 8u);
    uint64_t diff = va ^ vb;
    if (diff != 0u) return ml + (size_t)(bs_png_ctz64(diff) >> 3u);
    ml += 8u;
  }
#endif
  while (ml < lim && a[ml] == b[ml]) ml++;
  return ml;
}

static size_t bs_png_deflate_fixed(const uint8_t *restrict src, size_t n,
                                   uint8_t *restrict out, size_t cap,
                                   uint32_t adler) {
  static const uint16_t lbase[29] = {
      3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static const uint8_t lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                   2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static const uint8_t lcode[256] = {
       0,  1,  2,  3,  4,  5,  6,  7,  8,  8,  9,  9, 10, 10, 11, 11,
      12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
      16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 17, 17,
      18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19,
      20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
      21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
      22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22,
      23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23,
      24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
      24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
      25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25,
      25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25,
      26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26,
      26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26,
      27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27,
      27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 28,
  };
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
  bs_png_bw_add(&bw, 3u, 3u); // BFINAL=1, BTYPE=01 (fixed Huffman)
  size_t i = 0u;
  while (i + 3u <= n && !bw.full) {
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
        size_t ml = bs_png_match_len(src + p, src + i, lim);
        uint32_t li = lcode[ml - 3u];
        uint32_t di = bs_png_dist_code((uint32_t)dist);
        // At most 8 + 5 + 5 + 13 = 31 bits; fits in 64-bit buffer with nbits < 32.
        bs_png_bw_len(&bw, li);
        if (lext[li]) bs_png_bw_add(&bw, (uint32_t)(ml - lbase[li]), lext[li]);
        bs_png_bw_add(&bw, (uint32_t)bs_png_rev8[di] >> 3u, 5u);
        if (dext[di]) bs_png_bw_add(&bw, (uint32_t)(dist - dbase[di]), dext[di]);
        bs_png_bw_flush32(&bw);
        i += ml;
        continue;
      }
    }
    bs_png_bw_lit(&bw, src[i++]);
  }
  while (i < n && !bw.full) bs_png_bw_lit(&bw, src[i++]);
  free(ht);
  bs_png_bw_finish(&bw);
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
    uint8_t *restrict dst = raw + (size_t)y * row;
    const uint8_t *restrict src = rgba + (size_t)y * bpr;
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
