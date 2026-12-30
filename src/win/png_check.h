// Zero-dependency, portable C23 PNG integrity validator for Windows WIC callers.
// WIC accepts PNGs with corrupt or truncated IDAT streams; verify chunk framing,
// IHDR/PLTE/IEND rules, critical-chunk CRC-32, and the RFC 1950/1951 IDAT stream
// (Adler-32, exact scanline byte count including Adam7, and filter bytes 0..4)
// using a fixed 32 KiB sliding window with no heap allocation or zlib.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static uint32_t bs_png_be32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
         ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static uint32_t bs_png_crc32(const uint8_t *p, size_t n) {
  static const uint32_t tbl[16] = {
      0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu, 0x76DC4190u, 0x6B6B51F4u,
      0x4DB26158u, 0x5005713Cu, 0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
      0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu};
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; i++) {
    c = tbl[(c ^ p[i]) & 0xFu] ^ (c >> 4);
    c = tbl[(c ^ (p[i] >> 4)) & 0xFu] ^ (c >> 4);
  }
  return ~c;
}
static unsigned bs_png_channels(uint8_t ct, uint8_t bd) {
  switch (ct) {
  case 0: return (bd == 1 || bd == 2 || bd == 4 || bd == 8 || bd == 16) ? 1u : 0u;
  case 2: return (bd == 8 || bd == 16) ? 3u : 0u;
  case 3: return (bd == 1 || bd == 2 || bd == 4 || bd == 8) ? 1u : 0u;
  case 4: return (bd == 8 || bd == 16) ? 2u : 0u;
  case 6: return (bd == 8 || bd == 16) ? 4u : 0u;
  default: return 0u;
  }
}

typedef struct {
  const uint8_t *data, *cur, *end;
  size_t len, next_pos;
  uint32_t bitbuf;
  unsigned bitcnt;
} BsPngIn;

static int bs_png_byte(BsPngIn *in) {
  while (in->cur == in->end) {
    if (!in->next_pos || in->len - in->next_pos < 12u) return -1;
    const uint8_t *ch = in->data + in->next_pos;
    if (memcmp(ch + 4, "IDAT", 4) != 0) { in->next_pos = 0; return -1; }
    uint32_t clen = bs_png_be32(ch);
    in->cur = ch + 8;
    in->end = in->cur + clen;
    in->next_pos += 12u + (size_t)clen;
  }
  return (int)*in->cur++;
}
static int bs_png_bits(BsPngIn *in, unsigned need) {
  while (in->bitcnt < need) {
    int b = bs_png_byte(in);
    if (b < 0) return -1;
    in->bitbuf |= (uint32_t)b << in->bitcnt;
    in->bitcnt += 8u;
  }
  uint32_t v = need ? (in->bitbuf & ((1u << need) - 1u)) : 0u;
  in->bitbuf >>= need;
  in->bitcnt -= need;
  return (int)v;
}

typedef struct { uint16_t count[16], sym[288]; } BsPngHuff;

static bool bs_png_huff_build(BsPngHuff *h, const uint8_t *lens, unsigned n,
                              bool allow_empty) {
  memset(h->count, 0, sizeof h->count);
  for (unsigned i = 0; i < n; i++) {
    if (lens[i] > 15u) return false;
    h->count[lens[i]]++;
  }
  unsigned used = n - h->count[0];
  if (!used) return allow_empty;
  int left = 1;
  for (unsigned len = 1; len <= 15u; len++) {
    left = (left << 1) - (int)h->count[len];
    if (left < 0) return false;
  }
  // RFC 1951/zlib allows a single-symbol 1-bit code; bit 1 fails in decode.
  if (left > 0 && !(used == 1u && h->count[1] == 1u)) return false;
  uint16_t offs[16];
  offs[1] = 0;
  for (unsigned len = 1; len < 15u; len++)
    offs[len + 1] = (uint16_t)(offs[len] + h->count[len]);
  for (unsigned i = 0; i < n; i++)
    if (lens[i]) h->sym[offs[lens[i]]++] = (uint16_t)i;
  return true;
}
static int bs_png_huff_decode(BsPngIn *in, const BsPngHuff *h) {
  int code = 0, first = 0, index = 0;
  for (unsigned len = 1; len <= 15u; len++) {
    int bit = bs_png_bits(in, 1u);
    if (bit < 0) return -1;
    code |= bit;
    int cnt = (int)h->count[len];
    if (code - cnt < first) return (int)h->sym[index + (code - first)];
    index += cnt;
    first = (first + cnt) << 1;
    code <<= 1;
  }
  return -1;
}

typedef struct {
  uint64_t stride[7], rows[7], total, expected, col, row;
  unsigned npasses, pass, nmax;
  uint32_t s1, s2, win_limit;
  uint8_t win[32768];
} BsPngOut;

static bool bs_png_emit(BsPngOut *o, uint8_t b) {
  if (o->total >= o->expected || (o->col == 0u && b > 4u)) return false;
  if (++o->col == o->stride[o->pass]) {
    o->col = 0u;
    if (++o->row == o->rows[o->pass]) { o->row = 0u; o->pass++; }
  }
  o->win[o->total++ & 32767u] = b;
  o->s1 += b;
  o->s2 += o->s1;
  if (++o->nmax == 5552u) { o->s1 %= 65521u; o->s2 %= 65521u; o->nmax = 0u; }
  return true;
}
static bool bs_png_codes(BsPngIn *in, BsPngOut *out, const BsPngHuff *lit,
                         const BsPngHuff *dist) {
  static const uint16_t lbase[29] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
  static const uint8_t lext[29] = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
  static const uint16_t dbase[30] = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
  static const uint8_t dext[30] = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
  for (;;) {
    int sym = bs_png_huff_decode(in, lit);
    if (sym < 0 || sym > 285) return false;
    if (sym < 256) { if (!bs_png_emit(out, (uint8_t)sym)) return false; continue; }
    if (sym == 256) return true;
    unsigned li = (unsigned)(sym - 257);
    int le = bs_png_bits(in, lext[li]), ds = bs_png_huff_decode(in, dist);
    if (le < 0 || ds < 0 || ds > 29) return false;
    int de = bs_png_bits(in, dext[ds]);
    if (de < 0) return false;
    unsigned len = (unsigned)lbase[li] + (unsigned)le;
    uint32_t d = (uint32_t)dbase[ds] + (uint32_t)de;
    if (!d || d > out->win_limit || (uint64_t)d > out->total) return false;
    for (unsigned k = 0; k < len; k++)
      if (!bs_png_emit(out, out->win[(out->total - d) & 32767u])) return false;
  }
}
static bool bs_png_dynamic(BsPngIn *in, BsPngOut *out) {
  static const uint8_t order[19] = {
      16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
  int hr = bs_png_bits(in, 5u), dr = bs_png_bits(in, 5u), cr = bs_png_bits(in, 4u);
  if (hr < 0 || dr < 0 || cr < 0) return false;
  unsigned hlit = (unsigned)hr + 257u, hdist = (unsigned)dr + 1u, hclen = (unsigned)cr + 4u;
  if (hlit > 286u || hdist > 30u) return false;
  uint8_t lens[286 + 30] = {0};
  for (unsigned i = 0; i < hclen; i++) {
    int v = bs_png_bits(in, 3u);
    if (v < 0) return false;
    lens[order[i]] = (uint8_t)v;
  }
  BsPngHuff cl, lit, dist;
  if (!bs_png_huff_build(&cl, lens, 19u, false)) return false;
  for (unsigned i = 0, total = hlit + hdist; i < total;) {
    int sym = bs_png_huff_decode(in, &cl);
    if (sym < 0) return false;
    if (sym < 16) { lens[i++] = (uint8_t)sym; continue; }
    if (sym == 16 && i == 0u) return false;
    uint8_t val = (sym == 16) ? lens[i - 1u] : 0u;
    int ex = bs_png_bits(in, sym == 16 ? 2u : (sym == 17 ? 3u : 7u));
    if (ex < 0) return false;
    unsigned rep = (sym == 18 ? 11u : 3u) + (unsigned)ex;
    if (rep > total - i) return false;
    while (rep--) lens[i++] = val;
  }
  return lens[256] != 0u && bs_png_huff_build(&lit, lens, hlit, false) &&
         bs_png_huff_build(&dist, lens + hlit, hdist, true) &&
         bs_png_codes(in, out, &lit, &dist);
}
static bool bs_png_inflate_idat(BsPngIn *in, BsPngOut *out) {
  int cmf = bs_png_byte(in), flg = bs_png_byte(in);
  if (cmf < 0 || flg < 0 || (cmf & 0x0F) != 8 || (cmf >> 4) > 7 ||
      (flg & 0x20) != 0 || (((unsigned)cmf << 8) | (unsigned)flg) % 31u != 0u)
    return false;
  out->win_limit = 1u << ((unsigned)(cmf >> 4) + 8u);
  int bfinal = 0;
  do {
    bfinal = bs_png_bits(in, 1u);
    int btype = bs_png_bits(in, 2u);
    if (bfinal < 0 || btype < 0 || btype == 3) return false;
    if (btype == 0) {
      in->bitbuf = 0; in->bitcnt = 0;
      int b0 = bs_png_byte(in), b1 = bs_png_byte(in);
      int b2 = bs_png_byte(in), b3 = bs_png_byte(in);
      if (b0 < 0 || b1 < 0 || b2 < 0 || b3 < 0) return false;
      unsigned blen = (unsigned)b0 | ((unsigned)b1 << 8);
      if ((blen ^ ((unsigned)b2 | ((unsigned)b3 << 8))) != 0xFFFFu) return false;
      for (unsigned i = 0; i < blen; i++) {
        int v = bs_png_byte(in);
        if (v < 0 || !bs_png_emit(out, (uint8_t)v)) return false;
      }
    } else if (btype == 1) {
      uint8_t ll[288], dl[32];
      for (unsigned i = 0; i < 288u; i++)
        ll[i] = i < 144u ? 8u : (i < 256u ? 9u : (i < 280u ? 7u : 8u));
      memset(dl, 5, sizeof dl);
      BsPngHuff lit, dist;
      if (!bs_png_huff_build(&lit, ll, 288u, false) ||
          !bs_png_huff_build(&dist, dl, 32u, false) ||
          !bs_png_codes(in, out, &lit, &dist))
        return false;
    } else if (!bs_png_dynamic(in, out)) {
      return false;
    }
  } while (!bfinal);
  in->bitbuf = 0; in->bitcnt = 0;
  int a0 = bs_png_byte(in), a1 = bs_png_byte(in);
  int a2 = bs_png_byte(in), a3 = bs_png_byte(in);
  if (a0 < 0 || a1 < 0 || a2 < 0 || a3 < 0) return false;
  uint32_t want = ((uint32_t)a0 << 24) | ((uint32_t)a1 << 16) |
                  ((uint32_t)a2 << 8) | (uint32_t)a3;
  uint32_t got = ((out->s2 % 65521u) << 16) | (out->s1 % 65521u);
  return got == want && out->total == out->expected;
}
// WIC's integer format converter leaves samples encoded. Match the Linux
// transfer policy; zero selects the sRGB curve, including for untagged PNGs.
static inline float bs_png_inverse_gamma(const uint8_t *data, size_t len) {
  float exponent = 0.0f;
  for (size_t pos = 8u; pos <= len && len - pos >= 12u;) {
    uint32_t n = bs_png_be32(data + pos);
    if (n > len - pos - 12u) break;
    const uint8_t *type = data + pos + 4u;
    if (!memcmp(type, "IDAT", 4)) break;
    if (n == 1u && !memcmp(type, "sRGB", 4) && type[4] <= 3u &&
        bs_png_crc32(type, 5u) == bs_png_be32(type + 5u)) return 0.0f;
    if (n == 4u && !memcmp(type, "gAMA", 4) &&
        bs_png_crc32(type, 8u) == bs_png_be32(type + 8u)) {
      uint32_t gamma = bs_png_be32(type + 4u);
      if (gamma > 1000u && gamma < 10000000u && (gamma < 45355u || gamma > 45555u))
        exponent = 100000.0f / (float)gamma;
    }
    pos += 12u + (size_t)n;
  }
  return exponent;
}

static bool bs_png_valid(const uint8_t *data, size_t len, uint32_t max_dim,
                         uint64_t max_pixels) {
  static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (!data || len < 8u || memcmp(data, sig, 8) != 0) return false;
  bool saw_ihdr = false, saw_plte = false, saw_idat = false, after_idat = false, saw_iend = false;
  uint32_t w = 0, h = 0;
  uint8_t bd = 0, ct = 0, inter = 0;
  unsigned ch = 0; size_t first_idat = 0;
  for (size_t pos = 8u; len - pos >= 12u;) {
    uint32_t clen = bs_png_be32(data + pos);
    if (clen > 0x7FFFFFFFu || (size_t)clen > len - pos - 12u) return false;
    const uint8_t *type = data + pos + 4u, *pl = type + 4u;
    for (unsigned k = 0; k < 4u; k++)
      if (!((type[k] >= 'A' && type[k] <= 'Z') || (type[k] >= 'a' && type[k] <= 'z')))
        return false;
    if (!(type[0] & 0x20u) &&
        bs_png_crc32(type, 4u + (size_t)clen) != bs_png_be32(pl + clen))
      return false;
    if (!saw_ihdr) {
      if (memcmp(type, "IHDR", 4) != 0 || clen != 13u) return false;
      w = bs_png_be32(pl); h = bs_png_be32(pl + 4u);
      bd = pl[8]; ct = pl[9]; inter = pl[12];
      ch = bs_png_channels(ct, bd);
      if (!w || !h || w > 0x7FFFFFFFu || h > 0x7FFFFFFFu || !ch ||
          pl[10] || pl[11] || inter > 1u ||
          (max_dim && (w > max_dim || h > max_dim)) ||
          (max_pixels && (uint64_t)w * (uint64_t)h > max_pixels))
        return false;
      saw_ihdr = true;
    } else if (!memcmp(type, "IHDR", 4)) {
      return false;
    } else if (!memcmp(type, "PLTE", 4)) {
      if (saw_plte || saw_idat || ct == 0u || ct == 4u || clen < 3u ||
          clen > 768u || clen % 3u || (ct == 3u && clen / 3u > (1u << bd)))
        return false;
      saw_plte = true;
    } else if (!memcmp(type, "IDAT", 4)) {
      if (after_idat) return false;
      if (!saw_idat) { first_idat = pos; saw_idat = true; }
    } else if (!memcmp(type, "IEND", 4)) {
      if (clen || !saw_idat || (ct == 3u && !saw_plte)) return false;
      saw_iend = true;
      break;
    } else if (saw_idat) {
      after_idat = true;
    }
    pos += 12u + (size_t)clen;
  }
  if (!saw_iend) return false;
  static const uint8_t x0[7] = {0, 4, 0, 2, 0, 1, 0}, dx[7] = {8, 8, 4, 4, 2, 2, 1};
  static const uint8_t y0[7] = {0, 0, 4, 0, 2, 0, 1}, dy[7] = {8, 8, 8, 4, 4, 2, 2};
  BsPngOut out = {.s1 = 1u};
  unsigned bpp = ch * (unsigned)bd;
  for (unsigned p = 0, np = inter ? 7u : 1u; p < np; p++) {
    uint32_t pw = inter ? (w > x0[p] ? (w - x0[p] + dx[p] - 1u) / dx[p] : 0u) : w;
    uint32_t ph = inter ? (h > y0[p] ? (h - y0[p] + dy[p] - 1u) / dy[p] : 0u) : h;
    if (!pw || !ph) continue;
    uint64_t stride = 1u + ((uint64_t)pw * bpp + 7u) / 8u;
    if ((uint64_t)ph > (UINT64_MAX - out.expected) / stride) return false;
    out.stride[out.npasses] = stride;
    out.rows[out.npasses++] = ph;
    out.expected += stride * (uint64_t)ph;
  }
  BsPngIn in = {.data = data, .len = len, .next_pos = first_idat};
  return bs_png_inflate_idat(&in, &out);
}
