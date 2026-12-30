// Zero-dependency, portable C23 classic TIFF 6.0 validator for Windows WIC callers.
// WIC silently accepts truncated or corrupt TIFFs and fills missing pixels with black.
// Validates the LE/BE header, IFD chain (with cycle/count cap), every 12-byte IFD entry
// (type 1..12 and overflow-safe out-of-line value bounds), required dimensions and caller
// caps, and every strip or tile offset/byte-count pair plus payload integrity for
// uncompressed, PackBits, LZW, Deflate (zlib header), and JPEG-in-TIFF (SOI/EOI) with
// no heap allocation.
#ifndef BLOODSHOT_WIN_TIFF_CHECK_H
#define BLOODSHOT_WIN_TIFF_CHECK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define BS_TIFF_MAX_IFDS 256u

typedef struct BsTiffField {
  const uint8_t *ptr;
  uint32_t count;
  uint16_t type;
  bool present;
} BsTiffField;

static inline bool bs_is_tiff(const uint8_t *data, size_t len) {
  if (data == NULL || len < 4u)
    return false;
  if (data[0] == 'I' && data[1] == 'I' && data[2] == 0x2Au && data[3] == 0x00u)
    return true;
  return data[0] == 'M' && data[1] == 'M' && data[2] == 0x00u &&
         data[3] == 0x2Au;
}

static inline uint16_t bs_tiff_u16(const uint8_t *p, bool le) {
  if (le)
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
  return (uint16_t)(((uint32_t)p[0] << 8) | (uint32_t)p[1]);
}

static inline uint32_t bs_tiff_u32(const uint8_t *p, bool le) {
  if (le) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
  }
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
         ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline uint32_t bs_tiff_type_size(uint16_t type) {
  static const uint8_t sizes[13] = {0u, 1u, 1u, 2u, 4u, 8u, 1u,
                                    1u, 2u, 4u, 8u, 4u, 8u};
  return (type >= 1u && type <= 12u) ? (uint32_t)sizes[type] : 0u;
}

static inline bool bs_tiff_read_uint(const BsTiffField *f, uint32_t idx,
                                     bool le, uint32_t *out) {
  if (!f->present || idx >= f->count)
    return false;
  if (f->type == 1u) {
    *out = (uint32_t)f->ptr[idx];
    return true;
  }
  if (f->type == 3u) {
    *out = (uint32_t)bs_tiff_u16(f->ptr + (size_t)idx * 2u, le);
    return true;
  }
  if (f->type == 4u) {
    *out = bs_tiff_u32(f->ptr + (size_t)idx * 4u, le);
    return true;
  }
  return false;
}

static inline bool bs_tiff_read_scalar(const BsTiffField *f, bool le,
                                       uint32_t *out) {
  return f->count == 1u && (f->type == 3u || f->type == 4u) &&
         bs_tiff_read_uint(f, 0u, le, out);
}

static inline bool bs_tiff_packbits_valid(const uint8_t *p, size_t bc,
                                          bool check_len,
                                          uint64_t expected_bytes) {
  size_t i = 0u;
  uint64_t out = 0u;
  while (i < bc) {
    uint8_t b = p[i++];
    if (b < 128u) {
      size_t run = (size_t)b + 1u;
      if (run > bc - i)
        return false;
      i += run;
      if (check_len && (uint64_t)run > expected_bytes - out)
        return false;
      out += (uint64_t)run;
    } else if (b > 128u) {
      uint64_t run = (uint64_t)(257u - (uint32_t)b);
      if (i >= bc)
        return false;
      i++;
      if (check_len && run > expected_bytes - out)
        return false;
      out += run;
    }
  }
  return !check_len || out == expected_bytes;
}

// Validates a TIFF 6.0 MSB-first LZW strip/tile (initial 9-bit codes, Clear 256,
// EOI 257, early code-size bump at 511/1023/2047) with no heap allocation.
static inline bool bs_tiff_lzw_valid(const uint8_t *p, size_t bc,
                                     bool check_len, uint64_t expected_bytes) {
  if (bc < 2u)
    return false;
  uint32_t first = ((uint32_t)p[0] << 1) | ((uint32_t)p[1] >> 7);
  if (first != 256u)
    return false;
  uint16_t code_len[4096];
  uint32_t code_size = 9u;
  uint32_t next_code = 258u;
  uint32_t prev_len = 0u;
  uint32_t bit_buf = 0u;
  uint32_t bit_cnt = 0u;
  uint64_t decoded = 0u;
  for (size_t i = 0u; i < bc; i++) {
    bit_buf = (bit_buf << 8) | (uint32_t)p[i];
    bit_cnt += 8u;
    while (bit_cnt >= code_size) {
      uint32_t shift = bit_cnt - code_size;
      uint32_t code = (bit_buf >> shift) & ((1u << code_size) - 1u);
      bit_cnt = shift;
      bit_buf &= (shift == 0u) ? 0u : ((1u << shift) - 1u);
      if (code == 256u) {
        code_size = 9u;
        next_code = 258u;
        prev_len = 0u;
        continue;
      }
      if (code == 257u)
        return !check_len || decoded >= expected_bytes;
      uint32_t cur_len = 0u;
      if (code < 256u) {
        cur_len = 1u;
      } else if (code < next_code) {
        cur_len = (uint32_t)code_len[code];
      } else if (code == next_code && prev_len > 0u) {
        cur_len = prev_len + 1u;
      } else {
        return false;
      }
      if (UINT64_MAX - decoded < (uint64_t)cur_len)
        return false;
      decoded += (uint64_t)cur_len;
      if (prev_len > 0u && next_code < 4096u) {
        code_len[next_code] = (uint16_t)(prev_len + 1u);
        next_code++;
        if (next_code == 511u || next_code == 1023u || next_code == 2047u)
          code_size++;
      }
      prev_len = cur_len;
    }
  }
  return false;
}

static inline bool bs_tiff_chunk_valid(const uint8_t *p, size_t bc,
                                       uint32_t compression, bool check_len,
                                       uint64_t expected_bytes) {
  if (bc == 0u)
    return false;
  if (compression == 1u)
    return !check_len || (uint64_t)bc >= expected_bytes;
  if (compression == 32773u)
    return bs_tiff_packbits_valid(p, bc, check_len, expected_bytes);
  if (compression == 5u)
    return bs_tiff_lzw_valid(p, bc, check_len, expected_bytes);
  if (compression == 8u || compression == 32946u) {
    if (bc < 6u)
      return false;
    uint32_t cmf = (uint32_t)p[0];
    uint32_t flg = (uint32_t)p[1];
    return (cmf & 0x0Fu) == 8u && (cmf >> 4) <= 7u && (flg & 0x20u) == 0u &&
           (((cmf << 8) | flg) % 31u) == 0u;
  }
  if (compression == 7u) {
    return bc >= 4u && p[0] == 0xFFu && p[1] == 0xD8u && p[bc - 2u] == 0xFFu &&
           p[bc - 1u] == 0xD9u;
  }
  return true;
}

static inline bool bs_tiff_expected_bytes(uint32_t cols, uint64_t rows,
                                          uint64_t bpp, uint64_t *out) {
  if (bpp == 0u || (uint64_t)cols > (UINT64_MAX - 7u) / bpp)
    return false;
  uint64_t row_bytes = ((uint64_t)cols * bpp + 7u) / 8u;
  if (row_bytes != 0u && rows > UINT64_MAX / row_bytes)
    return false;
  *out = row_bytes * rows;
  return true;
}

static inline bool bs_tiff_plane_bpp(const BsTiffField *bps, bool le,
                                     uint32_t spp, uint32_t plane,
                                     uint64_t *out) {
  if (!bps->present) {
    *out = 1u;
    return true;
  }
  uint32_t idx = (bps->count == 1u) ? 0u : plane;
  if (idx >= spp && bps->count != 1u)
    return false;
  uint32_t v = 0u;
  if (!bs_tiff_read_uint(bps, idx, le, &v) || v == 0u || v > 64u)
    return false;
  *out = (uint64_t)v;
  return true;
}

static inline bool bs_tiff_total_bpp(const BsTiffField *bps, bool le,
                                     uint32_t spp, uint64_t *out) {
  if (!bps->present) {
    *out = (uint64_t)spp;
    return true;
  }
  if ((bps->type != 3u && bps->type != 4u) || bps->count == 0u)
    return false;
  if (bps->count == 1u) {
    uint32_t v = 0u;
    if (!bs_tiff_read_uint(bps, 0u, le, &v) || v == 0u || v > 64u)
      return false;
    *out = (uint64_t)v * (uint64_t)spp;
    return true;
  }
  if (bps->count < spp)
    return false;
  uint64_t sum = 0u;
  for (uint32_t i = 0u; i < spp; i++) {
    uint32_t v = 0u;
    if (!bs_tiff_read_uint(bps, i, le, &v) || v == 0u || v > 64u)
      return false;
    sum += (uint64_t)v;
  }
  *out = sum;
  return true;
}

static inline bool bs_tiff_check_chunks(
    const uint8_t *data, size_t len, bool le, const BsTiffField *offs,
    const BsTiffField *cnts, const BsTiffField *bps, uint32_t spp,
    uint32_t planar, uint64_t total_bpp, uint32_t cols, uint64_t full_rows,
    uint64_t last_rows, uint64_t per_plane, uint32_t compression,
    bool check_len) {
  if (!offs->present || !cnts->present || offs->count == 0u ||
      offs->count != cnts->count)
    return false;
  if ((offs->type != 3u && offs->type != 4u) ||
      (cnts->type != 3u && cnts->type != 4u))
    return false;
  uint64_t planes = (planar == 2u) ? (uint64_t)spp : 1u;
  if (per_plane == 0u || per_plane > (uint64_t)UINT32_MAX / planes ||
      (uint64_t)offs->count != per_plane * planes)
    return false;
  for (uint32_t i = 0u; i < offs->count; i++) {
    uint32_t off = 0u, bc = 0u;
    if (!bs_tiff_read_uint(offs, i, le, &off) ||
        !bs_tiff_read_uint(cnts, i, le, &bc))
      return false;
    if (bc == 0u || (uint64_t)off > (uint64_t)len ||
        (uint64_t)bc > (uint64_t)len - (uint64_t)off)
      return false;
    uint64_t bpp = total_bpp;
    if (planar == 2u &&
        !bs_tiff_plane_bpp(bps, le, spp, (uint32_t)((uint64_t)i / per_plane),
                           &bpp))
      return false;
    uint64_t in_plane = (uint64_t)i % per_plane;
    uint64_t rows = (in_plane + 1u == per_plane) ? last_rows : full_rows;
    uint64_t expected = 0u;
    if (!bs_tiff_expected_bytes(cols, rows, bpp, &expected))
      return false;
    if (!bs_tiff_chunk_valid(data + off, (size_t)bc, compression, check_len,
                             expected))
      return false;
  }
  return true;
}

static inline bool bs_tiff_ifd_valid(const uint8_t *data, size_t len, bool le,
                                     uint32_t ifd_off, uint32_t max_dim,
                                     uint64_t max_pixels, uint32_t *next_out) {
  if (ifd_off < 8u || (uint64_t)ifd_off > (uint64_t)len ||
      len - (size_t)ifd_off < 2u)
    return false;
  uint16_t entry_count = bs_tiff_u16(data + ifd_off, le);
  if (entry_count == 0u)
    return false;
  size_t entries_bytes = (size_t)entry_count * 12u;
  if (len - (size_t)ifd_off - 2u < entries_bytes + 4u)
    return false;
  const uint8_t *entries = data + ifd_off + 2u;
  *next_out = bs_tiff_u32(entries + entries_bytes, le);

  uint32_t width = 0u, height = 0u, compression = 1u, photometric = 0u;
  uint32_t spp = 1u, rps = 0xFFFFFFFFu, planar = 1u, tile_w = 0u, tile_h = 0u;
  BsTiffField bps = {0}, strip_offs = {0}, strip_cnts = {0};
  BsTiffField tile_offs = {0}, tile_cnts = {0};

  for (uint32_t i = 0u; i < (uint32_t)entry_count; i++) {
    const uint8_t *e = entries + (size_t)i * 12u;
    uint16_t tag = bs_tiff_u16(e, le);
    uint16_t type = bs_tiff_u16(e + 2u, le);
    uint32_t count = bs_tiff_u32(e + 4u, le);
    uint32_t elem = bs_tiff_type_size(type);
    if (elem == 0u)
      return false;
    uint64_t total_bytes = (uint64_t)count * (uint64_t)elem;
    const uint8_t *vptr = e + 8u;
    if (total_bytes > 4u) {
      uint32_t off = bs_tiff_u32(e + 8u, le);
      if ((uint64_t)off > (uint64_t)len ||
          total_bytes > (uint64_t)len - (uint64_t)off)
        return false;
      vptr = data + off;
    }
    BsTiffField f = {vptr, count, type, true};
    switch (tag) {
    case 256u:
      if (!bs_tiff_read_scalar(&f, le, &width)) return false;
      break;
    case 257u:
      if (!bs_tiff_read_scalar(&f, le, &height)) return false;
      break;
    case 258u: bps = f; break;
    case 259u:
      if (!bs_tiff_read_scalar(&f, le, &compression)) return false;
      break;
    case 262u:
      if (!bs_tiff_read_scalar(&f, le, &photometric)) return false;
      break;
    case 273u: strip_offs = f; break;
    case 277u:
      if (!bs_tiff_read_scalar(&f, le, &spp)) return false;
      break;
    case 278u:
      if (!bs_tiff_read_scalar(&f, le, &rps)) return false;
      break;
    case 279u: strip_cnts = f; break;
    case 284u:
      if (!bs_tiff_read_scalar(&f, le, &planar)) return false;
      break;
    case 322u:
      if (!bs_tiff_read_scalar(&f, le, &tile_w)) return false;
      break;
    case 323u:
      if (!bs_tiff_read_scalar(&f, le, &tile_h)) return false;
      break;
    case 324u: tile_offs = f; break;
    case 325u: tile_cnts = f; break;
    default: break;
    }
  }

  if (width == 0u || height == 0u || spp == 0u ||
      (planar != 1u && planar != 2u))
    return false;
  if ((max_dim != 0u && (width > max_dim || height > max_dim)) ||
      (max_pixels != 0u && (uint64_t)width * (uint64_t)height > max_pixels))
    return false;
  uint64_t total_bpp = 0u;
  if (!bs_tiff_total_bpp(&bps, le, spp, &total_bpp))
    return false;

  bool has_strips = strip_offs.present || strip_cnts.present;
  bool has_tiles = tile_offs.present || tile_cnts.present;
  if (has_strips == has_tiles)
    return false;
  // Subsampled YCbCr (PhotometricInterpretation 6) packs fewer bytes than width * bpp.
  bool check_len = (photometric != 6u);
  if (has_strips) {
    if (rps == 0u)
      return false;
    uint64_t eff_rps = (rps > height) ? (uint64_t)height : (uint64_t)rps;
    uint64_t per_plane = ((uint64_t)height + eff_rps - 1u) / eff_rps;
    uint64_t last_rows = (uint64_t)height - (per_plane - 1u) * eff_rps;
    return bs_tiff_check_chunks(data, len, le, &strip_offs, &strip_cnts, &bps,
                                spp, planar, total_bpp, width, eff_rps,
                                last_rows, per_plane, compression, check_len);
  }
  if (tile_w == 0u || tile_h == 0u)
    return false;
  uint64_t tx = ((uint64_t)width + (uint64_t)tile_w - 1u) / (uint64_t)tile_w;
  uint64_t ty = ((uint64_t)height + (uint64_t)tile_h - 1u) / (uint64_t)tile_h;
  if (tx > (uint64_t)UINT32_MAX / ty)
    return false;
  return bs_tiff_check_chunks(data, len, le, &tile_offs, &tile_cnts, &bps, spp,
                              planar, total_bpp, tile_w, (uint64_t)tile_h,
                              (uint64_t)tile_h, tx * ty, compression,
                              check_len);
}

static inline bool bs_tiff_valid(const uint8_t *data, size_t len,
                                 uint32_t max_dim, uint64_t max_pixels) {
  if (!bs_is_tiff(data, len) || len < 8u)
    return false;
  bool le = (data[0] == 'I');
  uint32_t ifd_off = bs_tiff_u32(data + 4u, le);
  uint32_t seen[BS_TIFF_MAX_IFDS];
  uint32_t count = 0u;
  while (ifd_off != 0u && count < BS_TIFF_MAX_IFDS) {
    for (uint32_t i = 0u; i < count; i++) {
      if (seen[i] == ifd_off)
        return false;
    }
    seen[count] = ifd_off;
    uint32_t next_off = 0u;
    // WIC decodes frame 0 in image.c, so apply caller caps to IFD 0 and still
    // validate framing/bounds across subsequent IFDs in the chain.
    uint32_t md = (count == 0u) ? max_dim : 0u;
    uint64_t mp = (count == 0u) ? max_pixels : 0u;
    if (!bs_tiff_ifd_valid(data, len, le, ifd_off, md, mp, &next_off))
      return false;
    count++;
    ifd_off = next_off;
  }
  return count > 0u;
}

#endif
