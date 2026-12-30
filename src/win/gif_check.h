// Zero-dependency, portable C23 GIF structural and LZW validator for Windows WIC callers.
// WIC silently accepts truncated or corrupt GIFs and fills missing pixels with black.
// Validates the GIF87a/GIF89a header, Logical Screen Descriptor, caller dimension/pixel
// caps, global/local color tables, extension and image sub-block framing, each frame's
// LZW bitstream (exact decoded pixel count, valid dictionary codes, and EOI), at least
// one image frame, and the trailing 0x3B trailer at EOF with no heap allocation.
#ifndef BLOODSHOT_WIN_GIF_CHECK_H
#define BLOODSHOT_WIN_GIF_CHECK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static inline bool bs_is_gif(const uint8_t *data, size_t len) {
  return data != NULL && len >= 6u && data[0] == 'G' && data[1] == 'I' &&
         data[2] == 'F' && data[3] == '8' &&
         (data[4] == '7' || data[4] == '9') && data[5] == 'a';
}

static inline uint16_t bs_gif_le16(const uint8_t *p) {
  return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
}

static inline bool bs_gif_dims_ok(uint32_t w, uint32_t h, uint32_t max_dim,
                                  uint64_t max_pixels) {
  if (w == 0u || h == 0u)
    return false;
  if (max_dim != 0u && (w > max_dim || h > max_dim))
    return false;
  if (max_pixels != 0u && (uint64_t)w * (uint64_t)h > max_pixels)
    return false;
  return true;
}

static inline bool bs_gif_skip_subblocks(const uint8_t *data, size_t len,
                                         size_t *pos_io) {
  size_t pos = *pos_io;
  while (pos < len) {
    uint8_t blk = data[pos++];
    if (blk == 0u) {
      *pos_io = pos;
      return true;
    }
    if ((size_t)blk > len - pos)
      return false;
    pos += (size_t)blk;
  }
  return false;
}

// Validates one GIF image's LZW sub-block stream without allocating or storing
// pixels: tracks only each dictionary entry's decoded length (at most 4096).
static inline bool bs_gif_lzw_valid(const uint8_t *data, size_t len,
                                    size_t *pos_io, uint8_t min_code,
                                    uint64_t expected_px) {
  if (min_code < 2u || min_code > 11u)
    return false;
  uint16_t code_len[4096];
  const uint32_t clear_code = 1u << min_code;
  const uint32_t eoi_code = clear_code + 1u;
  uint32_t code_size = (uint32_t)min_code + 1u;
  uint32_t next_code = clear_code + 2u;
  uint32_t prev_len = 0u;
  uint32_t bit_buf = 0u;
  uint32_t bit_cnt = 0u;
  uint64_t decoded_px = 0u;
  size_t total_bytes = 0u;
  bool saw_eoi = false;
  size_t pos = *pos_io;

  while (pos < len) {
    uint8_t blk = data[pos++];
    if (blk == 0u) {
      *pos_io = pos;
      return total_bytes > 0u && saw_eoi && decoded_px == expected_px;
    }
    if ((size_t)blk > len - pos)
      return false;
    total_bytes += (size_t)blk;
    for (size_t i = 0u; i < (size_t)blk && !saw_eoi; i++) {
      bit_buf |= (uint32_t)data[pos + i] << bit_cnt;
      bit_cnt += 8u;
      while (bit_cnt >= code_size) {
        uint32_t code = bit_buf & ((1u << code_size) - 1u);
        bit_buf >>= code_size;
        bit_cnt -= code_size;
        if (code == clear_code) {
          code_size = (uint32_t)min_code + 1u;
          next_code = clear_code + 2u;
          prev_len = 0u;
          continue;
        }
        if (code == eoi_code) {
          saw_eoi = true;
          break;
        }
        uint32_t cur_len = 0u;
        if (code < clear_code) {
          cur_len = 1u;
        } else if (code < next_code) {
          cur_len = (uint32_t)code_len[code];
        } else if (code == next_code && prev_len > 0u) {
          cur_len = prev_len + 1u;
        } else {
          return false;
        }
        if ((uint64_t)cur_len > expected_px - decoded_px)
          return false;
        decoded_px += (uint64_t)cur_len;
        if (prev_len > 0u && next_code < 4096u) {
          code_len[next_code] = (uint16_t)(prev_len + 1u);
          next_code++;
          if (next_code == (1u << code_size) && code_size < 12u)
            code_size++;
        }
        prev_len = cur_len;
      }
    }
    pos += (size_t)blk;
  }
  return false;
}

static inline bool bs_gif_valid(const uint8_t *data, size_t len,
                                uint32_t max_dim, uint64_t max_pixels) {
  if (!bs_is_gif(data, len) || len < 13u)
    return false;
  uint32_t screen_w = bs_gif_le16(data + 6u);
  uint32_t screen_h = bs_gif_le16(data + 8u);
  if (!bs_gif_dims_ok(screen_w, screen_h, max_dim, max_pixels))
    return false;
  uint8_t packed = data[10u];
  size_t pos = 13u;
  if ((packed & 0x80u) != 0u) {
    size_t gct_bytes = 3u * ((size_t)1u << ((packed & 0x07u) + 1u));
    if (gct_bytes > len - pos)
      return false;
    pos += gct_bytes;
  }
  bool saw_image = false;
  while (pos < len) {
    uint8_t intro = data[pos++];
    if (intro == 0x3Bu)
      return saw_image && pos == len;
    if (intro == 0x21u) {
      if (pos >= len)
        return false;
      uint8_t label = data[pos++];
      if (label == 0xF9u) {
        // Graphic Control Extension is always a single 4-byte sub-block + 0x00.
        if (len - pos < 6u || data[pos] != 4u || data[pos + 5u] != 0u)
          return false;
        pos += 6u;
      } else if (!bs_gif_skip_subblocks(data, len, &pos)) {
        return false;
      }
    } else if (intro == 0x2Cu) {
      if (len - pos < 9u)
        return false;
      uint32_t img_w = bs_gif_le16(data + pos + 4u);
      uint32_t img_h = bs_gif_le16(data + pos + 6u);
      uint8_t ipacked = data[pos + 8u];
      pos += 9u;
      if (!bs_gif_dims_ok(img_w, img_h, max_dim, max_pixels))
        return false;
      if ((ipacked & 0x80u) != 0u) {
        size_t lct_bytes = 3u * ((size_t)1u << ((ipacked & 0x07u) + 1u));
        if (lct_bytes > len - pos)
          return false;
        pos += lct_bytes;
      }
      if (pos >= len)
        return false;
      uint8_t min_code = data[pos++];
      uint64_t expected_px = (uint64_t)img_w * (uint64_t)img_h;
      if (!bs_gif_lzw_valid(data, len, &pos, min_code, expected_px))
        return false;
      saw_image = true;
    } else {
      return false;
    }
  }
  return false;
}

#endif
