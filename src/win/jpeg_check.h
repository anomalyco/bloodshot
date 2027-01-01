// Zero-dependency, portable C23 JPEG structural validator for Windows WIC callers.
// WIC silently accepts JPEGs missing EOI or truncated mid-stream (for example
// after the first scan of a progressive JPEG). Walk marker segments from SOI,
// validate SOF/DRI/SOS framing and caller dimension/pixel caps, scan each
// entropy-coded segment (handling FF 00 byte-stuffing, FF fill bytes, and
// RST0..RST7), and require a structural EOI with no heap allocation.
#ifndef BLOODSHOT_WIN_JPEG_CHECK_H
#define BLOODSHOT_WIN_JPEG_CHECK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static inline bool bs_is_jpeg(const uint8_t *data, size_t len) {
  return data != NULL && len >= 2u && data[0] == 0xFFu && data[1] == 0xD8u;
}

static inline bool bs_jpeg_is_sof(uint8_t marker) {
  return (marker & 0xF0u) == 0xC0u && marker != 0xC4u && marker != 0xC8u &&
         marker != 0xCCu;
}

// Advances *pos_io across one non-empty entropy-coded segment to the leading
// 0xFF of the next real marker (such as DHT, SOS, or EOI).
static inline bool bs_jpeg_scan_entropy(const uint8_t *data, size_t len,
                                        size_t *pos_io) {
  size_t pos = *pos_io;
  size_t entropy_bytes = 0u;
  while (pos < len) {
    if (data[pos] != 0xFFu) {
      entropy_bytes++;
      pos++;
      continue;
    }
    size_t ff_pos = pos;
    while (pos < len && data[pos] == 0xFFu)
      pos++;
    if (pos >= len)
      return false;
    uint8_t code = data[pos];
    if (code == 0x00u) {
      // Byte-stuffing encodes a literal 0xFF as a single 0xFF followed by 0x00.
      if (pos - ff_pos != 1u)
        return false;
      entropy_bytes++;
      pos++;
      continue;
    }
    if (code >= 0xD0u && code <= 0xD7u) {
      pos++;
      continue;
    }
    if (entropy_bytes == 0u)
      return false;
    *pos_io = ff_pos;
    return true;
  }
  return false;
}

// On success limit the decoder to the primary JPEG. Phone photos can append
// another image or a movie after EOI; embedded thumbnails are inside segments.
static inline bool bs_jpeg_primary(const uint8_t *data, size_t *size,
                                   uint32_t max_dim, uint64_t max_pixels) {
  const size_t len = *size;
  if (!bs_is_jpeg(data, len) || len < 4u)
    return false;
  bool saw_sof = false;
  bool saw_sos = false;
  uint8_t sof_components = 0u;
  size_t pos = 2u;
  while (pos < len) {
    if (data[pos] != 0xFFu)
      return false;
    while (pos < len && data[pos] == 0xFFu)
      pos++;
    if (pos >= len)
      return false;
    uint8_t marker = data[pos++];
    if (marker == 0x00u || marker == 0xD8u)
      return false;
    if (marker == 0xD9u) {
      if (!saw_sof || !saw_sos)
        return false;
      *size = pos;
      return true;
    }
    // Standalone markers without a length field (TEM, RST0..RST7).
    if (marker == 0x01u || (marker >= 0xD0u && marker <= 0xD7u))
      continue;
    if (len - pos < 2u)
      return false;
    uint32_t seg_len = ((uint32_t)data[pos] << 8) | (uint32_t)data[pos + 1u];
    if (seg_len < 2u || (size_t)seg_len > len - pos)
      return false;
    const uint8_t *payload = data + pos + 2u;
    uint32_t payload_len = seg_len - 2u;
    pos += (size_t)seg_len;
    if (bs_jpeg_is_sof(marker)) {
      if (saw_sof || payload_len < 6u)
        return false;
      uint8_t prec = payload[0];
      uint32_t h = ((uint32_t)payload[1] << 8) | (uint32_t)payload[2];
      uint32_t w = ((uint32_t)payload[3] << 8) | (uint32_t)payload[4];
      uint8_t nf = payload[5];
      if (!prec || !w || !h || !nf || payload_len != 6u + 3u * (uint32_t)nf)
        return false;
      if ((max_dim && (w > max_dim || h > max_dim)) ||
          (max_pixels && (uint64_t)w * (uint64_t)h > max_pixels))
        return false;
      saw_sof = true;
      sof_components = nf;
    } else if (marker == 0xDDu) {
      if (payload_len != 2u)
        return false;
    } else if (marker == 0xDAu) {
      if (!saw_sof || payload_len < 6u)
        return false;
      uint8_t ns = payload[0];
      if (!ns || ns > 4u || ns > sof_components ||
          payload_len != 4u + 2u * (uint32_t)ns)
        return false;
      if (!bs_jpeg_scan_entropy(data, len, &pos))
        return false;
      saw_sos = true;
    }
  }
  return false;
}

#endif
