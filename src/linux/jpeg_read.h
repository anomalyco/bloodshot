// Full-range sRGB RGBA8 JPEG decoder for Linux using the already-linked
// libavcodec (MJPEG), libswscale, and libexif libraries. Included only by
// src/linux/image.c; all helpers are internal to that translation unit.
#ifndef BLOODSHOT_LINUX_JPEG_READ_H
#define BLOODSHOT_LINUX_JPEG_READ_H

#include <libavcodec/avcodec.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
#include <libexif/exif-data.h>
#include <libswscale/swscale.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static bool bs_is_jpeg(const uint8_t *data, size_t size) {
  return data && size >= 3u && data[0] == 0xFFu && data[1] == 0xD8u &&
         data[2] == 0xFFu;
}

static bool bs_jpeg_has_eoi(const uint8_t *data, size_t size) {
  return size >= 4u && data[size - 2u] == 0xFFu && data[size - 1u] == 0xD9u;
}

// Reads EXIF IFD0 orientation (1..8) from APP1 segments preceding SOS.
// Returns 1 when no orientation tag is present, or 0 on missing EOI,
// malformed markers, or EOI before SOS.
static unsigned bs_jpeg_orientation(const uint8_t *data, size_t size) {
  if (!bs_is_jpeg(data, size) || !bs_jpeg_has_eoi(data, size))
    return 0u;
  unsigned result = 1u;
  size_t pos = 2u;
  while (pos < size) {
    if (data[pos] != 0xFFu)
      return 0u;
    while (pos < size && data[pos] == 0xFFu)
      pos++;
    if (pos >= size)
      return 0u;
    const uint8_t marker = data[pos++];
    if (marker == 0xDAu)
      return result;
    if (marker == 0xD9u || marker == 0x00u || marker == 0xD8u)
      return 0u;
    // Standalone markers without a length field (TEM, RST0..RST7).
    if (marker == 0x01u || (marker >= 0xD0u && marker <= 0xD7u))
      continue;
    if (size - pos < 2u)
      return 0u;
    const uint32_t seg_len =
        ((uint32_t)data[pos] << 8) | (uint32_t)data[pos + 1u];
    if (seg_len < 2u || seg_len > size - pos)
      return 0u;
    const uint8_t *payload = data + pos + 2u;
    const uint32_t payload_len = seg_len - 2u;
    if (marker == 0xE1u && payload_len >= 6u &&
        !memcmp(payload, "Exif\0\0", 6u)) {
      ExifData *ex = exif_data_new_from_data(payload, payload_len);
      if (ex) {
        ExifContent *ifd0 = ex->ifd[EXIF_IFD_0];
        ExifEntry *e =
            ifd0 ? exif_content_get_entry(ifd0, EXIF_TAG_ORIENTATION) : NULL;
        if (e && e->data && e->size >= 2u)
          result = exif_get_short(e->data, exif_data_get_byte_order(ex));
        exif_data_unref(ex);
      }
    }
    pos += seg_len;
  }
  return 0u;
}

// Normalises legacy full-range YUVJ* pixel formats to their YUV* counterparts
// so libswscale handles both FFmpeg 6.x (YUVJ*) and FFmpeg 8.x (YUV* +
// AVCOL_RANGE_JPEG) uniformly without emitting runtime deprecation warnings.
static enum AVPixelFormat bs_jpeg_src_fmt(enum AVPixelFormat fmt,
                                          bool *force_full_range) {
  switch (fmt) {
  case AV_PIX_FMT_YUVJ420P:
    *force_full_range = true;
    return AV_PIX_FMT_YUV420P;
  case AV_PIX_FMT_YUVJ422P:
    *force_full_range = true;
    return AV_PIX_FMT_YUV422P;
  case AV_PIX_FMT_YUVJ444P:
    *force_full_range = true;
    return AV_PIX_FMT_YUV444P;
  case AV_PIX_FMT_YUVJ440P:
    *force_full_range = true;
    return AV_PIX_FMT_YUV440P;
  case AV_PIX_FMT_YUVJ411P:
    *force_full_range = true;
    return AV_PIX_FMT_YUV411P;
  default:
    return fmt;
  }
}

// Decodes a complete JPEG buffer into a newly malloc'd opaque (alpha = 255)
// straight-alpha sRGB RGBA8 buffer using full-range JFIF BT.601 conversion.
static uint8_t *bs_jpeg_decode_rgba(const uint8_t *data, size_t size,
                                    uint64_t max_pixels, unsigned *out_w,
                                    unsigned *out_h) {
  if (!bs_is_jpeg(data, size) || !bs_jpeg_has_eoi(data, size) || !max_pixels ||
      max_pixels > (uint64_t)INT64_MAX || !out_w || !out_h ||
      size > (size_t)(INT_MAX - AV_INPUT_BUFFER_PADDING_SIZE))
    return NULL;

  const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_MJPEG);
  AVCodecContext *ctx = codec ? avcodec_alloc_context3(codec) : NULL;
  AVFrame *frame = av_frame_alloc();
  AVPacket *pkt = av_packet_alloc();
  struct SwsContext *sws = NULL;
  uint8_t *pixels = NULL;
  uint8_t *result = NULL;
  if (!ctx || !frame || !pkt)
    goto done;

  ctx->thread_count = 1;
  ctx->max_pixels = (int64_t)max_pixels;
  ctx->err_recognition = AV_EF_EXPLODE;
  if (avcodec_open2(ctx, codec, NULL) < 0 || av_new_packet(pkt, (int)size) < 0)
    goto done;
  memcpy(pkt->data, data, size);
  memset(pkt->data + size, 0, AV_INPUT_BUFFER_PADDING_SIZE);

  if (avcodec_send_packet(ctx, pkt) < 0)
    goto done;
  int rc = avcodec_receive_frame(ctx, frame);
  if (rc == AVERROR(EAGAIN)) {
    if (avcodec_send_packet(ctx, NULL) < 0)
      goto done;
    rc = avcodec_receive_frame(ctx, frame);
  }
  if (rc < 0 || (frame->flags & AV_FRAME_FLAG_CORRUPT) != 0 ||
      frame->format == AV_PIX_FMT_NONE || frame->width <= 0 ||
      frame->height <= 0)
    goto done;

  const uint64_t w = (uint64_t)frame->width;
  const uint64_t h = (uint64_t)frame->height;
  if (w > (uint64_t)(INT_MAX / 4) || h > max_pixels || w > max_pixels / h ||
      w * h > (uint64_t)(SIZE_MAX / 4u))
    goto done;

  const size_t total = (size_t)(w * h * 4u);
  pixels = malloc(total);
  if (!pixels)
    goto done;

  if (frame->format == AV_PIX_FMT_GRAY8 &&
      frame->color_range != AVCOL_RANGE_MPEG) {
    if (!frame->data[0] || frame->linesize[0] < frame->width)
      goto done;
    for (uint64_t y = 0u; y < h; y++) {
      const uint8_t *src = frame->data[0] + (size_t)y * (size_t)frame->linesize[0];
      uint8_t *dst = pixels + (size_t)y * (size_t)w * 4u;
      for (uint64_t x = 0u; x < w; x++) {
        const uint8_t v = src[x];
        dst[4u * x] = v;
        dst[4u * x + 1u] = v;
        dst[4u * x + 2u] = v;
        dst[4u * x + 3u] = 255u;
      }
    }
  } else {
    bool force_full = false;
    const enum AVPixelFormat src_fmt =
        bs_jpeg_src_fmt((enum AVPixelFormat)frame->format, &force_full);
    const int src_range =
        (force_full || frame->color_range != AVCOL_RANGE_MPEG) ? 1 : 0;
    sws = sws_getContext(frame->width, frame->height, src_fmt, frame->width,
                         frame->height, AV_PIX_FMT_RGBA, SWS_BILINEAR, NULL,
                         NULL, NULL);
    if (!sws)
      goto done;
    const int *coeff = sws_getCoefficients(SWS_CS_ITU601);
    (void)sws_setColorspaceDetails(sws, coeff, src_range, coeff, 1, 0, 1 << 16,
                                   1 << 16);
    uint8_t *dst[4] = {pixels, NULL, NULL, NULL};
    int stride[4] = {frame->width * 4, 0, 0, 0};
    if (sws_scale(sws, (const uint8_t *const *)frame->data, frame->linesize, 0,
                  frame->height, dst, stride) != frame->height)
      goto done;
    for (size_t i = 3u; i < total; i += 4u)
      pixels[i] = 255u;
  }

  *out_w = (unsigned)w;
  *out_h = (unsigned)h;
  result = pixels;
  pixels = NULL;

done:
  free(pixels);
  sws_freeContext(sws);
  av_frame_free(&frame);
  av_packet_free(&pkt);
  avcodec_free_context(&ctx);
  return result;
}

#endif
