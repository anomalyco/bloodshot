// Private camera-frame decode and Rec.709-to-linear helpers for linear.c.
#pragma once

static AVFrame *picture(Camera *c, uint64_t index) {
  if (!c->decoder)
    return NULL;
  AVStream *s = c->input->streams[c->stream];
  if (index >= (uint64_t)s->nb_frames)
    return NULL;
  if (index + 1 < c->next) {
    if (av_seek_frame(c->input, c->stream,
                      s->start_time == AV_NOPTS_VALUE ? 0 : s->start_time,
                      AVSEEK_FLAG_BACKWARD) < 0)
      return NULL;
    // Finish an in-progress EOF drain before flushing (and drop any lingering
    // output after): FFmpeg 8.1's single-threaded HEVC decoder can otherwise
    // emit a stale buffered frame from the prior drain on the next receive.
    if (c->draining)
      while (avcodec_receive_frame(c->decoder, c->frame) == 0)
        av_frame_unref(c->frame);
    avcodec_flush_buffers(c->decoder);
    while (avcodec_receive_frame(c->decoder, c->frame) == 0)
      av_frame_unref(c->frame);
    c->next = 0;
    c->draining = false;
  }
  AVFrame *f = c->frame;
  while (c->next <= index) {
    int status = avcodec_receive_frame(c->decoder, f);
    if (!status) {
      if (f->format != AV_PIX_FMT_YUV420P10LE || f->width != (int)sc.w ||
          f->height != (int)sc.h || f->color_primaries != AVCOL_PRI_BT709 ||
          f->color_trc != AVCOL_TRC_BT709 || f->colorspace != AVCOL_SPC_BT709 ||
          (f->chroma_location != AVCHROMA_LOC_LEFT &&
           f->chroma_location != AVCHROMA_LOC_CENTER) ||
          (f->color_range != AVCOL_RANGE_MPEG &&
           f->color_range != AVCOL_RANGE_JPEG) ||
          (f->flags & AV_FRAME_FLAG_INTERLACED))
        return NULL;
      if (s->start_time != AV_NOPTS_VALUE &&
          f->best_effort_timestamp !=
              s->start_time + av_rescale_q((int64_t)c->next,
                                           (AVRational){(int)sc.den, (int)sc.num},
                                           s->time_base))
        return NULL;
      c->next++;
      continue;
    }
    if (status != AVERROR(EAGAIN) || c->draining)
      return NULL;
    while (1) {
      int ret = av_read_frame(c->input, c->packet);
      if (ret == AVERROR_EOF) {
        c->draining = true;
        if (avcodec_send_packet(c->decoder, NULL) < 0)
          return NULL;
        break;
      }
      if (ret < 0)
        return NULL;
      bool video = c->packet->stream_index == c->stream;
      if (video)
        ret = avcodec_send_packet(c->decoder, c->packet);
      av_packet_unref(c->packet);
      if (ret < 0)
        return NULL;
      if (video)
        break;
    }
  }
  return f;
}

static float sample_plane(AVFrame *f, int plane, int x, int y) {
  return ((uint16_t *)(f->data[plane] + (ptrdiff_t)y * f->linesize[plane]))[x];
}

static float chroma_plane(AVFrame *f, int plane, int x, int y) {
  float u = fmaxf(0, (x - (f->chroma_location == AVCHROMA_LOC_LEFT ? 0 : .5f)) * .5f);
  float v = fmaxf(0, (y - .5f) * .5f);
  int i = (int)u, j = (int)v;
  int a = i + 1 < (f->width + 1) / 2 ? i + 1 : i;
  int b = j + 1 < (f->height + 1) / 2 ? j + 1 : j;
  u -= (float)i;
  v -= (float)j;
  float top = sample_plane(f, plane, i, j) * (1 - u) + sample_plane(f, plane, a, j) * u;
  float bottom = sample_plane(f, plane, i, b) * (1 - u) + sample_plane(f, plane, a, b) * u;
  return (top * (1 - v) + bottom * v - 512) / (f->color_range == AVCOL_RANGE_JPEG ? 1023 : 896);
}

static BsHalf rec709_to_light(float v) {
  float x = fabsf(v);
  return bs_half_from_float(copysignf(x < .081242858f
                                          ? x / 4.5f
                                          : powf((x + .099296827f) / 1.099296827f, 1.0f / .45f),
                                      v));
}

static BsHalf *decode_camera_half(AVFrame *f) {
  BsHalf *buf = malloc((size_t)sc.w * sc.h * 4 * sizeof(BsHalf));
  if (!buf)
    return NULL;
  for (unsigned y = 0; y < sc.h; y++) {
    for (unsigned x = 0; x < sc.w; x++) {
      size_t i = ((size_t)y * sc.w + x) * 4;
      float code = sample_plane(f, 0, (int)x, (int)y);
      float l = f->color_range == AVCOL_RANGE_JPEG ? code / 1023.0f : (code - 64.0f) / 876.0f;
      float u = chroma_plane(f, 1, (int)x, (int)y);
      float v = chroma_plane(f, 2, (int)x, (int)y);
      buf[i + 0] = rec709_to_light(l + 1.5748f * v);
      buf[i + 1] = rec709_to_light(l - .187324273f * u - .468124273f * v);
      buf[i + 2] = rec709_to_light(l + 1.8556f * u);
      buf[i + 3] = bs_half_from_float(1.0f);
    }
  }
  return buf;
}
