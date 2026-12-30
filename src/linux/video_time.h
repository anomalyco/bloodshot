// Overflow-checked 64-bit timestamp rescaling and stream duration resolution
// for src/linux/video.c (shared by Linux and Windows). Included only by
// src/linux/video.c after Movie is defined; all helpers are TU-internal.
#ifndef BLOODSHOT_LINUX_VIDEO_TIME_H
#define BLOODSHOT_LINUX_VIDEO_TIME_H

// Exact floor(a * b / c) checked against INT64_MAX using only 64-bit arithmetic
// and libavutil so Windows lld-link never references __divti3 or compiler-rt.
static bool rescale_floor_i64(int64_t a, int64_t b, int64_t c, int64_t *out) {
  if (a < 0 || b <= 0 || c <= 0)
    return false;
  // floor(a * b / c) <= INT64_MAX iff a * b < 2^63 * c.
  uint64_t ua = (uint64_t)a, ub = (uint64_t)b, uc = (uint64_t)c;
  uint64_t a0 = ua & 0xffffffffu, a1 = ua >> 32;
  uint64_t b0 = ub & 0xffffffffu, b1 = ub >> 32;
  uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
  uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
  uint64_t lo = (p00 & 0xffffffffu) | (mid << 32);
  uint64_t lim_hi = uc >> 1, lim_lo = uc << 63;
  if (hi > lim_hi || (hi == lim_hi && lo >= lim_lo))
    return false;
  int64_t v = av_rescale_rnd(a, b, c, AV_ROUND_DOWN);
  if (v < 0)
    return false;
  *out = v;
  return true;
}

static bool ticks_to_ns(int64_t ticks, AVRational tb, uint64_t *out) {
  if (ticks < 0 || tb.num <= 0 || tb.den <= 0)
    return false;
  int64_t v = 0;
  if (!rescale_floor_i64(ticks, (int64_t)tb.num * 1000000000, tb.den, &v))
    return false;
  *out = (uint64_t)v;
  return true;
}

static int64_t rate_step_ticks(AVRational rate, AVRational tb) {
  if (rate.num <= 0 || rate.den <= 0 || tb.num <= 0 || tb.den <= 0)
    return 0;
  int64_t num = (int64_t)rate.den * tb.den;
  int64_t den = (int64_t)rate.num * tb.num;
  return num / den;
}

// FFmpeg's MOV demuxer derives s->duration from DTS (stts), which can lag the
// final PTS when a VFR stream with B-frames ends on a wide step. On fragmented
// files with sidx, it also sets s->duration to earliest_presentation_time plus
// subsegment durations, leaving a positive initial PTS in the duration after
// open_movie rebases timestamps to index[0].pts. Keep s->duration verbatim when
// it clears the last visible frame (and, for fragmented streams starting above
// PTS 0, does not exceed the rebased packet presentation end); otherwise derive
// the presentation end from the last frame's packet duration (falling back to
// single-stream container duration, previous step, or stream frame rate only
// when the packet duration is unknown).
static bool resolve_duration(const Movie *m, const AVStream *s,
                             int64_t last_pkt_dur, bool fragmented,
                             int64_t *dur_ticks, uint64_t *dur_ns) {
  uint64_t last_ns = m->index[m->count - 1].ns;
  int64_t last_span = m->index[m->count - 1].pts - m->index[0].pts;
  bool sidx_shifted = fragmented && m->index[0].pts > 0 && last_pkt_dur > 0 &&
                      last_pkt_dur <= INT64_MAX - last_span &&
                      s->duration > last_span + last_pkt_dur;
  if (s->duration > 0 && !sidx_shifted) {
    uint64_t ns = 0;
    if (!ticks_to_ns(s->duration, s->time_base, &ns))
      return false;
    if (ns > last_ns) {
      *dur_ticks = s->duration;
      *dur_ns = ns;
      return true;
    }
  }
  int64_t tail = last_pkt_dur > 0 ? last_pkt_dur : 0;
  if (tail <= 0 && m->input->nb_streams == 1 && m->input->duration > 0) {
    int64_t fmt_ticks = 0;
    if (rescale_floor_i64(m->input->duration, s->time_base.den,
                          (int64_t)AV_TIME_BASE * s->time_base.num,
                          &fmt_ticks) &&
        fmt_ticks > last_span)
      tail = fmt_ticks - last_span;
  }
  if (tail <= 0 && m->count > 1)
    tail = m->index[m->count - 1].pts - m->index[m->count - 2].pts;
  if (tail <= 0)
    tail = rate_step_ticks(s->avg_frame_rate, s->time_base);
  if (tail <= 0)
    tail = rate_step_ticks(s->r_frame_rate, s->time_base);
  if (tail <= 0 || tail > INT64_MAX - last_span)
    return false;
  int64_t total = last_span + tail;
  uint64_t ns = 0;
  if (!ticks_to_ns(total, s->time_base, &ns) || ns <= last_ns)
    return false;
  *dur_ticks = total;
  *dur_ns = ns;
  return true;
}

#endif
