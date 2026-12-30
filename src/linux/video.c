// The edit clock is a sorted presentation index, not an FPS estimate. Seek
// to a preceding keyframe and let libavcodec put B frames back in order.
// On Windows the custom AVIO reader pins a share-delete UTF-16 file handle.
#define _GNU_SOURCE
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
#include <string.h>
#if defined(_WIN32)
#include "../win/media_shared.h"
enum { BS_VIDEO_PATH_MAX = BS_MEDIA_PATH_MAX };
#define bs_linux_error bs_media_error
// D3D12 keeps external video slots separate from the static image table.
extern uint64_t blood_ui_upload_external_pixels(uint64_t, uint64_t, const uint8_t *,
                                               uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
static uint64_t bs_host_image(uint64_t host, uint32_t image, const uint8_t *rgba,
                              uint64_t len, uint64_t w, uint64_t h) {
  return blood_ui_upload_external_pixels(host, image & 0x7fffffffu, rgba, len, w, h, w * 4, 0);
}
#else
#include <sys/stat.h>
enum { BS_VIDEO_PATH_MAX = PATH_MAX };
extern uint64_t bs_linux_error(const char *);
#define bs_host_image blood_linux_image
extern uint64_t blood_linux_image(uint64_t, uint64_t, const uint8_t *, uint64_t,
                                  uint64_t, uint64_t);
#endif
#include "../gpu/color_transfer_abi.h"
#include "../take_ipc.h"
#include "video_bind_cache.h"
#include "video_color.h"
extern uint64_t bloodshot_canvas_4x_image(uint64_t, uint32_t,
                                             const uint8_t *, uint64_t,
                                             uint32_t, uint32_t);
enum { SLOTS = 32, MAX_PICTURES = 1 << 24 };
typedef struct {
  int64_t pts, seek_ts;
  uint64_t ns;
} Stamp;
typedef struct {
  uint64_t id, count, duration;
  unsigned w, h, orientation, take;
  int stream;
  AVFormatContext *input;
#ifdef _WIN32
  AVIOContext *io;
#endif
  AVCodecContext *decoder;
  AVFrame *frame;
  AVPacket *packet;
  struct SwsContext *convert;
  bool drain, inter, reversing, bad_trc;
  Stamp *index;
  char *path;
  uint8_t *pixels, *rgba;
  uint64_t reader_id, next_gen, frame_gen, rgba_gen;
  uint32_t rgba_turn;
  int64_t last, seen;
} Movie;
static _Thread_local Movie movies[SLOTS];
static _Thread_local uint64_t serial;

#include "backstep.h"

static Movie *lookup(uint64_t id) {
  Movie *m = movies + id % SLOTS;
  if (!id || m->id != id) {
    bs_linux_error("invalid or closed video handle");
    return NULL;
  }
  return m;
}
static void release(Movie *m) {
  if (m->id && ring.owner==m->id) back_reset();
  if (m->reader_id) bs_video_bind_invalidate_reader(m->reader_id);
  av_frame_free(&m->frame);
  av_packet_free(&m->packet);
  avcodec_free_context(&m->decoder);
  avformat_close_input(&m->input);
#ifdef _WIN32
  if (m->io) {
    bs_media_close((int)(intptr_t)m->io->opaque);
    av_freep(&m->io->buffer);
    avio_context_free(&m->io);
  }
#endif
  sws_freeContext(m->convert);
  free(m->index);
  free(m->path);
  free(m->rgba);
  av_free(m->pixels);
  *m = (Movie){0};
}
void bloodshot_video_close(uint64_t id) {
  Movie *m = lookup(id);
  if (m)
    release(m);
}
uint64_t bloodshot_video_slot_path(uint32_t slot, uint8_t *out, uint64_t cap) {
  if (slot >= (uint32_t)SLOTS || !movies[slot].id || !movies[slot].path)
    return 0;
  size_t len = strlen(movies[slot].path);
  if (len && out && cap >= (uint64_t)len)
    memcpy(out, movies[slot].path, len);
  return (uint64_t)len;
}
static int order(const void *a, const void *b) {
  int64_t x = ((const Stamp *)a)->pts, y = ((const Stamp *)b)->pts;
  return (x > y) - (x < y);
}
static unsigned orientation(AVCodecParameters *p) {
  const AVPacketSideData *sd = av_packet_side_data_get(
      p->coded_side_data, p->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
  if (!sd)
    return 0;
  if (sd->size < 9 * sizeof(int32_t))
    return 8;
  const int32_t *m = (const int32_t *)sd->data;
  static const int turns[][4] = {
      {1, 0, 0, 1}, {0, 1, -1, 0}, {-1, 0, 0, -1}, {0, -1, 1, 0}};
  for (unsigned i = 0; i < 8; i++) {
    const int *r = turns[i % 4];
    int x = i & 4 ? -65536 : 65536;
    if (m[0] == r[0] * x && m[1] == r[1] * 65536 && m[3] == r[2] * x &&
        m[4] == r[3] * 65536)
      return i;
  }
  return 8;
}
#ifdef _WIN32
// FFmpeg's file protocol opens without FILE_SHARE_DELETE. A reader must
// keep seeing the original file while another process publishes a new one.
static int movie_read(void *opaque, uint8_t *dst, int size) {
  int n = _read((int)(intptr_t)opaque, dst, size);
  return n > 0 ? n : n == 0 ? AVERROR_EOF : AVERROR(errno);
}

static int64_t movie_seek(void *opaque, int64_t offset, int whence) {
  int fd = (int)(intptr_t)opaque;
  whence &= ~AVSEEK_FORCE;
  int64_t result = whence == AVSEEK_SIZE ? _filelengthi64(fd) : _lseeki64(fd, offset, whence);
  return result < 0 ? AVERROR(errno) : result;
}
#endif

static bool open_take(Movie *m, const char *path, uint64_t *meta) {
  uint32_t slot;
  if (!bs_take_info(path, &slot, meta)) return false;
  m->take = slot+1;
  m->w = meta[0];
  m->h = meta[1];
  m->count = meta[5];
  m->duration = meta[4];
  m->index = calloc(m->count, sizeof(*m->index));
  if (!m->index) return false;
  for (unsigned i=0;i<m->count;i++)
    m->index[i] = (Stamp){.pts = i, .seek_ts = i, .ns = i*UINT64_C(1000000000)/meta[2]};
  return true;
}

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

static bool open_movie(Movie *m, const char *path, uint64_t *meta) {
  if (!strncmp(path, BS_TAKE_PREFIX, sizeof(BS_TAKE_PREFIX)-1))
    return open_take(m, path, meta);
#if defined(_WIN32)
  int fd = bs_media_open_read(path);
  if (fd < 0) return false;
  int64_t length = _filelengthi64(fd);
  uint8_t *buf = av_malloc(65536);
  if (buf) m->io = avio_alloc_context(buf, 65536, 0, (void *)(intptr_t)fd, movie_read, NULL, movie_seek);
  if (!m->io) {
    av_free(buf);
    bs_media_close(fd);
    return false;
  }
  m->input = avformat_alloc_context();
  if (!m->input || length <= 0) return false;
  uint64_t file_size = (uint64_t)length;
  m->input->pb = m->io;
  m->input->flags |= AVFMT_FLAG_CUSTOM_IO;
#else
  struct stat st;
  if (stat(path, &st) || !S_ISREG(st.st_mode) || !st.st_size)
    return false;
  uint64_t file_size = (uint64_t)st.st_size;
#endif
  AVDictionary *options = NULL;
  av_dict_set(&options, "protocol_whitelist", "file", 0);
  int result = avformat_open_input(&m->input, path, av_find_input_format("mov"),
                                   &options);
  av_dict_free(&options);
  if (result < 0 || avformat_find_stream_info(m->input, NULL) < 0)
    return false;
  const AVCodec *codec = NULL;
  m->stream =
      av_find_best_stream(m->input, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
  if (m->stream < 0 || !codec)
    return false;
  AVStream *s = m->input->streams[m->stream];
  AVCodecParameters *p = s->codecpar;
  m->w = p->width;
  m->h = p->height;
  m->orientation = orientation(p);
  if (!m->w || !m->h || m->w > 8192 || m->h > 8192 ||
      m->w * m->h > 8192 * 4320 || s->time_base.num <= 0 ||
      s->time_base.den <= 0 ||
      (s->duration < 0 && s->duration != AV_NOPTS_VALUE) ||
      s->nb_frames < 0 || s->nb_frames > MAX_PICTURES)
    return false;
  // After mov_fix_index applies an edit list (elst), the stream index holds the
  // exact packets av_read_frame emits (including AV_PKT_FLAG_DISCARD pre-roll
  // and post-roll, excluding whole trimmed GOPs), while s->nb_frames keeps the
  // raw stsz count. Fragmented MP4/MOV files (empty_moov / moof+trun) leave
  // s->nb_frames at 0 (or at only the initial moov count) and may append index
  // entries lazily as av_read_frame parses later fragments (e.g. with sidx).
  int nidx = avformat_index_get_entries_count(s);
  uint64_t initial = nidx > 0 ? (uint64_t)nidx : (uint64_t)s->nb_frames;
  if (initial > MAX_PICTURES)
    return false;
  uint64_t cap = initial > 0 ? initial : 64;
  m->index = calloc(cap, sizeof(Stamp));
  m->packet = av_packet_alloc();
  m->frame = av_frame_alloc();
  m->decoder = avcodec_alloc_context3(codec);
  if (!m->index || !m->packet || !m->decoder || !m->frame ||
      avcodec_parameters_to_context(m->decoder, p) < 0)
    return false;
  m->decoder->thread_count = 2;
  if (avcodec_open2(m->decoder, codec, NULL) < 0)
    return false;
  for (unsigned i = 0; i < m->input->nb_streams; i++)
    if ((int)i != m->stream)
      m->input->streams[i]->discard = AVDISCARD_ALL;
  uint64_t read = 0;
  bool has_key = false;
  int64_t max_pts = 0, max_pts_dur = 0;
  while ((result = av_read_frame(m->input, m->packet)) >= 0) {
    AVPacket *pkt = m->packet;
    if (pkt->stream_index == m->stream) {
      if (read >= MAX_PICTURES || pkt->pts == AV_NOPTS_VALUE ||
          pkt->flags & AV_PKT_FLAG_CORRUPT || pkt->pos < 0 ||
          pkt->size < 0 || (uint64_t)pkt->size > file_size ||
          (uint64_t)pkt->pos > file_size - (uint64_t)pkt->size)
        return false;
      read++;
      if (pkt->flags & AV_PKT_FLAG_KEY) has_key = true;
      else m->inter = true;
      // Drop edit-list pre-roll and post-roll packets from the visible index;
      // libavformat retains them in its seek index so decode() still seeks to
      // and feeds any preceding sync sample.
      if (!(pkt->flags & AV_PKT_FLAG_DISCARD)) {
        if (!has_key) return false;
        if (m->count == cap) {
          if (cap >= MAX_PICTURES) return false;
          uint64_t next = cap <= MAX_PICTURES / 2 ? cap * 2 : MAX_PICTURES;
          Stamp *grown = realloc(m->index, next * sizeof(Stamp));
          if (!grown) return false;
          m->index = grown;
          cap = next;
        }
        if (!m->count || pkt->pts > max_pts) {
          max_pts = pkt->pts;
          max_pts_dur = pkt->duration;
        }
        int64_t seek_ts = pkt->dts != AV_NOPTS_VALUE && pkt->dts < pkt->pts
                              ? pkt->dts
                              : pkt->pts;
        m->index[m->count++] =
            (Stamp){.pts = pkt->pts, .seek_ts = seek_ts, .ns = 0};
      }
    }
    av_packet_unref(pkt);
  }
  int final_nidx = avformat_index_get_entries_count(s);
  uint64_t expected =
      final_nidx > 0 ? (uint64_t)final_nidx : (uint64_t)s->nb_frames;
  if (result != AVERROR_EOF || !m->count || read != expected)
    return false;
  qsort(m->index, m->count, sizeof(Stamp), order);
  bool variable = false;
  for (unsigned i = 1; i < m->count; i++) {
    int64_t ts = m->index[i].pts;
    if (ts <= m->index[i - 1].pts || ts > (__int128)m->index[0].pts + INT64_MAX)
      return false;
    if (!ticks_to_ns(ts - m->index[0].pts, s->time_base, &m->index[i].ns) ||
        m->index[i].ns <= m->index[i - 1].ns)
      return false;
    if (i > 1 && ts - m->index[i - 1].pts != m->index[1].pts - m->index[0].pts)
      variable = true;
  }
  int64_t dur_ticks = 0;
  bool fragmented = read > (uint64_t)s->nb_frames;
  if (!resolve_duration(m, s, max_pts_dur, fragmented, &dur_ticks,
                        &m->duration))
    return false;
  int num, den;
  int64_t ticks = variable || m->count == 1 ? dur_ticks
                                            : m->index[1].pts - m->index[0].pts;
  if (ticks > INT64_MAX / s->time_base.num)
    return false;
  av_reduce(&num, &den,
            (variable || m->count == 1 ? m->count : 1) * s->time_base.den,
            ticks * s->time_base.num, INT_MAX);
  const AVPixFmtDescriptor *fmt = av_pix_fmt_desc_get(p->format);
  meta[0] = m->w;
  meta[1] = m->h;
  meta[2] = num;
  meta[3] = den;
  meta[4] = m->duration;
  meta[5] = m->count;
  meta[6] = 0x42475241;
  meta[7] = fmt && (fmt->flags & AV_PIX_FMT_FLAG_ALPHA);
  meta[8] = __builtin_bswap32(p->codec_tag);
  meta[9] = variable;
  meta[10] = m->orientation == 8 ? 0 : m->orientation & 1 ? m->h : m->w;
  meta[11] = m->orientation == 8 ? 0 : m->orientation & 1 ? m->w : m->h;
  meta[12] = m->orientation;
  m->seen=m->last=-1;
  return m->duration > m->index[m->count - 1].ns;
}
uint64_t bloodshot_video_open_slice(const uint8_t *path, uint64_t len,
                                       uint64_t *meta, uint64_t cap) {
  if (!path || !len || len >= BS_VIDEO_PATH_MAX || memchr(path, 0, len) || !meta ||
      cap < 13)
    return bs_linux_error("invalid movie path");
  char name[BS_VIDEO_PATH_MAX];
  memcpy(name, path, len);
  name[len] = 0;
  for (int i = 0; i < SLOTS; i++) {
    Movie *m = movies + i;
    if (m->id)
      continue;
    if (!open_movie(m, name, meta)) {
      release(m);
      return bs_linux_error("cannot index local MOV or MP4 video");
    }
    if (!m->take) {
      m->path = malloc((size_t)len + 1);
      if (!m->path) {
        release(m);
        return bs_linux_error("out of memory");
      }
      memcpy(m->path, name, (size_t)len + 1);
    }
    m->id = ++serial * SLOTS + i;
    m->reader_id = bs_video_next_reader_id();
    return m->id;
  }
  return bs_linux_error("movie slot limit");
}
uint64_t bloodshot_video_starts(uint64_t id, uint64_t *times,
                                   uint64_t count) {
  Movie *m = lookup(id);
  if (!m || !times || count != m->count)
    return 0;
  for (unsigned i = 0; i < count; i++)
    times[i] = m->index[i].ns;
  return count;
}
uint64_t bloodshot_video_probe(const uint8_t *path, uint64_t len,
                                  uint64_t *timeline, uint64_t words) {
  uint64_t meta[13];
  uint64_t id = bloodshot_video_open_slice(path, len, meta, 13);
  if (!id)
    return 0;
  uint64_t n = 0;
  if (timeline && words > meta[5]) {
    timeline[0] = meta[4];
    n = bloodshot_video_starts(id, timeline + 1, meta[5]);
  }
  bloodshot_video_close(id);
  return n;
}
static unsigned ordinal(Movie *m, uint64_t t) {
  unsigned lo = 0, hi = m->count;
  while (hi - lo > 1) {
    unsigned k = (lo + hi) / 2;
    if (m->index[k].ns > t)
      hi = k;
    else
      lo = k;
  }
  return lo;
}
uint64_t bloodshot_video_ordinal(uint64_t id, uint64_t ns) {
  Movie *m = lookup(id);
  return m ? 1 + ordinal(m, ns) : 0;
}
static bool decode(Movie *m, unsigned i) {
  if (m->last == i)
    return true;
  int64_t pts = m->index[i].pts;
  if (m->last < 0 || m->last > i || i > m->last + 16) {
    // libavformat's MOV demuxer searches its seek index by DTS. Fragmented
    // B-frame MP4s without an edit list keep positive CTTS offsets (PTS > DTS),
    // so seeking by PTS can overshoot onto the next GOP's keyframe.
    if (av_seek_frame(m->input, m->stream, m->index[i].seek_ts,
                      AVSEEK_FLAG_BACKWARD) < 0)
      return false;
    // Finish an in-progress EOF drain before flushing (and drop any lingering
    // output after) so a stale buffered HEVC frame cannot outlive a seek.
    if (m->drain)
      while (avcodec_receive_frame(m->decoder, m->frame) == 0)
        av_frame_unref(m->frame);
    avcodec_flush_buffers(m->decoder);
    while (avcodec_receive_frame(m->decoder, m->frame) == 0)
      av_frame_unref(m->frame);
    m->drain = false;
  }
  m->last = -1;
  m->frame_gen = 0;
  AVFrame *f = m->frame;
  for (;;) {
    int status = avcodec_receive_frame(m->decoder, f);
    if (!status) {
      if (f->flags & AV_FRAME_FLAG_DISCARD)
        continue;
      if (f->best_effort_timestamp < pts) {
        prefetch(m,i);
        continue;
      }
      if (f->best_effort_timestamp != pts || f->width != (int)m->w ||
          f->height != (int)m->h)
        return false;
      break;
    }
    if (status != AVERROR(EAGAIN) || m->drain)
      return false;
    for (;;) {
      AVPacket *p = m->packet;
      int ret = av_read_frame(m->input, p);
      if (ret == AVERROR_EOF) {
        m->drain = true;
        if (avcodec_send_packet(m->decoder, NULL) < 0)
          return false;
        break;
      }
      if (ret < 0)
        return false;
      bool take = p->stream_index == m->stream;
      if (take)
        ret = avcodec_send_packet(m->decoder, p);
      av_packet_unref(p);
      if (ret < 0)
        return false;
      if (take)
        break;
    }
  }
  if (!m->pixels)
    m->pixels = av_malloc(m->w * m->h * 4 + AV_INPUT_BUFFER_PADDING_SIZE);
  if (!m->pixels)
    return false;
  if (!convert(m,m->pixels)) return false;
  m->last=i;
  m->frame_gen=++m->next_gen;
  return true;
}
static int sws_colorspace(enum AVColorSpace space) {
  switch (space) {
  case AVCOL_SPC_BT709:
    return SWS_CS_ITU709;
  case AVCOL_SPC_FCC:
    return SWS_CS_FCC;
  case AVCOL_SPC_BT470BG:
    return SWS_CS_ITU601;
  case AVCOL_SPC_SMPTE170M:
    return SWS_CS_SMPTE170M;
  case AVCOL_SPC_SMPTE240M:
    return SWS_CS_SMPTE240M;
  case AVCOL_SPC_BT2020_NCL:
  case AVCOL_SPC_BT2020_CL:
    return SWS_CS_BT2020;
  default:
    return SWS_CS_DEFAULT;
  }
}
static bool convert(Movie *m,uint8_t *pixels) {
  AVFrame *f=m->frame;
  m->convert =
      sws_getCachedContext(m->convert, m->w, m->h, f->format, m->w, m->h,
                           AV_PIX_FMT_BGRA, SWS_BILINEAR, NULL, NULL, NULL);
  if (!m->convert)
    return false;
  const AVCodecParameters *par =
      m->input ? m->input->streams[m->stream]->codecpar : NULL;
  enum AVColorSpace space = f->colorspace;
  if (space == AVCOL_SPC_UNSPECIFIED && par)
    space = par->color_space;
  enum AVColorRange range = f->color_range;
  if (range == AVCOL_RANGE_UNSPECIFIED && par)
    range = par->color_range;
  const int *coeff = sws_getCoefficients(sws_colorspace(space));
  sws_setColorspaceDetails(m->convert, coeff, range == AVCOL_RANGE_JPEG, coeff,
                           1, 0, 65536, 65536);
  uint8_t *dst[4] = {pixels};
  int stride[4] = {m->w * 4};
  enum AVColorTransferCharacteristic trc = f->color_trc;
  if (trc == AVCOL_TRC_UNSPECIFIED && par)
    trc = par->color_trc;
  enum AVColorPrimaries prim = f->color_primaries;
  if (prim == AVCOL_PRI_UNSPECIFIED && par)
    prim = par->color_primaries;
  m->bad_trc = !bs_video_trc_supported(trc);
  if (m->bad_trc)
    return false;
  if (sws_scale(m->convert, (const uint8_t *const *)f->data, f->linesize, 0,
                m->h, dst, stride) != (int)m->h)
    return false;
  return bs_video_bgra_to_bt709(pixels, (size_t)m->w * m->h, trc, prim,
                                associated(m));
}
// m->last belongs to the forward decoder, not the most recent display.
// A ring hit must not move its cursor or change its current AVFrame.
static Picture present(Movie *m,unsigned i) {
  // The editor can revise this exact ordinal. Neither the decoder cursor
  // nor a backstep cache entry proves the current pose.
  if (m->take) {
    size_t row = 4u*m->w;
    if (!m->pixels) m->pixels = av_malloc(row*m->h);
    if (!bs_take_picture(m->take-1,i,m->pixels,row,row,m->h)) return (Picture){0};
    return (Picture){m->pixels,0,i+1,false};
  }
  const Picture *p=back_step(m,i);
  if (p) {m->seen=i; return *p;}
  if (!decode(m,i)) return (Picture){0};
  m->seen=i;
  return (Picture){m->pixels,m->frame_gen,i+1,associated(m)};
}
uint64_t bloodshot_video_frame_bgra_slice(uint64_t id, uint64_t ns,
                                             uint8_t *dst, uint64_t n) {
  Movie *m = lookup(id);
  if (!m)
    return 0;
  if (!dst || n < m->w * m->h * 4)
    return bs_linux_error("short video BGRA buffer");
  unsigned i = ordinal(m, ns);
  Picture pic=present(m,i);
  if (!pic.pixels)
    return bs_linux_error(m->bad_trc
        ? "unsupported video color transfer; convert or tone-map to BT.709 first"
        : "failed decoding movie picture");
  memcpy(dst, pic.pixels, m->w * m->h * 4);
  return 1 + i;
}
uint64_t bloodshot_video_bind(uint64_t id, uint64_t ns, uint64_t host,
                                 uint64_t high, uint64_t slot, uint32_t turn) {
  Movie *m = lookup(id);
  if (!m)
    return 0;
  if (!slot || slot > 64 || turn >= 8 || (turn && turn != m->orientation))
    return bs_linux_error("invalid movie texture or orientation");
  Picture pic=present(m,ordinal(m,ns));
  if (!pic.pixels)
    return bs_linux_error(m->bad_trc
        ? "unsupported video color transfer; convert or tone-map to BT.709 first"
        : "failed decoding movie picture");
  unsigned w = turn & 1 ? m->h : m->w, h = turn & 1 ? m->w : m->h;
  const bool is_high = high != 0;
  const uint64_t target = is_high ? high : host;
  const uint32_t s = (uint32_t)slot;
  uint64_t hit = bs_video_bind_lookup(is_high, target, s, m->reader_id, pic.gen, turn, w, h);
  if (hit)
    return hit;
  const size_t bytes = (size_t)w * h * 4u;
  if (!(pic.gen && m->rgba && m->rgba_gen == pic.gen && m->rgba_turn == turn)) {
    if (!m->rgba && !(m->rgba = malloc(bytes)))
      return 0;
    for (unsigned y = 0; y < m->h; y++)
      for (unsigned x = 0; x < m->w; x++) {
        unsigned u = x, v = y;
        switch (turn & 3) {
        case 1: u = w - 1 - y; v = x; break;
        case 2: u = w - 1 - x; v = h - 1 - y; break;
        case 3: u = y; v = h - 1 - x; break;
        }
        if (turn & 4) u = w - 1 - u;
        uint8_t *p = pic.pixels + 4 * (y * m->w + x), *q = m->rgba + 4 * (v * w + u);
        q[0] = p[2]; q[1] = p[1]; q[2] = p[0]; q[3] = p[3];
        // Convert associated ProRes only when flagged; the UI expects straight sRGB.
        if (p[3] && p[3] != 255 && pic.associated) {
          for (unsigned k = 0; k < 3; k++) {
            float l = bs_srgb_to_lin(q[k] / 255.f) * 255 / p[3];
            q[k] = lroundf(255 * bs_lin_to_srgb(l));
          }
        }
      }
    m->rgba_gen = pic.gen;
    m->rgba_turn = turn;
  }
  uint64_t token = bs_video_bind_begin(is_high, target, s);
  uint64_t ok = is_high
      ? bloodshot_canvas_4x_image(high, 0x80000000u | s, m->rgba, bytes, w, h)
      : bs_host_image(host, 0x80000000u | s, m->rgba, bytes, w, h);
  if (ok && pic.gen)
    bs_video_bind_record(is_high, target, s, token, m->reader_id, pic.gen, turn, w, h, ok);
  else
    bs_video_bind_invalidate_slot(is_high, target, s);
  return ok;
}