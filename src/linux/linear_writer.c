// Opt-in signed HALF project → straight, video-range BT.709 ProRes 4444.
// No BGRA8 staging. prores_ks takes planar 10-bit YUVA; neither a decoder
// reporting 12-bit nor a 16-bit alpha bitstream makes this a 16-bit master.
#define _GNU_SOURCE
#include "linear_writer.h"
#include "rows.h"
#include <errno.h>
#include <fcntl.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct LinearMovie {
  int dir, fd;
  dev_t device;
  ino_t inode;
  char folder[PATH_MAX], name[NAME_MAX+1], partial[48];
  AVFormatContext *out;
  AVCodecContext *codec;
  AVFrame *frame;
  AVPacket *packet;
  int64_t sent, emitted;
  bool sealed;
};

static bool failed(char *err, size_t cap, const char *what, int code) {
  snprintf(err, cap, "linear ProRes: %s%s%s", what, code ? ": " : "", code ? av_err2str(code) : "");
  return false;
}

static bool still_ours(const LinearMovie *m) {
  struct stat st;
  return *m->partial && !fstatat(m->dir, m->partial, &st, AT_SYMLINK_NOFOLLOW) &&
         S_ISREG(st.st_mode) && st.st_dev == m->device && st.st_ino == m->inode;
}

void bs_master_close(LinearMovie *m) {
  if (!m) return;
  av_frame_free(&m->frame);
  av_packet_free(&m->packet);
  avcodec_free_context(&m->codec);
  if (m->out && m->out->pb) {
    av_freep(&m->out->pb->buffer);
    avio_context_free(&m->out->pb);
  }
  avformat_free_context(m->out);
  if (m->fd >= 0) close(m->fd);
  if (m->dir >= 0) {
    if (still_ours(m)) unlinkat(m->dir, m->partial, 0);
    close(m->dir);
  }
  free(m);
}

// Retain the exclusive descriptor until drain. No reopen of a filename
// by the muxer, no following links and no truncation of an existing stage.
static int send_bytes(void *opaque, const uint8_t *data, int len) {
  LinearMovie *m = opaque;
  for (int at = 0; at < len;) {
    ssize_t n = write(m->fd, data+at, len-at);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return AVERROR(n < 0 ? errno : EIO);
    at += n;
  }
  return len;
}

static int64_t seek_bytes(void *opaque, int64_t offset, int whence) {
  LinearMovie *m = opaque;
  if (whence == AVSEEK_SIZE) {
    struct stat st;
    return fstat(m->fd, &st) ? AVERROR(errno) : st.st_size;
  }
  off_t at = lseek(m->fd, offset, whence);
  return at < 0 ? AVERROR(errno) : at;
}

bool bs_same_stage(int dir, const char *path) {
  struct stat a, b;
  return dir >= 0 && !fstat(dir, &a) && !lstat(path, &b) &&
         S_ISDIR(b.st_mode) && a.st_dev == b.st_dev && a.st_ino == b.st_ino &&
         (a.st_mode & 0777) == 0700 && a.st_uid == geteuid();
}

static bool stage(LinearMovie *m, const char *path, char *err, size_t cap) {
  const char *leaf = strrchr(path, '/');
  if (path[0] != '/' || !leaf || leaf == path || strlen(path) >= PATH_MAX ||
      strlen(leaf+1) > NAME_MAX || strlen(leaf+1) <= 4 ||
      strcasecmp(leaf + strlen(leaf)-4, ".mov"))
    return failed(err, cap, "expected an absolute .mov stage path", 0);
  memcpy(m->folder, path, leaf-path);
  size_t len = leaf-path;
  while (len > 1 && m->folder[len-1] == '/') m->folder[--len] = 0;
  const char *end = strrchr(m->folder, '/') + 1;
  if (!*end || !strcmp(end, ".") || !strcmp(end, "..") || strstr(m->folder, "/../"))
    return failed(err, cap, "invalid staging directory", 0);
  strcpy(m->name, leaf+1);
  m->dir = open(m->folder, O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (!bs_same_stage(m->dir, m->folder)) return failed(err, cap, "expected a private staging directory (0700)", 0);
  struct stat st;
  if (!fstatat(m->dir, m->name, &st, AT_SYMLINK_NOFOLLOW) || errno != ENOENT)
    return failed(err, cap, "stage exists or is inaccessible", 0);
  char tmp[48];
  snprintf(tmp, sizeof tmp, ".bm-4444-%08x%08x.tmp", arc4random(), arc4random());
  m->fd = openat(m->dir, tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (m->fd < 0) return failed(err, cap, "create stage", AVERROR(errno));
  if (fstat(m->fd, &st)) {
    int e = errno;
    unlinkat(m->dir, tmp, 0);
    return failed(err, cap, "identify stage", AVERROR(e));
  }
  m->device = st.st_dev;
  m->inode = st.st_ino;
  strcpy(m->partial, tmp);
  return true;
}

static int start(LinearMovie *m, int width, int height, int num, int den) {
  const AVCodec *encoder = avcodec_find_encoder_by_name("prores_ks");
  if (!encoder) return AVERROR_ENCODER_NOT_FOUND;
  int rc = avformat_alloc_output_context2(&m->out, NULL, "mov", NULL);
  if (rc < 0) return rc;
  m->out->flags |= AVFMT_FLAG_CUSTOM_IO;
  AVStream *s = avformat_new_stream(m->out, NULL);
  m->packet = av_packet_alloc();
  m->frame = av_frame_alloc();
  AVCodecContext *v = m->codec = avcodec_alloc_context3(encoder);
  if (!s || !m->frame || !v || !m->packet) return AVERROR(ENOMEM);
  v->width = width;
  v->height = height;
  v->pix_fmt = AV_PIX_FMT_YUVA444P10;
  v->profile = AV_PROFILE_PRORES_4444;
  v->codec_tag = MKTAG('a', 'p', '4', 'h');
  v->field_order = AV_FIELD_PROGRESSIVE;
  v->color_range = AVCOL_RANGE_MPEG;
  v->color_primaries = AVCOL_PRI_BT709;
  v->colorspace = AVCOL_SPC_BT709;
  v->color_trc = AVCOL_TRC_BT709;
  v->alpha_mode = AVALPHA_MODE_STRAIGHT;
  v->time_base = (AVRational){den, num};
  v->framerate = av_inv_q(v->time_base);
  v->sample_aspect_ratio = (AVRational){1,1};
  v->thread_count = 4;
  v->thread_type = FF_THREAD_SLICE;
  if (m->out->oformat->flags & AVFMT_GLOBALHEADER) v->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
  if ((rc = av_opt_set_int(v->priv_data, "profile", v->profile, 0)) < 0 ||
      (rc = av_opt_set_int(v->priv_data, "alpha_bits", 16, 0)) < 0 ||
      (rc = avcodec_open2(v, encoder, NULL)) < 0 ||
      (rc = avcodec_parameters_from_context(s->codecpar, v)) < 0) return rc;
  s->codecpar->color_range = AVCOL_RANGE_MPEG;
  s->codecpar->color_primaries = AVCOL_PRI_BT709;
  s->codecpar->color_trc = AVCOL_TRC_BT709;
  s->codecpar->color_space = AVCOL_SPC_BT709;
  s->codecpar->field_order = AV_FIELD_PROGRESSIVE;
  s->codecpar->alpha_mode = AVALPHA_MODE_STRAIGHT;
  s->time_base = v->time_base;
  s->avg_frame_rate = v->framerate;
  s->sample_aspect_ratio = v->sample_aspect_ratio;
  if ((rc = av_opt_set_int(m->out->priv_data, "video_track_timescale", num, 0)) < 0 ||
      (rc = av_opt_set_int(m->out->priv_data, "movie_timescale", num, 0)) < 0) return rc;
  m->frame->width = width;
  m->frame->height = height;
  m->frame->format = v->pix_fmt;
  m->frame->color_range = v->color_range;
  m->frame->colorspace = v->colorspace;
  m->frame->color_trc = v->color_trc;
  m->frame->color_primaries = v->color_primaries;
  m->frame->alpha_mode = v->alpha_mode;
  if ((rc = av_frame_get_buffer(m->frame, 32)) < 0) return rc;
  uint8_t *buffer = av_malloc(65536);
  if (!buffer) return AVERROR(ENOMEM);
  m->out->pb = avio_alloc_context(buffer, 65536, 1, m, NULL, send_bytes, seek_bytes);
  if (!m->out->pb) {
    av_free(buffer);
    return AVERROR(ENOMEM);
  }
  return avformat_write_header(m->out, NULL);
}

LinearMovie *bs_master_open(const char *path, unsigned width, unsigned height,
                            unsigned num, unsigned den, char *err, size_t cap) {
  LinearMovie *m = calloc(1, sizeof(*m));
  if (!m) {
    failed(err, cap, "writer allocation", AVERROR(ENOMEM));
    return NULL;
  }
  m->dir = m->fd = -1;
  int n, d;
  if (!path || !width || !height || width > (unsigned)INT_MAX || height > (unsigned)INT_MAX) {
    failed(err, cap, "invalid path or dimensions", 0);
  } else if (!av_reduce(&n, &d, num, den, INT_MAX) || n < 1 || d < 1) {
    failed(err, cap, "invalid timebase", 0);
  } else if (stage(m, path, err, cap)) {
    int rc = start(m, width, height, n, d);
    if (rc >= 0) return m;
    failed(err, cap, "cannot start prores_ks 4444", rc);
  }
  bs_master_close(m);
  return NULL;
}

enum { OETF_LUT_N = 4096 };
static pthread_once_t oetf_once = PTHREAD_ONCE_INIT;
static float oetf_half[BS_HALF_ONE + 1];
static float oetf_lut[OETF_LUT_N + 1];

static float oetf(float x) {
  if (!(x > 0)) return 0;
  if (x >= 1) return 1;
  return x < .0180539685f ? 4.5f*x : 1.099296827f*powf(x,.45f) - .099296827f;
}

static void oetf_init(void) {
  for (uint32_t i = 0; i <= BS_HALF_ONE; ++i)
    oetf_half[i] = oetf(bs_float_from_half((BsHalf)i));
  for (uint32_t i = 0; i <= OETF_LUT_N; ++i)
    oetf_lut[i] = oetf((float)i / (float)OETF_LUT_N);
}

static inline float oetf_from_half(BsHalf h) {
  return h <= BS_HALF_ONE ? oetf_half[h] : (h <= 0x7c00u ? 1.f : 0.f);
}

static inline float oetf_fast(float x) {
  if (!(x > 0)) return 0;
  if (x >= 1) return 1;
  if (x < .0180539685f) return 4.5f * x;
  float t = x * (float)OETF_LUT_N;
  uint32_t idx = (uint32_t)t;
  if (idx >= OETF_LUT_N) return 1;
  float frac = t - (float)idx;
  return oetf_lut[idx] + frac * (oetf_lut[idx + 1] - oetf_lut[idx]);
}

typedef struct {
  const BsHalf *src;
  AVFrame *dst;
} Pack;

static void pack(void *user, unsigned row) {
  const Pack *p = user;
  AVFrame *f = p->dst;
  uint16_t *plane[4];
  for (int k = 0; k < 4; ++k)
    plane[k] = (uint16_t *)(f->data[k] + (ptrdiff_t)row*f->linesize[k]);
  const BsHalf *s = p->src + 4*(size_t)row*(size_t)f->width;
  for (int x = 0; x < f->width; ++x, s += 4) {
    unsigned alpha;
    float r, g, b;
    if (s[3] == BS_HALF_ONE) {
      alpha = 1023u;
      r = oetf_from_half(s[0]);
      g = oetf_from_half(s[1]);
      b = oetf_from_half(s[2]);
    } else {
      float a = bs_float_from_half(s[3]);
      a = !(a > 0) ? 0 : a > 1 ? 1 : a;
      // Unassociate before display clipping. Encoded zero coverage always
      // carries black, including when the signed plate carried emission.
      alpha = (unsigned)lrintf(1023*a);
      r = alpha ? oetf_fast(bs_float_from_half(s[0])/a) : 0;
      g = alpha ? oetf_fast(bs_float_from_half(s[1])/a) : 0;
      b = alpha ? oetf_fast(bs_float_from_half(s[2])/a) : 0;
    }
    float y = .2126f*r + .7152f*g + .0722f*b;
    plane[0][x] = lrintf(64 + 876*y);
    plane[1][x] = lrintf(512 + 896*(b-y)/1.8556f);
    plane[2][x] = lrintf(512 + 896*(r-y)/1.5748f);
    plane[3][x] = alpha;
  }
}

static int submit(LinearMovie *m, AVFrame *frame) {
  int rc = avcodec_send_frame(m->codec, frame);
  if (rc < 0) return rc;
  AVPacket *pkt = m->packet;
  while ((rc = avcodec_receive_packet(m->codec, pkt)) == 0) {
    pkt->stream_index = 0;
    pkt->duration = 1;
    av_packet_rescale_ts(pkt, m->codec->time_base, m->out->streams[0]->time_base);
    rc = av_write_frame(m->out, pkt);
    av_packet_unref(pkt);
    if (rc < 0) return rc;
    ++m->emitted;
  }
  return rc == (frame ? AVERROR(EAGAIN) : AVERROR_EOF) ? m->out->pb->error : rc;
}

bool bs_master_write(LinearMovie *m, const BsHalf *rgba, char *err, size_t cap) {
  if (m->sealed) return failed(err, cap, "closed writer", 0);
  int rc = av_frame_make_writable(m->frame);
  if (rc >= 0) {
    pthread_once(&oetf_once, oetf_init);
    Pack p = {rgba, m->frame};
    bs_rows(m->frame->height, pack, &p);
    m->frame->pts = m->sent;
    rc = submit(m, m->frame);
  }
  if (rc < 0) {
    m->sealed = true;
    return failed(err, cap, "frame", rc);
  }
  ++m->sent;
  return true;
}

bool bs_master_finish(LinearMovie *m, char *err, size_t cap) {
  if (m->sealed || !m->sent) return failed(err, cap, "empty or closed writer", 0);
  m->sealed = true;
  int rc = submit(m, NULL);
  if (rc < 0) return failed(err, cap, "drain", rc);
  if (m->sent != m->emitted) return failed(err, cap, "incomplete movie", 0);
  rc = av_write_trailer(m->out);
  avio_flush(m->out->pb);
  if (rc < 0 || (rc = m->out->pb->error) < 0) return failed(err, cap, "trailer", rc);
  if (fsync(m->fd)) return failed(err, cap, "flush", AVERROR(errno));
  rc = close(m->fd);
  m->fd = -1;
  if (rc) return failed(err, cap, "close", AVERROR(errno));
  if (!bs_same_stage(m->dir, m->folder) || !still_ours(m))
    return failed(err, cap, "stage changed", 0);
  if (renameat2(m->dir, m->partial, m->dir, m->name, RENAME_NOREPLACE))
    return failed(err, cap, "publish", AVERROR(errno));
  m->partial[0] = 0;
  return true;
}
