// Opt-in signed HALF project → straight, video-range BT.709 ProRes 4444.
// No BGRA8 staging. prores_ks takes planar 10-bit YUVA; neither a decoder
// reporting 12-bit nor a 16-bit alpha bitstream makes this a 16-bit master.
#define _GNU_SOURCE
#include "linear_writer.h"
#include "rows.h"
#include <errno.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include "../win/media_shared.h"
#include "../win/compat.h"
#else
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

struct LinearMovie {
#if defined(_WIN32)
  BsMediaDir dir;
  int fd;
  uint64_t device, inode;
  char folder[BS_MEDIA_PATH_MAX], name[1024], partial[48];
#else
  int dir, fd;
  dev_t device;
  ino_t inode;
  char folder[PATH_MAX], name[NAME_MAX+1], partial[48];
#endif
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

#if defined(_WIN32)
static bool failed_win(char *err, size_t cap, const char *what) {
  char why[256];
  snprintf(err, cap, "linear ProRes: %s: %s", what, bs_media_win32_error(why, sizeof why));
  return false;
}

static bool win_is_sep(char c) { return c == '/' || c == '\\'; }
static bool win_is_alpha(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

// Validates and trims trailing separators on a Windows staging directory.
// Permits only X:\, \, \\server\share\..., \\?\X:\..., and \\?\UNC\server\share\...;
// rejects \\.\, \??\, other \\?\ namespaces, non-drive ':' (ADS), control bytes,
// '..', drive/UNC-share roots, and a leaf ending in '.' or space.
bool bs_win_stage_dir_ok(char *dir, size_t *len_io) {
  if (!dir || !len_io) return false;
  size_t n = *len_io;
  if (!n) return false;
  if (n >= 3 && win_is_sep(dir[0]) && dir[1] == '?' && dir[2] == '?' && (n == 3 || win_is_sep(dir[3])))
    return false;
  size_t root = 0, colon = SIZE_MAX;
  bool unc = false;
  if (n >= 3 && win_is_sep(dir[0]) && win_is_sep(dir[1]) &&
      (dir[2] == '.' || dir[2] == '?') && (n == 3 || win_is_sep(dir[3]))) {
    if (dir[2] == '.') return false;
    if (n >= 7 && win_is_alpha(dir[4]) && dir[5] == ':' && win_is_sep(dir[6])) {
      root = 7;
      colon = 5;
    } else if (n >= 8 && (dir[4] == 'U' || dir[4] == 'u') && (dir[5] == 'N' || dir[5] == 'n') &&
               (dir[6] == 'C' || dir[6] == 'c') && win_is_sep(dir[7])) {
      root = 8;
      unc = true;
    } else {
      return false;
    }
  } else if (n >= 2 && win_is_sep(dir[0]) && win_is_sep(dir[1])) {
    root = 2;
    unc = true;
  } else if (n >= 3 && win_is_alpha(dir[0]) && dir[1] == ':' && win_is_sep(dir[2])) {
    root = 3;
    colon = 1;
  } else if (win_is_sep(dir[0])) {
    root = 1;
  } else {
    return false;
  }
  for (size_t i = 0; i < n; i++) {
    unsigned char c = (unsigned char)dir[i];
    if (c < 0x20 || c == 0x7f || (c == ':' && i != colon)) return false;
  }
  if (unc && (n <= root || win_is_sep(dir[root]))) return false;
  while (n > root && win_is_sep(dir[n - 1])) dir[--n] = '\0';
  size_t comps = 0, last_st = 0, last_len = 0;
  for (size_t i = root; i < n;) {
    while (i < n && win_is_sep(dir[i])) i++;
    size_t st = i;
    while (i < n && !win_is_sep(dir[i])) i++;
    size_t clen = i - st;
    if (!clen) break;
    if (clen == 2 && dir[st] == '.' && dir[st + 1] == '.') return false;
    if (unc && comps < 2 && clen == 1 && (dir[st] == '.' || (comps == 0 && dir[st] == '?')))
      return false;
    last_st = st;
    last_len = clen;
    comps++;
  }
  if (comps < (unc ? 3u : 1u) || !last_len) return false;
  char tail = dir[last_st + last_len - 1];
  if (tail == '.' || tail == ' ') return false;
  *len_io = n;
  return true;
}

static bool still_ours(const LinearMovie *m) {
  if (!*m->partial || !m->dir.handle || !m->inode) return false;
  char full[BS_MEDIA_PATH_MAX];
  BsMediaFileId id;
  return bs_media_dir_join(&m->dir, m->partial, full, sizeof full) &&
         bs_media_identity(full, &id) &&
         id.device == m->device && id.inode == m->inode;
}

static bool same_stage_win(const BsMediaDir *dir, const char *path) {
  if (!dir || !dir->handle || dir->handle == INVALID_HANDLE_VALUE || !bs_media_dir_private(dir))
    return false;
  BY_HANDLE_FILE_INFORMATION a, b;
  wchar_t wide[BS_MEDIA_WIDE_MAX];
  if (!GetFileInformationByHandle(dir->handle, &a) || !bs_media_path_wide(path, wide))
    return false;
  HANDLE h = CreateFileW(wide, FILE_READ_ATTRIBUTES,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                         OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                         NULL);
  if (h == INVALID_HANDLE_VALUE) return false;
  bool ok = GetFileInformationByHandle(h, &b) != 0;
  CloseHandle(h);
  return ok && (b.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
         !(b.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
         (a.nFileIndexHigh != 0 || a.nFileIndexLow != 0) &&
         a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
         a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow;
}
#else
static bool still_ours(const LinearMovie *m) {
  struct stat st;
  return *m->partial && !fstatat(m->dir, m->partial, &st, AT_SYMLINK_NOFOLLOW) &&
         S_ISREG(st.st_mode) && st.st_dev == m->device && st.st_ino == m->inode;
}
#endif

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
#if defined(_WIN32)
  if (m->fd >= 0) bs_media_close(m->fd);
  if (m->dir.handle) {
    if (still_ours(m)) bs_media_dir_unlink(&m->dir, m->partial);
    bs_media_dir_close(&m->dir);
  }
#else
  if (m->fd >= 0) close(m->fd);
  if (m->dir >= 0) {
    if (still_ours(m)) unlinkat(m->dir, m->partial, 0);
    close(m->dir);
  }
#endif
  free(m);
}

// Retain the exclusive descriptor until drain. No reopen of a filename
// by the muxer, no following links and no truncation of an existing stage.
// FFmpeg 7 (libavformat 61) made the AVIO write buffer const.
#if LIBAVFORMAT_VERSION_MAJOR >= 61
static int send_bytes(void *opaque, const uint8_t *data, int len) {
#else
static int send_bytes(void *opaque, uint8_t *data, int len) {
#endif
  LinearMovie *m = opaque;
  for (int at = 0; at < len;) {
#if defined(_WIN32)
    int n = _write(m->fd, data + at, (unsigned)(len - at));
    if (n <= 0) return AVERROR(n < 0 ? errno : EIO);
    at += n;
#else
    ssize_t n = write(m->fd, data+at, len-at);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return AVERROR(n < 0 ? errno : EIO);
    at += n;
#endif
  }
  return len;
}

static int64_t seek_bytes(void *opaque, int64_t offset, int whence) {
  LinearMovie *m = opaque;
#if defined(_WIN32)
  whence &= ~AVSEEK_FORCE;
  if (whence == AVSEEK_SIZE) {
    int64_t sz = _filelengthi64(m->fd);
    return sz < 0 ? AVERROR(errno) : sz;
  }
  if (whence != SEEK_SET && whence != SEEK_CUR && whence != SEEK_END)
    return AVERROR(EINVAL);
  int64_t at = _lseeki64(m->fd, offset, whence);
  return at < 0 ? AVERROR(errno) : at;
#else
  if (whence == AVSEEK_SIZE) {
    struct stat st;
    return fstat(m->fd, &st) ? AVERROR(errno) : st.st_size;
  }
  off_t at = lseek(m->fd, offset, whence);
  return at < 0 ? AVERROR(errno) : at;
#endif
}

#if defined(_WIN32)
static bool stage(LinearMovie *m, const char *path, char *err, size_t cap) {
  size_t plen = strlen(path);
  wchar_t wname[260];
  if (!bs_media_path_is_absolute_n(path, plen) || plen >= BS_MEDIA_PATH_MAX ||
      !bs_media_split(path, m->folder, sizeof m->folder, m->name, sizeof m->name))
    return failed(err, cap, "expected an absolute .mov stage path", 0);
  size_t nlen = strlen(m->name);
  for (size_t i = 0; i < nlen; i++) {
    unsigned char c = (unsigned char)m->name[i];
    if (c < 0x20 || c == 0x7f || c == ':')
      return failed(err, cap, "expected an absolute .mov stage path", 0);
  }
  if (nlen <= 4 || _stricmp(m->name + nlen - 4, ".mov") != 0 ||
      !bs_media_utf8_to_wide(m->name, wname, sizeof wname / sizeof wname[0]) || wcslen(wname) > 255)
    return failed(err, cap, "expected an absolute .mov stage path", 0);
  size_t len = strlen(m->folder);
  if (!bs_win_stage_dir_ok(m->folder, &len))
    return failed(err, cap, "invalid staging directory", 0);
  if (!bs_media_dir_open(m->folder, &m->dir) || !same_stage_win(&m->dir, m->folder))
    return failed(err, cap, "expected a private staging directory", 0);
  char dst[BS_MEDIA_PATH_MAX];
  wchar_t wdst[BS_MEDIA_WIDE_MAX];
  if (!bs_media_dir_join(&m->dir, m->name, dst, sizeof dst) || !bs_media_path_wide(dst, wdst))
    return failed(err, cap, "stage exists or is inaccessible", 0);
  if (GetFileAttributesW(wdst) != INVALID_FILE_ATTRIBUTES || GetLastError() != ERROR_FILE_NOT_FOUND)
    return failed(err, cap, "stage exists or is inaccessible", 0);
  char tmp[48];
  snprintf(tmp, sizeof tmp, ".bm-4444-%08x%08x.tmp",
           (unsigned)bs_media_random32(), (unsigned)bs_media_random32());
  SetLastError(ERROR_FILENAME_EXCED_RANGE);
  m->fd = bs_media_dir_create_exclusive(&m->dir, tmp);
  if (m->fd < 0) return failed_win(err, cap, "create stage");
  intptr_t raw = _get_osfhandle(m->fd);
  BY_HANDLE_FILE_INFORMATION info;
  bool got_info = raw != -1 && GetFileInformationByHandle((HANDLE)raw, &info);
  if (!got_info || (!info.nFileIndexHigh && !info.nFileIndexLow)) {
    DWORD code = got_info ? ERROR_NOT_SUPPORTED : GetLastError();
    bs_media_close(m->fd);
    m->fd = -1;
    bs_media_dir_unlink(&m->dir, tmp);
    SetLastError(code);
    return failed_win(err, cap, "identify stage");
  }
  m->device = info.dwVolumeSerialNumber;
  m->inode = ((uint64_t)info.nFileIndexHigh << 32) | info.nFileIndexLow;
  strcpy(m->partial, tmp);
  return true;
}
#else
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
#endif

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
  v->color_range = AVCOL_RANGE_MPEG;
  v->color_primaries = AVCOL_PRI_BT709;
  v->colorspace = AVCOL_SPC_BT709;
  v->color_trc = AVCOL_TRC_BT709;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(62, 15, 100)
  // AVCodecContext.alpha_mode was added in libavcodec 62.15.100 (FFmpeg 8.1).
  v->alpha_mode = AVALPHA_MODE_STRAIGHT;
#endif
  v->time_base = (AVRational){den, num};
  v->framerate = av_inv_q(v->time_base);
  v->sample_aspect_ratio = (AVRational){1,1};
  v->thread_count = 4;
  v->thread_type = FF_THREAD_SLICE;
  if (m->out->oformat->flags & AVFMT_GLOBALHEADER) v->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
  if ((rc = av_opt_set_int(v->priv_data, "profile", v->profile, 0)) < 0 ||
      (rc = avcodec_open2(v, encoder, NULL)) < 0 ||
      (rc = avcodec_parameters_from_context(s->codecpar, v)) < 0) return rc;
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
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(60, 11, 100)
  m->frame->alpha_mode = AVALPHA_MODE_STRAIGHT;
#endif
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
#if defined(_WIN32)
  m->fd = -1;
#else
  m->dir = m->fd = -1;
#endif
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
#if defined(_WIN32)
  if (!bs_media_fsync(m->fd)) return failed(err, cap, "flush", AVERROR(errno));
  bool closed = bs_media_close(m->fd);
  m->fd = -1;
  if (!closed) return failed(err, cap, "close", AVERROR(errno));
  if (!same_stage_win(&m->dir, m->folder) || !still_ours(m))
    return failed(err, cap, "stage changed", 0);
  if (!bs_media_dir_publish_exclusive(&m->dir, m->partial, m->name))
    return failed_win(err, cap, "publish");
#else
  if (fsync(m->fd)) return failed(err, cap, "flush", AVERROR(errno));
  rc = close(m->fd);
  m->fd = -1;
  if (rc) return failed(err, cap, "close", AVERROR(errno));
  if (!bs_same_stage(m->dir, m->folder) || !still_ours(m))
    return failed(err, cap, "stage changed", 0);
  if (renameat2(m->dir, m->partial, m->dir, m->name, RENAME_NOREPLACE))
    return failed(err, cap, "publish", AVERROR(errno));
#endif
  m->partial[0] = 0;
  return true;
}
