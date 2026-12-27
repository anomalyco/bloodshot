// Reference signed compositing path. Camera pictures are decoded in
// presentation order, never tone mapped. Supports EXR stills, EXR sequences
// with dirty reload, resident preview, optical glow and ProRes 4444.
// The same source runs on Linux and on Windows with clang-cl: paths, Unicode,
// positional IO, file identity and the private output directory come from
// src/win/media_shared.h there; libav* and zlib are the same libraries.
#define _GNU_SOURCE
#if !defined(_WIN32)
#include "../plate_ipc.h"
#endif
#include "../mac/err_shared.h"
#include "../mac/linear_exr.h"
#include "linear_seq.h"
#include "linear_optical.h"
#include "rows.h"
#include <stdatomic.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "linear_writer.h"
#if !defined(_WIN32)
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
extern uint64_t bs_linux_error(const char *);
static inline uint64_t bs_media_error(const char *msg) {
  return bs_linux_error(msg);
}
#endif

enum { CAMERAS = 2, LEGACY_PLATES = 4, SIM_MAX = 8 };
enum { SEQ_STILL = 0, SEQ_PATTERN = 1, SEQ_LIST = 2, SEQ_STREAM = 3 };
enum { PROBE_META_CAP = 4, PROBE_LAYER_META_CAP = 6 };

typedef struct {
  AVFormatContext *input;
#if defined(_WIN32)
  AVIOContext *io;
#endif
  AVCodecContext *decoder;
  AVFrame *frame;
  AVPacket *packet;
  int stream;
  uint64_t next;
  bool draining;
} Camera;

typedef struct {
  uint32_t slot, mode;
  uint64_t index;
  float opacity, stops;
  const BsHalf *plate;
  BsHalf *owned; // decoded camera frame, owned until reset_frame()
} PendingLayer;

typedef struct {
  uint64_t id, at, end;
  unsigned w, h, num, den;
  bool alpha, preview;
  uint32_t count;
  Camera cameras[CAMERAS];
  BsLinuxSeqCache *seq;
  PendingLayer layers[SIM_MAX];
  BsHalf *pixels;
  OpticalGlow glow;
  ScatterField *field;
  char output[BS_LINEAR_PATH_MAX];
  LinearMovie *master;
#if defined(_WIN32)
  BsMediaDir dir;
#else
  int dir;
#endif
} Scene;

static _Thread_local Scene sc;
static _Thread_local uint64_t serial;

static const BsLinearExrInfo standard = {
    .color_interop_id = "lin_rec709_scene",
    .has_chromaticities = true,
    .chromaticities = {.64f, .33f, .30f, .60f, .15f, .06f, .3127f, .3290f}};

static bool path_copy(char *name, const uint8_t *p, uint64_t n) {
  if (!p || !n || n >= BS_LINEAR_PATH_MAX || memchr(p, 0, n))
    return false;
  memcpy(name, p, n);
  name[n] = 0;
  return bs_linear_path_absolute(name);
}

#if !defined(_WIN32)
// A stream-plate sequence is named by the index the project host gave it: decimal 0..15.
static bool stream_index(const uint8_t *spec, uint64_t n, uint32_t *index) {
  if (!spec || !n || n > 2)
    return false;
  uint32_t value = 0;
  for (uint64_t i = 0; i < n; i++) {
    if (spec[i] < '0' || spec[i] > '9')
      return false;
    value = value * 10u + (uint32_t)(spec[i] - '0');
  }
  if (value > BS_PLATE_MAX_INDEX)
    return false;
  *index = value;
  return true;
}
#endif

static bool layer_copy(char *name, const uint8_t *p, uint64_t n) {
  if (!n) {
    name[0] = 0;
    return true;
  }
  if (!p || n >= 129 || memchr(p, 0, n))
    return false;
  memcpy(name, p, n);
  name[n] = 0;
  return true;
}

static bool probe_layer(const char *name, const char *layer, BsLinearExrInfo *info) {
  char err[256] = {0};
  if (!bs_linear_exr_probe_layer(name, layer, info, err, sizeof err))
    return bs_media_error(err);
  if (info->color_interop_id[0] &&
      strcmp(info->color_interop_id, standard.color_interop_id))
    return bs_media_error("expected linear Rec.709 EXR");
  if (info->has_chromaticities)
    for (int i = 0; i < 8; i++)
      if (!(fabsf(info->chromaticities[i] - standard.chromaticities[i]) <= .00005f))
        return bs_media_error("expected Rec.709 EXR primaries");
  return true;
}

static BsLinuxSeqCache *ensure_seq(void) {
  if (!sc.seq)
    sc.seq = bs_linux_seq_create(sc.w, sc.h, 512ull * 1024 * 1024);
  return sc.seq;
}

static void reset_frame(void) {
  for (uint32_t i = 0; i < sc.count; i++) {
    free(sc.layers[i].owned);
    sc.layers[i] = (PendingLayer){0};
  }
  sc.count = 0;
  if (sc.seq)
    bs_linux_seq_end_frame(sc.seq);
}

static uint64_t deny_frame(uint64_t id, const char *msg) {
  if (id && id == sc.id) reset_frame();
  return msg ? bs_media_error(msg) : 0;
}

uint64_t bloodshot_linear_probe(const uint8_t *p, uint64_t n, uint64_t *meta,
                                   uint64_t cap) {
  char name[BS_LINEAR_PATH_MAX];
  BsLinearExrInfo info = {0};
  if (!meta || cap != PROBE_META_CAP || !path_copy(name, p, n) || !probe_layer(name, "", &info))
    return 0;
  meta[0] = info.width;
  meta[1] = info.height;
  meta[2] = info.compression;
  meta[3] = info.has_chromaticities || info.color_interop_id[0];
  return 1;
}

uint64_t bloodshot_linear_probe_layer(const uint8_t *p, uint64_t n,
                                         const uint8_t *layer, uint64_t layer_n,
                                         uint64_t *meta, uint64_t cap) {
  char name[BS_LINEAR_PATH_MAX], part[129];
  BsLinearExrInfo info = {0};
  if (!meta || cap != PROBE_LAYER_META_CAP || !path_copy(name, p, n) ||
      !layer_copy(part, layer, layer_n) ||
      !probe_layer(name, part, &info))
    return 0;
  meta[0] = info.width;
  meta[1] = info.height;
  meta[2] = info.compression;
  meta[3] = info.has_chromaticities || info.color_interop_id[0];
  meta[4] = info.pixel_type;
  meta[5] = info.has_alpha;
  return 1;
}

uint64_t bloodshot_linear_open(uint32_t w, uint32_t h, uint32_t num,
                                  uint32_t den, uint32_t alpha) {
  if (sc.id || !w || !h || !num || !den || w > 4096 || h > 4096 ||
      (uint64_t)w * h > 4096ull * 2160ull || alpha > 1)
    return 0;
  BsHalf *pixels = malloc((size_t)w * h * 4 * sizeof(BsHalf));
  if (!pixels)
    return 0;
  sc = (Scene){.id = ++serial,
               .w = w,
               .h = h,
               .num = num,
               .den = den,
               .alpha = alpha != 0,
               .pixels = pixels};
#if defined(_WIN32)
  sc.dir = (BsMediaDir){0}; // a zero handle means no output directory is open
#else
  sc.dir = -1;
#endif
  return sc.id;
}

static void camera_close(Camera *c) {
  av_frame_free(&c->frame);
  av_packet_free(&c->packet);
  avcodec_free_context(&c->decoder);
  avformat_close_input(&c->input);
#if defined(_WIN32)
  if (c->io) {
    bs_media_close((int)(intptr_t)c->io->opaque);
    av_freep(&c->io->buffer);
    avio_context_free(&c->io);
  }
#endif
  *c = (Camera){0};
}

#if defined(_WIN32)
// FFmpeg's file protocol opens without FILE_SHARE_DELETE; pin a share-delete UTF-16 handle.
static int camera_read(void *opaque, uint8_t *dst, int size) {
  int n = _read((int)(intptr_t)opaque, dst, (unsigned)size);
  return n > 0 ? n : n == 0 ? AVERROR_EOF : AVERROR(errno);
}

static int64_t camera_seek(void *opaque, int64_t offset, int whence) {
  int fd = (int)(intptr_t)opaque;
  whence &= ~AVSEEK_FORCE;
  if (whence == AVSEEK_SIZE) {
    int64_t sz = _filelengthi64(fd);
    return sz < 0 ? AVERROR(errno) : sz;
  }
  if (whence != SEEK_SET && whence != SEEK_CUR && whence != SEEK_END)
    return AVERROR(EINVAL);
  int64_t at = _lseeki64(fd, offset, whence);
  return at < 0 ? AVERROR(errno) : at;
}
#endif

void bloodshot_linear_close(uint64_t id) {
  if (!id || sc.id != id)
    return;
  reset_frame();
  for (int i = 0; i < CAMERAS; i++)
    camera_close(&sc.cameras[i]);
  bs_linux_seq_destroy(sc.seq);
#if defined(_WIN32)
  bs_media_dir_close(&sc.dir);
#else
  if (sc.dir >= 0)
    close(sc.dir);
#endif
  bs_scatter_free(sc.field);
  bs_master_close(sc.master);
  free(sc.pixels);
  sc = (Scene){0};
}

static uint64_t camera_open(Camera *c, const char *name, const char **why) {
  if (c->input)
    return 0;
#if defined(_WIN32)
  int fd = bs_media_open_read(name);
  if (fd < 0)
    return 0;
  if (_filelengthi64(fd) <= 0) {
    bs_media_close(fd);
    return 0;
  }
  uint8_t *buf = av_malloc(65536);
  if (buf)
    c->io = avio_alloc_context(buf, 65536, 0, (void *)(intptr_t)fd, camera_read, NULL, camera_seek);
  if (!c->io) {
    av_free(buf);
    bs_media_close(fd);
    return 0;
  }
  c->input = avformat_alloc_context();
  if (!c->input)
    goto fail;
  c->input->pb = c->io;
  c->input->flags |= AVFMT_FLAG_CUSTOM_IO;
#else
  struct stat st;
  if (stat(name, &st) || !S_ISREG(st.st_mode))
    return 0;
#endif
  AVDictionary *options = NULL;
  av_dict_set(&options, "protocol_whitelist", "file", 0);
  int result = avformat_open_input(&c->input, name, av_find_input_format("mov"), &options);
  av_dict_free(&options);
  if (result < 0 || avformat_find_stream_info(c->input, NULL) < 0)
    goto fail;
  const AVCodec *codec = NULL;
  c->stream = av_find_best_stream(c->input, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
  if (c->stream < 0 || !codec || codec->id != AV_CODEC_ID_HEVC)
    goto fail;
  AVStream *s = c->input->streams[c->stream];
  AVRational sar = av_guess_sample_aspect_ratio(c->input, s, NULL);
  if (sar.num > 0 && sar.den > 0 && sar.num != sar.den) {
    *why = "linear requires square pixels (pixel aspect ratio / SAR 1:1)";
    goto fail;
  }
  if (s->nb_frames <= 0 || s->codecpar->width != (int)sc.w ||
      s->codecpar->height != (int)sc.h ||
      av_cmp_q(s->avg_frame_rate, (AVRational){(int)sc.num, (int)sc.den}) ||
      av_packet_side_data_get(s->codecpar->coded_side_data,
                              s->codecpar->nb_coded_side_data,
                              AV_PKT_DATA_DISPLAYMATRIX))
    goto fail;
  c->decoder = avcodec_alloc_context3(codec);
  c->frame = av_frame_alloc();
  c->packet = av_packet_alloc();
  if (!c->decoder || !c->frame || !c->packet ||
      avcodec_parameters_to_context(c->decoder, s->codecpar) < 0 ||
      avcodec_open2(c->decoder, codec, NULL) < 0)
    goto fail;
  return (uint64_t)s->nb_frames;
fail:
  camera_close(c);
  return 0;
}

uint64_t bloodshot_linear_bind(uint64_t id, uint32_t slot,
                                  const uint8_t *path, uint64_t n) {
  char name[BS_LINEAR_PATH_MAX], err[256] = {0};
  if (!id || id != sc.id || sc.end || sc.preview ||
      slot >= CAMERAS + LEGACY_PLATES || !path_copy(name, path, n))
    return 0;
  if (slot < CAMERAS) {
    const char *why = "expected matching unrotated HEVC MOV/MP4 and rate";
    uint64_t count = camera_open(&sc.cameras[slot], name, &why);
    return count ? count : bs_media_error(why);
  }
  slot -= CAMERAS;
  BsLinuxSeqCache *cache = ensure_seq();
  if (!cache)
    return bs_media_error("cannot allocate linear EXR cache");
  if (bs_linux_seq_count(cache, slot))
    return bs_media_error("duplicate EXR slot");
  if (!bs_linux_seq_bind_still(cache, slot, name, "", err, sizeof err))
    return bs_media_error(err);
  if (!bs_linux_seq_fetch(cache, slot, 0, err, sizeof err))
    return bs_media_error(err);
  bs_linux_seq_end_frame(cache);
  return 1;
}

uint64_t bloodshot_linear_bind_seq(uint64_t id, uint32_t slot, uint32_t kind,
                                      int64_t frame_origin, uint64_t count,
                                      const uint8_t *spec, uint64_t spec_n,
                                      const uint8_t *layer, uint64_t layer_n) {
  char name[BS_LINEAR_PATH_MAX], part[129], err[256] = {0};
  if (!id || id != sc.id || sc.count || (sc.end && sc.at == sc.end) ||
      slot >= BS_LINUX_SEQ_SLOTS || kind > SEQ_STREAM ||
      !layer_copy(part, layer, layer_n) || !spec || !spec_n || spec_n > 4ull * 1024 * 1024 ||
      memchr(spec, 0, spec_n))
    return bs_media_error("invalid linear sequence binding");
  BsLinuxSeqCache *cache = ensure_seq();
  if (!cache)
    return bs_media_error("cannot allocate linear EXR cache");
  bool ok = false;
  if (kind == SEQ_STREAM) {
#if defined(_WIN32)
    return bs_media_error("live stream-plate clips require a Unix renderer");
#else
    uint32_t index = 0;
    if (!stream_index(spec, spec_n, &index))
      return bs_media_error("expected a decimal stream sequence index 0..15");
    ok = bs_linux_seq_bind_stream(cache, slot, index, frame_origin, count, part, err, sizeof err);
#endif
  } else if (kind == SEQ_LIST) {
    ok = bs_linux_seq_bind_list(cache, slot, (const char *)spec, (size_t)spec_n, part, err, sizeof err);
  } else {
    if (!path_copy(name, spec, spec_n))
      return bs_media_error("expected an absolute frame pattern or path");
    ok = kind == SEQ_STILL
             ? bs_linux_seq_bind_still(cache, slot, name, part, err, sizeof err)
             : bs_linux_seq_bind_pattern(cache, slot, name, frame_origin, count, part, err, sizeof err);
  }
  if (!ok)
    return bs_media_error(*err ? err : "cannot bind linear sequence");
  uint64_t frames = bs_linux_seq_count(cache, slot);
  return frames ? frames : bs_media_error("linear sequence bound no frames");
}

static uint64_t set_glow(uint64_t id, float strength, float radius, float threshold,
                         float knee, const float *tint, uint64_t n, bool live) {
  if (!id || id != sc.id || (sc.end && sc.at == sc.end))
    return bs_media_error("no active linear project");
  if (live && strength == 0) {
    sc.glow = (OpticalGlow){0};
    return 1;
  }
  if (!live && (sc.preview || sc.end))
    return bs_media_error("configure the glow before opening linear output");
  if (!tint || n != 3)
    return bs_media_error("tint requires exactly three RGB fractions");
  OpticalGlow g = {strength, radius, threshold, knee, {tint[0],tint[1],tint[2]}};
  if (!bs_scatter_valid(g))
    return bs_media_error("expected strength and tint in 0..1, radius in 0..256, "
                          "threshold in 0..65504 and knee in 0..threshold");
  sc.glow = g;
  return 1;
}

uint64_t bloodshot_linear_optical_glow(uint64_t id, float strength, float radius,
                                          float threshold, float knee,
                                          const float *tint, uint64_t n) {
  return set_glow(id, strength, radius, threshold, knee, tint, n, false);
}

uint64_t bloodshot_linear_reset_glow(uint64_t id, float strength, float radius,
                                        float threshold, float knee,
                                        const float *tint, uint64_t n) {
  return set_glow(id, strength, radius, threshold, knee, tint, n, true);
}

#include "linear_camera.h"

uint64_t bloodshot_linear_draw_mode(uint64_t id, uint32_t slot, uint64_t index,
                                       float opacity, float stops, uint32_t mode) {
  if (!id || id != sc.id || sc.count >= SIM_MAX || slot >= CAMERAS + BS_LINUX_SEQ_SLOTS ||
      !(opacity >= 0 && opacity <= 1 && fabsf(stops) <= 16) || mode > 3 ||
      (!sc.preview && sc.at >= sc.end))
    return deny_frame(id, "invalid linear layer");
  PendingLayer layer = {.slot = slot, .mode = mode, .index = index, .opacity = opacity, .stops = stops};
  if (slot < CAMERAS) {
    AVFrame *f = picture(&sc.cameras[slot], index);
    if (!f)
      return deny_frame(id, "camera requires CFR progressive 10-bit Rec.709 HEVC 4:2:0");
    layer.owned = decode_camera_half(f);
    if (!layer.owned)
      return deny_frame(id, "cannot allocate camera frame");
    layer.plate = layer.owned;
  } else {
    char err[256] = {0};
    if (!sc.seq)
      return deny_frame(id, "linear EXR slot is unbound");
    layer.plate = bs_linux_seq_fetch(sc.seq, slot - CAMERAS, index, err, sizeof err);
    if (!layer.plate)
      return deny_frame(id, *err ? err : "missing linear EXR frame");
  }
  sc.layers[sc.count++] = layer;
  return 1;
}

uint64_t bloodshot_linear_output(uint64_t id, uint32_t mode,
                                    const uint8_t *path, uint64_t n) {
  if (!id || id != sc.id || sc.end || sc.preview)
    return 0;
  if (mode == 0 && path_copy(sc.output, path, n)) {
    char err[256] = {0};
    sc.master = bs_master_open(sc.output, sc.w, sc.h, sc.num, sc.den, err, sizeof err);
    if (!sc.master) return bs_media_error(err);
    sc.end = UINT64_MAX;
    return 1;
  }
  if (mode == 1 && path_copy(sc.output, path, n)) {
    sc.end = 1;
    return 1;
  }
  if (mode != 2 || !path || n <= 16 || !path_copy(sc.output, path + 16, n - 16))
    return bs_media_error("invalid linear output");
  uint64_t start, end;
  memcpy(&start, path, 8);
  memcpy(&end, path+8, 8);
  if (start >= end || end - start > 10000)
    return bs_media_error("invalid EXR frame range");
#if defined(_WIN32)
  size_t len = (size_t)(n - 16);
  int suffix = snprintf(NULL, 0, "/frame-%010llu.exr", (unsigned long long)(end - 1));
  if (!bs_win_stage_dir_ok(sc.output, &len) || suffix < 0 ||
      len + (size_t)suffix >= BS_LINEAR_PATH_MAX)
    return bs_media_error("invalid EXR staging path");
  if (!bs_media_dir_open(sc.output, &sc.dir))
    return bs_media_error("linear output requires a private EXR directory");
  if (strlen(sc.dir.path) + (size_t)suffix >= BS_LINEAR_PATH_MAX) {
    bs_media_dir_close(&sc.dir);
    return bs_media_error("invalid EXR staging path");
  }
  if (!bs_media_dir_private(&sc.dir)) {
    bs_media_dir_close(&sc.dir);
    return bs_media_error("linear output requires a private EXR directory");
  }
#else
  size_t len = n-16;
  while (len > 1 && sc.output[len-1] == '/') sc.output[--len] = 0;
  const char *leaf = strrchr(sc.output, '/') + 1;
  int suffix = snprintf(NULL, 0, "/frame-%010llu.exr", (unsigned long long)(end-1));
  if (!*leaf || !strcmp(leaf, ".") || !strcmp(leaf, "..") || strstr(sc.output, "/../") ||
      suffix < 0 || len + (size_t)suffix >= PATH_MAX)
    return bs_media_error("invalid EXR staging path");
  int fd = open(sc.output, O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return bs_media_error("cannot open EXR staging directory");
  DIR *dir = fdopendir(fd);
  if (!dir) {
    close(fd);
    return bs_media_error("cannot enumerate EXR staging directory");
  }
  errno = 0;
  struct dirent *file;
  while ((file = readdir(dir)) && (!strcmp(file->d_name, ".") || !strcmp(file->d_name, ".."))) {}
  if (!file && !errno && bs_same_stage(fd, sc.output)) sc.dir = fcntl(fd, F_DUPFD_CLOEXEC, 3);
  closedir(dir);
  if (sc.dir < 0) return bs_media_error("expected a private empty EXR staging directory (0700)");
#endif
  sc.at = start;
  sc.end = end;
  return 1;
}

uint64_t bloodshot_linear_preview_open(uint64_t id) {
  if (!id || id != sc.id || sc.end || sc.preview)
    return 0;
  sc.preview = true;
  return 1;
}

#include "linear_stack.h"
static BsHalf *compose_half(bool transparent, char *err, size_t cap) {
  BsHalf *out = sc.pixels;
  Stack job = {.layers = sc.layers, .count = sc.count, .width = sc.w,
               .transparent = transparent, .output = out};
  for (unsigned l = 0; l < sc.count; ++l)
    job.gains[l] = (double)sc.layers[l].opacity * exp2((double)sc.layers[l].stops);
  if (sc.w * sc.h >= 16384) bs_rows(sc.h, compose_row, &job);
  else for (unsigned y = 0; y < sc.h; ++y)
    compose_row(&job, y);
  if (job.invalid) {
    snprintf(err, cap, "linear plate contains nonfinite pixels or invalid alpha");
    return NULL;
  }
  if (!bs_scatter(&sc.field, sc.glow, sc.w, sc.h, out)) {
    snprintf(err, cap, "cannot allocate optical glow field");
    return NULL;
  }
  return out;
}

static uint64_t emit_common(uint64_t id, uint8_t *sha_hex, uint64_t sha_len) {
  if (!id || id != sc.id || sc.preview || sc.at >= sc.end)
    return deny_frame(id, "linear output is not open");
  char name[BS_LINEAR_PATH_MAX], err[256] = {0};
  const char *path = sc.output;
#if defined(_WIN32)
  if (sc.dir.handle) {
    char frame[64];
    snprintf(frame, sizeof frame, "frame-%010llu.exr", (unsigned long long)sc.at);
    if (!bs_media_dir_join(&sc.dir, frame, name, sizeof name))
      return deny_frame(id, "linear frame path exceeds the path limit");
    path = name;
  }
#else
  if (sc.dir >= 0) {
    if (!bs_same_stage(sc.dir, sc.output))
      return deny_frame(id, "EXR staging directory changed");
    snprintf(name, sizeof name, "/proc/self/fd/%d/frame-%010llu.exr", sc.dir,
             (unsigned long long)sc.at);
    path = name;
  }
#endif
  size_t bytes = (size_t)sc.w * sc.h * 8;
  BsHalf *dst = compose_half(sc.alpha, err, sizeof err);
  reset_frame();
  if (!dst)
    return bs_media_error(err);
  if (sha_len == 64) {
    char hex[65];
    bs_linux_sha256_hex(dst, bytes, hex);
    memcpy(sha_hex, hex, 64);
  }
  BsLinearExrInfo info = standard;
  info.width = sc.w;
  info.height = sc.h;
  bool ok;
  if (sc.master) ok = bs_master_write(sc.master, dst, err, sizeof err);
  else ok = bs_linear_exr_write(path, &info, dst, (size_t)sc.w * 8, bytes, err, sizeof err);
  if (!ok)
    return bs_media_error(err);
  sc.at++;
  return 1;
}

uint64_t bloodshot_linear_emit(uint64_t id) {
  return emit_common(id, NULL, 0);
}

uint64_t bloodshot_linear_emit_hash(uint64_t id, uint8_t *sha_hex, uint64_t sha_len) {
  if (!sha_hex || sha_len != 64) return deny_frame(id, "invalid linear SHA-256 slice");
  return emit_common(id, sha_hex, sha_len);
}

uint64_t bloodshot_linear_preview_emit(uint64_t id, uint32_t transparent,
                                          uint32_t crop_x, uint32_t crop_y,
                                          uint32_t crop_w, uint32_t crop_h,
                                          uint32_t dst_w, uint32_t dst_h,
                                          uint8_t *bgra, uint64_t bgra_len,
                                          const uint8_t *exr_path, uint64_t exr_n,
                                          uint8_t *sha_hex, uint64_t sha_len) {
  char name[BS_LINEAR_PATH_MAX], err[256] = {0}, hex[65] = {0};
  bool want_sha = sha_len > 0, want_bgra = bgra_len > 0, want_exr = exr_n > 0;
  if (!id || id != sc.id || !sc.preview || transparent > 1 ||
      (want_sha && (!sha_hex || sha_len != 64)) || (want_bgra && !bgra) ||
      (want_exr && !path_copy(name, exr_path, exr_n)))
    return deny_frame(id, "invalid linear preview frame");
  if (want_bgra) {
    if (!crop_w || !crop_h || (uint64_t)crop_x + crop_w > sc.w || (uint64_t)crop_y + crop_h > sc.h)
      return deny_frame(id, "expected a non-empty crop inside the source texture");
    uint64_t pixels = (uint64_t)dst_w * dst_h;
    if (!dst_w || !dst_h || pixels > (uint64_t)SIZE_MAX / 4u)
      return deny_frame(id, "expected a nonzero BGRA8 destination size and buffer");
    if (pixels * 4u > bgra_len)
      return deny_frame(id, "BGRA8 destination is smaller than dst_w * dst_h * 4 bytes");
  }
  size_t bytes = (size_t)sc.w * sc.h * 8;
  BsHalf *dst = compose_half(transparent != 0, err, sizeof err);
  reset_frame();
  if (!dst)
    return bs_media_error(err);
  if (want_sha)
    bs_linux_sha256_hex(dst, bytes, hex);
  if (want_bgra && !bs_linux_linear_to_bgra8(dst, sc.w, sc.h, transparent != 0,
                                             crop_x, crop_y, crop_w, crop_h, dst_w, dst_h,
                                             bgra, (size_t)bgra_len, err, sizeof err))
    return bs_media_error(*err ? err : "linear preview emit failed");
  if (want_exr) {
    BsLinearExrInfo info = standard;
    info.width = sc.w;
    info.height = sc.h;
    if (!bs_linear_exr_write(name, &info, dst, (size_t)sc.w * 8, bytes, err, sizeof err))
      return bs_media_error(*err ? err : "linear preview emit failed");
  }
  if (want_sha)
    memcpy(sha_hex, hex, 64);
  return 1;
}

uint64_t bloodshot_linear_cache_stats(uint64_t id, uint64_t *stats, uint64_t len) {
  if (!id || id != sc.id || !stats || len != 6)
    return 0;
  BsLinuxCacheStats s = bs_linux_seq_stats(sc.seq);
  stats[0] = s.hits;
  stats[1] = s.misses;
  stats[2] = s.dirty_reloads;
  stats[3] = s.evictions;
  stats[4] = s.resident_frames;
  stats[5] = s.resident_bytes;
  return 1;
}

uint64_t bloodshot_linear_finish(uint64_t id) {
  if (!id || id != sc.id || sc.count || !sc.end)
    return bs_media_error("unfinished linear frame");
  if (sc.master) {
    char err[256] = {0};
    if (!bs_master_finish(sc.master, err, sizeof err)) return bs_media_error(err);
    sc.end = sc.at;
  }
#if defined(_WIN32)
  if (sc.dir.handle && !bs_media_dir_private(&sc.dir))
    return bs_media_error("EXR staging directory changed");
#else
  if (sc.dir >= 0 && !bs_same_stage(sc.dir, sc.output))
    return bs_media_error("EXR staging directory changed");
#endif
  return sc.at == sc.end ? 1 : bs_media_error("incomplete linear output");
}
