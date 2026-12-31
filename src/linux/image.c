#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include "../mac/linear_exr.h"
#include "../gpu/color_transfer_abi.h"
#include <png.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static _Thread_local struct {
  uint8_t *data;
  uint64_t len, id;
} images[64];
static _Thread_local uint64_t next = 64;
static _Thread_local char error[BS_ERROR_CAP];

uint64_t bloodshot_media_last_error(uint8_t *p, uint64_t n) {
  if (!error[0])
    bs_err_set(error, sizeof error, "unsupported Linux media operation");
  uint64_t size = bs_err_copy(error, sizeof error, p, n);
  error[0] = 0;
  return size;
}
uint64_t bs_linux_error(const char *);
#include <cairo/cairo.h>
#include <libexif/exif-data.h>
#include <math.h>
#include "jpeg_read.h"
#include "png_linear.h"

static uint64_t store(uint8_t *pixels, uint32_t w, uint32_t h, uint64_t *meta) {
  for (unsigned i = 0; i < 64; i++) {
    if (images[i].data)
      continue;
    images[i].data = pixels;
    images[i].len = 4ull * w * h;
    images[i].id = next + i;
    next += 64;
    meta[0] = w;
    meta[1] = h;
    meta[2] = images[i].len;
    return images[i].id;
  }
  free(pixels);
  return bs_linux_error("image slot limit");
}

static unsigned orientation(const uint8_t *data, size_t size) {
  unsigned result = 1;
  if (size < 20 || png_sig_cmp(data, 0, 8))
    return 0;
  for (size_t pos = 8; pos <= size - 12;) {
    uint32_t n = png_get_uint_32(data + pos);
    if (n > size - pos - 12)
      return 0;
    const uint8_t *tag = data + pos + 4;
    if (!memcmp(tag, "IEND", 4))
      return n ? 0 : result;
    if (!memcmp(tag, "eXIf", 4) && n <= 65535) {
      // PNG eXIf starts at the TIFF header. libexif expects the APP1 prefix.
      uint8_t *block = malloc(n + 6);
      if (!block)
        return 0;
      memcpy(block, "Exif\0\0", 6);
      memcpy(block + 6, tag + 4, n);
      ExifData *ex = exif_data_new_from_data(block, n + 6);
      free(block);
      if (ex) {
        ExifEntry *e = exif_data_get_entry(ex, EXIF_TAG_ORIENTATION);
        if (e && e->data && e->size >= 2)
          result = exif_get_short(e->data, exif_data_get_byte_order(ex));
        exif_data_unref(ex);
      }
    }
    pos += (size_t)12 + n;
  }
  return 0;
}
// Drops PNG color-space chunks in place; caller must validate with orientation() first.
static size_t strip_png_color(uint8_t *data, size_t size) {
  size_t out = 8;
  for (size_t pos = 8; pos <= size - 12;) {
    const size_t chunk = (size_t)12 + png_get_uint_32(data + pos);
    const uint8_t *tag = data + pos + 4;
    const bool end = !memcmp(tag, "IEND", 4);
    if (memcmp(tag, "cICP", 4) && memcmp(tag, "cHRM", 4) &&
        memcmp(tag, "gAMA", 4) && memcmp(tag, "iCCP", 4) &&
        memcmp(tag, "sRGB", 4)) {
      if (out != pos) memmove(data + out, data + pos, chunk);
      out += chunk;
    }
    if (end) break;
    pos += chunk;
  }
  return out;
}
static uint64_t image_open_slice(const uint8_t *path, uint64_t len,
                                 uint64_t *meta, uint64_t cap, bool raw_rgb) {
  if (!path || !len || len >= 4096 || memchr(path, 0, len) || !meta || cap < 3)
    return 0;
  char name[4096];
  memcpy(name, path, len);
  name[len] = 0;
  FILE *file = fopen(name, "rb");
  if (!file)
    return bs_linux_error("cannot open image");
  struct stat st;
  if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      st.st_size > 128 * 1024 * 1024) {
    fclose(file);
    return bs_linux_error("expected a regular image up to 128 MiB");
  }
  size_t size = st.st_size;
  uint8_t *data = malloc(size);
  const bool read_ok = data && fread(data, 1, size, file) == size;
  fclose(file);
  png_image im = {.version = PNG_IMAGE_VERSION};
  uint8_t *pixels = NULL, *rot = NULL;
  unsigned w = 0, h = 0, turn = 0;
  const bool is_jpeg = read_ok && bs_is_jpeg(data, size);
  if (is_jpeg) {
    turn = bs_jpeg_orientation(data, size);
    if (!turn || turn > 8)
      goto bad;
    pixels = bs_jpeg_decode_rgba(data, size, 33554432u, &w, &h);
    if (!pixels)
      goto bad;
  } else {
    turn = read_ok ? orientation(data, size) : 0;
    if (!turn || turn > 8)
      goto bad;
    const size_t png_size = raw_rgb ? strip_png_color(data, size) : size;
    if (!png_image_begin_read_from_memory(&im, data, png_size))
      goto bad;
    im.format = PNG_FORMAT_RGBA;
    // Treat untagged 16-bit PNGs (no sRGB/gAMA chunk) as sRGB, matching macOS
    // ImageIO and Windows WIC; explicit sRGB and gAMA chunks stay respected.
    im.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;
    w = im.width;
    h = im.height;
    if (!w || !h || (uint64_t)w * h > 33554432)
      goto bad;
    pixels = malloc(4ull * w * h);
    if (!pixels || !png_image_finish_read(&im, NULL, pixels, 0, NULL))
      goto bad;
  }
  if (turn != 1) {
    rot = malloc(4ull * w * h);
    if (!rot)
      goto bad;
    for (unsigned y = 0; y < h; y++)
      for (unsigned x = 0; x < w; x++) {
        unsigned a =
            turn == 2 || turn == 3 || turn == 7 || turn == 8 ? w - 1 - x : x;
        unsigned b =
            turn == 3 || turn == 4 || turn == 6 || turn == 7 ? h - 1 - y : y;
        size_t i = turn < 5 ? b * w + a : a * h + b;
        memcpy(rot + 4 * i, pixels + 4 * (y * w + x), 4);
      }
    free(pixels);
    pixels = rot;
  }
  free(data);
  png_image_free(&im);
  return store(pixels, turn < 5 ? w : h, turn < 5 ? h : w, meta);
bad:
  bs_err_set(error, sizeof error,
             im.message[0] ? im.message
             : is_jpeg     ? "invalid, truncated or oversized JPEG"
                           : "invalid, truncated or oversized PNG or JPEG");
  free(data);
  free(pixels);
  png_image_free(&im);
  return 0;
}
uint64_t bloodshot_image_open_slice(const uint8_t *path, uint64_t len,
                                    uint64_t *meta, uint64_t cap) {
  return image_open_slice(path, len, meta, cap, false);
}
uint64_t bloodshot_image_open_raw_slice(const uint8_t *path, uint64_t len,
                                        uint64_t *meta, uint64_t cap) {
  return image_open_slice(path, len, meta, cap, true);
}

#pragma GCC visibility push(hidden)
// Decode a PNG (8- or 16-bit, preserving alpha) or JPEG into associated
// linear-sRGB RGBA16F with EXIF orientation applied. Caller frees *out_px.
bool bs_image_decode_linear_rgba16f(const char *path, BsHalf **out_px,
                                    uint32_t *out_w, uint32_t *out_h,
                                    char *err, size_t cap) {
  if (!path || !out_px || !out_w || !out_h) {
    bs_err_set(err, cap, "invalid image decode arguments");
    return false;
  }
  FILE *file = fopen(path, "rb");
  if (!file) { bs_err_set(err, cap, "cannot open image frame"); return false; }
  struct stat st;
  if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      st.st_size > 128 * 1024 * 1024) {
    fclose(file);
    bs_err_set(err, cap, "expected a regular image up to 128 MiB");
    return false;
  }
  size_t size = (size_t)st.st_size;
  uint8_t *data = malloc(size);
  const bool read_ok = data && fread(data, 1, size, file) == size;
  fclose(file);
  uint8_t *jpg = NULL;
  BsHalf *out = NULL;
  const bool is_jpeg = read_ok && bs_is_jpeg(data, size);
  if (is_jpeg) {
    if (!bs_jpeg_valid(data, size, 16384u, 33554432u)) goto bad;
    unsigned w = 0, h = 0, turn = bs_jpeg_orientation(data, size);
    if (!turn || turn > 8) goto bad;
    jpg = bs_jpeg_decode_rgba(data, size, 33554432u, &w, &h);
    if (!jpg) goto bad;
    out = malloc((size_t)w * h * 4u * sizeof(BsHalf));
    if (!out) goto bad;
    for (unsigned y = 0; y < h; y++)
      for (unsigned x = 0; x < w; x++) {
        const uint8_t *s = jpg + ((size_t)y * w + x) * 4u;
        BsHalf *d = out + bs_oriented_pixel_index(x, y, w, h, turn) * 4u;
        d[0] = bs_half_from_float(bs_srgb_to_lin((float)s[0] / 255.0f));
        d[1] = bs_half_from_float(bs_srgb_to_lin((float)s[1] / 255.0f));
        d[2] = bs_half_from_float(bs_srgb_to_lin((float)s[2] / 255.0f));
        d[3] = BS_HALF_ONE;
      }
    *out_w = turn < 5 ? w : h;
    *out_h = turn < 5 ? h : w;
  } else {
    unsigned turn = read_ok ? orientation(data, size) : 0;
    out = bs_png_decode_linear_rgba16f(data, size, turn, 33554432u, out_w, out_h);
    if (!out) goto bad;
  }
  free(data);
  free(jpg);
  *out_px = out;
  return true;
bad:
  bs_err_set(err, cap, is_jpeg ? "invalid, truncated or oversized JPEG"
                               : "invalid, truncated or oversized PNG or JPEG");
  free(data);
  free(jpg);
  free(out);
  return false;
}
#pragma GCC visibility pop

// Linux font and drawn equivalents, not system SF symbol artwork. Keep the
// tint straight; the UI sampler handles conversion and premultiplication.
uint64_t bloodshot_sfsymbol_open_slice(const uint8_t *name, uint64_t len,
                                          const float *p, uint64_t n,
                                          uint64_t *meta, uint64_t cap) {
  if (!name || !len || !p || n < 7 || !meta || cap < 3)
    return bs_linux_error("invalid SF Symbol name, parameter or metadata slice");
  const char *glyph = len == 9 && !memcmp(name, "checkmark", 9)   ? "✓"
                      : len == 9 && !memcmp(name, "bolt.fill", 9) ? "ϟ"
                      : len == 9 && !memcmp(name, "star.fill", 9) ? "★"
                                                                  : NULL;
  bool drop = len == 9 && !memcmp(name, "drop.fill", 9);
  if (!glyph && !drop)
    return bs_linux_error("symbol has no Linux equivalent");
  for (int i = 0; i < 7; i++)
    if (!isfinite(p[i]))
      return bs_linux_error("non-finite SF Symbol parameter");
  int side = lroundf(fminf(512, fmaxf(4, p[0])) * fminf(8, fmaxf(1, p[2])));
  cairo_surface_t *surface =
      cairo_image_surface_create(CAIRO_FORMAT_A8, side, side);
  cairo_t *c = cairo_create(surface);
  if (drop) {
    cairo_save(c);
    cairo_scale(c, side, side);
    cairo_move_to(c, .5, .08);
    cairo_curve_to(c, .43, .25, .176, .428, .176, .617);
    cairo_curve_to(c, .176, 1.025, .824, 1.025, .824, .617);
    cairo_curve_to(c, .824, .428, .57, .25, .5, .08);
    cairo_close_path(c);
    cairo_restore(c);
  } else {
    cairo_select_font_face(c, "DejaVu Sans", CAIRO_FONT_SLANT_NORMAL,
                           CAIRO_FONT_WEIGHT_NORMAL);
    cairo_set_font_size(c, side * .96);
    cairo_text_extents_t box;
    cairo_text_extents(c, glyph, &box);
    cairo_move_to(c, (side - box.width) / 2 - box.x_bearing,
                  (side - box.height) / 2 - box.y_bearing);
    cairo_text_path(c, glyph);
  }
  cairo_set_source_rgba(c, 1, 1, 1, 1);
  cairo_fill_preserve(c);
  cairo_set_line_join(c, CAIRO_LINE_JOIN_ROUND);
  cairo_set_line_width(c, side * .014 * fminf(8, fmaxf(0, p[1])));
  cairo_stroke(c);
  cairo_surface_flush(surface);
  const uint8_t *alpha = cairo_image_surface_get_data(surface);
  int stride = cairo_image_surface_get_stride(surface);
  bool cairo_ok = cairo_status(c) == CAIRO_STATUS_SUCCESS &&
                  cairo_surface_status(surface) == CAIRO_STATUS_SUCCESS &&
                  alpha && stride >= side;
  uint8_t *pixels =
      cairo_ok ? malloc(4ull * (size_t)side * (size_t)side) : NULL;
  if (pixels) {
    uint8_t tint[4];
    for (int i = 0; i < 4; i++)
      tint[i] = lroundf(255 * fminf(1, fmaxf(0, p[i + 3])));
    for (int y = 0; y < side; y++)
      for (int x = 0; x < side; x++) {
        uint8_t *q = pixels + 4 * (y * side + x);
        memcpy(q, tint, 3);
        q[3] = (alpha[y * stride + x] * tint[3] + 127) / 255;
      }
  }
  cairo_destroy(c);
  cairo_surface_destroy(surface);
  if (!pixels)
    return bs_linux_error(cairo_ok ? "out of memory rasterising SF Symbol"
                                   : "cannot rasterise SF Symbol");
  return store(pixels, side, side, meta);
}
uint64_t bloodshot_image_copy_slice(uint64_t id, uint8_t *out,
                                       uint64_t cap) {
  unsigned i = id % 64;
  if (!id || !out || images[i].id != id)
    return 0;
  size_t n = cap < images[i].len ? cap : images[i].len;
  memcpy(out, images[i].data, n);
  return n;
}
void bloodshot_image_close(uint64_t id) {
  unsigned i = id % 64;
  if (images[i].id == id) {
    free(images[i].data);
    images[i].data = NULL;
    images[i].id = 0;
  }
}
uint64_t bs_linux_error(const char *s) {
  bs_err_set(error, sizeof error, s);
  return 0;
}

// Bounded-concurrency, bounded-memory pthread PNG writer queue for multi-frame
// 8-bit `--stills` batches on Linux (matching src/mac/image_png_mac.m), with
// atomic temp-and-rename publication and byte-identical output to ui_gpu_save_png.
#include "png_write.h"
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "little-endian RGBA8/BGRA8 layout");

enum {
  BS_PNG_PATH_CAP = 4096u,
  BS_PNG_QUEUE_SLOTS = 16u,
  BS_PNG_MAX_WORKERS = 16u,
};

// Cap total in-flight owned RGBA8 pixel buffers across a batch queue so 4K/8K
// exports do not spike RAM; a single frame larger than this cap still runs
// alone when no other job is in flight so submission never deadlocks.
static const size_t BS_PNG_MAX_IN_FLIGHT_BYTES = 128u * 1024u * 1024u;

static bool validate_png_path(const uint8_t *ptr, uint64_t len) {
  return ptr && len > 0u && len < BS_PNG_PATH_CAP && !memchr(ptr, 0, (size_t)len);
}

static bool validate_png_dims(const uint8_t *px_ptr, uint64_t px_len,
                              uint64_t width, uint64_t height, uint32_t is_bgra,
                              size_t *out_w, size_t *out_h, size_t *out_total) {
  if (!px_ptr || width == 0u || height == 0u || is_bgra > 1u) return false;
  if (width > 0x7FFFFFFFu || height > 0x7FFFFFFFu ||
      width > (uint64_t)(SIZE_MAX / 4u))
    return false;
  const size_t w = (size_t)width, h = (size_t)height, bpr = w * 4u;
  if (height > (uint64_t)(SIZE_MAX / bpr)) return false;
  const size_t total = bpr * h;
  if (px_len < (uint64_t)total) return false;
  *out_w = w;
  *out_h = h;
  *out_total = total;
  return true;
}

// Single-pass alpha check and copy into a malloc'd straight-alpha RGBA8 buffer,
// zeroing RGB where a == 0. Returns 1 on success, 2 on 0 < a < 255, 0 on OOM.
static uint64_t copy_binary_alpha_rgba(const uint8_t *px_ptr, size_t total,
                                       uint32_t is_bgra, uint8_t **out_rgba) {
  uint8_t *buf = malloc(total);
  if (!buf) return 0uLL;
  for (size_t i = 0u; i < total; i += 4u) {
    uint32_t word;
    memcpy(&word, px_ptr + i, sizeof word);
    uint32_t out = 0u;
    if (word < 0xff000000u) {
      if (word >= 0x01000000u) {
        free(buf);
        return 2uLL;
      }
    } else if (is_bgra) {
      out = (word & 0xff00ff00u) | ((word & 0x00ff0000u) >> 16) |
            ((word & 0x000000ffu) << 16);
    } else {
      out = word;
    }
    memcpy(buf + i, &out, sizeof out);
  }
  *out_rgba = buf;
  return 1uLL;
}

static uint64_t png_handle_make(uint32_t idx, uint64_t gen) {
  return (gen << 8) | (uint64_t)(idx + 1u);
}

static bool png_handle_split(uint64_t h, uint32_t *out_idx, uint64_t *out_gen) {
  const uint64_t low = h & 0xFFuLL, gen = h >> 8;
  if (low == 0uLL || low > BS_PNG_QUEUE_SLOTS || gen == 0uLL) return false;
  *out_idx = (uint32_t)(low - 1uLL);
  *out_gen = gen;
  return true;
}

static uint64_t png_handle_next_gen(uint64_t gen) {
  const uint64_t n = (gen + 1uLL) & 0x00FFFFFFFFFFFFFFuLL;
  return n ? n : 1uLL;
}

static size_t png_worker_budget(void) {
  long detected = 0;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) == 0) detected = CPU_COUNT(&set);
  if (detected <= 0) detected = sysconf(_SC_NPROCESSORS_ONLN);
  if (detected <= 1) return 1u;
  return (size_t)detected > BS_PNG_MAX_WORKERS ? BS_PNG_MAX_WORKERS
                                               : (size_t)detected;
}

typedef struct BsPngJob {
  struct BsPngJob *next;
  uint8_t *rgba;
  char *tmp_path;
  char *out_path; // Non-NULL while !done; freed under queue mutex on finish.
  size_t w, h, total;
  bool done;
  uint64_t status; // 1 = ok, 2 = encode/write failed, 3 = rename failed.
} BsPngJob;

typedef struct {
  pthread_mutex_t mu;
  pthread_cond_t cv, work_cv;
  pthread_t workers[BS_PNG_MAX_WORKERS];
  size_t max_jobs, nworkers, idle_workers, pending_work;
  size_t in_flight_jobs, in_flight_bytes;
  bool closing;
  uint32_t refs; // Guarded by g_png_queues_mu.
  BsPngJob *head, *tail, *work_head;
} BsPngQueue;

static pthread_mutex_t g_png_queues_mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
  bool in_use;
  uint64_t gen;
  BsPngQueue *queue;
} g_png_queues[BS_PNG_QUEUE_SLOTS];

static BsPngQueue *png_queue_retain(uint64_t handle) {
  uint32_t idx = 0u;
  uint64_t gen = 0u;
  if (!png_handle_split(handle, &idx, &gen)) return NULL;
  pthread_mutex_lock(&g_png_queues_mu);
  BsPngQueue *q = NULL;
  if (g_png_queues[idx].in_use && g_png_queues[idx].gen == gen) {
    q = g_png_queues[idx].queue;
    q->refs += 1u;
  }
  pthread_mutex_unlock(&g_png_queues_mu);
  return q;
}

static void png_queue_release(BsPngQueue *q) {
  pthread_mutex_lock(&g_png_queues_mu);
  const bool destroy = (--q->refs == 0u);
  pthread_mutex_unlock(&g_png_queues_mu);
  if (!destroy) return;
  for (BsPngJob *cur = q->head; cur;) {
    BsPngJob *nx = cur->next;
    free(cur->rgba);
    free(cur->tmp_path);
    free(cur->out_path);
    free(cur);
    cur = nx;
  }
  pthread_cond_destroy(&q->work_cv);
  pthread_cond_destroy(&q->cv);
  pthread_mutex_destroy(&q->mu);
  free(q);
}

static bool png_queue_has_active_path_locked(const BsPngQueue *q,
                                             const char *out_path) {
  for (const BsPngJob *j = q->head; j; j = j->next)
    if (!j->done && j->out_path && strcmp(j->out_path, out_path) == 0)
      return true;
  return false;
}

static bool png_queue_over_bytes_locked(const BsPngQueue *q, size_t total) {
  if (q->in_flight_jobs == 0u) return false;
  if (q->in_flight_bytes >= BS_PNG_MAX_IN_FLIGHT_BYTES) return true;
  return total > BS_PNG_MAX_IN_FLIGHT_BYTES - q->in_flight_bytes;
}

static void png_queue_release_budget(BsPngQueue *q, size_t total) {
  pthread_mutex_lock(&q->mu);
  q->in_flight_jobs -= 1u;
  q->in_flight_bytes -= total;
  pthread_cond_broadcast(&q->cv);
  pthread_mutex_unlock(&q->mu);
}

static char *dup_path_slice(const uint8_t *ptr, size_t len) {
  char *copy = malloc(len + 1u);
  if (!copy) return NULL;
  memcpy(copy, ptr, len);
  copy[len] = '\0';
  return copy;
}

static void *png_queue_worker(void *arg) {
  BsPngQueue *q = arg;
  pthread_mutex_lock(&q->mu);
  for (;;) {
    while (!q->work_head && !q->closing) {
      q->idle_workers += 1u;
      pthread_cond_wait(&q->work_cv, &q->mu);
      q->idle_workers -= 1u;
    }
    if (!q->work_head) break;
    BsPngJob *job = q->work_head;
    q->work_head = job->next;
    q->pending_work -= 1u;
    uint8_t *rgba = job->rgba;
    char *tmp_path = job->tmp_path;
    const char *out_path = job->out_path;
    const size_t w = job->w, h = job->h, total = job->total;
    job->rgba = NULL;
    job->tmp_path = NULL;
    pthread_mutex_unlock(&q->mu);

    const bool encoded =
        bs_encode_rgba_png_file(tmp_path, rgba, (uint32_t)w, (uint32_t)h);
    free(rgba);
    uint64_t status = 1uLL;
    if (!encoded) {
      (void)unlink(tmp_path);
      status = 2uLL;
    } else if (rename(tmp_path, out_path) != 0) {
      (void)unlink(tmp_path);
      status = 3uLL;
    }
    free(tmp_path);

    pthread_mutex_lock(&q->mu);
    free(job->out_path);
    job->out_path = NULL;
    job->status = status;
    job->done = true;
    q->in_flight_jobs -= 1u;
    q->in_flight_bytes -= total;
    pthread_cond_broadcast(&q->cv);
  }
  pthread_mutex_unlock(&q->mu);
  return NULL;
}

uint64_t bloodshot_image_png_queue_open(void) {
  BsPngQueue *q = calloc(1u, sizeof *q);
  if (!q) return 0uLL;
  if (pthread_mutex_init(&q->mu, NULL) != 0) { free(q); return 0uLL; }
  if (pthread_cond_init(&q->cv, NULL) != 0) {
    pthread_mutex_destroy(&q->mu);
    free(q);
    return 0uLL;
  }
  if (pthread_cond_init(&q->work_cv, NULL) != 0) {
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mu);
    free(q);
    return 0uLL;
  }
  q->max_jobs = png_worker_budget();
  q->refs = 1u;

  pthread_mutex_lock(&g_png_queues_mu);
  uint64_t handle = 0uLL;
  for (uint32_t i = 0u; i < BS_PNG_QUEUE_SLOTS; i++) {
    if (!g_png_queues[i].in_use) {
      const uint64_t gen = png_handle_next_gen(g_png_queues[i].gen);
      g_png_queues[i].in_use = true;
      g_png_queues[i].gen = gen;
      g_png_queues[i].queue = q;
      handle = png_handle_make(i, gen);
      break;
    }
  }
  pthread_mutex_unlock(&g_png_queues_mu);
  if (handle == 0uLL) png_queue_release(q);
  return handle;
}

uint64_t bloodshot_image_png_queue_submit(
    uint64_t handle, const uint8_t *tmp_ptr, uint64_t tmp_len,
    const uint8_t *out_ptr, uint64_t out_len, const uint8_t *px_ptr,
    uint64_t px_len, uint64_t width, uint64_t height, uint32_t is_bgra) {
  if (!validate_png_path(tmp_ptr, tmp_len) ||
      !validate_png_path(out_ptr, out_len))
    return 0uLL;
  size_t w = 0u, h = 0u, total = 0u;
  if (!validate_png_dims(px_ptr, px_len, width, height, is_bgra, &w, &h, &total))
    return 0uLL;
  BsPngQueue *q = png_queue_retain(handle);
  if (!q) return 0uLL;

  char out_buf[BS_PNG_PATH_CAP];
  memcpy(out_buf, out_ptr, (size_t)out_len);
  out_buf[out_len] = '\0';

  pthread_mutex_lock(&q->mu);
  while (!q->closing && (png_queue_has_active_path_locked(q, out_buf) ||
                         q->in_flight_jobs >= q->max_jobs ||
                         png_queue_over_bytes_locked(q, total)))
    pthread_cond_wait(&q->cv, &q->mu);
  if (q->closing) {
    pthread_mutex_unlock(&q->mu);
    png_queue_release(q);
    return 0uLL;
  }
  q->in_flight_jobs += 1u;
  q->in_flight_bytes += total;
  pthread_mutex_unlock(&q->mu);

  uint8_t *rgba = NULL;
  const uint64_t prep = copy_binary_alpha_rgba(px_ptr, total, is_bgra, &rgba);
  if (prep != 1uLL) {
    png_queue_release_budget(q, total);
    png_queue_release(q);
    return prep;
  }
  char *tmp_copy = dup_path_slice(tmp_ptr, (size_t)tmp_len);
  char *out_copy = dup_path_slice(out_ptr, (size_t)out_len);
  BsPngJob *job = calloc(1u, sizeof *job);
  if (!tmp_copy || !out_copy || !job) {
    free(rgba); free(tmp_copy); free(out_copy); free(job);
    png_queue_release_budget(q, total);
    png_queue_release(q);
    return 0uLL;
  }
  job->rgba = rgba;
  job->tmp_path = tmp_copy;
  job->out_path = out_copy;
  job->w = w;
  job->h = h;
  job->total = total;

  pthread_mutex_lock(&q->mu);
  bool reject = q->closing;
  if (!reject && q->idle_workers <= q->pending_work &&
      q->nworkers < q->max_jobs) {
    pthread_t th;
    if (pthread_create(&th, NULL, png_queue_worker, q) == 0)
      q->workers[q->nworkers++] = th;
    else if (q->nworkers == 0u)
      reject = true;
    else
      q->max_jobs = q->nworkers;
  }
  if (reject) {
    q->in_flight_jobs -= 1u;
    q->in_flight_bytes -= total;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    free(rgba); free(tmp_copy); free(out_copy); free(job);
    png_queue_release(q);
    return 0uLL;
  }
  if (q->tail) q->tail->next = job;
  else q->head = job;
  q->tail = job;
  if (!q->work_head) q->work_head = job;
  q->pending_work += 1u;
  pthread_cond_signal(&q->work_cv);
  pthread_mutex_unlock(&q->mu);

  png_queue_release(q);
  return 1uLL;
}

uint64_t bloodshot_image_png_queue_reap(uint64_t handle, uint32_t wait) {
  BsPngQueue *q = png_queue_retain(handle);
  if (!q) return 0uLL;
  pthread_mutex_lock(&q->mu);
  while (q->head && !q->head->done && wait != 0u)
    pthread_cond_wait(&q->cv, &q->mu);
  if (!q->head || !q->head->done) {
    pthread_mutex_unlock(&q->mu);
    png_queue_release(q);
    return 0uLL;
  }
  BsPngJob *job = q->head;
  q->head = job->next;
  if (!q->head) q->tail = NULL;
  const uint64_t status = job->status;
  pthread_mutex_unlock(&q->mu);
  free(job->out_path);
  free(job);
  png_queue_release(q);
  return status;
}

void bloodshot_image_png_queue_close(uint64_t handle) {
  uint32_t idx = 0u;
  uint64_t gen = 0u;
  if (!png_handle_split(handle, &idx, &gen)) return;
  pthread_mutex_lock(&g_png_queues_mu);
  BsPngQueue *q = NULL;
  if (g_png_queues[idx].in_use && g_png_queues[idx].gen == gen) {
    q = g_png_queues[idx].queue;
    g_png_queues[idx].in_use = false;
    g_png_queues[idx].queue = NULL;
  }
  pthread_mutex_unlock(&g_png_queues_mu);
  if (!q) return;
  pthread_mutex_lock(&q->mu);
  q->closing = true;
  pthread_cond_broadcast(&q->work_cv);
  pthread_cond_broadcast(&q->cv);
  while (q->in_flight_jobs > 0u) pthread_cond_wait(&q->cv, &q->mu);
  const size_t nw = q->nworkers;
  pthread_mutex_unlock(&q->mu);
  for (size_t i = 0u; i < nw; i++) (void)pthread_join(q->workers[i], NULL);
  png_queue_release(q);
}
