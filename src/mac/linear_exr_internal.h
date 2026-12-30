// Scanline EXR internals, shared by linear_exr.m (header parsing, chunk index, public
// entrypoints, write path) and linear_exr_decode.m (predictor, NEON plane transforms, the
// parallel decode). Not part of the plate contract: nothing here is exported.
#ifndef BLOODSHOT_LINEAR_EXR_INTERNAL_H
#define BLOODSHOT_LINEAR_EXR_INTERNAL_H

#include "linear_exr.h"

#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include "../win/media_shared.h"
// The media ABI's path budget, matching PATH_MAX on Linux.
enum { BS_EXR_PATH_MAX = BS_MEDIA_PATH_MAX };
#else
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
enum { BS_EXR_PATH_MAX = PATH_MAX };
#endif

typedef void (*BsExrLaneFn)(void *ctx, unsigned lane);
#ifdef __APPLE__
#include <dispatch/dispatch.h>
static inline void bs_exr_parallel(size_t n, BsExrLaneFn fn, void *ctx) {
    dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t lane) { fn(ctx, (unsigned)lane); });
}
#else
#include "../linux/rows.h"
#if defined(__linux__) && defined(_GNU_SOURCE)
#include <sched.h>
#endif
static inline void bs_exr_parallel(size_t n, BsExrLaneFn fn, void *ctx) {
    bs_rows((unsigned)n, fn, ctx);
}
#if !defined(_WIN32)
#define st_mtimespec st_mtim
#define st_ctimespec st_ctim
#endif
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__) && !defined(__APPLE__)
#include <emmintrin.h>
#endif

// A HALF sample is a uint16_t word converted by linear_exr.h's bit-exact converters; no
// media source depends on the _Float16 type or its compiler-rt conversion builtins.
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define BS_EXR_HAS_F16 1
#else
#define BS_EXR_HAS_F16 0
#endif

enum {
    EXR_MAGIC = 20000630,
    EXR_TILED = 0x200,
    EXR_LONG_NAMES = 0x400,
    EXR_MULTIPART = 0x1000,
    EXR_MAX_FILE = 512 * 1024 * 1024,
    EXR_MAX_HEADER = 64 * 1024,
    EXR_MAX_ATTRIBUTES = 128,
    EXR_MAX_SIDE = 8192,
    EXR_MAX_PIXELS = 8192 * 4320,
    EXR_WORKERS = 24,
    EXR_MAX_CHANNELS = 64,
    EXR_LAYER_MAX = 128,
    EXR_HALF_ONE = 0x3c00,
};

// Clamp parallel EXR lanes to the host's available CPU count so smaller hosts do
// not over-allocate per-lane scratch buffers while wide hosts saturate deflate.
static inline size_t bs_exr_workers(size_t jobs) {
    size_t cap = EXR_WORKERS;
#if defined(__APPLE__)
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 0 && (size_t)cpus < cap) cap = (size_t)cpus;
#elif defined(_WIN32)
    size_t cpus = 0;
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask)
        cpus = (size_t)__builtin_popcountll((unsigned long long)proc_mask);
    if (!cpus) cpus = (size_t)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (cpus > 0 && cpus < cap) cap = cpus;
#else
    long cpus = 0;
#if defined(__linux__) && defined(_GNU_SOURCE)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) cpus = CPU_COUNT(&set);
#endif
    if (cpus <= 0) cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 0 && (size_t)cpus < cap) cap = (size_t)cpus;
#endif
    return jobs < cap ? jobs : cap;
}

// 1.0h, the alpha a layer without an alpha channel carries.
enum { EXR_SAMPLE_CONST = 0, EXR_SAMPLE_HALF = 1, EXR_SAMPLE_FLOAT = 2 };

typedef struct {
    char *buf;
    size_t cap;
} Error;

static inline Error error_buffer(char *buf, size_t cap) {
    if (buf && cap) buf[0] = '\0';
    return (Error){buf, cap};
}

__attribute__((format(printf, 2, 3)))
static inline bool fail(Error e, const char *fmt, ...) {
    if (e.buf && e.cap) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(e.buf, e.cap, fmt, args);
        va_end(args);
    }
    return false;
}

static inline uint32_t word(const uint8_t *p) {
    uint32_t value;
    memcpy(&value, p, sizeof(value));
    return value;
}

static inline void put_word(uint8_t *p, uint32_t value) {
    memcpy(p, &value, sizeof(value));
}

// Length of a bounded, printable ASCII, NUL-terminated string, or SIZE_MAX.
static inline size_t printable(const char *s, size_t cap) {
    size_t n = strnlen(s, cap);
    if (n == cap) return SIZE_MAX;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c > 0x7e) return SIZE_MAX;
    }
    return n;
}

static inline uint16_t half_from_float(float v) {
    return bs_half_from_float(v); // round to nearest even; NaN and Inf stay non-finite
}

static inline float float_from_half(uint16_t bits) {
    return bs_float_from_half(bits);
}

// What stable() compares: POSIX stat's size and mtime/ctime, the Windows file identity's
// size and last-write/creation times.
typedef struct {
    uint64_t size;
    bool regular;
    int64_t mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
} BsExrStat;

static inline bool bs_exr_fstat(int fd, BsExrStat *st) {
#if defined(_WIN32)
    BsMediaStat win;
    if (!bs_media_fstat(fd, &win)) return false;
    *st = (BsExrStat){.size = win.size, .regular = win.regular, .mtime_sec = win.mtime_sec,
                      .mtime_nsec = win.mtime_nsec, .ctime_sec = win.ctime_sec,
                      .ctime_nsec = win.ctime_nsec};
    return true;
#else
    struct stat posix;
    if (fstat(fd, &posix)) return false;
    *st = (BsExrStat){
        .size = (uint64_t)posix.st_size,
        .regular = S_ISREG(posix.st_mode),
        .mtime_sec = (int64_t)posix.st_mtimespec.tv_sec,
        .mtime_nsec = (int64_t)posix.st_mtimespec.tv_nsec,
        .ctime_sec = (int64_t)posix.st_ctimespec.tv_sec,
        .ctime_nsec = (int64_t)posix.st_ctimespec.tv_nsec,
    };
    return true;
#endif
}

static inline bool bs_exr_same_stat(const BsExrStat *a, const BsExrStat *b) {
    return a->size == b->size && a->mtime_sec == b->mtime_sec && a->mtime_nsec == b->mtime_nsec &&
           a->ctime_sec == b->ctime_sec && a->ctime_nsec == b->ctime_nsec;
}

static inline const char *bs_exr_io_error(char *buf, size_t cap) {
#if defined(_WIN32)
    return bs_media_win32_error(buf, cap);
#else
    snprintf(buf, cap, "%s", strerror(errno));
    return buf;
#endif
}

#if BS_EXR_HAS_F16
// Eight FLOAT samples as HALF words. NaN and Inf stay non-finite so a Metal shader can
// reject them instead of folding them into a number.
static inline uint16x8_t half8_from_floats(const float *src) {
    return vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src))),
                        vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + 4))));
}

static inline void floats8_from_half(float *dst, uint16x8_t h) {
    vst1q_f32(dst, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))));
    vst1q_f32(dst + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h))));
}
#endif

// One channel exactly as the header declares it.
typedef struct {
    const char *name; // borrows BsExrFile.header
    uint8_t type;     // 1 HALF, 2 FLOAT
    size_t offset;    // bytes from the start of one scanline's plane block
    size_t size;      // bytes per sample
} BsExrChannel;

typedef struct {
    uint8_t *header; // retained attribute bytes that channel names point into
    BsLinearExrInfo info;
    BsExrChannel channels[EXR_MAX_CHANNELS];
    size_t channel_count;
    size_t line_bytes;  // every channel of one scanline (width * pixel_bytes)
    size_t pixel_bytes; // sum of sample sizes across all channels in the selected part
    int select[4];      // channel feeding R, G, B, A; -1 fills 1.0h
    bool tiled;         // ONE_LEVEL tiledimage part
    bool multipart;     // OpenEXR v2 multi-part file (4-byte part index per chunk)
    bool named_part;    // layer matched a multi-part header's name directly
    uint32_t part_index;
    uint32_t tile_w, tile_h, tiles_x, tiles_y;
    uint64_t table_offset; // byte offset of the selected part's chunk offset table
    uint64_t data_start;   // byte offset immediately after all parts' offset tables
    size_t count;          // chunks in the selected part
    int fd;
    BsExrStat before;
    uint64_t *offsets; // count + 1 entries; the last one is the file size
} BsExrFile;

// Where each output sample comes from inside one decompressed scanline.
typedef struct {
    size_t offset[4];
    uint8_t kind[4]; // EXR_SAMPLE_*
    bool abgr_half, abgr_float;
} BsExrPlan;

static inline size_t lines_per_chunk(const BsExrFile *f) {
    return f->info.compression == BS_LINEAR_EXR_ZIP ? 16 : 1;
}

static inline size_t chunk_header_bytes(const BsExrFile *f) {
    return (f->multipart ? 4u : 0u) + (f->tiled ? 20u : 8u);
}

static inline void tile_dims(const BsExrFile *f, size_t index, uint32_t *tx, uint32_t *ty,
                             uint32_t *tw, uint32_t *th) {
    uint32_t x = (uint32_t)(index % f->tiles_x);
    uint32_t y = (uint32_t)(index / f->tiles_x);
    uint32_t rx = f->info.width - x * f->tile_w;
    uint32_t ry = f->info.height - y * f->tile_h;
    if (tx) *tx = x;
    if (ty) *ty = y;
    if (tw) *tw = rx < f->tile_w ? rx : f->tile_w;
    if (th) *th = ry < f->tile_h ? ry : f->tile_h;
}

static inline size_t chunk_bytes(const BsExrFile *f, size_t index) {
    if (f->tiled) {
        uint32_t tw = 0, th = 0;
        tile_dims(f, index, NULL, NULL, &tw, &th);
        return (size_t)tw * (size_t)th * f->pixel_bytes;
    }
    size_t step = lines_per_chunk(f);
    size_t left = f->info.height - index * step;
    return (left < step ? left : step) * f->line_bytes;
}

static inline bool read_at(int fd, void *data, size_t n, uint64_t offset, Error e) {
#if defined(_WIN32)
    // Positional reads never move the shared file pointer, so decoder lanes stay independent.
    if (!bs_media_pread(fd, data, n, offset)) {
        char why[256];
        return fail(e, "EXR: read failed at byte %llu: %s", (unsigned long long)offset,
                    bs_media_win32_error(why, sizeof why));
    }
    return true;
#else
    uint8_t *p = data;
    while (n) {
        ssize_t got = pread(fd, p, n, (off_t)offset);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) return fail(e, "EXR: read failed: %s", strerror(errno));
        if (!got) return fail(e, "EXR: unexpected end of file at byte %llu", (unsigned long long)offset);
        p += got;
        offset += (uint64_t)got;
        n -= (size_t)got;
    }
    return true;
#endif
}

static inline bool valid_record(const BsExrFile *f, size_t i, const uint8_t *record, Error e) {
    const uint8_t *p = record;
    if (f->multipart) {
        if (word(p) != f->part_index)
            return fail(e, "EXR: part number disagrees with index at chunk %zu", i);
        p += 4;
    }
    size_t hdr = chunk_header_bytes(f);
    size_t raw = chunk_bytes(f, i);
    uint32_t stored = 0;
    if (f->tiled) {
        uint32_t tx = 0, ty = 0;
        tile_dims(f, i, &tx, &ty, NULL, NULL);
        if (word(p) != tx || word(p + 4) != ty || word(p + 8) != 0 || word(p + 12) != 0)
            return fail(e, "EXR: tile coordinates disagree with index at chunk %zu", i);
        stored = word(p + 16);
    } else {
        if ((uint64_t)word(p) != i * lines_per_chunk(f))
            return fail(e, "EXR: scanline or length disagrees with index at chunk %zu", i);
        stored = word(p + 4);
        if (!f->multipart) {
            if (stored != f->offsets[i + 1] - f->offsets[i] - 8)
                return fail(e, "EXR: scanline or length disagrees with index at chunk %zu", i);
            return true;
        }
    }
    if (!stored || stored > raw ||
        (f->info.compression == BS_LINEAR_EXR_NONE && stored != raw) ||
        (uint64_t)stored > f->before.size - f->offsets[i] - hdr)
        return fail(e, "EXR: invalid chunk length at chunk %zu", i);
    return true;
}

// --- linear_exr_decode.m

// Fill the channel table from the chlist bytes and resolve the requested layer into
// f->info and f->select, failing on an unsupported, unsorted or missing channel.
bool bs_exr_channels(const uint8_t *data, uint32_t size, size_t name_limit, BsExrFile *f, Error e);
bool bs_exr_select(BsExrFile *f, const char *layer, Error e);
// Resolve f->select into the byte offsets and sample kinds one scanline holds.
void bs_exr_plan(const BsExrFile *f, BsExrPlan *plan);
// Inflate every chunk into RGBA16 rows. False, with a diagnostic, if any chunk fails.
bool bs_exr_decode(const BsExrFile *f, uint16_t *pixels, Error e);
// Pack one chunk from RGBA16 rows, delta-code it and deflate it into record.
void bs_exr_pack_chunk(const BsExrFile *f, const BsExrPlan *plan, const uint8_t *pixels,
                       size_t stride, size_t index, uint8_t *raw, uint8_t *delta, uint8_t *record);

#endif
