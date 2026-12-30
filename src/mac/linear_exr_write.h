// Scanline EXR frame writer extracted from linear_exr.m. Pure C23 (plain #include,
// no Objective-C) so src/linux/exr.c and Windows builds share it unchanged.
#ifndef BLOODSHOT_LINEAR_EXR_WRITE_H
#define BLOODSHOT_LINEAR_EXR_WRITE_H

#include "linear_exr.h"
#include "linear_exr_internal.h"

#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/uio.h>
#endif

#if !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif

// Write only the structural attributes and the supplied color tags. In particular,
// an untagged frame stays untagged rather than acquiring assumed display primaries.
typedef struct {
    uint8_t bytes[1024];
    size_t used;
} OutputHeader;

static inline bool attribute(OutputHeader *h, const char *name, const char *type, const void *data, uint32_t size) {
    size_t n = strlen(name) + 1, t = strlen(type) + 1;
    if (n + t + 4 + size >= sizeof(h->bytes) - h->used) return false; // reserve the terminator
    uint8_t *p = h->bytes + h->used;
    memcpy(p, name, n);
    memcpy(p + n, type, t);
    put_word(p + n + t, size);
    memcpy(p + n + t + 4, data, size);
    h->used += n + t + 4 + size;
    return true;
}

static inline bool make_header(OutputHeader *h, const BsLinearExrInfo *info, Error e) {
    uint32_t sample = info->pixel_type == BS_LINEAR_EXR_FLOAT ? BS_LINEAR_EXR_FLOAT : BS_LINEAR_EXR_HALF;
    put_word(h->bytes, EXR_MAGIC);
    put_word(h->bytes + 4, 2);
    h->used = 8;
    uint8_t channels[73] = {0};
    for (size_t i = 0; i < 4; i++) {
        uint8_t *ch = channels + i * 18;
        ch[0] = "ABGR"[i];
        put_word(ch + 2, sample);
        put_word(ch + 10, 1);
        put_word(ch + 14, 1);
    }
    uint8_t codec = (uint8_t)info->compression, order = 0;
    uint32_t box[] = {0, 0, info->width - 1, info->height - 1};
    float one = 1, center[] = {0, 0};
    uint32_t id_len = (uint32_t)strlen(info->color_interop_id);
    if (!attribute(h, "channels", "chlist", channels, sizeof(channels)) ||
        !attribute(h, "compression", "compression", &codec, 1) ||
        !attribute(h, "dataWindow", "box2i", box, 16) ||
        !attribute(h, "displayWindow", "box2i", box, 16) ||
        !attribute(h, "lineOrder", "lineOrder", &order, 1) ||
        !attribute(h, "pixelAspectRatio", "float", &one, 4) ||
        !attribute(h, "screenWindowCenter", "v2f", center, 8) ||
        !attribute(h, "screenWindowWidth", "float", &one, 4) ||
        (info->has_chromaticities && !attribute(h, "chromaticities", "chromaticities", info->chromaticities, 32)) ||
        (id_len && !attribute(h, "colorInteropID", "string", info->color_interop_id, id_len)))
        return fail(e, "EXR: output metadata exceeds the header budget");
    h->bytes[h->used++] = 0;
    return true;
}

static inline bool write_at(int fd, const uint8_t *p, size_t n, uint64_t offset, Error e) {
#if defined(_WIN32)
    if (!bs_media_pwrite(fd, p, n, offset)) {
        char why[256];
        return fail(e, "EXR: write failed at byte %llu: %s", (unsigned long long)offset,
                    bs_media_win32_error(why, sizeof why));
    }
    return true;
#else
    while (n) {
        ssize_t sent = pwrite(fd, p, n, (off_t)offset);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) return fail(e, "EXR: write failed: %s", sent ? strerror(errno) : "no progress");
        p += sent;
        offset += (uint64_t)sent;
        n -= (size_t)sent;
    }
    return true;
#endif
}

typedef struct {
    const BsExrFile *file;
    const BsExrPlan *plan;
    const uint8_t *src;
    uint8_t *scratch, *records;
    size_t stride, raw, slot, first, n, workers;
} ExrWriteCtx;

static inline void write_batch_lane(void *ptr, unsigned lane) {
    const ExrWriteCtx *c = ptr;
    uint8_t *planes = c->scratch + (size_t)lane * 2 * c->raw;
    for (size_t j = lane; j < c->n; j += c->workers)
        bs_exr_pack_chunk(c->file, c->plan, c->src, c->stride, c->first + j,
                          planes, planes + c->raw, c->records + j * c->slot);
}

static inline bool write_frame(int fd, const BsLinearExrInfo *info, const void *pixels, size_t stride, Error e) {
    OutputHeader header;
    if (!make_header(&header, info, e) || !write_at(fd, header.bytes, header.used, 0, e)) return false;
    BsExrFile f = {.info = *info, .fd = fd};
    size_t sample = f.info.pixel_type == BS_LINEAR_EXR_FLOAT ? 4 : 2;
    f.line_bytes = (size_t)f.info.width * 4 * sample;
    f.count = (f.info.height - 1) / lines_per_chunk(&f) + 1;
    BsExrPlan plan = {0};
    for (size_t c = 0; c < 4; c++) {
        plan.offset[c] = (3 - c) * f.info.width * sample;
        plan.kind[c] = sample == 4 ? EXR_SAMPLE_FLOAT : EXR_SAMPLE_HALF;
    }
    size_t count = f.count, workers = bs_exr_workers(count);
    size_t raw = lines_per_chunk(&f) * f.line_bytes, slot = raw + 8;
    // Bound the number of pending records (<= 64 MiB above one record per lane),
    // even for an 8K FLOAT image. The workers only compress; a single writer
    // assigns all offsets in row order.
    size_t batch = workers * (lines_per_chunk(&f) == 1 ? 32 : 4);
    const size_t max_batch_bytes = 64u * 1024u * 1024u;
    if (batch > workers && batch > max_batch_bytes / slot) {
        size_t fit = max_batch_bytes / slot;
        batch = fit > workers ? fit : workers;
    }
    if (batch > count) batch = count;
    size_t table = count * sizeof(uint64_t);
    uint64_t *offsets = malloc(table + workers * 2 * raw + batch * slot);
    if (!offsets) return fail(e, "EXR: cannot allocate output buffers");
    uint8_t *scratch = (uint8_t *)offsets + table;
    uint8_t *records = scratch + workers * 2 * raw;
    uint64_t pos = header.used + table;
    bool ok = true;
    for (size_t first = 0; ok && first < count; first += batch) {
        size_t n = count - first < batch ? count - first : batch;
        size_t lanes = n < workers ? n : workers;
        ExrWriteCtx ctx = {&f, &plan, pixels, scratch, records, stride, raw, slot, first, n, lanes};
        bs_exr_parallel(lanes, write_batch_lane, &ctx);
#if defined(__APPLE__) || defined(__linux__)
        enum { EXR_IOV_MAX = 256 };
        struct iovec iov[EXR_IOV_MAX];
        for (size_t j = 0; ok && j < n;) {
            size_t cnt = 0;
            uint64_t start_pos = pos;
            while (j < n && cnt < EXR_IOV_MAX) {
                uint8_t *record = records + j * slot;
                uint32_t stored = word(record + 4);
                if (!stored) { ok = fail(e, "EXR: deflate failed at chunk %zu", first + j); break; }
                offsets[first + j] = pos;
                iov[cnt].iov_base = record;
                iov[cnt].iov_len = (size_t)stored + 8u;
                pos += (uint64_t)stored + 8u;
                cnt++;
                j++;
            }
            size_t idx = 0;
            while (ok && idx < cnt) {
                ssize_t sent = pwritev(fd, iov + idx, (int)(cnt - idx), (off_t)start_pos);
                if (sent < 0 && errno == EINTR) continue;
                if (sent <= 0) { ok = fail(e, "EXR: write failed: %s", sent ? strerror(errno) : "no progress"); break; }
                start_pos += (uint64_t)sent;
                size_t rem = (size_t)sent;
                while (idx < cnt && rem >= iov[idx].iov_len) { rem -= iov[idx].iov_len; idx++; }
                if (idx < cnt && rem > 0) {
                    iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
                    iov[idx].iov_len -= rem;
                }
            }
        }
#else
        for (size_t j = 0; ok && j < n; j++) {
            const uint8_t *record = records + j * slot;
            uint32_t stored = word(record + 4);
            offsets[first + j] = pos;
            ok = stored ? write_at(fd, record, stored + 8, pos, e)
                        : fail(e, "EXR: deflate failed at chunk %zu", first + j);
            pos += stored + 8;
        }
#endif
    }
    if (ok) ok = write_at(fd, (const uint8_t *)offsets, table, header.used, e);
    free(offsets);
    return ok;
}

#if !defined(_WIN32)
#pragma GCC visibility pop
#endif

#endif
