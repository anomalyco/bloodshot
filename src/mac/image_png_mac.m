// Direct ImageIO PNG export for frames whose alpha is strictly 0 or 255,
// bypassing the per-still headless ui.Window + Metal upload/draw/readback.
// Translucent frames (0 < a < 255) return 2 so capture_png.blood keeps the
// legacy BGRA8Unorm_sRGB rounding expected by preview_png_lut.
// Also provides a bounded-concurrency, bounded-memory GCD queue for multi-frame
// 8-bit `--stills` batches with atomic temp-and-rename publication.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#import "media_shared.h"

#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#pragma GCC visibility push(hidden)

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian RGBA8/BGRA8 layout");

enum {
    BS_PNG_PATH_CAP = 4096u,
    BS_PNG_QUEUE_SLOTS = 16u,
    BS_PNG_MAX_WORKERS = 4u,
};

// Cap total in-flight owned RGBA8 pixel buffers across a batch queue so 4K/8K
// exports do not spike RAM; a single frame larger than this cap still runs
// alone when no other job is in flight so submission never deadlocks.
static const size_t BS_PNG_MAX_IN_FLIGHT_BYTES = 64u * 1024u * 1024u;

static bool validate_png_path(const uint8_t *ptr, uint64_t len) {
    return ptr && len > 0u && len < BS_PNG_PATH_CAP && !memchr(ptr, 0, (size_t)len);
}

static bool validate_png_dims(
    const uint8_t *px_ptr, uint64_t px_len,
    uint64_t width, uint64_t height, uint32_t is_bgra,
    size_t *out_w, size_t *out_h, size_t *out_bpr, size_t *out_total
) {
    if (!px_ptr || width == 0u || height == 0u || is_bgra > 1u) return false;
    if (width > (uint64_t)(SIZE_MAX / 4u)) return false;
    const size_t w = (size_t)width;
    const size_t h = (size_t)height;
    const size_t bpr = w * 4u;
    if (height > (uint64_t)(SIZE_MAX / bpr)) return false;
    const size_t total = bpr * h;
    if (px_len < (uint64_t)total) return false;
    *out_w = w;
    *out_h = h;
    *out_bpr = bpr;
    *out_total = total;
    return true;
}

// Encodes straight-alpha sRGB RGBA8 synchronously to `path` (matching
// pkg/ui/mac/metal_mac.m ui_metal_save_png byte-for-byte).
static bool encode_rgba_png_file(
    const char *path, size_t path_len,
    const uint8_t *rgba, size_t w, size_t h, size_t bpr, size_t total
) {
    bool ok = false;
    @autoreleasepool {
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, rgba, total, NULL);
        CGImageRef img = (cs && prov) ? CGImageCreate(
            w, h, 8u, 32u, bpr, cs,
            (CGBitmapInfo)(kCGBitmapByteOrder32Big | kCGImageAlphaLast),
            prov, NULL, false, kCGRenderingIntentDefault
        ) : NULL;
        CFStringRef png_uti = CFSTR("public.png");
        if (@available(macOS 11.0, *)) {
            png_uti = (__bridge CFStringRef)UTTypePNG.identifier;
        }
        CFURLRef url = CFURLCreateFromFileSystemRepresentation(
            NULL, (const UInt8 *)path, (CFIndex)path_len, false);
        CGImageDestinationRef dst = (url && img)
            ? CGImageDestinationCreateWithURL(url, png_uti, 1, NULL)
            : NULL;
        if (dst && img) {
            CGImageDestinationAddImage(dst, img, NULL);
            ok = CGImageDestinationFinalize(dst);
        }
        if (dst) CFRelease(dst);
        if (url) CFRelease(url);
        if (img) CFRelease(img);
        if (prov) CFRelease(prov);
        if (cs) CFRelease(cs);
    }
    return ok;
}

// Single-pass alpha check and copy into a newly malloc'd straight-alpha RGBA8
// buffer, zeroing RGB where a == 0. Returns 1 on success, 2 if any pixel is
// translucent (0 < a < 255), or 0 on allocation failure.
static uint64_t copy_binary_alpha_rgba(
    const uint8_t *px_ptr, size_t total, uint32_t is_bgra, uint8_t **out_rgba
) {
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return 0uLL;
    if (is_bgra) {
        for (size_t i = 0u; i < total; i += 4u) {
            uint32_t word;
            memcpy(&word, px_ptr + i, sizeof word);
            if (word < 0xff000000u) {
                if (word >= 0x01000000u) {
                    free(buf);
                    return 2uLL;
                }
                const uint32_t zero = 0u;
                memcpy(buf + i, &zero, sizeof zero);
            } else {
                // Little-endian BGRA (0xFF_RR_GG_BB) -> RGBA (0xFF_BB_GG_RR).
                const uint32_t swapped = (word & 0xff00ff00u)
                    | ((word & 0x00ff0000u) >> 16)
                    | ((word & 0x000000ffu) << 16);
                memcpy(buf + i, &swapped, sizeof swapped);
            }
        }
    } else {
        for (size_t i = 0u; i < total; i += 4u) {
            uint32_t word;
            memcpy(&word, px_ptr + i, sizeof word);
            if (word < 0xff000000u) {
                if (word >= 0x01000000u) {
                    free(buf);
                    return 2uLL;
                }
                const uint32_t zero = 0u;
                memcpy(buf + i, &zero, sizeof zero);
            } else {
                memcpy(buf + i, &word, sizeof word);
            }
        }
    }
    *out_rgba = buf;
    return 1uLL;
}

// Returns:
//   1 = PNG written synchronously via ImageIO (matching ui_metal_save_png).
//   2 = contains 0 < a < 255; caller must fall back to the legacy ui.Window path.
//   0 = invalid input, allocation failure, or ImageIO write failure.
BLOODSHOT_EXPORT uint64_t bloodshot_image_write_png_slice(
    const uint8_t *path_ptr, uint64_t path_len,
    const uint8_t *px_ptr, uint64_t px_len,
    uint64_t width, uint64_t height,
    uint32_t is_bgra
) {
    if (!validate_png_path(path_ptr, path_len)) return 0uLL;
    size_t w = 0u, h = 0u, bpr = 0u, total = 0u;
    if (!validate_png_dims(px_ptr, px_len, width, height, is_bgra, &w, &h, &bpr, &total))
        return 0uLL;

    // In little-endian RGBA8 and BGRA8, byte 3 is alpha. Only pixel == 0 or
    // pixel >= 0xff000000 is zero-copy safe: ui_metal_save_png zeroes RGB when
    // a == 0, whereas straight-alpha inputs (e.g. SF Symbols) may carry tint RGB.
    bool dirty_zero = false;
    for (size_t i = 0u; i < total; i += 4u) {
        uint32_t word;
        memcpy(&word, px_ptr + i, sizeof word);
        if (word < 0xff000000u) {
            if (word >= 0x01000000u) return 2uLL;
            if (word != 0u) dirty_zero = true;
        }
    }

    uint8_t *scratch = NULL;
    const uint8_t *rgba = px_ptr;
    if (is_bgra || dirty_zero) {
        scratch = (uint8_t *)malloc(total);
        if (!scratch) return 0uLL;
        if (is_bgra) {
            for (size_t i = 0u; i < total; i += 4u) {
                const uint8_t a = px_ptr[i + 3u];
                if (a == 0u) {
                    scratch[i + 0u] = 0u;
                    scratch[i + 1u] = 0u;
                    scratch[i + 2u] = 0u;
                    scratch[i + 3u] = 0u;
                } else {
                    scratch[i + 0u] = px_ptr[i + 2u];
                    scratch[i + 1u] = px_ptr[i + 1u];
                    scratch[i + 2u] = px_ptr[i + 0u];
                    scratch[i + 3u] = 255u;
                }
            }
        } else {
            for (size_t i = 0u; i < total; i += 4u) {
                uint32_t word;
                memcpy(&word, px_ptr + i, sizeof word);
                const uint32_t out = word >= 0xff000000u ? word : 0u;
                memcpy(scratch + i, &out, sizeof out);
            }
        }
        rgba = scratch;
    }

    char path[BS_PNG_PATH_CAP];
    memcpy(path, path_ptr, (size_t)path_len);
    path[path_len] = '\0';

    const bool ok = encode_rgba_png_file(path, (size_t)path_len, rgba, w, h, bpr, total);
    free(scratch);
    return ok ? 1uLL : 0uLL;
}

typedef struct BsPngJob {
    struct BsPngJob *next;
    char *out_path; // Non-NULL while !done; freed under queue mutex on completion.
    bool done;
    uint64_t status; // 1 = ok, 2 = encode/write failed, 3 = rename failed.
} BsPngJob;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    size_t max_jobs;
    size_t in_flight_jobs;
    size_t in_flight_bytes;
    bool closing;
    uint32_t refs; // Guarded by g_png_queues_mu.
    BsPngJob *head;
    BsPngJob *tail;
} BsPngQueue;

typedef struct {
    bool in_use;
    uint64_t gen;
    BsPngQueue *queue;
} BsPngQueueSlot;

static pthread_mutex_t g_png_queues_mu = PTHREAD_MUTEX_INITIALIZER;
static BsPngQueueSlot g_png_queues[BS_PNG_QUEUE_SLOTS];

static BsPngQueue *png_queue_retain(uint64_t handle) {
    uint32_t idx = 0u;
    uint64_t gen = 0u;
    if (!bs_handle_split(handle, BS_PNG_QUEUE_SLOTS, &idx, &gen)) return NULL;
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
    BsPngJob *cur = q->head;
    while (cur) {
        BsPngJob *next = cur->next;
        free(cur->out_path);
        free(cur);
        cur = next;
    }
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mu);
    free(q);
}

static bool png_queue_has_active_path_locked(const BsPngQueue *q, const char *out_path) {
    for (const BsPngJob *j = q->head; j != NULL; j = j->next) {
        if (!j->done && j->out_path && strcmp(j->out_path, out_path) == 0) return true;
    }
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
    char *copy = (char *)malloc(len + 1u);
    if (!copy) return NULL;
    memcpy(copy, ptr, len);
    copy[len] = '\0';
    return copy;
}

// Opens a bounded async PNG writer queue; returns a non-zero handle or 0 on failure.
BLOODSHOT_EXPORT uint64_t bloodshot_image_png_queue_open(void) {
    BsPngQueue *q = (BsPngQueue *)calloc(1u, sizeof *q);
    if (!q) return 0uLL;
    if (pthread_mutex_init(&q->mu, NULL) != 0) {
        free(q);
        return 0uLL;
    }
    if (pthread_cond_init(&q->cv, NULL) != 0) {
        pthread_mutex_destroy(&q->mu);
        free(q);
        return 0uLL;
    }
    const NSUInteger cpus = NSProcessInfo.processInfo.activeProcessorCount;
    q->max_jobs = cpus < 1u ? 1u : (cpus > BS_PNG_MAX_WORKERS ? BS_PNG_MAX_WORKERS : (size_t)cpus);
    q->refs = 1u;

    pthread_mutex_lock(&g_png_queues_mu);
    uint64_t handle = 0uLL;
    for (uint32_t i = 0u; i < BS_PNG_QUEUE_SLOTS; i++) {
        if (!g_png_queues[i].in_use) {
            const uint64_t gen = bs_handle_next_gen(g_png_queues[i].gen);
            g_png_queues[i].in_use = true;
            g_png_queues[i].gen = gen;
            g_png_queues[i].queue = q;
            handle = bs_handle_make(i, gen);
            break;
        }
    }
    pthread_mutex_unlock(&g_png_queues_mu);
    if (handle == 0uLL) png_queue_release(q);
    return handle;
}

// Enqueues a binary-alpha (a == 0 or 255) PNG encode to `tmp_path` followed by
// atomic rename to `out_path`. Waits for any earlier in-flight job targeting
// the same `out_path`, and for worker-slot and 64 MiB byte-budget headroom.
// Returns:
//   1 = queued; caller reaps completion in FIFO order via queue_reap.
//   2 = contains 0 < a < 255; caller must fall back to the legacy ui.Window path.
//   0 = invalid input, closed handle, or allocation failure (nothing queued).
BLOODSHOT_EXPORT uint64_t bloodshot_image_png_queue_submit(
    uint64_t handle,
    const uint8_t *tmp_ptr, uint64_t tmp_len,
    const uint8_t *out_ptr, uint64_t out_len,
    const uint8_t *px_ptr, uint64_t px_len,
    uint64_t width, uint64_t height,
    uint32_t is_bgra
) {
    if (!validate_png_path(tmp_ptr, tmp_len) || !validate_png_path(out_ptr, out_len))
        return 0uLL;
    size_t w = 0u, h = 0u, bpr = 0u, total = 0u;
    if (!validate_png_dims(px_ptr, px_len, width, height, is_bgra, &w, &h, &bpr, &total))
        return 0uLL;

    BsPngQueue *q = png_queue_retain(handle);
    if (!q) return 0uLL;

    char out_buf[BS_PNG_PATH_CAP];
    memcpy(out_buf, out_ptr, (size_t)out_len);
    out_buf[out_len] = '\0';

    pthread_mutex_lock(&q->mu);
    while (!q->closing && (
        png_queue_has_active_path_locked(q, out_buf) ||
        q->in_flight_jobs >= q->max_jobs ||
        png_queue_over_bytes_locked(q, total)
    )) {
        pthread_cond_wait(&q->cv, &q->mu);
    }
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

    const size_t tmp_n = (size_t)tmp_len;
    const size_t out_n = (size_t)out_len;
    char *tmp_copy = dup_path_slice(tmp_ptr, tmp_n);
    char *out_copy = dup_path_slice(out_ptr, out_n);
    BsPngJob *job = (BsPngJob *)calloc(1u, sizeof *job);
    if (!tmp_copy || !out_copy || !job) {
        free(rgba);
        free(tmp_copy);
        free(out_copy);
        free(job);
        png_queue_release_budget(q, total);
        png_queue_release(q);
        return 0uLL;
    }
    job->out_path = out_copy;

    pthread_mutex_lock(&q->mu);
    if (q->closing) {
        q->in_flight_jobs -= 1u;
        q->in_flight_bytes -= total;
        pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
        free(rgba);
        free(tmp_copy);
        free(out_copy);
        free(job);
        png_queue_release(q);
        return 0uLL;
    }
    if (q->tail) q->tail->next = job;
    else q->head = job;
    q->tail = job;
    pthread_mutex_unlock(&q->mu);

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_async(dq, ^{
        const bool encoded = encode_rgba_png_file(tmp_copy, tmp_n, rgba, w, h, bpr, total);
        free(rgba);
        uint64_t status = 1uLL;
        if (!encoded) {
            (void)unlink(tmp_copy);
            status = 2uLL;
        } else if (rename(tmp_copy, out_copy) != 0) {
            (void)unlink(tmp_copy);
            status = 3uLL;
        }
        free(tmp_copy);

        pthread_mutex_lock(&q->mu);
        free(job->out_path);
        job->out_path = NULL;
        job->status = status;
        job->done = true;
        q->in_flight_jobs -= 1u;
        q->in_flight_bytes -= total;
        pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
    });

    png_queue_release(q);
    return 1uLL;
}

// Reaps the oldest submitted job in FIFO order.
// Returns:
//   0 = queue empty, invalid handle, or (when wait == 0) oldest job still running.
//   1 = encoded and atomically renamed to `out_path`.
//   2 = encode/write failed (`tmp_path` removed).
//   3 = rename failed (`tmp_path` removed).
BLOODSHOT_EXPORT uint64_t bloodshot_image_png_queue_reap(uint64_t handle, uint32_t wait) {
    BsPngQueue *q = png_queue_retain(handle);
    if (!q) return 0uLL;

    pthread_mutex_lock(&q->mu);
    while (q->head && !q->head->done && wait != 0u) {
        pthread_cond_wait(&q->cv, &q->mu);
    }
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

// Drains all in-flight jobs and closes `handle`.
BLOODSHOT_EXPORT void bloodshot_image_png_queue_close(uint64_t handle) {
    uint32_t idx = 0u;
    uint64_t gen = 0u;
    if (!bs_handle_split(handle, BS_PNG_QUEUE_SLOTS, &idx, &gen)) return;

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
    pthread_cond_broadcast(&q->cv);
    while (q->in_flight_jobs > 0u) {
        pthread_cond_wait(&q->cv, &q->mu);
    }
    pthread_mutex_unlock(&q->mu);

    png_queue_release(q);
}

#pragma GCC visibility pop
