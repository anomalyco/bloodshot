// CoreText exact typography metrics bridge for bloodshot on macOS:
// line advance, glyph-path ink bounds, cluster-snapped boundary offsets and caches.
//
// Each `bloodshot_*` entry point takes Blood's slice ABI: a `[T]` / `mut [T]` argument arrives
// as `(T *ptr, uint64_t len)`.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#if !__has_feature(objc_arc)
#error "text_metrics_mac.m requires -fobjc-arc"
#endif

#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>

#include "err_shared.h"
#include "text_metrics_internal.h"

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

#define BS_METRICS_CACHE_SZ  1024u
#define BS_CACHE_MAX_PROBES  8u
#define BS_CACHE_MAX_BYTES   96u
#define BS_MAX_TEXT_BYTES    1048576u
#define BS_OFFS_CACHE_SZ     64u

typedef struct {
    uint64_t hash;
    float    advance_pt;
    float    ink[4];
    uint16_t size_milli;
    uint8_t  face;
    uint8_t  len;
    bool     used;
    bool     has_advance;
    bool     has_ink;
    uint8_t  bytes[BS_CACHE_MAX_BYTES];
} BsMeasureCacheEntry;

// One line's cluster-snapped boundary offsets (`count` of them; 0 marks a free slot).
typedef struct {
    uint64_t hash;
    uint16_t size_milli;
    uint8_t  face, len, count;
    uint8_t  bytes[BS_CACHE_MAX_BYTES];
    float    off[BS_CACHE_MAX_BYTES + 1u];
} BsOffsetsEntry;

static BsMeasureCacheEntry g_cache[BS_METRICS_CACHE_SZ];
static BsOffsetsEntry      g_offs[BS_OFFS_CACHE_SZ];
// Monotonic generation under g_tm_mu; bumped on every forget_face_locked / face install.
static uint64_t            g_face_epoch = 0uLL;

void bs_tm_clear_measure_caches_locked(void) {
    g_face_epoch++;
    memset(g_cache, 0, sizeof(g_cache));
    memset(g_offs, 0, sizeof(g_offs));
}

static inline uint64_t fnv1a_key(const uint8_t *bytes, uint32_t len, uint16_t size_milli, uint8_t face) {
    uint64_t h = 14695981039346656037uLL;
    for (uint32_t i = 0u; i < len; i++) {
        h = (h ^ bytes[i]) * 1099511628211uLL;
    }
    h = (h ^ (uint64_t)size_milli) * 1099511628211uLL;
    h = (h ^ (uint64_t)face) * 1099511628211uLL;
    return h == 0uLL ? 1uLL : h;
}

// 1024-slot FNV-1a open-addressed cache, linear probing up to BS_CACHE_MAX_PROBES: the entry for
// this line, or NULL when it has none. With `insert`, a missing entry is made in the first free
// slot of the probe window, or (window full) in the home slot, evicted cleanly.
// Caller holds `g_tm_mu`.
static BsMeasureCacheEntry *cache_probe_locked(
    uint64_t h, const uint8_t *utf8, uint8_t len, uint16_t size_milli, uint8_t face, bool insert
) {
    uint32_t base = (uint32_t)(h ^ (h >> 32)) & (BS_METRICS_CACHE_SZ - 1u);
    BsMeasureCacheEntry *home = &g_cache[base];
    for (uint32_t p = 0u; p < BS_CACHE_MAX_PROBES; p++) {
        BsMeasureCacheEntry *e = &g_cache[(base + p) & (BS_METRICS_CACHE_SZ - 1u)];
        if (!e->used) {
            home = e;
            break;
        }
        if (e->hash == h && e->size_milli == size_milli && e->face == face &&
            e->len == len && memcmp(e->bytes, utf8, (size_t)len) == 0) {
            return e;
        }
    }
    if (!insert) return NULL;
    *home = (BsMeasureCacheEntry){ .hash = h, .size_milli = size_milli, .face = face, .len = len, .used = true };
    memcpy(home->bytes, utf8, (size_t)len);
    return home;
}

CTLineRef bs_line_of_string(CTFontRef font, CFStringRef str) {
    const void *keys[1] = { kCTFontAttributeName };
    const void *vals[1] = { font };
    CFDictionaryRef attrs = CFDictionaryCreate(
        NULL, keys, vals, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks
    );
    CFAttributedStringRef astr = attrs ? CFAttributedStringCreate(NULL, str, attrs) : NULL;
    CTLineRef line = astr ? CTLineCreateWithAttributedString(astr) : NULL;
    if (astr) CFRelease(astr);
    if (attrs) CFRelease(attrs);
    return line;
}

static CTLineRef create_ct_line(CTFontRef font, const uint8_t *utf8, uint64_t len, CFStringRef *out_str) {
    if (!font || !utf8 || len == 0uLL) return NULL;
    CFStringRef str = CFStringCreateWithBytesNoCopy(
        NULL, utf8, (CFIndex)len, kCFStringEncodingUTF8, false, kCFAllocatorNull
    );
    if (!str) return NULL;
    CTLineRef line = bs_line_of_string(font, str);
    if (out_str && line) {
        *out_str = str;
    } else {
        CFRelease(str);
    }
    return line;
}

static inline bool valid_size(float size_pt) {
    return (size_pt > 0.0f) && isfinite(size_pt);
}

// Writes `[ascent, descent, leading, cap_height, x_height]` in points into `out`: all zero for a
// size or face with no font. Returns 0 only when `out` holds fewer than 5 floats.
BLOODSHOT_EXPORT uint64_t bloodshot_text_metrics_buf(float size_pt, uint32_t face, float *out, uint64_t cap) {
    if (!out || cap < 5uLL) return 0uLL;
    memset(out, 0, 5u * sizeof(float));
    if (!valid_size(size_pt)) return 1uLL;
    uint16_t size_milli = size_milli_bucket_c(size_pt);
    uint8_t f = (uint8_t)(face < BS_FACE_SLOTS ? face : 0u);

    pthread_mutex_lock(&g_tm_mu);
    CTFontRef font = bs_tm_get_font_locked(size_milli, f);
    if (font) CFRetain(font);
    pthread_mutex_unlock(&g_tm_mu);

    if (!font) return 1uLL;
    out[0] = (float)CTFontGetAscent(font);
    out[1] = (float)CTFontGetDescent(font);
    out[2] = (float)CTFontGetLeading(font);
    out[3] = (float)CTFontGetCapHeight(font);
    out[4] = (float)CTFontGetXHeight(font);
    CFRelease(font);
    return 1uLL;
}

// Exact `CTLineGetTypographicBounds` advance width in points (0.00 pt drift vs `metal_mac.m`).
BLOODSHOT_EXPORT float bloodshot_text_advance(const uint8_t *utf8, uint64_t len, float size_pt, uint32_t face) {
    if (!utf8 || len == 0uLL || len > BS_MAX_TEXT_BYTES || !valid_size(size_pt)) return 0.0f;
    uint16_t size_milli = size_milli_bucket_c(size_pt);
    uint8_t f = (uint8_t)(face < BS_FACE_SLOTS ? face : 0u);
    bool cacheable = (len <= BS_CACHE_MAX_BYTES);
    uint64_t h = 0uLL;

    pthread_mutex_lock(&g_tm_mu);
    if (cacheable) {
        h = fnv1a_key(utf8, (uint32_t)len, size_milli, f);
        BsMeasureCacheEntry *e = cache_probe_locked(h, utf8, (uint8_t)len, size_milli, f, false);
        if (e && e->has_advance) {
            float hit = e->advance_pt;
            pthread_mutex_unlock(&g_tm_mu);
            return hit;
        }
    }
    uint64_t epoch = g_face_epoch;
    CTFontRef font = bs_tm_get_font_locked(size_milli, f);
    if (font) CFRetain(font);
    pthread_mutex_unlock(&g_tm_mu);

    if (!font) return 0.0f;
    CTLineRef line = create_ct_line(font, utf8, len, NULL);
    CFRelease(font);
    if (!line) return 0.0f;

    double tw = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
    CFRelease(line);
    float out_pt = (tw > 0.0 && isfinite(tw)) ? (float)tw : 0.0f;

    if (cacheable) {
        pthread_mutex_lock(&g_tm_mu);
        if (g_face_epoch == epoch) {
            BsMeasureCacheEntry *e = cache_probe_locked(h, utf8, (uint8_t)len, size_milli, f, true);
            e->advance_pt = out_pt;
            e->has_advance = true;
        }
        pthread_mutex_unlock(&g_tm_mu);
    }
    return out_pt;
}

// Writes tight glyph-path ink bounds `[min_x, min_y_from_baseline, width, height]` in points
// using `kCTLineBoundsUseGlyphPathBounds` (never `kCTLineBoundsUseOpticalBounds`).
// `min_y_from_baseline` follows CoreText baseline-relative y-up coordinates (negative for descenders).
// All zero for text with no ink; returns 0 only when `out` holds fewer than 4 floats.
BLOODSHOT_EXPORT uint64_t bloodshot_text_ink_buf(
    const uint8_t *utf8, uint64_t len, float size_pt, uint32_t face, float *out, uint64_t cap
) {
    if (!out || cap < 4uLL) return 0uLL;
    memset(out, 0, 4u * sizeof(float));
    if (!utf8 || len == 0uLL || len > BS_MAX_TEXT_BYTES || !valid_size(size_pt)) return 1uLL;
    uint16_t size_milli = size_milli_bucket_c(size_pt);
    uint8_t f = (uint8_t)(face < BS_FACE_SLOTS ? face : 0u);
    bool cacheable = (len <= BS_CACHE_MAX_BYTES);
    uint64_t h = 0uLL;

    pthread_mutex_lock(&g_tm_mu);
    if (cacheable) {
        h = fnv1a_key(utf8, (uint32_t)len, size_milli, f);
        BsMeasureCacheEntry *e = cache_probe_locked(h, utf8, (uint8_t)len, size_milli, f, false);
        if (e && e->has_ink) {
            memcpy(out, e->ink, sizeof(e->ink));
            pthread_mutex_unlock(&g_tm_mu);
            return 1uLL;
        }
    }
    uint64_t epoch = g_face_epoch;
    CTFontRef font = bs_tm_get_font_locked(size_milli, f);
    if (font) CFRetain(font);
    pthread_mutex_unlock(&g_tm_mu);

    if (!font) return 1uLL;
    CTLineRef line = create_ct_line(font, utf8, len, NULL);
    CFRelease(font);
    if (!line) return 1uLL;

    CGRect r = CTLineGetBoundsWithOptions(line, kCTLineBoundsUseGlyphPathBounds);
    CFRelease(line);
    if (!CGRectIsNull(r) && !CGRectIsEmpty(r) &&
        isfinite(r.origin.x) && isfinite(r.origin.y) &&
        isfinite(r.size.width) && isfinite(r.size.height)) {
        out[0] = (float)r.origin.x;
        out[1] = (float)r.origin.y;
        out[2] = (float)r.size.width;
        out[3] = (float)r.size.height;
    }

    if (cacheable) {
        pthread_mutex_lock(&g_tm_mu);
        if (g_face_epoch == epoch) {
            BsMeasureCacheEntry *e = cache_probe_locked(h, utf8, (uint8_t)len, size_milli, f, true);
            memcpy(e->ink, out, sizeof(e->ink));
            e->has_ink = true;
        }
        pthread_mutex_unlock(&g_tm_mu);
    }
    return 1uLL;
}

// Cluster-snapped UTF-8 codepoint boundary offsets in points via `CTLineGetOffsetForStringIndex`.
// Writes `n_codepoints + 1` offsets (`offsets[0] == 0.0`, `offsets[n] == exact_advance`) up to `cap`.
// If `out_pt == NULL`, returns the required count without writing. A line of up to
// BS_CACHE_MAX_BYTES bytes written in full is cached (`g_offs`), so asking again shapes nothing.
// Returns `0` on invalid UTF-8 or non-positive/non-finite `size_pt`.
BLOODSHOT_EXPORT uint64_t bloodshot_text_offsets(
    const uint8_t *utf8, uint64_t len, float size_pt, uint32_t face, float *out_pt, uint64_t cap
) {
    if (!valid_size(size_pt) || len > BS_MAX_TEXT_BYTES) return 0uLL;
    if (len == 0uLL) {
        if (!out_pt) return 1uLL;
        if (cap == 0uLL) return 0uLL;
        out_pt[0] = 0.0f;
        return 1uLL;
    }
    if (!utf8) return 0uLL;

    uint16_t size_milli = size_milli_bucket_c(size_pt);
    if (size_milli == 0u) return 0uLL;
    uint8_t f = (uint8_t)(face < BS_FACE_SLOTS ? face : 0u);
    bool cacheable = out_pt && len <= BS_CACHE_MAX_BYTES;
    uint64_t h = cacheable ? fnv1a_key(utf8, (uint32_t)len, size_milli, f) : 0uLL;
    BsOffsetsEntry *slot = &g_offs[(uint32_t)(h ^ (h >> 32)) & (BS_OFFS_CACHE_SZ - 1u)];

    pthread_mutex_lock(&g_tm_mu);
    if (cacheable && slot->count > 0u && slot->count <= cap && slot->hash == h && slot->size_milli == size_milli &&
        slot->face == f && slot->len == len && memcmp(slot->bytes, utf8, (size_t)len) == 0) {
        uint64_t hit = slot->count;
        memcpy(out_pt, slot->off, (size_t)hit * sizeof(float));
        pthread_mutex_unlock(&g_tm_mu);
        return hit;
    }
    uint64_t epoch = g_face_epoch;
    CTFontRef font = bs_tm_get_font_locked(size_milli, f);
    if (font) CFRetain(font);
    pthread_mutex_unlock(&g_tm_mu);
    if (!font) return 0uLL;

    CFStringRef str = NULL;
    CTLineRef line = create_ct_line(font, utf8, len, &str);
    CFRelease(font);
    if (!line || !str) {
        if (line) CFRelease(line);
        if (str) CFRelease(str);
        return 0uLL;
    }

    CFIndex str_u16_len = CFStringGetLength(str);
    double total_w = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
    float total_pt = (total_w > 0.0 && isfinite(total_w)) ? (float)total_w : 0.0f;

    uint64_t count = 0uLL;
    uint64_t written = 0uLL;

    // Boundary 0 (before first codepoint).
    if (out_pt) {
        if (written < cap) out_pt[written++] = 0.0f;
    }
    count++;

    // Walk UTF-8 codepoint by codepoint, advancing UTF-16 index by +1 (BMP) or +2 (supplementary).
    uint64_t byte_i = 0uLL;
    CFIndex u16_i = 0;
    while (byte_i < len) {
        uint8_t b0 = utf8[byte_i];
        uint64_t step = 1uLL;
        CFIndex u16_step = 1;
        if (b0 < 0x80u) {
            step = 1uLL;
            u16_step = 1;
        } else if ((b0 & 0xE0u) == 0xC0u && byte_i + 1uLL < len) {
            step = 2uLL;
            u16_step = 1;
        } else if ((b0 & 0xF0u) == 0xE0u && byte_i + 2uLL < len) {
            step = 3uLL;
            u16_step = 1;
        } else if ((b0 & 0xF8u) == 0xF0u && byte_i + 3uLL < len) {
            step = 4uLL;
            u16_step = 2;
        } else {
            // `CFStringCreateWithBytesNoCopy` already validated UTF-8, so this is defensive only.
            CFRelease(line);
            CFRelease(str);
            return 0uLL;
        }
        byte_i += step;
        u16_i += u16_step;
        if (u16_i > str_u16_len) u16_i = str_u16_len;

        if (out_pt && written < cap) {
            float off_pt = 0.0f;
            if (byte_i == len || u16_i == str_u16_len) {
                off_pt = total_pt;
            } else {
                // Snap indices strictly inside a composed grapheme cluster (e.g. combining mark
                // `e\u{0301}` or ZWJ/modifier emoji) to the cluster start boundary.
                CFIndex q = u16_i;
                CFRange cr = CFStringGetRangeOfComposedCharactersAtIndex(str, q);
                if (cr.location < q) {
                    q = cr.location;
                }
                CGFloat raw = CTLineGetOffsetForStringIndex(line, q, NULL);
                off_pt = (raw > 0.0 && isfinite(raw)) ? (float)raw : 0.0f;
            }
            out_pt[written++] = off_pt;
        }
        count++;
    }

    CFRelease(line);
    CFRelease(str);
    if (cacheable && written == count) {
        pthread_mutex_lock(&g_tm_mu);
        if (g_face_epoch == epoch) {
            *slot = (BsOffsetsEntry){ .hash = h, .size_milli = size_milli, .face = f, .len = (uint8_t)len, .count = (uint8_t)count };
            memcpy(slot->bytes, utf8, (size_t)len);
            memcpy(slot->off, out_pt, (size_t)count * sizeof(float));
        }
        pthread_mutex_unlock(&g_tm_mu);
    }
    return out_pt ? written : count;
}

#pragma GCC visibility pop
