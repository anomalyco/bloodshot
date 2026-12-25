// Measured face tables for bloodshot on macOS: a registered face's 99 glyph advances and
// pair kerning in em for the glyphs `src/text/metrics.blood` tabulates for SF (ASCII 32..126,
// U+2014, U+00B7, U+2192, U+2026), so pure Blood (`bloodshot.FaceTable`) can set a line in a face
// only CoreText can measure. Measured once at BS_TABLE_PT through CTLine, cached until the slot
// is re-registered.
//
// Each `bloodshot_*` entry point takes Blood's slice ABI: a `[T]` / `mut [T]` argument arrives
// as `(T *ptr, uint64_t len)`.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#if !__has_feature(objc_arc)
#error "text_face_table_mac.m requires -fobjc-arc"
#endif

#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>

#include "err_shared.h"
#include "text_metrics_internal.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

static UniChar table_cp(uint32_t i) {
    static const UniChar extra[4] = { 0x2014, 0x00B7, 0x2192, 0x2026 };
    return i < 95u ? (UniChar)(32u + i) : extra[i - 95u];
}

static CTLineRef line_of_chars(CTFontRef font, const UniChar *chars, CFIndex n) {
    CFStringRef str = CFStringCreateWithCharacters(NULL, chars, n);
    CTLineRef line = str ? bs_line_of_string(font, str) : NULL;
    if (str) CFRelease(str);
    return line;
}

static BsFaceTable *build_face_table(CTFontDescriptorRef desc) {
    CTFontRef font = CTFontCreateWithFontDescriptor(desc, BS_TABLE_PT, NULL);
    BsFaceTable *t = font ? calloc(1u, sizeof(BsFaceTable)) : NULL;
    if (!t && font) CFRelease(font);
    if (!t) return NULL;
    UniChar buf[2];
    for (uint32_t i = 0u; i < BS_TABLE_GLYPHS; i++) {
        buf[0] = table_cp(i);
        CTLineRef one = line_of_chars(font, buf, 1);
        double w = one ? CTLineGetTypographicBounds(one, NULL, NULL, NULL) : 0.0;
        if (one) CFRelease(one);
        t->adv[i] = (w > 0.0 && isfinite(w)) ? (float)(w / BS_TABLE_PT) : 0.0f;
    }
    // Each pair set as its own two-glyph line: what it adds to the two advances is its kerning,
    // and where CoreText puts the caret between the two is the share of it the boundary takes.
    for (uint32_t i = 0u; i < BS_TABLE_GLYPHS * BS_TABLE_GLYPHS; i++) {
        uint32_t l = i / BS_TABLE_GLYPHS, r = i % BS_TABLE_GLYPHS;
        buf[0] = table_cp(l);
        buf[1] = table_cp(r);
        CTLineRef line = line_of_chars(font, buf, 2);
        if (!line) continue;
        float k = (float)(CTLineGetTypographicBounds(line, NULL, NULL, NULL) / BS_TABLE_PT) - t->adv[l] - t->adv[r];
        float c = (float)(CTLineGetOffsetForStringIndex(line, 1, NULL) / BS_TABLE_PT) - t->adv[l];
        CFRelease(line);
        if (isfinite(k) && isfinite(c) && (fabsf(k) > 1.0e-5f || fabsf(c) > 1.0e-5f)) {
            t->keys[t->pairs] = l * 128u + r;
            t->caret[t->pairs] = c;
            t->kern[t->pairs++] = k;
        }
    }
    CFRelease(font);
    return t;
}

// 1 when user slot `face` (16..=255) holds a registered font file, else 0.
BLOODSHOT_EXPORT uint32_t bloodshot_font_face_known(uint32_t face) {
    if (face < BS_FACE_USER || face >= BS_FACE_SLOTS) return 0u;
    pthread_mutex_lock(&g_tm_mu);
    uint32_t known = g_user_faces[face] ? 1u : 0u;
    pthread_mutex_unlock(&g_tm_mu);
    return known;
}

// Writes registered face `face`'s 99 advances (em) into `adv`, and as many of its kerned pairs as
// fit into `keys` (`left * 128 + right` glyph index, ascending), `kern` and `caret` (em). Returns
// `1 + pair count` (so a first call with empty pair buffers sizes the second), or 0 when the slot
// holds no registered font or `adv` holds fewer than 99 floats.
BLOODSHOT_EXPORT uint64_t bloodshot_face_table(
    uint32_t face, float *adv, uint64_t adv_cap, uint32_t *keys, uint64_t keys_cap, float *kern, uint64_t kern_cap,
    float *caret, uint64_t caret_cap
) {
    if (face < BS_FACE_USER || face >= BS_FACE_SLOTS || !adv || adv_cap < BS_TABLE_GLYPHS) return 0uLL;
    pthread_mutex_lock(&g_tm_mu);
    CTFontDescriptorRef desc = g_tables[face] ? NULL : g_user_faces[face];
    if (desc) CFRetain(desc);
    pthread_mutex_unlock(&g_tm_mu);

    BsFaceTable *built = desc ? build_face_table(desc) : NULL;
    pthread_mutex_lock(&g_tm_mu);
    // Keep the table only if the slot still holds the font it was measured from.
    if (built && !g_tables[face] && g_user_faces[face] == desc) {
        g_tables[face] = built;
        built = NULL;
    }
    uint64_t out = 0uLL;
    const BsFaceTable *t = g_tables[face];
    if (t) {
        memcpy(adv, t->adv, sizeof(t->adv));
        uint64_t n = t->pairs;
        if (!keys || !kern || !caret) n = 0uLL;
        if (n > caret_cap) n = caret_cap;
        if (n > keys_cap) n = keys_cap;
        if (n > kern_cap) n = kern_cap;
        if (n > 0uLL) {
            memcpy(keys, t->keys, (size_t)n * sizeof(uint32_t));
            memcpy(kern, t->kern, (size_t)n * sizeof(float));
            memcpy(caret, t->caret, (size_t)n * sizeof(float));
        }
        out = 1uLL + t->pairs;
    }
    pthread_mutex_unlock(&g_tm_mu);
    free(built);
    if (desc) CFRelease(desc);
    return out;
}