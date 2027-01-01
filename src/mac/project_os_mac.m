// Native macOS bridge for the `bloodshot project` CLI: CoreText font catalog/lookup/fallback,
// libicucore Unicode line/grapheme breaks & properties, CoreGraphics Rec.709 ICC & ImageIO JPEG,
// and the shared POSIX anchored-directory / IPC / subprocess helpers from src/project_posix.h.
#import <AppKit/AppKit.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <ImageIO/ImageIO.h>
#include <ctype.h>
#include <dlfcn.h>
#include <pthread.h>
#include "err_shared.h"
#include "../project_posix.h"

#pragma GCC visibility push(hidden)

static bool bs_cf_append_utf8(CFStringRef s, uint8_t *out, uint64_t cap, uint64_t *pos) {
    if (!s) {
        if (out && *pos + 1u <= cap) out[*pos] = 0;
        *pos += 1u;
        return true;
    }
    CFIndex len = CFStringGetLength(s);
    CFIndex max_sz = CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
    if (max_sz <= 0) return false;
    char *buf = (char *)malloc((size_t)max_sz);
    if (!buf) return false;
    Boolean ok = CFStringGetCString(s, buf, max_sz, kCFStringEncodingUTF8);
    if (!ok) { free(buf); return false; }
    size_t n = strlen(buf) + 1u;
    if (out && *pos + n <= cap) memcpy(out + *pos, buf, n);
    *pos += (uint64_t)n;
    free(buf);
    return true;
}

BLOODSHOT_EXPORT int64_t bloodshot_project_fonts_list(uint8_t *out, uint64_t cap) {
    const void *keys[1] = { kCTFontCollectionDisallowAutoActivationOption };
    const void *vals[1] = { kCFBooleanTrue };
    CFDictionaryRef opts = CFDictionaryCreate(NULL, keys, vals, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    if (!opts) return -1;
    CTFontCollectionRef col = CTFontCollectionCreateFromAvailableFonts(opts);
    CFRelease(opts);
    if (!col) return -1;
    CFArrayRef descs = CTFontCollectionCreateMatchingFontDescriptors(col);
    CFRelease(col);
    if (!descs) return 0;
    uint64_t pos = 0;
    CFIndex count = CFArrayGetCount(descs);
    for (CFIndex i = 0; i < count; i++) {
        CTFontDescriptorRef d = (CTFontDescriptorRef)CFArrayGetValueAtIndex(descs, i);
        CFStringRef name = (CFStringRef)CTFontDescriptorCopyAttribute(d, kCTFontNameAttribute);
        CFStringRef fam = (CFStringRef)CTFontDescriptorCopyAttribute(d, kCTFontFamilyNameAttribute);
        CFStringRef sty = (CFStringRef)CTFontDescriptorCopyAttribute(d, kCTFontStyleNameAttribute);
        CFURLRef url = (CFURLRef)CTFontDescriptorCopyAttribute(d, kCTFontURLAttribute);
        CFStringRef path = url ? CFURLCopyFileSystemPath(url, kCFURLPOSIXPathStyle) : NULL;
        bool ok = bs_cf_append_utf8(name, out, cap, &pos)
               && bs_cf_append_utf8(fam, out, cap, &pos)
               && bs_cf_append_utf8(sty, out, cap, &pos)
               && bs_cf_append_utf8(path, out, cap, &pos);
        if (name) CFRelease(name);
        if (fam) CFRelease(fam);
        if (sty) CFRelease(sty);
        if (path) CFRelease(path);
        if (url) CFRelease(url);
        if (!ok) { CFRelease(descs); return -1; }
    }
    CFRelease(descs);
    return (int64_t)pos;
}

BLOODSHOT_EXPORT int64_t bloodshot_project_font_lookup(const uint8_t *ps, uint64_t ps_n,
                                                       uint8_t *out, uint64_t cap) {
    char *s = bs_proj_cstr(ps, ps_n);
    if (!s) return -1;
    CFStringRef key = CFStringCreateWithCString(NULL, s, kCFStringEncodingUTF8);
    free(s);
    if (!key) return -1;
    // Prevent auto-activation (1) and downloads (2), matching scripts/project/fonts.py.
    CTFontRef face = CTFontCreateWithNameAndOptions(key, 0.0, NULL,
        kCTFontOptionsPreventAutoActivation | kCTFontOptionsPreventAutoDownload);
    CFRelease(key);
    if (!face) return 0;
    CFStringRef actual = CTFontCopyPostScriptName(face);
    CFURLRef url = (CFURLRef)CTFontCopyAttribute(face, kCTFontURLAttribute);
    CFStringRef path = url ? CFURLCopyFileSystemPath(url, kCFURLPOSIXPathStyle) : NULL;
    CFRelease(face);
    uint64_t pos = 0;
    bool ok = actual && path
           && bs_cf_append_utf8(actual, out, cap, &pos)
           && bs_cf_append_utf8(path, out, cap, &pos);
    if (actual) CFRelease(actual);
    if (path) CFRelease(path);
    if (url) CFRelease(url);
    return ok ? (int64_t)pos : 0;
}

BLOODSHOT_EXPORT int64_t bloodshot_project_font_data_ps(const uint8_t *data, uint64_t data_n,
                                                        uint8_t *out, uint64_t cap) {
    if (!data || data_n == 0 || data_n > (128uLL << 20)) return -1;
    CFDataRef blob = CFDataCreate(NULL, data, (CFIndex)data_n);
    if (!blob) return -1;
    CTFontDescriptorRef desc = CTFontManagerCreateFontDescriptorFromData(blob);
    CFRelease(blob);
    if (!desc) return -1;
    CFStringRef name = (CFStringRef)CTFontDescriptorCopyAttribute(desc, kCTFontNameAttribute);
    CFRelease(desc);
    if (!name) return -1;
    uint64_t pos = 0;
    bool ok = bs_cf_append_utf8(name, out, cap, &pos);
    CFRelease(name);
    if (!ok || pos == 0) return -1;
    return (int64_t)(pos - 1u); // exclude trailing NUL
}

BLOODSHOT_EXPORT int32_t bloodshot_project_font_check_fallback(uint32_t mono, double size,
                                                               const uint8_t *text, uint64_t text_n) {
    char *s = bs_proj_cstr(text, text_n);
    if (!s) return -1;
    CTFontRef base = NULL;
    if (mono) {
        // Match text_font_cache_mac.m and the renderer: monospacedSystemFontOfSize:weight:
        // resolves to SF Mono (0.0 selects the default system size), while CoreText's
        // kCTFontUIFontUserFixedPitch resolves to Menlo; keep it only as a fallback.
        @autoreleasepool {
            NSFont *mf = [NSFont monospacedSystemFontOfSize:(CGFloat)size weight:NSFontWeightRegular];
            if (mf) base = (__bridge_retained CTFontRef)mf;
        }
        if (!base) base = CTFontCreateUIFontForLanguage(kCTFontUIFontUserFixedPitch, (CGFloat)size, NULL);
    } else {
        base = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, (CGFloat)size, NULL);
    }
    CFStringRef str = CFStringCreateWithCString(NULL, s, kCFStringEncodingUTF8);
    free(s);
    if (!base || !str) {
        if (base) CFRelease(base);
        if (str) CFRelease(str);
        return -1;
    }
    const void *keys[1] = { kCTFontAttributeName };
    const void *vals[1] = { base };
    CFDictionaryRef attrs = CFDictionaryCreate(NULL, keys, vals, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFAttributedStringRef astr = attrs ? CFAttributedStringCreate(NULL, str, attrs) : NULL;
    CTLineRef line = astr ? CTLineCreateWithAttributedString(astr) : NULL;
    if (attrs) CFRelease(attrs);
    if (astr) CFRelease(astr);
    CFRelease(str);
    CFRelease(base);
    if (!line) return -1;
    CFArrayRef runs = CTLineGetGlyphRuns(line);
    int32_t res = 0;
    CFIndex nruns = runs ? CFArrayGetCount(runs) : 0;
    for (CFIndex i = 0; i < nruns && res == 0; i++) {
        CTRunRef run = (CTRunRef)CFArrayGetValueAtIndex(runs, i);
        CFDictionaryRef ra = CTRunGetAttributes(run);
        CTFontRef rf = ra ? (CTFontRef)CFDictionaryGetValue(ra, kCTFontAttributeName) : NULL;
        if (!rf) { res = 1; break; }
        CFStringRef ps = CTFontCopyPostScriptName(rf);
        if (!ps) { res = 1; break; }
        char nm[256];
        bool got = CFStringGetCString(ps, nm, sizeof nm, kCFStringEncodingUTF8);
        CFRelease(ps);
        if (!got) { res = -1; break; }
        for (size_t k = 0; nm[k]; k++) {
            nm[k] = (char)tolower((unsigned char)nm[k]);
        }
        if (strstr(nm, "lastresort") != NULL) { res = 1; break; }
        CFIndex gc = CTRunGetGlyphCount(run);
        if (gc > 0) {
            CGGlyph *glyphs = (CGGlyph *)malloc((size_t)gc * sizeof(CGGlyph));
            if (!glyphs) { res = -1; break; }
            CTRunGetGlyphs(run, CFRangeMake(0, 0), glyphs);
            for (CFIndex g = 0; g < gc; g++) {
                if (glyphs[g] == 0) { res = 2; break; }
            }
            free(glyphs);
        }
    }
    CFRelease(line);
    return res;
}

typedef void *(*bs_ubrk_open_fn)(int32_t, const char *, const uint16_t *, int32_t, int32_t *);
typedef int32_t (*bs_ubrk_next_fn)(void *);
typedef void (*bs_ubrk_close_fn)(void *);
typedef int32_t (*bs_u_dir_fn)(int32_t);
typedef int8_t (*bs_u_type_fn)(int32_t);
typedef int8_t (*bs_u_bool_fn)(int32_t);

static pthread_once_t g_icu_once = PTHREAD_ONCE_INIT;
static bs_ubrk_open_fn g_ubrk_open = NULL;
static bs_ubrk_next_fn g_ubrk_next = NULL;
static bs_ubrk_close_fn g_ubrk_close = NULL;
static bs_u_dir_fn g_u_dir = NULL;
static bs_u_type_fn g_u_type = NULL;
static bs_u_bool_fn g_u_isalnum = NULL;
static bs_u_bool_fn g_u_isspace = NULL;

static void bs_icu_init(void) {
    void *h = dlopen("/usr/lib/libicucore.A.dylib", RTLD_LAZY);
    if (!h) return;
    g_ubrk_open = (bs_ubrk_open_fn)dlsym(h, "ubrk_open");
    g_ubrk_next = (bs_ubrk_next_fn)dlsym(h, "ubrk_next");
    g_ubrk_close = (bs_ubrk_close_fn)dlsym(h, "ubrk_close");
    g_u_dir = (bs_u_dir_fn)dlsym(h, "u_charDirection");
    g_u_type = (bs_u_type_fn)dlsym(h, "u_charType");
    g_u_isalnum = (bs_u_bool_fn)dlsym(h, "u_isalnum");
    g_u_isspace = (bs_u_bool_fn)dlsym(h, "u_isUWhiteSpace");
}

// Decodes one strict RFC 3629 UTF-8 scalar value from s[*idx..n), rejecting truncated sequences,
// invalid continuation bytes, overlong encodings, UTF-16 surrogates, and values above U+10FFFF.
static bool bs_utf8_next(const uint8_t *s, size_t n, size_t *idx, uint32_t *cp_out) {
    const size_t i = *idx;
    if (i >= n) return false;
    const uint8_t b0 = s[i];
    uint32_t cp = 0;
    size_t step = 0;
    if (b0 < 0x80u) {
        cp = b0;
        step = 1u;
    } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < n && (s[i + 1u] & 0xC0u) == 0x80u) {
        cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[i + 1u] & 0x3Fu);
        if (cp < 0x80u) return false;
        step = 2u;
    } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < n && (s[i + 1u] & 0xC0u) == 0x80u &&
               (s[i + 2u] & 0xC0u) == 0x80u) {
        cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[i + 1u] & 0x3Fu) << 6) |
             (uint32_t)(s[i + 2u] & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        step = 3u;
    } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < n && (s[i + 1u] & 0xC0u) == 0x80u &&
               (s[i + 2u] & 0xC0u) == 0x80u && (s[i + 3u] & 0xC0u) == 0x80u) {
        cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[i + 1u] & 0x3Fu) << 12) |
             ((uint32_t)(s[i + 2u] & 0x3Fu) << 6) | (uint32_t)(s[i + 3u] & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) return false;
        step = 4u;
    } else {
        return false;
    }
    *idx = i + step;
    *cp_out = cp;
    return true;
}

BLOODSHOT_EXPORT int64_t bloodshot_project_ubrk(uint32_t kind, const uint8_t *text, uint64_t text_n,
                                                uint32_t *out, uint64_t out_cap) {
    pthread_once(&g_icu_once, bs_icu_init);
    if (!g_ubrk_open || !g_ubrk_next || !g_ubrk_close) return -1;
    if (text_n == 0) return 0;
    if (!text || text_n > (16uLL << 20)) return -1;
    uint16_t *u16 = (uint16_t *)malloc(((size_t)text_n + 1u) * sizeof(uint16_t));
    uint32_t *map = (uint32_t *)malloc(((size_t)text_n + 2u) * sizeof(uint32_t));
    if (!u16 || !map) {
        free(u16);
        free(map);
        return -1;
    }
    size_t i = 0, u = 0;
    while (i < (size_t)text_n) {
        const size_t start = i;
        uint32_t cp = 0;
        if (!bs_utf8_next(text, (size_t)text_n, &i, &cp)) {
            free(u16);
            free(map);
            return -1;
        }
        if (cp <= 0xFFFFu) {
            map[u] = (uint32_t)start;
            u16[u++] = (uint16_t)cp;
        } else {
            uint32_t v = cp - 0x10000u;
            map[u] = (uint32_t)start;
            u16[u++] = (uint16_t)(0xD800u | (v >> 10));
            map[u] = (uint32_t)start;
            u16[u++] = (uint16_t)(0xDC00u | (v & 0x3FFu));
        }
    }
    map[u] = (uint32_t)text_n;
    int32_t status = 0;
    void *it = g_ubrk_open((int32_t)kind, "root", u16, (int32_t)u, &status);
    if (!it || status > 0) {
        if (it) g_ubrk_close(it);
        free(u16); free(map);
        return -1;
    }
    uint64_t count = 0;
    for (;;) {
        int32_t end = g_ubrk_next(it);
        if (end < 0) break;
        if ((size_t)end <= u) {
            if (out && count < out_cap) out[count] = map[end];
            count++;
        }
    }
    g_ubrk_close(it);
    free(u16);
    free(map);
    return (int64_t)count;
}

// Bitmask: 1 = bidi R|AL|AN, 2 = category Cf, 4 = isalnum, 8 = isspace; -1 = unsupported.
BLOODSHOT_EXPORT int32_t bloodshot_project_unicode_prop(uint32_t cp) {
    pthread_once(&g_icu_once, bs_icu_init);
    if (!g_u_dir || !g_u_type || !g_u_isalnum || !g_u_isspace) return -1;
    int32_t c = (int32_t)cp;
    int32_t mask = 0;
    int32_t dir = g_u_dir(c);
    // ICU UCharDirection: U_RIGHT_TO_LEFT=1, U_ARABIC_NUMBER=5, U_RIGHT_TO_LEFT_ARABIC=13.
    if (dir == 1 || dir == 5 || dir == 13) mask |= 1;
    // ICU UCharCategory: U_FORMAT_CHAR=16.
    if (g_u_type(c) == 16) mask |= 2;
    if (g_u_isalnum(c)) mask |= 4;
    if (g_u_isspace(c)) mask |= 8;
    return mask;
}

BLOODSHOT_EXPORT int64_t bloodshot_project_icc_709(uint8_t *out, uint64_t cap) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceITUR_709);
    if (!cs) return -1;
    CFDataRef data = CGColorSpaceCopyICCData(cs);
    CFRelease(cs);
    if (!data) return -1;
    CFIndex len = CFDataGetLength(data);
    if (len < 0) { CFRelease(data); return -1; }
    if (out && (uint64_t)len <= cap) memcpy(out, CFDataGetBytePtr(data), (size_t)len);
    CFRelease(data);
    return (int64_t)len;
}

BLOODSHOT_EXPORT int64_t bloodshot_project_bgra_jpeg(const uint8_t *bgra, uint64_t bgra_n,
                                                     uint32_t width, uint32_t height,
                                                     double quality, uint8_t *out, uint64_t cap) {
    if (!bgra || width == 0 || height == 0 || width > 7680u || height > 7680u) return -1;
    uint64_t expected = (uint64_t)width * (uint64_t)height * 4u;
    if (bgra_n != expected) return -1;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) return -1;
    // kCGBitmapByteOrder32Little | kCGImageAlphaNoneSkipFirst (0x2006), matching thumbnail.py.
    CGContextRef ctx = CGBitmapContextCreate((void *)bgra, width, height, 8, (size_t)width * 4u,
        cs, (uint32_t)kCGBitmapByteOrder32Little | (uint32_t)kCGImageAlphaNoneSkipFirst);
    CFRelease(cs);
    if (!ctx) return -1;
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CFRelease(ctx);
    if (!img) return -1;
    CFMutableDataRef data = CFDataCreateMutable(NULL, 0);
    CGImageDestinationRef dst = data ? CGImageDestinationCreateWithData(data, CFSTR("public.jpeg"), 1, NULL) : NULL;
    CFNumberRef q = CFNumberCreate(NULL, kCFNumberDoubleType, &quality);
    const void *keys[1] = { kCGImageDestinationLossyCompressionQuality };
    const void *vals[1] = { q };
    CFDictionaryRef opts = q ? CFDictionaryCreate(NULL, keys, vals, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks) : NULL;
    bool ok = false;
    if (dst && opts) {
        CGImageDestinationAddImage(dst, img, opts);
        ok = CGImageDestinationFinalize(dst) && CFDataGetLength(data) > 0;
    }
    int64_t res = -1;
    if (ok) {
        CFIndex len = CFDataGetLength(data);
        if (out && (uint64_t)len <= cap) memcpy(out, CFDataGetBytePtr(data), (size_t)len);
        res = (int64_t)len;
    }
    if (opts) CFRelease(opts);
    if (q) CFRelease(q);
    if (dst) CFRelease(dst);
    if (data) CFRelease(data);
    CFRelease(img);
    return res;
}

BLOODSHOT_EXPORT int64_t bloodshot_project_nlink(const uint8_t *p, uint64_t n) { return bs_proj_nlink(p, n); }
BLOODSHOT_EXPORT int64_t bloodshot_project_dir_open(int32_t pfd, const uint8_t *p, uint64_t n) { return bs_proj_dir_open(pfd, p, n); }
BLOODSHOT_EXPORT int32_t bloodshot_project_fd_close(int32_t fd) { return bs_proj_fd_close(fd); }
BLOODSHOT_EXPORT int32_t bloodshot_project_dir_stat(
    int32_t dfd, const uint8_t *nm, uint64_t n, int64_t *out, uint64_t on
) {
    return bs_proj_dir_stat(dfd, nm, n, out, on);
}

BLOODSHOT_EXPORT int32_t bloodshot_project_dir_mkdir(
    int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t mode
) {
    return bs_proj_dir_mkdir(dfd, nm, n, mode);
}

BLOODSHOT_EXPORT int32_t bloodshot_project_dir_unlink(
    int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t is_dir
) {
    return bs_proj_dir_unlink(dfd, nm, n, is_dir);
}

BLOODSHOT_EXPORT int32_t bloodshot_project_dir_rename_excl(
    int32_t sfd, const uint8_t *s, uint64_t sn, int32_t dfd, const uint8_t *d, uint64_t dn
) {
    return bs_proj_dir_rename_excl(sfd, s, sn, dfd, d, dn);
}

BLOODSHOT_EXPORT int64_t bloodshot_project_dir_list(int32_t dfd, uint8_t *out, uint64_t cap) {
    return bs_proj_dir_list(dfd, out, cap);
}

BLOODSHOT_EXPORT int64_t bloodshot_project_dir_open_file(
    int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t ce
) {
    return bs_proj_dir_open_file(dfd, nm, n, ce);
}

BLOODSHOT_EXPORT int64_t bloodshot_project_fd_read(
    int32_t fd, int32_t tms, uint8_t *out, uint64_t cap
) {
    return bs_proj_fd_read(fd, tms, out, cap);
}

BLOODSHOT_EXPORT int64_t bloodshot_project_fd_write(
    int32_t fd, int32_t tms, const uint8_t *d, uint64_t n
) {
    return bs_proj_fd_write(fd, tms, d, n);
}

BLOODSHOT_EXPORT int64_t bloodshot_project_fd_readline(
    int32_t fd, int32_t tms, uint8_t *out, uint64_t cap
) {
    return bs_proj_fd_readline(fd, tms, out, cap);
}

BLOODSHOT_EXPORT int32_t bloodshot_project_fd_poll(
    const int32_t *fds, uint64_t n, int32_t tms, int32_t *rev, uint64_t rn
) {
    return bs_proj_fd_poll(fds, n, tms, rev, rn);
}

BLOODSHOT_EXPORT int64_t bloodshot_project_fd_send_file(
    int32_t dfd, const uint8_t *p, uint64_t n, int32_t tms
) {
    return bs_proj_fd_send_file(dfd, p, n, tms);
}

BLOODSHOT_EXPORT int64_t bloodshot_project_unix_connect(
    const uint8_t *p, uint64_t n, int32_t tms
) {
    return bs_proj_unix_connect(p, n, tms);
}

BLOODSHOT_EXPORT int64_t bloodshot_project_proc_spawn(
    const uint8_t *a, uint64_t an, const uint8_t *c, uint64_t cn,
    const uint8_t *e, uint64_t en, const uint8_t *ep, uint64_t epn,
    uint32_t sf, int32_t *of, uint64_t on
) {
    return bs_proj_proc_spawn(a, an, c, cn, e, en, ep, epn, sf, of, on);
}

BLOODSHOT_EXPORT int32_t bloodshot_project_proc_wait(int64_t pid, int32_t tms, uint32_t km) {
    return bs_proj_proc_wait(pid, tms, km);
}

BLOODSHOT_EXPORT int32_t bloodshot_project_pipe_run(
    const uint8_t *a1, uint64_t a1n, const uint8_t *a2, uint64_t a2n,
    const uint8_t *c2, uint64_t c2n, const uint8_t *e1, uint64_t e1n,
    const uint8_t *e2, uint64_t e2n, int32_t t1, int32_t t2,
    int32_t *oc, uint64_t on
) {
    return bs_proj_pipe_run(a1, a1n, a2, a2n, c2, c2n, e1, e1n, e2, e2n, t1, t2, oc, on);
}

#pragma GCC visibility pop
