// CoreText font cache and user/project face registration for bloodshot on macOS.
// Replicates `pkg/ui/mac/metal_mac.m`'s CTFont construction (txb_size_milli,
// weight_trait, tabular lining digits, user face slots 16..=255) so layout and
// glyph outlines match the Metal renderer to 0.00 pt.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#if !__has_feature(objc_arc)
#error "text_font_cache_mac.m requires -fobjc-arc"
#endif

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>

#include "err_shared.h"
#include "text_metrics_internal.h"
#include "text_project_face.h"
#include "../font_stage_io.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// Built-in face slots matching `pkg/ui/gpu_abi.blood` and `pkg/ui/mac/metal_mac.m`.
#define BS_FACE_REGULAR      0u
#define BS_FACE_MEDIUM       1u
#define BS_FACE_SEMIBOLD     2u
#define BS_FACE_BOLD         3u
#define BS_FACE_MONO         4u
#define BS_FACE_LIGHT        5u
#define BS_FACE_TABULAR_MONO 6u
// Extended built-in system styles (slots 7..10; 11..15 reserved; 16..255 user-registered).
#define BS_FACE_ITALIC       7u
#define BS_FACE_BOLD_ITALIC  8u
#define BS_FACE_ROUNDED      9u
#define BS_FACE_SERIF        10u

#define BS_FONT_CACHE_SIZE   256u
#define BS_MAX_PATH_BYTES    4096u

typedef struct {
    uint16_t  size_milli;
    uint8_t   face;
    CTFontRef font;
    uint64_t  last_use;
} BsCachedFont;

pthread_mutex_t     g_tm_mu = PTHREAD_MUTEX_INITIALIZER;
CTFontDescriptorRef g_user_faces[BS_FACE_SLOTS];
BsFaceTable        *g_tables[BS_FACE_SLOTS];
static BsCachedFont g_fonts[BS_FONT_CACHE_SIZE];
static uint32_t     g_font_count = 0u;
static uint64_t     g_font_clock = 0u;
static NSString    *g_digests[BS_FACE_SLOTS];

// Exact replica of `weight_trait` in `pkg/ui/mac/metal_mac.m:305-308`.
static CGFloat weight_trait(uint8_t w) {
    if (w == BS_FACE_LIGHT) return -0.40;
    return w == 0u ? 0.0 : (w == 1u ? 0.23 : (w == 2u ? 0.30 : 0.40));
}

// Exact replica of `with_weight` in `pkg/ui/mac/metal_mac.m:311-327`.
static CTFontRef with_weight(CTFontRef base, CGFloat pt, uint8_t w) {
    if (!base || w == 0u) return base;
    CGFloat wval = weight_trait(w);
    CFNumberRef wn = CFNumberCreate(NULL, kCFNumberCGFloatType, &wval);
    CFMutableDictionaryRef traits = CFDictionaryCreateMutable(
        NULL, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks
    );
    CFDictionarySetValue(traits, kCTFontWeightTrait, wn);
    CFMutableDictionaryRef attrs = CFDictionaryCreateMutable(
        NULL, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks
    );
    CFDictionarySetValue(attrs, kCTFontTraitsAttribute, traits);
    CTFontDescriptorRef desc = CTFontDescriptorCreateWithAttributes(attrs);
    CTFontRef weighted = desc ? CTFontCreateCopyWithAttributes(base, pt, NULL, desc) : NULL;
    if (desc) CFRelease(desc);
    CFRelease(attrs);
    CFRelease(traits);
    CFRelease(wn);
    if (weighted) {
        CFRelease(base);
        return weighted;
    }
    return base;
}

// Exact replica of `with_tabular_digits` in `pkg/ui/mac/metal_mac.m`:
// monospaced/tabular lining figures plus case-sensitive layout so ':' sits at digit height.
static CTFontRef with_tabular_digits(CTFontRef base, CGFloat pt) {
    if (!base) return NULL;
    static const int types[2] = { kNumberSpacingType, kCaseSensitiveLayoutType };
    static const int sels[2]  = { kMonospacedNumbersSelector, kCaseSensitiveLayoutOnSelector };
    CFMutableArrayRef farr = CFArrayCreateMutable(NULL, 2, &kCFTypeArrayCallBacks);
    for (int i = 0; i < 2 && farr; i++) {
        int ftype = types[i];
        int fsel = sels[i];
        CFNumberRef fn_type = CFNumberCreate(NULL, kCFNumberIntType, &ftype);
        CFNumberRef fn_sel = CFNumberCreate(NULL, kCFNumberIntType, &fsel);
        const void *fkeys[2] = { kCTFontFeatureTypeIdentifierKey, kCTFontFeatureSelectorIdentifierKey };
        const void *fvals[2] = { fn_type, fn_sel };
        CFDictionaryRef feat = (fn_type && fn_sel)
            ? CFDictionaryCreate(NULL, fkeys, fvals, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)
            : NULL;
        if (feat) CFArrayAppendValue(farr, feat);
        if (feat) CFRelease(feat);
        if (fn_sel) CFRelease(fn_sel);
        if (fn_type) CFRelease(fn_type);
    }
    const void *akeys[1] = { kCTFontFeatureSettingsAttribute };
    const void *avals[1] = { farr };
    CFDictionaryRef attrs = farr
        ? CFDictionaryCreate(NULL, akeys, avals, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)
        : NULL;
    CTFontDescriptorRef desc = attrs ? CTFontDescriptorCreateWithAttributes(attrs) : NULL;
    CTFontRef tab = desc ? CTFontCreateCopyWithAttributes(base, pt, NULL, desc) : NULL;
    if (desc) CFRelease(desc);
    if (attrs) CFRelease(attrs);
    if (farr) CFRelease(farr);
    if (tab) {
        CFRelease(base);
        return tab;
    }
    return base;
}

static CTFontRef with_italic(CTFontRef base, CGFloat pt) {
    if (!base) return NULL;
    CTFontRef it = CTFontCreateCopyWithSymbolicTraits(
        base, pt, NULL, kCTFontTraitItalic, kCTFontTraitItalic
    );
    if (it) {
        CFRelease(base);
        return it;
    }
    return base;
}

// Creates a matching system UI font for extended design strings (rounded / serif),
// falling back to well-known installed fonts if the UI design descriptor is unavailable.
static CTFontRef create_design_font(CFStringRef ps_name, CFStringRef fallback_name, CGFloat pt) {
    CFStringRef key = kCTFontNameAttribute;
    const void *keys[1] = { key };
    const void *vals[1] = { ps_name };
    CFDictionaryRef attrs = CFDictionaryCreate(
        NULL, keys, vals, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks
    );
    CTFontDescriptorRef want = attrs ? CTFontDescriptorCreateWithAttributes(attrs) : NULL;
    if (attrs) CFRelease(attrs);
    CTFontDescriptorRef match = NULL;
    if (want) {
        CFSetRef mandatory = CFSetCreate(NULL, (const void **)&key, 1, &kCFTypeSetCallBacks);
        match = CTFontDescriptorCreateMatchingFontDescriptor(want, mandatory);
        if (mandatory) CFRelease(mandatory);
        CFRelease(want);
    }
    CTFontRef f = NULL;
    if (match) {
        f = CTFontCreateWithFontDescriptor(match, pt, NULL);
        CFRelease(match);
    }
    if (!f && fallback_name) {
        f = CTFontCreateWithName(fallback_name, pt, NULL);
    }
    if (!f) {
        f = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, pt, NULL);
    }
    return f;
}

// Caller holds `g_tm_mu`.
CTFontRef bs_tm_get_font_locked(uint16_t size_milli, uint8_t face) {
    for (uint32_t i = 0u; i < g_font_count; i++) {
        if (g_fonts[i].size_milli == size_milli && g_fonts[i].face == face) {
            g_fonts[i].last_use = ++g_font_clock;
            return g_fonts[i].font;
        }
    }
    CGFloat pt = (CGFloat)size_milli / 16.0;
    if (pt < 6.0) pt = 6.0;
    CTFontRef base = NULL;
    if (g_user_faces[face]) {
        base = CTFontCreateWithFontDescriptor(g_user_faces[face], pt, NULL);
    }
    if (base) {
        // User-registered slot takes priority, matching `metal_mac.m:357-362`.
    } else if (face == BS_FACE_MONO) {
        // monospacedSystemFontOfSize:weight: resolves to SF Mono (.AppleSystemUIFontMonospaced-Regular),
        // matching `pkg/ui/mac/metal_mac.m`. CoreText's fixed-pitch UI font resolves to Menlo on macOS,
        // so keep it only as a fallback.
        @autoreleasepool {
            NSFont *mono = [NSFont monospacedSystemFontOfSize:pt weight:NSFontWeightRegular];
            if (mono) base = (__bridge_retained CTFontRef)mono;
        }
        if (!base) base = CTFontCreateUIFontForLanguage(kCTFontUIFontUserFixedPitch, pt, NULL);
        if (!base) base = CTFontCreateWithName(CFSTR("Menlo-Regular"), pt, NULL);
    } else if (face == BS_FACE_LIGHT) {
        base = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, pt, NULL);
        base = with_weight(base, pt, BS_FACE_LIGHT);
    } else if (face == BS_FACE_TABULAR_MONO) {
        base = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, pt, NULL);
        base = with_tabular_digits(base, pt);
        if (!base) base = CTFontCreateUIFontForLanguage(kCTFontUIFontUserFixedPitch, pt, NULL);
    } else if (face == BS_FACE_ITALIC) {
        base = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, pt, NULL);
        base = with_italic(base, pt);
    } else if (face == BS_FACE_BOLD_ITALIC) {
        base = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, pt, NULL);
        base = with_weight(base, pt, BS_FACE_BOLD);
        base = with_italic(base, pt);
    } else if (face == BS_FACE_ROUNDED) {
        base = create_design_font(CFSTR(".SFNSRounded-Regular"), CFSTR("SFProRounded-Regular"), pt);
    } else if (face == BS_FACE_SERIF) {
        base = create_design_font(CFSTR(".NewYork-Regular"), CFSTR("Georgia"), pt);
    } else {
        base = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, pt, NULL);
        base = with_weight(base, pt, face < BS_FACE_MONO ? face : 0u);
    }
    if (!base) base = CTFontCreateWithName(CFSTR("Helvetica"), pt, NULL);
    if (!base) return NULL;

    uint32_t slot;
    if (g_font_count < BS_FONT_CACHE_SIZE) {
        slot = g_font_count++;
    } else {
        slot = 0u;
        for (uint32_t i = 1u; i < g_font_count; i++) {
            if (g_fonts[i].last_use < g_fonts[slot].last_use) slot = i;
        }
        if (g_fonts[slot].font) CFRelease(g_fonts[slot].font);
    }
    g_fonts[slot] = (BsCachedFont){ size_milli, face, base, ++g_font_clock };
    return base;
}

// Caller holds `g_tm_mu`.
static void forget_face_locked(uint8_t face) {
    uint32_t kept = 0u;
    for (uint32_t i = 0u; i < g_font_count; i++) {
        if (g_fonts[i].face == face) {
            if (g_fonts[i].font) CFRelease(g_fonts[i].font);
        } else {
            g_fonts[kept++] = g_fonts[i];
        }
    }
    for (uint32_t i = kept; i < g_font_count; i++) {
        g_fonts[i] = (BsCachedFont){ 0 };
    }
    g_font_count = kept;
    bs_tm_clear_measure_caches_locked();
    free(g_tables[face]);
    g_tables[face] = NULL;
    g_digests[face] = nil;
}

static bool activate_font(CFURLRef url) {
    CFErrorRef error = NULL;
    bool ok = CTFontManagerRegisterFontsForURL(url, kCTFontManagerScopeProcess, &error);
    if (error) {
        if (CFErrorGetCode(error) == kCTFontManagerErrorAlreadyRegistered) ok = true;
        CFRelease(error);
    }
    return ok;
}

// The project renderer opens its Metal shell once. A preview reload may reuse its
// slots, but must not introduce a face that the shell never loaded.
static bool project_fonts_sealed;

BLOODSHOT_EXPORT void bloodshot_project_fonts_seal(void) {
    pthread_mutex_lock(&g_tm_mu);
    project_fonts_sealed = true;
    pthread_mutex_unlock(&g_tm_mu);
}

// Caller holds g_tm_mu. The shell's slot is immutable across preview reloads.
static NSString *bind_project_font_locked(NSURL *url, uint8_t slot, NSString *member, NSString *sha) {
    if (g_user_faces[slot]) {
        NSURL *bound = CFBridgingRelease(CTFontDescriptorCopyAttribute(g_user_faces[slot], kCTFontURLAttribute));
        NSString *name = CFBridgingRelease(CTFontDescriptorCopyAttribute(g_user_faces[slot], kCTFontNameAttribute));
        const bool sameMember = !member || [name isEqual:member];
        const bool sameDigest = !sha || (g_digests[slot] ? [g_digests[slot] isEqual:sha]
                                                         : font_file_matches(url, sha, false));
        if ([bound isEqual:url] && sameMember && sameDigest) return nil;
        return project_fonts_sealed ? @"slot already bound to a different face; restart preview after changing fonts"
                                    : @"slot already bound to a different face";
    }
    if (project_fonts_sealed) return @"restart preview after adding a font";
    id desc = nil;
    NSString *problem = project_face_descriptor(url, member, sha, &desc);
    if (problem) return problem;
    if (!member && !activate_font((__bridge CFURLRef)url)) return @"CoreText could not register this font in the process";
    forget_face_locked(slot);
    g_user_faces[slot] = (CTFontDescriptorRef)CFBridgingRetain(desc);
    g_digests[slot] = sha;
    return nil;
}

// Shaping may substitute a nonzero LastResort glyph or a whole fallback run.
// Checking cmap coverage alone would also miss substitutions in combining clusters.
static NSString *check_project_line(CTLineRef line, CTFontRef font, NSString *name, NSURL *url,
                                    float width, CFIndex offset) {
    CFArrayRef runs = CTLineGetGlyphRuns(line);
    for (CFIndex k = 0; k < CFArrayGetCount(runs); k++) {
        CTRunRef run = CFArrayGetValueAtIndex(runs, k);
        CTFontRef actual = CFDictionaryGetValue(CTRunGetAttributes(run), kCTFontAttributeName);
        if (!actual) return @"shaped run has no font";
        NSString *ps = CFBridgingRelease(CTFontCopyPostScriptName(actual));
        NSURL *file = CFBridgingRelease(CTFontCopyAttribute(actual, kCTFontURLAttribute));
        if (![ps isEqual:name] || ![file isEqual:url]) {
            return [NSString stringWithFormat:@"missing glyph in %@: CoreText substituted %@ at UTF-16 offset %ld",
                    name, ps, offset + CTRunGetStringRange(run).location];
        }
        for (CFIndex i = 0; i < CTRunGetGlyphCount(run); i++) {
            CGGlyph glyph;
            CTRunGetGlyphs(run, CFRangeMake(i, 1), &glyph);
            if (!glyph) return [NSString stringWithFormat:@"missing glyph in %@ (glyph 0)", name];
        }
    }
    // A clipped static title can introduce one character absent from the input.
    if (width > 20 && CTLineGetTypographicBounds(line, NULL, NULL, NULL) > width + 1.0) {
        UniChar ellipsis = 0x2026;
        CGGlyph glyph;
        if (!CTFontGetGlyphsForCharacters(font, &ellipsis, &glyph, 1)) return @"missing glyph for truncation ellipsis";
    }
    return nil;
}

BLOODSHOT_EXPORT uint64_t bloodshot_project_font(
    const uint8_t *path, uint64_t path_len, const uint8_t *ps_bytes, uint64_t ps_len,
    const uint8_t *hash, uint64_t hash_len, uint32_t slot, const uint8_t *text, uint64_t len,
    float pt, float width, uint8_t *out, uint64_t cap
) {
    @autoreleasepool {
        if (!path || !path_len || path_len > BS_MAX_PATH_BYTES || path[0] != '/' || memchr(path, 0, path_len)
            || slot < BS_FACE_USER || slot >= BS_FACE_SLOTS || !text || !len || len > 2048 || !(pt >= 6 && pt <= 1024)
            || (hash_len && (!hash || hash_len != 64))) {
            return bs_err_copy("invalid file, slot, text or size", cap, out, cap);
        }
        NSURL *url = CFBridgingRelease(CFURLCreateFromFileSystemRepresentation(NULL, path, path_len, false));
        NSString *ext = url.pathExtension.lowercaseString;
        NSString *member = nil, *sha = nil;
        if (hash_len) {
            sha = [[NSString alloc] initWithBytes:hash length:hash_len encoding:NSASCIIStringEncoding];
            if (!sha) return bs_err_copy("invalid file, slot, text or size", cap, out, cap);
        }
        if ([ext isEqual:@"ttc"] || [ext isEqual:@"otc"]) {
            if (ps_bytes && ps_len && ps_len <= 63 && !memchr(ps_bytes, '/', ps_len) && !memchr(ps_bytes, 0, ps_len))
                member = [[NSString alloc] initWithBytes:ps_bytes length:ps_len encoding:NSASCIIStringEncoding];
            if (!member || !sha) return bs_err_copy("collection requires an exact installed name and SHA-256", cap, out, cap);
        } else if (ps_len || (![ext isEqual:@"ttf"] && ![ext isEqual:@"otf"])) {
            return bs_err_copy("expected a standalone .otf or .ttf", cap, out, cap);
        }
        pthread_mutex_lock(&g_tm_mu);
        NSString *problem = bind_project_font_locked(url, (uint8_t)slot, member, sha);
        CTFontRef font = problem ? NULL : bs_tm_get_font_locked(size_milli_bucket_c(pt), (uint8_t)slot);
        if (font) CFRetain(font);
        NSString *name = problem ? nil : CFBridgingRelease(CTFontDescriptorCopyAttribute(g_user_faces[slot], kCTFontNameAttribute));
        pthread_mutex_unlock(&g_tm_mu);
        if (problem) return bs_err_copy(problem.UTF8String, cap, out, cap);
        if (!font) return bs_err_copy("cannot open font at requested size", cap, out, cap);

        NSString *ps = CFBridgingRelease(CTFontCopyPostScriptName(font));
        NSURL *file = CFBridgingRelease(CTFontCopyAttribute(font, kCTFontURLAttribute));
        if (![ps isEqual:name] || ![file isEqual:url]) problem = @"CoreText substituted the requested face";
        NSString *label = [[NSString alloc] initWithBytes:text length:len encoding:NSUTF8StringEncoding];
        if (!label) problem = @"invalid UTF-8";
        CFIndex offset = 0;
        for (NSString *part in [label componentsSeparatedByString:@"\n"]) {
            if (problem) break;
            if (!part.length) { offset++; continue; }
            CTLineRef line = bs_line_of_string(font, (__bridge CFStringRef)part);
            if (!line) { problem = @"cannot shape text"; break; }
            problem = check_project_line(line, font, name, url, width, offset);
            offset += part.length + 1;
            CFRelease(line);
        }
        CFRelease(font);
        return problem ? bs_err_copy(problem.UTF8String, cap, out, cap) : 0;
    }
}

static bool valid_postscript_bytes(const uint8_t *s, size_t len) {
    if (len == 0u || len > 63u) return false;
    for (size_t i = 0u; i < len; i++) {
        uint8_t b = s[i];
        if (b < 33u || b > 126u) return false;
        if (b == '[' || b == ']' || b == '(' || b == ')' || b == '{' || b == '}' ||
            b == '<' || b == '>' || b == '/' || b == '%') {
            return false;
        }
    }
    return true;
}

// Splits `path` or `path#PostScriptName`. A literal path that exists on disk
// wins so filenames containing `#` keep working; a `#` inside a directory
// component is likewise left intact.
static bool split_font_spec(const uint8_t *spec, size_t len, size_t *file_len,
                            const uint8_t **ps, size_t *ps_len) {
    *file_len = len;
    *ps = NULL;
    *ps_len = 0u;
    char literal[BS_MAX_PATH_BYTES + 1u];
    memcpy(literal, spec, len);
    literal[len] = '\0';
    if (access(literal, F_OK) == 0) return true;
    char *hash = strrchr(literal, '#');
    if (!hash || strchr(hash + 1, '/') != NULL) return true;
    size_t flen = (size_t)(hash - literal);
    size_t plen = len - flen - 1u;
    if (flen == 0u || !valid_postscript_bytes(spec + flen + 1u, plen)) return false;
    *file_len = flen;
    *ps = spec + flen + 1u;
    *ps_len = plen;
    return true;
}

// Picks the first descriptor when `want_ps` is NULL, or the unique descriptor
// whose `kCTFontNameAttribute` matches `want_ps` exactly (never falling back).
static CTFontDescriptorRef pick_font_descriptor(CFArrayRef all, CFStringRef want_ps) {
    CFIndex count = CFArrayGetCount(all);
    if (count <= 0) return NULL;
    if (!want_ps) {
        CTFontDescriptorRef first = (CTFontDescriptorRef)CFArrayGetValueAtIndex(all, 0);
        if (first) CFRetain(first);
        return first;
    }
    CTFontDescriptorRef match = NULL;
    for (CFIndex i = 0; i < count; i++) {
        CTFontDescriptorRef cand = (CTFontDescriptorRef)CFArrayGetValueAtIndex(all, i);
        if (!cand) continue;
        CFTypeRef attr = CTFontDescriptorCopyAttribute(cand, kCTFontNameAttribute);
        bool same = attr && CFGetTypeID(attr) == CFStringGetTypeID() && CFEqual(attr, want_ps);
        if (attr) CFRelease(attr);
        if (!same) continue;
        if (match) {
            CFRelease(match);
            return NULL;
        }
        match = (CTFontDescriptorRef)CFRetain(cand);
    }
    return match;
}

// Registers a `.ttf` / `.otf` / `.ttc` / `.otc` font file into user slot `16..=255` via
// `CTFontManagerRegisterFontsForURL` (process scope). Accepts an optional `#PostScriptName`
// suffix to select a single face by exact PostScript name instead of index 0.
// Returns 1 on success, 0 on failure (leaving any existing slot binding untouched).
BLOODSHOT_EXPORT uint32_t bloodshot_font_register_slice(const uint8_t *path, uint64_t path_len, uint32_t slot) {
    if (!path || path_len == 0uLL || path_len > BS_MAX_PATH_BYTES) return 0u;
    if (slot < BS_FACE_USER || slot >= BS_FACE_SLOTS) return 0u;
    if (memchr(path, 0, (size_t)path_len) != NULL) return 0u;

    size_t file_len = 0u;
    const uint8_t *ps = NULL;
    size_t ps_len = 0u;
    if (!split_font_spec(path, (size_t)path_len, &file_len, &ps, &ps_len)) return 0u;
    CFStringRef want_ps = NULL;
    if (ps) {
        want_ps = CFStringCreateWithBytes(NULL, ps, (CFIndex)ps_len, kCFStringEncodingASCII, false);
        if (!want_ps) return 0u;
    }

    pthread_mutex_lock(&g_tm_mu);
    if (project_fonts_sealed) {
        pthread_mutex_unlock(&g_tm_mu);
        if (want_ps) CFRelease(want_ps);
        return 0u;
    }
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, path, (CFIndex)file_len, false);
    CTFontDescriptorRef chosen = NULL;
    if (url && activate_font(url)) {
        CFArrayRef all = CTFontManagerCreateFontDescriptorsFromURL(url);
        if (all) {
            chosen = pick_font_descriptor(all, want_ps);
            CFRelease(all);
        }
    }
    if (url) CFRelease(url);
    if (want_ps) CFRelease(want_ps);
    if (chosen) {
        forget_face_locked((uint8_t)slot);
        if (g_user_faces[slot]) CFRelease(g_user_faces[slot]);
        g_user_faces[slot] = chosen;
    }
    pthread_mutex_unlock(&g_tm_mu);
    return chosen ? 1u : 0u;
}

BLOODSHOT_EXPORT uint64_t bloodshot_font_file_read(
    const uint8_t *path, uint64_t path_len, uint8_t *out, uint64_t cap
) {
    return bs_font_file_read_impl(path, path_len, out, cap);
}

BLOODSHOT_EXPORT uint64_t bloodshot_font_stage_write(
    const uint8_t *name, uint64_t name_len, const uint8_t *data, uint64_t data_len,
    uint8_t *out_path, uint64_t out_cap
) {
    return bs_font_stage_write_impl(name, name_len, data, data_len, out_path, out_cap);
}

#pragma GCC visibility pop
