// Still images for bloodshot on macOS, each decoded into a slot as straight-alpha sRGB RGBA8:
//
// - `bloodshot_image_open_slice`: an ImageIO still (PNG, JPEG, WebP, HEIC).
// - `bloodshot_image_open_raw_slice`: same, preserving raw encoded RGB/gray code values.
// - `bloodshot_sfsymbol_open_slice`: an Apple SF Symbol (AppKit `NSImage` system symbol with an
//   `NSImageSymbolConfiguration` point size and weight) rasterised at the asked pixels per point
//   (4 = twice Retina) and tinted flat.
// - `bloodshot_image_copy_slice` / `bloodshot_image_close`: copy either kind out into a
//   Blood `[u8]` and free its slot.
//
// ImageIO validation, pixel conversion, and embedded GLB decoding live in image_decode_mac.m.
// Failures are reported through `bloodshot_media_last_error` (media_shared.h).
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#import "image_internal.h"
#import "media_shared.h"
#include "linear_exr.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

#define BS_MAX_IMAGE_SLOTS 32u

typedef struct {
    bool in_use;
    uint64_t gen;
    uint32_t width;
    uint32_t height;
    uint64_t bytes_len;
    uint8_t *rgba;
} BsImageSlot;

static pthread_mutex_t g_image_mu = PTHREAD_MUTEX_INITIALIZER;
static BsImageSlot g_image_slots[BS_MAX_IMAGE_SLOTS];

// Hands the malloc'd straight-alpha RGBA8 `rgba` (`w x h`) to a free decoded-image slot, fills
// `meta` with (width, height, byte length) and returns its handle; frees `rgba` and returns 0
// when every slot is taken.
static uint64_t image_store_slot(uint8_t *rgba, size_t w, size_t h, uint64_t *meta_ptr) {
    const uint64_t bytes_len = (uint64_t)w * (uint64_t)h * 4uLL;
    pthread_mutex_lock(&g_image_mu);
    for (uint32_t i = 0u; i < BS_MAX_IMAGE_SLOTS; i++) {
        if (!g_image_slots[i].in_use) {
            const uint64_t gen = bs_handle_next_gen(g_image_slots[i].gen);
            g_image_slots[i].in_use = true;
            g_image_slots[i].gen = gen;
            g_image_slots[i].width = (uint32_t)w;
            g_image_slots[i].height = (uint32_t)h;
            g_image_slots[i].bytes_len = bytes_len;
            g_image_slots[i].rgba = rgba;
            meta_ptr[0] = (uint64_t)w;
            meta_ptr[1] = (uint64_t)h;
            meta_ptr[2] = bytes_len;
            uint64_t handle = bs_handle_make(i, gen);
            pthread_mutex_unlock(&g_image_mu);
            return handle;
        }
    }
    pthread_mutex_unlock(&g_image_mu);
    free(rgba);
    bs_media_set_error("too many concurrent decoded images");
    return 0uLL;
}

// Decode a PNG (8- or 16-bit, preserving alpha) or JPEG into associated
// linear-sRGB RGBA16F with EXIF orientation applied. Caller frees *out_px.
bool bs_image_decode_linear_rgba16f(const char *path, BsHalf **out_px,
                                    uint32_t *out_w, uint32_t *out_h,
                                    char *err, size_t cap) {
    if (!path || !out_px || !out_w || !out_h) {
        bs_err_set(err, cap, "invalid image decode arguments");
        return false;
    }
    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:path];
        struct stat file;
        if (!nsPath || stat(nsPath.fileSystemRepresentation, &file) || !S_ISREG(file.st_mode) ||
            file.st_size <= 0 || file.st_size > BS_IMAGE_FILE_BYTES) {
            bs_err_set(err, cap, "expected a nonempty local image file of at most 128 MiB");
            return false;
        }
        NSData *data = [NSData dataWithContentsOfFile:nsPath options:NSDataReadingMappedIfSafe error:NULL];
        bool is_rgba8 = false;
        if (data.length <= BS_IMAGE_FILE_BYTES) data = bs_image_png_metadata_first(data, &is_rgba8);
        CGImageSourceRef src = data.length && data.length <= BS_IMAGE_FILE_BYTES
            ? CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL) : NULL;
        if (!src) { bs_err_set(err, cap, "could not read image data"); return false; }
        CFStringRef type = CGImageSourceGetType(src);
        const bool allowed = type && (CFEqual(type, CFSTR("public.png")) || CFEqual(type, CFSTR("public.jpeg")));
        uint32_t orientation = 1;
        CGImageRef img = allowed ? bs_image_decode(src, data, &orientation, NULL, false, 33554432u) : NULL;
        CFRelease(src);
        if (!img) { bs_err_set(err, cap, "invalid, truncated or unsupported PNG or JPEG frame"); return false; }
        const size_t rawW = CGImageGetWidth(img), rawH = CGImageGetHeight(img);
        const bool swap = orientation >= 5u && orientation <= 8u;
        const size_t w = swap ? rawH : rawW, h = swap ? rawW : rawH;
        BsHalf *px = (BsHalf *)calloc(w * h, 4u * sizeof(BsHalf));
        CGColorSpaceRef cs = px ? CGColorSpaceCreateWithName(kCGColorSpaceLinearSRGB) : NULL;
        const CGBitmapInfo bi = (CGBitmapInfo)(kCGBitmapFloatComponents |
                                               kCGBitmapByteOrder16Little |
                                               kCGImageAlphaPremultipliedLast);
        CGContextRef ctx = cs ? CGBitmapContextCreate(px, w, h, 16, w * 8u, cs, bi) : NULL;
        if (cs) CGColorSpaceRelease(cs);
        if (!ctx) {
            free(px);
            CGImageRelease(img);
            bs_err_set(err, cap, "cannot create linear RGBA16F image context");
            return false;
        }
        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextConcatCTM(ctx, bs_image_transform(orientation, rawW, rawH));
        CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, (CGFloat)rawW, (CGFloat)rawH), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        *out_px = px;
        *out_w = (uint32_t)w;
        *out_h = (uint32_t)h;
        return true;
    }
}

static uint64_t image_open_slice(const uint8_t *path_ptr, uint64_t path_len,
                                 uint64_t *meta_ptr, uint64_t meta_len, bool raw_rgb) {
    if (!path_ptr || path_len == 0uLL || path_len > (uint64_t)UINT32_MAX || memchr(path_ptr, 0, path_len)) {
        bs_media_set_error("invalid image path slice");
        return 0uLL;
    }
    if (!meta_ptr || meta_len < 3uLL) {
        bs_media_set_error("image metadata slice requires at least 3 u64 slots");
        return 0uLL;
    }

    @autoreleasepool {
        NSString *nsPath = [[NSString alloc] initWithBytes:path_ptr length:(NSUInteger)path_len encoding:NSUTF8StringEncoding];
        if (!nsPath) {
            bs_media_set_error("image path is not valid UTF-8");
            return 0uLL;
        }
        struct stat file;
        if (stat(nsPath.fileSystemRepresentation, &file) || !S_ISREG(file.st_mode) ||
            file.st_size <= 0 || file.st_size > BS_IMAGE_FILE_BYTES) {
            bs_media_set_error("expected a nonempty local image file of at most 128 MiB");
            return 0uLL;
        }
        NSData *data = [NSData dataWithContentsOfFile:nsPath options:NSDataReadingMappedIfSafe error:NULL];
        bool is_rgba8 = false;
        if (data.length <= BS_IMAGE_FILE_BYTES) data = bs_image_png_metadata_first(data, &is_rgba8);
        CGImageSourceRef src = data.length && data.length <= BS_IMAGE_FILE_BYTES
            ? CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL) : NULL;
        if (!src) {
            bs_media_set_error("could not read image data");
            return 0uLL;
        }
        uint32_t orientation = 1;
        NSData *straight = nil;
        CGImageRef img = bs_image_decode(src, data, &orientation, is_rgba8 ? &straight : NULL, false, BS_IMAGE_PIXELS);
        CFRelease(src);
        if (!img) return 0uLL;

        size_t w, h;
        uint8_t *rgba = bs_image_pixels(img, orientation, straight, raw_rgb, &w, &h);
        return rgba ? image_store_slot(rgba, w, h, meta_ptr) : 0;
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_image_open_slice(
    const uint8_t *path_ptr, uint64_t path_len, uint64_t *meta_ptr, uint64_t meta_len) {
    return image_open_slice(path_ptr, path_len, meta_ptr, meta_len, false);
}

BLOODSHOT_EXPORT uint64_t bloodshot_image_open_raw_slice(
    const uint8_t *path_ptr, uint64_t path_len, uint64_t *meta_ptr, uint64_t meta_len) {
    return image_open_slice(path_ptr, path_len, meta_ptr, meta_len, true);
}

// Renders the Apple SF Symbol `name` into a decoded-image slot (straight-alpha sRGB RGBA8, the
// same handle `bloodshot_image_copy_slice` / `bloodshot_image_close` serve for PNGs).
// `params`: 0 point size, 1 weight (0 ultralight .. 3 regular .. 5 semibold .. 8 black),
// 2 pixels per point (4 = twice Retina), 3..6 the monochrome tint's sRGB r, g, b, a in 0..1.
BLOODSHOT_EXPORT uint64_t bloodshot_sfsymbol_open_slice(
    const uint8_t *name_ptr,
    uint64_t name_len,
    const float *params_ptr,
    uint64_t params_len,
    uint64_t *meta_ptr,
    uint64_t meta_len
) {
    if (!name_ptr || name_len == 0uLL || name_len > 256uLL || !params_ptr || params_len < 7uLL || !meta_ptr || meta_len < 3uLL) {
        bs_media_set_error("invalid SF Symbol name, parameter or metadata slice");
        return 0uLL;
    }
    @autoreleasepool {
        NSString *name = [[NSString alloc] initWithBytes:name_ptr length:(NSUInteger)name_len encoding:NSUTF8StringEncoding];
        NSImage *base = name ? [NSImage imageWithSystemSymbolName:name accessibilityDescription:nil] : nil;
        if (!base) {
            bs_media_set_error("unknown SF Symbol name");
            return 0uLL;
        }
        const CGFloat weights[9] = { NSFontWeightUltraLight, NSFontWeightThin, NSFontWeightLight, NSFontWeightRegular, NSFontWeightMedium,
                                     NSFontWeightSemibold, NSFontWeightBold, NSFontWeightHeavy, NSFontWeightBlack };
        const long wi = lroundf(fminf(fmaxf(params_ptr[1], 0.0f), 8.0f));
        const CGFloat pt = (CGFloat)fminf(fmaxf(params_ptr[0], 4.0f), 512.0f);
        const CGFloat scale = (CGFloat)fminf(fmaxf(params_ptr[2], 1.0f), 8.0f);
        NSImageSymbolConfiguration *cfg = [NSImageSymbolConfiguration configurationWithPointSize:pt
                                                                                          weight:weights[wi]
                                                                                           scale:NSImageSymbolScaleMedium];
        NSImage *img = [base imageWithSymbolConfiguration:cfg];
        const NSSize sz = img ? img.size : NSZeroSize;
        const size_t w = (size_t)ceil(sz.width * scale), h = (size_t)ceil(sz.height * scale);
        uint8_t *rgba = (w > 0 && h > 0 && w <= 8192 && h <= 8192) ? (uint8_t *)calloc(w * h, 4u) : NULL;
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        const CGBitmapInfo info = (CGBitmapInfo)(kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast);
        CGContextRef ctx = rgba ? CGBitmapContextCreate(rgba, w, h, 8, w * 4, cs, info) : NULL;
        CGColorSpaceRelease(cs);
        if (!ctx) {
            free(rgba);
            bs_media_set_error("could not allocate the SF Symbol bitmap");
            return 0uLL;
        }
        // A symbol is a template image: it draws as coverage, which becomes the tint's alpha.
        [NSGraphicsContext saveGraphicsState];
        [NSGraphicsContext setCurrentContext:[NSGraphicsContext graphicsContextWithCGContext:ctx flipped:NO]];
        CGContextScaleCTM(ctx, scale, scale);
        [img drawInRect:NSMakeRect(0.0, 0.0, sz.width, sz.height)
               fromRect:NSZeroRect
              operation:NSCompositingOperationSourceOver
               fraction:1.0];
        [NSGraphicsContext restoreGraphicsState];
        CGContextRelease(ctx);
        uint8_t tint[4];
        for (int k = 0; k < 4; k++) {
            tint[k] = (uint8_t)lroundf(fminf(fmaxf(params_ptr[3 + k], 0.0f), 1.0f) * 255.0f);
        }
        for (size_t p = 0; p < w * h; p++) {
            uint8_t *q = rgba + p * 4u;
            const uint32_t a = ((uint32_t)q[3] * (uint32_t)tint[3] + 127u) / 255u;
            // Keep the flat tint on clear texels (matching Linux and Windows) so bilinear
            // sampling of straight-alpha RGB never pulls anti-aliased edges toward black.
            q[0] = tint[0];
            q[1] = tint[1];
            q[2] = tint[2];
            q[3] = (uint8_t)a;
        }
        return image_store_slot(rgba, w, h, meta_ptr);
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_image_copy_slice(
    uint64_t handle,
    uint8_t *out_ptr,
    uint64_t out_len
) {
    uint32_t idx = 0u;
    uint64_t gen = 0uLL;
    if (!out_ptr || !bs_handle_split(handle, BS_MAX_IMAGE_SLOTS, &idx, &gen)) return 0uLL;
    pthread_mutex_lock(&g_image_mu);
    BsImageSlot *s = &g_image_slots[idx];
    uint64_t copied = 0uLL;
    if (s->in_use && s->gen == gen && s->rgba) {
        copied = s->bytes_len < out_len ? s->bytes_len : out_len;
        if (copied > 0uLL) memcpy(out_ptr, s->rgba, (size_t)copied);
    }
    pthread_mutex_unlock(&g_image_mu);
    return copied;
}

BLOODSHOT_EXPORT void bloodshot_image_close(uint64_t handle) {
    uint32_t idx = 0u;
    uint64_t gen = 0uLL;
    if (!bs_handle_split(handle, BS_MAX_IMAGE_SLOTS, &idx, &gen)) return;
    pthread_mutex_lock(&g_image_mu);
    BsImageSlot *s = &g_image_slots[idx];
    if (s->in_use && s->gen == gen) {
        free(s->rgba);
        s->rgba = NULL;
        s->width = 0u;
        s->height = 0u;
        s->bytes_len = 0uLL;
        s->in_use = false;
    }
    pthread_mutex_unlock(&g_image_mu);
}

#pragma GCC visibility pop
