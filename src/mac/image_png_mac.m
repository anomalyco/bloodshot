// Direct ImageIO PNG export for frames whose alpha is strictly 0 or 255,
// bypassing the per-still headless ui.Window + Metal upload/draw/readback.
// Translucent frames (0 < a < 255) return 2 so capture_png.blood keeps the
// legacy BGRA8Unorm_sRGB rounding expected by preview_png_lut.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#import "err_shared.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian RGBA8/BGRA8 layout");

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
    if (!path_ptr || path_len == 0u || path_len >= 4096u || memchr(path_ptr, 0, (size_t)path_len))
        return 0uLL;
    if (!px_ptr || width == 0u || height == 0u || is_bgra > 1u)
        return 0uLL;
    if (width > (uint64_t)(SIZE_MAX / 4u)) return 0uLL;
    const size_t w = (size_t)width, h = (size_t)height;
    const size_t bpr = w * 4u;
    if (height > (uint64_t)(SIZE_MAX / bpr)) return 0uLL;
    const size_t total = bpr * h;
    if (px_len < (uint64_t)total) return 0uLL;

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

    char path[4096];
    memcpy(path, path_ptr, (size_t)path_len);
    path[path_len] = '\0';

    bool ok = false;
    @autoreleasepool {
        // Match pkg/ui/mac/metal_mac.m ui_metal_save_png: straight-alpha sRGB RGBA8.
        // Finalize synchronously before returning so the borrowed slice is never outlived.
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
        CGImageDestinationRef dst = (url && img) ? CGImageDestinationCreateWithURL(url, png_uti, 1, NULL) : NULL;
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
    free(scratch);
    return ok ? 1uLL : 0uLL;
}

#pragma GCC visibility pop
