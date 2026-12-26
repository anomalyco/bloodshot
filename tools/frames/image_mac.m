// Native macOS caption rendering (CoreText/CoreGraphics) and RGB24 PNG encoding
// (ImageIO). All caption text is generated from frame indices, times and peaks.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)
#define FRAMES_EXPORT __attribute__((visibility("default")))

enum {
    FRAMES_BAR_HEIGHT = 40,
    FRAMES_MAX_LABEL_WIDTH = 512,
    FRAMES_MAX_POINTS = 18,
    FRAMES_MAX_SIDE = 16384,
    FRAMES_MAX_PIXELS = 40000000,
};

FRAMES_EXPORT uint64_t bloodshot_frames_label(const uint8_t *path, size_t n,
                                              const uint8_t *text, size_t len,
                                              uint64_t width, uint64_t points,
                                              uint8_t *pixels, size_t capacity) {
    if (!path || !n || n >= 4096 || memchr(path, 0, n) ||
        !text || !len || len >= 128 || memchr(text, 0, len) ||
        !pixels || !width || width > FRAMES_MAX_LABEL_WIDTH ||
        !points || points > FRAMES_MAX_POINTS ||
        capacity != (size_t)width * FRAMES_BAR_HEIGHT * 3u) {
        return 0;
    }

    @autoreleasepool {
        NSString *font_path = [[NSString alloc] initWithBytes:path length:n encoding:NSUTF8StringEncoding];
        NSString *line_text = [[NSString alloc] initWithBytes:text length:len encoding:NSUTF8StringEncoding];
        if (!font_path || !line_text) return 0;

        NSURL *font_url = [NSURL fileURLWithPath:font_path isDirectory:NO];
        NSArray *descriptors = CFBridgingRelease(
            CTFontManagerCreateFontDescriptorsFromURL((__bridge CFURLRef)font_url));
        if (descriptors.count == 0) return 0;

        CTFontDescriptorRef desc = (__bridge CTFontDescriptorRef)descriptors.firstObject;
        CTFontRef font = CTFontCreateWithFontDescriptor(desc, (CGFloat)points, NULL);
        if (!font) return 0;

        const size_t w = (size_t)width;
        const size_t h = FRAMES_BAR_HEIGHT;
        uint8_t *rgba = calloc(w * h, 4u);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = NULL;
        CGColorRef white = NULL;
        CTLineRef line = NULL;
        uint64_t ok = 0;

        if (!rgba || !cs) goto done;
        ctx = CGBitmapContextCreate(rgba, w, h, 8, w * 4u, cs, (uint32_t)kCGImageAlphaNoneSkipLast);
        if (!ctx) goto done;

        // Match the #191a1c caption bar background used by review and image.c.
        CGContextSetRGBFillColor(ctx, 25.0 / 255.0, 26.0 / 255.0, 28.0 / 255.0, 1.0);
        CGContextFillRect(ctx, CGRectMake(0.0, 0.0, (CGFloat)w, (CGFloat)h));
        CGContextSetAllowsAntialiasing(ctx, true);
        CGContextSetShouldAntialias(ctx, true);
        CGContextSetAllowsFontSmoothing(ctx, false);
        CGContextSetShouldSmoothFonts(ctx, false);

        const CGFloat white_rgba[4] = {1.0, 1.0, 1.0, 1.0};
        white = CGColorCreate(cs, white_rgba);
        if (!white) goto done;

        {
            NSDictionary *attrs = @{
                (__bridge NSString *)kCTFontAttributeName: (__bridge id)font,
                (__bridge NSString *)kCTForegroundColorAttributeName: (__bridge id)white,
            };
            NSAttributedString *attr = [[NSAttributedString alloc] initWithString:line_text attributes:attrs];
            line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)attr);
        }
        if (!line) goto done;

        CGFloat ascent = 0.0;
        CGFloat descent = 0.0;
        CGFloat leading = 0.0;
        double line_w = CTLineGetTypographicBounds(line, &ascent, &descent, &leading);
        if (!isfinite(line_w)) goto done;

        CGFloat x = (CGFloat)floor(((double)w - line_w) * 0.5);
        CGFloat y = (CGFloat)round(((double)h - (double)(ascent + descent)) * 0.5 + (double)descent);
        CGContextSetTextMatrix(ctx, CGAffineTransformIdentity);
        CGContextSetTextPosition(ctx, x, y);
        CTLineDraw(line, ctx);

        const size_t count = w * h;
        for (size_t i = 0; i < count; ++i) {
            pixels[i * 3u + 0u] = rgba[i * 4u + 0u];
            pixels[i * 3u + 1u] = rgba[i * 4u + 1u];
            pixels[i * 3u + 2u] = rgba[i * 4u + 2u];
        }
        ok = 1;

    done:
        if (line) CFRelease(line);
        if (white) CFRelease(white);
        if (ctx) CGContextRelease(ctx);
        if (cs) CGColorSpaceRelease(cs);
        free(rgba);
        CFRelease(font);
        return ok;
    }
}

// One encoder, one RGB24 image. Keep publication in Blood so a failed
// conversion or encode never replaces the previous PNG.
FRAMES_EXPORT uint64_t bloodshot_frames_png(uint64_t width, uint64_t height,
                                            const uint8_t *pixels, size_t size,
                                            uint8_t *output, size_t capacity) {
    if (!width || !height || width > FRAMES_MAX_SIDE || height > FRAMES_MAX_SIDE ||
        width * height > FRAMES_MAX_PIXELS || !pixels ||
        size != (size_t)(width * height * 3u) || !output || !capacity) {
        return 0;
    }

    @autoreleasepool {
        const size_t w = (size_t)width;
        const size_t h = (size_t)height;
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGDataProviderRef provider = CGDataProviderCreateWithData(NULL, pixels, size, NULL);
        CGImageRef image = NULL;
        CFMutableDataRef data = NULL;
        CGImageDestinationRef dest = NULL;
        uint64_t written = 0;

        if (!cs || !provider) goto done;
        image = CGImageCreate(w, h, 8, 24, w * 3u, cs, (CGBitmapInfo)kCGImageAlphaNone,
                              provider, NULL, false, kCGRenderingIntentDefault);
        if (!image) goto done;

        data = CFDataCreateMutable(kCFAllocatorDefault, 0);
        if (!data) goto done;
        dest = CGImageDestinationCreateWithData(data, (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL);
        if (!dest) goto done;

        CGImageDestinationAddImage(dest, image, NULL);
        if (!CGImageDestinationFinalize(dest)) goto done;

        CFIndex len = CFDataGetLength(data);
        if (len <= 0 || (size_t)len > capacity) goto done;
        memcpy(output, CFDataGetBytePtr(data), (size_t)len);
        written = (uint64_t)len;

    done:
        if (dest) CFRelease(dest);
        if (data) CFRelease(data);
        if (image) CGImageRelease(image);
        if (provider) CGDataProviderRelease(provider);
        if (cs) CGColorSpaceRelease(cs);
        return written;
    }
}

#pragma GCC visibility pop
