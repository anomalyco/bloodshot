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
// Failures are reported through `bloodshot_media_last_error` (media_shared.h).
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#import "media_shared.h"
#include "linear_exr.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

#define BS_MAX_IMAGE_SLOTS 32u

// Per-source limits shared with scripts/project/images.py. Check before ImageIO
// allocates a bitmap, including when a source changed since the project probe.
#define BS_IMAGE_FILE_BYTES (128u * 1024u * 1024u)
#define BS_IMAGE_PIXELS (64u * 1024u * 1024u)
#define BS_IMAGE_SIDE 16384u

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

// ImageIO stops reading PNG metadata at IDAT. Some writers put eXIf between
// IDAT and IEND. Move just that chunk (including its CRC) in memory for ImageIO.
static NSData *png_metadata_first(NSData *data, bool *is_rgba8) {
    const uint8_t *bytes = data.bytes;
    if (data.length < 8 || memcmp(bytes, "\x89PNG\r\n\x1a\n", 8)) return data;
    // ImageIO can expand indexed PNGs to RGBA; only offer the direct straight-alpha
    // copy path for a truecolor + alpha 8-bit IHDR (png_straight_srgb checks color space).
    *is_rgba8 = data.length >= 26 && !memcmp(bytes + 12, "IHDR", 4) && bytes[24] == 8 && bytes[25] == 6;
    size_t first = 0;
    for (size_t pos = 8; pos + 12 <= data.length;) {
        uint32_t length;
        memcpy(&length, bytes + pos, 4);
        const size_t next = pos + 12 + CFSwapInt32BigToHost(length);
        if (next > data.length) return nil;
        if (!first && !memcmp(bytes + pos + 4, "IDAT", 4)) first = pos;
        if (first && !memcmp(bytes + pos + 4, "eXIf", 4)) {
            NSMutableData *ordered = [NSMutableData dataWithCapacity:data.length];
            [ordered appendBytes:bytes length:first];
            [ordered appendBytes:bytes + pos length:next - pos];
            [ordered appendBytes:bytes + first length:pos - first];
            [ordered appendBytes:bytes + next length:data.length - next];
            return ordered;
        }
        pos = next;
    }
    return data;
}

// EXIF describes top-left coordinates, but the bitmap context has a bottom-left
// origin. Transform once while converting color; ImageIO's thumbnail transform
// also rescales for unequal horizontal/vertical DPI, changing the pixel grid.
static CGAffineTransform image_transform(uint32_t orientation, CGFloat w, CGFloat h) {
    switch (orientation) {
        case 2: return CGAffineTransformMake(-1,  0,  0,  1, w, 0);
        case 3: return CGAffineTransformMake(-1,  0,  0, -1, w, h);
        case 4: return CGAffineTransformMake( 1,  0,  0, -1, 0, h);
        case 5: return CGAffineTransformMake( 0, -1, -1,  0, h, w);
        case 6: return CGAffineTransformMake( 0, -1,  1,  0, 0, w);
        case 7: return CGAffineTransformMake( 0,  1,  1,  0, 0, 0);
        case 8: return CGAffineTransformMake( 0,  1, -1,  0, h, 0);
        default: return CGAffineTransformIdentity;
    }
}

// Check the decoded color space and packed RGBA byte order before copying provider bytes.
// Untagged RGBA8 PNGs also resolve to kCGColorSpaceSRGB without kCGImagePropertyProfileName;
// non-sRGB profiles (linear/custom gAMA, BT.709, Display P3) stay on the CGContext path.
static bool png_straight_srgb(CGImageRef image) {
    CGColorSpaceRef space = CGImageGetColorSpace(image);
    CFStringRef name = space ? CGColorSpaceGetName(space) : NULL;
    if (!name || !CFEqual(name, kCGColorSpaceSRGB)) return false;

    const uint32_t layout = CGImageGetBitmapInfo(image);
    return CGImageGetBitsPerComponent(image) == 8 && CGImageGetBitsPerPixel(image) == 32 &&
           !CGImageGetDecode(image) &&
           (layout == kCGImageAlphaLast || layout == (kCGImageAlphaLast | kCGImageByteOrder32Big));
}

// Validates image dimensions against BS_IMAGE_SIDE and BS_IMAGE_PIXELS without overflow.
static bool image_dims_ok(size_t w, size_t h) {
    return w > 0 && h > 0 && w <= BS_IMAGE_SIDE && h <= BS_IMAGE_SIDE &&
           (uint64_t)w * (uint64_t)h <= BS_IMAGE_PIXELS;
}

static bool image_prop_dim(CFDictionaryRef props, CFStringRef key, size_t *out) {
    CFTypeRef v = CFDictionaryGetValue(props, key);
    if (!v || CFGetTypeID(v) != CFNumberGetTypeID()) return false;
    CFNumberRef n = (CFNumberRef)v;
    int64_t r = 0;
    if (CFNumberIsFloatType(n)) {
        double d = 0.0;
        if (!CFNumberGetValue(n, kCFNumberDoubleType, &d) || !isfinite(d) || d != floor(d) ||
            d < 1.0 || d > (double)BS_IMAGE_SIDE) {
            return false;
        }
        r = (int64_t)d;
    } else if (!CFNumberGetValue(n, kCFNumberSInt64Type, &r) || r < 1 || r > (int64_t)BS_IMAGE_SIDE) {
        return false;
    }
    *out = (size_t)r;
    return true;
}

// Reads and validates pixel dimensions from ImageIO index-0 properties before bitmap allocation.
static bool image_props_dims_ok(CFDictionaryRef props, size_t *out_w, size_t *out_h) {
    size_t w = 0, h = 0;
    if (!props || !image_prop_dim(props, kCGImagePropertyPixelWidth, &w) ||
        !image_prop_dim(props, kCGImagePropertyPixelHeight, &h) || !image_dims_ok(w, h)) {
        return false;
    }
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
    return true;
}

static CGImageRef image_decode(CGImageSourceRef src, NSData *data, uint32_t *orientation,
                               NSData **straight, bool material, size_t maxPixels) {
    NSString *type = (__bridge NSString *)CGImageSourceGetType(src);
    const bool png = [type isEqualToString:@"public.png"];
    const bool jpeg = [type isEqualToString:@"public.jpeg"];
    const uint8_t *bytes = data.bytes;
    // ImageIO recovers a partial picture even when the end marker is missing.
    if (!type || CGImageSourceGetStatus(src) != kCGImageStatusComplete ||
        (png && (data.length < 12 || memcmp(bytes + data.length - 12, "\0\0\0\0IEND\xae\x42\x60\x82", 12))) ||
        (jpeg && (data.length < 2 || memcmp(bytes + data.length - 2, "\xff\xd9", 2)))) {
        bs_media_set_error("invalid or incomplete image");
        return NULL;
    }
    NSDictionary *props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, NULL));
    NSDictionary *pngInfo = props[(NSString *)kCGImagePropertyPNGDictionary];
    if (((png || jpeg) && CGImageSourceGetCount(src) != 1) || pngInfo[(NSString *)kCGImagePropertyAPNGDelayTime]) {
        bs_media_set_error("expected a single still image; animated PNG is not supported");
        return NULL;
    }
    size_t w = 0, h = 0;
    if (!image_props_dims_ok((__bridge CFDictionaryRef)props, &w, &h) || w * h > maxPixels) {
        bs_media_set_error("invalid image size: side or pixel limit exceeded");
        return NULL;
    }

    if (!material && (png || jpeg)) *orientation = [props[(NSString *)kCGImagePropertyOrientation] unsignedIntValue];
    NSDictionary *options = @{ (NSString *)kCGImageSourceShouldCacheImmediately: @YES };
    CGImageRef image = CGImageSourceCreateImageAtIndex(src, 0, (__bridge CFDictionaryRef)options);
    if (!image || CGImageGetWidth(image) != w || CGImageGetHeight(image) != h ||
        CGImageSourceGetStatusAtIndex(src, 0) != kCGImageStatusComplete) {
        CGImageRelease(image);
        bs_media_set_error("failed to decode image at full resolution");
        return NULL;
    }
    // A corrupt IDAT can still yield a "complete" CGImage with no drawable pixels.
    if (png) {
        NSData *pixels = CFBridgingRelease(CGDataProviderCopyData(CGImageGetDataProvider(image)));
        if (!pixels) {
            CGImageRelease(image);
            bs_media_set_error("invalid PNG pixel data");
            return NULL;
        }
        if (straight && (material || (*orientation <= 1 && png_straight_srgb(image) &&
            CGImageGetBytesPerRow(image) == w * 4 && pixels.length == w * h * 4))) {
            *straight = pixels;
        }
    }
    return image;
}

// Copies raw encoded monochrome or RGB samples from `img`'s data provider into
// straight-alpha RGBA8 with no colour-space conversion and no premultiplication,
// preserving RGB even when alpha is 0 or 1 (required by OPAQUE glTF textures and
// MASK/BLEND mip bleed). Returns false for layouts that need CoreGraphics.
static bool material_copy_raw(CGImageRef img, NSData *provider, size_t w, size_t h,
                              uint32_t turn, uint8_t *rgba) {
    CGColorSpaceRef space = CGImageGetColorSpace(img);
    if (!space || CGImageIsMask(img) || CGImageGetDecode(img)) return false;
    const CGColorSpaceModel model = CGColorSpaceGetModel(space);
    if (model != kCGColorSpaceModelMonochrome && model != kCGColorSpaceModelRGB) return false;

    const uint32_t info = CGImageGetBitmapInfo(img);
    if ((info & ~(uint32_t)(kCGBitmapAlphaInfoMask | kCGBitmapByteOrderMask)) != 0u) return false;
    const uint32_t alpha = info & kCGBitmapAlphaInfoMask;
    const uint32_t order = info & kCGBitmapByteOrderMask;
    const size_t bpc = CGImageGetBitsPerComponent(img);
    const size_t bpp = CGImageGetBitsPerPixel(img);
    if (bpc != 8u && bpc != 16u) return false;

    const bool has_alpha = (alpha == kCGImageAlphaLast);
    const bool skip_last = (alpha == kCGImageAlphaNoneSkipLast);
    if (!has_alpha && !skip_last && alpha != kCGImageAlphaNone) return false;
    const size_t comps = (model == kCGColorSpaceModelMonochrome) ? 1u : 3u;
    const size_t channels = comps + ((has_alpha || skip_last) ? 1u : 0u);
    const size_t sample_bytes = bpc / 8u;
    if (bpp != channels * bpc) return false;

    bool little16 = false;
    if (bpc == 8u) {
        if (order != kCGBitmapByteOrderDefault &&
            !(bpp == 32u && order == kCGImageByteOrder32Big)) return false;
    } else if (order == kCGBitmapByteOrder16Little) {
        little16 = true;
    } else if (order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder16Big) {
        return false;
    }

    const size_t row_bytes = w * channels * sample_bytes;
    const size_t bpr = CGImageGetBytesPerRow(img);
    if (bpr < row_bytes || (h > 1u && bpr > (SIZE_MAX - row_bytes) / (h - 1u))) return false;
    NSData *data = provider ?: CFBridgingRelease(CGDataProviderCopyData(CGImageGetDataProvider(img)));
    if (!data || data.length < (h - 1u) * bpr + row_bytes) return false;

    const uint8_t *src = data.bytes;
    if (turn <= 1 && bpc == 8u && comps == 3u && has_alpha) {
        for (size_t y = 0; y < h; y++) memcpy(rgba + y * w * 4u, src + y * bpr, w * 4u);
        return true;
    }
    if (turn <= 1 && bpc == 8u && comps == 3u && skip_last) {
        for (size_t y = 0; y < h; y++) {
            const uint8_t *row = src + y * bpr;
            uint8_t *dst = rgba + y * w * 4u;
            size_t x = 0u;
#if defined(__ARM_NEON)
            const uint8x16_t alpha = vdupq_n_u8(255u);
            for (; x + 16u <= w; x += 16u) {
                uint8x16x4_t px = vld4q_u8(row + x * 4u);
                px.val[3] = alpha;
                vst4q_u8(dst + x * 4u, px);
            }
#endif
            for (; x < w; x++) {
                dst[4u * x] = row[4u * x];
                dst[4u * x + 1u] = row[4u * x + 1u];
                dst[4u * x + 2u] = row[4u * x + 2u];
                dst[4u * x + 3u] = 255u;
            }
        }
        return true;
    }
    if (turn <= 1 && bpc == 8u && !has_alpha && !skip_last && (comps == 3u || comps == 1u)) {
        for (size_t y = 0; y < h; y++) {
            const uint8_t *row = src + y * bpr;
            uint8_t *dst = rgba + y * w * 4u;
            size_t x = 0u;
#if defined(__ARM_NEON)
            const uint8x16_t alpha = vdupq_n_u8(255u);
            if (comps == 3u) {
                for (; x + 16u <= w; x += 16u) {
                    const uint8x16x3_t rgb = vld3q_u8(row + x * 3u);
                    const uint8x16x4_t out = {{ rgb.val[0], rgb.val[1], rgb.val[2], alpha }};
                    vst4q_u8(dst + x * 4u, out);
                }
            } else {
                for (; x + 16u <= w; x += 16u) {
                    const uint8x16_t g = vld1q_u8(row + x);
                    const uint8x16x4_t out = {{ g, g, g, alpha }};
                    vst4q_u8(dst + x * 4u, out);
                }
            }
#endif
            if (comps == 3u) {
                for (; x < w; x++) {
                    dst[4u * x] = row[3u * x];
                    dst[4u * x + 1u] = row[3u * x + 1u];
                    dst[4u * x + 2u] = row[3u * x + 2u];
                    dst[4u * x + 3u] = 255u;
                }
            } else {
                for (; x < w; x++) {
                    const uint8_t g = row[x];
                    dst[4u * x] = g;
                    dst[4u * x + 1u] = g;
                    dst[4u * x + 2u] = g;
                    dst[4u * x + 3u] = 255u;
                }
            }
        }
        return true;
    }
    // Orient in top-left pixel coordinates, before any premultiplication can erase hidden RGB.
    const bool flip_x = turn == 2 || turn == 3 || turn == 7 || turn == 8;
    const bool flip_y = turn == 3 || turn == 4 || turn == 6 || turn == 7;
    for (size_t y = 0; y < h; y++) {
        const uint8_t *row = src + y * bpr;
        const size_t b = flip_y ? h - 1 - y : y;
        for (size_t x = 0; x < w; x++) {
            const size_t a = flip_x ? w - 1 - x : x;
            uint8_t *dst = rgba + 4u * (turn >= 5 && turn <= 8 ? a * h + b : b * w + a);
            const uint8_t *p = row + x * channels * sample_bytes;
            uint8_t v[4] = { 0u, 0u, 0u, 255u };
            for (size_t c = 0; c < channels; c++) {
                if (bpc == 8u) {
                    v[c] = p[c];
                } else {
                    const uint16_t s = little16
                        ? (uint16_t)(p[2u * c] | ((uint16_t)p[2u * c + 1u] << 8))
                        : (uint16_t)(((uint16_t)p[2u * c] << 8) | p[2u * c + 1u]);
                    v[c] = (uint8_t)(((uint32_t)s * 255u + 32767u) / 65535u);
                }
            }
            dst[0] = v[0];
            dst[1] = (comps == 1u) ? v[0] : v[1];
            dst[2] = (comps == 1u) ? v[0] : v[2];
            dst[3] = has_alpha ? v[comps] : 255u;
        }
    }
    return true;
}

// For a display still, honor the tagged colour space and camera orientation.
// GLB texels are numbers in the material slot's transfer function. Preserve
// raw monochrome/RGB bytes without colour-converting or premultiplying them;
// Metal decodes sRGB once.
// Consumes img in both cases.
static uint8_t *image_pixels(CGImageRef img, uint32_t orientation, NSData *straight, bool material,
                             size_t *width, size_t *height) {
    const size_t rawW = CGImageGetWidth(img), rawH = CGImageGetHeight(img);
    const bool swap = orientation >= 5 && orientation <= 8;
    const size_t w = swap ? rawH : rawW;
    const size_t h = swap ? rawW : rawH;

    if (material && !image_dims_ok(w, h)) {
        CGImageRelease(img);
        bs_media_set_error("embedded texture dimensions out of supported range");
        return NULL;
    }
    *width = w;
    *height = h;
    uint64_t bytes_len = (uint64_t)w * (uint64_t)h * 4uLL;
    uint8_t *rgba = (uint8_t *)calloc(1u, (size_t)bytes_len);
    if (!rgba) {
        CGImageRelease(img);
        bs_media_set_error("out of memory decoding image");
        return NULL;
    }

    if (material && material_copy_raw(img, straight, rawW, rawH, orientation, rgba)) {
        CGImageRelease(img);
        return rgba;
    }
    // Drawing through a premultiplied RGBA8 context loses nearly all color at alpha 1.
    // Keep the provider's straight bytes, leaving fully transparent pixels black.
    if (!material && straight) {
        const uint8_t *pixels = straight.bytes;
        for (size_t i = 0; i < bytes_len; i += 4) {
            if (pixels[i + 3]) memcpy(rgba + i, pixels + i, 4);
        }
        CGImageRelease(img);
        return rgba;
    }

    CGColorSpaceRef src_cs = CGImageGetColorSpace(img);
    const CGColorSpaceModel model = src_cs ? CGColorSpaceGetModel(src_cs) : kCGColorSpaceModelUnknown;
    const uint32_t alpha = CGImageGetBitmapInfo(img) & kCGBitmapAlphaInfoMask;
    if (material && model == kCGColorSpaceModelMonochrome &&
        (alpha == kCGImageAlphaNone || alpha == kCGImageAlphaNoneSkipLast || alpha == kCGImageAlphaNoneSkipFirst)) {
        // Relabel and draw inside one DeviceGray space so fallback monochrome
        // layouts (e.g. non-default decode arrays or sub-byte depths) skip gamma conversion.
        CGColorSpaceRef gray = CGColorSpaceCreateDeviceGray();
        CGImageRef raw = gray ? CGImageCreateCopyWithColorSpace(img, gray) : NULL;
        CGImageRelease(img);
        CGContextRef gctx = raw ? CGBitmapContextCreate(rgba, w, h, 8, w, gray, (CGBitmapInfo)kCGImageAlphaNone) : NULL;
        CGColorSpaceRelease(gray);
        if (!gctx) {
            CGImageRelease(raw);
            free(rgba);
            bs_media_set_error("invalid embedded grayscale texture");
            return NULL;
        }
        CGContextSetBlendMode(gctx, kCGBlendModeCopy);
        CGContextConcatCTM(gctx, image_transform(orientation, rawW, rawH));
        CGContextDrawImage(gctx, CGRectMake(0.0, 0.0, rawW, rawH), raw);
        CGContextRelease(gctx);
        CGImageRelease(raw);
        for (size_t i = w * h; i-- > 0;) {
            const uint8_t g = rgba[i];
            rgba[4u * i] = g;
            rgba[4u * i + 1u] = g;
            rgba[4u * i + 2u] = g;
            rgba[4u * i + 3u] = 255u;
        }
        return rgba;
    }

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (material && model == kCGColorSpaceModelRGB) {
        CGImageRef raw = CGImageCreateCopyWithColorSpace(img, cs);
        CGImageRelease(img);
        if (!raw) {
            free(rgba);
            CGColorSpaceRelease(cs);
            bs_media_set_error("invalid embedded RGB texture");
            return NULL;
        }
        img = raw;
    }
    CGBitmapInfo bi = (CGBitmapInfo)(kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast);
    CGContextRef ctx = CGBitmapContextCreate(rgba, w, h, 8, w * 4, cs, bi);
    CGColorSpaceRelease(cs);
    if (!ctx) {
        free(rgba);
        CGImageRelease(img);
        bs_media_set_error("CGBitmapContextCreate failed");
        return NULL;
    }

    CGContextSetBlendMode(ctx, kCGBlendModeCopy);
    CGContextConcatCTM(ctx, image_transform(orientation, rawW, rawH));
    CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, rawW, rawH), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    // Unpremultiply premultiplied sRGB RGBA8 -> straight-alpha sRGB RGBA8 so `pkg/ui`'s
    // `image_fs` (`c.rgb * c.a`) renders crisp anti-aliased edges with zero dark fringing.
    uint64_t px_count = (uint64_t)w * (uint64_t)h;
    for (uint64_t p = 0uLL; p < px_count; p++) {
        uint8_t *q = rgba + p * 4uLL;
        uint8_t a = q[3];
        if (a == 0u) {
            q[0] = 0u;
            q[1] = 0u;
            q[2] = 0u;
        } else if (a < 255u) {
            q[0] = bs_unpremul_u8(q[0], a);
            q[1] = bs_unpremul_u8(q[1], a);
            q[2] = bs_unpremul_u8(q[2], a);
        }
    }
    return rgba;
}

bool bs_image_peek_embedded(const void *bytes, size_t length, size_t *w, size_t *h) {
    if (!bytes || !length || length > (size_t)INTPTR_MAX || !w || !h) return false;
    @autoreleasepool {
        CFDataRef cf = CFDataCreateWithBytesNoCopy(NULL, bytes, (CFIndex)length, kCFAllocatorNull);
        if (!cf) return false;
        CGImageSourceRef src = CGImageSourceCreateWithData(cf, NULL);
        CFRelease(cf);
        if (!src) return false;
        CFStringRef type = CGImageSourceGetType(src);
        const bool allowed = type && (CFEqual(type, CFSTR("public.png")) || CFEqual(type, CFSTR("public.jpeg")));
        bool ok = false;
        if (allowed) {
            NSDictionary *opts = @{ (NSString *)kCGImageSourceShouldCache: @NO };
            CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
            ok = image_props_dims_ok(props, w, h);
            if (props) CFRelease(props);
        }
        CFRelease(src);
        return ok;
    }
}

uint8_t *bs_image_decode_embedded(const void *bytes, size_t length, size_t *w, size_t *h) {
    if (!bytes || !length || length > (size_t)INTPTR_MAX || !w || !h) return NULL;
    @autoreleasepool {
        CFDataRef cf = CFDataCreateWithBytesNoCopy(NULL, bytes, (CFIndex)length, kCFAllocatorNull);
        if (!cf) return NULL;
        NSData *data = CFBridgingRelease(cf);
        CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL);
        if (!src) return NULL;
        CFStringRef type = CGImageSourceGetType(src);
        const bool allowed = type && (CFEqual(type, CFSTR("public.png")) || CFEqual(type, CFSTR("public.jpeg")));
        uint32_t orientation = 1;
        NSData *provider = nil;
        CGImageRef img = allowed ? image_decode(src, data, &orientation, &provider, true, BS_IMAGE_PIXELS) : NULL;
        CFRelease(src);
        return img ? image_pixels(img, 1, provider, true, w, h) : NULL;
    }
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
        if (data.length <= BS_IMAGE_FILE_BYTES) data = png_metadata_first(data, &is_rgba8);
        CGImageSourceRef src = data.length && data.length <= BS_IMAGE_FILE_BYTES
            ? CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL) : NULL;
        if (!src) { bs_err_set(err, cap, "could not read image data"); return false; }
        CFStringRef type = CGImageSourceGetType(src);
        const bool allowed = type && (CFEqual(type, CFSTR("public.png")) || CFEqual(type, CFSTR("public.jpeg")));
        uint32_t orientation = 1;
        CGImageRef img = allowed ? image_decode(src, data, &orientation, NULL, false, 33554432u) : NULL;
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
        CGContextConcatCTM(ctx, image_transform(orientation, rawW, rawH));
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
        if (data.length <= BS_IMAGE_FILE_BYTES) data = png_metadata_first(data, &is_rgba8);
        CGImageSourceRef src = data.length && data.length <= BS_IMAGE_FILE_BYTES
            ? CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL) : NULL;
        if (!src) {
            bs_media_set_error("could not read image data");
            return 0uLL;
        }
        uint32_t orientation = 1;
        NSData *straight = nil;
        CGImageRef img = image_decode(src, data, &orientation, is_rgba8 ? &straight : NULL, false, BS_IMAGE_PIXELS);
        CFRelease(src);
        if (!img) return 0uLL;

        size_t w, h;
        uint8_t *rgba = image_pixels(img, orientation, straight, raw_rgb, &w, &h);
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
