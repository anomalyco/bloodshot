// ImageIO still validation, PNG metadata reordering, EXIF orientation, and straight-alpha RGBA8
// pixel decoding (including raw material textures and embedded GLB PNG/JPEG buffer views).
//
// Shared with image_mac.m via image_internal.h; failures are reported through
// `bloodshot_media_last_error` (media_shared.h).
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "image_internal.h"
#import "media_shared.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// ImageIO stops reading PNG metadata at IDAT. Some writers put eXIf between
// IDAT and IEND. Move just that chunk (including its CRC) in memory for ImageIO.
NSData *bs_image_png_metadata_first(NSData *data, bool *is_rgba8) {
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
CGAffineTransform bs_image_transform(uint32_t orientation, CGFloat w, CGFloat h) {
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

CGImageRef bs_image_decode(CGImageSourceRef src, NSData *data, uint32_t *orientation,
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
static bool material_copy_raw(CGImageRef img, NSData *provider, size_t w, size_t h, uint8_t *rgba) {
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
    if (bpc == 8u && comps == 3u && has_alpha) {
        for (size_t y = 0; y < h; y++) memcpy(rgba + y * w * 4u, src + y * bpr, w * 4u);
        return true;
    }
    if (bpc == 8u && comps == 3u && skip_last) {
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
    if (bpc == 8u && !has_alpha && !skip_last && (comps == 3u || comps == 1u)) {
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
    for (size_t y = 0; y < h; y++) {
        const uint8_t *row = src + y * bpr;
        uint8_t *dst = rgba + y * w * 4u;
        for (size_t x = 0; x < w; x++) {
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
            dst += 4u;
        }
    }
    return true;
}

// For a display still, honor the tagged colour space and camera orientation.
// GLB texels are numbers in the material slot's transfer function. Preserve
// raw monochrome/RGB bytes without colour-converting or premultiplying them;
// Metal decodes sRGB once.
// Consumes img in both cases.
uint8_t *bs_image_pixels(CGImageRef img, uint32_t orientation, NSData *straight, bool material,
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

    if (material && orientation <= 1 && material_copy_raw(img, straight, w, h, rgba)) {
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
        CGContextConcatCTM(gctx, bs_image_transform(orientation, rawW, rawH));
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
    CGContextConcatCTM(ctx, bs_image_transform(orientation, rawW, rawH));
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
        CGImageRef img = allowed ? bs_image_decode(src, data, &orientation, &provider, true, BS_IMAGE_PIXELS) : NULL;
        CFRelease(src);
        return img ? bs_image_pixels(img, 1, provider, true, w, h) : NULL;
    }
}

#pragma GCC visibility pop
