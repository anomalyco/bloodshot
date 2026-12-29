// Native ImageIO decoder for all-intra PNG-in-MOV ('png ') video samples.
// Included only by video_reader_mac.m so src/package.blood stays untouched.
// Preserves raw 8/16-bit straight-alpha samples with no color-space or gamma shift.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#pragma once

#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include <dispatch/dispatch.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian 64RGBALE/32BGRA layout");

#define BS_VIDEO_PNG_MAX_SAMPLE_BYTES (512u * 1024u * 1024u)

typedef struct {
    uint8_t bit_depth;
    uint8_t color_type;
    bool has_trns;
} BsPngHeader;

static uint32_t bs_png_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

// Standard IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320) used by PNG chunks.
// ImageIO silently accepts mid-stream IDAT bit flips and bad IDAT CRCs, so we verify
// critical chunks and tRNS ourselves before handing samples to ImageIO.
static uint32_t bs_png_crc32(const uint8_t *p, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
#ifdef __ARM_FEATURE_CRC32
    while (len >= 8u) {
        uint64_t word = 0;
        memcpy(&word, p, 8u);
        crc = __builtin_arm_crc32d(crc, word);
        p += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        crc = __builtin_arm_crc32b(crc, *p++);
        --len;
    }
#else
    static uint32_t table[256];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
    });
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
#endif
    return ~crc;
}

static bool bs_png_valid_format(uint8_t color_type, uint8_t bit_depth) {
    switch (color_type) {
    case 0: return bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8 || bit_depth == 16;
    case 3: return bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8;
    case 2:
    case 4:
    case 6: return bit_depth == 8 || bit_depth == 16;
    default: return false;
    }
}

// Borrow contiguous CMBlockBuffer bytes (valid while `sample` stays alive) or copy
// non-contiguous storage into an owned NSMutableData.
static NSData *bs_png_sample_data(CMSampleBufferRef sample) {
    CMBlockBufferRef bb = sample ? CMSampleBufferGetDataBuffer(sample) : NULL;
    if (!bb) {
        bs_video_fail("PNG video sample has no data buffer");
        return nil;
    }
    const size_t total = CMBlockBufferGetDataLength(bb);
    if (total < 45u || total > BS_VIDEO_PNG_MAX_SAMPLE_BYTES) {
        bs_video_fail("PNG video sample size out of range");
        return nil;
    }
    size_t avail = 0;
    char *ptr = NULL;
    if (CMBlockBufferIsRangeContiguous(bb, 0, total) &&
        CMBlockBufferGetDataPointer(bb, 0, &avail, NULL, &ptr) == kCMBlockBufferNoErr &&
        ptr && avail == total) {
        return [NSData dataWithBytesNoCopy:ptr length:total freeWhenDone:NO];
    }
    NSMutableData *copy = [NSMutableData dataWithLength:total];
    if (!copy || CMBlockBufferCopyDataBytes(bb, 0, total, copy.mutableBytes) != kCMBlockBufferNoErr) {
        bs_video_fail("could not read PNG video sample bytes");
        return nil;
    }
    return copy;
}

static bool bs_png_parse(const uint8_t *p, size_t len, uint32_t want_w, uint32_t want_h,
                         bool check_crc, BsPngHeader *out) {
    static const uint8_t sig[8] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' };
    static const uint8_t iend[12] = { 0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82 };
    if (!p || len < 45u || memcmp(p, sig, sizeof(sig)) != 0)
        return bs_video_fail("invalid PNG video sample signature");
    if (bs_png_be32(p + 8u) != 13u || memcmp(p + 12u, "IHDR", 4) != 0)
        return bs_video_fail("invalid PNG video sample IHDR");
    const uint32_t w = bs_png_be32(p + 16u), h = bs_png_be32(p + 20u);
    if (w != want_w || h != want_h)
        return bs_video_fail("PNG video sample dimensions do not match track");
    const uint8_t depth = p[24], ctype = p[25];
    if (!bs_png_valid_format(ctype, depth) || p[26] != 0u || p[27] != 0u || p[28] > 1u)
        return bs_video_fail("unsupported PNG video sample header");

    bool saw_idat = false, saw_iend = false, saw_trns = false;
    size_t idat_bytes = 0;
    for (size_t pos = 8u; pos < len;) {
        if (len - pos < 12u) return bs_video_fail("truncated PNG video sample");
        const uint32_t clen = bs_png_be32(p + pos);
        if (clen > 0x7FFFFFFFu || (size_t)clen > len - pos - 12u)
            return bs_video_fail("truncated PNG video sample");
        const uint8_t *type = p + pos + 4u;
        if (memcmp(type, "acTL", 4) == 0)
            return bs_video_fail("animated PNG is not supported in video tracks");
        const bool is_trns = memcmp(type, "tRNS", 4) == 0;
        const bool critical = (type[0] & 0x20u) == 0u;
        if (pos == 8u || (check_crc && (critical || is_trns))) {
            const uint32_t want_crc = bs_png_be32(p + pos + 8u + (size_t)clen);
            if (bs_png_crc32(type, 4u + (size_t)clen) != want_crc)
                return bs_video_fail("corrupt PNG video sample (CRC mismatch)");
        }
        if (is_trns && !saw_idat) saw_trns = true;
        if (memcmp(type, "IDAT", 4) == 0) {
            saw_idat = true;
            idat_bytes += (size_t)clen;
        } else if (memcmp(type, "IEND", 4) == 0) {
            if (clen != 0u || pos + 12u != len || memcmp(p + pos, iend, sizeof(iend)) != 0)
                return bs_video_fail("invalid or incomplete PNG video sample");
            saw_iend = true;
            break;
        }
        pos += 12u + (size_t)clen;
    }
    if (!saw_idat || idat_bytes == 0u || !saw_iend)
        return bs_video_fail("invalid or incomplete PNG video sample");
    *out = (BsPngHeader){ .bit_depth = depth, .color_type = ctype, .has_trns = saw_trns };
    return true;
}

bool bs_video_png_probe(CMSampleBufferRef sample, uint32_t width, uint32_t height,
                        bool *out_deep, bool *out_alpha) {
    NSData *data = bs_png_sample_data(sample);
    if (!data) return false;
    BsPngHeader hdr = {0};
    if (!bs_png_parse(data.bytes, data.length, width, height, false, &hdr)) return false;
    *out_deep = (hdr.bit_depth == 16u);
    *out_alpha = (hdr.color_type == 4u || hdr.color_type == 6u || hdr.has_trns);
    return true;
}

static CVPixelBufferRef bs_png_acquire_buffer(BsVideoReader *r, OSType fmt) {
    if (!r->png_pool) {
        NSDictionary *attrs = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey: @(fmt),
            (NSString *)kCVPixelBufferWidthKey: @(r->width),
            (NSString *)kCVPixelBufferHeightKey: @(r->height),
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
        };
        CVReturn st = CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)attrs, &r->png_pool);
        if (st != kCVReturnSuccess) {
            bs_video_status("could not create PNG video buffer pool", st);
            return NULL;
        }
    }
    CVPixelBufferRef dst = NULL;
    CVReturn st = CVPixelBufferPoolCreatePixelBuffer(NULL, r->png_pool, &dst);
    if (st != kCVReturnSuccess || !dst) {
        bs_video_status("could not acquire PNG video buffer", st ? st : kCVReturnAllocationFailed);
        return NULL;
    }
    return dst;
}

static uint16_t bs_png_read_u16(const uint8_t *p, bool little) {
    return little ? (uint16_t)(p[0] | ((uint16_t)p[1] << 8))
                  : (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

// Copies raw encoded monochrome or RGB samples from ImageIO's provider with no
// color-space conversion and no premultiplication. Returns false for indexed,
// sub-byte, or unexpanded tRNS layouts handled by bs_png_draw_fallback.
static bool bs_png_copy_raw(CGImageRef img, CFDataRef raw, const BsPngHeader *hdr,
                            size_t w, size_t h, OSType dst_fmt, uint8_t *d_base, size_t d_stride) {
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
    if (hdr->has_trns && !has_alpha) return false;

    const size_t comps = (model == kCGColorSpaceModelMonochrome) ? 1u : 3u;
    const size_t channels = comps + ((has_alpha || skip_last) ? 1u : 0u);
    const size_t sbytes = bpc / 8u;
    if (bpp != channels * bpc) return false;

    bool little16 = false;
    if (bpc == 8u) {
        if (order != kCGBitmapByteOrderDefault && !(bpp == 32u && order == kCGImageByteOrder32Big))
            return false;
    } else if (order == kCGBitmapByteOrder16Little) {
        little16 = true;
    } else if (order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder16Big) {
        return false;
    }

    const size_t row_bytes = w * channels * sbytes;
    const size_t bpr = CGImageGetBytesPerRow(img);
    if (bpr < row_bytes || (h > 1u && bpr > (SIZE_MAX - row_bytes) / (h - 1u))) return false;
    if ((size_t)CFDataGetLength(raw) < (h - 1u) * bpr + row_bytes) return false;
    const uint8_t *src = CFDataGetBytePtr(raw);
    if (!src) return false;

    const bool deep = (dst_fmt == kCVPixelFormatType_64RGBALE);
    if (deep && bpc == 16u && little16 && comps == 3u && channels == 4u && has_alpha) {
        for (size_t y = 0; y < h; ++y) memcpy(d_base + y * d_stride, src + y * bpr, w * 8u);
        return true;
    }
    if (deep && bpc == 16u && little16 && comps == 3u && channels == 3u) {
        for (size_t y = 0; y < h; ++y) {
            const uint8_t *s = src + y * bpr;
            uint8_t *d = d_base + y * d_stride;
            for (size_t x = 0; x < w; ++x) {
                memcpy(d + x * 8u, s + x * 6u, 6u);
                d[x * 8u + 6u] = 0xFFu;
                d[x * 8u + 7u] = 0xFFu;
            }
        }
        return true;
    }
    if (!deep && bpc == 16u && little16 && comps == 3u && channels == 3u) {
        for (size_t y = 0; y < h; ++y) {
            const uint8_t *s = src + y * bpr;
            uint8_t *d = d_base + y * d_stride;
            for (size_t x = 0; x < w; ++x) {
                const uint8_t *p = s + x * 6u;
                d[x * 4u + 0u] = (uint8_t)(((uint32_t)bs_png_read_u16(p + 4u, true) + 128u) / 257u);
                d[x * 4u + 1u] = (uint8_t)(((uint32_t)bs_png_read_u16(p + 2u, true) + 128u) / 257u);
                d[x * 4u + 2u] = (uint8_t)(((uint32_t)bs_png_read_u16(p + 0u, true) + 128u) / 257u);
                d[x * 4u + 3u] = 255u;
            }
        }
        return true;
    }

    const size_t px_bytes = channels * sbytes;
    for (size_t y = 0; y < h; ++y) {
        const uint8_t *row = src + y * bpr;
        uint8_t *d = d_base + y * d_stride;
        for (size_t x = 0; x < w; ++x) {
            const uint8_t *p = row + x * px_bytes;
            if (deep) {
                uint16_t v[4] = { 0u, 0u, 0u, 0xFFFFu };
                for (size_t c = 0; c < channels; ++c)
                    v[c] = (bpc == 8u) ? (uint16_t)((uint16_t)p[c] * 257u) : bs_png_read_u16(p + 2u * c, little16);
                uint16_t out[4] = { v[0], comps == 1u ? v[0] : v[1], comps == 1u ? v[0] : v[2],
                                    has_alpha ? v[comps] : 0xFFFFu };
                memcpy(d + x * 8u, out, sizeof(out));
            } else {
                uint8_t v[4] = { 0u, 0u, 0u, 255u };
                for (size_t c = 0; c < channels; ++c)
                    v[c] = (bpc == 8u) ? p[c] : (uint8_t)(((uint32_t)bs_png_read_u16(p + 2u * c, little16) + 128u) / 257u);
                d[x * 4u + 0u] = comps == 1u ? v[0] : v[2];
                d[x * 4u + 1u] = comps == 1u ? v[0] : v[1];
                d[x * 4u + 2u] = v[0];
                d[x * 4u + 3u] = has_alpha ? v[comps] : 255u;
            }
        }
    }
    return true;
}

// Fallback for indexed (palette), sub-byte grayscale, or unexpanded tRNS PNGs.
static bool bs_png_draw_fallback(CGImageRef img, size_t w, size_t h, OSType dst_fmt,
                                 bool want_alpha, uint8_t *d_base, size_t d_stride) {
    if (dst_fmt != kCVPixelFormatType_32BGRA) return false;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) return false;
    const CGBitmapInfo bi = (CGBitmapInfo)(kCGBitmapByteOrder32Little |
        (want_alpha ? kCGImageAlphaPremultipliedFirst : kCGImageAlphaNoneSkipFirst));
    CGContextRef ctx = CGBitmapContextCreate(d_base, w, h, 8u, d_stride, cs, bi);
    CGColorSpaceRelease(cs);
    if (!ctx) return false;
    CGContextSetBlendMode(ctx, kCGBlendModeCopy);
    CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, (CGFloat)w, (CGFloat)h), img);
    CGContextRelease(ctx);
    for (size_t y = 0; y < h; ++y) {
        uint8_t *d = d_base + y * d_stride;
        for (size_t x = 0; x < w; ++x) {
            uint8_t *px = d + x * 4u;
            if (!want_alpha) { px[3] = 255u; continue; }
            const uint32_t a = px[3];
            if (a > 0u && a < 255u) {
                for (size_t c = 0; c < 3u; ++c) {
                    const uint32_t u = ((uint32_t)px[c] * 255u + a / 2u) / a;
                    px[c] = (uint8_t)(u > 255u ? 255u : u);
                }
            }
        }
    }
    return true;
}

static CVPixelBufferRef bs_video_png_decode(BsVideoReader *r, CMSampleBufferRef sample) {
    NSData *data = bs_png_sample_data(sample);
    if (!data) return NULL;
    BsPngHeader hdr = {0};
    if (!bs_png_parse(data.bytes, data.length, r->width, r->height, true, &hdr)) return NULL;

    NSDictionary *src_opts = @{ (NSString *)kCGImageSourceTypeIdentifierHint: @"public.png" };
    CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)data,
                                                       (__bridge CFDictionaryRef)src_opts);
    NSString *type = src ? (__bridge NSString *)CGImageSourceGetType(src) : nil;
    if (!src || ![type isEqualToString:@"public.png"] ||
        CGImageSourceGetStatus(src) != kCGImageStatusComplete || CGImageSourceGetCount(src) != 1u) {
        if (src) CFRelease(src);
        { bs_video_fail("invalid or incomplete PNG video sample"); return NULL; }
    }
    NSDictionary *img_opts = @{ (NSString *)kCGImageSourceShouldCacheImmediately: @YES };
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, (__bridge CFDictionaryRef)img_opts);
    const size_t w = r->width, h = r->height;
    if (!img || CGImageGetWidth(img) != w || CGImageGetHeight(img) != h ||
        CGImageSourceGetStatusAtIndex(src, 0) != kCGImageStatusComplete) {
        CGImageRelease(img);
        CFRelease(src);
        { bs_video_fail("failed to decode PNG video sample"); return NULL; }
    }
    CFDataRef raw = CGDataProviderCopyData(CGImageGetDataProvider(img));
    if (!raw) {
        CGImageRelease(img);
        CFRelease(src);
        { bs_video_fail("invalid PNG video sample pixel data"); return NULL; }
    }

    const OSType fmt = r->decode_format == kCVPixelFormatType_64RGBALE
        ? kCVPixelFormatType_64RGBALE : kCVPixelFormatType_32BGRA;
    CVPixelBufferRef dst = bs_png_acquire_buffer(r, fmt);
    if (!dst) {
        CFRelease(raw);
        CGImageRelease(img);
        CFRelease(src);
        return NULL;
    }
    if (CVPixelBufferLockBaseAddress(dst, 0) != kCVReturnSuccess) {
        CVPixelBufferRelease(dst);
        CFRelease(raw);
        CGImageRelease(img);
        CFRelease(src);
        { bs_video_fail("could not lock PNG video buffer"); return NULL; }
    }
    uint8_t *d_base = CVPixelBufferGetBaseAddress(dst);
    const size_t d_stride = CVPixelBufferGetBytesPerRow(dst);
    const size_t min_row = w * (fmt == kCVPixelFormatType_64RGBALE ? 8u : 4u);
    const bool ok = d_base && d_stride >= min_row &&
        (bs_png_copy_raw(img, raw, &hdr, w, h, fmt, d_base, d_stride) ||
         bs_png_draw_fallback(img, w, h, fmt, r->has_alpha, d_base, d_stride));
    CVPixelBufferUnlockBaseAddress(dst, 0);
    CFRelease(raw);
    CGImageRelease(img);
    CFRelease(src);
    if (!ok) {
        CVPixelBufferRelease(dst);
        { bs_video_fail("unsupported or corrupt PNG video pixel layout"); return NULL; }
    }
    if (r->has_alpha) {
        CVBufferSetAttachment(dst, kCVImageBufferAlphaChannelModeKey,
                              kCVImageBufferAlphaChannelMode_StraightAlpha,
                              kCVAttachmentMode_ShouldPropagate);
    }
    return dst;
}

#pragma GCC visibility pop
