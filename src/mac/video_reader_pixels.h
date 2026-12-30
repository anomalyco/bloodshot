// Pixel-buffer conversion, readback, rotation-session setup, and deep-canvas binding
// helpers for video_reader_mac.m.
// Included only by video_reader_mac.m so src/package.blood stays untouched.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#pragma once

#import "video_reader_internal.h"
#import "canvas_internal.h"
#import "../vendor/ui/mac/ui_abi.h"

#include <string.h>

#pragma GCC visibility push(hidden)

// Pack a full-range 8-bit bi-planar 4:4:4 H.264 GBR buffer (plane 0: Y=G, plane 1: Cb=B, Cr=R)
// into a pooled IOSurface-backed 32BGRA buffer with zero color-matrix conversion.
static inline CVPixelBufferRef video_gbr_to_bgra(BsVideoReader *r, CVPixelBufferRef src) {
    size_t w = r->width, h = r->height;
    if (CVPixelBufferGetPixelFormatType(src) != kCVPixelFormatType_444YpCbCr8BiPlanarFullRange ||
        CVPixelBufferGetPlaneCount(src) != 2 ||
        CVPixelBufferGetWidth(src) != w || CVPixelBufferGetHeight(src) != h ||
        CVPixelBufferGetWidthOfPlane(src, 0) != w || CVPixelBufferGetHeightOfPlane(src, 0) != h ||
        CVPixelBufferGetWidthOfPlane(src, 1) != w || CVPixelBufferGetHeightOfPlane(src, 1) != h)
        return NULL;
    CVPixelBufferRef dst = NULL;
    os_unfair_lock_lock(&r->gbr_lock);
    CVReturn created = CVPixelBufferPoolCreatePixelBuffer(NULL, r->gbr_pool, &dst);
    os_unfair_lock_unlock(&r->gbr_lock);
    if (created != kCVReturnSuccess || !dst) return NULL;
    if (CVPixelBufferLockBaseAddress(src, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        CVPixelBufferRelease(dst);
        return NULL;
    }
    if (CVPixelBufferLockBaseAddress(dst, 0) != kCVReturnSuccess) {
        CVPixelBufferUnlockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
        CVPixelBufferRelease(dst);
        return NULL;
    }
    const uint8_t *g_base = CVPixelBufferGetBaseAddressOfPlane(src, 0);
    const uint8_t *br_base = CVPixelBufferGetBaseAddressOfPlane(src, 1);
    uint8_t *d_base = CVPixelBufferGetBaseAddress(dst);
    size_t g_stride = CVPixelBufferGetBytesPerRowOfPlane(src, 0);
    size_t br_stride = CVPixelBufferGetBytesPerRowOfPlane(src, 1);
    size_t d_stride = CVPixelBufferGetBytesPerRow(dst);
    bool ok = g_base && br_base && d_base && g_stride >= w && br_stride >= w * 2 && d_stride >= w * 4;
    if (ok) {
        for (size_t y = 0; y < h; ++y) {
            const uint8_t *g = g_base + y * g_stride;
            const uint8_t *br = br_base + y * br_stride;
            uint8_t *d = d_base + y * d_stride;
            for (size_t x = 0; x < w; ++x) {
                d[x * 4 + 0] = br[x * 2 + 0];
                d[x * 4 + 1] = g[x];
                d[x * 4 + 2] = br[x * 2 + 1];
                d[x * 4 + 3] = 255;
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(dst, 0);
    CVPixelBufferUnlockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
    if (!ok) {
        CVPixelBufferRelease(dst);
        return NULL;
    }
    return dst;
}

static inline bool copy_bgra(BsVideoReader *r, CVPixelBufferRef pixels, uint8_t *out) {
    size_t row = (size_t)r->width * 4, stride = CVPixelBufferGetBytesPerRow(pixels);
    if (CVPixelBufferGetPixelFormatType(pixels) != kCVPixelFormatType_32BGRA || stride < row ||
        CVPixelBufferGetWidth(pixels) != r->width || CVPixelBufferGetHeight(pixels) != r->height)
        return bs_video_fail("unexpected video pixel format or dimensions");
    if (CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess)
        return bs_video_fail("could not lock decoded video pixels");
    const uint8_t *src = CVPixelBufferGetBaseAddress(pixels);
    if (src && stride == row) memcpy(out, src, row * r->height);
    else if (src) {
        for (size_t y = 0; y < r->height; ++y) {
            memcpy(out + y * row, src + y * stride, row);
        }
    }
    CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    return src || bs_video_fail("decoded video has no pixels");
}

// Only a non-identity oriented bind gets a session. One new buffer can replace any of
// a full set of live external slots. The pool allocates on demand, never up front.
static inline bool video_rotation_open(BsVideoReader *r) {
    VTPixelRotationSessionRef session = NULL;
    OSStatus status = VTPixelRotationSessionCreate(NULL, &session);
    if (status) return bs_video_status("could not create video rotation session", status);
    const CFStringRef turns[] = { kVTRotation_0, kVTRotation_CW90, kVTRotation_180, kVTRotation_CCW90 };
    status = VTSessionSetProperty(session, kVTPixelRotationPropertyKey_Rotation, turns[r->orientation & 3u]);
    if (!status && (r->orientation & BS_VIDEO_MIRROR))
        status = VTSessionSetProperty(session, kVTPixelRotationPropertyKey_FlipHorizontalOrientation, kCFBooleanTrue);
    if (status) {
        CFRelease(session);
        return bs_video_status("could not configure video rotation or reflection", status);
    }
    OSType fmt = r->decode_format == kCVPixelFormatType_64RGBALE ? kCVPixelFormatType_64RGBALE : kCVPixelFormatType_32BGRA;
    NSDictionary *attrs = @{
        (NSString *)kCVPixelBufferPixelFormatTypeKey: @(fmt),
        (NSString *)kCVPixelBufferWidthKey: @(r->display_width),
        (NSString *)kCVPixelBufferHeightKey: @(r->display_height),
        (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
    };
    CVReturn result = CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)attrs, &r->pool);
    if (result) {
        CFRelease(session);
        return bs_video_status("could not create oriented video buffer pool", result);
    }
    r->pool_limits = @{ (NSString *)kCVPixelBufferPoolAllocationThresholdKey: @(UI_MAX_EXTERNAL + 1u) };
    r->rotation = session;
    return true;
}

static inline bool video_bind_deep(BsVideoReader *r, CVPixelBufferRef pixels, uint32_t index, uint32_t orientation,
                                   uint32_t flags, uint64_t ui_host, uint64_t target_4x, uint64_t slot) {
    if (!slot || slot > UI_MAX_EXTERNAL)
        return bs_video_fail("could not bind video IOSurface to Metal image slot");
    uint32_t lin_flags = 0;
    if (r->has_alpha) lin_flags |= BS_FILM_VIDEO_ALPHA;
    if (flags & UI_EXT_PREMULTIPLIED) lin_flags |= BS_FILM_VIDEO_PREMUL;
    CFTypeRef tf = CVBufferCopyAttachment(pixels, kCVImageBufferTransferFunctionKey, NULL);
    CFTypeRef fmt_tf = (!tf && r->format)
        ? CMFormatDescriptionGetExtension(r->format, kCMFormatDescriptionExtension_TransferFunction) : NULL;
    bool linear = tf ? CFEqual(tf, kCVImageBufferTransferFunction_Linear) : r->linear_transfer;
    bool bt709 = tf ? CFEqual(tf, kCVImageBufferTransferFunction_ITU_R_709_2)
                    : (fmt_tf && CFEqual(fmt_tf, kCMFormatDescriptionTransferFunction_ITU_R_709_2));
    if (tf) CFRelease(tf);
    if (linear) lin_flags |= BS_FILM_VIDEO_LINEAR;
    else if (bt709) lin_flags |= BS_FILM_VIDEO_BT709;
    const bool hit = r->deep_cur < BS_VIDEO_DEEP_RING && r->deep_ring[r->deep_cur] &&
        r->deep_index == index && r->deep_orientation == orientation && r->deep_flags == lin_flags;
    id<MTLTexture> tex = hit ? r->deep_ring[r->deep_cur] : nil;
    if (!tex) {
        char err[BS_ERR_CAP] = {0};
        tex = bs_film_video_linearize(pixels, lin_flags, r->deep_ring, BS_VIDEO_DEEP_RING,
                                      &r->deep_next, err, sizeof(err));
        if (!tex) {
            r->deep_cur = BS_VIDEO_DEEP_RING;
            return bs_video_fail(err[0] ? err : "failed linearizing deep video frame");
        }
        r->deep_cur = (r->deep_next + BS_VIDEO_DEEP_RING - 1u) % BS_VIDEO_DEEP_RING;
        r->deep_index = index;
        r->deep_orientation = orientation;
        r->deep_flags = lin_flags;
    }
    bool bound = target_4x
        ? bs_canvas_4x_bind_texture(target_4x, slot, tex, UI_EXT_PREMULTIPLIED)
        : blood_mac_set_external_texture(ui_host, slot, ExternalSource_MetalTexture,
                                         (uintptr_t)(__bridge void *)tex, UI_EXT_PREMULTIPLIED);
    if (!bound) return bs_video_fail("could not bind video IOSurface to Metal image slot");
    bs_film_video_set_bound((uint32_t)slot, tex);
    return true;
}

#pragma GCC visibility pop
