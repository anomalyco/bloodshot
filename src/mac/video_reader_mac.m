// File video for bloodshot. AVSampleCursor indexes timing and file ranges once, without
// reading the bitstream. VideoToolbox consumes compressed samples in decode order; only the
// presentation index decides which CVPixelBuffer to return. Metal receives the original
// IOSurface unless an oriented plate needs a pooled VideoToolbox rotation.
#import "video_reader_internal.h"
#import "video_reader_png.h"
#import <IOSurface/IOSurface.h>

#import "media_shared.h"
#import "canvas_internal.h"
#import "../vendor/ui/mac/ui_abi.h"

#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

#pragma GCC visibility push(hidden)

@implementation BsVideoReader
- (void)dealloc {
    if (decoder) {
        VTDecompressionSessionInvalidate(decoder);
        CFRelease(decoder);
    }
    for (uint32_t i = 0; i < used; ++i) {
        CVPixelBufferRelease(images[i].pixels);
    }
    CVPixelBufferRelease(rotated);
    CVPixelBufferPoolRelease(pool);
    CVPixelBufferPoolRelease(gbr_pool);
    CVPixelBufferPoolRelease(png_pool);
    for (uint32_t i = 0; i < BS_VIDEO_DEEP_RING; ++i) deep_ring[i] = nil;
    if (rotation) {
        VTPixelRotationSessionInvalidate(rotation);
        CFRelease(rotation);
    }
    if (format) CFRelease(format);
    free(frames);
}
@end

// One reverse ring per player, including its child scenes. A generation-checked
// handle owns every slot. Forward layers do not eject a reversing plate.
#define BS_BACK_SLOTS 32u
#define BS_BACK_BYTES (256u * 1024u * 1024u)
typedef struct {
    uint64_t handle;
    uint32_t forward, slots;
    BsVideoImage saved[BS_BACK_SLOTS];
} BsVideoBackstep;

static thread_local BsVideoBackstep *g_back;
static thread_local bool g_allow_back;

static void video_back_clear(BsVideoBackstep *b) {
    for (uint32_t i = 0; i < b->slots; ++i) {
        CVPixelBufferRelease(b->saved[i].pixels);
    }
    *b = (BsVideoBackstep){0};
}

static void video_forget(uint64_t handle) {
    if (g_back && g_back->handle == handle) video_back_clear(g_back);
}

BLOODSHOT_EXPORT void bloodshot_video_preview_cache(uint32_t enabled) {
    if (g_back) {
        video_back_clear(g_back);
        free(g_back);
        g_back = NULL;
    }
    g_allow_back = enabled != 0;
}

// Charge padding and the entire backing allocation, rounded up to a VM page. Never
// retain a surface we cannot price, even if its visible rectangle would fit.
static size_t video_surface_bytes(CVPixelBufferRef pixels) {
    IOSurfaceRef surface = CVPixelBufferGetIOSurface(pixels);
    size_t stride = CVPixelBufferGetBytesPerRow(pixels), height = CVPixelBufferGetHeight(pixels);
    size_t bpp = CVPixelBufferGetPixelFormatType(pixels) == kCVPixelFormatType_64RGBALE ? 8u : 4u;
    if (!surface || !height || !stride || stride > BS_BACK_BYTES / height ||
        CVPixelBufferGetWidth(pixels) > stride / bpp) return SIZE_MAX;
    size_t bytes = IOSurfaceGetAllocSize(surface);
    if (!bytes) return SIZE_MAX;
    bytes = MAX(bytes, MAX(stride * height, CVPixelBufferGetDataSize(pixels)));
    size_t page = (size_t)getpagesize();
    return bytes > BS_BACK_BYTES ? SIZE_MAX : (bytes + page - 1) / page * page;
}

// Partition before submission. VT workers only touch their own stable slot and must
// check its allowance before retaining, even if the decoder changes row alignment.
static BsVideoImage *video_back_slot(BsVideoBackstep *b, uint32_t index, int64_t pts) {
    BsVideoImage *slot = &b->saved[index % b->slots];
    if (slot->pixels && slot->pts == pts) return NULL;
    CVPixelBufferRelease(slot->pixels);
    *slot = (BsVideoImage){ .pts = pts, .allowance = BS_BACK_BYTES / b->slots };
    return slot;
}

static BsVideoBackstep *video_back_step(BsVideoReader *r, uint64_t handle, uint32_t index) {
    if (!g_allow_back || !r->has_inter || r->last == UINT32_MAX) return NULL;
    uint32_t prev = r->last, distance = index < prev ? prev - index : index - prev;
    if (distance > 4) {
        video_forget(handle);
        return NULL;
    }
    BsVideoBackstep *b = g_back;
    if (!b || b->handle != handle) {
        if (index >= prev) return NULL;
        if (!b) g_back = b = calloc(1, sizeof(*b));
        if (!b) return NULL;
        video_back_clear(b);
        b->handle = handle;
    } else if (index > prev && ++b->forward >= 6) {
        video_back_clear(b);
        return NULL;
    }
    if (index < prev) b->forward = 0;
    // Save the picture just viewed, even across a sync boundary. A ring hit is
    // already saved and need not be present in the decoder's forward window.
    for (uint32_t i = 0; index != prev && i < r->used; ++i) {
        BsVideoImage image = r->images[i];
        if (image.pts != r->frames[prev].pts || !image.pixels) continue;
        size_t cost = video_surface_bytes(image.pixels);
        if (cost > BS_BACK_BYTES / 2) break; // need at least a pair to alternate
        if (!b->slots) b->slots = (uint32_t)MIN(BS_BACK_SLOTS, BS_BACK_BYTES / cost);
        if (cost <= BS_BACK_BYTES / b->slots) {
            BsVideoImage *slot = video_back_slot(b, prev, image.pts);
            if (slot) slot->pixels = CVPixelBufferRetain(image.pixels);
        }
        break;
    }
    return b->slots ? b : NULL;
}

// Pack a full-range 8-bit bi-planar 4:4:4 H.264 GBR buffer (plane 0: Y=G, plane 1: Cb=B, Cr=R)
// into a pooled IOSurface-backed 32BGRA buffer with zero color-matrix conversion.
static CVPixelBufferRef video_gbr_to_bgra(BsVideoReader *r, CVPixelBufferRef src) {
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

// VT can complete in any order. Each submitted picture owns one slot until the batch drains;
// reference-only preroll has no slot. No callbacks outlive a frame request.
static void video_output(void *context, void *picture, OSStatus status, VTDecodeInfoFlags flags,
                         CVImageBufferRef pixels, CMTime pts, CMTime duration) {
    (void)duration;
    BsVideoReader *r = (__bridge BsVideoReader *)context;
    BsVideoImage *image = picture;
    // After a jump to an HEVC CRA, VT can discard leading pictures from the previous
    // GOP. Only ignore that notification for preroll we explicitly did not request.
    if (!image && (flags & kVTDecodeInfo_SkippedLeadingFrameDropped) &&
        status == kVTVideoDecoderReferenceMissingErr) return;
    if (status || (image && (!pixels || (flags & kVTDecodeInfo_FrameDropped) ||
                             !CMTIME_IS_NUMERIC(pts) || pts.value != image->pts))) {
        atomic_store(&r->decode_error, status ? status : kVTVideoDecoderBadDataErr);
    } else if (image) {
        CVPixelBufferRef converted = NULL;
        if (r->gbr_444) {
            converted = video_gbr_to_bgra(r, pixels);
            if (!converted) {
                atomic_store(&r->decode_error, kVTVideoDecoderBadDataErr);
                return;
            }
            pixels = converted;
        }
        if (!image->allowance || video_surface_bytes(pixels) <= image->allowance) {
            image->pixels = CVPixelBufferRetain(pixels);
        }
        CVPixelBufferRelease(converted);
    }
}

static uint32_t frame_at(BsVideoReader *r, uint64_t t_ns) {
    uint32_t lo = 0, hi = r->count;
    while (hi - lo > 1) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (r->frames[mid].start_ns <= t_ns) lo = mid;
        else hi = mid;
    }
    return lo;
}

// The request retains its movable cursor. Adjacent reads advance it by one; a discontinuity
// costs one cursor jump and at most the necessary preroll from the indexed sync sample.
static bool video_submit(BsVideoReader *r, uint32_t decode, int64_t wanted, BsVideoImage *image) {
    AVSampleCursor *cursor = r->request.startCursor;
    int64_t step = (int64_t)decode - r->position;
    if (step && [cursor stepInDecodeOrderByCount:step] != step)
        return bs_video_fail("video seek failed");
    r->position = decode;
    int64_t pts = cursor.presentationTimeStamp.value;
    VTDecodeFrameFlags flags = kVTDecodeFrame_EnableAsynchronousDecompression;
    if (!image && pts < wanted) {
        // Only a sample explicitly marked droppable can be left out of preroll.
        if (cursor.currentSampleSyncInfo.sampleIsDroppable) return true;
        flags |= kVTDecodeFrame_DoNotOutputFrame;
    } else if (!image) {
        if (r->used == BS_VIDEO_WINDOW) return bs_video_fail("unsupported video reorder depth");
        image = &r->images[r->used++];
        *image = (BsVideoImage){ .pts = pts };
    }
    NSError *error = nil;
    CMSampleBufferRef sample = [r->generator createSampleBufferForRequest:r->request error:&error];
    if (!sample || !CMSampleBufferDataIsReady(sample) || CMSampleBufferGetNumSamples(sample) != 1) {
        if (sample) CFRelease(sample);
        return bs_video_fail(bs_ns_error_text(@"could not read video sample", error).UTF8String);
    }
    if (r->is_png) {
        CVPixelBufferRef px = image ? bs_video_png_decode(r, sample) : NULL;
        CFRelease(sample);
        if (!image) return true;
        if (!px) return false;
        if (!image->allowance || video_surface_bytes(px) <= image->allowance) image->pixels = px;
        else CVPixelBufferRelease(px);
        return true;
    }
    OSStatus status = VTDecompressionSessionDecodeFrame(r->decoder, sample, flags, image, NULL);
    CFRelease(sample);
    if (status) return bs_video_status("could not submit video sample", status);
    return true;
}

// Retain the current picture for subframes and future references already encountered while
// decoding B pictures. The optional reverse ring is separate from this forward window.
static CVPixelBufferRef video_pixels(BsVideoReader *r, uint32_t index, BsVideoBackstep *back) {
    if (r->take) {
        CVPixelBufferRef pixels = [r->take picture:index];
        if (!pixels) bs_video_fail("take source did not supply the selected picture");
        return pixels;
    }
    BsVideoFrame frame = r->frames[index];
    bool sequential = r->last != UINT32_MAX && index == r->last + 1;
    r->last = index;
    if (back) {
        BsVideoImage hit = back->saved[index % back->slots];
        if (hit.pixels && hit.pts == frame.pts) return hit.pixels;
    }
    for (uint32_t i = 0; i < r->used; ++i) {
        if (r->images[i].pts == frame.pts) return r->images[i].pixels;
    }
    bool restart = r->next > frame.decode || r->next < frame.sync || r->run_start > frame.sync;
    for (uint32_t i = 0; i < r->used;) {
        if (restart || r->images[i].pts < frame.pts) {
            CVPixelBufferRelease(r->images[i].pixels);
            r->images[i] = r->images[--r->used];
        } else {
            ++i;
        }
    }
    if (restart) r->run_start = r->next = frame.sync;
    uint32_t limit = frame.decode + 1;
    if (!r->is_png && sequential && !restart && limit < r->next + BS_VIDEO_BATCH)
        limit = MIN(r->samples, r->next + BS_VIDEO_BATCH);

    // Leave room for the requested picture and its neighbor. The remaining indices
    // map to distinct slots until VT drains, including B pictures decoded after their
    // reference. Never extend the decode run by more than one batch.
    uint32_t low = index;
    if (back && !back->forward && restart) {
        while (low && index - low + 2 < back->slots && r->frames[low - 1].sync == frame.sync) {
            uint32_t decode = r->frames[--low].decode;
            if (decode < frame.decode + BS_VIDEO_BATCH) limit = MAX(limit, decode + 1);
        }
    }
    bool submitted = true;
    @try {
        for (; r->next < limit; ++r->next) {
            BsVideoImage *extra = NULL;
            for (uint32_t i = low; i < index; ++i) {
                if (r->frames[i].decode == r->next) {
                    extra = video_back_slot(back, i, r->frames[i].pts);
                    break;
                }
            }
            if (!video_submit(r, r->next, frame.pts, extra)) {
                submitted = false;
                break;
            }
        }
    } @finally {
        if (r->decoder) {
            OSStatus status = VTDecompressionSessionWaitForAsynchronousFrames(r->decoder);
            if (status) atomic_store(&r->decode_error, status);
        }
    }
    if (!submitted) return NULL;
    OSStatus status = atomic_load(&r->decode_error);
    if (status) {
        bs_video_status("video decode failed", status);
        return NULL;
    }
    for (uint32_t i = 0; i < r->used; ++i) {
        if (r->images[i].pts == frame.pts && r->images[i].pixels) return r->images[i].pixels;
    }
    bs_video_fail("video decoder did not return the requested picture");
    return NULL;
}

static bool copy_bgra(BsVideoReader *r, CVPixelBufferRef pixels, uint8_t *out) {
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

// Switch a >8-bit reader between 32BGRA (8-bit canvases and frame_bgra) and 64RGBALE
// (active deep canvas). 8-bit sources and 8-bit-only callers never recreate the session.
static bool video_set_deep(BsVideoReader *r, uint64_t handle, bool want_deep) {
    if (r->take || r->gbr_444 || !r->format) return true;
    OSType target = (want_deep && r->deep_capable) ? kCVPixelFormatType_64RGBALE : kCVPixelFormatType_32BGRA;
    if (r->decode_format == target) return true;
    if (r->is_png) {
        CVPixelBufferPoolRelease(r->png_pool);
        r->png_pool = NULL;
    } else {
        VTDecompressionSessionRef next = NULL;
        OSStatus status = bs_video_create_decoder(r, target, video_output, &next);
        if (status) {
            if (target == kCVPixelFormatType_64RGBALE) {
                r->deep_capable = false;
                return true;
            }
            return bs_video_status("could not create video decoder", status);
        }
        if (r->decoder) {
            VTDecompressionSessionInvalidate(r->decoder);
            CFRelease(r->decoder);
        }
        r->decoder = next;
    }
    for (uint32_t i = 0; i < r->used; ++i) CVPixelBufferRelease(r->images[i].pixels);
    r->used = 0;
    CVPixelBufferRelease(r->rotated);
    r->rotated = NULL;
    CVPixelBufferPoolRelease(r->pool);
    r->pool = NULL;
    if (r->rotation) {
        VTPixelRotationSessionInvalidate(r->rotation);
        CFRelease(r->rotation);
        r->rotation = NULL;
    }
    for (uint32_t i = 0; i < BS_VIDEO_DEEP_RING; ++i) r->deep_ring[i] = nil;
    r->deep_cur = r->deep_next = 0;
    r->run_start = r->next = 0;
    r->last = UINT32_MAX;
    atomic_store(&r->decode_error, noErr);
    r->decode_format = target;
    video_forget(handle);
    return true;
}

// Look up under the table lock, then retain and serialize only this source during decode.
static pthread_mutex_t g_video_mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
    uint64_t gen;
    BsVideoReader *reader;
} g_video[BS_VIDEO_SLOTS];

// Keep the reader alive across the unlock even when closing: decoder teardown must not
// block unrelated sources, and an in-flight read can finish with its own strong reference.
static BsVideoReader *video_lookup(uint64_t handle, bool retire) {
    uint32_t i;
    uint64_t gen;
    if (!bs_handle_split(handle, BS_VIDEO_SLOTS, &i, &gen)) return nil;
    pthread_mutex_lock(&g_video_mu);
    BsVideoReader *r = g_video[i].gen == gen ? g_video[i].reader : nil;
    if (r && retire) g_video[i].reader = nil;
    pthread_mutex_unlock(&g_video_mu);
    return r;
}

// Duration followed by visible picture starts, all in local ns. No handle or decoder.
BLOODSHOT_EXPORT uint64_t bloodshot_video_probe(const uint8_t *path, uint64_t len, uint64_t *timeline, uint64_t words) {
    if (!timeline || words < BS_VIDEO_PROBE_SAMPLES + 1) return bs_video_fail("short picture probe buffer");
    @autoreleasepool {
        @try {
            BsVideoReader *r = [BsVideoReader new];
            uint64_t meta[13] = {};
            if (!bs_video_open(r, path, len, meta, true, NULL)) return 0;
            timeline[0] = meta[4];
            for (uint32_t i = 0; i < r->count; ++i) {
                timeline[i + 1] = r->frames[i].start_ns;
            }
            return r->count;
        } @catch (NSException *e) { return bs_video_fail((e.reason ?: e.name).UTF8String); }
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_video_starts(uint64_t handle, uint64_t *starts, uint64_t count) {
    @autoreleasepool {
        BsVideoReader *r = video_lookup(handle, false);
        if (!r || !starts || count != r->count) return bs_video_fail("invalid video handle or picture count");
        for (uint32_t i = 0; i < r->count; ++i) {
            starts[i] = r->frames[i].start_ns;
        }
        return r->count;
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_video_open_slice(const uint8_t *path, uint64_t len, uint64_t *meta, uint64_t meta_len) {
    if (!meta || meta_len < 13) return bs_video_fail("invalid video path or metadata slice");
    @autoreleasepool {
        @try {
            BsVideoReader *r = [BsVideoReader new];
            if (!bs_video_open(r, path, len, meta, false, video_output)) return 0;
            pthread_mutex_lock(&g_video_mu);
            for (uint32_t i = 0; i < BS_VIDEO_SLOTS; ++i) {
                if (!g_video[i].reader) {
                    uint64_t gen = bs_handle_next_gen(g_video[i].gen);
                    g_video[i].gen = gen;
                    g_video[i].reader = r;
                    pthread_mutex_unlock(&g_video_mu);
                    return bs_handle_make(i, gen);
                }
            }
            pthread_mutex_unlock(&g_video_mu);
            return bs_video_fail("too many open video sources");
        } @catch (NSException *e) { return bs_video_fail((e.reason ?: e.name).UTF8String); }
    }
}

// Returns the one-based presentation ordinal, or 0 with the shared media error set.
BLOODSHOT_EXPORT uint64_t bloodshot_video_frame_bgra_slice(uint64_t handle, uint64_t t_ns,
                                                       uint8_t *out, uint64_t len) {
    @autoreleasepool {
        BsVideoReader *r = video_lookup(handle, false);
        if (!r) return bs_video_fail("invalid or closed video handle");
        if (!out || len < (uint64_t)r->width * r->height * 4) return bs_video_fail("short video BGRA buffer");
        @synchronized (r) {
            if (r->failed) return bs_video_fail("video decoder previously failed");
            @try {
                if (!video_set_deep(r, handle, false)) return 0;
                uint32_t index = frame_at(r, t_ns);
                CVPixelBufferRef pixels = video_pixels(r, index, NULL);
                if (pixels) return copy_bgra(r, pixels, out) ? index + 1 : 0;
            } @catch (NSException *e) {
                bs_video_fail((e.reason ?: e.name).UTF8String);
            }
            r->failed = true;
            video_forget(handle);
            return 0;
        }
    }
}

BLOODSHOT_EXPORT void bloodshot_video_close(uint64_t handle) {
    video_forget(handle);
    @autoreleasepool { (void)video_lookup(handle, true); }
}

BLOODSHOT_EXPORT uint64_t bloodshot_video_slot_path(uint32_t slot, uint8_t *out, uint64_t cap) {
    if (slot >= BS_VIDEO_SLOTS) return 0;
    @autoreleasepool {
        pthread_mutex_lock(&g_video_mu);
        BsVideoReader *r = g_video[slot].reader;
        pthread_mutex_unlock(&g_video_mu);
        return bs_video_copy_path(r, out, cap);
    }
}

// The presentation index is immutable. Hashing a held picture needs neither a decode nor
// a texture binding. Like frame_bgra, zero means an error and picture numbers start at one.
BLOODSHOT_EXPORT uint64_t bloodshot_video_ordinal(uint64_t handle, uint64_t t_ns) {
    @autoreleasepool {
        BsVideoReader *r = video_lookup(handle, false);
        if (!r) return bs_video_fail("invalid or closed video handle");
        return frame_at(r, t_ns) + 1;
    }
}

// Only a non-identity oriented bind gets a session. One new buffer can replace any of
// a full set of live external slots. The pool allocates on demand, never up front.
static bool video_rotation_open(BsVideoReader *r) {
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

// The reader owns just the last rotated picture. A Metal slot retains its own buffer
// until replacement and GPU completion; the pool cannot recycle it while in use.
static CVPixelBufferRef video_plate_pixels(BsVideoReader *r, uint32_t index, uint32_t orientation,
                                           uint32_t *flags, BsVideoBackstep *back) {
    if (orientation) {
        if (orientation != r->orientation || orientation >= BS_VIDEO_UNSUPPORTED) {
            bs_video_fail("invalid video plate orientation");
            return NULL;
        }
        if (r->rotated && index == r->rotated_index) {
            *flags = r->rotated_flags;
            return r->rotated;
        }
    }
    CVPixelBufferRef pixels = video_pixels(r, index, back);
    if (!pixels) {
        r->failed = true;
        return NULL;
    }
    OSType expected = r->decode_format == kCVPixelFormatType_64RGBALE ? kCVPixelFormatType_64RGBALE : kCVPixelFormatType_32BGRA;
    if (CVPixelBufferGetPixelFormatType(pixels) != expected ||
        CVPixelBufferGetWidth(pixels) != r->width || CVPixelBufferGetHeight(pixels) != r->height) {
        bs_video_fail("unexpected video pixel format or dimensions");
        return NULL;
    }
    if (r->has_alpha) {
        CFTypeRef mode = CVBufferCopyAttachment(pixels, kCVImageBufferAlphaChannelModeKey, NULL);
        bool premul = mode ? CFEqual(mode, kCVImageBufferAlphaChannelMode_PremultipliedAlpha) : r->premultiplied;
        if (mode) CFRelease(mode);
        if (premul) *flags = UI_EXT_PREMULTIPLIED;
    }
    if (!orientation) return pixels;
    if (!r->rotation && !video_rotation_open(r)) return NULL;
    CVPixelBufferRelease(r->rotated);
    r->rotated = NULL;
    CVPixelBufferRef dst = NULL;
    CVReturn result = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(
        NULL, r->pool, (__bridge CFDictionaryRef)r->pool_limits, &dst);
    if (result) {
        bs_video_status("could not acquire an oriented video buffer", result);
        return NULL;
    }
    OSStatus status = VTPixelRotationSessionRotateImage(r->rotation, pixels, dst);
    if (status) {
        CVPixelBufferRelease(dst);
        bs_video_status("could not rotate video picture", status);
        return NULL;
    }
    r->rotated_index = index;
    r->rotated_flags = *flags;
    r->rotated = dst;
    return dst;
}

static bool video_bind_deep(BsVideoReader *r, CVPixelBufferRef pixels, uint32_t index, uint32_t orientation,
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

// The UI host wraps the pixel buffer's IOSurface in an sRGB Metal texture, retaining both
// through the command buffer's lifetime. No pixel lock, CPU copy or raw pointer in Blood.
BLOODSHOT_EXPORT uint64_t bloodshot_video_bind(
    uint64_t handle, uint64_t t_ns, uint64_t ui_host, uint64_t target_4x, uint64_t slot, uint32_t orientation
) {
    @autoreleasepool {
        BsVideoReader *r = video_lookup(handle, false);
        if (!r) return bs_video_fail("invalid or closed video handle");
        @synchronized (r) {
            if (r->failed) return bs_video_fail("video decoder previously failed");
            @try {
                const bool deep_canvas = bs_canvas_deep_active();
                if (!video_set_deep(r, handle, deep_canvas)) {
                    video_forget(handle);
                    return 0;
                }
                uint32_t flags = 0;
                uint32_t index = frame_at(r, t_ns);
                BsVideoBackstep *back = r->take ? NULL : video_back_step(r, handle, index);
                CVPixelBufferRef pixels = video_plate_pixels(r, index, orientation, &flags, back);
                if (!pixels) {
                    video_forget(handle);
                    return 0;
                }
                if (CVPixelBufferGetPixelFormatType(pixels) == kCVPixelFormatType_64RGBALE)
                    return video_bind_deep(r, pixels, index, orientation, flags, ui_host, target_4x, slot) ? 1 : 0;
                if (deep_canvas && slot && slot <= UI_MAX_EXTERNAL) bs_film_video_set_bound((uint32_t)slot, nil);
                // Handles can overlap numerically. Never retry in the other registry.
                bool bound = target_4x
                    ? bs_canvas_4x_bind_video(target_4x, slot, pixels, flags)
                    : blood_mac_set_external_texture(ui_host, slot, ExternalSource_PixelBuffer, (uintptr_t)pixels, flags);
                if (!bound) return bs_video_fail("could not bind video IOSurface to Metal image slot");
                return 1;
            } @catch (NSException *e) {
                r->failed = true;
                video_forget(handle);
                return bs_video_fail((e.reason ?: e.name).UTF8String);
            }
        }
    }
}
