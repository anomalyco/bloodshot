// Camera master path: keep the coded Y'CbCr planes until the one conversion to linear light.
// The interactive BGRA reader and the canvas are not involved.
#import <AVFoundation/AVFoundation.h>
#import <IOSurface/IOSurface.h>
#import <VideoToolbox/VideoToolbox.h>

#import "linear_camera.h"
#import "metal_shared.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>

#pragma GCC visibility push(hidden)

enum {
    MaxPixels = 4096 * 2160,
    MaxFrames = 1 << 20,          // 16 MiB of presentation index
    MaxPacket = 32 * 1024 * 1024,
    MaxPreroll = 512,
    Batch = 4, Window = 8,        // bound both in-flight packets and retained pictures
    MaxSurface = 40 * 1024 * 1024
};

typedef struct {
    int64_t pts;
    uint32_t decode, sync;
} BsCameraPicture;

typedef struct {
    int64_t pts;
    CVPixelBufferRef pixels;
} BsCameraSurface;

// Signed permutation from upright output back to original luma coordinates.
// Chroma phase is in *source* luma sample units, before any rotation or reflection.
typedef struct {
    int32_t axis[4];
    float phase[2], full, opacity;
} BsCameraConversion;

__attribute__((visibility("hidden")))
@interface BsCameraReader : NSObject {
@public
    BsLinearCameraInfo info;
    uint32_t width, height, chroma_height;
    OSType format;
    NSString *siting;
    BsCameraConversion conversion;
    id<MTLComputePipelineState> pipeline;

    BsCameraPicture *pictures;
    int32_t scale;
    CMTime clip_duration, frame_duration; // invalid for gaps/trims or nonuniform durations, respectively
    uint32_t samples, cursor, next, run_start, last;
    AVSampleBufferGenerator *generator;
    AVSampleBufferRequest *request;
    VTDecompressionSessionRef decoder;
    atomic_int decode_error;
    BsCameraSurface saved[Window];
    uint32_t used;
    bool failed;
}
@end

@implementation BsCameraReader
- (void)dealloc {
    if (decoder) {
        VTDecompressionSessionInvalidate(decoder);
        CFRelease(decoder);
    }
    for (uint32_t i = 0; i < used; i++) {
        CVPixelBufferRelease(saved[i].pixels);
    }
    free(pictures);
}
@end

static bool reject(char *err, size_t cap, const char *message) {
    bs_err_set(err, cap, message);
    return false;
}

static bool status_error(char *err, size_t cap, const char *what, OSStatus status) {
    snprintf(err, cap, "%s (VideoToolbox status %d)", what, (int)status);
    return false;
}

static bool rec709(NSDictionary *tags) {
    return [tags[(id)kCVImageBufferColorPrimariesKey] isEqual:(id)kCVImageBufferColorPrimaries_ITU_R_709_2] &&
           [tags[(id)kCVImageBufferTransferFunctionKey] isEqual:(id)kCVImageBufferTransferFunction_ITU_R_709_2] &&
           [tags[(id)kCVImageBufferYCbCrMatrixKey] isEqual:(id)kCVImageBufferYCbCrMatrix_ITU_R_709_2];
}

static bool camera_format(BsCameraReader *r, AVAssetTrack *track, CMFormatDescriptionRef desc,
                          char *err, size_t cap) {
    if (CMFormatDescriptionGetMediaSubType(desc) != kCMVideoCodecType_HEVC ||
        [track hasMediaCharacteristic:AVMediaCharacteristicContainsAlphaChannel])
        return reject(err, cap, "expected an opaque HEVC camera track");

    NSDictionary *tags = (__bridge NSDictionary *)CMFormatDescriptionGetExtensions(desc);
    if (!rec709(tags)) return reject(err, cap, "expected tagged Rec.709 primaries, transfer and matrix");
    // HEVCDecoderConfigurationRecord: reject conversion of 8-bit sources or a
    // different chroma grid by VT. Request exactly the source's range and grid.
    NSDictionary *atoms = tags[(id)kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms];
    NSData *config = atoms[@"hvcC"];
    if (![config isKindOfClass:NSData.class] || config.length < 23)
        return reject(err, cap, "missing HEVC configuration");
    const uint8_t *h = config.bytes;
    const int chroma = h[16] & 3;
    if (h[0] != 1 || (chroma != 1 && chroma != 2) || (h[17] & 7) != 2 || (h[18] & 7) != 2)
        return reject(err, cap, "expected 10-bit HEVC 4:2:0 or 4:2:2");
    if ([tags[(id)kCMFormatDescriptionExtension_FieldCount] intValue] != 1)
        return reject(err, cap, "expected progressive HEVC");

    CMVideoDimensions d = CMVideoFormatDescriptionGetDimensions(desc);
    if (d.width < 2 || d.height < 2 || ((d.width | d.height) & 1) ||
        d.width > 4096 || d.height > 4096 || d.width * d.height > MaxPixels)
        return reject(err, cap, "expected even camera dimensions up to 4096 per axis and 4096x2160 pixels");
    CGSize size = CMVideoFormatDescriptionGetPresentationDimensions(desc, true, false);
    CGRect aperture = CMVideoFormatDescriptionGetCleanAperture(desc, true);
    if (size.width != d.width || size.height != d.height ||
        !CGRectEqualToRect(aperture, CGRectMake(0, 0, d.width, d.height)))
        return reject(err, cap, "cropped or non-square camera pixels are unsupported");
    r->width = d.width;
    r->height = d.height;
    r->chroma_height = chroma == 1 ? r->height / 2 : r->height;
    bool full = [tags[(id)kCMFormatDescriptionExtension_FullRangeVideo] boolValue];
    r->format = chroma == 1
        ? (full ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
        : (full ? kCVPixelFormatType_422YpCbCr10BiPlanarFullRange : kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange);
    r->conversion.full = full;

    r->siting = tags[(id)kCVImageBufferChromaLocationTopFieldKey];
    NSString *bottom = tags[(id)kCVImageBufferChromaLocationBottomFieldKey];
    if (bottom && ![bottom isEqual:r->siting]) return reject(err, cap, "mixed camera chroma siting");
    NSArray *locations = @[(id)kCVImageBufferChromaLocation_Left, (id)kCVImageBufferChromaLocation_Center,
                           (id)kCVImageBufferChromaLocation_TopLeft, (id)kCVImageBufferChromaLocation_Top,
                           (id)kCVImageBufferChromaLocation_BottomLeft, (id)kCVImageBufferChromaLocation_Bottom];
    NSUInteger location = r->siting ? [locations indexOfObject:r->siting] : NSNotFound;
    if (location == NSNotFound) return reject(err, cap, "unknown camera chroma siting");
    r->conversion.phase[0] = (location & 1) ? 0.5f : 0;
    r->conversion.phase[1] = chroma == 2 ? 0 : (location < 2 ? 0.5f : (location < 4 ? 0 : 1));

    CGAffineTransform t = track.preferredTransform;
    double m[] = {t.a, t.b, t.c, t.d};
    int32_t *a = r->conversion.axis;
    for (int i = 0; i < 4; i++) {
        if (!isfinite(m[i]) || fabs(m[i]) > 1.000001 || fabs(m[i] - round(m[i])) > 1e-6)
            return reject(err, cap, "unsupported camera rotation or scale");
        a[i] = (int32_t)round(m[i]);
    }
    if (!isfinite(t.tx) || !isfinite(t.ty) || abs(a[0]) + abs(a[1]) != 1 ||
        abs(a[2]) + abs(a[3]) != 1 || abs(a[0]) + abs(a[2]) != 1)
        return reject(err, cap, "unsupported camera transform");
    r->info.width = a[0] ? r->width : r->height;
    r->info.height = a[0] ? r->height : r->width;
    return true;
}

static int by_pts(const void *a, const void *b) {
    const BsCameraPicture *x = a, *y = b;
    return (x->pts > y->pts) - (x->pts < y->pts);
}

static bool exact_time(CMTime t) {
    return CMTIME_IS_NUMERIC(t) && !CMTIME_HAS_BEEN_ROUNDED(t) && t.timescale > 0 && t.epoch == 0;
}

static bool index_camera(BsCameraReader *r, AVAssetTrack *track, AVSampleCursor *first,
                         uint64_t file_bytes, char *err, size_t cap) {
    CMTimeRange range = kCMTimeRangeInvalid;
    bool aligned = true;
    for (AVAssetTrackSegment *segment in track.segments) {
        if (segment.isEmpty) {
            aligned = false;
            continue;
        }
        CMTimeMapping map = segment.timeMapping;
        if (CMTIMERANGE_IS_VALID(range) || CMTimeCompare(map.source.duration, map.target.duration))
            return reject(err, cap, "multiple or rate-scaled camera edits are unsupported");
        range = map.source;
        if (!exact_time(map.target.start) || map.target.start.value || !exact_time(map.target.duration))
            aligned = false;
    }
    CMTime end = CMTimeRangeGetEnd(range);
    if (!CMTIME_IS_NUMERIC(range.start) || !CMTIME_IS_NUMERIC(end) || CMTimeCompare(end, range.start) <= 0)
        return reject(err, cap, "invalid camera time range");
    AVSampleCursor *c = [first copy];
    int64_t steps = [c stepInDecodeOrderByCount:MaxFrames];
    if (steps < 0 || steps >= MaxFrames || (uint64_t)steps >= file_bytes ||
        [c stepInDecodeOrderByCount:-steps] != -steps)
        return reject(err, cap, "invalid or oversized camera sample table");
    r->samples = (uint32_t)steps + 1;
    r->pictures = calloc(r->samples, sizeof(BsCameraPicture));
    if (!r->pictures) return reject(err, cap, "could not allocate camera index");
    r->scale = first.presentationTimeStamp.timescale;
    bool uniform = true;
    CMTime duration = kCMTimeInvalid;
    for (uint32_t i = 0; i < r->samples; i++) {
        if (i && [c stepInDecodeOrderByCount:1] != 1) return reject(err, cap, "incomplete camera sample table");
        AVSampleCursorStorageRange bytes = c.currentSampleStorageRange;
        if (bytes.offset < 0 || bytes.length <= 0 || bytes.length > MaxPacket ||
            (uint64_t)bytes.offset + (uint64_t)bytes.length > file_bytes)
            return reject(err, cap, "invalid, truncated or oversized camera packet");
        CMTime pts = c.presentationTimeStamp;
        if (!CMTIME_IS_NUMERIC(pts) || pts.timescale != r->scale || r->scale <= 0)
            return reject(err, cap, "invalid camera presentation timestamp");
        // Fold duration evidence into the existing cursor pass. A picture cut
        // by the edit is not preroll. Never make CFR a condition of opening.
        CMTime d = c.currentSampleDuration;
        if (!exact_time(pts) || !exact_time(d) || d.value <= 0) {
            uniform = false;
        } else if (CMTimeCompare(pts, range.start) < 0) {
            CMTime until = CMTimeAdd(pts, d);
            if (!exact_time(until) || CMTimeCompare(until, range.start) > 0) aligned = false;
        } else if (!CMTIME_IS_VALID(duration)) {
            duration = d;
        } else if (CMTimeCompare(d, duration)) {
            uniform = false;
        }
        AVSampleCursorSyncInfo sync_info = c.currentSampleSyncInfo;
        r->pictures[i] = (BsCameraPicture){pts.value, i, (sync_info.sampleIsFullSync || sync_info.sampleIsPartialSync) ? i : UINT32_MAX};
    }

    // Leading B pictures can precede their sync sample on screen (including
    // picture zero). A later CRA cannot replace the previous GOP for those.
    uint32_t sync = r->pictures[0].sync;
    qsort(r->pictures, r->samples, sizeof(BsCameraPicture), by_pts);
    for (uint32_t i = 0; i < r->samples; i++) {
        BsCameraPicture p = r->pictures[i];
        if (p.sync != UINT32_MAX) sync = p.decode;
        if (i + 1 < r->samples) {
            int64_t next = r->pictures[i + 1].pts;
            if (next == p.pts) return reject(err, cap, "duplicate camera presentation timestamp");
            if (CMTimeCompare(CMTimeMake(next, r->scale), range.start) <= 0) continue;
        }
        int32_t end_cmp = CMTimeCompare(CMTimeMake(p.pts, r->scale), end);
        if (end_cmp >= 0) {
            if (end_cmp > 0) aligned = false;
            break;
        }
        if (sync > p.decode || p.decode - sync > MaxPreroll)
            return reject(err, cap, "camera sync sample missing or seek exceeds 512-picture preroll");
        p.sync = sync;
        r->pictures[r->info.frame_count++] = p;
    }
    if (!r->info.frame_count) return reject(err, cap, "no visible camera pictures");
    if (aligned && exact_time(range.start) && exact_time(end) &&
        CMTimeCompare(CMTimeMake(r->pictures[0].pts, r->scale), range.start) == 0)
        r->clip_duration = range.duration;
    if (uniform) r->frame_duration = duration;
    return true;
}

static void receive(void *context, void *ref, OSStatus status, VTDecodeInfoFlags flags,
                    CVImageBufferRef pixels, CMTime pts, CMTime duration) {
    (void)duration;
    BsCameraReader *r = (__bridge BsCameraReader *)context;
    BsCameraSurface *s = ref;
    if (!s && (flags & kVTDecodeInfo_SkippedLeadingFrameDropped) &&
        status == kVTVideoDecoderReferenceMissingErr) return;
    if (status || (s && (!pixels || (flags & kVTDecodeInfo_FrameDropped) ||
        !CMTIME_IS_NUMERIC(pts) || pts.timescale != r->scale || pts.value != s->pts ||
        !CVPixelBufferGetIOSurface(pixels) || IOSurfaceGetAllocSize(CVPixelBufferGetIOSurface(pixels)) > MaxSurface))) {
        atomic_store(&r->decode_error, status ? status : kVTVideoDecoderBadDataErr);
    } else if (s) {
        s->pixels = CVPixelBufferRetain(pixels);
    }
}

static bool open_camera(BsCameraReader *r, NSString *path, char *err, size_t cap) {
    NSDictionary *attrs = [NSFileManager.defaultManager attributesOfItemAtPath:path error:NULL];
    if (![attrs.fileType isEqual:NSFileTypeRegular] || !attrs.fileSize)
        return reject(err, cap, "expected a nonempty local camera file");
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:path] options:@{
        AVURLAssetPreferPreciseDurationAndTimingKey: @YES,
        AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll)
    }];
    __block AVAssetTrack *track;
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *error) {
        (void)error;
        if (tracks.count == 1) track = tracks.firstObject;
        dispatch_semaphore_signal(loaded);
    }];
    if (dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC)))
        return reject(err, cap, "timed out opening camera track");
    if (!track || !track.canProvideSampleCursors || track.formatDescriptions.count != 1)
        return reject(err, cap, "expected one camera track with a single format");
    CMFormatDescriptionRef desc = (__bridge CMFormatDescriptionRef)track.formatDescriptions.firstObject;
    if (!camera_format(r, track, desc, err, cap)) return false;
    AVSampleCursor *first = [track makeSampleCursorAtFirstSampleInDecodeOrder];
    if (!first) return reject(err, cap, "empty camera track");
    if (!index_camera(r, track, first, attrs.fileSize, err, cap)) return false;
    r->generator = [[AVSampleBufferGenerator alloc] initWithAsset:asset timebase:NULL];
    r->request = [[AVSampleBufferRequest alloc] initWithStartCursor:first];
    if (!r->generator || !r->request) return reject(err, cap, "could not create camera sample reader");
    r->last = UINT32_MAX;
    atomic_init(&r->decode_error, 0);
    NSDictionary *spec = @{(id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES};
    NSDictionary *output = @{(id)kCVPixelBufferPixelFormatTypeKey: @(r->format),
                             (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
                             (id)kCVPixelBufferMetalCompatibilityKey: @YES};
    VTDecompressionOutputCallbackRecord cb = {receive, (__bridge void *)r};
    OSStatus status = VTDecompressionSessionCreate(NULL, desc, (__bridge CFDictionaryRef)spec,
        (__bridge CFDictionaryRef)output, &cb, &r->decoder);
    if (status) return status_error(err, cap, "cannot open camera decoder", status);
    return true;
}

// Each submitted output has a distinct, stationary slot until the batch drains.
// Preroll feeds the decoder's reference frames without accumulating full images.
static bool submit(BsCameraReader *r, int64_t wanted, char *err, size_t cap) {
    AVSampleCursor *c = r->request.startCursor;
    int64_t step = (int64_t)r->next - r->cursor;
    if (step && [c stepInDecodeOrderByCount:step] != step) return reject(err, cap, "camera seek failed");
    r->cursor = r->next;
    int64_t pts = c.presentationTimeStamp.value;
    VTDecodeFrameFlags flags = kVTDecodeFrame_EnableAsynchronousDecompression;
    BsCameraSurface *slot = NULL;
    if (pts < wanted) {
        if (c.currentSampleSyncInfo.sampleIsDroppable) return true;
        flags |= kVTDecodeFrame_DoNotOutputFrame;
    } else {
        if (r->used == Window) return reject(err, cap, "camera reorder window exceeded");
        slot = &r->saved[r->used++];
        *slot = (BsCameraSurface){.pts = pts};
    }
    NSError *error = nil;
    CMSampleBufferRef sample = [r->generator createSampleBufferForRequest:r->request error:&error];
    if (!sample || !CMSampleBufferDataIsReady(sample) || CMSampleBufferGetNumSamples(sample) != 1 ||
        CMSampleBufferGetTotalSampleSize(sample) > MaxPacket) {
        if (sample) CFRelease(sample);
        bs_err_set_ns(err, cap, "could not read camera packet", error);
        return false;
    }
    OSStatus status = VTDecompressionSessionDecodeFrame(r->decoder, sample, flags, slot, NULL);
    CFRelease(sample);
    return !status || status_error(err, cap, "camera packet rejected", status);
}

static CVPixelBufferRef picture(BsCameraReader *r, uint32_t index, char *err, size_t cap) {
    BsCameraPicture p = r->pictures[index];
    bool adjacent = r->last != UINT32_MAX && index == r->last + 1;
    r->last = index;
    for (uint32_t i = 0; i < r->used; i++) {
        if (r->saved[i].pts == p.pts && r->saved[i].pixels) return r->saved[i].pixels;
    }
    bool restart = r->next > p.decode || r->next < p.sync || r->run_start > p.sync;
    for (uint32_t i = 0; i < r->used;) {
        if (restart || r->saved[i].pts < p.pts) {
            CVPixelBufferRelease(r->saved[i].pixels);
            r->saved[i] = r->saved[--r->used];
        } else i++;
    }
    if (restart) r->run_start = r->next = p.sync;
    uint32_t stop = p.decode + 1;
    if (adjacent && !restart && r->used <= Window - Batch)
        stop = MIN(r->samples, MAX(stop, r->next + Batch));
    while (r->next < stop) @autoreleasepool {
        uint32_t limit = MIN(stop, r->next + Batch);
        @try {
            for (; r->next < limit; r->next++) {
                if (!submit(r, p.pts, err, cap)) return NULL;
            }
        } @finally {
            OSStatus status = VTDecompressionSessionWaitForAsynchronousFrames(r->decoder);
            if (status) atomic_store(&r->decode_error, status);
        }
        OSStatus status = atomic_load(&r->decode_error);
        if (status) {
            status_error(err, cap, "camera decode failed", status);
            return NULL;
        }
    }
    for (uint32_t i = 0; i < r->used; i++) {
        if (r->saved[i].pts == p.pts && r->saved[i].pixels) return r->saved[i].pixels;
    }
    bs_err_set(err, cap, "camera decoder missed requested presentation timestamp");
    return NULL;
}

// Keep this inverse paired with bloodshot.color.Transfer.Rec709, including its
// continuous knee and odd extension. Chroma reconstruction is in signal space.
static NSString *bs_msl_linear_camera(void) {
    static const char k_msl[] = {
#embed "shaders/linear_camera.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static id<MTLTexture> plane(CVPixelBufferRef pb, size_t i) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:(i ? MTLPixelFormatRG16Unorm : MTLPixelFormatR16Unorm)
        width:CVPixelBufferGetWidthOfPlane(pb, i) height:CVPixelBufferGetHeightOfPlane(pb, i) mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    return [bs_metal_device() newTextureWithDescriptor:td iosurface:CVPixelBufferGetIOSurface(pb) plane:i];
}

static bool convert(BsCameraReader *r, CVPixelBufferRef pb, float opacity, id<MTLTexture> dst,
                    char *err, size_t cap) {
    if (CVPixelBufferGetPixelFormatType(pb) != r->format || CVPixelBufferGetPlaneCount(pb) != 2 ||
        CVPixelBufferGetWidthOfPlane(pb, 0) != r->width || CVPixelBufferGetHeightOfPlane(pb, 0) != r->height ||
        CVPixelBufferGetWidthOfPlane(pb, 1) != r->width / 2 || CVPixelBufferGetHeightOfPlane(pb, 1) != r->chroma_height)
        return reject(err, cap, "unexpected decoded camera pixel format or dimensions");
    NSDictionary *tags = CFBridgingRelease(CVBufferCopyAttachments(pb, kCVAttachmentMode_ShouldPropagate));
    NSString *bottom = tags[(id)kCVImageBufferChromaLocationBottomFieldKey];
    if (!rec709(tags) || ![r->siting isEqual:tags[(id)kCVImageBufferChromaLocationTopFieldKey]] ||
        (bottom && ![bottom isEqual:r->siting]))
        return reject(err, cap, "decoded camera color or chroma siting changed");
    id<MTLTexture> y = plane(pb, 0), uv = plane(pb, 1);
    if (!y || !uv) return reject(err, cap, "cannot bind camera IOSurface planes");
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> e = bs_metal_compute(cb, "linear camera", err, cap);
    if (!e) return false;
    BsCameraConversion u = r->conversion;
    u.opacity = opacity;
    [e setComputePipelineState:r->pipeline];
    [e setTexture:y atIndex:0];
    [e setTexture:uv atIndex:1];
    [e setTexture:dst atIndex:2];
    [e setBytes:&u length:sizeof(u) atIndex:0];
    bs_metal_dispatch(e, dst.width, dst.height);
    return bs_metal_finish(cb, "camera conversion failed", err, cap);
}

BsLinearCamera *bs_linear_camera_open(const char *path, BsLinearCameraInfo *info, char *err, size_t cap) {
    if (!err) cap = 0;
    bs_err_set(err, cap, NULL);
    if (info) *info = (BsLinearCameraInfo){0};
    @autoreleasepool {
        @try {
            NSString *file = path && path[0] == '/' ? [NSString stringWithUTF8String:path] : nil;
            if (!file || !info) {
                bs_err_set(err, cap, "expected absolute UTF-8 camera path and info destination");
                return NULL;
            }
            BsCameraReader *r = [BsCameraReader new];
            if (!open_camera(r, file, err, cap)) return NULL;
            r->pipeline = bs_metal_compile_pipeline(bs_msl_linear_camera(), @"linear_camera", err, cap);
            if (!r->pipeline) return NULL;
            *info = r->info;
            return (__bridge_retained BsLinearCamera *)r;
        } @catch (NSException *exception) {
            bs_err_set(err, cap, (exception.reason ?: exception.name).UTF8String);
            return NULL;
        }
    }
}

bool bs_linear_camera_matches_rate(BsLinearCamera *camera, uint32_t num, uint32_t den, char *err, size_t cap) {
    if (!err) cap = 0;
    bs_err_set(err, cap, NULL);
    BsCameraReader *r = (__bridge BsCameraReader *)camera;
    if (!r || r->failed) return reject(err, cap, "camera missing or decoder previously failed");
    if (!num || !den) return reject(err, cap, "expected a positive camera frame rate");
    CMTime clip = r->clip_duration, frame = r->frame_duration;
    if (!exact_time(clip)) return reject(err, cap, "camera edit is not aligned to complete pictures from clip zero");

    // Widen before subtraction and multiplication. Even the difference of two
    // signed 64-bit timestamps times a 32-bit rate fits without rounding.
    uint32_t count = r->info.frame_count;
    if ((__int128)clip.value * num != (__int128)count * den * clip.timescale)
        return reject(err, cap, "camera clip duration does not match the requested frame rate");
    const __int128 origin = r->pictures[0].pts;
    for (uint32_t i = 1; i < count; i++) {
        if ((r->pictures[i].pts - origin) * num != (__int128)i * den * r->scale) {
            snprintf(err, cap, "camera picture %u starts off the requested frame grid", i);
            return false;
        }
    }
    if (!exact_time(frame) || (__int128)frame.value * num != (__int128)den * frame.timescale)
        return reject(err, cap, "camera picture durations do not match the requested frame rate");
    return true;
}

bool bs_linear_camera_read(BsLinearCamera *camera, uint64_t frame, float opacity,
                           BsLinearCameraTexture dst, char *err, size_t cap) {
    if (!err) cap = 0;
    bs_err_set(err, cap, NULL);
    @autoreleasepool {
        BsCameraReader *r = (__bridge BsCameraReader *)camera;
        if (!r || r->failed) return reject(err, cap, "camera missing or decoder previously failed");
        if (frame >= r->info.frame_count) return reject(err, cap, "camera frame out of range");
        if (!isfinite(opacity) || opacity < 0 || opacity > 1) return reject(err, cap, "expected camera opacity in 0..1");
        if (!dst || dst.device != bs_metal_device() || dst.textureType != MTLTextureType2D ||
            dst.pixelFormat != MTLPixelFormatRGBA16Float || dst.width != r->info.width || dst.height != r->info.height ||
            dst.framebufferOnly || (dst.usage != MTLTextureUsageUnknown && !(dst.usage & MTLTextureUsageShaderWrite)))
            return reject(err, cap, "expected upright shader-writable RGBA16Float camera destination");
        @try {
            CVPixelBufferRef pb = picture(r, (uint32_t)frame, err, cap);
            if (pb) return convert(r, pb, opacity, dst, err, cap);
        } @catch (NSException *exception) {
            bs_err_set(err, cap, (exception.reason ?: exception.name).UTF8String);
        }
        r->failed = true;
        return false;
    }
}

void bs_linear_camera_close(BsLinearCamera *camera) {
    @autoreleasepool { (void)(__bridge_transfer BsCameraReader *)camera; }
}

#pragma GCC visibility pop
