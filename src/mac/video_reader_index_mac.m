// Container open, track orientation and AVSampleCursor presentation-order indexing for
// video_reader_mac.m. Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import "video_reader_internal.h"
#import "media_shared.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)
bool bs_video_fail(const char *message) {
    bs_media_set_error(message);
    return false;
}

bool bs_video_status(const char *what, OSStatus status) {
    char message[256];
    snprintf(message, sizeof(message), "%s (VideoToolbox status %d)", what, (int)status);
    return bs_video_fail(message);
}

static uint32_t video_orientation(CGAffineTransform t) {
    if (!isfinite(t.tx) || !isfinite(t.ty)) return BS_VIDEO_UNSUPPORTED;
    static const int8_t turns[4][4] = {
        { 1, 0, 0, 1 }, { 0, 1, -1, 0 }, { -1, 0, 0, -1 }, { 0, -1, 1, 0 }
    };
    // Accept floating-point noise, not a scale or shear in the 16.16 track matrix.
    for (uint32_t i = 0; i < BS_VIDEO_UNSUPPORTED; ++i) {
        const int8_t *m = turns[i & 3u];
        int x = (i & BS_VIDEO_MIRROR) ? -1 : 1;
        if (fabs(t.a - x * m[0]) < 1e-6 && fabs(t.b - m[1]) < 1e-6 &&
            fabs(t.c - x * m[2]) < 1e-6 && fabs(t.d - m[3]) < 1e-6) return i;
    }
    return BS_VIDEO_UNSUPPORTED;
}

static int compare_pts(const void *a, const void *b) {
    const BsVideoFrame *x = a, *y = b;
    return (x->pts > y->pts) - (x->pts < y->pts);
}

static uint64_t gcd(uint64_t a, uint64_t b) {
    while (b) {
        uint64_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Work in track ticks until the last conversion. In particular, do not subtract two
// individually rounded nanosecond timestamps or use AVAssetTrack's float nominalFrameRate.
static bool video_index(BsVideoReader *r, AVAssetTrack *track, AVSampleCursor *first,
                        uint64_t file_size, uint32_t limit, uint64_t *meta) {
    CMTimeRange range = kCMTimeRangeInvalid;
    for (AVAssetTrackSegment *segment in track.segments) {
        if (segment.isEmpty) continue;
        CMTimeMapping map = segment.timeMapping;
        if (CMTIMERANGE_IS_VALID(range) || CMTimeCompare(map.source.duration, map.target.duration))
            return bs_video_fail("multiple or rate-scaled video edits are unsupported");
        range = map.source;
    }
    CMTime end = CMTimeRangeGetEnd(range);
    CMTime duration = CMTimeConvertScale(range.duration, NSEC_PER_SEC, kCMTimeRoundingMethod_RoundTowardZero);
    if (!CMTIME_IS_NUMERIC(range.start) || !CMTIME_IS_NUMERIC(end) ||
        !CMTIME_IS_NUMERIC(duration) || duration.value <= 0)
        return bs_video_fail("empty or invalid video time range");

    AVSampleCursor *cursor = [first copy];
    int64_t steps = [cursor stepInDecodeOrderByCount:limit];
    if (steps >= limit && limit == BS_VIDEO_PROBE_SAMPLES)
        return bs_video_fail("picture probe exceeds 1048576 video samples");
    if (steps < 0 || steps >= limit || (uint64_t)steps >= file_size ||
        [cursor stepInDecodeOrderByCount:-steps] != -steps)
        return bs_video_fail("invalid or oversized video sample table");
    r->samples = (uint32_t)steps + 1;
    r->frames = calloc(r->samples, sizeof(*r->frames));
    if (!r->frames) return bs_video_fail("out of memory indexing video");
    BsVideoFrame *frames = r->frames;
    int32_t scale = first.presentationTimeStamp.timescale;
    for (uint32_t i = 0; i < r->samples; ++i) {
        if (i && [cursor stepInDecodeOrderByCount:1] != 1)
            return bs_video_fail("incomplete video sample table");
        AVSampleCursorStorageRange bytes = cursor.currentSampleStorageRange;
        if (bytes.offset < 0 || bytes.length <= 0 ||
            (uint64_t)bytes.offset + (uint64_t)bytes.length > file_size)
            return bs_video_fail("truncated or invalid video sample data");
        CMTime pts = cursor.presentationTimeStamp;
        if (!CMTIME_IS_NUMERIC(pts) || pts.timescale != scale || scale <= 0)
            return bs_video_fail("invalid video presentation timestamp");
        frames[i] = (BsVideoFrame){ .pts = pts.value, .decode = i,
            .sync = cursor.currentSampleSyncInfo.sampleIsFullSync ? i : UINT32_MAX };
    }

    // A CRA can precede leading B pictures in decode order but follow them on screen.
    // Those pictures need the *previous* sync point. Determine it in presentation order,
    // including the reference pictures trimmed off the front by the movie edit.
    // The first full sync can itself decode leading pictures displayed before it.
    // Preserve its decode-order entry before sorting; a non-sync start stays invalid.
    uint32_t sync = frames[0].sync;
    qsort(frames, r->samples, sizeof(*frames), compare_pts);
    for (uint32_t i = 0; i < r->samples; ++i) {
        BsVideoFrame f = frames[i];
        if (f.sync != UINT32_MAX) sync = f.decode;
        if (i + 1 < r->samples && CMTimeCompare(CMTimeMake(frames[i + 1].pts, scale), range.start) <= 0)
            continue;
        CMTime pts = CMTimeMake(f.pts, scale);
        if (CMTimeCompare(pts, end) >= 0) break;
        if (sync > f.decode) return bs_video_fail("video picture has no preceding sync sample");
        f.sync = sync;
        if (sync < f.decode) r->has_inter = true;
        CMTime t = CMTimeConvertScale(CMTimeSubtract(pts, range.start), NSEC_PER_SEC,
                                      kCMTimeRoundingMethod_RoundTowardNegativeInfinity);
        if (!CMTIME_IS_NUMERIC(t) || (r->count && t.value <= (int64_t)frames[r->count - 1].start_ns))
            return bs_video_fail("invalid or duplicate video presentation timestamp");
        f.start_ns = r->count ? (uint64_t)t.value : 0;
        frames[r->count++] = f;
    }
    if (!r->count) return bs_video_fail("video has no visible samples");

    // A constant cadence is exact even when a coarser movie timescale rounded the edit's
    // end. For VFR (or a single frame) report the reduced sample count / display duration.
    bool variable = false;
    for (uint32_t i = 2; i < r->count; ++i) {
        if (frames[i].pts - frames[i - 1].pts != frames[1].pts - frames[0].pts) {
            variable = true;
            break;
        }
    }
    uint64_t num = (uint64_t)r->count * range.duration.timescale, den = range.duration.value;
    if (!variable && r->count > 1) {
        num = scale;
        den = frames[1].pts - frames[0].pts;
    }
    uint64_t divisor = gcd(num, den);
    meta[2] = num / divisor;
    meta[3] = den / divisor;
    meta[4] = duration.value;
    meta[5] = r->count;
    meta[9] = variable;
    return true;
}

bool bs_video_open(BsVideoReader *r, const uint8_t *path, uint64_t len, uint64_t *meta,
                   bool probe, VTDecompressionOutputCallback output_cb) {
    if (!path || !len || len > UINT32_MAX || memchr(path, 0, len))
        return bs_video_fail("invalid video path or metadata slice");
    if (probe && path[0] != '/') return bs_video_fail("picture probe requires an absolute local path");
    NSString *name = [[NSString alloc] initWithBytes:path length:len encoding:NSUTF8StringEncoding];
    if (!name) return bs_video_fail("video path is not valid UTF-8");
    if ([name hasPrefix:@"motion-take:"]) {
        r->take = [[BsTakeReader alloc] initWithName:name meta:meta frames:&r->frames];
        if (!r->take) return bs_video_fail("invalid procedural picture clock");
        r->width = r->display_width = (uint32_t)meta[0];
        r->height = r->display_height = (uint32_t)meta[1];
        r->samples = r->count = (uint32_t)meta[5];
        return true;
    }
    NSURL *url = [NSURL fileURLWithPath:name].URLByResolvingSymlinksInPath;
    NSError *error = nil;
    NSDictionary *attrs = [NSFileManager.defaultManager attributesOfItemAtPath:url.path error:&error];
    if (!attrs || ![attrs.fileType isEqual:NSFileTypeRegular] || !attrs.fileSize)
        return bs_video_fail(bs_ns_error_text(@"missing, empty or invalid video file", error).UTF8String);

    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:@{
        AVURLAssetPreferPreciseDurationAndTimingKey: @YES,
        AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll),
    }];
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    __block AVAssetTrack *track;
    __block NSError *load_error;
    [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *e) {
        track = tracks.firstObject;
        load_error = e;
        dispatch_semaphore_signal(loaded);
    }];
    if (dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC)))
        return bs_video_fail("timed out loading video tracks");
    if (!track) return bs_video_fail(bs_ns_error_text(@"no readable video track", load_error).UTF8String);
    if (!track.isDecodable || !track.canProvideSampleCursors || track.formatDescriptions.count != 1)
        return bs_video_fail("unsupported video codec, container or format change");

    AVSampleCursor *first = [track makeSampleCursorAtFirstSampleInDecodeOrder];
    if (!first) return bs_video_fail("empty video sample table");
    CMVideoFormatDescriptionRef format = (__bridge CMVideoFormatDescriptionRef)track.formatDescriptions.firstObject;
    CMVideoDimensions size = CMVideoFormatDescriptionGetDimensions(format);
    if (size.width <= 0 || size.height <= 0 || size.width > 16384 || size.height > 16384)
        return bs_video_fail("video dimensions out of supported range");
    uint32_t limit = probe ? BS_VIDEO_PROBE_SAMPLES : BS_VIDEO_MAX_SAMPLES;
    if (!video_index(r, track, first, attrs.fileSize, limit, meta)) return false;
    if (probe) return true;
    r->width = size.width;
    r->height = size.height;
    r->last = UINT32_MAX;
    r->generator = [[AVSampleBufferGenerator alloc] initWithAsset:asset timebase:NULL];
    r->request = [[AVSampleBufferRequest alloc] initWithStartCursor:first];
    if (!r->generator || !r->request) return bs_video_fail("could not create video sample reader");

    NSDictionary *spec = @{ (NSString *)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES };
    NSDictionary *output = @{
        (NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
        (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
    };
    atomic_init(&r->decode_error, noErr);
    VTDecompressionOutputCallbackRecord callback = { output_cb, &r->decode_error };
    OSStatus status = VTDecompressionSessionCreate(NULL, format, (__bridge CFDictionaryRef)spec,
        (__bridge CFDictionaryRef)output, &callback, &r->decoder);
    if (status) return bs_video_status("could not create video decoder", status);
    meta[0] = r->width;
    meta[1] = r->height;
    meta[6] = kCVPixelFormatType_32BGRA;
    meta[7] = [track hasMediaCharacteristic:AVMediaCharacteristicContainsAlphaChannel];
    r->has_alpha = meta[7] != 0;
    CFPropertyListRef alpha = CMFormatDescriptionGetExtension(format, kCMFormatDescriptionExtension_AlphaChannelMode);
    r->premultiplied = !alpha || CFEqual(alpha, kCMFormatDescriptionAlphaChannelMode_PremultipliedAlpha);
    meta[8] = CMFormatDescriptionGetMediaSubType(format);
    r->orientation = video_orientation(track.preferredTransform);
    if (r->orientation != BS_VIDEO_UNSUPPORTED) {
        bool swap = (r->orientation & 1u) != 0;
        r->display_width = swap ? r->height : r->width;
        r->display_height = swap ? r->width : r->height;
    }
    meta[10] = r->display_width;
    meta[11] = r->display_height;
    meta[12] = r->orientation;
    return true;
}

#pragma GCC visibility pop
