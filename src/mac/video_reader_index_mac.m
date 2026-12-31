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
            .sync = (r->is_png || cursor.currentSampleSyncInfo.sampleIsFullSync) ? i : UINT32_MAX };
    }

    // A CRA can precede leading B pictures in decode order but follow them on screen.
    // Those pictures need the *previous* sync point. Determine it in presentation order,
    // including the reference pictures trimmed off the front by the movie edit.
    // The first full sync can itself decode leading pictures displayed before it.
    // Preserve its decode-order entry before sorting; a non-sync start stays invalid.
    uint32_t sync = frames[0].sync;
    qsort(frames, r->samples, sizeof(*frames), compare_pts);
    CMTime origin = kCMTimeInvalid;
    for (uint32_t i = 0; i < r->samples; ++i) {
        BsVideoFrame f = frames[i];
        if (f.sync != UINT32_MAX) sync = f.decode;
        CMTime pts = CMTimeMake(f.pts, scale);
        // Drop pre-roll samples strictly before the edit's media_time (keeping their sync point
        // above) and rebase visible timestamps to the first kept sample, matching FFmpeg's
        // edit-list trimming and the Linux reader when media_time falls between two frames.
        if (CMTimeCompare(pts, range.start) < 0) continue;
        if (CMTimeCompare(pts, end) >= 0) break;
        if (sync > f.decode) return bs_video_fail("video picture has no preceding sync sample");
        f.sync = sync;
        if (sync < f.decode) r->has_inter = true;
        if (!r->count) origin = pts;
        CMTime t = CMTimeConvertScale(CMTimeSubtract(pts, origin), NSEC_PER_SEC,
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

// Bounded RBSP bit reader that strips H.264 emulation-prevention bytes (00 00 03 00..03)
// in place without allocating.
typedef struct {
    const uint8_t *data;
    size_t size, pos;
    uint8_t byte, left, zeros;
    bool eof;
} RbspBits;

static uint32_t rbsp_bit(RbspBits *b) {
    if (!b->left) {
        if (b->pos < b->size && b->zeros >= 2 && b->data[b->pos] == 3 &&
            b->pos + 1 < b->size && b->data[b->pos + 1] <= 3) {
            b->pos++;
            b->zeros = 0;
        }
        if (b->pos >= b->size) {
            b->eof = true;
            return 0;
        }
        b->byte = b->data[b->pos++];
        b->zeros = b->byte == 0 ? (uint8_t)(b->zeros < 2 ? b->zeros + 1 : 2) : 0;
        b->left = 8;
    }
    return (b->byte >> --b->left) & 1u;
}

static uint32_t rbsp_u(RbspBits *b, uint32_t n) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < n; ++i) v = (v << 1) | rbsp_bit(b);
    return v;
}

static uint32_t rbsp_ue(RbspBits *b) {
    uint32_t zeros = 0;
    while (!b->eof && !rbsp_bit(b)) {
        if (++zeros >= 31) {
            b->eof = true;
            return 0;
        }
    }
    if (b->eof) return 0;
    return zeros ? ((1u << zeros) - 1u + rbsp_u(b, zeros)) : 0;
}

static int32_t rbsp_se(RbspBits *b) {
    uint32_t code = rbsp_ue(b);
    return (code & 1u) ? (int32_t)((code + 1u) >> 1) : -(int32_t)(code >> 1);
}

static bool h264_profile_has_chroma(uint32_t p) {
    return p == 100 || p == 110 || p == 122 || p == 244 || p == 44 || p == 83 ||
           p == 86 || p == 118 || p == 128 || p == 138 || p == 139 || p == 134 || p == 135;
}

// Parse an H.264 SPS (ITU-T H.264 7.3.2.1.1 / Annex E.1.1) for 8-bit joint-plane 4:4:4
// and return its VUI matrix_coefficients and video_full_range_flag (-1 when omitted).
static bool h264_sps_444_8bit(const uint8_t *nal, size_t size, int *matrix, int *full_range) {
    if (size < 4) return false;
    RbspBits b = { .data = nal + 1, .size = size - 1 };
    uint32_t profile = rbsp_u(&b, 8);
    (void)rbsp_u(&b, 16); // constraint flags + level_idc
    (void)rbsp_ue(&b);    // seq_parameter_set_id
    if (!h264_profile_has_chroma(profile)) return false;
    if (rbsp_ue(&b) != 3) return false; // chroma_format_idc == 3 (4:4:4)
    if (rbsp_bit(&b) != 0) return false; // separate_colour_plane_flag
    if (rbsp_ue(&b) != 0 || rbsp_ue(&b) != 0) return false; // 8-bit luma and chroma
    (void)rbsp_bit(&b); // qpprime_y_zero_transform_bypass_flag
    if (rbsp_bit(&b)) { // seq_scaling_matrix_present_flag (12 lists for 4:4:4)
        for (uint32_t i = 0; i < 12; ++i) {
            if (!rbsp_bit(&b)) continue;
            uint32_t count = i < 6 ? 16u : 64u;
            int32_t last = 8, next = 8;
            for (uint32_t j = 0; j < count; ++j) {
                if (next != 0) {
                    int32_t delta = rbsp_se(&b);
                    if (delta < -128 || delta > 127) return false;
                    next = (last + delta + 256) & 255;
                }
                last = next ? next : last;
            }
        }
    }
    (void)rbsp_ue(&b); // log2_max_frame_num_minus4
    uint32_t poc_type = rbsp_ue(&b);
    if (poc_type == 0) {
        (void)rbsp_ue(&b); // log2_max_pic_order_cnt_lsb_minus4
    } else if (poc_type == 1) {
        (void)rbsp_bit(&b); // delta_pic_order_always_zero_flag
        (void)rbsp_se(&b);  // offset_for_non_ref_pic
        (void)rbsp_se(&b);  // offset_for_top_to_bottom_field
        uint32_t cycle = rbsp_ue(&b);
        if (cycle > 255) return false;
        for (uint32_t i = 0; i < cycle; ++i) (void)rbsp_se(&b);
    } else if (poc_type > 2) {
        return false;
    }
    (void)rbsp_ue(&b);  // max_num_ref_frames
    (void)rbsp_bit(&b); // gaps_in_frame_num_value_allowed_flag
    (void)rbsp_ue(&b);  // pic_width_in_mbs_minus1
    (void)rbsp_ue(&b);  // pic_height_in_map_units_minus1
    if (!rbsp_bit(&b)) (void)rbsp_bit(&b); // frame_mbs_only_flag / mb_adaptive_frame_field_flag
    (void)rbsp_bit(&b); // direct_8x8_inference_flag
    if (rbsp_bit(&b)) { // frame_cropping_flag
        for (uint32_t i = 0; i < 4; ++i) (void)rbsp_ue(&b);
    }
    *matrix = -1;
    *full_range = -1;
    if (rbsp_bit(&b)) { // vui_parameters_present_flag
        if (rbsp_bit(&b) && rbsp_u(&b, 8) == 255) (void)rbsp_u(&b, 32); // Extended_SAR
        if (rbsp_bit(&b)) (void)rbsp_bit(&b); // overscan_appropriate_flag
        if (rbsp_bit(&b)) { // video_signal_type_present_flag
            (void)rbsp_u(&b, 3); // video_format
            *full_range = (int)rbsp_bit(&b);
            if (rbsp_bit(&b)) { // colour_description_present_flag
                (void)rbsp_u(&b, 16); // colour_primaries + transfer_characteristics
                *matrix = (int)rbsp_u(&b, 8);
            }
        }
    }
    return !b.eof;
}

// Read an explicit nclc/nclx `colr` box from the 86-byte VisualSampleEntry /
// QuickTime ImageDescription, leaving outputs at -1 when absent or unspecified (2).
static void sample_entry_colr(CMVideoFormatDescriptionRef format, int *matrix, int *full_range) {
    *matrix = -1;
    *full_range = -1;
    CFPropertyListRef raw = CMFormatDescriptionGetExtension(
        format, kCMFormatDescriptionExtension_VerbatimSampleDescription);
    if (!raw) raw = CMFormatDescriptionGetExtension(
        format, kCMFormatDescriptionExtension_VerbatimISOSampleEntry);
    if (!raw || CFGetTypeID(raw) != CFDataGetTypeID()) return;
    CFDataRef data = (CFDataRef)raw;
    size_t len = (size_t)CFDataGetLength(data);
    const uint8_t *p = CFDataGetBytePtr(data);
    if (!p || len < 86) return;
    for (size_t off = 86; off + 8 <= len;) {
        uint32_t box = ((uint32_t)p[off] << 24) | ((uint32_t)p[off + 1] << 16) |
                       ((uint32_t)p[off + 2] << 8) | p[off + 3];
        size_t size = box ? box : (len - off);
        if (size < 8 || size > len - off) break;
        if (memcmp(p + off + 4, "colr", 4) == 0 && size >= 18) {
            const uint8_t *c = p + off + 8;
            bool nclc = memcmp(c, "nclc", 4) == 0;
            bool nclx = memcmp(c, "nclx", 4) == 0 && size >= 19;
            if (nclc || nclx) {
                uint16_t m = (uint16_t)(((uint16_t)c[8] << 8) | c[9]);
                if (m != 2) *matrix = (int)m;
                if (nclx) *full_range = (c[10] & 0x80u) ? 1 : 0;
                return;
            }
        }
        off += size;
    }
}

// CoreMedia has no identity YCbCrMatrix value, so VideoToolbox guesses BT.601/BT.709 for
// H.264 gbrp (matrix_coefficients == 0, e.g. libx264rgb) and corrupts 32BGRA output.
// Detect 8-bit full-range 4:4:4 identity-matrix H.264 so we can decode raw `444f` planes
// (Y=G, Cb=B, Cr=R) and pack BGRA without any YCbCr matrix conversion.
static bool video_is_h264_gbr8(CMVideoFormatDescriptionRef format) {
    if (CMFormatDescriptionGetMediaSubType(format) != kCMVideoCodecType_H264) return false;
    if (CMFormatDescriptionGetExtension(format, kCMFormatDescriptionExtension_YCbCrMatrix))
        return false;
    int colr_matrix = -1, colr_full = -1;
    sample_entry_colr(format, &colr_matrix, &colr_full);
    if (colr_matrix > 0) return false;
    CFPropertyListRef ext_full = CMFormatDescriptionGetExtension(
        format, kCMFormatDescriptionExtension_FullRangeVideo);
    bool cm_full = ext_full && CFEqual(ext_full, kCFBooleanTrue);

    size_t count = 0;
    const uint8_t *nal = NULL;
    size_t nal_size = 0;
    if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, 0, &nal, &nal_size, &count, NULL))
        return false;
    bool saw_sps = false;
    for (size_t i = 0; i < count; ++i) {
        if (i && CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, i, &nal, &nal_size, NULL, NULL))
            return false;
        if (!nal || !nal_size || (nal[0] & 0x1fu) != 7u) continue;
        int sps_matrix = -1, sps_full = -1;
        if (!h264_sps_444_8bit(nal, nal_size, &sps_matrix, &sps_full)) return false;
        int matrix = colr_matrix >= 0 ? colr_matrix : sps_matrix;
        bool full = colr_full >= 0 ? colr_full != 0 : (sps_full >= 0 ? sps_full != 0 : cm_full);
        if (matrix != 0 || !full) return false;
        saw_sps = true;
    }
    return saw_sps;
}

// True when a track carries more than 8 bits per component and should decode to
// 16-bit 64RGBALE when bound onto a deep (float) canvas.
static bool video_is_deep(CMVideoFormatDescriptionRef format) {
    CFPropertyListRef bpc_ref = CMFormatDescriptionGetExtension(format, kCMFormatDescriptionExtension_BitsPerComponent);
    if (bpc_ref && CFGetTypeID(bpc_ref) == CFNumberGetTypeID()) {
        int bpc = 0;
        if (CFNumberGetValue((CFNumberRef)bpc_ref, kCFNumberIntType, &bpc) && bpc > 0)
            return bpc > 8;
    }
    // QuickTime reserves depths 33..40 for 1..8-bit grayscale; 48+ is 16-bit RGB/RGBA.
    CFPropertyListRef depth_ref = CMFormatDescriptionGetExtension(format, kCMFormatDescriptionExtension_Depth);
    if (depth_ref && CFGetTypeID(depth_ref) == CFNumberGetTypeID()) {
        int depth = 0;
        if (CFNumberGetValue((CFNumberRef)depth_ref, kCFNumberIntType, &depth) && depth >= 48)
            return true;
    }
    switch (CMFormatDescriptionGetMediaSubType(format)) {
    case kCMVideoCodecType_AppleProRes4444:
    case kCMVideoCodecType_AppleProRes4444XQ:
    case kCMVideoCodecType_AppleProRes422HQ:
    case kCMVideoCodecType_AppleProRes422:
    case kCMVideoCodecType_AppleProRes422LT:
    case kCMVideoCodecType_AppleProRes422Proxy:
        return true;
    default:
        return false;
    }
}

OSStatus bs_video_create_decoder(BsVideoReader *r, OSType pixel_format,
                                 VTDecompressionOutputCallback output_cb, VTDecompressionSessionRef *out) {
    NSDictionary *spec = @{ (NSString *)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES };
    NSDictionary *output = @{
        (NSString *)kCVPixelBufferPixelFormatTypeKey: @(pixel_format),
        (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
    };
    VTDecompressionOutputCallbackRecord callback = { output_cb, (__bridge void *)r };
    return VTDecompressionSessionCreate(NULL, r->format, (__bridge CFDictionaryRef)spec,
                                        (__bridge CFDictionaryRef)output, &callback, out);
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
    if (!track) {
        NSString *ext = url.pathExtension.lowercaseString;
        if ([ext isEqualToString:@"mkv"] || [ext isEqualToString:@"mk3d"] || [ext isEqualToString:@"webm"]) {
            return bs_video_fail(bs_ns_error_text(
                @"no readable video track (AVFoundation does not support Matroska/WebM; remux to MP4 or MOV)",
                load_error).UTF8String);
        }
        return bs_video_fail(bs_ns_error_text(@"no readable video track", load_error).UTF8String);
    }
    if (!track.canProvideSampleCursors || track.formatDescriptions.count != 1)
        return bs_video_fail("unsupported video codec, container or format change");
    CMVideoFormatDescriptionRef format = (__bridge CMVideoFormatDescriptionRef)track.formatDescriptions.firstObject;
    // macOS reports isDecodable == NO for 'png '-in-MOV; decode its self-contained
    // all-intra PNG samples directly via ImageIO instead of VideoToolbox.
    bool is_png = CMFormatDescriptionGetMediaSubType(format) == BS_VIDEO_CODEC_PNG;
    if (!track.isDecodable && !is_png)
        return bs_video_fail("unsupported video codec, container or format change");

    AVSampleCursor *first = [track makeSampleCursorAtFirstSampleInDecodeOrder];
    if (!first) return bs_video_fail("empty video sample table");
    CMVideoDimensions size = CMVideoFormatDescriptionGetDimensions(format);
    if (size.width <= 0 || size.height <= 0 || size.width > 16384 || size.height > 16384 ||
        (is_png && (uint64_t)size.width * (uint64_t)size.height > BS_VIDEO_PNG_MAX_PIXELS))
        return bs_video_fail("video dimensions out of supported range");
    r->is_png = is_png;
    uint32_t limit = probe ? BS_VIDEO_PROBE_SAMPLES : BS_VIDEO_MAX_SAMPLES;
    if (!video_index(r, track, first, attrs.fileSize, limit, meta)) return false;
    if (probe) return true;
    r->width = size.width;
    r->height = size.height;
    r->last = UINT32_MAX;
    r->generator = [[AVSampleBufferGenerator alloc] initWithAsset:asset timebase:NULL];
    r->request = [[AVSampleBufferRequest alloc] initWithStartCursor:first];
    if (!r->generator || !r->request) return bs_video_fail("could not create video sample reader");

    r->gbr_444 = video_is_h264_gbr8(format);
    r->gbr_lock = OS_UNFAIR_LOCK_INIT;
    if (r->gbr_444) {
        NSDictionary *bgra_attrs = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (NSString *)kCVPixelBufferWidthKey: @(r->width),
            (NSString *)kCVPixelBufferHeightKey: @(r->height),
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
        };
        CVReturn pool_status = CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)bgra_attrs, &r->gbr_pool);
        if (pool_status) return bs_video_status("could not create RGB video buffer pool", pool_status);
    }
    bool png_deep = false, png_alpha = false;
    if (is_png) {
        // Muxers often record Depth = 24 and omit alpha metadata on rgb48be/rgba64be
        // PNG-in-MOV tracks, so inspect the first sample's IHDR and tRNS chunks.
        NSError *png_error = nil;
        CMSampleBufferRef sample = [r->generator createSampleBufferForRequest:r->request error:&png_error];
        if (!sample || !CMSampleBufferDataIsReady(sample) || CMSampleBufferGetNumSamples(sample) != 1) {
            if (sample) CFRelease(sample);
            return bs_video_fail(bs_ns_error_text(@"could not read PNG video sample", png_error).UTF8String);
        }
        bool ok = bs_video_png_probe(sample, r->width, r->height, &png_deep, &png_alpha);
        CFRelease(sample);
        if (!ok) return false;
    }
    r->format = (CMVideoFormatDescriptionRef)CFRetain(format);
    r->deep_capable = !r->gbr_444 && (video_is_deep(format) || png_deep);
    CFPropertyListRef tf = CMFormatDescriptionGetExtension(format, kCMFormatDescriptionExtension_TransferFunction);
    r->linear_transfer = tf && CFEqual(tf, kCMFormatDescriptionTransferFunction_Linear);
    r->decode_format = r->gbr_444 ? kCVPixelFormatType_444YpCbCr8BiPlanarFullRange : kCVPixelFormatType_32BGRA;
    atomic_init(&r->decode_error, noErr);
    if (!is_png) {
        OSStatus status = bs_video_create_decoder(r, r->decode_format, output_cb, &r->decoder);
        if (status) return bs_video_status("could not create video decoder", status);
    }
    meta[0] = r->width;
    meta[1] = r->height;
    meta[6] = kCVPixelFormatType_32BGRA;
    meta[7] = png_alpha || [track hasMediaCharacteristic:AVMediaCharacteristicContainsAlphaChannel];
    r->has_alpha = meta[7] != 0;
    CFPropertyListRef alpha = CMFormatDescriptionGetExtension(format, kCMFormatDescriptionExtension_AlphaChannelMode);
    r->premultiplied = !is_png && (!alpha || CFEqual(alpha, kCMFormatDescriptionAlphaChannelMode_PremultipliedAlpha));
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
    r->source_path = [name copy];
    r->owner = pthread_self();
    return true;
}

uint64_t bs_video_copy_path(BsVideoReader *r, uint8_t *out, uint64_t cap) {
    if (!r || !r->source_path || !pthread_equal(r->owner, pthread_self())) return 0;
    const char *utf8 = r->source_path.UTF8String;
    if (!utf8) return 0;
    size_t len = strlen(utf8);
    if (len && out && cap >= (uint64_t)len) memcpy(out, utf8, len);
    return (uint64_t)len;
}

#pragma GCC visibility pop
