// Native macOS MP4/MOV reader for bloodshot frames (AVFoundation/CoreMedia/CoreVideo).
// Verifies the constant-rate H.264 presentation grid, streams planar float32 AAC
// samples with priming/padding trimmed by AVAssetReader, and decodes RGB24 frames.
// Selection, sample windows, peaks and layout live in Blood.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)
#define FRAMES_EXPORT __attribute__((visibility("default")))

enum {
    FRAMES_MAX_VIDEO_SIDE = 8192,
    FRAMES_MAX_VIDEO_PIXELS = 40000000,
    FRAMES_MAX_COUNT = 2000000,
    FRAMES_MAX_RATE = 192000,
    FRAMES_MAX_CHANNELS = 8,
};

static const int64_t FRAMES_MAX_TICKS = INT64_C(1) << 40;
static const int64_t FRAMES_LOAD_TIMEOUT_NS = 10LL * NSEC_PER_SEC;

static _Thread_local char problem[256];

static int set_error(const char *message) {
    snprintf(problem, sizeof(problem), "%s", message);
    return 0;
}

__attribute__((visibility("hidden")))
@interface BsFramesMovie : NSObject {
@package
    AVURLAsset *asset;
    AVAssetTrack *video;
    AVAssetTrack *audio;

    uint32_t width;
    uint32_t height;
    uint64_t count;
    int64_t origin;
    int64_t duration;
    int64_t step;
    int32_t clock;
    int64_t media_to_track;

    uint32_t rate;
    uint32_t channels;

    uint8_t *seen;
    uint64_t needed;
    uint64_t verified;

    AVAssetReader *audio_reader;
    AVAssetReaderTrackOutput *audio_out;
    bool finished_audio;
    float *pending_pcm;
    size_t pending_cap;
    size_t pending_len;
    size_t pending_off;
    uint64_t pending_pts;

    AVAssetReader *video_reader;
    AVAssetReaderTrackOutput *video_out;
    uint32_t out_width;
    uint32_t out_height;
    int64_t last;
    CVPixelBufferRef last_pixel;
}
- (void)shutdown;
@end

@implementation BsFramesMovie
- (void)shutdown {
    if (audio_reader) {
        [audio_reader cancelReading];
        audio_reader = nil;
    }
    audio_out = nil;
    if (video_reader) {
        [video_reader cancelReading];
        video_reader = nil;
    }
    video_out = nil;
    if (last_pixel) {
        CVPixelBufferRelease(last_pixel);
        last_pixel = NULL;
    }
    free(pending_pcm);
    pending_pcm = NULL;
    pending_cap = 0;
    pending_len = 0;
    pending_off = 0;
    free(seen);
    seen = NULL;
    audio = nil;
    video = nil;
    asset = nil;
}

- (void)dealloc {
    [self shutdown];
}
@end

static bool looks_like_isobmff(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    uint8_t hdr[8];
    size_t got = fread(hdr, 1, sizeof(hdr), fp);
    fclose(fp);
    if (got != sizeof(hdr)) return false;
    static const char *const boxes[] = {"ftyp", "moov", "mdat", "free", "skip", "wide", "pnot"};
    for (size_t i = 0; i < sizeof(boxes) / sizeof(boxes[0]); ++i) {
        if (memcmp(hdr + 4, boxes[i], 4) == 0) return true;
    }
    return false;
}

static bool time_to_ticks_exact(CMTime t, int32_t scale, int64_t *out) {
    if (!CMTIME_IS_NUMERIC(t) || t.timescale <= 0 || scale <= 0) return false;
    __int128 num = (__int128)t.value * (__int128)scale;
    if (num % t.timescale != 0) return false;
    __int128 q = num / t.timescale;
    if (q < INT64_MIN || q > INT64_MAX) return false;
    *out = (int64_t)q;
    return true;
}

static bool time_to_ticks_round(CMTime t, int32_t scale, int64_t *out) {
    if (!CMTIME_IS_NUMERIC(t) || t.timescale <= 0 || scale <= 0) return false;
    CMTime c = CMTimeConvertScale(t, scale, kCMTimeRoundingMethod_RoundHalfAwayFromZero);
    if (!CMTIME_IS_NUMERIC(c)) return false;
    *out = c.value;
    return true;
}

static bool is_identity_transform(CGAffineTransform t) {
    const double eps = 1e-6;
    return fabs(t.a - 1.0) < eps && fabs(t.b) < eps &&
           fabs(t.c) < eps && fabs(t.d - 1.0) < eps &&
           fabs(t.tx) < eps && fabs(t.ty) < eps;
}

static bool is_square_par(CFPropertyListRef ext) {
    if (!ext) return true;
    if (CFGetTypeID(ext) != CFDictionaryGetTypeID()) return false;
    CFDictionaryRef dict = (CFDictionaryRef)ext;
    CFNumberRef h_num = CFDictionaryGetValue(dict, kCMFormatDescriptionKey_PixelAspectRatioHorizontalSpacing);
    CFNumberRef v_num = CFDictionaryGetValue(dict, kCMFormatDescriptionKey_PixelAspectRatioVerticalSpacing);
    if (!h_num || !v_num) return true;
    int64_t h = 0;
    int64_t v = 0;
    if (!CFNumberGetValue(h_num, kCFNumberSInt64Type, &h) ||
        !CFNumberGetValue(v_num, kCFNumberSInt64Type, &v)) {
        return false;
    }
    return h == 0 || h == v;
}

static bool is_sdr_progressive_8bit_420(CMFormatDescriptionRef fmt) {
    CFPropertyListRef trc = CMFormatDescriptionGetExtension(fmt, kCMFormatDescriptionExtension_TransferFunction);
    if (trc && (CFEqual(trc, kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ) ||
                CFEqual(trc, kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG))) {
        return false;
    }
    CFPropertyListRef pri = CMFormatDescriptionGetExtension(fmt, kCMFormatDescriptionExtension_ColorPrimaries);
    if (pri && CFEqual(pri, kCMFormatDescriptionColorPrimaries_ITU_R_2020)) {
        return false;
    }
    CFPropertyListRef fields = CMFormatDescriptionGetExtension(fmt, kCMFormatDescriptionExtension_FieldCount);
    if (fields && CFGetTypeID(fields) == CFNumberGetTypeID()) {
        int64_t fc = 0;
        if (CFNumberGetValue((CFNumberRef)fields, kCFNumberSInt64Type, &fc) && fc > 1) {
            return false;
        }
    }
    CFPropertyListRef bpc = CMFormatDescriptionGetExtension(fmt, kCMFormatDescriptionExtension_BitsPerComponent);
    if (bpc && CFGetTypeID(bpc) == CFNumberGetTypeID()) {
        int64_t bits = 0;
        if (CFNumberGetValue((CFNumberRef)bpc, kCFNumberSInt64Type, &bits) && bits != 8) {
            return false;
        }
    }
    // Inspect avcC profile indication to reject 10-bit / 4:2:2 / 4:4:4 H.264 profiles.
    CFPropertyListRef atoms = CMFormatDescriptionGetExtension(
        fmt, kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms);
    if (atoms && CFGetTypeID(atoms) == CFDictionaryGetTypeID()) {
        CFDataRef avcc = CFDictionaryGetValue((CFDictionaryRef)atoms, CFSTR("avcC"));
        if (avcc && CFGetTypeID(avcc) == CFDataGetTypeID() && CFDataGetLength(avcc) >= 4) {
            const uint8_t *bytes = CFDataGetBytePtr(avcc);
            uint8_t profile = bytes[1];
            if (profile != 66 && profile != 77 && profile != 88 && profile != 100) {
                return false;
            }
        }
    }
    return true;
}

static bool load_first_track(AVURLAsset *asset, AVMediaType type, AVAssetTrack **out) {
    *out = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block AVAssetTrack *found = nil;
    __block NSError *err = nil;
    [asset loadTracksWithMediaType:type completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *e) {
        found = tracks.firstObject;
        err = e;
        dispatch_semaphore_signal(sem);
    }];
    if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, FRAMES_LOAD_TIMEOUT_NS)) != 0) {
        return false;
    }
    if (err) return false;
    *out = found;
    return true;
}

static bool load_video_timing(BsFramesMovie *m) {
    AVAssetTrack *v = m->video;
    if (!v.canProvideSampleCursors) return false;
    int32_t clock = v.naturalTimeScale;
    if (clock <= 0) return false;

    // Require one active, 1:1 edit segment (optionally preceded by an empty delay segment)
    // so media-time sample cursors map linearly onto the track presentation clock.
    NSArray<AVAssetTrackSegment *> *segments = v.segments;
    AVAssetTrackSegment *active = nil;
    for (AVAssetTrackSegment *seg in segments) {
        if (seg.isEmpty) {
            if (active) return false;
            continue;
        }
        if (active) return false;
        active = seg;
    }

    int64_t origin = 0;
    int64_t duration = 0;
    int64_t src_start = 0;
    if (active) {
        int64_t src_dur = 0;
        if (!time_to_ticks_exact(active.timeMapping.target.start, clock, &origin) ||
            !time_to_ticks_exact(active.timeMapping.target.duration, clock, &duration) ||
            !time_to_ticks_exact(active.timeMapping.source.start, clock, &src_start) ||
            !time_to_ticks_exact(active.timeMapping.source.duration, clock, &src_dur) ||
            src_dur != duration) {
            return false;
        }
    } else {
        if (!time_to_ticks_exact(v.timeRange.start, clock, &origin) ||
            !time_to_ticks_exact(v.timeRange.duration, clock, &duration)) {
            return false;
        }
    }

    AVSampleCursor *cursor = [v makeSampleCursorAtFirstSampleInDecodeOrder];
    if (!cursor) return false;
    int64_t stepped = [cursor stepInDecodeOrderByCount:(int64_t)FRAMES_MAX_COUNT];
    if (stepped < 0 || stepped >= (int64_t)FRAMES_MAX_COUNT) return false;
    uint64_t count = (uint64_t)stepped + 1u;

    if (origin < 0 || origin > FRAMES_MAX_TICKS ||
        duration <= 0 || duration > FRAMES_MAX_TICKS ||
        duration % (int64_t)count != 0) {
        return false;
    }

    m->clock = clock;
    m->origin = origin;
    m->duration = duration;
    m->count = count;
    m->step = duration / (int64_t)count;
    m->media_to_track = origin - src_start;
    return true;
}

static bool start_audio_reader(BsFramesMovie *m) {
    NSError *err = nil;
    AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:m->asset error:&err];
    if (!reader || err) return false;
    NSDictionary *settings = @{
        AVFormatIDKey: @(kAudioFormatLinearPCM),
        AVSampleRateKey: @(m->rate),
        AVNumberOfChannelsKey: @(m->channels),
        AVLinearPCMBitDepthKey: @32,
        AVLinearPCMIsFloatKey: @YES,
        AVLinearPCMIsBigEndianKey: @NO,
        AVLinearPCMIsNonInterleaved: @YES,
    };
    AVAssetReaderTrackOutput *out = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:m->audio
                                                                              outputSettings:settings];
    out.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:out]) return false;
    [reader addOutput:out];
    if (![reader startReading]) return false;
    m->audio_reader = reader;
    m->audio_out = out;
    return true;
}

static bool open_streams(BsFramesMovie *m, const char *path, bool sound) {
    if (!looks_like_isobmff(path)) return set_error("cannot open local MP4/MOV");
    NSString *ns_path = [NSString stringWithUTF8String:path];
    if (!ns_path) return set_error("invalid movie path");
    NSURL *url = [NSURL fileURLWithPath:ns_path isDirectory:NO];
    // Forbid all external media references, matching enable_drefs=0 in movie.c.
    m->asset = [AVURLAsset URLAssetWithURL:url options:@{
        AVURLAssetPreferPreciseDurationAndTimingKey: @YES,
        AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll),
    }];
    if (!m->asset) return set_error("cannot open local MP4/MOV");

    AVAssetTrack *v = nil;
    if (!load_first_track(m->asset, AVMediaTypeVideo, &v)) {
        return set_error("cannot open local MP4/MOV");
    }
    if (!v || !v.isDecodable || v.formatDescriptions.count != 1) {
        return set_error("expected H.264 video in MP4/MOV; try bloodshot review");
    }
    CMFormatDescriptionRef vfmt = (__bridge CMFormatDescriptionRef)v.formatDescriptions.firstObject;
    if (CMFormatDescriptionGetMediaSubType(vfmt) != kCMVideoCodecType_H264) {
        return set_error("expected H.264 video in MP4/MOV; try bloodshot review");
    }
    CMVideoDimensions dim = CMVideoFormatDescriptionGetDimensions(vfmt);
    CFPropertyListRef par = CMFormatDescriptionGetExtension(vfmt, kCMFormatDescriptionExtension_PixelAspectRatio);
    if (dim.width < 2 || dim.width > FRAMES_MAX_VIDEO_SIDE ||
        dim.height < 2 || dim.height > FRAMES_MAX_VIDEO_SIDE ||
        (int64_t)dim.width * dim.height > FRAMES_MAX_VIDEO_PIXELS ||
        (dim.width % 2) != 0 || (dim.height % 2) != 0 ||
        !is_square_par(par) || !is_identity_transform(v.preferredTransform) ||
        !is_identity_transform(m->asset.preferredTransform)) {
        return set_error("expected unrotated, even-sized, square-pixel video; try bloodshot review");
    }
    if (!is_sdr_progressive_8bit_420(vfmt)) {
        return set_error("expected progressive SDR 8-bit 4:2:0 video; try bloodshot review");
    }

    m->video = v;
    m->width = (uint32_t)dim.width;
    m->height = (uint32_t)dim.height;
    m->last = -1;
    if (!load_video_timing(m)) {
        return set_error("expected indexed constant-rate video (up to 2000000 frames); try bloodshot review");
    }

    if (sound) {
        AVAssetTrack *a = nil;
        if (!load_first_track(m->asset, AVMediaTypeAudio, &a)) {
            return set_error("cannot open local MP4/MOV");
        }
        if (a) {
            if (!a.isDecodable || a.formatDescriptions.count != 1) {
                return set_error("expected AAC on its sample clock; use --no-audio or bloodshot review");
            }
            CMFormatDescriptionRef afmt = (__bridge CMFormatDescriptionRef)a.formatDescriptions.firstObject;
            const AudioStreamBasicDescription *asbd = CMAudioFormatDescriptionGetStreamBasicDescription(afmt);
            int32_t rate = a.naturalTimeScale;
            if (!asbd || asbd->mFormatID != kAudioFormatMPEG4AAC ||
                rate <= 0 || rate > FRAMES_MAX_RATE ||
                asbd->mSampleRate != (Float64)rate ||
                asbd->mChannelsPerFrame < 1 || asbd->mChannelsPerFrame > FRAMES_MAX_CHANNELS) {
                return set_error("expected AAC on its sample clock; use --no-audio or bloodshot review");
            }
            m->audio = a;
            m->rate = (uint32_t)rate;
            m->channels = (uint32_t)asbd->mChannelsPerFrame;
            if (!start_audio_reader(m)) {
                return set_error("cannot open AAC decoder");
            }
        }
    }
    m->finished_audio = (m->audio == nil);
    return true;
}

// Verify every presentation slot in [0, needed) directly from the sample table,
// recording sync pictures (2) and non-sync pictures (1) for GOP-aligned seeks.
static bool verify_video_grid(BsFramesMovie *m, uint64_t needed) {
    AVSampleCursor *cursor = [m->video makeSampleCursorAtFirstSampleInDecodeOrder];
    if (!cursor) return set_error("incomplete video timestamp grid");
    for (uint64_t i = 0; i < m->count && m->verified < needed; ++i) {
        int64_t media_pts = 0;
        int64_t dur = 0;
        if (!time_to_ticks_exact(cursor.presentationTimeStamp, m->clock, &media_pts) ||
            !time_to_ticks_exact(cursor.currentSampleDuration, m->clock, &dur)) {
            return set_error("video is off the constant-rate grid; try bloodshot review");
        }
        int64_t pts = media_pts + m->media_to_track;
        if (pts < m->origin || pts >= m->origin + m->duration ||
            dur != m->step || (pts - m->origin) % m->step != 0) {
            return set_error("video is off the constant-rate grid; try bloodshot review");
        }
        uint64_t ordinal = (uint64_t)((pts - m->origin) / m->step);
        if (ordinal < needed) {
            if (m->seen[ordinal]) return set_error("duplicate video timestamp");
            AVSampleCursorSyncInfo sync = cursor.currentSampleSyncInfo;
            m->seen[ordinal] = sync.sampleIsFullSync ? 2u : 1u;
            m->verified++;
        }
        if (m->verified < needed && i + 1u < m->count) {
            if ([cursor stepInDecodeOrderByCount:1] != 1) {
                return set_error("incomplete video timestamp grid");
            }
        }
    }
    if (m->verified != needed) return set_error("incomplete video timestamp grid");
    return true;
}

static bool fill_pending_audio(BsFramesMovie *m) {
    for (;;) {
        CMSampleBufferRef sb = [m->audio_out copyNextSampleBuffer];
        if (!sb) {
            if (m->audio_reader.status == AVAssetReaderStatusCompleted) {
                m->finished_audio = true;
                return true;
            }
            set_error("AAC decode failed");
            return false;
        }
        CMItemCount num_samples = CMSampleBufferGetNumSamples(sb);
        if (num_samples <= 0) {
            CFRelease(sb);
            continue;
        }
        int64_t pts = 0;
        if (!time_to_ticks_round(CMSampleBufferGetPresentationTimeStamp(sb), (int32_t)m->rate, &pts) ||
            pts < 0) {
            CFRelease(sb);
            set_error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
            return false;
        }
        size_t abl_size = 0;
        OSStatus st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sb, &abl_size, NULL, 0, NULL, NULL,
            kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment, NULL);
        if (st != noErr || abl_size == 0) {
            CFRelease(sb);
            set_error("AAC decode failed");
            return false;
        }
        AudioBufferList *abl = malloc(abl_size);
        CMBlockBufferRef block = NULL;
        if (!abl) {
            CFRelease(sb);
            set_error("out of memory decoding AAC");
            return false;
        }
        st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sb, NULL, abl, abl_size, NULL, NULL,
            kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment, &block);
        if (st != noErr || abl->mNumberBuffers != m->channels) {
            if (block) CFRelease(block);
            free(abl);
            CFRelease(sb);
            set_error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
            return false;
        }
        size_t n = (size_t)num_samples;
        if (n > SIZE_MAX / (sizeof(float) * (size_t)m->channels)) {
            if (block) CFRelease(block);
            free(abl);
            CFRelease(sb);
            set_error("out of memory decoding AAC");
            return false;
        }
        size_t total = n * (size_t)m->channels;
        if (total > m->pending_cap) {
            float *grown = realloc(m->pending_pcm, total * sizeof(float));
            if (!grown) {
                if (block) CFRelease(block);
                free(abl);
                CFRelease(sb);
                set_error("out of memory decoding AAC");
                return false;
            }
            m->pending_pcm = grown;
            m->pending_cap = total;
        }
        bool ok = true;
        for (uint32_t c = 0; c < m->channels; ++c) {
            if (!abl->mBuffers[c].mData || abl->mBuffers[c].mDataByteSize < n * sizeof(float)) {
                ok = false;
                break;
            }
            memcpy(m->pending_pcm + (size_t)c * n, abl->mBuffers[c].mData, n * sizeof(float));
        }
        if (block) CFRelease(block);
        free(abl);
        CFRelease(sb);
        if (!ok) {
            set_error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
            return false;
        }
        m->pending_len = n;
        m->pending_off = 0;
        m->pending_pts = (uint64_t)pts;
        return true;
    }
}

static bool start_video_reader(BsFramesMovie *m, int64_t key_index, uint32_t width, uint32_t height) {
    if (m->video_reader) {
        [m->video_reader cancelReading];
        m->video_reader = nil;
    }
    m->video_out = nil;

    NSError *err = nil;
    AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:m->asset error:&err];
    if (!reader || err) return set_error("cannot initialize H.264 decoder and RGB conversion");

    CMTime start = CMTimeMake(m->origin + key_index * m->step, m->clock);
    reader.timeRange = CMTimeRangeMake(start, kCMTimePositiveInfinity);

    NSDictionary *settings = @{
        (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
        (__bridge NSString *)kCVPixelBufferWidthKey: @(width),
        (__bridge NSString *)kCVPixelBufferHeightKey: @(height),
    };
    AVAssetReaderTrackOutput *out = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:m->video
                                                                              outputSettings:settings];
    out.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:out]) {
        return set_error("cannot initialize H.264 decoder and RGB conversion");
    }
    [reader addOutput:out];
    if (![reader startReading]) {
        return set_error("cannot seek to a sync picture");
    }
    m->video_reader = reader;
    m->video_out = out;
    m->out_width = width;
    m->out_height = height;
    return true;
}

static bool decode_picture(BsFramesMovie *m, int64_t index, uint32_t width, uint32_t height) {
    if (m->last == index && m->last_pixel && m->out_width == width && m->out_height == height) {
        return true;
    }
    int64_t key = index;
    while (key > 0 && m->seen[key] != 2u && key != m->last) --key;
    bool need_restart = !m->video_reader || m->out_width != width || m->out_height != height ||
                        m->last < 0 || index < m->last || (key > m->last && index > m->last + 1);
    if (need_restart) {
        if (m->seen[key] != 2u) {
            while (key > 0 && m->seen[key] != 2u) --key;
            if (m->seen[key] != 2u) return set_error("cannot seek to a sync picture");
        }
        m->last = -1;
        if (!start_video_reader(m, key, width, height)) return false;
    }

    m->last = -1;
    int64_t wanted = m->origin + index * m->step;
    for (;;) {
        CMSampleBufferRef sb = [m->video_out copyNextSampleBuffer];
        if (!sb) return set_error("missing or invalid video frame");
        int64_t pts = 0;
        if (!time_to_ticks_round(CMSampleBufferGetPresentationTimeStamp(sb), m->clock, &pts) ||
            pts > wanted) {
            CFRelease(sb);
            return set_error("decoded frame disagrees with presentation clock");
        }
        if (pts < wanted) {
            CFRelease(sb);
            continue;
        }
        CVImageBufferRef img = CMSampleBufferGetImageBuffer(sb);
        if (!img) {
            CFRelease(sb);
            return set_error("missing or invalid video frame");
        }
        CVPixelBufferRetain(img);
        CFRelease(sb);
        if (m->last_pixel) CVPixelBufferRelease(m->last_pixel);
        m->last_pixel = img;
        m->last = index;
        return true;
    }
}

FRAMES_EXPORT uint64_t bloodshot_frames_error(uint8_t *out, size_t capacity) {
    if (!out || !capacity) return 0;
    size_t n = strlen(problem);
    if (n > capacity) n = capacity;
    memcpy(out, problem, n);
    return n;
}

FRAMES_EXPORT void bloodshot_frames_close(uint64_t id) {
    if (!id) return;
    @autoreleasepool {
        BsFramesMovie *m = CFBridgingRelease((const void *)(uintptr_t)id);
        [m shutdown];
    }
}

FRAMES_EXPORT uint64_t bloodshot_frames_open(const uint8_t *path, size_t n, uint64_t sound,
                                             uint64_t *meta, size_t fields) {
    if (!path || !n || n >= 4096 || memchr(path, 0, n) || !meta || fields != 8) {
        return (uint64_t)set_error("invalid movie path");
    }
    char name[4096];
    memcpy(name, path, n);
    name[n] = 0;

    @autoreleasepool {
        BsFramesMovie *m = [[BsFramesMovie alloc] init];
        if (!m) return (uint64_t)set_error("out of memory opening movie");
        if (!open_streams(m, name, sound != 0)) {
            [m shutdown];
            return 0;
        }
        meta[0] = m->width;
        meta[1] = m->height;
        meta[2] = m->count;
        meta[3] = (uint64_t)m->origin;
        meta[4] = (uint64_t)m->step;
        meta[5] = (uint64_t)m->clock;
        meta[6] = m->rate;
        meta[7] = m->channels;
        return (uint64_t)(uintptr_t)CFBridgingRetain(m);
    }
}

FRAMES_EXPORT int64_t bloodshot_frames_scan(uint64_t id, uint64_t needed, uint64_t end,
                                            uint64_t *pts, size_t fields,
                                            float *pcm, size_t capacity) {
    if (!id || !pts || fields != 1 || (!pcm && capacity)) {
        set_error("invalid or oversized video window");
        return -1;
    }
    @autoreleasepool {
        BsFramesMovie *m = (__bridge BsFramesMovie *)(const void *)(uintptr_t)id;
        if (!m->seen) {
            if (!needed || needed > m->count || !(m->seen = calloc((size_t)needed, 1u))) {
                set_error("invalid or oversized video window");
                return -1;
            }
            m->needed = needed;
            if (!verify_video_grid(m, needed)) return -1;
        } else if (needed != m->needed) {
            set_error("invalid or oversized video window");
            return -1;
        }

        if (m->finished_audio) return 0;
        size_t max_per_ch = capacity / (size_t)m->channels;
        if (max_per_ch == 0) {
            set_error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
            return -1;
        }

        if (m->pending_off >= m->pending_len) {
            if (!fill_pending_audio(m)) return -1;
            if (m->finished_audio) return 0;
        }

        size_t avail = m->pending_len - m->pending_off;
        size_t take = avail < max_per_ch ? avail : max_per_ch;
        for (uint32_t c = 0; c < m->channels; ++c) {
            memcpy(pcm + (size_t)c * take,
                   m->pending_pcm + (size_t)c * m->pending_len + m->pending_off,
                   take * sizeof(float));
        }
        uint64_t chunk_pts = m->pending_pts + (uint64_t)m->pending_off;
        m->pending_off += take;
        *pts = chunk_pts;
        if (chunk_pts + (uint64_t)take >= end) {
            m->finished_audio = true;
            if (m->audio_reader) {
                [m->audio_reader cancelReading];
                m->audio_reader = nil;
                m->audio_out = nil;
            }
        }
        return (int64_t)take;
    }
}

FRAMES_EXPORT uint64_t bloodshot_frames_rgb(uint64_t id, uint64_t index,
                                            uint64_t width, uint64_t height,
                                            uint8_t *out, size_t size) {
    if (!id || !out || !width || width > FRAMES_MAX_VIDEO_SIDE ||
        !height || height > FRAMES_MAX_VIDEO_SIDE ||
        size != (size_t)(width * height * 3u)) {
        return (uint64_t)set_error("invalid video request");
    }
    @autoreleasepool {
        BsFramesMovie *m = (__bridge BsFramesMovie *)(const void *)(uintptr_t)id;
        if (index >= m->verified || m->verified != m->needed) {
            return (uint64_t)set_error("invalid video request");
        }
        if (!decode_picture(m, (int64_t)index, (uint32_t)width, (uint32_t)height)) return 0;

        CVPixelBufferRef pb = m->last_pixel;
        if (CVPixelBufferGetPixelFormatType(pb) != kCVPixelFormatType_32BGRA ||
            CVPixelBufferGetWidth(pb) != (size_t)width ||
            CVPixelBufferGetHeight(pb) != (size_t)height) {
            return (uint64_t)set_error("cannot convert video to RGB");
        }
        if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
            return (uint64_t)set_error("cannot convert video to RGB");
        }
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(pb);
        size_t stride = CVPixelBufferGetBytesPerRow(pb);
        if (!base || stride < (size_t)width * 4u) {
            CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
            return (uint64_t)set_error("cannot convert video to RGB");
        }
        for (size_t y = 0; y < (size_t)height; ++y) {
            const uint8_t *src = base + y * stride;
            uint8_t *dst = out + y * (size_t)width * 3u;
            for (size_t x = 0; x < (size_t)width; ++x) {
                dst[x * 3u + 0u] = src[x * 4u + 2u];
                dst[x * 3u + 1u] = src[x * 4u + 1u];
                dst[x * 3u + 2u] = src[x * 4u + 0u];
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        return 1;
    }
}

#pragma GCC visibility pop
