// Hardware VideoToolbox AVAssetWriter (H.264 / HEVC / ProRes 4444 + optional audio -> AAC mux)
// for bloodshot on macOS: the writer session. Raw BGRA8 readback comes directly from `pkg/ui`
// (`blood_ui_read_pixels`) into `bloodshot_av_write_frame`; zero-copy captured frames come in
// through avwriter_capture_mac.m, the audio track through avwriter_audio_mac.m. Cross-platform
// `ffmpeg` streaming uses Blood's linear `std.sys.PipeChild` instead.
//
// Headless SSH / CI workers without an Aqua console GUI session are detected via
// `bloodshot_av_gui_available()` (`CGSessionCopyCurrentDictionary` + `BLOODSHOT_HEADLESS`),
// and every CoreMedia XPC call runs on a per-session serial queue with a bounded semaphore
// deadline so an XPC stall fails cleanly instead of hanging renders forever.
//
// A writer is a slot behind a generation-checked handle (media_shared.h): closing it retires the
// handle, so a stale one is refused instead of reaching the next film's session.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"
#import "media_shared.h"

#import <VideoToolbox/VideoToolbox.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// Raw capture sessions (BS_AV_CAPTURE_*) are declared in avwriter_internal.h.

// Maps x264/x265-style CRF (0..51, default 17) to VideoToolbox AVVideoQualityKey (0.0..1.0).
// Hits 0.86 at default CRF 17 (crisp UI text & smooth dark gradients, ~2.5-3x smaller than fixed CBR).
static double crf_to_av_quality(uint64_t crf) {
    if (crf > 51uLL) crf = 51uLL;
    if (crf <= 17uLL) {
        return 1.0 - ((double)crf / 17.0) * 0.14;
    }
    return 0.86 - ((double)(crf - 17uLL) / 34.0) * 0.71;
}

// Cancels `writer` (asynchronously if its serial XPC queue wedged on timeout) and removes `path`.
static void discard_output(AVAssetWriter *writer, NSString *path, bool timed_out) {
    if (writer) {
        if (timed_out) {
            AVAssetWriter *w = writer;
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                [w cancelWriting];
            });
        } else {
            [writer cancelWriting];
        }
    }
    if (path) [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
}

// AVAssetWriter owns the compression session. Query the hardware encoder for this
// size and pin its ID on the writer so a different encoder can't ignore the request.
static NSDictionary *hardware_encoder_spec(int32_t width, int32_t height, CMVideoCodecType codec,
                                           CFStringRef property, NSNumber *value,
                                           dispatch_queue_t queue, int64_t timeout_ns) {
    NSString *hardware = (__bridge NSString *)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder;
    __block NSString *encoder_id = nil;
    bool timed_out = false;
    bool ok = bs_av_run_sync(queue, timeout_ns, @"VideoToolbox hardware support query", &timed_out, ^bool {
        CFStringRef name = NULL;
        CFDictionaryRef props = NULL;
        OSStatus status = VTCopySupportedPropertyDictionaryForEncoder(
            width, height, codec, (__bridge CFDictionaryRef)@{ hardware: @YES }, &name, &props);
        encoder_id = CFBridgingRelease(name);
        NSDictionary *supported = CFBridgingRelease(props);
        NSDictionary *info = supported[(__bridge NSString *)property];
        NSString *access = info[(__bridge NSString *)kVTPropertyReadWriteStatusKey];
        NSArray *values = info[(__bridge NSString *)kVTPropertySupportedValueListKey];
        return status == noErr && encoder_id.length && [access isEqual:(__bridge NSString *)kVTPropertyReadWriteStatus_ReadWrite]
            && (!values || [values containsObject:value]);
    });
    if (!ok) {
        if (!timed_out) {
            bs_av_set_error(property == kVTCompressionPropertyKey_AverageBitRate
                ? "video_bitrate_kbps requires hardware support for AverageBitRate"
                : "draft requires hardware support for PrioritizeEncodingSpeedOverQuality");
        }
        return nil;
    }
    return @{ hardware: @YES, (__bridge NSString *)kVTVideoEncoderSpecification_EncoderID: encoder_id };
}

// Opens an AVAssetWriter session from a decoded, validated `BsAvOpenSpec`.
static uint64_t av_open_spec(const BsAvOpenSpec *spec) {
    @autoreleasepool {
        NSString *out_path = [[NSString alloc] initWithBytes:spec->path_ptr
                                                      length:(NSUInteger)spec->path_len
                                                    encoding:NSUTF8StringEncoding];
        if (!out_path || out_path.length == 0) {
            bs_av_set_error("output path is not valid UTF-8");
            return 0uLL;
        }

        dispatch_queue_t io_q = dispatch_queue_create("bloodshot.avwriter", DISPATCH_QUEUE_SERIAL);
        const int64_t timeout_ns = bs_av_timeout_ns();
        NSNumber *bitrate = spec->video_bitrate_kbps ? @((uint64_t)spec->video_bitrate_kbps * 1000uLL) : nil;
        NSDictionary *encoder_spec = nil;
        if (spec->draft || bitrate) {
            CMVideoCodecType type = spec->codec == BS_AV_CODEC_HEVC ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264;
            CFStringRef property = spec->draft ? kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality
                                               : kVTCompressionPropertyKey_AverageBitRate;
            encoder_spec = hardware_encoder_spec((int32_t)spec->width, (int32_t)spec->height, type, property,
                                                 spec->draft ? @YES : bitrate, io_q, timeout_ns);
            if (!encoder_spec) return 0uLL;
        }

        NSFileManager *fm = [NSFileManager defaultManager];
        if ([fm fileExistsAtPath:out_path]) {
            [fm removeItemAtPath:out_path error:nil];
        }

        const bool is_prores = spec->codec == BS_AV_CODEC_PRORES4444;
        NSURL *url = [NSURL fileURLWithPath:out_path];
        AVFileType file_type = is_prores ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4;
        NSError *err = nil;
        BsAvPiece *piece = nil;
        AVAssetWriter *writer = spec->as_piece
            ? bs_av_piece_open(out_path, &piece)
            : [AVAssetWriter assetWriterWithURL:url fileType:file_type error:&err];
        if (!writer || err) {
            bs_av_set_error_ns(@"failed to create AVAssetWriter", err);
            return 0uLL;
        }
        writer.shouldOptimizeForNetworkUse = !spec->as_piece && !is_prores;

        AVVideoCodecType codec = AVVideoCodecTypeH264;
        NSMutableDictionary *comp = [NSMutableDictionary dictionary];
        if (is_prores) {
            codec = AVVideoCodecTypeAppleProRes4444;
            // ProRes rejects AVVideoExpectedSourceFrameRateKey; only alpha mode applies.
            comp[(NSString *)kVTCompressionPropertyKey_AlphaChannelMode] =
                (NSString *)(spec->transparent ? kVTAlphaChannelMode_StraightAlpha : kVTAlphaChannelMode_PremultipliedAlpha);
        } else {
            comp[AVVideoExpectedSourceFrameRateKey] = @(spec->fps);
            if (bitrate) {
                comp[AVVideoAverageBitRateKey] = bitrate;
            } else {
                comp[AVVideoQualityKey] = @(crf_to_av_quality(spec->crf));
            }
            if (spec->codec == BS_AV_CODEC_HEVC) {
                codec = AVVideoCodecTypeHEVC;
                if (spec->deep) comp[AVVideoProfileLevelKey] = (__bridge NSString *)kVTProfileLevel_HEVC_Main10_AutoLevel;
            } else {
                comp[AVVideoProfileLevelKey] = AVVideoProfileLevelH264HighAutoLevel;
            }
            comp[AVVideoMaxKeyFrameIntervalKey] = @(spec->keyframe_interval ? spec->keyframe_interval : spec->fps);
            comp[AVVideoAllowFrameReorderingKey] = spec->as_piece ? @NO : @YES;  // booleans: an int 0 is ignored
        }

        // film_420, film_444, and BGRA8 encode IEC 61966-2-1 sRGB codes (not Rec.709 OETF).
        // Tag >8-bit tracks (HEVC Main10, including preview pieces, and ProRes 4444) as
        // IEC_sRGB so deep-canvas 64RGBALE readback (video_bind_deep) applies the sRGB EOTF
        // instead of film_from_709. Keep 8-bit H.264/HEVC on ITU_R_709_2 for rolls join and
        // 8-bit FFmpeg tag parity.
        NSString *transfer = AVVideoTransferFunction_ITU_R_709_2;
        bool srgb_transfer = false;
        if (spec->output == BS_OUT_420_10 || is_prores) {
            if (@available(macOS 15.0, *)) {
                transfer = AVVideoTransferFunction_IEC_sRGB;
                srgb_transfer = true;
            }
        }

        NSDictionary *vsettings = @{
            AVVideoCodecKey: codec,
            AVVideoWidthKey: @(spec->width),
            AVVideoHeightKey: @(spec->height),
            AVVideoColorPropertiesKey: @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: transfer,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
            },
            AVVideoCompressionPropertiesKey: comp,
        };

        if (spec->draft) {
            comp[(__bridge NSString *)kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality] = @YES;
        }
        if (encoder_spec) {
            NSMutableDictionary *settings = [vsettings mutableCopy];
            settings[AVVideoEncoderSpecificationKey] = encoder_spec;
            vsettings = settings;
        }

        AVAssetWriterInput *vinput = nil;
        @try {
            vinput = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                        outputSettings:vsettings];
            vinput.expectsMediaDataInRealTime = NO;
            // The default 600 Hz clock rounds 48, 144 and 240 fps onto uneven ticks.
            if (600u % spec->fps) {
                writer.movieTimeScale = (CMTimeScale)(600u * spec->fps);
                vinput.mediaTimeScale = writer.movieTimeScale;
            }
            if (![writer canAddInput:vinput]) {
                bs_av_set_error_ns(@"AVAssetWriter rejected video input settings", writer.error);
                return 0uLL;
            }
            [writer addInput:vinput];
        } @catch (NSException *ex) {
            NSString *msg = [NSString stringWithFormat:@"AVAssetWriter video input exception (%@): %@",
                ex.name, ex.reason ? ex.reason : @"unknown"];
            bs_av_set_error(msg.UTF8String);
            return 0uLL;
        }

        NSDictionary *pb_attrs = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey: @(bs_av_pixel_format(spec->output)),
            (NSString *)kCVPixelBufferWidthKey: @(spec->width),
            (NSString *)kCVPixelBufferHeightKey: @(spec->height),
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
        };
        AVAssetWriterInputPixelBufferAdaptor *adaptor =
            [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:vinput
                                                                             sourcePixelBufferAttributes:pb_attrs];

        // An audio path asks for an audio track: one that cannot be muxed fails the open.
        NSString *audio_path = nil;
        AVAssetWriterInput *ainput = nil;
        if (spec->audio_ptr && spec->audio_len > 0uLL) {
            audio_path = [[NSString alloc] initWithBytes:spec->audio_ptr
                                                  length:(NSUInteger)spec->audio_len
                                                encoding:NSUTF8StringEncoding];
            if (!audio_path) {
                bs_av_set_error("audio path is not valid UTF-8");
                return 0uLL;
            }
            ainput = bs_av_audio_add_input(writer, audio_path, is_prores);
            if (!ainput) return 0uLL;
        }

        bool open_timed_out = false;
        AVAssetWriter *w = writer;
        const bool started = bs_av_run_sync(io_q, timeout_ns, @"AVAssetWriter startWriting", &open_timed_out, ^bool {
            if (![w startWriting]) return false;
            [w startSessionAtSourceTime:kCMTimeZero];
            return true;
        });
        if (!started) {
            if (!open_timed_out) {
                bs_av_set_error_ns(@"AVAssetWriter startWriting failed", writer.error);
            }
            discard_output(writer, out_path, open_timed_out);
            return 0uLL;
        }

        uint64_t handle = 0uLL;
        BsAvWriter *s = bs_av_slot_alloc(&handle);
        if (!s) {
            bs_av_set_error("AVAssetWriter writer slot table full (max 16 concurrent writers)");
            discard_output(writer, out_path, false);
            return 0uLL;
        }
        s->width = spec->width;
        s->height = spec->height;
        s->fps = spec->fps;
        s->straight_alpha = spec->transparent;
        s->srgb_transfer = srgb_transfer;
        s->output = spec->output;
        s->io_queue = io_q;
        s->timeout_ns = timeout_ns;
        s->writer = writer;
        s->piece = piece;
        s->video_input = vinput;
        s->adaptor = adaptor;
        s->output_path = out_path;
        s->audio_input = ainput;
        if (ainput && !bs_av_audio_start(s, audio_path, spec->audio_skip_ns)) {
            discard_output(writer, out_path, s->timed_out);
            bs_av_slot_free(s);
            return 0uLL;
        }
        bs_av_slot_mark_ready(s);
        return handle;
    }
}

// codec_id low bits: 0 = H.264 (.mp4), 1 = HEVC (.mp4), 2 = ProRes 4444 (.mov);
// bit `BS_AV_CODEC_DEEP` (256): frames come from the float canvas, HEVC is Main10;
// bit `BS_AV_CODEC_PIECE` (512): a piece, H.264 or HEVC without audio;
// bit `BS_AV_CODEC_DRAFT` (128): require hardware encoding with the speed preference;
// bit `BS_AV_CODEC_AUTO_GUI` (64): require an active Aqua GUI session (`Backend.Auto`).
// `keyframe_interval` is the most frames from one H.264 or HEVC keyframe to the next; 0 is a second.
BLOODSHOT_EXPORT uint64_t bloodshot_av_open_with_bitrate(
    const uint8_t *path_ptr,
    uint64_t path_len,
    uint64_t width,
    uint64_t height,
    uint64_t fps,
    uint64_t codec_id,
    uint64_t transparent,
    uint64_t crf,
    uint32_t video_bitrate_kbps,
    uint32_t keyframe_interval,
    uint64_t audio_skip_ns,
    const uint8_t *audio_ptr,
    uint64_t audio_len
) {
    bs_av_set_error("");
    const bool raw_capture = (codec_id == BS_AV_CAPTURE_RGB48 ||
                              codec_id == (BS_AV_CAPTURE_RGB48 | BS_AV_CODEC_DEEP) ||
                              codec_id == BS_AV_CAPTURE_YUV420P);
    if (raw_capture && !path_len && !audio_len && !transparent && !video_bitrate_kbps) {
        if (!fps || width > 16384 || height > 16384) return 0;
        return bs_raw_capture_open(codec_id, (uint32_t)width, (uint32_t)height);
    }
    const bool auto_gui = (codec_id & BS_AV_CODEC_AUTO_GUI) != 0uLL;
    const bool draft = (codec_id & BS_AV_CODEC_DRAFT) != 0uLL;
    const bool deep = (codec_id & BS_AV_CODEC_DEEP) != 0uLL;
    const bool as_piece = (codec_id & BS_AV_CODEC_PIECE) != 0uLL;
    const bool is_transparent = transparent != 0uLL;
    codec_id &= ~(BS_AV_CODEC_AUTO_GUI | BS_AV_CODEC_DRAFT | BS_AV_CODEC_DEEP | BS_AV_CODEC_PIECE);
    if (as_piece && (codec_id > 1uLL || audio_len)) { bs_av_set_error("a video piece is silent H.264 or HEVC"); return 0uLL; }
    if (codec_id > 2uLL) { bs_av_set_error("unsupported AVAssetWriter codec_id"); return 0uLL; }
    static const BsOutput native[] = { BS_OUT_420_8, BS_OUT_420_10, BS_OUT_444_16 };
    const BsOutput output = deep ? native[codec_id] : BS_OUT_BGRA8;
    if (deep && codec_id != 2uLL && ((width | height) & 1uLL)) {
        bs_av_set_error("4:2:0 video needs an even width and height");
        return 0uLL;
    }
    if (keyframe_interval > INT32_MAX || (keyframe_interval && codec_id == 2uLL)) {
        bs_av_set_error("keyframe spacing applies to H.264 and HEVC");
        return 0uLL;
    }
    static_assert(500000u <= INT32_MAX / 1000u, "max video bitrate fits in int32_t bps");
    if (video_bitrate_kbps && (video_bitrate_kbps < 100u || video_bitrate_kbps > 500000u ||
        draft || is_transparent || codec_id > 1uLL || width > INT32_MAX || height > INT32_MAX)) {
        bs_av_set_error("video_bitrate_kbps requires 100..500000 kbps and opaque hardware H.264 or HEVC without draft");
        return 0uLL;
    }
    if (draft && (codec_id > 1uLL || width > INT32_MAX || height > INT32_MAX)) {
        bs_av_set_error("draft requires a valid hardware H.264 or HEVC configuration");
        return 0uLL;
    }
    if (auto_gui && bloodshot_av_gui_available() == 0uLL) {
        bs_av_set_error("AVAssetWriter disabled for Backend.Auto in headless non-Aqua session");
        return 0uLL;
    }
    if (is_transparent && codec_id != 2uLL) {
        bs_av_set_error("AVAssetWriter --transparent requires ProRes 4444 (.mov); "
                        "H.264/HEVC MP4 is opaque (use .mov or --backend ffmpeg for transparent WebM)");
        return 0uLL;
    }
    if (!path_ptr || path_len == 0uLL || width < 16uLL || height < 16uLL ||
        width > INT32_MAX || height > INT32_MAX || fps == 0uLL || fps > INT32_MAX / 600) {
        bs_av_set_error("invalid AVAssetWriter open arguments");
        return 0uLL;
    }
    const BsAvOpenSpec spec = {
        .path_ptr = path_ptr, .path_len = path_len,
        .width = (uint32_t)width, .height = (uint32_t)height, .fps = (uint32_t)fps,
        .codec = (BsAvCodec)codec_id, .output = output,
        .auto_gui = auto_gui, .draft = draft, .deep = deep, .as_piece = as_piece, .transparent = is_transparent,
        .crf = crf, .video_bitrate_kbps = video_bitrate_kbps, .keyframe_interval = keyframe_interval,
        .audio_skip_ns = audio_skip_ns, .audio_ptr = audio_ptr, .audio_len = audio_len,
    };
    return av_open_spec(&spec);
}

// Preserve the quality-only entry point for callers using the original ABI.
BLOODSHOT_EXPORT uint64_t bloodshot_av_open_ex(
    const uint8_t *path_ptr, uint64_t path_len, uint64_t width, uint64_t height, uint64_t fps,
    uint64_t codec_id, uint64_t transparent, uint64_t crf, uint64_t audio_skip_ns,
    const uint8_t *audio_ptr, uint64_t audio_len
) {
    return bloodshot_av_open_with_bitrate(path_ptr, path_len, width, height, fps, codec_id,
                                             transparent, crf, 0, 0, audio_skip_ns, audio_ptr, audio_len);
}

static int max_ready_waits(int64_t timeout_ns) {
    int64_t w = timeout_ns / 500000LL;
    if (w < 40LL) w = 40LL;
    if (w > 20000LL) w = 20000LL;
    return (int)w;
}

bool bs_av_frame_ready(BsAvWriter *s, CMTime *out_pts) {
    const CMTime pts = CMTimeMake(s->frame_ix, (int32_t)s->fps);
    *out_pts = pts;
    if (!bs_av_audio_pump(s, pts, false)) return false;
    const int limit = max_ready_waits(s->timeout_ns);
    int waits = 0;
    while (!s->video_input.readyForMoreMediaData && waits < limit) {
        if (!bs_av_audio_pump(s, pts, false)) return false;
        usleep(500);
        waits++;
    }
    if (!s->video_input.readyForMoreMediaData) {
        s->failed = true;
        bs_av_set_error_ns(@"AVAssetWriter video input timed out waiting for readyForMoreMediaData", s->writer.error);
        return false;
    }
    return true;
}

// A pixel-buffer adaptor supplies only a PTS. With no second frame to infer
// the interval, AVFoundation writes a 1/15 s packet even if the edit list
// ends earlier. Give the first sample its exact duration without copying it.
static BOOL append_first(AVAssetWriterInput *input, CVPixelBufferRef pb, CMTime pts) {
    CMVideoFormatDescriptionRef format = NULL;
    if (CMVideoFormatDescriptionCreateForImageBuffer(NULL, pb, &format) != noErr) return NO;
    const CMSampleTimingInfo timing = {CMTimeMake(1, pts.timescale), pts, kCMTimeInvalid};
    CMSampleBufferRef sample = NULL;
    const OSStatus status = CMSampleBufferCreateReadyWithImageBuffer(NULL, pb, format, &timing, &sample);
    CFRelease(format);
    if (status != noErr) return NO;
    const BOOL ok = [input appendSampleBuffer:sample];
    CFRelease(sample);
    return ok;
}

bool bs_av_append_frame(BsAvWriter *s, CVPixelBufferRef pb, CMTime pts, NSString *what) {
    AVAssetWriterInputPixelBufferAdaptor *ad = s->adaptor;
    AVAssetWriterInput *first = s->frame_ix == 0 ? s->video_input : nil;
    CVPixelBufferRetain(pb);
    const bool appended = bs_av_run_sync(s->io_queue, s->timeout_ns, what, &s->timed_out, ^bool {
        const BOOL ok = first ? append_first(first, pb, pts) : [ad appendPixelBuffer:pb withPresentationTime:pts];
        CVPixelBufferRelease(pb);
        return ok ? true : false;
    });
    if (!appended) {
        s->failed = true;
        if (!s->timed_out) {
            bs_av_set_error_ns(what, s->writer.error);
        }
        return false;
    }
    s->frame_ix++;
    return true;
}

CVPixelBufferRef bs_av_alloc_pixel_buffer(BsAvWriter *s, bool mark_failed) {
    CVPixelBufferPoolRef pool = s->adaptor.pixelBufferPool;
    if (!pool) {
        if (mark_failed) s->failed = true;
        bs_av_set_error_ns(@"AVAssetWriter pixelBufferPool is unavailable", s->writer.error);
        return NULL;
    }
    CVPixelBufferRef pb = NULL;
    CVReturn cvr = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb);
    if (cvr != kCVReturnSuccess || !pb) {
        if (mark_failed) s->failed = true;
        char msg[128];
        snprintf(msg, sizeof(msg), "CVPixelBufferPoolCreatePixelBuffer failed (CVReturn=%d)", (int)cvr);
        bs_av_set_error(msg);
        return NULL;
    }
    if (s->straight_alpha) {
        CVBufferSetAttachment(pb, kCVImageBufferAlphaChannelModeKey, kCVImageBufferAlphaChannelMode_StraightAlpha,
                              kCVAttachmentMode_ShouldPropagate);
    }
    return pb;
}

// The canvas stores sRGB(linear * alpha). Undo the transfer before dividing, then encode
// straight sRGB. Alpha zero stays black and fully opaque channels copy exactly.
const uint8_t *bs_av_straight_lut(void) {
    static uint8_t lut[256 * 256];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (unsigned c = 0; c < 256; c++) {
            const double s = c / 255.0;
            const double premul = s <= 0.04045 ? s / 12.92 : pow((s + 0.055) / 1.055, 2.4);
            for (unsigned a = 1; a < 255; a++) {
                const double v = fmin(1.0, premul * 255.0 / a);
                const double e = v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1.0 / 2.4) - 0.055;
                lut[a * 256 + c] = (uint8_t)(e * 255.0 + 0.5);
            }
            lut[255 * 256 + c] = (uint8_t)c;
        }
    });
    return lut;
}

void bs_av_attach_bt709(CVPixelBufferRef pb, bool srgb_transfer) {
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey,
                          srgb_transfer ? kCVImageBufferTransferFunction_sRGB : kCVImageBufferTransferFunction_ITU_R_709_2,
                          kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_write_frame(uint64_t handle, const uint8_t *bgra, uint64_t bgra_len) {
    BsAvWriter *s = bs_av_slot_acquire(handle);
    if (!s || s->failed || !bgra || s->output != BS_OUT_BGRA8) {
        bs_av_slot_release(s);
        bs_av_set_error("invalid AVAssetWriter handle or buffer in write_frame, or an encoder of canvas frames");
        return 0uLL;
    }
    uint64_t row_bytes = (uint64_t)s->width * 4uLL;
    uint64_t need = row_bytes * (uint64_t)s->height;
    if (bgra_len < need) {
        bs_av_slot_release(s);
        bs_av_set_error("BGRA frame slice shorter than width * height * 4");
        return 0uLL;
    }
    bool ok = false;
    @autoreleasepool {
        CMTime pts;
        CVPixelBufferRef pb = bs_av_frame_ready(s, &pts) ? bs_av_alloc_pixel_buffer(s, true) : NULL;
        const CVReturn cvr = pb ? CVPixelBufferLockBaseAddress(pb, 0) : kCVReturnSuccess;
        if (cvr != kCVReturnSuccess) {
            s->failed = true;
            NSString *msg = [NSString stringWithFormat:@"CVPixelBufferLockBaseAddress failed (CVReturn=%d)", (int)cvr];
            bs_av_set_error(msg.UTF8String);
        } else if (pb) {
            uint8_t *dst = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
            const size_t dst_bpr = CVPixelBufferGetBytesPerRow(pb);
            const bool valid = !CVPixelBufferIsPlanar(pb) && dst && dst_bpr >= (size_t)row_bytes && CVPixelBufferGetHeight(pb) >= s->height;
            if (!valid) {
                s->failed = true; bs_av_set_error("AVAssetWriter pixel buffer has invalid layout, base address or stride");
            } else if (s->straight_alpha) {
                static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "BGRA alpha byte assumes little-endian");
                const uint8_t *lut = bs_av_straight_lut();
                const uint32_t w = s->width, h = s->height;
                const size_t rb = (size_t)row_bytes;
                void (^convert_rows)(uint32_t, uint32_t) = ^(uint32_t y0, uint32_t y1) {
                    for (uint32_t y = y0; y < y1; y++) {
                        const uint8_t *in = bgra + (size_t)y * rb;
                        uint8_t *out = dst + (size_t)y * dst_bpr;
                        uint32_t a_and = ~0u, a_or = 0u;
                        for (uint32_t x = 0; x < w; x++) {
                            uint32_t px; memcpy(&px, in + (size_t)x * 4u, sizeof(px));
                            a_and &= px; a_or |= px;
                        }
                        if ((a_and & 0xFF000000u) == 0xFF000000u) {
                            memcpy(out, in, rb);
                        } else if ((a_or & 0xFF000000u) == 0u) {
                            memset(out, 0, rb);
                        } else {
                            for (uint32_t x = 0; x < w; x++, in += 4, out += 4) {
                                const uint8_t *row = lut + in[3] * 256;
                                out[0] = row[in[0]];
                                out[1] = row[in[1]];
                                out[2] = row[in[2]];
                                out[3] = in[3];
                            }
                        }
                    }
                };
                const uint32_t strip = 64u;
                const size_t strips = ((size_t)h + strip - 1u) / strip;
                if (strips > 1u && (uint64_t)w * (uint64_t)h >= 262144u) {
                    dispatch_apply(strips, DISPATCH_APPLY_AUTO, ^(size_t st) {
                        const uint32_t y0 = (uint32_t)(st * strip);
                        convert_rows(y0, y0 + strip < h ? y0 + strip : h);
                    });
                } else {
                    convert_rows(0u, h);
                }
            } else if (dst_bpr == (size_t)row_bytes) {
                memcpy(dst, bgra, (size_t)need);
            } else {
                for (uint32_t y = 0; y < s->height; y++)
                    memcpy(dst + (size_t)y * dst_bpr, bgra + (size_t)y * (size_t)row_bytes, (size_t)row_bytes);
            }
            const CVReturn ucvr = CVPixelBufferUnlockBaseAddress(pb, 0);
            if (valid && ucvr != kCVReturnSuccess) {
                s->failed = true;
                NSString *msg = [NSString stringWithFormat:@"CVPixelBufferUnlockBaseAddress failed (CVReturn=%d)", (int)ucvr];
                bs_av_set_error(msg.UTF8String);
            } else if (valid) {
                bs_av_attach_bt709(pb, s->srgb_transfer);
                ok = bs_av_append_frame(s, pb, pts, @"AVAssetWriter appendPixelBuffer failed");
            }
        }
        if (pb) CVPixelBufferRelease(pb);
    }
    bs_av_slot_release(s);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_finish(uint64_t handle) {
    if (bs_raw_capture_close(handle)) return 1;
    BsAvWriter *s = bs_av_slot_retire(handle);
    if (!s) {
        bs_av_set_error("invalid AVAssetWriter handle in finish");
        return 0uLL;
    }
    bs_av_capture_release(s);
    bool ok = false;
    @autoreleasepool {
        if (!s->timed_out) {
            AVAssetWriterInput *vin = s->video_input;
            (void)bs_av_run_sync(s->io_queue, s->timeout_ns, @"AVAssetWriter video markAsFinished", &s->timed_out, ^bool {
                [vin markAsFinished];
                return true;
            });
        }
        CMTime max_dur = CMTimeMake(s->frame_ix, (int32_t)s->fps);
        if (s->failed || s->timed_out || !bs_av_audio_pump(s, max_dur, true)) {
            // The failure that broke the session is the last error: keep it, and write no file.
            discard_output(s->writer, s->output_path, s->timed_out);
        } else {
            const char *env_ms = getenv("BLOODSHOT_AV_TIMEOUT_MS");
            const int64_t fin_ns = (env_ms && env_ms[0] != '\0')
                ? s->timeout_ns
                : (int64_t)(30LL * (int64_t)NSEC_PER_SEC);
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            AVAssetWriter *w = s->writer;
            dispatch_async(s->io_queue, ^{
                // Bound the movie edit list independently of the packet durations.
                if (max_dur.value > 0 && w.status == AVAssetWriterStatusWriting) {
                    [w endSessionAtSourceTime:max_dur];
                }
                [w finishWritingWithCompletionHandler:^{
                    dispatch_semaphore_signal(sem);
                }];
            });
            long timed_out = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, fin_ns));
            if (timed_out != 0) {
                s->timed_out = true;
                discard_output(s->writer, s->output_path, true);
                bs_av_set_error("AVAssetWriter finishWriting timed out");
            } else if (s->writer.status == AVAssetWriterStatusCompleted) {
                ok = !s->piece || [s->piece finish];
            } else {
                NSString *prefix = [NSString stringWithFormat:@"AVAssetWriter finish failed (status=%ld)",
                    (long)s->writer.status];
                bs_av_set_error_ns(prefix, s->writer.error);
                discard_output(s->writer, s->output_path, false);
            }
        }
    }
    bs_av_slot_free(s);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_abort(uint64_t handle) {
    if (bs_raw_capture_close(handle)) return 1;
    BsAvWriter *s = bs_av_slot_retire(handle);
    if (!s) return 0uLL;
    bs_av_capture_release(s);
    @autoreleasepool {
        discard_output(s->writer, s->output_path, s->timed_out);
    }
    bs_av_slot_free(s);
    return 1uLL;
}
