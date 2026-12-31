// The AVAssetWriter's optional audio track for bloodshot on macOS:
// - RIFF/WAVE PCM & IEEE-float files are parsed directly in C and fed as interleaved stereo float
//   `CMSampleBufferRef` chunks straight into `AVAssetWriterInput` (zero `AVAssetReader` XPC helper
//   process, eliminating headless CoreMedia `copyNextSampleBuffer` deadlocks).
// - Non-WAV compressed formats fall back to `AVAssetReader` under the session's serial `io_queue`
//   and bounded semaphore deadline.
//
// A track that cannot be opened, decoded, retimed or appended is an error the writer reports,
// never a silent video. Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"
#import "err_shared.h"

#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

#define BS_WAV_CHUNK_FRAMES 2048uLL
#define BS_AUDIO_RATE 48000

// The C visibility pragma alone does not hide Objective-C class and ivar symbols.
__attribute__((visibility("hidden")))
@interface BsAvSampleBox : NSObject {
@package
    pthread_mutex_t mu;
    bool timed_out;
    CMSampleBufferRef sb;
}
@end

@implementation BsAvSampleBox
- (instancetype)init {
    self = [super init];
    if (self) {
        pthread_mutex_init(&mu, NULL);
        timed_out = false;
        sb = NULL;
    }
    return self;
}
- (void)dealloc {
    if (sb) {
        CFRelease(sb);
        sb = NULL;
    }
    pthread_mutex_destroy(&mu);
}
@end

// "`what` '`path`'" as the last error, with `err`'s reason when it has one.
static void audio_set_error(NSString *what, NSString *path, NSError *err) {
    bs_av_set_error_ns([NSString stringWithFormat:@"%@ '%@'", what, path], err);
}

AVAssetWriterInput *bs_av_audio_add_input(AVAssetWriter *writer, NSString *path, bool lossless_pcm) {
    if (![[NSFileManager defaultManager] fileExistsAtPath:path]) {
        audio_set_error(@"audio file does not exist:", path, nil);
        return nil;
    }
    NSDictionary *settings = lossless_pcm ? @{
        AVFormatIDKey: @(kAudioFormatLinearPCM),
        AVNumberOfChannelsKey: @2,
        AVSampleRateKey: @(BS_AUDIO_RATE),
        AVLinearPCMBitDepthKey: @24,
        AVLinearPCMIsBigEndianKey: @NO,
        AVLinearPCMIsFloatKey: @NO,
        AVLinearPCMIsNonInterleaved: @NO,
    } : @{
        AVFormatIDKey: @(kAudioFormatMPEG4AAC),
        AVNumberOfChannelsKey: @2,
        AVSampleRateKey: @(BS_AUDIO_RATE),
        AVEncoderBitRateKey: @192000,
    };
    AVAssetWriterInput *input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                                                   outputSettings:settings];
    input.expectsMediaDataInRealTime = NO;
    if (![writer canAddInput:input]) {
        NSString *what = lossless_pcm
            ? @"AVAssetWriter rejected the 24-bit PCM audio input for"
            : @"AVAssetWriter rejected the AAC audio input for";
        audio_set_error(what, path, writer.error);
        return nil;
    }
    [writer addInput:input];
    return input;
}

static NSArray<AVAssetTrack *> *bs_av_audio_tracks(AVURLAsset *asset) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    return [asset tracksWithMediaType:AVMediaTypeAudio];
#pragma clang diagnostic pop
}

bool bs_av_audio_start(BsAvWriter *s, NSString *path, uint64_t skip_ns) {
    s->audio_limit = INT64_MAX;
    bool fallback = false;
    if (bs_av_wav_try_start(s, path, skip_ns, &fallback)) {
        return true;
    }
    if (!fallback) {
        return false;
    }

    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:path] options:nil];
    // Seek and rebase on the same PCM sample. A fractional-sample skip can otherwise
    // put the first decoded buffer just before zero and lose its entire contents.
    const int64_t skip = (skip_ns > (uint64_t)INT64_MAX) ? INT64_MAX : (int64_t)skip_ns;
    const CMTime skip_time = CMTimeConvertScale(CMTimeMake(skip, 1000000000), BS_AUDIO_RATE,
                                                kCMTimeRoundingMethod_RoundHalfAwayFromZero);
    __block NSError *open_err = nil;
    __block AVAssetReader *reader = nil;
    __block AVAssetReaderTrackOutput *out = nil;
    __block NSString *fail_what = nil;
    const bool ok = bs_av_run_sync(s->io_queue, s->timeout_ns, @"AVAssetReader audio open", &s->timed_out, ^bool {
        NSError *err = nil;
        AVAssetReader *rd = [AVAssetReader assetReaderWithAsset:asset error:&err];
        if (!rd || err) {
            open_err = err;
            fail_what = @"failed to open the audio file";
            return false;
        }
        NSArray<AVAssetTrack *> *tracks = bs_av_audio_tracks(asset);
        if (tracks.count == 0) {
            fail_what = @"no audio track in";
            return false;
        }
        if (skip_time.value > 0) {
            rd.timeRange = CMTimeRangeMake(skip_time, kCMTimePositiveInfinity);
        }
        NSDictionary *pcm = @{
            AVFormatIDKey: @(kAudioFormatLinearPCM),
            AVSampleRateKey: @(BS_AUDIO_RATE),
            AVNumberOfChannelsKey: @2,
            AVLinearPCMBitDepthKey: @32,
            AVLinearPCMIsFloatKey: @YES,
            AVLinearPCMIsBigEndianKey: @NO,
            AVLinearPCMIsNonInterleaved: @NO,
        };
        AVAssetReaderTrackOutput *to = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:tracks[0] outputSettings:pcm];
        if (![rd canAddOutput:to]) {
            open_err = rd.error;
            fail_what = @"AVAssetReader rejected 48 kHz stereo float PCM output for";
            return false;
        }
        [rd addOutput:to];
        if (![rd startReading]) {
            open_err = rd.error;
            fail_what = @"AVAssetReader could not start reading";
            return false;
        }
        reader = rd;
        out = to;
        return true;
    });
    if (!ok) {
        if (!s->timed_out && fail_what) {
            audio_set_error(fail_what, path, open_err);
        }
        return false;
    }
    s->audio_skip_time = skip_time;
    s->has_audio_skip = skip_time.value > 0;
    s->audio_reader = reader;
    s->audio_out = out;
    s->audio_done = false;
    return true;
}

// Fails the session with "`what`: reason" and stops the audio track.
static bool audio_fail(BsAvWriter *s, NSString *what, NSError *err) {
    s->failed = true;
    s->audio_done = true;
    if (!s->timed_out) {
        bs_av_set_error_ns(what, err);
    }
    return false;
}

// Ends the audio track: nothing more is muxed.
static bool audio_end(BsAvWriter *s) {
    s->audio_done = true;
    if (!s->timed_out && s->audio_input) {
        AVAssetWriterInput *ain = s->audio_input;
        (void)bs_av_run_sync(s->io_queue, s->timeout_ns, @"AVAssetWriter audio markAsFinished", &s->timed_out, ^bool {
            [ain markAsFinished];
            return true;
        });
    }
    return !s->timed_out;
}

static bool wait_audio_ready(BsAvWriter *s, bool finish_all, bool *out_ready) {
    if (s->audio_input.readyForMoreMediaData) {
        *out_ready = true;
        return true;
    }
    if (!finish_all) {
        *out_ready = false;
        return true;
    }
    int64_t max_w = s->timeout_ns / 500000LL;
    if (max_w < 40LL) max_w = 40LL;
    if (max_w > 20000LL) max_w = 20000LL;
    int waits = 0;
    while (!s->audio_input.readyForMoreMediaData && waits < (int)max_w) {
        usleep(500);
        waits++;
    }
    if (!s->audio_input.readyForMoreMediaData) {
        *out_ready = false;
        return audio_fail(s, @"AVAssetWriter audio input timed out during final audio drain", s->writer.error);
    }
    *out_ready = true;
    return true;
}

// The writer can demand audio ahead of video to interleave a movie. Bound that
// read-ahead before the first frame: samples already appended cannot be recalled.
BLOODSHOT_EXPORT void bloodshot_av_set_audio_duration(uint64_t handle, uint64_t duration_ns) {
    BsAvWriter *s = bs_av_slot_acquire(handle);
    if (s && s->audio_input && duration_ns > 0 && duration_ns <= INT64_MAX) {
        const int32_t rate = s->use_wav_pcm ? (int32_t)s->wav_sr : BS_AUDIO_RATE;
        s->audio_limit = CMTimeConvertScale(CMTimeMake((int64_t)duration_ns, 1000000000), rate,
                                            kCMTimeRoundingMethod_RoundHalfAwayFromZero).value;
    }
    bs_av_slot_release(s);
}

static bool pump_wav_pcm(BsAvWriter *s, int64_t target_frame, bool finish_all) {
    const uint8_t *base = (const uint8_t *)s->wav_data.bytes + s->wav_data_off;
    const uint16_t ch = s->wav_channels;
    const uint16_t bits = s->wav_bits;
    const uint16_t ftag = s->wav_fmt_tag;
    const uint16_t stride = s->wav_block_align;
    const uint16_t samp_bytes = (uint16_t)(bits / 8u);

    while (s->wav_cursor_frame < s->wav_total_frames) {
        if (s->writer.status != AVAssetWriterStatusWriting) {
            return audio_fail(s, @"AVAssetWriter left Writing state during WAV audio pump", s->writer.error);
        }
        const CMTime apts = CMTimeMake(s->audio_frame, (int32_t)s->wav_sr);
        uint64_t n = s->wav_total_frames - s->wav_cursor_frame;
        if (n > BS_WAV_CHUNK_FRAMES) n = BS_WAV_CHUNK_FRAMES;
        const uint64_t room = (uint64_t)(s->audio_limit - s->audio_frame);
        if (n > room) n = room;

        bool ready = false;
        if (!wait_audio_ready(s, finish_all, &ready)) return false;
        if (!ready) return true;

        const size_t byte_len = (size_t)n * 2u * sizeof(float);
        float *pcm = (float *)malloc(byte_len);
        if (!pcm) {
            return audio_fail(s, @"out of memory allocating WAV PCM sample buffer", nil);
        }
        const uint8_t *src = base + s->wav_cursor_frame * (uint64_t)stride;
        bs_av_wav_decode_chunk(pcm, src, n, ftag, bits, ch, stride, samp_bytes);

        CMBlockBufferRef block_buf = NULL;
        OSStatus bst = CMBlockBufferCreateWithMemoryBlock(
            kCFAllocatorDefault, pcm, byte_len, kCFAllocatorMalloc, NULL, 0, byte_len, 0, &block_buf);
        if (bst != noErr || !block_buf) {
            if (!block_buf) free(pcm);
            else CFRelease(block_buf);
            return audio_fail(s, @"CMBlockBufferCreateWithMemoryBlock failed for WAV audio", nil);
        }

        CMSampleBufferRef sb = NULL;
        OSStatus sst = CMAudioSampleBufferCreateReadyWithPacketDescriptions(
            kCFAllocatorDefault, block_buf, s->wav_fmt, (CMItemCount)n, apts, NULL, &sb);
        CFRelease(block_buf);
        if (sst != noErr || !sb) {
            if (sb) CFRelease(sb);
            return audio_fail(s, @"CMAudioSampleBufferCreateReadyWithPacketDescriptions failed for WAV audio", nil);
        }

        AVAssetWriterInput *ain = s->audio_input;
        const bool appended = bs_av_run_sync(s->io_queue, s->timeout_ns, @"AVAssetWriter audio appendSampleBuffer", &s->timed_out, ^bool {
            const BOOL ok = [ain appendSampleBuffer:sb];
            CFRelease(sb);
            return ok ? true : false;
        });
        if (!appended) {
            return audio_fail(s, @"AVAssetWriter appendSampleBuffer failed for WAV audio", s->writer.error);
        }

        s->wav_cursor_frame += n;
        s->audio_frame += (int64_t)n;
        if (s->audio_frame == s->audio_limit) return audio_end(s);
        if (!finish_all && s->audio_frame >= target_frame) return true;
    }
    return audio_end(s);
}

// A copy of `sb` with every timestamp moved `offset` earlier, or NULL.
static CMSampleBufferRef shift_sample_buffer_pts(CMSampleBufferRef sb, CMTime offset) {
    CMItemCount count = 0;
    if (CMSampleBufferGetSampleTimingInfoArray(sb, 0, NULL, &count) != noErr || count <= 0) {
        return NULL;
    }
    CMSampleTimingInfo stack_timing[8];
    CMSampleTimingInfo *timing = stack_timing;
    if (count > 8) {
        timing = (CMSampleTimingInfo *)calloc((size_t)count, sizeof(CMSampleTimingInfo));
        if (!timing) return NULL;
    }
    CMSampleBufferRef shifted = NULL;
    if (CMSampleBufferGetSampleTimingInfoArray(sb, count, timing, &count) == noErr) {
        for (CMItemCount i = 0; i < count; i++) {
            if (CMTIME_IS_NUMERIC(timing[i].presentationTimeStamp)) {
                timing[i].presentationTimeStamp =
                    CMTimeSubtract(timing[i].presentationTimeStamp, offset);
            }
            if (CMTIME_IS_NUMERIC(timing[i].decodeTimeStamp)) {
                timing[i].decodeTimeStamp =
                    CMTimeSubtract(timing[i].decodeTimeStamp, offset);
            }
        }
        if (CMSampleBufferCreateCopyWithNewTiming(
                kCFAllocatorDefault, sb, count, timing, &shifted) != noErr) {
            shifted = NULL;
        }
    }
    if (timing != stack_timing) {
        free(timing);
    }
    return shifted;
}

static bool copy_next_audio_sample(BsAvWriter *s, CMSampleBufferRef *out_sb) {
    *out_sb = NULL;
    BsAvSampleBox *box = [[BsAvSampleBox alloc] init];
    AVAssetReaderTrackOutput *aout = s->audio_out;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    dispatch_async(s->io_queue, ^{
        CMSampleBufferRef got = nil;
        @autoreleasepool {
            got = [aout copyNextSampleBuffer];
        }
        pthread_mutex_lock(&box->mu);
        if (box->timed_out) {
            if (got) CFRelease(got);
        } else {
            box->sb = got;
        }
        pthread_mutex_unlock(&box->mu);
        dispatch_semaphore_signal(sem);
    });
    const long waited = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, s->timeout_ns));
    if (waited != 0) {
        pthread_mutex_lock(&box->mu);
        box->timed_out = true;
        if (box->sb) {
            CFRelease(box->sb);
            box->sb = NULL;
        }
        pthread_mutex_unlock(&box->mu);
        s->timed_out = true;
        bs_av_set_error("AVAssetReader copyNextSampleBuffer timed out (CoreMedia XPC stall)");
        return false;
    }
    pthread_mutex_lock(&box->mu);
    *out_sb = box->sb;
    box->sb = NULL;
    pthread_mutex_unlock(&box->mu);
    return true;
}

bool bs_av_audio_pump(BsAvWriter *s, CMTime target_pts, bool finish_all) {
    if (s->audio_done || !s->audio_input) return true;
    const int32_t rate = s->use_wav_pcm ? (int32_t)s->wav_sr : BS_AUDIO_RATE;
    const CMTime target = CMTimeConvertScale(target_pts, rate, kCMTimeRoundingMethod_RoundHalfAwayFromZero);
    if (!CMTIME_IS_NUMERIC(target) || target.value < 0) {
        return audio_fail(s, @"invalid video timestamp during audio mux", nil);
    }
    if (finish_all && target.value < s->audio_limit) s->audio_limit = target.value;
    if (s->audio_frame >= s->audio_limit) return audio_end(s);
    // A frame or readiness poll is not a request for another block. Only
    // interleave pressure may advance audio beyond the current video PTS.
    if (!finish_all && s->audio_frame >= target.value && s->video_input.readyForMoreMediaData) return true;
    if (s->use_wav_pcm) {
        return pump_wav_pcm(s, target.value, finish_all);
    }
    if (!s->audio_reader || !s->audio_out) return true;
    while (s->audio_reader.status == AVAssetReaderStatusReading) {
        if (s->writer.status != AVAssetWriterStatusWriting) {
            return audio_fail(s, @"AVAssetWriter left Writing state during audio pump", s->writer.error);
        }
        bool ready = false;
        if (!wait_audio_ready(s, finish_all, &ready)) return false;
        if (!ready) return true;

        CMSampleBufferRef raw_sb = NULL;
        if (!copy_next_audio_sample(s, &raw_sb)) {
            return audio_fail(s, @"AVAssetReader copyNextSampleBuffer timed out", nil);
        }
        if (!raw_sb) break;
        const CMItemCount count = CMSampleBufferGetNumSamples(raw_sb);
        if (count == 0) {
            CFRelease(raw_sb);
            continue;
        }
        const CMTime local = CMTimeSubtract(CMSampleBufferGetPresentationTimeStamp(raw_sb), s->audio_skip_time);
        const CMTime start = CMTimeConvertScale(local, rate, kCMTimeRoundingMethod_RoundHalfAwayFromZero);
        if (!CMTIME_IS_NUMERIC(start)) {
            CFRelease(raw_sb);
            return audio_fail(s, @"invalid decoded audio timestamp", nil);
        }
        if (start.value <= -count) {
            CFRelease(raw_sb);
            continue;
        }
        if (start.value >= s->audio_limit) {
            CFRelease(raw_sb);
            return audio_end(s);
        }
        // Intersect the decoded PCM block with [0, audio_limit) before appending.
        const CMItemCount first = start.value < 0 ? -start.value : 0;
        const CMItemCount stop = start.value > s->audio_limit - count ? s->audio_limit - start.value : count;
        if (first || stop < count) {
            CMSampleBufferRef slice = NULL;
            const OSStatus st = CMSampleBufferCopySampleBufferForRange(
                kCFAllocatorDefault, raw_sb, CFRangeMake(first, stop - first), &slice);
            CFRelease(raw_sb);
            if (st != noErr || !slice) {
                if (slice) CFRelease(slice);
                return audio_fail(s, @"failed to trim decoded audio to the video range", nil);
            }
            raw_sb = slice;
        }
        CMSampleBufferRef sb = raw_sb;
        if (s->has_audio_skip) {
            CMSampleBufferRef shifted = shift_sample_buffer_pts(raw_sb, s->audio_skip_time);
            CFRelease(raw_sb);
            if (!shifted) {
                return audio_fail(s, @"failed to shift an audio buffer back by the audio skip", nil);
            }
            sb = shifted;
        }
        AVAssetWriterInput *ain = s->audio_input;
        const bool appended = bs_av_run_sync(s->io_queue, s->timeout_ns, @"AVAssetWriter audio appendSampleBuffer", &s->timed_out, ^bool {
            const BOOL ok = [ain appendSampleBuffer:sb];
            CFRelease(sb);
            return ok ? true : false;
        });
        if (!appended) {
            return audio_fail(s, @"AVAssetWriter appendSampleBuffer failed for audio", s->writer.error);
        }
        s->audio_frame = start.value + stop;
        if (s->audio_frame == s->audio_limit) return audio_end(s);
        if (!finish_all && s->audio_frame >= target.value) return true;
    }
    if (s->audio_reader.status == AVAssetReaderStatusFailed) {
        return audio_fail(s, @"AVAssetReader failed while decoding audio for the mux", s->audio_reader.error);
    }
    return audio_end(s);
}