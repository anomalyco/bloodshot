#pragma once
// Shared hidden state and helpers for the macOS AVFoundation movie reader.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma GCC visibility push(hidden)
#define FRAMES_EXPORT __attribute__((visibility("default")))

enum {
    FRAMES_MAX_VIDEO_SIDE = 8192,
    FRAMES_MAX_VIDEO_PIXELS = 40000000,
    FRAMES_MAX_COUNT = 2000000,
    FRAMES_MAX_RATE = 192000,
    FRAMES_MAX_CHANNELS = 8,
};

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

int bs_frames_set_error(const char *message);
bool bs_frames_time_to_ticks_round(CMTime t, int32_t scale, int64_t *out);
bool bs_frames_start_audio_reader(BsFramesMovie *m);
int64_t bs_frames_read_audio(BsFramesMovie *m, uint64_t end, uint64_t *pts,
                             float *pcm, size_t capacity);

#pragma GCC visibility pop
