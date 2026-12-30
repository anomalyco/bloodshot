#pragma once
#import <AVFoundation/AVFoundation.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>

#define BS_VIDEO_SLOTS 32u
#define BS_VIDEO_MAX_SAMPLES (1u << 24)
#define BS_VIDEO_PROBE_SAMPLES (1u << 20)
#define BS_VIDEO_CODEC_PNG 0x706e6720u // 'png '
#define BS_VIDEO_PNG_MAX_PIXELS (64u * 1024u * 1024u)
#define BS_VIDEO_BATCH 4u
#define BS_VIDEO_WINDOW (16u + BS_VIDEO_BATCH) // AVC/HEVC reorder depth plus read-ahead
#define BS_VIDEO_DEEP_RING 3u

// Low two bits: clockwise quarter turns in top-left coordinates. Bit 2: reflect X
// after rotation. Translation cancels when rebasing the transformed bounds to (0,0).
enum { BS_VIDEO_MIRROR = 4, BS_VIDEO_UNSUPPORTED = 8 };

// Both kinds of reader bind the selected presentation picture, never a decoder cursor.
typedef struct {
    int64_t pts;        // unrounded media ticks, before the movie edit
    uint64_t start_ns;  // local presentation time, floored exactly like frame_to_ns
    uint32_t decode;    // sample number on the compressed stream
    uint32_t sync;      // start of this picture's decode run
} BsVideoFrame;

typedef struct {
    int64_t pts;
    CVPixelBufferRef pixels;
    size_t allowance; // nonzero only for optional reverse pictures
} BsVideoImage;

// The editor owns the producer. All this side receives is its clock, a slot on
// an inherited private channel, and the requested tightly packed BGRA picture.
__attribute__((visibility("hidden")))
@interface BsTakeReader : NSObject
- (instancetype)initWithName:(NSString *)name meta:(uint64_t *)meta frames:(BsVideoFrame **)frames;
- (CVPixelBufferRef)picture:(uint32_t)index;
@end

__attribute__((visibility("hidden")))
@interface BsVideoReader : NSObject {
@public
    uint32_t width, height;
    uint32_t orientation, display_width, display_height;
    VTPixelRotationSessionRef rotation;
    CVPixelBufferPoolRef pool;
    CVPixelBufferPoolRef gbr_pool;
    CVPixelBufferPoolRef png_pool;
    os_unfair_lock gbr_lock;
    NSDictionary *pool_limits;
    CVPixelBufferRef rotated;
    uint32_t rotated_index, rotated_flags;
    uint32_t samples, count;
    BsVideoFrame *frames;
    BsTakeReader *take;
    NSString *source_path;
    pthread_t owner;
    AVSampleBufferGenerator *generator;
    AVSampleBufferRequest *request;
    VTDecompressionSessionRef decoder;
    CMVideoFormatDescriptionRef format;
    OSType decode_format;
    id<MTLTexture> deep_ring[BS_VIDEO_DEEP_RING];
    uint32_t deep_cur, deep_next;
    uint32_t deep_index, deep_orientation, deep_flags;
    uint32_t position, run_start, next, last;
    BsVideoImage images[BS_VIDEO_WINDOW];
    uint32_t used;
    atomic_int decode_error;
    bool failed;
    bool has_alpha, premultiplied, has_inter, gbr_444, is_png, deep_capable, linear_transfer;
}
@end

// --- video_reader_index_mac.m
bool bs_video_fail(const char *message);
bool bs_video_status(const char *what, OSStatus status);
OSStatus bs_video_create_decoder(BsVideoReader *r, OSType pixel_format,
                                 VTDecompressionOutputCallback output_cb, VTDecompressionSessionRef *out);
bool bs_video_open(BsVideoReader *r, const uint8_t *path, uint64_t len, uint64_t *meta,
                   bool probe, VTDecompressionOutputCallback output_cb);
uint64_t bs_video_copy_path(BsVideoReader *r, uint8_t *out, uint64_t cap);

// --- video_reader_png.h (compiled in video_reader_mac.m)
bool bs_video_png_probe(CMSampleBufferRef sample, uint32_t width, uint32_t height,
                        bool *out_deep, bool *out_alpha);
