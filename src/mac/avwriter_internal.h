// The AVAssetWriter session shared by the avwriter files (internal to src/mac):
//
//   avwriter_mac.m          the session: open, raw BGRA frames, finish / abort
//   avwriter_slots_mac.m    generation-checked slot table, last error, Aqua check, bounded XPC queue
//   avwriter_audio_mac.m    the optional audio track: LinearPCM -> AAC mux with queue-deadlined
//                           AVAssetReader fallback for non-WAV formats
//   avwriter_wav_mac.m      direct C RIFF/WAVE parser and stereo float32 decoder (zero AVAssetReader XPC)
//   avwriter_capture_mac.m  zero-copy frames: the GPU post-pass canvas renders straight into
//                           the encoder's IOSurface-backed pixel buffers

#ifndef BLOODSHOT_AVWRITER_INTERNAL_H
#define BLOODSHOT_AVWRITER_INTERNAL_H

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#import "canvas_format.h"

#include <stdbool.h>
#include <stdint.h>

// Bit flag OR-ed into `codec_id` by `Encoder.open` under `Backend.Auto`: refuses open immediately
// when no macOS Aqua console GUI session is attached (`bloodshot_av_gui_available() == 0`), so
// headless SSH / CI runs route straight to `ffmpeg` without touching CoreMedia XPC.
#define BS_AV_CODEC_AUTO_GUI 64uLL
// Require hardware H.264/HEVC and prioritize encoding speed over quality.
#define BS_AV_CODEC_DRAFT 128uLL
// Take frames only from the float canvas, in the layout the codec stores: HEVC becomes 10-bit Main10,
// ProRes 4444 gets 16 bits, and H.264 gets 8-bit 4:2:0 that the canvas has already dithered.
#define BS_AV_CODEC_DEEP 256uLL
// Write a piece (avwriter_piece_mac.m): fragmented MP4, silent, one keyframe and no reordering.
#define BS_AV_CODEC_PIECE 512uLL
// Raw GPU capture sessions for Blood's FFmpeg pipe (no AVAssetWriter, Aqua session or XPC).
enum { BS_AV_CAPTURE_RGB48 = 3, BS_AV_CAPTURE_YUV420P = 4 };

// Disjoint 0-based slot-index ranges packed into a handle's low byte as `idx + 1` (media_shared.h),
// so valid low bytes live in 1..255 and no handle range can alias another or spill into the
// generation bits.
enum {
    BS_MAX_WRITERS = 16u,
    BS_AV_RGB_BASE = 128u,
    BS_AV_RGB_SLOTS = 16u,
    BS_AV_YUV_BASE = 160u,
    BS_AV_YUV_SLOTS = 16u,
    BS_AV_HANDLE_LOW_MAX = 0xFFu,
};

_Static_assert(BS_MAX_WRITERS > 0u && BS_AV_RGB_SLOTS > 0u && BS_AV_YUV_SLOTS > 0u,
               "avwriter handle ranges must be non-empty");
_Static_assert(BS_MAX_WRITERS <= BS_AV_RGB_BASE,
               "AVAssetWriter and RGB48 capture handle ranges must be disjoint");
_Static_assert(BS_AV_RGB_SLOTS <= BS_AV_HANDLE_LOW_MAX - BS_AV_RGB_BASE,
               "RGB48 capture handle range overflows the low byte");
_Static_assert(BS_AV_RGB_BASE + BS_AV_RGB_SLOTS <= BS_AV_YUV_BASE,
               "RGB48 and YUV420P capture handle ranges must be disjoint");
_Static_assert(BS_AV_YUV_SLOTS <= BS_AV_HANDLE_LOW_MAX - BS_AV_YUV_BASE,
               "YUV420P capture handle range overflows the low byte");

static inline bool bs_av_handle_in_range(uint64_t handle, uint32_t base, uint32_t slots) {
    const uint64_t low = handle & (uint64_t)BS_AV_HANDLE_LOW_MAX;
    return low > (uint64_t)base && low <= (uint64_t)(base + slots);
}

static inline bool bs_rgb16_is_handle(uint64_t handle) {
    return bs_av_handle_in_range(handle, BS_AV_RGB_BASE, BS_AV_RGB_SLOTS);
}

static inline bool bs_yuv420_is_handle(uint64_t handle) {
    return bs_av_handle_in_range(handle, BS_AV_YUV_BASE, BS_AV_YUV_SLOTS);
}

typedef enum {
    BS_AV_CODEC_H264 = 0,
    BS_AV_CODEC_HEVC = 1,
    BS_AV_CODEC_PRORES4444 = 2,
} BsAvCodec;

// Decoded, validated parameters for opening an AVAssetWriter session (avwriter_mac.m).
typedef struct {
    const uint8_t *path_ptr;
    uint64_t path_len;
    uint32_t width;
    uint32_t height;
    uint32_t fps;
    BsAvCodec codec;
    BsOutput output;
    bool auto_gui;
    bool draft;
    bool deep;
    bool as_piece;
    bool transparent;
    uint64_t crf;
    uint32_t video_bitrate_kbps;
    uint32_t keyframe_interval;
    uint64_t audio_skip_ns;
    const uint8_t *audio_ptr;
    uint64_t audio_len;
} BsAvOpenSpec;

@interface BsAvPiece : NSObject <AVAssetWriterDelegate>
// Closes the written piece. False, with the error set, if nothing was written or it failed.
- (bool)finish;
@end

typedef struct {
    bool in_use;
    uint64_t gen;          // outlives the session: a recycled slot never answers an old handle
    uint32_t width;
    uint32_t height;
    uint32_t fps;
    bool straight_alpha;  // explicit transparent ProRes 4444 only
    bool srgb_transfer;   // >8-bit tracks tagged IEC_sRGB to match sRGB-encoded canvas samples
    BsOutput output;      // the layout of every pixel buffer
    int64_t frame_ix;
    bool failed;
    bool timed_out;
    dispatch_queue_t io_queue;
    int64_t timeout_ns;
    AVAssetWriter *writer;
    BsAvPiece *piece;      // collects the output of a piece; nil when `writer` writes the file itself
    AVAssetWriterInput *video_input;
    AVAssetWriterInputPixelBufferAdaptor *adaptor;
    NSString *output_path;
    // The audio track (avwriter_audio_mac.m): direct C WAV PCM feeder, or fallback AVAssetReader.
    AVAssetWriterInput *audio_input;
    int64_t audio_frame;   // exclusive end already muxed, in local PCM samples
    int64_t audio_limit;   // end of the render in the same clock, INT64_MAX if streaming
    bool use_wav_pcm;
    NSData *wav_data;
    uint64_t wav_data_off;
    uint64_t wav_total_frames;
    uint64_t wav_cursor_frame;
    uint32_t wav_sr;
    uint16_t wav_channels;
    uint16_t wav_bits;
    uint16_t wav_fmt_tag;
    uint16_t wav_block_align;
    CMAudioFormatDescriptionRef wav_fmt;
    AVAssetReader *audio_reader;
    AVAssetReaderTrackOutput *audio_out;
    CMTime audio_skip_time;
    bool has_audio_skip;
    bool audio_done;
    // Zero-copy capture (avwriter_capture_mac.m): the buffer the canvas renders the next frame
    // into, whether it finished, and the last frame appended.
    CVPixelBufferRef staged_pb;
    bool capture_ok;
    CVPixelBufferRef last_pb;
} BsAvWriter;

// --- avwriter_slots_mac.m

// 1 when attached to an active macOS Aqua console GUI session (and BLOODSHOT_HEADLESS is unset), else 0.
uint64_t bloodshot_av_gui_available(void);
void bloodshot_av_set_headless_for_test(uint64_t force);
uint64_t bloodshot_av_last_error(uint8_t *out_ptr, uint64_t out_len);
// Per-call CoreMedia XPC deadline in nanoseconds (default 10 s, overridable via BLOODSHOT_AV_TIMEOUT_MS).
int64_t bs_av_timeout_ns(void);
// Runs `work` on serial queue `q` with deadline `timeout_ns`. Heap-safe on timeout (`*out_timed_out = true`).
bool bs_av_run_sync(dispatch_queue_t q, int64_t timeout_ns, NSString *what, bool *out_timed_out, bool (^work)(void));

// The open writer behind `handle`, or NULL for a handle that is closed, recycled or made up.
BsAvWriter *bs_av_slot(uint64_t handle);
// Acquires an in-flight lease on the open writer behind `handle`; pair every non-NULL result
// (NULL is a no-op) with `bs_av_slot_release` so finish/abort waits before tearing down resources.
BsAvWriter *bs_av_slot_acquire(uint64_t handle);
void bs_av_slot_release(BsAvWriter *s);
// Claims a free writer slot, reset to a fresh session with no audio track, and yields its handle.
BsAvWriter *bs_av_slot_alloc(uint64_t *out_handle);
// Publishes a freshly initialized slot so handle lookups can acquire it.
void bs_av_slot_mark_ready(BsAvWriter *s);
// Marks the slot closing and waits for in-flight leases to drain; NULL if already closed/stale.
BsAvWriter *bs_av_slot_retire(uint64_t handle);
// Quarantines the slot while releasing owned resources, then frees it keeping its generation.
void bs_av_slot_free(BsAvWriter *s);
// Set the message `bloodshot_av_last_error` returns; "" clears it.
void bs_av_set_error(const char *msg);
void bs_av_set_error_ns(NSString *prefix, NSError *err);

// --- avwriter_mac.m

// A pixel buffer from the writer's pool, or NULL with the error set.
CVPixelBufferRef bs_av_alloc_pixel_buffer(BsAvWriter *s, bool mark_failed);
// Indexed by (alpha << 8) | channel. The same 8-bit conversion for CPU frames and Metal capture.
const uint8_t *bs_av_straight_lut(void);
// Tags `pb` with BT.709 primaries and YCbCr matrix, plus IEC sRGB (when `srgb_transfer`) or
// BT.709 transfer matching AVVideoColorPropertiesKey so the encoder does not guess or re-curve.
void bs_av_attach_bt709(CVPixelBufferRef pb, bool srgb_transfer);
// Waits until the video input takes another frame, muxing audio up to it meanwhile, and yields
// that frame's presentation time. False (the writer marked failed) if it never becomes ready or
// the audio mux fails.
bool bs_av_frame_ready(BsAvWriter *s, CMTime *out_pts);
// Appends `pb` at `pts` and advances the frame counter. On failure marks the writer failed and
// reports "`what`: reason".
bool bs_av_append_frame(BsAvWriter *s, CVPixelBufferRef pb, CMTime pts, NSString *what);

// --- avwriter_audio_mac.m

// A film that asks for an audio track gets one or an error, never a silent video: each of these
// reports its failure through `bs_av_set_error`.

// Adds a 48 kHz stereo audio input to `writer` for the file at `path`: 24-bit little-endian
// LinearPCM when `lossless_pcm` is true (ProRes 4444), otherwise AAC. nil on missing file or refusal.
AVAssetWriterInput *bs_av_audio_add_input(AVAssetWriter *writer, NSString *path, bool lossless_pcm);
// Starts feeding PCM from `path` at `skip_ns` into `s->audio_input` (direct C WAV parser for
// RIFF/WAVE, queue-deadlined AVAssetReader otherwise). False if unreadable or invalid.
bool bs_av_audio_start(BsAvWriter *s, NSString *path, uint64_t skip_ns);
// Keeps audio near `target_pts`, allowing writer-requested interleave up to `audio_limit`.
// With `finish_all`, drains and ends the track at the actual video duration.
// False, with the writer marked failed, if the decode fails or the writer refuses a buffer.
bool bs_av_audio_pump(BsAvWriter *s, CMTime target_pts, bool finish_all);

// --- avwriter_wav_mac.m

// Parses standard RIFF/WAVE LinearPCM (16/24/32-bit int) and IEEE float (32/64-bit) mono/stereo.
// Sets `*out_fallback = true` only for non-WAVE or compressed codecs.
bool bs_av_wav_try_start(BsAvWriter *s, NSString *path, uint64_t skip_ns, bool *out_fallback);
// Decodes `n` PCM frames from `src` into interleaved stereo float32 `pcm`.
void bs_av_wav_decode_chunk(float *pcm, const uint8_t *src, uint64_t n, uint16_t ftag,
                            uint16_t bits, uint16_t ch, uint16_t stride, uint16_t samp_bytes);

// --- avwriter_piece_mac.m

// A writer that hands its output to `*out_piece`, which writes `path`. The caller keeps it until writing ends.
AVAssetWriter *bs_av_piece_open(NSString *path, BsAvPiece **out_piece);

// --- avwriter_capture_mac.m

// The CoreVideo pixel format of `output`.
OSType bs_av_pixel_format(BsOutput output);
// Drops the staged and the last captured pixel buffer.
void bs_av_capture_release(BsAvWriter *s);
// Opens/closes a raw GPU capture session (RGB48 or YUV420P) for the FFmpeg pipe.
uint64_t bs_raw_capture_open(uint64_t codec_id, uint32_t w, uint32_t h);
bool bs_raw_capture_close(uint64_t handle);

// --- avwriter_yuv_mac.m

uint64_t bs_yuv420_open(uint32_t w, uint32_t h);
bool bs_yuv420_close(uint64_t handle);
bool bs_yuv420_receipt(uint64_t handle, uint8_t *digest);

#endif