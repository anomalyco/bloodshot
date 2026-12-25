// Residency for linear EXR frames: up to sixteen bound slots, each a still, an indexed
// sequence (printf or '#' pattern), an explicit path list or a stream-plate source whose plates
// the plate bridge renders on demand over BLOODSHOT_PLATE_FD, decoded into an RGBA16Float plate
// and kept on the GPU until the byte budget or a rebind takes it away.
//
// A stream-plate picture is asked for by the slot's source index and zero-based picture; the cached
// plate's generation rides along, so a still-current plate is a hit with no request payload
// to decode, and a new generation replaces that picture's plate in place.
//
// A file-backed frame is identified by its path's lstat identity (device, inode, size,
// mtime, ctime), so a frame overwritten in place is reloaded once and then hits again, and a
// reload that fails leaves every cached frame exactly as it was. A stream-plate picture is identified
// by the generation the plate bridge reported instead, pointing at a persistent ba-frames EXR.
// Hits do no disk I/O and no decode.
//
// No locking: one cache belongs to one render thread.
#ifndef BLOODSHOT_LINEAR_SEQ_CACHE_H
#define BLOODSHOT_LINEAR_SEQ_CACHE_H

#import <Metal/Metal.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { BS_LINEAR_SEQ_SLOTS = 16 };

// A budget eviction counts in evictions; frames dropped because a slot was rebound, or
// because every resident frame was still in use this frame, do not.
typedef struct {
    uint64_t hits, misses, dirty_reloads, evictions, resident_frames, resident_bytes;
} BsLinearCacheStats;

typedef struct BsLinearSeqCache BsLinearSeqCache;

// NULL for a zero or oversized frame size. A zero budget means 512 MiB, never less than
// one whole frame.
BsLinearSeqCache *bs_linear_seq_cache_create(uint32_t width, uint32_t height, size_t budget_bytes);
void bs_linear_seq_cache_destroy(BsLinearSeqCache *cache);

// `pattern` holds exactly one frame number, either one integer printf conversion
// (`%d`, `%04d`, `%010lld`, at most one, `%%` for a literal percent, nothing else) or one run
// of one to twelve '#' that zero-pads a non-negative frame and prefixes '-' to a negative
// one. Frames are `frame_origin + i` for i in [0, count). `layer` is "" for the default
// top-level layer or a 1..128 byte layer name.
bool bs_linear_seq_bind_pattern(BsLinearSeqCache *cache, uint32_t slot, const char *pattern,
                                int64_t frame_origin, uint64_t count, const char *layer, char *err, size_t cap);

// `paths_nl` holds `len` bytes of newline-separated paths (a trailing newline is allowed,
// CRLF is accepted); picture i is the i-th non-empty line. Every path must be absolute.
bool bs_linear_seq_bind_list(BsLinearSeqCache *cache, uint32_t slot, const char *paths_nl, size_t len,
                             const char *layer, char *err, size_t cap);

// One frame, picture 0.
bool bs_linear_seq_bind_still(BsLinearSeqCache *cache, uint32_t slot, const char *path,
                              const char *layer, char *err, size_t cap);

// A stream-plate source: `index` is the sequence as the project numbered it (0..15), pictures are
// zero based and the plate bridge adds `frame_origin` when it renders. The plate arrives over
// BLOODSHOT_PLATE_FD and decodes `layer` ("" for default, or a 1..128 byte EXR layer name).
bool bs_linear_seq_bind_stream(BsLinearSeqCache *cache, uint32_t slot, uint32_t index,
                             int64_t frame_origin, uint64_t count, const char *layer,
                             char *err, size_t cap);

// The resident RGBA16Float texture for `picture`, or nil with err set. Borrowed for as long
// as the frame lasts: no fetch, rebind or destroy may run while it is in use.
id<MTLTexture> bs_linear_seq_fetch(BsLinearSeqCache *cache, uint32_t slot, uint64_t picture, char *err, size_t cap);

// Ends the frame: every resident frame becomes evictable.
void bs_linear_seq_end_frame(BsLinearSeqCache *cache);

BsLinearCacheStats bs_linear_seq_stats(const BsLinearSeqCache *cache);
uint64_t bs_linear_seq_count(const BsLinearSeqCache *cache, uint32_t slot);

#endif
