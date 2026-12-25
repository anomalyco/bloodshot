// Portable C23 resident linear EXR sequence cache, canonical RGBA16Float SHA-256,
// and Rec.709 OETF BGRA8 preview converter for the linear reference renderer, shared by the
// Linux host and the Windows host (compiled directly with clang-cl).
// A sequence may also be a stream-plate source whose plates the plate bridge renders on demand over
// BLOODSHOT_PLATE_FD (src/plate_ipc.h).
#ifndef BLOODSHOT_LINUX_LINEAR_SEQ_H
#define BLOODSHOT_LINUX_LINEAR_SEQ_H

#include "../mac/linear_exr.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#include "../win/media_shared.h"
enum { BS_LINEAR_PATH_MAX = BS_MEDIA_PATH_MAX };
static inline bool bs_linear_path_absolute_n(const char *path, size_t n) {
  return bs_media_path_is_absolute_n(path, n);
}
static inline bool bs_linear_path_absolute(const char *path) {
  return bs_media_path_is_absolute(path);
}
#else
#if defined(__linux__)
// Strict C23 translation units need the platform limit without GNU extensions.
#include <linux/limits.h>
#else
#include <limits.h>
#endif
enum { BS_LINEAR_PATH_MAX = PATH_MAX };
// A sequence path is rooted: POSIX takes an absolute path, Windows a drive or share path.
static inline bool bs_linear_path_absolute_n(const char *path, size_t n) {
  return path && n && path[0] == '/';
}
static inline bool bs_linear_path_absolute(const char *path) {
  return bs_linear_path_absolute_n(path, path ? strlen(path) : 0);
}
#endif

enum { BS_LINUX_SEQ_SLOTS = 16 };

typedef struct {
  uint64_t hits, misses, dirty_reloads, evictions, resident_frames, resident_bytes;
} BsLinuxCacheStats;

typedef struct BsLinuxSeqCache BsLinuxSeqCache;

BsLinuxSeqCache *bs_linux_seq_create(uint32_t width, uint32_t height, size_t budget_bytes);
void bs_linux_seq_destroy(BsLinuxSeqCache *cache);

bool bs_linux_seq_bind_still(BsLinuxSeqCache *cache, uint32_t slot, const char *path,
                             const char *layer, char *err, size_t cap);
bool bs_linux_seq_bind_pattern(BsLinuxSeqCache *cache, uint32_t slot, const char *pattern,
                               int64_t frame_origin, uint64_t count, const char *layer,
                               char *err, size_t cap);
bool bs_linux_seq_bind_list(BsLinuxSeqCache *cache, uint32_t slot, const char *paths_nl,
                            size_t len, const char *layer, char *err, size_t cap);

#if !defined(_WIN32)
// A stream-plate sequence: `index` is the source as the project host numbered it (0..15), pictures
// are zero based and the bridge adds `frame_origin` when it renders. Each fetch asks the plate
// owner over BLOODSHOT_PLATE_FD and decodes `layer` ("" for the default EXR layer, or a
// 1..128 byte layer name for OPEN_EXR_MULTILAYER); a resident matching generation is a hit.
bool bs_linux_seq_bind_stream(BsLinuxSeqCache *cache, uint32_t slot, uint32_t index,
                            int64_t frame_origin, uint64_t count, const char *layer,
                            char *err, size_t cap);
#endif

// Fetch decoded top-down associated RGBA16Float pixels for (slot, picture).
// Checks the file identity (lstat on POSIX, volume serial + file index on Windows); reloads
// ONLY when missing or dirty. A live stream-plate frame uses its generation. Marks entry in_use.
const BsHalf *bs_linux_seq_fetch(BsLinuxSeqCache *cache, uint32_t slot, uint64_t picture,
                                 char *err, size_t cap);

void bs_linux_seq_end_frame(BsLinuxSeqCache *cache);
BsLinuxCacheStats bs_linux_seq_stats(const BsLinuxSeqCache *cache);
uint64_t bs_linux_seq_count(const BsLinuxSeqCache *cache, uint32_t slot);

// Canonical top-down packed RGBA16Float SHA-256 (64 lowercase hex + NUL).
void bs_linux_sha256_hex(const void *data, size_t len, char hex[65]);

// Linear Rec.709 RGBA16Float -> tight BGRA8 (BT.709 OETF, crop, nearest/bilinear scale).
bool bs_linux_linear_to_bgra8(const BsHalf *src, uint32_t src_w, uint32_t src_h,
                              bool transparent, uint32_t crop_x, uint32_t crop_y,
                              uint32_t crop_w, uint32_t crop_h, uint32_t dst_w, uint32_t dst_h,
                              uint8_t *dst_bgra, size_t dst_cap, char *err, size_t cap);

#endif