// Custom Metal shader runner's shared uniforms, cache slot layout and LRU entry points.
#ifndef BLOODSHOT_SHADER_CUSTOM_INTERNAL_H
#define BLOODSHOT_SHADER_CUSTOM_INTERNAL_H

#import "canvas_internal.h"
#import "field_history_internal.h"
#include <pthread.h>
#include <stddef.h>

#pragma GCC visibility push(hidden)

// Packed into ShaderRect slot 7 (f32): integer handles in 1..2^24 round-trip bit-for-bit.
enum { BS_CU_MAX = 64, BS_CU_HANDLE_MAX = 1 << 24 };
enum { BS_CU_PRIMARY = 10 }; // First texture after the field view bindings.

typedef struct {
    uint32_t w, h;              // canvas, device px
    uint32_t x0, y0;            // dispatch origin, device px
    uint32_t rw, rh;            // dispatch size, device px
    uint32_t stride;            // frame row stride, device px
    float scale;                // px per point
    float time_s, alpha;        // film time, stamp opacity
    float rx, ry, rw_pt, rh_pt; // the rect in logical points
    float params[16];           // typed stamp parameters
    float zoom;                 // the camera zoom the stamp was drawn under
    float change[5];            // frame differentials for a field view
} BmCustomUni;

_Static_assert(sizeof(BmCustomUni) == 144 && sizeof(BmCustomUni) == 36 * sizeof(uint32_t) &&
               alignof(BmCustomUni) == 4,
               "BmCustomUni must match CUSTOM_MSL_PREAMBLE in src/gpu/shader_registry.blood");
_Static_assert(offsetof(BmCustomUni, h) == 4 && offsetof(BmCustomUni, x0) == 8 &&
               offsetof(BmCustomUni, y0) == 12 && offsetof(BmCustomUni, rw) == 16 &&
               offsetof(BmCustomUni, rh) == 20 && offsetof(BmCustomUni, stride) == 24 &&
               offsetof(BmCustomUni, scale) == 28 && offsetof(BmCustomUni, time_s) == 32 &&
               offsetof(BmCustomUni, alpha) == 36 && offsetof(BmCustomUni, rx) == 40 &&
               offsetof(BmCustomUni, ry) == 44 && offsetof(BmCustomUni, rw_pt) == 48 &&
               offsetof(BmCustomUni, rh_pt) == 52 && offsetof(BmCustomUni, params) == 56 &&
               offsetof(BmCustomUni, zoom) == 120 && offsetof(BmCustomUni, change) == 124,
               "BmCustomUni field offsets");


#import "shader_volume.h"
// shader_volume.h defines plain static helpers used across the cache and dispatch TUs.
static inline void bs_cu_volume_refs(void) { (void)volume_create; (void)volume_pass; }

typedef struct {
    uint64_t hash, stamp;
    uint32_t handle, gen;
    id<MTLComputePipelineState> pipe, scatter;
    NSString *src, *entry, *map_path, *model;
    BsFieldPlanes planes;
    BsVolume volume;
    id<MTLBuffer> view_data, deposits; // Per immutable view; outside the shared planes.
    BsFieldLayout timeline;
    bool wants_src, wants_plate, wants_primary, hdr;
} BsCustomSlot;

// Fields are immutable scene data. Generate the mip chains only on a cache
// miss, outside the frame command buffer. There is no previous-frame input.
typedef struct {
    const float *data, *view_data;
    NSUInteger bytes, view_bytes;
    uint32_t width, height;
    NSString *model;
    BsFieldLayout timeline;
} BsFieldSource;

extern pthread_mutex_t g_cu_mu;

void bs_cu_err_set(const char *msg);
bool bs_cu_err_get(char *out_buf, size_t out_cap);
uint64_t bs_cu_err_copy(uint8_t *out_ptr, uint64_t out_len);
uint32_t bs_cu_fail(char *err_buf, size_t err_cap, const char *msg, bool locked);
BsCustomSlot *bs_cu_slot_locked(uint64_t handle, bool *stale);
uint32_t bs_cu_compile(NSString *map_path, const BsFieldSource *field, const char *msl_src,
                       size_t src_len, const char *entry_name, char *err_buf, size_t err_cap);

#pragma GCC visibility pop

#endif
