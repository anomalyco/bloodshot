// Opt-in GPU OpenImageDenoise (OIDN) Metal denoising selected by BLOODSHOT_DENOISE=oidn.
// Dynamically loaded via dlopen with zero link-time dependency; callers hold the canvas lock.
#pragma once

#import <Metal/Metal.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma GCC visibility push(hidden)

enum {
    BS_OIDN_FLAG_SPLIT = 1u,
    BS_OIDN_FLAG_FRONT = 2u,
    BS_OIDN_FLAG_GUIDES = 4u,
    BS_OIDN_FLAG_MIST = 8u,
    BS_OIDN_FLAG_CLAMP = 16u,
    BS_OIDN_FLAG_BYPASS = 32u,
};

typedef struct { uint32_t w, h, flags, ox, oy; } BsOidnParams;

typedef struct {
    id<MTLBuffer> color, albedo, normal, alpha; // alpha: half4(bypass_rgb or -1, alpha)
    bool f32;
} BsOidnScratch;

// True only when BLOODSHOT_DENOISE is literally "oidn". Never loads any library.
bool bs_trace_oidn_enabled(void);

// Loads libOpenImageDenoise.dylib and initializes the cached Metal OIDN device, RT filter,
// and pack/unpack Metal pipelines. Writes an explicit diagnostic into `err` on failure.
// Records whether the active Scene3D exposure has finite-aperture DOF (under the canvas lock)
// so BLOODSHOT_DENOISE_AUX=auto prefilters noisy primary guides without marking the frame as mist.
void bs_trace_oidn_set_dof(bool active);

// `mist`: a lit medium is in the scene, so unless BLOODSHOT_DENOISE_AUX says otherwise the guides are prefiltered
// (likewise when DOF is active via bs_trace_oidn_set_dof).
bool bs_trace_oidn_ready(bool mist, char *err, size_t cap);

// Packs linear HDR beauty (combining demodulated `diff` with `albedo`, `spec`, and optional
// `front` when `spec != nil`, or taking `diff` directly at denoise_passes == 0) with a gentle
// 3x3 luminance-MAD firefly clamp on `diff`/`spec`, plus clamped linear albedo and world-space
// normal guides, bypasses full-coverage noise-free primary-hit emitters around OIDN, executes
// the cached OIDN RT filter on Metal, and encodes the unpack into `dst`
// on a fresh command buffer returned to the caller.
// Consumes `cb` (commits asynchronously on the shared queue when oidnExecuteFilterAsync is
// available, or waits via bs_metal_finish on the synchronous fallback); returns nil on failure.
id<MTLCommandBuffer> bs_trace_oidn(id<MTLCommandBuffer> cb, id<MTLTexture> diff,
                                   id<MTLTexture> spec, id<MTLTexture> front,
                                   id<MTLTexture> albedo, id<MTLTexture> guide,
                                   id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                   uint32_t w, uint32_t h, bool mist, char *err, size_t cap);

// Denoises a linear RGBA16F sub-rect `[ox, ox+w) x [oy, oy+h)` of `src` into `dst` (may alias
// `src`), preserving alpha in a dedicated buffer. Pass both `albedo` and `normal` for guided
// denoising, or both nil for color-only RT denoising. When `clamp_fireflies` is true, applies
// the 3x3 luminance-MAD isolated-outlier clamp before OIDN. Consumes `cb` and returns a fresh
// command buffer with the unpack encoded; call `bs_trace_oidn_finish` once it completes.
id<MTLCommandBuffer> bs_oidn_filter_rgba16f(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                            id<MTLTexture> albedo, id<MTLTexture> normal,
                                            id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                            uint32_t w, uint32_t h, bool clamp_fireflies,
                                            char *err, size_t cap);

// Waits for any asynchronously committed OIDN pack command buffer and checks the OIDN device error
// once the frame's unpack command buffer finishes (or drains it on an aborted exposure).
bool bs_trace_oidn_finish(char *err, size_t cap);

// Internal seam between pathtrace_resolve_mac.m (pack/unpack MSL) and pathtrace_oidn_mac.m (runtime).
bool bs_oidn_ensure_pipelines(bool f32, char *err, size_t cap);
bool bs_oidn_prepare(uint32_t w, uint32_t h, bool guided, bool mist,
                     BsOidnScratch *out, double *init_ms, char *err, size_t cap);
bool bs_oidn_execute(id<MTLCommandBuffer> cb, uint32_t w, uint32_t h,
                     bool guided, bool split, double init_ms, char *err, size_t cap);
void bs_oidn_abort_async(void);

#pragma GCC visibility pop
