// Opt-in GPU OpenImageDenoise (OIDN) Metal denoising selected by BLOODSHOT_DENOISE=oidn.
// Dynamically loaded via dlopen with zero link-time dependency; callers hold the canvas lock.
#pragma once

#import <Metal/Metal.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma GCC visibility push(hidden)

// True only when BLOODSHOT_DENOISE is literally "oidn". Never loads any library.
bool bs_trace_oidn_enabled(void);

// Loads libOpenImageDenoise.dylib and initializes the cached Metal OIDN device, RT filter,
// and pack/unpack Metal pipelines. Writes an explicit diagnostic into `err` on failure.
// `mist`: a lit medium is in the scene, so unless BLOODSHOT_DENOISE_AUX says otherwise the guides are prefiltered.
bool bs_trace_oidn_ready(bool mist, char *err, size_t cap);

// Packs linear HDR beauty (combining demodulated `diff` with `albedo`, `spec`, and optional
// `front` when `spec != nil`, or taking `diff` directly at denoise_passes == 0) plus clamped
// linear albedo and world-space normal guides, executes the cached OIDN RT filter on Metal,
// and encodes the unpack into `dst` on a fresh command buffer returned to the caller.
// Consumes `cb` (commits asynchronously on the shared queue when oidnExecuteFilterAsync is
// available, or waits via bs_metal_finish on the synchronous fallback); returns nil on failure.
id<MTLCommandBuffer> bs_trace_oidn(id<MTLCommandBuffer> cb, id<MTLTexture> diff,
                                   id<MTLTexture> spec, id<MTLTexture> front,
                                   id<MTLTexture> albedo, id<MTLTexture> guide,
                                   id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                   uint32_t w, uint32_t h, bool mist, char *err, size_t cap);

// Waits for any asynchronously committed OIDN pack command buffer and checks the OIDN device error
// once the frame's unpack command buffer finishes (or drains it on an aborted exposure).
bool bs_trace_oidn_finish(char *err, size_t cap);

#pragma GCC visibility pop
