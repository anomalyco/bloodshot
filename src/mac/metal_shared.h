// The Metal runtime shared by every bloodshot GPU pass on Apple Silicon: ShaderStamp
// (shader_mac.m), LayerComp (layer_mac.m), MacroLens (lens_mac.m), CinemaGrade (cinema_mac.m),
// the shutter (shutter_mac.m) and the post-pass canvas that chains them (canvas_mac.m).
//
// Internal to src/mac: nothing here is a `bloodshot_*` symbol.

#ifndef BLOODSHOT_METAL_SHARED_H
#define BLOODSHOT_METAL_SHARED_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>

#include "err_shared.h"

enum { BS_ERR_CAP = BS_ERROR_CAP };

// Stores "`prefix`: `err`'s description" (just `prefix` when `err` is nil).
void bs_err_set_ns(char *err_buf, size_t err_cap, const char *prefix, NSError *err);

// The process-wide device and its command queue; nil on a machine without Metal.
id<MTLDevice> bs_metal_device(void);
id<MTLCommandQueue> bs_metal_queue(void);

// Compiles the kernel `fn_name` of the MSL `source` into a compute pipeline on the shared device.
// Returns nil with the reason in `err_buf` on failure. Consecutive calls with one `source` share
// one compile.
id<MTLComputePipelineState> bs_metal_compile_pipeline(NSString *source, NSString *fn_name, char *err_buf, size_t err_cap);

// A compute or blit encoder on `cb`, or nil with "failed creating the `what` ... encoder" in
// `err_buf`. Metal hands back nil for a command buffer it cannot encode into, and messaging nil
// is a silent no-op, so every pass takes its encoders from here and fails loudly instead of
// dropping itself. `bloodshot_gpu_fail_next_encoders` makes the next n calls fail (tests).
id<MTLComputeCommandEncoder> bs_metal_compute(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap);
id<MTLBlitCommandEncoder> bs_metal_blit(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap);
id<MTLAccelerationStructureCommandEncoder> bs_metal_accel(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap);
bool bs_metal_fault_pending(void);

// Dispatches `w x h` threads in 16 x 16 groups and ends `ce`. False, with nothing encoded, when
// `ce` is nil.
bool bs_metal_dispatch(id<MTLComputeCommandEncoder> ce, NSUInteger w, NSUInteger h);
// Waits for an already-committed `cb` (never blocking on an uncommitted buffer) and returns true
// only when it finished with MTLCommandBufferStatusCompleted and a nil error.
bool bs_metal_wait(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap);
// Commits `cb` and waits via `bs_metal_wait`. Returns false with "`what` (status=...): reason" on failure.
bool bs_metal_finish(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap);

// A private-storage texture on the shared device, for intermediates the CPU never touches.
id<MTLTexture> bs_metal_texture(MTLPixelFormat fmt, uint32_t w, uint32_t h, MTLTextureUsage usage, NSUInteger mips);

// Makes `*buf` a shared-storage buffer of at least `len` bytes, keeping one that is big enough.
bool bs_shared_buf_ensure(id<MTLBuffer> __strong *buf, uint64_t len);

// A BGRA8 or linear RGBA16F texture whose rows lie one after another in a shared buffer.
typedef struct {
    id<MTLBuffer> buf;
    id<MTLTexture> tex;
    NSUInteger bpr;  // row stride in `buf`: width * bytes per pixel rounded up to the device's alignment
} BsSharedTex;

// Makes `t` a `w x h` texture of `fmt`, keeping one that already is. False if allocation fails.
bool bs_shared_tex_ensure(BsSharedTex *t, MTLPixelFormat fmt, uint32_t w, uint32_t h, MTLTextureUsage usage);
// Copies `region` of the tight frame `frame` (rows of width * bpp: 8 for RGBA16F, 4 otherwise) into the texture.
void bs_shared_tex_upload(const BsSharedTex *t, const uint8_t *frame, MTLRegion region);
// Copies `region` of the texture back into the tight frame `frame` (same pixel stride).
void bs_shared_tex_download(const BsSharedTex *t, uint8_t *frame, MTLRegion region);

// A BGRA8 frame in one shared buffer, seen as `BGRA8Unorm` (read/write codes) and as
// `BGRA8Unorm_sRGB` (hardware sRGB decode on read, raw copy as a blit target).
typedef struct {
    id<MTLBuffer> buf;
    id<MTLTexture> unorm;
    id<MTLTexture> srgb;
    NSUInteger bpr;  // row stride in `buf`
} BsDualTex;

// Makes `t` a `w x h` frame, keeping one that already is. False if allocation fails.
bool bs_dual_tex_ensure(BsDualTex *t, uint32_t w, uint32_t h);
// Reads a source crop into tight BGRA8 rows, downscaling directly from shared storage.
bool bs_dual_tex_download(const BsDualTex *t, uint8_t *frame, uint64_t len, uint32_t w, uint32_t h,
                          MTLRegion crop, char *err_buf, size_t err_cap);

// Wraps an immutable C23 #embed byte array as an NSString without copying.
static inline NSString *bs_embed_msl(const char *bytes, size_t len) {
    return [[NSString alloc] initWithBytesNoCopy:(void *)bytes length:len
                                        encoding:NSUTF8StringEncoding freeWhenDone:NO];
}

// The MSL prelude every procedural stamp pass shares: the sRGB transfer pair, interleaved
// gradient noise, a PCG white uniform, TPDF dither, and the BGRA8 byte pack/unpack. Each pass
// concatenates it in front of its own kernel source (shader_stamps_mac.m, shader_ink_mac.m,
// shutter_mac.m, layer_mac.m), so the helpers have one definition.
NSString *bs_metal_msl_common(void);

// The device-pixel box [x0, y0, x1, y1) a point-space rect covers at `scale` px per point,
// grown by `pad_px` device pixels and clipped to `width` x `height`. False when it is empty.
bool bs_device_box(
    float x0_pt,
    float y0_pt,
    float x1_pt,
    float y1_pt,
    float pad_px,
    float scale,
    uint32_t width,
    uint32_t height,
    long out[4]
);

// Fills `taps` with the (offset, weight) pairs of a normalised Gaussian of `sigma` px, sampled
// with paired bilinear taps: at most `max_taps` pairs, a kernel of at most 3 sigma. Returns the
// pair count, the centre weight in `*w0` and the kernel's reach in px in `*reach`.
int bs_gauss_taps(float sigma, int max_taps, float *taps, float *w0, long *reach);

#endif
