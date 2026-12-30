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

// Truncated 128-bit SHA-256 key for optional MTLBinaryArchive pipeline caches (metal_archive_mac.m).
typedef struct {
    uint64_t hi;
    uint64_t lo;
} BsMetalDigest;

typedef struct {
    const char *log_prefix;
    const char *lock_name;
    const char *tmp_prefix;
    double lib_ms;
} BsMetalArchiveOpts;

// SHA-256 of tag, raw metadata, device.name, optional device.architecture.name (macOS 14+),
// kern.osversion, and full MSL source UTF-8.
BsMetalDigest bs_metal_source_digest(id<MTLDevice> device,
                                     const char *tag, size_t tag_len,
                                     const void *meta, size_t meta_len,
                                     bool include_arch,
                                     NSString *source);

// SHA-256 key for a general compute library, mixing device identity/architecture, OS build,
// MTLCompileOptions, and full MSL source UTF-8.
BsMetalDigest bs_metal_library_digest(id<MTLDevice> device,
                                      MTLCompileOptions *options,
                                      NSString *source);

// Returns `<cache_dir>/compute-<kind>-<hash>.metallib`, or nil when BLOODSHOT_NO_CACHE is set
// or no cache directory can be resolved.
NSURL *bs_metal_archive_url(const char *kind, BsMetalDigest digest,
                            NSString *const *names, size_t count);

// Cached SHA-256 digest and default-options MTLLibrary from the shared 64-entry in-process LRU.
// `bs_metal_cached_digest` never invokes newLibraryWithSource:.
BsMetalDigest bs_metal_cached_digest(id<MTLDevice> dev, NSString *source);
id<MTLLibrary> bs_metal_cached_library(id<MTLDevice> dev, NSString *source,
                                       BsMetalDigest *out_digest, double *out_lib_ms,
                                       NSError **out_err);

// Builds `descs.count` compute pipelines into `out`, backed by one optional MTLBinaryArchive at
// `url` (nil = uncached). Uses cross-process flock, atomic 0600 temp+rename, and fails open on
// unwritable cache directories or corrupt/stale archives. Clears `out` on failure.
bool bs_metal_archive_build(id<MTLDevice> device,
                            NSArray<MTLComputePipelineDescriptor *> *descs,
                            NSURL *url,
                            const BsMetalArchiveOpts *opts,
                            id<MTLComputePipelineState> __strong *out,
                            NSError **err);

// Like bs_metal_archive_build, forwarding `pipe_opts` (e.g. MTLPipelineOptionBindingInfo) and
// optionally capturing per-pipeline reflection into `out_ref` (may be NULL).
bool bs_metal_archive_build_reflected(id<MTLDevice> device,
                                      NSArray<MTLComputePipelineDescriptor *> *descs,
                                      NSURL *url,
                                      const BsMetalArchiveOpts *opts,
                                      MTLPipelineOption pipe_opts,
                                      id<MTLComputePipelineState> __strong *out,
                                      MTLComputePipelineReflection *__strong *out_ref,
                                      NSError **err);

// Loads `descs` from an existing binary archive at `url` with FailOnBinaryArchiveMiss | pipe_opts.
// When `out_ref` is non-NULL, requires a non-nil reflection for every entry. Clears outputs on miss.
bool bs_metal_archive_try_load(id<MTLDevice> device,
                               NSArray<MTLComputePipelineDescriptor *> *descs,
                               NSURL *url,
                               MTLPipelineOption pipe_opts,
                               id<MTLComputePipelineState> __strong *out,
                               MTLComputePipelineReflection *__strong *out_ref);

// Opens the embedded AIR MTLLibrary directly from an existing MTLBinaryArchive file via
// newLibraryWithURL:, avoiding newLibraryWithSource: on warm starts. Returns nil when absent,
// empty, corrupt, or rejected by the runtime so callers fall back to compiling from source.
id<MTLLibrary> bs_metal_archive_open_library(id<MTLDevice> device, NSURL *url, double *out_lib_ms);

// Warm fast path: loads `count` named compute kernels directly from an existing
// `compute-<kind>-*.metallib` binary archive without invoking newLibraryWithSource:.
// Returns false (with `out` cleared) on any miss, corruption, or disabled cache.
bool bs_metal_archive_try_load_pipelines(id<MTLDevice> device,
                                         BsMetalDigest digest,
                                         const char *kind,
                                         NSString *const *names,
                                         size_t count,
                                         id<MTLComputePipelineState> __strong *out);

// Builds `count` named entry points of `lib` (keyed by `digest`) into `out` through one shared
// `compute-<kind>-*.metallib` archive.
bool bs_metal_archive_library_pipelines(id<MTLLibrary> lib,
                                        BsMetalDigest digest,
                                        const char *kind,
                                        NSString *const *names,
                                        size_t count,
                                        double lib_ms,
                                        id<MTLComputePipelineState> __strong *out,
                                        char *err_buf, size_t err_cap);

// Compiles `count` named entry points of MSL `source` (sharing the in-process MTLLibrary LRU cache)
// into `out`, backed by one `compute-<kind>-*.metallib` binary archive.
bool bs_metal_compile_pipelines(NSString *source,
                                const char *kind,
                                NSString *const *names,
                                size_t count,
                                id<MTLComputePipelineState> __strong *out,
                                char *err_buf, size_t err_cap);

typedef enum {
    BsMetalCompileOk = 0,
    BsMetalCompileNoDevice,
    BsMetalCompileBadSource,
    BsMetalCompileNoEntry,
    BsMetalCompileBadPipeline,
} BsMetalCompileStatus;

// Compiles one compute kernel with reflection options, backed by `compute-<kind>-*.metallib` and
// skipping newLibraryWithSource: on warm hits. Returns a status so callers keep exact diagnostics.
BsMetalCompileStatus bs_metal_compile_pipeline_reflected(
    NSString *source,
    const char *kind,
    NSString *fn_name,
    MTLPipelineOption pipe_opts,
    id<MTLComputePipelineState> __strong *out_pso,
    MTLComputePipelineReflection *__strong *out_ref,
    NSError **out_err);

// Compiles a render pipeline whose attachment/blend state is already filled in `desc` (this call
// populates `vertexFunction` and `fragmentFunction`), backed by `render-<kind>-*.metallib` and
// skipping newLibraryWithSource: on warm hits. When `options` is nil, cold misses share the LRU.
id<MTLRenderPipelineState> bs_metal_compile_render_pipeline(
    id<MTLDevice> device,
    NSString *source,
    MTLCompileOptions *options,
    const char *kind,
    NSString *vs_name,
    NSString *fs_name,
    MTLRenderPipelineDescriptor *desc,
    char *err_buf, size_t err_cap);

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
