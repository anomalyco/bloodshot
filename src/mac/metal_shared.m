// The Metal runtime shared by every bloodshot GPU pass: see metal_shared.h.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "metal_shared.h"
#import "pathtrace_cache.h"
#import <Accelerate/Accelerate.h>

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

void bs_err_set_ns(char *err_buf, size_t err_cap, const char *prefix, NSError *err) {
    if (!err_buf || err_cap == 0u) return;
    const char *detail = err ? [[err localizedDescription] UTF8String] : NULL;
    // Metal appends the real diagnostic after all earlier warnings. Keep
    // its file and line in the bounded error packet, even for large shaders.
    const char *first=detail ? strstr(detail,": error: ") : NULL;
    if (first) {
        while (first>detail && first[-1]!='\n') --first;
        detail=first;
    }
    snprintf(err_buf, err_cap, "%s%s%s", prefix, detail ? ": " : "", detail ? detail : "");
}

id<MTLDevice> bs_metal_device(void) {
    static dispatch_once_t once;
    static id<MTLDevice> dev = nil;
    dispatch_once(&once, ^{
        dev = MTLCreateSystemDefaultDevice();
    });
    return dev;
}

id<MTLCommandQueue> bs_metal_queue(void) {
    static dispatch_once_t once;
    static id<MTLCommandQueue> queue = nil;
    dispatch_once(&once, ^{
        queue = [bs_metal_device() newCommandQueue];
    });
    return queue;
}

// Bounded LRU cache of compiled MTLLibrary objects keyed by (device, source text) so
// alternating passes and freshly assembled MSL strings do not thrash a single-entry slot.
enum { BS_LIB_CACHE_CAP = 64 };
static pthread_mutex_t g_lib_mu = PTHREAD_MUTEX_INITIALIZER;
static id<MTLDevice> g_lib_dev[BS_LIB_CACHE_CAP];
static NSString *g_lib_source[BS_LIB_CACHE_CAP];
static NSUInteger g_lib_len[BS_LIB_CACHE_CAP];
static NSUInteger g_lib_hash[BS_LIB_CACHE_CAP];
static uint64_t g_lib_tick[BS_LIB_CACHE_CAP];
static id<MTLLibrary> g_lib_val[BS_LIB_CACHE_CAP];
static BsMetalDigest g_lib_digest[BS_LIB_CACHE_CAP];
static bool g_lib_has_digest[BS_LIB_CACHE_CAP];
static uint64_t g_lib_clock = 0u;

// Slots may hold a cached SHA-256 digest with `g_lib_val[i] == nil` when a warm
// MTLBinaryArchive hit avoids calling newLibraryWithSource: altogether.
static int bs_lib_find_locked(id<MTLDevice> dev, NSString *source, NSUInteger len,
                              int *out_victim, NSUInteger *out_hash, bool *out_hashed) {
    for (int i = 0; i < BS_LIB_CACHE_CAP; ++i) {
        if (g_lib_dev[i] == dev && g_lib_source[i] == source) {
            g_lib_tick[i] = ++g_lib_clock;
            return i;
        }
    }
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    bool hashed = false;
    NSUInteger h = 0u;
    for (int i = 0; i < BS_LIB_CACHE_CAP; ++i) {
        if (!g_lib_source[i]) {
            victim = i;
            oldest = 0u;
            continue;
        }
        if (g_lib_dev[i] == dev && g_lib_len[i] == len) {
            if (!hashed) { h = source.hash; hashed = true; }
            if (g_lib_hash[i] == h && [g_lib_source[i] isEqualToString:source]) {
                g_lib_tick[i] = ++g_lib_clock;
                *out_hash = h;
                *out_hashed = true;
                return i;
            }
        }
        if (g_lib_tick[i] < oldest) {
            oldest = g_lib_tick[i];
            victim = i;
        }
    }
    *out_victim = victim;
    *out_hash = h;
    *out_hashed = hashed;
    return -1;
}

static void bs_lib_init_slot_locked(int slot, id<MTLDevice> dev, NSString *source,
                                    NSUInteger len, NSUInteger h, bool hashed) {
    g_lib_dev[slot] = dev;
    g_lib_source[slot] = [source copy];
    g_lib_len[slot] = len;
    g_lib_hash[slot] = hashed ? h : source.hash;
    g_lib_tick[slot] = ++g_lib_clock;
    g_lib_val[slot] = nil;
    g_lib_has_digest[slot] = false;
}

BsMetalDigest bs_metal_cached_digest(id<MTLDevice> dev, NSString *source) {
    const NSUInteger len = source.length;
    int victim = 0;
    NSUInteger h = 0u;
    bool hashed = false;
    pthread_mutex_lock(&g_lib_mu);
    int slot = bs_lib_find_locked(dev, source, len, &victim, &h, &hashed);
    if (slot < 0) {
        slot = victim;
        bs_lib_init_slot_locked(slot, dev, source, len, h, hashed);
    }
    if (!g_lib_has_digest[slot]) {
        g_lib_digest[slot] = bs_metal_library_digest(dev, nil, source);
        g_lib_has_digest[slot] = true;
    }
    const BsMetalDigest d = g_lib_digest[slot];
    pthread_mutex_unlock(&g_lib_mu);
    return d;
}

id<MTLLibrary> bs_metal_cached_library(id<MTLDevice> dev, NSString *source,
                                       BsMetalDigest *out_digest, double *out_lib_ms,
                                       NSError **out_err) {
    const NSUInteger len = source.length;
    int victim = 0;
    NSUInteger h = 0u;
    bool hashed = false;
    if (out_lib_ms) *out_lib_ms = 0.0;
    pthread_mutex_lock(&g_lib_mu);
    int slot = bs_lib_find_locked(dev, source, len, &victim, &h, &hashed);
    id<MTLLibrary> lib = slot >= 0 ? g_lib_val[slot] : nil;
    if (!lib) {
        const bool measure = out_lib_ms && getenv("BLOODSHOT_GPU_INFO") != NULL;
        const uint64_t t0 = measure ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0u;
        lib = [dev newLibraryWithSource:source options:nil error:out_err];
        if (measure && lib)
            *out_lib_ms = (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0) * 1.0e-6;
        if (lib) {
            if (slot < 0) {
                slot = victim;
                bs_lib_init_slot_locked(slot, dev, source, len, h, hashed);
            } else {
                g_lib_tick[slot] = ++g_lib_clock;
            }
            g_lib_val[slot] = lib;
        }
    }
    if (lib && out_digest && slot >= 0) {
        if (!g_lib_has_digest[slot]) {
            g_lib_digest[slot] = bs_metal_library_digest(dev, nil, source);
            g_lib_has_digest[slot] = true;
        }
        *out_digest = g_lib_digest[slot];
    }
    pthread_mutex_unlock(&g_lib_mu);
    return lib;
}

id<MTLComputePipelineState> bs_metal_compile_pipeline(NSString *source, NSString *fn_name, char *err_buf, size_t err_cap) {
    if (!source) {
        bs_err_set(err_buf, err_cap, "nil Metal shader source");
        return nil;
    }
    if (!fn_name || fn_name.length == 0u) {
        bs_err_set(err_buf, err_cap, "empty Metal entry point name");
        return nil;
    }
    id<MTLComputePipelineState> pipeline = nil;
    return bs_metal_compile_pipelines(source, "single", &fn_name, 1u, &pipeline, err_buf, err_cap)
        ? pipeline : nil;
}

bool bs_metal_compile_pipelines(NSString *source,
                                const char *kind,
                                NSString *const *names,
                                size_t count,
                                id<MTLComputePipelineState> __strong *out,
                                char *err_buf, size_t err_cap) {
    id<MTLDevice> dev = bs_metal_device();
    if (!dev) {
        bs_err_set(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil");
        return false;
    }
    if (!source || !kind || !kind[0] || !names || !out || count == 0u) {
        bs_err_set(err_buf, err_cap, "invalid Metal shader batch");
        return false;
    }
    const bool use_cache = !bs_cache_disabled();
    BsMetalDigest digest = {0, 0};
    if (use_cache) {
        digest = bs_metal_cached_digest(dev, source);
        if (bs_metal_archive_try_load_pipelines(dev, digest, kind, names, count, out))
            return true;
    }
    NSError *err = nil;
    double lib_ms = 0.0;
    id<MTLLibrary> lib = bs_metal_cached_library(dev, source, use_cache ? &digest : NULL, &lib_ms, &err);
    if (!lib) {
        char what[160];
        if (count == 1u && names[0] && strcmp(kind, "single") == 0)
            snprintf(what, sizeof(what), "failed compiling the Metal library of %s", names[0].UTF8String);
        else
            snprintf(what, sizeof(what), "failed compiling the %s Metal library", kind);
        bs_err_set_ns(err_buf, err_cap, what, err);
        return false;
    }
    return bs_metal_archive_library_pipelines(lib, digest, kind, names, count, lib_ms, out, err_buf, err_cap);
}

BsMetalCompileStatus bs_metal_compile_pipeline_reflected(
    NSString *source,
    const char *kind,
    NSString *fn_name,
    MTLPipelineOption pipe_opts,
    id<MTLComputePipelineState> __strong *out_pso,
    MTLComputePipelineReflection *__strong *out_ref,
    NSError **out_err) {
    if (out_pso) *out_pso = nil;
    if (out_ref) *out_ref = nil;
    if (out_err) *out_err = nil;
    id<MTLDevice> dev = bs_metal_device();
    if (!dev) return BsMetalCompileNoDevice;
    if (!source || !kind || !kind[0] || !out_pso) return BsMetalCompileBadSource;
    if (!fn_name || fn_name.length == 0u) return BsMetalCompileNoEntry;
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    const bool use_cache = !bs_cache_disabled();
    BsMetalDigest digest = {0, 0};
    NSURL *url = nil;
    if (use_cache) {
        digest = bs_metal_cached_digest(dev, source);
        url = bs_metal_archive_url(kind, digest, &fn_name, 1u);
        if (url) {
            double lib_ms = 0.0;
            id<MTLLibrary> wlib = bs_metal_archive_open_library(dev, url, &lib_ms);
            id<MTLFunction> wfn = wlib ? [wlib newFunctionWithName:fn_name] : nil;
            if (wfn && wfn.functionType == MTLFunctionTypeKernel) {
                MTLComputePipelineDescriptor *p = [MTLComputePipelineDescriptor new];
                p.computeFunction = wfn;
                const uint64_t tPso = logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0u;
                if (bs_metal_archive_try_load(dev, @[p], url, pipe_opts, out_pso, out_ref)) {
                    if (logInfo)
                        fprintf(stderr, "metal: pso kind=%s n=1 hit=warm lib_ms=%.1f pso_ms=%.1f\n",
                                kind, lib_ms,
                                (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - tPso) * 1.0e-6);
                    return BsMetalCompileOk;
                }
            }
        }
    }
    double lib_ms = 0.0;
    id<MTLLibrary> lib = bs_metal_cached_library(dev, source, use_cache ? &digest : NULL, &lib_ms, out_err);
    if (!lib) return BsMetalCompileBadSource;
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn || fn.functionType != MTLFunctionTypeKernel) return BsMetalCompileNoEntry;
    MTLComputePipelineDescriptor *p = [MTLComputePipelineDescriptor new];
    p.computeFunction = fn;
    const uint32_t stripe = (uint32_t)((digest.hi ^ (digest.hi >> 32) ^ digest.lo ^ (digest.lo >> 32)) & 15u);
    char lock_name[48], log_prefix[128];
    snprintf(lock_name, sizeof(lock_name), ".compute-compile-%x.lock", stripe);
    snprintf(log_prefix, sizeof(log_prefix), "metal: pso kind=%s n=1", kind);
    BsMetalArchiveOpts opts = {
        .log_prefix = log_prefix,
        .lock_name = lock_name,
        .tmp_prefix = "compute",
        .lib_ms = lib_ms,
    };
    return bs_metal_archive_build_reflected(dev, @[p], url, &opts, pipe_opts, out_pso, out_ref, out_err)
        ? BsMetalCompileOk : BsMetalCompileBadPipeline;
}

// Encoder requests left to fail on purpose on this thread (`bloodshot_gpu_fail_next_encoders`):
// per thread, so a test's injected failure never lands on a pass another thread encodes.
static thread_local uint32_t g_fail_encoders = 0u;
bool bs_metal_fault_pending(void) { return g_fail_encoders != 0u; }

// Consumes one injected failure, if any is pending.
static bool bs_encoder_fault(void) {
    if (g_fail_encoders == 0u) return false;
    g_fail_encoders -= 1u;
    return true;
}

static void bs_encoder_err(const char *what, const char *kind, char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "failed creating the %s %s encoder", what, kind);
}

id<MTLComputeCommandEncoder> bs_metal_compute(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap) {
    id<MTLComputeCommandEncoder> ce = (cb && !bs_encoder_fault()) ? [cb computeCommandEncoder] : nil;
    if (!ce) bs_encoder_err(what, "compute", err_buf, err_cap);
    return ce;
}

id<MTLBlitCommandEncoder> bs_metal_blit(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap) {
    id<MTLBlitCommandEncoder> be = (cb && !bs_encoder_fault()) ? [cb blitCommandEncoder] : nil;
    if (!be) bs_encoder_err(what, "blit", err_buf, err_cap);
    return be;
}

id<MTLAccelerationStructureCommandEncoder> bs_metal_accel(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap) {
    id<MTLAccelerationStructureCommandEncoder> ae = (cb && !bs_encoder_fault()) ? [cb accelerationStructureCommandEncoder] : nil;
    if (!ae) bs_encoder_err(what, "acceleration-structure", err_buf, err_cap);
    return ae;
}

// Makes the calling thread's next `n` encoder requests through `bs_metal_compute` /
// `bs_metal_blit` fail, so a test can prove a pass reports a lost encoder instead of returning
// success. Returns 1.
BLOODSHOT_EXPORT uint64_t bloodshot_gpu_fail_next_encoders(uint32_t n) {
    g_fail_encoders = n;
    return 1uLL;
}

bool bs_metal_dispatch(id<MTLComputeCommandEncoder> ce, NSUInteger w, NSUInteger h) {
    if (!ce) return false;
    [ce dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [ce endEncoding];
    return true;
}

bool bs_metal_wait(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap) {
    if (!cb) {
        if (err_buf && err_cap > 0u) bs_err_set(err_buf, err_cap, what);
        return false;
    }
    MTLCommandBufferStatus st = cb.status;
    if (st == MTLCommandBufferStatusCommitted || st == MTLCommandBufferStatusScheduled) {
        [cb waitUntilCompleted];
        st = cb.status;
    }
    if (st == MTLCommandBufferStatusCompleted && cb.error == nil) return true;
    if (err_buf && err_cap > 0u) {
        char msg[192];
        snprintf(msg, sizeof(msg), "%s (status=%lu)", what ? what : "Metal command buffer failed", (unsigned long)st);
        bs_err_set_ns(err_buf, err_cap, msg, cb.error);
    }
    return false;
}

bool bs_metal_finish(id<MTLCommandBuffer> cb, const char *what, char *err_buf, size_t err_cap) {
    if (!cb) {
        if (err_buf && err_cap > 0u) bs_err_set(err_buf, err_cap, what);
        return false;
    }
    [cb commit];
    return bs_metal_wait(cb, what, err_buf, err_cap);
}

static MTLTextureDescriptor *bs_texture_descriptor(
    MTLPixelFormat fmt,
    uint32_t w,
    uint32_t h,
    MTLTextureUsage usage,
    MTLStorageMode storage
) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    td.usage = usage;
    td.storageMode = storage;
    return td;
}

id<MTLTexture> bs_metal_texture(MTLPixelFormat fmt, uint32_t w, uint32_t h, MTLTextureUsage usage, NSUInteger mips) {
    MTLTextureDescriptor *td = bs_texture_descriptor(fmt, w, h, usage, MTLStorageModePrivate);
    if (mips > 1u) td.mipmapLevelCount = mips;
    return [bs_metal_device() newTextureWithDescriptor:td];
}

bool bs_shared_buf_ensure(id<MTLBuffer> __strong *buf, uint64_t len) {
    if (*buf && (uint64_t)(*buf).length >= len) return true;
    *buf = [bs_metal_device() newBufferWithLength:(NSUInteger)len options:MTLResourceStorageModeShared];
    return *buf != nil;
}

static inline size_t bs_shared_tex_bpp(MTLPixelFormat fmt) {
    if (fmt == MTLPixelFormatRGBA32Float) return 16u;
    return fmt == MTLPixelFormatRGBA16Float ? 8u : 4u;
}

bool bs_shared_tex_ensure(BsSharedTex *t, MTLPixelFormat fmt, uint32_t w, uint32_t h, MTLTextureUsage usage) {
    if (t->tex && t->tex.width == w && t->tex.height == h && t->tex.pixelFormat == fmt) return true;
    id<MTLDevice> dev = bs_metal_device();
    if (!dev) return false;
    const NSUInteger align = [dev minimumLinearTextureAlignmentForPixelFormat:fmt];
    if (!align) return false;
    const NSUInteger bytes = (NSUInteger)bs_shared_tex_bpp(fmt);
    const NSUInteger bpr = (((NSUInteger)w * bytes + align - 1u) / align) * align;
    t->tex = nil;
    if (!bs_shared_buf_ensure(&t->buf, (uint64_t)bpr * (uint64_t)h)) return false;
    t->tex = [t->buf newTextureWithDescriptor:bs_texture_descriptor(fmt, w, h, usage, MTLStorageModeShared)
                                       offset:0
                                  bytesPerRow:bpr];
    t->bpr = bpr;
    return t->tex != nil;
}

// Copies `region` between a tight frame and a shared texture's rows, either way.
static void bs_copy_region(uint8_t *dst, size_t dst_bpr, const uint8_t *src, size_t src_bpr, size_t bpp, MTLRegion region) {
    const size_t x = (size_t)region.origin.x * bpp;
    const size_t row = (size_t)region.size.width * bpp;
    dst += (size_t)region.origin.y * dst_bpr + x;
    src += (size_t)region.origin.y * src_bpr + x;
    if (dst_bpr == src_bpr && row == dst_bpr) {
        memcpy(dst, src, row * (size_t)region.size.height);
        return;
    }
    for (size_t y = 0; y < (size_t)region.size.height; y++) {
        memcpy(dst + y * dst_bpr, src + y * src_bpr, row);
    }
}

void bs_shared_tex_upload(const BsSharedTex *t, const uint8_t *frame, MTLRegion region) {
    const size_t bpp = bs_shared_tex_bpp(t->tex.pixelFormat);
    bs_copy_region((uint8_t *)[t->buf contents], (size_t)t->bpr, frame, (size_t)t->tex.width * bpp, bpp, region);
}

void bs_shared_tex_download(const BsSharedTex *t, uint8_t *frame, MTLRegion region) {
    const size_t bpp = bs_shared_tex_bpp(t->tex.pixelFormat);
    bs_copy_region(frame, (size_t)t->tex.width * bpp, (const uint8_t *)[t->buf contents], (size_t)t->bpr, bpp, region);
}

bool bs_dual_tex_ensure(BsDualTex *t, uint32_t w, uint32_t h) {
    if (t->unorm && t->srgb && t->unorm.width == w && t->unorm.height == h) return true;
    id<MTLDevice> dev = bs_metal_device();
    if (!dev) return false;
    const NSUInteger au = [dev minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatBGRA8Unorm];
    const NSUInteger as = [dev minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
    if (!au || !as) return false;
    const NSUInteger align = au > as ? au : as;
    const NSUInteger bpr = (((NSUInteger)w * 4u + align - 1u) / align) * align;
    t->unorm = nil;
    t->srgb = nil;
    if (!bs_shared_buf_ensure(&t->buf, (uint64_t)bpr * (uint64_t)h)) return false;
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    t->unorm = [t->buf newTextureWithDescriptor:bs_texture_descriptor(MTLPixelFormatBGRA8Unorm, w, h, rw, MTLStorageModeShared)
                                         offset:0
                                    bytesPerRow:bpr];
    t->srgb = [t->buf newTextureWithDescriptor:bs_texture_descriptor(MTLPixelFormatBGRA8Unorm_sRGB, w, h,
        MTLTextureUsageShaderRead, MTLStorageModeShared)
                                        offset:0
                                   bytesPerRow:bpr];
    t->bpr = bpr;
    return t->unorm != nil && t->srgb != nil;
}

bool bs_dual_tex_download(const BsDualTex *t, uint8_t *frame, uint64_t len, uint32_t w, uint32_t h,
                          MTLRegion crop, char *err_buf, size_t err_cap) {
    const NSUInteger width = t->unorm.width, height = t->unorm.height;
    const NSUInteger x = crop.origin.x, y = crop.origin.y, cw = crop.size.width, ch = crop.size.height;
    if (x >= width || y >= height || cw > width - x || ch > height - y || !w || !h || w > cw || h > ch) {
        bs_err_set(err_buf, err_cap, "invalid GPU canvas readback dimensions");
        return false;
    }
    const size_t row = (size_t)w * 4u;
    if (!frame || len < row * h) {
        bs_err_set(err_buf, err_cap, "GPU canvas output BGRA slice too small");
        return false;
    }
    // Only the source is offset. The tightly packed destination always starts at (0, 0).
    uint8_t *origin = (uint8_t *)t->buf.contents + y * t->bpr + x * 4u;
    if (w == cw && h == ch) {
        bs_copy_region(frame, row, origin, t->bpr, 4u, MTLRegionMake2D(0, 0, w, h));
        return true;
    }
    // vImage filters channels independently. Keep BGRA order and Metal's padded source stride.
    const vImage_Buffer src = {origin, ch, cw, t->bpr};
    const vImage_Buffer dst = {frame, h, w, row};
    if (vImageScale_ARGB8888(&src, &dst, NULL, kvImageNoFlags) != kvImageNoError) {
        bs_err_set(err_buf, err_cap, "GPU canvas preview downscale failed");
        return false;
    }
    return true;
}

NSString *bs_metal_msl_common(void) {
    static const char s_bytes[] = {
#embed "shaders/metal_shared.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(s_bytes, sizeof(s_bytes));
    return s;
}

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
) {
    if (!out || width == 0u || height == 0u || !(scale > 0.0f) || !isfinite(scale)) return false;
    if (!isfinite(x0_pt) || !isfinite(y0_pt) || !isfinite(x1_pt) || !isfinite(y1_pt) || !isfinite(pad_px)) return false;
    if (!(x1_pt > x0_pt && y1_pt > y0_pt)) return false;
    const double s = (double)scale, pad = (double)pad_px;
    const double w = (double)width, h = (double)height;
    const double sx0 = floor(floor((double)x0_pt * s) - pad);
    const double sy0 = floor(floor((double)y0_pt * s) - pad);
    const double sx1 = ceil(ceil((double)x1_pt * s) + pad);
    const double sy1 = ceil(ceil((double)y1_pt * s) + pad);
    if (!isfinite(sx0) || !isfinite(sy0) || !isfinite(sx1) || !isfinite(sy1)) return false;
    const long x0 = (long)fmin(fmax(sx0, 0.0), w);
    const long y0 = (long)fmin(fmax(sy0, 0.0), h);
    const long x1 = (long)fmin(fmax(sx1, 0.0), w);
    const long y1 = (long)fmin(fmax(sy1, 0.0), h);
    if (x1 <= x0 || y1 <= y0) return false;
    out[0] = x0;
    out[1] = y0;
    out[2] = x1;
    out[3] = y1;
    return true;
}

int bs_gauss_taps(float sigma, int max_taps, float *taps, float *w0, long *reach) {
    if (!(sigma > 0.0f) || !isfinite(sigma) || max_taps <= 0) {
        *w0 = 1.0f;
        *reach = 0;
        return 0;
    }
    const long cap = 2L * (long)max_taps;
    const double want = (double)ceilf(3.0f * sigma);
    long r = want >= (double)cap ? cap : (long)want;
    if (r < 1) r = 1;
    const double inv = 1.0 / (2.0 * (double)sigma * (double)sigma);
    double sum = 1.0;
    for (long i = 1; i <= r; i++)
        sum += 2.0 * exp(-(double)(i * i) * inv);
    int n = 0;
    for (long i = 1; i <= r; i += 2) {
        // Two neighbouring texels read as one bilinear tap at their weighted centre.
        const double g1 = exp(-(double)(i * i) * inv);
        const double g2 = (i + 1 <= r) ? exp(-(double)((i + 1) * (i + 1)) * inv) : 0.0;
        const double w = g1 + g2;
        if (w <= 0.0) break;
        taps[2 * n] = (float)(((double)i * g1 + (double)(i + 1) * g2) / w);
        taps[2 * n + 1] = (float)(w / sum);
        n++;
    }
    *w0 = (float)(1.0 / sum);
    *reach = r;
    return n;
}
