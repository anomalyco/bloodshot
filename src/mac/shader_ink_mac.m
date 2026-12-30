#import "metal_shared.h"
// InkWater: blood-lang.org's hero ink water (site/src/landing/InkFieldBg.tsx) as a native Metal
// backdrop, run by ShaderStamp (shader_mac.m) before its other stamps.
//
// An `InkWater` stamp (src/gpu/ink_water.blood) packs three 16-float `ShaderRect`s:
//
//   head    0 kind = 6   1 x_pt   2 y_pt   3 w_pt   4 h_pt   5 time_s   6 zoom   7 emerge
//           8 alpha      9 stir  10 wine_boost  11 drop_x  12 drop_y  13 pulse_boost  14 loop_period_s
//          15 dither phase + 1 (0, as packed: the shutter's, `bs_blur_dither_phase`)
//   pulses  0 kind = 7   1..4 pulse a (x, y, age_s, strength)   5..7 pulse b (x, y, age_s)
//           8 alpha = 0  9 pulse b strength   10..13 pulse c
//          14..15 (rect 0): linear ground r, g   (rect 1): linear ground b, flags (1=ground, 2=linear)
//
// Two pulse rects follow the head, carrying pulses 0..2 and 3..5; their alpha of 0 makes every
// other reader of the rect list (the stamp kernel, the bounds) skip them. Positions are points
// from the rect's top-left in the site's CSS px (`zoom` 1); an inactive pulse has age < 0.
//
// The fragment math is the site's FRAGMENT shader, verbatim, over the site's seeded tileable
// value noise (`noise(128, 8)`: Mulberry32 from 0x9e3779b9, quintic smoothstep lattice), uploaded
// once as a repeat-wrapped, linear-filtered RGBA8 texture. The site's interactive viscous field
// (`uField`) is zero: a frame is a pure function of its time. The result is opaque and is laid
// *under* what the buffer holds (premultiplied, in linear light), so the pass's type, bars and
// layers sit on the water. An IGN dither of one 8-bit step keeps the wine from banding.
//
// Seams it must not leave:
// - A pixel the buffer already holds opaque is left alone, bit for bit (no sRGB round trip).
// - The rect covers its edge pixels by area, and an edge within a device pixel of the frame's
//   reaches it, so a full-frame backdrop leaves no transparent row or column on an unfilled root.
// - Under the shutter (shutter_mac.m) each sub-frame of a dithered sum dithers at its own IGN
//   phase, so the sum averages the dither away and the resolve dithers the frame once. Outside a
//   sum the phase is 0: the screen-static pattern.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

enum { BS_INK_NOISE = 128, BS_INK_CELLS = 8, BS_INK_FLOATS = 3 * BS_SH_STRIDE };

// The kernel's `BsInkUni`, field for field. `ex0..ey1` are the rect's edges in device px.
typedef struct {
    uint32_t w;
    uint32_t h;
    uint32_t x0;
    uint32_t y0;
    uint32_t stride;
    float scale;
    uint32_t phase;
    float pad0;
    float ex0;
    float ey0;
    float ex1;
    float ey1;
} BsInkUni;

_Static_assert(sizeof(BsInkUni) == 48, "BsInkUni must be 48 bytes");
_Static_assert(offsetof(BsInkUni, h) == 4, "h offset");
_Static_assert(offsetof(BsInkUni, x0) == 8, "x0 offset");
_Static_assert(offsetof(BsInkUni, y0) == 12, "y0 offset");
_Static_assert(offsetof(BsInkUni, stride) == 16, "stride offset");
_Static_assert(offsetof(BsInkUni, scale) == 20, "scale offset");
_Static_assert(offsetof(BsInkUni, phase) == 24, "phase offset");
_Static_assert(offsetof(BsInkUni, pad0) == 28, "pad0 offset");
_Static_assert(offsetof(BsInkUni, ex0) == 32, "ex0 offset");
_Static_assert(offsetof(BsInkUni, ey0) == 36, "ey0 offset");
_Static_assert(offsetof(BsInkUni, ex1) == 40, "ex1 offset");
_Static_assert(offsetof(BsInkUni, ey1) == 44, "ey1 offset");

static NSString *bs_msl_shader_ink_ink_local(void) {
    static const char k_msl[] = {
#embed "shaders/shader_ink_local.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static pthread_mutex_t g_ink_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_ink_err[BS_ERR_CAP];
static id<MTLComputePipelineState> g_ink_pipe = nil;
static id<MTLTexture> g_ink_noise = nil;
// The noise texture's bytes, built once under `g_ink_mu` (64 KiB: kept off the stack).
static uint8_t g_ink_noise_bytes[BS_INK_NOISE * BS_INK_NOISE * 4];

// The site's Mulberry32 step: `seed` advances by 0x6d2b79f5 and the draw is in [0, 1).
static double ink_random(uint32_t *seed) {
    *seed += 0x6d2b79f5u;
    uint32_t t = (*seed ^ (*seed >> 15)) * (1u | *seed);
    t ^= t + (t ^ (t >> 7)) * (61u | t);
    return (double)(t ^ (t >> 14)) / 4294967296.0;
}

static double ink_ease(double t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

// The site's `noise(size, cells)`: four channels of tileable value noise, every run identical.
static void ink_noise(uint8_t *out, uint32_t size, uint32_t cells) {
    uint32_t seed = 0x9e3779b9u;
    double lattice[BS_INK_CELLS * BS_INK_CELLS];
    for (uint32_t c = 0; c < 4u; c++) {
        for (uint32_t i = 0; i < cells * cells; i++)
            lattice[i] = ink_random(&seed);
        for (uint32_t y = 0; y < size; y++) {
            for (uint32_t x = 0; x < size; x++) {
                const double gx = (double)x / size * cells, gy = (double)y / size * cells;
                const uint32_t ix = (uint32_t)floor(gx), iy = (uint32_t)floor(gy);
                const double fx = ink_ease(gx - ix), fy = ink_ease(gy - iy);
                const uint32_t x0 = ix % cells, x1 = (ix + 1u) % cells, y0 = (iy % cells) * cells, y1 = ((iy + 1u) % cells) * cells;
                const double top = lattice[y0 + x0] + (lattice[y0 + x1] - lattice[y0 + x0]) * fx;
                const double bottom = lattice[y1 + x0] + (lattice[y1 + x1] - lattice[y1 + x0]) * fx;
                out[((size_t)y * size + x) * 4u + c] = (uint8_t)floor((top + (bottom - top) * fy) * 255.0 + 0.5);
            }
        }
    }
}

// The shared prelude (metal_shared.m) once, in front of the InkWater kernel.
static NSString *ink_msl(void) {
    static NSString *src = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ src = [bs_metal_msl_common() stringByAppendingString:bs_msl_shader_ink_ink_local()]; });
    return src;
}

// The pipeline and the noise texture, made once.
static bool ink_ensure_locked(void) {
    if (!g_ink_pipe) g_ink_pipe = bs_metal_compile_pipeline(ink_msl(), @"ink_water_pass", g_ink_err, sizeof(g_ink_err));
    if (!g_ink_pipe) return false;
    if (g_ink_noise) return true;
    id<MTLDevice> dev = bs_metal_device();
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:BS_INK_NOISE
                                                                                 height:BS_INK_NOISE
                                                                              mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = dev ? [dev newTextureWithDescriptor:d] : nil;
    if (!tex) {
        bs_err_set(g_ink_err, sizeof(g_ink_err), "failed creating the InkWater noise texture");
        return false;
    }
    ink_noise(g_ink_noise_bytes, BS_INK_NOISE, BS_INK_CELLS);
    [tex replaceRegion:MTLRegionMake2D(0, 0, BS_INK_NOISE, BS_INK_NOISE) mipmapLevel:0 withBytes:g_ink_noise_bytes
        bytesPerRow:BS_INK_NOISE * 4];
    g_ink_noise = tex;
    return true;
}

// The rect of `head` in device px (`edges`: x0, y0, x1, y1), an edge within a pixel of the
// frame's moved onto it, and the whole pixels it touches (`box`). False when it touches none.
static bool ink_device_box(const float *head, float scale, uint32_t width, uint32_t height, float edges[4], long box[4]) {
    if (!head || !edges || !box || width == 0u || height == 0u || !(scale > 0.0f) || !isfinite(scale)) return false;
    if (!isfinite(head[1]) || !isfinite(head[2]) || !isfinite(head[3]) || !isfinite(head[4])) return false;
    if (!(head[3] > 0.0f && head[4] > 0.0f)) return false;
    const double w = (double)width, h = (double)height, s = (double)scale;
    double x0 = (double)head[1] * s, y0 = (double)head[2] * s;
    double x1 = ((double)head[1] + (double)head[3]) * s, y1 = ((double)head[2] + (double)head[4]) * s;
    if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1)) return false;
    if (x0 < 1.0) x0 = fmin(x0, 0.0);
    if (y0 < 1.0) y0 = fmin(y0, 0.0);
    if (x1 > w - 1.0) x1 = fmax(x1, w);
    if (y1 > h - 1.0) y1 = fmax(y1, h);
    const double bx0 = fmin(fmax(floor(x0), 0.0), w);
    const double by0 = fmin(fmax(floor(y0), 0.0), h);
    const double bx1 = fmin(fmax(ceil(x1), 0.0), w);
    const double by1 = fmin(fmax(ceil(y1), 0.0), h);
    const long lx0 = (long)bx0, ly0 = (long)by0, lx1 = (long)bx1, ly1 = (long)by1;
    if (lx1 <= lx0 || ly1 <= ly0) return false;
    const double maxf = (double)FLT_MAX;
    edges[0] = (float)fmin(fmax(x0, -maxf), maxf);
    edges[1] = (float)fmin(fmax(y0, -maxf), maxf);
    edges[2] = (float)fmin(fmax(x1, -maxf), maxf);
    edges[3] = (float)fmin(fmax(y1, -maxf), maxf);
    box[0] = lx0;
    box[1] = ly0;
    box[2] = lx1;
    box[3] = ly1;
    return true;
}

// The dither phase: the head's own (slot 15 = phase + 1, for tests), else the open shutter sum's.
static uint32_t ink_phase(float slot) {
    if (slot >= 1.0f && slot < 65536.0f) return (uint32_t)(slot - 1.0f);
    return bs_blur_dither_phase();
}

bool bs_ink_present(const float *rects, uint32_t count) {
    for (uint32_t r = 0; rects && r < count; r++) {
        const float *s = rects + (uint64_t)r * BS_SH_STRIDE;
        if (s[0] > 5.5f && s[0] < 6.5f && s[8] >= 0.004f) return true;
    }
    return false;
}

bool bs_ink_encode_buf(
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> img_buf,
    uint32_t stride_px,
    uint32_t width,
    uint32_t height,
    float scale,
    const float *rects,
    uint32_t count,
    char *err_buf,
    size_t err_cap
) {
    pthread_mutex_lock(&g_ink_mu);
    bool ok = ink_ensure_locked();
    if (!ok) bs_err_set(err_buf, err_cap, g_ink_err);
    id<MTLComputeCommandEncoder> ce = nil;
    for (uint32_t r = 0; ok && r < count; r++) {
        const float *head = rects + (uint64_t)r * BS_SH_STRIDE;
        if (!(head[0] > 5.5f && head[0] < 6.5f && head[8] >= 0.004f)) continue;
        // The head and its two pulse rects; a missing payload reads as no pulses.
        float s[BS_INK_FLOATS];
        memset(s, 0, sizeof(s));
        const uint32_t have = count - r < 3u ? count - r : 3u;
        memcpy(s, head, (size_t)have * BS_SH_STRIDE * sizeof(float));
        for (uint32_t j = have; j < 3u; j++) {
            float *q = s + j * BS_SH_STRIDE;
            q[3] = q[7] = q[12] = -1.0f;
        }
        float e[4];
        long box[4];
        if (!ink_device_box(head, scale, width, height, e, box)) continue;
        BsInkUni u = {
            .w = width, .h = height, .x0 = (uint32_t)box[0], .y0 = (uint32_t)box[1],
            .stride = stride_px, .scale = scale, .phase = ink_phase(head[15]), .pad0 = 0.0f,
            .ex0 = e[0], .ey0 = e[1], .ex1 = e[2], .ey1 = e[3],
        };
        if (!ce) {
            ce = bs_metal_compute(cb, "InkWater", err_buf, err_cap);
            if (!ce) {
                ok = false;
                break;
            }
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
            [ce setComputePipelineState:g_ink_pipe];
            [ce setBuffer:img_buf offset:0 atIndex:0];
            [ce setTexture:g_ink_noise atIndex:0];
        } else {
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [ce setBytes:s length:sizeof(s) atIndex:1];
        [ce setBytes:&u length:sizeof(u) atIndex:2];
        [ce dispatchThreads:MTLSizeMake((NSUInteger)(box[2] - box[0]), (NSUInteger)(box[3] - box[1]), 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    if (ce) [ce endEncoding];
    pthread_mutex_unlock(&g_ink_mu);
    return ok;
}
