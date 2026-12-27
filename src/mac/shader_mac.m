// ShaderStamp: native Metal procedural shader rects for bloodshot on Apple Silicon.
//
// One compute kernel `shader_stamp_pass` runs over the band of the rendered BGRA8 frame that the
// frame's `ShaderRect`s cover, right after the base layer is read back and right before MacroLens
// (`lens_mac.m`), so every stamped pixel is then tilted and defocused like the rest of the sheet.
// Each rect is 16 floats (`ShaderRect` in src/gpu/shader.blood):
//
//   0 kind   1 x_pt   2 y_pt   3 w_pt   4 h_pt   5 time_s   6 cell_px   7 frac
//   8 alpha  9 energy 10 seed 11 param0 12 param1 13 param2 14 param3 15 flags
//
// KIND 1 `CAUSTIC_BAR`  blood-lang.org's caustic-void bar (site/src/landing/BenchCharts.tsx FS),
//                       verbatim: 4-octave FBM caustics thresholded by interleaved gradient noise
//                       over `cell`-px device cells into a 1-bit #FF2A2A / #000000 stipple, the hot
//                       coral tip, and the 45° hatched saved-time void + 1 px frame past the bar.
//                       param0 = void (hatch + frame) alpha, param1 = muted mix (flat 0.20 grey),
//                       param2..param3 = a knock-out span (pt from the rect's left) the hatch skips.
//                       flags >= 1 prints the site's current sheet inks (#DC1F3A on #0A0A0A, a
//                       wet #F46876 tip) and `flags - 1` is where a shortening bar's wake still
//                       reaches (0..1 of the track): ink drying from the bar's end to there.
// KIND 2 `CAUSTIC_DROP` blood-lang.org's masthead drop (site/src/landing/CausticDrop.tsx FS),
//                       verbatim: `sdBloodDrop`, 5-octave FBM refracting ruby-glass caustics, the
//                       rim light, IGN-quantised to two inks. The rect is the drop's bounding box;
//                       the shader's canvas height is `h_pt / 0.98272`. param0 = time scale,
//                       energy = a flat `lit` boost (a lock flash). flags >= 1 prints it in
//                       the sheet inks (#DC1F3A on #0A0A0A); flags >= 2 is the site's plain
//                       `BloodDrop`: the outline filled flat #DC1F3A, 0.75 px SDF anti-aliasing.
// KIND 3 `SURFACE`      a composable surface material (src/gpu/surface.blood): a continuous-
//                       curvature rounded rect (superellipse corners, anti-aliased on its SDF)
//                       lit from above. Its hairline specular rim follows the SDF normal, so it is
//                       brightest along the top, falls off smoothly round both corners and leaves
//                       a faint bounce along the bottom; under it sit a tight ambient and a wide
//                       key drop shadow. Slots: time_s = corner radius (pt), cell_px = style
//                       (0 glass, 1 sculpted dark, 2 brushed ink), frac = elevation, energy = rim
//                       strength, seed = brush seed, param0..2 = body tint (linear r, g, b),
//                       param3 = grain, flags = 1 to lay the surface *under* what the buffer
//                       already holds (a pre-comp layer's own content) instead of over it.
//                       Composited in linear light and dithered 1 bit against banding.
// KIND 4 `OPTICAL_BEAM` a volumetric laser beam (src/gpu/shader.blood): light added to the frame,
//                       never a flat line. The rect is the beam's optical field: it leaves
//                       (x, y + h / 2) and runs right along that axis to its head at
//                       `frac * w`; h / 2 is how far the flare's vertical streak reaches. A
//                       white-hot Gaussian core (sigma = cell_px slot, in points) sits in a
//                       sheath and a wide glow of the tint, brightest at the head and thinning
//                       back to the origin like a comet's tail. At the head stands the impact
//                       flare, scaled by `energy` (0 = none, 1 = settled, 1.6 = the eruption): a
//                       white-hot vertical needle param3 points tall each way (a saturating
//                       Gaussian, so a full-radiance beam's is a hard spindle and a dim beam's a
//                       soft glint), a hot fringe, a vertical streak off each tip, a short
//                       horizontal streak and an ember halation (a tall oval round the needle
//                       and the beam's light piled against its near side), all calibrated
//                       against a reference frame. The glow does not wrap round the head. Slots: time_s = shimmer clock
//                       (seconds; every ripple runs a
//                       whole number of cycles in 5 s, so a loop of 5 s, 10 s, ... is seamless),
//                       seed = shimmer seed, param0..2 = sheath radiance (linear r, g, b, tint x
//                       glow), param3 = needle half-height (pt), flags = 1 to preserve tint hue
//                       (skip the warm-orange flare/core shift). Emission E is HDR and lands
//                       through a filmic shoulder, dst = 1 - (1 - dst) * exp(-E), in linear
//                       light: saturated tint at low E, incandescent white where it piles up.
// KIND 5 `HATCH_SPAN`   a translucent 45-degree hatched band (the saved-time gap between two
//                       beams): anti-aliased diagonal hairlines `time_s` slot = pitch (pt) apart
//                       and cell_px slot = line width (pt) wide, anchored to the rect's left
//                       edge and revealed over `[0, frac * w]`, a hairline along the top edge,
//                       a faint fill (seed slot, as a share of the ink), and a lift toward the
//                       leading edge (`energy`). param0..2 = the light the lines add (linear
//                       r, g, b); the hatch skips `[param3, flags]` (pt from the rect's left),
//                       feathered, so a label can sit in it. Added in linear light like KIND 4.
// KIND 6 `INK_WATER`    blood-lang.org's hero ink water, a backdrop laid under the buffer, and
// KIND 7               its two pulse payloads (alpha 0): their own kernel in shader_ink_mac.m,
//                       encoded before this one. This kernel skips them.
//
// Bytes are BGRA in memory: `uchar4(B, G, R, A)`. The site writes sRGB values straight into its
// canvas, so the stamp works on the frame's sRGB bytes directly (no linearisation).
//
// The kernel's Metal source is shader_stamps_mac.m's; the device, queue and pipeline compiler are
// the shared runtime's (metal_shared.h).
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// `BsShaderUni` of the kernel in shader_stamps_mac.m, field for field.
typedef struct {
    uint32_t w;
    uint32_t h;
    uint32_t count;
    uint32_t y0;
    uint32_t x0;
    uint32_t stride;
    float scale;
    float pad1;
} BsShaderUni;

_Static_assert(sizeof(BsShaderUni) == 32, "BsShaderUni must be 32 bytes");
_Static_assert(offsetof(BsShaderUni, h) == 4, "h offset");
_Static_assert(offsetof(BsShaderUni, count) == 8, "count offset");
_Static_assert(offsetof(BsShaderUni, y0) == 12, "y0 offset");
_Static_assert(offsetof(BsShaderUni, x0) == 16, "x0 offset");
_Static_assert(offsetof(BsShaderUni, stride) == 20, "stride offset");
_Static_assert(offsetof(BsShaderUni, scale) == 24, "scale offset");
_Static_assert(offsetof(BsShaderUni, pad1) == 28, "pad1 offset");

static pthread_mutex_t g_sh_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_sh_err[BS_ERR_CAP];
static id<MTLComputePipelineState> g_sh_pipe = nil;
static id<MTLBuffer> g_sh_img = nil;
static id<MTLBuffer> g_sh_rects = nil;

// Copies the last ShaderStamp error into `out` and returns the number of bytes written.
BLOODSHOT_EXPORT uint64_t bloodshot_shader_last_error(uint8_t *out_ptr, uint64_t out_len) {
    pthread_mutex_lock(&g_sh_mu);
    const uint64_t n = bs_err_copy(g_sh_err, sizeof(g_sh_err), out_ptr, out_len);
    pthread_mutex_unlock(&g_sh_mu);
    return n;
}

static bool sh_ensure_pipe(void) {
    if (!g_sh_pipe) g_sh_pipe = bs_metal_compile_pipeline(bs_shader_stamp_msl(), @"shader_stamp_pass", g_sh_err, sizeof(g_sh_err));
    if (!g_sh_pipe) return false;
    if (!bs_metal_queue() || !bs_shared_buf_ensure(&g_sh_rects, BS_SH_MAX_RECTS * BS_SH_STRIDE * sizeof(float))) {
        bs_err_set(g_sh_err, sizeof(g_sh_err), "failed creating ShaderStamp queue or rect buffer");
        return false;
    }
    return true;
}

static bool sh_ensure(uint64_t image_len) {
    if (!sh_ensure_pipe()) return false;
    if (!bs_shared_buf_ensure(&g_sh_img, image_len)) {
        bs_err_set(g_sh_err, sizeof(g_sh_err), "failed allocating ShaderStamp image buffer");
        return false;
    }
    return true;
}

static inline float sh_finite(float v, float fallback) {
    return isfinite(v) ? v : fallback;
}

// Logical-point bounds [x0, y0, x1, y1) of one live rect, or false if inactive/skipped.
static bool sh_rect_bounds(const float *rects, uint32_t count, uint32_t r, bool with_ink, float out[4]) {
    const float *s = rects + (uint64_t)r * BS_SH_STRIDE;
    const float kind = sh_finite(s[0], 0.0f);
    // KIND 8 is a custom shader's parameter payload: its slots 1..4 are params, not a rect.
    if (kind > 7.5f && kind < 8.5f) return false;
    if (kind > 6.5f && kind < 7.5f) {
        // KIND 7 custom head: alpha is slot 6 (slot 8 is zoom) and the next rect is KIND 8.
        if (!with_ink || r + 1u >= count) return false;
        const float next_kind = sh_finite(s[BS_SH_STRIDE], 0.0f);
        if (!(next_kind > 7.5f && next_kind < 8.5f)) return false;
        if (!(sh_finite(s[6], 0.0f) >= 0.004f)) return false;
    } else {
        if (!(sh_finite(s[8], 0.0f) >= 0.004f)) return false;
        if (kind > 5.5f && !with_ink) return false;
    }
    float x = sh_finite(s[1], 0.0f), y = sh_finite(s[2], 0.0f);
    float w = sh_finite(s[3], 0.0f), h = sh_finite(s[4], 0.0f);
    if (kind > 1.5f && kind < 2.5f) {
        const float res = h / 0.98272f;
        const float cx = x + w * 0.5f, cy = y + h * 0.5f;
        x = cx - res * 0.5f;
        y = cy - res * 0.5f;
        w = res;
        h = res;
    } else if (kind > 3.5f && kind < 4.5f) {
        const float needle = fmaxf(sh_finite(s[14], 0.0f), 1.0f);
        const float core = fmaxf(sh_finite(s[6], 0.2f), 0.2f);
        const float reach = fmaxf(2.0f * needle, 48.0f);
        const float head = fminf(fmaxf(sh_finite(s[7], 0.0f), 0.0f), 1.0f) * w;
        const float tail = fmaxf(80.0f * core, 6.5f * needle);
        const float x_end = fminf(w + reach, head + tail);
        x -= reach;
        w = reach + fmaxf(x_end, 0.0f);
    } else if (kind > 4.5f && kind < 5.5f) {
        const float reveal = fminf(fmaxf(sh_finite(s[7], 0.0f), 0.0f), 1.0f) * w;
        x -= 1.0f;
        y -= 1.0f;
        w = reveal + 2.0f;
        h += 2.0f;
    } else if (kind > 2.5f && kind < 3.5f) {
        const float elev = fmaxf(sh_finite(s[7], 0.0f), 0.0f);
        const float reach = 4.0f + 52.0f * elev;
        const float top_reach = 4.0f + 30.0f * elev;
        x -= reach;
        y -= top_reach;
        w += 2.0f * reach;
        h += reach + top_reach;
    }
    out[0] = x;
    out[1] = y;
    out[2] = x + w;
    out[3] = y + h;
    return true;
}

// The bounds of the live rects, with or without the InkWater backdrops (KIND 6, its own pass).
static bool sh_bounds(const float *rects, uint32_t count, bool with_ink, float *out_x0, float *out_y0, float *out_x1, float *out_y1) {
    if (!rects || count == 0u) return false;
    float bx0 = 1.0e30f, by0 = 1.0e30f, bx1 = -1.0e30f, by1 = -1.0e30f;
    for (uint32_t r = 0; r < count; r++) {
        float rb[4];
        if (!sh_rect_bounds(rects, count, r, with_ink, rb)) continue;
        if (rb[0] < bx0) bx0 = rb[0];
        if (rb[1] < by0) by0 = rb[1];
        if (rb[2] > bx1) bx1 = rb[2];
        if (rb[3] > by1) by1 = rb[3];
    }
    if (bx1 <= bx0 || by1 <= by0) return false;
    *out_x0 = bx0;
    *out_y0 = by0;
    *out_x1 = bx1;
    *out_y1 = by1;
    return true;
}

bool bs_shader_bounds_pt(
    const float *rects,
    uint32_t count,
    float *out_x0,
    float *out_y0,
    float *out_x1,
    float *out_y1
) {
    return sh_bounds(rects, count, true, out_x0, out_y0, out_x1, out_y1);
}

// The device-pixel box [x0, y0, x1, y1) the live rects can touch, padded and clipped to the
// frame. False when it is empty.
static bool sh_device_box(const float *rects, uint32_t count, bool with_ink, float scale, uint32_t width, uint32_t height, long box[4]) {
    float bx0 = 0.0f, by0 = 0.0f, bx1 = 0.0f, by1 = 0.0f;
    if (!sh_bounds(rects, count, with_ink, &bx0, &by0, &bx1, &by1)) return false;
    return bs_device_box(bx0, by0, bx1, by1, 2.0f, scale, width, height, box);
}

// Encodes the frame's InkWater backdrops, then the other stamps over `box` (none when `box` is
// nil). False, with the reason in `err_buf`, if the ink pass could not be encoded.
static bool sh_encode_locked(
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> img_buf,
    id<MTLTexture> plate,
    uint32_t stride_px,
    uint32_t width,
    uint32_t height,
    float scale,
    const float *rects,
    uint32_t count,
    const long *box,
    char *err_buf,
    size_t err_cap
) {
    if (bs_ink_present(rects, count)
        && !bs_ink_encode_buf(cb, img_buf, stride_px, width, height, scale, rects, count, err_buf, err_cap)) {
        return false;
    }
    const BsCustomEncodeSpec custom = {
        .cb = cb, .img_buf = img_buf, .plate = plate,
        .stride_px = stride_px, .width = width, .height = height, .scale = scale,
        .rects = rects, .count = count, .err_buf = err_buf, .err_cap = err_cap,
    };
    if (!box) {
        return !bs_custom_present(rects, count) || bs_custom_encode_buf(&custom);
    }
    uint32_t live_idx[64];
    long live_box[64][4];
    uint32_t n_live = 0u;
    bool disjoint = count > 1u && count <= 64u;
    if (disjoint) {
        for (uint32_t r = 0; r < count; r++) {
            float rb[4];
            if (!sh_rect_bounds(rects, count, r, false, rb)) continue;
            if (!bs_device_box(rb[0], rb[1], rb[2], rb[3], 2.0f, scale, width, height, live_box[n_live])) continue;
            for (uint32_t k = 0; k < n_live; k++) {
                if (live_box[k][0] < live_box[n_live][2] && live_box[n_live][0] < live_box[k][2]
                    && live_box[k][1] < live_box[n_live][3] && live_box[n_live][1] < live_box[k][3]) {
                    disjoint = false;
                    break;
                }
            }
            if (!disjoint) break;
            live_idx[n_live++] = r;
        }
        if (n_live == 0u) disjoint = false;
    }
    const long px0 = box[0], py0 = box[1], px1 = box[2], py1 = box[3];
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "ShaderStamp", err_buf, err_cap);
    if (!ce) return false;
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:g_sh_pipe];
    [ce setBuffer:img_buf offset:0 atIndex:0];
    if (disjoint) {
        for (uint32_t k = 0; k < n_live; k++) {
            BsShaderUni u = {
                .w = width, .h = height, .count = 1u,
                .y0 = (uint32_t)live_box[k][1], .x0 = (uint32_t)live_box[k][0], .stride = stride_px,
                .scale = scale, .pad1 = 0.0f,
            };
            [ce setBytes:rects + (size_t)live_idx[k] * BS_SH_STRIDE length:BS_SH_STRIDE * sizeof(float) atIndex:1];
            [ce setBytes:&u length:sizeof(u) atIndex:2];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)(live_box[k][2] - live_box[k][0]),
                                            (NSUInteger)(live_box[k][3] - live_box[k][1]), 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
        [ce endEncoding];
    } else {
        const size_t rect_bytes = (size_t)count * BS_SH_STRIDE * sizeof(float);
        BsShaderUni u = {
            .w = width, .h = height, .count = count,
            .y0 = (uint32_t)py0, .x0 = (uint32_t)px0, .stride = stride_px,
            .scale = scale, .pad1 = 0.0f,
        };
        if (rect_bytes <= BS_SH_INLINE_BYTES) {
            [ce setBytes:rects length:rect_bytes atIndex:1];
        } else {
            memcpy([g_sh_rects contents], rects, rect_bytes);
            [ce setBuffer:g_sh_rects offset:0 atIndex:1];
        }
        [ce setBytes:&u length:sizeof(u) atIndex:2];
        if (!bs_metal_dispatch(ce, (NSUInteger)(px1 - px0), (NSUInteger)(py1 - py0))) return false;
    }
    return !bs_custom_present(rects, count) || bs_custom_encode_buf(&custom);
}

bool bs_shader_encode_buf(
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> img_buf,
    id<MTLTexture> plate,
    uint32_t stride_px,
    uint32_t width,
    uint32_t height,
    float scale,
    const float *rects,
    uint32_t count,
    char *err_buf,
    size_t err_cap
) {
    if (width == 0u || height == 0u || count == 0u) return true;
    if (count > (uint32_t)BS_SH_MAX_RECTS || !rects || !(scale > 0.01f) || !isfinite(scale)) {
        bs_err_set(err_buf, err_cap, "ShaderStamp invalid rect slice or scale");
        return false;
    }
    long box[4];
    const bool stamps = sh_device_box(rects, count, false, scale, width, height, box);
    if (!stamps && !bs_ink_present(rects, count) && !bs_custom_present(rects, count)) return true;

    pthread_mutex_lock(&g_sh_mu);
    bool ok = sh_ensure_pipe();
    if (ok) {
        ok = sh_encode_locked(cb, img_buf, plate, stride_px, width, height, scale, rects, count, stamps ? box : NULL, err_buf, err_cap);
    } else {
        bs_err_set(err_buf, err_cap, g_sh_err);
    }
    pthread_mutex_unlock(&g_sh_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_shader_apply_slice(
    uint8_t *bgra_ptr,
    uint64_t bgra_len,
    uint32_t width,
    uint32_t height,
    float scale,
    const float *rects_ptr,
    uint64_t rects_len,
    uint32_t count
) {
    if (width == 0u || height == 0u || count == 0u) return 1uLL;
    const uint64_t need = (width <= 16384u && height <= 16384u) ? (uint64_t)width * (uint64_t)height * 4uLL : 0uLL;
    pthread_mutex_lock(&g_sh_mu);
    uint64_t ok = 0uLL;
    @autoreleasepool {
        long box[4];
        if (width > 16384u || height > 16384u) {
            bs_err_set(g_sh_err, sizeof(g_sh_err), "ShaderStamp frame dimensions exceed 16384");
        } else if (!bgra_ptr || bgra_len < need) {
            bs_err_set(g_sh_err, sizeof(g_sh_err), "ShaderStamp BGRA slice shorter than width * height * 4");
        } else if (count > (uint32_t)BS_SH_MAX_RECTS) {
            bs_err_set(g_sh_err, sizeof(g_sh_err), "ShaderStamp: more than 256 shader rects in one frame");
        } else if (!rects_ptr || rects_len < (uint64_t)count * (uint64_t)BS_SH_STRIDE) {
            bs_err_set(g_sh_err, sizeof(g_sh_err), "ShaderStamp rect slice shorter than count * 16 floats");
        } else if (!(scale > 0.01f) || !isfinite(scale)) {
            bs_err_set(g_sh_err, sizeof(g_sh_err), "ShaderStamp scale must be a finite positive number");
        } else if (!sh_device_box(rects_ptr, count, true, scale, width, height, box)) {
            ok = 1uLL;
        } else if (sh_ensure(need)) {
            // Only the band of rows the rects cover goes to the GPU and back.
            const uint64_t row = (uint64_t)width * 4uLL;
            const uint64_t off = (uint64_t)box[1] * row;
            const uint64_t band = (uint64_t)(box[3] - box[1]) * row;
            uint8_t *gpu = (uint8_t *)[g_sh_img contents];
            memcpy(gpu + off, bgra_ptr + off, (size_t)band);
            id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
            long stamp_box[4];
            const bool stamps = sh_device_box(rects_ptr, count, false, scale, width, height, stamp_box);
            if (sh_encode_locked(cb, g_sh_img, nil, width, width, height, scale, rects_ptr, count,
                stamps ? stamp_box : NULL, g_sh_err, sizeof(g_sh_err))
                && bs_metal_finish(cb, "ShaderStamp command buffer failed", g_sh_err, sizeof(g_sh_err))) {
                memcpy(bgra_ptr + off, gpu + off, (size_t)band);
                ok = 1uLL;
            }
        }
    }
    pthread_mutex_unlock(&g_sh_mu);
    return ok;
}

// --- Custom Metal shaders
// The C ABI of shader_custom_mac.m: arbitrary MSL compute kernels, compiled once and cached by
// source + entry, then run over one rect of a tight BGRA8 frame.

/// Compiles the MSL slice `msl_ptr` (`msl_len` bytes) with kernel `entry_ptr` (`entry_len` bytes);
/// returns a 1-based pipeline handle, or 0 (read the diagnostic through `bloodshot_shader_custom_last_error`).
BLOODSHOT_EXPORT uint64_t bloodshot_shader_compile_msl_slice(
    const uint8_t *msl_ptr,
    uint64_t msl_len,
    const uint8_t *entry_ptr,
    uint64_t entry_len
) {
    return (uint64_t)bs_custom_compile_slice(msl_ptr, msl_len, entry_ptr, entry_len);
}

/// Runs pipeline `handle` over the pixel box of `[rx, ry, rw, rh]` (logical points at `scale`
/// px per point) of the tight BGRA8 frame, binding `params_ptr` (`params_len` floats, at most 16).
/// Returns 1 on success (an empty or transparent rect is a success) and 0 on failure.
BLOODSHOT_EXPORT uint64_t bloodshot_shader_dispatch_custom(
    uint8_t *bgra_ptr,
    uint64_t bgra_len,
    uint32_t width,
    uint32_t height,
    float scale,
    uint64_t handle,
    float rx,
    float ry,
    float rw,
    float rh,
    float time_s,
    float alpha,
    const float *params_ptr,
    uint64_t params_len
) {
    return bs_custom_dispatch_custom(
        bgra_ptr, bgra_len, width, height, scale, handle, rx, ry, rw, rh, time_s, alpha,
        params_ptr, params_len
    );
}

/// Copies the last custom-shader error into `out_ptr` (no terminator) and returns its length.
BLOODSHOT_EXPORT uint64_t bloodshot_shader_custom_last_error(uint8_t *out_ptr, uint64_t out_len) {
    return bs_custom_last_error(out_ptr, out_len);
}
