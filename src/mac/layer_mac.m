// LayerComp: native Metal pre-comp layer compositor for bloodshot on Apple Silicon.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "layer_internal.h"

#include <math.h>
#include <pthread.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// Largest Gaussian sigma in device pixels (a 3-sigma kernel of 96 px is 48 paired taps a side).
static const float kBsLayerMaxSigma = 32.0f;

static pthread_mutex_t g_ly_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_ly_err[BS_ERR_CAP];
static BsLayerState g_ly_gpu;
static BsSharedTex g_ly_src;
static BsSharedTex g_ly_dst;
static BsFxStack g_ly_fx;

BLOODSHOT_EXPORT uint64_t bloodshot_layer_last_error(uint8_t *out_ptr, uint64_t out_len) {
    pthread_mutex_lock(&g_ly_mu);
    const uint64_t n = bs_err_copy(g_ly_err, sizeof(g_ly_err), out_ptr, out_len);
    pthread_mutex_unlock(&g_ly_mu);
    return n;
}

static bool ly_ensure_blur_textures(uint32_t w, uint32_t h) {
    if (g_ly_gpu.b && g_ly_gpu.b.width == w && g_ly_gpu.b.height == h) return true;
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    g_ly_gpu.a = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h, rw, 1u);
    g_ly_gpu.b = g_ly_gpu.a ? bs_metal_texture(MTLPixelFormatRGBA16Float, w, h, rw, 1u) : nil;
    if (!g_ly_gpu.b) bs_err_set(g_ly_err, sizeof(g_ly_err), "failed allocating LayerComp blur textures");
    return g_ly_gpu.b != nil;
}

static bool ly_ensure_shared_textures(uint32_t w, uint32_t h) {
    if (!ly_ensure_blur_textures(w, h)) return false;
    if (bs_shared_tex_ensure(&g_ly_src, MTLPixelFormatBGRA8Unorm_sRGB, w, h, MTLTextureUsageShaderRead)
        && bs_shared_tex_ensure(&g_ly_dst, MTLPixelFormatBGRA8Unorm_sRGB, w, h, MTLTextureUsageShaderRead)) {
        return true;
    }
    bs_err_set(g_ly_err, sizeof(g_ly_err), "failed allocating LayerComp shared textures");
    return false;
}

static inline float ly_finite(float v, float fallback) {
    return isfinite(v) ? v : fallback;
}

static bool ly_content_bounds(const uint8_t *px, uint32_t w, uint32_t h, long *x0, long *y0, long *x1, long *y1) {
    if (g_ly_fx.count) {
        // Effects may spread across the entire layer, including its transparent pixels.
        *x0 = *y0 = 0;
        *x1 = w;
        *y1 = h;
        return true;
    }
    long top = -1, bot = -1, left = (long)w, right = -1;
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t *row = px + (size_t)y * (size_t)w * 4u;
        uint32_t a = 0u;
        while (a < w) {
            uint32_t v;
            memcpy(&v, row + (size_t)a * 4u, 4);
            if (v != 0u) break;
            a++;
        }
        if (a == w) continue;
        uint32_t b = w - 1u;
        for (;;) {
            uint32_t v;
            memcpy(&v, row + (size_t)b * 4u, 4);
            if (v != 0u || b == a) break;
            b--;
        }
        if (top < 0) top = (long)y;
        bot = (long)y;
        if ((long)a < left) left = (long)a;
        if ((long)b > right) right = (long)b;
    }
    if (top < 0) return false;
    *x0 = left;
    *y0 = top;
    *x1 = right + 1;
    *y1 = bot + 1;
    return true;
}

// A tag uses 22 bits; the two mode bits must still fit exactly in an f32.
bool bs_layer_valid_route(float r) {
    return r >= -4194303.0f && r <= 16777215.0f && (r <= 0 || r >= 4) && truncf(r) == r;
}

BsMatte *bs_find_matte(BsMattePool *pool, uint32_t tag) {
    for (unsigned i = 0; i < pool->count; ++i)
        if (pool->slots[i].tag == tag) return &pool->slots[i];
    return NULL;
}

// Retain private half2 coverage, never the reused layer or FX surface. Size
// classes keep moving bounds cheap without charging a past resize to this frame.
static BsMatte *ly_reserve_matte(BsMattePool *pool, uint32_t tag, const BsLayerPlan *p) {
    if (pool->count >= BS_MATTE_MAX || bs_find_matte(pool, tag)) return NULL;
    BsMatte *m = &pool->slots[pool->count];
    const NSUInteger w = p->rx1 - p->rx0, h = p->ry1 - p->ry0;
    if (w * h > BS_MATTE_LIMIT / 4u) return NULL;
    const NSUInteger need = w * h * 4u;
    const NSUInteger canvas = (NSUInteger)p->gpu.d[0] * p->gpu.d[1] * 4u;
    NSUInteger step = 65536u;
    while (step * 16u < need) step *= 2u;
    const NSUInteger bytes = MIN((need + step - 1) & ~(step - 1), (canvas + 65535u) & ~(NSUInteger)65535u);
    if (m->buf.length != bytes) {
        pool->bytes -= m->buf.length;
        m->buf = nil;
        for (unsigned i = BS_MATTE_MAX; i > pool->count + 1 && pool->bytes + bytes > BS_MATTE_LIMIT; ) {
            BsMatte *idle = &pool->slots[--i];
            pool->bytes -= idle->buf.length;
            idle->buf = nil;
        }
        if (pool->bytes + bytes > BS_MATTE_LIMIT) return NULL;
        m->buf = [bs_metal_device() newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!m->buf) return NULL;
        pool->bytes += m->buf.length;
    }
    m->tag = tag;
    m->rect[0] = p->rx0; m->rect[1] = p->ry0;
    m->rect[2] = w; m->rect[3] = h;
    return m;
}

static bool ly_make_plan(
    uint32_t width,
    uint32_t height,
    long bx0,
    long by0,
    long bx1,
    long by1,
    const float *params_ptr,
    BsLayerPlan *out
) {
    if (!params_ptr || bx1 <= bx0 || by1 <= by0) return false;
    float opacity = ly_finite(params_ptr[BS_LY_OPACITY], 0.0f);
    if (!(opacity > 0.0005f)) return false;
    if (opacity > 1.0f) opacity = 1.0f;

    const float tx = ly_finite(params_ptr[BS_LY_TX], 0.0f);
    const float ty = ly_finite(params_ptr[BS_LY_TY], 0.0f);
    const float ax = ly_finite(params_ptr[BS_LY_AX], 0.0f);
    const float ay = ly_finite(params_ptr[BS_LY_AY], 0.0f);
    float sigma = ly_finite(params_ptr[BS_LY_SIGMA], 0.0f);
    if (sigma > kBsLayerMaxSigma) sigma = kBsLayerMaxSigma;
    const bool blurred = sigma >= 0.3f;
    bool exact = !blurred && tx == floorf(tx) && ty == floorf(ty)
        && fabsf(tx) <= 4194304.0f && fabsf(ty) <= 4194304.0f;
    const bool affine = params_ptr[BS_LY_AFFINE] != 0.0f;
    float xx, xy, yx, yy, edge;
    double ixx, ixy, iyx, iyy;
    if (affine) {
        // A zero-area layer has no inverse. Never turn a bad affine into a
        // visible TRS fallback. Widen products before testing the determinant.
        if (params_ptr[BS_LY_AFFINE] != 1.0f || !isfinite(params_ptr[BS_LY_TX]) ||
            !isfinite(params_ptr[BS_LY_TY]) || !isfinite(params_ptr[BS_LY_AX]) ||
            !isfinite(params_ptr[BS_LY_AY])) return false;
        xx = params_ptr[BS_LY_XX]; xy = params_ptr[BS_LY_XY];
        yx = params_ptr[BS_LY_YX]; yy = params_ptr[BS_LY_YY];
        const double det = (double)xx * yy - (double)xy * yx;
        const float largest = fmaxf(fmaxf(fabsf(xx), fabsf(xy)), fmaxf(fabsf(yx), fabsf(yy)));
        if (!isfinite(det) || det == 0 || largest > 1e30f || largest > fabs(det) * 1e30f) return false;
        ixx = yy / det; ixy = -xy / det;
        iyx = -yx / det; iyy = xx / det;
        // Smallest singular value: the old min(|sx|, |sy|) for orthogonal axes.
        edge = 2 * fabs(det) / (hypot((double)xx + yy, (double)xy - yx) +
                                hypot((double)xx - yy, (double)xy + yx));
        exact = exact && xx == 1 && xy == 0 && yx == 0 && yy == 1;
    } else {
        // Retain the legacy scale floor and inverse rounding for TRS packets.
        const float rot = ly_finite(params_ptr[BS_LY_ROT], 0.0f);
        float sx = ly_finite(params_ptr[BS_LY_SX], 1.0f);
        float sy = ly_finite(params_ptr[BS_LY_SY], 1.0f);
        if (fabsf(sx) < 0.001f) sx = sx < 0.0f ? -0.001f : 0.001f;
        if (fabsf(sy) < 0.001f) sy = sy < 0.0f ? -0.001f : 0.001f;
        const float d2r = 0.017453292519943295f;
        const float c = cosf(rot * d2r), s = sinf(rot * d2r);
        xx = c * sx; xy = -s * sy;
        yx = s * sx; yy = c * sy;
        ixx = c / sx; ixy = s / sx;
        iyx = -s / sy; iyy = c / sy;
        edge = fminf(fabsf(sx), fabsf(sy));
        exact = exact && sx == 1.0f && sy == 1.0f && rot == 0.0f;
    }
    // Slot 9 was reserved. Treat unknown or malformed raw records as Normal.
    const float mode = ly_finite(params_ptr[BS_LY_BLEND], 0.0f);
    const uint32_t blend = mode >= 1.0f && mode <= 8.0f && mode == floorf(mode) ? (uint32_t)mode : 0u;

    out->kernel = blend ? LY_BLEND : LY_NORMAL;
    out->matte = NULL;
    out->blurred = blurred;
    out->w0 = 1.0f;
    out->reach = 0;
    out->ntaps = 0;
    if (blurred) {
        out->ntaps = bs_gauss_taps(sigma, BS_LY_MAX_TAPS, out->taps, &out->w0, &out->reach);
    }

    const long W = (long)width, H = (long)height;
    const long grow = out->reach + 2;
    const long vx0 = ly_clampl(bx0 - grow, 0, W), vy0 = ly_clampl(by0 - grow, 0, H);
    const long vx1 = ly_clampl(bx1 + grow, 0, W), vy1 = ly_clampl(by1 + grow, 0, H);
    if (vx1 <= vx0 || vy1 <= vy0) return false;

    // Map all four corners of the padded source before clipping. In particular
    // a negative leading corner need not mean a reflected layer is offscreen.
    double ox0 = INFINITY, oy0 = INFINITY, ox1 = -INFINITY, oy1 = -INFINITY;
    for (int k = 0; k < 4; k++) {
        const double px = (double)((k & 1) ? vx1 : vx0) - ax;
        const double py = (double)((k & 2) ? vy1 : vy0) - ay;
        const double qx = (double)ax + tx + xx * px + xy * py;
        const double qy = (double)ay + ty + yx * px + yy * py;
        if (qx < ox0) ox0 = qx;
        if (qy < oy0) oy0 = qy;
        if (qx > ox1) ox1 = qx;
        if (qy > oy1) oy1 = qy;
    }
    // Clip in floating point before converting large offscreen values to long.
    const long rx0 = (long)fmin(W, fmax(0, floor(ox0) - 2)), ry0 = (long)fmin(H, fmax(0, floor(oy0) - 2));
    const long rx1 = (long)fmin(W, fmax(0, ceil(ox1) + 2)), ry1 = (long)fmin(H, fmax(0, ceil(oy1) + 2));
    if (rx1 <= rx0 || ry1 <= ry0) return false;

    out->vx0 = vx0;
    out->vy0 = vy0;
    out->vx1 = vx1;
    out->vy1 = vy1;
    out->rx0 = rx0;
    out->ry0 = ry0;
    out->rx1 = rx1;
    out->ry1 = ry1;
    out->gpu = (BsLayerGpu){
        .m = { ixx, ixy, iyx, iyy },
        .at = { ax, ay, ax + tx, ay + ty },
        .op = { opacity, blurred ? 1.0f : 0.0f, exact ? 1.0f : 0.0f, edge },
        .valid = { (float)vx0, (float)vy0, (float)vx1, (float)vy1 },
        .d = { width, height, (uint32_t)rx0, (uint32_t)ry0 },
        .s = { width, blend, 0u, 0u },
    };
    if (exact) {
        out->gpu.at[0] = 0.0f; out->gpu.at[1] = 0.0f;
        out->gpu.at[2] = tx; out->gpu.at[3] = ty;
    } else if (affine) {
        // Use a nearby pivot for the shader's float inverse. A world matrix has
        // often folded the original pivot into T; multiplying screen-sized
        // offsets by the rounded inverse then moves subpixel edges at 4K.
        const double dx = 0.5 * (rx0 + rx1), dy = 0.5 * (ry0 + ry1);
        const double u = dx - ax - tx, v = dy - ay - ty;
        const double px = ax + ixx * u + ixy * v, py = ay + iyx * u + iyy * v;
        if (px >= vx0 && px <= vx1 && py >= vy0 && py <= vy1) {
            out->gpu.at[0] = px; out->gpu.at[1] = py;
            out->gpu.at[2] = dx; out->gpu.at[3] = dy;
        }
    }
    return true;
}

// The layer pixels `plan` reads: its content box [bx0, by0, bx1, by1) grown by the blur's reach.
static bool ly_source_region(const BsLayerPlan *plan, uint32_t width, uint32_t height, long bx0, long by0, long bx1,
    long by1, MTLRegion *out) {
    const long W = (long)width, H = (long)height;
    const long pad = 2 * plan->reach + 6;
    const long cx0 = ly_clampl(bx0 - pad, 0, W), cy0 = ly_clampl(by0 - pad, 0, H);
    const long cx1 = ly_clampl(bx1 + pad, 0, W), cy1 = ly_clampl(by1 + pad, 0, H);
    if (cx1 <= cx0 || cy1 <= cy0) return false;
    *out = MTLRegionMake2D((NSUInteger)cx0, (NSUInteger)cy0, (NSUInteger)(cx1 - cx0), (NSUInteger)(cy1 - cy0));
    return true;
}

bool bs_layer_plan_bounds(
    uint32_t width,
    uint32_t height,
    long bx0,
    long by0,
    long bx1,
    long by1,
    const float *params,
    MTLRegion *out_copy_region
) {
    BsLayerPlan plan;
    return ly_make_plan(width, height, bx0, by0, bx1, by1, params, &plan)
        && ly_source_region(&plan, width, height, bx0, by0, bx1, by1, out_copy_region);
}

bool bs_layer_encode_buf(
    BsMattePool *mattes,
    id<MTLCommandBuffer> cb,
    id<MTLTexture> layer_srgb, id<MTLTexture> linear_dst,
    id<MTLBuffer> frame_buf, uint32_t stride_px,
    uint32_t width, uint32_t height,
    long bx0, long by0, long bx1, long by1,
    const float *params,
    bool need_layer_barrier,
    id<MTLBuffer> glow_ink,
    char *err_buf,
    size_t err_cap
) {
    BsLayerPlan plan;
    const float raw = params[BS_LY_MATTE];
    if (!bs_layer_valid_route(raw)) {
        bs_err_set(err_buf, err_cap, "invalid LayerComp matte route");
        return false;
    }
    if (!ly_make_plan(width, height, bx0, by0, bx1, by1, params, &plan)) return true;
    const int route = (int)raw;
    if (route < 0) {
        plan.matte = ly_reserve_matte(mattes, -route, &plan);
        if (!plan.matte) {
            bs_err_set(err_buf, err_cap, "duplicate matte producer or unable to allocate coverage within 256 MiB");
            return false;
        }
        plan.kernel = LY_SAVE;
    } else if (route > 0) {
        plan.matte = bs_find_matte(mattes, (uint32_t)route >> 2);
        if (plan.matte) {
            plan.kernel = plan.gpu.s[1] ? LY_MASK_BLEND : LY_MASK;
            plan.gpu.s[2] = route & 3;
            if (!(route & 2) && !bs_clip_rect_u32(&plan.rx0, &plan.ry0, &plan.rx1, &plan.ry1, plan.matte->rect)) return true;
            plan.gpu.d[2] = (uint32_t)plan.rx0; plan.gpu.d[3] = (uint32_t)plan.ry0;
        } else if (!(route & 2)) {
            return true;  // absent = zero coverage; inverted absence uses the ordinary pipeline
        }
    }
    if (linear_dst && route >= 0) {
        plan.kernel = plan.matte ? LY_LINEAR_MASK : glow_ink && !plan.blurred ? LY_LINEAR_GLOW : LY_LINEAR;
        plan.gpu.s[3] = !frame_buf;
    }
    if (plan.matte) memcpy(plan.gpu.roi, plan.matte->rect, sizeof(plan.gpu.roi));
    pthread_mutex_lock(&g_ly_mu);
    bool ok = bs_layer_ensure_pipelines(&g_ly_gpu, plan.kernel, g_ly_err, sizeof(g_ly_err)) &&
        (!plan.blurred || ly_ensure_blur_textures(width, height));
    if (!ok) bs_err_set(err_buf, err_cap, g_ly_err);
    if (ok) ok = bs_layer_encode_plan(&g_ly_gpu, cb, layer_srgb, route < 0 ? nil : linear_dst, frame_buf, stride_px,
                                       width, height, &plan, need_layer_barrier, glow_ink, err_buf, err_cap);
    pthread_mutex_unlock(&g_ly_mu);
    if (ok && plan.kernel == LY_SAVE) ++mattes->count;  // publish only a complete dispatch
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_layer_composite_slice(
    uint8_t *dst_ptr, uint64_t dst_len, const uint8_t *layer_ptr, uint64_t layer_len,
    uint32_t width, uint32_t height, const float *params_ptr, uint64_t params_len,
    const float *effects_ptr, uint64_t effects_len
) {
    if (width == 0u || height == 0u) return 1uLL;
    const uint64_t need = (width <= 16384u && height <= 16384u) ? (uint64_t)width * (uint64_t)height * 4uLL : 0uLL;
    pthread_mutex_lock(&g_ly_mu);
    uint64_t ok = 0uLL;
    @autoreleasepool {
        long bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
        BsLayerPlan plan;
        MTLRegion src_reg;
        if (!need) {
            bs_err_set(g_ly_err, sizeof(g_ly_err), "LayerComp frame dimensions exceed 16384");
        } else if (!dst_ptr || dst_len < need) {
            bs_err_set(g_ly_err, sizeof(g_ly_err), "LayerComp destination slice shorter than width * height * 4");
        } else if (!layer_ptr || layer_len < need) {
            bs_err_set(g_ly_err, sizeof(g_ly_err), "LayerComp layer slice shorter than width * height * 4");
        } else if (!params_ptr || params_len < (uint64_t)BS_LY_COUNT) {
            bs_err_set(g_ly_err, sizeof(g_ly_err), "LayerComp params slice shorter than 16 floats");
        } else if (params_ptr[BS_LY_MATTE] != 0.0f) {
            bs_err_set(g_ly_err, sizeof(g_ly_err), "LayerComp matte routes require a canvas");
        } else if (!bs_fx_set(&g_ly_fx, effects_ptr, effects_len, g_ly_err, sizeof(g_ly_err))) {
            // bs_fx_set recorded why.
        } else if (!(ly_finite(params_ptr[BS_LY_OPACITY], 0.0f) > 0.0005f)
                   || !ly_content_bounds(layer_ptr, width, height, &bx0, &by0, &bx1, &by1)
                   || !ly_make_plan(width, height, bx0, by0, bx1, by1, params_ptr, &plan)
                   || !ly_source_region(&plan, width, height, bx0, by0, bx1, by1, &src_reg)) {
            ok = 1uLL;
        } else if (bs_layer_ensure_pipelines(&g_ly_gpu, plan.kernel, g_ly_err, sizeof(g_ly_err)) &&
            ly_ensure_shared_textures(width, height)) {
            const MTLRegion out = MTLRegionMake2D((NSUInteger)plan.rx0, (NSUInteger)plan.ry0,
                (NSUInteger)(plan.rx1 - plan.rx0), (NSUInteger)(plan.ry1 - plan.ry0));
            bs_shared_tex_upload(&g_ly_src, layer_ptr, src_reg);
            // Transformed edges can gather light beyond the output rectangle.
            bs_shared_tex_upload(&g_ly_dst, dst_ptr, g_ly_fx.reads_backdrop ? MTLRegionMake2D(0, 0, width, height) : out);
            id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
            id<MTLTexture> lay = g_ly_src.tex;
            if (g_ly_fx.count) lay = bs_fx_encode(&g_ly_fx, cb, lay, g_ly_dst.tex, params_ptr,
                                                  false, NULL, NULL, NULL, g_ly_err, sizeof(g_ly_err));
            const bool encoded = lay && bs_layer_encode_plan(&g_ly_gpu, cb, lay, nil, g_ly_dst.buf, (uint32_t)(g_ly_dst.bpr / 4u),
                width, height, &plan, g_ly_fx.reads_backdrop, nil, g_ly_err, sizeof(g_ly_err));
            if (encoded && bs_metal_finish(cb, "LayerComp command buffer failed", g_ly_err, sizeof(g_ly_err))) {
                bs_shared_tex_download(&g_ly_dst, dst_ptr, out);
                ok = 1uLL;
            }
        }
    }
    pthread_mutex_unlock(&g_ly_mu);
    return ok;
}

#pragma GCC visibility pop
