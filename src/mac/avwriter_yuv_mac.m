// GPU BT.709 limited-range YUV420P capture for Blood's FFmpeg pipe on macOS.
//
// Converts the finished BGRA8Unorm canvas frame directly on the frame's own Metal command buffer
// into a tightly packed planar YUV420P (I420) shared buffer (Y: 16..235, Cb/Cr: 16..240, MPEG-2 /
// H.264 left-sited 4:2:0 chroma, deterministic interleaved-gradient-noise dither keyed by
// (x, y, frame_ix)). No AVAssetWriter, Aqua session, XPC, or CPU swscale pass is used.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"
#import "canvas_internal.h"
#import "media_shared.h"

#import <CommonCrypto/CommonDigest.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// High slot numbers stay disjoint from AVAssetWriter (0..15) and RGB48 capture (128..143).
// Access is serialized by bs_cv_mu.
enum { YUV_BASE = 160, YUV_SLOTS = 16 };

typedef struct {
    uint64_t generation;
    uint32_t width;
    uint32_t height;
    uint32_t frame_ix;
    id<MTLBuffer> yuv;
    bool captured;
} YuvCapture;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t frame_ix;
    uint32_t pad;
} YuvParams;

static YuvCapture yuv_slots[YUV_SLOTS];

bool bs_yuv420_is_handle(uint64_t handle) {
    const uint64_t low = handle & 0xFFuLL;
    return low > (uint64_t)YUV_BASE && low <= (uint64_t)(YUV_BASE + YUV_SLOTS);
}

static YuvCapture *yuv_slot(uint64_t handle) {
    uint32_t index = 0;
    uint64_t gen = 0;
    if (!bs_handle_split(handle, YUV_BASE + YUV_SLOTS, &index, &gen) || index < YUV_BASE) return NULL;
    YuvCapture *c = &yuv_slots[index - YUV_BASE];
    return c->yuv && gen == c->generation ? c : NULL;
}

// Serialized by bs_cv_mu.
static id<MTLComputePipelineState> yuv_pipeline(char *err_buf, size_t err_cap) {
    static id<MTLComputePipelineState> pipeline;
    if (pipeline) return pipeline;
    NSString *body = @
        "struct YuvParams {\n"
        "    uint width;\n"
        "    uint height;\n"
        "    uint frame_ix;\n"
        "    uint pad;\n"
        "};\n"
        "inline float3 av_bt709_ycc(float3 rgb) {\n"
        "    float y = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));\n"
        "    return float3(y, (rgb.b - y) * (1.0f / 1.8556f), (rgb.r - y) * (1.0f / 1.5748f));\n"
        "}\n"
        "inline float av_yuv_noise(uint2 p, uint frame_ix, uint channel) {\n"
        "    float shift = 5.588238f * float((frame_ix + 1u + channel * 17u) & 63u);\n"
        "    return bs_ign(float2(float(p.x) + shift, float(p.y) + shift));\n"
        "}\n"
        "inline uchar av_yuv_code(float v, float noise, float lo, float hi) {\n"
        "    float near = round(v);\n"
        "    float q = abs(v - near) < 0.0625f ? near : floor(v + noise);\n"
        "    return uchar(clamp(q, lo, hi));\n"
        "}\n"
        "kernel void av_bgra_to_yuv420p(texture2d<float, access::read> src [[texture(0)]],\n"
        "                               device uchar *dst [[buffer(0)]],\n"
        "                               constant YuvParams &u [[buffer(1)]],\n"
        "                               uint2 block [[thread_position_in_grid]]) {\n"
        "    uint cw = u.width >> 1u;\n"
        "    uint ch = u.height >> 1u;\n"
        "    if (block.x >= cw || block.y >= ch) return;\n"
        "    uint2 o = block * 2u;\n"
        "    uint lx = o.x > 0u ? o.x - 1u : 0u;\n"
        "    device uchar2 *y_pairs = (device uchar2 *)dst;\n"
        "    float2 cc = float2(0.0f);\n"
        "    for (uint j = 0u; j < 2u; ++j) {\n"
        "        uint py = o.y + j;\n"
        "        cc += 0.125f * av_bt709_ycc(src.read(uint2(lx, py)).rgb).yz;\n"
        "        float3 v0 = av_bt709_ycc(src.read(uint2(o.x, py)).rgb);\n"
        "        float3 v1 = av_bt709_ycc(src.read(uint2(o.x + 1u, py)).rgb);\n"
        "        cc += 0.25f * v0.yz + 0.125f * v1.yz;\n"
        "        uchar y0 = av_yuv_code(16.0f + 219.0f * v0.x, av_yuv_noise(uint2(o.x, py), u.frame_ix, 0u), 16.0f, 235.0f);\n"
        "        uchar y1 = av_yuv_code(16.0f + 219.0f * v1.x, av_yuv_noise(uint2(o.x + 1u, py), u.frame_ix, 0u), 16.0f, 235.0f);\n"
        "        y_pairs[py * cw + block.x] = uchar2(y0, y1);\n"
        "    }\n"
        "    uint y_bytes = u.width * u.height;\n"
        "    uint uv_bytes = cw * ch;\n"
        "    uint cidx = block.y * cw + block.x;\n"
        "    dst[y_bytes + cidx] = av_yuv_code(128.0f + 224.0f * cc.x, av_yuv_noise(block, u.frame_ix, 1u), 16.0f, 240.0f);\n"
        "    dst[y_bytes + uv_bytes + cidx] = av_yuv_code(128.0f + 224.0f * cc.y, av_yuv_noise(block, u.frame_ix, 2u), 16.0f, 240.0f);\n"
        "}\n";
    NSString *source = [bs_metal_msl_common() stringByAppendingString:body];
    pipeline = bs_metal_compile_pipeline(source, @"av_bgra_to_yuv420p", err_buf, err_cap);
    return pipeline;
}

uint64_t bs_yuv420_open(uint32_t w, uint32_t h) {
    if (w < 2u || h < 2u || ((w | h) & 1u) != 0u || w > 16384u || h > 16384u) return 0;
    if (!bs_metal_device()) return 0;
    const uint64_t bytes = (uint64_t)w * (uint64_t)h * 3uLL / 2uLL;
    uint64_t handle = 0;
    pthread_mutex_lock(&bs_cv_mu);
    @autoreleasepool {
        char err[BS_ERR_CAP] = {0};
        if (!yuv_pipeline(err, sizeof(err))) {
            bs_av_set_error(err);
        } else {
            for (uint32_t i = 0; i < YUV_SLOTS; ++i) {
                YuvCapture *c = &yuv_slots[i];
                if (c->yuv) continue;
                if (bs_shared_buf_ensure(&c->yuv, bytes)) {
                    c->generation = bs_handle_next_gen(c->generation);
                    c->width = w;
                    c->height = h;
                    c->frame_ix = 0u;
                    c->captured = false;
                    handle = bs_handle_make(YUV_BASE + i, c->generation);
                } else {
                    *c = (YuvCapture){ .generation = c->generation };
                }
                break;
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return handle;
}

bool bs_yuv420_close(uint64_t handle) {
    if (!bs_yuv420_is_handle(handle)) return false;
    pthread_mutex_lock(&bs_cv_mu);
    YuvCapture *c = yuv_slot(handle);
    if (c) *c = (YuvCapture){ .generation = c->generation };
    pthread_mutex_unlock(&bs_cv_mu);
    return c != NULL;
}

// Called under bs_cv_mu from bs_av_stage_target.
bool bs_yuv420_stage(uint64_t handle, BsAvTarget *target) {
    YuvCapture *c = yuv_slot(handle);
    if (!c) return false;
    c->captured = false;
    target->yuv_buf = c->yuv;
    target->yuv_w = c->width;
    target->yuv_h = c->height;
    target->yuv_frame = c->frame_ix;
    return true;
}

// Called under bs_cv_mu from bs_av_mark_captured.
bool bs_yuv420_mark(uint64_t handle, bool ok) {
    YuvCapture *c = yuv_slot(handle);
    if (!c) return false;
    c->captured = ok;
    if (ok) c->frame_ix += 1u;
    return true;
}

bool bs_av_encode_yuv420p(id<MTLCommandBuffer> cb, id<MTLTexture> src_unorm, id<MTLBuffer> dst_yuv,
                          uint32_t w, uint32_t h, uint32_t frame_ix, bool need_buf_barrier,
                          char *err_buf, size_t err_cap) {
    if (w < 2u || h < 2u || ((w | h) & 1u) != 0u || !src_unorm || !dst_yuv) {
        bs_err_set(err_buf, err_cap, "invalid dimensions or buffers for GPU YUV420P encode");
        return false;
    }
    id<MTLComputePipelineState> pipe = yuv_pipeline(err_buf, err_cap);
    if (!pipe) return false;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "BT.709 YUV420P", err_buf, err_cap);
    if (!ce) return false;
    if (need_buf_barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    const YuvParams params = { w, h, frame_ix, 0u };
    [ce setComputePipelineState:pipe];
    [ce setTexture:src_unorm atIndex:0];
    [ce setBuffer:dst_yuv offset:0 atIndex:0];
    [ce setBytes:&params length:sizeof(params) atIndex:1];
    return bs_metal_dispatch(ce, w / 2u, h / 2u);
}

static inline float yuv_fract(float x) { return x - floorf(x); }

static inline float yuv_noise_cpu(uint32_t x, uint32_t y, uint32_t frame_ix, uint32_t channel) {
    const float shift = 5.588238f * (float)((frame_ix + 1u + channel * 17u) & 63u);
    return yuv_fract(52.9829189f * yuv_fract(0.06711056f * ((float)x + shift) + 0.00583715f * ((float)y + shift)));
}

static inline uint8_t yuv_code_cpu(float v, float noise, float lo, float hi) {
    const float near = roundf(v);
    float q = fabsf(v - near) < 0.0625f ? near : floorf(v + noise);
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return (uint8_t)q;
}

static inline void bt709_ycc_cpu(const uint8_t *bgra, float *out_y, float *out_cb, float *out_cr) {
    const float b = (float)bgra[0] * (1.0f / 255.0f);
    const float g = (float)bgra[1] * (1.0f / 255.0f);
    const float r = (float)bgra[2] * (1.0f / 255.0f);
    const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    *out_y = y;
    *out_cb = (b - y) * (1.0f / 1.8556f);
    *out_cr = (r - y) * (1.0f / 1.5748f);
}

// Mirrors av_bgra_to_yuv420p for direct CPU-buffer Encoder.write_frame callers.
// Keep yuv_noise_cpu and the 0.0f-seeded accumulation intact so FP contraction stays bit-exact.
static void bgra_to_yuv420p_rows(const uint8_t *bgra, uint8_t *dst, uint32_t w, uint32_t h,
                                 uint32_t frame_ix, uint32_t by0, uint32_t by1) {
    const uint32_t cw = w >> 1u;
    const uint32_t ch = h >> 1u;
    uint8_t *u_plane = dst + (size_t)w * (size_t)h;
    uint8_t *v_plane = u_plane + (size_t)cw * (size_t)ch;
    for (uint32_t by = by0; by < by1; ++by) {
        const uint32_t py0 = by * 2u, py1 = py0 + 1u;
        const uint8_t *row0 = bgra + (size_t)py0 * (size_t)w * 4u;
        const uint8_t *row1 = bgra + (size_t)py1 * (size_t)w * 4u;
        uint8_t *dy0 = dst + (size_t)py0 * w;
        uint8_t *dy1 = dst + (size_t)py1 * w;
        float yl, cbl0, crl0, cbl1, crl1;
        bt709_ycc_cpu(row0, &yl, &cbl0, &crl0);
        bt709_ycc_cpu(row1, &yl, &cbl1, &crl1);
        const size_t cbase = (size_t)by * cw;
        for (uint32_t bx = 0; bx < cw; ++bx) {
            const uint32_t ox = bx * 2u;
            float y00, cb00, cr00, y01, cb01, cr01;
            float y10, cb10, cr10, y11, cb11, cr11;
            bt709_ycc_cpu(row0 + (size_t)ox * 4u, &y00, &cb00, &cr00);
            bt709_ycc_cpu(row0 + (size_t)(ox + 1u) * 4u, &y01, &cb01, &cr01);
            bt709_ycc_cpu(row1 + (size_t)ox * 4u, &y10, &cb10, &cr10);
            bt709_ycc_cpu(row1 + (size_t)(ox + 1u) * 4u, &y11, &cb11, &cr11);
            float cb = 0.0f, cr = 0.0f;
            cb += 0.125f * cbl0 + 0.25f * cb00 + 0.125f * cb01;
            cr += 0.125f * crl0 + 0.25f * cr00 + 0.125f * cr01;
            cb += 0.125f * cbl1 + 0.25f * cb10 + 0.125f * cb11;
            cr += 0.125f * crl1 + 0.25f * cr10 + 0.125f * cr11;
            cbl0 = cb01; crl0 = cr01;
            cbl1 = cb11; crl1 = cr11;
            dy0[ox] = yuv_code_cpu(16.0f + 219.0f * y00, yuv_noise_cpu(ox, py0, frame_ix, 0u), 16.0f, 235.0f);
            dy0[ox + 1u] = yuv_code_cpu(16.0f + 219.0f * y01, yuv_noise_cpu(ox + 1u, py0, frame_ix, 0u), 16.0f, 235.0f);
            dy1[ox] = yuv_code_cpu(16.0f + 219.0f * y10, yuv_noise_cpu(ox, py1, frame_ix, 0u), 16.0f, 235.0f);
            dy1[ox + 1u] = yuv_code_cpu(16.0f + 219.0f * y11, yuv_noise_cpu(ox + 1u, py1, frame_ix, 0u), 16.0f, 235.0f);
            u_plane[cbase + bx] = yuv_code_cpu(128.0f + 224.0f * cb, yuv_noise_cpu(bx, by, frame_ix, 1u), 16.0f, 240.0f);
            v_plane[cbase + bx] = yuv_code_cpu(128.0f + 224.0f * cr, yuv_noise_cpu(bx, by, frame_ix, 2u), 16.0f, 240.0f);
        }
    }
}

static void bgra_to_yuv420p_cpu(const uint8_t *bgra, uint8_t *dst, uint32_t w, uint32_t h, uint32_t frame_ix) {
    const uint32_t ch = h >> 1u;
    const uint32_t strip = 16u;
    const size_t strips = ((size_t)ch + strip - 1u) / strip;
    if (strips > 1u && (uint64_t)w * (uint64_t)h >= 65536u) {
        dispatch_apply(strips, DISPATCH_APPLY_AUTO, ^(size_t s) {
            const uint32_t by0 = (uint32_t)(s * strip);
            const uint32_t by1 = by0 + strip < ch ? by0 + strip : ch;
            bgra_to_yuv420p_rows(bgra, dst, w, h, frame_ix, by0, by1);
        });
    } else {
        bgra_to_yuv420p_rows(bgra, dst, w, h, frame_ix, 0u, ch);
    }
}

bool bs_yuv420_receipt(uint64_t handle, uint8_t *digest) {
    pthread_mutex_lock(&bs_cv_mu);
    YuvCapture *c = yuv_slot(handle);
    bool ok = false;
    if (c && c->captured) {
        const size_t bytes = (size_t)c->width * (size_t)c->height * 3u / 2u;
        ok = bytes <= UINT32_MAX && CC_SHA256(c->yuv.contents, (CC_LONG)bytes, digest) != NULL;
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_read_captured(uint64_t handle, const uint8_t *bgra, uint64_t bgra_len,
                                                     uint8_t *out, uint64_t out_cap) {
    if (!out || !bs_yuv420_is_handle(handle)) {
        bs_av_set_error("invalid YUV420P capture handle in read_captured");
        return 0uLL;
    }
    pthread_mutex_lock(&bs_cv_mu);
    YuvCapture *c = yuv_slot(handle);
    if (!c) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("closed or invalid YUV420P capture handle");
        return 0uLL;
    }
    const uint32_t w = c->width, h = c->height;
    const size_t need = (size_t)w * (size_t)h * 3u / 2u;
    const size_t bgra_need = (size_t)w * (size_t)h * 4u;
    if (out_cap < need) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("YUV420P output buffer too small");
        return 0uLL;
    }
    if (bgra && bgra_len >= bgra_need) {
        const uint32_t fix = c->frame_ix++;
        pthread_mutex_unlock(&bs_cv_mu);
        bgra_to_yuv420p_cpu(bgra, out, w, h, fix);
        return 1uLL;
    }
    if (!c->captured) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("the GPU canvas did not capture a YUV420P frame");
        return 0uLL;
    }
    memcpy(out, c->yuv.contents, need);
    pthread_mutex_unlock(&bs_cv_mu);
    return 1uLL;
}

#pragma GCC visibility pop
