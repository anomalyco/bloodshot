// The encoder's side of zero-copy capture on macOS. The post-pass canvas (canvas_mac.m) renders a
// finished frame straight into an IOSurface-backed pixel buffer from the encoder's pool, so no
// pixel ever crosses to the CPU:
//
//   `bs_av_stage_target`              a fresh pool buffer, as the frame's output texture.
//   `bs_av_mark_captured`             the canvas finished (or failed) the staged buffer.
//   `bloodshot_av_commit_captured`  appends the captured buffer as the next video frame.
//   `bloodshot_av_repeat_last`      appends the previous captured buffer again (a still).
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"
#import "canvas_internal.h"

#import "media_shared.h"
#import <IOSurface/IOSurface.h>
#import <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// FFmpeg RGB48LE capture. The canvas asks for a target before the first
// draw tells us if it will receive a plain BGRA blit, a display grade, or
// a linear plate. Keep one compatible UI target and its 16-bit signal.
// Access is serialized by bs_cv_mu; high slot numbers cannot alias an AV
// session. Reuse a completed signal for stills, never a pending frame.
typedef struct {
    uint64_t generation;
    id<MTLTexture> ui, srgb, signal;
    id<MTLBuffer> pixels;
    size_t stride;
    bool captured;
    bool deep;
} RgbCapture;
static RgbCapture rgb_slots[BS_AV_RGB_SLOTS];

static RgbCapture *rgb_slot(uint64_t handle) {
    uint32_t index;
    uint64_t gen;
    if (!bs_handle_split(handle, BS_AV_RGB_BASE + BS_AV_RGB_SLOTS, &index, &gen) || index < BS_AV_RGB_BASE) return NULL;
    RgbCapture *c = &rgb_slots[index - BS_AV_RGB_BASE];
    return c->pixels && gen == c->generation ? c : NULL;
}

static bool rgb_alloc(RgbCapture *c, uint32_t w, uint32_t h) {
    // A second mip distinguishes the deferred UI target from all one-level
    // canvas outputs in cinema_resolve. Use only level zero for the picture.
    MTLTextureUsage usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead |
                            MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
    MTLTextureDescriptor *ui = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                             width:w height:h mipmapped:NO];
    ui.storageMode = MTLStorageModeShared;
    ui.usage = usage;
    ui.mipmapLevelCount = 2;
    c->ui = [bs_metal_device() newTextureWithDescriptor:ui];
    c->srgb = [c->ui newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB
                                      textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)];
    if (!c->srgb) return false;
    // R16Unorm is the native tightly interleaved RGB48LE stream. Split
    // very wide rows over three texture rows to stay within Metal's limit.
    uint32_t cols = w <= 16384/3 ? w*3 : w, rows = w <= 16384/3 ? h : h*3;
    id<MTLDevice> dev = bs_metal_device();
    const MTLPixelFormat fmt = MTLPixelFormatR16Unorm;
    const NSUInteger align = [dev minimumLinearTextureAlignmentForPixelFormat:fmt];
    if (!align) return false;
    c->stride = (cols*2 + align-1)/align*align;
    if (!bs_shared_buf_ensure(&c->pixels,c->stride*rows)) return false;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                            width:cols height:rows mipmapped:NO];
    td.usage = MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModeShared;
    c->signal = [c->pixels newTextureWithDescriptor:td offset:0 bytesPerRow:c->stride];
    return c->signal != nil;
}

static uint64_t bs_rgb16_open(uint32_t w, uint32_t h, bool deep) {
    if (!w || !h || (w == 1 && h == 1) || w > 16384 || h > 16384 || (w > 16384/3 && h > 16384/3)) return 0;
    uint64_t handle = 0;
    pthread_mutex_lock(&bs_cv_mu);
    @autoreleasepool {
        for (uint32_t i = 0; i < BS_AV_RGB_SLOTS; ++i) {
            RgbCapture *c = &rgb_slots[i];
            if (c->pixels) continue;
            if (rgb_alloc(c,w,h)) {
                c->deep = deep;
                c->generation = bs_handle_next_gen(c->generation);
                handle = bs_handle_make(BS_AV_RGB_BASE + i, c->generation);
            } else *c = (RgbCapture){ .generation = c->generation };
            break;
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return handle;
}

static bool bs_rgb16_close(uint64_t handle) {
    if (!bs_rgb16_is_handle(handle)) return false;
    pthread_mutex_lock(&bs_cv_mu);
    RgbCapture *c = rgb_slot(handle);
    if (c) *c = (RgbCapture){ .generation = c->generation };
    pthread_mutex_unlock(&bs_cv_mu);
    return c != NULL;
}

uint64_t bs_raw_capture_open(uint64_t codec_id, uint32_t w, uint32_t h) {
    if (codec_id == BS_AV_CAPTURE_RGB48 || codec_id == (BS_AV_CAPTURE_RGB48 | BS_AV_CODEC_DEEP))
        return bs_rgb16_open(w, h, (codec_id & BS_AV_CODEC_DEEP) != 0uLL);
    if (codec_id == BS_AV_CAPTURE_YUV420P) return bs_yuv420_open(w, h);
    return 0;
}

bool bs_raw_capture_close(uint64_t handle) {
    return bs_yuv420_close(handle) || bs_rgb16_close(handle);
}

// For a genuinely byte-sourced frame only: decode sRGB and change the
// transfer to Rec.709. This path never handles a graded linear negative.
static void rgb_bytes(const uint8_t *bgra, uint8_t *dst, size_t count) {
    static dispatch_once_t once;
    static uint16_t lut[256];
    dispatch_once(&once, ^{
        for (int i=0; i<256; ++i) {
            double s = i/255.0;
            double x = s <= .04045 ? s/12.92 : pow((s+.055)/1.055,2.4);
            double v = x < .0180539685 ? 4.5*x : 1.099296827*pow(x,.45)-.099296827;
            lut[i] = (uint16_t)lround(65535*v);
        }
    });
    const size_t chunk = 65536u;
    const uintptr_t srcAddr = (uintptr_t)bgra, dstAddr = (uintptr_t)dst;
    const bool disjoint = dstAddr >= srcAddr + 4u * count || srcAddr >= dstAddr + 6u * count;
    if (disjoint && count >= chunk * 2u) {
        const size_t n = (count + chunk - 1u) / chunk;
        const uint16_t *table = lut;
        dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t c) {
            const size_t i0 = c * chunk;
            const size_t i1 = i0 + chunk < count ? i0 + chunk : count;
            for (size_t i = i0; i < i1; ++i) {
                uint16_t rgb[3] = {table[bgra[4*i+2]],table[bgra[4*i+1]],table[bgra[4*i]]};
                memcpy(dst+6*i,rgb,sizeof(rgb));
            }
        });
        return;
    }
    // A canvas row can expand in place in the larger RGB48 signal buffer.
    for (size_t i=count; i-- > 0;) {
        uint16_t rgb[3] = {lut[bgra[4*i+2]],lut[bgra[4*i+1]],lut[bgra[4*i]]};
        memcpy(dst+6*i,rgb,sizeof(rgb));
    }
}

static bool rgb_resolve(RgbCapture *c, const BsCanvas *cv) {
    const uint32_t w = (uint32_t)c->ui.width, h = (uint32_t)c->ui.height;
    if (cv->av.dst != c->ui || w != cv->width || h != cv->height) return false;
    if (c->deep) {
        // The float canvas already encoded linear light straight into c->signal (film_rgb48).
        const bool emits = !cv->blur_on || (cv->blur_flags & BS_BLUR_LAST) != 0u;
        return cv->deep && emits && cv->tails_done && cv->av.output == BS_OUT_RGB48 && cv->av.signal == c->signal;
    }
    // Recover the original inputs, never the 8-bit display resolve. With
    // a shutter, both scene and title integral already live in HDR textures.
    id<MTLTexture> src = c->srgb, ink = nil;
    if (cv->linear) {
        src = cv->blur_on ? cv->blur_accum : cv->exposure.plate.tex;
        ink = cv->blur_on ? cv->exposure.ink_sum : c->srgb;
        if (!src || !ink) return false;
    }
    bool separate = cv->trace.count && !cv->trace.camera[65] && cv->trace.camera[66] > 0;
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    char err[BS_ERR_CAP] = {0};
    bool noop = false;
    if (!bs_cinema_encode_tex(cb,src,ink,c->signal,w,h,cv->cinema_params,cv->cinema_seed,
                              separate,&noop,err,sizeof(err))) {
        bs_av_set_error(err);
        return false;
    }
    if (!noop) {
        if (bs_metal_finish(cb,"RGB48 grade",err,sizeof(err))) return true;
        bs_av_set_error(err);
        return false;
    }
    // An ungraded canvas is byte-sourced. One bulk transfer, then expand
    // in place and account for Metal alignment on wrapped rows.
    const size_t parts = c->signal.height / h;
    const size_t pitch = c->stride*parts;
    const size_t bytes = c->signal.width*2;
    uint8_t *base = c->pixels.contents;
    [c->ui getBytes:base bytesPerRow:pitch fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
    const size_t stride = c->stride;
    const uint32_t strip = 32u;
    const size_t strips = ((size_t)h + strip - 1u) / strip;
    void (^expand)(uint32_t, uint32_t) = ^(uint32_t y0, uint32_t y1) {
        for (uint32_t y = y0; y < y1; ++y) {
            uint8_t *row = base + (size_t)y * pitch;
            rgb_bytes(row, row, w);
            for (size_t j = parts - 1; j > 0; --j) {
                memmove(row + j * stride, row + j * bytes, bytes);
            }
        }
    };
    if (strips > 1u && (uint64_t)w * (uint64_t)h >= 131072u) {
        dispatch_apply(strips, DISPATCH_APPLY_AUTO, ^(size_t s) {
            const uint32_t y0 = (uint32_t)(s * strip);
            expand(y0, y0 + strip < h ? y0 + strip : h);
        });
    } else {
        expand(0u, h);
    }
    return true;
}

// The normal receipt is 64 hex bytes. A wide encoder can request the
// corresponding raw samples after that header in the same call. A direct
// write_frame supplies BGRA; a canvas capture supplies its staged signal.
static bool rgb_receipt(uint64_t handle, const uint8_t *bgra, uint64_t length,
                        uint8_t *out, uint64_t capacity, uint8_t *digest) {
    const uint64_t hex_bytes = 2uLL * CC_SHA256_DIGEST_LENGTH;
    pthread_mutex_lock(&bs_cv_mu);
    RgbCapture *c = rgb_slot(handle);
    if (!c) {
        pthread_mutex_unlock(&bs_cv_mu);
        return false;
    }
    const uint64_t count = (uint64_t)c->ui.width * (uint64_t)c->ui.height;
    const uint64_t rgb48_bytes = count * 6uLL;
    const uint64_t bgra_bytes = count * 4uLL;
    const bool header_only = (capacity == hex_bytes);
    const bool with_payload = (count > 0uLL &&
                               rgb48_bytes <= UINT64_MAX - hex_bytes &&
                               capacity == hex_bytes + rgb48_bytes);
    bool ok = false;
    if (c->deep && bgra && length > 0uLL) {
        bs_av_set_error("this encoder takes only frames from the float canvas");
    } else if (!header_only && !with_payload) {
        bs_av_set_error("RGB48 receipt buffer must be 64 bytes or 64 + width*height*6 bytes");
    } else if (with_payload && bgra && length >= bgra_bytes) {
        if (rgb48_bytes <= (uint64_t)UINT32_MAX) {
            rgb_bytes(bgra, out + hex_bytes, (size_t)count);
            ok = CC_SHA256(out + hex_bytes, (CC_LONG)rgb48_bytes, digest) != NULL;
        }
    } else if (c->captured) {
        CC_SHA256_CTX ctx;
        const size_t row = c->signal.width * 2u;
        ok = row <= UINT32_MAX && CC_SHA256_Init(&ctx);
        for (size_t y = 0; ok && y < c->signal.height; ++y) {
            const uint8_t *p = (const uint8_t *)c->pixels.contents + y * c->stride;
            if (with_payload) memcpy(out + hex_bytes + y * row, p, row);
            ok = CC_SHA256_Update(&ctx, p, (CC_LONG)row);
        }
        if (ok) ok = CC_SHA256_Final(digest, &ctx);
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

// What each `BsOutput` is to CoreVideo, and its planes to Metal. The second plane is half size.
typedef struct {
    OSType pixels;
    MTLPixelFormat plane[2];
    uint32_t bytes;  // of a plane's row, per pixel of picture width
} BsAvLayout;

static BsAvLayout av_layout(BsOutput output) {
    switch (output) {
    case BS_OUT_420_8:
        return (BsAvLayout){
            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            { MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm },
            1u,
        };
    case BS_OUT_420_10:
        return (BsAvLayout){
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            { MTLPixelFormatR16Unorm, MTLPixelFormatRG16Unorm },
            2u,
        };
    case BS_OUT_444_16: return (BsAvLayout){ kCVPixelFormatType_4444AYpCbCr16, { MTLPixelFormatRGBA16Unorm }, 8u };
    case BS_OUT_RGB48:
    case BS_OUT_BGRA8: break;
    }
    return (BsAvLayout){ kCVPixelFormatType_32BGRA, { MTLPixelFormatBGRA8Unorm }, 4u };
}

OSType bs_av_pixel_format(BsOutput output) { return av_layout(output).pixels; }

// Plane `plane` of an encoder buffer as a writable texture.
static id<MTLTexture> av_plane(IOSurfaceRef surf, MTLPixelFormat format, NSUInteger plane) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                  width:IOSurfaceGetWidthOfPlane(surf, plane)
                                                                                 height:IOSurfaceGetHeightOfPlane(surf, plane)
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    return [bs_metal_device() newTextureWithDescriptor:td iosurface:surf plane:plane];
}

static void release_staged(BsAvWriter *s) {
    if (s->staged_pb) {
        CVPixelBufferRelease(s->staged_pb);
        s->staged_pb = NULL;
    }
    s->capture_ok = false;
}

void bs_av_capture_release(BsAvWriter *s) {
    release_staged(s);
    if (s->last_pb) {
        CVPixelBufferRelease(s->last_pb);
        s->last_pb = NULL;
    }
}

bool bs_av_stage_target(uint64_t av_handle, BsAvTarget *target, char *err_buf, size_t err_cap) {
    *target = (BsAvTarget){0};
    if (bs_yuv420_stage(av_handle, target)) return true;
    RgbCapture *rgb = rgb_slot(av_handle);
    if (rgb) {
        rgb->captured = false;
        target->dst = rgb->ui;
        if (rgb->deep) {
            target->output = BS_OUT_RGB48;
            target->signal = rgb->signal;
        }
        return true;
    }
    BsAvWriter *s = bs_av_slot_acquire(av_handle);
    id<MTLDevice> dev = bs_metal_device();
    if (!s || s->failed || !dev) {
        bs_av_slot_release(s);
        bs_err_set(err_buf, err_cap, "invalid AVAssetWriter handle or Metal device for the GPU canvas output");
        return false;
    }
    release_staged(s);
    @autoreleasepool {
        s->staged_pb = bs_av_alloc_pixel_buffer(s, true);
    }
    IOSurfaceRef surf = s->staged_pb ? CVPixelBufferGetIOSurface(s->staged_pb) : NULL;
    if (!surf) {
        const bool had_pb = (s->staged_pb != NULL);
        release_staged(s);
        s->failed = true;
        bs_av_slot_release(s);
        if (had_pb) {
            const char *no_surf = "staged CVPixelBuffer from AVAssetWriter pool has no backing IOSurface";
            bs_av_set_error(no_surf);
            bs_err_set(err_buf, err_cap, no_surf);
        } else {
            char detail[512] = {0};
            const uint64_t dn = bloodshot_av_last_error((uint8_t *)detail, sizeof(detail) - 1u);
            detail[dn] = '\0';
            if (dn > 0u) {
                char msg[768];
                snprintf(msg, sizeof(msg),
                    "failed staging an IOSurface CVPixelBuffer from the AVAssetWriter pool: %s", detail);
                bs_err_set(err_buf, err_cap, msg);
            } else {
                bs_err_set(err_buf, err_cap, "failed staging an IOSurface CVPixelBuffer from the AVAssetWriter pool");
            }
        }
        return false;
    }
    const BsAvLayout layout = av_layout(s->output);
    target->output = s->output;
    target->straight_alpha = s->straight_alpha;
    target->dst = av_plane(surf, layout.plane[0], 0);
    if (layout.plane[1] != MTLPixelFormatInvalid) target->chroma = av_plane(surf, layout.plane[1], 1);
    const bool ok = target->dst && (target->chroma || layout.plane[1] == MTLPixelFormatInvalid);
    if (!ok) {
        *target = (BsAvTarget){0};
        release_staged(s);
        s->failed = true;
        const char *wrap_err = "failed wrapping the staged CVPixelBuffer's IOSurface as a Metal texture";
        bs_av_set_error(wrap_err);
        bs_err_set(err_buf, err_cap, wrap_err);
    }
    bs_av_slot_release(s);
    return ok;
}

// Only the canvas calls this, under its post-pass lock. Both textures are unorm views:
// the table is indexed by the exact stored bytes, without hardware sRGB decoding.
bool bs_av_encode_straight(id<MTLCommandBuffer> cb, id<MTLTexture> src_unorm, id<MTLTexture> dst_unorm,
                           bool need_buf_barrier, char *err_buf, size_t err_cap) {
    static id<MTLComputePipelineState> pipeline;
    static id<MTLBuffer> lut;
    if (!pipeline) {
        NSString *source = @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void av_straight(texture2d<float, access::read> src [[texture(0)]],\n"
        "                        texture2d<float, access::write> dst [[texture(1)]],\n"
        "                        device const uchar *lut [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
        "    float4 rgba = src.read(p);\n"
        "    if (rgba.a == 0.0f) rgba.rgb = 0.0f;\n"
        "    else if (rgba.a < 1.0f) {\n"
        "        uint4 q = uint4(rgba * 255.0f + 0.5f);\n"
        "        device const uchar *row = lut + q.a * 256u;\n"
        "        rgba.rgb = float3(row[q.r], row[q.g], row[q.b]) / 255.0f;\n"
        "    }\n"
        "    dst.write(rgba, p);\n"
        "}\n";
        pipeline = bs_metal_compile_pipeline(source, @"av_straight", err_buf, err_cap);
        if (!pipeline) return false;
    }
    if (!lut) {
        lut = [bs_metal_device() newBufferWithBytes:bs_av_straight_lut() length:256 * 256 options:MTLResourceStorageModeShared];
        if (!lut) {
            bs_err_set(err_buf, err_cap, "failed allocating ProRes straight-alpha table");
            return false;
        }
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "ProRes straight alpha", err_buf, err_cap);
    if (!ce) return false;
    if (need_buf_barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:pipeline];
    [ce setTexture:src_unorm atIndex:0];
    [ce setTexture:dst_unorm atIndex:1];
    [ce setBuffer:lut offset:0 atIndex:0];
    return bs_metal_dispatch(ce, src_unorm.width, src_unorm.height);
}

bool bs_av_linear_receipt(uint64_t av_handle, uint32_t w, uint32_t h, bool verify, char *err_buf, size_t err_cap) {
    if (!av_handle || !w || !h || bs_yuv420_is_handle(av_handle) || bs_rgb16_is_handle(av_handle)) return false;
    BsAvWriter *s = bs_av_slot_acquire(av_handle);
    CVPixelBufferRef pb = (s && !s->failed && s->output == BS_OUT_BGRA8 && !s->straight_alpha &&
                           s->width == w && s->height == h) ? s->staged_pb : NULL;
    if (!pb || CVPixelBufferIsPlanar(pb)) {
        bs_av_slot_release(s);
        if (verify && err_buf && err_cap > 0u && !err_buf[0])
            bs_err_set(err_buf, err_cap, "GPU canvas linear resolve missing staged AVAssetWriter pixel buffer");
        return false;
    }
    const CVPixelBufferLockFlags flags = verify ? kCVPixelBufferLock_ReadOnly : 0;
    if (CVPixelBufferLockBaseAddress(pb, flags) != kCVReturnSuccess) {
        bs_av_slot_release(s);
        if (verify && err_buf && err_cap > 0u && !err_buf[0])
            bs_err_set(err_buf, err_cap, "GPU canvas could not lock staged AVAssetWriter pixel buffer for receipt");
        return false;
    }
    uint8_t *base = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
    const size_t stride = CVPixelBufferGetBytesPerRow(pb);
    bool ok = base != NULL && stride >= (size_t)w * 4u;
    if (ok) {
        const uint32_t xs[2] = { 0u, w - 1u };
        const uint32_t ys[2] = { 0u, h - 1u };
        for (unsigned yi = 0u; ok && yi < 2u; ++yi) {
            for (unsigned xi = 0u; ok && xi < 2u; ++xi) {
                uint8_t *alpha = base + (size_t)ys[yi] * stride + (size_t)xs[xi] * 4u + 3u;
                if (!verify) {
                    *alpha = 0u;
                } else if (*alpha != 255u) {
                    if (err_buf && err_cap > 0u && !err_buf[0]) {
                        snprintf(err_buf, err_cap,
                                 "GPU canvas linear resolve left (%u,%u) unwritten (%ux%u)",
                                 xs[xi], ys[yi], w, h);
                    }
                    ok = false;
                }
            }
        }
    } else if (verify && err_buf && err_cap > 0u && !err_buf[0]) {
        bs_err_set(err_buf, err_cap, "GPU canvas staged AVAssetWriter pixel buffer has invalid layout");
    }
    if (CVPixelBufferUnlockBaseAddress(pb, flags) != kCVReturnSuccess) {
        if (verify && err_buf && err_cap > 0u && !err_buf[0])
            bs_err_set(err_buf, err_cap, "GPU canvas could not unlock staged AVAssetWriter pixel buffer");
        ok = false;
    }
    bs_av_slot_release(s);
    return ok;
}

void bs_av_mark_captured(uint64_t av_handle, bool ok) {
    if (bs_yuv420_mark(av_handle, ok)) return;
    RgbCapture *rgb = rgb_slot(av_handle);
    if (rgb) {
        @autoreleasepool {
            rgb->captured = ok && rgb_resolve(rgb,&bs_cv_canvases[bs_cv_selected]);
        }
        return;
    }
    BsAvWriter *s = bs_av_slot_acquire(av_handle);
    if (!s) return;
    if (ok) {
        s->capture_ok = true;
    } else {
        release_staged(s);
    }
    bs_av_slot_release(s);
}

// Opt-in proof of the pixels going to the encoder, including any alpha
// conversion. Never hash IOSurface row padding, metadata or codec output.
BLOODSHOT_EXPORT uint64_t bloodshot_encoder_sha256(uint64_t handle, const uint8_t *bgra, uint64_t length,
                                                uint8_t *hex, uint64_t capacity) {
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    if (!hex || capacity < 2 * sizeof(digest)) return 0;
    if (!handle) {
        if (!bgra || !length || length > UINT32_MAX || !CC_SHA256(bgra, (CC_LONG)length, digest)) return 0;
    } else if (bs_yuv420_is_handle(handle)) {
        if (!bs_yuv420_receipt(handle, digest)) return 0;
    } else if (bs_rgb16_is_handle(handle)) {
        if (!rgb_receipt(handle,bgra,length,hex,capacity,digest)) return 0;
    } else {
        BsAvWriter *s = bs_av_slot_acquire(handle);
        CVPixelBufferRef pb = s && s->capture_ok ? s->staged_pb : NULL;
        if (!pb || CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
            bs_av_slot_release(s);
            return 0;
        }
        // A half-size plane of pairs has rows as long as the first plane's.
        const size_t row = av_layout(s->output).bytes * (size_t)s->width;
        const size_t planes = CVPixelBufferIsPlanar(pb) ? CVPixelBufferGetPlaneCount(pb) : 1;
        CC_SHA256_CTX ctx;
        bool ok = row <= UINT32_MAX && CC_SHA256_Init(&ctx);
        for (size_t plane = 0; ok && plane < planes; ++plane) {
            const bool flat = !CVPixelBufferIsPlanar(pb);
            const uint8_t *base = flat ? CVPixelBufferGetBaseAddress(pb) : CVPixelBufferGetBaseAddressOfPlane(pb, plane);
            const size_t stride = flat ? CVPixelBufferGetBytesPerRow(pb) : CVPixelBufferGetBytesPerRowOfPlane(pb, plane);
            ok = base && row <= stride;
            for (size_t y = 0; ok && y < s->height >> plane; ++y) {
                ok = CC_SHA256_Update(&ctx, base + y * stride, (CC_LONG)row);
            }
        }
        if (ok) ok = CC_SHA256_Final(digest, &ctx);
        const bool unlocked = CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess;
        bs_av_slot_release(s);
        if (!unlocked || !ok) return 0;
    }
    static const char alphabet[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(digest); ++i) {
        hex[i * 2] = alphabet[digest[i] >> 4];
        hex[i * 2 + 1] = alphabet[digest[i] & 15];
    }
    return 1;
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_commit_captured(uint64_t handle) {
    BsAvWriter *s = bs_av_slot_acquire(handle);
    if (!s || s->failed) {
        bs_av_slot_release(s);
        bs_av_set_error("invalid AVAssetWriter handle in commit_captured");
        return 0uLL;
    }
    CVPixelBufferRef pb = s->staged_pb;
    const bool captured = s->capture_ok;
    s->staged_pb = NULL;
    s->capture_ok = false;
    if (!captured || !pb) {
        if (pb) CVPixelBufferRelease(pb);
        s->failed = true;
        bs_av_slot_release(s);
        bs_av_set_error("the GPU canvas did not capture a frame into the staged CVPixelBuffer");
        return 0uLL;
    }

    bool ok = false;
    @autoreleasepool {
        CMTime pts;
        if (!bs_av_frame_ready(s, &pts)) {
            CVPixelBufferRelease(pb);
        } else {
            bs_av_attach_bt709(pb, s->srgb_transfer);
            if (av_layout(s->output).plane[1] != MTLPixelFormatInvalid) {
                CVBufferSetAttachment(pb, kCVImageBufferChromaLocationTopFieldKey,
                                      kCVImageBufferChromaLocation_Left, kCVAttachmentMode_ShouldPropagate);
                CVBufferSetAttachment(pb, kCVImageBufferChromaLocationBottomFieldKey,
                                      kCVImageBufferChromaLocation_Left, kCVAttachmentMode_ShouldPropagate);
            }
            if (!bs_av_append_frame(s, pb, pts, @"AVAssetWriter appendPixelBuffer failed")) {
                CVPixelBufferRelease(pb);
            } else {
                // Kept for repeat_last: a held frame is appended again, not redrawn.
                if (s->last_pb) CVPixelBufferRelease(s->last_pb);
                s->last_pb = pb;
                ok = true;
            }
        }
    }
    bs_av_slot_release(s);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_repeat_last(uint64_t handle) {
    BsAvWriter *s = bs_av_slot_acquire(handle);
    if (!s || s->failed || !s->last_pb) {
        bs_av_slot_release(s);
        bs_av_set_error("invalid AVAssetWriter handle or missing previous frame in repeat_last");
        return 0uLL;
    }
    bool ok = false;
    @autoreleasepool {
        CMTime pts;
        if (bs_av_frame_ready(s, &pts)) {
            ok = bs_av_append_frame(s, s->last_pb, pts, @"AVAssetWriter appendPixelBuffer (repeat_last) failed");
        }
    }
    bs_av_slot_release(s);
    return ok ? 1uLL : 0uLL;
}
