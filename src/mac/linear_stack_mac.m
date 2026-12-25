#import "metal_shared.h"
// One dispatch for the whole stack, with signed associated light kept in registers as acc plus
// carry until the final store. A shadow-catcher multiply or an alpha matte rescales that pair,
// so the backdrop's low bits survive a light placed on top of it.
#import "linear_stack.h"

#include <math.h>
#include <stddef.h>

#pragma GCC visibility push(hidden)

static_assert(BS_SIM_MAX == 8, "match MaxLayers in the Metal stack");

// Byte-for-byte the Stack the stack kernel declares below.
typedef struct {
    struct { float rgb, coverage, tail; } layer[BS_SIM_MAX];
    uint32_t mode[BS_SIM_MAX];
    uint32_t count, transparent;
} BsStackUniform;

static_assert(offsetof(BsStackUniform, mode) == 96, "match Stack in the Metal stack");
static_assert(offsetof(BsStackUniform, count) == 128, "match Stack in the Metal stack");

// Test raw HALF bits before any shortcuts, including muted layers. Fast math may assume finite
// inputs; negative zero is a valid transparent alpha. A multiply keeps alpha untouched; a matte
// scales it, because that is the coverage the caller asked to fade.
static NSString *bs_msl_linear_stack(void) {
    static const char k_msl[] = {
#embed "shaders/linear_stack.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// The MSL word is uint; this keeps the C side of the same buffer readable.
typedef struct {
    uint32_t crop_x, crop_y, crop_w, crop_h;
    uint32_t dst_w, dst_h;
    uint32_t transparent, nearest;
} BsBgraUniform;

// The source is associated light, so a transparent read divides by alpha before the curve. NaN
// is a broken pixel rather than a bright one and is kept out of clamp, powr and the byte pack.
static NSString *bs_msl_linear_stack_bgra(void) {
    static const char k_msl[] = {
#embed "shaders/linear_stack_bgra.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static bool valid_texture(id<MTLTexture> t, MTLTextureUsage usage) {
    return t && t.device == bs_metal_device() && t.textureType == MTLTextureType2D &&
           t.pixelFormat == MTLPixelFormatRGBA16Float && t.sampleCount == 1 &&
           !t.framebufferOnly && !t.parentTexture && t.storageMode != MTLStorageModeMemoryless &&
           (t.usage == MTLTextureUsageUnknown || (t.usage & usage));
}

bool bs_sim_encode(id<MTLCommandBuffer> cb, bool transparent, const BsSimLayer *layers,
                   uint32_t count, id<MTLTexture> out, id<MTLBuffer> invalid, char *err, size_t cap) {
    if (!err) cap = 0;
    if (!cb || cb.device != bs_metal_device() || cb.status >= MTLCommandBufferStatusCommitted ||
        invalid.device != cb.device || invalid.storageMode != MTLStorageModeShared || invalid.length < sizeof(uint32_t)) {
        bs_err_set(err, cap, "expected an open Metal command buffer and a shared stack status word");
        return false;
    }
    if (!valid_texture(out, MTLTextureUsageShaderWrite) || out.buffer || out.iosurface ||
        out.width > 4096 || out.height > 4096 || out.width * out.height > 4096 * 2160) {
        bs_err_set(err, cap, "expected a standalone writable RGBA16Float output within the 4096x2160 pixel budget");
        return false;
    }
    if (count > BS_SIM_MAX || (count && !layers)) {
        bs_err_set(err, cap, "expected 0..8 linear stack layers");
        return false;
    }

    BsStackUniform k = {.count = count, .transparent = transparent};
    __unsafe_unretained id<MTLTexture> inputs[BS_SIM_MAX];
    for (uint32_t i = 0; i < count; ++i) {
        const BsSimLayer *s = &layers[i];
        id<MTLTexture> t = s->texture;
        if (!valid_texture(t, MTLTextureUsageShaderRead) || t == out || t.buffer == invalid ||
            t.width != out.width || t.height != out.height) {
            snprintf(err, cap, "expected a matching readable RGBA16Float input separate from output at layer %u", i);
            return false;
        }
        // One cast rejects both a negative and an unknown enum value.
        if (!(s->stops >= -16 && s->stops <= 16 && s->opacity >= 0 && s->opacity <= 1) ||
            (uint32_t)s->mode > (uint32_t)BS_SIM_MATTE) {
            snprintf(err, cap, "invalid exposure, opacity or mode at layer %u", i);
            return false;
        }
        inputs[i] = t;
        k.mode[i] = (uint32_t)s->mode;
        // Split the gain once per layer; the shader retains its low bits through cancellation.
        double gain = (double)s->opacity * exp2((double)s->stops);
        k.layer[i].rgb = (float)gain;
        k.layer[i].tail = (float)(gain - k.layer[i].rgb);
        // EMIT adds at any alpha; the other three cover by opacity.
        k.layer[i].coverage = s->mode == BS_SIM_EMIT ? 0.0f : s->opacity;
    }

    static dispatch_once_t once;
    static id<MTLComputePipelineState> pipe;
    static char reason[BS_ERR_CAP];
    dispatch_once(&once, ^{
        pipe = bs_metal_compile_pipeline(bs_msl_linear_stack(), @"sim_stack", reason, sizeof reason);
    });
    if (!pipe) {
        bs_err_set(err, cap, reason);
        return false;
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "linear stack", err, cap);
    if (!ce) return false;
    [ce setComputePipelineState:pipe];
    [ce setTexture:out atIndex:0];
    if (count) [ce setTextures:inputs withRange:NSMakeRange(1, count)];
    [ce setBytes:&k length:sizeof k atIndex:0];
    [ce setBuffer:invalid offset:0 atIndex:1];
    return bs_metal_dispatch(ce, out.width, out.height);
}

// Reused readback staging: a film converts the same frame size every frame.
static id<MTLBuffer> g_bgra_out;

bool bs_linear_to_bgra8(id<MTLTexture> src, bool transparent,
                        uint32_t crop_x, uint32_t crop_y, uint32_t crop_w, uint32_t crop_h,
                        uint32_t dst_w, uint32_t dst_h,
                        uint8_t *dst_bgra, size_t dst_cap, char *err, size_t cap) {
    if (!err) cap = 0;
    if (!valid_texture(src, MTLTextureUsageShaderRead)) {
        bs_err_set(err, cap, "expected a shader-readable RGBA16Float 2D texture to convert");
        return false;
    }
    // Both spans are added in 64 bits, so neither sum can wrap past the texture.
    if (!crop_w || !crop_h || (uint64_t)crop_x + crop_w > src.width || (uint64_t)crop_y + crop_h > src.height) {
        bs_err_set(err, cap, "expected a non-empty crop inside the source texture");
        return false;
    }
    const uint64_t pixels = (uint64_t)dst_w * dst_h;
    if (!dst_w || !dst_h || !dst_bgra || pixels > (uint64_t)SIZE_MAX / 4u) {
        bs_err_set(err, cap, "expected a nonzero BGRA8 destination size and buffer");
        return false;
    }
    const uint64_t bytes = pixels * 4u;
    if (bytes > (uint64_t)dst_cap) {
        bs_err_set(err, cap, "BGRA8 destination is smaller than dst_w * dst_h * 4 bytes");
        return false;
    }
    if (bytes > (uint64_t)NSUIntegerMax || !bs_shared_buf_ensure(&g_bgra_out, bytes)) {
        bs_err_set(err, cap, "failed allocating a shared BGRA8 conversion buffer");
        return false;
    }

    static dispatch_once_t once;
    static id<MTLComputePipelineState> pipe;
    static char reason[BS_ERR_CAP];
    dispatch_once(&once, ^{
        NSString *source = [bs_metal_msl_common() stringByAppendingString:bs_msl_linear_stack_bgra()];
        pipe = bs_metal_compile_pipeline(source, @"linear_to_bgra8", reason, sizeof reason);
    });
    if (!pipe) {
        bs_err_set(err, cap, reason);
        return false;
    }
    BsBgraUniform k = {
        .crop_x = crop_x, .crop_y = crop_y, .crop_w = crop_w, .crop_h = crop_h,
        .dst_w = dst_w, .dst_h = dst_h, .transparent = transparent,
        .nearest = crop_w == dst_w && crop_h == dst_h,
    };
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "linear to BGRA8", err, cap);
    if (!ce) return false;
    [ce setComputePipelineState:pipe];
    [ce setTexture:src atIndex:0];
    [ce setBuffer:g_bgra_out offset:0 atIndex:0];
    [ce setBytes:&k length:sizeof k atIndex:1];
    bs_metal_dispatch(ce, dst_w, dst_h);
    if (!bs_metal_finish(cb, "linear to BGRA8 conversion failed", err, cap)) return false;
    memcpy(dst_bgra, g_bgra_out.contents, (size_t)bytes);
    return true;
}

#pragma GCC visibility pop
