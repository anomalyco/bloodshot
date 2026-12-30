#import "metal_shared.h"
// Redistribute a fraction of the resolved scene light: C + f * (PSF(D) - D).
// The signed residual never enters the pyramid. Only the final store rounds to HALF.
#import "linear_optical.h"

#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

typedef struct {
    simd_float4 fraction;
    float threshold, knee, mixWide;
    uint32_t flags; // Bit 0: isolate the source. Bit 1: normalize the coarsest level.
} Step;

static NSString *bs_msl_linear_optical(void) {
    static const char k_msl[] = {
#embed "shaders/linear_optical.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

bool bs_optical_valid(BsOpticalGlow g) {
    if (!(g.strength >= 0 && g.strength <= 1 && g.radius >= 0 && g.radius <= 256 &&
          g.threshold >= 0 && g.threshold <= 65504 && g.knee >= 0 && g.knee <= g.threshold)) return false;
    for (int i = 0; i < 3; i++) {
        if (!(g.tint[i] >= 0 && g.tint[i] <= 1)) return false;
    }
    return true;
}

// Put 1/2, 3/8, 1/8 of the energy at sigma R/2, R, 2R. Together their
// one-axis RMS is R. Split each lobe across two octaves by variance, with
// identity at level 0. A binomial reduce/expand pair adds 2 * 5/4 pixel²
// at its own scale, and each octave multiplies the previous variance by 4.
static int profile(float radius, int limit, double *weights) {
    static const double share[3] = {0.5, 0.375, 0.125};
    double target = 0.25 * (double)radius * radius;
    int levels = 0;
    for (int j = 0; j < 3; j++, target *= 4) {
        double variance = 0;
        for (int i = 1; i <= limit; i++) {
            double next = 4 * variance + 2.5;
            if (target <= next || i == limit) {
                double t = fmin(1, (target - variance) / (next - variance));
                weights[i - 1] += share[j] * (1 - t);
                weights[i] += share[j] * t;
                levels = i;
                break;
            }
            variance = next;
        }
    }
    return levels;
}

static void encode_step(id<MTLComputeCommandEncoder> ce, id<MTLTexture> src,
                        id<MTLTexture> dst, Step step) {
    [ce setTexture:src atIndex:0];
    [ce setTexture:dst atIndex:1];
    [ce setBytes:&step length:sizeof step atIndex:0];
    [ce dispatchThreads:MTLSizeMake(dst.width, dst.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

bool bs_optical_encode(id<MTLCommandBuffer> cb, id<MTLTexture> frame, BsOpticalGlow g,
                       BsOpticalField *field, char *err, size_t cap) {
    if (!err) cap = 0;
    if (!bs_optical_valid(g)) {
        bs_err_set(err, cap, "invalid linear optical glow parameters");
        return false;
    }
    if (!g.strength || !g.radius || !(g.tint[0] || g.tint[1] || g.tint[2])) return true;
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (!field || !cb || cb.device != bs_metal_device() || frame.device != cb.device ||
        frame.textureType != MTLTextureType2D || frame.pixelFormat != MTLPixelFormatRGBA16Float ||
        (frame.usage & rw) != rw || frame.storageMode != MTLStorageModePrivate ||
        frame.width > 4096 || frame.height > 4096 || frame.width * frame.height > 4096 * 2160) {
        bs_err_set(err, cap, "optical glow requires a private read/write linear stack output");
        return false;
    }
    NSUInteger w = frame.width, h = frame.height;
    int limit = 0;
    for (NSUInteger n = MAX(w, h); n > 1 && limit < BS_OPTICAL_LEVELS; n = (n + 1) / 2) {
        ++limit;
    }
    if (!limit) return true;
    double weights[BS_OPTICAL_LEVELS + 1] = {};
    int levels = profile(g.radius, limit, weights);

    static dispatch_once_t once;
    static id<MTLComputePipelineState> down, up, scatter;
    static char reason[BS_ERR_CAP];
    dispatch_once(&once, ^{
        down = bs_metal_compile_pipeline(bs_msl_linear_optical(), @"optical_reduce", reason, sizeof reason);
        if (down) up = bs_metal_compile_pipeline(bs_msl_linear_optical(), @"optical_expand", reason, sizeof reason);
        if (up) scatter = bs_metal_compile_pipeline(bs_msl_linear_optical(), @"optical_scatter", reason, sizeof reason);
    });
    if (!scatter) {
        bs_err_set(err, cap, reason);
        return false;
    }

    for (int i = 0; i < levels; i++) {
        w = (w + 1) / 2;
        h = (h + 1) / 2;
        id<MTLTexture> __strong *dst = &field->level[i];
        if (!*dst || (*dst).width != w || (*dst).height != h)
            *dst = bs_metal_texture(MTLPixelFormatRGBA32Float, (uint32_t)w, (uint32_t)h, rw, 1);
        if (!*dst) {
            bs_err_set(err, cap, "cannot allocate optical glow field");
            return false;
        }
    }

    // Keep the entire reduce/expand/scatter pyramid in one serial compute
    // encoder; frame and field->level[] are tracked private textures.
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "optical glow", err, cap);
    if (!ce) return false;
    Step step = {.threshold = g.threshold, .knee = g.knee};
    id<MTLTexture> src = frame;
    [ce setComputePipelineState:down];
    for (int i = 0; i < levels; i++) {
        id<MTLTexture> dst = field->level[i];
        step.flags = (i == 0 ? 1 : 0) | (i + 1 == levels ? 2 : 0);
        encode_step(ce, src, dst, step);
        src = dst;
    }

    // On the way up each level holds the normalized mixture of itself and
    // all coarser levels. Its unblurred data is no longer needed afterwards.
    double tail = weights[levels];
    if (levels > 1) [ce setComputePipelineState:up];
    for (int i = levels - 1; i > 0; --i) {
        step.mixWide = (float)(tail / (weights[i] + tail));
        tail += weights[i];
        id<MTLTexture> dst = field->level[i - 1];
        encode_step(ce, src, dst, step);
        src = dst;
    }
    // The identity component of a subpixel lobe cancels in (PSF - I).
    step.fraction = (simd_float4){g.tint[0], g.tint[1], g.tint[2], 0} * (float)(g.strength * tail);
    [ce setComputePipelineState:scatter];
    encode_step(ce, src, frame, step);
    [ce endEncoding];
    return true;
}

#pragma GCC visibility pop
