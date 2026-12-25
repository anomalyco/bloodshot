/* Ordered tag 17. Filter the current foreground's coverage and the *exposed*
   premultiplied backdrop independently. A hidden highlight is not a donor.
   Only the stack's next RGBA target is written; alpha is always copied. */
#import "fx_internal.h"
#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

enum { WrapMax = 64, Tile = 32 };
typedef struct {
    simd_float4 basis, at;
    simd_uint2 size;
    unsigned reach, edge;
    float strength, slope;
    unsigned lighten, matte;
    simd_float2 taps[WrapMax+1];
} WrapParams;

static NSString *bs_msl_fx_light_wrap(void) {
    static const char k_msl[] = {
#embed "shaders/fx_light_wrap.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// Compact, smooth kernel: support changes continuously across integer radii.
// x is exposed light (and its normalizer), y is inner coverage.
static void wrap_weights(WrapParams *u, int channel, float r) {
    float sum = 0;
    for (unsigned i = 0; i <= u->reach; ++i) {
        float x = i / (1 + r);
        float v = fmaxf(0, 1 - x*x);
        u->taps[i][channel] = v*v;
        sum += (i ? 2 : 1) * v*v;
    }
    for (unsigned i = 0; i <= u->reach; ++i)
        u->taps[i][channel] /= sum;
}

// LayerComp's forward map, including its legacy signed scale floor. Only
// painter-space coordinates go through this map; radii stay in layer pixels.
static float wrap_finite(float v) { return isfinite(v) ? v : 0; }
static float wrap_scale(float v) {
    if (!isfinite(v)) return 1;
    return fabsf(v) < 0.001f ? (v < 0 ? -0.001f : 0.001f) : v;
}
static void wrap_pose(WrapParams *u, const float *p) {
    float ax = wrap_finite(p[5]), ay = wrap_finite(p[6]);
    u->at = (simd_float4){ax, ay, ax + wrap_finite(p[0]), ay + wrap_finite(p[1])};
    if (p[14] == 1) {
        u->basis = (simd_float4){p[10], p[11], p[12], p[13]};
    } else {
        float turn = wrap_finite(p[4]) * 0.017453292519943295f;
        float c = cosf(turn), s = sinf(turn), x = wrap_scale(p[2]), y = wrap_scale(p[3]);
        u->basis = (simd_float4){c*x, -s*y, s*x, c*y};
    }
}

bool bs_fx_light_wrap(BsFx *fx, const float *p) {
    if (!fx->backdrop || !fx->pose) {
        bs_err_set(fx->err, fx->cap, "light_wrap requires a painter backdrop and layer pose");
        return false;
    }
    float radius = fminf(WrapMax, fmaxf(p[2], 0)), width = fminf(WrapMax, fmaxf(p[3], 0));
    const uint32_t w = (uint32_t)fx->src.width, h = (uint32_t)fx->src.height;
    WrapParams u = {
        .size = {w,h}, .reach = (unsigned)ceilf(fmaxf(radius,width)), .edge = (unsigned)ceilf(width),
        .strength = fminf(1,fmaxf(0,p[1])) * fminf(radius,1),
        .slope = exp2f(-2 * fminf(1,fmaxf(-1,p[4]))),
        .lighten = p[5] != 0, .matte = p[6] != 0
    };
    if (!width) u.strength = 0;
    if (!u.strength && !u.matte) return true;
    wrap_weights(&u, 0, radius);
    wrap_weights(&u, 1, width);
    wrap_pose(&u, fx->pose);

    // One private allocation per caller. No readback, no cached pixels. The
    // 16-byte horizontal cells precede one flag word per actual 32x32 tile.
    const NSUInteger offset = (NSUInteger)w * h * 16;
    const NSUInteger bytes = offset + ((w+31)/32) * ((h+31)/32) * sizeof(uint32_t);
    if (fx->stack->wrap.length < bytes) {
        fx->stack->wrap = [bs_metal_device() newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!fx->stack->wrap) {
            bs_err_set(fx->err, fx->cap, "failed allocating light wrap field");
            return false;
        }
    }
    id<MTLTexture> dst = bs_fx_target(fx);
    if (!dst) return false;
    static id<MTLComputePipelineState> pipe[3];
    NSString *names[] = {@"wrap_tiles", @"wrap_rows", @"wrap_resolve"};
    for (int i = 0; i < 3; ++i) {
        if (!pipe[i]) pipe[i] = bs_metal_compile_pipeline(bs_msl_fx_light_wrap(), names[i], fx->err, fx->cap);
        if (!pipe[i]) return false;
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(fx->cb, names[i].UTF8String, fx->err, fx->cap);
        if (!ce) return false;
        // The regular destination aliases a buffer and an sRGB texture.
        if ((i == 0 && fx->barrier) || i == 1)
            [ce memoryBarrierWithScope:MTLBarrierScopeTextures | MTLBarrierScopeBuffers];
        [ce setComputePipelineState:pipe[i]];
        [ce setTexture:fx->src atIndex:0];
        if (i == 1) [ce setTexture:fx->backdrop atIndex:1];
        if (i == 2) [ce setTexture:dst atIndex:1];
        [ce setBytes:&u length:sizeof(u) atIndex:0];
        [ce setBuffer:fx->stack->wrap offset:offset atIndex:1];
        if (i) [ce setBuffer:fx->stack->wrap offset:0 atIndex:2];
        const unsigned x = i == 2 ? 8 : Tile, y = i == 1 ? 8 : Tile;
        const MTLSize groups = MTLSizeMake((w+x-1)/x, (h+y-1)/y, 1);
        [ce dispatchThreadgroups:groups threadsPerThreadgroup:i ? MTLSizeMake(x,y,1) : MTLSizeMake(16,16,1)];
        [ce endEncoding];
    }
    fx->src = dst;
    fx->barrier = false;
    return true;
}
