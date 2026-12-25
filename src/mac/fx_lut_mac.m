// Tag 15: tetrahedral .cube on straight linear or sRGB values. The layer stack
// always receives premultiplied linear pixels, including after an sRGB lookup.
#import "fx_internal.h"

#include <math.h>

#pragma GCC visibility push(hidden)

// Records are [side, min RGB, max RGB, side^3 float4s], red fastest. Check the
// entire bounded slice before allocating textures, even for a raw FFI caller.
static bool lut_record(BsFxLut *lut, const float *p, uint64_t len, NSUInteger *side) {
    if (len < 7 || !isfinite(p[0]) || p[0] < 2 || p[0] > 65 || p[0] != floorf(p[0])) return false;
    const NSUInteger n = (NSUInteger)p[0], count = n * n * n;
    if (len < 7 + count * 4) return false;
    lut->identity = true;
    for (unsigned c = 0; c < 3; c++) {
        const float low = p[1+c], high = p[4+c];
        if (!isfinite(low) || !isfinite(high) || fabsf(low) > 65504 || fabsf(high) > 65504 || high - low < 1e-7f) return false;
        lut->low[c] = low;
        lut->scale[c] = 1 / (high - low);
        if (low != 0 || high != 1) lut->identity = false;
    }
    for (NSUInteger i = 0; i < count; i++) {
        const float *row = p + 7 + 4 * i;
        for (NSUInteger c = 0, j = i; c < 3; c++, j /= n) {
            if (!isfinite(row[c]) || fabsf(row[c]) > 65504) return false;
            if (lut->identity && row[c] != (float)(j % n) / (float)(n - 1)) lut->identity = false;
        }
        if (row[3] != 1) return false;
    }
    *side = n;
    return true;
}

// Under the canvas lock. Publish all slots together; an empty slice releases
// them on every exit from the owning render or preview, including failure.
bool bs_fx_set_luts(BsFxStack *stack, const float *words, uint64_t len, char *err, size_t cap) {
    BsFxLut next[BS_FX_LUTS] = {0};
    NSUInteger sides[BS_FX_LUTS];
    const float *pixels[BS_FX_LUTS];
    unsigned count = 0;
    while (len) {
        if (!words || count == BS_FX_LUTS || !lut_record(&next[count], words, len, &sides[count])) {
            bs_err_set(err, cap, "invalid project LUT data");
            return false;
        }
        const NSUInteger n = sides[count];
        pixels[count++] = words + 7;
        words += 7 + 4 * n * n * n;
        len -= 7 + 4 * n * n * n;
    }
    for (unsigned i = 0; i < count; i++) {
        @autoreleasepool {
            const NSUInteger n = sides[i];
            MTLTextureDescriptor *d = [MTLTextureDescriptor new];
            d.textureType = MTLTextureType3D;
            d.width = d.height = d.depth = n;
            d.pixelFormat = MTLPixelFormatRGBA32Float;
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModeShared;
            next[i].table = [bs_metal_device() newTextureWithDescriptor:d];
            if (!next[i].table) {
                bs_err_set(err, cap, "failed allocating 3D LUT texture");
                return false;
            }
            [next[i].table replaceRegion:MTLRegionMake3D(0, 0, 0, n, n, n) mipmapLevel:0 slice:0
                               withBytes:pixels[i] bytesPerRow:16 * n bytesPerImage:16 * n * n];
        }
    }
    for (unsigned i = 0; i < BS_FX_LUTS; i++)
        stack->luts[i] = next[i];
    return true;
}

static NSString *bs_msl_fx_lut(void) {
    static const char k_msl[] = {
#embed "shaders/fx_lut.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

bool bs_fx_lut(BsFx *fx, const float *p) {
    // bs_fx_set checked finiteness. Never round a bogus index into a live slot.
    if (p[1] < 0 || p[1] >= BS_FX_LUTS || p[1] != floorf(p[1]) || p[2] < 0 || p[2] > 1 ||
        (p[3] != 0 && p[3] != 1)) {
        bs_err_set(fx->err, fx->cap, "invalid LUT slot, strength or space");
        return false;
    }
    const BsFxLut *lut = &fx->stack->luts[(unsigned)p[1]];
    if (!lut->table) {
        bs_err_set(fx->err, fx->cap, "unbound LUT slot");
        return false;
    }
    if (p[2] == 0) return true;
    // LayerComp's filtered samples differ by a code between sRGB8 and RGBA32F,
    // even after a pure copy. Keep the original surface only when straight RGB
    // is known to be in [0,1]. Float intermediates and alpha still need the clamp.
    if (lut->identity && p[4] == 1 && fx->src.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB) return true;
    struct { float low[4], scale[4]; uint32_t flags[4]; } u = {
        .low = {lut->low[0], lut->low[1], lut->low[2], p[2]},
        .scale = {lut->scale[0], lut->scale[1], lut->scale[2]},
        .flags = {(uint32_t)p[3], lut->identity}
    };
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_dispatch(fx, &pipeline, bs_msl_fx_lut(), @"fx_lut", &u, sizeof(u), fx->src.width, fx->src.height,
                          fx->src, nil, lut->table);
}
