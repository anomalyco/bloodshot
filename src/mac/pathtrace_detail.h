// Offline Scene3D supersampling. Only the trace and its reconstruction see
// this grid. Encode the box on the final plate buffer, before its existing fence.
#pragma once
#import "pathtrace_internal.h"
#import <simd/simd.h>

static BsSharedTex detailPlate;

static id<MTLComputePipelineState> detail_pipeline(NSString *name, char *err, size_t cap) {
    static const char source[] = {
#embed "shaders/pathtrace_detail.metal.inc"
    };
    return bs_metal_compile_pipeline(bs_embed_msl(source, sizeof(source)), name, err, cap);
}

static id<MTLTexture> detail_backdrop(id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                      uint32_t w, uint32_t h, char *err, size_t cap) {
    static id<MTLComputePipelineState> expand;
    if (!expand) expand = detail_pipeline(@"detail_backdrop", err, cap);
    if (!expand) return nil;
    id<MTLTexture> dst = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h,
                                          MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1);
    if (!dst) {
        bs_err_set(err, cap, "Scene3D 2x backdrop allocation failed");
        return nil;
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D 2x backdrop", err, cap);
    if (!ce) return nil;
    [ce setComputePipelineState:expand];
    [ce setTexture:src atIndex:0];
    [ce setTexture:dst atIndex:1];
    return bs_metal_dispatch(ce, w, h) ? dst : nil;
}

static bool detail_resolve_region(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst,
                                  id<MTLTexture> primary, id<MTLTexture> guide,
                                  simd_uint4 offsets, uint32_t w, uint32_t h, char *err, size_t cap) {
    static id<MTLComputePipelineState> resolve;
    if (!resolve) resolve = detail_pipeline(@"detail_resolve", err, cap);
    if (!resolve) return false;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D linear 2x resolve", err, cap);
    if (!ce) return false;
    [ce setComputePipelineState:resolve];
    [ce setTexture:src atIndex:0];
    [ce setTexture:dst atIndex:1];
    [ce setTexture:primary atIndex:2];
    [ce setTexture:guide atIndex:3];
    [ce setBytes:&offsets length:sizeof(offsets) atIndex:0];
    return bs_metal_dispatch(ce, w, h);
}

static bool detail_resolve(id<MTLCommandBuffer> cb, BsSharedTex *output,
                           id<MTLTexture> primary, id<MTLTexture> guide, char *err, size_t cap) {
    uint32_t w = (uint32_t)detailPlate.tex.width / 2, h = (uint32_t)detailPlate.tex.height / 2;
    if (!bs_shared_tex_ensure(output, MTLPixelFormatRGBA16Float, w, h,
                              MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite))
        return bs_trace_err(err, cap, "Scene3D native plate allocation failed");
    return detail_resolve_region(cb, detailPlate.tex, output->tex, primary, guide,
                                 simd_make_uint4(0u, 0u, 0u, 0u), w, h, err, cap);
}
