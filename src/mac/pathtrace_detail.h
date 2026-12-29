// Offline Scene3D supersampling. Only the trace and its reconstruction see
// this grid. Encode the box on the final plate buffer, before its existing fence.
#pragma once
#import "pathtrace_internal.h"
#import <simd/simd.h>

static BsSharedTex detailPlate;
// Reused across exposures under bs_cv_mu; every bs_trace_render_exposure waits
// on its command buffer in finish_plate before returning.
static id<MTLTexture> detailBackdrop, detailPrimary;

static void detail_release(void) {
    if (detailPlate.buf || detailPlate.tex) detailPlate = (BsSharedTex){0};
    detailBackdrop = nil;
    detailPrimary = nil;
}

static bool detail_tex_matches(id<MTLTexture> tex, id<MTLDevice> dev, MTLPixelFormat fmt,
                               uint32_t w, uint32_t h, MTLTextureUsage usage) {
    return tex && tex.device == dev && tex.width == w && tex.height == h &&
           tex.pixelFormat == fmt && tex.storageMode == MTLStorageModePrivate &&
           tex.usage == usage;
}

static id<MTLTexture> detail_ensure_tex(id<MTLTexture> __strong *slot, id<MTLDevice> dev,
                                        MTLPixelFormat fmt, uint32_t w, uint32_t h,
                                        MTLTextureUsage usage) {
    if (detail_tex_matches(*slot, dev, fmt, w, h, usage)) return *slot;
    // Drop the previous texture before allocating (with no local strong ref) so
    // resizes never peak at old + new.
    *slot = nil;
    if (!dev || !w || !h) return nil;
    id<MTLTexture> tex = nil;
    if (dev == bs_metal_device()) {
        tex = bs_metal_texture(fmt, w, h, usage, 1);
    } else {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
        td.usage = usage;
        td.storageMode = MTLStorageModePrivate;
        tex = [dev newTextureWithDescriptor:td];
    }
    *slot = tex;
    return tex;
}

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
    const MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> dst = detail_ensure_tex(&detailBackdrop, cb.device, MTLPixelFormatRGBA16Float,
                                           w, h, usage);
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

// Keep cached 2x textures across warm temporal/merge neighbour exposures (which
// pass neither backdrop nor primary) so the centre exposure reuses them.
static bool detail_prepare(id<MTLCommandBuffer> cb, BsTrace *frame, id<MTLTexture> __strong *backdrop,
                           bool wantPrimary, bool warm, uint32_t w, uint32_t h, char *err, size_t cap) {
    const MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    // Release a stale primary before allocating a resized backdrop so both old
    // 2x textures are freed prior to any new allocation.
    if (!detail_tex_matches(detailPrimary, cb.device, MTLPixelFormatRG32Float, w, h, usage) &&
        (wantPrimary || !warm))
        detailPrimary = nil;
    if (*backdrop) {
        *backdrop = detail_backdrop(cb, *backdrop, w, h, err, cap);
        if (!*backdrop) {
            if (!detailBackdrop) detailPrimary = nil;
            return false;
        }
    } else if (!warm) {
        detailBackdrop = nil;
    }
    if (wantPrimary) {
        frame->primary = detail_ensure_tex(&detailPrimary, cb.device, MTLPixelFormatRG32Float,
                                           w, h, usage);
        if (!frame->primary) {
            detailBackdrop = nil;
            return bs_trace_err(err, cap, "Scene3D 2x primary allocation failed");
        }
    } else if (!warm) {
        detailPrimary = nil;
    }
    return true;
}

// Zero the reused 2x RG32Float primary texture from the just-zeroed RGBA16Float
// plate buffer (both are 8 bytes/pixel) so cropped traces cannot leak prior rays.
static void detail_clear_primary(id<MTLBlitCommandEncoder> clr, const BsSharedTex *plate,
                                 id<MTLTexture> primary, uint32_t w, uint32_t h) {
    [clr copyFromBuffer:plate->buf sourceOffset:0 sourceBytesPerRow:plate->bpr
     sourceBytesPerImage:0 sourceSize:MTLSizeMake(w, h, 1)
               toTexture:primary destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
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
