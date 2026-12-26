// Native shutter draws and oversized project layers rasterize before effects,
// matte routing and LayerComp. Use the UI shaders verbatim, including their
// edge rules, dithering and premultiplied sRGB blending.
#import "canvas_internal.h"
#import "../vendor/ui/mac/ui_types.h"
#import "../vendor/ui/mac/shaders_msl.h"

#pragma GCC visibility push(hidden)

// Match GPU_MAX_TRIS and PROJECT_MAX_TRIS.
enum { BS_UI_TRIS = 4096, BS_PROJECT_TRIS = 32768 };

bool bs_mesh_upload(BsLayerMesh *mesh, const TriInst *tris, uint64_t count, float scale, char *err, size_t cap) {
    if (!tris || count <= BS_UI_TRIS || count > BS_PROJECT_TRIS || scale != 1.0f) {
        bs_err_set(err, cap, "oversized project mesh requires 4097..32768 triangles on a 1x canvas");
        return false;
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (tris[i].meta[0] != UINT32_MAX || (tris[i].meta[1] & BS_UI_OVERLAY)) {
            bs_err_set(err, cap, "oversized project mesh cannot contain clipped or overlay triangles");
            return false;
        }
    }
    // The 1x offscreen flush waits for completion. One grow-only upload (at most
    // 2 MiB) can serve successive layers; never retain the borrowed Blood slice.
    const size_t bytes = count * sizeof(TriInst);
    if (!bs_shared_buf_ensure(&mesh->buffer, bytes)) {
        bs_err_set(err, cap, "failed allocating the oversized project triangle buffer");
        return false;
    }
    memcpy(mesh->buffer.contents, tris, bytes);
    mesh->count = (uint32_t)count;
    return true;
}

static id<MTLRenderPipelineState> raster_pipeline(id<MTLDevice> device, bool quad, char *err, size_t cap) {
    MTLCompileOptions *opts = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *error = nil;
    NSString *source = [NSString stringWithUTF8String:ui_shaders_msl];
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:opts error:&error];
    if (!lib) {
        bs_err_set_ns(err, cap, "failed compiling UI raster shaders", error);
        return nil;
    }
    MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:quad ? @"quad_vs" : @"tri_vs"];
    desc.fragmentFunction = [lib newFunctionWithName:quad ? @"quad_fs" : @"tri_fs"];
    if (!desc.vertexFunction || !desc.fragmentFunction) {
        bs_err_set(err, cap, "missing UI raster shader entry points");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *a = desc.colorAttachments[0];
    a.pixelFormat = bs_canvas_format(BS_CANVAS_RASTER);
    a.blendingEnabled = YES;
    a.rgbBlendOperation = a.alphaBlendOperation = MTLBlendOperationAdd;
    a.sourceRGBBlendFactor = a.sourceAlphaBlendFactor = MTLBlendFactorOne;
    // quad_fs returns a separate coverage mask in its second output.
    a.destinationRGBBlendFactor = a.destinationAlphaBlendFactor =
        quad ? MTLBlendFactorOneMinusSource1Alpha : MTLBlendFactorOneMinusSourceAlpha;
    id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pso) bs_err_set_ns(err, cap, "failed creating UI raster pipeline", error);
    return pso;
}

// Bind both stages afresh, including when an inline quad draw precedes a buffer
// of triangles. No offset updates against a previous set*Bytes binding.
static void draw_triangles(id<MTLRenderCommandEncoder> enc, id<MTLRenderPipelineState> tri,
                           id<MTLBuffer> upload, const TriInst *data, uint64_t count) {
    const ClipRect unused_clip = {0}; // tri_fs binding 2; all instances use NO_CLIP
    [enc setRenderPipelineState:tri];
    if (upload) {
        [enc setVertexBuffer:upload offset:0 atIndex:0];
        [enc setFragmentBuffer:upload offset:0 atIndex:0];
    } else {
        [enc setVertexBytes:data length:count * sizeof(*data) atIndex:0];
        [enc setFragmentBytes:data length:count * sizeof(*data) atIndex:0];
    }
    [enc setFragmentBytes:&unused_clip length:sizeof(unused_clip) atIndex:2];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:count];
}

bool bs_batch_raster(id<MTLCommandBuffer> cb, id<MTLTexture> target,
                     const QuadInst *quads, uint64_t nq, const TriInst *tris, uint64_t nt,
                     char *err, size_t cap) {
    // Serialized by the canvas lock on the shared Metal device.
    static id<MTLRenderPipelineState> quad, tri;
    if (nq && !quad) quad = raster_pipeline(target.device, true, err, cap);
    if (nt && !tri) tri = raster_pipeline(target.device, false, err, cap);
    if ((nq && !quad) || (nt && !tri)) return false;

    // The command buffer retains this copy. Never borrow the UI ring, the
    // grow-only mesh upload or the caller's storage across a deferred submit.
    id<MTLBuffer> upload = nil;
    const size_t len = nt * sizeof(*tris);
    if (len > BS_SH_INLINE_BYTES) {
        upload = [target.device newBufferWithBytes:tris length:len options:MTLResourceStorageModeShared];
        if (!upload) {
            bs_err_set(err, cap, "allocating shutter triangle upload");
            return false;
        }
    }
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    if (!enc) {
        bs_err_set(err, cap, "creating shutter raster encoder");
        return false;
    }
    if (nq || nt) {
        const FrameUniforms u = { { (float)target.width, (float)target.height }, 1.0f, 0 };
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u.viewport_pt length:sizeof(u.viewport_pt) atIndex:4];
        if (nq) {
            const ClipRect unused_clip = {0}; // quad_fs binding 2; cv_batchable rejects UI_FLAG_CLIP_INDEX
            [enc setRenderPipelineState:quad];
            [enc setVertexBytes:quads length:nq * sizeof(*quads) atIndex:0];
            [enc setFragmentBytes:quads length:nq * sizeof(*quads) atIndex:0];
            [enc setFragmentBytes:&unused_clip length:sizeof(unused_clip) atIndex:2];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:nq];
        }
        if (nt) draw_triangles(enc, tri, upload, tris, nt);
    }
    [enc endEncoding];
    return true;
}

bool bs_mesh_encode(BsLayerMesh *mesh, id<MTLCommandBuffer> cb, id<MTLTexture> target, char *err, size_t cap) {
    if (target.pixelFormat != bs_canvas_format(BS_CANVAS_UI) || target.sampleCount != 1 ||
        target.device != mesh->buffer.device) {
        bs_err_set(err, cap, "unexpected oversized project triangle target");
        return false;
    }
    if (!mesh->pipeline) mesh->pipeline = raster_pipeline(target.device, false, err, cap);
    if (!mesh->pipeline) return false;

    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    if (!enc) {
        bs_err_set(err, cap, "failed creating the oversized project triangle encoder");
        return false;
    }
    const FrameUniforms u = { { (float)target.width, (float)target.height }, 1.0f, 0 };
    [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
    [enc setFragmentBytes:&u.viewport_pt length:sizeof(u.viewport_pt) atIndex:4];
    draw_triangles(enc, mesh->pipeline, mesh->buffer, NULL, mesh->count);
    [enc endEncoding];
    mesh->draw = cb;
    return true;
}

// The UI's offscreen wait can time out and its return value is just elapsed time.
// Check this draw before reusing the shared upload, including on an aborted frame.
bool bs_mesh_complete(BsLayerMesh *mesh, char *err, size_t cap) {
    id<MTLCommandBuffer> draw = mesh->draw;
    mesh->draw = nil;
    if (draw && (draw.status == MTLCommandBufferStatusCommitted || draw.status == MTLCommandBufferStatusScheduled)) {
        [draw waitUntilCompleted];
    }
    if (draw && draw.status == MTLCommandBufferStatusCompleted) return true;
    if (!err[0]) bs_err_set_ns(err, cap, "oversized project triangle submission did not complete", draw.error);
    return false;
}
