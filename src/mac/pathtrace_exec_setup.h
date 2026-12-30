// ROI resolution and pre-trace pass encoding (irradiance probes, initial DI,
// viewer IDs) for pathtrace_exec_mac.m. Included only by pathtrace_exec_mac.m
// so src/package.blood stays untouched.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#pragma once

static BsTraceRegion resolve_trace_roi(const BsTrace *frame, uint32_t w, uint32_t h,
                                       bool temporal, bool oidn, unsigned passes,
                                       bool bilateral, bool *outCropped) {
    const BsTraceRegion full = { 0u, 0u, w, h };
    *outCropped = false;
    const uint32_t scale = frame->detail2x ? 2u : 1u;
    if (temporal || frame->viewerBatch || g_traceRegion.w == 0u || g_traceRegion.h == 0u ||
        g_traceRegion.x >= w/scale || g_traceRegion.y >= h/scale)
        return full;
    const uint32_t cx = g_traceRegion.x * scale, cy = g_traceRegion.y * scale;
    const uint32_t cw = MIN(g_traceRegion.w, (w - cx)/scale) * scale;
    const uint32_t ch = MIN(g_traceRegion.h, (h - cy)/scale) * scale;
    if (cx == 0u && cy == 0u && cw == w && ch == h) return full;
    const float *c = frame->camera;
    const bool adaptive = c[BS_CAM_ADAPTIVE_ERROR] > 0.0f && c[BS_CAM_MIN_SPP] < c[BS_CAM_SPP];
    uint32_t halo = 0u;
    if (oidn) halo = MAX(halo, 16u);
    if (passes > 0u && !oidn) {
        const uint32_t rad = frame->studioMIS ? 4u : 2u;
        const uint32_t ah = MIN(128u, rad * ((1u << MIN(passes, 6u)) - 1u));
        halo = MAX(halo, frame->coverageFilter > 0.0f ? MAX(ah, 4u) : ah);
    }
    if (frame->postHalo > 0u) halo = MAX(halo, frame->postHalo * scale);
    if (bilateral) halo = MAX(halo, 8u);
    if (adaptive && bs_trace_lanes(frame) == 4u && c[BS_CAM_HISTORY_COUNT] == 0.0f) {
        // Each non-final adapt_step 3x3 window can propagate a crop-edge decision 1 px inward.
        uint32_t ws[AdaptMaxWaves], we[AdaptMaxWaves];
        const uint32_t nw = adapt_build_waves((uint32_t)c[BS_CAM_SPP], (uint32_t)c[BS_CAM_MIN_SPP], ws, we);
        if (nw > 1u) halo += nw - 1u;
    }
    if (frame->detail2x && (halo & 1u)) ++halo;
    const uint32_t x0 = cx > halo ? cx - halo : 0u;
    const uint32_t y0 = cy > halo ? cy - halo : 0u;
    const uint32_t x1 = (uint32_t)MIN((uint64_t)w, (uint64_t)cx + cw + halo);
    const uint32_t y1 = (uint32_t)MIN((uint64_t)h, (uint64_t)cy + ch + halo);
    if (x0 == 0u && y0 == 0u && x1 == w && y1 == h) return full;
    *outCropped = true;
    return (BsTraceRegion){ x0, y0, x1 - x0, y1 - y0 };
}

// Each group is exactly one Apple SIMD group. Reuse allocation, never
// history: iteration zero does not read the preceding exposure.
static bool bake_grid(id<MTLCommandBuffer> cb, Accel tree, BsTrace *frame, char *err, size_t cap) {
    const float *c = frame->camera;
    unsigned moving = bs_traversal(frame);
    if (!probePSO[moving]) probePSO[moving] = bs_metal_compile_pipeline(bs_trace_ray_msl(moving),@"bake_probes",err,cap);
    if (!probePSO[moving]) return false;
    if (probePSO[moving].threadExecutionWidth != 32)
        return error(err,cap,"Scene3D probes require 32-wide SIMD groups");
    MTLSize size = MTLSizeMake((NSUInteger)c[BS_CAM_PROBE_W],(NSUInteger)c[BS_CAM_PROBE_H],(NSUInteger)c[BS_CAM_PROBE_D]);
    NSUInteger bytes = size.width*size.height*size.depth*8*sizeof(simd_float4);
    for (int i=0;i<2;++i) {
        if (probes[i].length < bytes)
            probes[i] = [cb.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!probes[i]) return error(err,cap,"Scene3D irradiance volume allocation failed");
    }
    for (uint32_t j=0;j<(uint32_t)c[BS_CAM_PROBE_ITERS];++j) {
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb,"Scene3D diffuse transfer",err,cap);
        if (!ce) return false;
        [ce setComputePipelineState:probePSO[moving]];
        bind_scene(cb,ce,tree,frame);
        [ce setBytes:&j length:sizeof(j) atIndex:8];
        [ce setBuffer:probes[j%2] offset:0 atIndex:11];
        [ce setBuffer:probes[1-j%2] offset:0 atIndex:12];
        [ce dispatchThreadgroups:size threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [ce endEncoding];
    }
    return true;
}

static bool initial_di(id<MTLCommandBuffer> cb, Accel tree, BsTrace *frame, bool merge,
                       bool mergeDeform, uint32_t w, uint32_t h, char *err, size_t cap) {
    if (frame->transforms && !frame->deforming) {
        tree=bs_trace_guide_tree(cb,frame,meshes,err,cap);
        if (!tree) return (err && cap && err[0]) ? false : error(err,cap,"Scene3D mid-shutter TLAS build failed");
    }
    if (frame->camera[BS_CAM_DI_CANDIDATES]>0 && (!reservoirs || reservoirs.width != w || reservoirs.height != h))
        reservoirs = bs_metal_texture(MTLPixelFormatRGBA32Float,w,h,MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,1);
    if (frame->camera[BS_CAM_DI_CANDIDATES]>0 && (!reservoirs || !ensure_tex(&diGuide,w,h)))
        return error(err,cap,"Scene3D reservoir allocation failed");
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb,"Scene3D direct candidates",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:seedDI[bs_traversal(frame)]];
    bind_scene(cb,ce,tree,frame);
    bool hasDi = frame->camera[BS_CAM_DI_CANDIDATES]>0;
    [ce setTexture:hasDi ? reservoirs : nil atIndex:7];
    [ce setTexture:hasDi ? diGuide : nil atIndex:8];
    [ce setTexture:guide atIndex:10];
    bool hasHist = merge || frame->camera[BS_CAM_HISTORY_COUNT]>0;
    if (merge) {
        // Request pinhole correspondence from seed_di only. Leave the
        // radiance kernel's spatial sample budget and pixel filter intact.
        float camera[BsCameraFloats];
        memcpy(camera,frame->camera,sizeof(camera));
        camera[BS_CAM_HISTORY_COUNT]=1;
        if (mergeDeform) camera[BS_CAM_HISTORY_EXTRA]=-1;
        [ce setBytes:camera length:sizeof(camera) atIndex:4];
    }
    [ce setTexture:hasHist ? features.localPoint : nil atIndex:9];
    [ce setTexture:hasHist ? features.endpoint : nil atIndex:11];
    [ce setTexture:hasHist ? features.signature : nil atIndex:12];
    [ce setTexture:hasHist ? features.hitDistance : nil atIndex:15];
    [ce setTexture:hasHist ? features.reference : nil atIndex:16];
    [ce setTexture:hasHist ? features.replay : nil atIndex:17];
    [ce dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [ce endEncoding];
    return true;
}

static bool encode_viewer_ids(id<MTLCommandBuffer> cb, Accel tree, const BsTrace *frame,
                              unsigned moving, uint32_t w, uint32_t h, char *err, size_t cap) {
    const uint64_t bytes = (uint64_t)w * (uint64_t)h * sizeof(uint32_t);
    if (frame->count == 0) {
        id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D viewer IDs clear", err, cap);
        if (!blit) return false;
        [blit fillBuffer:viewerIdBuf range:NSMakeRange(0, (NSUInteger)bytes) value:0xff];
        [blit endEncoding];
        return true;
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D viewer IDs", err, cap);
    if (!ce) return false;
    bs_trace_accel_wait(cb, ce);
    [ce setComputePipelineState:viewerIdsPSO[moving]];
    [ce setAccelerationStructure:tree atBufferIndex:0];
    if (tree) [ce useResource:tree usage:MTLResourceUsageRead];
    use_accels(ce, frame->burnMeshes ?: meshes);
    [ce setBuffer:frame->burnVertices ?: vertices offset:0 atIndex:1];
    [ce setBuffer:frame->groomIndices ?: indices offset:0 atIndex:2];
    [ce setBuffer:frame->objects offset:0 atIndex:3];
    [ce setBytes:frame->camera length:sizeof(frame->camera) atIndex:4];
    bs_maps_bind(ce);
    const simd_uint2 dims = simd_make_uint2(w, h);
    [ce setBytes:&dims length:sizeof(dims) atIndex:8];
    [ce setBuffer:viewerIdBuf offset:0 atIndex:10];
    return bs_metal_dispatch(ce, w, h);
}
