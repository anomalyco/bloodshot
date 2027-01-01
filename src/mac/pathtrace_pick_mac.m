// Single-pixel MetalRT probe for `--pick x,y`: builds/reuses the scene TLAS and
// dispatches one thread of `pick_pixel` to report exact hit, reflection ray, and
// per-light attribution without rendering a full frame.
#import "canvas_internal.h"
#import "pathtrace_internal.h"
#include <pthread.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static id<MTLDevice> g_pickDev;
static id<MTLComputePipelineState> g_pickPSO[BsTraversalCount];

static void pick_use_accels(id<MTLComputeCommandEncoder> ce, NSArray<BsAccel> *list) {
    const NSUInteger n = list.count;
    id<MTLResource> __unsafe_unretained buf[256];
    for (NSUInteger off = 0; off < n; off += 256u) {
        const NSUInteger chunk = MIN(n - off, (NSUInteger)256u);
        [list getObjects:(id __unsafe_unretained *)buf range:NSMakeRange(off, chunk)];
        [ce useResources:buf count:chunk usage:MTLResourceUsageRead];
    }
}

bool bs_trace_pick(BsTrace *frame, uint32_t w, uint32_t h, uint32_t px, uint32_t py,
                   float *out, uint64_t outLen, char *err, size_t cap) {
    const uint64_t need = (uint64_t)BsPickHeaderFloats + (uint64_t)BsPickMaxLights * BsPickLightFloats;
    if (!frame || !out || outLen < need || !w || !h || px >= w || py >= h)
        return bs_trace_err(err, cap, "invalid Scene3D pick bounds or output buffer");
    memset(out, 0, (size_t)need * sizeof(float));
    if (frame->count == 0) return true;

    id<MTLDevice> dev = bs_metal_device();
    id<MTLCommandQueue> queue = bs_metal_queue();
    if (!dev || !queue) return bs_trace_err(err, cap, "Metal device unavailable for --pick");

    const unsigned moving = bs_traversal(frame);
    if (g_pickDev != dev) {
        g_pickDev = dev;
        for (unsigned i = 0; i < BsTraversalCount; ++i)
            g_pickPSO[i] = nil;
    }
    if (!g_pickPSO[moving]) {
        g_pickPSO[moving] = bs_metal_compile_pipeline(bs_trace_pick_msl(moving), @"pick_pixel", err, cap);
        if (!g_pickPSO[moving]) return false;
    }

    BsTraceBank bank = bs_trace_bank();
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (!cb) return bs_trace_err(err, cap, "Scene3D pick command buffer unavailable");
    if (!bs_trace_distill(frame, bank.vertices, bank.indices, err, cap) ||
        !bs_fire_canopy(cb, frame, bank.indices, bank.meshes, bank.vertices.length / 32u, err, cap) ||
        !bs_groom_expand(cb, frame, bank.vertices, bank.indices, bank.meshes, err, cap))
        return false;

    NSArray<BsAccel> *instanced = frame->burnMeshes ?: bank.meshes;
    if (instanced.count == 0) return true;
    MTLInstanceAccelerationStructureDescriptor *desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    desc.instancedAccelerationStructures = instanced;
    desc.instanceCount = frame->count;
    desc.instanceDescriptorBuffer = frame->descriptors;
    if (frame->transforms) {
        desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        desc.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
        desc.motionTransformBuffer = frame->transforms;
        desc.motionTransformCount = frame->transforms.length / sizeof(MTLPackedFloat4x3);
    }
    desc.usage = MTLAccelerationStructureUsagePreferFastBuild;
    BsAccel tree = bs_trace_build(cb, desc, err, cap);
    if (!tree) return (err && cap && err[0]) ? false : bs_trace_err(err, cap, "Scene3D pick TLAS build failed");

    const NSUInteger outBytes = (NSUInteger)(need * sizeof(float));
    id<MTLBuffer> outBuf = [dev newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
    if (!outBuf) return bs_trace_err(err, cap, "Scene3D pick output buffer allocation failed");
    memset(outBuf.contents, 0, outBytes);

    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D pick pixel", err, cap);
    if (!ce) return false;
    bs_trace_accel_wait(cb, ce);
    [ce setComputePipelineState:g_pickPSO[moving]];
    [ce setAccelerationStructure:tree atBufferIndex:0];
    if (tree) [ce useResource:tree usage:MTLResourceUsageRead];
    pick_use_accels(ce, frame->burnMeshes ?: bank.meshes);
    [ce setBuffer:frame->burnVertices ?: bank.vertices offset:0 atIndex:1];
    [ce setBuffer:frame->groomIndices ?: bank.indices offset:0 atIndex:2];
    [ce setBuffer:frame->objects offset:0 atIndex:3];
    [ce setBytes:frame->camera length:sizeof(frame->camera) atIndex:4];
    bs_maps_set_mat_ext(frame->matExt.buf);
    bs_maps_set_mediums(nil);
    bs_maps_set_light_tree(frame->lightTree);
    bs_maps_clear_plumes();
    bs_maps_bind(ce);
    const simd_uint4 req = simd_make_uint4(px, py, w, h);
    [ce setBytes:&req length:sizeof(req) atIndex:8];
    [ce setBuffer:frame->distribution offset:0 atIndex:9];
    [ce setBuffer:outBuf offset:0 atIndex:10];
    [ce setTexture:frame->environment atIndex:6];
    [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [ce endEncoding];

    if (!bs_metal_finish(cb, "Scene3D pick pixel", err, cap)) return false;
    memcpy(out, outBuf.contents, outBytes);
    return true;
}

BLOODSHOT_EXPORT uint64_t bloodshot_pathtrace_pick(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, uint32_t patch_mesh, const float *patch_tail, uint64_t patch_len,
    const uint32_t *mat_exts, uint64_t nme, const uint32_t *ext_of_draw, uint64_t neod,
    uint32_t w, uint32_t h, uint32_t px, uint32_t py, float *out, uint64_t out_len) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        bs_cv_err[0] = '\0';
        const bool slicesOk = (!nv || v) && (!ni || i) && (!ns || s) && (!nm || maps) &&
                              (!np || p) && (!patch_len || patch_tail) &&
                              (!nme || mat_exts) && (!neod || ext_of_draw);
        if (!slicesOk) {
            bs_cv_fail("invalid Scene3D pick slice");
        } else {
            BsTrace frame = {0};
            BsVertexPatch pose = { .data = patch_tail, .length = patch_len, .mesh = patch_mesh };
            const BsVertexPatch *posePtr = patch_len > 0 ? &pose : NULL;
            if (bs_trace_prepare(&frame, v, nv, i, ni, s, ns, maps, nm, p, np, posePtr,
                                 bs_cv_err, sizeof(bs_cv_err)) &&
                bs_trace_mat_ext_parse(mat_exts, nme, ext_of_draw, neod, &frame,
                                       bs_cv_err, sizeof(bs_cv_err))) {
                ok = bs_trace_pick(&frame, w, h, px, py, out, out_len, bs_cv_err, sizeof(bs_cv_err));
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

#pragma GCC visibility pop
