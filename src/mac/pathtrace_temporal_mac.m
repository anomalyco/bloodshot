// Temporal window execution for MetalRT: mid-shutter guide TLAS, symmetric
// pre-denoise merge windows, and causal raw-history warmup. All entry points
// run under bs_cv_mu and delegate single exposures to pathtrace_exec_mac.m.
#import "pathtrace_internal.h"
#import "pathtrace_oidn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

// Intersection queries enumerate ties only on static acceleration structures.
// Pinhole visibility uses the same mid-shutter affine poses as reprojection;
// stochastic transport still traverses the motion tree at each sample time.
BsAccel bs_trace_guide_tree(id<MTLCommandBuffer> cb, const BsTrace *frame, NSArray<BsAccel> *meshes,
                            char *err, size_t cap) {
    NSArray<BsAccel> *instanced = frame->burnMeshes ?: meshes;
    const NSUInteger instCount = instanced.count ? frame->count : 0u;
    id<MTLBuffer> buf = bs_trace_shared(NULL, (instCount ? instCount : 1u) * sizeof(MTLAccelerationStructureInstanceDescriptor));
    if (!buf) { if (err && cap) bs_err_set(err, cap, "Scene3D mid-shutter TLAS allocation failed"); return nil; }
    if (!instCount) memset(buf.contents, 0, sizeof(MTLAccelerationStructureInstanceDescriptor));
    MTLAccelerationStructureInstanceDescriptor *out = buf.contents;
    const MTLAccelerationStructureMotionInstanceDescriptor *src = frame->descriptors.contents;
    const BsObject *objects = frame->objects.contents;
    for (NSUInteger i = 0; i < instCount; ++i) {
        out[i] = (MTLAccelerationStructureInstanceDescriptor){
            .options = src[i].options,
            .mask = src[i].mask,
            .accelerationStructureIndex = src[i].accelerationStructureIndex,
        };
        BsPose pose = bs_midpose(objects + i);
        for (int j = 0; j < 4; ++j)
            memcpy(&out[i].transformationMatrix.columns[j], &pose.columns[j], 3 * sizeof(float));
    }
    MTLInstanceAccelerationStructureDescriptor *desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    desc.instancedAccelerationStructures = instanced;
    desc.instanceCount = instCount;
    desc.instanceDescriptorBuffer = buf;
    desc.usage = MTLAccelerationStructureUsagePreferFastBuild;
    return bs_trace_build(cb, desc, err, cap);
}

bool bs_trace_render_merge(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate,
                           BsFeatures *features, uint32_t w, uint32_t h, char *err, size_t cap) {
    if (frame->matExt.maxMediumId > frame->mediums.count)
        return bs_trace_err(err, cap, "Scene3D MatExt medium_id out of range");
    if (!bs_trace_oidn_enabled() && frame->camera[BS_CAM_DENOISE_PASSES] > 0)
        return bs_trace_err(err, cap, "Scene3D temporal merge needs BLOODSHOT_DENOISE=oidn or zero spatial passes");
    BsMergePlan plan = {0};
    if (!bs_history_setup(features, w, h, frame, err, cap) ||
        !bs_merge_plan(&plan, frame, features, w, h, err, cap))
        return false;
    NSUInteger n = BsCameraFloats + frame->count * BsInstanceFloats;
    // On a sequential run the only missing raw plate is normally the
    // leading edge. Resolve in its command buffer, avoiding a CPU fence
    // and a second TLAS build for a centre that's already in the cache.
    // Post effects and AOV exports require the actual centre's resources.
    uint32_t output = plan.window.center;
    const float *c = frame->camera;
    bool simple = !(frame->detail2x && frame->primary) && !getenv("BLOODSHOT_AOV_DIR") &&
                  frame->reveal.mode == BsRevealOff &&
                  !c[BS_CAM_PHOTONS] && !c[BS_CAM_AIR_SIGMA_S] && !c[BS_CAM_AIR_SIGMA_A];
    if (simple && plan.hit[output]) {
        // bs_history_compatible already matched the post and denoise settings.
        for (uint32_t i = 0; i < plan.window.count; ++i)
            if (!plan.hit[i]) output = i;
    }
    unsigned misses = 0;
    uint32_t installed = plan.window.center;
    for (uint32_t step = 0; step <= plan.window.count; ++step) {
        bool warm = step < plan.window.count;
        uint32_t i = warm ? step : output;
        if (warm && (i == output || plan.hit[i])) continue;
        @autoreleasepool {
            if (frame->mergePatches && installed != i && (!plan.hit[i] || !simple)) {
                if (!bs_trace_apply_merge_patch(&plan.patch[i], frame->mergeRest, err, cap)) return false;
                installed = i;
            }
            BsTrace raw = {0}, *exposure = frame;
            if (i != plan.window.center) {
                if (!bs_trace_exposure(&raw, plan.packet[i], n, err, cap)) return false;
                raw.control = frame->control;
                raw.detail2x = frame->detail2x;
                // Every packed neighbour was verified to share the centre's
                // MatExt and Medium3D side tables; attach them and fold their
                // material fingerprints into raw.objects so labels match.
                bs_trace_side_tables_share(&raw, frame);
                exposure = &raw;
            }
            plan.index = i;
            id<MTLCommandBuffer> commands = warm ? [bs_metal_queue() commandBuffer] : cb;
            if (!commands) return bs_trace_err(err, cap, "Scene3D merge command buffer unavailable");
            if (!bs_trace_render_exposure(commands, exposure, plate, nil, warm, &plan, w, h, err, cap))
                return false;
            if (!plan.hit[i]) {
                if (warm || !getenv("BLOODSHOT_AOV_DIR")) bs_merge_accept(&plan);
                ++misses;
            }
        }
    }
    if (getenv("BLOODSHOT_GPU_INFO"))
        fprintf(stderr, "trace: merge f%u %u raw, %u traced%s\n",
                (unsigned)frame->camera[BS_CAM_SAMPLE_TICK], plan.window.count, misses,
                plan.hasDeform ? " (deform)" : "");
    return true;
}

bool bs_trace_render_history(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate,
                             uint32_t w, uint32_t h, char *err, size_t cap) {
    const float *p = frame->window.bytes;
    NSUInteger n = BsCameraFloats + frame->count * BsInstanceFloats;
    NSUInteger hits = 0;
    for (NSUInteger age = (NSUInteger)frame->camera[BS_CAM_HISTORY_EXTRA]; age > 0; --age) {
        const float *prior = p + age * n;
        if (bs_history_has(prior, n)) { ++hits; continue; }
        @autoreleasepool {
            BsTrace prev = {0};
            if (!bs_trace_exposure(&prev, prior, n, err, cap)) return false;
            prev.control = frame->control;
            prev.detail2x = frame->detail2x;
            id<MTLCommandBuffer> warm = [bs_metal_queue() commandBuffer];
            if (!warm) return bs_trace_err(err, cap, "Scene3D history command buffer unavailable");
            if (!bs_trace_render_exposure(warm, &prev, plate, nil, true, NULL, w, h, err, cap))
                return false;
            bs_history_accept(prior, n);
        }
    }
    if (!bs_trace_render_exposure(cb, frame, plate, nil, false, NULL, w, h, err, cap)) return false;
    bs_history_accept(p, n);
    if (getenv("BLOODSHOT_GPU_INFO"))
        fprintf(stderr, "trace: temporal f%u %u prior, %lu/%u hits\n",
                (unsigned)p[BS_CAM_SAMPLE_TICK], (unsigned)frame->camera[BS_CAM_HISTORY_EXTRA],
                (unsigned long)hits, 1 + (unsigned)frame->camera[BS_CAM_HISTORY_EXTRA]);
    return true;
}

#pragma GCC visibility pop
