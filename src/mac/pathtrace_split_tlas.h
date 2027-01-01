// Included once from pathtrace_exec_mac.m. Builds the exposure TLAS, and when
// a rigid-motion surface exposure mixes static and moving instances without
// alpha masks or coplanar ties, splits them into a non-motion UserID TLAS and
// a compact motion TLAS so rays skip instance_motion traversal on static
// geometry while preserving original frame->objects indices via userID.
#pragma once

static bool build_split_tlas(id<MTLCommandBuffer> cb, BsTrace *frame, NSArray<Accel> *instanced,
                             char *err, size_t cap) {
    const NSUInteger n = frame->count;
    const MTLAccelerationStructureMotionInstanceDescriptor *src = frame->descriptors.contents;
    const MTLPackedFloat4x3 *keys = frame->transforms.contents;
    NSUInteger nStatic = 0, nMoving = 0;
    for (NSUInteger i = 0; i < n; ++i) {
        if (src[i].mask == 0u) continue;
        if (src[i].motionTransformsCount == 1u) ++nStatic;
        else ++nMoving;
    }
    if (nStatic == 0u || nMoving == 0u) return true;

    id<MTLDevice> dev = cb.device;
    id<MTLBuffer> sBuf = [dev newBufferWithLength:nStatic * sizeof(MTLAccelerationStructureUserIDInstanceDescriptor)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> mBuf = [dev newBufferWithLength:nMoving * sizeof(MTLAccelerationStructureMotionInstanceDescriptor)
                                          options:MTLResourceStorageModeShared];
    if (!sBuf || !mBuf) return error(err, cap, "Scene3D split TLAS allocation failed");

    MTLAccelerationStructureUserIDInstanceDescriptor *sd = sBuf.contents;
    MTLAccelerationStructureMotionInstanceDescriptor *md = mBuf.contents;
    NSUInteger si = 0, mi = 0;
    for (NSUInteger i = 0; i < n; ++i) {
        const MTLAccelerationStructureMotionInstanceDescriptor d = src[i];
        if (d.mask == 0u) continue;
        if (d.motionTransformsCount == 1u) {
            sd[si++] = (MTLAccelerationStructureUserIDInstanceDescriptor){
                .transformationMatrix = keys[d.motionTransformsStartIndex],
                .options = d.options,
                .mask = d.mask,
                .intersectionFunctionTableOffset = d.intersectionFunctionTableOffset,
                .accelerationStructureIndex = d.accelerationStructureIndex,
                .userID = (uint32_t)i,
            };
        } else {
            MTLAccelerationStructureMotionInstanceDescriptor copy = d;
            copy.userID = (uint32_t)i;
            md[mi++] = copy;
        }
    }

    MTLInstanceAccelerationStructureDescriptor *sDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    sDesc.instancedAccelerationStructures = instanced;
    sDesc.instanceCount = nStatic;
    sDesc.instanceDescriptorBuffer = sBuf;
    sDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    sDesc.instanceDescriptorStride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
    sDesc.usage = MTLAccelerationStructureUsagePreferFastBuild;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *))
        sDesc.usage = MTLAccelerationStructureUsagePreferFastIntersection;
#endif
    Accel sTree = bs_trace_build(cb, sDesc, err, cap);
    if (!sTree) return (err && cap && err[0]) ? false : error(err, cap, "Scene3D static TLAS build failed");

    MTLInstanceAccelerationStructureDescriptor *mDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    mDesc.instancedAccelerationStructures = instanced;
    mDesc.instanceCount = nMoving;
    mDesc.instanceDescriptorBuffer = mBuf;
    mDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
    mDesc.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
    mDesc.motionTransformBuffer = frame->transforms;
    mDesc.motionTransformCount = frame->transforms.length / sizeof(MTLPackedFloat4x3);
    mDesc.usage = MTLAccelerationStructureUsagePreferFastBuild;
    Accel mTree = bs_trace_build(cb, mDesc, err, cap);
    if (!mTree) return (err && cap && err[0]) ? false : error(err, cap, "Scene3D moving TLAS build failed");

    frame->staticTree = sTree;
    frame->movingTree = mTree;
    return true;
}

static Accel build_exposure_tlas(id<MTLCommandBuffer> cb, BsTrace *frame, bool staticTree,
                                 bool wantSplit, bool needUnified, char *err, size_t cap) {
    NSArray<Accel> *instanced = frame->burnMeshes ?: meshes;
    const NSUInteger instCount = instanced.count ? frame->count : 0u;
    if (instCount && wantSplit && !build_split_tlas(cb, frame, instanced, err, cap)) return nil;
    if (frame->staticTree && !needUnified) return frame->movingTree;
    MTLInstanceAccelerationStructureDescriptor *desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    desc.instancedAccelerationStructures = instanced;
    desc.instanceCount = instCount;
    desc.instanceDescriptorBuffer = frame->descriptors;
    if (frame->transforms) {
        desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        desc.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
        desc.motionTransformBuffer = frame->transforms;
        desc.motionTransformCount = frame->transforms.length / sizeof(MTLPackedFloat4x3);
    }
    desc.usage = MTLAccelerationStructureUsagePreferFastBuild;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (staticTree) if (@available(macOS 26.0, *))
        desc.usage = MTLAccelerationStructureUsagePreferFastIntersection;
#else
    (void)staticTree;
#endif
    Accel tree = bs_trace_build(cb, desc, err, cap);
    if (!tree && !(err && cap && err[0])) (void)error(err, cap, "Scene3D TLAS build failed");
    return tree;
}
