// MetalRT sphere cloud MSL loading, resident BLAS/table caches, AABB build,
// and compute-encoder binding (paired with pathtrace_spheres_mac.m).
#import "pathtrace_spheres_internal.h"
#include <stdint.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static void split_spheres_msl(NSString * __strong *coreOut,
                              NSString * __strong *surfOut,
                              NSString * __strong *genOut) {
    static NSString *s_core, *s_surf, *s_gen;
    if (!s_core) {
        static const char bytes[] = {
#embed "shaders/pathtrace_spheres.metal.inc"
        };
        NSString *all = bs_embed_msl(bytes, sizeof(bytes));
        NSArray<NSString *> *p1 = [all componentsSeparatedByString:@"// --- SURFACE ---"];
        NSCAssert(p1.count == 2, @"Expected // --- SURFACE --- marker in pathtrace_spheres.metal.inc");
        NSArray<NSString *> *p2 = [p1[1] componentsSeparatedByString:@"// --- GEN_AABB ---"];
        NSCAssert(p2.count == 2, @"Expected // --- GEN_AABB --- marker in pathtrace_spheres.metal.inc");
        s_core = p1[0];
        s_surf = p2[0];
        s_gen = [@[bs_trace_finite_msl(), p2[1]] componentsJoinedByString:@"\n"];
    }
    if (coreOut) *coreOut = s_core;
    if (surfOut) *surfOut = s_surf;
    if (genOut) *genOut = s_gen;
}

NSString *bs_trace_spheres_msl(void) {
    NSString *s = nil;
    split_spheres_msl(&s, NULL, NULL);
    return s;
}

NSString *bs_trace_spheres_surface_msl(void) {
    NSString *s = nil;
    split_spheres_msl(NULL, &s, NULL);
    return s;
}

// Resident single-entry BLAS cache (byte-compared, never address-compared) and
// reusable scratch/world/AABB buffers, protected by bs_cv_mu.
typedef struct {
    id<MTLDevice> dev;
    id<MTLComputePipelineState> genAabbPSO;
    id<MTLBuffer> raw, world, aabb;
    BsAccel blas;
    NSData *xforms;
    NSUInteger count;
    bool hasExt, hasRot;
} BsSphereBlasCache;

typedef struct {
    id<MTLBuffer> comb;
    NSUInteger combBase;
    uint32_t combClouds;
    NSData *combObjData;
    id<MTLBuffer> combMatExt;
    id<MTLBuffer> cloudsBuf;
    NSUInteger cloudsBase;
    uint32_t cloudsCount;
    NSData *cloudsData;
    id<MTLBuffer> hdrBuf;
    BsSphereHeader hdr;
} BsSpherePrepCache;

static BsSphereBlasCache g_sphere_blas;
static BsSpherePrepCache g_sphere_prep;

void bs_spheres_invalidate_build(void) {
    g_sphere_prep = (BsSpherePrepCache){0};
    g_sphere_blas.blas = nil;
    g_sphere_blas.xforms = nil;
    g_sphere_blas.count = 0;
}

bool bs_trace_spheres_prepare(id<MTLCommandBuffer> cb, BsTrace *frame, char *err, size_t cap) {
    if (!frame || frame->spheres.totalCount == 0u) return true;
    id<MTLDevice> dev = cb.device;
    if (!dev.supportsRaytracing)
        return sp_err(err, cap, "SphereCloud3D requires a Metal device with ray tracing");
    if (g_sphere_blas.dev != dev) {
        g_sphere_blas = (BsSphereBlasCache){ .dev = dev };
        g_sphere_prep = (BsSpherePrepCache){0};
        bs_spheres_clear_parse_if_other_dev(dev);
    }

    const uint32_t total = frame->spheres.totalCount;
    const uint32_t cloudCount = frame->spheres.cloudCount;
    const bool hasExt = frame->spheres.hasExt, hasRot = frame->spheres.hasRot;
    const NSUInteger rawBytes = (NSUInteger)total * (16u + (hasExt ? 32u : 0u) + (hasRot ? 16u : 0u));

    // 1. Build or reuse combined objects buffer: [0..frame->count-1] triangles/lights,
    //    [frame->count..frame->count+cloudCount-1] sphere cloud materials.
    const NSUInteger baseObjs = frame->count;
    const NSUInteger baseBytes = baseObjs * sizeof(BsObject);
    const NSUInteger combBytes = (baseObjs + cloudCount) * sizeof(BsObject);
    const bool combMetaSame = g_sphere_prep.comb && g_sphere_prep.combBase == baseObjs &&
        g_sphere_prep.combClouds == cloudCount && g_sphere_prep.combMatExt == frame->matExt.buf &&
        g_sphere_prep.combObjData &&
        (g_sphere_prep.combObjData == frame->spheres.objectsData ||
         [g_sphere_prep.combObjData isEqualToData:frame->spheres.objectsData]);
    const bool combHit = combMetaSame &&
        (baseObjs == 0u ||
         (frame->objects && frame->objects.length >= baseBytes &&
          memcmp(g_sphere_prep.comb.contents, frame->objects.contents, baseBytes) == 0));
    if (combHit) {
        frame->spheres.combinedObjects = g_sphere_prep.comb;
    } else {
        id<MTLBuffer> comb = bs_trace_shared(NULL, combBytes);
        if (!comb) return sp_err(err, cap, "SphereCloud3D object table allocation failed");
        if (baseObjs > 0u) memcpy(comb.contents, frame->objects.contents, baseBytes);
        BsObject *dstObjs = (BsObject *)comb.contents + baseObjs;
        memcpy(dstObjs, frame->spheres.objectsData.bytes, (size_t)cloudCount * sizeof(BsObject));
        const uint32_t *meTbl = (frame->matExt.buf && frame->matExt.extCount > 0u)
            ? (const uint32_t *)frame->matExt.buf.contents : NULL;
        const uint32_t meDraws = meTbl ? meTbl[0] : 0u, meCount = meTbl ? meTbl[1] : 0u;
        const BsMatExt *meRecs = meTbl ? (const BsMatExt *)(meTbl + meTbl[2]) : NULL;
        for (uint32_t c = 0; c < cloudCount; ++c) {
            const uint32_t ord = (uint32_t)(baseObjs + c);
            dstObjs[c].label.x = ord;
            if (meTbl && ord < meDraws) {
                const uint32_t extId = meTbl[BS_MAT_EXT_HEADER_WORDS + ord];
                if (extId > 0u && extId <= meCount)
                    dstObjs[c].label.y = bs_material_id_ext((const float *)&dstObjs[c], extId, &meRecs[extId - 1u]);
            }
        }
        g_sphere_prep.comb = comb;
        g_sphere_prep.combBase = baseObjs;
        g_sphere_prep.combClouds = cloudCount;
        g_sphere_prep.combObjData = frame->spheres.objectsData;
        g_sphere_prep.combMatExt = frame->matExt.buf;
        frame->spheres.combinedObjects = comb;
    }

    // 2. Upload or reuse cloud descriptors (with objectIndex = baseObjs + c) and header.
    const bool cloudsHit = g_sphere_prep.cloudsBuf && g_sphere_prep.cloudsBase == baseObjs &&
        g_sphere_prep.cloudsCount == cloudCount && g_sphere_prep.cloudsData &&
        (g_sphere_prep.cloudsData == frame->spheres.cloudsData ||
         [g_sphere_prep.cloudsData isEqualToData:frame->spheres.cloudsData]);
    if (cloudsHit) {
        frame->spheres.cloudsBuf = g_sphere_prep.cloudsBuf;
    } else {
        id<MTLBuffer> cloudsBuf = bs_trace_shared(NULL, (NSUInteger)cloudCount * sizeof(BsSphereCloud));
        if (!cloudsBuf) return sp_err(err, cap, "SphereCloud3D descriptor allocation failed");
        BsSphereCloud *cd = (BsSphereCloud *)cloudsBuf.contents;
        memcpy(cd, frame->spheres.cloudsData.bytes, (size_t)cloudCount * sizeof(BsSphereCloud));
        for (uint32_t c = 0; c < cloudCount; ++c)
            cd[c].objectIndex = (uint32_t)(baseObjs + c);
        g_sphere_prep.cloudsBuf = cloudsBuf;
        g_sphere_prep.cloudsBase = baseObjs;
        g_sphere_prep.cloudsCount = cloudCount;
        g_sphere_prep.cloudsData = frame->spheres.cloudsData;
        frame->spheres.cloudsBuf = cloudsBuf;
    }

    BsSphereHeader hdr = {
        .totalSpheres = total,
        .cloudCount = cloudCount,
        .unionMask = frame->spheres.unionMask,
        .objectBase = (uint32_t)baseObjs,
        .flags = (frame->spheres.mixedMask ? 1u : 0u) | (hasExt ? 2u : 0u) | (hasRot ? 4u : 0u),
    };
    if (g_sphere_prep.hdrBuf && memcmp(&g_sphere_prep.hdr, &hdr, sizeof(hdr)) == 0) {
        frame->spheres.headerBuf = g_sphere_prep.hdrBuf;
    } else {
        id<MTLBuffer> hdrBuf = bs_trace_shared(&hdr, sizeof(hdr));
        if (!hdrBuf) return sp_err(err, cap, "SphereCloud3D header allocation failed");
        g_sphere_prep.hdrBuf = hdrBuf;
        g_sphere_prep.hdr = hdr;
        frame->spheres.headerBuf = hdrBuf;
    }
    frame->spheres.header = hdr;

    // 3. Reuse cached bounding-box BLAS when sphere bytes and transforms are identical.
    const bool cacheHit = g_sphere_blas.blas && g_sphere_blas.count == total &&
                          g_sphere_blas.hasExt == hasExt && g_sphere_blas.hasRot == hasRot &&
                          g_sphere_blas.raw && g_sphere_blas.raw.length >= rawBytes &&
                          g_sphere_blas.xforms &&
                          (g_sphere_blas.xforms == frame->spheres.xformsData ||
                           [g_sphere_blas.xforms isEqualToData:frame->spheres.xformsData]) &&
                          (g_sphere_blas.raw == frame->spheres.rawBuf ||
                           memcmp(g_sphere_blas.raw.contents, frame->spheres.rawBuf.contents, rawBytes) == 0);
    if (cacheHit) {
        frame->spheres.worldBuf = g_sphere_blas.world;
        frame->spheres.blas = g_sphere_blas.blas;
        return true;
    }

    if (!g_sphere_blas.genAabbPSO) {
        NSString *genMsl = nil;
        split_spheres_msl(NULL, NULL, &genMsl);
        g_sphere_blas.genAabbPSO = bs_metal_compile_pipeline(genMsl, @"bs_sphere_gen_aabb", err, cap);
        if (!g_sphere_blas.genAabbPSO) return false;
    }

    const NSUInteger aabbBytes = (NSUInteger)total * 24u;
    if (!g_sphere_blas.aabb || g_sphere_blas.aabb.length < aabbBytes) {
        g_sphere_blas.aabb = [dev newBufferWithLength:aabbBytes options:MTLResourceStorageModePrivate];
        if (!g_sphere_blas.aabb) return sp_err(err, cap, "SphereCloud3D AABB buffer allocation failed");
    }

    const bool writeWorld = frame->spheres.anyTransform;
    id<MTLBuffer> worldBuf = frame->spheres.rawBuf;
    if (writeWorld) {
        if (!g_sphere_blas.world || g_sphere_blas.world == g_sphere_blas.raw || g_sphere_blas.world.length < rawBytes) {
            g_sphere_blas.world = [dev newBufferWithLength:rawBytes options:MTLResourceStorageModePrivate];
            if (!g_sphere_blas.world) return sp_err(err, cap, "SphereCloud3D world buffer allocation failed");
        }
        worldBuf = g_sphere_blas.world;
    }

    id<MTLBuffer> xfBuf = bs_trace_shared(frame->spheres.xformsData.bytes, frame->spheres.xformsData.length);
    if (!xfBuf) return sp_err(err, cap, "SphereCloud3D transform buffer allocation failed");

    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D sphere AABBs", err, cap);
    if (!ce) return false;
    const simd_uint4 meta = simd_make_uint4(total, cloudCount, writeWorld ? 1u : 0u, (hasExt ? 1u : 0u) | (hasRot ? 2u : 0u));
    [ce setComputePipelineState:g_sphere_blas.genAabbPSO];
    [ce setBuffer:frame->spheres.rawBuf offset:0 atIndex:0];
    [ce setBuffer:worldBuf offset:0 atIndex:1];
    [ce setBuffer:g_sphere_blas.aabb offset:0 atIndex:2];
    [ce setBuffer:xfBuf offset:0 atIndex:3];
    [ce setBytes:&meta length:sizeof(meta) atIndex:4];
    const NSUInteger tg = MIN((NSUInteger)256u, g_sphere_blas.genAabbPSO.maxTotalThreadsPerThreadgroup);
    [ce dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [ce endEncoding];

    MTLAccelerationStructureBoundingBoxGeometryDescriptor *gd =
        [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
    gd.boundingBoxBuffer = g_sphere_blas.aabb;
    gd.boundingBoxBufferOffset = 0;
    gd.boundingBoxStride = 24u;
    gd.boundingBoxCount = total;
    gd.opaque = YES;

    MTLPrimitiveAccelerationStructureDescriptor *pd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    pd.geometryDescriptors = @[gd];
    pd.usage = MTLAccelerationStructureUsagePreferFastBuild;

    BsAccel blas = bs_trace_build(cb, pd, err, cap);
    if (!blas) return (err && cap && err[0]) ? false : sp_err(err, cap, "SphereCloud3D BLAS build failed");

    g_sphere_blas.raw = frame->spheres.rawBuf;
    g_sphere_blas.world = worldBuf;
    g_sphere_blas.blas = blas;
    g_sphere_blas.xforms = [frame->spheres.xformsData copy];
    g_sphere_blas.count = total;
    g_sphere_blas.hasExt = hasExt;
    g_sphere_blas.hasRot = hasRot;

    frame->spheres.worldBuf = worldBuf;
    frame->spheres.blas = blas;
    return true;
}

void bs_trace_spheres_bind(id<MTLComputeCommandEncoder> ce, const BsTrace *frame, BsTraceProgram *program) {
    if (!frame || frame->spheres.totalCount == 0u || !program || !program.sphereIft) return;
    id<MTLIntersectionFunctionTable> ift = program.sphereIft;
    if (program.sphereIftWorld != frame->spheres.worldBuf) {
        [ift setBuffer:frame->spheres.worldBuf offset:0 atIndex:0];
        program.sphereIftWorld = frame->spheres.worldBuf;
    }
    if (program.sphereIftClouds != frame->spheres.cloudsBuf) {
        [ift setBuffer:frame->spheres.cloudsBuf offset:0 atIndex:1];
        program.sphereIftClouds = frame->spheres.cloudsBuf;
    }
    if (program.sphereIftHeader != frame->spheres.headerBuf) {
        [ift setBuffer:frame->spheres.headerBuf offset:0 atIndex:2];
        program.sphereIftHeader = frame->spheres.headerBuf;
    }
    [ce setAccelerationStructure:frame->spheres.blas atBufferIndex:20];
    if (frame->spheres.blas) [ce useResource:frame->spheres.blas usage:MTLResourceUsageRead];
    [ce setIntersectionFunctionTable:ift atBufferIndex:21];
    [ce setBuffer:frame->spheres.worldBuf offset:0 atIndex:22];
    [ce setBuffer:frame->spheres.cloudsBuf offset:0 atIndex:23];
    [ce setBytes:&frame->spheres.header length:sizeof(frame->spheres.header) atIndex:24];
    [ce useResource:frame->spheres.headerBuf usage:MTLResourceUsageRead];
}

#pragma GCC visibility pop
