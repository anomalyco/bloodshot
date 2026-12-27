// Command-buffer execution, TLAS caching, strip dispatch and post-trace filters.
// Shares the resident geometry bank owned by pathtrace_mac.m via bs_trace_bank().
#import "pathtrace_internal.h"
#import "pathtrace_oidn.h"
#import "pathtrace_detail.h"
#import <simd/simd.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

extern pthread_mutex_t bs_cv_mu;

typedef id<MTLAccelerationStructure> Accel;
typedef BsObject Object;

static id<MTLBuffer> vertices, indices, sobol;
static NSArray<Accel> *meshes;
static uint64_t geomGen, cachedTlasGen;
static id<MTLTexture> bnKeys, fastMask;
static Accel cachedTlas;
static NSData *cachedTlasDescs;
static NSUInteger cachedTlasCount;
static BsFeatures features;
static id<MTLTexture> radiance[2], glossy[2], guide, albedo, fog;
static id<MTLTexture> reservoirs, diGuide, fogTmp, focused, glints;
static id<MTLBuffer> probes[2];
static id<MTLComputePipelineState> probePSO[BsTraversalCount];
static id<MTLComputePipelineState> march[BsTraversalCount], seedDI[BsTraversalCount],
    filter, soften, composite;
enum { EmptyPrefixBytes = 256 };
static id<MTLBuffer> viewerSums, viewerIdBuf, emptyPrefix;
static id<MTLDevice> viewerIdsDev;
static id<MTLComputePipelineState> viewerIdsPSO[BsTraversalCount];
static uint32_t viewerWidth, viewerHeight, viewerCount, viewerIdW, viewerIdH;
static BsTraceRegion g_traceRegion;

// Sets the active full-frame physical-pixel trace scissor (0 width/height clears it).
// Camera projection, aspect ratio, and per-pixel Sobol/RNG keys always stay full-frame.
BLOODSHOT_EXPORT void bloodshot_pathtrace_region(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    pthread_mutex_lock(&bs_cv_mu);
    g_traceRegion = (w > 0u && h > 0u) ? (BsTraceRegion){ x, y, w, h } : (BsTraceRegion){ 0u, 0u, 0u, 0u };
    pthread_mutex_unlock(&bs_cv_mu);
}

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
    if (adaptive) halo += 2u; // 3x3 dilation in adapt_step (also protects denoiser halo edge)
    const uint32_t x0 = cx > halo ? cx - halo : 0u;
    const uint32_t y0 = cy > halo ? cy - halo : 0u;
    const uint32_t x1 = (uint32_t)MIN((uint64_t)w, (uint64_t)cx + cw + halo);
    const uint32_t y1 = (uint32_t)MIN((uint64_t)h, (uint64_t)cy + ch + halo);
    if (x0 == 0u && y0 == 0u && x1 == w && y1 == h) return full;
    *outCropped = true;
    return (BsTraceRegion){ x0, y0, x1 - x0, y1 - y0 };
}

static inline id<MTLBuffer> shared(const void *src, NSUInteger n) { return bs_trace_shared(src, n); }
static inline bool error(char *err, size_t cap, const char *msg) { return bs_trace_err(err, cap, msg); }

void bs_trace_tlas_invalidate(void) {
    cachedTlas = nil;
    cachedTlasDescs = nil;
    vertices = nil;
    indices = nil;
    meshes = nil;
    viewerIdW = viewerIdH = 0;
}

static void sync_bank(void) {
    BsTraceBank b = bs_trace_bank();
    vertices = b.vertices;
    indices = b.indices;
    meshes = b.meshes;
    geomGen = b.gen;
}

static bool ensure_tex(id<MTLTexture> __strong *tex, uint32_t w, uint32_t h) {
    if (!*tex || (*tex).width != w || (*tex).height != h)
        *tex = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead, 1);
    return *tex != nil;
}

// Viewer workers serialize commands on one thread. The canvas lock also protects
// the plate while individual GPU submissions (including tiled exposures) run.
// This state is separate from both the camera ABI and the temporal history.
// Called only on viewer-worker control transitions under bs_cv_mu (modes 0/1/2/4
// enable one-shot ID capture via canvas_batch_mac.m; offline traces never invoke
// it, and mode 3 BsViewerClose arrives here via BsViewerOff to drop buffers).
void bs_trace_accum(BsTrace *frame, uint32_t mode, uint32_t sample_start) {
    frame->viewerDraft = mode == BsViewerDraft;
    frame->viewerBatch = mode == BsViewerReset || mode == BsViewerAdd;
    frame->viewerIds = mode != BsViewerClose;
    frame->viewerStart = mode == BsViewerAdd ? sample_start : 0;
    if (mode != BsViewerAdd) { viewerCount = 0; viewerIdW = viewerIdH = 0; }
    if (!frame->viewerBatch) viewerSums = nil;
    if (mode == BsViewerOff || mode == BsViewerClose) viewerIdBuf = nil;
}

static void use_accels(id<MTLComputeCommandEncoder> ce, NSArray<Accel> *list) {
    const NSUInteger n = list.count;
    id<MTLResource> __unsafe_unretained buf[256];
    for (NSUInteger off = 0; off < n; off += 256u) {
        const NSUInteger chunk = MIN(n - off, (NSUInteger)256u);
        [list getObjects:(id __unsafe_unretained *)buf range:NSMakeRange(off, chunk)];
        [ce useResources:buf count:chunk usage:MTLResourceUsageRead];
    }
}

static void bind_scene(id<MTLComputeCommandEncoder> ce, Accel tree, BsTrace *frame) {
    [ce setAccelerationStructure:tree atBufferIndex:0];
    use_accels(ce, frame->burnMeshes ?: meshes);
    [ce setBuffer:frame->burnVertices ?: vertices offset:0 atIndex:1];
    [ce setBuffer:frame->groomIndices ?: indices offset:0 atIndex:2];
    [ce setBuffer:frame->spheres.combinedObjects ?: frame->objects offset:0 atIndex:3];
    [ce setBytes:frame->camera length:sizeof(frame->camera) atIndex:4];
    const uint32_t batch[2] = {frame->viewerStart, frame->viewerBatch};
    [ce setBytes:batch length:sizeof(batch) atIndex:7];
    if (!viewerSums && (!emptyPrefix || emptyPrefix.device != ce.device))
        emptyPrefix = [ce.device newBufferWithLength:EmptyPrefixBytes options:MTLResourceStorageModeShared];
    [ce setBuffer:viewerSums ?: emptyPrefix offset:0 atIndex:30];
    [ce setBuffer:sobol offset:0 atIndex:5];
    bs_maps_bind(ce);
    [ce setTexture:bnKeys atIndex:13];
    [ce setTexture:fastMask atIndex:14];
    [ce setBuffer:frame->distribution offset:0 atIndex:9];
    [ce setTexture:frame->environment atIndex:6];
}

#include <poll.h>

// Only the JSONL viewer worker opts into interruptible strips. One request
// is in flight; data on its input pipe supersedes the current sample.
static _Thread_local bool viewerInterruptible, viewerCancelled;
BLOODSHOT_EXPORT uint32_t bloodshot_viewer_slice(uint32_t enabled) {
    bool wasCancelled = viewerCancelled;
    viewerInterruptible = enabled != 0;
    viewerCancelled = false;
    return wasCancelled;
}

#include "pathtrace_strips.h"
static_assert(EmptyPrefixBytes >= AdaptStateBytes, "empty prefix placeholder must fit AdaptState");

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
        bind_scene(ce,tree,frame);
        [ce setBytes:&j length:sizeof(j) atIndex:8];
        [ce setBuffer:probes[j%2] offset:0 atIndex:11];
        [ce setBuffer:probes[1-j%2] offset:0 atIndex:12];
        [ce dispatchThreadgroups:size threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [ce endEncoding];
    }
    return true;
}

// Intersection queries enumerate ties only on static acceleration structures.
// Pinhole visibility uses the same mid-shutter affine poses as reprojection;
// stochastic transport still traverses the motion tree at each sample time.
static Accel guide_tree(id<MTLCommandBuffer> cb, const BsTrace *frame) {
    id<MTLBuffer> buf=shared(NULL,frame->count*sizeof(MTLAccelerationStructureInstanceDescriptor));
    if (!buf) return nil;
    MTLAccelerationStructureInstanceDescriptor *out=buf.contents;
    const MTLAccelerationStructureMotionInstanceDescriptor *src=frame->descriptors.contents;
    const BsObject *objects=frame->objects.contents;
    for (NSUInteger i=0;i<frame->count;++i) {
        out[i]=(MTLAccelerationStructureInstanceDescriptor){
            .options=src[i].options,.mask=src[i].mask,.accelerationStructureIndex=src[i].accelerationStructureIndex
        };
        BsPose pose=bs_midpose(objects+i);
        for (int j=0;j<4;++j)
            memcpy(&out[i].transformationMatrix.columns[j],&pose.columns[j],3*sizeof(float));
    }
    MTLInstanceAccelerationStructureDescriptor *desc=[MTLInstanceAccelerationStructureDescriptor descriptor];
    desc.instancedAccelerationStructures=frame->burnMeshes ?: meshes;
    desc.instanceCount=frame->count;
    desc.instanceDescriptorBuffer=buf;
    desc.usage=MTLAccelerationStructureUsagePreferFastBuild;
    return bs_trace_build(cb,desc);
}

static bool initial_di(id<MTLCommandBuffer> cb, Accel tree, BsTrace *frame, bool merge,
                       uint32_t w, uint32_t h, char *err, size_t cap) {
    if (frame->transforms) {
        tree=guide_tree(cb,frame);
        if (!tree) return error(err,cap,"Scene3D mid-shutter TLAS build failed");
    }
    if (frame->camera[BS_CAM_DI_CANDIDATES]>0 && (!reservoirs || reservoirs.width != w || reservoirs.height != h))
        reservoirs = bs_metal_texture(MTLPixelFormatRGBA32Float,w,h,MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,1);
    if (frame->camera[BS_CAM_DI_CANDIDATES]>0 && (!reservoirs || !ensure_tex(&diGuide,w,h)))
        return error(err,cap,"Scene3D reservoir allocation failed");
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb,"Scene3D direct candidates",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:seedDI[bs_traversal(frame)]];
    bind_scene(ce,tree,frame);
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
    [ce setComputePipelineState:viewerIdsPSO[moving]];
    [ce setAccelerationStructure:tree atBufferIndex:0];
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

static id<MTLCommandBuffer> timed_flush(id<MTLCommandBuffer> cb, const char *what,
                                        struct timespec t0, double *ms, char *err, size_t cap) {
    if (!bs_metal_finish(cb, what, err, cap)) { strip_clear_pending(); bs_trace_spheres_invalidate(); return nil; }
    if (ms) {
        struct timespec t1 = {0};
        clock_gettime(CLOCK_MONOTONIC, &t1);
        *ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    }
    id<MTLCommandBuffer> next = [bs_metal_queue() commandBuffer];
    if (!next) bs_err_set(err, cap, "Scene3D command buffer unavailable");
    return next;
}

static bool finish_plate(id<MTLCommandBuffer> cb, const char *what, Accel built,
                         id<MTLBuffer> descs, NSUInteger count, char *err, size_t cap) {
    bool ok = bs_metal_finish(cb, what, err, cap);
    ok = bs_trace_oidn_finish(ok ? err : NULL, ok ? cap : 0u) && ok;
    if (!ok || !strip_verify_pending(err, cap)) { strip_clear_pending(); bs_trace_spheres_invalidate(); return false; }
    if (built && descs) {
        NSUInteger bytes = count * sizeof(MTLAccelerationStructureInstanceDescriptor);
        NSData *copy = [NSData dataWithBytes:descs.contents length:bytes];
        if (copy) {
            cachedTlas = built; cachedTlasDescs = copy;
            cachedTlasGen = geomGen; cachedTlasCount = count;
        }
    }
    return true;
}

static bool render_exposure(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate, id<MTLTexture> backdrop, bool warm,
                     BsMergePlan *merge, uint32_t w, uint32_t h, char *err, size_t cap) {
    strip_clear_pending();
    BsSharedTex *output = plate;
    id<MTLTexture> guideOutput = frame->primary;
    if (frame->detail2x) {
        plate = &detailPlate;
        if (backdrop && !(backdrop = detail_backdrop(cb, backdrop, w, h, err, cap))) return false;
        if (guideOutput) {
            frame->primary = bs_metal_texture(MTLPixelFormatRG32Float, w, h,
                                               MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1);
            if (!frame->primary) return error(err, cap, "Scene3D 2x primary allocation failed");
        }
    }
    const float *c = frame->camera;
    unsigned moving = bs_traversal(frame);
    bool temporal = c[BS_CAM_HISTORY_COUNT]>0;
    bool di = c[BS_CAM_DI_CANDIDATES] > 0 || temporal || merge, photons = c[BS_CAM_PHOTONS] > 0;
    bool air = c[BS_CAM_AIR_SIGMA_S] > 0 || c[BS_CAM_AIR_SIGMA_A] > 0;
    bool bilateral = air && c[BS_CAM_AIR_BILATERAL] > 0;
    bool post = air || photons;
    unsigned passes = (unsigned)c[BS_CAM_DENOISE_PASSES];
    BsAovCapture aov = {0};
    if (!warm && !bs_trace_aov_begin(&aov, passes, w, h, err, cap)) return false;
    bool reveal = !warm && frame->reveal.mode != BsRevealOff;
    // Auxiliary output and post passes also consume transient per-trace
    // resources. Rebuild the centre for them, even when its color is cached.
    bool cached=merge && merge->hit[merge->index] && !aov.mask && !post && !reveal && !(frame->detail2x && guideOutput);
    NSString *msl = ((di && !seedDI[moving]) || (air && !march[moving])) ? bs_trace_ray_msl(moving) : nil;
    if (di && !seedDI[moving]) seedDI[moving] = bs_metal_compile_pipeline(msl,@"seed_di",err,cap);
    if (di && !seedDI[moving]) return false;
    if (air && !march[moving]) march[moving] = bs_metal_compile_pipeline(msl,@"scatter_air",err,cap);
    if (air && !march[moving]) return false;
    bool oidn = !frame->viewerBatch && !frame->viewerDraft && !warm && bs_trace_oidn_enabled();
    if ((oidn && !bs_trace_oidn_ready(frame->mediums.lit, err, cap)) ||
    (!passes && ((aov.mask & BsAovDefault) || oidn || reveal) && !bs_history_setup(&features, w, h, frame, err, cap)))
        return false;
    if (passes && !merge && !oidn && !filter) filter = bs_metal_compile_pipeline(bs_trace_resolve(),@"atrous",err,cap);
    if (passes && !merge && !oidn && !filter) return false;
    if (bilateral && !soften) soften = bs_metal_compile_pipeline(bs_trace_resolve(),@"soften_air",err,cap);
    if (bilateral && !soften) return false;
    if (air && !composite) composite = bs_metal_compile_pipeline(bs_trace_resolve(), @"composite_air", err, cap);
    if (air && !composite) return false;
    if (!sobol) sobol = bs_trace_sobol();
    if (!bs_trace_noise(&bnKeys,&fastMask,err,cap)) return false;
    if (frame->viewerBatch) {
        if (frame->viewerStart != viewerCount || (frame->viewerStart &&
            (!viewerSums || viewerWidth != w || viewerHeight != h)))
            return error(err, cap, "Scene3D viewer sample range discontinuity");
        if (c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_ADAPTIVE_ERROR] || c[BS_CAM_OPAQUE_SPP] ||
            c[BS_CAM_EDGE_BUDGET] || c[BS_CAM_SPP] > 1024 - frame->viewerStart)
            return error(err, cap, "Scene3D viewer requires a uniform sample range");
        NSUInteger bytes = (NSUInteger)w * h * AdaptStateBytes;
        if (!viewerSums || viewerSums.length != bytes || viewerSums.device != cb.device)
            viewerSums = [cb.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!viewerSums) return error(err, cap, "Scene3D viewer accumulation allocation failed");
        viewerWidth = w;
        viewerHeight = h;
    }
    const bool wantIds = !warm && frame->viewerIds;
    const bool reuseIds = wantIds && frame->viewerBatch && frame->viewerStart > 0 &&
                          viewerIdBuf && viewerIdBuf.device == cb.device &&
                          viewerIdW == w && viewerIdH == h;
    const bool traceIds = wantIds && !reuseIds;
    if (!warm && !reuseIds) viewerIdW = viewerIdH = 0;
    if (traceIds) {
        if (frame->count > 0) {
            if (viewerIdsDev != cb.device) {
                viewerIdsDev = cb.device;
                for (unsigned i = 0; i < BsTraversalCount; ++i)
                    viewerIdsPSO[i] = nil;
            }
            if (!viewerIdsPSO[moving]) {
                viewerIdsPSO[moving] = bs_metal_compile_pipeline(bs_trace_ids_msl(moving), @"viewer_ids", err, cap);
                if (!viewerIdsPSO[moving]) return false;
            }
        }
        const uint64_t idBytes = (uint64_t)w * (uint64_t)h * sizeof(uint32_t);
        if (!viewerIdBuf || viewerIdBuf.device != cb.device || (uint64_t)viewerIdBuf.length < idBytes)
            viewerIdBuf = [cb.device newBufferWithLength:(NSUInteger)idBytes options:MTLResourceStorageModeShared];
        if (!viewerIdBuf) return error(err, cap, "Scene3D viewer ID buffer allocation failed");
    }
    uint32_t aw = (w+1)/2, ah = (h+1)/2;
    if (!sobol || !ensure_tex(&guide,w,h) || !ensure_tex(&albedo,w,h) ||
        ((passes || post) && !ensure_tex(&radiance[0],w,h)) ||
        (passes && (passes > 1 || post) && !ensure_tex(&radiance[1],w,h)) ||
        (passes && (c[BS_CAM_SPLIT_GLASS] > 0 || c[BS_CAM_GPU_SUN_INDEX] > 0) && !ensure_tex(&glints,w,h)) ||
        (passes && frame->studioMIS && !ensure_tex(&features.specularAlbedo,w,h)) ||
        (passes && !ensure_tex(&glossy[0],w,h)) || (passes > 1 && !ensure_tex(&glossy[1],w,h)) ||
        (air && !ensure_tex(&fog,aw,ah)) || (bilateral && !ensure_tex(&fogTmp,aw,ah)) ||
        ((air || oidn) && photons && !ensure_tex(&focused,w,h)) ||
        !bs_shared_tex_ensure(plate, MTLPixelFormatRGBA16Float, w, h, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead))
        return error(err, cap, "Scene3D plate or guide allocation failed");
    if (frame->matExt.maxMediumId > frame->mediums.count)
        return error(err, cap, "Scene3D MatExt medium_id out of range");
    bs_maps_set_mat_ext(frame->matExt.buf);
    bs_maps_set_mediums(frame->mediums.buf);
    bs_maps_set_light_tree(frame->lightTree);
    if (!bs_trace_distill(frame,vertices,indices,err,cap) ||
        !bs_fire_canopy(cb,frame,indices,meshes,vertices.length/32,err,cap) ||
        !bs_groom_expand(cb,frame,vertices,indices,meshes,err,cap) ||
        !bs_trace_spheres_prepare(cb,frame,err,cap)) return false;
    bool staticTree = !moving && !frame->burnMeshes && !frame->groomIndices;
    const char *noTlas = getenv("BLOODSHOT_NO_TLAS_CACHE");
    bool useTlasCache = staticTree && !(noTlas && noTlas[0]!='\0' && strcmp(noTlas,"0")!=0);
    NSUInteger descBytes = frame->count * sizeof(MTLAccelerationStructureInstanceDescriptor);
    const bool gpuInfo = !warm && getenv("BLOODSHOT_GPU_INFO") != NULL;
    double accelMs = 0.0, photonMs = 0.0, airMs = 0.0;
    struct timespec stageT0 = {0};
    Accel tree = nil, saveTlas = nil;
    if (useTlasCache && cachedTlas && cachedTlasGen == geomGen && cachedTlasCount == frame->count &&
        cachedTlasDescs.length == descBytes &&
        (descBytes == 0 || !memcmp(cachedTlasDescs.bytes, frame->descriptors.contents, descBytes))) {
        tree = cachedTlas;
    } else {
        if (gpuInfo) clock_gettime(CLOCK_MONOTONIC, &stageT0);
        MTLInstanceAccelerationStructureDescriptor *desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        desc.instancedAccelerationStructures = frame->burnMeshes ?: meshes;
        desc.instanceCount = frame->count;
        desc.instanceDescriptorBuffer = frame->descriptors;
        if (moving) {
            desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
            desc.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
            desc.motionTransformBuffer = frame->transforms;
            desc.motionTransformCount = frame->transforms.length / sizeof(MTLPackedFloat4x3);
        }
        desc.usage = MTLAccelerationStructureUsagePreferFastBuild;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (staticTree) if (@available(macOS 26.0, *))
            desc.usage = MTLAccelerationStructureUsagePreferFastIntersection;
#endif
        tree = bs_trace_build(cb, desc);
        if (!tree) return error(err, cap, "Scene3D TLAS build failed");
        if (useTlasCache) saveTlas = tree;
        if (gpuInfo && !(cb = timed_flush(cb, "Scene3D TLAS", stageT0, &accelMs, err, cap))) return false;
    }
    if (!cached && c[BS_CAM_PROBE_ITERS] > 0 && !bake_grid(cb,tree,frame,err,cap)) return false;
    if (!cached && di && !initial_di(cb,tree,frame,merge!=NULL,w,h,err,cap)) return false;
    if (photons) {
        cb = bs_photon_shoot(cb, tree, frame, w, h, gpuInfo, &photonMs, err, cap);
        if (!cb) { strip_clear_pending(); bs_trace_spheres_invalidate(); return false; }
    }
    bool cropped = false;
    const BsTraceRegion roi = resolve_trace_roi(frame, w, h, temporal || merge, oidn, passes, bilateral, &cropped);
    if (cropped && plate->buf) {
        id<MTLBlitCommandEncoder> clr = bs_metal_blit(cb, "Scene3D clear crop plate", err, cap);
        if (!clr) return false;
        [clr fillBuffer:plate->buf range:NSMakeRange(0, (NSUInteger)plate->bpr * h) value:0];
        [clr endEncoding];
    }
    id<MTLTexture> raw=passes || post ? radiance[0] : plate->tex;
    id<MTLTexture> front=passes && (c[BS_CAM_SPLIT_GLASS]>0 || c[BS_CAM_GPU_SUN_INDEX]>0) ? glints : nil;
    if (!cached) {
        frame->aovMask = aov.mask & BsAovMedia;
        if (!passes && ((aov.mask & BsAovDefault) || oidn || reveal || merge)) frame->aovMask |= BsAovDefault;
        cb = trace_strips(cb, tree, frame, raw, backdrop, false, roi, err, cap);
        frame->aovMask = 0;
        if (!cb) return false;
        if ((aov.mask & BsAovDefault) && !bs_trace_aov_stage(cb, &aov, albedo, guide, features.idPair,
                                            passes ? radiance[0] : nil, passes ? glossy[0] : nil, err, cap))
            return false;
        if (merge) {
            if (!bs_merge_store(cb,merge,frame,&features,raw,passes ? glossy[0] : nil,front,albedo,guide,err,cap)) return false;
            if (warm) return finish_plate(cb,"Scene3D merge",saveTlas,frame->descriptors,frame->count,err,cap);
            merge->hit[merge->index]=false;
        }
    }
    if (merge && !bs_merge_resolve(cb,merge,raw,albedo,guide,err,cap)) return false;
    if (temporal) {
        if (!bs_history_resolve(cb,frame,&features,radiance[0],glossy[0],guide,warm,err,cap)) return false;
        if (warm) return finish_plate(cb,"Scene3D history",saveTlas,frame->descriptors,frame->count,err,cap);
    }
    id<MTLComputeCommandEncoder> ce;
    if (oidn) {
        id<MTLTexture> s0 = (temporal && passes) ? features.diffuse : raw;
        id<MTLTexture> s1 = passes && !merge ? (temporal ? features.specular : glossy[0]) : nil;
        if (photons) {
            // Composite screen-space caustics before OIDN so 1-of-3-band spectral
            // dispersion speckle is denoised. Add to specular when the inputs
            // are split, or directly to the merged linear beauty.
            double gatherMs = 0.0;
            if (gpuInfo) clock_gettime(CLOCK_MONOTONIC, &stageT0);
            if (!bs_photon_gather(cb, s1 ?: s0, focused, err, cap)) return false;
            if (gpuInfo && !(cb = timed_flush(cb, "Scene3D photon gather", stageT0, &gatherMs, err, cap))) return false;
            photonMs += gatherMs;
            if (s1) s1 = focused; else s0 = focused;
        }
        id<MTLTexture> sg = merge ? nil : front;
        if (!(cb = bs_trace_oidn(cb, s0, s1, sg, albedo, guide,
        air ? radiance[passes % 2] : plate->tex, roi.x, roi.y, roi.w, roi.h, frame->mediums.lit, err, cap)))
            return false;
    } else
    for (unsigned j = 0; j < passes; ++j) {
        ce = bs_metal_compute(cb, "Scene3D atrous", err, cap);
        if (!ce) return false;
        bool last = j+1 == passes;
        [ce setComputePipelineState:filter];
        [ce setTexture:(temporal && j == 0) ? features.diffuse : radiance[j%2] atIndex:0];
        [ce setTexture:features.idPair atIndex:7];
        [ce setTexture:guide atIndex:1];
        [ce setTexture:albedo atIndex:2];
        [ce setTexture:last && !post ? plate->tex : radiance[1-j%2] atIndex:3];
        [ce setTexture:(temporal && j == 0) ? features.specular : glossy[j%2] atIndex:4];
        [ce setTexture:!last ? glossy[1-j%2] : nil atIndex:5];
        bool hasFront = c[BS_CAM_SPLIT_GLASS] > 0 || c[BS_CAM_GPU_SUN_INDEX] > 0;
        // Clear slot 6 explicitly and gate it in tuning[11]: otherwise an
        // unbound front texture can alias svgf's f->diffuse or the HDRI dome.
        [ce setTexture:hasFront ? glints : nil atIndex:6];
        [ce setTexture:features.hitDistance atIndex:8];
        [ce setTexture:frame->studioMIS ? features.specularAlbedo : nil atIndex:9];
        float slope=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_TAN_HALF_FOV]+c[BS_CAM_CLOSE_TAN_HALF_FOV]) : c[BS_CAM_TAN_HALF_FOV];
        if (frame->control&BsControlWide) slope=0;
        float pupil = slope > 0 ? .5f*(c[BS_CAM_LENS_RADIUS]+c[BS_CAM_CLOSE_LENS_RADIUS])*h/(2*slope) : 0;
        // Use the smallest eligible spatial budget for the coverage guide.
        float samples=c[BS_CAM_OPAQUE_SPP]>0 ? fminf(c[BS_CAM_SPP],c[BS_CAM_OPAQUE_SPP]) : c[BS_CAM_SPP];
        if (c[BS_CAM_ADAPTIVE_ERROR]>0) samples=fminf(samples,c[BS_CAM_MIN_SPP]);
        if (frame->viewerBatch) samples += frame->viewerStart;
        const float tuning[17] = {(float)j,(float)passes,frame->denoisePhi.x,frame->denoisePhi.y,c[BS_CAM_HISTORY_COUNT],2*slope/h,
                                 frame->coverageFilter,pupil,.5f*(1/c[BS_CAM_FOCUS]+1/c[BS_CAM_CLOSE_FOCUS]),samples,
                                     frame->studioMIS,hasFront ? 1.f : 0.f,
                                 frame->viewerDraft ? 1.f : 0.f,
                                 (float)roi.x,(float)roi.y,(float)(roi.x + roi.w - 1u),(float)(roi.y + roi.h - 1u)};
        [ce setBytes:tuning length:sizeof(tuning) atIndex:0];
        if (!bs_metal_dispatch(ce,roi.w,roi.h)) return false;
    }
    id<MTLTexture> surface = radiance[passes%2];
    if (gpuInfo && post && passes && !oidn &&
        !(cb = timed_flush(cb, "Scene3D atrous", stageT0, NULL, err, cap))) return false;
    if (photons && !oidn) {
        double gatherMs = 0.0;
        if (gpuInfo) clock_gettime(CLOCK_MONOTONIC, &stageT0);
        if (!bs_photon_gather(cb, surface, air ? focused : plate->tex, err, cap)) return false;
        if (gpuInfo && !(cb = timed_flush(cb, "Scene3D photon gather", stageT0, &gatherMs, err, cap))) return false;
        photonMs += gatherMs;
        surface = focused;
    }
    if (air) {
        if (gpuInfo) clock_gettime(CLOCK_MONOTONIC, &stageT0);
        const uint32_t vx0 = roi.x / 2u, vy0 = roi.y / 2u;
        const uint32_t vx1 = MIN(aw, (roi.x + roi.w + 1u) / 2u), vy1 = MIN(ah, (roi.y + roi.h + 1u) / 2u);
        const BsTraceRegion volRoi = cropped ? (BsTraceRegion){ vx0, vy0, MAX(1u, vx1 - vx0), MAX(1u, vy1 - vy0) }
            : (BsTraceRegion){ 0u, 0u, aw, ah };
        if (!(cb = trace_strips(cb,tree,frame,fog,nil,true,volRoi,err,cap))) return false;
        if (bilateral) for (int i=0;i<2;++i) {
            if (!(ce = bs_metal_compute(cb,"Scene3D bilateral air",err,cap))) return false;
            simd_int2 axis = {1-i,i};
            [ce setComputePipelineState:soften];
            [ce setBytes:&axis length:sizeof(axis) atIndex:0];
            [ce setTexture:i ? fogTmp : fog atIndex:0];
            [ce setTexture:guide atIndex:1];
            [ce setTexture:i ? fog : fogTmp atIndex:2];
            if (!bs_metal_dispatch(ce,aw,ah)) return false;
        }
        if (!(ce = bs_metal_compute(cb, "Scene3D aerial perspective", err, cap))) return false;
        [ce setComputePipelineState:composite];
        [ce setTexture:surface atIndex:0];
        [ce setTexture:guide atIndex:1];
        [ce setTexture:fog atIndex:2];
        [ce setTexture:plate->tex atIndex:3];
        // Always bind (clearing unused slots 4..6 to nil): otherwise composite_air's
        // read_write transmission [[texture(6)]] can alias scatter_air's HDRI dome.
        bs_trace_aov_bind(ce, aov.mask & ~BsAovMatte, 4);
        if (!bs_metal_dispatch(ce,w,h)) return false;
        if (gpuInfo && !(cb = timed_flush(cb, "Scene3D air", stageT0, &airMs, err, cap))) return false;
    }
    if (reveal && !bs_trace_reveal_apply(cb,tree,frame,vertices,indices,meshes,plate->tex,guide,albedo,w,h,err,cap)) return false;
    if (traceIds && !encode_viewer_ids(cb,tree,frame,moving,w,h,err,cap)) return false;
    if (frame->detail2x && !detail_resolve(cb,output,frame->primary,guideOutput,err,cap)) return false;
    if (!finish_plate(cb,"Scene3D plate",saveTlas,frame->descriptors,frame->count,err,cap)) return false;
    if (gpuInfo && (accelMs > 0.0 || photons || air))
        fprintf(stderr, "trace: stages accel_ms=%.2f photon_ms=%.2f air_ms=%.2f\n", accelMs, photonMs, airMs);
    if (wantIds) { viewerIdW = w; viewerIdH = h; }
    return !aov.mask || bs_trace_aov_write(&aov,(uint32_t)c[BS_CAM_SAMPLE_TICK],err,cap);
}

static bool finish_trace(BsTrace *frame, bool ok) {
    if (!ok) {
        (void)bs_trace_oidn_finish(NULL, 0u);
        viewerIdW = viewerIdH = 0;
        if (frame->spheres.totalCount > 0u) bs_trace_spheres_invalidate();
    }
    frame->viewerBatch = frame->viewerDraft = frame->viewerIds = false;
    frame->viewerStart = 0;
    return ok;
}

static bool render_window(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate,
                          uint32_t w, uint32_t h, char *err, size_t cap) {
    BsMergePlan plan={0};
    if (!bs_trace_oidn_enabled() && frame->camera[BS_CAM_DENOISE_PASSES]>0)
        return error(err,cap,"Scene3D temporal merge needs BLOODSHOT_DENOISE=oidn or zero spatial passes");
    if (!bs_history_setup(&features,w,h,frame,err,cap) ||
        !bs_merge_plan(&plan,frame,&features,w,h,err,cap)) return false;
    NSUInteger n=BsCameraFloats+frame->count*BsInstanceFloats;
    // On a sequential run the only missing raw plate is normally the
    // leading edge. Resolve in its command buffer, avoiding a CPU fence
    // and a second TLAS build for a centre that's already in the cache.
    // Post effects and AOV exports require the actual centre's resources.
    uint32_t output=plan.window.center;
    const float *c=frame->camera;
    bool simple=!(frame->detail2x && frame->primary) && !getenv("BLOODSHOT_AOV_DIR") && frame->reveal.mode==BsRevealOff &&
                !c[BS_CAM_PHOTONS] && !c[BS_CAM_AIR_SIGMA_S] && !c[BS_CAM_AIR_SIGMA_A];
    if (simple && plan.hit[output]) {
        // bs_history_compatible already matched the post and denoise settings.
        for (uint32_t i=0;i<plan.window.count;++i)
            if (!plan.hit[i]) output=i;
    }
    unsigned misses=0;
    for (uint32_t step=0;step<=plan.window.count;++step) {
        bool warm=step<plan.window.count;
        uint32_t i=warm ? step : output;
        if (warm && (i==output || plan.hit[i])) continue;
        @autoreleasepool {
            BsTrace raw={0}, *exposure=frame;
            if (i!=plan.window.center) {
                if (!bs_trace_exposure(&raw,plan.packet[i],n,err,cap)) return false;
                raw.control=frame->control;
                raw.detail2x=frame->detail2x;
                exposure=&raw;
            }
            plan.index=i;
            id<MTLCommandBuffer> commands=warm ? [bs_metal_queue() commandBuffer] : cb;
            if (!commands) return error(err,cap,"Scene3D merge command buffer unavailable");
            if (!render_exposure(commands,exposure,plate,nil,warm,&plan,w,h,err,cap)) return false;
            if (!plan.hit[i]) {
                if (warm || !getenv("BLOODSHOT_AOV_DIR")) bs_merge_accept(&plan);
                ++misses;
            }
        }
    }
    if (getenv("BLOODSHOT_GPU_INFO"))
        fprintf(stderr,"trace: merge f%u %u raw, %u traced\n",(unsigned)frame->camera[BS_CAM_SAMPLE_TICK],
                plan.window.count,misses);
    return true;
}

// Cache only a raw, unfiltered plate for each requested tick. A sequential
// step misses once. A seek fills the missing slots without recursively
// resolving them. No previously graded or reprojected image enters the set.
bool bs_trace_render(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate, id<MTLTexture> backdrop,
                     uint32_t w, uint32_t h, char *err, size_t cap) {
    sync_bank();
    if (frame->detail2x) {
        if (w > 8192 || h > 8192)
            return finish_trace(frame,error(err,cap,"Scene3D trace detail 2 exceeds Metal's 16384 pixel limit (maximum output 8192 per axis)"));
        w *= 2;
        h *= 2;
    } else if (detailPlate.buf) {
        detailPlate = (BsSharedTex){0};
    }
    if (frame->mergeCount && !frame->deforming && !backdrop &&
        !frame->viewerBatch && !frame->viewerDraft && !frame->viewerIds &&
        !frame->spheres.totalCount && !frame->matExt.extCount && !frame->mediums.count)
        return finish_trace(frame,render_window(cb,frame,plate,w,h,err,cap));
    bool temporal=frame->camera[BS_CAM_HISTORY_COUNT]>0;
    if (frame->camera[BS_CAM_DENOISE_PASSES]>0 && !bs_history_setup(&features,w,h,frame,err,cap))
        return finish_trace(frame, false);
    if (!temporal) {
        bool ok = render_exposure(cb,frame,plate,backdrop,false,NULL,w,h,err,cap);
        if (ok && frame->viewerBatch) viewerCount = frame->viewerStart + (uint32_t)frame->camera[BS_CAM_SPP];
        return finish_trace(frame, ok);
    }
    if (backdrop) return finish_trace(frame, error(err,cap,"temporal Scene3D needs a dome instead of a separate animated backdrop"));
    const float *p=frame->window.bytes;
    NSUInteger n=BsCameraFloats+frame->count*BsInstanceFloats;
    NSUInteger hits=0;
    for (NSUInteger age=(NSUInteger)frame->camera[BS_CAM_HISTORY_EXTRA];age>0;--age) {
        const float *prior=p+age*n;
        if (bs_history_has(prior,n)) { ++hits; continue; }
        @autoreleasepool {
            BsTrace prev={0};
            if (!bs_trace_exposure(&prev,prior,n,err,cap)) return finish_trace(frame, false);
            prev.control=frame->control;
            prev.detail2x=frame->detail2x;
            id<MTLCommandBuffer> warm=[bs_metal_queue() commandBuffer];
            if (!warm) return finish_trace(frame, error(err,cap,"Scene3D history command buffer unavailable"));
            if (!render_exposure(warm,&prev,plate,nil,true,NULL,w,h,err,cap)) return finish_trace(frame, false);
            bs_history_accept(prior,n);
        }
    }
    if (!render_exposure(cb,frame,plate,nil,false,NULL,w,h,err,cap)) return finish_trace(frame, false);
    bs_history_accept(p,n);
    if (getenv("BLOODSHOT_GPU_INFO"))
        fprintf(stderr,"trace: temporal f%u %u prior, %lu/%u hits\n",
                (unsigned)p[BS_CAM_SAMPLE_TICK],(unsigned)frame->camera[BS_CAM_HISTORY_EXTRA],(unsigned long)hits,
                    1+(unsigned)frame->camera[BS_CAM_HISTORY_EXTRA]);
    return finish_trace(frame, true);
}

static uint32_t viewer_outline_paint(uint32_t draw_index, uint32_t w, uint32_t h,
                                     uint8_t *bgra, size_t len) {
    if (draw_index == UINT32_MAX || !bgra || !w || !h || !viewerIdBuf ||
        viewerIdW != w || viewerIdH != h)
        return 0u;
    const uint64_t pixels = (uint64_t)w * (uint64_t)h;
    if (pixels > (uint64_t)len / 4uLL || (uint64_t)viewerIdBuf.length < pixels * sizeof(uint32_t))
        return 0u;
    const uint32_t *ids = (const uint32_t *)viewerIdBuf.contents;
    if (!ids) return 0u;
    for (uint32_t y = 0u; y < h; ++y) {
        const size_t row = (size_t)y * (size_t)w;
        const uint32_t *cur = ids + row;
        const uint32_t *up = y > 0u ? cur - w : cur;
        const uint32_t *dn = y + 1u < h ? cur + w : cur;
        uint8_t *dst = bgra + row * 4u;
        for (uint32_t x = 0u; x < w; ++x) {
            const bool hit = cur[x] == draw_index;
            const uint32_t l = x > 0u ? x - 1u : x;
            const uint32_t r = x + 1u < w ? x + 1u : x;
            if ((cur[l] == draw_index) != hit || (cur[r] == draw_index) != hit ||
                (up[x] == draw_index) != hit || (dn[x] == draw_index) != hit) {
                const size_t px = (size_t)x * 4u;
                dst[px + 0u] = 0x2eu;
                dst[px + 1u] = 0x4du;
                dst[px + 2u] = 0xffu;
                dst[px + 3u] = 0xffu;
            }
        }
    }
    return 1u;
}

BLOODSHOT_EXPORT uint32_t bloodshot_scene3d_outline(uint32_t draw_index, uint32_t w, uint32_t h,
                                                uint8_t *bgra, size_t len) {
    if (draw_index == UINT32_MAX || !bgra || !w || !h) return 0u;
    pthread_mutex_lock(&bs_cv_mu);
    const uint32_t ok = viewer_outline_paint(draw_index, w, h, bgra, len);
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}
#pragma GCC visibility pop
