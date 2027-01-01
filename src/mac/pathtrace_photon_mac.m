// Forward caustic photon tracing: caster bounds, geometric-normal guide,
// chunked Spot3D and directional-sun emission, world-space spatial hash, and
// separable screen-space gather. Zero allocations or dispatches when photons == 0.
#import "pathtrace_internal.h"
#import <simd/simd.h>
#include <math.h>
#include <time.h>

#pragma GCC visibility push(hidden)

enum {
    kCausticHashSlots = 1u << 20, // 1M slots * 16 B = 16 MiB
    kPhotonChunk = 1u << 22,      // 4M photons per dispatch/CB to avoid GPU watchdog
};

typedef struct {
    uint32_t source;
    uint32_t offset;
    uint32_t count;
    float cell;
    simd_float4 caster;
    float sunDist;
    uint32_t dispersive;
    float pad[2];
} BsPhotonLaunch;
_Static_assert(sizeof(BsPhotonLaunch) == 48, "BsPhotonLaunch must match MSL PhotonLaunch");

static id<MTLBuffer> g_caustics, g_causticHash;
static id<MTLTexture> g_photonGeo, g_focusTmp;
static id<MTLComputePipelineState> g_guidePSO[BsTraversalCount], g_shootPSO[BsTraversalCount], g_gatherPSO;
static bool g_hasShot, g_dispersive;

NSString *bs_trace_photon(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_photon.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static void expand_box(simd_float3 bmin, simd_float3 bmax,
                       simd_float3 x, simd_float3 y, simd_float3 z, simd_float3 origin,
                       simd_float3 *outMin, simd_float3 *outMax) {
    for (unsigned c = 0; c < 8u; ++c) {
        simd_float3 p = simd_make_float3((c & 1u) ? bmax.x : bmin.x,
                                         (c & 2u) ? bmax.y : bmin.y,
                                         (c & 4u) ? bmax.z : bmin.z);
        simd_float3 w = origin + x * p.x + y * p.y + z * p.z;
        *outMin = simd_min(*outMin, w);
        *outMax = simd_max(*outMax, w);
    }
}

void bs_photon_bounds(const BsMeshMeta *metas, NSUInteger metaCount,
                      const BsObject *objects, NSUInteger count, bool moving,
                      simd_float4 *outCaster, simd_float3 *outSceneMin, simd_float3 *outSceneMax) {
    *outCaster = (simd_float4){0};
    *outSceneMin = (simd_float3){0};
    *outSceneMax = (simd_float3){0};
    if (!metas || !objects || count == 0) return;
    simd_float3 cmin = simd_make_float3(INFINITY, INFINITY, INFINITY);
    simd_float3 cmax = simd_make_float3(-INFINITY, -INFINITY, -INFINITY);
    simd_float3 smin = cmin, smax = cmax;
    bool anyCaster = false, anyScene = false;
    for (NSUInteger k = 0; k < count; ++k) {
        const BsObject *o = &objects[k];
        const float kind = o->finish.w;
        if (kind == BS_DRAW_BOUNCE_CARD || bs_trace_is_field(kind, o->lamp.w)) continue;
        const bool panelLight = kind == BS_DRAW_SOFTBOX || kind == BS_DRAW_STUDIO_LIGHT ||
                                kind == BS_DRAW_DIFFUSER || kind == BS_DRAW_SILK;
        if (panelLight && o->cone.y > 0.f) continue; // cast_shadow == false
        const uint32_t mi = (uint32_t)o->finish.z;
        if (mi >= metaCount) continue;
        const BsMeshMeta *mm = &metas[mi];
        expand_box(mm->bmin, mm->bmax, o->x.xyz, o->y.xyz, o->z.xyz, o->origin.xyz, &smin, &smax);
        if (moving && o->closeOrigin.w > 0.f)
            expand_box(mm->bmin, mm->bmax, o->closeX.xyz, o->closeY.xyz, o->closeZ.xyz,
                       o->closeOrigin.xyz, &smin, &smax);
        anyScene = true;
        // Ordinary shadow-casting transmissive dielectrics (excluding Pane3D/optical_shell).
        if (kind == BS_DRAW_INSTANCE && o->medium.w > 1.f && o->lamp.w > 0.f) {
            expand_box(mm->bmin, mm->bmax, o->x.xyz, o->y.xyz, o->z.xyz, o->origin.xyz, &cmin, &cmax);
            if (moving && o->closeOrigin.w > 0.f)
                expand_box(mm->bmin, mm->bmax, o->closeX.xyz, o->closeY.xyz, o->closeZ.xyz,
                           o->closeOrigin.xyz, &cmin, &cmax);
            anyCaster = true;
        }
    }
    if (anyScene) {
        *outSceneMin = smin;
        *outSceneMax = smax;
    }
    if (anyCaster) {
        simd_float3 center = 0.5f * (cmin + cmax);
        float radius = 0.5f * simd_length(cmax - cmin);
        if (isfinite(radius) && radius > 0.f)
            *outCaster = simd_make_float4(center, radius);
    }
}

id<MTLBuffer> bs_photon_hash_buffer(void) {
    return g_hasShot ? g_causticHash : nil;
}

static bool ensure_photon_tex(id<MTLTexture> __strong *tex, uint32_t w, uint32_t h) {
    if (!*tex || (*tex).width != w || (*tex).height != h)
        *tex = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h,
                                MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead, 1);
    return *tex != nil;
}

static void bind_photon_scene(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> ce, BsAccel tree,
                              const BsTrace *frame, const BsTraceBank *bank) {
    bs_trace_accel_wait(cb, ce);
    [ce setAccelerationStructure:tree atBufferIndex:0];
    if (tree) [ce useResource:tree usage:MTLResourceUsageRead];
    NSArray<BsAccel> *list = frame->burnMeshes ?: bank->meshes;
    const NSUInteger n = list.count;
    id<MTLResource> __unsafe_unretained buf[256];
    for (NSUInteger off = 0; off < n; off += 256u) {
        const NSUInteger chunk = MIN(n - off, (NSUInteger)256u);
        [list getObjects:(id __unsafe_unretained *)buf range:NSMakeRange(off, chunk)];
        [ce useResources:buf count:chunk usage:MTLResourceUsageRead];
    }
    [ce setBuffer:frame->burnVertices ?: bank->vertices offset:0 atIndex:1];
    [ce setBuffer:frame->groomIndices ?: bank->indices offset:0 atIndex:2];
    [ce setBuffer:frame->spheres.combinedObjects ?: frame->objects offset:0 atIndex:3];
    [ce setBytes:frame->camera length:sizeof(frame->camera) atIndex:4];
    bs_maps_bind(ce);
}

static float compute_sun_dist(const BsTrace *frame, simd_float3 sunDir) {
    const simd_float3 center = frame->causticCaster.xyz;
    const float r = frame->causticCaster.w;
    const simd_float3 smin = frame->sceneMin, smax = frame->sceneMax;
    const float sceneRadius = 0.5f * simd_length(smax - smin);
    float back = r;
    for (unsigned c = 0; c < 8u; ++c) {
        simd_float3 p = simd_make_float3((c & 1u) ? smax.x : smin.x,
                                         (c & 2u) ? smax.y : smin.y,
                                         (c & 4u) ? smax.z : smin.z);
        float proj = simd_dot(center - p, sunDir);
        if (proj > back) back = proj;
    }
    // Also pad for finite solar-disk jitter so rays always launch outside the scene AABB.
    float pad = fmaxf(0.05f, 0.02f * fmaxf(sceneRadius, r));
    return back + r + pad;
}

static float compute_caustic_cell(const BsTrace *frame, uint32_t h, uint32_t count) {
    const float r = frame->causticCaster.w;
    if (!(r > 0.f)) return 0.f;
    const float extent = 2.f * r;
    const float *c = frame->camera;
    const simd_float3 eye = simd_make_float3(c[BS_CAM_EYE_X], c[BS_CAM_EYE_Y], c[BS_CAM_EYE_Z]);
    const float dist = fmaxf(0.05f, simd_distance(eye, frame->causticCaster.xyz));
    const float pitch = 2.f * c[BS_CAM_TAN_HALF_FOV] * dist / fmaxf(1.f, (float)h);
    // Floor keeps 2D receiver occupancy well under the 1M-slot hash table and
    // prevents sub-pixel cells from starving photons; ceiling keeps focus local.
    const float cellMin = fmaxf(1e-4f, fmaxf(extent / 384.f, 1.5f * pitch));
    const float cellMax = fmaxf(cellMin, extent / 12.f);
    const float target = 6.f * r / sqrtf(fmaxf(1.f, (float)count));
    return fminf(cellMax, fmaxf(cellMin, target));
}

static bool is_caustic_light(const BsObject *o) {
    if (o->lamp.z <= 0.f || simd_reduce_max(o->emit.xyz) <= 0.f) return false;
    return o->finish.w == BS_DRAW_SPOT || o->finish.w == BS_DRAW_DIRECTIONAL;
}

id<MTLCommandBuffer> bs_photon_shoot(id<MTLCommandBuffer> cb, BsAccel tree, BsTrace *frame,
                                     uint32_t w, uint32_t h, bool gpuInfo, double *outMs,
                                     char *err, size_t cap) {
    g_hasShot = false;
    frame->extra.fog2.w = 0.f;
    const BsObject *objects = frame->objects.contents;
    const uint32_t nLights = (uint32_t)frame->camera[BS_CAM_GPU_LIGHT_COUNT];
    const uint32_t count = (uint32_t)frame->camera[BS_CAM_PHOTONS];
    if (count == 0u || !(frame->causticCaster.w > 0.f)) return cb;
    bool anyLight = false;
    for (uint32_t j = 0; j < nLights; ++j) {
        if (is_caustic_light(&objects[j])) { anyLight = true; break; }
    }
    if (!anyLight) return cb;

    const unsigned moving = bs_traversal(frame);
    if (!g_guidePSO[moving] || !g_shootPSO[moving] || !g_gatherPSO) {
        NSString *msl = bs_trace_ray_msl(moving);
        if (!g_guidePSO[moving]) g_guidePSO[moving] = bs_metal_compile_pipeline(msl, @"photon_guide", err, cap);
        if (!g_guidePSO[moving]) return nil;
        if (!g_shootPSO[moving]) g_shootPSO[moving] = bs_metal_compile_pipeline(msl, @"photons", err, cap);
        if (!g_shootPSO[moving]) return nil;
        if (!g_gatherPSO) g_gatherPSO = bs_metal_compile_pipeline(msl, @"gather_photons", err, cap);
        if (!g_gatherPSO) return nil;
    }

    // A fourth plane counts dispersive arrivals for the chroma filter.
    g_dispersive = false;
    for (NSUInteger i = 0; i < frame->count; ++i) {
        if (objects[i].medium.w > 1.f && objects[i].optic.z > 0.f) {
            g_dispersive = true;
            break;
        }
    }
    const NSUInteger screenBytes = (NSUInteger)w * h * (g_dispersive ? 4u : 3u) * sizeof(uint32_t);
    const NSUInteger hashBytes = (NSUInteger)kCausticHashSlots * 4u * sizeof(uint32_t);
    if (!g_caustics || g_caustics.length < screenBytes || g_caustics.device != cb.device)
        g_caustics = [cb.device newBufferWithLength:screenBytes options:MTLResourceStorageModePrivate];
    if (!g_causticHash || g_causticHash.length < hashBytes || g_causticHash.device != cb.device)
        g_causticHash = [cb.device newBufferWithLength:hashBytes options:MTLResourceStorageModePrivate];
    if (!g_caustics || !g_causticHash || !ensure_photon_tex(&g_photonGeo, w, h) ||
        !ensure_photon_tex(&g_focusTmp, w, h)) {
        bs_trace_err(err, cap, "Scene3D caustic allocation failed");
        return nil;
    }

    struct timespec t0 = {0};
    if (gpuInfo) clock_gettime(CLOCK_MONOTONIC, &t0);

    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D clear photons", err, cap);
    if (!blit) return nil;
    [blit fillBuffer:g_caustics range:NSMakeRange(0, screenBytes) value:0];
    [blit fillBuffer:g_causticHash range:NSMakeRange(0, hashBytes) value:0];
    [blit endEncoding];

    const BsTraceBank bank = bs_trace_bank();
    id<MTLComputeCommandEncoder> gce = bs_metal_compute(cb, "Scene3D photon guide", err, cap);
    if (!gce) return nil;
    [gce setComputePipelineState:g_guidePSO[moving]];
    bind_photon_scene(cb, gce, tree, frame, &bank);
    [gce setTexture:g_photonGeo atIndex:1];
    [gce dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [gce endEncoding];

    const float cell = compute_caustic_cell(frame, h, count);
    // Bound the worst case by the same number of paths per command buffer.
    const uint32_t chunk = g_dispersive ? kPhotonChunk / 4u : kPhotonChunk;
    const bool chunked = count > chunk;
    id<MTLComputeCommandEncoder> pce = nil;
    for (uint32_t j = 0; j < nLights; ++j) {
        if (!is_caustic_light(&objects[j])) continue;
        float sunDist = 0.f;
        if (objects[j].finish.w == BS_DRAW_DIRECTIONAL)
            sunDist = compute_sun_dist(frame, simd_normalize(objects[j].z.xyz));
        for (uint32_t off = 0; off < count; off += chunk) {
            const uint32_t n = MIN(count - off, chunk);
            if (!pce) {
                pce = bs_metal_compute(cb, "Scene3D transmit photons", err, cap);
                if (!pce) return nil;
                [pce setComputePipelineState:g_shootPSO[moving]];
                bind_photon_scene(cb, pce, tree, frame, &bank);
                [pce setTexture:g_photonGeo atIndex:1];
                [pce setBuffer:g_caustics offset:0 atIndex:10];
                [pce setBuffer:g_causticHash offset:0 atIndex:11];
                [pce setBytes:&frame->extra length:sizeof(frame->extra) atIndex:13];
            } else {
                [pce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            const BsPhotonLaunch launch = {
                .source = j, .offset = off, .count = count, .cell = cell,
                .caster = frame->causticCaster, .sunDist = sunDist, .dispersive = g_dispersive,
            };
            [pce setBytes:&launch length:sizeof(launch) atIndex:8];
            [pce dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (chunked) {
                [pce endEncoding];
                pce = nil;
                if (!bs_metal_finish(cb, "Scene3D photon chunk", err, cap)) return nil;
                cb = [bs_metal_queue() commandBuffer];
                if (!cb) { bs_trace_err(err, cap, "Scene3D command buffer unavailable"); return nil; }
            }
        }
    }
    if (pce) [pce endEncoding];

    if (gpuInfo) {
        if (!chunked) {
            if (!bs_metal_finish(cb, "Scene3D photons", err, cap)) return nil;
            cb = [bs_metal_queue() commandBuffer];
            if (!cb) { bs_trace_err(err, cap, "Scene3D command buffer unavailable"); return nil; }
        }
        struct timespec t1 = {0};
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if (outMs) *outMs += (double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    }

    frame->extra.fog2.w = cell;
    g_hasShot = true;
    return cb;
}

bool bs_photon_gather(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst,
                      char *err, size_t cap) {
    const NSUInteger w = src.width, h = src.height;
    if (!g_hasShot) {
        if (src == dst) return true;
        id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D photon passthrough", err, cap);
        if (!blit) return false;
        [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1)
                    toTexture:dst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        return true;
    }
    // Ping-pong the narrow density pass and optional chroma exchange.
    // Only the last vertical pass composites over src.
    const uint32_t passes = g_dispersive ? 4u : 2u;
    id<MTLTexture> input = src;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        id<MTLTexture> output = (pass & 1u) ? dst : g_focusTmp;
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D gather photons", err, cap);
        if (!ce) return false;
        [ce setComputePipelineState:g_gatherPSO];
        const uint32_t gather[2] = {pass, passes};
        [ce setBytes:gather length:sizeof(gather) atIndex:8];
        [ce setBuffer:g_caustics offset:0 atIndex:10];
        [ce setTexture:src atIndex:0];
        [ce setTexture:g_photonGeo atIndex:1];
        [ce setTexture:input atIndex:2];
        [ce setTexture:output atIndex:3];
        input = output;
        if (!bs_metal_dispatch(ce, w, h)) return false;
    }
    return true;
}

#pragma GCC visibility pop
