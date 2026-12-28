// The traversal tags select static, rigid or deforming geometry. Everything else is a value
// specialization of the same path integrator, keyed by the exposure's contents.
#import "pathtrace_internal.h"
#import "pathtrace_cache.h"
#import <CommonCrypto/CommonDigest.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#pragma GCC visibility push(hidden)

// The host, MSL and cache all use this ordering. Auxiliary kernels share the
// scattering functions but keep runtime feature tests (no required constants).
static const char *const names[] = {
    "has_volumetrics", "has_corona", "has_photons", "has_probes",
    "has_glass", "has_motion", "has_regolith", "has_water", "has_coat",
    "has_film", "has_maps", "has_dispersion", "has_medium", "has_weather",
    "has_stars", "has_sun", "has_dome", "has_di", "has_temporal",
    "has_filter", "has_adaptive", "has_knee", "has_procedural",
    "has_lights", "has_split", "has_bounces", "has_standard", "has_panes", "has_thermal",
    "has_subsurface", "has_fiber", "has_local_light", "has_alpha", "has_holdout", "has_cryo", "has_fuzz", "has_pom",
        "has_mat_ext", "has_hetero_medium", "has_null_medium_tlas", "has_light_tree"
};
enum {
    Fields = sizeof(names) / sizeof(names[0]),
    FieldsCap = 64,
    // Reserve indices 0..63 for feature booleans so new flags never shift fixed constants.
    FcWhite = FieldsCap,
    FcLanes,
    FcRuntime,
    FcTies,
    FcStudioMis,
    FcAovMask,
    FcWritePrimary,
    FcSpheres,
    FcFlatLoop,
    FcPlanarLights,
    PipeCacheCap = 48,
    ArchiveVersion = 3,
};
static_assert(Fields <= FieldsCap);

typedef struct {
    uint64_t features;
    uint64_t flags;
} BsTraceKey;
static_assert(sizeof(BsTraceKey) == 16);

typedef struct {
    uint64_t hi;
    uint64_t lo;
} BsDigest128;

static inline bool trace_key_equal(BsTraceKey a, BsTraceKey b) {
    return a.features == b.features && a.flags == b.flags;
}

typedef struct {
    uint64_t mask;
    unsigned motion, lanes, aovMask;
    bool deforming, white, generic, ties, studioMIS;
    bool writePrimary, hasSpheres, surfaceOnly, flatLoop, planarLights, needOrder;
} BsTraceKeySpec;

typedef struct {
    id<MTLDevice> dev;
    BsTraceKey key;
    uint64_t tick;
    BsTraceProgram *val;
} BsPipeCacheEntry;

typedef struct {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    BsDigest128 digest;
} BsPipeLibEntry;

typedef struct {
    BsPipeCacheEntry cache[PipeCacheCap];
    BsPipeLibEntry libs[BsTraversalCount][2];
    id<MTLDevice> configuredDev;
    uint64_t clock;
    uint64_t archiveSeq;
} BsPipelineState;
static BsPipelineState g_pipe;

static_assert(((BsAovDefault | BsAovMedia | BsAovLightGroups) >> 23) == 0);
static inline BsTraceKey trace_key_make(const BsTraceKeySpec *sp) {
    uint64_t flags = ((uint64_t)(sp->motion & 3u) << 0)
                   | ((uint64_t)(sp->deforming ? 1u : 0u) << 2)
                   | ((uint64_t)(sp->white ? 1u : 0u) << 3)
                   | ((uint64_t)(sp->generic ? 1u : 0u) << 4)
                   | ((uint64_t)(sp->ties ? 1u : 0u) << 5)
                   | ((uint64_t)(sp->studioMIS ? 1u : 0u) << 6)
                   | ((uint64_t)sp->aovMask << 7)
                   | ((uint64_t)(sp->hasSpheres ? 1u : 0u) << 30)
                   | ((uint64_t)(sp->writePrimary ? 1u : 0u) << 31)
                   | ((uint64_t)(sp->lanes & 0xffu) << 32)
                   | ((uint64_t)(sp->surfaceOnly ? 1u : 0u) << 40)
                   | ((uint64_t)(sp->flatLoop ? 1u : 0u) << 41)
                   | ((uint64_t)(sp->planarLights ? 1u : 0u) << 42)
                   | ((uint64_t)(sp->needOrder ? 1u : 0u) << 43);
    return (BsTraceKey){ .features = sp->mask, .flags = flags };
}

NSString *bs_trace_constants(void) {
    NSMutableString *s=[NSMutableString stringWithString:@"#if SPECIALIZE\n"];
    for (unsigned i=0;i<Fields;++i)
        [s appendFormat:@"constant bool %s [[function_constant(%u)]];\n",names[i],i];
    [s appendFormat:@"constant bool white_reference [[function_constant(%u)]];\n"
                     "constant uint sample_lanes [[function_constant(%u)]];\n"
                     "constant bool runtime_features [[function_constant(%u)]];\n"
                     "constant bool has_ties [[function_constant(%u)]];\n"
                     "constant bool studio_mis [[function_constant(%u)]];\n"
                     "constant uint aov_mask [[function_constant(%u)]];\n"
                     "constant bool write_primary [[function_constant(%u)]];\n"
                     "constant bool has_spheres [[function_constant(%u)]];\n"
                     "constant bool flat_loop [[function_constant(%u)]];\n"
                     "constant bool planar_lights [[function_constant(%u)]];\n#else\n",
                     (unsigned)FcWhite,(unsigned)FcLanes,(unsigned)FcRuntime,
                     (unsigned)FcTies,(unsigned)FcStudioMis,(unsigned)FcAovMask,(unsigned)FcWritePrimary,
                     (unsigned)FcSpheres,(unsigned)FcFlatLoop,(unsigned)FcPlanarLights];
    for (unsigned i=0;i<Fields;++i)
        [s appendFormat:@"constant bool %s=true;\n",names[i]];
    [s appendString:@"constant bool white_reference=false;\nconstant uint sample_lanes=1;\n"
                     "constant bool runtime_features=true;\nconstant bool has_ties=true;\n"
                     "constant bool studio_mis=false;\nconstant uint aov_mask=0;\n"
                     "constant bool write_primary=false;\nconstant bool has_spheres=false;\n"
                     "constant bool flat_loop=false;\nconstant bool planar_lights=false;\n"
                     "#endif\n"];
    [s appendFormat:@"constant bool write_aov=(aov_mask & %uu)!=0;\n"
                     "constant bool write_volume=(aov_mask & %uu)!=0;\n"
                     "constant bool write_sky=(aov_mask & %uu)!=0;\n"
                     "constant bool write_transmittance=(aov_mask & %uu)!=0;\n"
                     "constant bool write_matte=(aov_mask & %uu)!=0;\n"
                     "constant bool write_light_groups=(aov_mask & %uu)!=0;\n",
                     BsAovDefault,BsAovVolume,BsAovSky,BsAovTransmittance,BsAovMatte,BsAovLightGroups];
    [s appendFormat:@"constant uint kBsGroom=0x%08xu;\n"
                     "constant uint kBsPaint=0x%08xu;\n"
                     "constant uint kBsTwoPoses=0x%08xu;\n"
                     "constant uint kBsCountMask=0x%08xu;\n",
                     (unsigned)BS_SPAN_GROOM,(unsigned)BS_SPAN_PAINT,
                     (unsigned)BS_SPAN_MOVING,(unsigned)BS_SPAN_COUNT_MASK];
    return s;
}

// Exposures without thermal/aether plumes or cryo fields use the lean surface
// library (no thermal/cryo bindings and inlined path()). The all-features
// control stays on the full library so parity tests compare both tiers.
static bool trace_surface_only(const BsTrace *f) {
    if (f->control & BsControlGeneric) return false;
    return f->plume == nil && f->cryo.lo.w <= 0.f && !f->mediums.active && f->aether.gndRad.w <= 0.f;
}

static bool has_star_or_dispersion(const BsTrace *f) {
    const BsObject *objects=f->objects.contents;
    for (NSUInteger i=0;i<f->count;++i) {
        const BsObject *o=objects+i;
        if (o->finish.w==BS_DRAW_STAR || (o->medium.w>1 && o->optic.z>0)) return true;
    }
    const BsObject *spObjs=(const BsObject *)f->spheres.objectsData.bytes;
    for (NSUInteger i=0;i<f->spheres.cloudCount;++i)
        if (spObjs[i].medium.w>1 && spObjs[i].optic.z>0) return true;
    return false;
}

// Fixed-budget multi-bounce surface shots flatten the sample and bounce loops
// on one lane per pixel (preserving exact serial s = 0..spp-1 deposit order)
// so terminated paths refill instead of stalling behind deep-bounce peers.
static bool trace_flat_loop(const BsTrace *f) {
    const float *c=f->camera;
    if (!trace_surface_only(f) || f->viewerBatch || (f->control & ~BsControlLinear) ||
        f->studioMIS || (f->aovMask & (BsAovMedia | BsAovLightGroups)) || f->primary != nil ||
        c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_GPU_OCCULTER_AA] || c[BS_CAM_OPAQUE_SPP] ||
        c[BS_CAM_ADAPTIVE_ERROR] || c[BS_CAM_EDGE_BUDGET] || c[BS_CAM_SPLIT_GLASS] ||
        c[BS_CAM_DENOISE_PASSES] || c[BS_CAM_BOUNCES] <= 1 || c[BS_CAM_SPP] < 4) return false;
    return !has_star_or_dispersion(f);
}

// Spatial shots can gather four consecutive paths in the original order,
// including compacted multi-wave adaptive refinement (excluding media/primary
// AOVs, which stay on the scalar loop). Keep spectral packets and auxiliary
// estimators on their established schedules.
static bool spatial_quartet(const BsTrace *f) {
    const float *c=f->camera;
    if ((f->control & ~BsControlLinear) || f->studioMIS || c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_GPU_OCCULTER_AA] ||
        c[BS_CAM_OPAQUE_SPP] || (c[BS_CAM_ADAPTIVE_ERROR] && ((f->aovMask & (BsAovMedia | BsAovLightGroups)) || f->primary != nil)) ||
        c[BS_CAM_DI_CANDIDATES] ||
        c[BS_CAM_PHOTONS] || c[BS_CAM_EDGE_BUDGET] || c[BS_CAM_PROBE_ITERS] ||
        c[BS_CAM_SPP]<16 || c[BS_CAM_SPP]!=(float)(unsigned)c[BS_CAM_SPP] || ((unsigned)c[BS_CAM_SPP]&3u)) return false;
    return !has_star_or_dispersion(f);
}

// Cohorts run samples of the SAME pixel. No adaptive decisions or partial
// spectral packets cross a cohort boundary. Every lane owns a complete path.
unsigned bs_trace_lanes(const BsTrace *frame) {
    const float *c=frame->camera;
    // A two-ray sky borders a 64–1024-ray limb. Cohorts redistribute
    // the same plasma quadrature over idle lanes behind the first two.
    if (!c[BS_CAM_HISTORY_COUNT] && c[BS_CAM_GPU_OCCULTER_AA]>0 && !frame->studioMIS &&
        !c[BS_CAM_ADAPTIVE_ERROR] && !c[BS_CAM_OPAQUE_SPP] &&
        c[BS_CAM_SPP]>=1 && c[BS_CAM_SPP]<0x1p32f && c[BS_CAM_SPP]==(float)(unsigned)c[BS_CAM_SPP] &&
        ((unsigned)c[BS_CAM_SPP]==2u || !((unsigned)c[BS_CAM_SPP]&7u)) &&
        c[BS_CAM_EDGE_BUDGET]>=64 && c[BS_CAM_EDGE_BUDGET]<0x1p32f &&
        c[BS_CAM_EDGE_BUDGET]==(float)(unsigned)c[BS_CAM_EDGE_BUDGET] &&
        !((unsigned)c[BS_CAM_EDGE_BUDGET]&7u)) return 8;
    if (trace_flat_loop(frame)) return 1u;
    if (spatial_quartet(frame)) {
        const char *noQ=getenv("BLOODSHOT_NO_QUARTET");
        return (noQ && noQ[0]!='\0' && strcmp(noQ,"0")!=0) ? 1u : 4u;
    }
    if (!c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_ADAPTIVE_ERROR] || c[BS_CAM_SPP]<16) return 1;
    unsigned alignment=(unsigned)c[BS_CAM_SPP] | (unsigned)c[BS_CAM_OPAQUE_SPP] | (unsigned)c[BS_CAM_EDGE_BUDGET];
    const BsObject *o=frame->objects.contents;
    const BsObject *spO=(const BsObject *)frame->spheres.objectsData.bytes;
    for (NSUInteger i=0;i<frame->count+frame->spheres.cloudCount;++i) {
        const BsObject *m=i<frame->count ? o+i : spO+(i-frame->count);
        if (m->medium.w>1 && m->optic.z>0) {
            alignment|=((unsigned)c[BS_CAM_SPP]+2)/3 | ((unsigned)c[BS_CAM_EDGE_BUDGET]+2)/3;
            break;
        }
    }
    return MIN(16u,alignment & -alignment);
}

static uint64_t features(const BsTrace *frame, bool *outAlpha, bool *outSphereEmit) {
    const float *c=frame->camera;
    const BsObject *list=frame->objects.contents;
    bool glass=false, panes=false, coat=false, film=false, water=false, regolith=false, maps=false;
    bool subsurface=false, fiber=false, alpha=false, holdout=false, fuzz=false, pom=false;
    bool standard=false, stars=false, corona=false, dispersion=false, medium=false, weather=false, procedural=false;
    const BsObject *spList=(const BsObject *)frame->spheres.objectsData.bytes;
    const NSUInteger totalObjs=frame->count+frame->spheres.cloudCount;
    for (NSUInteger i=0;i<totalObjs;++i) {
        const BsObject *m=i<frame->count ? list+i : spList+(i-frame->count);
        if (m->finish.w==BS_DRAW_LENS || m->finish.w==BS_DRAW_CRYO || m->finish.w==BS_DRAW_FOG) continue;
        stars|=m->finish.w==BS_DRAW_STAR;
        corona|=m->finish.w==BS_DRAW_STAR && (simd_reduce_max(m->cone)>0 || m->optic.w>0);
        standard|=m->finish.w==BS_DRAW_INSTANCE;
        subsurface|=m->finish.w==BS_DRAW_INSTANCE && (m->closeZ.w>0 || simd_reduce_max(m->media.xyz)>0);
        fiber|=m->finish.w==BS_DRAW_INSTANCE && m->cone.w==6;
        fuzz|=m->finish.w==BS_DRAW_INSTANCE && m->fuzz.w>0;
        pom|=m->finish.w==BS_DRAW_INSTANCE && m->aux_maps.z>0 && m->aux_maps.w>0;
        regolith|=m->finish.w==BS_DRAW_REGOLITH;
        glass|=m->medium.w>1 && m->finish.w!=BS_DRAW_PANE;
        panes|=m->finish.w==BS_DRAW_PANE || m->finish.w==BS_DRAW_OPTICAL_SHELL ||
            (m->finish.w==BS_DRAW_INSTANCE && ((uint32_t)m->origin.w & BS_DRAW_TRANSPARENT_SHADOWS_BIT)!=0u);
        dispersion|=m->medium.w>1 && m->optic.z>0;
        alpha|=bs_alpha_binding(m)!=0;
        holdout|=fabsf(m->pbr.w)>BS_DRAW_HOLDOUT_BIT;
        medium|=(m->medium.w>1 || m->finish.w==BS_DRAW_STAR) && bs_scatter_rate(m)>0;
        water|=m->x.w>0;
        coat|=m->finish.x>0;
        film|=(m->finish.x>0 || m->medium.w>1) && m->film.x>0;
        maps|=simd_reduce_max(m->maps.xyz)>0 || simd_reduce_max(m->pbr.xyz)>0 || m->y.w>0 || m->scatter.w>0 ||
            (m->finish.w==BS_DRAW_INSTANCE && simd_reduce_max(m->aux_maps.xyz)>0);
        maps|=(m->span.y&BsPaint)!=0; // linear paint after the vertex poses
        maps|=(m->finish.w==BS_DRAW_REGOLITH || m->finish.w==BS_DRAW_POINT_LIGHT) && m->lamp.y>0;
        weather|=m->z.w>0;
        procedural|=(m->finish.w==BS_DRAW_INSTANCE || m->finish.w==BS_DRAW_TERRAIN) && (m->finish.y>0 || m->detail.w>0);
    }
    if (frame->matExt.hasPriority) glass=true;
    const bool matExt=frame->matExt.extCount>0u;
    if (matExt) {
        const uint32_t pb=frame->matExt.presentUnion;
        maps|=pb!=0u || frame->matExt.woven;
        panes|=frame->matExt.hasSheer;
        coat|=(pb&BS_MAT_EXT_BIT_CLEARCOAT)!=0u;
        film|=(pb&BS_MAT_EXT_BIT_FILM_THICKNESS_NM)!=0u;
        fuzz|=(pb&BS_MAT_EXT_BIT_FUZZ_WEIGHT)!=0u;
        pom|=(pb&BS_MAT_EXT_BIT_HEIGHT_SCALE)!=0u;
        weather|=(pb&BS_MAT_EXT_BIT_WEATHERING)!=0u || (frame->matExt.weatherUnion&BS_WEATHER_SURFACE_MASK)!=0u;
        procedural|=(pb&BS_MAT_EXT_BIT_WEAR)!=0u;
        subsurface|=(pb&BS_MAT_EXT_BIT_SUBSURFACE)!=0u;
    }
    bool active[]={
        c[BS_CAM_AIR_SIGMA_S]>0 || c[BS_CAM_AIR_SIGMA_A]>0,corona,c[BS_CAM_PHOTONS]>0,c[BS_CAM_PROBE_ITERS]>0,
        glass,frame->transforms!=nil || c[BS_CAM_CLOSE_TAN_HALF_FOV]>0,regolith,water,coat,
        film,maps,dispersion,medium,weather,
        stars,c[BS_CAM_GPU_SUN_INDEX]>0,c[BS_CAM_HDRI_PROB]>0,c[BS_CAM_DI_CANDIDATES]>0,c[BS_CAM_HISTORY_COUNT]>0,
        c[BS_CAM_DENOISE_PASSES]>0,c[BS_CAM_ADAPTIVE_ERROR]>0 && c[BS_CAM_MIN_SPP]<c[BS_CAM_SPP],c[BS_CAM_FIREFLY_LIMIT]>0,procedural,
        c[BS_CAM_GPU_LIGHT_COUNT]>0,c[BS_CAM_SPLIT_GLASS]>0,c[BS_CAM_BOUNCES]>1,standard,panes,frame->plume!=nil,subsurface,fiber,
        frame->localLight.x>0 || frame->localLight.w>0 || frame->extra.fog0.x>0,alpha,holdout,frame->cryo.lo.w>0,fuzz,pom,matExt,frame->mediums.active,frame->mediums.tlasNulls,frame->lightTree!=nil
    };
    static_assert(sizeof(active)/sizeof(active[0])==Fields);
    bool sphereEmit=false;
    for (NSUInteger i=0;i<frame->spheres.cloudCount;++i) {
        const BsObject *m=spList+i;
        if (m->medium.w<=1.f && m->pbr.y==0.f && simd_reduce_max(m->emit.xyz)>0.f) { sphereEmit=true; break; }
    }
    if (outAlpha) *outAlpha=alpha;
    if (outSphereEmit) *outSphereEmit=sphereEmit;
    uint64_t mask=0;
    for (unsigned i=0;i<Fields;++i)
        if (active[i] || (frame->control&BsControlGeneric)) mask|=1ull<<i;
    return mask;
}

static BsDigest128 source_digest(id<MTLDevice> device, unsigned motion,
                                 bool surfaceOnly, uint64_t mathMode,
                                 uint64_t mathFP, NSString *source) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const char tag[] = "bm-trace-archive-v3";
    CC_SHA256_Update(&ctx, tag, (CC_LONG)sizeof(tag));
    const uint64_t meta[6] = {
        (uint64_t)ArchiveVersion,
        device.registryID,
        (uint64_t)motion,
        mathMode,
        mathFP,
        (uint64_t)(surfaceOnly ? 1u : 0u),
    };
    CC_SHA256_Update(&ctx, meta, (CC_LONG)sizeof(meta));
    const char *devName = device.name.UTF8String;
    if (!devName) devName = "";
    CC_SHA256_Update(&ctx, devName, (CC_LONG)(strlen(devName) + 1));
    char osver[64] = {0};
    size_t oslen = sizeof(osver) - 1;
    if (sysctlbyname("kern.osversion", osver, &oslen, NULL, 0) == 0 && oslen > 0)
        CC_SHA256_Update(&ctx, osver, (CC_LONG)oslen);
    const uint8_t sep = 0xffu;
    CC_SHA256_Update(&ctx, &sep, 1);
    const char *utf8 = source.UTF8String;
    if (utf8) {
        size_t len = strlen(utf8);
        uint64_t len64 = (uint64_t)len;
        CC_SHA256_Update(&ctx, &len64, (CC_LONG)sizeof(len64));
        const uint8_t *p = (const uint8_t *)utf8;
        while (len > 0) {
            size_t chunk = len > (size_t)UINT32_MAX ? (size_t)UINT32_MAX : len;
            CC_SHA256_Update(&ctx, p, (CC_LONG)chunk);
            p += chunk;
            len -= chunk;
        }
    }
    uint8_t out[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(out, &ctx);
    BsDigest128 d = {0, 0};
    memcpy(&d.hi, out, sizeof(d.hi));
    memcpy(&d.lo, out + sizeof(d.hi), sizeof(d.lo));
    return d;
}

// A disk cache is optional and disabled by BLOODSHOT_NO_CACHE. Key the file by
// SHA-256 of the entire shader source, device, OS build, compile options and
// the full 128-bit specialization key. Never depend on it being present.
static NSURL *archive_path(BsDigest128 source, BsTraceKey key) {
    char dir[PATH_MAX], path[PATH_MAX];
    if (!bs_cache_dir(dir, sizeof(dir))) return nil;
    int n = snprintf(path, sizeof(path), "%s/trace-%016llx%016llx-%016llx-%016llx.metallib",
                     dir,
                     (unsigned long long)source.hi, (unsigned long long)source.lo,
                     (unsigned long long)key.features, (unsigned long long)key.flags);
    if (n <= 0 || (size_t)n >= sizeof(path)) return nil;
    return [NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil];
}

static id<MTLComputePipelineState> build(id<MTLDevice> device, id<MTLFunction> fn,
                                         id<MTLFunction> order, id<MTLFunction> sphereIsect,
                                         NSURL *url, NSError **err) {
    MTLComputePipelineDescriptor *p=[MTLComputePipelineDescriptor new];
    p.computeFunction=fn;
    if (order || sphereIsect) {
        MTLLinkedFunctions *links=[MTLLinkedFunctions linkedFunctions];
        if (order && sphereIsect) links.functions=@[order,sphereIsect];
        else links.functions=order ? @[order] : @[sphereIsect];
        p.linkedFunctions=links;
    }
    if (!url) return [device newComputePipelineStateWithDescriptor:p options:MTLPipelineOptionNone reflection:nil error:err];
    struct stat st;
    const char *dst = url.fileSystemRepresentation;
    if (!dst) return [device newComputePipelineStateWithDescriptor:p options:MTLPipelineOptionNone reflection:nil error:err];
    bool existed = stat(dst, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
    MTLBinaryArchiveDescriptor *desc=[MTLBinaryArchiveDescriptor new];
    if (existed) desc.url=url;
    id<MTLBinaryArchive> archive=[device newBinaryArchiveWithDescriptor:desc error:NULL];
    if (existed && archive) {
        p.binaryArchives=@[archive];
        id<MTLComputePipelineState> hit=[device newComputePipelineStateWithDescriptor:p
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:NULL];
        if (hit) return hit;
        p.binaryArchives=@[];
    }
    // Rebuild into a fresh empty archive on miss or corrupt/stale file so we
    // never keep broken entries when atomically replacing the cached path.
    if (!archive || existed) {
        desc.url=nil;
        archive=[device newBinaryArchiveWithDescriptor:desc error:NULL];
    }
    if (archive && [archive addComputePipelineFunctionsWithDescriptor:p error:NULL]) {
        NSURL *parent = url.URLByDeletingLastPathComponent;
        const char *dir = parent.fileSystemRepresentation;
        char tmpPath[PATH_MAX];
        int tn = dir ? snprintf(tmpPath, sizeof(tmpPath), "%s/.trace-%ld-%llu-%u.tmp",
                                dir, (long)getpid(), (unsigned long long)++g_pipe.archiveSeq, (unsigned)arc4random()) : -1;
        if (tn > 0 && (size_t)tn < sizeof(tmpPath)) {
            NSURL *tmp = [NSURL fileURLWithFileSystemRepresentation:tmpPath isDirectory:NO relativeToURL:nil];
            // Concurrent film processes may populate the same key; always unlink on failure.
            if (![archive serializeToURL:tmp error:NULL] || rename(tmpPath, dst) != 0)
                unlink(tmpPath);
        }
        p.binaryArchives=@[archive];
    }
    return [device newComputePipelineStateWithDescriptor:p options:MTLPipelineOptionNone reflection:nil error:err];
}

@implementation BsTraceProgram
@end

BsTraceProgram *bs_trace_pipeline(const BsTrace *frame, char *err, size_t cap) {
    id<MTLDevice> device=bs_metal_device();
    if (!device) {
        bs_err_set(err,cap,"MTLCreateSystemDefaultDevice returned nil");
        return nil;
    }
    if (g_pipe.configuredDev != device) {
        g_pipe.configuredDev = device;
        if (@available(macOS 13.3,*)) device.shouldMaximizeConcurrentCompilation=YES;
    }
    unsigned motion=bs_traversal(frame);
    if (motion >= BsTraversalCount) {
        bs_err_set(err,cap,"invalid Scene3D traversal mode");
        return nil;
    }
    bool white=(frame->control&BsControlWhite)!=0;
    bool generic=(frame->control&BsControlGeneric)!=0;
    bool hasAlpha=false, sphereEmit=false;
    uint64_t mask=features(frame,&hasAlpha,&sphereEmit);
    bool surfaceOnly=trace_surface_only(frame);
    bool flatLoop=trace_flat_loop(frame);
    unsigned lanes=bs_trace_lanes(frame);
    bool ties=frame->hasTies;
    bool writePrimary=frame->primary!=nil;
    bool hasSpheres=frame->spheres.totalCount>0u;
    bool needOrder=ties || hasAlpha || generic || (motion!=0u && frame->mediums.tlasNulls);
    bool planarLights=!generic && frame->planarLightsOnly && !sphereEmit;
    unsigned tier=surfaceOnly ? 1u : 0u;
    // Keep the same camera reduction for every media subset. Specializing
    // individual channels can drop color components on Metal. The bound
    // textures still select which layers to store.
    unsigned aovMask=frame->aovMask;
    if (aovMask&BsAovMedia) aovMask|=BsAovMedia;
    if (aovMask&BsAovLightGroups) aovMask|=BsAovLightGroups;
    BsTraceKey key = trace_key_make(&(BsTraceKeySpec){
        .mask = mask, .motion = motion, .lanes = lanes, .aovMask = aovMask,
        .deforming = frame->deforming, .white = white, .generic = generic,
        .ties = ties, .studioMIS = frame->studioMIS, .writePrimary = writePrimary,
        .hasSpheres = hasSpheres, .surfaceOnly = surfaceOnly, .flatLoop = flatLoop,
        .planarLights = planarLights, .needOrder = needOrder,
    });
    for (int i=0;i<PipeCacheCap;++i) {
        BsPipeCacheEntry *e=&g_pipe.cache[i];
        if (e->val && e->dev==device && trace_key_equal(e->key,key)) {
            e->tick=++g_pipe.clock;
            return e->val;
        }
    }
    NSError *failure=nil;
    BsPipeLibEntry *slot=&g_pipe.libs[motion][tier];
    if (!slot->lib || slot->dev!=device) {
        NSString *body=surfaceOnly ? bs_trace_surface_msl(motion) : bs_trace_ray_msl(motion);
        NSString *source=[@"#define SPECIALIZE 1\n" stringByAppendingString:body];
        // Function constants may remove branches, never reassociate a
        // radiance sum. Keep the same transcendental implementations.
        MTLCompileOptions *options=[MTLCompileOptions new];
        uint64_t mathMode=0, mathFP=0;
        if (@available(macOS 15.0,*)) {
            options.mathMode=MTLMathModeSafe;
            options.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsFast;
            mathMode=(uint64_t)options.mathMode;
            mathFP=(uint64_t)options.mathFloatingPointFunctions;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled=NO;
#pragma clang diagnostic pop
            mathMode=0;
            mathFP=1;
        }
        id<MTLLibrary> lib=[device newLibraryWithSource:source options:options error:&failure];
        if (!lib) {
            bs_err_set_ns(err,cap,"compiling the specialized ray library",failure);
            return nil;
        }
        *slot=(BsPipeLibEntry){
            .dev=device, .lib=lib,
            .digest=source_digest(device,motion,surfaceOnly,mathMode,mathFP,source),
        };
    }
    MTLFunctionConstantValues *values=[MTLFunctionConstantValues new];
    for (unsigned i=0;i<Fields;++i) {
        bool value=((mask>>i)&1ull)!=0;
        [values setConstantValue:&value type:MTLDataTypeBool atIndex:i];
    }
    [values setConstantValue:&white type:MTLDataTypeBool atIndex:FcWhite];
    [values setConstantValue:&lanes type:MTLDataTypeUInt atIndex:FcLanes];
    [values setConstantValue:&generic type:MTLDataTypeBool atIndex:FcRuntime];
    [values setConstantValue:&ties type:MTLDataTypeBool atIndex:FcTies];
    [values setConstantValue:&frame->studioMIS type:MTLDataTypeBool atIndex:FcStudioMis];
    [values setConstantValue:&aovMask type:MTLDataTypeUInt atIndex:FcAovMask];
    [values setConstantValue:&writePrimary type:MTLDataTypeBool atIndex:FcWritePrimary];
    [values setConstantValue:&hasSpheres type:MTLDataTypeBool atIndex:FcSpheres];
    [values setConstantValue:&flatLoop type:MTLDataTypeBool atIndex:FcFlatLoop];
    [values setConstantValue:&planarLights type:MTLDataTypeBool atIndex:FcPlanarLights];
    id<MTLLibrary> lib=slot->lib;
    id<MTLFunction> fn=[lib newFunctionWithName:@"trace_paths" constantValues:values error:&failure];
    // BsControlLinear only switches output readback; BsControlGeneric and BsControlWhite
    // (and every derived constant, tier, lane count, and linked function) are encoded in key.
    const unsigned cachedControl = BsControlLinear | BsControlGeneric | BsControlWhite;
    NSURL *url=(frame->control & ~cachedControl) ? nil : archive_path(slot->digest,key);
    id<MTLFunction> order=needOrder ? [lib newFunctionWithName:@"first_face"] : nil;
    id<MTLFunction> sphereFn=hasSpheres ? [lib newFunctionWithName:@"isect_sphere"] : nil;
    id<MTLComputePipelineState> pso=fn && (!needOrder || order) &&
        (!hasSpheres || sphereFn) ? build(device,fn,order,sphereFn,url,&failure) : nil;
    if (!pso) {
        bs_err_set_ns(err,cap,"specializing Scene3D trace_paths",failure);
        return nil;
    }
    if (pso.threadExecutionWidth!=32) {
        bs_err_set(err,cap,"Scene3D ray packets require 32-wide SIMD groups");
        return nil;
    }
    // The table contains a function handle from this exact specialization.
    // Omitted when neither coplanar ties nor alpha masks are active.
    id<MTLIntersectionFunctionTable> table=nil;
    if (order) {
        MTLIntersectionFunctionTableDescriptor *d=[MTLIntersectionFunctionTableDescriptor new];
        d.functionCount=1;
        id<MTLFunctionHandle> handle=[pso functionHandleWithFunction:order];
        table=[pso newIntersectionFunctionTableWithDescriptor:d];
        if (!handle || !table) {
            bs_err_set(err,cap,"Scene3D intersection order unavailable");
            return nil;
        }
        [table setFunction:handle atIndex:0];
    }
    id<MTLIntersectionFunctionTable> sphereTable=nil;
    if (hasSpheres) {
        MTLIntersectionFunctionTableDescriptor *sd=[MTLIntersectionFunctionTableDescriptor new];
        sd.functionCount=1;
        id<MTLFunctionHandle> sh=[pso functionHandleWithFunction:sphereFn];
        sphereTable=[pso newIntersectionFunctionTableWithDescriptor:sd];
        if (!sh || !sphereTable) {
            bs_err_set(err,cap,"Scene3D sphere intersection table unavailable");
            return nil;
        }
        [sphereTable setFunction:sh atIndex:0];
    }
    BsTraceProgram *program=[BsTraceProgram new];
    program.state=pso;
    program.order=table;
    program.sphereIft=sphereTable;
    program.surfaceOnly=surfaceOnly;
    program.flatLoop=flatLoop;
    int victim=0;
    uint64_t oldest=UINT64_MAX;
    for (int i=0;i<PipeCacheCap;++i) {
        if (!g_pipe.cache[i].val) { victim=i; break; }
        if (g_pipe.cache[i].tick<oldest) { oldest=g_pipe.cache[i].tick; victim=i; }
    }
    g_pipe.cache[victim]=(BsPipeCacheEntry){ .dev=device, .key=key, .tick=++g_pipe.clock, .val=program };
    return program;
}
#pragma GCC visibility pop
