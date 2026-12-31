// Traversal tags select instance and primitive motion. Everything else is a value
// specialization of the same path integrator, keyed by the exposure's contents.
#import "pathtrace_internal.h"
#import "pathtrace_cache.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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
    "has_mat_ext", "has_hetero_medium", "has_null_medium_tlas", "has_light_tree",
    "has_small_light_pick", "has_thin_glass", "has_shadow_groups", "has_srt",
    "has_instance_motion", "has_diffuse_transmission", "has_rough_glass",
    "has_light_scale", "has_partial_metal", "has_spot_lights", "has_point_lights",
    "has_dir_lights", "has_diffuse_rough", "has_multi_small_lights",
    "has_wide_tri", "has_aniso", "has_spec_tint", "has_coat_tint",
    "has_soft_panels", "has_one_sided_lights"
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
    FcSplitTlas,
    PipeCacheCap = 48,
    ArchiveVersion = 3,
};
static_assert(Fields <= FieldsCap);

typedef struct {
    uint64_t features;
    uint64_t flags;
} BsTraceKey;
static_assert(sizeof(BsTraceKey) == 16);

static inline bool trace_key_equal(BsTraceKey a, BsTraceKey b) {
    return a.features == b.features && a.flags == b.flags;
}

typedef struct {
    uint64_t mask;
    unsigned motion, lanes, aovMask;
    bool white, generic, ties, studioMIS;
    bool writePrimary, hasSpheres, surfaceOnly, flatLoop, planarLights, needOrder, splitTlas;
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
    BsMetalDigest digest;
} BsPipeLibEntry;

typedef struct {
    BsPipeCacheEntry cache[PipeCacheCap];
    // Slot 0: full (default opt), 1: surface-only (default opt), 2: full generic (size opt).
    BsPipeLibEntry libs[BsTraversalCount][3];
    id<MTLDevice> configuredDev;
    uint64_t clock;
} BsPipelineState;
static BsPipelineState g_pipe;

static_assert(((BsAovDefault | BsAovMedia | BsAovLightGroups) >> 23) == 0);
static inline BsTraceKey trace_key_make(const BsTraceKeySpec *sp) {
    uint64_t flags = ((uint64_t)(sp->motion & 3u) << 0)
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
                   | ((uint64_t)(sp->needOrder ? 1u : 0u) << 43)
                   | ((uint64_t)(sp->splitTlas ? 1u : 0u) << 44);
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
                     "constant bool planar_lights [[function_constant(%u)]];\n"
                     "constant bool has_split_tlas [[function_constant(%u)]];\n#else\n",
                     (unsigned)FcWhite,(unsigned)FcLanes,(unsigned)FcRuntime,
                     (unsigned)FcTies,(unsigned)FcStudioMis,(unsigned)FcAovMask,(unsigned)FcWritePrimary,
                     (unsigned)FcSpheres,(unsigned)FcFlatLoop,(unsigned)FcPlanarLights,(unsigned)FcSplitTlas];
    for (unsigned i=0;i<Fields;++i)
        [s appendFormat:@"constant bool %s=true;\n",names[i]];
    [s appendString:@"constant bool white_reference=false;\nconstant uint sample_lanes=1;\n"
                     "constant bool runtime_features=true;\nconstant bool has_ties=true;\n"
                     "constant bool studio_mis=false;\nconstant uint aov_mask=0;\n"
                     "constant bool write_primary=false;\nconstant bool has_spheres=false;\n"
                     "constant bool flat_loop=false;\nconstant bool planar_lights=false;\nconstant bool has_split_tlas=false;\n"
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
    [s appendFormat:@"constant uint kSmallLightPickMax=%uu;\nconstant uint kPanelLoopMax=%uu;\n",
                     (unsigned)BsSmallLightPickMax, (unsigned)BsPanelLoopMax];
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
    bool glass=false, panes=false, coat=false, film=false, anyFilmNm=false, water=false, regolith=false, maps=false;
    bool subsurface=false, fiber=false, alpha=false, holdout=false, fuzz=false, pom=false;
    bool thinGlass=false, shadowGroups=false, srt=false, instanceMotion=false;
    bool diffuseTransmission=false, roughGlass=false;
    bool lightScale=false, partialMetal=false, spotLights=false, pointLights=false, dirLights=false, diffuseRough=false;
    bool aniso=false, specTint=false, coatTint=false, softPanels=false, oneSidedLights=false;
    bool standard=false, stars=false, corona=false, dispersion=false, medium=false, weather=false, procedural=false;
    const BsObject *spList=(const BsObject *)frame->spheres.objectsData.bytes;
    const NSUInteger totalObjs=frame->count+frame->spheres.cloudCount;
    for (NSUInteger i=0;i<totalObjs;++i) {
        const BsObject *m=i<frame->count ? list+i : spList+(i-frame->count);
        if (m->finish.w==BS_DRAW_LENS || m->finish.w==BS_DRAW_CRYO || m->finish.w==BS_DRAW_FOG) continue;
        thinGlass|=m->finish.w==BS_DRAW_INSTANCE && m->media.w>0;
        shadowGroups|=m->finish.w>0 && m->cone.w>0;
        srt|=m->closeOrigin.w==BS_MOTION_SRT;
        instanceMotion|=m->closeOrigin.w>0;
        diffuseTransmission|=m->finish.w==BS_DRAW_INSTANCE && m->lamp.z>0;
        roughGlass|=m->finish.w==BS_DRAW_INSTANCE && m->medium.w>1 && m->lamp.y>0;
        {
            const float kw=m->finish.w;
            if (kw==BS_DRAW_SOFTBOX || kw==BS_DRAW_STUDIO_LIGHT || kw==BS_DRAW_DIFFUSER ||
                kw==BS_DRAW_SILK || kw==BS_DRAW_POINT_LIGHT || kw==BS_DRAW_BOUNCE_CARD)
                lightScale|=m->lamp.w!=1.f;
            if (kw==BS_DRAW_BOUNCE_CARD) lightScale|=m->cone.y>0.f;
            spotLights|=kw==BS_DRAW_SPOT;
            pointLights|=kw==BS_DRAW_POINT_LIGHT;
            dirLights|=kw==BS_DRAW_DIRECTIONAL;
            diffuseRough|=kw==BS_DRAW_INSTANCE && m->surface.y>0.f;
            partialMetal|=m->emit.w>0.f && m->emit.w<1.f;
            aniso|=m->optic.x!=0.f;
            specTint|=kw==BS_DRAW_INSTANCE && (m->spec_tint.x!=1.f || m->spec_tint.y!=1.f || m->spec_tint.z!=1.f);
            coatTint|=m->finish.x>0.f && (m->coat.x!=1.f || m->coat.y!=1.f || m->coat.z!=1.f);
            softPanels|=kw==BS_DRAW_DIFFUSER || kw==BS_DRAW_SILK;
            oneSidedLights|=(kw==BS_DRAW_STUDIO_LIGHT || kw==BS_DRAW_BOUNCE_CARD) && m->cone.x>0.f;
        }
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
        // Both coverage tests need candidate traversal, including the tie table
        // and nearest-first motion shadows. Neither can use the split opaque TLAS.
        alpha|=bs_alpha_binding(m)!=0 || (i<frame->count && bs_culls_backfaces(m));
        holdout|=fabsf(m->pbr.w)>BS_DRAW_HOLDOUT_BIT;
        medium|=(m->medium.w>1 || m->finish.w==BS_DRAW_STAR) && bs_scatter_rate(m)>0;
        water|=m->x.w>0;
        coat|=m->finish.x>0;
        anyFilmNm|=m->film.x>0;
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
        film|=(pb&BS_MAT_EXT_BIT_FILM_THICKNESS_NM)!=0u || ((pb&BS_MAT_EXT_BIT_CLEARCOAT)!=0u && anyFilmNm);
        fuzz|=(pb&BS_MAT_EXT_BIT_FUZZ_WEIGHT)!=0u;
        pom|=(pb&BS_MAT_EXT_BIT_HEIGHT_SCALE)!=0u;
        weather|=(pb&BS_MAT_EXT_BIT_WEATHERING)!=0u || (frame->matExt.weatherUnion&BS_WEATHER_SURFACE_MASK)!=0u;
        procedural|=(pb&BS_MAT_EXT_BIT_WEAR)!=0u;
        subsurface|=(pb&BS_MAT_EXT_BIT_SUBSURFACE)!=0u;
    }
    bool active[]={
        c[BS_CAM_AIR_SIGMA_S]>0 || c[BS_CAM_AIR_SIGMA_A]>0,corona,c[BS_CAM_PHOTONS]>0,c[BS_CAM_PROBE_ITERS]>0,
        // has_motion selects camera interpolation only. Moving instances
        // and two-pose geometry have independent traversal and shader keys.
        glass,c[BS_CAM_CLOSE_TAN_HALF_FOV]>0,regolith,water,coat,
        film,maps,dispersion,medium,weather,
        stars,c[BS_CAM_GPU_SUN_INDEX]>0,c[BS_CAM_HDRI_PROB]>0,c[BS_CAM_DI_CANDIDATES]>0,c[BS_CAM_HISTORY_COUNT]>0,
        c[BS_CAM_DENOISE_PASSES]>0,c[BS_CAM_ADAPTIVE_ERROR]>0 && c[BS_CAM_MIN_SPP]<c[BS_CAM_SPP],c[BS_CAM_FIREFLY_LIMIT]>0,procedural,
        c[BS_CAM_GPU_LIGHT_COUNT]>0,c[BS_CAM_SPLIT_GLASS]>0,c[BS_CAM_BOUNCES]>1,standard,panes,frame->plume!=nil,subsurface,fiber,
        frame->localLight.x>0 || frame->localLight.w>0 || frame->extra.fog0.x>0,alpha,holdout,frame->cryo.lo.w>0,fuzz,pom,matExt,frame->mediums.active,frame->mediums.tlasNulls,frame->lightTree!=nil,
        !frame->lightTree && c[BS_CAM_GPU_LIGHT_COUNT]>1 && c[BS_CAM_GPU_LIGHT_COUNT]<=BsSmallLightPickMax,
        thinGlass, shadowGroups, srt, instanceMotion, diffuseTransmission || matExt,
        // The dispatch may override filter_glossy after pipeline selection.
        roughGlass || matExt || frame->extra.fog2.z>0 || getenv("BLOODSHOT_FILTER_GLOSSY")!=NULL,
        lightScale,
        partialMetal || maps || procedural || weather || matExt,
        spotLights, pointLights, dirLights,
        diffuseRough || matExt,
        !frame->lightTree && c[BS_CAM_GPU_LIGHT_COUNT]>2 && c[BS_CAM_GPU_LIGHT_COUNT]<=BsSmallLightPickMax,
        frame->hasWideTri,
        aniso || matExt,
        specTint || matExt,
        coatTint || matExt,
        softPanels, oneSidedLights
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

static BsMetalDigest source_digest(id<MTLDevice> device, unsigned motion,
                                   bool surfaceOnly, uint64_t mathMode,
                                   uint64_t mathFP, uint64_t optLevel, NSString *source) {
    static const char tag[] = "bm-trace-archive-v3";
    // Only mix non-default optimizationLevel so existing specialized archives stay warm.
    const uint64_t meta[7] = {
        (uint64_t)ArchiveVersion,
        device.registryID,
        (uint64_t)motion,
        mathMode,
        mathFP,
        (uint64_t)(surfaceOnly ? 1u : 0u),
        optLevel,
    };
    const size_t metaLen = (optLevel != 0 ? 7u : 6u) * sizeof(uint64_t);
    return bs_metal_source_digest(device, tag, sizeof(tag), meta, metaLen, false, source);
}

// A disk cache is optional and disabled by BLOODSHOT_NO_CACHE. Key the file by
// SHA-256 of the entire shader source, device, OS build, compile options and
// the full 128-bit specialization key. Never depend on it being present.
static NSURL *archive_path(BsMetalDigest source, BsTraceKey key) {
    char dir[PATH_MAX], path[PATH_MAX];
    if (!bs_cache_dir(dir, sizeof(dir))) return nil;
    int n = snprintf(path, sizeof(path), "%s/trace-%016llx%016llx-%016llx-%016llx.metallib",
                     dir,
                     (unsigned long long)source.hi, (unsigned long long)source.lo,
                     (unsigned long long)key.features, (unsigned long long)key.flags);
    if (n <= 0 || (size_t)n >= sizeof(path)) return nil;
    return [NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil];
}

static inline double pso_ms_since(uint64_t t0) {
    return (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0) * 1.0e-6;
}

static MTLComputePipelineDescriptor *trace_pipeline_desc(id<MTLFunction> fn,
                                                         id<MTLFunction> order,
                                                         id<MTLFunction> sphereIsect) {
    MTLComputePipelineDescriptor *p=[MTLComputePipelineDescriptor new];
    p.computeFunction=fn;
    if (order || sphereIsect) {
        MTLLinkedFunctions *links=[MTLLinkedFunctions linkedFunctions];
        if (order && sphereIsect) links.functions=@[order,sphereIsect];
        else links.functions=order ? @[order] : @[sphereIsect];
        p.linkedFunctions=links;
    }
    return p;
}

// Keep radiance sums un-reassociated and FMA contraction expression-local so
// generic and specialized PSOs stay consistent under MTLMathModeRelaxed.
// Gate on macOS 15+ alongside MTLMathModeRelaxed so older OSes stay untouched.
static NSString *trace_source_prefix(void) {
    if (@available(macOS 15.0,*))
        return @"#define SPECIALIZE 1\n#pragma clang fp reassociate(off) contract(on)\n";
    return @"#define SPECIALIZE 1\n";
}

static MTLCompileOptions *trace_compile_options(bool generic, uint64_t *mathMode,
                                                uint64_t *mathFP, uint64_t *optLevel) {
    // Relaxed math lowers strict IEEE divides to fast reciprocals while keeping
    // Inf and NaN semantics intact; trace_source_prefix blocks reassociation and
    // cross-statement FMA. Keep the same transcendental implementations.
    MTLCompileOptions *options=[MTLCompileOptions new];
    *mathMode=0; *mathFP=0; *optLevel=0;
    if (@available(macOS 15.0,*)) {
        options.mathMode=MTLMathModeRelaxed;
        options.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsFast;
        *mathMode=(uint64_t)options.mathMode;
        *mathFP=(uint64_t)options.mathFloatingPointFunctions;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled=NO;
#pragma clang diagnostic pop
        *mathMode=0;
        *mathFP=1;
    }
    // BsControlGeneric enables all feature constants at once for parity
    // checks; size optimization avoids megakernel inlining/unrolling blowup
    // in MTLCompilerService while keeping specialized PSOs on default opt.
    if (generic) {
        if (@available(macOS 13.0,*)) {
            options.optimizationLevel=MTLLibraryOptimizationLevelSize;
            *optLevel=(uint64_t)options.optimizationLevel;
        }
    }
    return options;
}

static id<MTLComputePipelineState> build(id<MTLDevice> device, id<MTLFunction> fn,
                                         id<MTLFunction> order, id<MTLFunction> sphereIsect,
                                         NSURL *url, bool generic, uint32_t stripe,
                                         double libMs, NSError **err) {
    MTLComputePipelineDescriptor *p=trace_pipeline_desc(fn,order,sphereIsect);
    char lockName[32];
    if (generic) snprintf(lockName, sizeof(lockName), ".trace-generic.lock");
    else snprintf(lockName, sizeof(lockName), ".trace-compile-%x.lock", stripe & 15u);
    BsMetalArchiveOpts opts = {
        .log_prefix = generic ? "trace: pso generic=1" : "trace: pso generic=0",
        .lock_name = lockName,
        .tmp_prefix = "trace",
        .lib_ms = libMs,
    };
    id<MTLComputePipelineState> pso = nil;
    return bs_metal_archive_build(device, @[p], url, &opts, &pso, err) ? pso : nil;
}

@implementation BsTraceProgram
@end

static id<MTLIntersectionFunctionTable> order_table(id<MTLComputePipelineState> pso,
                                                    id<MTLFunction> order, char *err, size_t cap) {
    MTLIntersectionFunctionTableDescriptor *d=[MTLIntersectionFunctionTableDescriptor new];
    d.functionCount=1;
    id<MTLFunctionHandle> handle=[pso functionHandleWithFunction:order];
    id<MTLIntersectionFunctionTable> table=[pso newIntersectionFunctionTableWithDescriptor:d];
    if (!handle || !table) {
        bs_err_set(err,cap,"Scene3D intersection order unavailable");
        return nil;
    }
    [table setFunction:handle atIndex:0];
    return table;
}

// Each motion kernel needs a handle from its own pipeline. Static queries
// enumerate candidates inline and keep the ordinary archive path.
BsTraceProgram *bs_trace_aux_pipeline(NSString *source, NSString *kernel, bool moving, char *err, size_t cap) {
    BsTraceProgram *program=[BsTraceProgram new];
    if (!moving) {
        program.state=bs_metal_compile_pipeline(source,kernel,err,cap);
        return program.state ? program : nil;
    }
    id<MTLDevice> dev=bs_metal_device();
    NSError *failure=nil;
    double ms=0;
    id<MTLLibrary> lib=bs_metal_cached_library(dev,source,NULL,&ms,&failure);
    id<MTLFunction> fn=[lib newFunctionWithName:kernel];
    id<MTLFunction> order=[lib newFunctionWithName:@"first_face"];
    if (fn && order) program.state=build(dev,fn,order,nil,nil,true,0,ms,&failure);
    if (!program.state) {
        bs_err_set_ns(err,cap,"Scene3D motion query pipeline unavailable",failure);
        return nil;
    }
    program.order=order_table(program.state,order,err,cap);
    return program.order ? program : nil;
}

bool bs_trace_wants_split_tlas(const BsTrace *frame) {
    if (!frame || bs_traversal(frame) != BsRigid || frame->hasTies || !trace_surface_only(frame))
        return false;
    bool hasAlpha = false, sphereEmit = false;
    (void)features(frame, &hasAlpha, &sphereEmit);
    return !hasAlpha;
}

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
    bool splitTlas=surfaceOnly && !needOrder && motion==BsRigid &&
                   frame->staticTree!=nil && frame->movingTree!=nil;
    unsigned tier=surfaceOnly ? 1u : (generic ? 2u : 0u);
    // Keep the same camera reduction for every media subset. Specializing
    // individual channels can drop color components on Metal. The bound
    // textures still select which layers to store.
    unsigned aovMask=frame->aovMask;
    if (aovMask&BsAovMedia) aovMask|=BsAovMedia;
    if (aovMask&BsAovLightGroups) aovMask|=BsAovLightGroups;
    BsTraceKey key = trace_key_make(&(BsTraceKeySpec){
        .mask = mask, .motion = motion, .lanes = lanes, .aovMask = aovMask,
        .white = white, .generic = generic,
        .ties = ties, .studioMIS = frame->studioMIS, .writePrimary = writePrimary,
        .hasSpheres = hasSpheres, .surfaceOnly = surfaceOnly, .flatLoop = flatLoop,
        .planarLights = planarLights, .needOrder = needOrder, .splitTlas = splitTlas,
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
    if (slot->dev!=device) *slot=(BsPipeLibEntry){ .dev=device };
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    // BsControlLinear only switches output readback; BsControlGeneric and BsControlWhite
    // (and every derived constant, tier, lane count, and linked function) are encoded in key.
    const unsigned cachedControl = BsControlLinear | BsControlGeneric | BsControlWhite;
    const bool canCache = (frame->control & ~cachedControl) == 0 && !bs_cache_disabled();
    NSString *source=nil;
    MTLCompileOptions *options=nil;
    uint64_t mathMode=0, mathFP=0, optLevel=0;
    const bool needDigest = canCache && slot->digest.hi==0 && slot->digest.lo==0;
    if (!slot->lib && (needDigest || !canCache)) {
        NSString *body=surfaceOnly ? bs_trace_surface_msl(motion) : bs_trace_ray_msl(motion);
        source=[trace_source_prefix() stringByAppendingString:body];
        options=trace_compile_options(generic,&mathMode,&mathFP,&optLevel);
        if (needDigest)
            slot->digest=source_digest(device,motion,surfaceOnly,mathMode,mathFP,optLevel,source);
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
    [values setConstantValue:&splitTlas type:MTLDataTypeBool atIndex:FcSplitTlas];
    NSURL *url=canCache ? archive_path(slot->digest,key) : nil;
    double libMs=0.0;
    id<MTLFunction> order=nil, sphereFn=nil;
    id<MTLComputePipelineState> pso=nil;
    // Warm fast path: open the embedded AIR library directly from the binary archive
    // to skip newLibraryWithSource:. Keep slot->lib nil because a per-specialization
    // archive only embeds the functions referenced by that key.
    if (!slot->lib && url) {
        id<MTLLibrary> wlib=bs_metal_archive_open_library(device,url,&libMs);
        if (wlib) {
            NSError *ignored=nil;
            id<MTLFunction> wfn=[wlib newFunctionWithName:@"trace_paths" constantValues:values error:&ignored];
            id<MTLFunction> worder=needOrder ? [wlib newFunctionWithName:@"first_face"] : nil;
            id<MTLFunction> wsphere=hasSpheres ? [wlib newFunctionWithName:@"isect_sphere"] : nil;
            if (wfn && (!needOrder || worder) && (!hasSpheres || wsphere)) {
                MTLComputePipelineDescriptor *p=trace_pipeline_desc(wfn,worder,wsphere);
                const uint64_t tPso=logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
                id<MTLComputePipelineState> hit=nil;
                if (bs_metal_archive_try_load(device,@[p],url,MTLPipelineOptionNone,&hit,NULL) &&
                    (!worder || [hit functionHandleWithFunction:worder]) &&
                    (!wsphere || [hit functionHandleWithFunction:wsphere])) {
                    pso=hit; order=worder; sphereFn=wsphere;
                    if (logInfo)
                        fprintf(stderr,"trace: pso generic=%d hit=warm lib_ms=%.1f pso_ms=%.1f\n",
                                generic ? 1 : 0,libMs,pso_ms_since(tPso));
                }
            }
        }
    }
    if (!pso) {
        if (!slot->lib) {
            const uint64_t tLib = logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
            if (!source) {
                NSString *body=surfaceOnly ? bs_trace_surface_msl(motion) : bs_trace_ray_msl(motion);
                source=[trace_source_prefix() stringByAppendingString:body];
                options=trace_compile_options(generic,&mathMode,&mathFP,&optLevel);
            }
            id<MTLLibrary> lib=[device newLibraryWithSource:source options:options error:&failure];
            if (!lib) {
                bs_err_set_ns(err,cap,"compiling the specialized ray library",failure);
                return nil;
            }
            if (logInfo) libMs=pso_ms_since(tLib);
            slot->lib=lib;
            if (slot->digest.hi==0 && slot->digest.lo==0)
                slot->digest=source_digest(device,motion,surfaceOnly,mathMode,mathFP,optLevel,source);
        }
        id<MTLLibrary> lib=slot->lib;
        id<MTLFunction> fn=[lib newFunctionWithName:@"trace_paths" constantValues:values error:&failure];
        order=needOrder ? [lib newFunctionWithName:@"first_face"] : nil;
        sphereFn=hasSpheres ? [lib newFunctionWithName:@"isect_sphere"] : nil;
        uint32_t stripe=(uint32_t)((key.features ^ (key.features >> 32) ^ key.flags ^ (key.flags >> 32)) & 15u);
        pso=fn && (!needOrder || order) &&
            (!hasSpheres || sphereFn) ? build(device,fn,order,sphereFn,url,generic,stripe,libMs,&failure) : nil;
    }
    if (!pso) {
        char ctx[96];
        snprintf(ctx,sizeof(ctx),"specializing Scene3D trace_paths (features=0x%016llx flags=0x%016llx)",
                 (unsigned long long)key.features,(unsigned long long)key.flags);
        bs_err_set_ns(err,cap,ctx,failure);
        return nil;
    }
    if (pso.threadExecutionWidth!=32) {
        bs_err_set(err,cap,"Scene3D ray packets require 32-wide SIMD groups");
        return nil;
    }
    // The table contains a function handle from this exact specialization.
    id<MTLIntersectionFunctionTable> table=order ? order_table(pso,order,err,cap) : nil;
    if (order && !table) return nil;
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
    program.splitTlas=splitTlas;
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
