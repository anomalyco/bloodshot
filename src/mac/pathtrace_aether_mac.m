// AetherVol: Metal orchestration for up-to-7-level geometric V-cycle multigrid Poisson projection,
// open outflow boundaries, staggered dual-register backward flow maps, Worley-cauliflower
// refinement, 8-mip density pyramid + 8^3 super-voxel majorant, and Spectral Mip-SH-Diffusion.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import "pathtrace_aether_pool.h"
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

enum {
    AeDivOpen, AeSolidInit, AeSolidDown, AeMgSmooth, AeMgRestrict, AeMgProlong, AeProjOpen,
    AeFmPredict, AeFmAccum, AeTexRest, AeCurlTurb, AeRefine, AeBuildMip, AeBuildMaj,
    AeDirectL01, AeMultiCascade, AeClusterSteam, AeZero3, Ae36Capture, Ae36Prefilter, Ae36Blend,
    AeBakeWorley, AeCoupledRefine, AeCoupledInit, AeCoupledGather, AeCoupledSetup,
    AeDiffDown, AeDiffSmooth, AeDiffRestrict, AeDiffProlong, AeCoupledPhi, AeImpactMip, AeCoupledPack, AeExhaustWalk,
    AeArAdvect, AeArMacCormack, AeArReflect, AeStokesSettle, AeViscDiffuse, AeMovingSolids, AeBakeWavelet, AePredictFire, AePipeCount
};
enum { MgLevels = 7 };

typedef struct {
    simd_uint4 dim, coarse;
    simd_float4 meta, lim;
} MgLevel;
static_assert(sizeof(BsAetherUni) == 1392 && alignof(BsAetherUni) == 16 &&
              offsetof(BsAetherUni, mode) == 0 && offsetof(BsAetherUni, albedo) == 16 &&
              offsetof(BsAetherUni, optics) == 32 && offsetof(BsAetherUni, sunDir) == 48 &&
              offsetof(BsAetherUni, sunRad) == 64 && offsetof(BsAetherUni, skyRad) == 80 &&
              offsetof(BsAetherUni, gndRad) == 96 && offsetof(BsAetherUni, pt0Pos) == 112 &&
              offsetof(BsAetherUni, pt0Flux) == 128 && offsetof(BsAetherUni, pt1Pos) == 144 &&
              offsetof(BsAetherUni, pt1Flux) == 160 && offsetof(BsAetherUni, micro) == 176 &&
              offsetof(BsAetherUni, excl) == 192 && offsetof(BsAetherUni, ext) == 1216,
              "BsAetherUni must match MSL AetherUni");
static_assert(sizeof(MgLevel) == 64 && alignof(MgLevel) == 16 &&
              offsetof(MgLevel, dim) == 0 && offsetof(MgLevel, coarse) == 16 &&
              offsetof(MgLevel, meta) == 32 && offsetof(MgLevel, lim) == 48,
              "MgLevel must match MSL MgLevel");

// Shared pipelines and single-solve scratch (plumes integrate sequentially).
typedef struct {
    id<MTLComputePipelineState> pipes[AePipeCount];
    id<MTLTexture> mgP[MgLevels][2], mgRhs[MgLevels], mgSol[MgLevels];
    id<MTLTexture> curlTmp, arU1, arU2, gasTmp, dynShape, sub[8];
    id<MTLTexture> dMip, shL0, shDir, worley, wavelet;
    int solidSlot;
    bool worleyBuilt, waveletBuilt;
} BsAetherState;
static BsAetherState g_ae = { .solidSlot = -1 };
static BsTex3Pool g_aePool = {
    .tag = "aether", .maxEntries = 192u, .maxBytesCap = 1536ull << 20, .minBytesFloor = 256ull << 20, .wsDiv = 16u
};

// Per-plume persistent flow-map registers, cached static MG solids, and output grids.
typedef struct {
    id<MTLTexture> snapF[2], snapG[2], dGas[2][2], dFlow[2][2], texA[2], texB[2];
    id<MTLTexture> mgSol[MgLevels], maj, outDir;
    BsAetherFmSnap fmSnap[BsAetherFmSnapCount];
    id<MTLBuffer> majBounds;
    float majMax;
    bool fmDirty, init, majBoundsValid, solidBuilt;
    uint32_t fmFlip, texPeriod;
    int texStep, solidLevels;
} BsAetherSlot;
static BsAetherSlot g_aeSlots[BS_PLUME_MAX];
static unsigned g_aeActive = 0;

static inline BsAetherSlot *ae_slot(void) {
    BsAetherSlot *s = &g_aeSlots[g_aeActive];
    if (!s->init) { s->majMax = 1.0f; s->fmDirty = true; s->texStep = -1; s->texPeriod = 144u; s->init = true; }
    return s;
}

typedef struct {
    int pass;
    NSUInteger w, h, d;
    const void *b0;
    size_t l0;
    const void *b1;
    size_t l1;
    id<MTLBuffer> b2, b3;
    BsAccel walls;
    id<MTLBuffer> wallFaces;
    const BsPlumeShadow *shadow;
    id<MTLTexture> __unsafe_unretained const *texs;
    NSUInteger ntex;
    NSArray<id<MTLTexture>> *texList;
} BsAeDispatchSpec;

NSString *bs_aether_vol_msl(void) {
    static const char pyro[] = {
#embed "shaders/pathtrace_aether_pyro.metal.inc"
    };
    static const char sim[] = {
#embed "shaders/pathtrace_aether_sim.metal.inc"
    };
    static const char sim_flow[] = {
#embed "shaders/pathtrace_aether_sim_flow.metal.inc"
    };
    static const char refine[] = {
#embed "shaders/pathtrace_aether_refine.metal.inc"
    };
    static const char light[] = {
#embed "shaders/pathtrace_aether_light.metal.inc"
    };
    static const char exhaust[] = {
#embed "shaders/pathtrace_exhaust.metal.inc"
    };
    static const char packets[] = {
#embed "shaders/pathtrace_aether_packets.metal.inc"
    };
    static NSString *s;
    if (!s) s = [@[bs_embed_msl(pyro, sizeof(pyro)), bs_embed_msl(sim, sizeof(sim)), bs_embed_msl(sim_flow, sizeof(sim_flow)), bs_embed_msl(refine, sizeof(refine)), @"#define AE_PREPASS 1", bs_trace_aether(), @"#undef AE_PREPASS",
                    @"struct Vertex { packed_float3 p, n; float2 uv; };", bs_trace_winding(),
                    bs_embed_msl(light, sizeof(light)), bs_embed_msl(exhaust, sizeof(exhaust)),
                    bs_embed_msl(packets, sizeof(packets)), bs_aether_r5_msl()] componentsJoinedByString:@"\n"];
    return s;
}

void bs_aether_r5_forget(void);
static void ae_coupled_forget(void);

void bs_aether_select_slot(unsigned slot) {
    g_aeActive = slot < BS_PLUME_MAX ? slot : 0u;
    BsAetherSlot *s = &g_aeSlots[g_aeActive];
    for (int l = 0; l < MgLevels; ++l) g_ae.mgSol[l] = s->mgSol[l];
    g_ae.solidSlot = s->solidBuilt ? (int)g_aeActive : -1;
    bs_aether_r5_select_slot(g_aeActive);
}

void bs_aether_forget_slot(unsigned slot) {
    if (slot >= BS_PLUME_MAX) return;
    g_aeSlots[slot] = (BsAetherSlot){ .majMax = 1.0f, .fmDirty = true, .init = true, .texStep = -1 };
    if (g_aeActive == slot) for (int l = 0; l < MgLevels; ++l) g_ae.mgSol[l] = nil;
    if (g_ae.solidSlot == (int)slot) g_ae.solidSlot = -1;
    bs_aether_r5_forget_slot(slot);
}

void bs_aether_forget(void) {
    for (int l = 0; l < MgLevels; ++l) {
        g_ae.mgP[l][0] = nil; g_ae.mgP[l][1] = nil;
        g_ae.mgRhs[l] = nil; g_ae.mgSol[l] = nil;
    }
    for (unsigned s = 0; s < BS_PLUME_MAX; ++s)
        g_aeSlots[s] = (BsAetherSlot){ .majMax = 1.0f, .fmDirty = true, .init = true, .texStep = -1 };
    g_ae.curlTmp = nil; g_ae.arU1 = nil; g_ae.arU2 = nil; g_ae.gasTmp = nil; g_ae.dynShape = nil;
    for (int i = 0; i < 8; ++i) g_ae.sub[i] = nil;
    g_ae.dMip = nil; g_ae.shL0 = nil; g_ae.shDir = nil;
    g_ae.worley = nil; g_ae.wavelet = nil;
    g_ae.solidSlot = -1;
    g_ae.worleyBuilt = false; g_ae.waveletBuilt = false;
    ae_coupled_forget();
    bs_tex3_pool_clear(&g_aePool);
    bs_aether_r5_forget();
    bs_plume_shadow_forget();
}

static bool ae_tex(id<MTLTexture> __strong *out, NSUInteger w, NSUInteger h, NSUInteger d,
                   MTLPixelFormat fmt, NSUInteger mips) {
    return bs_tex3_pool_acquire(&g_aePool, out, w, h, d, fmt, mips,
                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
}

static bool ae_tex_r(id<MTLTexture> __strong *out, NSUInteger w, NSUInteger h, NSUInteger d,
                     MTLPixelFormat fmt, NSUInteger mips, bool *changed) {
    return bs_tex3_ensure_private(out, w, h, d, fmt, mips, changed);
}

static NSUInteger ae_mips_for(NSUInteger w, NSUInteger h, NSUInteger d) {
    NSUInteger m = w > h ? (w > d ? w : d) : (h > d ? h : d);
    NSUInteger c = 1;
    while (m > 1 && c < 8) { m >>= 1; c++; }
    return c;
}

static int ae_mg_levels_for(NSUInteger w, NSUInteger h, NSUInteger d) {
    int n = 1;
    while (n < MgLevels && w > 2 && h > 2 && d > 2 && (w > 4 || h > 4 || d > 4)) {
        w = (w + 1) >> 1; h = (h + 1) >> 1; d = (d + 1) >> 1;
        ++n;
    }
    return n;
}

#define AE_TEX(...) .texs = (id<MTLTexture> __unsafe_unretained const[]){ __VA_ARGS__ }, \
    .ntex = (sizeof((id<MTLTexture> __unsafe_unretained const[]){ __VA_ARGS__ }) / sizeof(id<MTLTexture>))

static void ae_enc_dispatch(id<MTLComputeCommandEncoder> ce, const BsAeDispatchSpec *sp) {
    [ce setComputePipelineState:g_ae.pipes[sp->pass]];
    if (sp->b0 && sp->l0) [ce setBytes:sp->b0 length:sp->l0 atIndex:0];
    if (sp->b1 && sp->l1) [ce setBytes:sp->b1 length:sp->l1 atIndex:1];
    if (sp->b2) [ce setBuffer:sp->b2 offset:0 atIndex:2];
    if (sp->b3) [ce setBuffer:sp->b3 offset:0 atIndex:3];
    if (sp->pass == AeCoupledInit) bs_maps_bind(ce);
    for (NSUInteger i = 0; i < sp->ntex; ++i)
        [ce setTexture:sp->texs[i] atIndex:i];
    if (sp->pass == AeMgSmooth || sp->pass == AeMgRestrict) {
        // Uniform 4x4x4 threadgroups required for cooperative shared-memory halo loads on boundary cells.
        [ce dispatchThreadgroups:MTLSizeMake((sp->w + 3) / 4, (sp->h + 3) / 4, (sp->d + 3) / 4)
           threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
    } else {
        [ce dispatchThreads:MTLSizeMake(sp->w, sp->h, sp->d) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
    }
}

static bool ae_dispatch(id<MTLCommandBuffer> cb, const BsAeDispatchSpec *sp, char *err, size_t cap) {
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol", err, cap);
    if (!ce) return false;
    if (sp->shadow) {
        bs_plume_shadow_bind(cb, ce, sp->shadow, sp->b3);
    } else if (sp->walls) {
        bs_trace_accel_wait(cb, ce);
        [ce setAccelerationStructure:sp->walls atBufferIndex:4];
        const uint32_t hasFaces=sp->wallFaces!=nil;
        [ce setBuffer:sp->wallFaces ?: sp->b2 offset:0 atIndex:5];
        [ce setBytes:&hasFaces length:sizeof(hasFaces) atIndex:6];
        [ce useResource:sp->walls usage:MTLResourceUsageRead];
    }
    BsAeDispatchSpec enc = *sp;
    id<MTLTexture> __unsafe_unretained buf[24];
    if (sp->texList) {
        NSUInteger n = sp->texList.count < 24 ? sp->texList.count : 24;
        for (NSUInteger i = 0; i < n; ++i)
            buf[i] = sp->texList[i];
        enc.texs = buf;
        enc.ntex = n;
    }
    ae_enc_dispatch(ce, &enc);
    [ce endEncoding];
    return true;
}

static bool ae_gen_mips(id<MTLCommandBuffer> cb, id<MTLTexture> tex, char *err, size_t cap) {
    if (tex.mipmapLevelCount <= 1) return true;
    id<MTLBlitCommandEncoder> bl = bs_metal_blit(cb, "AetherVol mip", err, cap);
    if (!bl) return false;
    [bl generateMipmapsForTexture:tex];
    [bl endEncoding];
    return true;
}

static bool ae_copy3(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst, char *err, size_t cap) {
    id<MTLBlitCommandEncoder> bl = bs_metal_blit(cb, "AetherVol copy", err, cap);
    if (!bl) return false;
    [bl copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(src.width, src.height, src.depth)
              toTexture:dst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl endEncoding];
    return true;
}

bool bs_aether_init(const BsFireBox *box, unsigned flags, unsigned mode,
                    bool hasMoving, bool hasSettle, bool hasVisc, char *err, size_t cap) {
    static NSString *const names[AePipeCount] = {
        @"ae_diverge_open", @"ae_solid_init", @"ae_solid_down", @"ae_mg_smooth", @"ae_mg_restrict",
        @"ae_mg_prolong", @"ae_project_open", @"ae_fm_predict", @"ae_fm_accum", @"ae_tex_rest", @"ae_curl_turb",
        @"ae_refine", @"ae_build_density_mip", @"ae_build_majorant", @"ae_direct_l01",
        @"ae_multi_cascade", @"ae_cluster_steam", @"ae_zero3", @"ae36_capture", @"ae36_prefilter",
        @"ae36_blend", @"ae_bake_worley", @"ae_coupled_refine", @"ae_coupled_init", @"ae_coupled_gather",
        @"ae_coupled_setup", @"ae_coupled_down", @"ae_r5_smooth", @"ae_r5_restrict", @"ae_r5_prolong",
        @"ae_coupled_phi", @"ae_impact_mip", @"ae_coupled_pack", @"ae_exhaust_walk",
        @"ae_ar_advect", @"ae_ar_maccormack", @"ae_ar_reflect", @"ae_stokes_settle",
        @"ae_visc_diffuse", @"ae_apply_moving_solids", @"ae_bake_wavelet", @"predict_fire"
    };
    if (!g_ae.pipes[AePredictFire] &&
        !bs_plume_compile_pipelines("aether", names, AePipeCount, g_ae.pipes, err, cap)) {
        return false;
    }
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    bool solChanged = false, fmChanged = false, majChanged = false, worleyChanged = false, waveChanged = false;
    BsAetherSlot *sl = ae_slot();
    if (!(flags & BsPlumeImpact) && ((flags & BsPlumeAetherSimMask) || hasMoving || hasSettle || hasVisc)) {
        NSUInteger lw = w, lh = h, ld = d;
        int levels = (flags & BsPlumeMultigrid) ? ae_mg_levels_for(w, h, d) : 1;
        for (int l = 0; l < levels; ++l) {
            if (!ae_tex(&g_ae.mgP[l][0], lw, lh, ld, MTLPixelFormatR32Float, 1) ||
                !ae_tex(&g_ae.mgP[l][1], lw, lh, ld, MTLPixelFormatR32Float, 1) ||
                !ae_tex(&g_ae.mgRhs[l], lw, lh, ld, MTLPixelFormatR32Float, 1) ||
                !ae_tex_r(&sl->mgSol[l], lw, lh, ld, MTLPixelFormatR32Float, 1, &solChanged))
                goto oom;
            g_ae.mgSol[l] = sl->mgSol[l];
            lw = (lw + 1) >> 1; lh = (lh + 1) >> 1; ld = (ld + 1) >> 1;
        }
        for (int l = levels; l < MgLevels; ++l) { sl->mgSol[l] = nil; g_ae.mgSol[l] = nil; }
        if (solChanged || sl->solidLevels != levels) { sl->solidBuilt = false; sl->solidLevels = levels; }
        g_ae.solidSlot = sl->solidBuilt ? (int)g_aeActive : -1;
    }
    if (!(flags & BsPlumeImpact) && (flags & BsPlumeFlowMap)) {
        for (int k = 0; k < 2; ++k) {
            if (!ae_tex_r(&sl->snapF[k], w, h, d, MTLPixelFormatRGBA16Float, 1, &fmChanged) ||
                !ae_tex_r(&sl->snapG[k], w, h, d, MTLPixelFormatRGBA16Float, 1, &fmChanged) ||
                !ae_tex_r(&sl->dGas[k][0], w, h, d, MTLPixelFormatRGBA16Float, 1, &fmChanged) ||
                !ae_tex_r(&sl->dGas[k][1], w, h, d, MTLPixelFormatRGBA16Float, 1, &fmChanged) ||
                !ae_tex_r(&sl->dFlow[k][0], w, h, d, MTLPixelFormatRGBA16Float, 1, &fmChanged) ||
                !ae_tex_r(&sl->dFlow[k][1], w, h, d, MTLPixelFormatRGBA16Float, 1, &fmChanged) ||
                !ae_tex_r(&sl->texA[k], w, h, d, MTLPixelFormatRGBA16Float, 1, &fmChanged) ||
                !ae_tex_r(&sl->texB[k], w, h, d, MTLPixelFormatRGBA16Float, 1, &fmChanged))
                goto oom;
        }
        if (fmChanged) {
            sl->fmDirty = true; sl->fmFlip = 0; sl->texStep = -1;
            for (unsigned k = 0; k < BsAetherFmSnapCount; ++k) sl->fmSnap[k] = (BsAetherFmSnap){0};
        }
    }
    if (!(flags & BsPlumeImpact) && ((flags & BsPlumeScaleInvariant) || hasMoving || hasSettle || hasVisc)) {
        if (!ae_tex(&g_ae.curlTmp, w, h, d, MTLPixelFormatRGBA16Float, 1)) goto oom;
    }
    if (!(flags & BsPlumeImpact) && (flags & BsPlumeAdvectReflect)) {
        if (!ae_tex(&g_ae.arU1, w, h, d, MTLPixelFormatRGBA16Float, 1) ||
            !ae_tex(&g_ae.arU2, w, h, d, MTLPixelFormatRGBA16Float, 1)) goto oom;
    }
    if (!(flags & BsPlumeImpact) && (hasMoving || hasSettle || hasVisc)) {
        if (!ae_tex(&g_ae.gasTmp, w, h, d, MTLPixelFormatRGBA16Float, 1)) goto oom;
    }
    if (!(flags & BsPlumeImpact) && hasMoving) {
        if (!ae_tex(&g_ae.dynShape, w, h, d, MTLPixelFormatRGBA32Float, 1)) goto oom;
    }
    if (mode > 0) {
        NSUInteger mips = ae_mips_for(w, h, d);
        if (!ae_tex(&g_ae.dMip, w, h, d, MTLPixelFormatRGBA16Float, mips) ||
            !ae_tex_r(&sl->maj, (w + 3) / 4, (h + 3) / 4, (d + 3) / 4,
                      (flags & BsPlumeCoupled) ? MTLPixelFormatRG16Float : MTLPixelFormatR16Float, 1, &majChanged) ||
            ((!(flags & BsPlumeCoupled) || mode == 2) &&
             (!ae_tex(&g_ae.shL0, w, h, d, MTLPixelFormatRGBA16Float, mips) ||
              !ae_tex(&g_ae.shDir, w, h, d, MTLPixelFormatRGBA16Float, mips))) ||
            !ae_tex_r(&sl->outDir, w, h, d, MTLPixelFormatRGBA16Float, 1, NULL) ||
            (!(flags & BsPlumeCoupled) && !ae_tex_r(&g_ae.worley, 64, 64, 64, MTLPixelFormatRG8Unorm, 1, &worleyChanged)))
            goto oom;
        if (!bs_shared_buf_ensure(&sl->majBounds, 6 * sizeof(uint32_t))) goto oom;
        if (majChanged) { sl->majMax = 1.0f; sl->majBoundsValid = false; }
        if (worleyChanged) g_ae.worleyBuilt = false;
        if (!(flags & BsPlumeCoupled) && (flags & BsPlumeWaveletTurb)) {
            if (!ae_tex_r(&g_ae.wavelet, 64, 64, 64, MTLPixelFormatRGBA16Float, 1, &waveChanged)) goto oom;
            if (waveChanged) g_ae.waveletBuilt = false;
        }
    }
    if (!(flags & BsPlumeCoupled) && mode == BS_PLUME_RENDER_NEUMANN_P1 && !bs_aether_r5_init(box, err, cap)) {
        bs_aether_forget();
        return false;
    }
    return true;
oom:
    bs_aether_forget();
    bs_err_set(err, cap, "AetherVol: 3D texture allocation failed");
    return false;
}

void bs_aether_reset_flowmap(id<MTLCommandBuffer> cb, const BsFireBox *box) {
    (void)cb; (void)box;
    BsAetherSlot *sl = ae_slot();
    sl->fmDirty = true; sl->fmFlip = 0; sl->texStep = -1;
}

bool bs_aether_fm_save(id<MTLCommandBuffer> cb, unsigned snapIdx, int tick, bool bothTex, char *err, size_t cap) {
    BsAetherSlot *sl = ae_slot();
    if (snapIdx >= BsAetherFmSnapCount || !sl->snapF[0] || sl->fmDirty || tick < 1) {
        bs_err_set(err, cap, "AetherVol: invalid flow-map checkpoint save");
        return false;
    }
    return bs_aether_fm_snap_save(cb, &sl->fmSnap[snapIdx], sl->snapF, sl->snapG, sl->dGas, sl->dFlow,
                                  sl->texA, sl->texB, sl->fmFlip & 1u, tick, bothTex, err, cap);
}

bool bs_aether_fm_restore(id<MTLCommandBuffer> cb, unsigned snapIdx, int tick, bool bothTex, char *err, size_t cap) {
    BsAetherSlot *sl = ae_slot();
    if (snapIdx >= BsAetherFmSnapCount || !sl->snapF[0] || tick < 1) {
        bs_err_set(err, cap, "AetherVol: invalid flow-map checkpoint restore");
        return false;
    }
    if (!bs_aether_fm_snap_restore(cb, &sl->fmSnap[snapIdx], sl->snapF, sl->snapG, sl->dGas, sl->dFlow,
                                   sl->texA, sl->texB, tick, bothTex, err, cap)) return false;
    sl->fmDirty = false; sl->fmFlip = 0u; sl->texStep = tick;
    return true;
}

static bool ae_ensure_solids(id<MTLCommandBuffer> cb, id<MTLTexture> shape, char *err, size_t cap) {
    BsAetherSlot *as = ae_slot();
    bool isDyn = (shape == g_ae.dynShape);
    if (!isDyn && g_ae.solidSlot == (int)g_aeActive && as->solidBuilt) return true;
    as->solidBuilt = false; g_ae.solidSlot = -1;
    id<MTLTexture> s0 = g_ae.mgSol[0];
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeSolidInit, .w = s0.width, .h = s0.height, .d = s0.depth,
            .texList = @[shape, s0],
        }, err, cap)) return false;
    for (int l = 1; l < MgLevels && g_ae.mgSol[l]; ++l) {
        id<MTLTexture> sl = g_ae.mgSol[l];
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeSolidDown, .w = sl.width, .h = sl.height, .d = sl.depth,
                .texList = @[g_ae.mgSol[l - 1], sl],
            }, err, cap)) return false;
    }
    as->solidBuilt = !isDyn;
    g_ae.solidSlot = isDyn ? -1 : (int)g_aeActive;
    return true;
}

bool bs_aether_clear_fuel(id<MTLCommandBuffer> cb, id<MTLTexture> field, char *err, size_t cap) {
    return ae_dispatch(cb, &(BsAeDispatchSpec){
        .pass = AeZero3, .w = field.width, .h = field.height, .d = field.depth, .texList = @[field],
    }, err, cap);
}

#import "pathtrace_aether_pyro.h"

static bool ae_step_once(id<MTLCommandBuffer> cb, const BsAetherStepSpec *sp,
                         const BsAeSubMeta *sm, char *err, size_t cap) {
    const BsFireBox *box = sp->box;
    const int step = sp->step;
    const unsigned flags = sp->flags;
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    bool open = (flags & BsPlumeOpenBounds) != 0;
    MgLevel ml = {
        simd_make_uint4((uint32_t)w, (uint32_t)h, (uint32_t)d, (uint32_t)step),
        simd_make_uint4(0, 0, 0, 0),
        simd_make_float4(open ? 1.0f : 0.0f, 6.0f / 7.0f, (flags & BsPlumeSteamOnly) ? 1.0f : 0.0f, 0.0f),
        simd_make_float4((float)w, (float)h, (float)d, 0.0f)
    };
    BsAetherSlot *sl = ae_slot();
    uint32_t tk = (uint32_t)step % 24u;
    if (flags & BsPlumeFlowMap) {
        bool resetFm = sl->fmDirty || step == 1;
        if (resetFm) {
            for (int k = 0; k < 2; ++k) {
                if (!bs_aether_clear_fuel(cb, sl->texA[k], err, cap) ||
                    !bs_aether_clear_fuel(cb, sl->texB[k], err, cap)) return false;
                for (int p = 0; p < 2; ++p) {
                    if (!bs_aether_clear_fuel(cb, sl->dGas[k][p], err, cap) ||
                        !bs_aether_clear_fuel(cb, sl->dFlow[k][p], err, cap)) return false;
                }
            }
            sl->fmDirty = false;
            sl->fmFlip = 0;
            sl->texStep = -1;
        }
        if (resetFm || tk == 0u) {
            if (!ae_copy3(cb, sp->flowA, sl->snapF[0], err, cap) ||
                !ae_copy3(cb, sp->gasA, sl->snapG[0], err, cap)) return false;
        }
        if (resetFm || tk == 12u) {
            if (!ae_copy3(cb, sp->flowA, sl->snapF[1], err, cap) ||
                !ae_copy3(cb, sp->gasA, sl->snapG[1], err, cap)) return false;
        }
        uint32_t r = sl->fmFlip & 1u;
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeFmPredict, .w = w, .h = h, .d = d,
                .b0 = box, .l0 = sizeof(*box), .b1 = &ml, .l1 = sizeof(ml),
                .texList = @[sp->flowA, sp->gasA, sp->adv, sp->movGas, sp->spin, sp->restA0, sp->restB0, sp->restA1, sp->restB1,
                             sl->snapF[0], sl->snapG[0], sl->snapF[1], sl->snapG[1],
                             sl->dGas[0][r], sl->dGas[1][r], sl->dFlow[0][r], sl->dFlow[1][r]],
            }, err, cap)) return false;
        MgLevel tml = ml;
        tml.dim.w = (uint32_t)sm->texTick;
        tml.coarse.x = sl->texPeriod ? sl->texPeriod : 144u;
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeTexRest, .w = w, .h = h, .d = d,
                .b0 = box, .l0 = sizeof(*box), .b1 = &tml, .l1 = sizeof(tml),
                .texList = @[sp->flowA, sm->texAIn, sm->texBIn, sm->texAOut, sm->texBOut],
            }, err, cap)) return false;
    } else if (sm->predTick > 0) {
        BsFireBox predBox = *box;
        predBox.clock.y = -(float)sm->predTick;
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AePredictFire, .w = w, .h = h, .d = d,
                .b0 = &predBox, .l0 = sizeof(predBox),
                AE_TEX(sp->flowA, sp->gasA, sp->adv, sp->movGas, sp->spin,
                       sp->restA0, sp->restB0, sp->restA1, sp->restB1),
            }, err, cap)) return false;
    }
    if ((flags & BsPlumeAdvectReflect) && !ae_advect_reflect_vel(cb, sp, &ml, open, err, cap)) return false;
    // Run legacy react_fire kernel for buoyancy, jet injection, combustion, and fuel/smoke emission
    {
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol react", err, cap);
        if (!ce) return false;
        [ce setComputePipelineState:sp->reactPipe];
        [ce setBytes:box length:sizeof(*box) atIndex:0];
        NSArray<id<MTLTexture>> *args = @[sp->flowA, sp->gasA, sp->skinA, sp->adv, sp->movGas, sp->spin, sp->shape,
                                          sp->prov, sp->gasB, sp->skinB, sp->ashA, sp->ashB, sp->p1];
        for (NSUInteger j = 0; j < args.count; ++j)
            [ce setTexture:args[j] atIndex:j];
        [ce dispatchThreads:MTLSizeMake(w, h, d) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
        [ce endEncoding];
    }
    id<MTLTexture> uProv = sp->prov;
    if (flags & BsPlumeScaleInvariant) {
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeCurlTurb, .w = w, .h = h, .d = d,
                .b0 = box, .l0 = sizeof(*box), .b1 = &ml, .l1 = sizeof(ml),
                .texList = @[sp->prov, sp->gasB, sp->shape, g_ae.curlTmp],
            }, err, cap)) return false;
        uProv = g_ae.curlTmp;
    }
    if (!(flags & BsPlumeCoupled) && box->solver.z > 0.0f) {
        if (!ae_run_stokes_settle(cb, sp, &uProv, open, err, cap)) return false;
    }
    if (!(flags & BsPlumeCoupled) && sp->viscosity > 0.0f) {
        if (!ae_run_viscosity(cb, sp, &uProv, open, err, cap)) return false;
    }
    id<MTLTexture> activeShape = sp->shape;
    bool hasMoving = (sp->meshVel != nil) || (sp->moving && sp->moving->meta.x > 0u);
    if (hasMoving) {
        if (!ae_run_moving_solids(cb, sp, &uProv, &activeShape, err, cap)) return false;
    } else if (!ae_ensure_solids(cb, activeShape, err, cap)) {
        return false;
    }
    if (!ae_solve_pressure(cb, box, &ml, flags, open, false,
                           uProv, sp->gasB, activeShape, sp->p1, sp->flowB,
                           2, 12, err, cap)) return false;
    if (flags & BsPlumeFlowMap) {
        uint32_t r = sl->fmFlip & 1u, wn = 1u - r;
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeFmAccum, .w = w, .h = h, .d = d,
                .b0 = box, .l0 = sizeof(*box), .b1 = &ml, .l1 = sizeof(ml),
                .texList = @[sp->flowA, sp->adv, sp->flowB, sp->movGas, sp->gasB,
                             sl->dGas[0][r], sl->dGas[1][r], sl->dGas[0][wn], sl->dGas[1][wn],
                             sl->dFlow[0][r], sl->dFlow[1][r], sl->dFlow[0][wn], sl->dFlow[1][wn]],
            }, err, cap)) return false;
        sl->fmFlip ^= 1u;
    }
    return true;
}

// Convert shape.rest_period_s into an even outer-tick cycle (>= 8) so staggered
// A/B resets stay exact even during CFL substepping (0 = legacy 144 ticks).
static inline uint32_t ae_tex_rest_period(const BsFireBox *box) {
    float perS = box->ext.shape4.x;
    if (!(perS > 0.0f) || !(box->grid.w > 0.0f)) return 144u;
    float raw = roundf(perS / box->grid.w);
    if (!isfinite(raw) || raw < 8.0f) return 8u;
    if (raw > 4096.0f) return 4096u;
    return ((uint32_t)raw + 1u) & ~1u;
}

bool bs_aether_step(id<MTLCommandBuffer> cb, const BsAetherStepSpec *sp, char *err, size_t cap) {
    BsAetherSlot *sl = ae_slot();
    sl->texPeriod = ae_tex_rest_period(sp->box);
    int n = ae_cfl_substeps(sp->box, sp->flags);
    if (n > 1) return ae_run_substeps(cb, sp, n, err, cap);
    bool isFm = (sp->flags & BsPlumeFlowMap) != 0;
    int tr = (sp->step - 1) & 1, tw = sp->step & 1;
    BsAeSubMeta sm = {
        .texTick = sp->step,
        .texAIn = isFm ? sl->texA[tr] : nil, .texBIn = isFm ? sl->texB[tr] : nil,
        .texAOut = isFm ? sl->texA[tw] : nil, .texBOut = isFm ? sl->texB[tw] : nil,
    };
    if (!ae_step_once(cb, sp, &sm, err, cap)) return false;
    if (isFm) sl->texStep = sp->step;
    return true;
}

#import "pathtrace_aether_coupled.h"

#import "pathtrace_aether_shade.h"

#pragma GCC visibility pop
