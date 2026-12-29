// Included once from pathtrace_aether_mac.m (matching pathtrace_aether_coupled.h).
// Orchestrates shared pressure projection, Zehnder (2018) advection-reflection,
// downward Stokes settling, and moving-obstacle solid/velocity injection.
#pragma once

// Geometric V(2,3)-cycle with Chebyshev-weighted Jacobi smoothing (Adams et al. 2003, JCP 188(2))
// on the 3D 7-point Laplacian: pre/post nodes cover [1/3, 2.02], coarse nodes cover [0.08, 2.02].
// Ordered smallest-omega first to damp Nyquist modes before over-relaxing; strictly deterministic.
static bool ae_vcycle(id<MTLCommandBuffer> cb, bool open, char *err, size_t cap) {
    static const float kPre[2] = { 0.564018f, 1.723128f };
    static const float kPost[3] = { 0.524380f, 0.849858f, 2.240552f };
    static const float kCoarse[4] = { 0.513832f, 0.703629f, 1.473194f, 6.500393f };
    int levels = ae_slot()->solidLevels;
    if (levels < 1) levels = 1;
    if (levels > MgLevels) levels = MgLevels;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol MG", err, cap);
    if (!ce) return false;
    float openF = open ? 1.0f : 0.0f;
    id<MTLTexture> base = g_ae.mgP[0][0];
    simd_float3 n0 = simd_make_float3((float)base.width, (float)base.height, (float)base.depth);
    for (int l = 0; l < levels - 1; ++l) {
        id<MTLTexture> p0 = g_ae.mgP[l][0], pn = g_ae.mgP[l + 1][0];
        float invH = 1.0f / (float)(1u << l);
        MgLevel ml = {
            simd_make_uint4((uint32_t)p0.width, (uint32_t)p0.height, (uint32_t)p0.depth, 0),
            simd_make_uint4((uint32_t)pn.width, (uint32_t)pn.height, (uint32_t)pn.depth, 0),
            simd_make_float4(openF, kPre[0], 0.0f, 0.0f),
            simd_make_float4(n0 * invH, 0.0f)
        };
        for (int s = 0; s < 2; ++s) {
            ml.meta.y = kPre[s];
            ae_enc_dispatch(ce, &(BsAeDispatchSpec){
                .pass = AeMgSmooth, .w = ml.dim.x, .h = ml.dim.y, .d = ml.dim.z, .b0 = &ml, .l0 = sizeof(ml),
                AE_TEX(g_ae.mgP[l][s & 1], g_ae.mgRhs[l], g_ae.mgSol[l], g_ae.mgP[l][1 - (s & 1)]),
            });
        }
        ae_enc_dispatch(ce, &(BsAeDispatchSpec){
            .pass = AeMgRestrict, .w = ml.coarse.x, .h = ml.coarse.y, .d = ml.coarse.z, .b0 = &ml, .l0 = sizeof(ml),
            AE_TEX(g_ae.mgP[l][0], g_ae.mgRhs[l], g_ae.mgSol[l], g_ae.mgRhs[l + 1], g_ae.mgP[l + 1][0]),
        });
    }
    int c = levels - 1;
    MgLevel cm = {
        simd_make_uint4((uint32_t)g_ae.mgP[c][0].width, (uint32_t)g_ae.mgP[c][0].height, (uint32_t)g_ae.mgP[c][0].depth, 0),
        simd_make_uint4(0, 0, 0, 0), simd_make_float4(openF, kCoarse[0], 0.0f, 0.0f),
        simd_make_float4(n0 * (1.0f / (float)(1u << c)), 0.0f)
    };
    for (int s = 0; s < 16; ++s) {
        cm.meta.y = kCoarse[s & 3];
        ae_enc_dispatch(ce, &(BsAeDispatchSpec){
            .pass = AeMgSmooth, .w = cm.dim.x, .h = cm.dim.y, .d = cm.dim.z, .b0 = &cm, .l0 = sizeof(cm),
            AE_TEX(g_ae.mgP[c][s & 1], g_ae.mgRhs[c], g_ae.mgSol[c], g_ae.mgP[c][1 - (s & 1)]),
        });
    }
    for (int l = levels - 2; l >= 0; --l) {
        float invH = 1.0f / (float)(1u << l);
        MgLevel ml = {
            simd_make_uint4((uint32_t)g_ae.mgP[l][0].width, (uint32_t)g_ae.mgP[l][0].height, (uint32_t)g_ae.mgP[l][0].depth, 0),
            simd_make_uint4(0, 0, 0, 0), simd_make_float4(openF, kPost[0], 0.0f, 0.0f),
            simd_make_float4(n0 * invH, 0.0f)
        };
        ae_enc_dispatch(ce, &(BsAeDispatchSpec){
            .pass = AeMgProlong, .w = ml.dim.x, .h = ml.dim.y, .d = ml.dim.z, .b0 = &ml, .l0 = sizeof(ml),
            AE_TEX(g_ae.mgP[l + 1][0], g_ae.mgP[l][0], g_ae.mgSol[l], g_ae.mgP[l][1], g_ae.mgSol[l + 1]),
        });
        for (int s = 1; s <= 3; ++s) {
            ml.meta.y = kPost[s - 1];
            ae_enc_dispatch(ce, &(BsAeDispatchSpec){
                .pass = AeMgSmooth, .w = ml.dim.x, .h = ml.dim.y, .d = ml.dim.z, .b0 = &ml, .l0 = sizeof(ml),
                AE_TEX(g_ae.mgP[l][s & 1], g_ae.mgRhs[l], g_ae.mgSol[l], g_ae.mgP[l][1 - (s & 1)]),
            });
        }
    }
    [ce endEncoding];
    return true;
}

static bool ae_solve_pressure(id<MTLCommandBuffer> cb, const BsFireBox *box, const MgLevel *mlIn,
                              unsigned flags, bool open, bool zeroExpansion,
                              id<MTLTexture> uIn, id<MTLTexture> gas, id<MTLTexture> shape,
                              id<MTLTexture> pulse, id<MTLTexture> uOut,
                              int vcycles, int jacobiSweeps, char *err, size_t cap) {
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    MgLevel ml = *mlIn;
    ml.meta.w = zeroExpansion ? 1.0f : 0.0f;
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeDivOpen, .w = w, .h = h, .d = d,
            .b0 = box, .l0 = sizeof(*box), .b1 = &ml, .l1 = sizeof(ml),
            .texList = @[uIn, gas, shape, g_ae.mgRhs[0], g_ae.mgP[0][0], pulse],
        }, err, cap)) return false;
    if (flags & BsPlumeMultigrid) {
        for (int v = 0; v < vcycles; ++v)
            if (!ae_vcycle(cb, open, err, cap)) return false;
    } else {
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol MG", err, cap);
        if (!ce) return false;
        for (int s = 0; s < jacobiSweeps; ++s) {
            ae_enc_dispatch(ce, &(BsAeDispatchSpec){
                .pass = AeMgSmooth, .w = w, .h = h, .d = d, .b0 = &ml, .l0 = sizeof(ml),
                AE_TEX(g_ae.mgP[0][s & 1], g_ae.mgRhs[0], g_ae.mgSol[0], g_ae.mgP[0][1 - (s & 1)]),
            });
        }
        [ce endEncoding];
    }
    return ae_dispatch(cb, &(BsAeDispatchSpec){
        .pass = AeProjOpen, .w = w, .h = h, .d = d,
        .b0 = box, .l0 = sizeof(*box), .b1 = &ml, .l1 = sizeof(ml),
        .texList = @[uIn, g_ae.mgP[0][0], shape, uOut],
    }, err, cap);
}

// Zehnder, Narain & Thomaszewski (2018):
//   u_tilde_{1/2} = A(u_0, u_0, dt/2)
//   u_{1/2}       = P(u_tilde_{1/2})
//   u_hat_{1/2}   = 2 * u_{1/2} - u_tilde_{1/2}
//   u_tilde_1     = A(u_hat_{1/2}, u_{1/2}, dt/2)   -> written to sp->adv
static bool ae_advect_reflect_vel(id<MTLCommandBuffer> cb, const BsAetherStepSpec *sp,
                                  const MgLevel *ml, bool open, char *err, size_t cap) {
    const BsFireBox *box = sp->box;
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    float maxSpd = fminf(512.0f, fmaxf(fmaxf(12.0f, 2.2f * box->power.w), 1.5f * simd_length(box->jet.xyz)));
    simd_float4 meta = simd_make_float4(open ? 1.0f : 0.0f, 0.5f, maxSpd, 0.0f);
    if (!ae_ensure_solids(cb, sp->shape, err, cap)) return false;
    // First half-step clamped MacCormack: flowA -> arU1 -> arU2 (u_tilde_{1/2}).
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeArAdvect, .w = w, .h = h, .d = d,
            .b0 = box, .l0 = sizeof(*box), .b1 = &meta, .l1 = sizeof(meta),
            AE_TEX(sp->flowA, sp->flowA, sp->shape, g_ae.arU1),
        }, err, cap)) return false;
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeArMacCormack, .w = w, .h = h, .d = d,
            .b0 = box, .l0 = sizeof(*box), .b1 = &meta, .l1 = sizeof(meta),
            AE_TEX(sp->flowA, g_ae.arU1, sp->flowA, sp->shape, g_ae.arU2),
        }, err, cap)) return false;
    // Midpoint divergence-free projection: arU2 -> arU1 (u_{1/2}).
    if (!ae_solve_pressure(cb, box, ml, sp->flags, open, true,
                           g_ae.arU2, sp->gasA, sp->shape, sp->p1, g_ae.arU1,
                           2, 12, err, cap)) return false;
    // Reflect: sp->prov = 2 * u_{1/2} - u_tilde_{1/2} (sp->prov is free before react_fire).
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeArReflect, .w = w, .h = h, .d = d,
            .b0 = box, .l0 = sizeof(*box), .b1 = &meta, .l1 = sizeof(meta),
            AE_TEX(g_ae.arU1, g_ae.arU2, sp->shape, sp->prov),
        }, err, cap)) return false;
    // Second half-step clamped MacCormack of u_hat_{1/2} along u_{1/2} -> sp->adv.
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeArAdvect, .w = w, .h = h, .d = d,
            .b0 = box, .l0 = sizeof(*box), .b1 = &meta, .l1 = sizeof(meta),
            AE_TEX(sp->prov, g_ae.arU1, sp->shape, g_ae.arU2),
        }, err, cap)) return false;
    return ae_dispatch(cb, &(BsAeDispatchSpec){
        .pass = AeArMacCormack, .w = w, .h = h, .d = d,
        .b0 = box, .l0 = sizeof(*box), .b1 = &meta, .l1 = sizeof(meta),
        AE_TEX(sp->prov, g_ae.arU2, g_ae.arU1, sp->shape, sp->adv),
    }, err, cap);
}

static bool ae_run_stokes_settle(id<MTLCommandBuffer> cb, const BsAetherStepSpec *sp,
                                 id<MTLTexture> __strong *uProv, bool open, char *err, size_t cap) {
    const BsFireBox *box = sp->box;
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    simd_float4 meta = simd_make_float4(open ? 1.0f : 0.0f, 1.0f, 0.0f, box->solver.z);
    id<MTLTexture> uDst = (*uProv == g_ae.curlTmp) ? sp->prov : g_ae.curlTmp;
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeStokesSettle, .w = w, .h = h, .d = d,
            .b0 = box, .l0 = sizeof(*box), .b1 = &meta, .l1 = sizeof(meta),
            AE_TEX(sp->gasB, *uProv, sp->shape, g_ae.gasTmp, uDst),
        }, err, cap)) return false;
    if (!ae_copy3(cb, g_ae.gasTmp, sp->gasB, err, cap)) return false;
    *uProv = uDst;
    return true;
}

// Implicit damped-Jacobi kinematic-viscosity diffusion (I - nu * dt * laplacian) u = u*.
// Uses an odd sweep count so the final result always lands in sp->prov or g_ae.curlTmp,
// leaving g_ae.gasTmp free for ae_run_moving_solids without an extra blit copy.
static bool ae_run_viscosity(id<MTLCommandBuffer> cb, const BsAetherStepSpec *sp,
                             id<MTLTexture> __strong *uProv, bool open, char *err, size_t cap) {
    const BsFireBox *box = sp->box;
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    double dt = (double)box->grid.w, nu = (double)sp->viscosity;
    double hx = fmax((double)box->span.x / (double)w, 1e-6);
    double hy = fmax((double)box->span.y / (double)h, 1e-6);
    double hz = fmax((double)box->span.z / (double)d, 1e-6);
    double ax = fmin(nu * dt / (hx * hx), 1e6);
    double ay = fmin(nu * dt / (hy * hy), 1e6);
    double az = fmin(nu * dt / (hz * hz), 1e6);
    double aMax = fmax(ax, fmax(ay, az));
    if (!(aMax > 0.0)) return true;
    int sweeps = (aMax < 0.25) ? 3 : ((aMax < 2.0) ? 5 : 9);
    simd_float4 meta = simd_make_float4((float)ax, (float)ay, (float)az, open ? 1.0f : 0.0f);
    id<MTLTexture> uRhs = *uProv;
    id<MTLTexture> buf[2] = { (uRhs == g_ae.curlTmp) ? sp->prov : g_ae.curlTmp, g_ae.gasTmp };
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol viscosity", err, cap);
    if (!ce) return false;
    for (int s = 0; s < sweeps; ++s) {
        id<MTLTexture> uIn = (s == 0) ? uRhs : buf[(s - 1) & 1];
        ae_enc_dispatch(ce, &(BsAeDispatchSpec){
            .pass = AeViscDiffuse, .w = w, .h = h, .d = d,
            .b0 = box, .l0 = sizeof(*box), .b1 = &meta, .l1 = sizeof(meta),
            AE_TEX(uRhs, uIn, sp->shape, buf[s & 1]),
        });
    }
    [ce endEncoding];
    *uProv = buf[0];
    return true;
}

static bool ae_run_moving_solids(id<MTLCommandBuffer> cb, const BsAetherStepSpec *sp,
                                 id<MTLTexture> __strong *uProv, id<MTLTexture> __strong *activeShape,
                                 char *err, size_t cap) {
    const BsFireBox *box = sp->box;
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    BsMovingObbSet obs = sp->moving ? *sp->moving : (BsMovingObbSet){0};
    obs.meta.y = sp->meshVel ? 1u : 0u;
    id<MTLTexture> uDst = (*uProv == g_ae.curlTmp) ? sp->prov : g_ae.curlTmp;
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeMovingSolids, .w = w, .h = h, .d = d,
            .b0 = box, .l0 = sizeof(*box), .b1 = &obs, .l1 = sizeof(obs),
            AE_TEX(sp->shape, *uProv, sp->gasB, g_ae.dynShape, uDst, g_ae.gasTmp, sp->meshVel),
        }, err, cap)) return false;
    if (!ae_copy3(cb, g_ae.gasTmp, sp->gasB, err, cap)) return false;
    *uProv = uDst;
    *activeShape = g_ae.dynShape;
    g_ae.solidSlot = -1;
    if (!ae_ensure_solids(cb, g_ae.dynShape, err, cap)) return false;
    // Keep solidSlot invalidated so subsequent ticks/slots never reuse dynamic solids.
    g_ae.solidSlot = -1;
    return true;
}

// Bounded, recipe-constant CFL substep count (no GPU->CPU readback, identical across seeks
// and checkpoint restores). Keeps RK2 semi-Lagrangian / MacCormack advection near CFL <= 2.
enum { AeMaxSubsteps = 8 };

typedef struct {
    int texTick;
    int predTick; // > 0 runs predict_fire with negative clock.y outer-step phase
    id<MTLTexture> texAIn, texBIn, texAOut, texBOut;
} BsAeSubMeta;

static int ae_cfl_substeps(const BsFireBox *box, unsigned flags) {
    if (!(box->grid.x > 0.0f && box->grid.y > 0.0f && box->grid.z > 0.0f)) return 1;
    float hx = box->span.x / box->grid.x;
    float hy = box->span.y / box->grid.y;
    float hz = box->span.z / box->grid.z;
    float h = fminf(hx, fminf(hy, hz));
    float dt = box->grid.w;
    if (!(h > 0.0f) || !(dt > 0.0f)) return 1;
    bool cold = !(flags & BsPlumeSteamOnly) && simd_reduce_max(box->power.xyz) <= 0.0f;
    float buoyAcc = cold ? 0.0f : ((flags & BsPlumeCombustion) ? (14.8f * 1.75f) : (8.82f * 1.139f));
    float settle = (flags & BsPlumeCoupled) ? 0.0f : fmaxf(0.0f, box->solver.z);
    float jetSpd = simd_length(box->jet.xyz);
    float burst = fmaxf(0.0f, box->power.w);
    float vRef = fmaxf(fmaxf(jetSpd, burst), settle) + buoyAcc * dt;
    float cfl = (vRef * dt) / h;
    if (!isfinite(cfl)) return AeMaxSubsteps;
    if (cfl <= 2.0f) return 1;
    int n = (int)ceilf(cfl * 0.5f);
    return n < 1 ? 1 : (n > AeMaxSubsteps ? AeMaxSubsteps : n);
}

static bool ae_step_once(id<MTLCommandBuffer> cb, const BsAetherStepSpec *sp,
                         const BsAeSubMeta *sm, char *err, size_t cap);

// Ping-pongs intermediate substeps through g_ae.sub[] so the caller's A-bank (step - 1)
// remains untouched for fractional-tick shading while the final substep lands in B (step).
static bool ae_run_substeps(id<MTLCommandBuffer> cb, const BsAetherStepSpec *sp,
                            int n, char *err, size_t cap) {
    const BsFireBox *box = sp->box;
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    bool isFm = (sp->flags & BsPlumeFlowMap) != 0;
    int need = isFm ? 8 : 6;
    for (int i = 0; i < need; ++i) {
        if (!ae_tex(&g_ae.sub[i], w, h, d, MTLPixelFormatRGBA16Float, 1)) {
            bs_err_set(err, cap, "AetherVol: CFL substep scratch allocation failed");
            return false;
        }
    }
    BsAetherSlot *sl = ae_slot();
    int tr = (sp->step - 1) & 1, tw = sp->step & 1;
    float subDt = box->grid.w / (float)n;
    for (int k = 0; k < n; ++k) {
        bool dstB = ((n - 1 - k) & 1) == 0;
        bool srcA = (k == 0);
        int subStep = (sp->step - 1) * n + k + 1;
        BsFireBox subBox = *box;
        subBox.grid.w = subDt;
        subBox.clock.x = (float)subStep * subDt;
        BsAetherStepSpec cur = *sp;
        cur.box = &subBox;
        cur.step = subStep;
        cur.flowA  = srcA ? sp->flowA  : (dstB ? g_ae.sub[0] : sp->flowB);
        cur.gasA   = srcA ? sp->gasA   : (dstB ? g_ae.sub[1] : sp->gasB);
        cur.restA0 = srcA ? sp->restA0 : (dstB ? g_ae.sub[2] : sp->restA1);
        cur.restB0 = srcA ? sp->restB0 : (dstB ? g_ae.sub[3] : sp->restB1);
        cur.skinA  = srcA ? sp->skinA  : (dstB ? g_ae.sub[4] : sp->skinB);
        cur.ashA   = srcA ? sp->ashA   : (dstB ? g_ae.sub[5] : sp->ashB);
        cur.flowB  = dstB ? sp->flowB  : g_ae.sub[0];
        cur.gasB   = dstB ? sp->gasB   : g_ae.sub[1];
        cur.restA1 = dstB ? sp->restA1 : g_ae.sub[2];
        cur.restB1 = dstB ? sp->restB1 : g_ae.sub[3];
        cur.skinB  = dstB ? sp->skinB  : g_ae.sub[4];
        cur.ashB   = dstB ? sp->ashB   : g_ae.sub[5];
        BsAeSubMeta sm = {
            .texTick = srcA ? sp->step : 1,
            .predTick = isFm ? 0 : (srcA ? ((sp->step % 24 == 0) ? 24 : (sp->step % 24)) : 1),
        };
        if (isFm) {
            sm.texAIn  = srcA ? sl->texA[tr] : (dstB ? g_ae.sub[6] : sl->texA[tw]);
            sm.texBIn  = srcA ? sl->texB[tr] : (dstB ? g_ae.sub[7] : sl->texB[tw]);
            sm.texAOut = dstB ? sl->texA[tw] : g_ae.sub[6];
            sm.texBOut = dstB ? sl->texB[tw] : g_ae.sub[7];
        }
        if (!ae_step_once(cb, &cur, &sm, err, cap)) return false;
    }
    if (isFm) sl->texStep = sp->step;
    return true;
}
