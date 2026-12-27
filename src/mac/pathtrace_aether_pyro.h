// Included once from pathtrace_aether_mac.m (matching pathtrace_aether_coupled.h).
// Orchestrates shared pressure projection, Zehnder (2018) advection-reflection,
// downward Stokes settling, and moving-obstacle solid/velocity injection.
#pragma once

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
    float maxSpd = fmaxf(12.0f, 2.2f * box->power.w);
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
