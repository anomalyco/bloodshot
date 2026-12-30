// Included once from pathtrace_aether_mac.m (matching pathtrace_aether_coupled.h).
// 2x refinement, density mip/majorant build, volumetric lighting dispatch, and
// active-slot output texture/bounds accessors.
#pragma once

bool bs_aether_shade(id<MTLCommandBuffer> cb, const BsAetherShadeSpec *sp, char *err, size_t cap) {
    BsTrace *frame = sp->frame;
    const BsFireBox *box = sp->box;
    BsAetherUni *au = sp->au;
    NSUInteger w = (NSUInteger)box->grid.x, h = (NSUInteger)box->grid.y, d = (NSUInteger)box->grid.z;
    BsAetherSlot *sl = ae_slot();
    bool coupled = ((unsigned)au->mode.y & BsPlumeCoupled) != 0;
    // Pass the exact CPU-computed outer-tick rest period to refine, capture, and ae36_clock (0 = legacy 144).
    uint32_t restPer = ae_tex_rest_period(box);
    au->ext.meta.z = (restPer != 144u) ? (float)restPer : 0.0f;
    // Coupled/impact plumes reuse micro.x/y/w for exhaust/steam-box/light counts
    // and never run ae36 micro-rest capture; keep micro.z strictly zero.
    if (coupled) au->micro.z = 0.f;
    if (!coupled && !g_ae.worleyBuilt && g_ae.worley) {
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeBakeWorley, .w = 64, .h = 64, .d = 64, .texList = @[g_ae.worley],
            }, err, cap)) return false;
        g_ae.worleyBuilt = true;
    }
    if (!coupled && !g_ae.waveletBuilt && g_ae.wavelet && ((unsigned)au->mode.y & BsPlumeWaveletTurb)) {
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeBakeWavelet, .w = 64, .h = 64, .d = 64, .texList = @[g_ae.wavelet],
            }, err, cap)) return false;
        g_ae.waveletBuilt = true;
    }
    if (sp->flowA && sp->gasA) {
        unsigned rf = (unsigned)(au->mode.y + 0.5f);
        int end = (box->grid.w > 0.f) ? (int)lroundf(box->clock.x / box->grid.w - box->clock.y + 1.0f) : 0;
        bool useTex = (rf & BsPlumeFlowMap) && sl->texA[0] && sl->texStep == end && end >= 1;
        if (!useTex || !g_ae.curlTmp || !g_ae.worley) au->micro.z = 0.f;
        int i0 = 1 - (end & 1), i1 = end & 1;
        id<MTLTexture> ta0 = useTex ? sl->texA[i0] : sp->restA0, tb0 = useTex ? sl->texB[i0] : sp->restB0;
        id<MTLTexture> ta1 = useTex ? sl->texA[i1] : sp->restA1, tb1 = useTex ? sl->texB[i1] : sp->restB1;
        if (coupled) {
            return ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeCoupledRefine, .w = 2 * w, .h = 2 * h, .d = 2 * d,
                .b0 = box, .l0 = sizeof(*box), .b1 = au, .l1 = sizeof(*au), .b2 = frame->objects,
                .texList = @[sp->gasA, sp->gasB, sp->volume, ta0, tb0, ta1, tb1],
            }, err, cap);
        }
        id<MTLTexture> qMixTex = nil;
        if (au->micro.z > 0.f) {
            // Capture will reuse the blend grid after the spline has read it.
            if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                    .pass = Ae36Blend, .w = w, .h = h, .d = d, .b0 = box, .l0 = sizeof(*box),
                    .texList = @[sp->gasA, sp->gasB, frame->steam[2]],
                }, err, cap)) return false;
            qMixTex = frame->steam[2];
        }
        id<MTLTexture> waveTex = (rf & BsPlumeWaveletTurb) ? g_ae.wavelet : nil;
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeRefine, .w = w * 2, .h = h * 2, .d = d * 2,
                .b0 = box, .l0 = sizeof(*box), .b1 = au, .l1 = sizeof(*au),
                AE_TEX(sp->flowA, sp->flowB, sp->gasA, sp->gasB, sp->volume,
                       ta0, tb0, ta1, tb1, g_ae.worley, qMixTex, waveTex),
            }, err, cap)) return false;
        if (au->micro.z > 0.f) {
            // Advancing to shutter close can overwrite both opening registers. Park them
            // in the lighting grids until the final solve releases spin and provisional.
            id<MTLTexture> a = sp->halfIdx ? frame->steam[2] : g_ae.shL0;
            id<MTLTexture> b = sp->halfIdx ? frame->steam[3] : g_ae.shDir;
            if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                    .pass = Ae36Capture, .w = w, .h = h, .d = d, .b0 = box, .l0 = sizeof(*box),
                    .b1 = &restPer, .l1 = sizeof(restPer),
                    .texList = @[ta0, tb0, ta1, tb1, a, b],
                }, err, cap)) return false;
            if (sp->halfIdx) {
                if (!ae_copy3(cb, g_ae.shL0, frame->steam[0], err, cap) ||
                    !ae_copy3(cb, g_ae.shDir, frame->steam[1], err, cap)) return false;
                frame->steam[4] = g_ae.worley;
                frame->steam[5] = g_ae.curlTmp;
            }
        }
    }
    if (!sp->doLight) return true;
    uint32_t hz = (uint32_t)sp->halfIdx | (coupled ? (au->pt1Flux.w > 0 ? 6u : 2u) : 0u);
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeBuildMip, .w = w, .h = h, .d = d, .b0 = &hz, .l0 = sizeof(hz),
            AE_TEX(sp->volume, g_ae.dMip, sp->shape),
        }, err, cap)) return false;
    if (!ae_gen_mips(cb, g_ae.dMip, err, cap)) return false;
    uint32_t *mb = (uint32_t *)sl->majBounds.contents;
    mb[0] = mb[1] = mb[2] = UINT32_MAX;
    mb[3] = mb[4] = mb[5] = 0u;
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeBuildMaj, .w = sl->maj.width, .h = sl->maj.height, .d = sl->maj.depth,
            .b0 = &hz, .l0 = sizeof(hz), .b2 = sl->majBounds, .texList = @[g_ae.dMip, sl->maj],
        }, err, cap)) return false;
    sl->majBoundsValid = true;
    unsigned mode = (unsigned)(au->mode.x + 0.5f);
    if (coupled) {
        if (!ae_coupled_solve(cb, sp, err, cap)) return false;
    } else if (mode == BS_PLUME_RENDER_NEUMANN_P1) {
        if (!bs_aether_r5_solve(cb, &(BsAetherR5Spec){
                .box = box, .au = au, .dMip = g_ae.dMip, .shape = sp->shape, .lights = sp->lights,
                .objects = frame->objects, .shadow = sp->shadow,
                .bodyA = sp->bodyA, .bodyB = sp->bodyB, .scatter = sp->scatter, .outDir = sl->outDir,
            }, err, cap)) return false;
    } else if (mode == 1 || mode == 2 || mode == 4) {
        unsigned dflags = (unsigned)(au->mode.y + 0.5f);
        bool wantFlux = au->micro.z > 0.f || (mode == 2 && (dflags & BsPlumeScaleInvariant) && g_ae.curlTmp);
        NSArray<id<MTLTexture>> *ins = wantFlux
            ? @[g_ae.dMip, g_ae.shL0, g_ae.shDir, g_ae.curlTmp] : @[g_ae.dMip, g_ae.shL0, g_ae.shDir];
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeDirectL01, .w = w, .h = h, .d = d,
                .b0 = box, .l0 = sizeof(*box), .b1 = au, .l1 = sizeof(*au),
                .b2 = sp->lights, .b3 = frame->objects, .shadow = sp->shadow, .texList = ins,
            }, err, cap)) return false;
        if (wantFlux) frame->steam[5] = g_ae.curlTmp;
        if (!ae_gen_mips(cb, g_ae.shL0, err, cap) || !ae_gen_mips(cb, g_ae.shDir, err, cap)) return false;
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeMultiCascade, .w = w, .h = h, .d = d,
                .b0 = box, .l0 = sizeof(*box), .b1 = au, .l1 = sizeof(*au),
                .texList = @[g_ae.dMip, g_ae.shL0, g_ae.shDir, sp->bodyA, sp->bodyB, sp->scatter, sl->outDir],
            }, err, cap)) return false;
    }
    unsigned sflags = (unsigned)(au->mode.y + 0.5f);
    if ((sflags & BsPlumeSteamOnly) && (mode == 2 || mode == BS_PLUME_RENDER_NEUMANN_P1 || coupled) && sp->lights) {
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeClusterSteam, .w = w / 4, .h = h / 4, .d = d / 4,
                .b0 = box, .l0 = sizeof(*box), .b1 = au, .l1 = sizeof(*au),
                .b2 = sp->lights, .b3 = frame->objects,
                .texList = @[g_ae.dMip, sp->scatter, sl->outDir],
            }, err, cap)) return false;
    }
    if (!coupled && au->micro.z > 0.f) {
        // Cluster the original light first, then reuse mip zero for tracing.
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = Ae36Prefilter, .w = w, .h = h, .d = d,
                .texList = @[sp->scatter, sl->outDir, sl->maj, g_ae.shL0, g_ae.shDir],
            }, err, cap)) return false;
        if (sp->copyPrefilter &&
            (!ae_copy3(cb, g_ae.shL0, sp->scatter, err, cap) ||
             !ae_copy3(cb, g_ae.shDir, sl->outDir, err, cap))) return false;
        frame->soot = g_ae.shL0;
        frame->sootDir = g_ae.shDir;
    }
    sl->majMax = fmaxf(au->optics.z, 1.0f);
    return true;
}

void bs_aether_get_textures(id<MTLTexture> __strong *outDir, id<MTLTexture> __strong *outMaj, float *outMajMax) {
    BsAetherSlot *sl = ae_slot();
    if (outDir) *outDir = sl->outDir;
    if (outMaj) *outMaj = sl->maj;
    if (outMajMax) *outMajMax = sl->majMax;
}

bool bs_aether_get_maj_bounds(uint32_t outBounds[6]) {
    BsAetherSlot *sl = ae_slot();
    if (!sl->maj || !sl->majBounds || !sl->majBoundsValid) return false;
    memcpy(outBounds, sl->majBounds.contents, 6 * sizeof(uint32_t));
    return true;
}
