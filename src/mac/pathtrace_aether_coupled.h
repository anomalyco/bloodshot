// Included once from pathtrace_aether_mac.m (matching pathtrace_strips.h).
// Half-resolution coupled lighting and signed-diffusion multigrid solver,
// with separate shutter layers for moving lights or gas. The final lighting
// fields travel with the frame; both endpoints reuse the same scratch.
#pragma once

enum { AeLevels = 6, AeCycles = 20 };

typedef struct {
    id<MTLTexture> coef, rhs, phi[2];
} BsAeDiffusion;

typedef struct {
    simd_float4 dim, coarse, h, meta, albedo, sky, sun;
} BsAeDiffUni;

typedef struct {
    BsAeDiffusion diff[AeLevels];
    id<MTLTexture> medium, orders[4], ballistic, fluence;
    id<MTLDevice> pktDev;
    id<MTLBuffer> pktBuf;
} BsAetherCoupledState;
static BsAetherCoupledState g_aeCoupled;

static void ae_coupled_forget(void) {
    g_aeCoupled = (BsAetherCoupledState){0};
}

static simd_float4 ae_dims(id<MTLTexture> g) {
    return simd_make_float4(g.width, g.height, g.depth, 0);
}

static void ae_enc_smooth(id<MTLComputeCommandEncoder> ce, BsAeDiffusion *g, const BsAeDiffUni *du,
                          int from, int steps) {
    NSUInteger w = g->coef.width, h = g->coef.height, d = g->coef.depth;
    for (int k = from; k < from + steps; ++k) {
        ae_enc_dispatch(ce, &(BsAeDispatchSpec){
            .pass = AeDiffSmooth, .w = w, .h = h, .d = d, .b0 = du, .l0 = sizeof(*du),
            AE_TEX(g->phi[k & 1], g->rhs, g->coef, g->phi[1 - (k & 1)]),
        });
    }
}

static bool ae_diffuse(id<MTLCommandBuffer> cb, const BsFireBox *box, const BsAetherUni *au,
                       int levels, char *err, size_t cap) {
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol diff", err, cap);
    if (!ce) return false;
    BsAeDiffUni u[AeLevels] = {0};
    for (int l = 0; l < levels; ++l) {
        BsAeDiffusion *g = &g_aeCoupled.diff[l];
        u[l].dim = ae_dims(g->coef);
        if (l + 1 < levels) u[l].coarse = ae_dims(g_aeCoupled.diff[l + 1].coef);
        float unit = ((unsigned)au->mode.y & BsPlumeImpact) ? 10.f : 1.f;
        u[l].h = simd_make_float4(unit * box->span.xyz / u[l].dim.xyz, 0);
        u[l].meta = simd_make_float4(.8f, 0, 1, 0); // meta.z = 1: coupled signed diffusion
        u[l].albedo = au->albedo;
        if (l) {
            ae_enc_dispatch(ce, &(BsAeDispatchSpec){
                .pass = AeDiffDown, .w = g->coef.width, .h = g->coef.height, .d = g->coef.depth,
                AE_TEX(g_aeCoupled.diff[l - 1].coef, g->coef),
            });
        }
    }
    for (int cycle = 0; cycle < AeCycles; ++cycle) {
        for (int l = 0; l < levels - 1; ++l) {
            BsAeDiffusion *g = &g_aeCoupled.diff[l], *coarse = g + 1;
            ae_enc_smooth(ce, g, u + l, 0, 4);
            ae_enc_dispatch(ce, &(BsAeDispatchSpec){
                .pass = AeDiffRestrict, .w = coarse->coef.width, .h = coarse->coef.height, .d = coarse->coef.depth,
                .b0 = u + l, .l0 = sizeof(*u),
                AE_TEX(g->phi[0], g->rhs, g->coef, coarse->rhs, coarse->phi[0]),
            });
        }
        ae_enc_smooth(ce, &g_aeCoupled.diff[levels - 1], u + levels - 1, 0, 24);
        for (int l = levels - 2; l >= 0; --l) {
            BsAeDiffusion *g = &g_aeCoupled.diff[l];
            ae_enc_dispatch(ce, &(BsAeDispatchSpec){
                .pass = AeDiffProlong, .w = g->coef.width, .h = g->coef.height, .d = g->coef.depth,
                .b0 = u + l, .l0 = sizeof(*u),
                AE_TEX(g_aeCoupled.diff[l + 1].phi[0], g->phi[0], g->coef, g->phi[1]),
            });
            ae_enc_smooth(ce, g, u + l, 1, 3);
        }
    }
    [ce endEncoding];
    return true;
}

static int ae_lighting_grids(NSUInteger w, NSUInteger h, NSUInteger d, NSUInteger layers, NSUInteger groups) {
    MTLPixelFormat fmt = MTLPixelFormatRGBA16Float;
    if (!ae_tex(&g_aeCoupled.medium, w, h, d, fmt, 1) ||
        !ae_tex(&g_aeCoupled.ballistic, w, h, d * groups, fmt, 1) ||
        !ae_tex(&g_aeCoupled.fluence, w, h, d * layers, fmt, 1)) return 0;
    for (unsigned i = 0; i < 4; ++i)
        if (!ae_tex(&g_aeCoupled.orders[i], w, h, d * layers * 2 * groups, fmt, 1)) return 0;
    int levels = 0;
    while (levels < AeLevels) {
        BsAeDiffusion *g = &g_aeCoupled.diff[levels++];
        if (!ae_tex(&g->coef, w, h, d, fmt, 1) || !ae_tex(&g->rhs, w, h, d, fmt, 1) ||
            !ae_tex(&g->phi[0], w, h, d, fmt, 1) || !ae_tex(&g->phi[1], w, h, d, fmt, 1)) return 0;
        if (MAX(w, MAX(h, d)) <= 4) break;
        w = (w + 1) / 2;
        h = (h + 1) / 2;
        d = (d + 1) / 2;
    }
    return levels;
}

static bool ae_coupled_solve(id<MTLCommandBuffer> cb, const BsAetherShadeSpec *sp, char *err, size_t cap) {
    BsTrace *frame = sp->frame;
    BsFireBox box = *sp->box;
    const BsAetherUni *au = sp->au;
    NSUInteger w = (NSUInteger)box.grid.x / 2, h = (NSUInteger)box.grid.y / 2, d = (NSUInteger)box.grid.z / 2;
    NSUInteger layers = (NSUInteger)au->pt1Flux.y;
    NSUInteger groups = (NSUInteger)au->pt1Flux.z;
    int levels = ae_lighting_grids(w, h, d, layers, groups);
    if (!levels) { bs_err_set(err, cap, "AetherVol: coupled lighting allocation failed"); return false; }
    BsAeDiffusion *g = &g_aeCoupled.diff[0];
    bool walk = ((unsigned)au->mode.y & BsPlumeImpact) && au->micro.x > 0 && au->mode.x != 2;
    // 12 Q16.16 atomic_uint lanes per voxel: W.rgb, M+.xyz, M-.xyz, (W*phase).rgb.
    NSUInteger bytes = walk ? w * h * d * 12 * sizeof(uint32_t) : 4;
    id<MTLDevice> dev = bs_metal_device();
    if (g_aeCoupled.pktDev != dev || !g_aeCoupled.pktBuf || g_aeCoupled.pktBuf.length < bytes) {
        g_aeCoupled.pktDev = dev;
        g_aeCoupled.pktBuf = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    }
    id<MTLBuffer> packets = g_aeCoupled.pktBuf;
    if (!packets) { bs_err_set(err, cap, "AetherVol: exhaust fluence allocation failed"); return false; }
    for (NSUInteger t = 0; t < layers; ++t) {
        box.solver.z = (float)t;
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeCoupledInit, .w = w, .h = h, .d = d,
                .b0 = &box, .l0 = sizeof(box), .b1 = au, .l1 = sizeof(*au), .b2 = frame->objects,
                .texList = @[sp->volume, g_ae.dMip, sp->shape, g_aeCoupled.medium, g_aeCoupled.orders[0]],
            }, err, cap)) return false;
        if ((unsigned)au->mode.x == 2) continue;
        if (walk) {
            id<MTLBlitCommandEncoder> bl = bs_metal_blit(cb, "Clear packet fluence", err, cap);
            if (!bl) return false;
            [bl fillBuffer:packets range:NSMakeRange(0, bytes) value:0];
            [bl endEncoding];
            // 2^26 paths per endpoint. Twelve Q16.16 unsigned channels store
            // incident RGB, split positive/negative luminance moment, and eye RGB.
            if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                    .pass = AeExhaustWalk, .w = 256, .h = 512, .d = 512,
                    .b0 = &box, .l0 = sizeof(box), .b1 = au, .l1 = sizeof(*au),
                    .b2 = frame->objects, .b3 = packets, .walls = frame->plumeWalls,
                    .wallFaces = frame->plumeWallFaces,
                    .texList = @[sp->volume, ae_slot()->maj],
                }, err, cap)) return false;
        }
        for (int k = 1; k <= 4; ++k) {
            box.solver.w = (float)k;
            if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                    .pass = AeCoupledGather, .w = w, .h = h, .d = d * groups,
                    .b0 = &box, .l0 = sizeof(box), .b1 = au, .l1 = sizeof(*au), .b2 = packets,
                    .texList = @[g_aeCoupled.medium, g_aeCoupled.orders[k - 1],
                                 k == 4 ? g_aeCoupled.ballistic : g_aeCoupled.orders[k]],
                }, err, cap)) return false;
        }
        if (!ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeCoupledSetup, .w = w, .h = h, .d = d,
                .b0 = &box, .l0 = sizeof(box), .b1 = au, .l1 = sizeof(*au),
                .texList = @[g_aeCoupled.medium, g_aeCoupled.ballistic, g->coef, g->rhs, g->phi[0]],
            }, err, cap) ||
            !ae_diffuse(cb, &box, au, levels, err, cap) ||
            !ae_dispatch(cb, &(BsAeDispatchSpec){
                .pass = AeCoupledPhi, .w = w, .h = h, .d = d,
                .b0 = &box, .l0 = sizeof(box), .b1 = au, .l1 = sizeof(*au),
                .texList = @[g->phi[0], g_aeCoupled.fluence, g_aeCoupled.ballistic],
            }, err, cap)) return false;
    }
    if ((unsigned)au->mode.x == 2) {
        return ae_dispatch(cb, &(BsAeDispatchSpec){
                   .pass = AeImpactMip, .w = 2 * w, .h = 2 * h, .d = 2 * d,
                   .b0 = &box, .l0 = sizeof(box), .b1 = au, .l1 = sizeof(*au),
                   .texList = @[g_ae.dMip, g_aeCoupled.orders[0], g_ae.shL0, g_ae.shDir],
               }, err, cap) &&
               ae_gen_mips(cb, g_ae.shL0, err, cap) && ae_gen_mips(cb, g_ae.shDir, err, cap) &&
               ae_dispatch(cb, &(BsAeDispatchSpec){
                   .pass = AeMultiCascade, .w = 2 * w, .h = 2 * h, .d = 2 * d,
                   .b0 = &box, .l0 = sizeof(box), .b1 = au, .l1 = sizeof(*au),
                   .texList = @[g_ae.dMip, g_ae.shL0, g_ae.shDir, sp->bodyA, sp->bodyB, sp->scatter, ae_slot()->outDir],
               }, err, cap);
    }
    if (!ae_dispatch(cb, &(BsAeDispatchSpec){
            .pass = AeCoupledPack, .w = w * 2, .h = h * 2, .d = d * 2,
            .b0 = &box, .l0 = sizeof(box), .b1 = au, .l1 = sizeof(*au),
            .texList = @[g_aeCoupled.orders[0], g_aeCoupled.orders[1], g_aeCoupled.orders[2],
                         g_aeCoupled.orders[3], g_aeCoupled.fluence, sp->bodyA, sp->bodyB,
                         sp->scatter, ae_slot()->outDir],
        }, err, cap)) return false;
    for (int i = 0; i < 4; ++i)
        frame->steam[i] = g_aeCoupled.orders[i];
    frame->r5Ord = g_aeCoupled.fluence;
    return true;
}
