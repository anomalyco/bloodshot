// AetherVol D3 (experimental) host: the shared sparse 8^3 active-brick pool and its
// variable-density staggered MAC solver (see sparse_volume_internal.h). Every kernel sees the
// same buffer table, bound once per encoder; a tick is one command buffer with no CPU sync.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import "impact_sim_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

enum {
    SpScanLocal, SpScanBlocks, SpScanApply, SpBuildNbr, SpFlagPages, SpMigrate, SpExport,
    SpCoef, SpSmooth, SpRestrict, SpApplyDot, SpReduce, SpUpdXr,
    SpStats, SpAdvS, SpMid, SpAdvV, SpRhs, SpGrad, SpSum2, SpCenter, SpKCount
};
enum { SpZero = 1, SpUpd = 2, SpDot = 4, SpProl = 8, SpInit = 16 };
enum { SpBindFirst = 1, SpBindCount = 29, SpSrcIndex = 30 };

typedef enum { GasGrid, ImpactGrid, LiquidGrid, GridCount } SparseVariant;
static id<MTLComputePipelineState> g_sp[GridCount][SpKCount];

static SparseVariant sp_variant(const BsSpUni *u) {
    if (u->flags & BsSpLiquid) return LiquidGrid;
    return (u->flags & 4u) ? ImpactGrid : GasGrid;
}

NSString *bs_sparse_bricks_msl(void) {
    static const char k_bricks[] = {
#embed "shaders/pathtrace_sparse_bricks.metal.inc"
    };
    return bs_embed_msl(k_bricks, sizeof(k_bricks));
}

static NSString *sp_msl(void) {
    static const char k_mgpcg[] = {
#embed "shaders/pathtrace_sparse_mgpcg.metal.inc"
    };
    static const char k_mac[] = {
#embed "shaders/pathtrace_sparse_mac.metal.inc"
    };
    static NSString *s;
    if (!s) {
        NSMutableString *m = [NSMutableString stringWithString:bs_sparse_bricks_msl()];
        [m appendString:@"\n"];
        [m appendString:bs_embed_msl(k_mgpcg, sizeof(k_mgpcg))];
        [m appendString:@"\n"];
        [m appendString:bs_embed_msl(k_mac, sizeof(k_mac))];
        s = [m copy];
    }
    return s;
}

static bool sp_pipes(SparseVariant variant, char *err, size_t cap) {
    static NSString *const names[SpKCount] = {
        @"sp_scan_local", @"sp_scan_blocks", @"sp_scan_apply", @"sp_build_nbr", @"sp_flag_pages",
        @"sp_migrate", @"sp_export", @"mg_coef", @"mg_smooth", @"mg_restrict",
        @"pcg_apply_dot", @"pcg_reduce", @"pcg_update_xr",
        @"sp_stats", @"mac_adv_scalar", @"mac_mid", @"mac_adv_vel", @"mac_rhs", @"mac_grad",
        @"sp_sum2", @"sp_center"
    };
    if (g_sp[variant][SpKCount - 1]) return true;
    // Keep the stock density expression in a separate library. Even an
    // untaken obstacle branch can change fused FP32 arithmetic in MGPCG.
    NSString *src = sp_msl();
    if (variant == LiquidGrid) src = [@"#define BS_D3_LIQUID 1\n" stringByAppendingString:src];
    if (variant == ImpactGrid) src = [@"#define BS_D3_IMPACT 1\n" stringByAppendingString:src];
    id<MTLComputePipelineState> built[SpKCount] = { nil };
    if (!bs_metal_compile_pipelines(src, "sparse", names, SpKCount, built, err, cap)) return false;
    for (int i = 0; i < SpKCount; ++i) {
        if (built[i].maxTotalThreadsPerThreadgroup < 256) {
            bs_err_set(err, cap, "AetherVol D3: a sparse kernel cannot run 256 threads per brick");
            return false;
        }
    }
    for (int i = 0; i < SpKCount; ++i) g_sp[variant][i] = built[i];
    return true;
}

bool bs_sparse_prepare_impact(char *err, size_t cap) {
    @synchronized (bs_metal_device()) { return sp_pipes(ImpactGrid,err,cap); }
}

bool bs_sparse_prepare_liquid(char *err, size_t cap) {
    @synchronized (bs_metal_device()) { return sp_pipes(LiquidGrid, err, cap); }
}

static id<MTLBuffer> sp_buf(BsSparseVol *v, uint64_t len) {
    if (len < 16) len = 16;
    id<MTLBuffer> b = [bs_metal_device() newBufferWithLength:(NSUInteger)len options:MTLResourceStorageModeShared];
    if (!b) return nil;
    memset(b.contents, 0, (size_t)b.length);
    v->bytes += b.length;
    if (v->bytes > v->peak_bytes) v->peak_bytes = v->bytes;
    return b;
}

BsSpUni bs_sparse_uniform(const BsSparseVol *v, const BsSparseParams *p) {
    BsSpUni u = {0};
    u.dimx = v->dim[0];
    u.dimy = v->dim[1];
    u.dimz = v->dim[2];
    u.bx = v->bdim[0];
    u.by = v->bdim[1];
    u.bz = v->bdim[2];
    u.stride = v->cap;
    u.open_mask = v->open_mask;
    u.cap = v->cap;
    u.npages = v->npages;
    u.omega_c = 1.0f;
    if (p) {
        u.open_mask = p->open_mask;
        u.flags = (p->variable_rho ? 1u : 0u) | (p->hydro_ref ? 2u : 0u);
        u.h = p->h;
        u.dt = p->dt;
        u.rho_l = p->rho_l;
        u.rho_h = p->rho_h;
        u.buoy_s = p->buoy_s;
        u.buoy_t = p->buoy_t;
        u.gravity = p->gravity;
        u.sdiv_t = p->sdiv_t;
        u.omega_c = p->omega_c > 0.0f ? p->omega_c : 1.0f;
    }
    return u;
}

void bs_sparse_bind(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v) {
    __unsafe_unretained id<MTLBuffer> b[SpBindCount] = {
        v->page, v->nbr, v->bco,
        v->f[BsSpU0], v->f[BsSpV0], v->f[BsSpW0], v->f[BsSpU1], v->f[BsSpV1], v->f[BsSpW1],
        v->f[BsSpS0], v->f[BsSpT0], v->f[BsSpS1], v->f[BsSpT1],
        v->f[BsSpPhi], v->f[BsSpRhs], v->f[BsSpR], v->f[BsSpZ], v->f[BsSpP], v->f[BsSpAp],
        v->partial, v->scal, v->lx, v->lb, v->lc, v->bg, v->pflag, v->scan, v->blk, v->page_old
    };
    NSUInteger offs[SpBindCount] = {0};
    [ce setBuffers:b offsets:offs withRange:NSMakeRange(SpBindFirst, SpBindCount)];
    [ce setBuffer:v->scal offset:0 atIndex:SpSrcIndex];
}

static void sp_fixed(id<MTLComputeCommandEncoder> ce, int k, const BsSpUni *u, NSUInteger threads) {
    if (threads == 0) return;
    [ce setComputePipelineState:g_sp[sp_variant(u)][k]];
    [ce setBytes:u length:sizeof(*u) atIndex:0];
    [ce dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads < 256 ? threads : 256, 1, 1)];
}

void bs_sparse_dispatch(id<MTLComputeCommandEncoder> ce, id<MTLBuffer> blk, uint32_t shift) {
    [ce dispatchThreadgroupsWithIndirectBuffer:blk indirectBufferOffset:(4 + 3 * shift) * sizeof(uint32_t)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void sp_go(id<MTLComputeCommandEncoder> ce, id<MTLBuffer> blk, int k, const BsSpUni *u, uint32_t shift) {
    [ce setComputePipelineState:g_sp[sp_variant(u)][k]];
    [ce setBytes:u length:sizeof(*u) atIndex:0];
    bs_sparse_dispatch(ce, blk, shift);
}

bool bs_sparse_vol_init(BsSparseVol *v, uint32_t nx, uint32_t ny, uint32_t nz, uint32_t cap,
                        char *err, size_t err_cap) {
    *v = (BsSparseVol){0};
    if (!bs_metal_device()) { bs_err_set(err, err_cap, "AetherVol D3: no Metal device"); return false; }
    if (!nx || !ny || !nz || ((nx | ny | nz) & 7u) || nx > 8192 || ny > 8192 || nz > 8192 || !cap ||
        ((uint64_t)cap * BsSpBrickCells > 0xFFFFFFF0ull)) {
        bs_err_set(err, err_cap, "AetherVol D3: grid must be positive multiples of 8 (<= 8192) with a pool below 2^32 cells");
        return false;
    }
    @synchronized (bs_metal_device()) {
        if (!sp_pipes(GasGrid, err, err_cap)) return false;
    }
    v->dim[0] = nx;
    v->dim[1] = ny;
    v->dim[2] = nz;
    v->bdim[0] = nx / 8;
    v->bdim[1] = ny / 8;
    v->bdim[2] = nz / 8;
    v->npages = v->bdim[0] * v->bdim[1] * v->bdim[2];
    if (cap > v->npages) cap = v->npages;
    v->cap = cap;
    uint64_t cells = (uint64_t)cap * BsSpBrickCells, np = v->npages;
    bool ok = true;
    for (int i = 0; i < BsSpFieldCount; ++i)
        ok = ok && (v->f[i] = sp_buf(v, cells * 4));
    ok = ok && (v->page = sp_buf(v, np * 4)) && (v->page_old = sp_buf(v, np * 4)) &&
         (v->bg = sp_buf(v, np * 4)) && (v->pflag = sp_buf(v, np * 4)) && (v->scan = sp_buf(v, np * 4)) &&
         (v->blk = sp_buf(v, ((np + 255) / 256 + 36) * 4)) && (v->nbr = sp_buf(v, (uint64_t)cap * 24)) &&
         (v->bco = sp_buf(v, (uint64_t)cap * 4)) && (v->partial = sp_buf(v, (uint64_t)cap * 8)) &&
         (v->scal = sp_buf(v, 64)) && (v->lx = sp_buf(v, (uint64_t)cap * BsSpCoarseCells * 4)) &&
         (v->lb = sp_buf(v, (uint64_t)cap * BsSpCoarseCells * 4)) &&
         (v->lc = sp_buf(v, (uint64_t)cap * BsSpCoarseCells * 16));
    if (!ok) {
        bs_sparse_vol_release(v);
        bs_err_set(err, err_cap, "AetherVol D3: sparse brick pool allocation failed");
        return false;
    }
    memset(v->page.contents, 0xFF, (size_t)np * 4);
    memset(v->page_old.contents, 0xFF, (size_t)np * 4);
    return true;
}

void bs_sparse_vol_release(BsSparseVol *v) {
    *v = (BsSparseVol){0};
}

// Wait for and check a distinct prior command buffer before replacing v->last so an
// earlier async failure is never silently masked by a later succeeding submission.
static bool sp_drain_prior(BsSparseVol *v, id<MTLCommandBuffer> next, char *err, size_t err_cap) {
    id<MTLCommandBuffer> prev = v->last;
    if (!prev || prev == next) return true;
    if (prev.status < MTLCommandBufferStatusCommitted) {
        bs_err_set(err, err_cap, "D3: submit the prior command buffer before starting another");
        return false;
    }
    return bs_metal_wait(prev, "D3 command buffer", err, err_cap);
}

bool bs_sparse_vol_reset(BsSparseVol *v, char *err, size_t err_cap) {
    if (!sp_drain_prior(v, nil, err, err_cap)) return false;
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLBlitCommandEncoder> be = bs_metal_blit(cb, "AetherVol D3 reset", err, err_cap);
    if (!be) return false;
    for (int i = 0; i < BsSpFieldCount; ++i)
        [be fillBuffer:v->f[i] range:NSMakeRange(0, v->f[i].length) value:0];
    id<MTLBuffer> rest[] = { v->partial, v->scal, v->lx, v->lb, v->lc };
    for (size_t i = 0; i < sizeof(rest) / sizeof(rest[0]); ++i)
        [be fillBuffer:rest[i] range:NSMakeRange(0, rest[i].length) value:0];
    [be fillBuffer:v->blk range:NSMakeRange(4, 12) value:0];
    [be endEncoding];
    v->last = cb;
    [cb commit];
    return true;
}

bool bs_sparse_vol_sync(BsSparseVol *v, char *err, size_t err_cap) {
    id<MTLCommandBuffer> cb = v->last;
    if (cb) {
        if (cb.status < MTLCommandBufferStatusCommitted) {
            bs_err_set(err, err_cap, "D3: submit the encoded work before readback");
            return false;
        }
        if (!bs_metal_wait(cb, "D3 command buffer", err, err_cap)) return false;
        v->last = nil;
    }
    const uint32_t *n = v->blk.contents;
    v->nbricks = n[0];
    v->peak = n[1];
    v->overflow = n[2];
    if (v->overflow) {
        snprintf(err, err_cap, "D3: %u active bricks exceed the pool of %u; reset required", n[3], v->cap);
        return false;
    }
    return true;
}

void bs_sparse_assign_pages(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v, BsSpUni u) {
    sp_fixed(ce, SpScanLocal, &u, ((NSUInteger)v->npages + 255) / 256 * 256);
    sp_fixed(ce, SpScanBlocks, &u, 1);
    sp_fixed(ce, SpScanApply, &u, v->npages);
    sp_go(ce, v->blk, SpBuildNbr, &u, 0);
}

bool bs_sparse_encode_activate(BsSparseVol *v, id<MTLCommandBuffer> cb, const uint8_t *mask,
                               float thresh, bool prepared, char *err, size_t err_cap) {
    if (!sp_drain_prior(v, cb, err, err_cap)) return false;
    BsSpUni u = bs_sparse_uniform(v, NULL);
    u.thresh = thresh;
    id<MTLBuffer> upload = nil;
    if (mask) {
        upload = [bs_metal_device() newBufferWithLength:v->pflag.length options:MTLResourceStorageModeShared];
        if (!upload) { bs_err_set(err, err_cap, "D3: page mask allocation failed"); return false; }
        uint32_t *flag = upload.contents;
        for (uint32_t i = 0; i < v->npages; ++i)
            flag[i] = mask[i] != 0;
    }
    id<MTLBlitCommandEncoder> be = bs_metal_blit(cb, "D3 activate", err, err_cap);
    if (!be) return false;
    [be copyFromBuffer:v->page sourceOffset:0 toBuffer:v->page_old destinationOffset:0 size:v->page.length];
    if (upload) [be copyFromBuffer:upload sourceOffset:0 toBuffer:v->pflag destinationOffset:0 size:upload.length];
    else if (!prepared) [be fillBuffer:v->pflag range:NSMakeRange(0, v->pflag.length) value:0];
    [be endEncoding];
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "D3 topology and migration", err, err_cap);
    if (!ce) return false;
    bs_sparse_bind(ce, v);
    if (!mask && !prepared) sp_go(ce, v->blk, SpFlagPages, &u, 8);
    bs_sparse_assign_pages(ce,v,u);
    static const BsSpField carried[] = { BsSpU0, BsSpV0, BsSpW0, BsSpPhi, BsSpS0, BsSpT0 };
    for (size_t i = 0; i < (v->impact ? 4 : sizeof(carried) / sizeof(carried[0])); ++i) {
        BsSpField k = carried[i];
        [ce setBuffer:v->f[k] offset:0 atIndex:SpSrcIndex];
        [ce setBuffer:v->f[BsSpAp] offset:0 atIndex:SpBindFirst + 3 + BsSpAp];
        sp_go(ce, v->blk, SpMigrate, &u, 9);
        id<MTLBuffer> t = v->f[k];
        v->f[k] = v->f[BsSpAp];
        v->f[BsSpAp] = t;
    }
    [ce endEncoding];
    v->last = cb;
    return true;
}

bool bs_sparse_vol_activate(BsSparseVol *v, const uint8_t *mask, float thresh, char *err, size_t err_cap) {
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    if (!bs_sparse_encode_activate(v, cb, mask, thresh, false, err, err_cap)) return false;
    [cb commit];
    return true;
}

// z = M r: symmetric V-cycle over levels 0..3 (8, 4, 2, 1 cells per brick side).
static void sp_vcycle(id<MTLComputeCommandEncoder> ce, id<MTLBuffer> blk, BsSpUni u, uint32_t first_mode, uint32_t sweeps) {
    for (uint32_t L = 0; L < 3; ++L) {
        uint32_t half = 8 - 3 * L;
        u.level = L;
        u.color = 0;
        u.mode = L == 0 ? first_mode : SpZero;
        sp_go(ce, blk, SpSmooth, &u, half);
        u.color = 1; u.mode = 0;
        sp_go(ce, blk, SpSmooth, &u, half);
        u.level = L + 1;
        sp_go(ce, blk, SpRestrict, &u, 6 - 3 * L);
    }
    u.level = 3;
    for (uint32_t s = 0; s < (sweeps ? sweeps : 1); ++s) {
        static const uint32_t order[4] = {0, 1, 1, 0};
        for (int k = 0; k < 4; ++k) {
            u.color = order[k];
            u.mode = (s == 0 && k == 0) ? SpZero : 0;
            sp_go(ce, blk, SpSmooth, &u, 0);
        }
    }
    for (int L = 2; L >= 0; --L) {
        // Black reads its red neighbours prolonged on the fly; red is then recomputed from black.
        uint32_t half = 8 - 3 * L;
        u.level = (uint32_t)L;
        u.color = 1;
        u.mode = SpProl;
        sp_go(ce, blk, SpSmooth, &u, half);
        u.color = 0; u.mode = L == 0 ? SpDot : 0;
        sp_go(ce, blk, SpSmooth, &u, half);
    }
}

static void sp_predict(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v, BsSpUni u) {
    sp_go(ce, v->blk, SpMid, &u, 9);
    sp_go(ce, v->blk, SpAdvV, &u, 9);
}

void bs_sparse_project(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v, BsSpUni u, const BsSparseParams *p) {
    id<MTLBuffer> blk = v->blk;
    for (uint32_t L = 1; L <= 3; ++L) {
        BsSpUni c = u;
        c.level = L;
        sp_go(ce, blk, SpCoef, &c, 9 - 3 * L);
    }
    sp_go(ce, blk, SpRhs, &u, 9);
    BsSpUni r = u;
    if (p->open_mask == 0 && v->cap == v->npages) {
        // Closed box: the Neumann system is singular; keep rhs and phi at zero mean.
        sp_go(ce, blk, SpSum2, &u, 8);
        r.mode = 3;
        sp_fixed(ce, SpReduce, &r, 256);
        sp_go(ce, blk, SpCenter, &u, 9);
    }
    sp_vcycle(ce, blk, u, SpZero | SpInit, p->coarse_sweeps);
    r.mode = 1;
    sp_fixed(ce, SpReduce, &r, 256);
    uint32_t iters = p->pcg_iters ? p->pcg_iters : 1;
    for (uint32_t it = 0; it < iters; ++it) {
        sp_go(ce, blk, SpApplyDot, &u, 8);
        r.mode = 0;
        sp_fixed(ce, SpReduce, &r, 256);
        if (it + 1 == iters) { sp_go(ce, blk, SpUpdXr, &u, 9); break; }
        sp_vcycle(ce, blk, u, SpZero | SpUpd, p->coarse_sweeps);
        r.mode = 2;
        sp_fixed(ce, SpReduce, &r, 256);
    }
    sp_go(ce, blk, SpGrad, &u, 9);
    if (p->want_stats) sp_go(ce, blk, SpStats, &u, 8);
}

// Liquid supplies the fine operator in binding 12 and the RHS in 15.
// Use the same symmetric V-cycle and fixed-order PCG reductions. An
// explicit update gives a residual test after each iteration, even mid-batch.
void bs_sparse_liquid_solve(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v,
                            BsSpUni u, bool first, uint32_t iterations) {
    id<MTLBuffer> blk = v->blk;
    BsSpUni r = u;
    if (first) {
        for (uint32_t l = 1; l <= 3; ++l) {
            BsSpUni c = u;
            c.level = l;
            sp_go(ce, blk, SpCoef, &c, 9 - 3 * l);
        }
        sp_vcycle(ce, blk, u, SpZero | SpInit, 1);
        r.mode = 1;
        sp_fixed(ce, SpReduce, &r, 256);
    }
    for (uint32_t i = 0; i < iterations; ++i) {
        sp_go(ce, blk, SpApplyDot, &u, 8);
        r.mode = 0;
        sp_fixed(ce, SpReduce, &r, 256);
        sp_go(ce, blk, SpUpdXr, &u, 9);
        sp_vcycle(ce, blk, u, SpZero, 1);
        r.mode = 2;
        sp_fixed(ce, SpReduce, &r, 256);
    }
}

bool bs_sparse_encode_step(BsSparseVol *v, id<MTLCommandBuffer> cb, const BsSparseParams *p,
                           char *err, size_t err_cap) {
    if (!v->last && !v->nbricks) { bs_err_set(err, err_cap, "D3: no active bricks"); return false; }
    if (!sp_drain_prior(v, cb, err, err_cap)) return false;
    BsSpUni u = bs_sparse_uniform(v, p);
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol D3 step", err, err_cap);
    if (!ce) return false;
    bs_sparse_bind(ce, v);
    if (p->open_mask != v->open_mask) {
        sp_go(ce, v->blk, SpBuildNbr, &u, 0);
        v->open_mask = p->open_mask;
    }
    sp_go(ce, v->blk, SpAdvS, &u, 9);
    sp_predict(ce, v, u);
    bs_sparse_project(ce, v, u, p);
    [ce endEncoding];
    id<MTLBuffer> t = v->f[BsSpS0];
    v->f[BsSpS0] = v->f[BsSpS1];
    v->f[BsSpS1] = t;
    t = v->f[BsSpT0];
    v->f[BsSpT0] = v->f[BsSpT1];
    v->f[BsSpT1] = t;
    v->last = cb;
    return true;
}

bool bs_sparse_vol_step(BsSparseVol *v, const BsSparseParams *p, BsSparseStats *stats,
                        char *err, size_t err_cap) {
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    if (!bs_sparse_encode_step(v, cb, p, err, err_cap)) return false;
    [cb commit];
    if (stats) {
        if (!bs_sparse_vol_sync(v, err, err_cap)) return false;
        if (!v->nbricks) { bs_err_set(err, err_cap, "D3: no active bricks"); return false; }
        *stats = (BsSparseStats){0};
        stats->gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        if (p->want_stats) {
            const float *o = (const float *)v->f[BsSpAp].contents;
            double rr = 0, bb = 0, rm = 0, bm = 0, ms = 0;
            for (NSUInteger s = 0; s < v->nbricks; ++s) {
                rr += o[8 * s]; bb += o[8 * s + 1];
                rm = fmax(rm, o[8 * s + 2]);
                bm = fmax(bm, o[8 * s + 3]);
                ms += o[8 * s + 4];
            }
            stats->res_rel = bb > 0 ? sqrt(rr / bb) : 0;
            stats->res_max = bm > 0 ? rm / bm : 0;
            stats->mass = ms;
        }
    }
    return true;
}

bool bs_sparse_vol_read_dense(BsSparseVol *v, BsSpField f, float *out, float ambient) {
    if (!bs_sparse_vol_sync(v, NULL, 0)) return false;
    const float *src = (const float *)v->f[f].contents;
    size_t o = 0;
    for (uint32_t z = 0; z < v->dim[2]; ++z)
        for (uint32_t y = 0; y < v->dim[1]; ++y)
            for (uint32_t x = 0; x < v->dim[0]; ++x, ++o) {
                uint32_t i = bs_sparse_cell_index(v, x, y, z);
                out[o] = i == 0xFFFFFFFFu ? ambient : src[i];
            }
    return true;
}

bool bs_sparse_vol_write_dense(BsSparseVol *v, BsSpField f, const float *in) {
    if (!bs_sparse_vol_sync(v, NULL, 0)) return false;
    float *dst = (float *)v->f[f].contents;
    size_t o = 0;
    for (uint32_t z = 0; z < v->dim[2]; ++z)
        for (uint32_t y = 0; y < v->dim[1]; ++y)
            for (uint32_t x = 0; x < v->dim[0]; ++x, ++o) {
                uint32_t i = bs_sparse_cell_index(v, x, y, z);
                if (i != 0xFFFFFFFFu) dst[i] = in[o];
            }
    return true;
}

bool bs_sparse_vol_set_background(BsSparseVol *v, const float *bg_pages) {
    if (!bs_sparse_vol_sync(v, NULL, 0)) return false;
    memcpy(v->bg.contents, bg_pages, (size_t)v->npages * 4);
    return true;
}

bool bs_sparse_vol_export(BsSparseVol *v, id<MTLCommandBuffer> cb, BsSpField f, id<MTLTexture> tex,
                          char *err, size_t err_cap) {
    if (!tex || tex.textureType != MTLTextureType3D || tex.width < v->dim[0] || tex.height < v->dim[1] ||
        tex.depth < v->dim[2]) {
        bs_err_set(err, err_cap, "AetherVol D3: export needs a 3D texture covering the domain");
        return false;
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol D3 export", err, err_cap);
    if (!ce) return false;
    BsSpUni u = bs_sparse_uniform(v, NULL);
    bs_sparse_bind(ce, v);
    [ce setComputePipelineState:g_sp[0][SpExport]];
    [ce setBytes:&u length:sizeof(u) atIndex:0];
    [ce setBuffer:v->f[f] offset:0 atIndex:SpSrcIndex];
    [ce setTexture:tex atIndex:0];
    [ce dispatchThreads:MTLSizeMake(v->dim[0], v->dim[1], v->dim[2]) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
    [ce endEncoding];
    return true;
}

// A whole coarse brick is either inside or outside the fixed nesting box:
// both dimensions are multiples of 16 coarse cells. Only exterior inventory
// is added to the fine balance. Overlap storage is a copy, never a second source.
bool bs_impact_exterior_balance(const BsImpactSim *s, BsImpactInventory *b) {
    if (!s || !b || !s->started || s->grid[1].vol.last) return false;
    const BsImpactGrid *g=s->grid+1;
    const BsSparseVol *v=&g->vol;
    if (!v->nbricks) return false;
    *b=(BsImpactInventory){0};
    simd_uint3 inner=s->grid[0].view.info.dim.xyz/(8*s->ratio);
    simd_uint3 low=(g->view.info.dim.xyz/8-inner)/2;
    low.y=0;
    const simd_float4 *q=g->q.contents, *ledger=g->budget.contents;
    const uint8_t *mask=g->walls.contents;
    const uint32_t *bc=v->bco.contents;
    for (uint32_t j=0;j<v->cap*16;++j) {
        simd_float4 flow=ledger[j], entry=ledger[v->cap*16+j];
        b->water_in+=flow.x;
        b->water_out+=flow.z;
        b->water_initial+=entry.y;
        b->enthalpy_in+=flow.y;
        b->enthalpy_out+=flow.w;
        b->enthalpy_initial+=entry.z;
    }
    for (uint32_t j=0;j<v->nbricks;++j) {
        simd_uint3 brick={bc[j]&1023u,(bc[j]>>10)&1023u,bc[j]>>20};
        if (simd_all(brick>=low) && simd_all(brick<low+inner)) continue;
        for (uint32_t k=512*j;k<512*(j+1);++k) {
            if (mask[k]&64u) continue;
            b->water+=q[k].y;
            b->enthalpy+=q[k].z;
        }
    }
    double h=g->view.info.origin_h.w, dv=h*h*h;
    b->water*=dv;
    b->water_initial*=dv;
    b->water_out*=dv;
    b->water_in*=dv;
    b->enthalpy*=dv;
    b->enthalpy_initial*=dv;
    b->enthalpy_out*=dv;
    b->enthalpy_in*=dv;
    return isfinite(b->water) && isfinite(b->enthalpy);
}


#pragma GCC visibility pop
