// One stateless, transactional sparse APIC step. Only the active page
// footprint, CFL bound and compact particle stream cross the CPU/GPU seam.
// Transfer, cut cells, the entire pressure hierarchy and advection are Metal.
#import "sparse_volume_internal.h"
#import "liquid_sort.h"
#include <math.h>
#include <simd/simd.h>
#include <stdlib.h>

#pragma GCC visibility push(hidden)

typedef simd_float4 F4;
typedef struct {
    F4 extent_walls, origin_h, gravity_rho, fluid, step, solve;
    uint32_t count, solids;
    float elapsed, contact;
    F4 carreau, carreau_extra;
} LiquidParams;
_Static_assert(sizeof(LiquidParams) == 144, "liquid uniforms must match the Metal layout");
_Static_assert(offsetof(LiquidParams, count) == 24*sizeof(float), "liquid parameter layout");
_Static_assert(offsetof(LiquidParams, carreau) == 112, "liquid carreau layout");

enum {
    Keys, Histogram, Prefix, Scatter, Ranges, P2g, CutCells, Diffuse, Viscosity, DiffuseVar, Smooth, Normals, Jump,
    System, Gauge, Gradient, Extend, Finish, G2p, KernelCount
};
static id<MTLComputePipelineState> kernels[KernelCount];

static bool prepare(char *err, size_t cap) {
    static const char bins[] = {
#embed "shaders/liquid_bins.metal.inc"
    };
    static const char boundary[] = {
#embed "shaders/liquid_boundary.metal.inc"
    };
    static const char apic[] = {
#embed "shaders/liquid_apic.metal.inc"
    };
    static NSString *const names[KernelCount] = {
        @"liquid_keys", @"liquid_histogram", @"liquid_prefix", @"liquid_scatter",
        @"liquid_ranges", @"liquid_p2g", @"liquid_cut_cells", @"liquid_diffuse",
        @"liquid_viscosity", @"liquid_diffuse_var", @"liquid_smooth",
        @"liquid_normals", @"liquid_jump", @"liquid_system", @"liquid_gauge", @"liquid_gradient", @"liquid_extend",
        @"liquid_finish", @"liquid_g2p"
    };
    if (!bs_metal_device() || !bs_sparse_prepare_liquid(err,cap)) return false;
    @synchronized (bs_metal_device()) {
        if (kernels[G2p]) return true;
        NSString *source = [@[bs_sparse_bricks_msl(), bs_embed_msl(bins,sizeof bins),
                              bs_embed_msl(boundary,sizeof boundary), bs_embed_msl(apic,sizeof apic)]
                            componentsJoinedByString:@"\n"];
        id<MTLComputePipelineState> built[KernelCount] = { nil };
        if (!bs_metal_compile_pipelines(source,"liquid-sim",names,KernelCount,built,err,cap)) return false;
        for (int k = 0; k < KernelCount; ++k) {
            if (built[k].maxTotalThreadsPerThreadgroup < 256 || built[k].threadExecutionWidth != 32) {
                bs_err_set(err,cap,"Liquid requires 32-wide SIMD groups and 256 threads per group");
                return false;
            }
        }
        for (int k = 0; k < KernelCount; ++k) kernels[k] = built[k];
    }
    return true;
}

typedef struct {
    BsSparseVol v;
    BsSpUni u;
    LiquidParams l;
    id<MTLBuffer> particles, solids, pairs, scratch, hist, range, faces, matrix, delta, next, stats;
    uint64_t bytes;
} LiquidGrid;

static id<MTLBuffer> buffer(LiquidGrid *g, uint64_t n) {
    if (n < 16) n = 16;
    id<MTLBuffer> b = [bs_metal_device() newBufferWithLength:n options:MTLResourceStorageModeShared];
    g->bytes += b.length;
    return b;
}

// Size the pool exactly before allocating any cell fields. Two ghost cells
// below and three above cover both staggered faces, including open outflow.
// The shared integer page scan assigns slots in canonical page order.
static bool allocate_grid(LiquidGrid *g, const float *p, const float *solid, char *err, size_t cap) {
    LiquidParams l = g->l;
    uint32_t b[3];
    for (int a = 0; a < 3; ++a) b[a] = ((uint32_t)l.extent_walls[a] + 12)/8;
    uint32_t pages = b[0]*b[1]*b[2], count = 0;
    uint32_t *flags = calloc(pages,sizeof(*flags));
    if (!flags) return false;
    int halo = (int)fmaxf(3, l.step.w + 1);
    for (uint32_t i = 0; i < l.count; ++i) {
        int lo[3], hi[3];
        for (int a = 0; a < 3; ++a) {
            float x = (p[16*i+a] - l.origin_h[a])/l.origin_h.w;
            if (!(x >= -0.5f && x <= l.extent_walls[a]+0.5f)) {
                free(flags);
                bs_err_set(err,cap,"Liquid particle outside grid");
                return false;
            }
            int c = (int)floorf(x+2);
            lo[a] = c < halo ? 0 : (c-halo)/8;
            hi[a] = (c+halo)/8;
            if (hi[a] >= (int)b[a]) hi[a] = (int)b[a]-1;
        }
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x) {
                    uint32_t j = x+b[0]*(y+b[1]*z);
                    count += 1-flags[j];
                    flags[j] = 1;
                }
    }
    uint64_t cells = (uint64_t)count*512, pairs = 4ull*l.count;
    id<MTLDevice> dev = bs_metal_device();
    // Bound single allocations and the whole step before taking any buffers.
    // 16 scalar fields + 73 coarse cells per brick, 128 B of MAC data per
    // fine cell, one particle and two key arrays per four pairs, plus scans.
    uint64_t obstacles = 80ull*l.solids;
    uint64_t bytes = cells*202 + pairs*40 + pages*24ull + obstacles + 4096;
    if (cells*48 > dev.maxBufferLength || pairs*16 > dev.maxBufferLength ||
        obstacles > dev.maxBufferLength || bytes > dev.recommendedMaxWorkingSetSize) {
        free(flags);
        bs_err_set(err,cap,"Sparse liquid footprint exceeds Metal working set");
        return false;
    }
    BsSparseVol *v = &g->v;
    bool ok = bs_sparse_vol_init(v,8*b[0],8*b[1],8*b[2],count,err,cap);
    if (ok) memcpy(v->pflag.contents,flags,pages*sizeof(*flags));
    free(flags);
    if (!ok) return false;
    g->u = bs_sparse_uniform(v,NULL);
    g->u.flags = BsSpLiquid;
    g->u.h = l.origin_h.w;
    g->u.dt = l.step.x;
    g->u.thresh = l.solve.x*g->u.h;
    g->bytes = v->bytes;
    g->particles = buffer(g,pairs*16);
    // Even with zero obstacles Metal validates one full LiquidSolid.
    g->solids = buffer(g,l.solids ? obstacles : 80);
    g->pairs = buffer(g,pairs*8);
    g->scratch = buffer(g,pairs*8);
    g->hist = buffer(g,1024ull*((pairs+255)/256));
    g->range = buffer(g,cells*32);
    g->faces = buffer(g,cells*48);
    g->matrix = buffer(g,cells*16);
    g->delta = buffer(g,cells*16);
    g->next = buffer(g,cells*16);
    g->stats = buffer(g,5*sizeof(uint32_t));
    if (!g->particles || !g->solids || !g->pairs || !g->scratch || !g->hist || !g->range ||
        !g->faces || !g->matrix || !g->delta || !g->next || !g->stats) return false;
    memcpy(g->particles.contents,p,pairs*16);
    if (l.solids) memcpy(g->solids.contents,solid,obstacles);
    memset(g->range.contents,0,g->range.length);
    memset(g->stats.contents,0,g->stats.length);
    return true;
}

static void run(id<MTLComputeCommandEncoder> ce, int k, uint32_t n) {
    [ce setComputePipelineState:kernels[k]];
    [ce dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}

static void bind_grid(id<MTLComputeCommandEncoder> ce, LiquidGrid *g) {
    BsSparseVol *v = &g->v;
    [ce setBytes:&g->u length:sizeof(g->u) atIndex:0];
    [ce setBytes:&g->l length:sizeof(g->l) atIndex:4];
    [ce setBuffer:v->page offset:0 atIndex:1];
    [ce setBuffer:v->nbr offset:0 atIndex:2];
    [ce setBuffer:v->bco offset:0 atIndex:3];
    [ce setBuffer:g->particles offset:0 atIndex:5];
    [ce setBuffer:g->pairs offset:0 atIndex:6];
    [ce setBuffer:g->scratch offset:0 atIndex:7];
    [ce setBuffer:g->hist offset:0 atIndex:8];
    [ce setBuffer:g->range offset:0 atIndex:9];
    [ce setBuffer:g->solids offset:0 atIndex:10];
    [ce setBuffer:g->faces offset:0 atIndex:11];
    [ce setBuffer:g->matrix offset:0 atIndex:12];
    [ce setBuffer:v->f[BsSpT1] offset:0 atIndex:13];
    [ce setBuffer:v->f[BsSpU1] offset:0 atIndex:18];
    [ce setBuffer:v->f[BsSpPhi] offset:0 atIndex:14];
    [ce setBuffer:v->f[BsSpRhs] offset:0 atIndex:15];
    [ce setBuffer:v->f[BsSpS0] offset:0 atIndex:22];
    [ce setBuffer:g->delta offset:0 atIndex:23];
    [ce setBuffer:g->next offset:0 atIndex:24];
    [ce setBuffer:v->f[BsSpU0] offset:0 atIndex:25];
    [ce setBuffer:v->f[BsSpV0] offset:0 atIndex:26];
    [ce setBuffer:v->f[BsSpW0] offset:0 atIndex:27];
    [ce setBuffer:g->stats offset:0 atIndex:29];
}

static void transfer(id<MTLComputeCommandEncoder> ce, LiquidGrid *g) {
    LiquidParams l = g->l;
    BsSparseVol *v = &g->v;
    uint32_t cells = 512*v->cap;
    bind_grid(ce,g);
    run(ce,Keys,l.count);
    bs_liquid_sort(ce,&kernels[Histogram],&g->pairs,&g->scratch,4*l.count,4*cells);
    [ce setBytes:&l length:sizeof l atIndex:4];
    if (l.solids) [ce setBuffer:v->f[BsSpT0] offset:0 atIndex:13];
    run(ce,P2g,cells);
    if (l.solids) {
        [ce setBuffer:v->f[BsSpT1] offset:0 atIndex:19];
        run(ce,CutCells,cells);
        [ce setBuffer:v->f[BsSpT1] offset:0 atIndex:13];
    }
    if (l.carreau_extra.y > 0) {
        // Pressure scratch BsSpR is idle until surface tension / projection.
        [ce setBuffer:v->f[BsSpR] offset:0 atIndex:16];
        run(ce,Viscosity,cells);
        run(ce,DiffuseVar,cells);
    } else if (l.fluid.w > 0) {
        run(ce,Diffuse,cells);
    }
    if (l.fluid.x > 0) {
        // Pressure scratch is still idle. Preserve the original SDF for theta.
        [ce setBuffer:v->f[BsSpT1] offset:0 atIndex:16];
        [ce setBuffer:v->f[BsSpR] offset:0 atIndex:17];
        run(ce,Smooth,cells);
        [ce setBuffer:v->f[BsSpR] offset:0 atIndex:16];
        [ce setBuffer:v->f[BsSpZ] offset:0 atIndex:17];
        run(ce,Smooth,cells);
        [ce setBuffer:v->f[BsSpZ] offset:0 atIndex:16];
        run(ce,Normals,cells);
        run(ce,Jump,cells);
    }
    run(ce,System,cells);
    run(ce,Gauge,256);
}

static bool advance(LiquidGrid *g, char *err, size_t cap) {
    BsSparseVol *v = &g->v;
    uint32_t max_iters = (uint32_t)g->l.solve.y, cells = 512*v->cap;
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb,"Liquid transfer",err,cap);
    if (!ce) return false;
    bs_sparse_bind(ce,v);
    bs_sparse_assign_pages(ce,v,g->u);
    transfer(ce,g);
    // Read the convergence flag once per batch, not once per V-cycle.
    for (uint32_t i = 0; i < max_iters; i += 12) {
        bs_sparse_bind(ce,v);
        [ce setBuffer:g->matrix offset:0 atIndex:12];
        uint32_t n = max_iters-i > 12 ? 12 : max_iters-i;
        bs_sparse_liquid_solve(ce,v,g->u,i==0,n);
        [ce endEncoding];
        if (!bs_metal_finish(cb,"Liquid projection",err,cap)) return false;
        if (((float *)v->scal.contents)[9] != 0 || i+n == max_iters) break;
        cb = [bs_metal_queue() commandBuffer];
        ce = bs_metal_compute(cb,"Liquid pressure",err,cap);
        if (!ce) return false;
    }
    cb = [bs_metal_queue() commandBuffer];
    ce = bs_metal_compute(cb,"Liquid advection",err,cap);
    if (!ce) return false;
    bind_grid(ce,g);
    run(ce,Gradient,cells);
    for (uint32_t j = 0; j < 2 + g->l.step.w; ++j) {
        if (j == 2) {
            BsSpUni velocity = g->u;
            velocity.mode = 1;
            [ce setBytes:&velocity length:sizeof velocity atIndex:0];
        }
        run(ce,Extend,cells);
        id<MTLBuffer> temp = g->delta;
        g->delta = g->next;
        g->next = temp;
        [ce setBuffer:g->delta offset:0 atIndex:23];
        [ce setBuffer:g->next offset:0 atIndex:24];
    }
    run(ce,Finish,cells);
    run(ce,G2p,g->l.count);
    [ce endEncoding];
    return bs_metal_finish(cb,"Liquid advection",err,cap);
}

static bool finite_values(const float *p, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) if (!isfinite(p[i])) return false;
    return true;
}
static float length3(const float *v) {
    return sqrtf(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
}
static bool simulate(LiquidParams l, float *p, const float *solid, double *out, char *err, size_t cap) {
    if (!l.count) return true;
    if (!prepare(err,cap)) return false;
    float h = l.origin_h.w, dt = l.step.x;
    float vmax = 0;
    for (uint32_t j = 0; j < l.count; ++j) {
        if (!(p[16*j+15] > 0)) {
            bs_err_set(err,cap,"Liquid particle mass must be positive");
            return false;
        }
        vmax = fmaxf(vmax,length3(p+16*j+3));
    }
    for (uint32_t j = 0; j < l.solids; ++j) {
        const float *c = solid+20*j;
        simd_float3 corner = l.origin_h.xyz - (simd_float3){c[0],c[1],c[2]};
        simd_float3 far = simd_max(simd_abs(corner),simd_abs(corner + l.extent_walls.xyz*h));
        float linear = length3(c+8);
        vmax = fmaxf(vmax,linear + length3(c+12)*(simd_length(far)+linear*dt));
    }
    float speed = vmax + sqrtf(2*h*simd_length(l.gravity_rho.xyz));
    float needed = fmaxf(dt*speed/(l.step.y*h), 6*l.fluid.w*dt/(l.gravity_rho.w*h*h));
    uint32_t steps = (uint32_t)fminf(l.step.z,fmaxf(1,ceilf(needed)));
    l.step.x = dt/steps;
    if (6*l.fluid.w*l.step.x > 1.00001f*l.gravity_rho.w*h*h) {
        bs_err_set(err,cap,"Viscosity exceeds the explicit stability limit; increase max_substeps or use LiquidWorld");
        return false;
    }
    l.carreau_extra.z = l.gravity_rho.w*h*h/(6.0f*l.step.x);
    for (uint32_t s = 0; s < steps && l.count; ++s) @autoreleasepool {
        LiquidGrid g = {0};
        l.elapsed = s*l.step.x;
        g.l = l;
        if (!allocate_grid(&g,p,solid,err,cap) || !advance(&g,err,cap)) return false;
        const float *src = g.particles.contents;
        if (!finite_values(src,16ull*l.count)) {
            bs_err_set(err,cap,"Non-finite liquid particle after projection");
            return false;
        }
        uint32_t count = 0;
        for (uint32_t j = 0; j < l.count; ++j) {
            const float *particle = src + 16*j;
            bool keep = true;
            for (int a = 0; a < 3; ++a) {
                float x = (particle[a] - l.origin_h[a])/h;
                if (x < -0.5f || x > l.extent_walls[a]+0.5f) keep = false;
            }
            if (!keep) continue;
            out[7] = fmax(out[7],length3(particle+3));
            memcpy(p+16*count++,particle,64);
        }
        l.count = count;
        const float *stats = g.stats.contents;
        out[0] = fmax(out[0],g.v.cap);
        out[1] = fmax(out[1],g.bytes);
        out[2] = fmax(out[2],stats[2]);
        out[3] = ((const uint32_t *)g.stats.contents)[0];
        out[4] = s+1;
        out[5] = fmax(out[5],((float *)g.v.scal.contents)[8]);
        out[6] = fmax(out[6],stats[1]);
        out[8] = count;
    }
    return true;
}

static bool valid(LiquidParams l, const float *solid) {
    if (simd_any(l.extent_walls.xyz < 2) || simd_any(l.extent_walls.xyz > 512) ||
        l.origin_h.w < 1e-5f || l.gravity_rho.w <= 0 || l.fluid.x < 0 || l.fluid.w < 0 ||
        l.fluid.z < 0 || l.fluid.z > 1 || l.step.x <= 0 || l.step.y <= 0 || l.step.z < 1 ||
        l.step.z > 4096 || l.step.w < 0 || l.step.w > 16 || l.solve.x <= 0 ||
        l.solve.y < 1 || l.solve.y > 4096 || l.solve.w < 0 || l.solve.w > 1) return false;
    for (uint32_t j = 0; j < l.solids; ++j) {
        const float *c = solid+20*j, *a = c+16;
        if (c[11] < 0 || c[11] > 1) return false;
        if (c[3] == 0 && a[0] > 0 && a[1] > 0 && a[2] > 0) continue;
        if (c[3] == 1 && a[0] > 0) continue;
        if (c[3] == 2 && a[0] > 0 && a[1] > 0) continue;
        if (c[3] == 3 && a[0] > 0 && a[1] > 0 && a[2] >= a[3] && a[3] > 0) continue;
        if (c[3] == 4 && length3(a) > 1e-8f) continue;
        return false;
    }
    return true;
}

// Return zero on success or the diagnostic length on failure. The particle
// packet belongs to the Blood wrapper and only commits back on success.
BLOODSHOT_EXPORT uint64_t bloodshot_liquid_step(const float *params, uint64_t np, const float *solid,
    uint64_t ns, float *particles, uint64_t n, double *out, uint64_t no, uint8_t *error, uint64_t cap) {
    @autoreleasepool {
        char err[BS_ERROR_CAP] = "Invalid sparse liquid input";
        if (params && np == 31 && params[24] >= 0 && params[24] <= 3.141593f &&
            (params[25] == 0.0f || params[25] == 1.0f) && (solid || !ns) && ns%20 == 0 && ns <= UINT32_MAX &&
            (particles || !n) && n%16 == 0 && n <= UINT32_MAX && out && no >= 9 &&
            finite_values(params,np) && finite_values(solid,ns) && finite_values(particles,n)) {
            LiquidParams l = {0};
            memcpy(&l,params,24*sizeof(float));
            l.contact = cosf(params[24]);
            if (fabsf(l.contact) < 1e-4f) l.contact = 0;
            bool visc_ok = true;
            if (params[25] == 1.0f) {
                float m0 = params[26], mi = params[27], lam = params[28], vn = params[29], va = params[30];
                if (m0 < 0.0f || mi < 0.0f || lam < 0.0f || vn < 0.0f || va < 1.0e-3f) {
                    visc_ok = false;
                } else if (m0 == mi || vn == 1.0f || lam == 0.0f) {
                    // Degenerate Carreau-Yasuda is identically Newtonian.
                    l.fluid.w = m0;
                } else {
                    l.fluid.w = fmaxf(m0, mi);
                    l.carreau = (F4){m0, mi, lam, vn};
                    l.carreau_extra = (F4){va, 1.0f, 0.0f, 0.0f};
                }
            }
            l.count = (uint32_t)(n/16);
            l.solids = (uint32_t)(ns/20);
            memset(out,0,9*sizeof(double));
            if (visc_ok && valid(l,solid)) {
                bs_err_set(err,sizeof err,"Liquid allocation or Metal device unavailable");
                if (simulate(l,particles,solid,out,err,sizeof err)) return 0;
            }
        }
        return bs_err_copy(err,sizeof err,error,cap);
    }
}

#pragma GCC visibility pop
