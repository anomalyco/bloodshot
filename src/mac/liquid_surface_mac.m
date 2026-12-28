// Deterministic Metal liquid surfacing. The host reads bounds, the page count
// and the two mesh counts to size the next pass. All spatial decisions, field
// samples, topology, filtering and vertex attributes are computed on Metal.
#import "sparse_volume_internal.h"
#import "liquid_sort.h"
#import "media_shared.h"
#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

typedef struct {
    float voxel, h, iso, center_smooth, kr, ks, kn, lambda, mu;
    uint32_t isolated, minimum, count, side;
    float radius;
    uint32_t vertices;
    float factor;
    simd_float4 origin, low;
} SurfaceParams;
_Static_assert(sizeof(SurfaceParams) == 96 && offsetof(SurfaceParams, origin) == 64,
               "Surface must match Metal uniforms");

enum {
    Histogram, Prefix, Scatter, Ranges, ScanLocal, ScanBlocks, ScanApply,
    Keys, Classify, Fit, Mark, Order, Field, Count, MeshPrefix, Emit, BuildRing, Taubin, Finish, CheckMesh, KernelCount
};
static id<MTLComputePipelineState> kernels[KernelCount];

static bool prepare(char *err, size_t cap) {
    static const char bins[] = {
#embed "shaders/liquid_bins.metal.inc"
    };
    static const char surface[] = {
#embed "shaders/liquid_surface.metal.inc"
    };
    static NSString *const names[KernelCount] = {
        @"liquid_histogram", @"liquid_prefix", @"liquid_scatter", @"liquid_ranges",
        @"sp_scan_local", @"sp_scan_blocks", @"sp_scan_apply",
        @"surface_keys", @"surface_classify", @"surface_fit", @"surface_mark", @"surface_order",
        @"surface_field", @"surface_count", @"surface_prefix", @"surface_emit", @"surface_ring",
        @"surface_taubin", @"surface_finish", @"surface_check"
    };
    if (!bs_metal_device()) {
        bs_err_set(err,cap,"Liquid surfacing needs a Metal device");
        return false;
    }
    @synchronized (bs_metal_device()) {
        if (kernels[CheckMesh]) return true;
        NSString *source = [@[bs_sparse_bricks_msl(), bs_embed_msl(bins,sizeof bins),
                              bs_embed_msl(surface,sizeof surface)] componentsJoinedByString:@"\n"];
        id<MTLComputePipelineState> built[KernelCount] = { nil };
        if (!bs_metal_compile_pipelines(source,"liquid-surface",names,KernelCount,built,err,cap)) return false;
        for (int k = 0; k < KernelCount; ++k) {
            if (built[k].maxTotalThreadsPerThreadgroup < 256 || built[k].threadExecutionWidth != 32) {
                bs_err_set(err,cap,"Liquid surfacing requires 32-wide SIMD and 256 threads per group");
                return false;
            }
        }
        for (int k = 0; k < KernelCount; ++k) kernels[k] = built[k];
    }
    return true;
}

// Keep the APIC page-scan (0,1,3,26..28) and radix (4,6..9) bindings.
enum {
    Page = 1, Bounds, Coords, Params, Points, Pairs, Scratch, Hist, Range, Keep, Fitted, Ordered,
    Phi, Cases, Cells, Blocks, Positions, Indices, Owners, Rings, Next, Vertices, Invalid,
    Flags = 26, Scan, PageCounts, BindingCount
};
typedef struct {
    SurfaceParams s;
    BsSpUni u;
    id<MTLBuffer> buffers[BindingCount];
    uint64_t bytes;
    char error[BS_ERROR_CAP];
} Grid;

static bool reject(Grid *g, const char *why) {
    bs_err_set(g->error,sizeof g->error,why);
    return false;
}

static bool alloc_buffer(Grid *g, int slot, uint64_t length) {
    id<MTLDevice> dev = bs_metal_device();
    if (length > dev.maxBufferLength || g->bytes + length > dev.recommendedMaxWorkingSetSize)
        return reject(g,"Liquid surface exceeds Metal working set");
    id<MTLBuffer> b = [dev newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (!b) return reject(g,"Liquid surface buffer allocation failed");
    g->buffers[slot] = b;
    g->bytes += b.length;
    return true;
}

static void clear_buffer(Grid *g, int slot, int value) {
    id<MTLBuffer> b = g->buffers[slot];
    memset(b.contents,value,b.length);
}

static id<MTLComputeCommandEncoder> begin(Grid *g, id<MTLCommandBuffer> cb) {
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb,"Liquid surface",g->error,sizeof g->error);
    if (!ce) return nil;
    [ce setBytes:&g->u length:sizeof g->u atIndex:0];
    [ce setBytes:&g->s length:sizeof g->s atIndex:Params];
    for (int i = 1; i < BindingCount; ++i)
        if (g->buffers[i]) [ce setBuffer:g->buffers[i] offset:0 atIndex:i];
    return ce;
}

static void run(id<MTLComputeCommandEncoder> ce, int kernel, uint32_t n) {
    [ce setComputePipelineState:kernels[kernel]];
    [ce dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}

static bool submit(Grid *g, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> ce) {
    [ce endEncoding];
    return bs_metal_finish(cb,"Liquid surface",g->error,sizeof g->error);
}

static uint32_t bin_count(const Grid *g) {
    uint32_t side = g->s.side;
    return side*side*side + 1; // final bin holds routed droplets
}
static void sort_bins(Grid *g, id<MTLComputeCommandEncoder> ce) {
    bs_liquid_sort(ce,&kernels[Histogram],&g->buffers[Pairs],&g->buffers[Scratch],g->s.count,bin_count(g));
    [ce setBytes:&g->s length:sizeof g->s atIndex:Params];
}

static float decode(uint32_t key) {
    uint32_t bits = key ^ (key >> 31 ? 0x80000000u : UINT32_MAX);
    float value;
    memcpy(&value,&bits,sizeof value);
    return value;
}

static bool fit(Grid *g, const float *p, uint32_t *keep) {
    uint64_t n = g->s.count;
    uint32_t side = 8;
    while (side < 128 && side*side*side < n/2) side *= 2;
    g->s.side = side;
    if (!alloc_buffer(g,Points,32*n) || !alloc_buffer(g,Pairs,8*n) || !alloc_buffer(g,Scratch,8*n) ||
        !alloc_buffer(g,Hist,1024*((n+255)/256)) || !alloc_buffer(g,Range,8ull*bin_count(g)) ||
        !alloc_buffer(g,Bounds,10*4) || !alloc_buffer(g,Keep,4*n) || !alloc_buffer(g,Fitted,64*n))
        return false;
    memcpy(g->buffers[Points].contents,p,32*n);
    clear_buffer(g,Range,0);
    clear_buffer(g,Bounds,0xff);
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = begin(g,cb);
    if (!ce) return false;
    run(ce,Keys,g->s.count);
    sort_bins(g,ce);
    run(ce,Classify,g->s.count);
    run(ce,Fit,g->s.count);
    if (!submit(g,cb,ce)) return false;
    memcpy(keep,g->buffers[Keep].contents,4*n);
    const uint32_t *b = g->buffers[Bounds].contents;
    if (b[0] == UINT32_MAX) return true; // all spray
    g->s.radius = -decode(b[9]);
    if (!(g->s.radius > 0) || !isfinite(g->s.radius))
        return reject(g,"Liquid surface has invalid kernel support");
    uint32_t dim[3];
    for (int a = 0; a < 3; ++a) {
        g->s.origin[a] = decode(b[a]);
        g->s.low[a] = decode(b[a+3]) - 2*g->s.voxel;
        float high = -decode(b[a+6]) + 2*g->s.voxel;
        double span = ceil((double)(high-g->s.low[a])/g->s.voxel);
        if (!(span >= 1 && span <= 1024))
            return reject(g,"Liquid surface exceeds 1024 voxels on an axis; increase voxel_size");
        dim[a] = (uint32_t)span;
    }
    g->u.dimx = dim[0]; g->u.dimy = dim[1]; g->u.dimz = dim[2];
    g->u.bx = (dim[0]+7)/8; g->u.by = (dim[1]+7)/8; g->u.bz = (dim[2]+7)/8;
    g->u.npages = g->u.bx*g->u.by*g->u.bz;
    return true;
}

static bool activate(Grid *g) {
    uint32_t pages = g->u.npages, groups = (pages+255)/256;
    if (!alloc_buffer(g,Flags,4ull*pages) || !alloc_buffer(g,Scan,4ull*pages) ||
        !alloc_buffer(g,PageCounts,4ull*(36+groups)) || !alloc_buffer(g,Ordered,64ull*g->s.count))
        return false;
    clear_buffer(g,Range,0);
    clear_buffer(g,Flags,0);
    clear_buffer(g,PageCounts,0);
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = begin(g,cb);
    if (!ce) return false;
    run(ce,Mark,g->s.count);
    sort_bins(g,ce);
    run(ce,Order,g->s.count);
    run(ce,ScanLocal,groups*256);
    run(ce,ScanBlocks,1);
    if (!submit(g,cb,ce)) return false;
    const uint32_t *counts = g->buffers[PageCounts].contents;
    if (counts[2] || !counts[0]) return reject(g,"Liquid surface exceeds max_active_bricks");
    // At most five triangles per cube. Never let either prefix wrap.
    if (counts[0] > UINT32_MAX/(512*5)) return reject(g,"Liquid surface exceeds mesh scan capacity");
    g->u.stride = counts[0];
    return true;
}

static bool count_mesh(Grid *g, const uint64_t *cases, uint64_t *stats, uint32_t max_tris) {
    uint32_t bricks = g->u.stride, cells = bricks*512;
    if (!alloc_buffer(g,Page,4ull*g->u.npages) || !alloc_buffer(g,Coords,4ull*bricks) ||
        !alloc_buffer(g,Phi,4ull*cells) || !alloc_buffer(g,Cells,12ull*cells) ||
        !alloc_buffer(g,Blocks,8ull*(2*bricks+1)) || !alloc_buffer(g,Cases,256*8)) return false;
    memcpy(g->buffers[Cases].contents,cases,256*8);
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = begin(g,cb);
    if (!ce) return false;
    run(ce,ScanApply,g->u.npages);
    run(ce,Field,cells);
    run(ce,Count,cells);
    run(ce,MeshPrefix,256);
    if (!submit(g,cb,ce)) return false;
    const uint32_t *totals = (const uint32_t *)g->buffers[Blocks].contents + 4*bricks;
    if (totals[1] > max_tris || totals[1] > UINT32_MAX/3)
        return reject(g,"Liquid surface exceeds max_tris or index capacity");
    g->s.vertices = totals[0];
    stats[0] = g->u.npages;
    stats[1] = bricks;
    stats[2] = totals[0];
    stats[3] = totals[1];
    return true;
}

static bool emit_mesh(Grid *g, uint64_t tris, uint32_t iters) {
    uint32_t n = g->s.vertices;
    if (!alloc_buffer(g,Positions,16ull*n) || !alloc_buffer(g,Indices,12*tris) ||
        !alloc_buffer(g,Owners,4ull*n) || !alloc_buffer(g,Rings,84ull*n) ||
        !alloc_buffer(g,Vertices,44ull*n) || !alloc_buffer(g,Invalid,4) ||
        (iters && !alloc_buffer(g,Next,16ull*n))) return false;
    clear_buffer(g,Invalid,0);
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = begin(g,cb);
    if (!ce) return false;
    run(ce,Emit,512*g->u.stride);
    run(ce,BuildRing,n);
    for (uint32_t j = 0; j < iters; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            g->s.factor = pass ? g->s.mu : g->s.lambda;
            [ce setBytes:&g->s length:sizeof g->s atIndex:Params];
            [ce setBuffer:g->buffers[pass ? Next : Positions] offset:0 atIndex:Positions];
            [ce setBuffer:g->buffers[pass ? Positions : Next] offset:0 atIndex:Next];
            run(ce,Taubin,n);
        }
    }
    [ce setBuffer:g->buffers[Positions] offset:0 atIndex:Positions];
    run(ce,Finish,n);
    run(ce,CheckMesh,(uint32_t)tris);
    if (!submit(g,cb,ce)) return false;
    if (*(uint32_t *)g->buffers[Invalid].contents)
        return reject(g,"Degenerate liquid triangle; check world scale or smoothing");
    return true;
}

// Only the two compact streams live across the FFI allocation boundary.
// Generation-checked handles are consumed even on a read size mismatch.
enum { SlotCount = 64 };
static struct {
    uint64_t generation;
    id<MTLBuffer> vertices, indices;
} slots[SlotCount];

static uint64_t retain_mesh(Grid *g) {
    @synchronized (bs_metal_device()) {
        for (uint32_t i = 0; i < SlotCount; ++i) {
            if (slots[i].vertices) continue;
            slots[i].generation = bs_handle_next_gen(slots[i].generation);
            slots[i].vertices = g->buffers[Vertices];
            slots[i].indices = g->buffers[Indices];
            return bs_handle_make(i,slots[i].generation);
        }
    }
    return 0;
}

BLOODSHOT_EXPORT uint64_t bloodshot_liquid_surface_read(uint64_t handle, float *out, uint64_t nv,
                                                       uint32_t *ids, uint64_t ni) {
    @autoreleasepool {
        uint32_t i;
        uint64_t generation;
        if (!bs_handle_split(handle,SlotCount,&i,&generation)) return 0;
        id<MTLBuffer> vertices, indices;
        @synchronized (bs_metal_device()) {
            if (slots[i].generation != generation || !slots[i].vertices) return 0;
            vertices = slots[i].vertices;
            indices = slots[i].indices;
            slots[i].vertices = slots[i].indices = nil;
        }
        if (!out || !ids || nv != vertices.length/4 || ni != indices.length/4) return 0;
        memcpy(out,vertices.contents,vertices.length);
        memcpy(ids,indices.contents,indices.length);
        return 1;
    }
}

static bool surface(Grid *g, const uint32_t *limits, const uint64_t *cases, const float *p,
                    uint32_t *keep, uint64_t *stats) {
    if (!g->s.count) return true;
    if (!prepare(g->error,sizeof g->error) || !fit(g,p,keep)) return false;
    if (g->u.npages) {
        if (!activate(g) || !count_mesh(g,cases,stats,limits[4])) return false;
        if (g->s.vertices) {
            if (!emit_mesh(g,stats[3],limits[2])) return false;
            const float *vertices = g->buffers[Vertices].contents;
            for (uint64_t j = 0; j < 11ull*g->s.vertices; ++j)
                if (!isfinite(vertices[j])) return reject(g,"Non-finite liquid surface vertex");
            stats[5] = retain_mesh(g);
            if (!stats[5]) return reject(g,"Liquid surface readback slots exhausted");
        }
    }
    stats[4] = g->bytes;
    return true;
}

// The packed table comes from Blood. Check its bounds before using its
// nibbles as GPU array indices. Each triangle visits a given edge at most
// once, which bounds its incident ring to 4 cubes x 5 triangles.
static bool valid_cases(const uint64_t *cases) {
    for (uint32_t mask = 0; mask < 256; ++mask) {
        uint64_t row = cases[mask];
        uint32_t n = row >> 60;
        if (n > 5 || (n == 0) != (mask == 0 || mask == 255)) return false;
        for (uint32_t t = 0; t < n; ++t) {
            uint32_t seen = 0;
            for (int j = 0; j < 3; ++j, row >>= 4) {
                uint32_t edge = row & 15, axis = edge >> 2, b = edge & 3;
                if (edge >= 12 || (seen & (1u << edge))) return false;
                seen |= 1u << edge;
                uint32_t a = axis == 0 ? 2*b : (axis == 1 ? (b & 1) + 2*(b & 2) : b);
                if (!(((mask >> a) ^ (mask >> (a + (1u << axis)))) & 1)) return false;
            }
        }
    }
    return true;
}

BLOODSHOT_EXPORT uint64_t bloodshot_liquid_surface(const float *params, uint64_t np,
    const uint32_t *limits, uint64_t nl, const uint64_t *cases, uint64_t nc, const float *p, uint64_t n,
    uint32_t *keep, uint64_t nk, uint64_t *stats, uint64_t ns, uint8_t *error, uint64_t cap) {
    @autoreleasepool {
        Grid g = {0};
        reject(&g,"Invalid Metal liquid surfacing inputs");
        if (params && np == 9 && limits && nl == 5 && cases && nc == 256 && (p || !n) &&
            n <= UINT32_MAX && n%8 == 0 && nk == n/8 && (keep || !nk) && stats && ns >= 6 &&
            limits[2] <= 4096 && valid_cases(cases)) {
            memcpy(&g.s,params,9*sizeof(float));
            g.s.isolated = limits[0];
            g.s.minimum = limits[1];
            g.s.count = (uint32_t)nk;
            g.u.cap = limits[3];
            memset(stats,0,6*sizeof(uint64_t));
            if (surface(&g,limits,cases,p,keep,stats)) return 0;
        }
        return bs_err_copy(g.error,sizeof g.error,error,cap);
    }
}

#pragma GCC visibility pop
