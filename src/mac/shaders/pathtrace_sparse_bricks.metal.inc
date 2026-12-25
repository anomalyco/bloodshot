// AetherVol D3: the shared sparse 8^3 active-brick pool (sparse_volume_internal.h).
// A dense coarse page table maps each brick coordinate to a 32-bit pool slot; slots are dealt in
// page order by an integer prefix sum, so activation is deterministic. Cell arrays are
// slot-major and colour-split: index = slot * 512 + 256 ((x + y + z) & 1) + 32 z + 4 y + x / 2,
// so a red-black half sweep reads and writes one contiguous half of each brick. Coarse multigrid
// levels (n = 4, 2, 1 cells per brick side) are plain x-fastest. Buffers sit at fixed indices for every kernel:
// 0 uni, 1 page, 2 nbr, 3 bco, 4-9 u0 v0 w0 u1 v1 w1, 10-13 s0 t0 s1 t1, 14 phi, 15 rhs, 16 r,
// 17 z, 18 p, 19 ap, 20 partial, 21 scal, 22 lx, 23 lb, 24 lcoef, 25 bg, 26 pflag, 27 scan,
// 28 blk, 29 page_old, 30 src.
#include <metal_stdlib>
using namespace metal;

constant uint SP_NONE = 0xFFFFFFFFu;  // inactive page; a face into it is Dirichlet at bg
constant uint SP_WALL = 0xFFFFFFFEu;  // closed domain face: zero normal flow, Neumann pressure
constant uint SP_OPEN = 0xFFFFFFFDu;  // open domain face: Dirichlet pi = 0
constant uint SP_CODE = 0xFFFFFFF0u;  // slot values at or above this are codes

struct SpUni {
    uint dimx, dimy, dimz, bx;
    uint by, bz, stride, cap;
    uint level, color, mode, open_mask;
    uint flags, npages, pad0, pad1;
    float h, dt, rho_l, rho_h;
    float buoy_s, buoy_t, gravity, sdiv_t;
    float omega_c, thresh, h_over_ghost, release_s;
};

constant uint SP_VARRHO = 1u;  // SpUni.flags: beta from smoke-derived density
constant uint SP_HYDRO = 2u;   // SpUni.flags: gravity acts on rho - rho_l (ambient hydrostatics removed)

inline uint sp_page_lin(constant SpUni &u, uint3 b) { return b.x + u.bx * (b.y + u.by * b.z); }
inline uint3 sp_unpack(uint c) { return uint3(c & 1023u, (c >> 10) & 1023u, c >> 20); }
inline uint sp_pack(uint3 b) { return b.x | (b.y << 10) | (b.z << 20); }
inline uint3 sp_bdim(constant SpUni &u) { return uint3(u.bx, u.by, u.bz); }
inline int3 sp_cdim(constant SpUni &u) { return int3(int(u.dimx), int(u.dimy), int(u.dimz)); }

// Unit step across face d (0 -x, 1 +x, 2 -y, 3 +y, 4 -z, 5 +z).
inline int3 sp_dir(uint d) {
    int s = (d & 1u) ? 1 : -1;
    return d < 2u ? int3(s, 0, 0) : (d < 4u ? int3(0, s, 0) : int3(0, 0, s));
}

inline uint sp_domain_code(constant SpUni &u, uint d) {
    return ((u.open_mask >> d) & 1u) ? SP_OPEN : SP_WALL;
}

// Page of the brick next to brick `b` across face d, or SP_CODE.. when it leaves the domain.
inline uint sp_page_across(constant SpUni &u, uint3 b, uint d) {
    int3 nb = int3(b) + sp_dir(d);
    if (any(nb < 0) || any(nb >= int3(sp_bdim(u)))) return SP_CODE;
    return sp_page_lin(u, uint3(nb));
}

inline uint sp_local(uint3 c, uint ln) {
    if (ln == 3u) return (((c.x + c.y + c.z) & 1u) << 8) | (c.z << 5) | (c.y << 2) | (c.x >> 1);
    return c.x | (c.y << ln) | (c.z << (2u * ln));
}
inline uint3 sp_lcell(uint local, uint ln) {
    if (ln == 3u) {
        uint z = (local >> 5) & 7u, y = (local >> 2) & 7u;
        return uint3(((local & 3u) << 1) | (((local >> 8) + y + z) & 1u), y, z);
    }
    uint m = (1u << ln) - 1u;
    return uint3(local & m, (local >> ln) & m, local >> (2u * ln));
}

// Pool index of the neighbour across face d of cell `lc` (side n = 1 << ln) in `slot`, or a code.
inline uint sp_nbr_cell(device const uint *nbr, uint slot, uint3 lc, uint ln, uint d) {
    uint ax = d >> 1;
    if (ln == 3u) {
        // Colour-split level 0: every unit step flips the colour half; x moves the packed x / 2.
        bool pos = (d & 1u) != 0u;
        bool inside = pos ? lc[ax] < 7u : lc[ax] > 0u;
        uint s = inside ? slot : nbr[slot * 6u + d];
        if (s >= SP_CODE) return s;
        uint li = sp_local(lc, 3u) ^ 256u;
        uint sh = ax == 0u ? 0u : (ax == 1u ? 2u : 5u), m = ax == 0u ? 3u : (7u << sh);
        if (!inside) li = pos ? (li & ~m) : (li | m);
        else if (ax == 0u) li = pos ? li + (lc.x & 1u) : li - (1u - (lc.x & 1u));
        else li = pos ? li + (1u << sh) : li - (1u << sh);
        return (s << 9) | li;
    }
    uint n = 1u << ln;
    uint3 c = lc;
    uint s = slot;
    if (d & 1u) {
        if (c[ax] + 1u < n) c[ax] += 1u;
        else {
            s = nbr[slot * 6u + d];
            c[ax] = 0u;
        }
    } else {
        if (c[ax] > 0u) c[ax] -= 1u;
        else {
            s = nbr[slot * 6u + d];
            c[ax] = n - 1u;
        }
    }
    if (s >= SP_CODE) return s;
    return (s << (3u * ln)) | sp_local(c, ln);
}

// Pool index of global cell `g` (already inside the domain), or SP_NONE.
inline uint sp_cell_index(constant SpUni &u, device const uint *page, int3 g) {
    uint s = page[sp_page_lin(u, uint3(g) >> 3)];
    if (s == SP_NONE) return SP_NONE;
    return (s << 9) | sp_local(uint3(g) & 7u, 3u);
}

// Field value at global cell `g`, clamped to the domain; inactive bricks read `amb`.
inline float sp_fetch(constant SpUni &u, device const uint *page, device const float *f, int3 g, float amb) {
    g = clamp(g, int3(0), sp_cdim(u) - 1);
    uint i = sp_cell_index(u, page, g);
    return i == SP_NONE ? amb : f[i];
}

// Trilinear sample of a cell-sampled field at `q` (sample i sits at q = i). One page lookup
// when all eight taps share a brick, one per tap otherwise.
inline float sp_trilerp(constant SpUni &u, device const uint *page, device const float *f, float3 q, float amb) {
    float3 fl = floor(q);
    float3 t = q - fl;
    int3 dm = sp_cdim(u) - 1;
    int3 a = clamp(int3(fl), int3(0), dm);
    int3 b = clamp(int3(fl) + 1, int3(0), dm);
    float c[8];
    if (all((a >> 3) == (b >> 3))) {
        uint s = page[sp_page_lin(u, uint3(a) >> 3)];
        if (s == SP_NONE) return amb;
        uint3 la = uint3(a) & 7u, lb = uint3(b) & 7u;
        uint base = s << 9;
        for (uint k = 0u; k < 8u; ++k) {
            uint3 l = uint3((k & 1u) ? lb.x : la.x, (k & 2u) ? lb.y : la.y, (k & 4u) ? lb.z : la.z);
            c[k] = f[base | sp_local(l, 3u)];
        }
    } else {
        for (uint k = 0u; k < 8u; ++k) {
            int3 g = int3((k & 1u) ? b.x : a.x, (k & 2u) ? b.y : a.y, (k & 4u) ? b.z : a.z);
            uint i = sp_cell_index(u, page, g);
            c[k] = i == SP_NONE ? amb : f[i];
        }
    }
    float x0 = mix(c[0], c[1], t.x), x1 = mix(c[2], c[3], t.x);
    float x2 = mix(c[4], c[5], t.x), x3 = mix(c[6], c[7], t.x);
    return mix(mix(x0, x1, t.y), mix(x2, x3, t.y), t.z);
}

// Fixed-order threadgroup sum over 256 threads (eight simdgroups); valid in thread 0 only.
inline float sp_tg_sum(float v, threadgroup float *tg, uint tid) {
    for (ushort o = 16; o > 0; o >>= 1)
        v += simd_shuffle_down(v, o);
    if ((tid & 31u) == 0u) tg[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    if (tid == 0u)
        for (uint i = 0u; i < 8u; ++i)
            s += tg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// ---- activation: flag -> exclusive prefix sum in 256-page blocks -> slots in page order ----

kernel void sp_scan_local(constant SpUni &u [[buffer(0)]], device const uint *flag [[buffer(26)]],
                          device uint *scan [[buffer(27)]], device uint *blk [[buffer(28)]],
                          uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                          uint tg [[threadgroup_position_in_grid]]) {
    threadgroup uint part[8];
    uint f = gid < u.npages ? min(flag[gid], 1u) : 0u;
    uint ex = simd_prefix_exclusive_sum(f);
    if ((tid & 31u) == 31u) part[tid >> 5] = ex + f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint i = 0u; i < (tid >> 5); ++i)
        base += part[i];
    if (gid < u.npages) scan[gid] = base + ex;
    if (tid == 255u) blk[36u + tg] = base + ex + f;
}

// blk[0..3] = live, peak live, overflow events (sticky), largest request.
// Ten dispatch triplets follow, one per log2(threads / brick). The block scan begins
// at word 36. No partially populated pool is ever handed to a solver kernel.
inline void sp_dispatch_sizes(device uint *blk, uint n) {
    for (uint k = 0u; k <= 9u; ++k) {
        uint count = n << k;
        blk[4u + 3u * k] = (count >> 8) + uint((count & 255u) != 0u);
        blk[5u + 3u * k] = 1u;
        blk[6u + 3u * k] = 1u;
    }
}
kernel void sp_scan_blocks(constant SpUni &u [[buffer(0)]], device uint *blk [[buffer(28)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) return;
    uint nblk = (u.npages + 255u) >> 8, acc = 0u;
    for (uint i = 0u; i < nblk; ++i) {
        uint t = blk[36u + i];
        blk[36u + i] = acc;
        acc += t;
    }
    blk[2] += uint(acc > u.cap);
    blk[3] = max(acc, blk[3]);
    blk[0] = blk[2] ? 0u : acc;
    blk[1] = max(blk[0], blk[1]);
    sp_dispatch_sizes(blk, blk[0]);
}

kernel void sp_scan_apply(constant SpUni &u [[buffer(0)]], device uint *page [[buffer(1)]],
                          device uint *bco [[buffer(3)]], device const uint *flag [[buffer(26)]],
                          device const uint *scan [[buffer(27)]], device const uint *blk [[buffer(28)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= u.npages) return;
    uint slot = SP_NONE;
    if (flag[gid] != 0u) {
        uint s = scan[gid] + blk[36u + (gid >> 8)];
        if (s < blk[0]) {
            slot = s;
            uint3 b = uint3(gid % u.bx, (gid / u.bx) % u.by, gid / (u.bx * u.by));
            bco[s] = sp_pack(b);
        }
    }
    page[gid] = slot;
}

kernel void sp_build_nbr(constant SpUni &u [[buffer(0)]],
                     device const uint *live [[buffer(28)]], device const uint *page [[buffer(1)]],
                         device uint *nbr [[buffer(2)]], device const uint *bco [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= live[0]) return;
    uint3 b = sp_unpack(bco[gid]);
    for (uint d = 0u; d < 6u; ++d) {
        uint pg = sp_page_across(u, b, d);
        nbr[gid * 6u + d] = pg == SP_CODE ? sp_domain_code(u, d) : page[pg];
    }
}

// Flags the 3x3x3 pages around every brick holding smoke or temperature above u.thresh.
kernel void sp_flag_pages(constant SpUni &u [[buffer(0)]], device const uint *bco [[buffer(3)]],
                          device const float *s0 [[buffer(10)]], device const float *t0 [[buffer(11)]],
                          device atomic_uint *flag [[buffer(26)]],
                          uint tid [[thread_position_in_threadgroup]], uint slot [[threadgroup_position_in_grid]]) {
    threadgroup float tg[8];
    uint i = (slot << 9) | tid;
    float m = max(max(abs(s0[i]), abs(s0[i + 256u])), max(abs(t0[i]), abs(t0[i + 256u])));
    float hot = sp_tg_sum(m > u.thresh ? 1.0f : 0.0f, tg, tid);
    threadgroup float any_hot[1];
    if (tid == 0u) any_hot[0] = hot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any_hot[0] == 0.0f || tid >= 27u) return;
    int3 nb = int3(sp_unpack(bco[slot])) + int3(int(tid % 3u) - 1, int((tid / 3u) % 3u) - 1, int(tid / 9u) - 1);
    if (any(nb < 0) || any(nb >= int3(sp_bdim(u)))) return;
    atomic_store_explicit(flag + sp_page_lin(u, uint3(nb)), 1u, memory_order_relaxed);
}

// Gathers one field from the previous topology (page_old) into the new slots; new bricks read 0.
kernel void sp_migrate(constant SpUni &u [[buffer(0)]], device const uint *bco [[buffer(3)]],
                       device float *dst [[buffer(19)]], device const uint *page_old [[buffer(29)]],
                       device const float *src [[buffer(30)]], uint gid [[thread_position_in_grid]]) {
    uint slot = gid >> 9;
    if (slot >= u.stride) return;
    uint os = page_old[sp_page_lin(u, sp_unpack(bco[slot]))];
    dst[gid] = os < SP_CODE ? src[(os << 9) | (gid & 511u)] : 0.0f;
}

// Dense export for renderers and tests: x = field value (0 when inactive), y = 1 on active cells.
kernel void sp_export(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                      device const float *src [[buffer(30)]],
                      texture3d<float, access::write> out [[texture(0)]],
                      uint3 g [[thread_position_in_grid]]) {
    if (any(int3(g) >= sp_cdim(u))) return;
    uint i = sp_cell_index(u, page, int3(g));
    out.write(i == SP_NONE ? float4(0.0f) : float4(src[i], 1.0f, 0.0f, 0.0f), g);
}
inline uint3 sp_cell_lc(uint gid) { return sp_lcell(gid & 511u, 3u); }
inline int3 sp_cell_g(device const uint *bco, uint gid) { return int3(sp_unpack(bco[gid >> 9]) * 8u + sp_cell_lc(gid)); }

// With SP_IMPACT the scalar supplied to the projection is physical mixture density.
// A negative value marks a solid. Each blocked face has one Cartesian wall normal
// (sp_dir); its transmissivity is exactly zero in A, the predictor and the correction.
#ifdef BS_D3_IMPACT
constant uint SP_IMPACT = 4u;
#else
constant uint SP_IMPACT = 0u; // Compile legacy density arithmetic without the obstacle branch.
#endif
inline float3 sp_wind(constant SpUni &u) { return float3(u.buoy_s, u.buoy_t, u.sdiv_t); }
inline uint sp_outer_index(uint slot, uint3 c, uint ax) {
    return 192u * slot + 64u * ax + 8u * c[(ax + 2u) % 3u] + c[(ax + 1u) % 3u];
}
inline float sp_positive(device const uint *nbr, device const float *vel, device const float *outer,
                         uint i, uint ax) {
    uint3 c = sp_cell_lc(i);
    uint n = sp_nbr_cell(nbr, i >> 9, c, 3u, 2u * ax + 1u);
    if (n == SP_WALL) return 0.0f;
    return n >= SP_CODE ? outer[sp_outer_index(i >> 9, c, ax)] : vel[n];
}
// A coarse ghost sample lives one exterior cell away. The same distance
// scales the pressure difference in A, its RHS lift and the MAC correction.
inline float sp_boundary_beta(constant SpUni &u, float rho) {
    return ((u.flags & SP_IMPACT) ? u.h_over_ghost : 1.0f) / rho;
}
