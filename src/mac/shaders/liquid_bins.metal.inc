// Four staggered lattices: u, v, w and cell centre. Emit the nearest bin
// on each lattice, then stable LSD radix-sort (bin, original index) pairs.
// Thus every quadratic gather visits exactly 27 bins, and sees increasing
// particle indices in each bin. No scheduling-dependent floating addition.
struct LiquidParticle {
    packed_float3 pos, vel, cx, cy, cz;
    float mass;
};
struct LiquidParams {
    float4 extentWalls, originH, gravityRho, fluid, step, solve;
    uint count, solids;
    float elapsed, contact;
    float4 carreau, carreauExtra;
};

inline float3 liquid_grid(constant LiquidParams &l, float3 p) {
    // Two ghost cells keep every owned positive domain face addressable.
    return (p - l.originH.xyz) / l.originH.w + 2.0f;
}
inline float3 liquid_offset(uint a) {
    return float3(0.5f) - 0.5f * float3(a == 0u, a == 1u, a == 2u);
}
inline uint liquid_neighbor(constant SpUni &u, device const uint *page, int3 g) {
    if (any(g < 0) || any(g >= sp_cdim(u))) return SP_NONE;
    return sp_cell_index(u, page, g);
}

kernel void liquid_keys(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                        constant LiquidParams &l [[buffer(4)]], device const LiquidParticle *p [[buffer(5)]],
                        device uint2 *pairs [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    float3 x = liquid_grid(l, p[i].pos);
    for (uint a = 0; a < 4; ++a) {
        int3 bin = int3(floor(x + (0.5f - liquid_offset(a))));
        uint cell = liquid_neighbor(u, page, bin);
        pairs[4*i + a] = uint2(4*cell + a, i);
    }
}

// Shared with the anisotropic surface pass. One record per key, independent
// of how many keys each particle contributes.
struct LiquidSort { uint count, shift, groups, limit; };

kernel void liquid_histogram(constant LiquidSort &l [[buffer(4)]], device const uint2 *pairs [[buffer(6)]],
                             device uint *hist [[buffer(8)]], uint i [[thread_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint counts[256];
    atomic_store_explicit(counts + tid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < l.count)
        atomic_fetch_add_explicit(counts + ((pairs[i].x >> l.shift) & 255u), 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hist[256 * group + tid] = atomic_load_explicit(counts + tid, memory_order_relaxed);
}

// One lane per digit. The first pass gives the global offset of each digit,
// the second its exclusive prefix in each consecutive block of 256 pairs.
kernel void liquid_prefix(constant LiquidSort &l [[buffer(4)]], device uint *hist [[buffer(8)]],
                          uint tid [[thread_position_in_threadgroup]]) {
    threadgroup uint sums[8];
    uint n = 0;
    for (uint g = 0; g < l.groups; ++g) n += hist[256*g + tid];
    uint start = simd_prefix_exclusive_sum(n);
    if ((tid & 31u) == 31u) sums[tid >> 5] = start + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < (tid >> 5); ++j) start += sums[j];
    for (uint g = 0; g < l.groups; ++g) {
        uint k = 256*g + tid, cnt = hist[k];
        hist[k] = start;
        start += cnt;
    }
}

kernel void liquid_scatter(constant LiquidSort &l [[buffer(4)]], device const uint2 *pairs [[buffer(6)]],
                           device uint2 *out [[buffer(7)]], device const uint *hist [[buffer(8)]],
                           uint i [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint group [[threadgroup_position_in_grid]]) {
    // 256-bit membership mask for each digit; rank = # set bits before me.
    threadgroup atomic_uint masks[8 * 256];
    for (uint j = 0; j < 8; ++j) atomic_store_explicit(masks + j*256 + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 item = i < l.count ? pairs[i] : uint2(0);
    uint digit = (item.x >> l.shift) & 255u;
    uint bit = 1u << (tid & 31), word = tid >> 5;
    atomic_fetch_or_explicit(masks + 256*word + digit, bit, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= l.count) return;
    uint rank = hist[256*group + digit];
    for (uint j = 0; j <= word; ++j) {
        uint m = atomic_load_explicit(masks + 256*j + digit, memory_order_relaxed);
        rank += popcount(j == word ? (m & (bit - 1u)) : m);
    }
    out[rank] = item;
}

kernel void liquid_ranges(constant LiquidSort &l [[buffer(4)]],
                          device const uint2 *pairs [[buffer(6)]], device uint *range [[buffer(9)]],
                          uint i [[thread_position_in_grid]]) {
    uint k = pairs[i].x;
    if (k >= l.limit) return;
    if (i == 0 || pairs[i-1].x != k) range[2*k] = i;
    if (i+1 == l.count || pairs[i+1].x != k) range[2*k+1] = i+1;
}
