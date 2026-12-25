// South Bay (metres). Standalone include after <metal_stdlib>, using namespace metal.
// Bind six consecutive slots with bs_impact_bind_view. No dependency on simulation kernels.
#ifndef BS_SPARSE_SAMPLE
#define BS_SPARSE_SAMPLE
struct BsSparseInfo {
    float4 origin_h;
    uint4 dim;
    float4 ambient;
};
struct BsSparseOptic { half sigma_cm, temp_k, vx, vy, vz, curl; };
struct BsSparseView {
    BsSparseInfo grid;
    device const uint *p0, *p1;
    device const BsSparseOptic *a, *b;
    device const float *majorant;
};
struct BsSparseValue {
    float sigma_t, temp_k;
    float3 velocity;
    float curl;
};

inline uint bs_sparse_page(BsSparseInfo g, int3 cell) {
    if (any(cell < 0) || any(cell >= int3(g.dim.xyz))) return 0xffffffffu;
    uint3 b = uint3(cell) >> 3u;
    return b.x + (g.dim.x >> 3u) * (b.y + (g.dim.y >> 3u) * b.z);
}
inline uint bs_sparse_local(uint3 c) {
    c &= 7u;
    return (((c.x + c.y + c.z) & 1u) << 8u) | (c.z << 5u) | (c.y << 2u) | (c.x >> 1u);
}
inline BsSparseValue bs_sparse_texel(device const BsSparseOptic *f, uint slot, uint local, float4 amb) {
    if (slot == 0xffffffffu) return {0.0f, amb.w, amb.xyz, 0.0f};
    BsSparseOptic v = f[(slot << 9u) | local];
    return {100.0f*float(v.sigma_cm), float(v.temp_k), float3(v.vx, v.vy, v.vz), float(v.curl)};
}
inline BsSparseValue bs_sparse_mix(BsSparseValue a, BsSparseValue b, float t) {
    return {mix(a.sigma_t, b.sigma_t, t), mix(a.temp_k, b.temp_k, t),
            mix(a.velocity, b.velocity, t), mix(a.curl, b.curl, t)};
}
// Sample each of the 8 cell centres with its own brick address at each shutter time.
// No displacement after filtering: the hull of these 16 taps bounds the entire shutter.
inline BsSparseValue bs_sparse_filter(thread const BsSparseView &v, float3 wp, float shutter_u,
                                      thread float2 &missing) {
    missing = 0.0f;
    // Subtract whole cells first. The fractional weight then retains float
    // precision at the far corner and is independent of shutter time.
    float3 origin = v.grid.origin_h.xyz;
    float3 h = v.grid.origin_h.www;
    float3 cell = floor(wp / h), base = round(-origin / h);
    float3 d = fma(-cell, h, wp) - fma(base, h, origin);
    float3 p = fma(d, 1.0f/h, float3(-0.5f));
    int3 g = int3(cell + base + floor(p));
    float3 t = fract(p);
    BsSparseValue sum = {0, 0, float3(0), 0};
    for (uint k = 0; k < 8; ++k) {
        int3 o = int3(k & 1u, (k >> 1) & 1u, k >> 2);
        float3 w = select(1.0f - t, t, bool3(o));
        uint b = bs_sparse_page(v.grid, g + o);
        uint a0 = b == 0xffffffffu ? b : v.p0[b];
        uint a1 = b == 0xffffffffu ? b : v.p1[b];
        uint local = bs_sparse_local(uint3(g + o));
        BsSparseValue x = bs_sparse_mix(bs_sparse_texel(v.a, a0, local, v.grid.ambient),
                                         bs_sparse_texel(v.b, a1, local, v.grid.ambient), saturate(shutter_u));
        float wt = w.x * w.y * w.z;
        missing += wt * float2(a0==0xffffffffu, a1==0xffffffffu);
        sum.sigma_t += wt * x.sigma_t;
        sum.temp_k += wt * x.temp_k;
        sum.velocity += wt * x.velocity;
        sum.curl += wt * x.curl;
    }
    return sum;
}
inline BsSparseValue bs_sparse_sample(thread const BsSparseView &v, float3 wp, float shutter_u) {
    float2 unused;
    return bs_sparse_filter(v,wp,shutter_u,unused);
}
inline float bs_sparse_sample_sigma_t(thread const BsSparseView &v, float3 wp, float shutter_u) {
    return bs_sparse_sample(v, wp, shutter_u).sigma_t;
}
// The two grids share the same physical coordinates. The one-brick blend is inside
// the fine domain. The bottom is grade, not an interface with the exterior.
inline float bs_sparse_weight(BsSparseInfo g, float3 wp) {
    float3 o = g.origin_h.xyz, h = g.origin_h.www;
    float3 base = round(-o / h);
    float3 lo = (wp-o) / h;
    // At the upper edge, form the signed distance directly instead of
    // subtracting nearly equal voxel coordinates.
    float3 hi = (fma(float3(g.dim.xyz)-base, h, -wp) + fma(base, h, o)) / h;
    return lo.y < 0.0f ? 0.0f : saturate(min(min(lo.x,lo.z),min(hi.x,min(hi.y,hi.z))) / 8.0f);
}
inline BsSparseValue bs_sparse_sample(thread const BsSparseView &nearV, thread const BsSparseView &farV,
                                       float3 wp, float shutter_u) {
    float w = bs_sparse_weight(nearV.grid, wp);
    if (w <= 0.0f) return bs_sparse_sample(farV, wp, shutter_u);
    float2 holes;
    BsSparseValue fine = bs_sparse_filter(nearV,wp,shutter_u,holes);
    // An inactive fine tap belongs to the exterior at its own shutter time.
    // Combine the two missing weights into one coarse query, preserving
    // linear interpolation in time even when the active page map changes.
    float t = saturate(shutter_u);
    float2 missing = holes * float2(1-t,t);
    float count = missing.x + missing.y;
    if (count > 0.0f) {
        BsSparseValue bg = bs_sparse_sample(farV,wp,missing.y/count);
        fine.sigma_t += count * bg.sigma_t;
        fine.temp_k += count * (bg.temp_k - nearV.grid.ambient.w);
        fine.velocity += count * (bg.velocity - nearV.grid.ambient.xyz);
        fine.curl += count * bg.curl;
    }
    if (w >= 1.0f) return fine;
    return bs_sparse_mix(bs_sparse_sample(farV, wp, shutter_u),fine,w);
}
inline float bs_sparse_sample_sigma_t(thread const BsSparseView &nearV, thread const BsSparseView &farV,
                                        float3 wp, float shutter_u) {
    return bs_sparse_sample(nearV, farV, wp, shutter_u).sigma_t;
}
// Traverse to the next brick boundary of either participating grid, then re-query.
inline float bs_sparse_majorant(thread const BsSparseView &v, float3 wp) {
    float3 p = (wp - v.grid.origin_h.xyz) / v.grid.origin_h.w;
    int3 dm = int3(v.grid.dim.xyz);
    // Pad the half-cell support against FP32 coordinate roundoff.
    if (any(p < -1.0f) || any(p > float3(dm) + 1.0f)) return 0.0f;
    return v.majorant[bs_sparse_page(v.grid, clamp(int3(floor(p)), int3(0), dm - 1))];
}
inline float bs_sparse_majorant(thread const BsSparseView &a, thread const BsSparseView &b, float3 wp) {
    return max(bs_sparse_majorant(a, wp), bs_sparse_majorant(b, wp));
}
#endif
