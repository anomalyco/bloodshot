// AetherVol: volumetric smoke, pyro, and fog compute kernels for bloodshot.
// Appended to pathtrace_fluid_fire_fluid.metal.inc so FireBox, Grid, Output, field(), voxel(),
// local_noise(), and CoalLight are already in scope.
//
// References:
//   - Jendersie & d'Eon (2023), SIGGRAPH '23 Talks — HG + Draine analytic Mie phase (MIT)
//   - Sun et al. (2025), SIGGRAPH '25 — Leapfrog Flow Maps (staggered backward impulse pullback)
//   - Schneider (2015-2023) / Wrenninge (2013) — mip-cone optical depth & multi-octave scattering
//   - Spectral Mip-SH-Diffusion — L0 RGB + L1 directional flux 6-octave omega0^n push-pull cascade

struct AetherUni {
    float4 mode, albedo, optics, sunDir, sunRad, skyRad, gndRad, pt0Pos, pt0Flux, pt1Pos, pt1Flux;
    float4 micro;
    float4 excl[64];
    PlumeExt ext;
};
static_assert(sizeof(AetherUni) == 1392 && alignof(AetherUni) == 16 &&
              __builtin_offsetof(AetherUni, mode) == 0 && __builtin_offsetof(AetherUni, albedo) == 16 &&
              __builtin_offsetof(AetherUni, optics) == 32 && __builtin_offsetof(AetherUni, sunDir) == 48 &&
              __builtin_offsetof(AetherUni, sunRad) == 64 && __builtin_offsetof(AetherUni, skyRad) == 80 &&
              __builtin_offsetof(AetherUni, gndRad) == 96 && __builtin_offsetof(AetherUni, pt0Pos) == 112 &&
              __builtin_offsetof(AetherUni, pt0Flux) == 128 && __builtin_offsetof(AetherUni, pt1Pos) == 144 &&
              __builtin_offsetof(AetherUni, pt1Flux) == 160 && __builtin_offsetof(AetherUni, micro) == 176 &&
              __builtin_offsetof(AetherUni, excl) == 192 && __builtin_offsetof(AetherUni, ext) == 1216,
              "AetherUni ABI");

inline float ae_exclude_mask(constant float4 *excl, uint count, float3 p) {
    float m = 1.0f;
    uint n = min(count, 16u);
    for (uint k = 0u; k < n; ++k) {
        uint b = k * 4u;
        float3 q = float3(dot(excl[b].xyz, p) + excl[b].w,
                          dot(excl[b + 1u].xyz, p) + excl[b + 1u].w,
                          dot(excl[b + 2u].xyz, p) + excl[b + 2u].w);
        float4 e = excl[b + 3u];
        float3 out = max(abs(q) - e.xyz, float3(0.0f));
        float d2 = dot(out, out);
        if (d2 <= 0.0f) return 0.0f;
        if (e.w > 0.0f && d2 < e.w * e.w)
            m = min(m, smoothstep(0.0f, e.w, sqrt(d2)));
    }
    return m;
}

struct MgLevel { // meta.x = open_bounds, meta.y = omega, lim.xyz = n0 / 2^level
    uint4 dim;
    uint4 coarse;
    float4 meta;
    float4 lim;
};
static_assert(sizeof(MgLevel) == 64 && alignof(MgLevel) == 16 &&
              __builtin_offsetof(MgLevel, dim) == 0 && __builtin_offsetof(MgLevel, coarse) == 16 &&
              __builtin_offsetof(MgLevel, meta) == 32 && __builtin_offsetof(MgLevel, lim) == 48,
              "MgLevel ABI");

constexpr sampler ae_lin(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
constexpr sampler ae_zero(coord::normalized, address::clamp_to_zero, filter::linear, mip_filter::linear);

inline float4 ae_hash4(uint i) {
    uint4 h = i + uint4(0u, 1u, 1319u, 1320u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float4(h >> 8u) * 0x1p-23f - 1.0f;
}
inline float ae_grain3(float3 p) {
    uint3 i = as_type<uint3>(int3(floor(p)));
    uint b = i.x + 1319u * i.y + 195017u * i.z;
    float3 f = fract(p); f = f * f * (3.0f - 2.0f * f);
    float4 pl = mix(ae_hash4(b), ae_hash4(b + 195017u), f.z);
    float2 rw = mix(pl.xz, pl.yw, f.x);
    return mix(rw.x, rw.y, f.y);
}
inline float3 ae_oct(float3 q) {
    return 2.09f * float3(0.8f * q.y + 0.6f * q.z, 0.6f * q.y - 0.8f * q.z, q.x) + 7.21f;
}


kernel void ae_zero3(Output dst [[texture(0)]], uint3 i [[thread_position_in_grid]]) {
    if (any(i >= uint3(dst.get_width(), dst.get_height(), dst.get_depth()))) return;
    dst.write(half4(0.0h), i);
}

// Precompute periodic 64^3 RG8 cellular LUT (8^3 cells, R=F1, G=F2-F1) once at init (<0.2 ms GPU).
kernel void ae_bake_worley(texture3d<float, access::write> dst [[texture(0)]], uint3 i [[thread_position_in_grid]]) {
    if (any(i >= 64u)) return;
    float3 p = (float3(i) + 0.5f) * 0.125f;
    int3 ip = int3(floor(p));
    float3 fp = fract(p);
    float d1 = 9.0f, d2 = 9.0f;
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        uint3 c = uint3(ip + int3(x, y, z)) & 7u;
        uint h = c.x * 73856093u ^ c.y * 19349663u ^ c.z * 83492791u ^ 0x517cc1b7u;
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        float3 j = float3(h & 255u, (h >> 8u) & 255u, (h >> 16u) & 255u) * (1.0f / 255.0f);
        float3 d = float3(x, y, z) + j - fp;
        float dd = dot(d, d);
        if (dd < d1) {
            d2 = d1;
            d1 = dd;
        } else if (dd < d2) {
            d2 = dd;
        }
    }
    float f1 = sqrt(d1), f2 = sqrt(d2);
    dst.write(float4(clamp(f1, 0.0f, 1.0f), clamp(f2 - f1, 0.0f, 1.0f), 0.0f, 1.0f), i);
}

// 1. Open-boundary velocity clamp & up-to-7-level Geometric V-Cycle Multigrid
inline float3 ae_walls(float3 v, uint3 i, uint3 d, bool open, bool capTop = false) {
    if (open) {
        if (i.y == 0u || (capTop && i.y + 1u == d.y)) v.y = max(v.y, 0.0f); // solid floor; optional no-downdraft top
        return v;
    }
    return select(v, float3(0.0f), (i == 0u) | (i + 1u == d));
}

inline float ae_samp_u(Grid u, Skin shape, int3 q, int3 dd, float own, int ax, bool open) {
    if (any(q < 0) || any(q >= dd)) return (open && q.y >= 0) ? own : -own;
    if (shape.read(uint3(q)).x > 0.99f) return 2.0f * voxel(u, uint3(q))[ax] - own;
    return voxel(u, uint3(q))[ax];
}
inline float ae_samp_p(texture3d<float, access::read> p, Skin shape, int3 q, int3 dd, float own, bool open) {
    if (any(q < 0) || any(q >= dd)) return (open && q.y >= 0) ? -own : own;
    if (shape.read(uint3(q)).x > 0.99f) return own;
    return p.read(uint3(q)).x;
}

kernel void ae_diverge_open(constant FireBox &s [[buffer(0)]], constant MgLevel &ml [[buffer(1)]],
                            Grid u [[texture(0)]], Grid gas [[texture(1)]], Skin shape [[texture(2)]],
                            texture3d<float, access::write> rhs [[texture(3)]],
                            texture3d<float, access::write> p [[texture(4)]],
                            Grid pulse [[texture(5)]], uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    bool open = ml.meta.x > 0.5f;
    float3 v = voxel(u, i).xyz;
    int3 ii = int3(i), dd = int3(d);
    float div = (ae_samp_u(u, shape, ii + int3(1,0,0), dd, v.x, 0, open) - ae_samp_u(u, shape, ii + int3(-1,0,0), dd, v.x, 0, open))
              + (ae_samp_u(u, shape, ii + int3(0,1,0), dd, v.y, 1, open) - ae_samp_u(u, shape, ii + int3(0,-1,0), dd, v.y, 1, open))
              + (ae_samp_u(u, shape, ii + int3(0,0,1), dd, v.z, 2, open) - ae_samp_u(u, shape, ii + int3(0,0,-1), dd, v.z, 2, open));
    float expansion = 0.0f;
    if (ml.meta.w <= 0.5f) {
        bool combDiv = (uint(s.solver.x + 0.5f) & 2048u) != 0u;
        // 0.5 * div is h * (nabla . u) in m/s per cell; scale thermal expansion
        // linearly with cell size below the 2 cm reference cell so macro flames
        // (e.g. 1 mm candle cells) keep bounded physical divergence (s^-1) while
        // meter-scale grids (h >= 0.02 m) stay bit-identical.
        float hCell = s.span.y / max(s.grid.y, 1.0f);
        float hScale = min(hCell * 50.0f, 1.0f);
        expansion = ((combDiv ? 0.038f : 0.023f) + 0.028f * max(s.lo.w, 0.0f)) * hScale * voxel(gas, i).z;
        if (s.streams.x > 0) {
            expansion += 1.238f * s.power.w * voxel(pulse, i).x * (s.span.y / s.grid.y) / max(0.051f, s.tip.w);
        } else if (s.power.w > 0 && s.clock.x < 0.121f) {
            float3 pos = s.lo.xyz + s.span.xyz * ((float3(i) + 0.5f) / s.grid.xyz);
            float size = s.tip.w + (0.53f + 0.49f * s.span.w) * s.power.w * s.clock.x;
            float len = length(pos - s.tip.xyz);
            float fall = 1.0f - smoothstep(0.18f, 1.0f, len / max(size, 1e-4f));
            float drive = 1.0f - smoothstep(0.021f, 0.12f, s.clock.x);
            expansion += 1.61f * s.power.w * drive * fall * (s.span.y / s.grid.y) / max(size, 1e-4f);
        }
    }
    rhs.write(float4(0.5f * div - expansion, 0, 0, 0), i);
    p.write(float4(0), i);
}

kernel void ae_solid_init(Skin shape [[texture(0)]], texture3d<float, access::write> dst [[texture(1)]],
                          uint3 i [[thread_position_in_grid]]) {
    if (any(i >= uint3(dst.get_width(), dst.get_height(), dst.get_depth()))) return;
    dst.write(float4(shape.read(i).x > 0.99f ? 1.0f : 0.0f, 0, 0, 0), i);
}

kernel void ae_solid_down(texture3d<float, access::read> src [[texture(0)]],
                          texture3d<float, access::write> dst [[texture(1)]],
                          uint3 i [[thread_position_in_grid]]) {
    uint3 cd = uint3(dst.get_width(), dst.get_height(), dst.get_depth());
    if (any(i >= cd)) return;
    uint3 fd = uint3(src.get_width(), src.get_height(), src.get_depth());
    float s = 0.0f;
    for (uint z = 0; z < 2; z++)
    for (uint y = 0; y < 2; y++)
    for (uint x = 0; x < 2; x++) {
        uint3 q = min(i * 2u + uint3(x, y, z), fd - 1u);
        s += src.read(q).x;
    }
    dst.write(float4(s >= 5.0f ? 1.0f : 0.0f, 0, 0, 0), i);
}

// Tag: 0 = fluid, 1 = solid/Neumann boundary, 2 = Dirichlet p=0 open face (ghost = -own).
// On +x/+y/+z faces, ceil-halving (n+1)>>1 shifts the padded coarse grid past the true level-0
// domain lim = n0 / 2^l; short-leg Dirichlet weighting (diag += 1 / theta, Gibou et al. 2002)
// pins p=0 at the exact level-0 boundary across all odd-dimension MG levels (theta=0.5 -> 2).
inline void ae_mg_accum(float v, uchar tag, thread float &sumF, thread float &diag) {
    if (tag == 0u) { sumF += v; diag += 1.0f; }
    else if (tag == 2u) { diag += 2.0f; }
}
inline void ae_mg_accum_hi(float v, uchar tag, float idx, float lim, thread float &sumF, thread float &diag) {
    if (tag == 0u) { sumF += v; diag += 1.0f; }
    else if (tag == 2u) { diag += 1.0f / max(lim - (idx + 0.5f), 0.015625f); }
}

// Dispatched with uniform 4x4x4 threadgroups; cooperatively stages a 6x6x6 tile (+1 halo).
kernel void ae_mg_smooth(constant MgLevel &ml [[buffer(0)]],
                         texture3d<float, access::read> p [[texture(0)]],
                         texture3d<float, access::read> rhs [[texture(1)]],
                         texture3d<float, access::read> sol [[texture(2)]],
                         texture3d<float, access::write> dst [[texture(3)]],
                         uint3 i [[thread_position_in_grid]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint3 lid [[thread_position_in_threadgroup]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tp[216];
    threadgroup uchar ts[216];
    int3 d = int3(ml.dim.xyz);
    bool open = ml.meta.x > 0.5f;
    float3 lim = ml.lim.xyz;
    int3 origin = int3(tg * 4u) - 1;
    for (uint k = tid; k < 216u; k += 64u) {
        uint lx = k % 6u, t = k / 6u, ly = t % 6u, lz = t / 6u;
        int3 g = origin + int3(int(lx), int(ly), int(lz));
        if (any(g < 0) || any(g >= d) || (open && any(float3(g) + 0.5f >= lim))) {
            ts[k] = (open && g.y >= 0) ? 2u : 1u;
            tp[k] = 0.0f;
        } else if (sol.read(uint3(g)).x > 0.5f) {
            ts[k] = 1u;
            tp[k] = 0.0f;
        } else {
            ts[k] = 0u;
            tp[k] = p.read(uint3(g)).x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any(int3(i) >= d)) return;
    uint c = (lid.z + 1u) * 36u + (lid.y + 1u) * 6u + (lid.x + 1u);
    if (ts[c] != 0u) { dst.write(float4(0), i); return; }
    float own = tp[c], sumF = 0.0f, diag = 0.0f;
    ae_mg_accum(tp[c - 1u], ts[c - 1u], sumF, diag);
    ae_mg_accum_hi(tp[c + 1u], ts[c + 1u], float(i.x), lim.x, sumF, diag);
    ae_mg_accum(tp[c - 6u], ts[c - 6u], sumF, diag);
    ae_mg_accum_hi(tp[c + 6u], ts[c + 6u], float(i.y), lim.y, sumF, diag);
    ae_mg_accum(tp[c - 36u], ts[c - 36u], sumF, diag);
    ae_mg_accum_hi(tp[c + 36u], ts[c + 36u], float(i.z), lim.z, sumF, diag);
    float jac = (diag > 0.0f) ? ((sumF - rhs.read(i).x) / diag) : 0.0f;
    dst.write(float4(mix(own, jac, ml.meta.y), 0, 0, 0), i);
}

// Dispatched with uniform 4x4x4 coarse threadgroups; cooperatively stages the 10x10x10 fine tile (+1 halo).
kernel void ae_mg_restrict(constant MgLevel &ml [[buffer(0)]],
                           texture3d<float, access::read> p [[texture(0)]],
                           texture3d<float, access::read> rhs [[texture(1)]],
                           texture3d<float, access::read> sol [[texture(2)]],
                           texture3d<float, access::write> cRhs [[texture(3)]],
                           texture3d<float, access::write> cP [[texture(4)]],
                           uint3 i [[thread_position_in_grid]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint3 lid [[thread_position_in_threadgroup]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tp[1000];
    threadgroup uchar ts[1000];
    int3 fd = int3(ml.dim.xyz);
    bool open = ml.meta.x > 0.5f;
    float3 lim = ml.lim.xyz;
    int3 origin = int3(tg * 8u) - 1;
    for (uint k = tid; k < 1000u; k += 64u) {
        uint lx = k % 10u, t = k / 10u, ly = t % 10u, lz = t / 10u;
        int3 g = origin + int3(int(lx), int(ly), int(lz));
        if (any(g < 0) || any(g >= fd) || (open && any(float3(g) + 0.5f >= lim))) {
            ts[k] = (open && g.y >= 0) ? 2u : 1u;
            tp[k] = 0.0f;
        } else if (sol.read(uint3(g)).x > 0.5f) {
            ts[k] = 1u;
            tp[k] = 0.0f;
        } else {
            ts[k] = 0u;
            tp[k] = p.read(uint3(g)).x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any(i >= ml.coarse.xyz)) return;
    if (open && any(float3(i) + 0.5f >= 0.5f * lim)) {
        cRhs.write(float4(0), i);
        cP.write(float4(0), i);
        return;
    }
    float acc = 0.0f;
    float cnt = 0.0f;
    for (uint z = 0; z < 2; z++)
    for (uint y = 0; y < 2; y++)
    for (uint x = 0; x < 2; x++) {
        uint3 q = i * 2u + uint3(x, y, z);
        uint3 lt = lid * 2u + 1u + uint3(x, y, z);
        uint c = lt.z * 100u + lt.y * 10u + lt.x;
        if (any(int3(q) >= fd) || ts[c] != 0u) continue;
        float own = tp[c], sumF = 0.0f, diag = 0.0f;
        ae_mg_accum(tp[c - 1u], ts[c - 1u], sumF, diag);
        ae_mg_accum_hi(tp[c + 1u], ts[c + 1u], float(q.x), lim.x, sumF, diag);
        ae_mg_accum(tp[c - 10u], ts[c - 10u], sumF, diag);
        ae_mg_accum_hi(tp[c + 10u], ts[c + 10u], float(q.y), lim.y, sumF, diag);
        ae_mg_accum(tp[c - 100u], ts[c - 100u], sumF, diag);
        ae_mg_accum_hi(tp[c + 100u], ts[c + 100u], float(q.z), lim.z, sumF, diag);
        // Residual for (sumF - diag*p) = rhs -> res = rhs - (sumF - diag*p)
        acc += rhs.read(q).x - (sumF - diag * own);
        cnt += 1.0f;
    }
    // Classic 4x h^2 geometric scaling when restricting discrete Laplacian from h to 2h!
    cRhs.write(float4(cnt > 0.0f ? (4.0f * acc / cnt) : 0.0f, 0, 0, 0), i);
    cP.write(float4(0), i);
}

kernel void ae_mg_prolong(constant MgLevel &ml [[buffer(0)]],
                          texture3d<float, access::sample> cP [[texture(0)]],
                          texture3d<float, access::read> fP [[texture(1)]],
                          texture3d<float, access::read> sol [[texture(2)]],
                          texture3d<float, access::write> dst [[texture(3)]],
                          texture3d<float, access::sample> cSol [[texture(4)]],
                          uint3 i [[thread_position_in_grid]]) {
    uint3 fd = ml.dim.xyz;
    if (any(i >= fd)) return;
    bool open = ml.meta.x > 0.5f;
    float3 limF = ml.lim.xyz;
    if (sol.read(i).x > 0.5f || (open && any(float3(i) + 0.5f >= limF))) {
        dst.write(float4(0), i);
        return;
    }
    uint3 cd = uint3(cP.get_width(), cP.get_height(), cP.get_depth());
    // Align fine cells 2*ic and 2*ic+1 with coarse cell ic (exact even for odd fd).
    // On open faces, clamp to the outermost active coarse center and ramp linearly to
    // p = 0 at the exact level-0 boundary (0 and limC = 0.5 * limF).
    float3 xc = (float3(i) + 0.5f) * 0.5f;
    float3 xSamp = xc;
    float sc = 1.0f;
    int3 maxC = int3(cd) - 1;
    if (open) {
        float3 limC = 0.5f * limF;
        int3 lastC = clamp(int3(ceil(limC - 0.5f)) - 1, int3(0), maxC);
        float3 lastCenter = float3(lastC) + 0.5f;
        maxC = lastC;
        if (xc.x < 0.5f) { xSamp.x = 0.5f; sc *= 0.5f; }
        else if (xc.x > lastCenter.x) { xSamp.x = lastCenter.x; sc *= (limC.x - xc.x) / max(limC.x - lastCenter.x, 0.015625f); }
        if (xc.y > lastCenter.y) { xSamp.y = lastCenter.y; sc *= (limC.y - xc.y) / max(limC.y - lastCenter.y, 0.015625f); }
        if (xc.z < 0.5f) { xSamp.z = 0.5f; sc *= 0.5f; }
        else if (xc.z > lastCenter.z) { xSamp.z = lastCenter.z; sc *= (limC.z - xc.z) / max(limC.z - lastCenter.z, 0.015625f); }
    }
    float3 uv = xSamp / float3(cd);
    constexpr sampler sl(coord::normalized, address::clamp_to_edge, filter::linear);
    float corr = 0.0f;
    if (cSol.sample(sl, uv, level(0.0f)).x <= 0.0f) {
        corr = cP.sample(sl, uv, level(0.0f)).x * sc;
    } else {
        // Solid-adjacent cell: renormalize trilinear weights over active coarse fluid neighbors only.
        float3 g = xSamp - 0.5f;
        int3 b = int3(floor(g));
        float3 f = g - float3(b);
        float wsum = 0.0f;
        for (int dz = 0; dz < 2; ++dz)
        for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            uint3 qc = uint3(clamp(b + int3(dx, dy, dz), int3(0), maxC));
            if (cSol.read(qc).x > 0.5f) continue;
            float wt = (dx ? f.x : 1.0f - f.x) * (dy ? f.y : 1.0f - f.y) * (dz ? f.z : 1.0f - f.z);
            corr += wt * cP.read(qc).x;
            wsum += wt;
        }
        corr = (wsum > 0.0f) ? (corr / wsum) * sc : 0.0f;
    }
    dst.write(float4(fP.read(i).x + corr, 0, 0, 0), i);
}

kernel void ae_project_open(constant FireBox &s [[buffer(0)]], constant MgLevel &ml [[buffer(1)]],
                            Grid u [[texture(0)]], texture3d<float, access::read> p [[texture(1)]],
                            Skin shape [[texture(2)]], Output dst [[texture(3)]],
                            uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    if (shape.read(i).x > 0.99f) { dst.write(half4(half3(voxel(u, i).xyz), 0.0h), i); return; }
    bool open = ml.meta.x > 0.5f;
    int3 ii = int3(i), dd = int3(d);
    float own = p.read(i).x;
    float3 grad = float3(ae_samp_p(p, shape, ii + int3(1,0,0), dd, own, open) - ae_samp_p(p, shape, ii + int3(-1,0,0), dd, own, open),
                         ae_samp_p(p, shape, ii + int3(0,1,0), dd, own, open) - ae_samp_p(p, shape, ii + int3(0,-1,0), dd, own, open),
                         ae_samp_p(p, shape, ii + int3(0,0,1), dd, own, open) - ae_samp_p(p, shape, ii + int3(0,0,-1), dd, own, open));
    float4 wind = voxel(u, i);
    wind.xyz = ae_walls(wind.xyz - 0.5f * grad, i, d, open, (uint(s.solver.x + 0.5f) & 2560u) != 0u);
    dst.write(half4(wind), i);
}

// Unconditionally stable damped-Jacobi sweep for implicit kinematic viscosity
// (I - nu * dt * laplacian) u = u_rhs. meta = (alpha_x, alpha_y, alpha_z, open).
// No-slip u = 0 on solid/closed faces (diag += 2 * alpha); zero-gradient on open faces.
inline void ae_visc_accum(Grid uIn, Skin shape, int3 q, int3 dd, float a, bool open,
                          thread float3 &sum, thread float &diag) {
    if (any(q < 0) || any(q >= dd)) {
        if (!(open && q.y >= 0)) diag += 2.0f * a;
        return;
    }
    if (shape.read(uint3(q)).x > 0.99f) { diag += 2.0f * a; return; }
    sum += a * voxel(uIn, uint3(q)).xyz;
    diag += a;
}

kernel void ae_visc_diffuse(constant FireBox &s [[buffer(0)]], constant float4 &meta [[buffer(1)]],
                            Grid uRhs [[texture(0)]], Grid uIn [[texture(1)]], Skin shape [[texture(2)]],
                            Output uOut [[texture(3)]], uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    if (shape.read(i).x > 0.99f) { uOut.write(half4(0.0h), i); return; }
    bool open = meta.w > 0.5f;
    int3 ii = int3(i), dd = int3(d);
    float4 u0 = voxel(uRhs, i);
    float3 sum = float3(0.0f);
    float diag = 0.0f;
    ae_visc_accum(uIn, shape, ii + int3(1, 0, 0), dd, meta.x, open, sum, diag);
    ae_visc_accum(uIn, shape, ii + int3(-1, 0, 0), dd, meta.x, open, sum, diag);
    ae_visc_accum(uIn, shape, ii + int3(0, 1, 0), dd, meta.y, open, sum, diag);
    ae_visc_accum(uIn, shape, ii + int3(0, -1, 0), dd, meta.y, open, sum, diag);
    ae_visc_accum(uIn, shape, ii + int3(0, 0, 1), dd, meta.z, open, sum, diag);
    ae_visc_accum(uIn, shape, ii + int3(0, 0, -1), dd, meta.z, open, sum, diag);
    float3 jac = (u0.xyz + sum) / (1.0f + diag);
    float3 next = mix(voxel(uIn, i).xyz, jac, 6.0f / 7.0f);
    next = ae_walls(next, i, d, open, (uint(s.solver.x + 0.5f) & 2560u) != 0u);
    uOut.write(half4(float4(next, u0.w)), i);
}
