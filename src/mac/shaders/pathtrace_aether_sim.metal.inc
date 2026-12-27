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
};
static_assert(sizeof(AetherUni) == 1216 && alignof(AetherUni) == 16 &&
              __builtin_offsetof(AetherUni, mode) == 0 && __builtin_offsetof(AetherUni, albedo) == 16 &&
              __builtin_offsetof(AetherUni, optics) == 32 && __builtin_offsetof(AetherUni, sunDir) == 48 &&
              __builtin_offsetof(AetherUni, sunRad) == 64 && __builtin_offsetof(AetherUni, skyRad) == 80 &&
              __builtin_offsetof(AetherUni, gndRad) == 96 && __builtin_offsetof(AetherUni, pt0Pos) == 112 &&
              __builtin_offsetof(AetherUni, pt0Flux) == 128 && __builtin_offsetof(AetherUni, pt1Pos) == 144 &&
              __builtin_offsetof(AetherUni, pt1Flux) == 160 && __builtin_offsetof(AetherUni, micro) == 176 &&
              __builtin_offsetof(AetherUni, excl) == 192,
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

struct MgLevel { // meta.x = open_bounds, meta.y = omega
    uint4 dim;
    uint4 coarse;
    float4 meta;
};
static_assert(sizeof(MgLevel) == 48 && alignof(MgLevel) == 16 &&
              __builtin_offsetof(MgLevel, dim) == 0 && __builtin_offsetof(MgLevel, coarse) == 16 &&
              __builtin_offsetof(MgLevel, meta) == 32, "MgLevel ABI");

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

// 1. Open-boundary velocity clamp & 4-level Geometric V-Cycle Multigrid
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
    if (any(q < 0) || any(q >= dd)) return (open && q.y >= 0) ? 0.0f : own;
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
    bool combDiv = (uint(s.solver.x + 0.5f) & 2048u) != 0u;
    float expansion = ((combDiv ? 0.038f : 0.023f) + 0.028f * max(s.lo.w, 0.0f)) * voxel(gas, i).z;
    if (ml.meta.w <= 0.5f && s.streams.x > 0) {
        expansion += 1.238f * s.power.w * voxel(pulse, i).x * (s.span.y / s.grid.y) / max(0.051f, s.tip.w);
    } else if (ml.meta.w <= 0.5f && s.power.w > 0 && s.clock.x < 0.121f) {
        float3 pos = s.lo.xyz + s.span.xyz * ((float3(i) + 0.5f) / s.grid.xyz);
        float size = s.tip.w + (0.53f + 0.49f * s.span.w) * s.power.w * s.clock.x;
        float len = length(pos - s.tip.xyz);
        float fall = 1.0f - smoothstep(0.18f, 1.0f, len / max(size, 1e-4f));
        float drive = 1.0f - smoothstep(0.021f, 0.12f, s.clock.x);
        expansion += 1.61f * s.power.w * drive * fall * (s.span.y / s.grid.y) / max(size, 1e-4f);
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

// Tag: 0 = fluid, 1 = solid/Neumann boundary, 2 = Dirichlet p=0 open face.
inline float ae_mg_nb(float v, uchar tag, float own) {
    return (tag == 0u) ? v : ((tag == 2u) ? 0.0f : own);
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
    int3 origin = int3(tg * 4u) - 1;
    for (uint k = tid; k < 216u; k += 64u) {
        uint lx = k % 6u, t = k / 6u, ly = t % 6u, lz = t / 6u;
        int3 g = origin + int3(int(lx), int(ly), int(lz));
        if (any(g < 0) || any(g >= d)) {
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
    float own = tp[c];
    float sum = ae_mg_nb(tp[c - 1u], ts[c - 1u], own) + ae_mg_nb(tp[c + 1u], ts[c + 1u], own)
              + ae_mg_nb(tp[c - 6u], ts[c - 6u], own) + ae_mg_nb(tp[c + 6u], ts[c + 6u], own)
              + ae_mg_nb(tp[c - 36u], ts[c - 36u], own) + ae_mg_nb(tp[c + 36u], ts[c + 36u], own);
    float jac = (sum - rhs.read(i).x) * (1.0f / 6.0f);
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
    int3 origin = int3(tg * 8u) - 1;
    for (uint k = tid; k < 1000u; k += 64u) {
        uint lx = k % 10u, t = k / 10u, ly = t % 10u, lz = t / 10u;
        int3 g = origin + int3(int(lx), int(ly), int(lz));
        if (any(g < 0) || any(g >= fd)) {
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
    float acc = 0.0f;
    float cnt = 0.0f;
    for (uint z = 0; z < 2; z++)
    for (uint y = 0; y < 2; y++)
    for (uint x = 0; x < 2; x++) {
        uint3 q = i * 2u + uint3(x, y, z);
        uint3 lt = lid * 2u + 1u + uint3(x, y, z);
        uint c = lt.z * 100u + lt.y * 10u + lt.x;
        if (any(int3(q) >= fd) || ts[c] != 0u) continue;
        float own = tp[c];
        float sum = ae_mg_nb(tp[c - 1u], ts[c - 1u], own) + ae_mg_nb(tp[c + 1u], ts[c + 1u], own)
                  + ae_mg_nb(tp[c - 10u], ts[c - 10u], own) + ae_mg_nb(tp[c + 10u], ts[c + 10u], own)
                  + ae_mg_nb(tp[c - 100u], ts[c - 100u], own) + ae_mg_nb(tp[c + 100u], ts[c + 100u], own);
        // Residual for (sum - 6*p) = rhs -> res = rhs - (sum - 6*p)
        acc += rhs.read(q).x - (sum - 6.0f * own);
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
                          uint3 i [[thread_position_in_grid]]) {
    uint3 fd = ml.dim.xyz;
    if (any(i >= fd)) return;
    if (sol.read(i).x > 0.5f) { dst.write(float4(0), i); return; }
    float3 uv = (float3(i) + 0.5f) / float3(fd);
    constexpr sampler sl(coord::normalized, address::clamp_to_edge, filter::linear);
    float corr = cP.sample(sl, uv, level(0.0f)).x;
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

// 2. Staggered Dual-Register Backward Flow Map (Leapfrog / PFM-inspired)
inline float4 ae_pullback_u(Grid rTex, Grid sF, Grid dF, float3 dc, float3 uvS, float3 h, float3 span, bool rst) {
    float3 dx = (field(rTex, clamp(dc + float3(h.x,0,0),0.0f,1.0f)).xyz - field(rTex, clamp(dc - float3(h.x,0,0),0.0f,1.0f)).xyz) /
        (2.0f * h.x * span.x);
    float3 dy = (field(rTex, clamp(dc + float3(0,h.y,0),0.0f,1.0f)).xyz - field(rTex, clamp(dc - float3(0,h.y,0),0.0f,1.0f)).xyz) /
        (2.0f * h.y * span.y);
    float3 dz = (field(rTex, clamp(dc + float3(0,0,h.z),0.0f,1.0f)).xyz - field(rTex, clamp(dc - float3(0,0,h.z),0.0f,1.0f)).xyz) /
        (2.0f * h.z * span.z);
    float3x3 J = float3x3(float3(1,0,0) + dx, float3(0,1,0) + dy, float3(0,0,1) + dz);
    float det = determinant(J);
    float4 sf = field(sF, uvS);
    float3 up = transpose(J) * sf.xyz;
    float ok = (det > 0.28f && det < 3.5f && !rst) ? 0.82f : 0.0f;
    float4 df = rst ? float4(0.0f) : field(dF, dc);
    return float4(mix(sf.xyz, up, ok) + df.xyz, max(0.0f, sf.w + df.w));
}
inline float3 ae_curl_pot(float3 q) {
    float3 a = float3(ae_grain3(q), ae_grain3(q + 17.3f), ae_grain3(q - 9.1f));
    float3 q2 = ae_oct(q);
    float3 b = float3(ae_grain3(q2), ae_grain3(q2 + 17.3f), ae_grain3(q2 - 9.1f));
    return a + 0.45f * b;
}

kernel void ae_fm_predict(constant FireBox &s [[buffer(0)]], constant MgLevel &ml [[buffer(1)]],
                          Grid wind [[texture(0)]], Grid gas [[texture(1)]],
                          Output uOut [[texture(2)]], Output qOut [[texture(3)]], Output spin [[texture(4)]],
                          Grid fromA [[texture(5)]], Grid fromB [[texture(6)]],
                          Output toA [[texture(7)]], Output toB [[texture(8)]],
                          Grid snapFA [[texture(9)]], Grid snapGA [[texture(10)]],
                          Grid snapFB [[texture(11)]], Grid snapGB [[texture(12)]],
                          Grid dGasA [[texture(13)]], Grid dGasB [[texture(14)]],
                          Grid dFlowA [[texture(15)]], Grid dFlowB [[texture(16)]],
                          uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    bool open = ml.meta.x > 0.5f;
    float3 pos = (float3(i) + 0.5f) / float3(d);
    float3 k = s.grid.w / s.span.xyz;
    float3 v0 = voxel(wind, i).xyz;
    float3 mid = pos - 0.5f * k * v0;
    float3 vm = field(wind, clamp(mid, 0.0f, 1.0f)).xyz;
    float3 donor = pos - k * vm;
    bool outDom = open && (any(donor < 0.0f) || any(donor > 1.0f));
    float3 dc = clamp(donor, 0.0f, 1.0f);

    uint tick = uint(round(s.clock.x / s.grid.w)) % 24u;
    float3 trace = (dc - pos) * s.span.xyz;
    float3 rA = outDom ? float3(0.0f) : ((tick == 0u) ? trace : trace + field(fromA, dc).xyz);
    float3 rB = outDom ? float3(0.0f) : ((tick == 12u) ? trace : trace + field(fromB, dc).xyz);
    toA.write(half4(float4(rA, 0.0f)), i);
    toB.write(half4(float4(rB, 0.0f)), i);

    float4 uStd = outDom ? (((uint(s.solver.x + 0.5f) & 2560u) != 0u) ? float4(0.0f) : float4(v0, 0.0f)) : field(wind, dc);
    float4 qStd = outDom ? float4(0.0f) : field(gas, dc);

    // Pull back gas & covector-impulse velocity from the two staggered 24-tick snapshots!
    float3 uvA = clamp(pos + rA / s.span.xyz, 0.0f, 1.0f);
    float3 uvB = clamp(pos + rB / s.span.xyz, 0.0f, 1.0f);
    float4 gA = max(float4(0.0f), field(snapGA, uvA) + (tick == 0u ? float4(0.0f) : field(dGasA, dc)));
    float4 gB = max(float4(0.0f), field(snapGB, uvB) + (tick == 12u ? float4(0.0f) : field(dGasB, dc)));

    float3 h = 1.0f / float3(d);
    float4 uA = ae_pullback_u(fromA, snapFA, dFlowA, dc, uvA, h, s.span.xyz, tick == 0u);
    float4 uB = ae_pullback_u(fromB, snapFB, dFlowB, dc, uvB, h, s.span.xyz, tick == 12u);

    float w = 0.5f - 0.5f * cos(float(tick) * (6.28318530718f / 24.0f));
    float4 uFM = mix(uB, uA, w);
    float4 qFM = mix(gB, gA, w);
    // Clamp gently against local neighborhood extrema to guarantee zero ringing/overshoot
    float spd = length(uStd.xyz);
    if (length(uFM.xyz) > max(spd * 1.45f + 0.5f, 2.0f)) uFM.xyz = normalize(uFM.xyz) * (spd * 1.45f + 0.5f);
    uOut.write(half4(outDom ? uStd : mix(uStd, uFM, 0.78f)), i);
    qOut.write(half4(outDom ? float4(0.0f) : mix(qStd, qFM, 0.86f)), i);

    Near n = nearby(i, s.grid.xyz);
    float3 x = voxel(wind, n.r).xyz - voxel(wind, n.l).xyz;
    float3 y = voxel(wind, n.t).xyz - voxel(wind, n.b).xyz;
    float3 z = voxel(wind, n.k).xyz - voxel(wind, n.f).xyz;
    float3 om = 0.5f * float3(y.z - z.y, z.x - x.z, x.y - y.x);
    spin.write(half4(float4(om, length(om))), i);
}

kernel void ae_fm_accum(constant FireBox &s [[buffer(0)]], constant MgLevel &ml [[buffer(1)]],
                        Grid wind [[texture(0)]], Grid advU [[texture(1)]], Grid postU [[texture(2)]],
                        Grid advQ [[texture(3)]], Grid postQ [[texture(4)]],
                        Grid inDA [[texture(5)]], Grid inDB [[texture(6)]],
                        Output outDA [[texture(7)]], Output outDB [[texture(8)]],
                        Grid inFA [[texture(9)]], Grid inFB [[texture(10)]],
                        Output outFA [[texture(11)]], Output outFB [[texture(12)]],
                        uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    float3 pos = (float3(i) + 0.5f) / float3(d);
    float3 k = s.grid.w / s.span.xyz;
    float3 v0 = voxel(wind, i).xyz;
    float3 vm = field(wind, clamp(pos - 0.5f * k * v0, 0.0f, 1.0f)).xyz;
    float3 dc = clamp(pos - k * vm, 0.0f, 1.0f);
    uint tick = uint(round(s.clock.x / s.grid.w)) % 24u;
    float4 dq = voxel(postQ, i) - voxel(advQ, i);
    float4 du = voxel(postU, i) - voxel(advU, i);
    outDA.write(half4((tick == 0u ? float4(0.0f) : field(inDA, dc)) + dq), i);
    outDB.write(half4((tick == 12u ? float4(0.0f) : field(inDB, dc)) + dq), i);
    outFA.write(half4((tick == 0u ? float4(0.0f) : field(inFA, dc)) + du), i);
    outFB.write(half4((tick == 12u ? float4(0.0f) : field(inFB, dc)) + du), i);
}

// Long-lived staggered dual rest-map advection (144-tick cycle) decoupled from the 24-tick
// Leapfrog flow-map window so procedural Worley billows ride the fluid smoothly without pulsing.
kernel void ae_tex_rest(constant FireBox &s [[buffer(0)]], constant MgLevel &ml [[buffer(1)]],
                        Grid wind [[texture(0)]], Grid fromA [[texture(1)]], Grid fromB [[texture(2)]],
                        Output toA [[texture(3)]], Output toB [[texture(4)]],
                        uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    bool open = ml.meta.x > 0.5f;
    float3 pos = (float3(i) + 0.5f) / float3(d);
    float3 k = s.grid.w / s.span.xyz;
    float3 v0 = voxel(wind, i).xyz;
    float3 vm = field(wind, clamp(pos - 0.5f * k * v0, 0.0f, 1.0f)).xyz;
    float3 donor = pos - k * vm;
    bool outDom = open && (any(donor < 0.0f) || any(donor > 1.0f));
    float3 dc = clamp(donor, 0.0f, 1.0f);
    uint tick = ml.dim.w % 144u;
    float3 trace = (dc - pos) * s.span.xyz;
    float3 rA = outDom ? float3(0.0f) : ((tick == 0u) ? trace : trace + field(fromA, dc).xyz);
    float3 rB = outDom ? float3(0.0f) : ((tick == 72u) ? trace : trace + field(fromB, dc).xyz);
    toA.write(half4(float4(rA, 0.0f)), i);
    toB.write(half4(float4(rB, 0.0f)), i);
}

// 3. Scale-Invariant Multi-Octave Curl-Noise Micro-Solver (in-place on prov)
kernel void ae_curl_turb(constant FireBox &s [[buffer(0)]], constant MgLevel &ml [[buffer(1)]],
                         Grid uIn [[texture(0)]], Grid gas [[texture(1)]], Skin shape [[texture(2)]],
                         Output uOut [[texture(3)]], uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    float4 w = voxel(uIn, i);
    if (shape.read(i).x > 0.99f) { uOut.write(half4(0), i); return; }
    float4 g = voxel(gas, i);
    float rho = g.y + g.z;
    if (rho > 0.004f) {
        float3 pos = s.lo.xyz + s.span.xyz * ((float3(i) + 0.5f) / s.grid.xyz);
        // Scale-invariant frequency tied to emitter radius (NOT hardcoded 9.28!)
        float invR = 1.0f / max(s.tip.w * 2.0f, 0.25f);
        float3 p = pos * (invR * 1.45f) + float3(0.0f, -s.clock.x * 0.65f, 0.0f);
        float e = 0.12f;
        // Divergence-free finite-difference curl of 2-octave trigonometric-free grain3 potential
        float3 px = ae_curl_pot(p + float3(e,0,0)) - ae_curl_pot(p - float3(e,0,0));
        float3 py = ae_curl_pot(p + float3(0,e,0)) - ae_curl_pot(p - float3(0,e,0));
        float3 pz = ae_curl_pot(p + float3(0,0,e)) - ae_curl_pot(p - float3(0,0,e));
        float3 curl = float3(py.z - pz.y, pz.x - px.z, px.y - py.x) / (2.0f * e);
        float mask = smoothstep(0.01f, 0.28f, rho) * (1.25f - 0.55f * smoothstep(0.55f, 1.4f, rho));
        w.xyz += curl * (s.grid.w * s.jet.w * (s.tip.w * 6.8f) * mask);
        if (ml.meta.z > 0.5f) {
            // Ground-hugging cold-steam density current: suppress upward lift near actual grade (y=0) & spread laterally
            float R = max(s.tip.w, 0.25f);
            float hG = max(pos.y, 0.0f);
            float gc = smoothstep(0.04f, 0.24f, g.y) * (1.0f - smoothstep(0.18f, 0.65f, g.z)) *
                (1.0f - smoothstep(0.30f * R, 1.75f * R, hG));
            w.y -= s.grid.w * gc * (0.68f * 8.82f * min(1.139f, w.w) + 0.18f + 3.4f * max(w.y, 0.0f));
            float2 rad = pos.xz - s.tip.xz;
            float rl = length(rad);
            float2 outXZ = (rl > 1e-3f) ? (rad / rl) : float2(0.0f);
            float3 hh = 1.0f / s.grid.xyz;
            float3 uv = (float3(i) + 0.5f) / s.grid.xyz;
            float2 gr = float2(field(gas, uv + float3(hh.x,0,0)).y - field(gas, uv - float3(hh.x,0,0)).y,
                               field(gas, uv + float3(0,0,hh.z)).y - field(gas, uv - float3(0,0,hh.z)).y);
            w.xz += s.grid.w * gc * (-0.55f * gr + 0.28f * outXZ + 0.95f * (float2(0.31f, -0.09f) - w.xz));
        }
    }
    w.xyz = ae_walls(w.xyz, i, d, ml.meta.x > 0.5f);
    uOut.write(half4(w), i);
}

// 4. Jacobian-Strain-Weighted Advected Worley-Cauliflower Refinement (2x grid)
constexpr sampler ae_wrap(coord::normalized, address::repeat, filter::linear);
inline float ae_bspline_y(Grid tex, float3 uv) {
    float3 d = float3(tex.get_width(), tex.get_height(), tex.get_depth()), p = uv * d - 0.5f, f = fract(p), f2 = f * f, f3 = f2 * f,
        o = 1.0f - f;
    float3 w0 = o*o*o/6.0f, w1 = (4.0f + 3.0f*f3 - 6.0f*f2)/6.0f, w2 = (1.0f + 3.0f*(f + f2 - f3))/6.0f, w3 = f3/6.0f;
    float3 s0 = w0 + w1, s1 = w2 + w3, t0 = (floor(p) - 0.5f + w1/s0) / d, t1 = (floor(p) + 1.5f + w3/s1) / d;
    float4 z0 = float4(field(tex,float3(t0.x,t0.y,t0.z)).y, field(tex,float3(t1.x,t0.y,t0.z)).y, field(tex,float3(t0.x,t1.y,t0.z)).y,
        field(tex,float3(t1.x,t1.y,t0.z)).y);
    float4 z1 = float4(field(tex,float3(t0.x,t0.y,t1.z)).y, field(tex,float3(t1.x,t0.y,t1.z)).y, field(tex,float3(t0.x,t1.y,t1.z)).y,
        field(tex,float3(t1.x,t1.y,t1.z)).y);
    return mix(mix(mix(z0.x,z0.y,s1.x), mix(z0.z,z0.w,s1.x), s1.y), mix(mix(z1.x,z1.y,s1.x), mix(z1.z,z1.w,s1.x), s1.y), s1.z);
}
inline float ae_qy(Grid q0, Grid q1, float3 uv, float t) { return mix(ae_bspline_y(q0, uv), ae_bspline_y(q1, uv), t); }

inline float ae_strain_fade(Grid rTex, float3 uv, float3 h, float3 span) {
    float3 dx = (field(rTex, uv + float3(h.x,0,0)).xyz - field(rTex, uv - float3(h.x,0,0)).xyz) / (2.0f * h.x * span.x);
    float3 dy = (field(rTex, uv + float3(0,h.y,0)).xyz - field(rTex, uv - float3(0,h.y,0)).xyz) / (2.0f * h.y * span.y);
    float3 dz = (field(rTex, uv + float3(0,0,h.z)).xyz - field(rTex, uv - float3(0,0,h.z)).xyz) / (2.0f * h.z * span.z);
    float3x3 J = float3x3(float3(1,0,0) + dx, float3(0,1,0) + dy, float3(0,0,1) + dz);
    float3x3 G = transpose(J) * J;
    G[0][0] -= 1.0f;
    G[1][1] -= 1.0f;
    G[2][2] -= 1.0f;
    float f2 = dot(G[0], G[0]) + dot(G[1], G[1]) + dot(G[2], G[2]);
    // Keep >=0.64 floor in violent shear so long-lived Worley domes never dip or wash out bald
    return mix(0.64f, 1.0f, 1.0f - smoothstep(1.6f, 6.5f, sqrt(max(f2, 0.0f))));
}
// Correlation-aware variance-preserving gain for same-offset dual rest-map Worley blending:
// 1.0 when dr=0 (slow billows, zero oscillation), rsqrt(w^2+(1-w)^2) once separated by >=1 cell.
inline float ae_vp_gain(float dr2, float cell, float w) {
    float corr = exp(-2.8f * dr2 / max(cell * cell, 1e-4f));
    return rsqrt(max(w * w + (1.0f - w) * (1.0f - w) + 2.0f * w * (1.0f - w) * corr, 0.25f));
}

// Capture exactly the rest maps used at this shutter endpoint. The largest absolute
// row sum of J^T J bounds squared stretch for the ray's texture footprint.
inline float3 ae36_u(Grid l, Grid r, uint3 i, float t, float R) {
    float3 u = mix(voxel(l,i).xyz, voxel(r,i).xyz, t);
    u.y = clamp(u.y, -.78f*R, .78f*R);
    return u;
}
inline half4 ae36_pack(Grid l, Grid r, uint3 i, uint3 last, float t, float R, float3 h) {
    float3 u = ae36_u(l,r,i,t,R);
    float3 x = (ae36_u(l,r,min(last,i+uint3(1,0,0)),t,R)-u)/h.x + float3(1,0,0);
    float3 y = (ae36_u(l,r,min(last,i+uint3(0,1,0)),t,R)-u)/h.y + float3(0,1,0);
    float3 z = (ae36_u(l,r,min(last,i+uint3(0,0,1)),t,R)-u)/h.z + float3(0,0,1);
    float3x3 J = float3x3(x,y,z), G = transpose(J)*J;
    float3 b = abs(G[0])+abs(G[1])+abs(G[2]);
    float stretch = sqrt(max(1.f,max(b.x,max(b.y,b.z))));
    return half4(half3(u),half(min(stretch,64.f)));
}
kernel void ae36_capture(constant FireBox &s [[buffer(0)]],
        Grid a0 [[texture(0)]], Grid b0 [[texture(1)]],
        Grid a1 [[texture(2)]], Grid b1 [[texture(3)]],
        Output a [[texture(4)]], Output b [[texture(5)]],
        uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i>=d)) return;
    float3 h = s.span.xyz/s.grid.xyz;
    float R = max(s.tip.w,4.f*h.y);
    // Hold a resetting register on its left endpoint until its weight reaches zero.
    uint k = uint(max(0.f,round(s.clock.x/s.grid.w-s.clock.y+1.f)))%144u;
    a.write(ae36_pack(a0,a1,i,d-1u,k==0u  ? 0.f:s.clock.y,R,h),i);
    b.write(ae36_pack(b0,b1,i,d-1u,k==72u ? 0.f:s.clock.y,R,h),i);
}

// Temporal mixing commutes with the spline. Keep the two original grids for the
// conservative empty-neighborhood test and the unfiltered gas sample.
kernel void ae36_blend(constant FireBox &s [[buffer(0)]], Grid l [[texture(0)]],
        Grid r [[texture(1)]], Output q [[texture(2)]], uint3 i [[thread_position_in_grid]]) {
    if (any(i>=uint3(s.grid.xyz))) return;
    q.write(half4(mix(voxel(l,i),voxel(r,i),s.clock.y)),i);
}
inline float ae36_qy(Grid q0, Grid q1, Grid qMix, float3 uv, float t, bool useMix) {
    return useMix ? ae_bspline_y(qMix,uv) : ae_qy(q0,q1,uv,t);
}

kernel void ae_refine(constant FireBox &s [[buffer(0)]], constant AetherUni &au [[buffer(1)]],
                      Grid u0 [[texture(0)]], Grid u1 [[texture(1)]],
                      Grid q0 [[texture(2)]], Grid q1 [[texture(3)]], Output image [[texture(4)]],
                      Grid a0 [[texture(5)]], Grid b0 [[texture(6)]],
                      Grid a1 [[texture(7)]], Grid b1 [[texture(8)]],
                      texture3d<float, access::sample> worley [[texture(9)]],
                      Grid qMix [[texture(10)]],
                      texture3d<half, access::sample> wavelet [[texture(11)]],
                      uint3 i [[thread_position_in_grid]]) {
    uint3 fd = uint3(2u * uint(s.grid.x), 2u * uint(s.grid.y), 2u * uint(s.grid.z));
    if (any(i >= fd)) return;
    float3 uv = (float3(i) + 0.5f) / float3(fd);
    uint3 dst = i + uint3(0u, 0u, uint(fd.z * uint(s.clock.z)));
    float4 gas = mix(field(q0, uv), field(q1, uv), s.clock.y);
    float detailK = clamp(au.optics.y, 0.0f, 3.0f);
    uint mFlags = uint(au.mode.y);
    bool doCauli = (detailK > 0.01f && (mFlags & 8u) != 0u);
    bool doWave = ((mFlags & 1024u) != 0u) && !is_null_texture(wavelet);
    bool doComb = (mFlags & 2048u) != 0u;
    float3 h = 1.0f / s.grid.xyz;
    float R = max(s.tip.w, s.span.y / s.grid.y * 4.0f);
    if (gas.y + gas.z < 0.0001f) {
        if (!doCauli && !doWave) { image.write(half4(0), dst); return; }
        float3 pu = min(0.55f * R * max(min(detailK, 1.9f), doWave ? 0.9f : 0.0f), s.span.y * 0.14f) / s.span.xyz;
        float nb = max(max(max(field(q0,uv+float3(pu.x,0,0)).y, field(q1,uv+float3(pu.x,0,0)).y),
            max(field(q0,uv-float3(pu.x,0,0)).y, field(q1,uv-float3(pu.x,0,0)).y)),
                       max(max(max(field(q0,uv+float3(0,pu.y,0)).y, field(q1,uv+float3(0,pu.y,0)).y),
                           max(field(q0,uv-float3(0,pu.y,0)).y, field(q1,uv-float3(0,pu.y,0)).y)),
                           max(max(field(q0,uv+float3(0,0,pu.z)).y, field(q1,uv+float3(0,0,pu.z)).y),
                               max(field(q0,uv-float3(0,0,pu.z)).y, field(q1,uv-float3(0,0,pu.z)).y))));
        if (nb < 0.00015f) { image.write(half4(0), dst); return; }
    }

    bool steamOnly = (uint(au.mode.y) & 32u) != 0u;
    float rho = gas.y, fuel = gas.z, wScalar = 0.0f;
    float heat = mix(field(u0, uv).w, field(u1, uv).w, s.clock.y);
    float4 gasW = gas;
    float3 uvShift = float3(0.0f);
    float crease = 1.0f;
    if (doWave) {
        uint per = ((mFlags & 4u) != 0u) ? 144u : 24u;
        float ph = s.clock.x / s.grid.w, ww = 0.5f - 0.5f * cos(ph * (6.28318530718f / float(per)));
        uint st = uint(max(0.0f, round(ph - s.clock.y + 1.0f))) % per;
        float3 rA = mix(field(a0, uv).xyz, field(a1, uv).xyz, (st == 0u) ? 0.0f : s.clock.y);
        float3 rB = mix(field(b0, uv).xyz, field(b1, uv).xyz, (st == (per >> 1u)) ? 0.0f : s.clock.y);
        float3 pW = s.lo.xyz + uv * s.span.xyz; float h2w = s.span.y / float(fd.y);
        float eAmp = py_missing_energy(u0, u1, uv, s.clock.y, h, s.jet.xyz);
        float wk = (detailK > 0.01f ? min(detailK, 2.0f) : 1.0f) * (0.45f + 0.55f * s.jet.w);
        float4 wt = py_wavelet_eval(wavelet, pW + rA, pW + rB, ww, dot(rA - rB, rA - rB),
            max(1.15f * R, 8.0f * h2w) * 8.0f, h2w,
            float(uint(s.chemistry.w) % 257u) * 0.137f, saturate(fuel * 1.6f));
        uvShift = (wt.xyz * (0.13f * R * wk * min(eAmp, 1.5f))) / s.span.xyz;
        float3 uvW = clamp(uv - uvShift, 0.0f, 1.0f);
        gasW = mix(field(q0, uvW), field(q1, uvW), s.clock.y);
        heat = mix(heat, mix(field(u0, uvW).w, field(u1, uvW).w, s.clock.y), 0.85f);
        wScalar = wt.w * min(eAmp, 1.4f);
        rho = max(0.0f, mix(rho, gasW.y, 0.85f) * clamp(1.0f + 0.34f * wk * wScalar, 0.25f, 1.85f));
        fuel = gasW.z;
    }
    if (doCauli) {
        uint per = ((uint(au.mode.y) & 4u) != 0u) ? 144u : 24u;
        uint halfPer = per >> 1u;
        float phase = s.clock.x / s.grid.w;
        uint step = uint(max(0.0f, round(phase - s.clock.y + 1.0f))) % per;
        float w = 0.5f - 0.5f * cos(phase * (6.28318530718f / float(per)));
        float3 rA = mix(field(a0, uv).xyz, field(a1, uv).xyz, (step == 0u) ? 0.0f : s.clock.y);
        float3 rB = mix(field(b0, uv).xyz, field(b1, uv).xyz, (step == halfPer) ? 0.0f : s.clock.y);
        rA.y = clamp(rA.y, -R * 0.78f, R * 0.78f); rB.y = clamp(rB.y, -R * 0.78f, R * 0.78f);
        float3 dr = rA - rB;
        float dr2 = dot(dr, dr);
        float h2 = s.span.y / float(fd.y);
        float lam0 = max(1.65f * R, 10.0f * h2) * 8.0f;
        float lam1 = max(0.56f * R, 5.5f * h2) * 8.0f;
        float lam2 = max(0.22f * R, 3.6f * h2) * 8.0f;
        float vp0 = ae_vp_gain(dr2, lam0 * 0.125f, w);
        float vp1 = ae_vp_gain(dr2, lam1 * 0.125f, w);
        float vp2 = ae_vp_gain(dr2, lam2 * 0.125f, w);
        float seedO = float(uint(s.chemistry.w) % 257u) * 0.137f;
        float3 pW = s.lo.xyz + uv * s.span.xyz;
        float3 xA = pW + rA, xB = pW + rB;
        float3x3 rot = float3x3(float3(0.80f, 0.60f, 0.0f), float3(-0.36f, 0.48f, 0.80f), float3(0.48f, -0.64f, 0.60f));
        float3 rA1 = rot * xA, rB1 = rot * xB;
        // Shared Worley offsets across A/B: slow/outer billows advect locked in place without cross-fade morphing.
        float2 cA0 = worley.sample(ae_wrap, xA / lam0 + seedO).rg;
        float2 cB0 = worley.sample(ae_wrap, xB / lam0 + seedO).rg;
        float2 cA1 = worley.sample(ae_wrap, rA1 / lam1 + seedO + 0.19f).rg;
        float2 cB1 = worley.sample(ae_wrap, rB1 / lam1 + seedO + 0.19f).rg;
        float cA2 = worley.sample(ae_wrap, (rot * rA1) / lam2 + seedO + 0.31f).r;
        float cB2 = worley.sample(ae_wrap, (rot * rB1) / lam2 + seedO + 0.31f).r;
        float sfA = ae_strain_fade((step == 0u) ? a0 : a1, uv, h, s.span.xyz);
        float sfB = ae_strain_fade((step == halfPer) ? b0 : b1, uv, h, s.span.xyz);
        float mModA = worley.sample(ae_wrap, xA / (lam0 * 2.15f) + seedO + 0.53f).r;
        float mModB = worley.sample(ae_wrap, xB / (lam0 * 2.15f) + seedO + 0.53f).r;
        float subK = mix(mix(0.48f, 1.42f, smoothstep(0.18f, 0.78f, mModB)),
                         mix(0.48f, 1.42f, smoothstep(0.18f, 0.78f, mModA)), w);
        // Center smoothstep(F1) around its exact LUT mean (0.5949) before vpGain so cloud volume never breathes.
        const float ae_ss_mean = 0.5949f;
        const float ae_bias = 0.55f - ae_ss_mean;
        float b0v = mix((ae_ss_mean - smoothstep(0.04f, 0.88f, cB0.x)) * sfB, (ae_ss_mean - smoothstep(0.04f, 0.88f, cA0.x)) * sfA, w) *
            vp0 + ae_bias;
        float b1v = (mix((ae_ss_mean - smoothstep(0.04f, 0.88f, cB1.x)) * sfB, (ae_ss_mean - smoothstep(0.04f, 0.88f, cA1.x)) * sfA, w) *
            vp1 + ae_bias) * subK;
        float b2v = (mix((ae_ss_mean - smoothstep(0.04f, 0.88f, cB2)) * sfB, (ae_ss_mean - smoothstep(0.04f, 0.88f, cA2)) * sfA, w) * vp2 +
            ae_bias) * (subK * 1.15f);
        float f21A = min(cA0.y, cA1.y + 0.08f);
        float f21B = min(cB0.y, cB1.y + 0.08f);

        // Time-interpolated outward density gradient for convex shell displacement (no sub-Nyquist wool fuzz!)
        float ct = s.clock.y;
        bool useMix = au.micro.z > 0.f && !is_null_texture(qMix);
        float rxp = ae36_qy(q0,q1,qMix,uv+float3(h.x,0,0),ct,useMix), rxm = ae36_qy(q0,q1,qMix,uv-float3(h.x,0,0),ct,useMix);
        float ryp = ae36_qy(q0,q1,qMix,uv+float3(0,h.y,0),ct,useMix), rym = ae36_qy(q0,q1,qMix,uv-float3(0,h.y,0),ct,useMix);
        float rzp = ae36_qy(q0,q1,qMix,uv+float3(0,0,h.z),ct,useMix), rzm = ae36_qy(q0,q1,qMix,uv-float3(0,0,h.z),ct,useMix);
        float3 gr = -float3(rxp - rxm, ryp - rym, rzp - rzm) * (0.5f * s.grid.xyz / s.span.xyz);
        float gl = length(gr);
        float3 nOut = (gl > 1e-5f) ? (gr / gl) : float3(0.0f, 1.0f, 0.0f);
        float qm = 1.0f - exp(-rho * s.chemistry.y * R);
        float sh = smoothstep(0.004f, 0.14f, max(qm, 0.08f * (rxp+rxm+ryp+rym+rzp+rzm))) * (1.0f - smoothstep(0.84f, 0.995f, qm));
        float dk = min(detailK, 1.9f);
        float disp = R * dk * (0.34f * b0v + 0.19f * b1v + 0.085f * b2v);
        float3 uvD = clamp(uv - uvShift * 0.65f - (nOut * disp) / s.span.xyz, 0.0f, 1.0f);
        float rhoD = ae36_qy(q0, q1, qMix, uvD, ct, useMix);
        // Combine smooth macro shell displacement with plump convex F1 daughter-lobe carving (zero ridged wool fuzz!)
        float lobe = b0v * 0.42f + b1v * 0.72f + b2v * 0.56f;
        float skin = 1.0f - smoothstep(0.12f, 0.92f, rhoD);
        rho = max(0.0f, mix(rho, rhoD, sh) * clamp(1.0f + lobe * dk * (0.45f + 0.85f * skin), 0.0f, 2.25f) - max(0.0f, -lobe) * 0.16f * dk *
            skin);
        float sharp = clamp((detailK - 0.60f) * 0.95f, 0.0f, 0.96f);
        if (sharp > 0.001f) {
            float er = smoothstep(0.012f, mix(0.18f, 0.048f, sharp), rho);
            rho = mix(rho, er * max(rho, 0.34f * er), sharp * 0.88f);
        }
        // Above curl_detail 1.6, add a 4th high-frequency advected Worley octave,
        // wispy outer-shell erosion, and deeper F2-F1 cellular creases for gritty dust.
        float grit = saturate((detailK - 1.6f) / 1.4f);
        if (grit > 0.001f && rho > 0.0f) {
            float lam3 = max(0.095f * R, 2.2f * h2) * 8.0f;
            float vp3 = ae_vp_gain(dr2, lam3 * 0.125f, w);
            float3 rA3 = rot * (rot * rA1), rB3 = rot * (rot * rB1);
            float2 cA3 = worley.sample(ae_wrap, rA3 / lam3 + seedO + 0.71f).rg;
            float2 cB3 = worley.sample(ae_wrap, rB3 / lam3 + seedO + 0.71f).rg;
            float b3v = mix((ae_ss_mean - smoothstep(0.04f, 0.88f, cB3.x)) * sfB,
                            (ae_ss_mean - smoothstep(0.04f, 0.88f, cA3.x)) * sfA, w) * vp3 + ae_bias;
            float edge = 1.0f - smoothstep(0.06f, 0.78f, rho);
            float seam = mix(1.0f - smoothstep(0.01f, 0.14f, min(f21B, cB3.y + 0.05f)),
                             1.0f - smoothstep(0.01f, 0.14f, min(f21A, cA3.y + 0.05f)), w);
            float carve = grit * (0.28f * max(0.0f, -b3v) + 0.22f * seam) * (0.35f + 0.65f * edge);
            rho = max(0.0f, rho * clamp(1.0f + grit * b3v * (0.55f + 0.75f * edge), 0.15f, 1.85f) - carve);
            f21A = min(f21A, cA3.y + 0.06f);
            f21B = min(f21B, cB3.y + 0.06f);
        }
        fuel = max(0.0f, fuel * clamp(1.0f + (b0v + 0.4f * b1v) * dk, 0.0f, 2.0f));
        float crW = mix(0.20f, 0.38f, grit) * max(sh, skin * 0.55f);
        crease = mix(1.0f - crW * (1.0f - smoothstep(0.01f, 0.16f, f21B)),
                     1.0f - crW * (1.0f - smoothstep(0.01f, 0.16f, f21A)), w);
    }

    float keep = (au.gndRad.w > 0.0f) ? ae_exclude_mask(au.excl, uint(au.gndRad.w), s.lo.xyz + uv * s.span.xyz) : 1.0f;
    float sigma_t = rho * s.chemistry.y * keep;
    if (steamOnly) {
        image.write(half4(half(crease), 0.0h, 0.0h, half(min(sigma_t, 65000.0f))), dst);
        return;
    }
    float3 em = float3(0.0f);
    if (keep > 0.0f && (s.power.x + s.power.y + s.power.z) > 1e-4f) {
        if (doComb && (fuel > 0.004f || heat > 0.20f)) {
            float4 ce = py_combustion_emit(s, float4(gasW.x, rho, fuel, gasW.w), heat, rho, wScalar, s.jet.w);
            em = ce.rgb * keep; sigma_t += ce.w * keep;
        } else if (!doComb && fuel > 0.008f) {
            float temp = clamp(0.18f + 0.48f * heat + 0.42f * fuel, 0.0f, 1.0f);
            float invT = 1.0f / mix(1250.0f, 2850.0f, temp);
            float3 bb = exp(23587.0f * (1.0f / 2850.0f - invT)) * float3(1.0f, 2.024f * exp(-3757.0f * invT), 4.12f * exp(-9320.0f * invT));
            float reaction = smoothstep(0.06f, 0.48f, fuel) * smoothstep(0.22f, 0.68f, heat) * fuel;
            em = s.power.xyz * bb * reaction * 3.8f * keep;
            sigma_t += reaction * 0.45f * s.chemistry.y * keep;
        }
    }
    image.write(half4(min(float4(em / py_em_scale(s), sigma_t), 65000.0f)), dst);
}
