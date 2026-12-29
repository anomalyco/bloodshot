// S-tier pyro extensions for AetherVol:
//   - Zehnder, Narain & Thomaszewski (2018), TOG 37(4): Advection-Reflection
//   - Kim, Thurey, James & Gross (2008), TOG 27(3): Energy-matched 3D Wavelet Turbulence
//   - Wyman, Sloan & Shirley (2013), JCGT: 5 nm CIE 1931 2-deg Planckian LUT
//   - Hottel & Broughton (1932), Ind. Eng. Chem. Anal. Ed.: lambda^-1.39 soot emissivity
//   - Nguyen, Fedkiw & Jensen (2002); Pegoraro & Parker (2006): thin flame sheets & CH/C2
//   - Moving OBB/mesh obstacle velocity injection (v_solid = v + omega x r)
//   - Downward Stokes settling for heavy dust, sand, and ash
// Embedded before pathtrace_aether_sim.metal.inc (after pathtrace_fluid_fire_fluid.metal.inc).

constexpr sampler py_wrap(coord::normalized, address::repeat, filter::linear);

struct MovingObb {
    float4 r0;      // invR0 row 0 (xyz), pad
    float4 r1;      // invR0 row 1 (xyz), pad
    float4 r2;      // invR0 row 2 (xyz), pad
    float4 center;  // world center at t_ref (xyz), t_ref (w)
    float4 halfExt; // world-scaled local half-extents (xyz), pad
    float4 vel;     // world linear velocity (xyz), pad
    float4 omega;   // world angular velocity rad/s (xyz), pad
};
struct MovingObbSet {
    uint4 meta;     // x = count (0..16), y = hasMeshVel (0/1), z/w = pad
    MovingObb box[16];
};
static_assert(sizeof(MovingObb) == 112 && alignof(MovingObb) == 16, "MovingObb ABI");
static_assert(sizeof(MovingObbSet) == 16 + 16 * 112, "MovingObbSet ABI");

inline float py_em_scale(constant FireBox &s) {
    return (s.sky.w > 1.0f) ? s.sky.w : 1.0f;
}

inline float3 py_walls(float3 v, uint3 i, uint3 d, bool open) {
    if (open) {
        if (i.y == 0u || i.y + 1u == d.y) v.y = max(v.y, 0.0f);
        return v;
    }
    return select(v, float3(0.0f), (i == 0u) | (i + 1u == d));
}

// --- 1. Zehnder et al. (2018) Advection-Reflection (RK2 + clamped MacCormack) ---
// meta: x = open_bounds (0/1), y = dt_scale (0.5), z = max_speed, w = settling_speed
kernel void ae_ar_advect(constant FireBox &s [[buffer(0)]], constant float4 &meta [[buffer(1)]],
                         Grid src [[texture(0)]], Grid vel [[texture(1)]], Skin shape [[texture(2)]],
                         Output dst [[texture(3)]], uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    if (shape.read(i).x > 0.99f) { dst.write(half4(0.0h), i); return; }
    bool open = meta.x > 0.5f;
    float3 pos = (float3(i) + 0.5f) / float3(d);
    float3 k = (s.grid.w * meta.y) / s.span.xyz;
    float3 v0 = voxel(vel, i).xyz;
    float3 vm = field(vel, clamp(pos - 0.5f * k * v0, 0.0f, 1.0f)).xyz;
    float3 donor = pos - k * vm;
    bool outDom = open && (any(donor < 0.0f) || any(donor > 1.0f));
    // Quiescent ambient air enters across open inflow faces (prevents self-amplifying downdrafts).
    float4 val = outDom ? float4(0.0f) : field(src, clamp(donor, 0.0f, 1.0f));
    val.xyz = py_walls(val.xyz, i, d, open);
    dst.write(half4(val), i);
}

kernel void ae_ar_maccormack(constant FireBox &s [[buffer(0)]], constant float4 &meta [[buffer(1)]],
                             Grid src [[texture(0)]], Grid fwd [[texture(1)]], Grid vel [[texture(2)]],
                             Skin shape [[texture(3)]], Output dst [[texture(4)]],
                             uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    if (shape.read(i).x > 0.99f) { dst.write(half4(0.0h), i); return; }
    bool open = meta.x > 0.5f;
    float3 pos = (float3(i) + 0.5f) / float3(d);
    float3 k = (s.grid.w * meta.y) / s.span.xyz;
    float3 v0 = voxel(vel, i).xyz;
    float3 vm = field(vel, clamp(pos - 0.5f * k * v0, 0.0f, 1.0f)).xyz;
    float3 donor = pos - k * vm;
    float4 adv = voxel(fwd, i);
    if (any(donor < 0.0f) || any(donor > 1.0f)) {
        dst.write(half4(adv), i);
        return;
    }
    float3 vp = field(vel, clamp(pos + 0.5f * k * v0, 0.0f, 1.0f)).xyz;
    float3 home = pos + k * vp;
    if (any(home < 0.0f) || any(home > 1.0f)) {
        dst.write(half4(adv), i);
        return;
    }
    float4 corr = adv + 0.5f * (voxel(src, i) - field(fwd, home));
    float4 outV = limited(src, corr, donor, float3(d));
    outV.xyz = py_walls(outV.xyz, i, d, open);
    dst.write(half4(outV), i);
}

kernel void ae_ar_reflect(constant FireBox &s [[buffer(0)]], constant float4 &meta [[buffer(1)]],
                          Grid uProj [[texture(0)]], Grid uAdv [[texture(1)]], Skin shape [[texture(2)]],
                          Output dst [[texture(3)]], uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    if (shape.read(i).x > 0.99f) { dst.write(half4(0.0h), i); return; }
    float4 up = voxel(uProj, i);
    float4 ua = voxel(uAdv, i);
    bool open = meta.x > 0.5f;
    bool nearEdge = open && (any(i <= 1u) || any(i + 2u >= d));
    float3 ur = nearEdge ? up.xyz : (2.0f * up.xyz - ua.xyz);
    float maxSpd = min(max(meta.z, 1.0f), sqrt(max(dot(ua.xyz, ua.xyz), dot(up.xyz, up.xyz))) + 0.15f);
    float s2 = dot(ur, ur);
    if (s2 > maxSpd * maxSpd) ur *= maxSpd * rsqrt(s2);
    ur = py_walls(ur, i, d, meta.x > 0.5f);
    dst.write(half4(float4(ur, max(0.0f, up.w))), i);
}

// --- 2. Downward Stokes settling for heavy dust/sand/ash ---
kernel void ae_stokes_settle(constant FireBox &s [[buffer(0)]], constant float4 &meta [[buffer(1)]],
                             Grid gasIn [[texture(0)]], Grid uIn [[texture(1)]], Skin shape [[texture(2)]],
                             Output gasOut [[texture(3)]], Output uOut [[texture(4)]],
                             uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    if (shape.read(i).x > 0.99f) {
        gasOut.write(half4(0.0h), i);
        uOut.write(half4(0.0h), i);
        return;
    }
    float vs = max(meta.w, 0.0f);
    float dt = s.grid.w;
    float4 g = voxel(gasIn, i);
    float4 u = voxel(uIn, i);
    float3 uv = (float3(i) + 0.5f) / float3(d);
    float dy = (vs * dt) / max(s.span.y, 1e-5f);
    float srcY = uv.y + dy;
    bool open = meta.x > 0.5f;
    bool blockedAbove = (i.y + 1u < d.y) && (shape.read(uint3(i.x, i.y + 1u, i.z)).x > 0.99f);
    float settled = 0.0f;
    if (blockedAbove) {
        float cellFrac = saturate(dy * float(d.y));
        settled = g.y * (1.0f - cellFrac);
    } else if (srcY <= 1.0f) {
        settled = field(gasIn, float3(uv.x, srcY, uv.z)).y;
    } else if (!open) {
        settled = field(gasIn, float3(uv.x, 1.0f, uv.z)).y * saturate(1.0f - (srcY - 1.0f) * float(d.y));
    }
    // Keep grains from leaking through the floor or a solid ledge below.
    bool blockedBelow = (i.y == 0u) || (shape.read(uint3(i.x, i.y - 1u, i.z)).x > 0.99f);
    if (blockedBelow) {
        float cellFrac = saturate(dy * float(d.y));
        settled = min(6.0f, settled + g.y * cellFrac * 0.65f);
    }
    g.y = max(0.0f, settled);
    // Gentle particulate loading drag toward downward drift.
    u.y -= dt * min(vs * 1.4f, 8.0f) * saturate(g.y * 0.35f);
    u.xyz = py_walls(u.xyz, i, d, open);
    gasOut.write(half4(g), i);
    uOut.write(half4(u), i);
}

// --- 3. Moving obstacle solid fraction + v_solid = v + omega x r injection ---
inline float3 py_rodrigues(float3 v, float3 rotVec) {
    float ang = length(rotVec);
    if (ang < 1e-6f) return v;
    float3 k = rotVec / ang;
    float c = cos(ang), sn = sin(ang);
    return v * c + cross(k, v) * sn + k * (dot(k, v) * (1.0f - c));
}

kernel void ae_apply_moving_solids(constant FireBox &s [[buffer(0)]],
                                   constant MovingObbSet &obs [[buffer(1)]],
                                   Skin staticShape [[texture(0)]],
                                   Grid uIn [[texture(1)]], Grid gasIn [[texture(2)]],
                                   texture3d<float, access::write> dynShape [[texture(3)]],
                                   Output uOut [[texture(4)]], Output gasOut [[texture(5)]],
                                   texture3d<float, access::read> meshVel [[texture(6)]],
                                   uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i >= d)) return;
    float4 sh = staticShape.read(i);
    float4 u = voxel(uIn, i);
    float4 g = voxel(gasIn, i);
    if (sh.x > 0.99f && obs.meta.y == 0u) {
        dynShape.write(sh, i);
        uOut.write(half4(0.0h), i);
        gasOut.write(half4(0.0h), i);
        return;
    }
    float3 pitch = s.span.xyz / float3(d);
    float3 p = s.lo.xyz + (float3(i) + 0.5f) * pitch;
    float cell = max(pitch.x, max(pitch.y, pitch.z));
    bool hit = false;
    float3 vSol = float3(0.0f);
    float3 vHalo = float3(0.0f);
    float wHalo = 0.0f;
    if (obs.meta.y != 0u && !is_null_texture(meshVel)) {
        float4 mv = meshVel.read(i);
        if (mv.w > 0.5f) {
            hit = true;
            vSol = mv.xyz;
        }
    }
    uint n = min(obs.meta.x, 16u);
    float t = s.clock.x;
    for (uint k = 0u; k < n; ++k) {
        MovingObb b = obs.box[k];
        float dtRel = t - b.center.w;
        float3 c = b.center.xyz + b.vel.xyz * dtRel;
        float3 r = p - c;
        float3 r0 = py_rodrigues(r, -b.omega.xyz * dtRel);
        float3 q = float3(dot(b.r0.xyz, r0), dot(b.r1.xyz, r0), dot(b.r2.xyz, r0));
        float3 out = max(abs(q) - b.halfExt.xyz, float3(0.0f));
        float d2 = dot(out, out);
        float3 vs = b.vel.xyz + cross(b.omega.xyz, r);
        if (d2 <= 0.0f) {
            hit = true;
            vSol = vs;
        } else if (!hit && d2 < cell * cell * 2.25f) {
            float w = 1.0f - sqrt(d2) / (1.5f * cell);
            if (w > wHalo) { wHalo = w; vHalo = vs; }
        }
    }
    if (hit) {
        float s2 = dot(vSol, vSol);
        if (s2 > 625.0f) vSol *= 25.0f * rsqrt(s2);
        dynShape.write(float4(1.0f, sh.y, sh.z, sh.w), i);
        uOut.write(half4(float4(vSol, 0.0f)), i);
        gasOut.write(half4(0.0h), i);
        return;
    }
    if (sh.x > 0.99f) {
        dynShape.write(sh, i);
        uOut.write(half4(0.0h), i);
        gasOut.write(half4(0.0h), i);
        return;
    }
    if (wHalo > 0.0f) {
        float s2 = dot(vHalo, vHalo);
        if (s2 > 625.0f) vHalo *= 25.0f * rsqrt(s2);
        u.xyz = mix(u.xyz, vHalo, 0.35f * wHalo);
    }
    dynShape.write(sh, i);
    uOut.write(half4(u), i);
    gasOut.write(half4(g), i);
}

// --- 4. Kim et al. (2008) C2-Smooth Band-Limited 3D Wavelet Noise Tile (64^3) ---
inline float3 py_wn_hash3(int3 c, uint mask, uint salt) {
    uint3 u = uint3(c) & mask;
    uint h = u.x * 73856093u ^ u.y * 19349663u ^ u.z * 83492791u ^ salt;
    uint3 k = uint3(h, h ^ 0x27d4eb2du, h ^ 0x165667b1u);
    k ^= k >> 16u; k *= 0x7feb352du;
    k ^= k >> 15u; k *= 0x846ca68bu;
    k ^= k >> 16u;
    return float3(k >> 8u) * 0x1p-23f - 1.0f;
}

// Cook & DeRose (2005) same-seed quadratic B-spline wavelet band: B = R - up(down(R))
// on a periodic 8^3 lattice R (exact zero DC and first vanishing moment, zero phase shift).
inline float3 py_wn_down(int3 j, uint salt) {
    const float w4[4] = { 0.125f, 0.375f, 0.375f, 0.125f };
    float3 acc = float3(0.0f);
    for (int dz = 0; dz < 4; ++dz)
    for (int dy = 0; dy < 4; ++dy)
    for (int dx = 0; dx < 4; ++dx) {
        acc += py_wn_hash3(2 * j - 1 + int3(dx, dy, dz), 7u, salt) * (w4[dx] * w4[dy] * w4[dz]);
    }
    return acc;
}

inline float3 py_wn_cell(int3 c, threadgroup const float3 *down, uint salt) {
    int3 u = c & 7;
    int3 j = u >> 1;
    int3 odd = u & 1;
    int3 o0 = odd - 1;
    float3 w0 = select(float3(0.25f), float3(0.75f), odd != 0);
    float3 up = float3(0.0f);
    for (int kz = 0; kz < 2; ++kz) {
        uint z = uint(j.z + o0.z + kz) & 3u;
        float wz = (kz == 0) ? w0.z : (1.0f - w0.z);
        for (int ky = 0; ky < 2; ++ky) {
            uint y = uint(j.y + o0.y + ky) & 3u;
            float wyz = wz * ((ky == 0) ? w0.y : (1.0f - w0.y));
            for (int kx = 0; kx < 2; ++kx) {
                uint x = uint(j.x + o0.x + kx) & 3u;
                float wx = (kx == 0) ? w0.x : (1.0f - w0.x);
                up += down[(z * 4u + y) * 4u + x] * (wx * wyz);
            }
        }
    }
    return py_wn_hash3(u, 7u, salt) - up;
}

// Periodic C2 quintic interpolation of the zero-mean 8^3 wavelet band (8 texels/cell in 64^3).
inline float3 py_wn_band(float3 uvw, threadgroup const float3 *down) {
    const uint salt = 0x9e3779b9u;
    float3 p = uvw * 8.0f;
    int3 i = int3(floor(p));
    float3 f = p - float3(i);
    float3 w = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float3 c000 = py_wn_cell(i + int3(0,0,0), down, salt), c100 = py_wn_cell(i + int3(1,0,0), down, salt);
    float3 c010 = py_wn_cell(i + int3(0,1,0), down, salt), c110 = py_wn_cell(i + int3(1,1,0), down, salt);
    float3 c001 = py_wn_cell(i + int3(0,0,1), down, salt), c101 = py_wn_cell(i + int3(1,0,1), down, salt);
    float3 c011 = py_wn_cell(i + int3(0,1,1), down, salt), c111 = py_wn_cell(i + int3(1,1,1), down, salt);
    float3 x00 = mix(c000, c100, w.x), x10 = mix(c010, c110, w.x);
    float3 x01 = mix(c001, c101, w.x), x11 = mix(c011, c111, w.x);
    return mix(mix(x00, x10, w.y), mix(x01, x11, w.y), w.z);
}

// Bakes divergence-free curl (RGB) + scalar band-limited wavelet noise (A) once at init.
kernel void ae_bake_wavelet(texture3d<half, access::write> dst [[texture(0)]],
                            uint3 i [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint3 tptg [[threads_per_threadgroup]]) {
    threadgroup float3 down[64];
    uint tcount = max(tptg.x * tptg.y * tptg.z, 1u);
    for (uint idx = tid; idx < 64u; idx += tcount) {
        down[idx] = py_wn_down(int3(int(idx & 3u), int((idx >> 2u) & 3u), int(idx >> 4u)), 0x9e3779b9u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any(i >= 64u)) return;
    float3 uvw = (float3(i) + 0.5f) * (1.0f / 64.0f);
    const float e = 1.0f / 64.0f;
    float3 px = py_wn_band(uvw + float3(e, 0, 0), down) - py_wn_band(uvw - float3(e, 0, 0), down);
    float3 py = py_wn_band(uvw + float3(0, e, 0), down) - py_wn_band(uvw - float3(0, e, 0), down);
    float3 pz = py_wn_band(uvw + float3(0, 0, e), down) - py_wn_band(uvw - float3(0, 0, e), down);
    // Variance-matched divergence-free curl and zero-mean ~[-1, 1] scalar for the Kolmogorov cascade.
    float3 curl = float3(py.z - pz.y, pz.x - px.z, px.y - py.x) * 1.55f;
    float sc = py_wn_band(uvw, down).x * 1.35f;
    dst.write(half4(clamp(float4(curl, sc), float4(-2.5f), float4(2.5f))), i);
}

// Local missing-band kinetic energy estimate (Kim et al. 2008, Eq. 5-6) from
// the 3D discrete high-pass velocity residual u - avg6(u) plus shear magnitude.
// Returns (smoothed local velocity xyz, normalized missing-energy amplitude w).
inline float4 py_missing_energy_flow(Grid u0, Grid u1, float3 uv, float ct, float3 h, float3 jet) {
    float3 uc = mix(field(u0, uv).xyz, field(u1, uv).xyz, ct);
    float3 xp = mix(field(u0, uv + float3(h.x, 0, 0)).xyz, field(u1, uv + float3(h.x, 0, 0)).xyz, ct);
    float3 xm = mix(field(u0, uv - float3(h.x, 0, 0)).xyz, field(u1, uv - float3(h.x, 0, 0)).xyz, ct);
    float3 yp = mix(field(u0, uv + float3(0, h.y, 0)).xyz, field(u1, uv + float3(0, h.y, 0)).xyz, ct);
    float3 ym = mix(field(u0, uv - float3(0, h.y, 0)).xyz, field(u1, uv - float3(0, h.y, 0)).xyz, ct);
    float3 zp = mix(field(u0, uv + float3(0, 0, h.z)).xyz, field(u1, uv + float3(0, 0, h.z)).xyz, ct);
    float3 zm = mix(field(u0, uv - float3(0, 0, h.z)).xyz, field(u1, uv - float3(0, 0, h.z)).xyz, ct);
    float3 avg6 = (xp + xm + yp + ym + zp + zm) * (1.0f / 6.0f);
    float3 hp = uc - avg6;
    float3 dx = xp - xm, dy = yp - ym, dz = zp - zm;
    float eBand = 0.5f * dot(hp, hp) + 0.035f * (dot(dx, dx) + dot(dy, dy) + dot(dz, dz));
    float eRef = max(0.06f, 0.14f * dot(jet, jet));
    return float4(0.5f * (uc + avg6), clamp(sqrt(max(eBand, 0.0f) / eRef), 0.0f, 2.2f));
}

inline float py_missing_energy(Grid u0, Grid u1, float3 uv, float ct, float3 h, float3 jet) {
    return py_missing_energy_flow(u0, u1, uv, ct, h, jet).w;
}

// 4-octave advected 3D wavelet curl (xyz) + scalar (w) with per-register Jacobian
// strain fade and stretch-aware Nyquist fade against the 2x refined voxel pitch h2.
// Smoke keeps Kolmogorov weights (2^(-5/6 * k)); flames use a steeper decay and wider
// Nyquist guard so curl displacement wrinkles sheets into silky, non-folding ribbons.
// lowScalar receives only the smooth, well-resolved 1st octave for gentle flame undulation.
inline float4 py_wavelet_eval(texture3d<half, access::sample> wt, float3 xA, float3 xB,
                              float w, float dr2, float baseLam, float h2, float seedO,
                              float flameStretch, float3 jetDir,
                              float2 strainA, float2 strainB, thread float &lowScalar) {
    const float3x3 rot = float3x3(float3(0.80f, 0.60f, 0.0f),
                                  float3(-0.36f, 0.48f, 0.80f),
                                  float3(0.48f, -0.64f, 0.60f));
    const float kwSmoke[4] = { 1.0f, 0.5612f, 0.3150f, 0.1768f };
    const float kwFlame[4] = { 1.0f, 0.52f, 0.24f, 0.09f };
    // Stretch along the jet axis for sinuous licking flame tongues; keep smoke rolls isotropic.
    // Exact identity with (1, invStretch, 1) when jetDir == (0, 1, 0).
    float compress = 1.0f - mix(0.92f, 0.30f, flameStretch);
    float invLam = 1.0f / max(baseLam, 1e-3f);
    // Tile holds 8 smooth cycles, so 1 wave = baseLam * 0.125.
    float3 pA = (xA - jetDir * (dot(xA, jetDir) * compress)) * invLam + seedO;
    float3 pB = (xB - jetDir * (dot(xB, jetDir) * compress)) * invLam + seedO;
    float nyqLo = mix(2.2f, 3.2f, flameStretch);
    float nyqHi = mix(4.6f, 6.4f, flameStretch);
    // strain = (fade in [0, 1], max singular-value stretch >= 1).
    float stMix = mix(0.30f, 0.62f, flameStretch);
    float h2A = h2 * mix(1.0f, min(strainA.y, 3.5f), stMix);
    float h2B = h2 * mix(1.0f, min(strainB.y, 3.5f), stMix);
    // Prefer the fresher, less-strained rest register mid-cycle; stays 0 at w=0 and 1 at w=1.
    float wS = (w * strainA.x) / max(w * strainA.x + (1.0f - w) * strainB.x, 1e-4f);
    float4 acc = float4(0.0f);
    lowScalar = 0.0f;
    float wave = baseLam * 0.125f;
    for (int k = 0; k < 4; ++k) {
        float nA = smoothstep(nyqLo * h2A, nyqHi * h2A, wave) * strainA.x;
        float nB = smoothstep(nyqLo * h2B, nyqHi * h2B, wave) * strainB.x;
        if (max(nA, nB) > 0.005f) {
            float4 sA = (nA > 0.005f) ? float4(wt.sample(py_wrap, pA, level(0.0f))) * nA : float4(0.0f);
            float4 sB = (nB > 0.005f) ? float4(wt.sample(py_wrap, pB, level(0.0f))) * nB : float4(0.0f);
            float corr = exp(-2.8f * dr2 / max(wave * wave, 1e-10f));
            float vp = rsqrt(max(wS * wS + (1.0f - wS) * (1.0f - wS) + 2.0f * wS * (1.0f - wS) * corr, 0.25f));
            float4 m = mix(sB, sA, wS) * vp;
            acc += m * mix(kwSmoke[k], kwFlame[k], flameStretch);
            if (k == 0) {
                lowScalar = m.w * smoothstep(6.0f * h2, 10.0f * h2, wave);
            }
        }
        pA = (rot * pA) * 2.03f + 0.173f;
        pB = (rot * pB) * 2.03f + 0.173f;
        wave *= 0.4926f;
    }
    return acc;
}

// --- 5. 5 nm CIE 1931 2-deg Planckian + Hottel-Broughton Soot LUT ---
// Precomputed in double precision over 380..780 nm (5 nm trapezoidal rule,
// CODATA 2018 c2 = 14387.768775 um*K) using Wyman, Sloan & Shirley (2013)
// CIE 1931 2-deg CMFs and Hottel & Broughton (1932) visible luminous-soot
// emissivity (0.55 / lambda_um)^1.39, converted to linear Rec.709 (D65) with
// luminance-preserving desaturation toward (Y, Y, Y) (no negative-channel clip).
// Uniform in reciprocal temperature 1/T from 600 K (0) to 8000 K (63) so
// log2(Y) is nearly affine (Wien's law); stores (r/Y, g/Y, b/Y, log2(Y)).
constant float4 py_planck_lut[64] = {
    float4(4.69470f, 0.00000f, 0.02641f, -49.4383f), float4(4.69478f, 0.00000f, 0.02618f, -48.6493f),
    float4(4.69508f, 0.00000f, 0.02528f, -47.8587f), float4(4.69563f, 0.00000f, 0.02369f, -47.0668f),
    float4(4.69641f, 0.00000f, 0.02139f, -46.2734f), float4(4.69743f, 0.00000f, 0.01837f, -45.4785f),
    float4(4.69871f, 0.00000f, 0.01460f, -44.6822f), float4(4.70025f, 0.00000f, 0.01006f, -43.8843f),
    float4(4.70206f, 0.00000f, 0.00473f, -43.0849f), float4(4.69886f, 0.00143f, 0.00000f, -42.2840f),
    float4(4.67547f, 0.00838f, 0.00000f, -41.4815f), float4(4.64946f, 0.01611f, 0.00000f, -40.6774f),
    float4(4.62085f, 0.02462f, 0.00000f, -39.8718f), float4(4.58962f, 0.03390f, 0.00000f, -39.0645f),
    float4(4.55578f, 0.04396f, 0.00000f, -38.2555f), float4(4.51933f, 0.05480f, 0.00000f, -37.4449f),
    float4(4.48030f, 0.06640f, 0.00000f, -36.6327f), float4(4.43869f, 0.07877f, 0.00000f, -35.8187f),
    float4(4.39454f, 0.09189f, 0.00000f, -35.0030f), float4(4.34788f, 0.10576f, 0.00000f, -34.1855f),
    float4(4.29874f, 0.12037f, 0.00000f, -33.3662f), float4(4.24716f, 0.13570f, 0.00000f, -32.5452f),
    float4(4.19321f, 0.15174f, 0.00000f, -31.7223f), float4(4.13693f, 0.16847f, 0.00000f, -30.8976f),
    float4(4.07838f, 0.18587f, 0.00000f, -30.0710f), float4(4.01765f, 0.20392f, 0.00000f, -29.2425f),
    float4(3.95482f, 0.22260f, 0.00000f, -28.4120f), float4(3.88996f, 0.24188f, 0.00000f, -27.5796f),
    float4(3.82318f, 0.26173f, 0.00000f, -26.7452f), float4(3.75458f, 0.28213f, 0.00000f, -25.9088f),
    float4(3.68427f, 0.30303f, 0.00000f, -25.0704f), float4(3.61237f, 0.32440f, 0.00000f, -24.2299f),
    float4(3.53901f, 0.34621f, 0.00000f, -23.3872f), float4(3.46433f, 0.36840f, 0.00000f, -22.5425f),
    float4(3.38847f, 0.39095f, 0.00000f, -21.6956f), float4(3.31159f, 0.41381f, 0.00000f, -20.8464f),
    float4(3.23385f, 0.43692f, 0.00000f, -19.9951f), float4(3.15540f, 0.46024f, 0.00000f, -19.1415f),
    float4(3.07644f, 0.48371f, 0.00000f, -18.2856f), float4(2.99713f, 0.50728f, 0.00000f, -17.4273f),
    float4(2.91767f, 0.53091f, 0.00000f, -16.5667f), float4(2.83824f, 0.55452f, 0.00000f, -15.7037f),
    float4(2.75905f, 0.57806f, 0.00000f, -14.8383f), float4(2.68028f, 0.60147f, 0.00000f, -13.9704f),
    float4(2.60215f, 0.62470f, 0.00000f, -13.1000f), float4(2.51535f, 0.64987f, 0.00624f, -12.2270f),
    float4(2.41006f, 0.67911f, 0.02661f, -11.3515f), float4(2.30429f, 0.70814f, 0.05047f, -10.4734f),
    float4(2.19822f, 0.73686f, 0.07837f, -9.5926f), float4(2.09204f, 0.76513f, 0.11091f, -8.7091f),
    float4(1.98598f, 0.79284f, 0.14882f, -7.8228f), float4(1.88025f, 0.81981f, 0.19292f, -6.9338f),
    float4(1.77510f, 0.84590f, 0.24414f, -6.0420f), float4(1.67079f, 0.87091f, 0.30354f, -5.1472f),
    float4(1.56761f, 0.89463f, 0.37234f, -4.2494f), float4(1.46590f, 0.91684f, 0.45191f, -3.3487f),
    float4(1.36600f, 0.93726f, 0.54379f, -2.4447f), float4(1.26834f, 0.95560f, 0.64967f, -1.5373f),
    float4(1.17340f, 0.97153f, 0.77143f, -0.6263f), float4(1.08176f, 0.98468f, 0.91104f, 0.2889f),
    float4(0.99408f, 0.99465f, 1.07045f, 1.2092f), float4(0.91118f, 1.00103f, 1.25137f, 2.1362f),
    float4(0.83397f, 1.00343f, 1.45490f, 3.0732f), float4(0.76349f, 1.00158f, 1.68079f, 4.0262f)
};

inline float4 py_planck_sample(float kelvin) {
    const float invLo = 1.0f / 600.0f;
    const float invSpan = 63.0f / (1.0f / 600.0f - 1.0f / 8000.0f);
    float K = clamp(kelvin, 600.0f, 8000.0f);
    float u = clamp((invLo - 1.0f / K) * invSpan, 0.0f, 63.0f);
    uint i0 = min(uint(u), 62u);
    return mix(py_planck_lut[i0], py_planck_lut[i0 + 1u], u - float(i0));
}

inline float3 py_planck_raw(float kelvin) {
    float4 p = py_planck_sample(kelvin);
    return p.xyz * exp2(p.w);
}

// Unit-luminance Hottel-Broughton Planckian chromaticity scaled by (Y / Y_ref)^0.88
// so cool 1100-1450 K tips drop cleanly into deep crimson -> dark soot while hot
// 2000-2400 K cores roll naturally to incandescent white-gold under AgX / agx_ocio.
inline float3 py_planck_flame(float kelvin, float log2YRef, float sootAlpha = 0.0f) {
    float4 p = py_planck_sample(kelvin);
    float dLog = min(p.w - log2YRef, 2.0f);
    if (dLog < -28.0f) return float3(0.0f);
    float3 rgb = p.xyz;
    if (sootAlpha > 0.0f) {
        // py_planck_lut already bakes Hottel-Broughton (0.55 / lambda_um)^1.39;
        // tilt by the delta exponent at Rec.709 dominant wavelengths (nm) and
        // renormalize Rec.709 luminance around the 555 nm photopic peak.
        float dAlpha = sootAlpha - 1.39f;
        const float3 kRatio = float3(555.0f / 611.4f, 555.0f / 549.1f, 555.0f / 464.2f);
        rgb *= powr(kRatio, float3(dAlpha));
        float y = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
        if (y > 1e-6f) rgb *= (1.0f / y);
    }
    return rgb * exp2(dLog * 0.88f);
}

// Multiplicative emission-ramp gain for normalized intensity x in [0, 1].
// Equals 1.0 continuously as (toe, ceil, gamma) -> (0, 1, 1) and 0.0 for x <= toe.
inline float py_emit_gain(float x, float toe, float hi, float gamma) {
    if (x <= toe || x <= 1e-5f) return 0.0f;
    float u = saturate((x - toe) / max(hi - toe, 1e-4f));
    if (gamma != 1.0f) u = powr(u, gamma);
    return u / x;
}

// Thin stoichiometric flame sheet (Nguyen et al. 2002; Pegoraro & Parker 2006),
// Kirchhoff-coupled nascent soot absorption/emission (sigma_a * B(T)), and
// opt-in lean-base CH* (431.4 nm) + C2* Swan (473.7, 516.5 nm) chemiluminescence.
inline float4 py_combustion_emit(constant FireBox &s, float4 gasW, float heat, float rho,
                                 float wScalar, float turb, float chemi, float hNorm) {
    float peakK = (s.solver.w >= 1200.0f) ? clamp(s.solver.w, 1200.0f, 8000.0f) : 3400.0f;
    float log2YRef = py_planck_sample(peakK).w;
    float vapor = gasW.x;
    float fuel = gasW.z;
    float o2def = gasW.w;
    // wScalar is strictly the smooth, low-frequency 1st wavelet octave; scale by turb so
    // turbulence == 0 stays laminar, and use it only for gentle ribbon-brightness undulation
    // (never additive shifts into Z/fuel/heat thresholds, which shred flame edges into specks).
    float ws = clamp(wScalar, -1.0f, 1.0f) * turb;

    // Smooth curl-warped mixture fraction Z (0 = ambient oxidizer, 1 = rich fuel stream)
    // and continuous Gaussian reaction sheet around the stoichiometric surface Z_st.
    float Z = saturate(0.56f * vapor + 0.32f * o2def + 0.50f * fuel);
    const float zSt = 0.44f;
    float dz = Z - zSt;
    float sheetEnv = exp(-56.0f * dz * dz);
    float activeFuel = smoothstep(0.08f, 0.27f, fuel);
    float ignited = smoothstep(0.42f, 0.72f, heat);
    float sheet = sheetEnv * activeFuel * ignited;

    // Thin luminous soot mantle just on the fuel-rich side of Z_st + compact incandescent core.
    float dzRich = Z - 0.58f;
    float mantle = exp(-34.0f * dzRich * dzRich) * activeFuel * smoothstep(0.56f, 0.96f, heat);
    float core = smoothstep(0.40f, 0.84f, fuel) * smoothstep(0.72f, 1.32f, heat);

    // Smooth exponential soot-inception delay at the lean fresh-fuel base when chemiluminescence is on
    // (no hard horizontal cutoff; outer lean rim rises gracefully around the emerging amber core).
    float lowSoot = exp(-1.25f * rho);
    float hPos = max(hNorm, 0.0f);
    float baseCup = exp(-hPos * (5.2f + 2.8f * Z));
    float sootDelay = (chemi > 0.0f) ? (1.0f - 0.92f * saturate(chemi) * baseCup * lowSoot) : 1.0f;

    // Kirchhoff-coupled nascent soot absorption: emission and added extinction share sigma_a.
    float sootScale = max(0.28f * s.chemistry.y, 0.25f);
    float nascent = (0.30f + 0.70f * saturate(rho * 1.15f + 0.35f * fuel)) * sootDelay;
    float ribbonMod = 1.0f + 0.22f * ws;
    float coreW = s.ext.look4.z;
    float coreEmit = (coreW == 1.0f) ? core : (core * coreW);
    float flameAbs = (sheet * 1.65f + mantle * 0.68f + coreEmit * 2.55f) * nascent * ribbonMod;
    float extraSig = flameAbs * (0.24f * sootScale);
    float kirchhoff = extraSig / (0.24f * (0.35f + 0.65f * sootScale));

    // Glowing hot-soot transition right above peeling flame tips (deep amber -> crimson -> dark soot).
    float sootAbs = saturate(rho * 0.80f) * (1.0f - 0.60f * core) * sootDelay;
    float emberSoot = sootAbs * smoothstep(0.66f, 1.14f, heat) * (0.82f + 0.14f * ws);

    // Core reaches full peakK without requiring sheetEnv == 1; cool detached puffs stay crimson/dark.
    float hSat = saturate(heat * 0.68f);
    float tFlame = saturate(0.04f + 0.46f * hSat + 0.28f * saturate(fuel * 1.15f)
                            + 0.30f * core + 0.18f * sheetEnv * hSat + 0.04f * ws);
    float tCurve = tFlame * tFlame * (1.30f - 0.30f * tFlame);
    float tSoot = saturate((heat - 0.58f) * 1.25f);
    float emitToe = s.ext.look2.w, emitCeil = s.ext.look3.x, emitGamma = s.ext.look3.y;
    if (emitToe != 0.0f || emitCeil != 1.0f || emitGamma != 1.0f) {
        // Remap in the normalized [1150 K, peakK] curve coordinate so emit_toe in
        // 0.25..0.40 cleanly trims the cool 1150-1500 K outer sheath while keeping the core.
        kirchhoff *= py_emit_gain(tCurve, emitToe, emitCeil, emitGamma);
        emberSoot *= py_emit_gain(min(tSoot, tCurve), emitToe, emitCeil, emitGamma);
    }
    float kFlame = mix(1150.0f, peakK, tCurve);
    float kSoot = mix(1000.0f, min(1580.0f, peakK), tSoot);
    float sootAlpha = s.ext.look4.w;
    float3 em = s.power.xyz * (py_planck_flame(kFlame, log2YRef, sootAlpha) * (kirchhoff * 5.2f)
                             + py_planck_flame(kSoot, log2YRef, sootAlpha) * (emberSoot * 0.55f));
    float sootMask = s.ext.look3.z;
    if (sootMask > 0.0f) {
        // Density-based emissive masking: thick cooler soot pockets quench
        // overlapping emission while thin or hottest core crevices stay bright.
        // Soft-saturate pre-remap rho (solver clamps at 6) so high soot_yield keeps hot cores lit.
        float rhoP = max(rho, 0.0f);
        float rhoN = rhoP / (1.0f + rhoP);
        float occ = exp(-3.2f * rhoN * (1.0f - 0.55f * core));
        em *= mix(1.0f, occ, sootMask);
    }

    if (chemi > 0.0f) {
        // 1 nm CIE 1931 2-deg -> linear Rec.709 (luminance-preserving gamut compression):
        // lean CH* 431.4 nm (1.0) + C2* Swan 473.7 nm (0.35..0.50) + 516.5 nm (0.12..0.25).
        const float3 chLean = float3(0.0f, 0.0217f, 1.0f);
        const float3 chSwan = float3(0.0f, 0.1741f, 1.0f);
        float lean = 1.0f - smoothstep(0.28f, 0.82f, o2def);
        float fresh = smoothstep(0.01f, 0.22f, vapor + 0.65f * fuel);
        float dzLean = Z - 0.28f;
        float rim = exp(-22.0f * dzLean * dzLean) + 0.30f * sheetEnv;
        // Taper smoothly upward, lingering slightly higher along the thin lean outer rim.
        float hEff = max(hNorm - 0.04f, 0.0f) * (3.6f + 2.6f * Z);
        float baseMask = exp(-hEff * hEff * 0.95f - hEff * 0.65f);
        float blueZone = fresh * lean * lowSoot * rim * baseMask * smoothstep(0.08f, 0.34f, heat);
        float3 chemiRgb = mix(chLean, chSwan, saturate(Z * 2.2f));
        em += s.power.xyz * chemiRgb * (chemi * blueZone * 2.2f);
    }
    return float4(em, extraSig);
}
