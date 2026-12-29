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
    // Pure incompressible shear keeps det(J) == 1 while ||J||_F grows unboundedly;
    // fade covector stretching smoothly under strong shear (e.g. fast jets near solids).
    float jf2 = dot(J[0], J[0]) + dot(J[1], J[1]) + dot(J[2], J[2]);
    float4 sf = field(sF, uvS);
    float3 up = transpose(J) * sf.xyz;
    float ok = (det > 0.28f && det < 3.5f && isfinite(jf2) && !rst)
        ? (0.82f * (1.0f - smoothstep(6.0f, 14.0f, jf2))) : 0.0f;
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
    rA = select(float3(0.0f), clamp(rA, float3(-32768.0f), float3(32768.0f)), isfinite(rA));
    rB = select(float3(0.0f), clamp(rB, float3(-32768.0f), float3(32768.0f)), isfinite(rB));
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
    // Clamp both flow (velocity + temperature) and gas to the 8-corner donor extrema
    // so CFL substepping cannot compound a per-step speed multiplier or inject a
    // spurious velocity floor into quiescent/macro-scale flows.
    if (!all(isfinite(uFM))) uFM = uStd;
    if (!all(isfinite(qFM))) qFM = qStd;
    if (!outDom) {
        uFM = limited(wind, uFM, dc, float3(d));
        uFM.w = max(0.0f, uFM.w);
        qFM = max(float4(0.0f), limited(gas, qFM, dc, float3(d)));
    }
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
    float3 donor = pos - k * vm;
    bool outDom = (ml.meta.x > 0.5f) && (any(donor < 0.0f) || any(donor > 1.0f));
    float3 dc = clamp(donor, 0.0f, 1.0f);
    uint tick = uint(round(s.clock.x / s.grid.w)) % 24u;
    float4 dq = voxel(postQ, i) - voxel(advQ, i);
    float4 du = voxel(postU, i) - voxel(advU, i);
    bool rstA = outDom || (tick == 0u);
    bool rstB = outDom || (tick == 12u);
    outDA.write(half4((rstA ? float4(0.0f) : field(inDA, dc)) + dq), i);
    outDB.write(half4((rstB ? float4(0.0f) : field(inDB, dc)) + dq), i);
    outFA.write(half4((rstA ? float4(0.0f) : field(inFA, dc)) + du), i);
    outFB.write(half4((rstB ? float4(0.0f) : field(inFB, dc)) + du), i);
}

// Guard RGBA16F rest-map displacements only against non-finite values and fp16 overflow.
inline float3 ae_safe_rest(float3 r, float lim) {
    return select(float3(0.0f), clamp(r, float3(-lim), float3(lim)), isfinite(r));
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
    float R = max(s.tip.w, 4.0f * (s.span.y / s.grid.y));
    float rLim = min(2048.0f * R, 32768.0f);
    float3 rA = outDom ? float3(0.0f) : ((tick == 0u) ? trace : trace + field(fromA, dc).xyz);
    float3 rB = outDom ? float3(0.0f) : ((tick == 72u) ? trace : trace + field(fromB, dc).xyz);
    toA.write(half4(float4(ae_safe_rest(rA, rLim), 0.0f)), i);
    toB.write(half4(float4(ae_safe_rest(rB, rLim), 0.0f)), i);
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
        // Scale-invariant frequency tied to emitter diameter (floored by 2 voxels for macro plumes).
        float3 cellH = s.span.xyz / s.grid.xyz;
        float hMax = max(cellH.x, max(cellH.y, cellH.z));
        float invR = 1.0f / max(s.tip.w * 2.0f, max(2.0f * hMax, 1e-4f));
        uint seed = uint(s.chemistry.w);
        float3 seedOff = float3(fire_rand(seed ^ 0x9e3779b9u),
                                fire_rand(seed ^ 0x85ebca6bu),
                                fire_rand(seed ^ 0xc2b2ae35u)) * 64.0f;
        float3 p = pos * (invR * 1.45f) + float3(0.0f, -s.clock.x * 0.65f, 0.0f) + seedOff;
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
inline float4 ae_sim_bspline4(Grid tex, float3 uv) {
    float3 d = float3(tex.get_width(), tex.get_height(), tex.get_depth()), p = uv * d - 0.5f, f = fract(p), f2 = f * f, f3 = f2 * f,
        o = 1.0f - f;
    float3 w0 = o*o*o/6.0f, w1 = (4.0f + 3.0f*f3 - 6.0f*f2)/6.0f, w2 = (1.0f + 3.0f*(f + f2 - f3))/6.0f, w3 = f3/6.0f;
    float3 s0 = w0 + w1, s1 = w2 + w3, t0 = (floor(p) - 0.5f + w1/s0) / d, t1 = (floor(p) + 1.5f + w3/s1) / d;
    float4 c00 = mix(field(tex, float3(t0.x,t0.y,t0.z)), field(tex, float3(t1.x,t0.y,t0.z)), s1.x);
    float4 c10 = mix(field(tex, float3(t0.x,t1.y,t0.z)), field(tex, float3(t1.x,t1.y,t0.z)), s1.x);
    float4 c01 = mix(field(tex, float3(t0.x,t0.y,t1.z)), field(tex, float3(t1.x,t0.y,t1.z)), s1.x);
    float4 c11 = mix(field(tex, float3(t0.x,t1.y,t1.z)), field(tex, float3(t1.x,t1.y,t1.z)), s1.x);
    return mix(mix(c00, c10, s1.y), mix(c01, c11, s1.y), s1.z);
}
inline float ae_bspline_y(Grid tex, float3 uv) { return ae_sim_bspline4(tex, uv).y; }
inline float ae_qy(Grid q0, Grid q1, float3 uv, float t) { return mix(ae_bspline_y(q0, uv), ae_bspline_y(q1, uv), t); }

// Returns (strain fade in [0, 1], Gershgorin upper bound on max singular value >= 1).
inline float2 ae_strain_info(Grid rTex, float3 uv, float3 h, float3 span) {
    float3 dx = (field(rTex, uv + float3(h.x,0,0)).xyz - field(rTex, uv - float3(h.x,0,0)).xyz) / (2.0f * h.x * span.x);
    float3 dy = (field(rTex, uv + float3(0,h.y,0)).xyz - field(rTex, uv - float3(0,h.y,0)).xyz) / (2.0f * h.y * span.y);
    float3 dz = (field(rTex, uv + float3(0,0,h.z)).xyz - field(rTex, uv - float3(0,0,h.z)).xyz) / (2.0f * h.z * span.z);
    float3x3 J = float3x3(float3(1,0,0) + dx, float3(0,1,0) + dy, float3(0,0,1) + dz);
    float3x3 G = transpose(J) * J;
    float3 b = abs(G[0]) + abs(G[1]) + abs(G[2]);
    float bMax = max(b.x, max(b.y, b.z));
    G[0][0] -= 1.0f;
    G[1][1] -= 1.0f;
    G[2][2] -= 1.0f;
    float f2 = dot(G[0], G[0]) + dot(G[1], G[1]) + dot(G[2], G[2]);
    if (!isfinite(f2) || !isfinite(bMax)) return float2(0.0f, 64.0f);
    // Fade heavily stretched/sheared rest-map regions smoothly so billows and ribbons do not streak.
    float fade = mix(0.25f, 1.0f, 1.0f - smoothstep(2.5f, 16.0f, sqrt(max(f2, 0.0f))));
    return float2(fade, sqrt(clamp(bMax, 1.0f, 64.0f)));
}
inline float ae_strain_fade(Grid rTex, float3 uv, float3 h, float3 span) { return ae_strain_info(rTex, uv, h, span).x; }
inline float ae_yz_max(Grid q0, Grid q1, float3 uv) {
    float4 a = field(q0, uv), b = field(q1, uv);
    return max(a.y + a.z, b.y + b.z);
}
// Correlation-aware variance-preserving gain for same-offset dual rest-map Worley blending:
// 1.0 when dr=0 (slow billows, zero oscillation), rsqrt(w^2+(1-w)^2) once separated by >=1 cell.
inline float ae_vp_gain(float dr2, float cell, float w) {
    float corr = exp(-2.8f * dr2 / max(cell * cell, 1e-10f));
    return rsqrt(max(w * w + (1.0f - w) * (1.0f - w) + 2.0f * w * (1.0f - w) * corr, 0.25f));
}

// Capture exactly the rest maps used at this shutter endpoint. The largest absolute
// row sum of J^T J bounds squared stretch for the ray's texture footprint.
inline float3 ae36_u(Grid l, Grid r, uint3 i, float t, float R) {
    return ae_safe_rest(mix(voxel(l,i).xyz, voxel(r,i).xyz, t), min(2048.f*R, 32768.f));
}
inline half4 ae36_pack(Grid l, Grid r, uint3 i, uint3 last, float t, float R, float3 h) {
    float3 u = ae36_u(l,r,i,t,R);
    float3 x = (ae36_u(l,r,min(last,i+uint3(1,0,0)),t,R)-u)/h.x + float3(1,0,0);
    float3 y = (ae36_u(l,r,min(last,i+uint3(0,1,0)),t,R)-u)/h.y + float3(0,1,0);
    float3 z = (ae36_u(l,r,min(last,i+uint3(0,0,1)),t,R)-u)/h.z + float3(0,0,1);
    float3x3 J = float3x3(x,y,z), G = transpose(J)*J;
    float3 b = abs(G[0])+abs(G[1])+abs(G[2]);
    float bMax = max(b.x,max(b.y,b.z));
    float stretch = isfinite(bMax) ? sqrt(clamp(bMax, 1.f, 4096.f)) : 64.f;
    return half4(half3(u),half(stretch));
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
inline float ae36_qy_lin(Grid q0, Grid q1, Grid qMix, float3 uv, float t, bool useMix) {
    return useMix ? field(qMix,uv).y : mix(field(q0,uv).y, field(q1,uv).y, t);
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
    float turbGate = smoothstep(0.0f, 0.25f, s.jet.w);
    bool runWave = doWave && turbGate > 0.0f;
    if (gas.y + gas.z < 0.0001f) {
        if (!doCauli && !runWave) { image.write(half4(0), dst); return; }
        float3 pu = min(0.55f * R * max(min(detailK, 1.9f), runWave ? 0.9f : 0.0f), s.span.y * 0.14f) / s.span.xyz;
        float nb = max(max(ae_yz_max(q0, q1, uv + float3(pu.x,0,0)), ae_yz_max(q0, q1, uv - float3(pu.x,0,0))),
                       max(max(ae_yz_max(q0, q1, uv + float3(0,pu.y,0)), ae_yz_max(q0, q1, uv - float3(0,pu.y,0))),
                           max(ae_yz_max(q0, q1, uv + float3(0,0,pu.z)), ae_yz_max(q0, q1, uv - float3(0,0,pu.z)))));
        if (nb < 0.00015f) { image.write(half4(0), dst); return; }
    }

    bool steamOnly = (mFlags & 32u) != 0u;
    float rho = gas.y, rhoFlame = gas.y, fuel = gas.z, wScalar = 0.0f, wLowScalar = 0.0f, wk = 0.0f;
    float heat = mix(field(u0, uv).w, field(u1, uv).w, s.clock.y);
    float4 gasW = gas;
    float3 uvShift = float3(0.0f);
    float crease = 1.0f;
    float jetLen = length(s.jet.xyz);
    float3 jetDir = (jetLen > 1e-5f) ? (s.jet.xyz / jetLen) : float3(0.0f, 1.0f, 0.0f);
    float3 h2v = s.span.xyz / float3(fd);
    float h2 = max(h2v.x, max(h2v.y, h2v.z));
    float3 pW = s.lo.xyz + uv * s.span.xyz;
    float seedO = float(uint(s.chemistry.w) % 257u) * 0.137f;
    // Share dual rest-map lookup and Jacobian strain info between wavelet and Worley passes.
    float w = 0.0f, dr2 = 0.0f;
    float3 rA = float3(0.0f), rB = float3(0.0f);
    float2 strainA = float2(1.0f), strainB = float2(1.0f);
    if (runWave || doCauli) {
        uint per = ((mFlags & 4u) != 0u) ? 144u : 24u;
        uint halfPer = per >> 1u;
        float phase = s.clock.x / s.grid.w;
        uint step = uint(max(0.0f, round(phase - s.clock.y + 1.0f))) % per;
        w = 0.5f - 0.5f * cos(phase * (6.28318530718f / float(per)));
        float rLim = min(2048.0f * R, 32768.0f);
        rA = ae_safe_rest(mix(field(a0, uv).xyz, field(a1, uv).xyz, (step == 0u) ? 0.0f : s.clock.y), rLim);
        rB = ae_safe_rest(mix(field(b0, uv).xyz, field(b1, uv).xyz, (step == halfPer) ? 0.0f : s.clock.y), rLim);
        float3 dr = rA - rB;
        dr2 = dot(dr, dr);
        strainA = ae_strain_info((step == 0u) ? a0 : a1, uv, h, s.span.xyz);
        strainB = ae_strain_info((step == halfPer) ? b0 : b1, uv, h, s.span.xyz);
    }
    if (runWave) {
        float4 me = py_missing_energy_flow(u0, u1, uv, s.clock.y, h, s.jet.xyz);
        float3 uAvg = me.xyz;
        float eAmp = me.w;
        // Keep flow-aligned elongation active across the entire flame, including the tapering rim.
        float flameMask = steamOnly ? 0.0f : (doComb
            ? saturate(max(smoothstep(0.005f, 0.14f, fuel), smoothstep(0.28f, 0.72f, heat)))
            : saturate(fuel * 2.5f));
        wk = (detailK > 0.01f ? min(detailK, 2.0f) : 1.0f) * (0.45f + 0.55f * s.jet.w) * turbGate;
        float wLow = 0.0f;
        // Center rest coordinates on the emitter so anisotropic flame stretch never shifts phase at large world offsets.
        float3 pRel = pW - s.tip.xyz;
        float waveBase = max((doComb ? 0.90f : 1.15f) * R, 8.0f * h2) * 8.0f;
        float4 wt = py_wavelet_eval(wavelet, pRel + rA, pRel + rB, w, dr2,
            waveBase, h2, seedO, flameMask, jetDir, strainA, strainB, wLow);
        float uLen = length(uAvg);
        float uRef = max(0.25f * jetLen, 0.05f);
        float3 flowDir = jetDir;
        if (uLen > 1e-4f && isfinite(uLen)) {
            // Elongation is an undirected axis; align into jetDir's hemisphere so opposing eddies never cancel to zero.
            float3 uDir = uAvg / uLen;
            if (dot(uDir, jetDir) < 0.0f) uDir = -uDir;
            float3 fm = mix(jetDir, uDir, smoothstep(0.15f * uRef, uRef, uLen));
            float fmLen = length(fm);
            if (fmLen > 1e-4f) flowDir = fm / fmLen;
        }
        float3 curlD = wt.xyz + flowDir * (dot(wt.xyz, flowDir) * (0.72f * flameMask));
        // Softly cap displacement so high curl_detail wrinkles ribbons instead of tearing them into dots.
        float eEff = mix(min(eAmp, 1.45f), 0.34f + 0.78f * min(eAmp, 1.30f), flameMask);
        float3 dispW = curlD * (mix(0.13f, 0.16f, flameMask) * R * min(wk, mix(2.0f, 1.85f, flameMask)) * eEff);
        float dLen = length(dispW);
        float dCap = mix(0.32f, 0.30f, flameMask) * R;
        if (dLen > 1e-6f) dispW *= dCap / (dCap + dLen);
        uvShift = dispW / s.span.xyz;
        float3 uvW = clamp(uv - uvShift, 0.0f, 1.0f);
        if (doComb) {
            // Sample gas and heat together with C2 cubic B-spline so flame sheets stay silky and locked.
            gasW = mix(ae_sim_bspline4(q0, uvW), ae_sim_bspline4(q1, uvW), s.clock.y);
            heat = mix(ae_sim_bspline4(u0, uvW).w, ae_sim_bspline4(u1, uvW).w, s.clock.y);
            rhoFlame = max(0.0f, gasW.y);
        } else {
            gasW = mix(field(q0, uvW), field(q1, uvW), s.clock.y);
            heat = mix(heat, mix(field(u0, uvW).w, field(u1, uvW).w, s.clock.y), 0.85f);
            rhoFlame = max(0.0f, mix(rho, gasW.y, 0.85f));
        }
        wScalar = wt.w * min(eAmp, 1.4f);
        wLowScalar = wLow * min(eAmp, 1.2f);
        rho = rhoFlame;
        fuel = gasW.z;
    }
    // Keep cellular Worley carving and high-frequency scalar breakup strictly on cool smoke/soot/steam;
    // gate off both active fuel and glowing-hot soot so flame rims never get dusty holes.
    float heatGate = doComb ? (1.0f - smoothstep(0.58f, 0.92f, heat)) : 1.0f;
    float smokeGate = steamOnly ? 1.0f : ((1.0f - smoothstep(0.05f, 0.35f, fuel)) * heatGate);
    if (runWave && smokeGate > 0.001f) {
        float rhoMod = max(0.0f, rhoFlame * clamp(1.0f + 0.34f * wk * wScalar, 0.25f, 1.85f));
        rho = mix(rhoFlame, rhoMod, smokeGate);
    }
    if (doCauli && smokeGate > 0.001f) {
        float rhoBase = rho;
        float sfA = strainA.x, sfB = strainB.x;
        // Prefer the fresher, less-strained rest register mid-cycle; stays 0 at w=0 and 1 at w=1.
        float wS = (w * sfA) / max(w * sfA + (1.0f - w) * sfB, 1e-4f);
        // Keep sheared 144-tick smoke from flattening to a smooth 0.25 blob when both registers strain.
        float sfAw = (sfA > 0.0f) ? mix(0.54f, 1.0f, saturate((sfA - 0.25f) * (1.0f / 0.75f))) : 0.0f;
        float sfBw = (sfB > 0.0f) ? mix(0.54f, 1.0f, saturate((sfB - 0.25f) * (1.0f / 0.75f))) : 0.0f;
        float sfAf = (sfA > 0.0f) ? mix(0.42f, 1.0f, saturate((sfA - 0.25f) * (1.0f / 0.75f))) : 0.0f;
        float sfBf = (sfB > 0.0f) ? mix(0.42f, 1.0f, saturate((sfB - 0.25f) * (1.0f / 0.75f))) : 0.0f;
        // The 64^3 Worley LUT holds 8^3 cells (1 cell = lam * 0.125); cascade cleanly to Nyquist.
        float cell0 = 1.45f * R, cell1 = 0.58f * R, cell2 = 0.26f * R, cell3 = 0.12f * R;
        float nyq0 = smoothstep(2.0f * h2, 3.4f * h2, cell0);
        float nyq1 = smoothstep(2.0f * h2, 3.4f * h2, cell1);
        float nyq2 = smoothstep(2.0f * h2, 3.4f * h2, cell2);
        float nyq3 = smoothstep(2.0f * h2, 3.4f * h2, cell3);
        // Temper bare macro F1 domes when daughter octave 1 is unresolved (no naked smooth balls).
        float b0Keep = mix(0.32f, 1.0f, nyq1);
        float lam0 = max(cell0, 2.0f * h2) * 8.0f;
        float lam1 = max(cell1, 2.0f * h2) * 8.0f;
        float lam2 = max(cell2, 2.0f * h2) * 8.0f;
        float vp0 = ae_vp_gain(dr2, lam0 * 0.125f, wS);
        float vp1 = ae_vp_gain(dr2, lam1 * 0.125f, wS);
        float vp2 = ae_vp_gain(dr2, lam2 * 0.125f, wS);
        // Center smoothstep(F1) around its exact LUT mean (0.5949) before vpGain so cloud volume never breathes.
        // Shared Worley offsets across A/B: slow/outer billows advect locked in place without cross-fade morphing.
        const float ae_ss_mean = 0.5949f;
        const float ae_bias = 0.55f - ae_ss_mean;
        float3 xA = pW + rA, xB = pW + rB;
        // Domain-warp each rest register with smooth, advected, zero-mean, strain-faded turbulence
        // so Worley lobes read as churning organic pyroclastic billows instead of stacked spheres.
        float warpWave = max(1.15f * R, 5.5f * h2);
        float warpAmp = 0.22f * R * saturate(detailK * 0.65f) * smoothstep(3.0f * h2, 6.0f * h2, warpWave);
        if (warpAmp > 1e-6f) {
            float warpLam = warpWave * 8.0f;
            float3 wA, wB;
            if (!is_null_texture(wavelet)) {
                wA = float3(wavelet.sample(ae_wrap, xA / warpLam + seedO + 0.37f, level(0.0f)).xyz);
                wB = float3(wavelet.sample(ae_wrap, xB / warpLam + seedO + 0.37f, level(0.0f)).xyz);
            } else {
                float3 qA = xA / warpLam + seedO, qB = xB / warpLam + seedO;
                wA = float3(ae_ss_mean - smoothstep(0.04f, 0.88f, worley.sample(ae_wrap, qA + 0.37f).r),
                            ae_ss_mean - smoothstep(0.04f, 0.88f, worley.sample(ae_wrap, qA + float3(0.61f, 0.13f, 0.79f)).r),
                            ae_ss_mean - smoothstep(0.04f, 0.88f, worley.sample(ae_wrap, qA + float3(0.23f, 0.83f, 0.41f)).r)) * 2.2f;
                wB = float3(ae_ss_mean - smoothstep(0.04f, 0.88f, worley.sample(ae_wrap, qB + 0.37f).r),
                            ae_ss_mean - smoothstep(0.04f, 0.88f, worley.sample(ae_wrap, qB + float3(0.61f, 0.13f, 0.79f)).r),
                            ae_ss_mean - smoothstep(0.04f, 0.88f, worley.sample(ae_wrap, qB + float3(0.23f, 0.83f, 0.41f)).r)) * 2.2f;
            }
            xA += wA * (warpAmp * sfA);
            xB += wB * (warpAmp * sfB);
        }
        float3x3 rot = float3x3(float3(0.80f, 0.60f, 0.0f), float3(-0.36f, 0.48f, 0.80f), float3(0.48f, -0.64f, 0.60f));
        float3 rA1 = rot * xA, rB1 = rot * xB;
        float mModA = worley.sample(ae_wrap, xA / (lam0 * 2.15f) + seedO + 0.53f).r;
        float mModB = worley.sample(ae_wrap, xB / (lam0 * 2.15f) + seedO + 0.53f).r;
        float subK = mix(mix(0.72f, 1.42f, smoothstep(0.18f, 0.78f, mModB)),
                         mix(0.72f, 1.42f, smoothstep(0.18f, 0.78f, mModA)), wS);
        float b0v = 0.0f, b1v = 0.0f, b2v = 0.0f;
        float f21A = 1.0f, f21B = 1.0f;
        if (nyq0 > 0.005f) {
            float2 cA0 = worley.sample(ae_wrap, xA / lam0 + seedO).rg;
            float2 cB0 = worley.sample(ae_wrap, xB / lam0 + seedO).rg;
            b0v = (mix((ae_ss_mean - smoothstep(0.04f, 0.88f, cB0.x)) * sfBw,
                       (ae_ss_mean - smoothstep(0.04f, 0.88f, cA0.x)) * sfAw, wS) * vp0 + ae_bias) * nyq0;
            f21A = mix(1.0f, cA0.y, nyq0);
            f21B = mix(1.0f, cB0.y, nyq0);
        }
        if (nyq1 > 0.005f) {
            float2 cA1 = worley.sample(ae_wrap, rA1 / lam1 + seedO + 0.19f).rg;
            float2 cB1 = worley.sample(ae_wrap, rB1 / lam1 + seedO + 0.19f).rg;
            b1v = (mix((ae_ss_mean - smoothstep(0.04f, 0.88f, cB1.x)) * sfBw,
                       (ae_ss_mean - smoothstep(0.04f, 0.88f, cA1.x)) * sfAw, wS) * vp1 + ae_bias) * (subK * nyq1);
            f21A = min(f21A, mix(1.0f, cA1.y + 0.08f, nyq1));
            f21B = min(f21B, mix(1.0f, cB1.y + 0.08f, nyq1));
        }
        if (nyq2 > 0.005f) {
            float2 cA2 = worley.sample(ae_wrap, (rot * rA1) / lam2 + seedO + 0.31f).rg;
            float2 cB2 = worley.sample(ae_wrap, (rot * rB1) / lam2 + seedO + 0.31f).rg;
            b2v = (mix((ae_ss_mean - smoothstep(0.04f, 0.88f, cB2.x)) * sfBf,
                       (ae_ss_mean - smoothstep(0.04f, 0.88f, cA2.x)) * sfAf, wS) * vp2 + ae_bias) * (subK * 1.15f * nyq2);
            f21A = min(f21A, mix(1.0f, cA2.y + 0.10f, nyq2));
            f21B = min(f21B, mix(1.0f, cB2.y + 0.10f, nyq2));
        }

        // Trilinear central-difference outward density gradient (saves 84 taps vs 6 B-splines);
        // keep the displaced density sample itself on the cubic B-spline to prevent voxel faceting.
        float ct = s.clock.y;
        bool useMix = au.micro.z > 0.f && !is_null_texture(qMix);
        float rxp = ae36_qy_lin(q0,q1,qMix,uv+float3(h.x,0,0),ct,useMix), rxm = ae36_qy_lin(q0,q1,qMix,uv-float3(h.x,0,0),ct,useMix);
        float ryp = ae36_qy_lin(q0,q1,qMix,uv+float3(0,h.y,0),ct,useMix), rym = ae36_qy_lin(q0,q1,qMix,uv-float3(0,h.y,0),ct,useMix);
        float rzp = ae36_qy_lin(q0,q1,qMix,uv+float3(0,0,h.z),ct,useMix), rzm = ae36_qy_lin(q0,q1,qMix,uv-float3(0,0,h.z),ct,useMix);
        float3 gr = -float3(rxp - rxm, ryp - rym, rzp - rzm) * (0.5f * s.grid.xyz / s.span.xyz);
        float gl = length(gr);
        float3 nOut = (gl > 1e-5f) ? (gr / gl) : float3(0.0f, 1.0f, 0.0f);
        // Shut off shell displacement only in the optically deep, flat interior (a few refined
        // voxels deep) so high-soot and large-radius plumes keep full crisp outer-skin billows.
        float qmIn = 1.0f - exp(-rho * s.chemistry.y * R);
        float qmCore = 1.0f - exp(-rho * s.chemistry.y * min(R, 6.0f * h2));
        float gradSkin = smoothstep(0.015f, 0.12f, gl * (2.0f * h2));
        float coreKeep = max(1.0f - smoothstep(0.84f, 0.995f, qmCore), 0.75f * gradSkin);
        float sh = smoothstep(0.004f, 0.14f, max(qmIn, 0.08f * (rxp+rxm+ryp+rym+rzp+rzm))) * coreKeep;
        float dk = min(detailK, 2.0f);
        float disp = R * dk * (0.26f * b0v * b0Keep + 0.25f * b1v + 0.16f * b2v);
        float3 uvD = clamp(uv - uvShift * 0.65f - (nOut * disp) / s.span.xyz, 0.0f, 1.0f);
        float rhoD = ae36_qy(q0, q1, qMix, uvD, ct, useMix);
        // Combine smooth macro shell displacement with multi-scale daughter-lobe carving and wavelet breakup.
        float lobe = b0v * (0.32f * b0Keep) + b1v * 0.85f + b2v * 0.78f
                   + (runWave ? 0.14f * clamp(wScalar, -1.2f, 1.2f) : 0.0f);
        float skin = 1.0f - smoothstep(0.16f, 1.10f, rhoD);
        float rhoC = max(0.0f, mix(rho, rhoD, sh) * clamp(1.0f + lobe * dk * (0.48f + 0.92f * skin), 0.0f, 2.40f) -
                         max(0.0f, -lobe) * 0.18f * dk * skin);
        float sharp = clamp((detailK - 0.60f) * 0.95f, 0.0f, 0.96f);
        if (sharp > 0.001f) {
            // Strictly monotonic edge crisping (d/dx > 0 everywhere): steepens the outer billow
            // silhouette without crushing [0.05, 0.34] daughter-lobe variation into a flat plateau.
            float er = smoothstep(0.018f, mix(0.18f, 0.048f, sharp), rhoC);
            float lift = 0.34f * er * (1.0f - smoothstep(0.0f, 0.65f, rhoC));
            rhoC = mix(rhoC, er * (rhoC + lift), sharp * 0.90f);
        }
        // Above curl_detail 1.6, add a Nyquist-faded 4th high-frequency advected Worley octave,
        // wispy outer-shell erosion, and deeper F2-F1 cellular creases for gritty dust.
        float grit = saturate((detailK - 1.6f) / 1.4f);
        float g3 = grit * nyq3;
        if (g3 > 0.001f && rhoC > 0.0f) {
            float lam3 = max(cell3, 2.0f * h2) * 8.0f;
            float vp3 = ae_vp_gain(dr2, lam3 * 0.125f, wS);
            float3 rA3 = rot * (rot * rA1), rB3 = rot * (rot * rB1);
            float2 cA3 = worley.sample(ae_wrap, rA3 / lam3 + seedO + 0.71f).rg;
            float2 cB3 = worley.sample(ae_wrap, rB3 / lam3 + seedO + 0.71f).rg;
            float b3v = mix((ae_ss_mean - smoothstep(0.04f, 0.88f, cB3.x)) * sfBf,
                            (ae_ss_mean - smoothstep(0.04f, 0.88f, cA3.x)) * sfAf, wS) * vp3 + ae_bias;
            float edge = 1.0f - smoothstep(0.06f, 0.78f, rhoC);
            float seam = mix(1.0f - smoothstep(0.01f, 0.14f, min(f21B, cB3.y + 0.05f)),
                             1.0f - smoothstep(0.01f, 0.14f, min(f21A, cA3.y + 0.05f)), wS);
            float carve = g3 * (0.28f * max(0.0f, -b3v) + 0.22f * seam) * (0.35f + 0.65f * edge);
            rhoC = max(0.0f, rhoC * clamp(1.0f + g3 * b3v * (0.55f + 0.75f * edge), 0.15f, 1.85f) - carve);
            f21A = min(f21A, mix(1.0f, cA3.y + 0.06f, nyq3));
            f21B = min(f21B, mix(1.0f, cB3.y + 0.06f, nyq3));
        }
        float seamVal = mix(1.0f - smoothstep(0.01f, 0.16f, f21B),
                            1.0f - smoothstep(0.01f, 0.16f, f21A), wS);
        if (!steamOnly && rhoC > 0.0f) {
            // Combusting plumes store emission in image.rgb instead of crease; carve crisp F2-F1
            // valley depth into cold-smoke density without punching holes through solid interiors.
            float seamEdge = 0.22f + 0.78f * (1.0f - smoothstep(0.20f, 1.20f, rhoC));
            float seamK = saturate(dk * 0.55f) * mix(0.30f, 0.48f, grit) * seamEdge * max(nyq0, nyq1);
            float edgeOnly = 1.0f - smoothstep(0.08f, 0.45f, rhoC);
            rhoC = max(0.0f, rhoC * (1.0f - seamK * seamVal) - 0.04f * seamK * seamVal * edgeOnly);
        }
        rho = mix(rhoBase, rhoC, smokeGate);
        float crW = mix(0.20f, 0.38f, grit) * max(sh, skin * 0.55f) * smokeGate;
        crease = 1.0f - crW * seamVal;
    }

    float keep = (au.gndRad.w > 0.0f) ? ae_exclude_mask(au.excl, uint(au.gndRad.w), pW) : 1.0f;
    float sigma_t = rho * s.chemistry.y * keep;
    if (steamOnly) {
        image.write(half4(half(crease), 0.0h, 0.0h, half(min(sigma_t, 65000.0f))), dst);
        return;
    }
    float3 em = float3(0.0f);
    if (keep > 0.0f && (s.power.x + s.power.y + s.power.z) > 1e-4f) {
        if (doComb && (fuel > 0.004f || heat > 0.20f)) {
            // Cap CH*/C2* cup length to 7x emitter radius so fast high-aspect jets keep
            // their deep-blue base cone locked to the nozzle instead of tinting mid-jet.
            float chemiLen = max(min(s.chemistry.x, s.tip.w * 7.0f), s.tip.w * 2.0f);
            float hNorm = dot(pW - s.tip.xyz, jetDir) / chemiLen;
            // Feed smooth, curl-warped, pre-Worley density and low-frequency scalar into emission.
            float4 ce = py_combustion_emit(s, float4(gasW.x, rhoFlame, fuel, gasW.w), heat, rhoFlame, wLowScalar, s.jet.w, au.pt1Flux.w, hNorm);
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
