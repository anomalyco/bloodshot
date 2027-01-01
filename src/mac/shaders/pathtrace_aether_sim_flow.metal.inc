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
    float ok = (det > 0.28f && det < 3.5f && trace_finite(jf2) && !rst)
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
    rA = select(float3(0.0f), clamp(rA, float3(-32768.0f), float3(32768.0f)), trace_finite3(rA));
    rB = select(float3(0.0f), clamp(rB, float3(-32768.0f), float3(32768.0f)), trace_finite3(rB));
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
    if (!all(trace_finite4(uFM))) uFM = uStd;
    if (!all(trace_finite4(qFM))) qFM = qStd;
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
    return select(float3(0.0f), clamp(r, float3(-lim), float3(lim)), trace_finite3(r));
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
    uint per = (ml.coarse.x >= 8u) ? (ml.coarse.x & ~1u) : 144u;
    uint tick = ml.dim.w % per;
    float3 trace = (dc - pos) * s.span.xyz;
    float R = max(s.tip.w, 4.0f * (s.span.y / s.grid.y));
    float rLim = min(2048.0f * R, 32768.0f);
    float3 rA = outDom ? float3(0.0f) : ((tick == 0u) ? trace : trace + field(fromA, dc).xyz);
    float3 rB = outDom ? float3(0.0f) : ((tick == (per >> 1u)) ? trace : trace + field(fromB, dc).xyz);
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
        float curlScale = s.ext.shape3.w;
        if (curlScale > 0.0f) {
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
            if (curlScale == 1.0f) {
                w.xyz += curl * (s.grid.w * s.jet.w * (s.tip.w * 6.8f) * mask);
            } else {
                // Bound linear-in-R acceleration on large plumes and clamp per-step impulse by CFL.
                float accel = min(s.tip.w, 1.5f) * 6.8f * curlScale;
                float hMin = max(min(cellH.x, min(cellH.y, cellH.z)), 1e-5f);
                float dvCap = 0.5f * hMin / max(s.grid.w, 1e-5f);
                w.xyz += fire_clamp_dv(curl * (s.grid.w * s.jet.w * accel * mask), dvCap);
            }
        }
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
