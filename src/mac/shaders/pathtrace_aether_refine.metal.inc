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
inline float2 ae_strain_info(Grid rTex, float3 uv, float3 h, float3 span, float maxB = 64.0f) {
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
    return float2(fade, sqrt(clamp(bMax, 1.0f, maxB)));
}
inline float ae_stretch_fade(float stretch, float sMax) {
    float hi = max(sMax, 1e-3f);
    float lo = min(1.0f, hi * 0.5f);
    return 1.0f - smoothstep(lo, hi, stretch);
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
kernel void ae36_capture(constant FireBox &s [[buffer(0)]], constant uint &restPer [[buffer(1)]],
        Grid a0 [[texture(0)]], Grid b0 [[texture(1)]],
        Grid a1 [[texture(2)]], Grid b1 [[texture(3)]],
        Output a [[texture(4)]], Output b [[texture(5)]],
        uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(s.grid.xyz);
    if (any(i>=d)) return;
    float3 h = s.span.xyz/s.grid.xyz;
    float R = max(s.tip.w,4.f*h.y);
    // Hold a resetting register on its left endpoint until its weight reaches zero.
    uint per = (restPer >= 8u) ? (restPer & ~1u) : 144u;
    uint k = uint(max(0.f,round(s.clock.x/s.grid.w-s.clock.y+1.f)))%per;
    a.write(ae36_pack(a0,a1,i,d-1u,k==0u ? 0.f:s.clock.y,R,h),i);
    b.write(ae36_pack(b0,b1,i,d-1u,k==(per>>1u) ? 0.f:s.clock.y,R,h),i);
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

// Zero-mean pyroclastic octave: rounded inverted-Worley dome (1 - (F1/0.82)^2, LUT mean 0.5527)
// blended with |ae_grain3| billow (mean 0.524). Both have smooth convex peaks and sharp C0 valleys.
inline float ae_billow_oct(texture3d<float, access::sample> worley, bool hasWorley,
                           float3 p, float cell, float off, thread float &f21) {
    float bAbs = min(abs(ae_grain3(p * (0.85f / cell) + off * 19.3f)) * 1.85f, 1.0f) - 0.524f;
    if (!hasWorley) { f21 = 1.0f; return bAbs; }
    float2 c = worley.sample(ae_wrap, p * (0.125f / cell) + off).rg;
    f21 = c.y;
    float f = min(c.x * 1.2195122f, 1.0f);
    float wDome = (1.0f - f * f) - 0.5527f;
    return 0.68f * (wDome * 1.35f) + 0.32f * bAbs;
}

// Dual-rest strain-clamped, stretch-aware Nyquist-faded scalar blend with optional
// un-stretched isotropic fallback (zero-mean input => zero volume breathing across resets).
inline float ae_dual_blend(float vA, float vB, float vIso, float w, float dr2, float cell,
                           float wA, float wB, float nyqIso, float isoGain) {
    float wa = w * wA, wb = (1.0f - w) * wB;
    float ws = wa + wb;
    float adv = 0.0f;
    if (ws > 1e-5f) {
        float wS = wa / ws;
        adv = mix(vB, vA, wS) * ae_vp_gain(dr2, cell, wS);
    }
    // Smoothly vanishes at w=0 for A and w=1 for B so register resets never pop.
    float conf = saturate(wA * smoothstep(0.0f, 0.25f, w) + wB * smoothstep(0.0f, 0.25f, 1.0f - w));
    float iso = vIso * (nyqIso * isoGain);
    if (isoGain <= 0.0f) return adv * conf;
    float vpI = rsqrt(max(conf * conf + (1.0f - conf) * (1.0f - conf), 0.5f));
    return (conf * adv + (1.0f - conf) * iso) * vpI;
}

inline float ae_dual_grain(float3 xA, float3 xB, float3 xIso, float w, float dr2, float cell,
                           float h2, float sA, float sB, float sMax, float off, float isoGain) {
    float fA = ae_stretch_fade(sA, sMax) * smoothstep(2.0f * h2 * sA, 3.6f * h2 * sA, cell);
    float fB = ae_stretch_fade(sB, sMax) * smoothstep(2.0f * h2 * sB, 3.6f * h2 * sB, cell);
    float nI = (isoGain > 0.0f) ? smoothstep(2.0f * h2, 3.6f * h2, cell) : 0.0f;
    if (max(max(fA, fB), nI) <= 0.005f) return 0.0f;
    float invC = 1.0f / max(cell, 1e-5f);
    float3 o = float3(off * 17.3f, off * 31.7f, off * 11.9f);
    float vA = (fA > 0.005f) ? ae_grain3(xA * invC + o) : 0.0f;
    float vB = (fB > 0.005f) ? ae_grain3(xB * invC + o) : 0.0f;
    float vI = (nI > 0.005f && min(fA, fB) < 0.99f) ? ae_grain3(xIso * invC + o) : 0.0f;
    return ae_dual_blend(vA, vB, vI, w, dr2, cell, fA, fB, nI, isoGain);
}

inline float3 ae_style_grad(Grid q0, Grid q1, Grid qMix, float3 uv, float3 du, float3 span,
                            float ct, bool useMix, thread float &nbSum) {
    float rxp = ae36_qy_lin(q0,q1,qMix,uv+float3(du.x,0,0),ct,useMix);
    float rxm = ae36_qy_lin(q0,q1,qMix,uv-float3(du.x,0,0),ct,useMix);
    float ryp = ae36_qy_lin(q0,q1,qMix,uv+float3(0,du.y,0),ct,useMix);
    float rym = ae36_qy_lin(q0,q1,qMix,uv-float3(0,du.y,0),ct,useMix);
    float rzp = ae36_qy_lin(q0,q1,qMix,uv+float3(0,0,du.z),ct,useMix);
    float rzm = ae36_qy_lin(q0,q1,qMix,uv-float3(0,0,du.z),ct,useMix);
    nbSum = rxp + rxm + ryp + rym + rzp + rzm;
    return -float3(rxp - rxm, ryp - rym, rzp - rzm) / max(2.0f * du * span, float3(1e-6f));
}

// Non-Auto PlumeDetail3D smoke refinement (1=Laminar, 2=Wispy, 3=Billow, 4=Diffuse).
// Returns (refined_rho, shading_crease). Never carves F2-F1 holes in Billow/Diffuse/Laminar.
inline float2 ae_refine_style(uint mode, float amp, float scale, float sMaxIn,
                              constant FireBox &s, Grid q0, Grid q1, Grid qMix, bool useMix,
                              texture3d<float, access::sample> worley,
                              float3 uv, float3 h, float h2, float R, float3 pW, float3 jetDir, float jetLen,
                              float3 rA, float3 rB, float w, float dr2, float sA, float sB,
                              float3 uvShift, float seedO, bool hasRemap) {
    float ct = s.clock.y;
    float3 span = s.span.xyz;
    float invS = 1.0f / scale;
    float rho0 = max(0.0f, ae36_qy(q0, q1, qMix, uv, ct, useMix));
    if (amp <= 1e-5f) return float2(rho0, 1.0f);
    float3 xA = pW + rA, xB = pW + rB;
    // Spatially uniform bulk-rise translation keeps J == I (strictly isotropic fallback).
    float3 xIso = (pW - s.tip.xyz) - jetDir * (0.35f * jetLen * s.clock.x);
    const float3x3 rot = float3x3(float3(0.80f, 0.60f, 0.0f),
                                  float3(-0.36f, 0.48f, 0.80f),
                                  float3(0.48f, -0.64f, 0.60f));
    if (mode == 1u) {
        // Laminar: silky C2 B-spline surface with ultra-gentle low-frequency ribbon sway only.
        float sMax = (sMaxIn > 0.0f) ? sMaxIn : 4.0f;
        float cell = max(2.2f * R * invS, 6.0f * h2);
        float nx = ae_dual_grain(xA, xB, xIso, w, dr2, cell, h2, sA, sB, sMax, seedO + 0.11f, 0.0f);
        float nz = ae_dual_grain(xA, xB, xIso, w, dr2, cell, h2, sA, sB, sMax, seedO + 0.47f, 0.0f);
        float3 sway = float3(nx, 0.0f, nz);
        sway -= jetDir * dot(sway, jetDir);
        float3 uvL = clamp(uv - sway * (0.045f * R * amp) / span, 0.0f, 1.0f);
        return float2(max(0.0f, ae36_qy(q0, q1, qMix, uvL, ct, useMix)), 1.0f);
    }
    if (mode == 2u) {
        // Wispy: flow-stretched, domain-warped filaments with gentle multiplicative erosion.
        float sMax = (sMaxIn > 0.0f) ? sMaxIn : 6.0f;
        float3 pA = xA - jetDir * (dot(xA - s.tip.xyz, jetDir) * 0.55f);
        float3 pB = xB - jetDir * (dot(xB - s.tip.xyz, jetDir) * 0.55f);
        float3 pI = xIso - jetDir * (dot(xIso, jetDir) * 0.55f);
        float c0 = max(1.15f * R * invS, 2.5f * h2);
        float3 wp = float3(
            ae_dual_grain(pA, pB, pI, w, dr2, c0, h2, sA, sB, sMax, seedO + 0.17f, 0.45f),
            ae_dual_grain(pA, pB, pI, w, dr2, c0, h2, sA, sB, sMax, seedO + 0.53f, 0.45f),
            ae_dual_grain(pA, pB, pI, w, dr2, c0, h2, sA, sB, sMax, seedO + 0.89f, 0.45f));
        float3 dWarp = wp * min(0.68f * R * amp, span.y * 0.13f);
        float3 uvD = clamp(uv - uvShift * min(amp * 1.35f, 1.35f) - dWarp / span, 0.0f, 1.0f);
        float rhoD = max(0.0f, ae36_qy(q0, q1, qMix, uvD, ct, useMix));
        float3 qA = pA + dWarp * 1.65f, qB = pB + dWarp * 1.65f, qI = pI + dWarp * 1.65f;
        float fil = 0.0f;
        const float kw[3] = { 0.48f, 0.33f, 0.19f };
        float ck = 0.72f * R * invS;
        for (int k = 0; k < 3; ++k) {
            float g = ae_dual_grain(qA, qB, qI, w, dr2, ck, h2, sA, sB, sMax * (1.0f - 0.08f * float(k)),
                                    seedO + 0.23f + 0.31f * float(k), 0.45f);
            // Blend smooth fBm with delicate ridged filaments (1 - |g|, centered at mean ~0.30).
            float ridge = (0.30f - abs(g)) * 2.2f;
            fil += kw[k] * mix(g * 2.0f, ridge, 0.58f);
            qA = rot * qA; qB = rot * qB; qI = rot * qI;
            ck *= 0.48f;
        }
        float skin = 1.0f - smoothstep(0.08f, 1.15f, rhoD);
        float a = min(amp * 1.55f, 2.4f);
        float gain = clamp(1.0f + a * fil * (0.75f + 1.15f * skin), 0.08f, 1.75f);
        float erode = a * 0.20f * max(0.0f, -fil) * (0.28f + 0.72f * skin);
        return float2(max(0.0f, rhoD * gain - erode), 1.0f);
    }
    if (mode == 4u) {
        // Diffuse: soft, puffy, low-contrast isotropic fBm with zero sharp creases or carving.
        float sMax = (sMaxIn > 0.0f) ? sMaxIn : 3.0f;
        float nb1 = 0.0f;
        float3 gr = ae_style_grad(q0, q1, qMix, uv, h * 1.5f, span, ct, useMix, nb1);
        float gl = length(gr);
        float3 nOut = (gl > 1e-5f) ? (gr / gl) : float3(0.0f, 1.0f, 0.0f);
        float3 qA = xA, qB = xB, qI = xIso;
        float fbm = 0.0f, ck = 1.25f * R * invS;
        const float kw[3] = { 0.56f, 0.30f, 0.14f };
        for (int k = 0; k < 3; ++k) {
            fbm += kw[k] * ae_dual_grain(qA, qB, qI, w, dr2, ck, h2, sA, sB,
                                         sMax * (1.05f - 0.12f * float(k)),
                                         seedO + 0.13f + 0.29f * float(k), 0.65f);
            qA = rot * qA; qB = rot * qB; qI = rot * qI;
            ck *= 0.50f;
        }
        float disp = clamp(fbm * 2.1f, -0.85f, 0.85f) * min(0.34f * R * amp, span.y * 0.11f);
        float sh = smoothstep(0.0005f, 0.06f, max(rho0, 0.16f * nb1)) * (1.0f - smoothstep(0.75f, 1.6f, rho0));
        float3 uvD = clamp(uv - (nOut * disp) / span, 0.0f, 1.0f);
        float rhoD = max(0.0f, ae36_qy(q0, q1, qMix, uvD, ct, useMix));
        float rhoC = mix(rho0, rhoD, sh);
        float skin = 1.0f - smoothstep(0.15f, 1.05f, rhoC);
        rhoC *= clamp(1.0f + 0.34f * min(amp, 1.8f) * fbm * (0.25f + 0.75f * skin), 0.52f, 1.38f);
        return float2(max(0.0f, rhoC), 1.0f);
    }
    // Billow (3): outward normal-directed pyroclastic cauliflower (|fBm| + inverted Worley dome).
    // Zero swirling domain warp, zero uvShift curl, zero interior erosion or F2-F1 hole carving.
    float sMax = (sMaxIn > 0.0f) ? sMaxIn : 2.2f;
    bool hasW = !is_null_texture(worley);
    float billowA = min(0.76f * R * amp, min(1.00f * R, span.y * 0.15f));
    float nb1 = 0.0f, nb2 = 0.0f;
    float3 gr1 = ae_style_grad(q0, q1, qMix, uv, h, span, ct, useMix, nb1);
    float3 hW = clamp(float3(0.48f * max(billowA, 2.0f * h2)) / span, h, 4.0f * h);
    float3 gr2 = ae_style_grad(q0, q1, qMix, uv, hW, span, ct, useMix, nb2);
    float3 gr = gr1 * 0.35f + gr2 * 0.65f;
    float gl = length(gr);
    float3 nOut = (gl > 1e-5f) ? (gr / gl) : float3(0.0f, 1.0f, 0.0f);
    // Hierarchical cauliflower cascade: primary domes dominate, daughter puffs bud cleanly on top.
    const float cells[4] = { 1.05f, 0.48f, 0.22f, 0.105f };
    const float kw[4]    = { 0.40f, 0.32f, 0.20f, 0.08f };
    const float sMul[4]  = { 1.25f, 1.00f, 0.85f, 0.75f };
    const float offs[4]  = { 0.0f,  0.19f, 0.31f, 0.71f };
    const float isoG[4]  = { 0.85f, 0.82f, 0.75f, 0.60f };
    float3 qA = xA, qB = xB, qI = xIso;
    float mSum = 0.0f, seamMin = 1.0f;
    for (int k = 0; k < 4; ++k) {
        float ck = cells[k] * R * invS;
        float sm = sMax * sMul[k];
        float fA = ae_stretch_fade(sA, sm) * smoothstep(2.0f * h2 * sA, 3.6f * h2 * sA, ck);
        float fB = ae_stretch_fade(sB, sm) * smoothstep(2.0f * h2 * sB, 3.6f * h2 * sB, ck);
        float nI = smoothstep(2.0f * h2, 3.6f * h2, ck);
        if (max(max(fA, fB), nI) > 0.005f) {
            float eA = 1.0f, eB = 1.0f, eI = 1.0f;
            float of = seedO + offs[k];
            float vA = (fA > 0.005f) ? ae_billow_oct(worley, hasW, qA, ck, of, eA) : 0.0f;
            float vB = (fB > 0.005f) ? ae_billow_oct(worley, hasW, qB, ck, of, eB) : 0.0f;
            float conf = saturate(fA * smoothstep(0.0f, 0.25f, w) + fB * smoothstep(0.0f, 0.25f, 1.0f - w));
            float vI = (nI > 0.005f && conf < 0.99f) ? ae_billow_oct(worley, hasW, qI, ck, of, eI) : 0.0f;
            mSum += kw[k] * ae_dual_blend(vA, vB, vI, w, dr2, ck, fA, fB, nI, isoG[k]);
            if (k < 3) {
                float wa = w * fA, wb = (1.0f - w) * fB;
                float eAdv = (wa + wb > 1e-5f) ? mix(eB, eA, wa / (wa + wb)) : 1.0f;
                float eMix = mix(mix(1.0f, eI, nI), eAdv, conf);
                seamMin = min(seamMin, eMix + 0.06f * float(k));
            }
        }
        qA = rot * qA; qB = rot * qB; qI = rot * qI;
    }
    // Positive disp samples inward (pushing convex domes outward); negative disp pinches sharp C0 creases.
    float disp = clamp((mSum * 2.55f + 0.16f) * billowA, -0.55f * billowA, 0.80f * billowA);
    float qmCore = 1.0f - exp(-rho0 * s.chemistry.y * min(R, 6.0f * h2));
    float gradSkin = smoothstep(0.008f, 0.085f, max(length(gr1), length(gr2)) * (2.0f * h2));
    float coreKeep = max(1.0f - smoothstep(0.88f, 0.995f, qmCore), 0.92f * gradSkin);
    float sh = smoothstep(0.0005f, 0.035f, max(rho0, 0.20f * max(nb1, nb2))) * coreKeep;
    float3 uvD = clamp(uv - (nOut * disp) / span, 0.0f, 1.0f);
    float rhoD = max(0.0f, ae36_qy(q0, q1, qMix, uvD, ct, useMix));
    float rhoC = mix(rho0, rhoD, sh);
    // Gentle shell-only relief boost; strictly 1.0 in the dense core and never erodes near zero.
    float shell = (1.0f - smoothstep(0.35f, 0.95f, rhoC)) * sh;
    rhoC *= clamp(1.0f + 0.65f * min(amp, 1.6f) * shell * mSum, 0.68f, 1.38f);
    if (!hasRemap && rhoC > 0.0f) {
        // Firm up only the faintest outer halo so default Billow reads crisp and solid.
        float er = smoothstep(0.015f, 0.095f, rhoC);
        float lift = 0.26f * er * (1.0f - smoothstep(0.0f, 0.55f, rhoC));
        rhoC = mix(rhoC, er * (rhoC + lift), saturate(amp * 0.90f) * 0.80f);
    }
    // Shading-only crease occlusion (written to image.r on steamOnly; never removes density).
    float seamVal = 1.0f - smoothstep(0.01f, 0.16f, seamMin);
    float crease = 1.0f - 0.42f * saturate(amp * 0.95f) * max(sh, shell) * seamVal;
    return float2(max(0.0f, rhoC), crease);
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
    uint detailMode = uint(au.ext.look0.x + 0.5f);
    float detailAmp = clamp(au.ext.look0.y, 0.0f, 2.0f);
    float detailScale = clamp(au.ext.look0.z, 0.1f, 8.0f);
    float strainMaxIn = max(au.ext.look0.w, 0.0f);
    bool isAuto = (detailMode == 0u);
    bool doCauli = isAuto && (detailK > 0.01f && (mFlags & 8u) != 0u);
    bool doStyle = !isAuto;
    bool doWave = ((mFlags & 1024u) != 0u) && !is_null_texture(wavelet);
    bool doComb = (mFlags & 2048u) != 0u;
    float3 h = 1.0f / s.grid.xyz;
    float R = max(s.tip.w, s.span.y / s.grid.y * 4.0f);
    float turbGate = smoothstep(0.0f, 0.25f, s.jet.w);
    bool runWave = doWave && turbGate > 0.0f && (isAuto || detailMode == 2u || (mFlags & 32u) == 0u);
    if (gas.y + gas.z < 0.0001f) {
        if (isAuto) {
            if (!doCauli && !runWave) { image.write(half4(0), dst); return; }
            float3 pu = min(0.55f * R * max(min(detailK, 1.9f), runWave ? 0.9f : 0.0f), s.span.y * 0.14f) / s.span.xyz;
            float nb = max(max(ae_yz_max(q0, q1, uv + float3(pu.x,0,0)), ae_yz_max(q0, q1, uv - float3(pu.x,0,0))),
                           max(max(ae_yz_max(q0, q1, uv + float3(0,pu.y,0)), ae_yz_max(q0, q1, uv - float3(0,pu.y,0))),
                               max(ae_yz_max(q0, q1, uv + float3(0,0,pu.z)), ae_yz_max(q0, q1, uv - float3(0,0,pu.z)))));
            if (nb < 0.00015f) { image.write(half4(0), dst); return; }
        } else {
            float reach = (detailMode == 3u) ? min(0.66f * R * detailAmp, min(0.88f * R, s.span.y * 0.15f))
                        : (detailMode == 2u) ? min(0.68f * R * max(detailAmp, 0.35f), s.span.y * 0.15f)
                        : (detailMode == 4u) ? min(0.32f * R * detailAmp, s.span.y * 0.11f)
                                             : 0.05f * R * detailAmp;
            if (runWave && detailMode != 1u) reach = max(reach, min(0.32f * R, s.span.y * 0.14f));
            float3 pu = max(float3(reach) / s.span.xyz, 1.5f * h);
            float3 ph = 0.5f * pu;
            float nb = max(max(ae_yz_max(q0, q1, uv + float3(pu.x,0,0)), ae_yz_max(q0, q1, uv - float3(pu.x,0,0))),
                           max(max(ae_yz_max(q0, q1, uv + float3(0,pu.y,0)), ae_yz_max(q0, q1, uv - float3(0,pu.y,0))),
                               max(ae_yz_max(q0, q1, uv + float3(0,0,pu.z)), ae_yz_max(q0, q1, uv - float3(0,0,pu.z)))));
            nb = max(nb, max(max(ae_yz_max(q0, q1, uv + float3(ph.x,0,0)), ae_yz_max(q0, q1, uv - float3(ph.x,0,0))),
                             max(max(ae_yz_max(q0, q1, uv + float3(0,ph.y,0)), ae_yz_max(q0, q1, uv - float3(0,ph.y,0))),
                                 max(ae_yz_max(q0, q1, uv + float3(0,0,ph.z)), ae_yz_max(q0, q1, uv - float3(0,0,ph.z))))));
            if (nb < 0.00015f) { image.write(half4(0), dst); return; }
        }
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
    if (runWave || doCauli || (doStyle && detailAmp > 1e-5f)) {
        uint per = ((mFlags & 4u) != 0u) ? ((au.ext.meta.z >= 8.0f) ? (uint(au.ext.meta.z) & ~1u) : 144u) : 24u;
        uint halfPer = per >> 1u;
        float phase = s.clock.x / s.grid.w;
        uint step = uint(max(0.0f, round(phase - s.clock.y + 1.0f))) % per;
        w = 0.5f - 0.5f * cos(phase * (6.28318530718f / float(per)));
        float rLim = min(2048.0f * R, 32768.0f);
        rA = ae_safe_rest(mix(field(a0, uv).xyz, field(a1, uv).xyz, (step == 0u) ? 0.0f : s.clock.y), rLim);
        rB = ae_safe_rest(mix(field(b0, uv).xyz, field(b1, uv).xyz, (step == halfPer) ? 0.0f : s.clock.y), rLim);
        float3 dr = rA - rB;
        dr2 = dot(dr, dr);
        float maxB = (isAuto && strainMaxIn == 0.0f) ? 64.0f : 4096.0f;
        strainA = ae_strain_info((step == 0u) ? a0 : a1, uv, h, s.span.xyz, maxB);
        strainB = ae_strain_info((step == halfPer) ? b0 : b1, uv, h, s.span.xyz, maxB);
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
        if (detailMode == 1u) dispW *= mix(0.0f, 0.15f * min(detailAmp, 1.0f), flameMask);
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
    float dToe = au.ext.look1.x, dCeil = au.ext.look1.y, dGamma = au.ext.look1.z;
    bool hasRemap = (dToe != 0.0f || dCeil != 1.0f || dGamma != 1.0f);
    if (isAuto && runWave && smokeGate > 0.001f) {
        float rhoMod = max(0.0f, rhoFlame * clamp(1.0f + 0.34f * wk * wScalar, 0.25f, 1.85f));
        rho = mix(rhoFlame, rhoMod, smokeGate);
    }
    if (doStyle && smokeGate > 0.001f) {
        bool useMix = au.micro.z > 0.f && !is_null_texture(qMix);
        float2 sr = ae_refine_style(detailMode, detailAmp, detailScale, strainMaxIn,
                                    s, q0, q1, qMix, useMix, worley, uv, h, h2, R, pW, jetDir, jetLen,
                                    rA, rB, w, dr2, strainA.y, strainB.y, uvShift, seedO, hasRemap);
        rho = mix(rhoFlame, sr.x, smokeGate);
        crease = mix(1.0f, sr.y, smokeGate);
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
        if (strainMaxIn > 0.0f) {
            sfAw = ae_stretch_fade(strainA.y, strainMaxIn);
            sfBw = ae_stretch_fade(strainB.y, strainMaxIn);
            sfAf = ae_stretch_fade(strainA.y, strainMaxIn * 0.85f);
            sfBf = ae_stretch_fade(strainB.y, strainMaxIn * 0.85f);
            wS = (w * sfAw) / max(w * sfAw + (1.0f - w) * sfBw, 1e-4f);
        }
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

    float rhoPreRemap = rho;
    if (hasRemap) {
        float u = saturate((rho - dToe) / max(dCeil - dToe, 1e-4f));
        float rhoR = (u > 0.0f) ? ((dGamma == 1.0f) ? u : powr(u, dGamma)) : 0.0f;
        // Gate onto cool smoke so density_toe never strips active flame/hot-soot extinction.
        rho = mix(rho, rhoR, smokeGate);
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
    if (hasRemap && (em.x + em.y + em.z) > 1e-5f && sigma_t < 2e-4f)
        sigma_t = max(sigma_t, min(rhoPreRemap * s.chemistry.y * keep, 2e-4f));
    image.write(half4(min(float4(em / py_em_scale(s), sigma_t), 65000.0f)), dst);
}
