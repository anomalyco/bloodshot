// Clean-room cloth microcylinder R + TT luster (Sadeghi et al. 2013, TOG),
// angle-dependent sheer-weave porosity T_delta (Zhu et al. 2023), and
// hemisphere-normalized Henyey-Greenstein forward-scattering BTDF.
// Every entry point is gated on has_mat_ext and nonzero MatExt cloth words
// so default-off materials stay bit-identical.

// Overflow-safe logistic density and CDF with scale s > 0.
inline float cloth_logistic_pdf(float x, float s) {
    float e = exp(-abs(x) / s);
    float d = 1.f + e;
    return e / (s * d * d);
}

inline float cloth_logistic_cdf(float x, float s) {
    if (x >= 0.f) {
        float e = exp(-x / s);
        return 1.f / (1.f + e);
    }
    float e = exp(x / s);
    return e / (1.f + e);
}

// Trimmed logistic on [-1, 1] centered at mu in [-1, 1]; integrates to 1.
inline float cloth_trimmed_pdf(float x, float mu, float s) {
    float lo = cloth_logistic_cdf(-1.f - mu, s);
    float hi = cloth_logistic_cdf(1.f - mu, s);
    return cloth_logistic_pdf(x - mu, s) / max(hi - lo, 1e-6f);
}

inline float cloth_trimmed_sample(float u, float mu, float s) {
    float lo = cloth_logistic_cdf(-1.f - mu, s);
    float hi = cloth_logistic_cdf(1.f - mu, s);
    float p = clamp(mix(lo, hi, u), 1e-7f, 1.f - 1e-7f);
    return clamp(mu + s * log(p / (1.f - p)), -0.999999f, 0.999999f);
}

// Map perceptual R/TT roughness and signed anisotropy to (s_long, s_az) pairs
// for the R (xy) and TT (zw) microcylinder lobes.
// In yarn coordinates (u = yarn axis, w = across yarn, n = surface normal),
// s_long sets the specular cone width around theta_h = 0 (sin theta_l = -sin theta_v)
// and s_az spreads the highlight across the cylinder crown in sin phi_l.
inline float4 cloth_microcyl_scales(float rRough, float ttRough, float aniso) {
    float k = saturate(abs(aniso));
    float rLong = clamp(0.5f * max(0.015f, sq(rRough)), 0.012f, 2.f);
    float tLong = clamp(0.5f * max(0.025f, sq(ttRough)), 0.02f, 2.f);
    float rAz = clamp(mix(rLong, 1.5f, k), 0.012f, 4.f);
    float tAz = clamp(mix(tLong, 2.5f, k), 0.02f, 4.f);
    return float4(rLong, rAz, tLong, tAz);
}

inline float cloth_microcyl_pr(float wR, float wTt) {
    if (wR <= 1e-6f) return 0.f;
    if (wTt <= 1e-6f) return 1.f;
    return clamp(wR / (wR + wTt), 0.1f, 0.9f);
}

// Exact solid-angle density on the upper hemisphere (l.z > 0).
// d(omega) = d(sin theta_l) * d(phi_l), and d(sin phi_l) = cos(phi_l) * d(phi_l),
// so M(sin theta_l) * P(sin phi_l) * cos(phi_l) integrates to 1 for every view.
// Warp runs along local +Y (V, alongU = false); weft runs along local +X (U, alongU = true).
inline float cloth_microcyl_lobe_pdf(float sv, float tv, float sl, float tl, float cpl, float2 sc) {
    return cloth_trimmed_pdf(sl, -sv, sc.x) * cloth_trimmed_pdf(tl, -tv, sc.y) * cpl;
}

__attribute__((noinline)) float3 cloth_microcyl_eval(float3 v, float3 l, bool alongU, float4 sc,
                                   float3 eR, float3 eTt, float pR, thread float &pdfOut) {
    float sv = clamp(alongU ? v.x : v.y, -0.999999f, 0.999999f);
    float wv = alongU ? v.y : v.x;
    float ctv = sqrt(max(1e-12f, 1.f - sv * sv));
    float tv = clamp(wv / ctv, -1.f, 1.f);

    float sl = clamp(alongU ? l.x : l.y, -0.999999f, 0.999999f);
    float wl = alongU ? l.y : l.x;
    float ctl = sqrt(max(1e-12f, 1.f - sl * sl));
    float tl = clamp(wl / ctl, -1.f, 1.f);
    float cpl = clamp(l.z / ctl, 0.f, 1.f);

    float dR = pR > 0.f ? cloth_microcyl_lobe_pdf(sv, tv, sl, tl, cpl, sc.xy) : 0.f;
    float dTt = pR < 1.f ? cloth_microcyl_lobe_pdf(sv, tv, sl, tl, cpl, sc.zw) : 0.f;
    pdfOut = pR * dR + (1.f - pR) * dTt;
    return eR * dR + eTt * dTt;
}

__attribute__((noinline)) float3 cloth_microcyl_sample(float3 v, bool alongU, float2 sc, float2 u) {
    float sv = clamp(alongU ? v.x : v.y, -0.999999f, 0.999999f);
    float wv = alongU ? v.y : v.x;
    float ctv = sqrt(max(1e-12f, 1.f - sv * sv));
    float tv = clamp(wv / ctv, -1.f, 1.f);

    float sl = cloth_trimmed_sample(u.x, -sv, sc.x);
    float tl = cloth_trimmed_sample(u.y, -tv, sc.y);
    float ctl = sqrt(max(0.f, 1.f - sl * sl));
    float cpl = sqrt(max(0.f, 1.f - tl * tl));
    float wl = ctl * tl;
    float nl = max(1e-6f, ctl * cpl);
    return normalize(alongU ? float3(sl, wl, nl) : float3(wl, sl, nl));
}

// Angle-dependent unscattered straight-through gap transmission T_delta(theta, phi)
// for crossing cylindrical warp (along f.b / +V) and weft (along f.t / +U) yarns:
//   T_delta = max(0, 1 - c_w / sqrt(1 - sin^2(theta) sin^2(phi)))
//           * max(0, 1 - c_f / sqrt(1 - sin^2(theta) cos^2(phi)))
// where phi is measured from the warp axis. Using dn^2 + db^2 avoids cancellation
// near grazing incidence, and squaring makes front and back crossings identical.
inline float cloth_sheer_tau(uint sheer, Frame f, float3 dir) {
    float cw = float(sheer & 0xffu) * (1.f / 255.f);
    float cf = float((sheer >> 8u) & 0xffu) * (1.f / 255.f);
    float dt = dot(dir, f.t);
    float db = dot(dir, f.b);
    float dn = dot(dir, f.n);
    float tw = cw > 0.f ? max(0.f, 1.f - cw * rsqrt(max(1e-12f, dn * dn + db * db))) : 1.f;
    float tf = cf > 0.f ? max(0.f, 1.f - cf * rsqrt(max(1e-12f, dn * dn + dt * dt))) : 1.f;
    return tw * tf;
}

// Henyey-Greenstein phase function centered on the transmitted ray -v, folded
// across the tangent plane z = 0 onto the transmitted hemisphere (l.z < 0).
// Integrates to 1 exactly over l.z < 0 for all v.z > 0 and g in [0, 0.9], with
// zero rejection and exact closed-form PDF for MIS.
inline float cloth_hg_phase(float mu, float g) {
    float d = max(1e-6f, 1.f + g * g - 2.f * g * clamp(mu, -1.f, 1.f));
    return ((1.f - g * g) * (0.25f / pi)) * (rsqrt(d) / d);
}

__attribute__((noinline)) float cloth_hg_hemi_pdf(float3 v, float3 l, float g) {
    float3 fwd = -normalize(v);
    float3 lf = float3(l.x, l.y, -l.z);
    return cloth_hg_phase(dot(l, fwd), g) + cloth_hg_phase(dot(lf, fwd), g);
}

__attribute__((noinline)) float3 cloth_hg_hemi_sample(float3 v, float g, float2 u) {
    float3 fwd = -normalize(v);
    float mu = abs(g) < 0.001f
        ? (2.f * u.x - 1.f)
        : (1.f + g * g - sq((1.f - g * g) / (1.f - g + 2.f * g * u.x))) / (2.f * g);
    mu = clamp(mu, -1.f, 1.f);
    float2 xy = polar(u.y) * sqrt(saturate(1.f - mu * mu));
    float3 t = basis_x(fwd);
    float3 l = mu * fwd + xy.x * t + xy.y * cross(fwd, t);
    l.z = -max(1e-6f, abs(l.z));
    return normalize(l);
}