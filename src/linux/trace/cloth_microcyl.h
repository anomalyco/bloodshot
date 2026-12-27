// Clean-room cloth microcylinder R + TT luster (Sadeghi et al. 2013, TOG),
// angle-dependent sheer-weave porosity T_delta (Zhu et al. 2023), and
// hemisphere-normalized Henyey-Greenstein forward-scattering BTDF.
// Mirrors src/mac/shaders/pathtrace_cloth_microcyl.metal.inc; every caller
// gates on nonzero BsMatExt cloth words so default-off stays bit-identical.
#pragma once
#include "math3.h"

// Overflow-safe logistic density and CDF with scale s > 0.
static inline float pt_cloth_logistic_pdf(float x, float s) {
  float e = expf(-fabsf(x) / s);
  float d = 1.f + e;
  return e / (s * d * d);
}

static inline float pt_cloth_logistic_cdf(float x, float s) {
  if (x >= 0.f) {
    float e = expf(-x / s);
    return 1.f / (1.f + e);
  }
  float e = expf(x / s);
  return e / (1.f + e);
}

// Trimmed logistic on [-1, 1] centered at mu in [-1, 1]; integrates to 1.
static inline float pt_cloth_trimmed_pdf(float x, float mu, float s) {
  float a = pt_cloth_logistic_cdf(-1.f - mu, s);
  float b = pt_cloth_logistic_cdf(1.f - mu, s);
  return pt_cloth_logistic_pdf(x - mu, s) / hi(b - a, 1.e-6f);
}

static inline float pt_cloth_trimmed_sample(float u, float mu, float s) {
  float a = pt_cloth_logistic_cdf(-1.f - mu, s);
  float b = pt_cloth_logistic_cdf(1.f - mu, s);
  float p = bound(lerp(a, b, u), 1.e-7f, 1.f - 1.e-7f);
  return bound(mu + s * logf(p / (1.f - p)), -0.999999f, 0.999999f);
}

// Map perceptual R/TT roughness and signed anisotropy to (s_long, s_az) pairs
// for the R (xy) and TT (zw) microcylinder lobes.
// In yarn coordinates (u = yarn axis, w = across yarn, n = surface normal),
// s_long sets the specular cone width around theta_h = 0 (sin theta_l = -sin theta_v)
// and s_az spreads the highlight across the cylinder crown in sin phi_l.
static inline V4 pt_cloth_microcyl_scales(float r_rough, float tt_rough, float aniso) {
  float k = sat(fabsf(aniso));
  float r_long = bound(0.5f * hi(0.015f, sq(r_rough)), 0.012f, 2.f);
  float t_long = bound(0.5f * hi(0.025f, sq(tt_rough)), 0.02f, 2.f);
  float r_az = bound(lerp(r_long, 1.5f, k), 0.012f, 4.f);
  float t_az = bound(lerp(t_long, 2.5f, k), 0.02f, 4.f);
  return (V4){r_long, r_az, t_long, t_az};
}

static inline float pt_cloth_microcyl_pr(float w_r, float w_tt) {
  if (w_r <= 1.e-6f) return 0.f;
  if (w_tt <= 1.e-6f) return 1.f;
  return bound(w_r / (w_r + w_tt), 0.1f, 0.9f);
}

// Exact solid-angle density on the upper hemisphere (l.z > 0).
// d(omega) = d(sin theta_l) * d(phi_l), and d(sin phi_l) = cos(phi_l) * d(phi_l),
// so M(sin theta_l) * P(sin phi_l) * cos(phi_l) integrates to 1 for every view.
// Warp runs along local +Y (V, along_u = false); weft runs along local +X (U, along_u = true).
static inline float pt_cloth_microcyl_lobe_pdf(float sv, float tv, float sl, float tl, float cpl, V2 sc) {
  return pt_cloth_trimmed_pdf(sl, -sv, sc.x) * pt_cloth_trimmed_pdf(tl, -tv, sc.y) * cpl;
}

static inline V pt_cloth_microcyl_eval(V v, V l, bool along_u, V4 sc,
                                       V e_r, V e_tt, float p_r, float *pdf_out) {
  float sv = bound(along_u ? v.x : v.y, -0.999999f, 0.999999f);
  float wv = along_u ? v.y : v.x;
  float ctv = sqrtf(hi(1.e-12f, 1.f - sv * sv));
  float tv = bound(wv / ctv, -1.f, 1.f);

  float sl = bound(along_u ? l.x : l.y, -0.999999f, 0.999999f);
  float wl = along_u ? l.y : l.x;
  float ctl = sqrtf(hi(1.e-12f, 1.f - sl * sl));
  float tl = bound(wl / ctl, -1.f, 1.f);
  float cpl = bound(l.z / ctl, 0.f, 1.f);

  float d_r = p_r > 0.f ? pt_cloth_microcyl_lobe_pdf(sv, tv, sl, tl, cpl, sc.xy) : 0.f;
  float d_tt = p_r < 1.f ? pt_cloth_microcyl_lobe_pdf(sv, tv, sl, tl, cpl, sc.zw) : 0.f;
  *pdf_out = p_r * d_r + (1.f - p_r) * d_tt;
  return e_r * d_r + e_tt * d_tt;
}

static inline V pt_cloth_microcyl_sample(V v, bool along_u, V2 sc, V2 u) {
  float sv = bound(along_u ? v.x : v.y, -0.999999f, 0.999999f);
  float wv = along_u ? v.y : v.x;
  float ctv = sqrtf(hi(1.e-12f, 1.f - sv * sv));
  float tv = bound(wv / ctv, -1.f, 1.f);

  float sl = pt_cloth_trimmed_sample(u.x, -sv, sc.x);
  float tl = pt_cloth_trimmed_sample(u.y, -tv, sc.y);
  float ctl = sqrtf(hi(0.f, 1.f - sl * sl));
  float cpl = sqrtf(hi(0.f, 1.f - tl * tl));
  float wl = ctl * tl;
  float nl = hi(1.e-6f, ctl * cpl);
  return unit(along_u ? v3(sl, wl, nl) : v3(wl, sl, nl));
}

// Angle-dependent unscattered straight-through gap transmission T_delta(theta, phi)
// for crossing cylindrical warp (along f.y / +V) and weft (along f.x / +U) yarns:
//   T_delta = max(0, 1 - c_w / sqrt(1 - sin^2(theta) sin^2(phi)))
//           * max(0, 1 - c_f / sqrt(1 - sin^2(theta) cos^2(phi)))
// where phi is measured from the warp axis. Using dn^2 + db^2 avoids cancellation
// near grazing incidence, and squaring makes front and back crossings identical.
static inline float pt_cloth_sheer_tau(uint32_t sheer, Axes f, V dir) {
  float cw = (float)(sheer & 0xffu) * (1.f / 255.f);
  float cf = (float)((sheer >> 8u) & 0xffu) * (1.f / 255.f);
  float dt = dot(dir, f.x);
  float db = dot(dir, f.y);
  float dn = dot(dir, f.z);
  float tw = cw > 0.f ? hi(0.f, 1.f - cw / sqrtf(hi(1.e-12f, dn * dn + db * db))) : 1.f;
  float tf = cf > 0.f ? hi(0.f, 1.f - cf / sqrtf(hi(1.e-12f, dn * dn + dt * dt))) : 1.f;
  return tw * tf;
}

// Henyey-Greenstein phase function centered on the transmitted ray -v, folded
// across the tangent plane z = 0 onto the transmitted hemisphere (l.z < 0).
// Integrates to 1 exactly over l.z < 0 for all v.z > 0 and g in [0, 0.9], with
// zero rejection and exact closed-form PDF for MIS.
static inline float pt_cloth_hg_phase(float mu, float g) {
  float d = hi(1.e-6f, 1.f + g * g - 2.f * g * bound(mu, -1.f, 1.f));
  return ((1.f - g * g) * (0.25f / PI)) / (d * sqrtf(d));
}

static inline float pt_cloth_hg_hemi_pdf(V v, V l, float g) {
  V fwd = -unit(v);
  V lf = v3(l.x, l.y, -l.z);
  return pt_cloth_hg_phase(dot(l, fwd), g) + pt_cloth_hg_phase(dot(lf, fwd), g);
}

static inline V pt_cloth_hg_hemi_sample(V v, float g, V2 u) {
  V fwd = -unit(v);
  float mu = fabsf(g) < 0.001f
      ? (2.f * u.x - 1.f)
      : (1.f + g * g - sq((1.f - g * g) / (1.f - g + 2.f * g * u.x))) / (2.f * g);
  mu = bound(mu, -1.f, 1.f);
  float r = sqrtf(sat(1.f - mu * mu));
  float phi = TAU * u.y;
  Axes b = basis(fwd);
  V l = mu * fwd + (cosf(phi) * r) * b.x + (sinf(phi) * r) * b.y;
  l.z = -hi(1.e-6f, fabsf(l.z));
  return unit(l);
}
