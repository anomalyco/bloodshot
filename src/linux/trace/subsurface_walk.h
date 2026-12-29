// Volumetric 3D Random-Walk SSS (Chiang et al. 2016 / OpenPBR 1.0) for the
// shared Linux/Windows CPU path tracer. Included by surface.c right before
// pt_diffuse; mirrors src/mac/shaders/pathtrace_subsurface.metal.inc.
#pragma once

static inline uint32_t rw_f2u(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof u);
  return u;
}
static inline float rw_u2f(uint32_t u) {
  float x;
  memcpy(&x, &u, sizeof x);
  return x;
}
// Bit-level finiteness checks stay intact even under fast-math flags.
static inline bool rw_finite1(float x) { return (rw_f2u(x) & 0x7fffffffu) < 0x7f800000u; }
static inline bool rw_finite3(V v) {
  return rw_finite1(v.x) && rw_finite1(v.y) && rw_finite1(v.z);
}
static inline float rw_rand(uint32_t *state) {
  *state += 0x9e3779b9u;
  return uniform(*state);
}
static inline V rw_exp_neg(V tau) {
  return v3(tau.x > 80.f ? 0.f : expf(-tau.x),
            tau.y > 80.f ? 0.f : expf(-tau.y),
            tau.z > 80.f ? 0.f : expf(-tau.z));
}
static inline V rw_hg_dir(V d, float g, float u0, float u1) {
  float mu = fabsf(g) < 1.e-4f
      ? 2.f * u0 - 1.f
      : (1.f + g * g - sq((1.f - g * g) / (1.f - g + 2.f * g * u0))) / (2.f * g);
  mu = bound(mu, -1.f, 1.f);
  V2 xy = disk(u1, hi(0.f, 1.f - mu * mu));
  Axes b = basis(d);
  return unit(b.x * xy.x + b.y * xy.y + d * mu);
}
// Closest boundary crossing on the same instance (two-sided), skipping other
// instances and zero-distance self-intersections.
static bool rw_same_instance_hit(const World *w, unsigned id, V origin, V dir,
                                 float t_max, float time, Hit *out) {
  Ray r = {origin, dir};
  float t_min = 0.f;
  for (unsigned skip = 0; skip < 16; ++skip) {
    Hit h = pt_hit(w, r, time, NearestShadow, t_min, t_max);
    if (!found(h)) return false;
    if (h.id == id && h.t > 1.e-7f) {
      *out = h;
      return true;
    }
    float adv = h.t > 0.f ? rw_u2f(rw_f2u(h.t) + 1u) : 1.e-6f;
    t_min = hi(t_min, adv);
    if (t_min > t_max) return false;
  }
  return false;
}
// Returns perceived throughput including mapped albedo in *gain (the caller
// replaces l->kd with s->ao so pigment is not squared).
static SkinPoint tissue_random_walk(const World *w, unsigned id, const Surface *surf,
                                    V d, float g, float time, float width,
                                    V u, V *gain) {
  const Object *o = w->objects + id;
  const Material *m = &o->m;
  V axis = surf->geometric;
  SkinPoint at = {surf->p, m->maps.y ? surf->frame.z : surf->level, axis};
  V A = clip(surf->base);
  if (peak(A) <= 0.f || !rw_finite3(A)) { *gain = rgb(0); return at; }

  // van de Hulst / d'Eon single-scattering albedo inversion (OpenPBR 1.0):
  // preserves perceived flat-slab albedo across g with mean free path 1 / sigma_t = d.
  V sv = rgb(4.09712f) + 4.20863f * A -
         sqrt3(vmax(rgb(0), rgb(9.59217f) + 41.6808f * A + 17.7126f * A * A));
  V s2 = clip(sv * sv);
  V alpha = vmin(rgb(0.999999f), vmax(rgb(0), (rgb(1) - s2) / vmax(rgb(1.e-6f), rgb(1) - g * s2)));
  V sigma_t = vmax(rgb(1) / vmax(d, rgb(1.e-5f)), rgb(1.e-6f));
  V sigma_s = alpha * sigma_t;
  if (!rw_finite3(sigma_t) || !rw_finite3(sigma_s)) { *gain = rgb(0); return at; }

  uint32_t rng = hash32(rw_f2u(u.x) ^ 0xc2b2ae35u)
               ^ hash32(rw_f2u(u.y) ^ 0x9e3779b9u)
               ^ hash32(rw_f2u(u.z) ^ 0x85ebca6bu);

  // Step strictly inside the entry facet and launch along a cosine-weighted
  // inward hemisphere (clamped slightly off exact grazing).
  V in_n = -axis;
  V pos = pt_offset(surf, in_n);
  Axes eb = basis(in_n);
  float ur = rw_rand(&rng) * 0.9999f;
  float uphi = rw_rand(&rng);
  V2 dxy = disk(uphi, ur);
  V dir = unit(eb.x * dxy.x + eb.y * dxy.y + in_n * sqrtf(hi(1.e-6f, 1.f - ur)));

  V throughput = rgb(1);
  bool sp_mode = pt_is_sphere_hit(w, id);
  for (int step = 0; step < 32; ++step) {
    float wsum = throughput.x + throughput.y + throughput.z;
    if (!(wsum > 1.e-20f) || !rw_finite3(throughput)) break;
    V pmf = throughput / wsum;

    float uc = rw_rand(&rng);
    int ch = uc < pmf.x ? 0 : (uc < pmf.x + pmf.y ? 1 : 2);
    if (pmf[ch] <= 0.f) ch = pmf.x >= pmf.y ? (pmf.x >= pmf.z ? 0 : 2) : (pmf.y >= pmf.z ? 1 : 2);

    float t = -logf(hi(1.e-7f, 1.f - rw_rand(&rng))) / sigma_t[ch];
    if (!rw_finite1(t) || !(t > 0.f)) break;

    Hit h;
    if (rw_same_instance_hit(w, id, pos, dir, t, time, &h)) {
      V tr = rw_exp_neg(sigma_t * h.t);
      float pdf = dot(pmf, tr);
      if (!(pdf > 1.e-30f)) break;
      throughput *= tr / pdf;
      if (!rw_finite3(throughput)) break;
      *gain = vmin(rgb(64.f), vmax(rgb(0), throughput));

      V p_exit = pos + dir * h.t;
      if (sp_mode) {
        V sn = pt_sphere_hit_frame(w->spheres, h.tri, time, dir, &p_exit);
        V facet = dot(sn, dir) >= 0.f ? sn : -sn;
        return (SkinPoint){p_exit, facet, facet};
      }
      Face f = face(w, h, time);
      Triangle tri = f.t;
      V facet = dot(tri.g, dir) >= 0.f ? tri.g : -tri.g;
      V n = dot(f.normal, facet) >= 0.f ? f.normal : -f.normal;
      if (m->maps.y) {
        V2 st = tri.st + h.u * tri.u + h.v * tri.v;
        UV uv = footprint(st, tri.u, tri.v, tri.edge, tri.other, dir, m->maps.w, width, basis(dir));
        Axes tb = tangent(n, tri.tx, tri.ty);
        V q = 2.f * read_map(w, m->maps.y, false, uv) - 1.f;
        V slope = (tb.x * q.x + tb.y * (q.y * copysignf(1.f, m->pbr.w))) * (m->detail.y / hi(.1f, q.z));
        float z = dot(slope, facet);
        if (z < 0.f) slope *= lo(1.f, -.8f * dot(n, facet) / z);
        n = unit(n + slope);
      }
      return (SkinPoint){p_exit, n, facet};
    }

    pos += dir * t;
    V tr = rw_exp_neg(sigma_t * t);
    float pdf = dot(pmf, sigma_t * tr);
    if (!(pdf > 1.e-30f)) break;
    throughput *= (sigma_s * tr) / pdf;
    if (!rw_finite3(throughput)) break;

    if (step >= 4) {
      float q = bound(peak(throughput), 0.05f, 0.95f);
      if (rw_rand(&rng) >= q) break;
      throughput /= q;
    }
    float u0 = rw_rand(&rng);
    float u1 = rw_rand(&rng);
    dir = rw_hg_dir(dir, g, u0, u1);
  }
  *gain = rgb(0);
  return at;
}
