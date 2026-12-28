// Opt-in 3D CG pass reveal-pulse composite for the Linux/Windows CPU tracer.
// Mirrors src/mac/pathtrace_reveal_mac.m and
// src/mac/shaders/pathtrace_reveal.metal.inc. Included solely by filter.c so
// no new c_sources entry or exported symbol is introduced.
#pragma once

#pragma GCC visibility push(hidden)

enum { PtRevealWords = 20, PtRevealOff = 0, PtRevealMax = 7 };

static _Thread_local PtReveal reveal_pending;
static _Thread_local bool reveal_pending_set;
static _Thread_local Scene *reveal_last_prepared;

static const char *reveal_parse(const float *p, uint64_t n, PtReveal *out) {
  memset(out, 0, sizeof *out);
  if (n == 0u) return NULL;
  if (!p || n != PtRevealWords)
    return "Scene3D pass reveal expects 0 or 20 floats";
  for (uint64_t i = 0; i < n; ++i)
    if (!isfinite(p[i])) return "non-finite Scene3D pass reveal parameter";
  const float mode_f = p[7];
  if (mode_f < 0.f || mode_f > (float)PtRevealMax || floorf(mode_f) != mode_f)
    return "invalid Scene3D pass reveal mode";
  const float edge_w = p[11], wire_w = p[15], depth_s = p[17], strength = p[18];
  if (edge_w < 0.f || wire_w < 0.f || depth_s < 0.f || strength < 0.f || strength > 1.f)
    return "invalid Scene3D pass reveal width, depth_scale or strength";
  for (int i = 8; i <= 10; ++i)
    if (p[i] < 0.f) return "Scene3D pass reveal edge_color must be non-negative";
  for (int i = 12; i <= 14; ++i)
    if (p[i] < 0.f) return "Scene3D pass reveal wire_color must be non-negative";
  const uint32_t mode = (uint32_t)mode_f;
  const float radius = p[3];
  if (mode == PtRevealOff || radius <= 0.f || strength <= 0.f) return NULL;
  const V pn = v3(p[4], p[5], p[6]);
  const float pn_len = norm(pn);
  const bool planar = pn_len > 1.e-8f;
  out->mode = mode;
  out->planar = planar;
  out->radius = radius;
  out->edge_width = edge_w;
  out->wire_width = wire_w;
  out->band_width = p[16];
  out->depth_scale = depth_s;
  out->strength = strength;
  out->origin = v3(p[0], p[1], p[2]);
  out->plane_normal = planar ? pn / pn_len : rgb(0.f);
  out->edge_color = v3(p[8], p[9], p[10]);
  out->wire_color = v3(p[12], p[13], p[14]);
  return NULL;
}

void pt_reveal_clear_pending(void) {
  memset(&reveal_pending, 0, sizeof reveal_pending);
  reveal_pending_set = false;
}

const char *pt_reveal_pending(const float *p, uint64_t n) {
  pt_reveal_clear_pending();
  PtReveal parsed;
  const char *err = reveal_parse(p, n, &parsed);
  if (err) return err;
  reveal_pending = parsed;
  reveal_pending_set = true;
  return NULL;
}

void pt_reveal_reset(Scene *s) {
  memset(&s->reveal, 0, sizeof s->reveal);
  if (reveal_last_prepared == s) reveal_last_prepared = NULL;
}

void pt_reveal_commit(Scene *s) {
  if (reveal_pending_set) {
    s->reveal = reveal_pending;
    pt_reveal_clear_pending();
  } else {
    reveal_last_prepared = s;
  }
}

const char *pt_reveal_stage(const float *p, uint64_t n) {
  if (reveal_last_prepared)
    memset(&reveal_last_prepared->reveal, 0, sizeof reveal_last_prepared->reveal);
  PtReveal parsed;
  const char *err = reveal_parse(p, n, &parsed);
  if (err) return err;
  if (reveal_last_prepared) reveal_last_prepared->reveal = parsed;
  return NULL;
}

static inline V reveal_smooth3(float a, float b, V t) {
  return v3(smooth(a, b, t.x), smooth(a, b, t.y), smooth(a, b, t.z));
}

// Exact analytical screen-space barycentric distance via ray-plane differentials.
static inline float reveal_wireframe(V a, V e1, V e2, V ng, float bu, float bv,
                                     V eye, V axis, V du_dx, V du_dy, float wire_px) {
  const float denom = dot(ng, ng);
  if (denom <= 1.e-20f) return 0.f;
  const float inv_denom = 1.f / denom;
  const float num = dot(a - eye, ng);
  const float dna = dot(axis, ng);
  if (fabsf(dna) <= 1.e-12f) return 0.f;
  const V bc3 = v3(1.f - bu - bv, bu, bv);
  const V dx = axis + du_dx, dy = axis + du_dy;
  const float dnx = dot(dx, ng), dny = dot(dy, ng);
  const bool ok_x = (dnx * dna) > 0.f && fabsf(dnx) > 1.e-9f * fabsf(dna);
  const bool ok_y = (dny * dna) > 0.f && fabsf(dny) > 1.e-9f * fabsf(dna);
  const V hit_rel = eye + axis * (num / dna) - a;
  const V rx = ok_x ? (eye + dx * (num / dnx) - a) : hit_rel;
  const V ry = ok_y ? (eye + dy * (num / dny) - a) : hit_rel;
  const float bxy = dot(cross(rx, e2), ng) * inv_denom;
  const float bxz = dot(cross(e1, rx), ng) * inv_denom;
  const V bx = v3(1.f - bxy - bxz, bxy, bxz);
  const float byy = dot(cross(ry, e2), ng) * inv_denom;
  const float byz = dot(cross(e1, ry), ng) * inv_denom;
  const V by = v3(1.f - byy - byz, byy, byz);
  const V dbx = bx - bc3, dby = by - bc3;
  const V fw = sqrt3(vmax(dbx * dbx + dby * dby, rgb(1.e-12f)));
  const V dist_px = vmax(bc3, rgb(0.f)) / fw;
  const float hw = hi(wire_px, 0.2f) * 0.5f;
  const V cov = rgb(1.f) - reveal_smooth3(hi(0.f, hw - 0.45f), hw + 0.55f, dist_px);
  const float thin = lo(wire_px, 1.f);
  const V span_px = rgb(1.f) / fw;
  const V dens_t = reveal_smooth3(2.f, 8.5f, span_px);
  const V density = rgb(0.04f) + (rgb(1.f) - rgb(0.04f)) * dens_t;
  const V w3 = cov * density * thin;
  return peak(w3);
}

static inline V reveal_safe_normal(V guide_n, V geo_n) {
  const V gn = finite3(guide_n) ? guide_n : rgb(0.f);
  // Guide packs fiber tangent orientation when z < -1.25.
  if (gn.z >= -1.25f && dot(gn, gn) > 1.e-6f) return unit(gn);
  const V fg = finite3(geo_n) ? geo_n : rgb(0.f);
  return dot(fg, fg) > 1.e-6f ? unit(fg) : v3(0.f, 1.f, 0.f);
}

static inline float reveal_pulse_rim(float dist, float center, float width) {
  const float t = (dist - center) / width;
  return 0.72f * expf(-sq(t) * 5.f) + 0.28f * expf(-sq(t));
}

typedef struct {
  const Exposure *e;
  const PtReveal *rev;
  Lens lens;
  V du_dx, du_dy, key_dir;
} RevealJob;

static void reveal_row(void *ptr, unsigned row_idx) {
  static const float rgss[4][2] = {
    {0.125f, 0.375f}, {0.625f, 0.125f},
    {0.875f, 0.625f}, {0.375f, 0.875f},
  };
  const RevealJob *job = ptr;
  const Exposure *e = job->e;
  const World *world = e->world;
  const PtReveal *rev = job->rev;
  const Lens lens = job->lens;
  const unsigned w = e->width, h = e->height;
  const unsigned py = e->roi_y + row_idx;
  const uint32_t mode = rev->mode;
  const bool need_wire = (mode == 1u || mode == 7u);
  const bool planar = rev->planar;
  const float radius = rev->radius;
  const float band = rev->band_width;
  const float ew = hi(rev->edge_width, 1.e-4f);
  const float strength = sat(rev->strength);
  const uint32_t tick = (uint32_t)world->c[BS_CAM_SAMPLE_TICK];

  for (unsigned px = e->roi_x; px < e->roi_x + e->roi_w; ++px) {
    const size_t pixel = (size_t)py * w + px;
    const V4 b4 = e->output[pixel];
    const V beauty = vmax(finite3(b4.xyz) ? b4.xyz : rgb(0.f), rgb(0.f));

    float inside_sum = 0.f, rim_sum = 0.f, wire_sum = 0.f;
    float z_sum = 0.f, d_sum = 0.f, hits = 0.f;
    V geo_n_sum = rgb(0.f);

    for (unsigned s = 0u; s < 4u; ++s) {
      const V axis = axis_ray(lens, (float)px + rgss[s][0], (float)py + rgss[s][1], (int)w, (int)h);
      const V dir = unit(axis);
      if (world->alpha)
        pt_set_coverage_key(hash32((uint32_t)pixel * 4u + s + tick * 0x9e3779b9u));
      const Hit hit = pt_hit(world, (Ray){lens.eye, dir}, 0.5f, Primary | SkipNullMedium, 0.f, FLT_MAX);
      if (!found(hit)) continue;

      hits += 1.f;
      const V wp = lens.eye + dir * hit.t;
      z_sum += hit.t * dot(dir, lens.fwd);
      const float d = planar ? dot(wp - rev->origin, rev->plane_normal) : norm(wp - rev->origin);
      d_sum += d;

      const float lead = 1.f - smooth(radius - ew * 0.5f, radius + ew * 0.5f, d);
      float rim = rev->edge_width > 0.f ? reveal_pulse_rim(d, radius, ew) : 0.f;
      float inside = lead;
      if (band > 0.f) {
        const float tail_pos = radius - band;
        const float trail = smooth(tail_pos - ew * 0.5f, tail_pos + ew * 0.5f, d);
        inside = lead * trail;
        if (rev->edge_width > 0.f && (planar || tail_pos > -ew * 2.f))
          rim = hi(rim, 0.65f * reveal_pulse_rim(d, tail_pos, ew * 1.05f));
      }
      inside_sum += inside;
      rim_sum += rim;

      if (pt_is_sphere_hit(world, hit.id)) {
        V sp_pos = wp;
        V gn = pt_sphere_hit_frame(world->spheres, hit.tri, 0.5f, -dir, &sp_pos);
        if (dot(gn, dir) > 0.f) gn = -gn;
        geo_n_sum += gn;
      } else {
        const Object *o = world->objects + hit.id;
        const Mesh *mesh = o->canopy ? o->canopy : world->bank->meshes + o->mesh;
        const Span span = mesh->span;
        if ((span.count & GroomBit) == 0u) {
          const float *vb = mesh->posed ? mesh->posed : world->bank->vertices + 8ull * span.start;
          const uint32_t *tri = world->bank->indices + span.index + 3ull * hit.tri;
          const V la = vertex(vb + 8ull * tri[0], span.count, 0.5f);
          const V lb = vertex(vb + 8ull * tri[1], span.count, 0.5f);
          const V lc = vertex(vb + 8ull * tri[2], span.count, 0.5f);
          const Pose pose = at_time(o, 0.5f);
          const V wa = point(pose, la), wb = point(pose, lb), wc = point(pose, lc);
          const V e1 = wb - wa, e2 = wc - wa, ng = cross(e1, e2);
          const float ng2 = dot(ng, ng);
          V gn = ng2 > 1.e-20f ? ng * (1.f / sqrtf(ng2)) : -dir;
          if (dot(gn, dir) > 0.f) gn = -gn;
          geo_n_sum += gn;
          if (need_wire)
            wire_sum += reveal_wireframe(wa, e1, e2, ng, hit.u, hit.v,
                                         lens.eye, axis, job->du_dx, job->du_dy, rev->wire_width);
        } else {
          geo_n_sum += -dir;
        }
      }
    }

    if (hits <= 0.f) continue;

    const float inv_hits = 1.f / hits;
    const float inside_avg = inside_sum * 0.25f;
    const float rim_avg = rim_sum * 0.25f;
    const float wire_avg = wire_sum * inv_hits;
    const float z_avg = z_sum * inv_hits;
    const float d_avg = d_sum * inv_hits;

    const Guide *g = &e->guide[pixel];
    const V alb = clip(finite3(g->tint) ? g->tint : rgb(0.f));
    const float rough = isfinite(g->rough) ? (g->rough < 0.f ? 0.f : sat(g->rough)) : 0.5f;
    const V n = reveal_safe_normal(g->normal, geo_n_sum * inv_hits);
    const V view_dir = unit(-axis_ray(lens, (float)px + 0.5f, (float)py + 0.5f, (int)w, (int)h));

    const float a_lum = hi(lum(alb), 0.14f);
    const float b_lum = lum(beauty);
    const float irrad = bound(b_lum / a_lum, 0.f, 2.2f);
    const float ndl = sat(dot(n, job->key_dir) * 0.65f + 0.35f);
    const float hemi = lerp(0.20f, 0.82f, n.y * 0.5f + 0.5f);
    const float ao_proxy = bound(sqrtf(irrad * 0.75f + 0.04f), 0.26f, 1.15f);
    const float studio = (0.58f * ndl + 0.42f * hemi) * ao_proxy;
    const float shade = lerp(studio, irrad * 0.72f + 0.05f, 0.42f);
    const V clay_rgb = v3(0.32f, 0.305f, 0.285f) * shade;

    const float fv = sat(1.f - fabsf(dot(n, view_dir)));
    const float fresnel = fv * fv * fv;
    const V wire_base = clay_rgb * 0.10f + rev->wire_color * (fresnel * 0.05f);
    const V wire_rgb = wire_base + rev->wire_color * (wire_avg * (1.f + 0.55f * rim_avg));
    const V norm_rgb = clip(0.5f * n + rgb(0.5f));
    const V depth_rgb = rgb(1.f / (1.f + hi(z_avg, 0.f) * hi(rev->depth_scale, 1.e-5f)));

    V pass_rgb = beauty;
    if (mode == 1u) pass_rgb = wire_rgb;
    else if (mode == 2u) pass_rgb = clay_rgb;
    else if (mode == 3u) pass_rgb = norm_rgb;
    else if (mode == 4u) pass_rgb = alb;
    else if (mode == 5u) pass_rgb = rgb(rough);
    else if (mode == 6u) pass_rgb = depth_rgb;
    else if (mode == 7u) {
      const float raw = hi(0.f, radius - d_avg) * (1.f / 3.f);
      const float phase = band > 0.f ? sat((radius - d_avg) / band) : (raw - floorf(raw));
      const float t1 = smooth(0.26f, 0.38f, phase);
      const float t2 = smooth(0.58f, 0.70f, phase);
      const float w_wire = 1.f - t1;
      const float w_clay = t1 * (1.f - t2);
      float w_norm = t2;
      if (band <= 0.f) {
        const float t3 = smooth(0.84f, 0.96f, phase);
        w_norm *= (1.f - t3);
        pass_rgb = w_wire * wire_rgb + w_clay * clay_rgb + w_norm * norm_rgb + t3 * beauty;
      } else {
        pass_rgb = w_wire * wire_rgb + w_clay * clay_rgb + w_norm * norm_rgb;
      }
    }

    V out_rgb = mix(beauty, pass_rgb, inside_avg * strength) + rev->edge_color * (rim_avg * strength);
    out_rgb = vmin(vmax(finite3(out_rgb) ? out_rgb : rgb(0.f), rgb(0.f)), rgb(65000.f));
    e->output[pixel] = (V4){out_rgb.x, out_rgb.y, out_rgb.z, b4.w};
  }
}

void pt_reveal_apply(const Exposure *e, const PtReveal *rev) {
  if (!e || !rev || rev->mode == PtRevealOff || !e->guide || !e->roi_w || !e->roi_h) return;
  const Lens lens = pt_lens(e->world->c, 0.5f);
  const float step = 2.f * lens.slope / (float)e->height;
  RevealJob job = {
    .e = e,
    .rev = rev,
    .lens = lens,
    .du_dx = lens.right * step,
    .du_dy = -lens.up * step,
    .key_dir = unit(v3(0.45f, 0.78f, 0.43f)),
  };
  bs_rows(e->roi_h, reveal_row, &job);
}

#pragma GCC visibility pop
