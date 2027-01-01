// Hermetic C23 unit tests for src/linux/trace/fire/* (Linux CPU plume solver).
// Includes refine.c directly so the static Planck emission fit is tested
// without exposing it outside the translation unit; links the remaining fire
// units and src/linux/rows.c with deterministic stubs for tracer hooks.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "src/linux/trace/air.h"
#include "src/linux/trace/fire/clock.h"
#include "src/linux/trace/fire/refine.c"

uint16_t pt_sobol[1024][NetAxes];
static V g_stub_vis = {1.f, 1.f, 1.f};
static Response g_stub_eval = {{.25f, .25f, .25f}, {.5f, .5f, .5f}, 1.f};

V pt_tex(const Maps *maps, float binding, bool color, V2 uv, V2 dx, V2 dy) {
  (void)maps; (void)binding; (void)color; (void)uv; (void)dx; (void)dy;
  return rgb(1.f);
}
bool pt_mesh(Mesh *mesh, const float *v, const uint32_t *indices) {
  (void)mesh; (void)v; (void)indices;
  return true;
}
float pt_air(const float *c, V p, V d, float length, unsigned seed) {
  (void)c; (void)p; (void)d; (void)length; (void)seed;
  return 1.f;
}
Response pt_eval(const Lobes *l, V dir) {
  (void)l; (void)dir;
  return g_stub_eval;
}
float pt_fiber_exit(const World *w, const Surface *s, const Material *m,
                    Ray r, float time, float end, unsigned mask) {
  (void)w; (void)s; (void)m; (void)r; (void)time; (void)end; (void)mask;
  return 0.f;
}
V pt_visibility_from(const World *w, V p, V d, float length, float time,
                     float start, unsigned ignore) {
  (void)w; (void)p; (void)d; (void)length; (void)time; (void)start; (void)ignore;
  return g_stub_vis;
}
Chord pt_thermal_chord(const float *c, Ray r, float end) {
  Chord h = {0.f, lo(end, c[BS_CAM_AIR_DISTANCE])};
  if (!c[BS_CAM_AIR_BOX_ENABLED]) return h;
  V q = load3(c + BS_CAM_AIR_BOX_X) - r.o, size = load3(c + BS_CAM_AIR_BOX_HX);
  for (unsigned k = 0; k < 3; k++) {
    if (fabsf(r.d[k]) < 1.e-24f) {
      if (fabsf(q[k]) > size[k]) return (Chord){0.f, 0.f};
      continue;
    }
    float a = (q[k] - size[k]) / r.d[k], b = (q[k] + size[k]) / r.d[k];
    h.start = hi(h.start, lo(a, b));
    h.end = lo(h.end, hi(a, b));
  }
  return h;
}

static unsigned g_checks = 0, g_tests = 0;
#define CHECK(cond) do { \
  g_checks++; \
  if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } \
} while (0)

static bool finite4(V4 v) {
  return isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
}
static bool same_bits_f(float a, float b) {
  uint32_t ua = 0, ub = 0;
  memcpy(&ua, &a, sizeof ua); memcpy(&ub, &b, sizeof ub);
  return ua == ub;
}
static bool same_bits_v(V a, V b) {
  return same_bits_f(a.x, b.x) && same_bits_f(a.y, b.y) && same_bits_f(a.z, b.z);
}
static size_t state_bytes(const Fire *f) {
  return (4u + (unsigned)f->fuel + (unsigned)f->ash) * sizeof(V4) * volume(f->box.n);
}

static Fire *make_fire(Size3 n, bool fuel, bool ash) {
  Fire *f = calloc(1, sizeof *f);
  CHECK(f != NULL);
  f->box = (Domain){.o = v3(-1.f, 0.f, -1.f), .pitch = v3(.25f, .25f, .25f), .n = n};
  f->base = v3(0.f, .25f, 0.f); f->velocity = v3(0.f, 1.5f, 0.f); f->radiance = rgb(1.f);
  f->radius = .35f; f->turbulence = .4f; f->height = 1.5f; f->soot = 1.2f;
  f->hz = TickHz; f->dt = 1.f / (float)TickHz; f->seed = 17u;
  f->fuel = fuel; f->ash = ash; f->limit = Anchors;
  size_t count = volume(n), fields = 4u + (unsigned)fuel + (unsigned)ash;
  f->surface = calloc(count, sizeof(V4));
  f->scatter = calloc(count, sizeof(V4));
  f->predicted = calloc(count * 4u, sizeof(V4));
  f->rhs = calloc(count * 3u, sizeof(float));
  CHECK(f->surface && f->scatter && f->predicted && f->rhs);
  for (int i = 0; i < 2; i++) {
    State *s = f->state + i;
    s->block = calloc(count, fields * sizeof(V4));
    f->heat[i] = calloc(8u * count, sizeof(V4));
    CHECK(s->block && f->heat[i]);
    s->wind = s->block; s->gas = s->wind + count;
    s->a = s->gas + count; s->b = s->a + count;
    if (fuel) s->skin = s->b + count;
    if (ash) s->ash = s->skin + count;
  }
  f->lamps = (n.x / 4u) * (n.y / 4u) * (n.z / 4u);
  if (f->lamps) { f->lights = calloc(f->lamps, sizeof(Coal)); CHECK(f->lights); }
  f->mixed = f->predicted + count; f->spin = f->mixed + count; f->motion = f->spin + count;
  f->pressure[0] = f->rhs + count; f->pressure[1] = f->rhs + 2u * count;
  return f;
}

static void free_fire(Fire *f) {
  if (!f) return;
  free(f->surface); free(f->predicted); free(f->rhs); free(f->scatter); free(f->lights);
  for (int i = 0; i < 2; i++) { free(f->state[i].block); free(f->heat[i]); }
  for (int i = 0; i < Anchors; i++) free(f->saved[i].block);
  free(f);
}

static void check_state_finite(const Fire *f, const State *s) {
  for (size_t i = 0, count = volume(f->box.n); i < count; i++) {
    CHECK(finite4(s->wind[i]) && finite4(s->gas[i]) && finite4(s->a[i]) && finite4(s->b[i]));
    if (s->skin) CHECK(finite4(s->skin[i]));
    if (s->ash) CHECK(finite4(s->ash[i]));
  }
}

static V ref_carbon(float t) {
  float inv = 1 / lerp(1190, 2310, t);
  float red = expf(23587 * (1.f / 2310 - inv));
  return red * v3(1, 2.024f * expf(-3757 * inv), 4.12f * expf(-9320 * inv));
}
static V ref_jet(float t) {
  float inv = 1 / lerp(1170, 2945, t);
  return expf(23587 * (1.f / 2945 - inv)) * v3(1, 2.024f * expf(-3757 * inv), 4.12f * expf(-9320 * inv));
}

static void test_planck_fit(void) {
  g_tests++;
  V prev_c = rgb(0.f), prev_j = rgb(0.f);
  float prev_gr = 0.f, prev_br = 0.f;
  for (unsigned i = 0; i <= 256; i++) {
    float t = (float)i / 256.f;
    V c = carbon(t), j = planck_rgb(k_jet_min_k, k_jet_max_k, t);
    CHECK(same_bits_v(c, ref_carbon(t)) && same_bits_v(c, planck_rgb(k_carbon_min_k, k_carbon_max_k, t)));
    CHECK(same_bits_v(j, ref_jet(t)) && finite3(c) && finite3(j));
    CHECK(c.x > c.y && c.y > c.z && c.z > 0.f);
    CHECK(j.x > j.y && j.y > j.z && j.z > 0.f);
    float gr = c.y / c.x, br = c.z / c.x;
    if (i > 0) {
      CHECK(c.x > prev_c.x && c.y > prev_c.y && c.z > prev_c.z);
      CHECK(j.x > prev_j.x && j.y > prev_j.y && j.z > prev_j.z);
      CHECK(gr > prev_gr && br > prev_br);
    }
    prev_c = c; prev_j = j; prev_gr = gr; prev_br = br;
  }
  V cp = carbon(1.f), jp = planck_rgb(k_jet_min_k, k_jet_max_k, 1.f);
  CHECK(cp.x == 1.f && jp.x == 1.f);
  CHECK(jp.y / jp.x > cp.y / cp.x && jp.z / jp.x > cp.z / cp.x);
}

static void test_refine_modes_and_bounds(void) {
  g_tests++;
  Size3 n = {4, 4, 4};
  size_t count = volume(n), fine = 8u * count;
  Fire *f = make_fire(n, false, false);
  Instant at = {f->state, f->state + 1, .1f, .5f, 6u};

  // Below-threshold gas produces exact zero emission and absorption.
  for (size_t i = 0; i < count; i++)
    f->state[0].gas[i] = f->state[1].gas[i] = (V4){.5f, .00004f, .00004f, .1f};
  fire_refine(f, at, 0);
  for (size_t i = 0; i < fine; i++) {
    V4 q = f->heat[0][i];
    CHECK(q.x == 0.f && q.y == 0.f && q.z == 0.f && q.w == 0.f);
  }

  // Hot gas and advected rest maps: plume, sheet, and burst-jet sheet modes.
  for (size_t i = 0; i < count; i++) {
    float u = (float)(i % 7) / 6.f;
    f->state[0].gas[i] = (V4){.3f + .2f * u, .2f + .3f * u, .15f + .5f * u, .1f * u};
    f->state[1].gas[i] = (V4){.25f + .3f * u, .25f + .2f * u, .2f + .6f * u, .2f * u};
    f->state[0].wind[i] = (V4){.1f, .8f, -.1f, .6f + .3f * u};
    f->state[1].wind[i] = (V4){.2f, 1.f, .05f, .7f + .2f * u};
    f->state[0].a[i] = (V4){.05f * u, -.03f, .02f, 0.f};
    f->state[1].a[i] = (V4){.09f * u, -.06f, .04f, 0.f};
    f->state[0].b[i] = (V4){-.04f, .07f * u, .01f, 0.f};
    f->state[1].b[i] = (V4){-.08f, .11f * u, .03f, 0.f};
  }
  const float breakups[3] = {0.f, .75f, 1.f};
  const unsigned jets[3] = {0u, 0u, 1u};
  for (int m = 0; m < 3; m++) {
    f->breakup = breakups[m]; f->jets = jets[m]; f->radiance = rgb(1.f); f->soot = 1.5f;
    fire_refine(f, at, 0);
    fire_refine(f, at, 1);
    CHECK(memcmp(f->heat[0], f->heat[1], fine * sizeof(V4)) == 0);
    float max_emit = 0.f, max_abs = 0.f;
    for (size_t i = 0; i < fine; i++) {
      V4 q = f->heat[0][i];
      CHECK(finite4(q) && q.x >= 0.f && q.y >= 0.f && q.z >= 0.f && q.w >= 0.f);
      CHECK(q.x <= 65000.f && q.y <= 65000.f && q.z <= 65000.f && q.w <= 65000.f);
      max_emit = hi(max_emit, peak(q.xyz)); max_abs = hi(max_abs, q.w);
    }
    CHECK(max_emit > 0.f && max_abs > 0.f);
  }

  // Extreme radiance/soot clamps cleanly at 65000.
  f->breakup = 0.f; f->jets = 0u; f->radiance = rgb(1.e6f); f->soot = 1.e6f;
  fire_refine(f, at, 0);
  bool hit_emit = false, hit_abs = false;
  for (size_t i = 0; i < fine; i++) {
    V4 q = f->heat[0][i];
    CHECK(finite4(q) && q.x <= 65000.f && q.y <= 65000.f && q.z <= 65000.f && q.w <= 65000.f);
    hit_emit |= q.x == 65000.f; hit_abs |= q.w == 65000.f;
  }
  CHECK(hit_emit && hit_abs);

  // Staggered rest-map reset phases (0, 12, 24) and blend endpoints.
  f->radiance = rgb(1.f); f->soot = 1.f; f->breakup = .5f;
  const unsigned steps[3] = {0u, 12u, 24u};
  const float blends[3] = {0.f, .5f, 1.f};
  for (int si = 0; si < 3; si++)
    for (int bi = 0; bi < 3; bi++) {
      Instant p = {f->state, f->state + 1, (float)steps[si] / 60.f, blends[bi], steps[si]};
      fire_refine(f, p, 0); fire_refine(f, p, 1);
      CHECK(memcmp(f->heat[0], f->heat[1], fine * sizeof(V4)) == 0);
      for (size_t i = 0; i < fine; i++) CHECK(finite4(f->heat[0][i]));
    }
  free_fire(f);
}

static double div_l2(Size3 n, const V4 *w) {
  double acc = 0.0;
  for (unsigned z = 1; z + 1 < n.z; z++)
    for (unsigned y = 1; y + 1 < n.y; y++)
      for (unsigned x = 1; x + 1 < n.x; x++) {
        Near h = around(n, index3(n, x, y, z), x, y, z);
        float d = .5f * ((w[h.r].x - w[h.l].x) + (w[h.t].y - w[h.b].y) + (w[h.k].z - w[h.f].z));
        acc += (double)d * (double)d;
      }
  return acc;
}

static void check_wall_normals(Size3 n, const V4 *w) {
  for (unsigned z = 0; z < n.z; z++)
    for (unsigned y = 0; y < n.y; y++)
      for (unsigned x = 0; x < n.x; x++) {
        V4 v = w[index3(n, x, y, z)];
        CHECK(finite4(v));
        if (!x || x + 1 == n.x) CHECK(v.x == 0.f);
        if (!y || y + 1 == n.y) CHECK(v.y == 0.f);
        if (!z || z + 1 == n.z) CHECK(v.z == 0.f);
      }
}

static void test_pressure_projection_and_boundaries(void) {
  g_tests++;
  Size3 n = {8, 8, 8};
  Fire *f = make_fire(n, false, false);
  Slab s = {.f = f, .before = f->state, .after = f->state + 1, .begin = 0, .end = n.z, .tick = 1};

  fire_rhs(&s);
  for (unsigned k = 0; k < 12; k++) fire_pressure(&s, k);
  fire_project(&s);
  for (size_t i = 0; i < volume(n); i++) {
    V4 v = s.after->wind[i];
    CHECK(f->rhs[i] == 0.f && f->pressure[0][i] == 0.f);
    CHECK(v.x == 0.f && v.y == 0.f && v.z == 0.f && v.w == 0.f);
  }

  for (unsigned z = 0; z < n.z; z++)
    for (unsigned y = 0; y < n.y; y++)
      for (unsigned x = 0; x < n.x; x++) {
        V p = v3((float)x - 3.5f, (float)y - 3.5f, (float)z - 3.5f);
        f->motion[index3(n, x, y, z)] = v4(walls(n, p * .4f, x, y, z), .25f);
      }
  double before = div_l2(n, f->motion);
  fire_rhs(&s);
  for (unsigned k = 0; k < 12; k++) fire_pressure(&s, k);
  fire_project(&s);
  CHECK(before > 0.0 && div_l2(n, s.after->wind) < before * .5);
  check_wall_normals(n, s.after->wind);

  // Solid obstacle holds zero pressure and zero projected wind.
  unsigned obs = index3(n, 3, 3, 3);
  f->surface[obs].x = 1.f;
  fire_rhs(&s);
  for (unsigned k = 0; k < 12; k++) fire_pressure(&s, k);
  fire_project(&s);
  V4 ov = s.after->wind[obs];
  CHECK(f->pressure[0][obs] == 0.f && ov.x == 0.f && ov.y == 0.f && ov.z == 0.f && ov.w == 0.f);
  check_wall_normals(n, s.after->wind);

  // Degenerate zero-radius burst at tick 0 and burst-jet expansion stay finite.
  f->radius = 0.f; f->burst = 2.5f; f->breakup = .5f; s.tick = 0;
  fire_rhs(&s);
  for (size_t i = 0; i < volume(n); i++) CHECK(isfinite(f->rhs[i]));
  f->jets = 1u;
  for (size_t i = 0; i < volume(n); i++) f->rhs[i] = .5f;
  fire_rhs(&s);
  for (size_t i = 0; i < volume(n); i++) CHECK(isfinite(f->rhs[i]));
  free_fire(f);

  // Tiny grids covering both fast-path (n.x == 2) and fallback stencils.
  const Size3 dims[5] = {{1, 1, 1}, {2, 2, 2}, {2, 3, 3}, {3, 2, 4}, {4, 4, 1}};
  for (int d = 0; d < 5; d++) {
    Fire *g = make_fire(dims[d], false, false);
    for (size_t i = 0; i < volume(dims[d]); i++)
      g->motion[i] = (V4){.3f * (float)(i + 1), -.2f, .1f, .5f};
    Slab gs = {.f = g, .before = g->state, .after = g->state + 1, .begin = 0, .end = dims[d].z, .tick = 1};
    fire_rhs(&gs);
    for (unsigned k = 0; k < 4; k++) fire_pressure(&gs, k);
    fire_project(&gs);
    check_wall_normals(dims[d], gs.after->wind);
    free_fire(g);
  }
}

static void test_flow_predict_react_and_degenerate(void) {
  g_tests++;
  Size3 n = {6, 6, 6};
  size_t count = volume(n);
  Fire *f = make_fire(n, true, true);
  f->box.o = v3(-.75f, 0.f, -.75f); f->base = v3(0.f, .375f, 0.f);
  for (size_t i = 0; i < count; i++) {
    f->state[0].wind[i] = (V4){.1f, .5f, -.1f, .2f};
    f->state[0].a[i] = (V4){.4f, .4f, .4f, 0.f};
    f->state[0].b[i] = (V4){.3f, .3f, .3f, 0.f};
  }
  Slab s = {.f = f, .before = f->state, .after = f->state + 1, .begin = 0, .end = n.z, .tick = 12};
  fire_predict(&s);
  for (size_t i = 0; i < count; i++) {
    CHECK(s.after->b[i].x == 0.f && s.after->b[i].y == 0.f && s.after->b[i].z == 0.f);
    CHECK(finite4(s.after->a[i]) && norm(s.after->a[i].xyz) > 0.f);
  }
  s.tick = 24;
  fire_predict(&s);
  for (size_t i = 0; i < count; i++) {
    CHECK(s.after->a[i].x == 0.f && s.after->a[i].y == 0.f && s.after->a[i].z == 0.f);
    CHECK(finite4(s.after->b[i]) && norm(s.after->b[i].xyz) > 0.f);
  }

  // Cold plume: smoke without heat release.
  f->radiance = rgb(0.f); s.tick = 1;
  fire_predict(&s); fire_react(&s);
  float max_smoke = 0.f;
  for (size_t i = 0; i < count; i++) {
    CHECK(finite4(s.after->gas[i]) && s.after->gas[i].z == 0.f);
    max_smoke = hi(max_smoke, s.after->gas[i].y);
  }
  CHECK(max_smoke > 0.f);

  // Hot plume with obstacle, fuel, and ash drift.
  f->radiance = rgb(1.f);
  unsigned obs = index3(n, 2, 2, 2), leaf = index3(n, 3, 1, 3);
  f->surface[obs] = (V4){1.f, 0.f, 0.f, FLT_MAX};
  f->surface[leaf] = (V4){0.f, .2f, .8f, 0.f};
  f->state[0].skin[leaf] = (V4){.8f, .6f, .1f, .2f};
  fire_predict(&s); fire_react(&s);
  CHECK(s.after->gas[obs].x == 0.f && s.after->gas[obs].y == 0.f &&
        s.after->gas[obs].z == 0.f && s.after->gas[obs].w == 0.f);
  CHECK(s.after->skin[obs].y == 0.f && s.after->ash[obs].w == 0.f);
  CHECK(s.after->skin[leaf].y > .6f && s.after->skin[leaf].w > .2f && s.after->ash[leaf].w > 0.f);
  for (size_t i = 0; i < count; i++) {
    CHECK(finite4(s.after->gas[i]) && finite4(f->motion[i]));
    CHECK(s.after->gas[i].y >= 0.f && s.after->gas[i].y <= 6.f);
    CHECK(s.after->gas[i].w >= 0.f && s.after->gas[i].w <= 1.f);
  }

  // Burst and burst-jet injection (one active stream, one future stream).
  f->burst = 4.f; f->breakup = .6f;
  fire_predict(&s); fire_react(&s);
  for (size_t i = 0; i < count; i++) CHECK(finite4(s.after->gas[i]) && finite4(f->motion[i]));
  f->jets = 2u;
  f->jet[0] = (Jet){(V4){.4f, .6f, 0.f, .3f}, (V4){0.f, .1f, 0.f, 0.f}, (V4){.3f, 0.f, .2f, 2.f}};
  f->jet[1] = (Jet){(V4){-.4f, .6f, 0.f, 0.f}, (V4){0}, (V4){.2f, 5.f, 6.f, 1.f}};
  fire_predict(&s); fire_react(&s);
  float max_rhs = 0.f;
  for (size_t i = 0; i < count; i++) {
    CHECK(finite4(s.after->gas[i]) && finite4(f->motion[i]) && isfinite(f->rhs[i]));
    max_rhs = hi(max_rhs, f->rhs[i]);
  }
  CHECK(max_rhs > 0.f);

  // Degenerate zero parameters (including cell center == base) produce no NaN/Inf.
  f->jets = 0u; f->base = center(f->box, index3(n, 3, 2, 3));
  f->radius = 0.f; f->velocity = rgb(0.f); f->height = 0.f;
  f->duration = 0.f; f->dt = 0.f; f->burst = 3.f; s.tick = 0;
  fire_predict(&s); fire_react(&s);
  for (size_t i = 0; i < count; i++)
    CHECK(finite4(s.after->gas[i]) && finite4(f->motion[i]) && isfinite(f->rhs[i]));
  free_fire(f);
}

static void test_clock_determinism_and_checkpoints(void) {
  g_tests++;
  Fire *a = make_fire((Size3){8, 8, 8}, false, false);
  Fire *b = make_fire((Size3){8, 8, 8}, false, false);
  a->burst = b->burst = 2.f; a->breakup = b->breakup = .4f;
  CHECK(fire_advance(a, 10) == NULL && fire_advance(b, 10) == NULL);
  CHECK(a->step == 10 && b->step == 10);
  size_t bytes = state_bytes(a);
  CHECK(memcmp(a->state[0].block, b->state[0].block, bytes) == 0);
  CHECK(memcmp(a->state[1].block, b->state[1].block, bytes) == 0);
  check_state_finite(a, a->state); check_state_finite(a, a->state + 1);

  CHECK(fire_advance(a, 10) == NULL && memcmp(a->state[0].block, b->state[0].block, bytes) == 0);
  CHECK(fire_advance(a, 0) == NULL && a->step == 0);
  for (size_t i = 0; i < bytes; i++) {
    CHECK(((const unsigned char *)a->state[0].block)[i] == 0);
    CHECK(((const unsigned char *)a->state[1].block)[i] == 0);
  }
  free_fire(a); free_fire(b);

  // Checkpoint across Period (48): 52 -> 50 reuses anchor 48; 50 -> 48 restarts before 48.
  Size3 sn = {4, 4, 4};
  Fire *run = make_fire(sn, false, false), *ref50 = make_fire(sn, false, false), *ref48 = make_fire(sn, false, false);
  run->box.o = ref50->box.o = ref48->box.o = v3(-.5f, 0.f, -.5f);
  CHECK(fire_advance(run, 52) == NULL && run->step == 52);
  CHECK(run->tick[1 % run->limit] == Period && run->saved[1 % run->limit].block != NULL);
  CHECK(fire_advance(ref50, 50) == NULL && fire_advance(ref48, 48) == NULL);
  size_t sbytes = state_bytes(run);
  CHECK(fire_advance(run, 50) == NULL && run->step == 50);
  CHECK(memcmp(run->state[0].block, ref50->state[0].block, sbytes) == 0);
  CHECK(memcmp(run->state[1].block, ref50->state[1].block, sbytes) == 0);
  CHECK(fire_advance(run, 48) == NULL && run->step == 48);
  CHECK(memcmp(run->state[0].block, ref48->state[0].block, sbytes) == 0);
  CHECK(memcmp(run->state[1].block, ref48->state[1].block, sbytes) == 0);
  free_fire(run); free_fire(ref50); free_fire(ref48);

  Fire *flat = make_fire((Size3){4, 4, 1}, false, false);
  CHECK(fire_advance(flat, 3) == NULL && flat->step == 3);
  check_state_finite(flat, flat->state); check_state_finite(flat, flat->state + 1);
  free_fire(flat);
}

static void test_lighting_clusters_cdf_and_scatter(void) {
  g_tests++;
  float cam[CameraWords] = {0};
  cam[8] = .2f; cam[9] = .25f; cam[10] = .3f;
  World w = {.c = cam};
  Size3 n = {8, 8, 8};
  size_t count = volume(n);
  Fire *f = make_fire(n, false, false);
  Instant at = {f->state, f->state + 1, .2f, .5f, 12u};

  CHECK(fire_lights(f, at, &w) == NULL);
  for (unsigned i = 0; i < f->lamps; i++) CHECK(f->lights[i].cdf == 0.f);
  for (size_t i = 0; i < count; i++) {
    V4 sc = f->scatter[i];
    CHECK(sc.x == 0.f && sc.y == 0.f && sc.z == 0.f && sc.w == 0.f);
  }

  for (size_t i = 0; i < count; i++) { f->state[0].gas[i].y = .4f; f->state[1].gas[i].y = .5f; }
  f->heat[0][0] = (V4){4.f, 2.f, .5f, 1.f}; f->heat[1][0] = (V4){6.f, 3.f, 1.f, 1.f};
  f->heat[0][8u * count - 1u] = f->heat[1][8u * count - 1u] = (V4){2.f, 1.f, .2f, .5f};

  Object objs[10] = {0};
  uint32_t lidx[10];
  for (unsigned i = 0; i < 10; i++) {
    lidx[i] = i;
    objs[i].open = (Pose){{v3(1, 0, 0), v3(0, 0, 1), v3(0, -1, 0)}, v3(0.f, 3.f + (float)i * .2f, 0.f)};
    objs[i].area = 1.f;
    objs[i].m.emit = (V4){(float)(i + 1), (float)(i + 1), (float)(i + 1), 0.f};
    objs[i].m.lamp.x = 1.f; objs[i].m.finish.w = 2.f;
    objs[i].m.cone = (V4){.9f, .5f, 0.f, 0.f};
  }
  objs[0].m.finish.w = 6.f; objs[1].m.lamp.x = 0.f;
  objs[2].m.finish.w = 5.f; objs[3].m.finish.w = 8.f; objs[3].m.cone.y = -1.f;
  w.objects = objs; w.lights = lidx; w.light_count = 10;

  CHECK(fire_lights(f, at, &w) == NULL);
  float prev = 0.f;
  for (unsigned i = 0; i < f->lamps; i++) {
    CHECK(isfinite(f->lights[i].cdf) && f->lights[i].cdf >= prev);
    CHECK(finite3(f->lights[i].center) && finite3(f->lights[i].power));
    prev = f->lights[i].cdf;
  }
  CHECK(prev > 0.f);
  V4 *snap = malloc(count * sizeof(V4));
  CHECK(snap != NULL);
  memcpy(snap, f->scatter, count * sizeof(V4));
  for (size_t i = 0; i < count; i++)
    CHECK(finite4(snap[i]) && peak(snap[i].xyz) > 0.f && peak(snap[i].xyz) <= 65000.f);
  CHECK(fire_lights(f, at, &w) == NULL && memcmp(snap, f->scatter, count * sizeof(V4)) == 0);
  free(snap);

  objs[9].m.emit = (V4){1.e10f, 1.e10f, 1.e10f, 0.f};
  CHECK(fire_lights(f, at, &w) == NULL);
  for (size_t i = 0; i < count; i++) CHECK(finite4(f->scatter[i]) && f->scatter[i].x <= 65000.f);
  CHECK(f->scatter[0].x == 65000.f);
  free_fire(f);

  // Sub-cluster grid (dims < 4 -> lamps == 0, volume(tiles) == 0): no spurious OOM.
  w.light_count = 0;
  Fire *tiny = make_fire((Size3){2, 2, 2}, false, false);
  for (size_t i = 0; i < 8; i++) tiny->state[0].gas[i].y = tiny->state[1].gas[i].y = 1.f;
  CHECK(fire_lights(tiny, (Instant){tiny->state, tiny->state + 1, 0.f, 0.f, 0u}, &w) == NULL);
  for (size_t i = 0; i < 8; i++) CHECK(finite4(tiny->scatter[i]) && peak(tiny->scatter[i].xyz) > 0.f);
  free_fire(tiny);
}

static void test_rays_soot_flame_cone_thermal(void) {
  g_tests++;
  float cam[CameraWords] = {0};
  cam[BS_CAM_AIR_DISTANCE] = 100.f; cam[BS_CAM_AIR_BOX_ENABLED] = 1.f;
  cam[BS_CAM_AIR_BOX_Y] = 1.f;
  cam[BS_CAM_AIR_BOX_HX] = cam[BS_CAM_AIR_BOX_HY] = cam[BS_CAM_AIR_BOX_HZ] = 1.f;

  Fire *f = make_fire((Size3){4, 4, 4}, false, false);
  f->box = (Domain){.o = v3(-1.f, 0.f, -1.f), .pitch = v3(.5f, .5f, .5f), .n = {4, 4, 4}};
  World w = {.c = cam, .fire = f};
  Ray hit = {v3(0.f, 1.f, -3.f), v3(0.f, 0.f, 1.f)}, miss = {v3(5.f, 1.f, -3.f), v3(0.f, 0.f, 1.f)};
  CHECK(pt_soot(&w, miss.o, miss.d, 10.f, 0.f, .5f) == 1.f);
  CHECK(pt_soot(&w, hit.o, hit.d, 10.f, 0.f, .5f) == 1.f);

  const float sigmas[3] = {0.f, 1.e-5f, 1.5f}, E = 3.f, L = 2.f;
  size_t fine = 8u * volume(f->box.n);
  for (int si = 0; si < 3; si++) {
    float sig = sigmas[si];
    for (size_t i = 0; i < fine; i++) f->heat[0][i] = f->heat[1][i] = (V4){E, E * .5f, 0.f, sig};
    float tr_exp = expf(-sig * L);
    float em_exp = sig < 1.e-4f ? E * L * (1.f - .5f * sig * L) : E * (1.f - tr_exp) / sig;
    float tr = pt_soot(&w, hit.o, hit.d, 10.f, .3f, .5f);
    CHECK(fabsf(tr - tr_exp) < 1.e-5f);
    V weight = rgb(1.f), sum = rgb(0.f), w0 = rgb(1.f), s0 = rgb(0.f);
    pt_flame(&w, hit, 10.f, .3f, .5f, rgb(1.f), &weight, &sum);
    CHECK(fabsf(weight.x - tr_exp) < 1.e-5f && fabsf(sum.x - em_exp) < 1.e-4f);
    CHECK(fabsf(sum.y - .5f * em_exp) < 1.e-4f && sum.z == 0.f);
    pt_flame(&w, hit, 10.f, .3f, .5f, rgb(0.f), &w0, &s0);
    CHECK(same_bits_f(w0.x, tr) && s0.x == 0.f && s0.y == 0.f && s0.z == 0.f);
  }
  V wm = rgb(.7f), sm = rgb(.2f);
  pt_flame(&w, miss, 10.f, 0.f, .5f, rgb(1.f), &wm, &sm);
  CHECK(wm.x == .7f && sm.x == .2f);

  Lobes l = {.frame = {v3(1, 0, 0), v3(0, 0, 1), v3(0, 1, 0)}, .alpha = {.5f, .5f}};
  V view = v3(0.f, 1.f, 0.f);
  CHECK(pt_cone(&l, view, v3(0.f, 1.f, 0.f)) == 0.f);
  l.alpha = (V2){.01f, .01f};
  CHECK(pt_cone(&l, view, v3(0.f, 1.f, 0.f)) == 1.f && pt_cone(&l, view, v3(1.f, 0.f, 0.f)) == 0.f);
  l.alpha = (V2){.5f, .5f}; l.coat = 1.f; l.gloss = .01f;
  CHECK(pt_cone(&l, view, v3(0.f, 1.f, 0.f)) == 1.f);

  Surface surf = {.frame = l.frame, .coat_frame = l.frame, .p = v3(0.f, -2.f, 0.f), .geometric = v3(0.f, 1.f, 0.f)};
  Net net = {.seed = 7u, .sample = 3u, .white = true};
  V diff = rgb(9.f);
  World empty_w = {.c = cam, .fire = NULL};
  CHECK(peak(pt_thermal(&empty_w, &surf, &l, view, net, 0, 0.f, false, &diff)) == 0.f);
  CHECK(diff.x == 0.f && diff.y == 0.f && diff.z == 0.f);

  unsigned saved_lamps = f->lamps;
  f->lamps = 0u;
  CHECK(peak(pt_thermal(&w, &surf, &l, view, net, 0, 0.f, false, &diff)) == 0.f);
  f->lamps = saved_lamps;
  f->lights[0] = (Coal){v3(0.f, 1.f, 0.f), rgb(0.f), .01f, 0.f};
  CHECK(peak(pt_thermal(&w, &surf, &l, view, net, 0, 0.f, false, &diff)) == 0.f);

  for (size_t i = 0; i < fine; i++) f->heat[0][i] = f->heat[1][i] = (V4){0.f, 0.f, 0.f, .1f};
  f->lights[0] = (Coal){v3(0.f, 1.f, 0.f), v3(10.f, 5.f, 1.f), .01f, 16.f};
  g_stub_vis = rgb(1.f);
  V r_mid = pt_thermal(&w, &surf, &l, view, net, 0, 0.f, false, &diff);
  V r_mid2 = pt_thermal(&w, &surf, &l, view, net, 0, 0.f, false, NULL);
  V r_last = pt_thermal(&w, &surf, &l, view, net, 0, 0.f, true, NULL);
  CHECK(finite3(r_mid) && finite3(r_last) && same_bits_v(r_mid, r_mid2));
  CHECK(r_mid.x > 0.f && r_last.x > r_mid.x && diff.x > 0.f);

  g_stub_vis = rgb(0.f);
  CHECK(peak(pt_thermal(&w, &surf, &l, view, net, 0, 0.f, true, NULL)) == 0.f);
  g_stub_vis = rgb(1.f);
  surf.p = v3(0.f, 4.f, 0.f);
  CHECK(peak(pt_thermal(&w, &surf, &l, view, net, 0, 0.f, true, NULL)) == 0.f);
  surf.p = f->lights[0].center;
  CHECK(finite3(pt_thermal(&w, &surf, &l, view, net, 0, 0.f, true, NULL)));
  surf.p = f->lights[0].center + v3(1.e-6f, 0.f, 0.f);
  CHECK(finite3(pt_thermal(&w, &surf, &l, view, net, 0, 0.f, true, NULL)));
  free_fire(f);
}

static void test_trail_and_bed_boundaries(void) {
  g_tests++;
  Fire *f = make_fire((Size3){8, 8, 8}, false, false);
  f->trail = (V4){.1f, 2.f, .15f, 3.f};
  V mid = v3(4.f, 3.f, 4.f);
  CHECK(fire_trail(f, mid, .05f) == 0.f && fire_trail(f, mid, .1f) == 0.f);
  float t_up = fire_trail(f, mid, 1.f);
  CHECK(isfinite(t_up) && t_up >= 0.f);
  f->slope = .4f; f->velocity = v3(1.2f, 1.5f, 0.f);
  float t_vent = fire_trail(f, v3(5.f, 2.f, 4.f), .8f);
  CHECK(isfinite(t_vent) && t_vent >= 0.f);

  // Degenerate zero velocity/height/duration/radius return 0 without NaN.
  f->velocity = v3(0.f, 1.5f, 0.f); CHECK(fire_trail(f, mid, .8f) == 0.f);
  f->slope = 0.f; f->velocity = rgb(0.f); CHECK(fire_trail(f, mid, .8f) == 0.f);
  f->velocity = v3(0.f, 1.5f, 0.f); f->height = 0.f; CHECK(fire_trail(f, mid, .8f) == 0.f);
  f->height = 1.5f; f->trail.y = 0.f; CHECK(fire_trail(f, mid, .8f) == 0.f);
  f->trail.y = 2.f; f->trail.z = 0.f; CHECK(fire_trail(f, mid, .8f) == 0.f);
  f->trail.z = .15f; f->trail.w = 0.f; CHECK(fire_trail(f, mid, .8f) == 0.f);

  float pkt[CameraWords + DrawWords] = {0}, *q = pkt + CameraWords;
  q[BS_DRAW_KIND_SLOT] = BS_DRAW_PLUME; q[BS_PLUME_TRAIL_DOWN_SLOPE] = .5f;
  q[BS_PLUME_VEL_X] = 2.f; q[BS_PLUME_HEIGHT] = 1.5f; q[BS_PLUME_TRAIL_RADIUS] = .1f;
  pkt[BS_CAM_AIR_BOX_ENABLED] = 1.f;
  pt_vent_bounds(pkt, CameraWords + DrawWords);
  CHECK(pkt[BS_CAM_AIR_BOX_ENABLED] == 1.f && pkt[BS_CAM_AIR_BOX_HX] == 0.f);
  pkt[BS_CAM_AIR_BOX_ENABLED] = 0.f;
  pt_vent_bounds(pkt, CameraWords + DrawWords);
  CHECK(pkt[BS_CAM_AIR_BOX_ENABLED] == -1.f);
  CHECK(pkt[BS_CAM_AIR_BOX_HX] > 0.f && pkt[BS_CAM_AIR_BOX_HY] > 0.f && pkt[BS_CAM_AIR_BOX_HZ] > 0.f);

  World w = {0};
  CHECK(fire_bed(f, &w) == NULL && !f->fuel);
  V c0 = center(f->box, index3(f->box.n, 4, 1, 4));
  float verts[24] = {
    c0.x - .1f, c0.y, c0.z - .1f, 0, 1, 0, 0, 0,
    c0.x + .6f, c0.y, c0.z - .1f, 0, 1, 0, 0, 0,
    c0.x - .1f, c0.y + .6f, c0.z + .1f, 0, 1, 0, 0, 0,
  };
  uint32_t idx[3] = {0, 1, 2};
  Mesh mesh = {.span = {.start = 0, .count = 3, .index = 0, .length = 3}};
  Bank bank = {.vertices = verts, .indices = idx, .meshes = &mesh};
  Object obj = {.open = {{v3(1, 0, 0), v3(0, 1, 0), v3(0, 0, 1)}, rgb(0.f)}};
  obj.m.close_x.w = 2.f;
  w.bank = &bank; w.objects = &obj; w.count = 1;

  f->base = c0; f->radius = 0.f;
  CHECK(fire_bed(f, &w) == NULL && f->fuel);
  for (size_t i = 0; i < volume(f->box.n); i++) CHECK(isfinite(f->surface[i].w));

  memset(f->surface, 0, volume(f->box.n) * sizeof(V4));
  f->fuel = false; f->radius = .3f;
  CHECK(fire_bed(f, &w) == NULL && f->fuel);
  unsigned lit = 0;
  for (size_t i = 0; i < volume(f->box.n); i++) {
    CHECK(isfinite(f->surface[i].w) && f->surface[i].w >= 0.f);
    if (f->surface[i].w < FLT_MAX) lit++;
  }
  CHECK(lit >= 2u);
  free_fire(f);
}

int main(void) {
  test_planck_fit();
  test_refine_modes_and_bounds();
  test_pressure_projection_and_boundaries();
  test_flow_predict_react_and_degenerate();
  test_clock_determinism_and_checkpoints();
  test_lighting_clusters_cdf_and_scatter();
  test_rays_soot_flame_cone_thermal();
  test_trail_and_bed_boundaries();
  printf("linux fire C23: %u tests (%u checks) passed\n", g_tests, g_checks);
  return 0;
}
