// Linear floating-point reference for effects without a native wgpu kernel.
// No intermediate quantization: negative and HDR channels survive the stack.
#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include "effects.h"
#include "layer_map.h"
#include "rows.h"
#include <string.h>
#include <math.h>
#include <stdlib.h>

typedef float RGB __attribute__((ext_vector_type(3)));
typedef float Pixel __attribute__((ext_vector_type(4)));
typedef struct {
  Pixel *v;
  int w, h;
} Plane;
static _Thread_local char diagnostic[BS_ERROR_CAP];
static _Thread_local unsigned faults;
uint64_t bloodshot_gpu_fail_next_encoders(uint32_t n) {
  faults = n;
  return 1;
}
uint64_t bloodshot_layer_last_error(uint8_t *s, uint64_t n) {
  return bs_err_copy(diagnostic, sizeof diagnostic, s, n);
}
static bool reject(const char *msg) {
  bs_err_set(diagnostic, sizeof diagnostic, msg);
  return false;
}
bool bs_consume_fault(void) {
  if (!faults)
    return false;
  faults--;
  return true;
}
static float unit(float a) { return fminf(1, fmaxf(0, a)); }
static const float k_srgb_lin[256] = {
0x0p+0f,0x1.3e4568p-12f,0x1.3e4568p-11f,0x1.dd681cp-11f,0x1.3e4568p-10f,0x1.8dd6c2p-10f,0x1.dd681cp-10f,0x1.167cbap-9f,
0x1.3e4568p-9f,0x1.660e16p-9f,0x1.8dd6c2p-9f,0x1.b6a31ap-9f,0x1.e1e31ap-9f,0x1.07c38cp-8f,0x1.1fcc2cp-8f,0x1.390ffap-8f,
0x1.53936ep-8f,0x1.6f5adep-8f,0x1.8c6a92p-8f,0x1.aac6c2p-8f,0x1.ca7382p-8f,0x1.eb74ep-8f,0x1.06e76ap-7f,0x1.18c2a4p-7f,
0x1.2b4e06p-7f,0x1.3e8b7cp-7f,0x1.527cd6p-7f,0x1.6723eep-7f,0x1.7c8292p-7f,0x1.929a86p-7f,0x1.a96d8ep-7f,0x1.c0fd62p-7f,
0x1.d94bbep-7f,0x1.f25a44p-7f,0x1.06155p-6f,0x1.135f3ep-6f,0x1.210bb6p-6f,0x1.2f1b8ap-6f,0x1.3d8f84p-6f,0x1.4c6866p-6f,
0x1.5ba6fap-6f,0x1.6b4c02p-6f,0x1.7b584p-6f,0x1.8bcc72p-6f,0x1.9ca956p-6f,0x1.adefaap-6f,0x1.bfa02p-6f,0x1.d1bb72p-6f,
0x1.e44258p-6f,0x1.f73582p-6f,0x1.054ad2p-5f,0x1.0f31b8p-5f,0x1.194fccp-5f,0x1.23a55ep-5f,0x1.2e32c6p-5f,0x1.38f85cp-5f,
0x1.43f678p-5f,0x1.4f2d64p-5f,0x1.5a9d76p-5f,0x1.6647p-5f,0x1.722a56p-5f,0x1.7e47c6p-5f,0x1.8a9fa2p-5f,0x1.973238p-5f,
0x1.a3ffdep-5f,0x1.b108d4p-5f,0x1.be4d6ep-5f,0x1.cbcdfcp-5f,0x1.d98ac8p-5f,0x1.e7841ep-5f,0x1.f5ba52p-5f,0x1.0216dp-4f,
0x1.096f2ap-4f,0x1.10e66p-4f,0x1.187c94p-4f,0x1.2031ecp-4f,0x1.28068ap-4f,0x1.2ffa94p-4f,0x1.380e2cp-4f,0x1.404176p-4f,
0x1.489496p-4f,0x1.5107aep-4f,0x1.599aep-4f,0x1.624e5p-4f,0x1.6b2224p-4f,0x1.741676p-4f,0x1.7d2b6ap-4f,0x1.866124p-4f,
0x1.8fb7c4p-4f,0x1.992f6cp-4f,0x1.a2c83ep-4f,0x1.ac8258p-4f,0x1.b65ddep-4f,0x1.c05aeep-4f,0x1.ca79aap-4f,0x1.d4ba32p-4f,
0x1.df1ca4p-4f,0x1.e9a122p-4f,0x1.f447dp-4f,0x1.ff10c2p-4f,0x1.04fe0ep-3f,0x1.0a85p-3f,0x1.101d46p-3f,0x1.15c6fp-3f,
0x1.1b820ap-3f,0x1.214ea8p-3f,0x1.272cd6p-3f,0x1.2d1ca4p-3f,0x1.331e2p-3f,0x1.39315ap-3f,0x1.3f566p-3f,0x1.458d46p-3f,
0x1.4bd612p-3f,0x1.5230d8p-3f,0x1.589dap-3f,0x1.5f1c82p-3f,0x1.65ad88p-3f,0x1.6c50c2p-3f,0x1.73063cp-3f,0x1.79ce06p-3f,
0x1.80a82cp-3f,0x1.8794bep-3f,0x1.8e93c8p-3f,0x1.95a55cp-3f,0x1.9cc984p-3f,0x1.a4004ep-3f,0x1.ab49ccp-3f,0x1.b2a606p-3f,
0x1.ba1516p-3f,0x1.c196f8p-3f,0x1.c92bcp-3f,0x1.d0d37ep-3f,0x1.d88e4p-3f,0x1.e05c18p-3f,0x1.e83d08p-3f,0x1.f0312p-3f,
0x1.f8387p-3f,0x1.002984p-2f,0x1.044078p-2f,0x1.08611ap-2f,0x1.0c8b74p-2f,0x1.10bf8ap-2f,0x1.14fd64p-2f,0x1.194506p-2f,
0x1.1d967ap-2f,0x1.21f1c2p-2f,0x1.2656e8p-2f,0x1.2ac5fp-2f,0x1.2f3ee2p-2f,0x1.33c1c4p-2f,0x1.384e9cp-2f,0x1.3ce56ep-2f,
0x1.418644p-2f,0x1.463124p-2f,0x1.4ae61p-2f,0x1.4fa512p-2f,0x1.546e3p-2f,0x1.59416ep-2f,0x1.5e1ed2p-2f,0x1.630666p-2f,
0x1.67f83p-2f,0x1.6cf43p-2f,0x1.71fa6ep-2f,0x1.770af2p-2f,0x1.7c25c2p-2f,0x1.814ae2p-2f,0x1.867a5ap-2f,0x1.8bb42ep-2f,
0x1.90f866p-2f,0x1.964706p-2f,0x1.9ba016p-2f,0x1.a1039ap-2f,0x1.a67198p-2f,0x1.abea16p-2f,0x1.b16d1ap-2f,0x1.b6faa8p-2f,
0x1.bc92cap-2f,0x1.c23582p-2f,0x1.c7e2d6p-2f,0x1.cd9acep-2f,0x1.d35d6ep-2f,0x1.d92abap-2f,0x1.df02bap-2f,0x1.e4e574p-2f,
0x1.ead2ecp-2f,0x1.f0cb28p-2f,0x1.f6ce2ep-2f,0x1.fcdc04p-2f,0x1.017a5ap-1f,0x1.048c1cp-1f,0x1.07a34ep-1f,0x1.0abff2p-1f,
0x1.0de20cp-1f,0x1.11099ep-1f,0x1.1436acp-1f,0x1.176936p-1f,0x1.1aa14p-1f,0x1.1ddecep-1f,0x1.2121e2p-1f,0x1.246a7cp-1f,
0x1.27b8a2p-1f,0x1.2b0c56p-1f,0x1.2e659ap-1f,0x1.31c472p-1f,0x1.3528dep-1f,0x1.3892e2p-1f,0x1.3c0282p-1f,0x1.3f77bep-1f,
0x1.42f29cp-1f,0x1.46731cp-1f,0x1.49f94p-1f,0x1.4d850cp-1f,0x1.511682p-1f,0x1.54ada6p-1f,0x1.584a7ap-1f,0x1.5bedp-1f,
0x1.5f953cp-1f,0x1.63432ep-1f,0x1.66f6d8p-1f,0x1.6ab04p-1f,0x1.6e6f66p-1f,0x1.72344cp-1f,0x1.75fef8p-1f,0x1.79cf6ap-1f,
0x1.7da5a4p-1f,0x1.8181a8p-1f,0x1.85637cp-1f,0x1.894b2p-1f,0x1.8d3896p-1f,0x1.912be2p-1f,0x1.952504p-1f,0x1.992402p-1f,
0x1.9d28dcp-1f,0x1.a13396p-1f,0x1.a5443p-1f,0x1.a95aaep-1f,0x1.ad7714p-1f,0x1.b1996p-1f,0x1.b5c19ap-1f,0x1.b9efcp-1f,
0x1.be23d8p-1f,0x1.c25ddcp-1f,0x1.c69ddep-1f,0x1.cae3d2p-1f,0x1.cf2fc6p-1f,0x1.d381acp-1f,0x1.d7d99ap-1f,0x1.dc377ep-1f,
0x1.e09b7p-1f,0x1.e5055ep-1f,0x1.e9755cp-1f,0x1.edeb5cp-1f,0x1.f26772p-1f,0x1.f6e98cp-1f,0x1.fb71cp-1f,0x1p+0f
};
static float lin(float t) {
  return t <= .04045f ? t / 12.92f : powf((t + .055f) / 1.055f, 2.4f);
}
static Pixel load(const uint8_t *b) {
  return (Pixel){k_srgb_lin[b[2]], k_srgb_lin[b[1]], k_srgb_lin[b[0]],
                 b[3] / 255.f};
}
static inline float clamp01_f(float x) {
  return x > 0.f ? (x < 1.f ? x : 1.f) : 0.f;
}
static inline Pixel clamp01_px(Pixel v) {
  return (Pixel){clamp01_f(v[0]), clamp01_f(v[1]),
                 clamp01_f(v[2]), clamp01_f(v[3])};
}
// Vectorized IEC 61966-2-1 linear-to-sRGB fit (max error < 7e-7 across [0, 1]).
static inline Pixel encode_srgb_px(Pixel v) {
  Pixel c = clamp01_px(v);
  Pixel s = __builtin_elementwise_sqrt(__builtin_elementwise_sqrt(c));
  Pixel p = ((((((-0.0719658426f * s + 0.376334839f) * s - 0.865389785f) * s + 1.17733616f) * s - 1.13820809f) * s +
      1.45586885f) * s + 0.124537033f) * s - 0.0585134138f;
  return clamp01_px((Pixel){c.r < .0031308f ? 12.92f * c.r : p.r,
                            c.g < .0031308f ? 12.92f * c.g : p.g,
                            c.b < .0031308f ? 12.92f * c.b : p.b,
                            c.a});
}
static void store(uint8_t *b, Pixel v) {
  Pixel e = encode_srgb_px(v) * 255.f + .5f;
  b[0] = (uint8_t)e.b;
  b[1] = (uint8_t)e.g;
  b[2] = (uint8_t)e.r;
  b[3] = (uint8_t)e.a;
}
static float dot(RGB a, RGB b) {
  RGB t = a * b;
  return t.x + t.y + t.z;
}
static int bound(int i, int n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
static Pixel sample(Plane p, int x, int y, bool clamp) {
  if (clamp) {
    x = bound(x, p.w);
    y = bound(y, p.h);
  }
  if ((unsigned)x >= (unsigned)p.w || (unsigned)y >= (unsigned)p.h)
    return (Pixel){0};
  return p.v[y * p.w + x];
}
static Pixel bilinear(Plane p, float x, float y) {
  if (!(x > -1 && x < p.w && y > -1 && y < p.h))
    return (Pixel){0};
  int i = floorf(x), j = floorf(y);
  float a = x - i, b = y - j;
  return (sample(p, i, j, 0) * (1 - a) + sample(p, i + 1, j, 0) * a) * (1 - b) +
         (sample(p, i, j + 1, 0) * (1 - a) + sample(p, i + 1, j + 1, 0) * a) *
             b;
}

// The same Catmull-Rom kernel as ly_sample_cr in layer_mac.m. Work from the
// sixteen texels directly; the Metal version combines the two positive taps
// on each axis and uses the sampler to interpolate them.
static Pixel weights(float t) {
  return (Pixel){t * (-.5f + t * (1 - .5f * t)),
                 1 + t * t * (-2.5f + 1.5f * t),
                 t * (.5f + t * (2 - 1.5f * t)),
                 t * t * (-.5f + .5f * t)};
}

static Pixel layer_sample(Plane p, float x, float y, float edge, bool blurred) {
  if (!(x >= -.5f && x < p.w - .5f && y >= -.5f && y < p.h - .5f))
    return (Pixel){0};
  int i = floorf(x), j = floorf(y);
  float inside = fminf(fminf(x, p.w - 1 - x), fminf(y, p.h - 1 - y)) + .5f;
  float coverage = unit(inside * edge + .5f);
  if (x == i && y == j)
    return p.v[j * p.w + i] * coverage;
  if (blurred)
    return coverage * bilinear(p, fminf(fmaxf(x, 0), p.w - 1),
                               fminf(fmaxf(y, 0), p.h - 1));
  Pixel wx = weights(x - i), wy = weights(y - j);
  int a = bound(i - 1, p.w), b = bound(i, p.w);
  int c = bound(i + 1, p.w), d = bound(i + 2, p.w);
  Pixel v = 0;
  for (int r = 0; r < 4; ++r) {
    const Pixel *row = p.v + bound(j + r - 1, p.h) * p.w;
    v += wy[r] * (row[a] * wx.x + row[b] * wx.y + row[c] * wx.z + row[d] * wx.w);
  }
  return coverage * v;
}

#include "layer_blur.h"
static float smooth(float d, float width) {
  if (!width)
    return d > 0;
  float x = unit(d / width);
  return x * x * (3 - 2 * x);
}
static RGB chromaticity(RGB c, float alpha) {
  return (c - c.gbr) / fmaxf(1e-12f, fmaxf(c.r + c.g + c.b, alpha / 255));
}
static Pixel key(Pixel c, const float *p) {
  const RGB luma = {.2126f, .7152f, .0722f};
  bool chroma = p[0] == 3;
  if (!(chroma ? p[7] : p[4]) && !(chroma ? p[8] : p[5]))
    return c;
  for (int i = 0; i < 3; i++)
    c[i] = fminf(c.a, fmaxf(0, c[i]));
  float keep;
  if (chroma) {
    RGB screen = chromaticity((RGB){p[1], p[2], p[3]}, 1);
    RGB d = chromaticity(c.rgb, c.a) - screen;
    keep = 1 - p[7] * (1 - smooth(unit(sqrtf(dot(d, d) / 6)) - p[4], p[5]));
    RGB axis = screen - screen.zxy;
    axis /= fmaxf(1e-6f, sqrtf(dot(axis, axis)));
    float excess =
        dot(c.rgb, axis) - fabsf(dot(c.rgb, (axis.yzx - axis.zxy) / 3.f));
    if (excess > 0 && p[6]) {
      RGB clean = c.rgb - excess * (axis - dot(axis, luma));
      float y = dot(c.rgb, luma), fit = 1;
      for (int i = 0; i < 3; i++) {
        if (clean[i] < 0)
          fit = fminf(fit, y / (y - clean[i]));
        if (clean[i] > c.a)
          fit = fminf(fit, (c.a - y) / (clean[i] - y));
      }
      c.rgb += (y + (clean - y) * fit - c.rgb) * (p[6] * p[7]);
    }
  } else {
    float y = unit(dot(c.rgb, luma) / fmaxf(c.a, 1e-12f));
    keep = 1 - p[4] * (1 - smooth(fabsf(y - p[1]) - p[2], p[3]));
  }
  c *= keep;
  return (chroma ? p[8] : p[5]) ? (Pixel){c.a, c.a, c.a, 1} : c;
}

static RGB saturate_ok(RGB c, float sat) {
  if (sat == 1)
    return c;
  RGB v = {cbrtf(dot(c, (RGB){.41222147, .53633254, .05144599})),
           cbrtf(dot(c, (RGB){.2119035, .68069955, .10739696})),
           cbrtf(dot(c, (RGB){.08830246, .28171884, .6299787}))};
  float l = dot(v, (RGB){.21045426, .79361779, -.00407205});
  v = l + (v - l) * sat;
  v = v * v * v;
  return (RGB){dot(v, (RGB){4.07674166, -3.30771159, .23096993}),
               dot(v, (RGB){-1.268438, 2.6097574, -.3413194}),
               dot(v, (RGB){-.00419609, -.70341861, 1.7076147})};
}
static RGB cross(RGB a, RGB b) { return a.yzx * b.zxy - a.zxy * b.yzx; }
static RGB balance(RGB c, RGB white) {
  if (white.r == white.g && white.g == white.b)
    return white * c;
  const RGB a = {.448977469, .521954013, .029068517},
            b = {.053526386, .92418549, .022288124},
            d = {.019618184, .080424489, .899957327};
  return (cross(b, d) * dot(c, a) * dot(white, a) +
          cross(d, a) * dot(c, b) * dot(white, b) +
          cross(a, b) * dot(c, d) * dot(white, d)) /
         dot(a, cross(b, d));
}
static Pixel grade(Pixel c, const float *p) {
  if (!c.a)
    return (Pixel){0};
  RGB x = c.rgb/c.a;
  for (int i = 0; i < 3; ++i)
    x[i] = fminf(65504, fmaxf(-65504, x[i]));
  RGB v = balance(x, (RGB){p[1], p[2], p[3]});
  for (int i = 0; i < 3; i++) {
    float x = v[i] * (p[10 + i] - p[4 + i]) + p[4 + i];
    v[i] = p[7 + i] == 1.f ? x : copysignf(powf(fabsf(x), 1 / p[7 + i]), x);
  }
  v = saturate_ok(v * p[13] + (1 - p[13]) * p[14], p[15]);
  for (int i = 0; i < 3; ++i)
    c[i] = fminf(65504, fmaxf(-65504, v[i])) * c.a;
  return c;
}
enum { LAYER_PAR_PIXELS = 16384u };
static inline void layer_dispatch(Plane a, RowFn fn, void *ctx) {
  if ((uint64_t)a.w * (uint64_t)a.h >= LAYER_PAR_PIXELS) bs_rows((unsigned)a.h, fn, ctx);
  else for (unsigned y = 0; y < (unsigned)a.h; y++) fn(ctx, y);
}
typedef struct {
  Plane a;
  Pixel *tmp;
  RGB u, v, w, edges[5];
  float left, top, x1, y1;
  int nedges;
  bool valid;
} ProjectJob;
static void project_row(void *ctx, unsigned yi) {
  const ProjectJob *jb = ctx;
  const Plane a = jb->a;
  const RGB u = jb->u, v = jb->v, w = jb->w;
  const int y = (int)yi;
  Pixel *out = jb->tmp + (size_t)yi * (size_t)a.w;
  for (int x = 0; x < a.w; x++) {
    RGB pos = {x + .5f, y + .5f, 1};
    float z = dot(w, pos), coverage = (jb->valid && z > 0);
    for (int k = 0; k < jb->nedges; k++)
      coverage *= unit(dot(jb->edges[k], pos) + .5f);
    Pixel color = {0};
    if (coverage) {
      float s = dot(u, pos) / z, t = dot(v, pos) / z;
      float dx = (u.x - w.x * s) / z, dy = (v.x - w.x * t) / z,
            ex = (u.y - w.y * s) / z, ey = (v.y - w.y * t) / z;
      int taps = fmaxf(dx * dx + dy * dy, ex * ex + ey * ey) > 4 ? 4 : 1;
      for (int j = 0; j < taps; j++) {
        float i1 = taps == 1 ? 0 : (j & 1 ? .25f : -.25f),
              i2 = taps == 1 ? 0 : (j & 2 ? .25f : -.25f);
        float sx = fmaxf(jb->left, fminf(jb->x1 - .5f, s + dx * i1 + ex * i2)),
              sy = fmaxf(jb->top, fminf(jb->y1 - .5f, t + dy * i1 + ey * i2));
        color += bilinear(a, sx - .5f, sy - .5f) * (coverage / taps);
      }
    }
    out[x] = color;
  }
}
static void project(Plane a, Pixel *tmp, const float *p) {
  float x0 = fmaxf(0, p[10]), y0 = fmaxf(0, p[11]), x1 = fminf(a.w, p[12]),
        y1 = fminf(a.h, p[13]);
  RGB u = {p[1], p[4], p[7]}, v = {p[2], p[5], p[8]}, w = {p[3], p[6], p[9]};
  ProjectJob jb = {
      .a = a, .tmp = tmp, .u = u, .v = v, .w = w,
      .edges = {u - x0 * w, v - y0 * w, x1 * w - u, y1 * w - v, (RGB){0, 0, p[14]} - w},
      .left = fminf(x0 + .5f, (x0 + x1) * .5f),
      .top = fminf(y0 + .5f, (y0 + y1) * .5f),
      .x1 = x1, .y1 = y1, .nedges = p[14] ? 5 : 4,
      .valid = x1 > x0 && y1 > y0 && p[14] >= 0,
  };
  for (unsigned i = 0; i < 5; i++) {
    float norm = hypotf(jb.edges[i].x, jb.edges[i].y);
    jb.edges[i] = norm > 0 ? jb.edges[i] / norm : (RGB){0, 0, jb.edges[i].z >= 0 ? 1 : -1};
  }
  layer_dispatch(a, project_row, &jb);
  memcpy(a.v, tmp, (size_t)a.w * (size_t)a.h * sizeof(Pixel));
}
typedef struct { Plane a; const float *p; float amount; } PixelFxJob;
static void grade_row(void *ctx, unsigned yi) {
  const PixelFxJob *jb = ctx;
  Pixel *row = jb->a.v + (size_t)yi * (size_t)jb->a.w;
  const float amount = jb->amount, keep = 1 - amount;
  for (int x = 0; x < jb->a.w; x++)
    row[x] = keep * row[x] + amount * grade(row[x], jb->p);
}
static void invert_row(void *ctx, unsigned yi) {
  const PixelFxJob *jb = ctx;
  Pixel *row = jb->a.v + (size_t)yi * (size_t)jb->a.w;
  for (int x = 0; x < jb->a.w; x++)
    for (int j = 0; j < 3; j++)
      row[x][j] = fmaxf(0, row[x].a - row[x][j]);
}
static void key_row(void *ctx, unsigned yi) {
  const PixelFxJob *jb = ctx;
  Pixel *row = jb->a.v + (size_t)yi * (size_t)jb->a.w;
  for (int x = 0; x < jb->a.w; x++)
    row[x] = key(row[x], jb->p);
}
#include "fx_color.h"
#include "fx_grain.h"
#include "fx_window.h"
#include "fx_line.h"
#include "fx_glow.h"
#include "fx_wrap.h"
#include "fx_surface.h"
typedef struct {
  Pixel *dst;
  const Pixel *src;
  int w, sw, pad;
} ShadowPadJob;
static void shadow_pad_row(void *ctx, unsigned yi) {
  const ShadowPadJob *j = ctx;
  memcpy(j->dst + (size_t)((int)yi + j->pad) * j->sw + j->pad,
         j->src + (size_t)yi * j->w, (size_t)j->w * sizeof(Pixel));
}
typedef struct {
  Plane a, shadow;
  int pad;
  float dx, dy, opacity;
  Pixel tint;
  bool shadow_only;
} ShadowCompJob;
static void shadow_comp_row(void *ctx, unsigned yi) {
  const ShadowCompJob *j = ctx;
  const int y = (int)yi, w = j->a.w, pad = j->pad;
  const Plane shadow = j->shadow;
  const float dx = j->dx, sy = (float)(pad + y) - j->dy, opacity = j->opacity;
  const Pixel tint = j->tint;
  const bool shadow_only = j->shadow_only;
  Pixel *restrict row = j->a.v + (size_t)y * w;
  for (int x = 0; x < w; x++) {
    Pixel fg = shadow_only ? (Pixel){0} : row[x];
    float alpha = bilinear(shadow, (float)(pad + x) - dx, sy).a * opacity;
    row[x] = fg + tint * alpha * (1 - fg.a);
  }
}
static bool apply(Plane a, Pixel *tmp, const float *p, float amount, const FxInputs *inputs) {
  if (p[0]==18) return surface_warp(a,tmp,p,inputs);
  if (p[0]==10) return layer_glow(a,tmp,p,amount);
  if (p[0]==17) return light_wrap(a,tmp,p,inputs);
  if (p[0]==11) return shape_mask(a,p);
  if (p[0]==12) return directional(a,tmp,p);
  if (p[0]==13) return frame(a,p);
  if (p[0]==6 || p[0]==7) return turbulence(a,tmp,p);
  if (p[0]==16) return film_grain(a,p);
  if (p[0]==15) return lookup(a,p,inputs);
  if (p[0]==19) return secondary(a,p,amount);
  if (p[0] == 1 && p[1] >= 0 && p[1] <= 250) {
    blur(a, tmp, p[1] * .5f, !p[2]);
    return true;
  }
  if (p[0] == 8) {
    project(a, tmp, p);
    return true;
  }
  if (p[0] == 9 && fabsf(p[1]) <= 12 && p[2] >= 0 && p[2] <= 8) {
    matte(a, tmp, p[1], p[2], p[3]);
    return true;
  }
  if (p[0] == 14 && p[1] >= 0 && p[1] <= 250 && p[2] >= 0 && p[2] <= 12) {
    // Keep the filter halo outside the viewport until after the shift.
    int pad = ceilf(1.5f * p[1]) + ceilf(p[2]) + 1;
    int sw = a.w + 2 * pad, sh = a.h + 2 * pad;
    size_t sn = (size_t)sw * (size_t)sh;
    float sigma = p[1] * .5f;
    bool do_spread = p[2] != 0.f, do_blur = sigma > .0001f;
    Pixel *copy = calloc((do_spread || do_blur ? 2u : 1u) * sn, sizeof(Pixel));
    if (!copy)
      return false;
    bool par = (uint64_t)a.w * (uint64_t)a.h >= 32768u;
    ShadowPadJob pj = {copy, a.v, a.w, sw, pad};
    if (par) bs_rows((unsigned)a.h, shadow_pad_row, &pj);
    else for (unsigned y = 0; y < (unsigned)a.h; y++)
      shadow_pad_row(&pj, y);
    Plane shadow = {copy, sw, sh};
    Pixel *scratch = (do_spread || do_blur) ? copy + sn : NULL;
    if (do_spread) {
      Pixel *out = matte_into(shadow, scratch, -p[2], 0, 0);
      if (out != shadow.v) {
        scratch = shadow.v;
        shadow.v = out;
      }
    }
    if (do_blur)
      blur(shadow, scratch, sigma, false);
    ShadowCompJob cj = {a, shadow, pad, p[3], p[4], p[8],
                        (Pixel){p[5], p[6], p[7], 1}, p[9] != 0.f};
    if (par) bs_rows((unsigned)a.h, shadow_comp_row, &cj);
    else for (unsigned y = 0; y < (unsigned)a.h; y++)
      shadow_comp_row(&cj, y);
    free(copy);
    return true;
  }
  if (p[0] == 5) {
    bool neutral = p[13] == 1 && p[15] == 1;
    for (int i = 0; i < 3; i++) {
      if (fabsf(p[1 + i]) > 4194304 || fabsf(p[4 + i]) > 2 || p[7 + i] < .5f ||
          p[7 + i] > 4 || p[10 + i] < 0 || p[10 + i] > 8)
        return reject("grade white or wheel outside supported range");
      neutral = neutral && p[1 + i] == 1 && !p[4 + i] && p[7 + i] == 1 &&
                p[10 + i] == 1;
    }
    for (int i = 13; i <= 15; ++i)
      if (p[i] < 0 || p[i] > 4) return reject("grade contrast, pivot or saturation outside 0..4");
    if (neutral) return true;
    if (bs_consume_fault())
      return reject("fx_grade compute encoder unavailable");
    PixelFxJob jb = {a, p, amount};
    layer_dispatch(a, grade_row, &jb);
    return true;
  }
  if (p[0] == 2) {
    if (bs_consume_fault())
      return reject("fx_invert compute encoder unavailable");
    PixelFxJob jb = {a, p, amount};
    layer_dispatch(a, invert_row, &jb);
    return true;
  }
  if (p[0] == 3 || p[0] == 4) {
    bool chroma = p[0] == 3;
    if (!(chroma ? p[7] : p[4]) && !(chroma ? p[8] : p[5]))
      return true;
    PixelFxJob jb = {a, p, amount};
    layer_dispatch(a, key_row, &jb);
    return true;
  }
  return reject("unsupported Linux effect");
}
static float blend(unsigned mode, float b, float s) {
  float x = unit(b), y = unit(s);
  switch (mode) {
  case 1:
    return b * s;
  case 2:
    return 1 - (1 - x) * (1 - y);
  case 3:
    return x <= .5f ? 2 * x * y : 1 - 2 * (1 - x) * (1 - y);
  case 4:
    return b + s;
  case 5:
    return fabsf(b - s);
  case 6: {
    float d = x <= .25f ? ((16 * x - 12) * x + 4) * x : sqrtf(x);
    return y <= .5f ? x - (1 - 2 * y) * x * (1 - x) : x + (2 * y - 1) * (d - x);
  }
  case 7:
    return fminf(b, s);
  case 8:
    return fmaxf(b, s);
  default:
    return s;
  }
}
// Reuse up to 32 MiB per slot (covers 1920x1080 RGBA32F) to avoid repeated
// mmap/page-fault/munmap churn; larger canvases use transient malloc/free.
// Slot 0: stack() scratch. Slot 1: composite/optics src. Slot 2: lens mid / cinema glow.
enum { LAYER_SCRATCH_SLOTS = 3, LAYER_SCRATCH_CAP = 2u << 20 };
static _Thread_local struct {
  Pixel *ptr;
  size_t cap;
} layer_scratch[LAYER_SCRATCH_SLOTS];
static Pixel *layer_buf_get(unsigned slot, size_t count, bool *temp) {
  *temp = false;
  if (!count || count > SIZE_MAX / sizeof(Pixel)) return NULL;
  if (count <= layer_scratch[slot].cap) return layer_scratch[slot].ptr;
  if (count <= LAYER_SCRATCH_CAP) {
    free(layer_scratch[slot].ptr);
    layer_scratch[slot].ptr = NULL;
    layer_scratch[slot].cap = 0;
    Pixel *next = malloc(count * sizeof(Pixel));
    if (next) { layer_scratch[slot].ptr = next; layer_scratch[slot].cap = count; }
    return next;
  }
  *temp = true;
  return malloc(count * sizeof(Pixel));
}
static inline void layer_buf_put(Pixel *ptr, bool temp) { if (temp) free(ptr); }
static bool stack(Plane a, const float *fx, uint64_t len, float sigma, const FxInputs *inputs) {
  diagnostic[0] = 0;
  FxPlan plan;
  const char *error = bs_effects(fx, len, &plan);
  if (error) return reject(error);
  if (!(sigma >= 0 && sigma <= 125)) return reject("invalid layer blur radius");
  if (!len && !sigma) return true;
  for (unsigned i = 0; i < plan.count; ++i)
    if (fx[16*i] == 15 && !check_lut(fx + 16*i, inputs)) return false;
  bool tmp_owned = false;
  Pixel *tmp = layer_buf_get(0, (size_t)a.w * (size_t)a.h, &tmp_owned);
  if (!tmp) return reject("layer scratch allocation failed");
  bool ok = true;
  for (unsigned i = 0; ok && i < plan.count; ++i) {
    float mix = plan.weighted ? fx[16*plan.count+i] : 1;
    if (mix) ok = apply(a, tmp, fx + 16*i, mix, inputs);
  }
  if (ok) blur(a, tmp, sigma, false);
  layer_buf_put(tmp, tmp_owned);
  if (!ok && !diagnostic[0]) return reject("layer effect failed");
  return ok;
}
typedef struct {
  Pixel *dst;
  const uint8_t *src;
  unsigned w;
} LoadJob;
static void load_row(void *ctx, unsigned y) {
  const LoadJob *j = ctx;
  size_t off = (size_t)y * j->w;
  Pixel *restrict dst = j->dst + off;
  const uint8_t *restrict src = j->src + 4 * off;
  for (unsigned x = 0; x < j->w; x++)
    dst[x] = load(src + 4 * x);
}
static void load_plane(Plane a, const uint8_t *src) {
  LoadJob job = {a.v, src, (unsigned)a.w};
  if ((uint64_t)a.w * (uint64_t)a.h >= 32768u)
    bs_rows((unsigned)a.h, load_row, &job);
  else
    for (unsigned y = 0; y < (unsigned)a.h; y++)
      load_row(&job, y);
}
typedef struct {
  Plane a;
  uint8_t *dst;
  const float *pose;
  unsigned w, mode;
  bool has_mode, blurred;
} CompJob;
static void comp_row(void *ctx, unsigned yi) {
  const CompJob *j = ctx;
  const Plane a = j->a;
  const float *pose = j->pose;
  // Copy pose scalars into locals so uint8_t writes to row_dst cannot alias them.
  const float p0 = pose[0], p5 = pose[5], p6 = pose[6], p7 = pose[7];
  const float p10 = pose[10], p12 = pose[12], p14 = pose[14];
  const unsigned w = j->w, mode = j->mode;
  const bool has_mode = j->has_mode, blurred = j->blurred;
  float y = (float)yi + .5f - p6 - pose[1];
  float uy = pose[11] * y, vy = pose[13] * y;
  uint8_t *restrict row_dst = j->dst + 4 * ((size_t)yi * w);
  for (unsigned xi = 0; xi < w; xi++) {
    float x = (float)xi + .5f - p5 - p0;
    float u = p10 * x + uy + p5 - .5f;
    float v = p12 * x + vy + p6 - .5f;
    Pixel f = layer_sample(a, u, v, p14, blurred);
    // store(load(b)) is the identity for every 8-bit BGRA value, and pose[7]
    // is finite in [0, 1], so a +0.0f sample leaves row_dst unchanged.
    if (pixel_is_zero(f)) continue;
    for (int ch = 0; ch < 3; ch++)
      f[ch] = !has_mode ? unit(f[ch]) : fmaxf(0, f[ch]);
    f.a = unit(f.a);
    // Add (4) accepts pure-emissive premultiplied light (alpha 0, RGB > 0) such as
    // additive shader stamps; other modes may divide by f.a and require f.a > 0.
    if (has_mode && !f.a && (mode != 4u || !(f.r > 0.f || f.g > 0.f || f.b > 0.f)))
      continue;
    f *= p7;
    Pixel b = load(row_dst + 4 * xi);
    if (has_mode && b.a * f.a > 0) {
      for (int k = 0; k < 3; k++)
        f[k] += b.a * (f.a * blend(mode, b[k] / b.a, f[k] / f.a) - f[k]);
    }
    store(row_dst + 4 * xi, f + b * (1 - f.a));
  }
}
uint64_t bloodshot_layer_composite_slice(uint8_t *dst, uint64_t nd,
                                            const uint8_t *src, uint64_t ns,
                                            uint32_t w, uint32_t h,
                                            const float *p, uint64_t np,
                                            const float *fx, uint64_t len) {
  if (!dst || !src || !w || !h || w > 8192 || h > 8192 || ns < 4ull * w * h ||
      nd < 4ull * w * h || !p || np < 16 || p[15])
    return reject("bad layer buffers");
  float pose[16];
  memcpy(pose, p, sizeof pose);
  if (!bs_layer_pose(pose))
    return p[14] == 1 ? 1 : reject("invalid layer transform");
  if (!bs_layer_map(pose, NULL)) return 1;
  bool a_owned = false;
  Plane a = {layer_buf_get(1, (size_t)w * (size_t)h, &a_owned), (int)w, (int)h};
  if (!a.v)
    return reject("cannot allocate Linux layer");
  load_plane(a, src);
  if (!stack(a, fx, len, pose[8], NULL)) {
    layer_buf_put(a.v, a_owned);
    return 0;
  }
  if (bs_consume_fault()) {
    layer_buf_put(a.v, a_owned);
    return reject("LayerComp compute encoder unavailable");
  }
  CompJob job = {a, dst, pose, w, (unsigned)pose[9], pose[9] != 0.f, pose[8] > 0.f};
  if ((uint64_t)w * h >= 16384u)
    bs_rows(h, comp_row, &job);
  else
    for (unsigned yi = 0; yi < h; yi++)
      comp_row(&job, yi);
  layer_buf_put(a.v, a_owned);
  return 1;
}
bool bs_filter_linear(void *rgba, const uint8_t *source, unsigned w, unsigned h,
                      const float *fx, uint64_t len, float sigma, const FxInputs *inputs) {
  Plane a = {rgba, w, h};
  if (source)
    load_plane(a, source);
  return stack(a, fx, len, sigma, inputs);
}
#include "optics.h"
