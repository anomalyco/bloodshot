// Scene-linear Rec.709 post filters. Reuse the same premultiplied planes,
// separable convolution and sRGB transfer functions as the layer evaluator.
#include "../gpu/cinema_abi.h"
#include "../gpu/color_transfer_abi.h"
#include "bloom.h"

static unsigned hash32(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  return x ^ (x >> 16);
}
static inline float noise_row(unsigned x, unsigned hy) {
  return (float)(hash32(x + hy) >> 8) * (1.f / 16777216.f);
}
static float noise(unsigned x, unsigned y, unsigned seed) {
  return noise_row(x, hash32(y + seed));
}
// Frame-constant parameters and branchless 4-wide evaluator for 35mm RGB grain.
// Preserves exact IEEE-754 evaluation order while hoisting frame/row terms,
// avoiding floorf/sqrtf libm calls, and evaluating 4 channels in parallel.
typedef int I4 __attribute__((ext_vector_type(4)));
typedef unsigned U4 __attribute__((ext_vector_type(4)));
typedef struct {
  Pixel sx, sy;
  U4 s0, s1;
  float gs, chroma, wr, wg, wb;
} GrainRgbSpec;
typedef struct {
  Pixel y1x, y1y, y2x, y2y;
} GrainRgbRow;
static inline U4 hash32_4(U4 x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  return x ^ (x >> 16u);
}
static inline float qnoise1(float u, float v, unsigned seed) {
  // w, h <= 16384 and gs >= 0.75 keep |u|, |v| < 30000 < 2^23, matching floorf.
  int ii = (int)u, jj = (int)v;
  ii -= (float)ii > u;
  jj -= (float)jj > v;
  float fx = u - (float)ii, fy = v - (float)jj;
  fx = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
  fy = fy * fy * fy * (fy * (fy * 6.f - 15.f) + 10.f);
  unsigned i = (unsigned)(ii + 1048576), j = (unsigned)(jj + 1048576);
  unsigned hy0 = hash32(j + seed), hy1 = hash32(j + 1u + seed);
  float omx = 1.f - fx, omy = 1.f - fy;
  float a = (float)(hash32(i + hy0) >> 8) * omx + (float)(hash32(i + 1u + hy0) >> 8) * fx;
  float b = (float)(hash32(i + hy1) >> 8) * omx + (float)(hash32(i + 1u + hy1) >> 8) * fx;
  float vx = 1.f - 2.f * fx * omx, vy = 1.f - 2.f * fy * omy;
  return ((a * omy + b * fy) * (1.f / 16777216.f) - .5f) / __builtin_elementwise_sqrt(vx * vy);
}
static inline Pixel qnoise4(Pixel u, Pixel v, U4 seed) {
  I4 ii = __builtin_convertvector(u, I4), jj = __builtin_convertvector(v, I4);
  ii += __builtin_convertvector(ii, Pixel) > u; // ext_vector_type compare yields -1/0
  jj += __builtin_convertvector(jj, Pixel) > v;
  Pixel fx = u - __builtin_convertvector(ii, Pixel);
  Pixel fy = v - __builtin_convertvector(jj, Pixel);
  fx = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
  fy = fy * fy * fy * (fy * (fy * 6.f - 15.f) + 10.f);
  U4 i = __builtin_convertvector(ii + 1048576, U4);
  U4 j = __builtin_convertvector(jj + 1048576, U4);
  U4 hy0 = hash32_4(j + seed), hy1 = hash32_4(j + 1u + seed);
  Pixel c00 = __builtin_convertvector(__builtin_convertvector(hash32_4(i + hy0) >> 8u, I4), Pixel);
  Pixel c10 = __builtin_convertvector(__builtin_convertvector(hash32_4(i + 1u + hy0) >> 8u, I4), Pixel);
  Pixel c01 = __builtin_convertvector(__builtin_convertvector(hash32_4(i + hy1) >> 8u, I4), Pixel);
  Pixel c11 = __builtin_convertvector(__builtin_convertvector(hash32_4(i + 1u + hy1) >> 8u, I4), Pixel);
  Pixel omx = 1.f - fx, omy = 1.f - fy;
  Pixel a = c00 * omx + c10 * fx, b = c01 * omx + c11 * fx;
  Pixel vx = 1.f - 2.f * fx * omx, vy = 1.f - 2.f * fy * omy;
  return ((a * omy + b * fy) * (1.f / 16777216.f) - .5f) / __builtin_elementwise_sqrt(vx * vy);
}
static void grain_rgb_init(GrainRgbSpec *g, float w, float size_ref, float chroma, unsigned seed) {
  static const unsigned salts[4] = {0u, 0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu};
  g->gs = fmaxf(fmaxf(size_ref, 1.f) * (w / 1920.f), .75f);
  g->chroma = chroma;
  unsigned s = hash32(seed ^ 0x243f6a88u);
  for (int k = 0; k < 4; k++) {
    unsigned sk = s ^ salts[k];
    g->s0[k] = sk; g->s1[k] = sk ^ 0x9e3779b9u;
    g->sx[k] = noise(17u, 53u, sk) * 256.f;
    g->sy[k] = noise(97u, 131u, sk) * 256.f;
  }
  float nrm = 1.f / sqrtf(fmaxf(1.f - 2.f * chroma * (1.f - chroma), .25f));
  g->wr = (1.f + .06f * chroma) * nrm;
  g->wg = (1.f - .08f * chroma) * nrm;
  g->wb = (1.f + .12f * chroma) * nrm;
}
static void grain_rgb_row_init(GrainRgbRow *r, const GrainRgbSpec *g, unsigned y) {
  float py = (y + .5f) / g->gs;
  Pixel py4 = {py, py + 5.1f, py + 29.9f, py + 13.7f};
  r->y1x = .3826834f * py4; r->y1y = .9238795f * py4;
  r->y2x = .6018150f * py4; r->y2y = .7986355f * py4;
}
static inline RGB grain_rgb_eval(const GrainRgbRow *r, const GrainRgbSpec *g, unsigned x) {
  float px = (x + .5f) / g->gs;
  if (g->chroma <= 0.f) {
    float q0 = qnoise1(.9238795f * px + r->y1x[0] + g->sx[0],
                       -.3826834f * px + r->y1y[0] + g->sy[0], g->s0[0]);
    float q1 = qnoise1((.7986355f * px - r->y2x[0]) * .52f + g->sy[0] + 31.7f,
                       (.6018150f * px + r->y2y[0]) * .52f + g->sx[0] + 19.3f, g->s1[0]);
    float l = (q0 + .55f * q1) * 1.3077f;
    return (RGB){l, l, l};
  }
  Pixel px4 = {px, px + 17.3f, px + 3.7f, px + 41.1f};
  Pixel q0 = qnoise4(.9238795f * px4 + r->y1x + g->sx,
                     -.3826834f * px4 + r->y1y + g->sy, g->s0);
  Pixel q1 = qnoise4((.7986355f * px4 - r->y2x) * .52f + g->sy + 31.7f,
                     (.6018150f * px4 + r->y2y) * .52f + g->sx + 19.3f, g->s1);
  Pixel cl = (q0 + .55f * q1) * 1.3077f;
  float l = cl[0], ch = g->chroma;
  return (RGB){(l + (cl[1] - l) * ch) * g->wr, (l + (cl[2] - l) * ch) * g->wg,
               (l + (cl[3] - l) * ch) * g->wb};
}
// Row-cached lattice state for both paper-tooth seeds (4 and 9) across RGB.
// Preserves the exact bilinear summation order while hoisting row hashes and
// shifting cached corner samples across adjacent pixels in the same cell.
typedef struct {
  unsigned hy0[6], hy1[6];
  float n00[6], n10[6], n01[6], n11[6];
  float y, omy;
  int cur_i;
  bool valid;
} ToothOctave;
static void tooth_octave_init(ToothOctave *o, float v, unsigned xor_mask) {
  static const unsigned seeds[2] = {4u, 9u};
  int j = v >= 0.f ? (int)v : (int)floorf(v);
  o->y = smooth(v - (float)j, 1);
  o->omy = 1.f - o->y;
  unsigned ju = (unsigned)(j + 8192);
  for (unsigned t = 0; t < 2; t++) {
    for (unsigned ch = 0; ch < 3; ch++) {
      unsigned k = t * 3u + ch;
      unsigned s = hash32(seeds[t] * 3u + ch + 1u) ^ xor_mask;
      o->hy0[k] = hash32(ju + s);
      o->hy1[k] = hash32(ju + 1u + s);
    }
  }
  o->cur_i = 0;
  o->valid = false;
}
static inline void tooth_octave_eval(ToothOctave *o, float u, float out[6]) {
  int i = u >= 0.f ? (int)u : (int)floorf(u);
  float x = smooth(u - (float)i, 1), omx = 1.f - x;
  if (!o->valid || i != o->cur_i) {
    unsigned iu = (unsigned)(i + 8192);
    if (o->valid && i > o->cur_i && i - 1 == o->cur_i) {
      for (unsigned k = 0; k < 6; k++) {
        o->n00[k] = o->n10[k];
        o->n01[k] = o->n11[k];
        o->n10[k] = noise_row(iu + 1u, o->hy0[k]);
        o->n11[k] = noise_row(iu + 1u, o->hy1[k]);
      }
    } else {
      for (unsigned k = 0; k < 6; k++) {
        o->n00[k] = noise_row(iu, o->hy0[k]);
        o->n10[k] = noise_row(iu + 1u, o->hy0[k]);
        o->n01[k] = noise_row(iu, o->hy1[k]);
        o->n11[k] = noise_row(iu + 1u, o->hy1[k]);
      }
    }
    o->cur_i = i;
    o->valid = true;
  }
  const float y = o->y, omy = o->omy;
  for (unsigned k = 0; k < 6; k++)
    out[k] = omy * (omx * o->n00[k] + x * o->n10[k]) +
             y * (omx * o->n01[k] + x * o->n11[k]);
}
static inline void tooth_pair(ToothOctave *o0, ToothOctave *o1, float u,
                              float *t4, float *t9) {
  float a0[6], a1[6];
  tooth_octave_eval(o0, u, a0);
  tooth_octave_eval(o1, 2.f * u + 7.31f, a1);
  RGB c4 = {(a0[0] + .5f * a1[0]) / 1.5f, (a0[1] + .5f * a1[1]) / 1.5f,
            (a0[2] + .5f * a1[2]) / 1.5f};
  RGB c9 = {(a0[3] + .5f * a1[3]) / 1.5f, (a0[4] + .5f * a1[4]) / 1.5f,
            (a0[5] + .5f * a1[5]) / 1.5f};
  *t4 = .5f + (dot(c4, (RGB){.2126, .7152, .0722}) - .5f) * .7f;
  *t9 = .5f + (dot(c9, (RGB){.2126, .7152, .0722}) - .5f) * .7f;
}
static inline Pixel edge(Plane p, float x, float y) {
  float mx = (float)(p.w - 1), my = (float)(p.h - 1);
  float cx = !(x > 0.f) ? 0.f : (x < mx ? x : mx);
  float cy = !(y > 0.f) ? 0.f : (y < my ? y : my);
  int i = (int)cx, j = (int)cy;
  int i1 = i + (i + 1 < p.w), j1 = j + (j + 1 < p.h);
  float a = cx - (float)i, b = cy - (float)j;
  const Pixel *r0 = p.v + (size_t)j * (size_t)p.w;
  const Pixel *r1 = p.v + (size_t)j1 * (size_t)p.w;
  return (r0[i] * (1.f - a) + r0[i1] * a) * (1.f - b) +
         (r1[i] * (1.f - a) + r1[i1] * a) * b;
}
uint64_t bloodshot_cinema_last_error(uint8_t *out, uint64_t n) {
  return bs_err_copy(diagnostic, sizeof diagnostic, out, n);
}
uint64_t bloodshot_lens_last_error(uint8_t *out, uint64_t n) {
  return bs_err_copy(diagnostic, sizeof diagnostic, out, n);
}
static inline float clamp_unit_fin(float x) {
  return !(x > 0.f) ? 0.f : (x >= 1.f ? 1.f : x);
}
typedef struct {
  Pixel *dst;
  const float *src;
  unsigned w;
} LinearLoadJob;
static void load_linear_row(void *ctx, unsigned y) {
  const LinearLoadJob *j = ctx;
  size_t off = (size_t)y * j->w;
  Pixel *restrict dst = j->dst + off;
  const float *restrict src = j->src + 4 * off;
  for (unsigned x = 0; x < j->w; x++) {
    const float *s = src + 4 * x;
    dst[x] = (Pixel){clamp_unit_fin(s[0]), clamp_unit_fin(s[1]),
                     clamp_unit_fin(s[2]), clamp_unit_fin(s[3])};
  }
}
typedef struct {
  const Pixel *src;
  Pixel *dst;
  unsigned w, h, qw;
  float th, knee, inv_4k, hth, hknee, inv_4hk;
  bool sep_hal;
} GlowDownJob;
static void glow_down_row(void *ctx, unsigned qy) {
  const GlowDownJob *g = ctx;
  const unsigned w = g->w, qw = g->qw;
  const unsigned y0 = qy * 4u, y1 = y0 + 4u < g->h ? y0 + 4u : g->h;
  const float th = g->th, knee = g->knee, two_k = 2.f * knee, inv_4k = g->inv_4k;
  const float hth = g->hth, hknee = g->hknee, two_hk = 2.f * hknee, inv_4hk = g->inv_4hk;
  const bool sep_hal = g->sep_hal;
  const float floor_b = th - knee;
  const float floor_all = sep_hal && (hth - hknee) < floor_b ? (hth - hknee) : floor_b;
  Pixel *restrict out = g->dst + (size_t)qy * qw;
  for (unsigned qx = 0; qx < qw; qx++) {
    unsigned x0 = qx * 4u, x1 = x0 + 4u < w ? x0 + 4u : w;
    Pixel acc = {0};
    for (unsigned y = y0; y < y1; y++) {
      const Pixel *restrict row = g->src + (size_t)y * w;
      for (unsigned x = x0; x < x1; x++) {
        Pixel c = row[x];
        float peak = c.r > c.g ? c.r : c.g;
        if (c.b > peak) peak = c.b;
        if (peak <= floor_all) continue;
        float inv_p = (1.f / 16.f) / (peak > .00001f ? peak : .00001f);
        float soft = peak - floor_b;
        soft = soft > 0.f ? (soft < two_k ? soft : two_k) : 0.f;
        float sq = soft * soft * inv_4k, lin_ex = peak - th;
        acc.rgb += c.rgb * ((sq > lin_ex ? sq : lin_ex) * inv_p);
        if (sep_hal) {
          float hs = peak - (hth - hknee);
          hs = hs > 0.f ? (hs < two_hk ? hs : two_hk) : 0.f;
          float hsq = hs * hs * inv_4hk, hlin = peak - hth;
          float hgain = (hsq > hlin ? hsq : hlin) * inv_p;
          acc.a += dot(c.rgb * hgain, (RGB){.55f, .35f, .10f});
        }
      }
    }
    out[qx] = acc;
  }
}
typedef struct {
  Plane src, core, tail;
  uint8_t *dst_bgra;
  float *dst_rgba;
  const float *amb_x;
  RGB amb_rgb;
  GrainRgbSpec grgb;
  unsigned w, h, grain_a, grain_b;
  float inv_w, inv_h, aspect, r2_scale, falloff;
  float bloom, halation, ca, amb_v, inv_r2, tooth_amt, grain_amt;
  bool glow, pyramid, sep_hal, has_amb, has_grain_rgb;
} CinemaJob;
static void cinema_row(void *ctx, unsigned y) {
  const CinemaJob *j = ctx;
  // Copy scalars into locals so uint8_t writes to row_bgra cannot alias them.
  const Plane src = j->src, core = j->core, tail = j->tail;
  const unsigned w = j->w, h = j->h;
  const float inv_w = j->inv_w, aspect = j->aspect, r2_scale = j->r2_scale;
  const float falloff = j->falloff, bloom = j->bloom, halation = j->halation;
  const float ca = j->ca, tooth_amt = j->tooth_amt, grain_amt = j->grain_amt;
  const bool glow = j->glow, pyramid = j->pyramid, sep_hal = j->sep_hal;
  const bool has_amb = j->has_amb, has_grain_rgb = j->has_grain_rgb;
  const bool has_ca = ca > 0.f, has_bloom = bloom > 0.f, has_hal = halation > 0.f;
  const bool has_tooth = tooth_amt != 0.f, has_grain = grain_amt > 0.f;
  const float *restrict amb_x = j->amb_x;
  const size_t row_off = (size_t)y * w;
  const Pixel *restrict src_row = src.v + row_off;
  uint8_t *restrict row_bgra = j->dst_bgra ? j->dst_bgra + 4 * row_off : NULL;
  float *restrict row_rgba = j->dst_rgba ? j->dst_rgba + 4 * row_off : NULL;
  const float fy = (float)y;
  const float v = (fy + .5f) * j->inv_h, dy = v - .5f, dy2 = dy * dy;
  const float py_half = (fy + .5f) * .5f - .5f;
  const float py_qtr = (fy + .5f) * .25f - .5f;
  const float tooth_scale = 459.f / (float)h;
  ToothOctave tooth_o0, tooth_o1;
  if (has_tooth) {
    float tooth_y = (fy + .5f) * tooth_scale;
    tooth_octave_init(&tooth_o0, tooth_y, 0u);
    tooth_octave_init(&tooth_o1, 2.f * tooth_y + 7.31f, 0x68e31da4u);
  }
  RGB amb_row = {0};
  if (has_amb) {
    float b = v - j->amb_v;
    amb_row = j->amb_rgb * expf(-(b * b) * j->inv_r2);
  }
  const unsigned hy_d0 = row_bgra ? hash32(y + 0x51ed270bu) : 0u;
  const unsigned hy_d1 = row_bgra ? hash32(y + 0xb5297a4du) : 0u;
  unsigned hy_a0 = 0, hy_a1 = 0, hy_b0 = 0, hy_b1 = 0;
  float prev_b0 = 0.f, prev_b1 = 0.f;
  const GrainRgbSpec grgb = j->grgb;
  GrainRgbRow grgb_row;
  if (has_grain && has_grain_rgb) grain_rgb_row_init(&grgb_row, &grgb, y);
  if (has_grain && !has_grain_rgb) {
    hy_a0 = hash32(y + j->grain_a);
    hy_a1 = hash32(y + (j->grain_a ^ 0x9e3779b9u));
    hy_b0 = hash32(y + j->grain_b);
    hy_b1 = hash32(y + 1u + j->grain_b);
    prev_b0 = noise_row(0u, hy_b0);
    prev_b1 = noise_row(0u, hy_b1);
  }
  const bool linear_direct = !row_bgra && !has_tooth && !has_grain;
  for (unsigned x = 0; x < w; x++) {
    float fx = (float)x;
    float u = (fx + .5f) * inv_w, dx = (u - .5f) * aspect;
    float d2 = dx * dx + dy2;
    float r2 = d2 * r2_scale;
    RGB c = src_row[x].rgb;
    if (has_ca) {
      // w, h <= 16384 bounds d2 <= 6.72e7, so sqrtf cannot overflow; 1e-6 guards zero.
      float offset = ca * r2 / fmaxf(.000001f, sqrtf(d2));
      c.r = edge(src, fx - dx * offset, fy - dy * offset).r;
      c.b = edge(src, fx + dx * offset, fy + dy * offset).b;
    }
    if (has_amb)
      c += amb_row * amb_x[x] * (1.f - c);
    if (pyramid) {
      // Pixel centres on the half-size grid, including odd source
      // dimensions. Lens stretch never widens the red film stain.
      Pixel light = edge(core, (fx + .5f) * .5f - .5f, py_half);
      if (has_bloom) c += light.rgb * bloom;
      if (has_hal) c += (RGB){1.f, .095f, .035f} * (light.a * halation);
    } else if (glow) {
      float a = (fx + .5f) * .25f - .5f;
      Pixel far4 = edge(tail, a, py_qtr);
      if (has_bloom)
        c += (edge(core, a, py_qtr).rgb * .55f + far4.rgb * .45f) * bloom;
      if (has_hal) {
        float hstain = sep_hal ? far4.a : dot(far4.rgb, (RGB){.55f, .35f, .10f});
        c += (RGB){1.f, .26f, .08f} * (hstain * halation);
      }
    }
    float gain = 1.f / (1.f + falloff * r2);
    float gain2 = gain * gain;
    if (linear_direct) {
      // Stay in linear light for the deep canvas; the caller encodes once.
      row_rgba[4 * x + 0] = clamp_unit_fin(c.r * gain2);
      row_rgba[4 * x + 1] = clamp_unit_fin(c.g * gain2);
      row_rgba[4 * x + 2] = clamp_unit_fin(c.b * gain2);
      row_rgba[4 * x + 3] = src_row[x].a;
      continue;
    }
    if (row_bgra) {
      c = encode_srgb_px((Pixel){c.r * gain2, c.g * gain2, c.b * gain2, 0.f}).rgb;
    } else {
      for (int k = 0; k < 3; k++)
        c[k] = bs_lin_to_srgb(c[k] * gain2);
    }
    if (has_tooth) {
      float t4, t9;
      tooth_pair(&tooth_o0, &tooth_o1, (fx + .5f) * tooth_scale, &t4, &t9);
      c *= 1.f - .24f * tooth_amt * (1.f - unit(4.f * t4 - 1.1f));
      c += .025f * tooth_amt * unit(2.6f - 4.f * t9) * (1.f - c);
    }
    if (has_grain) {
      float l = dot(c, (RGB){.2126f, .7152f, .0722f});
      if (has_grain_rgb) {
        float sin_w = smooth(l, .14f);
        float hi_w = 1.f - smooth(fmaxf(0.f, l - .45f), .55f);
        float l2 = l * l;
        float dw = sin_w * (.2f + .8f * hi_w) * (1.f - l2 * l2);
        c += grain_rgb_eval(&grgb_row, &grgb, x) * (grain_amt * dw);
      } else {
        float next_b0 = noise_row(x + 1u, hy_b0);
        float next_b1 = noise_row(x + 1u, hy_b1);
        float fine = noise_row(x, hy_a0) + noise_row(x, hy_a1) - 1.f;
        float clump = prev_b0 + next_b0 + prev_b1 + next_b1;
        prev_b0 = next_b0;
        prev_b1 = next_b1;
        float g = fine * .75f + (clump * .5f - 1.f) * 1.05f;
        c += g * grain_amt * (1.f - l * l) * (.4f + .6f * smooth(l, .2f));
      }
    }
    if (row_bgra) {
      float d = (noise_row(x, hy_d0) - noise_row(x, hy_d1)) * (1.f / 255.f);
      for (int k = 0; k < 3; k++) {
        float ck = c[k], m = ck < 1.f - ck ? ck : 1.f - ck;
        row_bgra[4 * x + 2 - k] =
            (uint8_t)(255.f * clamp01_f(ck + d * clamp01_f(255.f * m)) + .5f);
      }
    } else {
      for (int k = 0; k < 3; k++)
        row_rgba[4 * x + k] = bs_srgb_to_lin(clamp_unit_fin(c[k]));
      row_rgba[4 * x + 3] = src_row[x].a;
    }
  }
}
static uint64_t cinema_post_run(uint8_t *dst_bgra, float *dst_rgba, uint32_t w,
                                uint32_t h, const float *p, uint32_t seed) {
  float gp[BS_CINEMA_SLOTS];
  memcpy(gp, p, sizeof gp);
  bool has_hal = gp[BS_CINEMA_HALATION] > 0.f;
  bool sep_hal = has_hal && isfinite(gp[BS_CINEMA_HAL_THRESHOLD]) && gp[BS_CINEMA_HAL_THRESHOLD] > 0.f;
  bool glow = gp[BS_CINEMA_BLOOM] > 0.f || has_hal;
  if (!glow && !gp[BS_CINEMA_CA] && !gp[BS_CINEMA_VIGNETTE] && !gp[BS_CINEMA_GRAIN] &&
      !gp[BS_CINEMA_AMB_STRENGTH] && gp[BS_CINEMA_TOOTH] <= BS_CINEMA_TOOTH_MIN)
    return 1;
  if (bs_consume_fault())
    return reject("CinemaGrade compute encoder unavailable");
  bool src_owned = false, core_owned = false;
  Plane src = {layer_buf_get(1, (size_t)w * (size_t)h, &src_owned), (int)w, (int)h};
  if (!src.v)
    return 0;
  uint64_t area = (uint64_t)w * (uint64_t)h;
  if (dst_bgra) {
    load_plane(src, dst_bgra);
  } else {
    LinearLoadJob lj = {src.v, dst_rgba, w};
    if (area >= 32768u) bs_rows(h, load_linear_row, &lj);
    else for (unsigned y = 0; y < h; y++) load_linear_row(&lj, y);
  }
  unsigned qw = (w + 3) / 4, qh = (h + 3) / 4;
  Plane core = {NULL, (int)qw, (int)qh}, tail = core;
  bool pyramid = glow && gp[BS_CINEMA_PYRAMID] >= 1;
  if (pyramid) {
    Raster light;
    if (!bs_bloom(&light, (Raster){src.v, w, h}, gp, false)) {
      layer_buf_put(src.v, src_owned);
      return reject("cannot allocate bloom pyramid");
    }
    core = (Plane){light.px, (int)light.w, (int)light.h};
    core_owned = true;
  } else if (glow) {
    size_t n = (size_t)qw * qh;
    core.v = layer_buf_get(2, 3 * n, &core_owned);
    if (!core.v) {
      layer_buf_put(src.v, src_owned);
      return 0;
    }
    tail.v = core.v + n;
    float th = lin(unit(gp[BS_CINEMA_THRESHOLD])), knee = fmaxf(.0001f, th * .5f);
    float hth = 0.f, hknee = 0.f;
    if (sep_hal) bs_halation_knee(gp[BS_CINEMA_HAL_THRESHOLD], false, &hth, &hknee);
    GlowDownJob gj = {
        src.v, core.v, w, h, qw, th, knee, 1.f / (4.f * knee + .00001f),
        hth, hknee, sep_hal ? 1.f / (4.f * hknee + .00001f) : 0.f, sep_hal};
    if (area >= 32768u) bs_rows(qh, glow_down_row, &gj);
    else for (unsigned qy = 0; qy < qh; qy++) glow_down_row(&gj, qy);
    float sigma = fminf(64, fmaxf(.8f, gp[BS_CINEMA_SIGMA] * .25f));
    blur(core, core.v + 2 * n, sigma, true);
    memcpy(tail.v, core.v, n * sizeof(Pixel));
    float hs = isfinite(gp[BS_CINEMA_HAL_SPREAD]) ? fminf(1.f, fmaxf(0.f, gp[BS_CINEMA_HAL_SPREAD])) : 0.f;
    float tsigma = hs > 0.f ? fminf(sigma * 1.7320508f * (1.f + hs), 128.f) : sigma * 1.7320508f;
    blur(tail, core.v + 2 * n, tsigma, true);
  }
  float falloff = 1.f / sqrtf(1.f - fminf(BS_CINEMA_VIGNETTE_MAX, unit(gp[BS_CINEMA_VIGNETTE]))) - 1.f;
  float radius = fmaxf(gp[BS_CINEMA_AMB_RADIUS], BS_CINEMA_AMB_RADIUS_MIN);
  float inv_r2 = 1.f / (radius * radius);
  float inv_w = 1.f / (float)w, inv_h = 1.f / (float)h, aspect = (float)w / (float)h;
  bool has_amb = gp[BS_CINEMA_AMB_STRENGTH] > 0.f;
  float amb_stack[4096];
  float *amb_x = NULL;
  if (has_amb) {
    amb_x = w <= 4096u ? amb_stack : malloc((size_t)w * sizeof(float));
    if (!amb_x) {
      layer_buf_put(core.v, core_owned);
      layer_buf_put(src.v, src_owned);
      return 0;
    }
    float amb_u = gp[BS_CINEMA_AMB_U];
    for (unsigned x = 0; x < w; x++) {
      float a = (((float)x + .5f) * inv_w - amb_u) * aspect;
      amb_x[x] = expf(-(a * a) * inv_r2);
    }
  }
  bool has_grain_rgb = gp[BS_CINEMA_GRAIN_SIZE] > 0.f || gp[BS_CINEMA_GRAIN_CHROMA] > 0.f;
  float gsz = isfinite(gp[BS_CINEMA_GRAIN_SIZE]) ? fminf(BS_CINEMA_GRAIN_SIZE_MAX, fmaxf(0.f, gp[BS_CINEMA_GRAIN_SIZE])) : 0.f;
  float gch = isfinite(gp[BS_CINEMA_GRAIN_CHROMA]) ? fminf(1.f, fmaxf(0.f, gp[BS_CINEMA_GRAIN_CHROMA])) : 0.f;
  GrainRgbSpec grgb = {0};
  if (gp[BS_CINEMA_GRAIN] > 0.f && has_grain_rgb)
    grain_rgb_init(&grgb, (float)w, gsz, gch, seed);
  unsigned grain_a = hash32(seed);
  CinemaJob job = {
      .src = src, .core = core, .tail = tail,
      .dst_bgra = dst_bgra, .dst_rgba = dst_rgba, .amb_x = amb_x,
      .amb_rgb = (RGB){gp[BS_CINEMA_AMB_R], gp[BS_CINEMA_AMB_G], gp[BS_CINEMA_AMB_B]} *
                 gp[BS_CINEMA_AMB_STRENGTH],
      .grgb = grgb,
      .w = w, .h = h, .grain_a = grain_a, .grain_b = grain_a ^ 0x85ebca6bu,
      .inv_w = inv_w, .inv_h = inv_h, .aspect = aspect,
      .r2_scale = 4.f / (aspect * aspect + 1.f), .falloff = falloff,
      .bloom = gp[BS_CINEMA_BLOOM], .halation = gp[BS_CINEMA_HALATION],
      .ca = gp[BS_CINEMA_CA], .amb_v = gp[BS_CINEMA_AMB_V], .inv_r2 = inv_r2,
      .tooth_amt = gp[BS_CINEMA_TOOTH], .grain_amt = gp[BS_CINEMA_GRAIN],
      .glow = glow, .pyramid = pyramid, .sep_hal = sep_hal,
      .has_amb = has_amb, .has_grain_rgb = has_grain_rgb,
  };
  if (area >= 16384u) bs_rows(h, cinema_row, &job);
  else for (unsigned y = 0; y < h; y++) cinema_row(&job, y);
  if (amb_x && amb_x != amb_stack) free(amb_x);
  layer_buf_put(core.v, core_owned);
  layer_buf_put(src.v, src_owned);
  return 1;
}
uint64_t bloodshot_cinema_post_slice(uint8_t *dst, uint64_t bytes,
                                     uint32_t w, uint32_t h, const float *p,
                                     uint64_t np, uint32_t seed) {
  if (w > 16384u || h > 16384u)
    return reject("cinema_post_slice dimension exceeds 16384");
  if (!w || !h || !dst || bytes < 4ull * w * h ||
      np != (uint64_t)BS_CINEMA_SLOTS || !p)
    return reject("invalid cinema parameters");
  return cinema_post_run(dst, NULL, w, h, p, seed);
}
// Float-in / float-out linear premultiplied sibling of bloodshot_cinema_post_slice
// for 16-bit deep-canvas readback (no 1/255 8-bit dither).
uint64_t bs_cinema_post_linear(float *rgba, uint64_t floats, uint32_t w,
                               uint32_t h, const float *p, uint64_t np,
                               uint32_t seed) {
  if (w > 16384u || h > 16384u)
    return reject("cinema_post_slice dimension exceeds 16384");
  if (!w || !h || !rgba || floats < 4ull * w * h ||
      np != (uint64_t)BS_CINEMA_SLOTS || !p)
    return reject("invalid cinema parameters");
  return cinema_post_run(NULL, rgba, w, h, p, seed);
}
typedef struct {
  Plane src, mid;
  RGB u, v, normal;
  unsigned w, h;
  float focal, zoom, fnz, wp4, hp5, wp6, hp7, max_r, focus_z, focus_k, sheen;
  bool has_sheen;
} LensWarpJob;
static void lens_warp_row(void *ctx, unsigned y) {
  const LensWarpJob *j = ctx;
  const Plane src = j->src;
  const unsigned w = j->w, h = j->h;
  const float hf = (float)h, mx = (float)(w - 1u), my = (float)(h - 1u);
  const RGB u = j->u, v = j->v, normal = j->normal;
  const float focal = j->focal, zoom = j->zoom, fnz = j->fnz;
  const float wp4 = j->wp4, hp5 = j->hp5, wp6 = j->wp6;
  const float max_r = j->max_r, fz = j->focus_z, fk = j->focus_k, sheen = j->sheen;
  const bool has_sheen = j->has_sheen;
  const float ray_y = ((float)y + .5f - j->hp7) / hf;
  Pixel *restrict out = j->mid.v + (size_t)y * w;
  for (unsigned x = 0; x < w; x++) {
    RGB ray = {((float)x + .5f - wp6) / hf, ray_y, focal};
    float t = fnz / fmaxf(.00001f, dot(ray, normal));
    RGB pos = ray * t;
    pos.z -= focal;
    float a = dot(pos, u), b = dot(pos, v);
    float sx = wp4 + hf * a / zoom - .5f, sy = hp5 + hf * b / zoom - .5f;
    Pixel c;
    if (sx >= 0.f && sx < mx && sy >= 0.f && sy < my) {
      int ix = (int)sx, iy = (int)sy;
      float fa = sx - (float)ix, fb = sy - (float)iy;
      const Pixel *r0 = src.v + (size_t)iy * w + ix, *r1 = r0 + w;
      c = (r0[0] * (1.f - fa) + r0[1] * fa) * (1.f - fb) +
          (r1[0] * (1.f - fa) + r1[1] * fa) * fb;
    } else {
      c = bilinear(src, sx, sy);
    }
    if (has_sheen) {
      float q = (a * .62f + b * .78f + .18f) / .34f;
      c.rgb += sheen * expf(-q * q);
    }
    c.a = max_r * unit((fabsf(pos.z) - fz) * fk);
    out[x] = c;
  }
}
typedef struct {
  Plane mid;
  uint8_t *dst;
  const uint8_t *hud;
  const float *dx, *dy;
  unsigned w, h;
  float vig;
  bool has_hud;
} LensBokehJob;
static void lens_bokeh_row(void *ctx, unsigned y) {
  const LensBokehJob *j = ctx;
  const Plane mid = j->mid;
  const unsigned w = j->w, h = j->h;
  const float wf = (float)w, hf = (float)h, mx = (float)(w - 1u), my = (float)(h - 1u);
  const float fy = (float)y, by = (fy + .5f) / hf - .5f, by2 = by * by;
  const float vig2 = j->vig * 2.f;
  const bool has_hud = j->has_hud;
  const float *restrict dx = j->dx, *restrict dy = j->dy;
  const size_t off = (size_t)y * w;
  const Pixel *restrict mrow = mid.v + off;
  uint8_t *restrict drow = j->dst + 4 * off;
  const uint8_t *restrict hrow = has_hud ? j->hud + 4 * off : NULL;
  for (unsigned x = 0; x < w; x++) {
    Pixel c = mrow[x];
    float fx = (float)x, r = c.a;
    if (r > .5f) {
      RGB sum = {0};
      // Every disk tap satisfies |dx[k]|, |dy[k]| < 1, so strict clearance
      // keeps all 64 bilinear footprints inside [0, w - 1) x [0, h - 1).
      if (fx - r > 0.f && fx + r < mx && fy - r > 0.f && fy + r < my) {
        for (int k = 0; k < 64; k++) {
          float tx = fx + dx[k] * r, ty = fy + dy[k] * r;
          int ix = (int)tx, iy = (int)ty;
          float fa = tx - (float)ix, fb = ty - (float)iy;
          const Pixel *r0 = mid.v + (size_t)iy * w + ix, *r1 = r0 + w;
          sum += ((r0[0] * (1.f - fa) + r0[1] * fa) * (1.f - fb) +
                  (r1[0] * (1.f - fa) + r1[1] * fa) * fb).rgb;
        }
      } else {
        for (int k = 0; k < 64; k++)
          sum += edge(mid, fx + dx[k] * r, fy + dy[k] * r).rgb;
      }
      c.rgb = sum / 64.f;
    }
    float a = (fx + .5f) / wf - .5f;
    c.rgb *= 1.f - vig2 * (a * a + by2);
    c.a = 1.f;
    if (has_hud) {
      Pixel top = load(hrow + 4 * x);
      c = top + c * (1.f - top.a);
    }
    store(drow + 4 * x, c);
  }
}
uint64_t bloodshot_lens_apply_bgra_slice(uint8_t *dst, uint64_t bytes,
                                            const uint8_t *hud, uint64_t nh,
                                            uint32_t w, uint32_t h,
                                            const float *p, uint64_t np) {
  if (!w || !h || w > 8192 || h > 8192 || !dst || bytes < 4ull * w * h ||
      np < 16 || !p || (p[14] && (!hud || nh < 4ull * w * h)))
    return reject("invalid lens input");
  if (bs_consume_fault())
    return reject("MacroLens warp compute encoder unavailable");
  bool src_owned = false, mid_owned = false;
  Plane src = {layer_buf_get(1, (size_t)w * (size_t)h, &src_owned), (int)w, (int)h},
        mid = {layer_buf_get(2, (size_t)w * (size_t)h, &mid_owned), (int)w, (int)h};
  if (!src.v || !mid.v) {
    layer_buf_put(src.v, src_owned);
    layer_buf_put(mid.v, mid_owned);
    return 0;
  }
  load_plane(src, dst);
  float d = .01745329252f, cx = cosf(p[0] * d), sx = sinf(p[0] * d),
        cy = cosf(p[1] * d), sy = sinf(p[1] * d), cz = cosf(p[2] * d),
        sz = sinf(p[2] * d);
  RGB u = {cz * cy, sz * cy, -sy},
      v = {cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx},
      normal = cross(u, v);
  float focal = fmaxf(.2f, p[8]), zoom = fmaxf(.05f, p[3]);
  bool fin_pose = isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]) &&
                  isfinite(p[6]) && isfinite(p[7]) && isfinite(p[8]);
  LensWarpJob wj = {
      .src = src, .mid = mid, .u = u, .v = v, .normal = normal, .w = w, .h = h,
      .focal = focal, .zoom = zoom, .fnz = focal * normal.z,
      .wp4 = w * p[4], .hp5 = h * p[5], .wp6 = w * p[6], .hp7 = h * p[7],
      .max_r = fminf(96, p[9]), .focus_z = p[10], .focus_k = p[11],
      .sheen = p[13], .has_sheen = p[13] != 0.f || !fin_pose,
  };
  bool par = (uint64_t)w * (uint64_t)h >= 16384u;
  if (par) bs_rows(h, lens_warp_row, &wj);
  else for (unsigned y = 0; y < h; y++) lens_warp_row(&wj, y);
  float dx[64], dy[64];
  for (int j = 0; j < 64; j++) {
    float r = sqrtf((j + .5f) / 64);
    dx[j] = r * cosf(j * 2.399963f);
    dy[j] = r * sinf(j * 2.399963f);
  }
  LensBokehJob bj = {
      .mid = mid, .dst = dst, .hud = hud, .dx = dx, .dy = dy,
      .w = w, .h = h, .vig = p[12], .has_hud = p[14] != 0.f,
  };
  if (par) bs_rows(h, lens_bokeh_row, &bj);
  else for (unsigned y = 0; y < h; y++) lens_bokeh_row(&bj, y);
  layer_buf_put(mid.v, mid_owned);
  layer_buf_put(src.v, src_owned);
  return 1;
}