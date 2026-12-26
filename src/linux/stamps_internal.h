// Private vector math, sRGB LUT, noise and SDF helpers for stamps.c.
#pragma once

typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float3 __attribute__((ext_vector_type(3)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned uint2 __attribute__((ext_vector_type(2)));
typedef unsigned char uchar4 __attribute__((ext_vector_type(4), aligned(1)));
typedef unsigned char uchar;
#ifdef _WIN32
// The UCRT's <stdlib.h> defines these as functions; this file's are shader vector intrinsics.
#undef min
#undef max
#endif
static inline float2 bs_min_f2(float2 a, float2 b) { return (float2){fminf(a.x, b.x), fminf(a.y, b.y)}; }
static inline float3 bs_min_f3(float3 a, float3 b) { return (float3){fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)}; }
static inline float4 bs_min_f4(float4 a, float4 b) { return (float4){fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)}; }
static inline float2 bs_max_f2(float2 a, float2 b) { return (float2){fmaxf(a.x, b.x), fmaxf(a.y, b.y)}; }
static inline float3 bs_max_f3(float3 a, float3 b) { return (float3){fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)}; }
static inline float4 bs_max_f4(float4 a, float4 b) { return (float4){fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)}; }
static inline int bs_min_i(int a, int b) { return a < b ? a : b; }
static inline int bs_max_i(int a, int b) { return a > b ? a : b; }
static inline unsigned bs_min_u(unsigned a, unsigned b) { return a < b ? a : b; }
static inline unsigned bs_max_u(unsigned a, unsigned b) { return a > b ? a : b; }
#define min(a, b) _Generic((a), float: fminf, double: fmin, float2: bs_min_f2, float3: bs_min_f3, float4: bs_min_f4, int: bs_min_i, unsigned: bs_min_u)((a), (b))
#define max(a, b) _Generic((a), float: fmaxf, double: fmax, float2: bs_max_f2, float3: bs_max_f3, float4: bs_max_f4, int: bs_max_i, unsigned: bs_max_u)((a), (b))
#define abs(a) __builtin_elementwise_abs(a)
#define floor(a) __builtin_elementwise_floor(a)
#define exp(a) __builtin_elementwise_exp(a)
#define clamp(a, l, h) min(max((a), (__typeof__(a))(l)), (__typeof__(a))(h))
#define mix(a, b, w) ((a) + ((b) - (a)) * (w))
#define fract(x) ((x) - floor(x))
#define step(a, b) ((b) >= (a) ? 1.f : 0.f)
#define smoothstep sstep
#define float2(...) ((float2){__VA_ARGS__})
#define float3(...) ((float3){__VA_ARGS__})
#define float4(...) ((float4){__VA_ARGS__})
#define uint2(...) ((uint2){__VA_ARGS__})
#define uchar4(...) ((uchar4){__VA_ARGS__})
#define uchar(x) ((uchar)(x))
#define dot(a, b) ((a).x * (b).x + (a).y * (b).y)
static inline float length(float2 v) { return sqrtf(dot(v, v)); }
static inline float2 normalize(float2 v) { return v / length(v); }
static inline float3 sf_to_lin(float3 c) {
  for (int i = 0; i < 3; i++)
    c[i] =
        c[i] <= .04045f ? c[i] / 12.92f : powf((c[i] + .055f) / 1.055f, 2.4f);
  return c;
}
static float srgb_lin_lut[256];
static pthread_once_t srgb_lut_once = PTHREAD_ONCE_INIT;
static void init_srgb_lut(void) {
  for (int i = 0; i < 256; i++) {
    float t = i / 255.f;
    srgb_lin_lut[i] = t <= .04045f ? t / 12.92f : powf((t + .055f) / 1.055f, 2.4f);
  }
}
static inline float3 sf_to_srgb(float3 c) {
  c = clamp(c, 0.f, 1.f);
  float3 s = __builtin_elementwise_sqrt(__builtin_elementwise_sqrt(c));
  float3 p = ((((((-0.0719658426f * s + 0.376334839f) * s - 0.865389785f) * s + 1.17733616f) * s - 1.13820809f) * s +
      1.45586885f) * s + 0.124537033f) * s - 0.0585134138f;
  float3 e = float3(c.x <= .0031308f ? 12.92f * c.x : p.x, c.y <= .0031308f ? 12.92f * c.y : p.y, c.z <= .0031308f ? 12.92f * c.z : p.z);
  return clamp(e, 0.f, 1.f);
}
static inline float bs_ign(float2 px) {
  return fract(52.9829189f * fract(.06711056f * px.x + .00583715f * px.y));
}
static inline uint bs_pcg(uint v) {
  uint s = v * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
static inline float bs_tpdf(uint2 g) {
  return bs_ign(float2(g.x, g.y)) -
         (bs_pcg(bs_pcg(g.x) + g.y) >> 8) / 16777216.f;
}
static inline float3 bs_bgra_rgb(uchar4 d) {
  return __builtin_convertvector(d.zyx, float3) / 255.f;
}
static inline float3 bs_bgra_lin(uchar4 d) { return float3(srgb_lin_lut[d.z], srgb_lin_lut[d.y], srgb_lin_lut[d.x]); }
static inline float bs_bgra_a(uchar4 d) { return d.w / 255.f; }
static inline uchar4 bs_bgra(float3 c, float a) {
  float4 v = {c.z, c.y, c.x, a};
  return __builtin_convertvector(clamp(v, 0.f, 1.f) * 255.f + .5f, uchar4);
}

static const float3 BG = ((float3)(0.0f));
static const float3 RED = float3(1.0f, 42.0f / 255.0f, 42.0f / 255.0f);
static const float3 CORAL = float3(1.0f, 0.56f, 0.48f);
static const float3 SHEET_BG = ((float3)(10.0f / 255.0f));
static const float3 SHEET_RED = float3(220.0f, 31.0f, 58.0f) / 255.0f;
static const float3 SHEET_WET = float3(244.0f, 104.0f, 118.0f) / 255.0f;
// The site's HATCH 0.11 / FRAME 0.14, lifted so the void survives H.264 at
// 1080p.
static const float3 HATCH = ((float3)(0.18f));
static const float3 FRAME = ((float3)(0.22f));

// A rounded rect with continuous-curvature corners: an L^2.6 superellipse of
// radius 1.2 r.
static inline float sdSurface(float2 p, float2 hs, float r) {
  float rr = min(r * 1.2f, min(hs.x, hs.y));
  float2 q = abs(p) - (hs - rr);
  float2 m = max(q, ((float2)(0.0f)));
  float corner = (m.x == 0.0f || m.y == 0.0f) ? (m.x + m.y) : powf(powf(m.x, 2.6f) + powf(m.y, 2.6f), 1.0f / 2.6f);
  return corner + min(max(q.x, q.y), 0.0f) - rr;
}
// A Gaussian-blurred edge at signed distance d (a logistic fit to the normal
// CDF).
static inline float sf_shadow(float d, float sigma) {
  return 1.0f / (1.0f + exp(1.702f * d / max(sigma, 0.01f)));
}

static inline float hash(float2 p) {
  // Round the two products before fract. Contracting x * k - floor(x * k)
  // carries the low bits into the hash and moves the stipple to different cells.
#pragma clang fp contract(off)
  p = fract(p * float2(123.34f, 456.21f));
  // Metal rounds the x term first and fuses the y multiply with the sum.
  p += fmaf(p.y, p.y + 45.32f, p.x * (p.x + 45.32f));
  return fract(p.x * p.y);
}
static inline float noise(float2 p) {
  float2 i = floor(p);
  float2 f = fract(p);
  float2 u = f * f * (3.0f - 2.0f * f);
  return mix(
      mix(hash(i), hash(i + float2(1.0f, 0.0f)), u.x),
      mix(hash(i + float2(0.0f, 1.0f)), hash(i + float2(1.0f, 1.0f)), u.x),
      u.y);
}
// GLSL mat2(0.8, 0.6, -0.6, 0.8) is column-major: r * p = (0.8 x - 0.6 y, 0.6 x
// + 0.8 y).
static inline float2 rot(float2 p) {
  return float2(0.8f * p.x - 0.6f * p.y, 0.6f * p.x + 0.8f * p.y);
}
static inline float fbm4(float2 p) {
  float v = 0.0f;
  float a = 0.5f;
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p = rot(p) * 2.03f + 11.7f;
    a *= 0.5f;
  }
  return v;
}
static inline float fbm5(float2 p) {
  float v = 0.0f;
  float a = 0.5f;
  for (int i = 0; i < 5; i++) {
    v += a * noise(p);
    p = rot(p) * 2.03f + 11.7f;
    a *= 0.5f;
  }
  return v;
}
// GLSL mod (floored), not C fmod (truncated): the hatch must not mirror across
// x + y = 0.
static inline float gmod(float x, float m) { return x - m * floor(x / m); }
static inline float sstep(float e0, float e1, float x) {
  float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

static inline float causticAt(float2 css, float seed, float t) {
  float2 p =
      float2(css.x / 30.0f, css.y / 14.0f) + float2(seed * 3.1f, seed * 1.7f);
  float w1 =
      sinf(p.x * 2.1f - t * 1.1f + fbm4(p + float2(-t * 0.35f, 0.0f)) * 3.6f);
  float w2 = sinf(p.y * 2.8f + t * 0.85f +
                  fbm4(p * 1.2f + float2(0.0f, t * 0.25f)) * 3.0f);
  return powf(clamp(0.5f + 0.5f * (w1 * w2), 0.0f, 1.0f), 1.3f);
}

static inline float sdBloodDrop(float2 p) {
  float r1 = 0.376f;
  p.y += r1 * 0.3068f;
  p.x = abs(p.x);
  float r2 = r1 * 0.1266f;
  float h = r1 * 1.487f;
  float b = (r1 - r2) / h;
  float a = sqrtf(max(0.0f, 1.0f - b * b));
  float k = dot(p, float2(-b, a));
  if (k < 0.0f)
    return length(p) - r1;
  if (k > a * h)
    return length(p - float2(0.0f, h)) - r2;
  return dot(p, float2(a, b)) - r1;
}

// exp(-d^2 / 2 sigma^2)
static inline float ob_gauss(float d, float sigma) {
  float q = d / max(sigma, 1.0e-3f);
  return exp(-0.5f * q * q);
}
// Lands HDR emission E on linear dst through a filmic shoulder: additive in the
// dark, never past 1.
static inline float3 ob_expose(float3 dl, float3 E) {
  return 1.0f - (1.0f - clamp(dl, 0.0f, 1.0f)) * exp(-E);
}

// The destination pixel, read only once a stamp reaches it: most of a stamp's
// band is untouched.
#define sh_load(img, idx, dst, da, loaded, d8, fb)                             \
  do {                                                                         \
    if (!loaded) {                                                             \
      d8 = img[idx]; \
      dst = bs_bgra_rgb(d8); \
      da = bs_bgra_a(d8); \
      loaded = true; fb = true;                                                \
    }                                                                          \
  } while (0)
