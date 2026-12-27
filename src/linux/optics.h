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
static float noise(unsigned x, unsigned y, unsigned seed) {
  return (hash32(x + hash32(y + seed)) >> 8) / 16777216.f;
}
static float grain(unsigned x, unsigned y, unsigned seed) {
  unsigned a = hash32(seed), b = a ^ 0x85ebca6bu;
  float fine = noise(x, y, a) + noise(x, y, a ^ 0x9e3779b9u) - 1;
  float clump = noise(x, y, b) + noise(x + 1, y, b) + noise(x, y + 1, b) +
                noise(x + 1, y + 1, b);
  return fine * .75f + (clump * .5f - 1) * 1.05f;
}
static float qnoise(float u, float v, unsigned seed) {
  float fi = floorf(u), fj = floorf(v);
  float fx = u - fi, fy = v - fj;
  fx = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
  fy = fy * fy * fy * (fy * (fy * 6.f - 15.f) + 10.f);
  unsigned i = (unsigned)((int)fi + 1048576), j = (unsigned)((int)fj + 1048576);
  unsigned hy0 = hash32(j + seed), hy1 = hash32(j + 1u + seed);
  float a = (float)(hash32(i + hy0) >> 8) * (1.f - fx) + (float)(hash32(i + 1u + hy0) >> 8) * fx;
  float b = (float)(hash32(i + hy1) >> 8) * (1.f - fx) + (float)(hash32(i + 1u + hy1) >> 8) * fx;
  float vx = 1.f - 2.f * fx * (1.f - fx), vy = 1.f - 2.f * fy * (1.f - fy);
  return ((a * (1.f - fy) + b * fy) * (1.f / 16777216.f) - .5f) / sqrtf(vx * vy);
}
static float cloud(float px, float py, unsigned seed) {
  float sx = noise(17u, 53u, seed) * 256.f, sy = noise(97u, 131u, seed) * 256.f;
  float q1x = .9238795f * px + .3826834f * py + sx;
  float q1y = -.3826834f * px + .9238795f * py + sy;
  float q2x = (.7986355f * px - .6018150f * py) * .52f + sy + 31.7f;
  float q2y = (.6018150f * px + .7986355f * py) * .52f + sx + 19.3f;
  return (qnoise(q1x, q1y, seed) + .55f * qnoise(q2x, q2y, seed ^ 0x9e3779b9u)) * 1.3077f;
}
static RGB grain_rgb(unsigned x, unsigned y, float w, float size_ref, float chroma, unsigned seed) {
  float gs = fmaxf(fmaxf(size_ref, 1.f) * (w / 1920.f), .75f);
  unsigned s = hash32(seed ^ 0x243f6a88u);
  float px = (x + .5f) / gs, py = (y + .5f) / gs;
  float luma = cloud(px, py, s);
  if (chroma <= 0.f) return (RGB){luma, luma, luma};
  float r = cloud(px + 17.3f, py + 5.1f, s ^ 0x85ebca6bu);
  float g = cloud(px + 3.7f, py + 29.9f, s ^ 0xc2b2ae35u);
  float b = cloud(px + 41.1f, py + 13.7f, s ^ 0x27d4eb2fu);
  float nrm = 1.f / sqrtf(fmaxf(1.f - 2.f * chroma * (1.f - chroma), .25f));
  float wr = (1.f + .06f * chroma) * nrm, wg = (1.f - .08f * chroma) * nrm, wb = (1.f + .12f * chroma) * nrm;
  return (RGB){(luma + (r - luma) * chroma) * wr, (luma + (g - luma) * chroma) * wg, (luma + (b - luma) * chroma) * wb};
}
static float lattice(float u, float v, unsigned seed) {
  int i = floorf(u), j = floorf(v);
  float x = smooth(u - i, 1), y = smooth(v - j, 1);
  i += 8192;
  j += 8192;
  return (1 - y) * ((1 - x) * noise(i, j, seed) + x * noise(i + 1, j, seed)) +
         y * ((1 - x) * noise(i, j + 1, seed) + x * noise(i + 1, j + 1, seed));
}
static float tooth(float u, float v, unsigned seed) {
  RGB c;
  for (unsigned ch = 0; ch < 3; ch++) {
    unsigned s = hash32(seed * 3 + ch + 1);
    c[ch] = (lattice(u, v, s) +
             .5f * lattice(2 * u + 7.31f, 2 * v + 7.31f, s ^ 0x68e31da4u)) /
            1.5f;
  }
  return .5f + (dot(c, (RGB){.2126, .7152, .0722}) - .5f) * .7f;
}
static float encode(float x) { return bs_lin_to_srgb(x); }
static Pixel edge(Plane p, float x, float y) {
  return bilinear(p, fminf(fmaxf(x, 0), p.w - 1), fminf(fmaxf(y, 0), p.h - 1));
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
static uint64_t cinema_post_run(uint8_t *dst_bgra, float *dst_rgba, uint32_t w,
                                uint32_t h, const float *p, uint32_t seed) {
  float gp[BS_CINEMA_SLOTS];
  memcpy(gp, p, sizeof gp);
  bool sep_hal = isfinite(gp[BS_CINEMA_HAL_THRESHOLD]) && gp[BS_CINEMA_HAL_THRESHOLD] > 0.f;
  bool glow = gp[BS_CINEMA_BLOOM] > 0 || gp[BS_CINEMA_HALATION] > 0;
  if (!glow && !gp[BS_CINEMA_CA] && !gp[BS_CINEMA_VIGNETTE] && !gp[BS_CINEMA_GRAIN] &&
      !gp[BS_CINEMA_AMB_STRENGTH] && gp[BS_CINEMA_TOOTH] <= BS_CINEMA_TOOTH_MIN)
    return 1;
  if (bs_consume_fault())
    return reject("CinemaGrade compute encoder unavailable");
  bool src_owned = false;
  Plane src = {layer_buf_get(1, (size_t)w * (size_t)h, &src_owned), (int)w, (int)h};
  if (!src.v)
    return 0;
  if (dst_bgra) {
    for (size_t i = 0; i < (size_t)w * h; i++)
      src.v[i] = load(dst_bgra + 4 * i);
  } else {
    for (size_t i = 0; i < (size_t)w * h; i++) {
      const float *s = dst_rgba + 4 * i;
      src.v[i] = (Pixel){clamp_unit_fin(s[0]), clamp_unit_fin(s[1]),
                         clamp_unit_fin(s[2]), clamp_unit_fin(s[3])};
    }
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
  } else if (glow) {
    size_t n = (size_t)qw * qh;
    core.v = calloc(3 * n, sizeof(Pixel));
    if (!core.v) {
      layer_buf_put(src.v, src_owned);
      return 0;
    }
    tail.v = core.v + n;
    float th = lin(unit(gp[BS_CINEMA_THRESHOLD])), knee = fmaxf(.0001f, th * .5f);
    float hth = 0.f, hknee = 0.f;
    if (sep_hal) bs_halation_knee(gp[BS_CINEMA_HAL_THRESHOLD], false, &hth, &hknee);
    for (unsigned y = 0; y < h; y++)
      for (unsigned x = 0; x < w; x++) {
        Pixel c = src.v[y * w + x];
        float peak = fmaxf(c.r, fmaxf(c.g, c.b));
        float soft = fminf(2 * knee, fmaxf(0, peak - th + knee));
        float gain = fmaxf(soft * soft / (4 * knee + .00001f), peak - th) /
                     fmaxf(peak, .00001f) / 16;
        Pixel *slot = &core.v[(y / 4) * qw + x / 4];
        slot->rgb += c.rgb * gain;
        if (sep_hal) {
          float hs = fminf(2 * hknee, fmaxf(0, peak - hth + hknee));
          float hgain = fmaxf(hs * hs / (4 * hknee + .00001f), peak - hth) /
                        fmaxf(peak, .00001f) / 16;
          slot->a += dot(c.rgb * hgain, (RGB){.55f, .35f, .10f});
        }
      }
    float sigma = fminf(64, fmaxf(.8f, gp[BS_CINEMA_SIGMA] * .25f));
    blur(core, core.v + 2 * n, sigma, true);
    memcpy(tail.v, core.v, n * sizeof(Pixel));
    float hs = isfinite(gp[BS_CINEMA_HAL_SPREAD]) ? fminf(1.f, fmaxf(0.f, gp[BS_CINEMA_HAL_SPREAD])) : 0.f;
    float tsigma = hs > 0.f ? fminf(sigma * 1.7320508f * (1.f + hs), 128.f) : sigma * 1.7320508f;
    blur(tail, core.v + 2 * n, tsigma, true);
  }
  float falloff = 1 / sqrtf(1 - fminf(BS_CINEMA_VIGNETTE_MAX, unit(gp[BS_CINEMA_VIGNETTE]))) - 1;
  float radius = fmaxf(gp[BS_CINEMA_AMB_RADIUS], BS_CINEMA_AMB_RADIUS_MIN);
  float aspect = (float)w / h;
  for (unsigned y = 0; y < h; y++)
    for (unsigned x = 0; x < w; x++) {
      unsigned i = y * w + x;
      float u = (x + .5f) / w, v = (y + .5f) / h, dx = (u - .5f) * aspect,
            dy = v - .5f;
      float r2 = (dx * dx + dy * dy) * 4 / (aspect * aspect + 1);
      RGB c = src.v[i].rgb;
      if (gp[BS_CINEMA_CA] > 0) {
        float offset = gp[BS_CINEMA_CA] * r2 / fmaxf(.000001f, hypotf(dx, dy));
        c.r = edge(src, x - dx * offset, y - dy * offset).r;
        c.b = edge(src, x + dx * offset, y + dy * offset).b;
      }
      if (gp[BS_CINEMA_AMB_STRENGTH] > 0) {
        float a = (u - gp[BS_CINEMA_AMB_U]) * aspect, b = v - gp[BS_CINEMA_AMB_V];
        c += (RGB){gp[BS_CINEMA_AMB_R], gp[BS_CINEMA_AMB_G], gp[BS_CINEMA_AMB_B]} *
             gp[BS_CINEMA_AMB_STRENGTH] *
             expf(-(a * a + b * b) / (radius * radius)) * (1.f - c);
      }
      if (pyramid) {
        // Pixel centres on the half-size grid, including odd source
        // dimensions. Lens stretch never widens the red film stain.
        Pixel light = edge(core, (x + .5f) / 2 - .5f, (y + .5f) / 2 - .5f);
        c += light.rgb * gp[BS_CINEMA_BLOOM] + (RGB){1, .095f, .035f} * (light.a * gp[BS_CINEMA_HALATION]);
      } else if (glow) {
        float a = (x + .5f) / 4 - .5f, b = (y + .5f) / 4 - .5f;
        Pixel far4 = edge(tail, a, b);
        RGB far = far4.rgb;
        c += (edge(core, a, b).rgb * .55f + far * .45f) * gp[BS_CINEMA_BLOOM];
        float hstain = sep_hal ? far4.a : dot(far, (RGB){.55f, .35f, .10f});
        c += (RGB){1, .26, .08} * (hstain * gp[BS_CINEMA_HALATION]);
      }
      float gain = 1 / (1 + falloff * r2);
      if (!dst_bgra && !gp[BS_CINEMA_TOOTH] && !(gp[BS_CINEMA_GRAIN] > 0.f)) {
        // Stay in linear light for the deep canvas; the caller encodes once.
        for (int k = 0; k < 3; k++)
          dst_rgba[4 * (size_t)i + (size_t)k] = clamp_unit_fin(c[k] * gain * gain);
        dst_rgba[4 * (size_t)i + 3] = src.v[i].a;
        continue;
      }
      for (int k = 0; k < 3; k++)
        c[k] = encode(c[k] * gain * gain);
      if (gp[BS_CINEMA_TOOTH]) {
        float a = (x + .5f) * 459 / h, b = (y + .5f) * 459 / h;
        c *= 1 - .24f * gp[BS_CINEMA_TOOTH] * (1 - unit(4 * tooth(a, b, 4) - 1.1f));
        c += .025f * gp[BS_CINEMA_TOOTH] * unit(2.6f - 4 * tooth(a, b, 9)) * (1.f - c);
      }
      if (gp[BS_CINEMA_GRAIN] > 0.f) {
        float l = dot(c, (RGB){.2126, .7152, .0722});
        if (gp[BS_CINEMA_GRAIN_SIZE] > 0.f || gp[BS_CINEMA_GRAIN_CHROMA] > 0.f) {
          float gsz = isfinite(gp[BS_CINEMA_GRAIN_SIZE]) ? fminf(BS_CINEMA_GRAIN_SIZE_MAX, fmaxf(0.f, gp[BS_CINEMA_GRAIN_SIZE])) : 0.f;
          float gch = isfinite(gp[BS_CINEMA_GRAIN_CHROMA]) ? fminf(1.f, fmaxf(0.f, gp[BS_CINEMA_GRAIN_CHROMA])) : 0.f;
          float sin_w = smooth(l, .14f);
          float hi_w = 1.f - smooth(fmaxf(0.f, l - .45f), .55f);
          float l2 = l * l;
          float dw = sin_w * (.2f + .8f * hi_w) * (1.f - l2 * l2);
          c += grain_rgb(x, y, (float)w, gsz, gch, seed) * (gp[BS_CINEMA_GRAIN] * dw);
        } else {
          c += grain(x, y, seed) * gp[BS_CINEMA_GRAIN] * (1 - l * l) *
               (.4f + .6f * smooth(l, .2f));
        }
      }
      if (dst_bgra) {
        float d = noise(x, y, 0x51ed270bu) - noise(x, y, 0xb5297a4du);
        for (int k = 0; k < 3; k++)
          dst_bgra[4 * i + 2 - k] =
              byte(c[k] + d / 255 * unit(255 * fminf(c[k], 1 - c[k])));
      } else {
        for (int k = 0; k < 3; k++)
          dst_rgba[4 * (size_t)i + (size_t)k] = bs_srgb_to_lin(clamp_unit_fin(c[k]));
        dst_rgba[4 * (size_t)i + 3] = src.v[i].a;
      }
    }
  free(core.v);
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
  for (unsigned i = 0; i < w * h; i++)
    src.v[i] = load(dst + 4 * i);
  float d = .01745329252f, cx = cosf(p[0] * d), sx = sinf(p[0] * d),
        cy = cosf(p[1] * d), sy = sinf(p[1] * d), cz = cosf(p[2] * d),
        sz = sinf(p[2] * d);
  RGB u = {cz * cy, sz * cy, -sy},
      v = {cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx},
      normal = cross(u, v);
  float focal = fmaxf(.2f, p[8]), zoom = fmaxf(.05f, p[3]);
  for (unsigned y = 0; y < h; y++)
    for (unsigned x = 0; x < w; x++) {
      RGB ray = {(x + .5f - w * p[6]) / h, (y + .5f - h * p[7]) / h, focal};
      float t = focal * normal.z / fmaxf(.00001f, dot(ray, normal));
      RGB pos = ray * t;
      pos.z -= focal;
      float a = dot(pos, u), b = dot(pos, v);
      Pixel c = bilinear(src, w * p[4] + h * a / zoom - .5f,
                         h * p[5] + h * b / zoom - .5f);
      float q = (a * .62f + b * .78f + .18f) / .34f;
      c.rgb += p[13] * expf(-q * q);
      c.a = fminf(96, p[9]) * unit((fabsf(pos.z) - p[10]) * p[11]);
      mid.v[y * w + x] = c;
    }
  float dx[64], dy[64];
  for (int j = 0; j < 64; j++) {
    float r = sqrtf((j + .5f) / 64);
    dx[j] = r * cosf(j * 2.399963f);
    dy[j] = r * sinf(j * 2.399963f);
  }
  for (unsigned y = 0; y < h; y++)
    for (unsigned x = 0; x < w; x++) {
      unsigned i = y * w + x;
      Pixel c = mid.v[i];
      float r = c.a;
      if (r > .5f) {
        RGB sum = {0};
        for (int j = 0; j < 64; j++)
          sum += edge(mid, x + dx[j] * r, y + dy[j] * r).rgb;
        c.rgb = sum / 64.f;
      }
      float a = (x + .5f) / w - .5f, b = (y + .5f) / h - .5f;
      c.rgb *= 1 - p[12] * 2 * (a * a + b * b);
      c.a = 1;
      if (p[14]) {
        Pixel top = load(hud + 4 * i);
        c = top + c * (1 - top.a);
      }
      store(dst + 4 * i, c);
    }
  layer_buf_put(mid.v, mid_owned);
  layer_buf_put(src.v, src_owned);
  return 1;
}