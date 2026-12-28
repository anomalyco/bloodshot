// Scene-linear print optics (8-band Cauchy spectral CA, 3-depth emulsion
// halation, and base-3 factored diffraction rays). Mirrors print_encode in
// src/mac/bloom_mac.m and src/mac/shaders/cinema_print.metal.inc.
// Included once by src/linux/bloom.c after psf_reflect and psf_reduce_{h,v}.
#pragma once

static inline V4 print_finite(V4 c) {
  return (V4){
      isfinite(c.x) ? c.x : 0.f,
      isfinite(c.y) ? c.y : 0.f,
      isfinite(c.z) ? c.z : 0.f,
      isfinite(c.w) ? c.w : 0.f,
  };
}

static inline float print_clamp_pos(float v, float hi) {
  return isfinite(v) ? fminf(hi, fmaxf(0.f, v)) : 0.f;
}

// Bilinear RGB sample in pixel coordinates with clamp-to-zero borders.
static inline V print_sample_zero(Raster p, float qx, float qy) {
  float fx = qx - 0.5f, fy = qy - 0.5f;
  if (!(fx > -1.f && fy > -1.f && fx < (float)p.w && fy < (float)p.h))
    return rgb(0.f);
  int ix = (int)floorf(fx), iy = (int)floorf(fy);
  float ax = fx - (float)ix, ay = fy - (float)iy;
  bool x0 = ix >= 0 && (unsigned)ix < p.w;
  bool x1 = (ix + 1) >= 0 && (unsigned)(ix + 1) < p.w;
  bool y0 = iy >= 0 && (unsigned)iy < p.h;
  bool y1 = (iy + 1) >= 0 && (unsigned)(iy + 1) < p.h;
  V c00 = (x0 && y0) ? bs_finite_rgb(p.px[(size_t)iy * p.w + (size_t)ix].xyz) : rgb(0.f);
  V c10 = (x1 && y0) ? bs_finite_rgb(p.px[(size_t)iy * p.w + (size_t)(ix + 1)].xyz) : rgb(0.f);
  V c01 = (x0 && y1) ? bs_finite_rgb(p.px[(size_t)(iy + 1) * p.w + (size_t)ix].xyz) : rgb(0.f);
  V c11 = (x1 && y1) ? bs_finite_rgb(p.px[(size_t)(iy + 1) * p.w + (size_t)(ix + 1)].xyz) : rgb(0.f);
  return mix(mix(c00, c10, ax), mix(c01, c11, ax), ay);
}

static void print_prism(Raster dst, Raster src, float reach) {
  V resp[8], mass = rgb(0.f);
  float shift[8];
  const float inv_670 = 1.f / (670.f * 670.f);
  const float inv_span = 1.f / (1.f / (430.f * 430.f) - inv_670);
  for (int i = 0; i < 8; ++i) {
    float nm = 430.f + (float)i * (240.f / 7.f);
    float xr = (nm - 615.f) / 38.f;
    float xg = (nm - 540.f) / 32.f;
    float xb = (nm - 455.f) / 28.f;
    resp[i] = v3(expf(-0.5f * xr * xr), expf(-0.5f * xg * xg), expf(-0.5f * xb * xb));
    mass += resp[i];
    float t = (1.f / (nm * nm) - inv_670) * inv_span;
    shift[i] = 2.f * t - 1.f;
  }
  const float sw = (float)src.w, sh = (float)src.h;
  const float inv_len = 1.f / hypotf(sw, sh);
  for (unsigned y = 0; y < src.h; ++y) {
    float qy = (float)y + 0.5f;
    float fy = (2.f * qy - sh) * inv_len;
    float edge_y = fminf(qy - 1.5f, sh - qy - 1.5f);
    for (unsigned x = 0; x < src.w; ++x) {
      float qx = (float)x + 0.5f;
      float fx = (2.f * qx - sw) * inv_len;
      float r2 = fx * fx + fy * fy;
      float dx = fx * r2 * reach, dy = fy * r2 * reach;
      size_t idx = (size_t)y * src.w + x;
      V4 center = print_finite(src.px[idx]);
      float room_x = fminf(qx - 1.5f, sw - qx - 1.5f) / fmaxf(fabsf(dx) * 1.25f, 1.e-6f);
      float room_y = edge_y / fmaxf(fabsf(dy) * 1.25f, 1.e-6f);
      float u = fminf(1.f, fmaxf(0.f, fminf(room_x, room_y)));
      float fade = u * u * (3.f - 2.f * u);
      dx *= fade;
      dy *= fade;
      if (dx != 0.f || dy != 0.f) {
        V acc = rgb(0.f);
        for (int i = 0; i < 8; ++i) {
          V t = print_sample_zero(src, qx + shift[i] * dx, qy + shift[i] * dy);
          acc += resp[i] * (t - center.xyz);
        }
        center.xyz += acc / mass;
      }
      dst.px[idx] = center;
    }
  }
}

static void print_highlights(Raster dst, Raster src, float threshold, bool mono) {
  size_t n = (size_t)src.w * (size_t)src.h;
  for (size_t i = 0; i < n; ++i) {
    V c = vmax(rgb(0.f), vmin(rgb(262016.f), bs_finite_rgb(src.px[i].xyz)));
    float pk = fmaxf(c.x, fmaxf(c.y, c.z));
    c *= fmaxf(pk - threshold, 0.f) / fmaxf(pk, 1.e-6f);
    if (mono) {
      float m = 0.55f * c.x + 0.35f * c.y + 0.10f * c.z;
      dst.px[i] = (V4){ m, m, m, m };
    } else {
      dst.px[i] = (V4){ c.x, c.y, c.z, 0.f };
    }
  }
}

// Mirrors bs_gauss_taps in src/mac/metal_shared.m (paired bilinear weights).
static int print_gauss_taps(float sigma, int max_taps, float *taps, float *w0) {
  if (!(sigma > 0.f) || !isfinite(sigma) || max_taps <= 0) {
    *w0 = 1.f;
    return 0;
  }
  const long cap = 2L * (long)max_taps;
  const double want = (double)ceilf(3.f * sigma);
  long r = want >= (double)cap ? cap : (long)want;
  if (r < 1) r = 1;
  const double inv = 1.0 / (2.0 * (double)sigma * (double)sigma);
  double sum = 1.0;
  for (long i = 1; i <= r; ++i)
    sum += 2.0 * exp(-(double)(i * i) * inv);
  int n = 0;
  for (long i = 1; i <= r; i += 2) {
    const double g1 = exp(-(double)(i * i) * inv);
    const double g2 = (i + 1 <= r) ? exp(-(double)((i + 1) * (i + 1)) * inv) : 0.0;
    const double w = g1 + g2;
    if (w <= 0.0) break;
    taps[2 * n] = (float)(((double)i * g1 + (double)(i + 1) * g2) / w);
    taps[2 * n + 1] = (float)(w / sum);
    ++n;
  }
  *w0 = (float)(1.0 / sum);
  return n;
}

static void print_blur_h(float *dst, Raster src, float w0, const float *taps, int ntaps) {
  int nw = (int)src.w;
  for (unsigned y = 0; y < src.h; ++y) {
    const V4 *srow = src.px + (size_t)y * src.w;
    float *drow = dst + (size_t)y * src.w;
    for (int x = 0; x < nw; ++x) {
      float v = srow[x].x * w0;
      for (int i = 0; i < ntaps; ++i) {
        float off = taps[2 * i], wt = taps[2 * i + 1];
        float fp = (float)x + off, fm = (float)x - off;
        int ip = (int)floorf(fp), im = (int)floorf(fm);
        float ap = fp - (float)ip, am = fm - (float)im;
        float vp = (1.f - ap) * srow[psf_reflect(ip, nw)].x + ap * srow[psf_reflect(ip + 1, nw)].x;
        float vm = (1.f - am) * srow[psf_reflect(im, nw)].x + am * srow[psf_reflect(im + 1, nw)].x;
        v += (vp + vm) * wt;
      }
      drow[x] = v;
    }
  }
}

static void print_blur_v(float *dst, const float *src, unsigned w, unsigned h,
                         float w0, const float *taps, int ntaps) {
  int nh = (int)h;
  for (int y = 0; y < nh; ++y) {
    const float *crow = src + (size_t)y * w;
    float *drow = dst + (size_t)y * w;
    for (unsigned x = 0; x < w; ++x) drow[x] = crow[x] * w0;
    for (int i = 0; i < ntaps; ++i) {
      float off = taps[2 * i], wt = taps[2 * i + 1];
      float fp = (float)y + off, fm = (float)y - off;
      int ip = (int)floorf(fp), im = (int)floorf(fm);
      float ap = fp - (float)ip, am = fm - (float)im;
      const float *rp0 = src + (size_t)psf_reflect(ip, nh) * w;
      const float *rp1 = src + (size_t)psf_reflect(ip + 1, nh) * w;
      const float *rm0 = src + (size_t)psf_reflect(im, nh) * w;
      const float *rm1 = src + (size_t)psf_reflect(im + 1, nh) * w;
      for (unsigned x = 0; x < w; ++x) {
        float vp = (1.f - ap) * rp0[x] + ap * rp1[x];
        float vm = (1.f - am) * rm0[x] + am * rm1[x];
        drow[x] += (vp + vm) * wt;
      }
    }
  }
}

static void print_emulsion(Raster sum, const float *layer, unsigned lw, unsigned lh, V tint) {
  int nlw = (int)lw, nlh = (int)lh;
  float sx = (float)lw / (float)sum.w, sy = (float)lh / (float)sum.h;
  for (unsigned y = 0; y < sum.h; ++y) {
    float fy = ((float)y + 0.5f) * sy - 0.5f;
    int iy = (int)floorf(fy);
    float ay = fy - (float)iy;
    const float *r0 = layer + (size_t)psf_reflect(iy, nlh) * lw;
    const float *r1 = layer + (size_t)psf_reflect(iy + 1, nlh) * lw;
    V4 *drow = sum.px + (size_t)y * sum.w;
    for (unsigned x = 0; x < sum.w; ++x) {
      float fx = ((float)x + 0.5f) * sx - 0.5f;
      int ix = (int)floorf(fx);
      float ax = fx - (float)ix;
      unsigned rx0 = psf_reflect(ix, nlw), rx1 = psf_reflect(ix + 1, nlw);
      float s0 = (1.f - ax) * r0[rx0] + ax * r0[rx1];
      float s1 = (1.f - ax) * r1[rx0] + ax * r1[rx1];
      drow[x].xyz += tint * ((1.f - ay) * s0 + ay * s1);
    }
  }
}

static inline unsigned print_emulsion_level(float sigma) {
  return (unsigned)fminf(8.f, floorf(log2f(fmaxf(1.f, sigma * 0.5f))));
}

static bool print_apply_halation(Raster sum, Raster exposed, const float *p, float hal, float scale) {
  const float sigma[3] = { 1.5f * scale, 9.f * scale, 26.f * scale };
  static const float dye[3][4] = {
      { 1.f, .46f, .12f, .55f },
      { 1.f, .28f, .065f, .30f },
      { 1.f, .095f, .032f, .15f },
  };
  float raw_th = p[BS_CINEMA_HAL_THRESHOLD] > 0.f ? p[BS_CINEMA_HAL_THRESHOLD] : p[BS_CINEMA_THRESHOLD];
  if (!isfinite(raw_th)) raw_th = raw_th > 0.f ? BS_CINEMA_THRESHOLD_MAX : 0.f;
  float key = raw_th > 1.f ? raw_th : bs_srgb_to_lin(fmaxf(0.f, raw_th));

  size_t n0 = (size_t)exposed.w * (size_t)exposed.h;
  Raster cur = { malloc(n0 * sizeof(V4)), exposed.w, exposed.h };
  if (!cur.px) return false;
  print_highlights(cur, exposed, key, true);

  unsigned level = 0;
  bool ok = true;
  for (unsigned j = 0; j < 3 && ok; ++j) {
    unsigned want = print_emulsion_level(sigma[j]);
    while (level < want) {
      ++level;
      unsigned nw = (cur.w + 1u) / 2u, nh = (cur.h + 1u) / 2u;
      Raster tmp = { malloc((size_t)nw * cur.h * sizeof(V4)), nw, cur.h };
      Raster low = { malloc((size_t)nw * nh * sizeof(V4)), nw, nh };
      if (!tmp.px || !low.px) {
        free(tmp.px);
        free(low.px);
        ok = false;
        break;
      }
      psf_reduce_h(tmp, cur);
      psf_reduce_v(low, tmp);
      free(tmp.px);
      free(cur.px);
      cur = low;
    }
    if (!ok) break;
    float stride = (float)(1u << level);
    float var = sigma[j] * sigma[j] - (11.f / 12.f) * (stride * stride - 1.f);
    float residual = var > 0.f ? sqrtf(var) / stride : 0.f;
    float taps[24] = {0}, w0 = 1.f;
    int ntaps = print_gauss_taps(residual, 12, taps, &w0);
    size_t ln = (size_t)cur.w * (size_t)cur.h;
    float *bx = malloc(ln * sizeof(float));
    float *by = malloc(ln * sizeof(float));
    if (!bx || !by) {
      free(bx);
      free(by);
      ok = false;
      break;
    }
    print_blur_h(bx, cur, w0, taps, ntaps);
    print_blur_v(by, bx, cur.w, cur.h, w0, taps, ntaps);
    V tint = v3(hal * dye[j][0] * dye[j][3], hal * dye[j][1] * dye[j][3], hal * dye[j][2] * dye[j][3]);
    print_emulsion(sum, by, cur.w, cur.h, tint);
    free(bx);
    free(by);
  }
  free(cur.px);
  return ok;
}

static void print_rays_step(Raster dst, Raster src, Raster sum, float dx, float dy,
                            float kz, float kw) {
  V r = v3(expf(-kz * (550.f / 620.f)), expf(-kz), expf(-kz * (550.f / 460.f)));
  V b = r * r, a = r * (rgb(1.f) + b), ctr = rgb(1.f) + b + b * b;
  V inv = rgb(1.f) / (ctr + 2.f * (a + b));
  for (unsigned y = 0; y < src.h; ++y) {
    float qy = (float)y + 0.5f;
    size_t row = (size_t)y * src.w;
    for (unsigned x = 0; x < src.w; ++x) {
      float qx = (float)x + 0.5f;
      size_t idx = row + x;
      V v = ctr * src.px[idx].xyz;
      v += a * (print_sample_zero(src, qx + dx, qy + dy) + print_sample_zero(src, qx - dx, qy - dy));
      v += b * (print_sample_zero(src, qx + 2.f * dx, qy + 2.f * dy) +
                print_sample_zero(src, qx - 2.f * dx, qy - 2.f * dy));
      v *= inv;
      if (kw > 0.f)
        sum.px[idx].xyz += kw * v;
      else
        dst.px[idx] = (V4){ v.x, v.y, v.z, 0.f };
    }
  }
}

static bool print_apply_diffraction(Raster sum, Raster exposed, const float *p,
                                    float glare, float scale) {
  size_t n0 = (size_t)exposed.w * (size_t)exposed.h;
  Raster bright = { malloc(n0 * sizeof(V4)), exposed.w, exposed.h };
  Raster ray[2] = {
      { malloc(n0 * sizeof(V4)), exposed.w, exposed.h },
      { malloc(n0 * sizeof(V4)), exposed.w, exposed.h },
  };
  if (!bright.px || !ray[0].px || !ray[1].px) {
    free(bright.px);
    free(ray[0].px);
    free(ray[1].px);
    return false;
  }
  float key = print_clamp_pos(p[BS_PRINT_THRESHOLD], 65504.f);
  print_highlights(bright, exposed, key, false);
  unsigned blades = (unsigned)print_clamp_pos(p[BS_PRINT_BLADES], 16.f);
  unsigned axes = blades < 3u ? 1u : (blades & 1u) ? blades : blades / 2u;
  float angle = isfinite(p[BS_PRINT_ANGLE]) ? fmodf(p[BS_PRINT_ANGLE], 180.f) : 0.f;
  float radius = fmaxf(4.f, (blades < 3u ? 94.f : 32.f) * scale);
  const float pi = 3.14159265358979323846f;
  for (unsigned a = 0; a < axes; ++a) {
    float theta = (angle / 180.f + (float)a / (float)axes) * pi;
    float ct = cosf(theta), st = sinf(theta);
    Raster line = bright;
    unsigned tmp = 0;
    for (float d = 1.f; ; d *= 3.f) {
      bool last = d * 3.f >= 4.f * radius;
      float kw = last ? glare / (float)axes : 0.f;
      print_rays_step(ray[tmp], line, sum, ct * d, st * d, d / radius, kw);
      if (last) break;
      line = ray[tmp];
      tmp ^= 1u;
    }
  }
  free(bright.px);
  free(ray[0].px);
  free(ray[1].px);
  return true;
}

bool bs_print_linear(Raster *out, Raster src, const float *p) {
  if (!out || !src.px || !p || !src.w || !src.h ||
      (size_t)src.w > SIZE_MAX / sizeof(V4) / (size_t)src.h)
    return false;
  *out = (Raster){0};
  const float ca = print_clamp_pos(p[BS_PRINT_CA], BS_CINEMA_CA_DEVICE_MAX);
  const float hal = print_clamp_pos(p[BS_PRINT_HALATION], BS_CINEMA_HALATION_MAX);
  const float glare = print_clamp_pos(p[BS_PRINT_DIFFRACTION], BS_CINEMA_STAR_MAX);
  if (!(ca > 0.f || hal > 0.f || glare > 0.f)) return true;

  const size_t n = (size_t)src.w * (size_t)src.h;
  const float scale = (float)src.h / 1080.f;
  Raster neg = {0};
  Raster exposed = src;
  if (ca > 0.f) {
    neg = (Raster){ malloc(n * sizeof(V4)), src.w, src.h };
    if (!neg.px) return false;
    print_prism(neg, src, ca);
    if (!(hal > 0.f || glare > 0.f)) {
      *out = neg;
      return true;
    }
    exposed = neg;
  }

  // Both halation and diffraction read the exposed source, never each other's tail.
  Raster sum = { malloc(n * sizeof(V4)), src.w, src.h };
  if (!sum.px) {
    free(neg.px);
    return false;
  }
  for (size_t i = 0; i < n; ++i) sum.px[i] = print_finite(exposed.px[i]);

  bool ok = true;
  if (hal > 0.f) ok = print_apply_halation(sum, exposed, p, hal, scale);
  if (ok && glare > 0.f) ok = print_apply_diffraction(sum, exposed, p, glare, scale);
  free(neg.px);
  if (!ok) {
    free(sum.px);
    return false;
  }
  *out = sum;
  return true;
}
