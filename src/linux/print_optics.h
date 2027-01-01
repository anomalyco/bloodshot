// Scene-linear print optics (8-band Cauchy spectral CA, 3-depth emulsion
// halation, and base-3 factored diffraction rays). Mirrors print_encode in
// src/mac/bloom_mac.m and src/mac/shaders/cinema_print.metal.inc.
// Included once by src/linux/bloom.c after psf_dispatch, psf_reflect and psf_reduce_{h,v}.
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
// When `finite` is true, caller guarantees all RGB lanes in `p` are finite.
static inline V print_sample_zero(Raster p, float qx, float qy, bool finite) {
  float fx = qx - 0.5f, fy = qy - 0.5f;
  if (fx >= 0.f && fy >= 0.f && fx < (float)(p.w - 1u) && fy < (float)(p.h - 1u)) {
    unsigned ix = (unsigned)(int)fx, iy = (unsigned)(int)fy;
    float ax = fx - (float)ix, ay = fy - (float)iy;
    const V4 *r0 = p.px + (size_t)iy * p.w + ix;
    const V4 *r1 = r0 + p.w;
    if (finite)
      return mix(mix(r0[0].xyz, r0[1].xyz, ax), mix(r1[0].xyz, r1[1].xyz, ax), ay);
    return mix(mix(bs_finite_rgb(r0[0].xyz), bs_finite_rgb(r0[1].xyz), ax),
               mix(bs_finite_rgb(r1[0].xyz), bs_finite_rgb(r1[1].xyz), ax), ay);
  }
  if (!(fx > -1.f && fy > -1.f && fx < (float)p.w && fy < (float)p.h))
    return rgb(0.f);
  int ix = (int)floorf(fx), iy = (int)floorf(fy);
  float ax = fx - (float)ix, ay = fy - (float)iy;
  bool x0 = ix >= 0 && (unsigned)ix < p.w;
  bool x1 = (ix + 1) >= 0 && (unsigned)(ix + 1) < p.w;
  bool y0 = iy >= 0 && (unsigned)iy < p.h;
  bool y1 = (iy + 1) >= 0 && (unsigned)(iy + 1) < p.h;
  V c00 = (x0 && y0) ? psf_pick(p.px[(size_t)iy * p.w + (size_t)ix], finite) : rgb(0.f);
  V c10 = (x1 && y0) ? psf_pick(p.px[(size_t)iy * p.w + (size_t)(ix + 1)], finite) : rgb(0.f);
  V c01 = (x0 && y1) ? psf_pick(p.px[(size_t)(iy + 1) * p.w + (size_t)ix], finite) : rgb(0.f);
  V c11 = (x1 && y1) ? psf_pick(p.px[(size_t)(iy + 1) * p.w + (size_t)(ix + 1)], finite) : rgb(0.f);
  return mix(mix(c00, c10, ax), mix(c01, c11, ax), ay);
}

typedef struct {
  Raster dst, src;
  V resp[8], mass;
  float shift[8];
  float sw, sh, inv_len, reach;
} PrintPrismJob;

static void print_prism_row(void *ctx, unsigned y) {
  const PrintPrismJob *j = ctx;
  const Raster dst = j->dst, src = j->src;
  const float sw = j->sw, sh = j->sh, inv_len = j->inv_len, reach = j->reach;
  const V mass = j->mass;
  const float qy = (float)y + 0.5f;
  const float fy = (2.f * qy - sh) * inv_len;
  const float edge_y = fminf(qy - 1.5f, sh - qy - 1.5f);
  const size_t row = (size_t)y * src.w;
  for (unsigned x = 0; x < src.w; ++x) {
    float qx = (float)x + 0.5f;
    float fx = (2.f * qx - sw) * inv_len;
    float r2 = fx * fx + fy * fy;
    float dx = fx * r2 * reach, dy = fy * r2 * reach;
    V4 center = print_finite(src.px[row + x]);
    float room_x = fminf(qx - 1.5f, sw - qx - 1.5f) / fmaxf(fabsf(dx) * 1.25f, 1.e-6f);
    float room_y = edge_y / fmaxf(fabsf(dy) * 1.25f, 1.e-6f);
    float u = fminf(1.f, fmaxf(0.f, fminf(room_x, room_y)));
    float fade = u * u * (3.f - 2.f * u);
    dx *= fade;
    dy *= fade;
    if (dx != 0.f || dy != 0.f) {
      V acc = rgb(0.f);
      for (int i = 0; i < 8; ++i) {
        V t = print_sample_zero(src, qx + j->shift[i] * dx, qy + j->shift[i] * dy, false);
        acc += j->resp[i] * (t - center.xyz);
      }
      center.xyz += acc / mass;
    }
    dst.px[row + x] = center;
  }
}

static void print_prism(Raster dst, Raster src, float reach) {
  PrintPrismJob job = {
      .dst = dst, .src = src, .mass = rgb(0.f),
      .sw = (float)src.w, .sh = (float)src.h,
      .inv_len = 1.f / hypotf((float)src.w, (float)src.h),
      .reach = reach,
  };
  const float inv_670 = 1.f / (670.f * 670.f);
  const float inv_span = 1.f / (1.f / (430.f * 430.f) - inv_670);
  for (int i = 0; i < 8; ++i) {
    float nm = 430.f + (float)i * (240.f / 7.f);
    float xr = (nm - 615.f) / 38.f;
    float xg = (nm - 540.f) / 32.f;
    float xb = (nm - 455.f) / 28.f;
    job.resp[i] = v3(expf(-0.5f * xr * xr), expf(-0.5f * xg * xg), expf(-0.5f * xb * xb));
    job.mass += job.resp[i];
    float t = (1.f / (nm * nm) - inv_670) * inv_span;
    job.shift[i] = 2.f * t - 1.f;
  }
  psf_dispatch(src.w, src.h, print_prism_row, &job);
}

typedef struct { Raster dst, src; float threshold; bool mono; } PrintHiJob;

static void print_highlights_row(void *ctx, unsigned y) {
  const PrintHiJob *j = ctx;
  const unsigned w = j->src.w;
  const float threshold = j->threshold;
  const bool mono = j->mono;
  const V4 *restrict srow = j->src.px + (size_t)y * w;
  V4 *restrict drow = j->dst.px + (size_t)y * w;
  for (unsigned x = 0; x < w; ++x) {
    V c = vmax(rgb(0.f), vmin(rgb(262016.f), bs_finite_rgb(srow[x].xyz)));
    float pk = fmaxf(c.x, fmaxf(c.y, c.z));
    c *= fmaxf(pk - threshold, 0.f) / fmaxf(pk, 1.e-6f);
    if (mono) {
      float m = 0.55f * c.x + 0.35f * c.y + 0.10f * c.z;
      drow[x] = (V4){ m, m, m, m };
    } else {
      drow[x] = (V4){ c.x, c.y, c.z, 0.f };
    }
  }
}

static void print_highlights(Raster dst, Raster src, float threshold, bool mono) {
  PrintHiJob job = { dst, src, threshold, mono };
  psf_dispatch(src.w, src.h, print_highlights_row, &job);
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

typedef struct {
  float *dst;
  Raster src;
  const float *taps;
  float w0;
  int ntaps, pad;
} PrintBlurHJob;

static inline float print_blur_h_edge(const V4 *srow, int x, int nw, float w0,
                                      const float *taps, int ntaps) {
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
  return v;
}

static void print_blur_h_row(void *ctx, unsigned y) {
  const PrintBlurHJob *j = ctx;
  const int nw = (int)j->src.w, ntaps = j->ntaps, pad = j->pad;
  const float w0 = j->w0;
  const float *restrict taps = j->taps;
  const V4 *restrict srow = j->src.px + (size_t)y * j->src.w;
  float *restrict drow = j->dst + (size_t)y * j->src.w;
  if (pad * 2 >= nw) {
    for (int x = 0; x < nw; ++x) drow[x] = print_blur_h_edge(srow, x, nw, w0, taps, ntaps);
    return;
  }
  for (int x = 0; x < pad; ++x) drow[x] = print_blur_h_edge(srow, x, nw, w0, taps, ntaps);
  for (int x = pad; x < nw - pad; ++x) {
    float v = srow[x].x * w0;
    for (int i = 0; i < ntaps; ++i) {
      float off = taps[2 * i], wt = taps[2 * i + 1];
      float fp = (float)x + off, fm = (float)x - off;
      int ip = (int)fp, im = (int)fm;
      float ap = fp - (float)ip, am = fm - (float)im;
      float vp = (1.f - ap) * srow[ip].x + ap * srow[ip + 1].x;
      float vm = (1.f - am) * srow[im].x + am * srow[im + 1].x;
      v += (vp + vm) * wt;
    }
    drow[x] = v;
  }
  for (int x = nw - pad; x < nw; ++x) drow[x] = print_blur_h_edge(srow, x, nw, w0, taps, ntaps);
}

static void print_blur_h(float *dst, Raster src, float w0, const float *taps, int ntaps) {
  float max_off = ntaps > 0 ? taps[2 * (ntaps - 1)] : 0.f;
  int pad = ntaps > 0 ? (int)ceilf(max_off) + 2 : 0;
  PrintBlurHJob job = { dst, src, taps, w0, ntaps, pad };
  psf_dispatch(src.w, src.h, print_blur_h_row, &job);
}

typedef struct {
  float *dst;
  const float *src, *taps;
  unsigned w, h;
  float w0;
  int ntaps;
} PrintBlurVJob;

static void print_blur_v_row(void *ctx, unsigned uy) {
  const PrintBlurVJob *j = ctx;
  const unsigned w = j->w;
  const int nh = (int)j->h, y = (int)uy, ntaps = j->ntaps;
  const float w0 = j->w0;
  const float *restrict src = j->src;
  const float *restrict crow = src + (size_t)uy * w;
  float *restrict drow = j->dst + (size_t)uy * w;
  for (unsigned x = 0; x < w; ++x) drow[x] = crow[x] * w0;
  for (int i = 0; i < ntaps; ++i) {
    float off = j->taps[2 * i], wt = j->taps[2 * i + 1];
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

static void print_blur_v(float *dst, const float *src, unsigned w, unsigned h,
                         float w0, const float *taps, int ntaps) {
  PrintBlurVJob job = { dst, src, taps, w, h, w0, ntaps };
  psf_dispatch(w, h, print_blur_v_row, &job);
}

typedef struct {
  Raster sum;
  const float *layer;
  unsigned lw, lh;
  float sx, sy;
  V tint;
} PrintEmulsionJob;

static void print_emulsion_row(void *ctx, unsigned y) {
  const PrintEmulsionJob *j = ctx;
  const int nlw = (int)j->lw, nlh = (int)j->lh;
  const float sx = j->sx, max_fx = (float)(nlw - 1);
  const V tint = j->tint;
  float fy = ((float)y + 0.5f) * j->sy - 0.5f;
  int iy = (int)floorf(fy);
  float ay = fy - (float)iy;
  const float *restrict r0 = j->layer + (size_t)psf_reflect(iy, nlh) * j->lw;
  const float *restrict r1 = j->layer + (size_t)psf_reflect(iy + 1, nlh) * j->lw;
  V4 *restrict drow = j->sum.px + (size_t)y * j->sum.w;
  for (unsigned x = 0; x < j->sum.w; ++x) {
    float fx = ((float)x + 0.5f) * sx - 0.5f;
    unsigned rx0, rx1;
    float ax;
    if (fx >= 0.f && fx < max_fx) {
      rx0 = (unsigned)(int)fx;
      rx1 = rx0 + 1u;
      ax = fx - (float)rx0;
    } else {
      int ix = (int)floorf(fx);
      ax = fx - (float)ix;
      rx0 = psf_reflect(ix, nlw);
      rx1 = psf_reflect(ix + 1, nlw);
    }
    float s0 = (1.f - ax) * r0[rx0] + ax * r0[rx1];
    float s1 = (1.f - ax) * r1[rx0] + ax * r1[rx1];
    drow[x].xyz += tint * ((1.f - ay) * s0 + ay * s1);
  }
}

static void print_emulsion(Raster sum, const float *layer, unsigned lw, unsigned lh, V tint) {
  PrintEmulsionJob job = {
      sum, layer, lw, lh, (float)lw / (float)sum.w, (float)lh / (float)sum.h, tint,
  };
  psf_dispatch(sum.w, sum.h, print_emulsion_row, &job);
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
  const bool custom_hal = isfinite(p[BS_CINEMA_HAL_TINT_R]) && p[BS_CINEMA_HAL_TINT_R] >= 0.f;
  const float custom_rgb[3] = {
      custom_hal ? print_clamp_pos(p[BS_CINEMA_HAL_TINT_R], BS_CINEMA_HAL_TINT_MAX) : 0.f,
      custom_hal ? print_clamp_pos(p[BS_CINEMA_HAL_TINT_G], BS_CINEMA_HAL_TINT_MAX) : 0.f,
      custom_hal ? print_clamp_pos(p[BS_CINEMA_HAL_TINT_B], BS_CINEMA_HAL_TINT_MAX) : 0.f,
  };
  float raw_th = p[BS_CINEMA_HAL_THRESHOLD] > 0.f ? p[BS_CINEMA_HAL_THRESHOLD] : p[BS_CINEMA_THRESHOLD];
  if (!isfinite(raw_th)) raw_th = raw_th > 0.f ? BS_CINEMA_THRESHOLD_MAX : 0.f;
  float key = raw_th > 1.f ? raw_th : bs_srgb_to_lin(fmaxf(0.f, raw_th));

  size_t n0 = (size_t)exposed.w * (size_t)exposed.h;
  Raster cur = { malloc(n0 * sizeof(V4)), exposed.w, exposed.h };
  if (!cur.px) return false;
  // print_highlights clamps every channel into [0, 262016], so reductions stay finite.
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
      psf_reduce_h(tmp, cur, true);
      psf_reduce_v(low, tmp, true);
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
    const float *dye_rgb = custom_hal ? custom_rgb : dye[j];
    V tint = v3(hal * dye_rgb[0] * dye[j][3], hal * dye_rgb[1] * dye[j][3], hal * dye_rgb[2] * dye[j][3]);
    print_emulsion(sum, by, cur.w, cur.h, tint);
    free(bx);
    free(by);
  }
  free(cur.px);
  return ok;
}

typedef struct {
  Raster dst, src, sum;
  V ctr, a, b, inv;
  float dx, dy, kw;
} PrintRayJob;

static inline V print_ray_tap_in(const V4 *r0, const V4 *r1, float ay, float qx, float odx) {
  float fx = (qx + odx) - 0.5f;
  unsigned ix = (unsigned)(int)fx;
  float ax = fx - (float)ix;
  return mix(mix(r0[ix].xyz, r0[ix + 1u].xyz, ax),
             mix(r1[ix].xyz, r1[ix + 1u].xyz, ax), ay);
}

static inline void print_ray_pixel_edge(const PrintRayJob *j, unsigned x, float qy, size_t idx) {
  const Raster src = j->src;
  const float qx = (float)x + 0.5f, dx = j->dx, dy = j->dy;
  V v = j->ctr * src.px[idx].xyz;
  v += j->a * (print_sample_zero(src, qx + dx, qy + dy, true) +
               print_sample_zero(src, qx - dx, qy - dy, true));
  v += j->b * (print_sample_zero(src, qx + 2.f * dx, qy + 2.f * dy, true) +
               print_sample_zero(src, qx - 2.f * dx, qy - 2.f * dy, true));
  v *= j->inv;
  if (j->kw > 0.f) j->sum.px[idx].xyz += j->kw * v;
  else j->dst.px[idx] = (V4){ v.x, v.y, v.z, 0.f };
}

static void print_rays_row(void *ctx, unsigned y) {
  const PrintRayJob *j = ctx;
  const Raster src = j->src;
  const unsigned w = src.w, h = src.h;
  const float dx = j->dx, dy = j->dy, dx2 = 2.f * dx, dy2 = 2.f * dy;
  const float qy = (float)y + 0.5f, max_fy = (float)(h - 1u);
  const size_t row = (size_t)y * w;
  const float ody[4] = { dy, -dy, dy2, -dy2 };
  const V4 *r0[4], *r1[4];
  float ay[4];
  bool all_y_in = true;
  for (int k = 0; k < 4; ++k) {
    float fy = (qy + ody[k]) - 0.5f;
    if (!(fy >= 0.f && fy < max_fy)) { all_y_in = false; break; }
    unsigned iy = (unsigned)(int)fy;
    r0[k] = src.px + (size_t)iy * w;
    r1[k] = r0[k] + w;
    ay[k] = fy - (float)iy;
  }
  float rx = ceilf(fabsf(dx2)) + 1.f;
  if (!all_y_in || !(rx < (float)(w / 2u))) {
    for (unsigned x = 0; x < w; ++x) print_ray_pixel_edge(j, x, qy, row + x);
    return;
  }
  const unsigned x_lo = (unsigned)rx, x_hi = w - 1u - x_lo;
  for (unsigned x = 0; x < x_lo; ++x) print_ray_pixel_edge(j, x, qy, row + x);
  const V ctr = j->ctr, a = j->a, b = j->b, inv = j->inv;
  const float kw = j->kw;
  const V4 *restrict srow = src.px + row;
  V4 *restrict drow = (kw > 0.f ? j->sum.px : j->dst.px) + row;
  for (unsigned x = x_lo; x < x_hi; ++x) {
    float qx = (float)x + 0.5f;
    V v = ctr * srow[x].xyz;
    v += a * (print_ray_tap_in(r0[0], r1[0], ay[0], qx, dx) +
              print_ray_tap_in(r0[1], r1[1], ay[1], qx, -dx));
    v += b * (print_ray_tap_in(r0[2], r1[2], ay[2], qx, dx2) +
              print_ray_tap_in(r0[3], r1[3], ay[3], qx, -dx2));
    v *= inv;
    if (kw > 0.f) drow[x].xyz += kw * v;
    else drow[x] = (V4){ v.x, v.y, v.z, 0.f };
  }
  for (unsigned x = x_hi; x < w; ++x) print_ray_pixel_edge(j, x, qy, row + x);
}

static void print_rays_step(Raster dst, Raster src, Raster sum, float dx, float dy,
                            float kz, float kw) {
  V r = v3(expf(-kz * (550.f / 620.f)), expf(-kz), expf(-kz * (550.f / 460.f)));
  V b = r * r, a = r * (rgb(1.f) + b), ctr = rgb(1.f) + b + b * b;
  V inv = rgb(1.f) / (ctr + 2.f * (a + b));
  PrintRayJob job = { dst, src, sum, ctr, a, b, inv, dx, dy, kw };
  psf_dispatch(src.w, src.h, print_rays_row, &job);
}

static bool print_apply_diffraction(Raster sum, Raster exposed, const float *p,
                                    float glare, float scale) {
  size_t n0 = (size_t)exposed.w * (size_t)exposed.h;
  if (n0 > (SIZE_MAX / sizeof(V4)) / 3u) return false;
  V4 *slab = malloc(3u * n0 * sizeof(V4));
  if (!slab) return false;
  Raster bright = { slab, exposed.w, exposed.h };
  Raster ray[2] = {
      { slab + n0, exposed.w, exposed.h },
      { slab + 2u * n0, exposed.w, exposed.h },
  };
  float key = print_clamp_pos(p[BS_PRINT_THRESHOLD], 65504.f);
  // Clamps into [0, 262016]; every ray step is a normalized positive filter, so values stay finite.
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
  free(slab);
  return true;
}

typedef struct { V4 *dst; const V4 *src; unsigned w; } PrintCopyJob;

static void print_copy_finite_row(void *ctx, unsigned y) {
  const PrintCopyJob *j = ctx;
  const size_t off = (size_t)y * j->w;
  const V4 *restrict s = j->src + off;
  V4 *restrict d = j->dst + off;
  for (unsigned x = 0; x < j->w; ++x) d[x] = print_finite(s[x]);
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
  PrintCopyJob cj = { sum.px, exposed.px, src.w };
  psf_dispatch(src.w, src.h, print_copy_finite_row, &cj);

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
