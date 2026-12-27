// Private separable Gaussian blur and matte choke/feather helpers for layer.c.
#pragma once

enum { BLUR_BAND_Y = 16, BLUR_TILE_X = 32, BLUR_SPAN_STACK = 2048 };

typedef struct {
  int lo, hi;
} BlurSpan;

typedef struct {
  const Pixel *src;
  Pixel *dst;
  const float *weights;
  BlurSpan *spans;
  int w, h, radius, x_lo, x_hi, y_lo, y_hi;
  bool clamp;
} BlurJob;

// True iff all four lanes are +0.0f (preserves -0.0f, NaN, and zero-alpha RGB).
static inline bool pixel_is_zero(Pixel v) {
  uint64_t bits[2];
  memcpy(bits, &v, sizeof bits);
  return (bits[0] | bits[1]) == 0;
}

static void blur_h_edge(const Pixel *restrict src_row, Pixel *restrict dst_row,
                        const float *restrict weights, int w, int radius,
                        bool clamp, int from, int to) {
  const float w0 = weights[0];
  for (int x = from; x < to; x++) {
    Pixel v = src_row[x] * w0;
    for (int j = 1; j <= radius; j++) {
      Pixel a = x - j >= 0 ? src_row[x - j] : (clamp ? src_row[0] : (Pixel){0});
      Pixel b = x + j < w ? src_row[x + j] : (clamp ? src_row[w - 1] : (Pixel){0});
      v += (a + b) * weights[j];
    }
    dst_row[x] = v;
  }
}

static void blur_h_row(void *ctx, unsigned yi) {
  const BlurJob *g = ctx;
  const int w = g->w, radius = g->radius;
  const float *restrict weights = g->weights;
  const float w0 = weights[0];
  const Pixel *restrict src_row = g->src + (size_t)yi * w;
  Pixel *restrict dst_row = g->dst + (size_t)yi * w;

  int nz_lo = 0;
  while (nz_lo < w && pixel_is_zero(src_row[nz_lo]))
    nz_lo++;
  if (nz_lo == w) {
    memset(dst_row, 0, (size_t)w * sizeof(Pixel));
    if (g->spans) g->spans[yi] = (BlurSpan){w, 0};
    return;
  }
  int nz_hi = w;
  while (nz_hi > nz_lo && pixel_is_zero(src_row[nz_hi - 1]))
    nz_hi--;

  // When nz_lo > 0, src_row[0] is +0.0f (and likewise src_row[w - 1] when
  // nz_hi < w), so clamping cannot pull non-zero energy outside this span.
  const int out_lo = nz_lo > radius ? nz_lo - radius : 0;
  const int out_hi = w - nz_hi > radius ? nz_hi + radius : w;
  if (g->spans) g->spans[yi] = (BlurSpan){out_lo, out_hi};
  if (out_lo > 0)
    memset(dst_row, 0, (size_t)out_lo * sizeof(Pixel));
  if (out_hi < w)
    memset(dst_row + out_hi, 0, (size_t)(w - out_hi) * sizeof(Pixel));

  const int left_hi = out_hi < g->x_lo ? out_hi : g->x_lo;
  if (out_lo < left_hi)
    blur_h_edge(src_row, dst_row, weights, w, radius, g->clamp, out_lo, left_hi);

  const int mid_lo = out_lo > g->x_lo ? out_lo : g->x_lo;
  const int mid_hi = out_hi < g->x_hi ? out_hi : g->x_hi;
  int x = mid_lo;
  for (; x + 3 < mid_hi; x += 4) {
    Pixel v0 = src_row[x] * w0;
    Pixel v1 = src_row[x + 1] * w0;
    Pixel v2 = src_row[x + 2] * w0;
    Pixel v3 = src_row[x + 3] * w0;
    for (int j = 1; j <= radius; j++) {
      float wj = weights[j];
      v0 += (src_row[x - j] + src_row[x + j]) * wj;
      v1 += (src_row[x + 1 - j] + src_row[x + 1 + j]) * wj;
      v2 += (src_row[x + 2 - j] + src_row[x + 2 + j]) * wj;
      v3 += (src_row[x + 3 - j] + src_row[x + 3 + j]) * wj;
    }
    dst_row[x] = v0;
    dst_row[x + 1] = v1;
    dst_row[x + 2] = v2;
    dst_row[x + 3] = v3;
  }
  for (; x < mid_hi; x++) {
    Pixel v = src_row[x] * w0;
    for (int j = 1; j <= radius; j++)
      v += (src_row[x - j] + src_row[x + j]) * weights[j];
    dst_row[x] = v;
  }

  const int right_lo = out_lo > g->x_hi ? out_lo : g->x_hi;
  if (right_lo < out_hi)
    blur_h_edge(src_row, dst_row, weights, w, radius, g->clamp, right_lo, out_hi);
}

static void blur_v_band(void *ctx, unsigned bi) {
  const BlurJob *g = ctx;
  const int w = g->w, h = g->h, radius = g->radius;
  const int y0 = (int)bi * BLUR_BAND_Y;
  const int y1 = y0 + BLUR_BAND_Y < h ? y0 + BLUR_BAND_Y : h;
  int band_lo = 0, band_hi = w;
  if (g->spans) {
    const int s0 = y0 > radius ? y0 - radius : 0;
    const int s1 = h - 1 - (y1 - 1) > radius ? y1 - 1 + radius : h - 1;
    band_lo = w;
    band_hi = 0;
    for (int r = s0; r <= s1; r++) {
      BlurSpan sp = g->spans[r];
      if (sp.lo < sp.hi) {
        if (sp.lo < band_lo) band_lo = sp.lo;
        if (sp.hi > band_hi) band_hi = sp.hi;
      }
    }
    // Pixels in dst (the original input plane) outside [band_lo, band_hi) are
    // already verified +0.0f by blur_h_row, so leave them untouched.
    if (band_lo >= band_hi)
      return;
  }
  const float *restrict weights = g->weights;
  const float w0 = weights[0];
  const Pixel *restrict scratch = g->src;
  Pixel *restrict dst = g->dst;
  const bool clamp = g->clamp;

  for (int x0 = band_lo; x0 < band_hi; x0 += BLUR_TILE_X) {
    const int x1 = x0 + BLUR_TILE_X < band_hi ? x0 + BLUR_TILE_X : band_hi;
    for (int y = y0; y < y1; y++) {
      Pixel *dst_row = dst + (size_t)y * w;
      const Pixel *mid = scratch + (size_t)y * w;
      if (y >= g->y_lo && y < g->y_hi) {
        int x = x0;
        for (; x + 3 < x1; x += 4) {
          Pixel c0 = mid[x] * w0, c1 = mid[x + 1] * w0;
          Pixel c2 = mid[x + 2] * w0, c3 = mid[x + 3] * w0;
          for (int j = 1; j <= radius; j++) {
            const Pixel *ra = mid - (size_t)j * w + x;
            const Pixel *rb = mid + (size_t)j * w + x;
            float wj = weights[j];
            c0 += (ra[0] + rb[0]) * wj;
            c1 += (ra[1] + rb[1]) * wj;
            c2 += (ra[2] + rb[2]) * wj;
            c3 += (ra[3] + rb[3]) * wj;
          }
          dst_row[x] = c0;
          dst_row[x + 1] = c1;
          dst_row[x + 2] = c2;
          dst_row[x + 3] = c3;
        }
        for (; x < x1; x++) {
          Pixel c = mid[x] * w0;
          for (int j = 1; j <= radius; j++) {
            const Pixel *ra = mid - (size_t)j * w + x;
            const Pixel *rb = mid + (size_t)j * w + x;
            c += (ra[0] + rb[0]) * weights[j];
          }
          dst_row[x] = c;
        }
      } else {
        for (int x = x0; x < x1; x++)
          dst_row[x] = mid[x] * w0;
        for (int j = 1; j <= radius; j++) {
          int ya = y - j, yb = y + j;
          bool ha = clamp || ya >= 0, hb = clamp || yb < h;
          const Pixel *ra = ha ? scratch + (size_t)bound(ya, h) * w : NULL;
          const Pixel *rb = hb ? scratch + (size_t)bound(yb, h) * w : NULL;
          float wj = weights[j];
          if (ra && rb) {
            for (int x = x0; x < x1; x++)
              dst_row[x] += (ra[x] + rb[x]) * wj;
          } else if (ra) {
            for (int x = x0; x < x1; x++)
              dst_row[x] += ra[x] * wj;
          } else if (rb) {
            for (int x = x0; x < x1; x++)
              dst_row[x] += rb[x] * wj;
          }
        }
      }
    }
  }
}

static void blur(Plane p, Pixel *scratch, float sigma, bool clamp) {
  if (!(sigma > .0001f) || !isfinite(sigma) || p.w <= 0 || p.h <= 0)
    return;
  if (sigma > 125.f)
    sigma = 125.f;
  float weights[376], mass = 0;
  int radius = (int)ceilf(3.f * sigma);
  if (radius > 375)
    radius = 375;
  for (int i = 0; i <= radius; i++) {
    weights[i] = expf(-.5f * i * i / (sigma * sigma));
    mass += weights[i] * (i ? 2 : 1);
  }
  for (int i = 0; i <= radius; i++)
    weights[i] /= mass;
  const int w = p.w, h = p.h;
  const int x_lo = radius < w ? radius : w;
  const int x_hi = w - radius > x_lo ? w - radius : x_lo;
  const int y_lo = radius < h ? radius : h;
  const int y_hi = h - radius > y_lo ? h - radius : y_lo;
  BlurSpan span_stack[BLUR_SPAN_STACK];
  BlurSpan *spans = h <= BLUR_SPAN_STACK ? span_stack : malloc((size_t)h * sizeof(BlurSpan));
  const bool par = (uint64_t)w * (uint64_t)h >= 32768u;

  BlurJob jh = {p.v, scratch, weights, spans, w, h, radius, x_lo, x_hi, y_lo, y_hi, clamp};
  if (par) bs_rows((unsigned)h, blur_h_row, &jh);
  else for (unsigned y = 0; y < (unsigned)h; y++)
    blur_h_row(&jh, y);

  const unsigned nbands = (unsigned)(((size_t)h + BLUR_BAND_Y - 1) / BLUR_BAND_Y);
  BlurJob jv = {scratch, p.v, weights, spans, w, h, radius, x_lo, x_hi, y_lo, y_hi, clamp};
  if (par) bs_rows(nbands, blur_v_band, &jv);
  else for (unsigned b = 0; b < nbands; b++)
    blur_v_band(&jv, b);

  if (spans && spans != span_stack)
    free(spans);
}

static Pixel cover(Pixel a, float alpha, Pixel donor) {
  if (a.a == alpha)
    return a;
  if (alpha <= 0)
    return (Pixel){0};
  if (alpha < a.a)
    a.rgb *= alpha / a.a;
  else
    a.rgb += donor.rgb * ((alpha - a.a) / fmaxf(donor.a, 1e-20f));
  a.a = alpha;
  return a;
}
static void matte(Plane p, Pixel *scratch, float choke, float feather,
                  float protect) {
  const int w = p.w, h = p.h;
  Pixel *src = p.v, *dst = scratch;
  if (choke) {
    float r = fabsf(choke);
    int rad = ceilf(r), base = floorf(r), r2 = rad * rad, b2 = base * base;
    float frac = r - base, inv_frac = 1 - frac;
    bool dilate = choke < 0;
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        int k = y * w + x;
        Pixel c = src[k], a = c, b = c;
        for (int j = -rad; j <= rad; j++) {
          const Pixel *row = src + (size_t)bound(y + j, h) * w;
          int rem = r2 - j * j;
          for (int i = -rad; i <= rad; i++) {
            int i2 = i * i;
            if ((!j && !i) || i2 > rem) continue;
            Pixel v = row[bound(x + i, w)];
            if (j * j + i2 <= b2 && (dilate ? v.a > a.a : v.a < a.a)) a = v;
            if (dilate ? v.a > b.a : v.a < b.a) b = v;
          }
        }
        dst[k] = cover(c, a.a, a) * inv_frac + cover(c, b.a, b) * frac;
      }
    Pixel *swap = src;
    src = dst;
    dst = swap;
  }
  if (feather) {
    float sigma = .5f * fmaxf(1, feather);
    int rad = ceilf(3 * sigma), r2 = rad * rad;
    float k_stack[325];
    float *k_tab = r2 < 325 ? k_stack : malloc((size_t)(r2 + 1) * sizeof(float));
    if (!k_tab) {
      if (src != p.v) memcpy(p.v, src, (size_t)w * h * sizeof(Pixel));
      return;
    }
    float inv_s2 = -.5f / (sigma * sigma), e45 = expf(-4.5f), inv_e = 1.f / (1.f - e45);
    k_tab[0] = 0.f;
    for (int d = 1; d <= r2; d++)
      k_tab[d] = fmaxf(0.f, expf(d * inv_s2) - e45) * inv_e;
    int rx_max[37];
    for (int j = -rad; j <= rad; j++) {
      int m = (int)floorf(sqrtf((float)(r2 - j * j)));
      if (j + rad < 37) rx_max[j + rad] = m;
    }
    float f_unit = unit(feather);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        int k = y * w + x;
        Pixel c = src[k], donor = {0};
        float delta = 0, mass = 1;
        bool inner = x >= rad && x < w - rad;
        for (int j = -rad; j <= rad; j++) {
          const Pixel *row = src + (size_t)bound(y + j, h) * w;
          int j2 = j * j;
          int span = (j + rad < 37) ? rx_max[j + rad] : (int)floorf(sqrtf((float)(r2 - j2)));
          for (int i = -span; i <= span; i++) {
            int d = j2 + i * i;
            if (!d) continue;
            Pixel v = row[inner ? x + i : bound(x + i, w)];
            float gap = v.a - c.a, range = 1 - protect * gap * gap;
            float wt = k_tab[d] * range * range;
            mass += wt;
            delta += gap * wt;
            if (gap > 0) donor += v * wt;
          }
        }
        dst[k] = cover(c, unit(c.a + f_unit * delta / mass), donor);
      }
    if (k_tab != k_stack) free(k_tab);
    Pixel *swap = src;
    src = dst;
    dst = swap;
  }
  if (src != p.v) memcpy(p.v, src, (size_t)w * h * sizeof(Pixel));
}
