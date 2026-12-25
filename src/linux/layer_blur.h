// Private separable Gaussian blur and matte choke/feather helpers for layer.c.
#pragma once

static void blur(Plane p, Pixel *scratch, float sigma, bool clamp) {
  if (!(sigma > .0001f) || !isfinite(sigma))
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
  const float w0 = weights[0];
  const int w = p.w, h = p.h;
  const int x_lo = radius < w ? radius : w;
  const int x_hi = w - radius > x_lo ? w - radius : x_lo;
  for (int y = 0; y < h; y++) {
    const Pixel *src_row = p.v + (size_t)y * w;
    Pixel *dst_row = scratch + (size_t)y * w;
    for (int x = 0; x < x_lo; x++) {
      Pixel v = src_row[x] * w0;
      for (int j = 1; j <= radius; j++) {
        Pixel a = x - j >= 0 ? src_row[x - j] : (clamp ? src_row[0] : (Pixel){0});
        Pixel b = x + j < w ? src_row[x + j] : (clamp ? src_row[w - 1] : (Pixel){0});
        v += (a + b) * weights[j];
      }
      dst_row[x] = v;
    }
    for (int x = x_lo; x < x_hi; x++) {
      Pixel v = src_row[x] * w0;
      for (int j = 1; j <= radius; j++)
        v += (src_row[x - j] + src_row[x + j]) * weights[j];
      dst_row[x] = v;
    }
    for (int x = x_hi; x < w; x++) {
      Pixel v = src_row[x] * w0;
      for (int j = 1; j <= radius; j++) {
        Pixel a = x - j >= 0 ? src_row[x - j] : (clamp ? src_row[0] : (Pixel){0});
        Pixel b = x + j < w ? src_row[x + j] : (clamp ? src_row[w - 1] : (Pixel){0});
        v += (a + b) * weights[j];
      }
      dst_row[x] = v;
    }
  }
  const int y_lo = radius < h ? radius : h;
  const int y_hi = h - radius > y_lo ? h - radius : y_lo;
  for (int y = 0; y < h; y++) {
    Pixel *dst_row = p.v + (size_t)y * w;
    const Pixel *mid = scratch + (size_t)y * w;
    if (y >= y_lo && y < y_hi) {
      int j = 1;
      for (; j + 3 <= radius; j += 4) {
        const Pixel *a0 = scratch + (size_t)(y - j) * w, *b0 = scratch + (size_t)(y + j) * w;
        const Pixel *a1 = scratch + (size_t)(y - j - 1) * w, *b1 = scratch + (size_t)(y + j + 1) * w;
        const Pixel *a2 = scratch + (size_t)(y - j - 2) * w, *b2 = scratch + (size_t)(y + j + 2) * w;
        const Pixel *a3 = scratch + (size_t)(y - j - 3) * w, *b3 = scratch + (size_t)(y + j + 3) * w;
        float w_0 = weights[j], w_1 = weights[j + 1], w_2 = weights[j + 2], w_3 = weights[j + 3];
        if (j == 1) {
          for (int x = 0; x < w; x++) {
            Pixel acc = mid[x] * w0;
            acc += (a0[x] + b0[x]) * w_0; acc += (a1[x] + b1[x]) * w_1;
            acc += (a2[x] + b2[x]) * w_2; acc += (a3[x] + b3[x]) * w_3;
            dst_row[x] = acc;
          }
        } else {
          for (int x = 0; x < w; x++) {
            Pixel acc = dst_row[x];
            acc += (a0[x] + b0[x]) * w_0; acc += (a1[x] + b1[x]) * w_1;
            acc += (a2[x] + b2[x]) * w_2; acc += (a3[x] + b3[x]) * w_3;
            dst_row[x] = acc;
          }
        }
      }
      if (j == 1)
        for (int x = 0; x < w; x++)
          dst_row[x] = mid[x] * w0;
      for (; j <= radius; j++) {
        const Pixel *ra = scratch + (size_t)(y - j) * w;
        const Pixel *rb = scratch + (size_t)(y + j) * w;
        float wj = weights[j];
        for (int x = 0; x < w; x++)
          dst_row[x] += (ra[x] + rb[x]) * wj;
      }
    } else {
      for (int x = 0; x < w; x++)
        dst_row[x] = mid[x] * w0;
      for (int j = 1; j <= radius; j++) {
        int ya = y - j, yb = y + j;
        bool ha = clamp || ya >= 0, hb = clamp || yb < h;
        const Pixel *ra = ha ? scratch + (size_t)bound(ya, h) * w : NULL;
        const Pixel *rb = hb ? scratch + (size_t)bound(yb, h) * w : NULL;
        float wj = weights[j];
        if (ra && rb) {
          for (int x = 0; x < w; x++)
            dst_row[x] += (ra[x] + rb[x]) * wj;
        } else if (ra) {
          for (int x = 0; x < w; x++)
            dst_row[x] += ra[x] * wj;
        } else if (rb) {
          for (int x = 0; x < w; x++)
            dst_row[x] += rb[x] * wj;
        }
      }
    }
  }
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
