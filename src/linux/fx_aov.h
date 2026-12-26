// Exact host reference for the 2.5D AOV effects. Included after fx_surface.h.
#pragma once

typedef struct {
  int x, y;
  float fx, fy;
} AovCoord;
typedef struct {
  Plane src, dst;
  const BsAovMaps *maps;
  const float *p;
} AovJob;

static float aov_deadzone_a(float a, float dz) {
  if (a <= dz) return 0;
  if (dz <= 0) return unit(a);
  return unit((a - dz) / (1 - dz));
}
static Pixel aov_deadzone_px(Pixel c, float dz) {
  if (c.a <= 0) return (Pixel){0};
  if (dz <= 0) return c;
  float an = aov_deadzone_a(c.a, dz);
  if (an <= 0) return (Pixel){0};
  c.rgb *= an / c.a;
  c.a = an;
  return c;
}
static AovCoord aov_coord(const BsAovMap *m, float u, float v) {
  float x = u * m->w - .5f, y = v * m->h - .5f;
  int ix = floorf(x), iy = floorf(y);
  return (AovCoord){ix, iy, x - ix, y - iy};
}
static uint16_t aov_texel(const BsAovMap *m, int x, int y, unsigned c) {
  x = bound(x, (int)m->w);
  y = bound(y, (int)m->h);
  size_t i = ((size_t)y * m->w + x) * m->ch + c;
  return m->data[i];
}
static float aov_channel(const BsAovMap *m, AovCoord q, unsigned c) {
  float x0 = 1 - q.fx, y0 = 1 - q.fy;
  float a = aov_texel(m, q.x, q.y, c) / 65535.f;
  float b = aov_texel(m, q.x + 1, q.y, c) / 65535.f;
  float d = aov_texel(m, q.x, q.y + 1, c) / 65535.f;
  float e = aov_texel(m, q.x + 1, q.y + 1, c) / 65535.f;
  return a * (x0 * y0) + b * (q.fx * y0) +
         d * (x0 * q.fy) + e * (q.fx * q.fy);
}
static float aov_depth(const BsAovMap *m, float u, float v,
                       bool invert, bool keep_zero, bool *ok) {
  AovCoord q = aov_coord(m, u, v);
  float wt[4] = {(1 - q.fx) * (1 - q.fy), q.fx * (1 - q.fy),
                 (1 - q.fx) * q.fy, q.fx * q.fy};
  float acc = 0, wsum = 0;
  for (unsigned k = 0; k < 4; ++k) {
    unsigned raw = aov_texel(m, q.x + (k & 1), q.y + (k >> 1), 0);
    if (!keep_zero && !raw) continue;
    float d = keep_zero ? raw / 65535.f : (raw - 1) / 65534.f;
    acc += wt[k] * d;
    wsum += wt[k];
  }
  if (wsum <= 1e-6f) {
    *ok = false;
    return 0;
  }
  float d = unit(acc / wsum);
  *ok = true;
  return invert ? 1 - d : d;
}
static RGB aov_normal(const BsAovMap *m, float u, float v, bool flip_y) {
  AovCoord q = aov_coord(m, u, v);
  RGB n = {aov_channel(m, q, 0) * 2 - 1,
           aov_channel(m, q, 1) * 2 - 1,
           aov_channel(m, q, 2) * 2 - 1};
  if (flip_y) n.y = -n.y;
  float len = sqrtf(dot(n, n));
  return len > 1e-4f ? n / len : (RGB){0, 0, 1};
}
static float aov_alpha(const BsAovMap *m, float u, float v, float dz) {
  float a = aov_channel(m, aov_coord(m, u, v), m->ch == 4 ? 3 : 0);
  return aov_deadzone_a(a, dz);
}
static Pixel aov_layer(Plane src, float x, float y, bool clamp_edge) {
  if (clamp_edge) {
    x = fminf(fmaxf(x, 0), src.w - 1);
    y = fminf(fmaxf(y, 0), src.h - 1);
  } else if (!(x > -1 && x < src.w && y > -1 && y < src.h)) {
    return (Pixel){0};
  }
  int i = floorf(x), j = floorf(y);
  float a = x - i, b = y - j;
  return (sample(src, i, j, clamp_edge) * (1 - a) +
          sample(src, i + 1, j, clamp_edge) * a) * (1 - b) +
         (sample(src, i, j + 1, clamp_edge) * (1 - a) +
          sample(src, i + 1, j + 1, clamp_edge) * a) * b;
}
static const BsAovMap *aov_slot(const AovJob *j, float plus1) {
  return &j->maps->slot[(unsigned)plus1 - 1];
}
static void aov_rows(Plane a, RowFn fn, AovJob *j) {
  if (a.w * a.h >= 32768) bs_rows(a.h, fn, j);
  else for (unsigned y = 0; y < (unsigned)a.h; ++y) fn(j, y);
}

static void aov_relight_row(void *context, unsigned y) {
  const AovJob *j = context;
  const float *p = j->p;
  const BsAovMap *normal = &j->maps->slot[(unsigned)p[1]];
  const BsAovMap *depth = p[2] ? aov_slot(j, p[2]) : NULL;
  unsigned flags = p[15];
  float aspect = (float)j->src.w / j->src.h;
  for (int x = 0; x < j->src.w; ++x) {
    Pixel c = aov_deadzone_px(j->src.v[y * j->src.w + x], p[14]);
    if (c.a <= 0) {
      j->dst.v[y * j->dst.w + x] = (Pixel){0};
      continue;
    }
    RGB albedo = c.rgb / c.a;
    for (unsigned k = 0; k < 3; ++k)
      albedo[k] = fminf(fmaxf(albedo[k], 0), 65504);
    float u = (x + .5f) / j->src.w, v = (y + .5f) / j->src.h;
    RGB n = aov_normal(normal, u, v, flags & 1);
    RGB L;
    float atten = 1;
    if (flags & 2) {
      float pz = 0;
      if (depth) {
        bool ok;
        float d = aov_depth(depth, u, v, flags & 4, flags & 8, &ok);
        if (ok) pz = .35f * d;
      }
      RGB dv = {(p[3] - u) * aspect, v - p[4], p[5] - pz};
      float d2 = dot(dv, dv);
      L = dv / sqrtf(fmaxf(d2, 1e-6f));
      atten = 1 / (1 + d2);
    } else {
      RGB ld = {p[3], p[4], p[5]};
      float ll = sqrtf(dot(ld, ld));
      L = ll > 1e-5f ? ld / ll : (RGB){0, 0, 1};
    }
    float ndotl = fmaxf(dot(n, L), 0), ndotv = fmaxf(n.z, 1e-4f);
    RGB hv = {L.x, L.y, L.z + 1};
    float hl = sqrtf(dot(hv, hv));
    RGB H = hl > 1e-5f ? hv / hl : (RGB){0, 0, 1};
    float ndoth = fmaxf(dot(n, H), 0), vdoth = unit(H.z);
    float r = fminf(fmaxf(p[11], .04f), 1);
    float a = r * r, a2 = fmaxf(a * a, 1e-5f);
    float dn = ndoth * ndoth * (a2 - 1) + 1;
    float D = a2 / (3.14159265f * dn * dn);
    float k = (r + 1) * (r + 1) * .125f;
    float gv = ndotv * (1 - k) + k, gl = ndotl * (1 - k) + k;
    float omv = 1 - vdoth, omv2 = omv * omv;
    float F = .04f + .96f * omv2 * omv2 * omv;
    float spec = ndotl > 0 ? fminf(8, D * F * ndotl /
                                      fmaxf(4 * gv * gl, 1e-4f)) : 0;
    float fr = unit(1 - ndotv);
    float rim = p[13] * fr * fr * fr * (.2f + .8f * ndotl);
    RGB lrad = (RGB){p[6], p[7], p[8]} * (p[9] * atten);
    RGB lit = albedo * (p[10] + lrad * ndotl) + lrad * (p[12] * spec + rim);
    for (unsigned kc = 0; kc < 3; ++kc)
      lit[kc] = fminf(fmaxf(lit[kc], 0), 65504);
    j->dst.v[y * j->dst.w + x] = (Pixel){lit.r * c.a, lit.g * c.a,
                                          lit.b * c.a, c.a};
  }
}

static float aov_coc(const float *p, float d) {
  float delta = d - p[2];
  float dist = fmaxf(0, fabsf(delta) - p[3]);
  float span = fmaxf(1e-4f, 1 - p[3]);
  float scale = delta > 0 ? p[5] : p[6];
  return unit(dist / span * scale) * p[4];
}
static float aov_luma_weight(Pixel c, float boost) {
  RGB pos = __builtin_elementwise_max(c.rgb, (RGB)0);
  float luma = dot(pos, (RGB){.2126f, .7152f, .0722f});
  return 1 + boost * fminf(fmaxf(luma, 0), 8);
}
static void aov_dof_row(void *context, unsigned y) {
  const AovJob *j = context;
  const float *p = j->p;
  const BsAovMap *depth = &j->maps->slot[(unsigned)p[1]];
  unsigned flags = p[10];
  int samples = p[7];
  for (int x = 0; x < j->src.w; ++x) {
    Pixel c0 = aov_deadzone_px(j->src.v[y * j->src.w + x], p[9]);
    Pixel *out = &j->dst.v[y * j->dst.w + x];
    if (p[4] <= .05f) {
      *out = c0;
      continue;
    }
    float u = (x + .5f) / j->src.w, v = (y + .5f) / j->src.h;
    bool ok0;
    float d0 = aov_depth(depth, u, v, flags & 1, flags & 2, &ok0);
    if (!ok0) d0 = p[2];
    float coc0 = ok0 ? aov_coc(p, d0) : 0;
    float w0 = aov_luma_weight(c0, p[11]);
    Pixel acc = c0 * w0;
    float wsum = w0;
    if (coc0 <= .25f) {
      *out = c0;
      continue;
    }
    float dx = 1, dy = 0;
    for (int k = 0; k < samples; ++k) {
      float rad = coc0 * sqrtf((k + .5f) / samples);
      float sx = x + dx * rad, sy = y + dy * rad;
      float ndx = -.73736888f * dx - .67549029f * dy;
      float ndy = .67549029f * dx - .73736888f * dy;
      dx = ndx;
      dy = ndy;
      bool oks;
      float ds = aov_depth(depth, (sx + .5f) / j->src.w,
                           (sy + .5f) / j->src.h, flags & 1, flags & 2, &oks);
      if (!oks) continue;
      float cocs = aov_coc(p, ds), wt;
      if (ds > d0 + .005f) {
        float allow = unit((cocs - rad + 1) / fmaxf(cocs, 1));
        wt = 1 - p[8] + p[8] * (cocs >= .5f ? allow : 0);
      } else {
        float allow = unit((cocs + 1) / fmaxf(coc0, 1));
        wt = 1 - p[8] * .5f + p[8] * .5f * allow;
      }
      Pixel cs = aov_deadzone_px(aov_layer(j->src, sx, sy, !(flags & 4)), p[9]);
      wt *= aov_luma_weight(cs, p[11]);
      acc += cs * wt;
      wsum += wt;
    }
    *out = acc / fmaxf(wsum, 1e-6f);
  }
}

static void aov_disp(const float *p, int w, int h, float x, float y, float d,
                     float *ox, float *oy) {
  float rel = d - p[6];
  float cx = x + .5f - .5f * w, cy = y + .5f - .5f * h;
  *ox = rel * (p[3] + p[5] * cx);
  *oy = rel * (p[4] + p[5] * cy);
  float len = sqrtf(*ox * *ox + *oy * *oy);
  if (len > p[7] && len > 1e-6f) {
    float scale = p[7] / len;
    *ox *= scale;
    *oy *= scale;
  }
}
static void aov_displace_row(void *context, unsigned y) {
  const AovJob *j = context;
  const float *p = j->p;
  const BsAovMap *depth = &j->maps->slot[(unsigned)p[1]];
  const BsAovMap *mask = p[2] ? aov_slot(j, p[2]) : NULL;
  unsigned flags = p[11];
  int steps = p[8];
  for (int x = 0; x < j->src.w; ++x) {
    Pixel *out = &j->dst.v[y * j->dst.w + x];
    if (p[7] <= 0 || (!p[3] && !p[4] && !p[5])) {
      *out = aov_deadzone_px(j->src.v[y * j->src.w + x], p[10]);
      continue;
    }
    float u = (x + .5f) / j->src.w, v = (y + .5f) / j->src.h;
    float mw = mask ? aov_alpha(mask, u, v, p[10]) : 1;
    float d_est, gap = 0;
    if (steps == 1) {
      bool ok0;
      float d0 = aov_depth(depth, u, v, flags & 1, flags & 2, &ok0);
      d_est = ok0 ? d0 : p[6];
    } else {
      float prev_h = 1, prev_diff = 1, hit_h = 0;
      bool found = false;
      for (int k = 0; k <= steps; ++k) {
        float hr = 1 - (float)k / steps;
        float ox, oy;
        aov_disp(p, j->src.w, j->src.h, x, y, hr, &ox, &oy);
        ox *= mw;
        oy *= mw;
        bool oks;
        float ds = aov_depth(depth, (x - ox + .5f) / j->src.w,
                             (y - oy + .5f) / j->src.h, flags & 1, flags & 2, &oks);
        float diff = hr - (oks ? ds : 0);
        if (diff <= 0) {
          if (k > 0) {
            float lo = hr, hi = prev_h;
            for (int b = 0; b < 3; ++b) {
              float mid = .5f * (lo + hi), mox, moy;
              aov_disp(p, j->src.w, j->src.h, x, y, mid, &mox, &moy);
              mox *= mw;
              moy *= mw;
              bool okm;
              float dm = aov_depth(depth, (x - mox + .5f) / j->src.w,
                                   (y - moy + .5f) / j->src.h,
                                   flags & 1, flags & 2, &okm);
              if (mid - (okm ? dm : 0) <= 0) lo = mid;
              else hi = mid;
            }
            hit_h = .5f * (lo + hi);
            gap = unit(fabsf(diff) + prev_diff - 1.f / steps);
          } else {
            hit_h = 1;
          }
          found = true;
          break;
        }
        prev_h = hr;
        prev_diff = diff;
      }
      d_est = found ? hit_h : 0;
    }
    float ox, oy;
    aov_disp(p, j->src.w, j->src.h, x, y, d_est, &ox, &oy);
    ox *= mw;
    oy *= mw;
    Pixel c = aov_deadzone_px(aov_layer(j->src, x - ox, y - oy,
                                        !(flags & 4)), p[10]);
    if (p[9] > 0 && gap > .08f) {
      float t = unit((gap - .08f) / .25f);
      float fade = 1 - p[9] * t * t * (3 - 2 * t);
      c *= fade;
    }
    *out = c;
  }
}

static float aov_occ_alpha(const AovJob *j, const BsAovMap *alpha,
                           float sx, float sy) {
  float dz = j->p[11];
  if (alpha) {
    if (sx < 0 || sx >= (float)j->src.w ||
        sy < 0 || sy >= (float)j->src.h) return 0;
    return aov_alpha(alpha, (sx + .5f) / j->src.w,
                     (sy + .5f) / j->src.h, dz);
  }
  return aov_deadzone_a(aov_layer(j->src, sx, sy, false).a, dz);
}
static void aov_shadow_row(void *context, unsigned y) {
  const AovJob *j = context;
  const float *p = j->p;
  bool has_depth = p[1] > 0, has_alpha = p[2] > 0;
  const BsAovMap *depth = has_depth ? aov_slot(j, p[1]) : NULL;
  const BsAovMap *alpha = has_alpha ? aov_slot(j, p[2]) : NULL;
  unsigned flags = p[14];
  int steps = p[13];
  float tx = p[3], ty = -p[4], tl = sqrtf(tx * tx + ty * ty);
  float dx = tl > 1e-5f ? tx / tl : 0;
  float dy = tl > 1e-5f ? ty / tl : -1;
  float den = fmaxf(sqrtf(tl * tl + p[5] * p[5]), 1e-4f);
  float xy_scale = fminf(fmaxf(tl / den, .15f), 1);
  for (int x = 0; x < j->src.w; ++x) {
    Pixel c0 = aov_deadzone_px(j->src.v[y * j->src.w + x], p[11]);
    Pixel *out = &j->dst.v[y * j->dst.w + x];
    if (p[6] <= .1f || p[7] <= 0 || (p[12] == 1 && !has_alpha && c0.a >= 1)) {
      *out = c0;
      continue;
    }
    float u = (x + .5f) / j->src.w, v = (y + .5f) / j->src.h;
    if (!p[12]) {
      if (c0.a <= 0) {
        *out = (Pixel){0};
        continue;
      }
      bool ok0;
      float d0 = aov_depth(depth, u, v, flags & 1, flags & 2, &ok0);
      if (!ok0) {
        *out = c0;
        continue;
      }
      float occ = 0, z_slope = p[5] / den * .25f;
      for (int k = 1; k <= steps; ++k) {
        float t = (float)k / steps;
        float sx = x + dx * p[6] * t, sy = y + dy * p[6] * t;
        if (sx < 0 || sx >= (float)j->src.w ||
            sy < 0 || sy >= (float)j->src.h) break;
        bool oks;
        float ds = aov_depth(depth, (sx + .5f) / j->src.w,
                             (sy + .5f) / j->src.h, flags & 1, flags & 2, &oks);
        if (!oks) continue;
        float diff = ds - (d0 + z_slope * t) - p[10];
        if (diff > 0 && diff < p[9]) {
          float slab = 1 - diff / p[9];
          float fall = 1 - t > 0 ? powf(1 - t, .5f + 1.5f * p[8]) : 0;
          occ = fmaxf(occ, slab * fall);
        }
      }
      float shade = 1 - p[7] * unit(occ);
      *out = (Pixel){c0.r * shade, c0.g * shade, c0.b * shade, c0.a};
      continue;
    }
    float px = -dy, py = dx, reach = p[6] * xy_scale;
    float sh = 0, wsum = 0, d0 = 0;
    bool ok0 = false;
    if (has_depth) d0 = aov_depth(depth, u, v, flags & 1, flags & 2, &ok0);
    for (int k = 1; k <= steps; ++k) {
      float t = (float)k / steps;
      float bx = x + dx * reach * t, by = y + dy * reach * t;
      float am = aov_occ_alpha(j, alpha, bx, by), as = am;
      if (p[8] > .01f) {
        float pr = reach * t * .35f * p[8];
        as = .5f * am + .25f * (aov_occ_alpha(j, alpha, bx + px * pr, by + py * pr) +
                                aov_occ_alpha(j, alpha, bx - px * pr, by - py * pr));
      }
      float wt = (1 - t) * (1 - t) + .05f, atten = 1;
      if (has_depth) {
        bool oks;
        float ds = aov_depth(depth, (bx + .5f) / j->src.w,
                             (by + .5f) / j->src.h, flags & 1, flags & 2, &oks);
        if (ok0 && oks) {
          // Gate grounded shadow to matching depth (feet on ground), not distant sky;
          // keep wsum unattenuated so far-background gaps decay to zero.
          float dg = fabsf(ds - d0);
          atten = unit(1 - fmaxf(0, dg - p[10]) / fmaxf(p[9], 1e-3f));
        }
      }
      sh += as * wt * atten;
      wsum += wt;
    }
    float shadow = p[7] * unit(sh / fmaxf(wsum, 1e-6f));
    if (has_alpha) {
      float shade = 1 - shadow;
      *out = (Pixel){c0.r * shade, c0.g * shade, c0.b * shade, c0.a};
    } else {
      *out = (Pixel){c0.r, c0.g, c0.b, c0.a + shadow * (1 - c0.a)};
    }
  }
}

static bool aov_effect(Plane a, Pixel *tmp, const float *p, const FxInputs *inputs) {
  const BsAovMaps *maps = inputs ? inputs->aov : NULL;
  const char *error = bs_validate_aov_effect(maps, p);
  if (error) return reject(error);
  AovJob j = {a, a, maps, p};
  if (p[0] == 20) {
    aov_rows(a, aov_relight_row, &j);
    return true;
  }
  j.dst = (Plane){tmp, a.w, a.h};
  if (p[0] == 21) aov_rows(a, aov_dof_row, &j);
  else if (p[0] == 22) aov_rows(a, aov_displace_row, &j);
  else aov_rows(a, aov_shadow_row, &j);
  memcpy(a.v, tmp, (size_t)a.w * a.h * sizeof(Pixel));
  return true;
}
