// Private matte choke/expand (O(r) vHGW disk chords) and feather helpers for layer.c.
#pragma once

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
enum {
  MATTE_TILE_X = 256,
  MATTE_RAD_STACK = 128,
  MATTE_ROW_STACK = 512,
  MATTE_VHGW_CAP = MATTE_TILE_X + 2 * MATTE_RAD_STACK,
};

typedef struct {
  int z_lo, z_hi;     // [lo, hi) of !pixel_is_zero (allows memset of +0.0f)
  int pos_lo, pos_hi; // [lo, hi) of alpha > 0.f
  int sub_lo, sub_hi; // [lo, hi) of alpha < 1.f
  float a_min, a_max;
  bool unit_ok;       // every pixel has 0.f <= alpha <= 1.f (no NaN/Inf/neg/>1)
} MatteRow;

typedef struct {
  const Pixel *src;
  MatteRow *rows;
  int w;
} MatteScanJob;

typedef struct {
  const Pixel *src;
  Pixel *dst;
  const MatteRow *rows;
  const int *hx_r, *hx_b;
  int w, h, rad, base;
  float inv_frac, frac;
  bool dilate, has_frac;
} MatteChokeJob;

typedef struct {
  const Pixel *src;
  Pixel *dst;
  const float *k_tab;
  const int *rx_max;
  int w, h, rad;
  float protect, f_unit;
} MatteFeatherJob;

static inline int disk_chord(int64_t r2, int j) {
  int64_t rem = r2 - (int64_t)j * j;
  if (rem <= 0) return 0;
  int m = (int)sqrt((double)rem);
  while ((int64_t)(m + 1) * (m + 1) <= rem) m++;
  while ((int64_t)m * m > rem) m--;
  return m;
}

static void matte_scan_row(void *ctx, unsigned yi) {
  const MatteScanJob *g = ctx;
  const int w = g->w;
  const Pixel *restrict row = g->src + (size_t)yi * w;
  int z_lo = 0;
  while (z_lo < w && pixel_is_zero(row[z_lo]))
    z_lo++;
  if (z_lo == w) {
    g->rows[yi] = (MatteRow){w, 0, w, 0, 0, w, 0.f, 0.f, true};
    return;
  }
  int z_hi = w;
  while (z_hi > z_lo && pixel_is_zero(row[z_hi - 1]))
    z_hi--;

  int pos_lo = w, pos_hi = 0, sub_lo = w, sub_hi = 0;
  float a_min = 1.f, a_max = 0.f;
  bool unit_ok = true;
  for (int x = z_lo; x < z_hi; x++) {
    float a = row[x].a;
    if (!(a >= 0.f && a <= 1.f)) {
      unit_ok = false;
      continue;
    }
    if (a > 0.f) {
      if (x < pos_lo) pos_lo = x;
      pos_hi = x + 1;
    }
    if (a < 1.f) {
      if (x < sub_lo) sub_lo = x;
      sub_hi = x + 1;
    }
    if (a < a_min) a_min = a;
    if (a > a_max) a_max = a;
  }
  if (z_lo > 0) {
    sub_lo = 0;
    if (sub_hi < z_lo) sub_hi = z_lo;
    a_min = 0.f;
  }
  if (z_hi < w) {
    if (sub_lo > z_hi) sub_lo = z_hi;
    sub_hi = w;
    a_min = 0.f;
  }
  g->rows[yi] = (MatteRow){z_lo, z_hi, pos_lo, pos_hi, sub_lo, sub_hi,
                           a_min, a_max, unit_ok};
}

// Write pixels where both disk extrema equal c. Keeps `c * inv_frac + c * frac`
// for non-zero pixels so fractional rounding, -0.0f, and Inf/NaN RGB match.
static inline void matte_copy_unchanged(const Pixel *restrict src_row,
                                        Pixel *restrict dst_row,
                                        int from, int to, int z_lo, int z_hi,
                                        float inv_frac, float frac) {
  if (from >= to) return;
  if (z_lo >= z_hi) {
    memset(dst_row + from, 0, (size_t)(to - from) * sizeof(Pixel));
    return;
  }
  int zl = to < z_lo ? to : z_lo;
  if (from < zl)
    memset(dst_row + from, 0, (size_t)(zl - from) * sizeof(Pixel));
  int m0 = from > z_lo ? from : z_lo;
  int m1 = to < z_hi ? to : z_hi;
  for (int x = m0; x < m1; x++) {
    Pixel c = src_row[x];
    dst_row[x] = c * inv_frac + c * frac;
  }
  int zr = from > z_hi ? from : z_hi;
  if (zr < to)
    memset(dst_row + zr, 0, (size_t)(to - zr) * sizeof(Pixel));
}

// Update best[0..tw) (and optional donor[0..tw)) with the leftmost extremum of
// row[bound(u0 + t + i, w)] for i in [-hx, hx]. Requires unit (non-NaN) alpha
// so strict `>` / `<` on the right and `>=` / `<=` on the left preserve the
// exact first-seen (j ascending, i ascending) donor tie-break in O(1)/pixel.
static inline bool matte_chord_update(const Pixel *restrict row, int w,
                                      int u0, int tw, int hx, bool dilate,
                                      float sat, float *restrict best,
                                      const Pixel **restrict donor) {
  bool any_unsat = false;
  if (hx == 0) {
    for (int t = 0; t < tw; t++) {
      float v = row[u0 + t].a;
      if (dilate ? v > best[t] : v < best[t]) {
        best[t] = v;
        if (donor) donor[t] = row + (u0 + t);
      }
      if (best[t] != sat) any_unsat = true;
    }
    return any_unsat;
  }
  if (hx <= 2 || tw <= 4 || hx > MATTE_RAD_STACK) {
    for (int t = 0; t < tw; t++) {
      float bv = best[t];
      if (bv == sat) continue;
      int x = u0 + t;
      int x0 = x > hx ? x - hx : 0;
      int x1 = w - 1 - x > hx ? x + hx : w - 1;
      int bi = -1;
      for (int k = x0; k <= x1; k++) {
        float v = row[k].a;
        if (dilate ? v > bv : v < bv) {
          bv = v;
          bi = k;
          if (bv == sat) break;
        }
      }
      if (bi >= 0) {
        best[t] = bv;
        if (donor) donor[t] = row + bi;
      }
      if (bv != sat) any_unsat = true;
    }
    return any_unsat;
  }

  // van Herk / Gil-Werman block prefix/suffix over [u0 - hx, u0 + tw - 1 + hx].
  const int k = 2 * hx + 1;
  const int len = tw + 2 * hx;
  const int base_x = u0 - hx;
  const bool inner = base_x >= 0 && base_x + len <= w;
  float pre_v[MATTE_VHGW_CAP], suf_v[MATTE_VHGW_CAP];
  int pre_i[MATTE_VHGW_CAP], suf_i[MATTE_VHGW_CAP];

  for (int b0 = 0; b0 < len; b0 += k) {
    int b1 = b0 + k < len ? b0 + k : len;
    int bi = inner ? base_x + b0 : bound(base_x + b0, w);
    float bv = row[bi].a;
    pre_v[b0] = bv;
    if (donor) pre_i[b0] = bi;
    for (int s = b0 + 1; s < b1; s++) {
      int si = inner ? base_x + s : bound(base_x + s, w);
      float sv = row[si].a;
      if (dilate ? sv > bv : sv < bv) { bv = sv; bi = si; }
      pre_v[s] = bv;
      if (donor) pre_i[s] = bi;
    }
    int ri = inner ? base_x + b1 - 1 : bound(base_x + b1 - 1, w);
    float rv = row[ri].a;
    suf_v[b1 - 1] = rv;
    if (donor) suf_i[b1 - 1] = ri;
    for (int s = b1 - 2; s >= b0; s--) {
      int si = inner ? base_x + s : bound(base_x + s, w);
      float sv = row[si].a;
      if (dilate ? sv >= rv : sv <= rv) { rv = sv; ri = si; }
      suf_v[s] = rv;
      if (donor) suf_i[s] = ri;
    }
  }
  for (int t = 0; t < tw; t++) {
    float lv = suf_v[t], rv = pre_v[t + k - 1];
    bool take_r = dilate ? rv > lv : rv < lv;
    float wv = take_r ? rv : lv;
    if (dilate ? wv > best[t] : wv < best[t]) {
      best[t] = wv;
      if (donor) donor[t] = row + (take_r ? pre_i[t + k - 1] : suf_i[t]);
    }
    if (best[t] != sat) any_unsat = true;
  }
  return any_unsat;
}

static void matte_choke_unit_row(void *ctx, unsigned yi) {
  const MatteChokeJob *g = ctx;
  const int w = g->w, h = g->h, y = (int)yi, rad = g->rad, base = g->base;
  const float inv_frac = g->inv_frac, frac = g->frac;
  const bool dilate = g->dilate, has_frac = g->has_frac;
  const MatteRow *rows = g->rows;
  const MatteRow cur = rows[y];
  const Pixel *restrict src_row = g->src + (size_t)y * w;
  Pixel *restrict dst_row = g->dst + (size_t)y * w;

  int act_lo = w, act_hi = 0;
  float sat = dilate ? 0.f : 1.f;
  for (int j = -rad; j <= rad; j++) {
    const MatteRow mr = rows[bound(y + j, h)];
    if (dilate ? mr.a_max > sat : mr.a_min < sat)
      sat = dilate ? mr.a_max : mr.a_min;
    int s_lo = dilate ? mr.pos_lo : mr.sub_lo;
    int s_hi = dilate ? mr.pos_hi : mr.sub_hi;
    if (s_lo >= s_hi) continue;
    int hx = g->hx_r[j < 0 ? -j : j];
    int lo = s_lo > hx ? s_lo - hx : 0;
    int hi = w - s_hi > hx ? s_hi + hx : w;
    if (lo < act_lo) act_lo = lo;
    if (hi > act_hi) act_hi = hi;
  }
  if (!dilate) {
    if (cur.pos_lo > act_lo) act_lo = cur.pos_lo;
    if (cur.pos_hi < act_hi) act_hi = cur.pos_hi;
  }
  if (act_lo >= act_hi) {
    matte_copy_unchanged(src_row, dst_row, 0, w, cur.z_lo, cur.z_hi, inv_frac, frac);
    return;
  }
  matte_copy_unchanged(src_row, dst_row, 0, act_lo, cur.z_lo, cur.z_hi, inv_frac, frac);
  matte_copy_unchanged(src_row, dst_row, act_hi, w, cur.z_lo, cur.z_hi, inv_frac, frac);

  float best_a[MATTE_TILE_X], best_b[MATTE_TILE_X];
  const Pixel *donor_a[MATTE_TILE_X], *donor_b[MATTE_TILE_X];
  const Pixel **da = dilate ? donor_a : NULL;
  const Pixel **db = dilate ? donor_b : NULL;

  for (int tx0 = act_lo; tx0 < act_hi; tx0 += MATTE_TILE_X) {
    int tx1 = tx0 + MATTE_TILE_X < act_hi ? tx0 + MATTE_TILE_X : act_hi;
    int u0 = tx0, u1 = tx1;
    while (u0 < u1 && src_row[u0].a == sat) u0++;
    while (u1 > u0 && src_row[u1 - 1].a == sat) u1--;
    matte_copy_unchanged(src_row, dst_row, tx0, u0, cur.z_lo, cur.z_hi, inv_frac, frac);
    matte_copy_unchanged(src_row, dst_row, u1, tx1, cur.z_lo, cur.z_hi, inv_frac, frac);
    int tw = u1 - u0;
    if (tw <= 0) continue;

    for (int t = 0; t < tw; t++) {
      float ca = src_row[u0 + t].a;
      best_a[t] = ca;
      if (da) da[t] = src_row + (u0 + t);
      if (has_frac) {
        best_b[t] = ca;
        if (db) db[t] = src_row + (u0 + t);
      }
    }
    bool a_unsat = true, b_unsat = has_frac;
    for (int j = -rad; j <= rad; j++) {
      int aj = j < 0 ? -j : j;
      int ry = bound(y + j, h);
      const MatteRow mr = rows[ry];
      if (dilate ? mr.a_max == 0.f : mr.a_min == 1.f) continue;
      int s_lo = dilate ? mr.pos_lo : mr.sub_lo;
      int s_hi = dilate ? mr.pos_hi : mr.sub_hi;
      int hxr = g->hx_r[aj];
      if (s_hi <= u0 - hxr || s_lo >= u1 + hxr) continue;
      const Pixel *row = g->src + (size_t)ry * w;
      if (!has_frac) {
        a_unsat = matte_chord_update(row, w, u0, tw, hxr, dilate, sat, best_a, da);
        if (!a_unsat) break;
      } else {
        if (a_unsat && aj <= base) {
          int hxb = g->hx_b[aj];
          if (s_hi > u0 - hxb && s_lo < u1 + hxb)
            a_unsat = matte_chord_update(row, w, u0, tw, hxb, dilate, sat, best_a, da);
        }
        if (b_unsat)
          b_unsat = matte_chord_update(row, w, u0, tw, hxr, dilate, sat, best_b, db);
        if (!a_unsat && !b_unsat) break;
      }
    }
    for (int t = 0; t < tw; t++) {
      Pixel c = src_row[u0 + t];
      Pixel ca = cover(c, best_a[t], da ? *da[t] : c);
      Pixel cb = has_frac ? cover(c, best_b[t], db ? *db[t] : c) : ca;
      dst_row[u0 + t] = ca * inv_frac + cb * frac;
    }
  }
}

// Exact fallback for out-of-[0, 1] or NaN alpha (or row-table allocation failure).
static void matte_choke_exact_row(void *ctx, unsigned yi) {
  const MatteChokeJob *g = ctx;
  const int w = g->w, h = g->h, y = (int)yi, rad = g->rad, base = g->base;
  const int64_t r2 = (int64_t)rad * rad, b2 = (int64_t)base * base;
  const float inv_frac = g->inv_frac, frac = g->frac;
  const bool dilate = g->dilate;
  const Pixel *restrict src_row = g->src + (size_t)y * w;
  Pixel *restrict dst_row = g->dst + (size_t)y * w;
  for (int x = 0; x < w; x++) {
    Pixel c = src_row[x], a = c, b = c;
    for (int j = -rad; j <= rad; j++) {
      int aj = j < 0 ? -j : j;
      int hxr = g->hx_r ? g->hx_r[aj] : disk_chord(r2, aj);
      int hxb = aj <= base ? (g->hx_b ? g->hx_b[aj] : disk_chord(b2, aj)) : -1;
      const Pixel *row = g->src + (size_t)bound(y + j, h) * w;
      for (int i = -hxr; i <= hxr; i++) {
        if (!j && !i) continue;
        Pixel v = row[bound(x + i, w)];
        if (i >= -hxb && i <= hxb && (dilate ? v.a > a.a : v.a < a.a)) a = v;
        if (dilate ? v.a > b.a : v.a < b.a) b = v;
      }
    }
    dst_row[x] = cover(c, a.a, a) * inv_frac + cover(c, b.a, b) * frac;
  }
}

static void matte_feather_row(void *ctx, unsigned yi) {
  const MatteFeatherJob *g = ctx;
  const int w = g->w, h = g->h, y = (int)yi, rad = g->rad;
  const int r2 = rad * rad;
  const float *restrict k_tab = g->k_tab;
  const float protect = g->protect, f_unit = g->f_unit;
  const Pixel *restrict src_row = g->src + (size_t)y * w;
  Pixel *restrict dst_row = g->dst + (size_t)y * w;
  for (int x = 0; x < w; x++) {
    Pixel c = src_row[x], donor = {0};
    float delta = 0, mass = 1;
    bool inner = x >= rad && x < w - rad;
    for (int j = -rad; j <= rad; j++) {
      const Pixel *row = g->src + (size_t)bound(y + j, h) * w;
      int j2 = j * j;
      int span = g->rx_max ? g->rx_max[j < 0 ? -j : j]
                           : (int)floorf(sqrtf((float)(r2 - j2)));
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
    dst_row[x] = cover(c, unit(c.a + f_unit * delta / mass), donor);
  }
}

// Returns whichever of p.v or scratch holds the finished matte so callers with
// a disposable ping-pong pair (such as drop_shadow) can skip the final memcpy.
static Pixel *matte_into(Plane p, Pixel *scratch, float choke, float feather,
                         float protect) {
  const int w = p.w, h = p.h;
  if (w <= 0 || h <= 0) return p.v;
  const bool par = (uint64_t)w * (uint64_t)h >= 32768u;
  Pixel *src = p.v, *dst = scratch;
  if (choke != 0.f && isfinite(choke)) {
    float r = fabsf(choke);
    float rf = floorf(r);
    float frac = r - rf, inv_frac = 1.f - frac;
    // Cap only at the int32 r*r overflow boundary: smaller clamps change the
    // chord width of clamped top-border rows and alter equal-alpha tie-breaks.
    const int max_r = 46340;
    int rad = r >= (float)max_r ? max_r : (int)ceilf(r);
    int base = rf >= (float)max_r ? max_r : (int)rf;
    bool dilate = choke < 0.f;
    bool has_frac = rad != base;

    int hx_stack[2 * (MATTE_RAD_STACK + 1)];
    int *hx_buf = rad <= MATTE_RAD_STACK
                      ? hx_stack
                      : malloc(2u * (size_t)(rad + 1) * sizeof(int));
    int *hx_r = hx_buf, *hx_b = hx_buf ? hx_buf + (rad + 1) : NULL;
    if (hx_buf) {
      int64_t r2 = (int64_t)rad * rad, b2 = (int64_t)base * base;
      for (int j = 0; j <= rad; j++) hx_r[j] = disk_chord(r2, j);
      if (has_frac)
        for (int j = 0; j <= base; j++) hx_b[j] = disk_chord(b2, j);
      else
        hx_b = hx_r;
    }

    MatteRow row_stack[MATTE_ROW_STACK];
    MatteRow *rows = h <= MATTE_ROW_STACK
                         ? row_stack
                         : malloc((size_t)h * sizeof(MatteRow));
    bool all_unit = false;
    if (rows && hx_buf) {
      MatteScanJob sj = {src, rows, w};
      if (par) bs_rows((unsigned)h, matte_scan_row, &sj);
      else for (unsigned y = 0; y < (unsigned)h; y++)
        matte_scan_row(&sj, y);
      all_unit = true;
      for (int y = 0; y < h; y++) {
        if (!rows[y].unit_ok) { all_unit = false; break; }
      }
    }

    MatteChokeJob cj = {src, dst, rows, hx_r, hx_b, w, h, rad, base,
                        inv_frac, frac, dilate, has_frac};
    RowFn fn = all_unit ? matte_choke_unit_row : matte_choke_exact_row;
    if (par) bs_rows((unsigned)h, fn, &cj);
    else for (unsigned y = 0; y < (unsigned)h; y++)
      fn(&cj, y);

    if (rows && rows != row_stack) free(rows);
    if (hx_buf && hx_buf != hx_stack) free(hx_buf);
    Pixel *swap = src;
    src = dst;
    dst = swap;
  }
  if (feather != 0.f && isfinite(feather)) {
    float sigma = .5f * fmaxf(1, feather);
    int rad = ceilf(3 * sigma), r2 = rad * rad;
    float k_stack[325];
    float *k_tab = r2 < 325 ? k_stack : malloc((size_t)(r2 + 1) * sizeof(float));
    if (!k_tab) return src;
    float inv_s2 = -.5f / (sigma * sigma), e45 = expf(-4.5f), inv_e = 1.f / (1.f - e45);
    k_tab[0] = 0.f;
    for (int d = 1; d <= r2; d++)
      k_tab[d] = fmaxf(0.f, expf(d * inv_s2) - e45) * inv_e;
    int rx_stack[MATTE_RAD_STACK + 1];
    int *rx_max = rad <= MATTE_RAD_STACK
                      ? rx_stack
                      : malloc((size_t)(rad + 1) * sizeof(int));
    if (rx_max) {
      for (int j = 0; j <= rad; j++)
        rx_max[j] = (int)floorf(sqrtf((float)(r2 - j * j)));
    }
    MatteFeatherJob fj = {src, dst, k_tab, rx_max, w, h, rad, protect, unit(feather)};
    if (par) bs_rows((unsigned)h, matte_feather_row, &fj);
    else for (unsigned y = 0; y < (unsigned)h; y++)
      matte_feather_row(&fj, y);
    if (rx_max && rx_max != rx_stack) free(rx_max);
    if (k_tab != k_stack) free(k_tab);
    Pixel *swap = src;
    src = dst;
    dst = swap;
  }
  return src;
}
static void matte(Plane p, Pixel *scratch, float choke, float feather,
                  float protect) {
  Pixel *out = matte_into(p, scratch, choke, feather, protect);
  if (out != p.v)
    memcpy(p.v, out, (size_t)p.w * (size_t)p.h * sizeof(Pixel));
}
