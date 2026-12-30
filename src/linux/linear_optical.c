// CPU companion to linear_optical_mac.m. Conserve light even at the edge:
// D is the transpose of the clamped reconstruction filter U divided by four.
// Carry D(1) in w, so expansion can normalize partial cells of an odd grid.
#include "linear_optical.h"
#include "rows.h"
#include "trace/math3.h"
#include <limits.h>
#include <stdlib.h>

enum { LEVELS = 10, SCATTER_PAR_PIXELS = 16384u, REDUCE_BAND = 16, REDUCE_TILE = 128 };
typedef struct {
  V4 *data;
  int w, h;
  size_t cap;
} Grid;
struct ScatterField {
  Grid level[LEVELS];
};

static bool reserve_v4(V4 **buf, size_t *cap, size_t need) {
  if (need <= *cap) return true;
  free(*buf);
  *buf = NULL;
  *cap = 0;
  if (need > SIZE_MAX / sizeof(V4)) return false;
  V4 *next = malloc(need * sizeof(V4));
  if (!next) return false;
  *buf = next;
  *cap = need;
  return true;
}

bool bs_scatter_valid(OpticalGlow g) {
  for (int i = 0; i < 3; ++i)
    if (!(g.tint[i] >= 0 && g.tint[i] <= 1)) return false;
  return g.strength >= 0 && g.strength <= 1 && g.radius >= 0 && g.radius <= 256 &&
         g.threshold >= 0 && g.threshold <= 65504 && g.knee >= 0 && g.knee <= g.threshold;
}

void bs_scatter_free(ScatterField *s) {
  if (!s) return;
  for (int i = 0; i < LEVELS; ++i)
    free(s->level[i].data);
  free(s);
}

// Three lobes at sigma R/2, R and 2R. Interpolate by variance with the
// nearest sharper and broader octaves, including the identity at zero.
static int profile(double r, int limit, double *weight) {
  const double share[] = {.5, .375, .125};
  int levels = 0;
  double target = r*r*.25;
  for (int j = 0; j < 3; ++j, target *= 4) {
    double v = 0;
    for (int i = 1; i <= limit; ++i) {
      double next = 4*v + 2.5;
      if (next >= target || i == limit) {
        double t = fmin(1, (target - v) / (next - v));
        weight[i-1] += share[j] * (1-t);
        weight[i] += share[j] * t;
        levels = i;
        break;
      }
      v = next;
    }
  }
  return levels;
}

static V donor(V c, OpticalGlow g) {
  c = v3(isfinite(c.x) ? c.x : 0.f, isfinite(c.y) ? c.y : 0.f, isfinite(c.z) ? c.z : 0.f);
  V light = vmax(c, rgb(0));
  if (g.threshold == 0) return light;
  float y = lum(light), d = y - g.threshold;
  if (d <= -g.knee) return rgb(0);
  float excess = d < g.knee ? sq(d+g.knee) / (4*g.knee) : d;
  return light * lo(1, excess/y);
}

static V read_rgb(const BsHalf *p) {
  return v3(bs_float_from_half(p[0]), bs_float_from_half(p[1]), bs_float_from_half(p[2]));
}

// U reads [5 10 1] for an even output and [1 10 5] for an odd one. At a
// clamped boundary a repeated sample contributes two terms to the transpose.
static float tap(int k, int j, int n) {
  static const float h[] = {1,5,10,10,5,1};
  if (k == 2) return 10 + 5*(j == 0) + (j+1 == n);
  if (k == 3) return 10 + (j == 0) + 5*(j+1 == n);
  return h[k];
}

typedef struct {
  Grid dst, src;
  OpticalGlow g;
  const BsHalf *frame;
  int band;
} ReduceJob;

// Each destination band [j0, j1) walks its contributing source rows in exact
// ascending y order using fixed L1-resident horizontal stack tiles, so the
// accumulation order is bit-identical to a single sequential pass.
static void reduce_band(void *ctx, unsigned bi) {
  const ReduceJob *jb = ctx;
  const Grid dst = jb->dst, src = jb->src;
  const int j0 = (int)bi * jb->band;
  const int j1 = j0 + jb->band < dst.h ? j0 + jb->band : dst.h;
  const int y0 = j0 > 0 ? 2 * j0 - 2 : 0;
  const int64_t y1_ = 2 * (int64_t)j1 + 2;
  const int y1 = y1_ < src.h ? (int)y1_ : src.h;
  V4 row_buf[2 * REDUCE_TILE + 4];
  V4 half_buf[REDUCE_TILE];
  for (int i0 = 0; i0 < dst.w; i0 += REDUCE_TILE) {
    const int i1 = i0 + REDUCE_TILE < dst.w ? i0 + REDUCE_TILE : dst.w;
    const int nw = i1 - i0;
    const int x0 = i0 > 0 ? 2 * i0 - 2 : 0;
    const int64_t x1_ = 2 * (int64_t)i1 + 2;
    const int x1 = x1_ < src.w ? (int)x1_ : src.w;
    for (int j = j0; j < j1; ++j)
      memset(dst.data + (size_t)j * dst.w + i0, 0, (size_t)nw * sizeof(V4));
    for (int y = y0; y < y1; ++y) {
      const V4 *row;
      if (!src.data) {
        const BsHalf *fp = jb->frame + 4 * ((size_t)y * src.w + x0);
        for (int x = 0; x < x1 - x0; ++x, fp += 4) {
          V c = donor(read_rgb(fp), jb->g);
          row_buf[x] = (V4){c.x, c.y, c.z, 1};
        }
        row = row_buf;
      } else {
        row = src.data + (size_t)y * src.w + x0;
      }
      for (int i = i0; i < i1; ++i) {
        if (i > 0 && i + 1 < dst.w && 2 * (int64_t)i + 3 < src.w) {
          const V4 *r = row + (2 * i - 2 - x0);
          V4 v = 0;
          v += r[0] * 1.f;
          v += r[1] * 5.f;
          v += r[2] * 10.f;
          v += r[3] * 10.f;
          v += r[4] * 5.f;
          v += r[5] * 1.f;
          half_buf[i - i0] = v;
        } else {
          V4 v = 0;
          for (int k = 0; k < 6; ++k) {
            int64_t x = 2 * (int64_t)i + k - 2;
            if (x >= 0 && x < src.w) v += row[(int)x - x0] * tap(k, i, dst.w);
          }
          half_buf[i - i0] = v;
        }
      }
      int ja = y / 2 - 1, jz = y / 2 + 1;
      if (ja < j0) ja = j0;
      if (jz >= j1) jz = j1 - 1;
      for (int j = ja; j <= jz; ++j) {
        float f = tap(y - 2 * j + 2, j, dst.h) / 1024;
        V4 *out = dst.data + (size_t)j * dst.w + i0;
        for (int t = 0; t < nw; ++t)
          out[t] += f * half_buf[t];
      }
    }
  }
}

static void reduce(Grid dst, Grid src, OpticalGlow g, const BsHalf *frame) {
  if ((uint64_t)src.w * (uint64_t)src.h >= SCATTER_PAR_PIXELS && dst.h > REDUCE_BAND && bs_rows_cpus() > 1u) {
    ReduceJob jb = {dst, src, g, frame, REDUCE_BAND};
    unsigned nbands = (unsigned)((dst.h + REDUCE_BAND - 1) / REDUCE_BAND);
    bs_rows(nbands, reduce_band, &jb);
  } else {
    ReduceJob jb = {dst, src, g, frame, dst.h};
    reduce_band(&jb, 0);
  }
}

static V expand(Grid low, int x, int y) {
  int u = x/2, v = y/2;
  int a = u - (u > 0), b = u + (u+1 < low.w);
  float fx = (x&1) ? 1 : 5, fy = (y&1) ? 1 : 5;
  V q = 0;
  for (int k = -1; k <= 1; ++k) {
    int j = v+k < 0 ? 0 : v+k < low.h ? v+k : low.h-1;
    const V4 *p = low.data + (size_t)j*low.w;
    V row = fx*p[a].xyz + 10*p[u].xyz + (6-fx)*p[b].xyz;
    q += (k < 0 ? fy : k ? 6-fy : 10) * row;
  }
  return q / 256;
}

typedef struct { Grid dst, src; float wide; } UpsampleJob;
static void upsample_row(void *ctx, unsigned uj) {
  const UpsampleJob *jb = ctx;
  const int j = (int)uj;
  V4 *row = jb->dst.data + (size_t)j * jb->dst.w;
  for (int i = 0; i < jb->dst.w; ++i) {
    V v = row[i].xyz / row[i].w;
    row[i].xyz = jb->wide ? mix(v, expand(jb->src, i, j), jb->wide) : v;
  }
}

typedef struct { BsHalf *frame; Grid src; OpticalGlow g; V f; unsigned w; } FinishJob;
static void finish_row(void *ctx, unsigned y) {
  const FinishJob *jb = ctx;
  const V f = jb->f;
  BsHalf *p = jb->frame + 4 * ((size_t)y * jb->w);
  for (unsigned x = 0; x < jb->w; ++x, p += 4) {
    V c = read_rgb(p), dry = donor(c, jb->g), wet = expand(jb->src, (int)x, (int)y);
    for (int k = 0; k < 3; ++k) {
      if (f[k] > 0 && dry[k] != wet[k] && isfinite(c[k]))
        p[k] = bs_half_from_float(bound(fmaf(f[k], wet[k], fmaf(-f[k], dry[k], c[k])), -65504, 65504));
    }
  }
}

bool bs_scatter(ScatterField **field, OpticalGlow g, unsigned w, unsigned h, BsHalf *frame) {
  if (!field || !bs_scatter_valid(g)) return false;
  if (!w || !h) return true;
  V tint = load3(g.tint);
  if (!g.strength || !g.radius || !peak(tint)) return true;
  if (!frame || w > (unsigned)INT_MAX || h > (unsigned)INT_MAX || (size_t)w > SIZE_MAX/(2*sizeof(V4)))
    return false;
  int limit = 0;
  for (unsigned i = w > h ? w : h; i > 1 && limit < LEVELS; i = i/2 + (i&1))
    ++limit;
  if (!limit) return true;
  if (!*field) *field = calloc(1, sizeof(ScatterField));
  ScatterField *s = *field;
  if (!s) return false;
  double weight[LEVELS+1] = {};
  int n = profile(g.radius, limit, weight);
  Grid src = {NULL,(int)w,(int)h,0};
  for (int l = 0; l < n; ++l) {
    Grid *dst = s->level+l;
    int lw = src.w/2 + (src.w&1), lh = src.h/2 + (src.h&1);
    if ((size_t)lw > SIZE_MAX/(size_t)lh || !reserve_v4(&dst->data, &dst->cap, (size_t)lw*(size_t)lh)) {
      dst->w = dst->h = 0;
      return false;
    }
    dst->w = lw;
    dst->h = lh;
    reduce(*dst, src, g, frame);
    src = *dst;
  }
  // At each octave, mix with the normalized tail of all coarser lobes.
  double tail = 0;
  for (int l = n; l > 0; --l) {
    Grid dst = s->level[l-1];
    float wide = tail / (tail+weight[l]);
    tail += weight[l];
    UpsampleJob uj = {dst, src, wide};
    if ((uint64_t)dst.w * (uint64_t)dst.h >= SCATTER_PAR_PIXELS)
      bs_rows((unsigned)dst.h, upsample_row, &uj);
    else
      for (unsigned j = 0; j < (unsigned)dst.h; ++j) upsample_row(&uj, j);
    src = dst;
  }
  FinishJob fj = {frame, src, g, tint * (float)(g.strength*tail), w};
  if ((uint64_t)w * (uint64_t)h >= SCATTER_PAR_PIXELS)
    bs_rows(h, finish_row, &fj);
  else
    for (unsigned y = 0; y < h; ++y) finish_row(&fj, y);
  return true;
}
