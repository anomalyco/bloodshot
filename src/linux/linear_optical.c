// CPU companion to linear_optical_mac.m. Conserve light even at the edge:
// D is the transpose of the clamped reconstruction filter U divided by four.
// Carry D(1) in w, so expansion can normalize partial cells of an odd grid.
#include "linear_optical.h"
#include "trace/math3.h"
#include <limits.h>
#include <stdlib.h>

enum { LEVELS = 10 };
typedef struct {
  V4 *data;
  int w, h;
  size_t cap;
} Grid;
struct ScatterField {
  Grid level[LEVELS];
  V4 *line;
  size_t line_cap;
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
  free(s->line);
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

static void reduce(Grid dst, Grid src, OpticalGlow g, const BsHalf *frame, V4 *line) {
  // Each source row visited once. Accumulate directly into up to three
  // destination rows, not a full-size intermediate allocation.
  memset(dst.data, 0, (size_t)dst.w*dst.h*sizeof(V4));
  for (int y = 0; y < src.h; ++y) {
    const V4 *row;
    if (!src.data) {
      for (int i = 0; i < src.w; ++i) {
        V c = donor(read_rgb(frame + 4*((size_t)y*src.w+i)), g);
        line[i] = (V4){c.x,c.y,c.z,1};
      }
      row = line;
    } else {
      row = src.data + (size_t)y*src.w;
    }
    V4 *half = line + src.w;
    for (int i = 0; i < dst.w; ++i) {
      V4 v = 0;
      for (int k = 0; k < 6; ++k) {
        int x = 2*i + k - 2;
        if (x >= 0 && x < src.w) v += row[x] * tap(k,i,dst.w);
      }
      half[i] = v;
    }
    for (int j = y/2-1; j <= y/2+1; ++j) {
      if (j < 0 || j >= dst.h) continue;
      float f = tap(y-2*j+2,j,dst.h) / 1024;
      V4 *out = dst.data + (size_t)j*dst.w;
      for (int i = 0; i < dst.w; ++i)
        out[i] += f * half[i];
    }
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
  if (!reserve_v4(&s->line, &s->line_cap, 2*(size_t)w)) return false;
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
    reduce(*dst,src,g,frame,s->line);
    src = *dst;
  }
  // At each octave, mix with the normalized tail of all coarser lobes.
  double tail = 0;
  for (int l = n; l > 0; --l) {
    Grid dst = s->level[l-1];
    float wide = tail / (tail+weight[l]);
    tail += weight[l];
    for (int j = 0; j < dst.h; ++j)
      for (int i = 0; i < dst.w; ++i) {
      V4 *p = dst.data + (size_t)j*dst.w+i;
      V v = p->xyz / p->w;
      p->xyz = wide ? mix(v,expand(src,i,j),wide) : v;
    }
    src = dst;
  }
  V f = tint * (float)(g.strength*tail);
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x) {
    BsHalf *p = frame + 4*((size_t)y*w+x);
    V c = read_rgb(p), dry = donor(c,g), wet = expand(src,x,y);
    for (int k = 0; k < 3; ++k) {
      if (f[k] > 0 && dry[k] != wet[k] && isfinite(c[k]))
        p[k] = bs_half_from_float(bound(fmaf(f[k],wet[k],fmaf(-f[k],dry[k],c[k])), -65504, 65504));
    }
  }
  return true;
}
