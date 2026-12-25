// Per-canvas grading resources, independent of the UI device lifecycle.
// A transaction validates all records before replacing an installed bank.
#include "effects.h"
#include <stdlib.h>
#include <string.h>

const char *bs_install_luts(Cubes *dst, const float *words, uint64_t n) {
  Cubes bank = {0};
  uint64_t off = 0;
  for (unsigned j = 0; off < n; ++j) {
    if (j >= 4 || !words || n-off < 7) return "invalid project LUT packet";
    const float *p = words+off;
    if (!(p[0] >= 2 && p[0] <= 65 && truncf(p[0]) == p[0])) return "invalid LUT edge";
    Cube *c = &bank.slot[j];
    unsigned side = c->side = p[0];
    unsigned count = side * side * side;
    if (n-off < 7+4*count) return "incomplete LUT table";
    c->identity = true;
    c->offset = off + 7;
    for (unsigned k = 0; k < 3; ++k) {
      float low = p[1+k], high = p[4+k];
      if (!(fabsf(low) <= 65504 && fabsf(high) <= 65504 && high-low >= 1e-7f))
        return "invalid LUT domain";
      c->low[k] = low;
      c->scale[k] = 1/(high-low);
      if (low || high != 1) c->identity = false;
    }
    for (unsigned i = 0; i < count; ++i) {
      const float *v = p+7+4*i;
      for (unsigned k = 0, a = i; k < 3; ++k, a /= side) {
        if (!(fabsf(v[k]) <= 65504)) return "invalid LUT value";
        if (c->identity && v[k] != (float)(a % side)/(side-1)) c->identity = false;
      }
      if (v[3] != 1) return "LUT table must be opaque";
    }
    off += 7 + 4*count;
  }
  if (n) {
    bank.data = malloc(n*sizeof(float));
    if (!bank.data) return "LUT allocation failed";
    memcpy(bank.data, words, n*sizeof(float));
  }
  free(dst->data);
  *dst = bank;
  return NULL;
}

#include "../mac/fx_surface_pose.h"
// A bad replacement invalidates all offsets. Index the record boundaries
// explicitly, since a legitimate pair of coordinates may look like a header.
const char *bs_install_grids(Grids *dst,const float *words,uint64_t n) {
  free(dst->words);
  free(dst->starts);
  *dst=(Grids){0};
  if (!n) return NULL;
  if (!words || n>MAX_WORDS) return "invalid surface bank length";
  for (unsigned i=0;i<n;) {
    const float *p=words+i;
    if (n-i<2 || !(p[0]>=2 && p[0]<=MAX_AXIS && p[1]>=2 && p[1]<=MAX_AXIS) ||
        p[0]!=floorf(p[0]) || p[1]!=floorf(p[1])) return "expected 2..17 columns and rows in surface grid";
    unsigned size=2+2*(unsigned)p[0]*(unsigned)p[1];
    if (n-i<size) return "truncated surface grid";
    if (!pose(p,p,0,NULL,false)) return "invalid, folded or overlapping surface grid";
    i+=size;
  }
  Grids b={malloc(n*sizeof(float)),calloc((n+7)/8,1),n};
  if (!b.words || !b.starts) {
    free(b.words); free(b.starts);
    return "cannot allocate surface bank";
  }
  memcpy(b.words,words,n*sizeof(float));
  for (unsigned i=0;i<n;i+=2+2*(unsigned)words[i]*(unsigned)words[i+1])
    b.starts[i/8]|=1u<<(i%8);
  *dst=b;
  return NULL;
}
const char *bs_bind_patch(const Grids *bank,const float *p,FxPatch *out) {
  if (!p) return "invalid surface mix or source aperture";
  for (int j=1;j<=2;++j) {
    if (!bank || !(p[j]>=0 && p[j]<bank->n && p[j]==floorf(p[j]))) return "unbound or invalid surface grid offset";
    unsigned i=p[j];
    if (!(bank->starts[i/8]&(1u<<(i%8)))) return "surface offset is not a grid header";
  }
  const float *a=bank->words+(unsigned)p[1],*b=bank->words+(unsigned)p[2];
  if (a[0]!=b[0] || a[1]!=b[1]) return "surface grid dimensions differ";
  if (!(p[3]>=0 && p[3]<=1 && p[4]>=0 && isfinite(p[4]) && p[5]>=0 && isfinite(p[5]) &&
        p[6]>0 && isfinite(p[6]) && p[7]>0 && isfinite(p[7])))
    return "invalid surface mix or source aperture";
  if (p[8] != 0) {
    if (p[8] >= 1 && p[8] <= 4 && p[8] == floorf(p[8]))
      return "surface print material requires cloth surface grids (unsupported on this host)";
    return "invalid cloth material parameters";
  }
  for (int i=9;i<16;++i)
    if (p[i]) return "unexpected surface effect parameters";
  if (!out) return NULL;
  Vertex v[MAX_POINTS];
  if (!pose(a,b,p[3],v,false)) return "folded or overlapping interpolated surface";
  unsigned w=out->cols=a[0],h=out->rows=a[1];
  for (unsigned i=0;i<w*h;++i) {
    float q=v[i].q;
    out->points[i]=(GridPoint){v[i].x,v[i].y,q*(i%w)/(w-1),q*(i/w)/(h-1),q};
  }
  return NULL;
}
