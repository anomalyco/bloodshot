// Per-canvas grading resources, independent of the UI device lifecycle.
// A transaction validates all records before replacing an installed bank.
#include "effects.h"
#include <stdlib.h>
#include <string.h>

static bool aov_range(float v, float lo, float hi) {
  return isfinite(v) && v >= lo && v <= hi;
}
static bool aov_int(float v, float lo, float hi) {
  return aov_range(v, lo, hi) && v == floorf(v);
}
static const BsAovMap *aov_required(const BsAovMaps *aov, float slot) {
  if (!aov_int(slot, 0, BS_AOV_SLOTS - 1) || !aov) return NULL;
  const BsAovMap *m = &aov->slot[(unsigned)slot];
  return m->data ? m : NULL;
}
static bool aov_optional(const BsAovMaps *aov, float slot) {
  return aov_int(slot, 0, BS_AOV_SLOTS) &&
         (!slot || aov_required(aov, slot - 1));
}

const char *bs_set_aov_map(BsAovMaps *dst, uint32_t slot, uint32_t w, uint32_t h,
                           uint32_t ch, const uint8_t *pixels, uint64_t len) {
  if (!dst || slot >= BS_AOV_SLOTS) return "invalid AOV map slot";
  BsAovMap *old = &dst->slot[slot];
  if (!w && !h && !ch && !len) {
    dst->total_bytes -= old->bytes;
    free(old->data);
    *old = (BsAovMap){0};
    return NULL;
  }
  if (!w || !h || w > BS_AOV_MAX_DIM || h > BS_AOV_MAX_DIM ||
      (ch != 1 && ch != 4) || !pixels)
    return "invalid AOV map dimensions or pixels";
  uint64_t bytes = w;
  if (bytes > UINT64_MAX / h) return "AOV map size overflow";
  bytes *= h;
  if (bytes > UINT64_MAX / ch) return "AOV map size overflow";
  bytes *= ch;
  if (bytes > UINT64_MAX / 2) return "AOV map size overflow";
  bytes *= 2;
  if (len != bytes || bytes > BS_AOV_MAX_SLOT_BYTES || bytes > SIZE_MAX - 3)
    return "invalid AOV map byte length";
  uint64_t retained = dst->total_bytes - old->bytes;
  if (bytes > BS_AOV_MAX_TOTAL_BYTES - retained)
    return "AOV map total byte limit exceeded";
  if (dst->next_version == UINT64_MAX) return "AOV map version exhausted";
  size_t padded = ((size_t)bytes + 3u) & ~(size_t)3u;
  uint16_t *data = malloc(padded);
  if (!data) return "AOV map allocation failed";
  memcpy(data, pixels, (size_t)bytes);
  if (bytes & 2u) memset((uint8_t *)data + bytes, 0, 2);
  BsAovMap next = {data, w, h, ch, (size_t)bytes, padded,
                   dst->next_version + 1};
  free(old->data);
  *old = next;
  dst->total_bytes = retained + bytes;
  dst->next_version++;
  return NULL;
}

void bs_clear_aov_maps(BsAovMaps *dst) {
  if (!dst) return;
  for (unsigned i = 0; i < BS_AOV_SLOTS; ++i) free(dst->slot[i].data);
  *dst = (BsAovMaps){0};
}

const char *bs_validate_aov_effect(const BsAovMaps *aov, const float *p) {
  if (!p || !aov_int(p[0], 20, 23)) return "invalid AOV effect tag";
  unsigned tag = (unsigned)p[0];
  if (tag == 20) {
    const BsAovMap *normal = aov_required(aov, p[1]);
    if (!normal) return "unbound or invalid normal AOV slot";
    if (normal->ch != 4) return "normal AOV map must be RGBA16";
    if (!aov_optional(aov, p[2])) return "unbound or invalid depth AOV slot";
    for (unsigned i = 3; i <= 5; ++i)
      if (!aov_range(p[i], -16, 16)) return "invalid relight direction";
    if (!aov_int(p[15], 0, 15)) return "invalid relight flags";
    if (((unsigned)p[15] & 2u) && !aov_range(p[5], .02f, 16))
      return "invalid point light distance";
    for (unsigned i = 6; i <= 9; ++i)
      if (!aov_range(p[i], 0, 16)) return "invalid relight color or intensity";
    if (!aov_range(p[10], 0, 4) || !aov_range(p[11], .04f, 1) ||
        !aov_range(p[12], 0, 4) || !aov_range(p[13], 0, 4) ||
        !aov_range(p[14], 0, .25f)) return "invalid relight material";
    return NULL;
  }
  if (tag == 21) {
    if (!aov_required(aov, p[1])) return "unbound or invalid depth AOV slot";
    if (!aov_range(p[2], 0, 1) || !aov_range(p[3], 0, 1) ||
        !aov_range(p[4], 0, 48) || !aov_range(p[5], 0, 2) ||
        !aov_range(p[6], 0, 2) || !aov_int(p[7], 8, 48) ||
        !aov_range(p[8], 0, 1) || !aov_range(p[9], 0, .25f) ||
        !aov_int(p[10], 0, 7) || !aov_range(p[11], 0, 4))
      return "invalid depth of field parameters";
  } else if (tag == 22) {
    if (!aov_required(aov, p[1]) || !aov_optional(aov, p[2]))
      return "unbound or invalid displacement AOV slot";
    if (!aov_range(p[3], -256, 256) || !aov_range(p[4], -256, 256) ||
        !aov_range(p[5], -.5f, .5f) || !aov_range(p[6], 0, 1) ||
        !aov_range(p[7], 0, 256) || !aov_int(p[8], 1, 16) ||
        !aov_range(p[9], 0, 1) || !aov_range(p[10], 0, .25f) ||
        !aov_int(p[11], 0, 7)) return "invalid depth displacement parameters";
  } else {
    if (!aov_optional(aov, p[1]) || !aov_optional(aov, p[2]))
      return "unbound or invalid contact shadow AOV slot";
    if (!aov_int(p[12], 0, 1) || (!p[12] && p[1] < 1) ||
        !aov_range(p[3], -1, 1) || !aov_range(p[4], -1, 1) ||
        !aov_range(p[5], .05f, 4) || !aov_range(p[6], 0, 128) ||
        !aov_range(p[7], 0, 1) || !aov_range(p[8], 0, 1) ||
        !aov_range(p[9], .001f, 1) || !aov_range(p[10], 0, .2f) ||
        !aov_range(p[11], 0, .25f) || !aov_int(p[13], 4, 32) ||
        !aov_int(p[14], 0, 3) || p[15] != 0)
      return "invalid contact shadow parameters";
    return NULL;
  }
  for (unsigned i = 12; i < 16; ++i)
    if (p[i] != 0) return "reserved AOV effect words must be zero";
  return NULL;
}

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
