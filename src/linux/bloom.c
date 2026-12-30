// Dual-Kawase in scene light. Half size to 1/128; independent response in
// alpha for halation, so increasing anamorphic spread doesn't stretch film.
#include "negative.h"
#include "rows.h"
#include "../gpu/color_transfer_abi.h"

enum { BLOOM_SLAB_CAP = 1u << 20 }; // 16 MiB (covers 4K internal pyramid levels 1..6)
static _Thread_local V4 *bloom_slab;
static _Thread_local size_t bloom_slab_cap;
typedef struct {
  Raster dst, p;
  float th, k, hth, hk;
  bool linear, valid_th, sep_hal;
} ExtractJob;
static void extract_row(void *ctx, unsigned y) {
  const ExtractJob *e = ctx;
  const Raster dst = e->dst, p = e->p;
  const float th = e->th, k = e->k, hth = e->hth, hk = e->hk;
  const bool linear = e->linear, valid_th = e->valid_th, sep_hal = e->sep_hal;
  const float floor_b = th - k;
  const float floor_all = sep_hal && (hth - hk) < floor_b ? (hth - hk) : floor_b;
  V4 *restrict out = dst.px + (size_t)y * dst.w;
  for (unsigned x=0;x<dst.w;x++) {
    V v=rgb(0),hv=rgb(0);
    if (valid_th) for (int j=0;j<4;j++) {
      V c=bs_finite_rgb(tap(p,(int)(2*x+(unsigned)(j&1)),(int)(2*y+(unsigned)(j/2))).xyz);
      float m=peak(c);
      if (m<=floor_all) continue;
      float lift=(linear ? 1.f : 1.f+2.f*m*m)/fmaxf(m,.00001f);
      float soft=fminf(2*k,fmaxf(0.f,m-th+k));
      float r=soft/(2*k);
      float excess=fmaxf(m-th,k*r*r);
      float gain=lift*excess;
      if (isfinite(gain)) {
        V term=c*(gain*.25f);
        if (finite3(term)) v+=term;
      }
      if (sep_hal) {
        float hs=fminf(2*hk,fmaxf(0.f,m-hth+hk));
        float hr=hs/(2*hk);
        float he=fmaxf(m-hth,hk*hr*hr);
        float hg=lift*he;
        if (isfinite(hg)) {
          V hterm=c*(hg*.25f);
          if (finite3(hterm)) hv+=hterm;
        }
      }
    }
    V4 a;
    a.xyz=v; a.w=dot(sep_hal ? hv : a.xyz,v3(.65f,.27f,.08f));
    out[x]=a;
  }
}
static void extract(Raster dst,Raster p,const float *g,bool linear) {
  float g0=isfinite(g[BS_CINEMA_THRESHOLD]) ? g[BS_CINEMA_THRESHOLD] : (g[BS_CINEMA_THRESHOLD]>0 ? FLT_MAX : 0.f);
  bool hdr=linear && g0>1;
  float th=hdr ? g0 : srgb_decode(fminf(1.f,fmaxf(0.f,g0)));
  float k=fmaxf(1.e-4f,th*(hdr ? .08f : .5f));
  if (hdr) th+=k;
  bool valid_th=isfinite(th) && isfinite(k) && isfinite(2*k);
  bool sep_hal=isfinite(g[BS_CINEMA_HAL_THRESHOLD]) && g[BS_CINEMA_HAL_THRESHOLD]>0.f;
  float hth=0.f,hk=0.f;
  if (sep_hal) bs_halation_knee(g[BS_CINEMA_HAL_THRESHOLD],linear,&hth,&hk);
  ExtractJob job={dst,p,th,k,hth,hk,linear,valid_th,sep_hal};
  if ((uint64_t)dst.w*dst.h>=8192u) bs_rows(dst.h,extract_row,&job);
  else for (unsigned y=0;y<dst.h;y++) extract_row(&job,y);
}
static V4 diagonals(Raster p,float x,float y,float d) {
  return field(p,x-d,y-d)+field(p,x+d,y-d)+field(p,x-d,y+d)+field(p,x+d,y+d);
}
typedef struct { Raster dst, p; } ReduceJob;
static void reduce_row(void *ctx, unsigned j) {
  const ReduceJob *r = ctx;
  const Raster dst = r->dst, p = r->p;
  const float y = (j + .5f) * p.h / dst.h - .5f;
  V4 *restrict out = dst.px + (size_t)j * dst.w;
  for (unsigned i=0;i<dst.w;i++) {
    float x=(i+.5f)*p.w/dst.w-.5f;
    out[i]=(4*field(p,x,y)+diagonals(p,x,y,1))*.125f;
  }
}
static void reduce(Raster dst,Raster p) {
  ReduceJob job={dst,p};
  if ((uint64_t)dst.w*dst.h>=16384u) bs_rows(dst.h,reduce_row,&job);
  else for (unsigned j=0;j<dst.h;j++) reduce_row(&job,j);
}
static inline V4 expand_wings(V4 v,Raster p,float x,float y,float stretch) {
  if (stretch>0) {
    V wings=rgb(0);
    for (int t=1;t<=4;t++) {
      float d=t*(.65f+.25f*stretch);
      wings+=(5-t)*(field(p,x+d,y).xyz+field(p,x-d,y).xyz);
    }
    v.xyz=mix(v.xyz,wings*.05f,stretch/(stretch+2));
  }
  return v;
}
// Exact collapse of the 8 bilinear taps (weights 2 on diagonals at +-0.5, 1 on axes at +-1)
// for interior pixels of an exact 2x2 upscale at quarter-texel offset (-0.25*s, -0.25*sy).
static inline V4 expand_tap13(const V4 *r0,const V4 *r1,const V4 *r2,const V4 *r3,
                              ptrdiff_t u,ptrdiff_t s) {
  V4 a=(r0[u-s]+r1[u-2*s])+3.f*(r0[u]+r2[u-2*s]);
  V4 b=24.f*r1[u-s]+34.f*(r1[u]+r2[u-s])+38.f*r2[u];
  V4 c=9.f*(r1[u+s]+r3[u-s])+17.f*(r2[u+s]+r3[u])+2.f*r3[u+s];
  return (a+b+c)*(1.f/192.f);
}
static inline void expand_slow(V4 *a,Raster p,unsigned i,unsigned j,
                               unsigned dw,unsigned dh,float stretch,V4 k) {
  float x=(i+.5f)*p.w/dw-.5f,y=(j+.5f)*p.h/dh-.5f;
  V4 v=(2*diagonals(p,x,y,.5f)+field(p,x-1,y)+field(p,x+1,y)+
        field(p,x,y-1)+field(p,x,y+1))/12;
  v=expand_wings(v,p,x,y,stretch);
  *a+=(v-*a)*k;
}
typedef struct {
  Raster dst, p;
  V4 k;
  float stretch;
  bool exact;
} ExpandJob;
static void expand_row(void *ctx, unsigned j) {
  const ExpandJob *e = ctx;
  const Raster dst = e->dst, p = e->p;
  const V4 k = e->k;
  const float stretch = e->stretch;
  V4 *restrict row = dst.px + (size_t)j * dst.w;
  if (!e->exact || j < 4 || j >= dst.h - 4) {
    for (unsigned i = 0; i < dst.w; i++)
      expand_slow(row + i, p, i, j, dst.w, dst.h, stretch, k);
    return;
  }
  for (unsigned i = 0; i < 4; i++)
    expand_slow(row + i, p, i, j, dst.w, dst.h, stretch, k);
  ptrdiff_t vy = (ptrdiff_t)(j >> 1), sy = (j & 1) ? -1 : 1, stride = (ptrdiff_t)p.w;
  const V4 *restrict r0 = p.px + (vy - 2 * sy) * stride;
  const V4 *restrict r1 = p.px + (vy - sy) * stride;
  const V4 *restrict r2 = p.px + vy * stride;
  const V4 *restrict r3 = p.px + (vy + sy) * stride;
  if (stretch <= 0) {
    for (ptrdiff_t u = 2; u < stride - 2; u++) {
      V4 v0 = expand_tap13(r0, r1, r2, r3, u, 1);
      V4 v1 = expand_tap13(r0, r1, r2, r3, u, -1);
      row[2 * u] += (v0 - row[2 * u]) * k;
      row[2 * u + 1] += (v1 - row[2 * u + 1]) * k;
    }
  } else {
    float y = (j + .5f) * .5f - .5f;
    for (ptrdiff_t u = 2; u < stride - 2; u++) {
      unsigned i0 = (unsigned)(2 * u);
      V4 v0 = expand_wings(expand_tap13(r0, r1, r2, r3, u, 1), p, (i0 + .5f) * .5f - .5f, y, stretch);
      V4 v1 = expand_wings(expand_tap13(r0, r1, r2, r3, u, -1), p, (i0 + 1.5f) * .5f - .5f, y, stretch);
      row[i0] += (v0 - row[i0]) * k;
      row[i0 + 1] += (v1 - row[i0 + 1]) * k;
    }
  }
  for (unsigned i = dst.w - 4; i < dst.w; i++)
    expand_slow(row + i, p, i, j, dst.w, dst.h, stretch, k);
}
static void expand(Raster dst,Raster p,float weight,float stretch,float hweight,float hmix) {
  V4 k=(V4){weight*.71f,weight*.71f,weight*.71f,hweight*hmix};
  bool exact = dst.w == 2 * p.w && dst.h == 2 * p.h && p.w >= 5 && p.h >= 5;
  ExpandJob job = {dst, p, k, stretch, exact};
  if ((uint64_t)dst.w * dst.h >= 16384u) bs_rows(dst.h, expand_row, &job);
  else for (unsigned j = 0; j < dst.h; j++) expand_row(&job, j);
}
bool bs_bloom(Raster *light,Raster src,const float *g,bool linear) {
  if (!light || !src.px || !src.w || !src.h || !g || src.w>(1u<<30) || src.h>(1u<<30)) return false;
  unsigned w0=src.w/2+(src.w&1), h0=src.h/2+(src.h&1);
  if (!w0 || !h0 || (size_t)w0>SIZE_MAX/sizeof(V4)/h0) return false;
  float rgb_depth=fminf(6.f,fmaxf(1.f,log2f(fmaxf(2.f,g[BS_CINEMA_SIGMA]))));
  float hs=isfinite(g[BS_CINEMA_HAL_SPREAD]) ? fminf(1.f,fmaxf(0.f,g[BS_CINEMA_HAL_SPREAD])) : 0.f;
  float hal_depth=hs>0.f ? fminf(6.f,fmaxf(1.f,log2f(fmaxf(2.f,g[BS_CINEMA_SIGMA]*(1.f+3.f*hs))))) : rgb_depth;
  float depth=fmaxf(rgb_depth,hal_depth);
  float stretch=fminf(6.f,fmaxf(0.f,g[BS_CINEMA_PYRAMID]-1.f));
  Raster stack[7]={{NULL,w0,h0}};
  int top=0;
  size_t total=0;
  while (top<depth && (stack[top].w>1 || stack[top].h>1)) {
    unsigned nw=stack[top].w/2+(stack[top].w&1), nh=stack[top].h/2+(stack[top].h&1);
    if ((size_t)nw>SIZE_MAX/sizeof(V4)/nh) return false;
    size_t n=(size_t)nw*nh;
    if (n>SIZE_MAX/sizeof(V4)-total) return false;
    stack[++top]=(Raster){NULL,nw,nh};
    total+=n;
  }
  V4 *root=malloc((size_t)w0*h0*sizeof(V4));
  if (!root) return false;
  V4 *slab=NULL;
  bool temp_slab=false;
  if (total) {
    if (total<=bloom_slab_cap) {
      slab=bloom_slab;
    } else if (total<=BLOOM_SLAB_CAP) {
      free(bloom_slab);
      bloom_slab=NULL;
      bloom_slab_cap=0;
      slab=malloc(total*sizeof(V4));
      if (slab) { bloom_slab=slab; bloom_slab_cap=total; }
    } else {
      slab=malloc(total*sizeof(V4));
      temp_slab=true;
    }
    if (!slab) { free(root); return false; }
  }
  stack[0].px=root;
  for (int i=1;i<=top;i++) {
    stack[i].px=slab;
    slab+=(size_t)stack[i].w*stack[i].h;
  }
  extract(stack[0],src,g,linear);
  for (int i=0;i<top;i++)
    reduce(stack[i+1],stack[i]);
  for (int i=top;i-->0;) {
    float rw=fminf(1.f,fmaxf(0.f,rgb_depth-i));
    float hw=hs>0.f ? fminf(1.f,fmaxf(0.f,hal_depth-i)) : rw;
    float hmix=hs>0.f ? (.94f+.035f*hs) : .94f;
    expand(stack[i],stack[i+1],rw,stretch,hw,hmix);
  }
  if (temp_slab) free(stack[1].px);
  *light=stack[0];
  return true;
}

// Radiometric Moffat-PSF pyramid (float32 separable B8 + exact cell overlap).
// Mirrors psf_encode / psf_reduce / psf_expand in src/mac/bloom_mac.m so the
// linear optical bench runs identically on Linux and Windows.
static_assert(sizeof(V4) == 4u * sizeof(float), "V4 must match packed RGBA float32");
enum { PSF_LEVELS = 9, PSF_PAR_PIXELS = 16384 };
static const float PSF_BINOMIAL[9] = { 1.f, 8.f, 28.f, 56.f, 70.f, 56.f, 28.f, 8.f, 1.f };
// Bounded below FLT_MAX / (256 * 16384) so no pyramid reduction can overflow to Inf.
static const float PSF_SAFE_MAX = 1.e30f;

static inline void psf_dispatch(unsigned w, unsigned h, RowFn fn, void *ctx) {
  if ((uint64_t)w * h >= (uint64_t)PSF_PAR_PIXELS) bs_rows(h, fn, ctx);
  else for (unsigned y = 0; y < h; ++y) fn(ctx, y);
}

static inline unsigned psf_reflect(int i, int n) {
  int a = i < 0 ? -1 - i : i;
  if (a >= 2 * n) a %= 2 * n;
  return (unsigned)(a < n ? a : 2 * n - 1 - a);
}

static inline V psf_rgb(V4 c) { return bs_finite_rgb(c.xyz); }
static inline V psf_pick(V4 c, bool safe) { return safe ? c.xyz : bs_finite_rgb(c.xyz); }

typedef struct { Raster dst, src; bool safe; } PsfJob;

static inline V4 psf_reduce_h_even_edge(const V4 *srow, int j, int n, bool safe) {
  static const float b9[5] = { 1.f, 9.f, 36.f, 84.f, 126.f };
  V v = rgb(0);
  for (int i = 0; i < 5; ++i) {
    V a = psf_pick(srow[psf_reflect(2 * j - 4 + i, n)], safe);
    V b = psf_pick(srow[psf_reflect(2 * j + 5 - i, n)], safe);
    v += b9[i] * (a + b);
  }
  v *= 1.f / 512.f;
  return (V4){ v.x, v.y, v.z, 1.f };
}

static void psf_reduce_h_row(void *ctx, unsigned y) {
  const PsfJob *job = ctx;
  const Raster dst = job->dst, src = job->src;
  const bool safe = job->safe;
  const int n = (int)src.w, m = (int)dst.w;
  const V4 *restrict srow = src.px + (size_t)y * src.w;
  V4 *restrict drow = dst.px + (size_t)y * dst.w;
  if ((n & 1) == 0) {
    if (safe && m >= 5) {
      drow[0] = psf_reduce_h_even_edge(srow, 0, n, true);
      drow[1] = psf_reduce_h_even_edge(srow, 1, n, true);
      for (int j = 2; j < m - 2; ++j) {
        const V4 *p = srow + (2 * j - 4);
        V v = (p[0].xyz + p[9].xyz);
        v += 9.f * (p[1].xyz + p[8].xyz);
        v += 36.f * (p[2].xyz + p[7].xyz);
        v += 84.f * (p[3].xyz + p[6].xyz);
        v += 126.f * (p[4].xyz + p[5].xyz);
        v *= 1.f / 512.f;
        drow[j] = (V4){ v.x, v.y, v.z, 1.f };
      }
      drow[m - 2] = psf_reduce_h_even_edge(srow, m - 2, n, true);
      drow[m - 1] = psf_reduce_h_even_edge(srow, m - 1, n, true);
    } else {
      for (int j = 0; j < m; ++j) drow[j] = psf_reduce_h_even_edge(srow, j, n, safe);
    }
  } else {
    const float inv = 1.f / (256.f * (float)n);
    for (int j = 0; j < m; ++j) {
      V v = rgb(0);
      V left = psf_pick(srow[psf_reflect(2 * j - 5, n)], safe);
      V mid = psf_pick(srow[psf_reflect(2 * j - 4, n)], safe);
      float w_left = (float)j, w_mid = (float)m, w_right = (float)(m - 1 - j);
      for (int i = 0; i < 9; ++i) {
        V right = psf_pick(srow[psf_reflect(2 * j - 3 + i, n)], safe);
        v += PSF_BINOMIAL[i] * (w_left * left + w_mid * mid + w_right * right);
        left = mid;
        mid = right;
      }
      v *= inv;
      drow[j] = (V4){ v.x, v.y, v.z, 1.f };
    }
  }
}

static void psf_reduce_h(Raster dst, Raster src, bool safe) {
  PsfJob job = { dst, src, safe };
  psf_dispatch(dst.w, src.h, psf_reduce_h_row, &job);
}

static void psf_reduce_v_row(void *ctx, unsigned uj) {
  const PsfJob *job = ctx;
  const Raster dst = job->dst, src = job->src;
  const bool safe = job->safe;
  const int n = (int)src.h, m = (int)dst.h, j = (int)uj;
  static const float b9[5] = { 1.f, 9.f, 36.f, 84.f, 126.f };
  V4 *restrict drow = dst.px + (size_t)uj * dst.w;
  if ((n & 1) == 0) {
    const V4 *ra[5], *rb[5];
    for (int i = 0; i < 5; ++i) {
      ra[i] = src.px + (size_t)psf_reflect(2 * j - 4 + i, n) * src.w;
      rb[i] = src.px + (size_t)psf_reflect(2 * j + 5 - i, n) * src.w;
    }
    if (safe) {
      for (unsigned x = 0; x < src.w; ++x) {
        V v = (ra[0][x].xyz + rb[0][x].xyz);
        v += 9.f * (ra[1][x].xyz + rb[1][x].xyz);
        v += 36.f * (ra[2][x].xyz + rb[2][x].xyz);
        v += 84.f * (ra[3][x].xyz + rb[3][x].xyz);
        v += 126.f * (ra[4][x].xyz + rb[4][x].xyz);
        v *= 1.f / 512.f;
        drow[x] = (V4){ v.x, v.y, v.z, 1.f };
      }
    } else {
      for (unsigned x = 0; x < src.w; ++x) {
        V v = rgb(0);
        for (int i = 0; i < 5; ++i) v += b9[i] * (psf_rgb(ra[i][x]) + psf_rgb(rb[i][x]));
        v *= 1.f / 512.f;
        drow[x] = (V4){ v.x, v.y, v.z, 1.f };
      }
    }
  } else {
    const float inv = 1.f / (256.f * (float)n);
    const float w_left = (float)j, w_mid = (float)m, w_right = (float)(m - 1 - j);
    const V4 *rows[11];
    for (int i = 0; i < 11; ++i)
      rows[i] = src.px + (size_t)psf_reflect(2 * j - 5 + i, n) * src.w;
    for (unsigned x = 0; x < src.w; ++x) {
      V v = rgb(0);
      V left = psf_pick(rows[0][x], safe);
      V mid = psf_pick(rows[1][x], safe);
      for (int i = 0; i < 9; ++i) {
        V right = psf_pick(rows[i + 2][x], safe);
        v += PSF_BINOMIAL[i] * (w_left * left + w_mid * mid + w_right * right);
        left = mid;
        mid = right;
      }
      v *= inv;
      drow[x] = (V4){ v.x, v.y, v.z, 1.f };
    }
  }
}

static void psf_reduce_v(Raster dst, Raster src, bool safe) {
  PsfJob job = { dst, src, safe };
  psf_dispatch(dst.w, dst.h, psf_reduce_v_row, &job);
}

static void psf_expand_v_row(void *ctx, unsigned uj) {
  const PsfJob *job = ctx;
  const Raster dst = job->dst, src = job->src;
  const bool safe = job->safe;
  const int n = (int)dst.h, m = (int)src.h, j = (int)uj;
  static const float be[5] = { 9.f, 84.f, 126.f, 36.f, 1.f };
  V4 *restrict drow = dst.px + (size_t)uj * dst.w;
  if ((n & 1) == 0) {
    const V4 *rows[5];
    int sgn = (j & 1) ? -1 : 1;
    for (int i = -2; i <= 2; ++i)
      rows[2 + i] = src.px + (size_t)psf_reflect(j / 2 + sgn * i, m) * src.w;
    if (safe) {
      for (unsigned x = 0; x < dst.w; ++x) {
        V v = 9.f * rows[0][x].xyz;
        v += 84.f * rows[1][x].xyz;
        v += 126.f * rows[2][x].xyz;
        v += 36.f * rows[3][x].xyz;
        v += rows[4][x].xyz;
        v *= 1.f / 256.f;
        drow[x] = (V4){ v.x, v.y, v.z, 1.f };
      }
    } else {
      for (unsigned x = 0; x < dst.w; ++x) {
        V v = rgb(0);
        for (int i = 0; i < 5; ++i) v += be[i] * psf_rgb(rows[i][x]);
        v *= 1.f / 256.f;
        drow[x] = (V4){ v.x, v.y, v.z, 1.f };
      }
    }
  } else {
    const V4 *r0[9], *r1[9];
    float frac[9];
    bool odd_q[9];
    for (int i = 0; i < 9; ++i) {
      unsigned q = psf_reflect(j - 4 + i, n);
      unsigned q0 = q / 2u;
      r0[i] = src.px + (size_t)q0 * src.w;
      odd_q[i] = (q & 1u) != 0u;
      r1[i] = odd_q[i] ? r0[i] + src.w : r0[i];
      frac[i] = (float)(q0 + 1u) / (float)m;
    }
    for (unsigned x = 0; x < dst.w; ++x) {
      V v = rgb(0);
      for (int i = 0; i < 9; ++i) {
        V t = r0[i][x].xyz;
        if (odd_q[i]) t = mix(t, r1[i][x].xyz, frac[i]);
        v += PSF_BINOMIAL[i] * t;
      }
      v *= 1.f / 256.f;
      drow[x] = (V4){ v.x, v.y, v.z, 1.f };
    }
  }
}

static void psf_expand_v(Raster dst, Raster src, bool safe) {
  PsfJob job = { dst, src, safe };
  psf_dispatch(dst.w, dst.h, psf_expand_v_row, &job);
}

typedef struct {
  Raster dst, src, detail;
  float mix_y, mix_z;
  bool safe;
} PsfExpandHJob;

static inline V4 psf_expand_h_blend(V v, V4 d, float mix_y, float mix_z, bool safe) {
  v *= 1.f / 256.f;
  if (mix_y < 1.f) v = mix(d.xyz, v, mix_y);
  if (mix_z > 0.f) v = mix(psf_pick(d, safe), v, mix_z);
  return (V4){ v.x, v.y, v.z, 1.f };
}

static inline V4 psf_expand_h_even_edge(const V4 *srow, V4 d, int j, int m,
                                        float mix_y, float mix_z, bool safe) {
  static const float be[5] = { 9.f, 84.f, 126.f, 36.f, 1.f };
  int sgn = (j & 1) ? -1 : 1;
  V v = rgb(0);
  for (int i = -2; i <= 2; ++i)
    v += be[2 + i] * psf_pick(srow[psf_reflect(j / 2 + sgn * i, m)], safe);
  return psf_expand_h_blend(v, d, mix_y, mix_z, safe);
}

static void psf_expand_h_row(void *ctx, unsigned y) {
  const PsfExpandHJob *job = ctx;
  const Raster dst = job->dst, src = job->src, detail = job->detail;
  const float mix_y = job->mix_y, mix_z = job->mix_z;
  const bool safe = job->safe;
  const int n = (int)dst.w, m = (int)src.w;
  const V4 *restrict srow = src.px + (size_t)y * src.w;
  const V4 *restrict det = detail.px + (size_t)y * detail.w;
  V4 *restrict drow = dst.px + (size_t)y * dst.w;
  if ((n & 1) == 0) {
    if (safe && m >= 5) {
      for (int j = 0; j < 4; ++j)
        drow[j] = psf_expand_h_even_edge(srow, det[j], j, m, mix_y, mix_z, true);
      for (int u = 2; u < m - 2; ++u) {
        V s0 = srow[u - 2].xyz, s1 = srow[u - 1].xyz, s2 = srow[u].xyz;
        V s3 = srow[u + 1].xyz, s4 = srow[u + 2].xyz;
        V v0 = 9.f * s0;
        v0 += 84.f * s1; v0 += 126.f * s2; v0 += 36.f * s3; v0 += s4;
        V v1 = 9.f * s4;
        v1 += 84.f * s3; v1 += 126.f * s2; v1 += 36.f * s1; v1 += s0;
        drow[2 * u] = psf_expand_h_blend(v0, det[2 * u], mix_y, mix_z, true);
        drow[2 * u + 1] = psf_expand_h_blend(v1, det[2 * u + 1], mix_y, mix_z, true);
      }
      for (int j = n - 4; j < n; ++j)
        drow[j] = psf_expand_h_even_edge(srow, det[j], j, m, mix_y, mix_z, true);
    } else {
      for (int j = 0; j < n; ++j)
        drow[j] = psf_expand_h_even_edge(srow, det[j], j, m, mix_y, mix_z, safe);
    }
  } else {
    for (int j = 0; j < n; ++j) {
      V v = rgb(0);
      for (int i = 0; i < 9; ++i) {
        unsigned q = psf_reflect(j - 4 + i, n);
        unsigned q0 = q / 2u;
        V t = srow[q0].xyz;
        if (q & 1u) t = mix(t, srow[q0 + 1u].xyz, (float)(q0 + 1u) / (float)m);
        v += PSF_BINOMIAL[i] * t;
      }
      drow[j] = psf_expand_h_blend(v, det[j], mix_y, mix_z, safe);
    }
  }
}

static void psf_expand_h(Raster dst, Raster src, Raster detail,
                         float mix_y, float mix_z, bool safe) {
  PsfExpandHJob job = { dst, src, detail, mix_y, mix_z, safe };
  psf_dispatch(dst.w, dst.h, psf_expand_h_row, &job);
}

typedef struct {
  V4 *dst;
  const float *src;
  uint8_t *row_bad;
  unsigned w;
} PsfLoadJob;

static void psf_load_row(void *ctx, unsigned y) {
  const PsfLoadJob *j = ctx;
  const size_t off = (size_t)y * j->w;
  const float *restrict s = j->src + 4u * off;
  V4 *restrict d = j->dst + off;
  uint8_t bad = 0u;
  for (unsigned x = 0; x < j->w; ++x) {
    float r = s[4u * x], g = s[4u * x + 1u], b = s[4u * x + 2u], a = s[4u * x + 3u];
    r = isfinite(r) ? r : 0.f;
    g = isfinite(g) ? g : 0.f;
    b = isfinite(b) ? b : 0.f;
    if (fabsf(r) > PSF_SAFE_MAX || fabsf(g) > PSF_SAFE_MAX || fabsf(b) > PSF_SAFE_MAX)
      bad = 1u;
    d[x] = (V4){ r, g, b, a };
  }
  j->row_bad[y] = bad;
}

#include "print_optics.h"

uint64_t bloodshot_optics_linear(float *rgba, uint64_t len, uint32_t w, uint32_t h,
                                 const float *params, uint64_t count) {
  if (!rgba || !w || !h || w > 16384u || h > 16384u || len != (uint64_t)w * h * 4u ||
      !params || (count != (uint64_t)BS_CINEMA_SLOTS && count != (uint64_t)BS_PRINT_SLOTS))
    return 0u;
  if (count == (uint64_t)BS_PRINT_SLOTS) {
    if (!(print_clamp_pos(params[BS_PRINT_CA], BS_CINEMA_CA_DEVICE_MAX) > 0.f ||
          print_clamp_pos(params[BS_PRINT_HALATION], BS_CINEMA_HALATION_MAX) > 0.f ||
          print_clamp_pos(params[BS_PRINT_DIFFRACTION], BS_CINEMA_STAR_MAX) > 0.f))
      return 1u;
    size_t n = (size_t)w * (size_t)h;
    V4 *src_buf = malloc(n * sizeof(V4));
    if (!src_buf) return 0u;
    memcpy(src_buf, rgba, n * sizeof(V4));
    Raster out = {0};
    bool ok = bs_print_linear(&out, (Raster){ src_buf, w, h }, params);
    free(src_buf);
    if (!ok) return 0u;
    if (out.px) {
      memcpy(rgba, out.px, n * sizeof(V4));
      free(out.px);
    }
    return 1u;
  }
  if (!(params[BS_CINEMA_OPTICAL_ENABLED] > 0.5f) ||
      !(params[BS_CINEMA_OPTICAL_VEILING] > 0.0f && params[BS_CINEMA_OPTICAL_VEILING] <= 1.0f) ||
      !(params[BS_CINEMA_OPTICAL_WING_POWER] >= BS_CINEMA_OPTICAL_WING_MIN &&
        params[BS_CINEMA_OPTICAL_WING_POWER] <= BS_CINEMA_OPTICAL_WING_MAX) ||
      !(params[BS_CINEMA_OPTICAL_CORE_WEIGHT] >= 0.0f && params[BS_CINEMA_OPTICAL_CORE_WEIGHT] <= 1.0f))
    return 0u;
  if (w == 1u && h == 1u) return 1u;

  float fraction = params[BS_CINEMA_OPTICAL_VEILING];
  float beta = params[BS_CINEMA_OPTICAL_WING_POWER];
  float core = params[BS_CINEMA_OPTICAL_CORE_WEIGHT];
  double alpha = 4.0 * (double)h / 1080.0;

  Raster low[PSF_LEVELS] = {0};
  unsigned lw_of[PSF_LEVELS] = {0}, lh_of[PSF_LEVELS] = {0};
  double mass[PSF_LEVELS] = {0}, total = 0.0;
  unsigned lw = w, lh = h, n = 0;
  size_t low_n = 0;
  while (n < PSF_LEVELS && (lw > 1u || lh > 1u)) {
    unsigned nw = (lw + 1u) / 2u, nh = (lh + 1u) / 2u;
    lw_of[n] = lw;
    lh_of[n] = lh;
    low[n] = (Raster){ NULL, nw, nh };
    low_n += (size_t)nw * (size_t)nh;
    lw = nw;
    lh = nh;
    double v = 1.5 * (double)((1u << (2u * (n + 1u))) - 1u);
    double a = alpha * alpha / (2.0 * v);
    mass[n] = pow(a, (double)beta - 1.0) * exp(-a);
    total += mass[n++];
    if (core == 1.f) break;
  }
  if (!n) return 1u;

  // Single arena: psf_expand_v finishes reading t into temp_buf before
  // psf_expand_h writes up_buf, so one upsample buffer suffices.
  size_t src_n = (size_t)w * (size_t)h;
  size_t temp_n = (size_t)((w + 1u) / 2u) * (size_t)h;
  size_t max_v4 = SIZE_MAX / sizeof(V4);
  if (src_n > max_v4 / 2u || temp_n > max_v4 - 2u * src_n ||
      low_n > max_v4 - 2u * src_n - temp_n)
    return 0u;
  V4 *arena = malloc((2u * src_n + temp_n + low_n) * sizeof(V4));
  if (!arena) return 0u;
  V4 *src_buf = arena;
  V4 *up_buf = src_buf + src_n;
  V4 *temp_buf = up_buf + src_n;
  V4 *cursor = temp_buf + temp_n;
  for (unsigned i = 0; i < n; ++i) {
    low[i].px = cursor;
    cursor += (size_t)low[i].w * (size_t)low[i].h;
  }

  uint8_t row_bad[16384];
  PsfLoadJob load_job = { src_buf, rgba, row_bad, w };
  psf_dispatch(w, h, psf_load_row, &load_job);
  bool safe = true;
  for (unsigned y = 0; y < h; ++y) {
    if (row_bad[y]) { safe = false; break; }
  }

  Raster src = { src_buf, w, h };
  Raster t = src;
  for (unsigned i = 0; i < n; ++i) {
    Raster tmp = { temp_buf, low[i].w, t.h };
    psf_reduce_h(tmp, t, safe);
    psf_reduce_v(low[i], tmp, safe);
    t = low[i];
  }

  for (unsigned i = 0; i < n; ++i) mass[i] *= (1.0 - (double)core) / total;
  mass[0] += (double)core;
  double tail = mass[n - 1];
  while (n) {
    --n;
    Raster detail = n ? low[n - 1] : src;
    double sum = n ? tail + mass[n - 1] : tail;
    float mix_y = (float)(tail / sum);
    float mix_z = n ? 0.f : fraction;
    Raster tmp = { temp_buf, low[n].w, lh_of[n] };
    Raster up = { up_buf, lw_of[n], lh_of[n] };
    psf_expand_v(tmp, t, safe);
    psf_expand_h(up, tmp, detail, mix_y, mix_z, safe);
    t = up;
    tail = sum;
  }

  memcpy(rgba, t.px, src_n * sizeof(V4));
  free(arena);
  return 1u;
}
