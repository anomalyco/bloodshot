// The UI is a second, display-linear exposure. Do not put lettering through
// the plate's lens or the display transform. The wgpu shutter owns the OVER.
#include "negative.h"
#include "../gpu/color_transfer_abi.h"
#include "trace/print.h"
#include "trace/sampling.h"
#include "rows.h"

typedef struct {
  Raster src,dst,light,tail;
  Stop aperture;
  const float *g;
  float falloff,contrast;
  uint32_t seed;
} Print;

static uint32_t neg_hash(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
static float neg_seed_tri(uint32_t seed, uint32_t a, uint32_t b) {
  float fa = (neg_hash(seed ^ a) >> 8) * (1.f / 16777216.f);
  float fb = (neg_hash(seed ^ b) >> 8) * (1.f / 16777216.f);
  return fa + fb - 1.f;
}
static float neg_clamp(float v, float lo_v, float hi_v) {
  return !isfinite(v) ? lo_v : (v < lo_v ? lo_v : (v > hi_v ? hi_v : v));
}
static float neg_clamp_s(float v, float lo_v, float hi_v) {
  return !isfinite(v) ? 0.f : (v < lo_v ? lo_v : (v > hi_v ? hi_v : v));
}
static V neg_mtf_soften(Raster p, float sx, float sy, V centre, float sigma) {
  float step = fmaxf(1.f, sigma * .85f);
  float w1 = expf(-.5f * (step * step) / (sigma * sigma));
  if (w1 < 1e-5f) return centre;
  float w2 = w1 * w1;
  V acc = centre + (bs_finite_rgb(field(p, sx + step, sy).xyz) + bs_finite_rgb(field(p, sx - step, sy).xyz)
                  + bs_finite_rgb(field(p, sx, sy + step).xyz) + bs_finite_rgb(field(p, sx, sy - step).xyz)) * w1;
  float wsum = 1.f + 4.f * w1;
  if (w2 >= 1e-5f) {
    acc += (bs_finite_rgb(field(p, sx + step, sy + step).xyz) + bs_finite_rgb(field(p, sx + step, sy - step).xyz)
          + bs_finite_rgb(field(p, sx - step, sy + step).xyz) + bs_finite_rgb(field(p, sx - step, sy - step).xyz)) * w2;
    wsum += 4.f * w2;
  }
  if (sigma > 1.8f) {
    float t = fminf(1.f, (sigma - 1.8f) * 1.25f);
    float w3 = (w2 * w2) * (t * t * (3.f - 2.f * t));
    float s2 = 2.f * step;
    acc += (bs_finite_rgb(field(p, sx + s2, sy).xyz) + bs_finite_rgb(field(p, sx - s2, sy).xyz)
          + bs_finite_rgb(field(p, sx, sy + s2).xyz) + bs_finite_rgb(field(p, sx, sy - s2).xyz)) * w3;
    wsum += 4.f * w3;
  }
  return acc / wsum;
}
static V neg_subtractive_dye(V exposed, float amount) {
  V ep = vmax(exposed, rgb(0.f));
  float mx = peak(ep), mn = lo(ep.x, lo(ep.y, ep.z));
  float chroma = mx > 1e-5f ? (mx - mn) / mx : 0.f;
  float hi_keep = 1.f / (1.f + fmaxf(mx - 1.5f, 0.f) * .25f);
  float density = fmaxf(1.f - amount * chroma * chroma * hi_keep * .72f, .35f);
  return exposed * density;
}
static V neg_print_chemistry(V neg, float pw, float tl, float tw) {
  V c = neg;
  if (pw != 0.f) {
    float y = lum(c);
    float hw = smooth(.02f, .38f, y) * (1.f - .25f * smooth(.82f, 1.f, y));
    V gain = pw > 0.f ? v3(1.f + .14f * pw, 1.f + .03f * pw, 1.f - .17f * pw)
                      : v3(1.f + .14f * pw, 1.f - .025f * pw, 1.f - .13f * pw);
    c = clip(c * mix(rgb(1.f), gain, hw));
  }
  if (tl > 0.f) {
    float y = lum(c);
    float lift_lin = bs_srgb_to_lin(tl);
    float toe = expf(-y * 16.f);
    V tint = tw >= 0.f ? v3(1.f + .28f * tw, 1.f + .14f * tw, fmaxf(1.f - .42f * tw, .25f))
                       : v3(fmaxf(1.f + .36f * tw, .25f), 1.f - .10f * tw, 1.f - .34f * tw);
    c = clip(c * mix(rgb(1.f), tint, toe * .45f) + tint * (lift_lin * toe));
  }
  return c;
}
static V neg_apply_sat(V c, float sat_k) {
  V s = clip(c);
  float y = lum(s);
  V d = s - rgb(y);
  float k = sat_k;
  if (k > 1.f) {
    float mx = peak(d), mn = lo(d.x, lo(d.y, d.z));
    if (mx > 1.e-6f) k = fminf(k, (1.f - y) / mx);
    if (mn < -1.e-6f) k = fminf(k, -y / mn);
    if (k < 1.f) k = 1.f;
  }
  return clip(rgb(y) + d * k);
}

static float agx_ocio_hue(V c) {
  float mx = peak(c), mn = lo(c.x, lo(c.y, c.z)), d = mx - mn;
  if (d <= 0.f) return 0.f;
  float h = (mx == c.x) ? (c.y - c.z) / d : (mx == c.y) ? (c.z - c.x) / d + 2.f : (c.x - c.y) / d + 4.f;
  h *= 1.f / 6.f;
  return h < 0.f ? h + 1.f : h;
}
static float agx_ocio_curve(float x) {
  const float xp = (float)BS_AGX_OCIO_CURVE_XP, yp = (float)BS_AGX_OCIO_CURVE_YP;
  float s = x < xp ? (float)BS_AGX_OCIO_CURVE_SLOPE_LO : (float)BS_AGX_OCIO_CURVE_SLOPE_HI;
  float t = fmaxf((float)BS_AGX_OCIO_CURVE_SLOPE * (x - xp) / s, 0.f);
  return s * (t / powf(1.f + t * sqrtf(t), 2.f / 3.f)) + yp;
}
// Mirrors hdr_film.metal.inc:agx_ocio (Blender 5.2 OCIO AgX Base Rec.1886).
static V agx_ocio(V scene, float slope) {
  V p = vmax(scene, rgb(0.f));
  V c = p.x * v3((float)BS_AGX_OCIO_INSET_C0_R, (float)BS_AGX_OCIO_INSET_C0_G, (float)BS_AGX_OCIO_INSET_C0_B)
      + p.y * v3((float)BS_AGX_OCIO_INSET_C1_R, (float)BS_AGX_OCIO_INSET_C1_G, (float)BS_AGX_OCIO_INSET_C1_B)
      + p.z * v3((float)BS_AGX_OCIO_INSET_C2_R, (float)BS_AGX_OCIO_INSET_C2_G, (float)BS_AGX_OCIO_INSET_C2_B);
  float pre_h = agx_ocio_hue(c);
  V lv = vmax(c, rgb((float)BS_AGX_OCIO_LOG2_FLOOR));
  const float range = (float)BS_AGX_LOG2_RANGE;
  V l = (v3(log2f(lv.x), log2f(lv.y), log2f(lv.z)) + (float)BS_AGX_OCIO_LOG2_OFFSET) * (1.f / range);
  if (slope != 1.f) {
    const float pivot = (float)BS_AGX_LOG2_PIVOT_NUM / range;
    l = (l - pivot) * slope + pivot;
  }
  l = vmax(rgb(-(float)BS_AGX_OCIO_LOG2_CLAMP), vmin(rgb((float)BS_AGX_OCIO_LOG2_CLAMP), l));
  V sg = vmax(v3(agx_ocio_curve(l.x), agx_ocio_curve(l.y), agx_ocio_curve(l.z)), rgb(0.f));
  V y = pow3(sg, (float)BS_AGX_OCIO_GAMMA);
  float mx = peak(y), mn = lo(y.x, lo(y.y, y.z)), d = mx - mn;
  if (d > 1e-12f && mx > 0.f) {
    float post_h = agx_ocio_hue(y);
    float dh = post_h - pre_h;
    if (dh > 0.5f) post_h -= 1.f;
    else if (dh < -0.5f) post_h += 1.f;
    float hf = pre_h + (float)BS_AGX_OCIO_HUE_KEEP * (post_h - pre_h);
    float h = (hf - floorf(hf)) * 6.f;
    float rr = sat(fabsf(fmodf(h, 6.f) - 3.f) - 1.f);
    float gg = sat(fabsf(fmodf(h + 4.f, 6.f) - 3.f) - 1.f);
    float bb = sat(fabsf(fmodf(h + 2.f, 6.f) - 3.f) - 1.f);
    y = rgb(mn) + v3(rr, gg, bb) * d;
  }
  y = y.x * v3((float)BS_AGX_OCIO_OUTSET_C0_R, (float)BS_AGX_OCIO_OUTSET_C0_G, (float)BS_AGX_OCIO_OUTSET_C0_B)
    + y.y * v3((float)BS_AGX_OCIO_OUTSET_C1_R, (float)BS_AGX_OCIO_OUTSET_C1_G, (float)BS_AGX_OCIO_OUTSET_C1_B)
    + y.z * v3((float)BS_AGX_OCIO_OUTSET_C2_R, (float)BS_AGX_OCIO_OUTSET_C2_G, (float)BS_AGX_OCIO_OUTSET_C2_B);
  float y_mn = lo(y.x, lo(y.y, y.z));
  if (y_mn < 0.f) {
    const V lum_w = v3((float)BS_AGX_OCIO_LUM_R, (float)BS_AGX_OCIO_LUM_G, (float)BS_AGX_OCIO_LUM_B);
    float Y = dot(y, lum_w);
    Y = lerp(2.f * Y - y_mn, Y, Y > 0.f ? sat(powf(Y, (float)BS_AGX_OCIO_GUARD_POWER)) : 0.f);
    V yo = y - rgb(y_mn);
    float Yn = dot(yo, lum_w);
    Yn = lerp(2.f * Yn, Yn, Yn > 0.f ? sat(powf(Yn, (float)BS_AGX_OCIO_GUARD_POWER)) : 0.f);
    y = yo * (Yn > Y ? Y / fmaxf(Yn, 1e-12f) : 1.f);
  }
  return clip(y);
}
static V release_print(V view) {
  float y=lum(view);
  V c=(y+(view-y)*(1.04f+.10f*(1-y)))*(.86f+.18f*smooth(.024f,.405f,y));
  c*=mix(rgb(1),v3(1.05f,.78f,.86f),sat(2.7f*(c.x-hi(c.y,c.z))));
  float toe=expf(-y*13);
  c*=mix(rgb(1),v3(.83f,.965f,1.12f),toe);
  c+=v3(.00118f,.00171f,.00370f)*toe;
  return clip(c)*mix(rgb(1),v3(1,.976f,.903f),smooth(.47f,.995f,y));
}

// Two normalized Gaussian scales at quarter resolution. The halo's
// incremental variance is 3 sigma², bringing the tail to twice the radius.
typedef struct {
  const V4 *src;
  V4 *dst;
  int w, h, r;
  const float *k;
} GaussJob;
static void gauss_h(void *ctx, unsigned y) {
  const GaussJob *g = ctx;
  const int w = g->w, r = g->r;
  const float *k = g->k;
  const V4 *restrict sr = g->src + (size_t)y * w;
  V4 *restrict dr = g->dst + (size_t)y * w;
  const int x_lo = r < w ? r : w;
  const int x_hi = w - r > x_lo ? w - r : x_lo;
  for (int x = 0; x < x_lo; x++) {
    V4 c = k[0] * sr[x];
    for (int j = 1; j <= r; j++) {
      int a = x + j < w ? x + j : w - 1;
      int b = x - j >= 0 ? x - j : 0;
      c += k[j] * (sr[a] + sr[b]);
    }
    dr[x] = c;
  }
  for (int x = x_lo; x < x_hi; x++) {
    V4 c = k[0] * sr[x];
    for (int j = 1; j <= r; j++)
      c += k[j] * (sr[x + j] + sr[x - j]);
    dr[x] = c;
  }
  for (int x = x_hi; x < w; x++) {
    V4 c = k[0] * sr[x];
    for (int j = 1; j <= r; j++) {
      int a = x + j < w ? x + j : w - 1;
      int b = x - j >= 0 ? x - j : 0;
      c += k[j] * (sr[a] + sr[b]);
    }
    dr[x] = c;
  }
}
static void gauss_v(void *ctx, unsigned y) {
  const GaussJob *g = ctx;
  const int w = g->w, h = g->h, r = g->r, yi = (int)y;
  const float *k = g->k;
  const V4 *restrict mid = g->src + (size_t)y * w;
  V4 *restrict dr = g->dst + (size_t)y * w;
  const float k0 = k[0];
  int j = 1;
  for (; j + 3 <= r; j += 4) {
    const V4 *a0 = g->src + (size_t)(yi + j < h ? yi + j : h - 1) * w;
    const V4 *b0 = g->src + (size_t)(yi - j >= 0 ? yi - j : 0) * w;
    const V4 *a1 = g->src + (size_t)(yi + j + 1 < h ? yi + j + 1 : h - 1) * w;
    const V4 *b1 = g->src + (size_t)(yi - j - 1 >= 0 ? yi - j - 1 : 0) * w;
    const V4 *a2 = g->src + (size_t)(yi + j + 2 < h ? yi + j + 2 : h - 1) * w;
    const V4 *b2 = g->src + (size_t)(yi - j - 2 >= 0 ? yi - j - 2 : 0) * w;
    const V4 *a3 = g->src + (size_t)(yi + j + 3 < h ? yi + j + 3 : h - 1) * w;
    const V4 *b3 = g->src + (size_t)(yi - j - 3 >= 0 ? yi - j - 3 : 0) * w;
    float w0 = k[j], w1 = k[j + 1], w2 = k[j + 2], w3 = k[j + 3];
    if (j == 1) {
      for (int x = 0; x < w; x++) {
        V4 c = k0 * mid[x];
        c += w0 * (a0[x] + b0[x]); c += w1 * (a1[x] + b1[x]);
        c += w2 * (a2[x] + b2[x]); c += w3 * (a3[x] + b3[x]);
        dr[x] = c;
      }
    } else {
      for (int x = 0; x < w; x++) {
        V4 c = dr[x];
        c += w0 * (a0[x] + b0[x]); c += w1 * (a1[x] + b1[x]);
        c += w2 * (a2[x] + b2[x]); c += w3 * (a3[x] + b3[x]);
        dr[x] = c;
      }
    }
  }
  if (j == 1)
    for (int x = 0; x < w; x++)
      dr[x] = k0 * mid[x];
  for (; j <= r; j++) {
    const V4 *ra = g->src + (size_t)(yi + j < h ? yi + j : h - 1) * w;
    const V4 *rb = g->src + (size_t)(yi - j >= 0 ? yi - j : 0) * w;
    float wj = k[j];
    for (int x = 0; x < w; x++)
      dr[x] += wj * (ra[x] + rb[x]);
  }
}
static void gaussian(Raster p,V4 *tmp,float sigma) {
  if (!(sigma>0) || !isfinite(sigma) || !p.px || !p.w || !p.h) return;
  float k[334],total=0;
  int r=(int)ceilf(fminf(333.f,3.f*sigma));
  if (r<0) r=0;
  if (r>333) r=333;
  for (int j=0;j<=r;j++) {
    k[j]=expf(-.5f*sq(j/sigma)); total+=k[j]*(j ? 2 : 1);
  }
  for (int j=0;j<=r;j++)
    k[j]/=total;
  bool par = (uint64_t)p.w * p.h >= 32768u && r >= 4;
  GaussJob jh = {p.px, tmp, (int)p.w, (int)p.h, r, k};
  if (par) bs_rows(p.h, gauss_h, &jh);
  else for (unsigned y = 0; y < p.h; y++)
    gauss_h(&jh, y);
  GaussJob jv = {tmp, p.px, (int)p.w, (int)p.h, r, k};
  if (par) bs_rows(p.h, gauss_v, &jv);
  else for (unsigned y = 0; y < p.h; y++)
    gauss_v(&jv, y);
}
static bool glow(Print *f) {
  Raster src=f->src;
  const float *g=f->g;
  if (g[BS_CINEMA_PYRAMID]>=1) return bs_bloom(&f->light,src,g,true);
  unsigned w=src.w/4+(src.w%4!=0),h=src.h/4+(src.h%4!=0);
  if (!w || !h || (size_t)w>SIZE_MAX/(3*sizeof(V4))/h) return false;
  size_t n=(size_t)w*h;
  V4 *data=calloc(3*n,sizeof(V4));
  if (!data) return false;
  f->light=(Raster){data,w,h};
  f->tail=(Raster){data+n,w,h};
  float g0=isfinite(g[BS_CINEMA_THRESHOLD]) ? g[BS_CINEMA_THRESHOLD] : (g[BS_CINEMA_THRESHOLD]>0 ? FLT_MAX : 0.f);
  bool hdr=g0>1;
  float th=hdr ? g0 : bs_srgb_to_lin(fminf(1.f,fmaxf(0.f,g0)));
  float k=fmaxf(.0001f,th*(hdr ? .08f : .5f));
  if (hdr) th+=k;
  bool valid_th=isfinite(th) && isfinite(k) && isfinite(4*k);
  bool sep_hal=isfinite(g[BS_CINEMA_HAL_THRESHOLD]) && g[BS_CINEMA_HAL_THRESHOLD]>0.f;
  float hth=0.f,hk=0.f;
  if (sep_hal) bs_halation_knee(g[BS_CINEMA_HAL_THRESHOLD],true,&hth,&hk);
  for (unsigned j=0;j<h;j++)
    for (unsigned i=0;i<w;i++) {
    V a=rgb(0),ha=rgb(0);
    if (valid_th) for (int t=0;t<4;t++) {
      V c=bs_finite_rgb(field(src,4*i+.5f+2*(t&1),4*j+.5f+(t&2)).xyz);
      float m=peak(c),inv=1.f/fmaxf(1.e-5f,m);
      float soft=fminf(2*k,fmaxf(0.f,m-th+k));
      float excess=fmaxf(soft*(soft/(4*k+1.e-5f)),m-th);
      V term=c*(excess*inv*.25f);
      if (finite3(term)) a+=term;
      if (sep_hal) {
        float hs=fminf(2*hk,fmaxf(0.f,m-hth+hk));
        float he=fmaxf(hs*(hs/(4*hk+1.e-5f)),m-hth);
        V hterm=c*(he*inv*.25f);
        if (finite3(hterm)) ha+=hterm;
      }
    }
    data[(size_t)j*w+i]=(V4){a.x,a.y,a.z,sep_hal ? dot(ha,v3(.55f,.35f,.1f)) : 1.f};
  }
  float sigma=fminf(64.f,fmaxf(.8f,g[BS_CINEMA_SIGMA]*.25f));
  gaussian(f->light,data+2*n,sigma);
  memcpy(data+n,data,n*sizeof(V4));
  float hs=neg_clamp(g[BS_CINEMA_HAL_SPREAD],0.f,1.f);
  float tsigma=hs>0.f ? fminf(sigma*1.7320508f*(1.f+hs),128.f) : sigma*1.7320508f;
  gaussian(f->tail,data+2*n,tsigma);
  return true;
}
static void develop(void *ptr,unsigned y) {
  Print *f=ptr;
  Raster p=f->src;
  const float *g=f->g;
  float aspect=(float)p.w/p.h,stock=fminf(1.f,fmaxf(0.f,g[BS_CINEMA_STOCK]));
  float wscale=(float)p.w/1920.f;
  float mtf=neg_clamp(g[BS_CINEMA_MTF_SOFT],0.f,BS_CINEMA_MTF_SOFT_MAX),
      csoft=neg_clamp(g[BS_CINEMA_CORNER_SOFT],0.f,BS_CINEMA_CORNER_SOFT_MAX);
  float k1=neg_clamp_s(g[BS_CINEMA_DISTORT_K1],-BS_CINEMA_DISTORT_K1_MAX,BS_CINEMA_DISTORT_K1_MAX),
      tl=neg_clamp(g[BS_CINEMA_TOE_LIFT],0.f,BS_CINEMA_TOE_LIFT_MAX),tw=neg_clamp_s(g[BS_CINEMA_TOE_WARMTH],-1.f,1.f);
  float ssat=neg_clamp(g[BS_CINEMA_SUB_SAT],0.f,BS_CINEMA_SUB_SAT_MAX),pw=neg_clamp_s(g[BS_CINEMA_PRINT_WARMTH],-1.f,1.f),
      hs=neg_clamp(g[BS_CINEMA_HAL_SPREAD],0.f,1.f);
  float wamp=(f->seed!=0u) ? neg_clamp(g[BS_CINEMA_GATE_WEAVE],0.f,BS_CINEMA_GATE_WEAVE_MAX)*wscale : 0.f;
  float wx=wamp>0.f ? neg_seed_tri(f->seed,0xA511E9B3u,0x63D83595u)*wamp : 0.f;
  float wy=wamp>0.f ? neg_seed_tri(f->seed,0xD1B54A35u,0x94D049BBu)*wamp : 0.f;
  float flk=neg_clamp(g[BS_CINEMA_FLICKER],0.f,BS_CINEMA_FLICKER_MAX);
  float fg=(flk>0.f && f->seed!=0u) ? fmaxf(1.f+neg_seed_tri(f->seed,0x3C6EF372u,0xBB67AE85u)*flk,.5f) : 1.f;
  bool custom_hal=isfinite(g[BS_CINEMA_HAL_TINT_R]) && g[BS_CINEMA_HAL_TINT_R]>=0.f;
  V hal_tint=custom_hal
      ? v3(neg_clamp(g[BS_CINEMA_HAL_TINT_R],0.f,BS_CINEMA_HAL_TINT_MAX),
           neg_clamp(g[BS_CINEMA_HAL_TINT_G],0.f,BS_CINEMA_HAL_TINT_MAX),
           neg_clamp(g[BS_CINEMA_HAL_TINT_B],0.f,BS_CINEMA_HAL_TINT_MAX))
      : rgb(0.f);
  float sat_k=isfinite(g[BS_CINEMA_SATURATION])
      ? neg_clamp(g[BS_CINEMA_SATURATION],0.f,BS_CINEMA_SATURATION_MAX) : 1.f;
  for (unsigned x=0;x<p.w;x++) {
    float u=(x+.5f)/p.w,v=(y+.5f)/p.h,dx=(u-.5f)*aspect,dy=v-.5f;
    float r2=(dx*dx+dy*dy)*4/(1+aspect*aspect);
    float su=u,sv=v;
    bool warped=false;
    if (k1!=0.f) {
      float overscan=k1<0.f ? 1.f/(1.f-k1) : 1.f;
      float sc=(1.f-k1*r2)*overscan;
      su=.5f+(u-.5f)*sc;
      sv=.5f+(v-.5f)*sc;
      warped=true;
    }
    if (wamp>0.f) {
      su+=wx/p.w;
      sv+=wy/p.h;
      warped=true;
    }
    float sx=warped ? (su*p.w-.5f) : (float)x;
    float sy=warped ? (sv*p.h-.5f) : (float)y;
    size_t i=(size_t)y*p.w+x;
    V centre=warped ? bs_finite_rgb(field(p,sx,sy).xyz) : p.px[i].xyz,c=centre;
    if (g[BS_CINEMA_DIFFUSION]>0) {
      float d=lo(.76f,.51f*p.h/1080);
      V h=field(p,sx-d,sy-d).xyz+field(p,sx-d,sy+d).xyz+field(p,sx+d,sy-d).xyz+field(p,sx+d,sy+d).xyz;
      c=mix(c,h*.25f,fminf(1.f,g[BS_CINEMA_DIFFUSION]));
    }
    if (mtf>0.f || csoft>0.f) {
      float sig=(mtf+csoft*r2)*wscale;
      if (sig>.01f) c=neg_mtf_soften(p,sx,sy,c,sig);
    }
    if (g[BS_CINEMA_CA]>0) {
      float k=fminf(BS_CINEMA_CA_DEVICE_MAX,g[BS_CINEMA_CA])/fmaxf(1.e-6f,hypotf(dx,dy));
      float tangent=smooth(.88f,1,sqrtf(r2));
      float a=k*lerp(dx*r2,-dy*tangent,stock),b=k*lerp(dy*r2,dx*tangent,stock);
      if (isfinite(a) && isfinite(b)) {
        c.x=fmaxf(0,c.x+field(p,sx-a,sy-b).x-centre.x);
        c.z=fmaxf(0,c.z+field(p,sx+a,sy+b).z-centre.z);
      }
    }
    if (g[BS_CINEMA_AMB_STRENGTH]>0) {
      float d=(sq((u-g[BS_CINEMA_AMB_U])*aspect)+sq(v-g[BS_CINEMA_AMB_V]))/
          sq(fminf(BS_CINEMA_AMB_RADIUS_MAX,fmaxf(BS_CINEMA_AMB_RADIUS_MIN,g[BS_CINEMA_AMB_RADIUS])));
      c+=load3(g+BS_CINEMA_AMB_R)*g[BS_CINEMA_AMB_STRENGTH]*expf(-d)*(1-clip(c));
    }
    bool sep_hal=isfinite(g[BS_CINEMA_HAL_THRESHOLD]) && g[BS_CINEMA_HAL_THRESHOLD]>0.f;
    if (f->tail.px) {
      float a=(sx+.5f)*.25f-.5f,b=(sy+.5f)*.25f-.5f;
      V4 tail4=field(f->tail,a,b);
      V tail=tail4.xyz;
      c+=mix(field(f->light,a,b).xyz,tail,.45f)*g[BS_CINEMA_BLOOM];
      float hstain=sep_hal ? tail4.w : dot(tail,v3(.55f,.35f,.1f));
      c+=(custom_hal ? hal_tint : v3(1,.26f,.08f))*(hstain*g[BS_CINEMA_HALATION]);
    } else if (f->light.px) {
      V4 a=field(f->light,(sx+.5f)*.5f-.5f,(sy+.5f)*.5f-.5f);
      V red=custom_hal ? hal_tint : mix(v3(1,.095f,.035f),v3(1,.025f,.009f),stock);
      if (!custom_hal && hs>0.f) red=mix(red,v3(1.f,.14f,.028f),hs*.55f);
      float stain=sep_hal ? a.w : lerp(a.w,a.x,.7f*stock);
      c+=a.xyz*g[BS_CINEMA_BLOOM]+red*(g[BS_CINEMA_HALATION]*stain);
    }
    if (f->aperture.spread.px) c+=bs_diffraction(&f->aperture,su,sv,g);
    V exposed=c/sq(1+f->falloff*r2);
    if (fg!=1.f) exposed*=fg;
    if (ssat>0.f) exposed=neg_subtractive_dye(exposed,ssat);
    V view=g[BS_CINEMA_AGX_OCIO]>0.5f ? agx_ocio(exposed,f->contrast) : agx(exposed,f->contrast);
    if (stock>0) view=mix(view,release_print(view),stock);
    if (pw!=0.f || tl>0.f) view=neg_print_chemistry(view,pw,tl,tw);
    if (sat_k!=1.f) view=neg_apply_sat(view,sat_k);
    f->dst.px[i]=(V4){view.x,view.y,view.z,1};
  }
}
// The last ink consumer has now read sample. Reuse it for display light;
// leave the full shutter integral untouched for EXR and float readback.
static const char *develop_plate(Negative *film,const float *g,bool has_print,uint32_t seed) {
  if (!film || !g || !film->sum.px || !film->sum.w || !film->sum.h || !film->sample.px ||
      film->sum.w!=film->sample.w || film->sum.h!=film->sample.h ||
      film->sum.w>(1u<<30) || film->sum.h>(1u<<30))
    return "invalid Scene3D plate";
  Raster p=film->sum,printed={0};
  float prefix[BS_CINEMA_SLOTS];
  // The linear negative gets one dispersion, one halation and one set of spikes.
  if (has_print && (g[BS_PRINT_CA]>0.f || g[BS_PRINT_HALATION]>0.f || g[BS_PRINT_DIFFRACTION]>0.f)) {
    memcpy(prefix,g,sizeof prefix);
    if (g[BS_PRINT_CA]>0.f) prefix[BS_CINEMA_CA]=0.f;
    if (g[BS_PRINT_HALATION]>0.f) prefix[BS_CINEMA_HALATION]=0.f;
    if (g[BS_PRINT_DIFFRACTION]>0.f) prefix[BS_CINEMA_STAR]=0.f;
    if (!bs_print_linear(&printed,p,g)) return "cannot allocate print optics";
    if (printed.px) p=printed;
    g=prefix;
  }
  Print f={.src=p,.dst=film->sample,.g=g,.falloff=1.f/sqrtf(1.f-fminf(BS_CINEMA_VIGNETTE_MAX,fmaxf(0.f,g[BS_CINEMA_VIGNETTE])))-1.f,
           .contrast=g[BS_CINEMA_CONTRAST]>0 ?
               fminf(BS_CINEMA_CONTRAST_MAX,fmaxf(BS_CINEMA_CONTRAST_MIN,g[BS_CINEMA_CONTRAST])) : 1.f,.seed=seed};
  if ((g[BS_CINEMA_BLOOM]>0 || g[BS_CINEMA_HALATION]>0) && !glow(&f)) {
    free(printed.px);
    return "cannot allocate bloom optics";
  }
  float star=g[BS_CINEMA_STAR]>=0.f ? fminf(BS_CINEMA_STAR_MAX,g[BS_CINEMA_STAR]) : fmaxf(0.f,g[BS_CINEMA_BLOOM]);
  if ((g[BS_CINEMA_PYRAMID]>=1 || star>0.f) && (star>0.f || g[BS_CINEMA_VEIL]>0 || g[BS_CINEMA_COATING]>0) &&
      !bs_stop(&f.aperture,p,g,film->stellar)) {
    free(f.light.px);
    free(printed.px);
    return "cannot allocate aperture";
  }
  bs_rows(p.h,develop,&f);
  free(f.aperture.spread.px);
  free(f.light.px);
  free(printed.px);
  return NULL;
}
const char *bs_develop(Negative *film,const float *g,uint32_t seed) {
  return develop_plate(film,g,false,seed);
}
const char *bs_develop_print(Negative *film,const float *g,uint32_t seed) {
  return develop_plate(film,g,true,seed);
}
const char *bs_expose(Negative *film,unsigned w,unsigned h,unsigned flags,float weight,
                      const float *backdrop) {
  bool active=film->traced || backdrop;
  if (!(flags&1) && (active!=film->active ||
      (active && (film->sum.w!=w || film->sum.h!=h))))
    return "keep a consistent linear plate throughout the shutter";
  if (!active) { film->active=false; return NULL; }
  if (!w || !h || w>(1u<<30) || h>(1u<<30) || (size_t)w>SIZE_MAX/(2*sizeof(V4))/h)
    return "invalid Scene3D shutter dimensions";
  film->active=true;
  size_t n=(size_t)w*h;
  if (film->sum.w!=w || film->sum.h!=h) {
    V4 *p=realloc(film->sample.px,2*n*sizeof(V4));
    if (!p) return "cannot allocate Scene3D shutter";
    film->sample=(Raster){p,w,h}; film->sum=(Raster){p+n,w,h};
  }
  V4 *src=film->sample.px,*dst=film->sum.px;
  if (film->traced) {
    const char *err=pt_render(&film->scene,w,h,backdrop,(float *)src);
    if (err) return err;
  } else memcpy(src,backdrop,n*sizeof(V4));
  bool tagged=film->traced && film->scene.stellar;
  if (flags&1) film->stellar=false;
  film->stellar|=tagged;
  for (size_t i=0;i<n;i++) {
    V4 v=src[i];
    if (!tagged) v.w=0; // Never integrate variance into the flare meter.
    dst[i]=weight*v+((flags&1) ? (V4){0} : dst[i]);
  }
  return NULL;
}
