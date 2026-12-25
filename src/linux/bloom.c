// Dual-Kawase in scene light. Half size to 1/128; independent response in
// alpha for halation, so increasing anamorphic spread doesn't stretch film.
#include "negative.h"

enum { BLOOM_SLAB_CAP = 1u << 20 }; // 16 MiB (covers 4K internal pyramid levels 1..6)
static _Thread_local V4 *bloom_slab;
static _Thread_local size_t bloom_slab_cap;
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
  for (unsigned y=0;y<dst.h;y++)
    for (unsigned x=0;x<dst.w;x++) {
    V v=rgb(0),hv=rgb(0);
    if (valid_th) for (int j=0;j<4;j++) {
      V c=bs_finite_rgb(tap(p,(int)(2*x+(unsigned)(j&1)),(int)(2*y+(unsigned)(j/2))).xyz);
      float m=peak(c);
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
    dst.px[(size_t)y*dst.w+x]=a;
  }
}
static V4 diagonals(Raster p,float x,float y,float d) {
  return field(p,x-d,y-d)+field(p,x+d,y-d)+field(p,x-d,y+d)+field(p,x+d,y+d);
}
static void reduce(Raster dst,Raster p) {
  for (unsigned j=0;j<dst.h;j++)
    for (unsigned i=0;i<dst.w;i++) {
    float x=(i+.5f)*p.w/dst.w-.5f,y=(j+.5f)*p.h/dst.h-.5f;
    dst.px[(size_t)j*dst.w+i]=(4*field(p,x,y)+diagonals(p,x,y,1))*.125f;
  }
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
static void expand(Raster dst,Raster p,float weight,float stretch,float hweight,float hmix) {
  V4 k=(V4){weight*.71f,weight*.71f,weight*.71f,hweight*hmix};
  if (dst.w!=2*p.w || dst.h!=2*p.h || p.w<5 || p.h<5) {
    for (unsigned j=0;j<dst.h;j++) {
      V4 *row=dst.px+(size_t)j*dst.w;
      for (unsigned i=0;i<dst.w;i++)
        expand_slow(row+i,p,i,j,dst.w,dst.h,stretch,k);
    }
    return;
  }
  for (unsigned j=0;j<dst.h;j++) {
    V4 *restrict row=dst.px+(size_t)j*dst.w;
    if (j<4 || j>=dst.h-4) {
      for (unsigned i=0;i<dst.w;i++)
        expand_slow(row+i,p,i,j,dst.w,dst.h,stretch,k);
      continue;
    }
    for (unsigned i=0;i<4;i++)
      expand_slow(row+i,p,i,j,dst.w,dst.h,stretch,k);
    ptrdiff_t vy=(ptrdiff_t)(j>>1), sy=(j&1) ? -1 : 1, stride=(ptrdiff_t)p.w;
    const V4 *restrict r0=p.px+(vy-2*sy)*stride;
    const V4 *restrict r1=p.px+(vy-sy)*stride;
    const V4 *restrict r2=p.px+vy*stride;
    const V4 *restrict r3=p.px+(vy+sy)*stride;
    if (stretch<=0) {
      for (ptrdiff_t u=2;u<stride-2;u++) {
        V4 v0=expand_tap13(r0,r1,r2,r3,u,1);
        V4 v1=expand_tap13(r0,r1,r2,r3,u,-1);
        row[2*u]+=(v0-row[2*u])*k;
        row[2*u+1]+=(v1-row[2*u+1])*k;
      }
    } else {
      float y=(j+.5f)*.5f-.5f;
      for (ptrdiff_t u=2;u<stride-2;u++) {
        unsigned i0=(unsigned)(2*u);
        V4 v0=expand_wings(expand_tap13(r0,r1,r2,r3,u,1),p,(i0+.5f)*.5f-.5f,y,stretch);
        V4 v1=expand_wings(expand_tap13(r0,r1,r2,r3,u,-1),p,(i0+1.5f)*.5f-.5f,y,stretch);
        row[i0]+=(v0-row[i0])*k;
        row[i0+1]+=(v1-row[i0+1])*k;
      }
    }
    for (unsigned i=dst.w-4;i<dst.w;i++)
      expand_slow(row+i,p,i,j,dst.w,dst.h,stretch,k);
  }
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
