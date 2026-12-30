// Edge-aware à trous in linear radiance. When the tracer splits primary
// diffuse from glossy/unpigmented light (e->has_glossy), only the diffuse
// lobe is demodulated by pigment; glossy light is filtered undemodulated so
// neutral reflections never divide by dark albedo and bleed shifted hues
// across painted textures. Mixed pixels are reconstructed in exposed light,
// never dividing partial coverage by one pigment.
#include "transport.h"

// Keep smooth_quad and smooth_scalar bit-identical under FMA targets (such as
// -march=x86-64-v3): single-expression SoA sums must not contract into FMA
// while scalar dot()/lum() round each product first, or unaligned crop ROIs
// diverge by 1-2 ULPs where pixels cross between quad and scalar dispatch.
#pragma clang fp contract(off)

typedef int32_t I4 __attribute__((ext_vector_type(4)));
typedef uint32_t U4 __attribute__((ext_vector_type(4)));

enum { TileW=64, MaxPad=16, RowCap=TileW+2*MaxPad, BandRows=16 };

typedef struct {
  const Exposure *e;
  const V4 *from,*gfrom;
  V4 *to,*gto;
  unsigned pass,bands_per_phase;
  int step;
  bool last,split,no_hist,wide;
  float budget,cov_base,phi_n2,phi_z_step,d2_scale,pupil,inv_focus;
} Filter;

// One packed SoA row slice of width <= RowCap (96 floats). Walking rows of a
// fixed y % step phase through a 5-row ring amortizes demodulation, luminance,
// and finiteness checks across the 5x5 footprint and feeds 4-pixel SIMD loads.
typedef struct {
  float nx[RowCap],ny[RowCap],nz[RowCap];
  float tx[RowCap],ty[RowCap],tz[RowCap];
  float z[RowCap],rough[RowCap],second[RowCap];
  uint32_t id[RowCap];
  float dx[RowCap],dy[RowCap],dz[RowCap],dlum[RowCap],dw[RowCap];
  uint32_t dok[RowCap];
  float gx[RowCap],gy[RowCap],gz[RowCap],glum[RowCap],gw[RowCap];
  uint32_t gok[RowCap];
  uint8_t cok[RowCap];
} SoaRow;

static inline V4 ld4(const float *p) { V4 v; memcpy(&v,p,sizeof v); return v; }
static inline U4 ldu4(const uint32_t *p) { U4 v; memcpy(&v,p,sizeof v); return v; }
static inline V4 v4_lo(V4 a,V4 b) { return (a<b) ? a : b; }
static inline V4 v4_hi(V4 a,V4 b) { return (a>b) ? a : b; }
static inline V4 v4_sqrt(V4 a) { return __builtin_elementwise_sqrt(a); }
static inline V4 v4_abs(V4 a) { return __builtin_elementwise_abs(a); }
static inline V4 v4_sel(I4 m,V4 a,V4 b) { return m ? a : b; }
static inline bool any4(I4 m) { return __builtin_reduce_or(m)!=0; }
static inline bool all4(I4 m) { return __builtin_reduce_and(m)!=0; }
static inline bool finite4(V4 v) {
  return all4(v4_abs(v)<=(V4){FLT_MAX,FLT_MAX,FLT_MAX,FLT_MAX});
}
static inline float exp2_exact(float x) {
  // Smallest binary32 subnormal is 2^-149; x <= -150 and NaN both yield 0.
  if (!(x>-150.f)) return 0.f;
  if (x==0.f) return 1.f;
  return exp2f(x);
}

// A silhouette doesn't have a unique depth or normal. Compare *rings*
// in exposed RGB instead, to follow the tangent even along a one-pixel
// highlight. Leave out the centre pair: its noise is precisely what we're
// trying to average away. Subtract the estimated noise power of each
// difference. A soft floor keeps gentle shutter gradients connected.
static inline float patch_win(const V4 win[49],const float l2[49],int ox,int oy) {
  float delta=0,light=0;
  for (int y=-1;y<=1;y++)
    for (int x=-1;x<=1;x++) {
      if (!x && !y) continue;
      int ai=(y+3)*7+(x+3),bi=(y+oy+3)*7+(x+ox+3);
      V4 p=win[ai],q=win[bi];
      V d=p.xyz-q.xyz;
      delta+=hi(0,dot(d,d)-3*(p.w+q.w));
      light+=l2[ai]+l2[bi];
    }
  return 1/(1+sq(delta/(24*sq(.14f)+.14f*light)));
}
// Trust a bright centre only to the extent supported by the samples.
// Partial coverage responds particularly strongly to mixing; wide
// specular support across a clear interface smears even dim reflections.
static float protect(V4 center,bool edge,float rough,float budget) {
  float power=dot(center.xyz,center.xyz)/3;
  float cv2=(center.w+sq(.28f))/(power+1.e-5f);
  float signal=sat(1-2*cv2);
  float keep=edge ? sq(sat(1-6*cv2)) : rough<0 ?
    hi(.56f*sat(4*power),.8f*signal) : .375f*sq(signal);
  return keep*sat((budget-1)/3);
}
static inline V4 finish_lobe(V4 center,V sum,V tint,float mass,float variance,float self,
                              bool no_hist,bool edge,float coverage,float rough,float budget) {
  if (!(mass>0) || !finite3(sum) || !isfinite(variance)) return center;
  V result=sum*tint/mass;
  variance/=sq(mass);
  if (no_hist) {
    float trust=protect(center,edge,rough,budget);
    float filter=(edge ? coverage : 1)*(1-trust);
    if (filter<1) {
      result=mix(center.xyz,result,filter);
      // The estimate already includes a share of the centre. Include
      // that cross term in the variance used on the next scale, too.
      float raw=1-filter;
      variance=sq(filter)*variance+raw*(raw+2*filter*self/mass)*center.w;
    }
  }
  if (!finite3(result) || !isfinite(variance)) return center;
  return (V4){result.x,result.y,result.z,variance};
}
static inline V4 exposed_at(const Filter *f,unsigned idx) {
  return f->gfrom ? f->from[idx]+f->gfrom[idx] : f->from[idx];
}
static inline void copy_through(const Filter *f,unsigned p) {
  if (f->split) {
    if (f->last) f->to[p]=f->from[p]+f->gfrom[p];
    else { f->to[p]=f->from[p]; f->gto[p]=f->gfrom[p]; }
  } else f->to[p]=f->from[p];
}

// Keep the 7x7 silhouette-ring window and border fallback out of line so its
// 980-byte scratch and extra branches never spill the interior SIMD loop.
static __attribute__((noinline)) void smooth_scalar(const Filter *f,unsigned y,int x,bool edge,float cov_scale) {
  const Exposure *e=f->e;
  int width=e->width,height=e->height,step=f->step;
  unsigned p=y*width+x;
  Guide g=e->guide[p];
  bool no_hist=f->no_hist;
  float coverage=f->cov_base*cov_scale;
  if ((edge && !coverage) || (g.rough<0 && f->pass>=2 && !coverage)) {
    copy_through(f,p);
    return;
  }
  bool dual=f->split && !edge;
  V4 center=edge ? exposed_at(f,p) : f->from[p];
  V4 gcenter=dual ? f->gfrom[p] : (V4){0};
  int stride=edge ? 1 : step;
  // Retain the range stop for a partial footprint at the image boundary.
  bool ring=edge && x>=3 && x+3<width && y>=3 && (int)y+3<height;
  V sum=rgb(0),gsum=rgb(0);
  float mass=0,variance=0,self=0,gmass=0,gvar=0,gself=0;
  V gt=edge ? rgb(1) : vmax(g.tint,rgb(1.e-4f));
  V ref=edge ? center.xyz : center.xyz/gt;
  float clum=lum(center.xyz),cw=hi(0,center.w);
  float gclum=dual ? lum(gcenter.xyz) : 0,gcw=dual ? hi(0,gcenter.w) : 0;
  float cscale=edge ? 1 : hi(.01f,lum(g.tint));
  bool gloss_cap=no_hist && g.rough<0;
  float cap_reach=gloss_cap ? .08f+2*clum+__builtin_elementwise_sqrt(cw) : 0;
  float gcap_reach=dual && gloss_cap ? .08f+2*gclum+__builtin_elementwise_sqrt(gcw) : 0;
  float ring_v0=ring ? sq(.16f+.18f*clum) : 0;
  float phi_n2=f->phi_n2,phi_z_step=f->phi_z_step;
  bool lobe_ok=!edge && !f->wide && g.rough>=0 && g.rough<.5f;
  float d2_unit=lobe_ok ? sq(f->d2_scale*g.z/height) : 0;
  float r4=lobe_ok ? sq(sq(g.rough)) : 0;
  V4 win[49];
  float l2[49];
  if (ring) {
    for (int wy=-3;wy<=3;wy++) {
      unsigned base=(unsigned)((int)y+wy)*(unsigned)width+(unsigned)x;
      for (int wx=-3;wx<=3;wx++) {
        V4 v=exposed_at(f,(unsigned)((int)base+wx));
        int wi=(wy+3)*7+(wx+3);
        win[wi]=v;
        l2[wi]=dot(v.xyz,v.xyz);
      }
    }
  }
  static const float kw[5]={1,4,6,4,1};
  for (int j=-2;j<=2;j++) {
    int b=(int)y+j*stride;
    if (b<0 || b>=height) continue;
    float kj=kw[j+2];
    const Guide *grow=e->guide+b*width;
    const V4 *frow=f->from+b*width;
    const V4 *gfrow=dual ? f->gfrom+b*width : NULL;
    for (int i=-2;i<=2;i++) {
      int a=x+i*stride;
      if (a<0 || a>=width) continue;
      if (!edge && g.id!=grow[a].id) continue;
      unsigned q=(unsigned)b*(unsigned)width+(unsigned)a;
      V4 tap=ring ? win[(j+3)*7+(i+3)] : edge ? exposed_at(f,q) : frow[a];
      float k=kw[i+2]*kj;
      V value=tap.xyz;
      float lobe_w=1.f;
      if (!edge) {
        Guide h=grow[a];
        if (lobe_ok) {
          // Gate symmetrically when one side's principal reflected ray missed
          // (second == 0) so a dark gap cannot pull in a bright reflected edge.
          float sec=g.second>0 ? (h.second>0 ? lo(g.second,h.second) : g.second) : h.second;
          if (sec>0) {
            float d2=(i*i+j*j)*d2_unit,c2=sq(sec)*r4;
            if (d2>19*c2) {
              if (!dual) continue;
              lobe_w=0.f;
            } else {
              float lobe=1+d2/hi(1.e-12f,c2);
              lobe_w=1.f/sq(lobe);
              if (!dual) k*=lobe_w;
            }
          }
        }
        V dn=g.normal-h.normal,da=g.tint-h.tint;
        float dz=fabsf(g.z-h.z)/hi(.0001f,phi_z_step*lo(g.z,h.z));
        float ew=exp2_exact(-dot(dn,dn)/phi_n2-dz-5*dot(da,da)-3*fabsf(g.rough-h.rough));
        if (ew==0.f) continue;
        k*=ew;
        value/=vmax(h.tint,rgb(1.e-4f));
      }
      if (finite4(tap)) {
        float kd=k;
        if (ring) {
          if (p!=q) {
            // Similar surroundings alone would let a thin emitter bleed
            // into a dark point. Keep a broad veto beyond ~3 sigma.
            V d=tap.xyz-center.xyz;
            float v=ring_v0+9*hi(0,center.w+tap.w);
            float excess=hi(0,dot(d,d)/(3*v)-1);
            kd*=patch_win(win,l2,i,j)/(1+sq(excess));
          }
        } else {
          float noise=__builtin_elementwise_sqrt(hi(0,tap.w)+cw);
          V dv=value-ref;
          float contrast=__builtin_elementwise_sqrt(dot(dv,dv)*(1.f/3.f))*cscale;
          float guide=hi(0,.5f*(clum+lum(tap.xyz)));
          float reach=.012f+.08f*guide+2.35f*noise;
          if (edge) reach+=.18f;
          // A hot, noisy neighbour must not open its own gate into the
          // dark side of a caustic. Bound it from the centre alone.
          else if (!dual && gloss_cap) reach=lo(reach,cap_reach);
          kd*=1/(1+sq(contrast/reach));
        }
        // Weight solely by the geometric/spatial kernel and symmetric range stop.
        // Dividing taps by unfiltered 1 / (1 + k * sqrt(tap.w)) correlates with
        // the sample mean on skewed Monte Carlo estimates and compounds darkening
        // across octaves; firefly_limit Winsorizes spikes upstream.
        if (kd>0) {
          if (p==q) self=kd;
          sum+=value*kd;
          mass+=kd;
          variance+=tap.w*kd*kd;
        }
      }
      if (dual && lobe_w>0.f) {
        V4 gtap=gfrow[a];
        if (finite4(gtap)) {
          float gnoise=__builtin_elementwise_sqrt(hi(0,gtap.w)+gcw);
          V gdv=gtap.xyz-gcenter.xyz;
          float gcontrast=__builtin_elementwise_sqrt(dot(gdv,gdv)*(1.f/3.f));
          float gguide=hi(0,.5f*(gclum+lum(gtap.xyz)));
          float greach=.012f+.08f*gguide+2.35f*gnoise;
          if (gloss_cap) greach=lo(greach,gcap_reach);
          float kg=(k*lobe_w)/(1+sq(gcontrast/greach));
          if (kg>0) {
            if (p==q) gself=kg;
            gsum+=gtap.xyz*kg;
            gmass+=kg;
            gvar+=gtap.w*kg*kg;
          }
        }
      }
    }
  }
  V4 dout=finish_lobe(center,sum,gt,mass,variance,self,no_hist,edge,coverage,g.rough,f->budget);
  if (dual) {
    V4 gout=finish_lobe(gcenter,gsum,rgb(1),gmass,gvar,gself,no_hist,false,0,g.rough,f->budget);
    if (f->last) f->to[p]=dout+gout;
    else { f->to[p]=dout; f->gto[p]=gout; }
  } else f->to[p]=dout;
}

static __attribute__((noinline)) void dispatch_one(const Filter *f,unsigned y,unsigned x) {
  const Guide *g=f->e->guide+(size_t)y*f->e->width+x;
  if (g->id==UINT32_MAX-1) { smooth_scalar(f,y,(int)x,true,1.f); return; }
  if (f->pupil>0 && g->id!=UINT32_MAX) {
    float blur=smooth(.45f,2.4f,f->pupil*fabsf(1/hi(.0001f,g->z)-f->inv_focus));
    if (blur>0) { smooth_scalar(f,y,(int)x,true,blur); return; }
  }
  smooth_scalar(f,y,(int)x,false,1.f);
}

static void pack_row(const Filter *f,SoaRow *r,unsigned y,unsigned sx0,unsigned len,bool dual) {
  size_t base=(size_t)y*f->e->width+sx0;
  const Guide *g=f->e->guide+base;
  const V4 *fr=f->from+base;
  const V4 *gf=dual ? f->gfrom+base : NULL;
  const bool skip_neg=f->pass>=2 && !f->cov_base;
  const float pupil=f->pupil,inv_focus=f->inv_focus;
  for (unsigned k=0;k<len;k++) {
    V n=g[k].normal,t=g[k].tint;
    float z=g[k].z,ro=g[k].rough;
    uint32_t id=g[k].id;
    r->nx[k]=n.x; r->ny[k]=n.y; r->nz[k]=n.z;
    r->tx[k]=t.x; r->ty[k]=t.y; r->tz[k]=t.z;
    r->z[k]=z; r->rough[k]=ro; r->second[k]=g[k].second;
    r->id[k]=id;
    V4 c=fr[k];
    V d=c.xyz/vmax(t,rgb(1.e-4f));
    bool dok=finite4(c);
    r->dx[k]=d.x; r->dy[k]=d.y; r->dz[k]=d.z;
    r->dlum[k]=lum(c.xyz); r->dw[k]=c.w;
    r->dok[k]=dok ? 0xffffffffu : 0u;
    if (dual) {
      V4 gc=gf[k];
      r->gx[k]=gc.x; r->gy[k]=gc.y; r->gz[k]=gc.z;
      r->glum[k]=lum(gc.xyz); r->gw[k]=gc.w;
      r->gok[k]=finite4(gc) ? 0xffffffffu : 0u;
    }
    bool cok=id!=UINT32_MAX-1 && !(skip_neg && ro<0.f) &&
             finite3(n) && finite3(t) && fabsf(z)<1.e15f && isfinite(ro) &&
             (!dok || finite3(d));
    if (cok && pupil>0.f && id!=UINT32_MAX &&
        pupil*fabsf(1.f/hi(.0001f,z)-inv_focus)>.45f)
      cok=false;
    r->cok[k]=cok ? 1u : 0u;
  }
}

// Isolate libm exp2f calls in their own frame so vector registers stay live
// throughout both the guide-weight and lobe-accumulation loops.
static __attribute__((noinline)) void eval_exp2_tab(V4 kw_tab[25],const V4 lw_tab[25],I4 m_tab[25],bool dual) {
  static const float k25[25]={
    1,4,6,4,1, 4,16,24,16,4, 6,24,36,24,6, 4,16,24,16,4, 1,4,6,4,1
  };
  const V4 z4={0,0,0,0};
  for (int idx=0;idx<25;idx++) {
    if (idx==12) continue;
    I4 m=m_tab[idx];
    if (!any4(m)) continue;
    float a[4],e[4];
    int32_t mi[4];
    memcpy(a,&kw_tab[idx],sizeof a);
    memcpy(mi,&m,sizeof mi);
    for (int t=0;t<4;t++) e[t]=mi[t] ? exp2_exact(a[t]) : 0.f;
    V4 ew;
    memcpy(&ew,e,sizeof ew);
    float k0=k25[idx];
    V4 kv=dual ? (V4){k0,k0,k0,k0} : lw_tab[idx];
    m_tab[idx]=m & (ew>z4);
    kw_tab[idx]=kv*ew;
  }
}

// Filter 4 consecutive interior non-edge pixels in exact (j, i) scan order so
// every lane matches scalar IEEE-754 rounding bit-for-bit.
static __attribute__((always_inline)) inline void smooth_quad(
    const Filter *f,const SoaRow *const rows[5],unsigned o,unsigned p,bool dual) {
  static const float kw[5]={1,4,6,4,1};
  const SoaRow *cr=rows[2];
  const int step=f->step;
  const V4 z4={0,0,0,0},one4={1,1,1,1};
  const U4 cid=ldu4(cr->id+o);
  const V4 gnx=ld4(cr->nx+o),gny=ld4(cr->ny+o),gnz=ld4(cr->nz+o);
  const V4 gtx=ld4(cr->tx+o),gty=ld4(cr->ty+o),gtz=ld4(cr->tz+o);
  const V4 gz=ld4(cr->z+o),gr=ld4(cr->rough+o),gsec=ld4(cr->second+o);
  const I4 lobe_m=f->wide ? (I4){0,0,0,0} : ((gr>=z4) & (gr<(V4){.5f,.5f,.5f,.5f}));
  const bool any_lobe=any4(lobe_m);
  const V4 d2_u=any_lobe ? (f->d2_scale*gz/(float)(int)f->e->height) : z4;
  const V4 d2_unit=d2_u*d2_u;
  const V4 r2=gr*gr,r4=r2*r2;
  const float phi_n2=f->phi_n2,phi_z_step=f->phi_z_step;

  V4 kw_tab[25],lw_tab[25];
  I4 m_tab[25];
  for (int j=-2;j<=2;j++) {
    const SoaRow *hr=rows[j+2];
    float kj=kw[j+2];
    for (int i=-2;i<=2;i++) {
      int idx=(j+2)*5+(i+2);
      if (idx==12) continue;
      unsigned ho=(unsigned)((int)o+i*step);
      I4 m=(I4)(ldu4(hr->id+ho)==cid);
      if (!any4(m)) { m_tab[idx]=m; continue; }
      float k0=kw[i+2]*kj;
      V4 kv={k0,k0,k0,k0},lw=one4;
      if (any_lobe) {
        V4 hsec=ld4(hr->second+ho);
        V4 sec=v4_sel(gsec>z4,v4_sel(hsec>z4,v4_lo(gsec,hsec),gsec),hsec);
        I4 sm=lobe_m & m & (sec>z4);
        if (any4(sm)) {
          V4 d2=(float)(i*i+j*j)*d2_unit;
          V4 c2=(sec*sec)*r4;
          I4 drop=sm & (d2>19.f*c2);
          I4 keep=sm & ~drop;
          V4 lobe=one4+d2/v4_hi((V4){1.e-12f,1.e-12f,1.e-12f,1.e-12f},c2);
          V4 w=one4/(lobe*lobe);
          lw=v4_sel(drop,z4,v4_sel(keep,w,one4));
          if (!dual) {
            m&=~drop;
            if (!any4(m)) { m_tab[idx]=m; continue; }
            kv=v4_sel(keep,kv*w,kv);
          }
        }
      }
      V4 dnx=gnx-ld4(hr->nx+ho),dny=gny-ld4(hr->ny+ho),dnz=gnz-ld4(hr->nz+ho);
      V4 dax=gtx-ld4(hr->tx+ho),day=gty-ld4(hr->ty+ho),daz=gtz-ld4(hr->tz+ho);
      V4 hz=ld4(hr->z+ho),hro=ld4(hr->rough+ho);
      V4 dn2=dnx*dnx+dny*dny+dnz*dnz;
      V4 da2=dax*dax+day*day+daz*daz;
      V4 dz=v4_abs(gz-hz)/v4_hi((V4){.0001f,.0001f,.0001f,.0001f},phi_z_step*v4_lo(gz,hz));
      kw_tab[idx]=-dn2/phi_n2-dz-5.f*da2-3.f*v4_abs(gr-hro);
      lw_tab[idx]=dual ? lw : kv;
      m_tab[idx]=m;
    }
  }
  eval_exp2_tab(kw_tab,lw_tab,m_tab,dual);

  // Diffuse lobe accumulation.
  const V4 rx=ld4(cr->dx+o),ry=ld4(cr->dy+o),rz=ld4(cr->dz+o);
  const V4 clum=ld4(cr->dlum+o),cw=v4_hi(z4,ld4(cr->dw+o));
  const V4 cscale=v4_hi((V4){.01f,.01f,.01f,.01f},gtx*.2126f+gty*.7152f+gtz*.0722f);
  const I4 gcap_m=f->no_hist ? (gr<z4) : (I4){0,0,0,0};
  const bool any_gcap=any4(gcap_m);
  const V4 cap_reach=(!dual && any_gcap) ? (.08f+2.f*clum+v4_sqrt(cw)) : z4;
  V4 sx=z4,sy=z4,sz=z4,mass=z4,var=z4,self=z4;
  for (int j=-2;j<=2;j++) {
    const SoaRow *hr=rows[j+2];
    for (int i=-2;i<=2;i++) {
      int idx=(j+2)*5+(i+2);
      if (idx==12) {
        I4 ok=(I4)ldu4(cr->dok+o);
        V4 k={36.f,36.f,36.f,36.f};
        self=v4_sel(ok,k,self);
        sx=v4_sel(ok,sx+rx*k,sx); sy=v4_sel(ok,sy+ry*k,sy); sz=v4_sel(ok,sz+rz*k,sz);
        mass=v4_sel(ok,mass+k,mass); var=v4_sel(ok,var+ld4(cr->dw+o)*k*k,var);
        continue;
      }
      I4 m=m_tab[idx];
      if (!any4(m)) continue;
      unsigned ho=(unsigned)((int)o+i*step);
      V4 hx=ld4(hr->dx+ho),hy=ld4(hr->dy+ho),hz=ld4(hr->dz+ho);
      V4 hw=ld4(hr->dw+ho),hl=ld4(hr->dlum+ho);
      V4 dvx=hx-rx,dvy=hy-ry,dvz=hz-rz;
      V4 dv2=dvx*dvx+dvy*dvy+dvz*dvz;
      V4 noise=v4_sqrt(v4_hi(z4,hw)+cw);
      V4 guide=v4_hi(z4,.5f*(clum+hl));
      V4 reach=.012f+.08f*guide+2.35f*noise;
      if (!dual && any_gcap) reach=v4_sel(gcap_m,v4_lo(reach,cap_reach),reach);
      V4 contrast=v4_sqrt(dv2*(1.f/3.f))*cscale;
      V4 ratio=contrast/reach;
      V4 kd=kw_tab[idx]*(one4/(one4+ratio*ratio));
      I4 ok=m & (I4)ldu4(hr->dok+ho) & (kd>z4);
      if (__builtin_expect(all4(ok),1)) {
        sx+=hx*kd; sy+=hy*kd; sz+=hz*kd; mass+=kd; var+=hw*kd*kd;
      } else {
        sx=v4_sel(ok,sx+hx*kd,sx); sy=v4_sel(ok,sy+hy*kd,sy); sz=v4_sel(ok,sz+hz*kd,sz);
        mass=v4_sel(ok,mass+kd,mass); var=v4_sel(ok,var+hw*kd*kd,var);
      }
    }
  }

  // Glossy lobe accumulation (separate loop keeps accumulators in registers).
  V4 gsx=z4,gsy=z4,gsz=z4,gmass=z4,gvar=z4,gself=z4;
  if (dual) {
    const V4 grx=ld4(cr->gx+o),gry=ld4(cr->gy+o),grz=ld4(cr->gz+o);
    const V4 gclum=ld4(cr->glum+o),gcw=v4_hi(z4,ld4(cr->gw+o));
    const V4 gcap_reach=any_gcap ? (.08f+2.f*gclum+v4_sqrt(gcw)) : z4;
    for (int j=-2;j<=2;j++) {
      const SoaRow *hr=rows[j+2];
      for (int i=-2;i<=2;i++) {
        int idx=(j+2)*5+(i+2);
        if (idx==12) {
          I4 ok=(I4)ldu4(cr->gok+o);
          V4 k={36.f,36.f,36.f,36.f};
          gself=v4_sel(ok,k,gself);
          gsx=v4_sel(ok,gsx+grx*k,gsx); gsy=v4_sel(ok,gsy+gry*k,gsy); gsz=v4_sel(ok,gsz+grz*k,gsz);
          gmass=v4_sel(ok,gmass+k,gmass); gvar=v4_sel(ok,gvar+ld4(cr->gw+o)*k*k,gvar);
          continue;
        }
        I4 m=m_tab[idx];
        if (!any4(m)) continue;
        V4 lw=lw_tab[idx];
        m&=(lw>z4);
        if (!any4(m)) continue;
        unsigned ho=(unsigned)((int)o+i*step);
        V4 hx=ld4(hr->gx+ho),hy=ld4(hr->gy+ho),hz=ld4(hr->gz+ho);
        V4 hw=ld4(hr->gw+ho),hl=ld4(hr->glum+ho);
        V4 dvx=hx-grx,dvy=hy-gry,dvz=hz-grz;
        V4 dv2=dvx*dvx+dvy*dvy+dvz*dvz;
        V4 gnoise=v4_sqrt(v4_hi(z4,hw)+gcw);
        V4 gguide=v4_hi(z4,.5f*(gclum+hl));
        V4 greach=.012f+.08f*gguide+2.35f*gnoise;
        if (any_gcap) greach=v4_sel(gcap_m,v4_lo(greach,gcap_reach),greach);
        V4 gcontrast=v4_sqrt(dv2*(1.f/3.f));
        V4 gratio=gcontrast/greach;
        V4 kg=(kw_tab[idx]*lw)/(one4+gratio*gratio);
        I4 ok=m & (I4)ldu4(hr->gok+ho) & (kg>z4);
        if (__builtin_expect(all4(ok),1)) {
          gsx+=hx*kg; gsy+=hy*kg; gsz+=hz*kg; gmass+=kg; gvar+=hw*kg*kg;
        } else {
          gsx=v4_sel(ok,gsx+hx*kg,gsx); gsy=v4_sel(ok,gsy+hy*kg,gsy); gsz=v4_sel(ok,gsz+hz*kg,gsz);
          gmass=v4_sel(ok,gmass+kg,gmass); gvar=v4_sel(ok,gvar+hw*kg*kg,gvar);
        }
      }
    }
  }

  for (unsigned t=0;t<4;t++) {
    unsigned q=p+t;
    V gt=vmax(v3(gtx[t],gty[t],gtz[t]),rgb(1.e-4f));
    V4 dout=finish_lobe(f->from[q],v3(sx[t],sy[t],sz[t]),gt,mass[t],var[t],self[t],
                        f->no_hist,false,f->cov_base,gr[t],f->budget);
    if (dual) {
      V4 gout=finish_lobe(f->gfrom[q],v3(gsx[t],gsy[t],gsz[t]),rgb(1),gmass[t],gvar[t],gself[t],
                          f->no_hist,false,0,gr[t],f->budget);
      if (f->last) f->to[q]=dout+gout;
      else { f->to[q]=dout; f->gto[q]=gout; }
    } else f->to[q]=dout;
  }
}

static __attribute__((always_inline)) inline void run_band(const Filter *f,unsigned task,bool dual) {
  const Exposure *e=f->e;
  const unsigned width=e->width,height=e->height,step=(unsigned)f->step,pad=2*step;
  const unsigned phase=task/f->bands_per_phase,band=task%f->bands_per_phase;
  const unsigned ry0=e->roi_y,ry1=ry0+e->roi_h;
  const unsigned x0=e->roi_x,x1=x0+e->roi_w;
  const unsigned first_y=ry0+phase+band*BandRows*step;
  if (first_y>=ry1) return;
  unsigned ys[BandRows],ny=0,iy0=BandRows,iy1=0;
  for (unsigned k=0;k<BandRows;k++) {
    unsigned y=first_y+k*step;
    if (y>=ry1) break;
    ys[ny]=y;
    if (y>=pad && y+pad<height) { if (iy0==BandRows) iy0=ny; iy1=ny+1; }
    ny++;
  }
  const bool can_soa=iy0<iy1 && width>2*pad && f->phi_n2>0.f &&
                     isfinite(f->phi_n2) && isfinite(f->phi_z_step);
  const unsigned ix0=can_soa ? (x0>pad ? x0 : pad) : x1;
  const unsigned ix1=can_soa ? (x1<width-pad ? x1 : width-pad) : x0;
  for (unsigned k=0;k<ny;k++) {
    unsigned y=ys[k];
    if (k<iy0 || k>=iy1 || ix0>=ix1) {
      for (unsigned x=x0;x<x1;x++) dispatch_one(f,y,x);
    } else {
      for (unsigned x=x0;x<ix0;x++) dispatch_one(f,y,x);
      for (unsigned x=ix1;x<x1;x++) dispatch_one(f,y,x);
    }
  }
  if (ix0>=ix1) return;

  SoaRow ring[5];
  for (unsigned tx=ix0;tx<ix1;tx+=TileW) {
    unsigned tw=ix1-tx<TileW ? ix1-tx : TileW;
    unsigned sx0=tx-pad,len=tw+2*pad;
    unsigned y_start=ys[iy0];
    for (unsigned r=0;r<4;r++)
      pack_row(f,&ring[r],y_start-pad+r*step,sx0,len,dual);
    for (unsigned k=iy0;k<iy1;k++) {
      unsigned rel=k-iy0,y=ys[k];
      pack_row(f,&ring[(rel+4)%5],y+pad,sx0,len,dual);
      const SoaRow *rows[5]={
        &ring[(rel+0)%5],&ring[(rel+1)%5],&ring[(rel+2)%5],&ring[(rel+3)%5],&ring[(rel+4)%5]
      };
      const SoaRow *cr=rows[2];
      unsigned u=0;
      for (;u+4<=tw;u+=4) {
        unsigned o=pad+u;
        uint32_t ok4;
        memcpy(&ok4,cr->cok+o,sizeof ok4);
        if (__builtin_expect(ok4==0x01010101u,1)) smooth_quad(f,rows,o,y*width+tx+u,dual);
        else for (unsigned t=0;t<4;t++) dispatch_one(f,y,tx+u+t);
      }
      for (;u<tw;u++) dispatch_one(f,y,tx+u);
    }
  }
}

static void band_dual(void *ptr,unsigned task) { run_band(ptr,task,true); }
static void band_single(void *ptr,unsigned task) { run_band(ptr,task,false); }
static void scalar_row(void *ptr,unsigned ri) {
  const Filter *f=ptr;
  unsigned y=f->e->roi_y+ri,x0=f->e->roi_x,x1=x0+f->e->roi_w;
  for (unsigned x=x0;x<x1;x++) dispatch_one(f,y,x);
}

void pt_filter(const Exposure *e,V4 *tmp) {
  if (e->denoised) return;
  size_t n=(size_t)e->width*e->height;
  if (e->denoised_out) { memcpy(e->output,e->denoised_out,n*sizeof(V4)); return; }
  const float *c=e->world->c;
  unsigned passes=(unsigned)c[BS_CAM_DENOISE_PASSES];
  bool split=e->has_glossy && e->glossy!=NULL;
  if (e->cropped) memset(tmp,0,(split ? 2u : 1u)*n*sizeof(V4));
  bool no_hist=!c[BS_CAM_HISTORY_COUNT];
  bool wide=(e->control&Wide)!=0;
  float budget=c[BS_CAM_OPAQUE_SPP] && c[BS_CAM_OPAQUE_SPP]<c[BS_CAM_SPP] ? c[BS_CAM_OPAQUE_SPP] : c[BS_CAM_SPP];
  float slope=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_TAN_HALF_FOV]+c[BS_CAM_CLOSE_TAN_HALF_FOV]) : c[BS_CAM_TAN_HALF_FOV];
  float lr=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_LENS_RADIUS]+c[BS_CAM_CLOSE_LENS_RADIUS]) : c[BS_CAM_LENS_RADIUS];
  float inv_focus=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(1/c[BS_CAM_FOCUS]+1/c[BS_CAM_CLOSE_FOCUS]) : 1/c[BS_CAM_FOCUS];
  float phi_n2=sq(c[BS_CAM_PHI_N]);
  V4 *from=e->output,*to=tmp;
  V4 *gfrom=split ? e->glossy : NULL,*gto=split ? tmp+n : NULL;
  for (unsigned j=0;j<passes;j++) {
    int step=1<<j;
    bool last=j+1==passes;
    bool last_cov=no_hist && last && c[BS_CAM_IN_COVERAGE_FILTER]>0;
    Filter f={
      .e=e,.from=from,.gfrom=gfrom,.to=to,.gto=gto,
      .pass=j,.step=step,.last=last,.split=split,.no_hist=no_hist,.wide=wide,
      .budget=budget,.cov_base=no_hist && last ? sat(c[BS_CAM_IN_COVERAGE_FILTER]) : 0.f,
      .phi_n2=phi_n2,.phi_z_step=c[BS_CAM_PHI_Z]*step,.d2_scale=step*2*slope,
      .pupil=(last_cov && slope>0 && !wide) ? lr*e->height/(2*slope) : 0.f,
      .inv_focus=inv_focus,
    };
    if (2*step<=MaxPad && e->roi_h>0) {
      unsigned stride=(unsigned)step;
      unsigned max_rows=(e->roi_h+stride-1)/stride;
      f.bands_per_phase=(max_rows+BandRows-1)/BandRows;
      bs_rows(stride*f.bands_per_phase,split ? band_dual : band_single,&f);
    } else {
      bs_rows(e->roi_h,scalar_row,&f);
    }
    to=from; from=from==tmp ? e->output : tmp;
    if (split) { gto=gfrom; gfrom=gfrom==tmp+n ? e->glossy : tmp+n; }
  }
  if (from!=e->output) memcpy(e->output,from,n*sizeof(V4));
}
#include "reveal.h"