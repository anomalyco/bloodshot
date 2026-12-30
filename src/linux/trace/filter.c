// Edge-aware à trous in linear radiance. When the tracer splits primary
// diffuse from glossy/unpigmented light (e->has_glossy), only the diffuse
// lobe is demodulated by pigment; glossy light is filtered undemodulated so
// neutral reflections never divide by dark albedo and bleed shifted hues
// across painted textures. Mixed pixels are reconstructed in exposed light,
// never dividing partial coverage by one pigment.
#include "transport.h"
typedef struct {
  const Exposure *e;
  const V4 *from,*gfrom;
  V4 *to,*gto;
  unsigned pass;
  bool last;
} Filter;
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
// Specialise the two footprints outside the tap loop.
static __attribute__((always_inline)) inline void smooth_pixel(Filter *f,unsigned y,int x,bool edge,float cov_scale) {
  const Exposure *e=f->e;
  int width=e->width,height=e->height,step=1<<f->pass;
  const float *c=e->world->c;
  float budget=c[BS_CAM_OPAQUE_SPP] && c[BS_CAM_OPAQUE_SPP]<c[BS_CAM_SPP] ? c[BS_CAM_OPAQUE_SPP] : c[BS_CAM_SPP];
  unsigned p=y*width+x;
  Guide g=e->guide[p];
  bool split=f->gfrom!=NULL;
  bool no_hist=!c[BS_CAM_HISTORY_COUNT];
  float coverage=no_hist && f->last ? sat(c[BS_CAM_IN_COVERAGE_FILTER])*cov_scale : 0;
  if ((edge && !coverage) || (g.rough<0 && f->pass>=2 && !coverage)) {
    if (split) {
      if (f->last) f->to[p]=f->from[p]+f->gfrom[p];
      else { f->to[p]=f->from[p]; f->gto[p]=f->gfrom[p]; }
    } else f->to[p]=f->from[p];
    return;
  }
  bool dual=split && !edge;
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
  float cap_reach=gloss_cap ? .08f+2*clum+sqrtf(cw) : 0;
  float gcap_reach=dual && gloss_cap ? .08f+2*gclum+sqrtf(gcw) : 0;
  float ring_v0=ring ? sq(.16f+.18f*clum) : 0;
  float phi_n2=sq(c[BS_CAM_PHI_N]),phi_z_step=c[BS_CAM_PHI_Z]*step;
  bool lobe_ok=!edge && !(e->control&Wide) && g.rough>=0 && g.rough<.5f;
  float slope=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_TAN_HALF_FOV]+c[BS_CAM_CLOSE_TAN_HALF_FOV]) : c[BS_CAM_TAN_HALF_FOV];
  float d2_unit=lobe_ok ? sq(step*2*slope*g.z/height) : 0;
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
  bool inner=x>=2*stride && x+2*stride<width && (int)y>=2*stride && (int)y+2*stride<height;
  for (int j=-2;j<=2;j++) {
    int b=(int)y+j*stride;
    if (!inner && (b<0 || b>=height)) continue;
    float kj=kw[j+2];
    const Guide *grow=e->guide+b*width;
    const V4 *frow=f->from+b*width;
    const V4 *gfrow=dual ? f->gfrom+b*width : NULL;
    for (int i=-2;i<=2;i++) {
      int a=x+i*stride;
      if (!inner && (a<0 || a>=width)) continue;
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
        k*=exp2f(-dot(dn,dn)/phi_n2-dz-5*dot(da,da)-3*fabsf(g.rough-h.rough));
        value/=vmax(h.tint,rgb(1.e-4f));
      }
      if (finite3(tap.xyz) && isfinite(tap.w)) {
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
          float noise=sqrtf(hi(0,tap.w)+cw);
          V dv=value-ref;
          float contrast=sqrtf(dot(dv,dv)*(1.f/3.f))*cscale;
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
        if (finite3(gtap.xyz) && isfinite(gtap.w)) {
          float gnoise=sqrtf(hi(0,gtap.w)+gcw);
          V gdv=gtap.xyz-gcenter.xyz;
          float gcontrast=sqrtf(dot(gdv,gdv)*(1.f/3.f));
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
  V4 dout=finish_lobe(center,sum,gt,mass,variance,self,no_hist,edge,coverage,g.rough,budget);
  if (dual) {
    V4 gout=finish_lobe(gcenter,gsum,rgb(1),gmass,gvar,gself,no_hist,false,0,g.rough,budget);
    if (f->last) f->to[p]=dout+gout;
    else { f->to[p]=dout; f->gto[p]=gout; }
  } else f->to[p]=dout;
}
static void smooth_row(void *ptr,unsigned row_idx) {
  Filter *f=ptr;
  unsigned y=f->e->roi_y+row_idx,width=f->e->width;
  const Guide *g=f->e->guide+y*width;
  const float *c=f->e->world->c;
  bool last_cov=!c[BS_CAM_HISTORY_COUNT] && f->last && c[BS_CAM_IN_COVERAGE_FILTER]>0;
  float slope=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_TAN_HALF_FOV]+c[BS_CAM_CLOSE_TAN_HALF_FOV]) : c[BS_CAM_TAN_HALF_FOV];
  float lr=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_LENS_RADIUS]+c[BS_CAM_CLOSE_LENS_RADIUS]) : c[BS_CAM_LENS_RADIUS];
  float pupil=(last_cov && slope>0 && !(f->e->control&Wide)) ? lr*f->e->height/(2*slope) : 0;
  float inv_focus=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(1/c[BS_CAM_FOCUS]+1/c[BS_CAM_CLOSE_FOCUS]) : 1/c[BS_CAM_FOCUS];
  unsigned x0=f->e->roi_x,x1=x0+f->e->roi_w;
  for (unsigned x=x0;x<x1;x++) {
    if (g[x].id==UINT32_MAX-1) { smooth_pixel(f,y,x,true,1.f); continue; }
    if (pupil>0 && g[x].id!=UINT32_MAX) {
      float blur=smooth(.45f,2.4f,pupil*fabsf(1/hi(.0001f,g[x].z)-inv_focus));
      if (blur>0) { smooth_pixel(f,y,x,true,blur); continue; }
    }
    smooth_pixel(f,y,x,false,1.f);
  }
}
void pt_filter(const Exposure *e,V4 *tmp) {
  if (e->denoised) return;
  size_t n=(size_t)e->width*e->height;
  if (e->denoised_out) { memcpy(e->output,e->denoised_out,n*sizeof(V4)); return; }
  unsigned passes=(unsigned)e->world->c[BS_CAM_DENOISE_PASSES];
  bool split=e->has_glossy && e->glossy!=NULL;
  if (e->cropped) memset(tmp,0,(split ? 2u : 1u)*n*sizeof(V4));
  V4 *from=e->output,*to=tmp;
  V4 *gfrom=split ? e->glossy : NULL,*gto=split ? tmp+n : NULL;
  for (unsigned j=0;j<passes;j++) {
    Filter f={e,from,gfrom,to,gto,j,j+1==passes};
    bs_rows(e->roi_h,smooth_row,&f);
    to=from; from=from==tmp ? e->output : tmp;
    if (split) { gto=gfrom; gfrom=gfrom==tmp+n ? e->glossy : tmp+n; }
  }
  if (from!=e->output) memcpy(e->output,from,n*sizeof(V4));
}
#include "reveal.h"
