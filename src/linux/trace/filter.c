// Edge-aware à trous in demodulated linear radiance. Reconstruct a mixed
// pixel in exposed light, never dividing partial coverage by one pigment.
#include "transport.h"
typedef struct {
  const Exposure *e;
  const V4 *from;
  V4 *to;
  unsigned pass;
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
// Specialise the two footprints outside the tap loop.
static __attribute__((always_inline)) inline void smooth_pixel(Filter *f,unsigned y,int x,bool edge,float cov_scale) {
  const Exposure *e=f->e;
  int width=e->width,height=e->height,step=1<<f->pass;
  const float *c=e->world->c;
  float budget=c[BS_CAM_OPAQUE_SPP] && c[BS_CAM_OPAQUE_SPP]<c[BS_CAM_SPP] ? c[BS_CAM_OPAQUE_SPP] : c[BS_CAM_SPP];
  unsigned p=y*width+x;
  Guide g=e->guide[p];
  V4 center=f->from[p];
  float coverage=!c[BS_CAM_HISTORY_COUNT] && f->pass+1==c[BS_CAM_DENOISE_PASSES] ? sat(c[BS_CAM_IN_COVERAGE_FILTER])*cov_scale : 0;
  if ((edge && !coverage) || (g.rough<0 && f->pass>=2 && !coverage)) {
    f->to[p]=center; return;
  }
  int stride=edge ? 1 : step;
  // Retain the range stop for a partial footprint at the image boundary.
  bool ring=edge && x>=3 && x+3<width && y>=3 && (int)y+3<height;
  V sum=rgb(0);
  float mass=0,variance=0,self=0;
  V gt=edge ? rgb(1) : vmax(g.tint,rgb(1.e-4f));
  V ref=edge ? center.xyz : center.xyz/gt;
  float clum=lum(center.xyz),cw=hi(0,center.w);
  float cscale=edge ? 1 : hi(.01f,lum(g.tint));
  bool no_hist=!c[BS_CAM_HISTORY_COUNT],gloss_cap=no_hist && g.rough<0;
  float cap_reach=gloss_cap ? .08f+2*clum+sqrtf(cw) : 0;
  float ring_v0=ring ? sq(.16f+.18f*clum) : 0;
  float phi_n2=sq(c[BS_CAM_PHI_N]),phi_z_step=c[BS_CAM_PHI_Z]*step;
  bool use_lobe=!edge && !(e->control&Wide) && g.rough>=0 && g.rough<.5f && g.second>0;
  float slope=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_TAN_HALF_FOV]+c[BS_CAM_CLOSE_TAN_HALF_FOV]) : c[BS_CAM_TAN_HALF_FOV];
  float d2_unit=use_lobe ? sq(step*2*slope*g.z/height) : 0;
  float c2=use_lobe ? sq(g.second*sq(g.rough)) : 0,c2_hi=hi(1.e-12f,c2),c2_lim=19*c2;
  V4 win[49];
  float l2[49];
  if (ring) {
    for (int wy=-3;wy<=3;wy++) {
      const V4 *row=f->from+((int)y+wy)*width+x;
      for (int wx=-3;wx<=3;wx++) {
        V4 v=row[wx];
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
    for (int i=-2;i<=2;i++) {
      int a=x+i*stride;
      if (!inner && (a<0 || a>=width)) continue;
      if (!edge && g.id!=grow[a].id) continue;
      V4 tap=ring ? win[(j+3)*7+(i+3)] : frow[a];
      if (!finite3(tap.xyz) || !isfinite(tap.w)) continue;
      float k=kw[i+2]*kj;
      V value=tap.xyz;
      if (!edge) {
        if (use_lobe) {
          float d2=(i*i+j*j)*d2_unit;
          if (d2>c2_lim) continue;
          float lobe=1+d2/c2_hi;
          k/=sq(lobe);
        }
        Guide h=grow[a];
        V dn=g.normal-h.normal,da=g.tint-h.tint;
        float dz=fabsf(g.z-h.z)/hi(.0001f,phi_z_step*lo(g.z,h.z));
        k*=exp2f(-dot(dn,dn)/phi_n2-dz-5*dot(da,da)-3*fabsf(g.rough-h.rough));
        value/=vmax(h.tint,rgb(1.e-4f));
      }
      unsigned q=(unsigned)b*(unsigned)width+(unsigned)a;
      if (ring) {
        if (p!=q) {
          // Similar surroundings alone would let a thin emitter bleed
          // into a dark point. Keep a broad veto beyond ~3 sigma.
          V d=tap.xyz-center.xyz;
          float v=ring_v0+9*hi(0,center.w+tap.w);
          float excess=hi(0,dot(d,d)/(3*v)-1);
          k*=patch_win(win,l2,i,j)/(1+sq(excess));
        }
      } else {
        float noise=sqrtf(hi(0,tap.w)+cw);
        float contrast=lum(value-ref)*cscale;
        float guide=hi(0,.5f*(clum+lum(tap.xyz)));
        float reach=.012f+.08f*guide+2.35f*noise;
        if (edge) reach+=.18f;
        // A hot, noisy neighbour must not open its own gate into the
        // dark side of a caustic. Bound it from the centre alone.
        else if (gloss_cap) reach=lo(reach,cap_reach);
        k*=1/(1+sq(contrast/reach));
      }
      // Weight solely by the geometric/spatial kernel and symmetric range stop.
      // Dividing taps by unfiltered 1 / (1 + k * sqrt(tap.w)) correlates with
      // the sample mean on skewed Monte Carlo estimates and compounds darkening
      // across octaves; firefly_limit Winsorizes spikes upstream.
      if (!(k>0)) continue;
      if (p==q) self=k;
      sum+=value*k;
      mass+=k;
      variance+=tap.w*k*k;
    }
  }
  if (!(mass>0) || !finite3(sum) || !isfinite(variance)) { f->to[p]=center; return; }
  V result=sum*gt/mass;
  variance/=sq(mass);
  if (!c[BS_CAM_HISTORY_COUNT]) {
    float trust=protect(center,edge,g.rough,budget);
    float filter=(edge ? coverage : 1)*(1-trust);
    if (filter<1) {
      result=mix(center.xyz,result,filter);
      // The estimate already includes a share of the centre. Include
      // that cross term in the variance used on the next scale, too.
      float raw=1-filter;
      variance=sq(filter)*variance+raw*(raw+2*filter*self/mass)*center.w;
    }
  }
  if (!finite3(result) || !isfinite(variance)) { f->to[p]=center; return; }
  f->to[p]=(V4){result.x,result.y,result.z,variance};
}
static void smooth_row(void *ptr,unsigned y) {
  Filter *f=ptr;
  unsigned width=f->e->width;
  const Guide *g=f->e->guide+y*width;
  const float *c=f->e->world->c;
  bool last_cov=!c[BS_CAM_HISTORY_COUNT] && f->pass+1==c[BS_CAM_DENOISE_PASSES] && c[BS_CAM_IN_COVERAGE_FILTER]>0;
  float slope=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_TAN_HALF_FOV]+c[BS_CAM_CLOSE_TAN_HALF_FOV]) : c[BS_CAM_TAN_HALF_FOV];
  float lr=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(c[BS_CAM_LENS_RADIUS]+c[BS_CAM_CLOSE_LENS_RADIUS]) : c[BS_CAM_LENS_RADIUS];
  float pupil=(last_cov && slope>0 && !(f->e->control&Wide)) ? lr*f->e->height/(2*slope) : 0;
  float inv_focus=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? .5f*(1/c[BS_CAM_FOCUS]+1/c[BS_CAM_CLOSE_FOCUS]) : 1/c[BS_CAM_FOCUS];
  for (unsigned x=0;x<width;x++) {
    if (g[x].id==UINT32_MAX-1) { smooth_pixel(f,y,x,true,1.f); continue; }
    if (pupil>0 && g[x].id!=UINT32_MAX) {
      float blur=smooth(.45f,2.4f,pupil*fabsf(1/hi(.0001f,g[x].z)-inv_focus));
      if (blur>0) { smooth_pixel(f,y,x,true,blur); continue; }
    }
    smooth_pixel(f,y,x,false,1.f);
  }
}
void pt_filter(const Exposure *e,V4 *tmp) {
  V4 *from=e->output,*to=tmp;
  for (unsigned j=0;j<(unsigned)e->world->c[BS_CAM_DENOISE_PASSES];j++) {
    Filter f={e,from,to,j};
    bs_rows(e->height,smooth_row,&f);
    to=from; from=from==tmp ? e->output : tmp;
  }
  if (from!=e->output) memcpy(e->output,from,e->width*e->height*sizeof(V4));
}
