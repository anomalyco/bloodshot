// Same studio and daylight emitters as pathtrace_environment_mac.m.
#include "maps.h"
#include "../rows.h"

// Smooth barn doors on an angular interval. The broad diffuser, dark ribs and
// narrow luminous seams have distinct angular scales even at the closest focus.
static float panel(float x, float centre, float radius, float feather) {
    float t = fminf(1,fmaxf(0,(radius+feather-fabsf(x-centre))/(2*feather)));
    return t*t*(3-2*t);
}

static V studio(float az, float el) {
    float c = cosf(el);
    V d = v3(c*sinf(az),sinf(el),c*cosf(az));
    V silver = v3(.82f,.91f,1);
    V silk = v3(1,.88f,.71f);
    // Matte cyclorama return, cove, recessed window bays and ceiling soffit.
    float ribs = .5f+.5f*cosf(36*az);
    float room = .028f+.13f*panel(el,.14f,.33f,.22f)*(.25f+.75f*ribs);
    V L = room*silver;
    if (d.y > .08f) {
        float x = d.x/d.y, z = d.z/d.y;
        float grid = 1-.77f*panel(fabsf(sinf(5.5f*z)),0,.055f,.048f);
        L += silk*(2.1f+1.6f*grid)*panel(x,-.28f,.78f,.12f)*panel(z,0,1.2f,.22f);
        L += 8*silver*panel(x,1.05f,.065f,.026f)*panel(z,0,1.6f,.15f);
        L += .38f*silver*panel(x,-1.6f,.28f,.26f)*panel(z,0,2,.22f);
    }
    float tall = panel(el,.21f,.66f,.13f);
    float scrim = panel(az,-.91f,.38f,.09f)*(.32f+.68f*panel(az,-.70f,.23f,.19f));
    float flags = 1-.91f*panel(az,-1.086f,.020f,.009f)-.76f*panel(az,-.644f,.009f,.006f);
    L += silver*3.3f*scrim*tall*flags;
    float strip = az-1.51f-.32f*el*el;
    L += silk*tall*(5.1f*panel(strip,0,.051f,.025f)+1.8f*panel(strip,.106f,.012f,.010f));
    L += silver*6.8f*panel(az,-2.14f,.078f,.018f)*panel(el,.23f,.79f,.12f);
    L += silk*.88f*panel(az,2.54f,.32f,.14f)*panel(el,.11f,.49f,.14f);
    L += silver*(.25f+1.55f*panel(el,.22f,.023f,.012f))*panel(az,.39f,.22f,.036f)*tall;
    // Curved traveling reflection of an overhead ribbon in the polished shoulder.
    L += 4.4f*silk*panel(el,.54f+.16f*cosf(az*2),.035f,.027f)*panel(az,.24f,1.47f,.31f);
    return L;
}

// Warm aerosol forward lobe over a blue Rayleigh vault. The collimated
// disk is a separate directional light so the aperture can cast hard shadows.
// The horizon has two ridges and a broken treeline below the bright sky.
static V day_sky(float az, float el) {
    float y = sinf(el), c = cosf(el);
    float mu = c*.887f*cosf(az+2.16f)+.462f*y;
    float haze = expf(-fmaxf(y,0)*4.7f);
    float line = .022f+.038f*sinf(7*az)+.018f*cosf(19*az)+.008f*sinf(56*az);
    float trees = line+.009f*sinf(315*az)+.012f*sinf(131*az)+.015f*cosf(67*az);
    V warm = v3(1,.74f,.41f);
    V cool = v3(.23f,.53f,1);
    if (el<trees) return (.12f+.035f*cosf(53*az))*cool+.10f*warm;
    if (el<line+.06f+.016f*cosf(43*az)) return .82f*cool+.52f*warm;
    float mie = .135f/powf(fmaxf(.019f,1.019f-mu),1.29f);
    float cloud = .5f+.25f*sinf(8*az+19*y)+.16f*sinf(17*az-51*y)+.09f*cosf(41*az+90*y);
    return cool*(1.55f+.92f*mu*mu)+warm*(haze*3.7f+mie+cloud*.61f);
}

// Piecewise-constant radiance times exact texel solid angle. Keep the CDF
// in double: small lights and dark corners can coexist in the same row.
static float cell_area(unsigned w,unsigned h,unsigned row) {
  return 4*PI*sinf(PI*(row+.5f)/h)*sinf(PI*.5f/h)/w;
}
// Trailing per-row tables share the cdf allocation (freed with dome.cdf in maps.c):
//   double row_cdf[ny + 1], float row_area[ny], float row_cos[ny + 1].
static inline const double *dome_row_cdf(const Dome *d) {
  return d->cdf+(size_t)d->width*d->height+1;
}
static inline const float *dome_row_area(const Dome *d) {
  return (const float *)(dome_row_cdf(d)+d->height+1);
}
static inline const float *dome_row_cos(const Dome *d) {
  return dome_row_area(d)+d->height;
}
static inline V rgbe_lut(uint32_t x,const float lut[256]) {
  uint32_t e=x>>24;
  if (!e) return rgb(0);
  V v=v3(x&255,(x>>8)&255,(x>>16)&255);
  return vmin(rgb(65000),v*lut[e]);
}
typedef struct {
  const uint32_t *r;
  const float *lut;
  V *pixels;
  double *cdf;
  float *row_area,*row_cos;
  unsigned nx,ny;
  int mode;
  double total;
} DomeCtx;
static void dome_bake_row(void *ptr,unsigned y) {
  const DomeCtx *dc=ptr;
  unsigned nx=dc->nx,ny=dc->ny;
  float el=(.5f-(y+.5f)/ny)*PI,area=cell_area(nx,ny,y);
  dc->row_area[y]=area;
  dc->row_cos[y]=cosf(PI*y/ny);
  unsigned base=y*nx;
  if (dc->r) {
    const uint32_t *src=dc->r+2+base;
    for (unsigned x=0;x<nx;x++) {
      V v=rgbe_lut(src[x],dc->lut);
      dc->pixels[base+x]=v;
      dc->cdf[base+x+1]=(double)lum(v)*area;
    }
  } else {
    for (unsigned x=0;x<nx;x++) {
      float az=(.5f-(x+.5f)/nx)*TAU;
      V v=dc->mode==-1 ? studio(az,el) : day_sky(az,el);
      dc->pixels[base+x]=v;
      dc->cdf[base+x+1]=(double)lum(v)*area;
    }
  }
}
static void dome_norm_row(void *ptr,unsigned y) {
  const DomeCtx *dc=ptr;
  double *row=dc->cdf+(size_t)y*dc->nx+1,total=dc->total;
  for (unsigned x=0;x<dc->nx;x++) row[x]/=total;
}
const char *pt_dome(World *w) {
  const float *c=w->c;
  // Half-integer image IDs request bilinear sampling over the same cached RGBE dome and CDF.
  int mode=(int)floorf(c[BS_CAM_HDRI_SOURCE]);
  if (!mode) return NULL;
  Maps *maps=w->maps;
  Dome *sky=&maps->dome;
  if (mode>(int)maps->used) return "missing Scene3D environment image";
  if (mode!=sky->source) {
    const uint32_t *r=mode>0 ? maps->images[mode-1].record : NULL;
    unsigned nx=r ? r[0] : 1024, ny=r ? r[1] : 512;
    if (!nx || nx>16384) return "expected Scene3D RGBE environment";
    unsigned count=nx*ny;
    size_t tail_d=(size_t)ny+1,tail_f=2*(size_t)ny+1;
    V *pixels=malloc((size_t)count*sizeof(V));
    double *cdf=malloc(((size_t)count+1+tail_d)*sizeof(double)+tail_f*sizeof(float));
    if (!pixels || !cdf) {
      free(pixels);
      free(cdf);
      return "Scene3D dome allocation failed";
    }
    double *row_cdf=cdf+(size_t)count+1;
    float *row_area=(float *)(row_cdf+tail_d);
    float *row_cos=row_area+ny;
    float exp_lut[256];
    if (r) {
      exp_lut[0]=0.f;
      for (unsigned e=1;e<256;e++) exp_lut[e]=ldexpf(1.f,(int)e-136);
    }
    DomeCtx dc={r,exp_lut,pixels,cdf,row_area,row_cos,nx,ny,mode,0};
    if (count>=65536u) bs_rows(ny,dome_bake_row,&dc);
    else for (unsigned y=0;y<ny;y++) dome_bake_row(&dc,y);
    // Keep the double prefix sum in exact scanline order for bit-exact CDFs.
    double total=0;
    cdf[0]=0;
    for (unsigned i=1;i<=count;i++) {
      total+=cdf[i];
      cdf[i]=total;
    }
    row_cos[ny]=cosf(PI*ny/ny);
    if (total>0) {
      dc.total=total;
      if (count>=65536u) bs_rows(ny,dome_norm_row,&dc);
      else for (unsigned y=0;y<ny;y++) dome_norm_row(&dc,y);
    }
    for (unsigned y=0;y<=ny;y++)
      row_cdf[y]=cdf[(size_t)y*nx];
    free(sky->pixels); free(sky->cdf);
    *sky=(Dome){mode,nx,ny,pixels,cdf,++maps->next_stamp};
  }
  if (c[BS_CAM_HDRI_STRENGTH]>0 && sky->cdf[sky->width*sky->height]>0) {
    w->dome=sky;
    w->env_p=w->light_count ? c[BS_CAM_HDRI_PROB] : 1;
  }
  return NULL;
}
static inline bool dome_linear(const World *w) {
  float s=w->c[BS_CAM_HDRI_SOURCE];
  return s>0.f && s!=floorf(s);
}
// Match Metal's normalized linear sampler: repeat in longitude (u), clamp to edge in latitude (v).
static V dome_bilinear(const Dome *d,float u,float v) {
  float fw=(float)d->width,fh=(float)d->height;
  float fx=u*fw-.5f,fy=bound(v*fh-.5f,0.f,fh-1.f);
  float ix=floorf(fx),iy=floorf(fy);
  float tx=fx-ix,ty=fy-iy;
  int w=(int)d->width;
  int x0=((int)ix%w+w)%w,x1=(x0+1)%w;
  unsigned y0=(unsigned)iy,y1=y0+1<d->height ? y0+1 : y0;
  const V *r0=d->pixels+(size_t)y0*d->width;
  const V *r1=d->pixels+(size_t)y1*d->width;
  return mix(mix(r0[x0],r0[x1],tx),mix(r1[x0],r1[x1],tx),ty);
}
static V cell_at(const World *w,unsigned i,unsigned y,float *pdf) {
  const Dome *d=w->dome;
  *pdf=w->env_p*(d->cdf[i+1]-d->cdf[i])/dome_row_area(d)[y];
  return d->pixels[i]*w->c[BS_CAM_HDRI_STRENGTH];
}
V pt_env(const World *w,V dir,float *pdf) {
  const Dome *d=w->dome;
  if (!finite3(dir)) { *pdf=0; return rgb(0); }
  float u=.5f+(w->c[BS_CAM_HDRI_ROTATION]-atan2f(dir.x,dir.z))/TAU;
  float v=acosf(bound(dir.y,-1,1))/PI;
  float uf=u-floorf(u);
  if (dome_linear(w)) {
    if (uf>=1.f) uf=0.f;
    unsigned x=lo(d->width-1,uf*d->width),y=lo(d->height-1,v*d->height);
    unsigned i=y*d->width+x;
    *pdf=w->env_p*(d->cdf[i+1]-d->cdf[i])/dome_row_area(d)[y];
    return dome_bilinear(d,uf,v)*w->c[BS_CAM_HDRI_STRENGTH];
  }
  unsigned x=lo(d->width-1,uf*d->width),y=lo(d->height-1,v*d->height);
  return cell_at(w,y*d->width+x,y,pdf);
}
V pt_env_sample(const World *w,float a,float b,V *dir,float *pdf) {
  const Dome *d=w->dome;
  const double *rcdf=dome_row_cdf(d);
  unsigned y=0,yend=d->height;
  while (y+1<yend) {
    unsigned mid=(y+yend)/2;
    if (rcdf[mid]<=a) y=mid; else yend=mid;
  }
  unsigned base=y*d->width,i=base,end=base+d->width;
  while (i+1<end) {
    unsigned mid=(i+end)/2;
    if (d->cdf[mid]<=a) i=mid; else end=mid;
  }
  double span=d->cdf[i+1]-d->cdf[i];
  a=span>0 ? sat((a-d->cdf[i])/span) : 0;
  unsigned x=i-base;
  float phi=TAU*(.5f-(x+a)/d->width)+w->c[BS_CAM_HDRI_ROTATION];
  const float *rcos=dome_row_cos(d);
  float mu=lerp(rcos[y],rcos[y+1],b);
  float r=sqrtf(sat(1-mu*mu));
  *dir=v3(r*sinf(phi),mu,r*cosf(phi));
  if (dome_linear(w)) {
    *pdf=w->env_p*(d->cdf[i+1]-d->cdf[i])/dome_row_area(d)[y];
    float u=((float)x+a)/(float)d->width;
    float v=acosf(bound(mu,-1.f,1.f))/PI;
    return dome_bilinear(d,u,v)*w->c[BS_CAM_HDRI_STRENGTH];
  }
  return cell_at(w,i,y,pdf);
}
