// Ordered color effects on premultiplied linear planes. Transfer only
// straight color; mixing a .cube look is in its declared domain. All row
// work receives immutable copies of the parameters, including the slot.
#include "rows.h"
static const RGB Y709 = {.2126f,.7152f,.0722f};
static float minimum(RGB c) { return fminf(c.x,fminf(c.y,c.z)); }
static float maximum(RGB c) { return fmaxf(c.x,fmaxf(c.y,c.z)); }
static RGB limit(RGB c, float max) {
  for (int k=0; k<3; ++k)
    c[k]=fminf(max,fmaxf(-max,c[k]));
  return c;
}
static RGB signed_srgb(RGB x, bool decode) {
  for (int k=0; k<3; ++k) {
    float a=fabsf(x[k]);
    float b = decode ? (a<=.040448236f ? a/12.92f : powf((a+.055f)/1.055f,2.4f))
                     : (a<=.00313066844f ? 12.92f*a : 1.055f*powf(a,1/2.4f)-.055f);
    x[k]=copysignf(b,x[k]);
  }
  return x;
}
typedef struct {
  Plane a;
  const float *p, *colors;
  const Cube *cube;
} Look;
static RGB read_color(const float *v, unsigned i) {
  return (RGB){v[4*i],v[4*i+1],v[4*i+2]};
}
static void apply_lut(void *context, unsigned y) {
  const Look *j=context;
  const float *v=j->colors;
  const Cube *c=j->cube;
  unsigned n=c->side, stride[3]={1,n,n*n};
  Pixel *row=j->a.v+y*j->a.w;
  float strength=j->p[2];
  bool srgb=j->p[3];
  for (int x=0; x<j->a.w; ++x) {
    Pixel ink=row[x];
    if (ink.a<=0) {row[x]=(Pixel){0}; continue;}
    if (c->identity && minimum(ink.rgb)>=0 && maximum(ink.rgb)<=ink.a) continue;
    RGB from=limit(ink.rgb/ink.a,65504);
    if (srgb) from=signed_srgb(from,false);
    RGB f;
    unsigned i=0;
    for (unsigned k=0; k<3; ++k) {
      float t=unit((from[k]-c->low[k])*c->scale[k])*(n-1);
      unsigned cell=(unsigned)t>=n-1 ? n-2 : (unsigned)t;
      i+=cell*stride[k];
      f[k]=t-cell;
    }
    // Walk the tetrahedron along the descending fractional coordinates,
    // red first at ties. Red is also the fastest table dimension.
    unsigned a=0,b=1,d=2;
    if (f[a]<f[b]) {
      unsigned t=a;
      a=b;
      b=t;
    }
    if (f[b]<f[d]) {
      unsigned t=b;
      b=d;
      d=t;
    }
    if (f[a]<f[b]) {
      unsigned t=a;
      a=b;
      b=t;
    }
    unsigned second=i+stride[a], third=second+stride[b];
    RGB to=(1-f[a])*read_color(v,i)+(f[a]-f[b])*read_color(v,second)+
           (f[b]-f[d])*read_color(v,third)+f[d]*read_color(v,third+stride[d]);
    RGB result=(1-strength)*from+strength*to;
    if (srgb) result=signed_srgb(result,true);
    row[x].rgb=limit(result,65504)*ink.a;
  }
}
static bool check_lut(const float *p, const FxInputs *inputs) {
  if (p[1]<0 || p[1]>=4 || p[1]!=floorf(p[1]) || p[2]<0 || p[2]>1 || (p[3]!=0 && p[3]!=1))
    return reject("invalid LUT slot, strength or space");
  unsigned index=p[1];
  if (!inputs || !inputs->cubes || !inputs->cubes->slot[index].side)
    return reject("unbound LUT slot");
  return true;
}
static bool lookup(Plane a, const float *p, const FxInputs *inputs) {
  if (!check_lut(p, inputs)) return false;
  unsigned index=p[1];
  if (!p[2]) return true;
  const Cube *c=&inputs->cubes->slot[index];
  Look job={a,p,inputs->cubes->data+c->offset,c};
  bs_rows(a.h,apply_lut,&job);
  return true;
}

typedef struct {
  Plane a;
  const float *p;
  float center, turn, gain, amount;
} Secondary;
static float fall(float d,float width,float eps) {
  return width ? 1-smooth(d,width) : d<=eps;
}
static void apply_secondary(void *context, unsigned row) {
  const Secondary *job=context;
  const float *p=job->p;
  Pixel *restrict out=job->a.v+row*job->a.w;
  const int w=job->a.w;
  const float center=job->center, hw=p[2], hf=p[3], slo=p[4], shi=p[5], sf=p[6];
  const float slo_f=fminf(slo,sf), llo=p[7], lhi=p[8], lf=p[9];
  const bool check_lo=llo>-24, check_hi=lhi<24, check_l=check_lo || check_hi;
  const bool invert=p[13]!=0, show=p[14]!=0, shift_hs=job->turn || p[11]!=1;
  for (int i=0; i<w; ++i) {
    Pixel c=out[i];
    if (c.a<=0) {out[i]=(Pixel){0}; continue;}
    float base=fminf(0,minimum(c.rgb)), y=dot(c.rgb,Y709);
    RGB v=__builtin_elementwise_sqrt(c.rgb-base);
    float hi=maximum(v), lo=minimum(v), range=hi-lo;
    float mask=0, h=0, s=0;
    if (range>hi*1e-6f && y>0) {
      s=unit(range/(hi+lo));
      h=hi==v.r ? (v.g-v.b)/range : hi==v.g ? 2+(v.b-v.r)/range : 4+(v.r-v.g)/range;
      float d=60*h-center;
      if (d>180.f) d-=360.f; else if (d<-180.f) d+=360.f;
      if (d>180.f) d-=360.f;
      float dist=fabsf(d);
      mask=fall(dist-hw,hf,1e-4f)*fall(slo-s,slo_f,1e-6f)*fall(s-shi,sf,1e-6f);
      if (mask>0 && check_l) {
        float ev=log2f(fmaxf(1e-20f,y/(.18f*c.a)));
        if (check_lo) mask*=fall(llo-ev,lf,1e-5f);
        if (check_hi) mask*=fall(ev-lhi,lf,1e-5f);
      }
    }
    if (invert) mask=1-mask;
    if (show) {out[i].rgb=(RGB)(mask*c.a); continue;}
    if (!mask) continue;
    RGB wet=c.rgb;
    if (s>0 && shift_hs) {
      RGB phase=(h+job->turn)/6+(RGB){0,2.f/3,1.f/3};
      for (int k=0; k<3; ++k) {
        float t=phase[k]-floorf(phase[k]);
        v[k]=1+unit(s*p[11])*(2*unit(fabsf(6*t-3)-1)-1);
      }
      v*=v;
      wet=base+v*((y-base)/dot(v,Y709));
    }
    float m=mask*job->amount;
    out[i].rgb=c.rgb*(1-m)+m*limit(wet*job->gain,c.a*65504);
  }
}
static bool secondary(Plane a,const float *p,float mix) {
  const float low[]={-3600,0,0, 0,0,0, -24,-24,0, -3600,0,-8, 0,0};
  const float high[]={3600,180,180, 1,1,1, 24,24,8, 3600,4,8, 1,1};
  for (unsigned i=0; i<14; ++i)
    if (p[1+i]<low[i] || p[1+i]>high[i] || (i>=12 && p[1+i]!=truncf(p[1+i])))
      return reject("invalid HSL secondary parameter");
  Secondary args={a,p,remainderf(p[1],360),remainderf(p[10],360)/60,exp2f(p[12]),mix};
  if (p[14] || args.turn || p[11]!=1 || p[12]) bs_rows(a.h, apply_secondary, &args);
  return true;
}
