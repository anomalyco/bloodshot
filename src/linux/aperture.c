// Directional optical spread of the *excess*, not the base picture. See
// hdr_mac.m. Extended glints keep separate PSFs; a single unresolved source
// gets the analytic diffraction core. Centroid and flux use a fixed sum order.
#include "negative.h"
#include "trace/sampling.h"

static const V2 axis[]={{.956305f,.292372f},{.224951f,.974370f},{-.731354f,.681998f},{1,0}};
static inline float inner(V2 a,V2 b) { return a.x*b.x+a.y*b.y; }
static inline float len(V2 a) { return sqrtf(inner(a,a)); }
// expf(-104) underflows strictly to 0.0f in IEEE-754 binary32; !(x > 104) keeps NaN.
static inline float exp_neg(float x) { return x>104.f ? 0.f : expf(-x); }
static inline float hypot_fast(float a,float b) { return (float)sqrt((double)a*a+(double)b*b); }

typedef struct {
  Raster src,dst;
  float d,blade,cylinder;
} Spread;
typedef struct {
  const V4 *r0, *r1;
  float dx, fy;
  int x0, x1;
} RowTap;
static inline void make_row_tap(Raster p, float dx, float ry, RowTap *t) {
  *t = (RowTap){0};
  if (!isfinite(dx) || !isfinite(ry) || ry < -1.f || ry >= (float)p.h) return;
  int j = (int)floorf(ry);
  t->fy = ry - (float)j;
  t->dx = dx;
  if ((unsigned)j < p.h) t->r0 = p.px + (size_t)j * p.w;
  if ((unsigned)(j + 1) < p.h) t->r1 = p.px + (size_t)(j + 1) * p.w;
  float fw = (float)p.w;
  float f_lo = ceilf(-dx), f_hi = floorf(fw - 1.f - dx);
  int lo_x = f_lo <= 0.f ? 0 : (f_lo >= fw ? (int)p.w : (int)f_lo);
  int hi_x = f_hi <= 0.f ? 0 : (f_hi >= fw ? (int)p.w : (int)f_hi);
  while (lo_x < (int)p.w && (float)lo_x + dx < 0.f) lo_x++;
  while (hi_x > lo_x && (int)((float)(hi_x - 1) + dx) + 1 >= (int)p.w) hi_x--;
  t->x0 = lo_x;
  t->x1 = hi_x < lo_x ? lo_x : hi_x;
}
static inline float sample_row_tap(const RowTap *t, unsigned x, unsigned w, int k) {
  if (!t->r0 && !t->r1) return 0.f;
  float fx = (float)x + t->dx;
  if (fx < -1.f || fx >= (float)w) return 0.f;
  int i = (int)floorf(fx);
  float a = fx - (float)i;
  float c00 = t->r0 && (unsigned)i < w ? t->r0[i][k] : 0.f;
  float c10 = t->r0 && (unsigned)(i + 1) < w ? t->r0[i + 1][k] : 0.f;
  float c01 = t->r1 && (unsigned)i < w ? t->r1[i][k] : 0.f;
  float c11 = t->r1 && (unsigned)(i + 1) < w ? t->r1[i + 1][k] : 0.f;
  return lerp(lerp(c00, c10, a), lerp(c01, c11, a), t->fy);
}
static inline float sample_row_inner(const RowTap *t, unsigned x, int k) {
  float fx = (float)x + t->dx;
  int i = (int)fx;
  float a = fx - (float)i;
  float top = lerp(t->r0[i][k], t->r0[i + 1][k], a);
  float bot = lerp(t->r1[i][k], t->r1[i + 1][k], a);
  return lerp(top, bot, t->fy);
}
static void scatter(void *ctx,unsigned y) {
  Spread *s=ctx;
  const unsigned w=s->src.w;
  V4 *restrict dst=s->dst.px+(size_t)y*w;
  RowTap taps[9];
  float wt[9];
  int nt=0, in0=0, in1=(int)w;
  for (int j=-1;j<=1;j++)
    for (int i=-1;i<=1;i++) {
    RowTap t;
    make_row_tap(s->src, s->d*(float)i, (float)y+s->d*(float)j, &t);
    if (!t.r0 && !t.r1) continue;
    taps[nt]=t;
    wt[nt]=(float)((i ? 1 : 2)*(j ? 1 : 2));
    if (!t.r0 || !t.r1) { in0=in1; }
    else { if (t.x0>in0) in0=t.x0; if (t.x1<in1) in1=t.x1; }
    nt++;
  }
  if (in1<in0) in1=in0;
  for (unsigned x=0;x<(unsigned)in0;x++) {
    float sum=0;
    for (int t=0;t<nt;t++)
      sum+=sample_row_tap(&taps[t],x,w,0)*wt[t];
    dst[x]=(V4)(sum/16);
  }
  for (unsigned x=(unsigned)in0;x<(unsigned)in1;x++) {
    float sum=0;
    for (int t=0;t<nt;t++)
      sum+=sample_row_inner(&taps[t],x,0)*wt[t];
    dst[x]=(V4)(sum/16);
  }
  for (unsigned x=(unsigned)in1;x<w;x++) {
    float sum=0;
    for (int t=0;t<nt;t++)
      sum+=sample_row_tap(&taps[t],x,w,0)*wt[t];
    dst[x]=(V4)(sum/16);
  }
}
static void blades(void *ctx,unsigned y) {
  Spread *s=ctx;
  const unsigned w=s->src.w;
  const V4 *restrict src=s->src.px+(size_t)y*w;
  V4 *restrict dst=s->dst.px+(size_t)y*w;
  for (int k=0;k<4;k++) {
    V2 d=axis[k]*s->d;
    float f=k==3 ? s->cylinder : s->blade;
    float norm=1.f+2.f*f*(1.f+f);
    RowTap t[4];
    make_row_tap(s->src, -d.x, (float)y-d.y, &t[0]);
    make_row_tap(s->src,  d.x, (float)y+d.y, &t[1]);
    make_row_tap(s->src, -2.f*d.x, (float)y-2.f*d.y, &t[2]);
    make_row_tap(s->src,  2.f*d.x, (float)y+2.f*d.y, &t[3]);
    int in0=0, in1=(int)w;
    for (int m=0;m<4;m++) {
      if (!t[m].r0 || !t[m].r1) { in0=in1; break; }
      if (t[m].x0>in0) in0=t[m].x0;
      if (t[m].x1<in1) in1=t[m].x1;
    }
    if (in1<in0) in1=in0;
    for (unsigned x=0;x<(unsigned)in0;x++) {
      float a=sample_row_tap(&t[0],x,w,k)+sample_row_tap(&t[1],x,w,k);
      float b=sample_row_tap(&t[2],x,w,k)+sample_row_tap(&t[3],x,w,k);
      dst[x][k]=(src[x][k]+f*(a+f*b))/norm;
    }
    for (unsigned x=(unsigned)in0;x<(unsigned)in1;x++) {
      float a=sample_row_inner(&t[0],x,k)+sample_row_inner(&t[1],x,k);
      float b=sample_row_inner(&t[2],x,k)+sample_row_inner(&t[3],x,k);
      dst[x][k]=(src[x][k]+f*(a+f*b))/norm;
    }
    for (unsigned x=(unsigned)in1;x<w;x++) {
      float a=sample_row_tap(&t[0],x,w,k)+sample_row_tap(&t[1],x,w,k);
      float b=sample_row_tap(&t[2],x,w,k)+sample_row_tap(&t[3],x,w,k);
      dst[x][k]=(src[x][k]+f*(a+f*b))/norm;
    }
  }
}
static void spread(Spread *s,void (*fn)(void *,unsigned)) {
  bs_rows(s->src.h,fn,s);
  Raster tmp=s->src;
  s->src=s->dst;
  s->dst=tmp;
}
bool bs_stop(Stop *stop,Raster p,const float *g,bool stellar) {
  if (!stop) return false;
  *stop=(Stop){0};
  if (!p.px || !p.w || !p.h || !g || p.w>(1u<<30) || p.h>(1u<<30)) return false;
  unsigned w=p.w/2+(p.w&1),h=p.h/2+(p.h&1);
  if ((size_t)w>SIZE_MAX/sizeof(V4)/h) return false;
  size_t n=(size_t)w*h;
  V4 *energy=calloc(n,sizeof(V4));
  if (!energy) return false;
  double mx=0,my=0,m2=0,total=0;
  bool lit=false;
  for (unsigned y=0;y<p.h;y++)
    for (unsigned x=0;x<p.w;x++) {
    V4 c=p.px[(size_t)y*p.w+x];
    V rgb_c=bs_finite_rgb(c.xyz);
    float l=peak(rgb_c);
    if (!stellar && !(l>4.f)) continue;
    float a=stellar ? c.w : fmaxf(l-4,0)*smooth(4,10,l);
    if (isfinite(a) && a>0) {
      size_t idx=(size_t)(y/2)*w+x/2;
      float next=energy[idx][0]+.25f*a;
      if (isfinite(next)) energy[idx]=(V4)next;
      lit=true;
    }
    float k=stellar ? c.w : fmaxf(0,dot(rgb_c,v3(.38f,.52f,.1f))-4);
    if (isfinite(k) && k>0) {
      double u=x+.5-.5*p.w,v=y+.5-.5*p.h;
      mx+=u*k;
      my+=v*k;
      m2+=(u*u+v*v)*k;
      total+=k;
    }
  }
  if (!lit) { free(energy); return true; }
  float radius=fmaxf(4,42.f*h/540),stretch=fminf(6.f,fmaxf(0.f,g[BS_CINEMA_PYRAMID]-1.f));
  Spread s={.src={energy,w,h},.dst={malloc(n*sizeof(V4)),w,h}};
  if (!s.dst.px) { free(energy); return false; }
  if (stellar)
    for (float d=radius*.4f;d>.5f;d*=.5f) {
      s.d=d;
    spread(&s,scatter);
  }
  for (float d=1;d<4*radius;d*=3) {
    s.d=d;
    s.blade=expf(-d/radius);
    s.cylinder=expf(-d/(radius*(2+stretch)));
    spread(&s,blades);
  }
  free(s.dst.px);
  *stop=(Stop){.spread=s.src,.scale=1080.f/p.h,.stellar=stellar,.size={p.w,p.h}};
  if (total>0 && isfinite(total) && isfinite(mx) && isfinite(my) && isfinite(m2)) {
    mx/=total; my/=total;
    stop->centre=(V2){mx,my};
    float variance=fmaxf(0.f,(float)(m2/total-mx*mx-my*my));
    float pitch2=stellar ? sq(stop->scale) : 1;
    float flux=total*pitch2;
    float stock=fminf(1.f,fmaxf(0.f,g[BS_CINEMA_STOCK]));
    stop->flux=total*sq(stop->scale);
    stop->rms=sqrtf(variance)*stop->scale;
    float denom=flux+lerp(27,2.6f,stock);
    stop->core=expf(-variance*pitch2/83)*(isfinite(denom) && denom>0 ? flux/denom : 1.f);
    stop->bundle=stock*(1-stop->core)*expf(-stop->flux/31000);
  }
  return true;
}
static float pupil(V2 p,V2 axis,float radius,float softness) {
  V2 q=p/radius;
  V2 off=q-.21f*axis;
  float outer=1.1f+softness;
  float off2=inner(off,off);
  if (off2>=outer*outer) return 0.f;
  float h=len(q+axis*(.09f*inner(q,axis)));
  float cover=1-smooth(.64f,1+softness,h);
  float cut=1-smooth(.73f,outer,sqrtf(off2));
  return cut*(cover*(.44f+.18f*h)+.36f*exp_neg(sq((h-.92f)/softness)));
}
static V coating(const Stop *s,V2 p,float veil,float coat) {
  V2 c=s->centre*s->scale;
  V2 axis=c/hi(1,len(c));
  float r=len(p-c),rms=s->rms,flux=s->flux;
  float wash=.88f*exp_neg(r/(158+.51f*rms))+.20f*exp_neg(r/586);
  V light=veil*wash*(.53f+.47f*smooth(50,15000,flux))*v3(1,.49f,.19f);
  if (coat>0) {
    float compact=1/(1+.014f*rms),a=.16f*rms,b=.09f+.23f*(1-compact);
    V ghosts=v3(.043f,.51f,.69f)*pupil(p+.78f*c,axis,34+a,b);
    ghosts+=v3(.081f,.14f,.53f)*pupil(p+.86f*c,axis,51+a,b+.12f);
    ghosts+=v3(.45f,.15f,.036f)*pupil(p+1.51f*c,axis,92+a,b+.39f);
    ghosts+=v3(.61f,.071f,.025f)*pupil(p+.27f*c,axis,16+.52f*a,b+.17f);
    ghosts+=v3(.94f,.52f,.16f)*pupil(p-.39f*c,axis,7+.26f*a,b+.16f);
    ghosts+=v3(.09f,.35f,.21f)*pupil(p+2.01f*c,axis,28+a,b+.16f);
    light+=coat*(.52f+.92f*compact)*ghosts;
  }
  return (isfinite(flux) ? flux/(flux+1.3f) : 1.f)*light;
}
static V core(const Stop *s,V2 p,float stretch,float stock) {
  V2 delta=(p-s->centre)*s->scale;
  float r=len(delta);
  V point=v3(1,.67f,.34f)*(132/(1+.044f*r*r)*exp_neg(r*.017f));
  point+=v3(1,.41f,.16f)*(.48f*exp_neg(.013f*r));
  float w=1.26f+.003f*r;
  float blade=s->stellar ? w/hypot_fast(w,.016f*r) : 1;
  float inv_w=blade/w,inv_sw=stock>0 ? blade/(.83f+.0014f*r) : 0.f;
  float line_decay=exp_neg(r*(.015f-stock*.003f));
  if (line_decay!=0.f) {
    V line=rgb(0);
    for (int k=0;k<3;k++) {
      float across=delta.y*axis[k].x-delta.x*axis[k].y;
      V spectrum=(across*inv_w)*v3(.90f,1,1.1225f);
      line+=1/(1+spectrum*spectrum);
      if (stock>0) {
        V side=(fabsf(across)-r*v3(.0159f,.0137f,.0118f))*inv_sw;
        V s2=side*side;
        if (!(s2.x>104.f && s2.y>104.f && s2.z>104.f))
          line+=stock*.27f*v3(exp_neg(s2.x),exp_neg(s2.y),exp_neg(s2.z));
      }
    }
    point+=v3(1,.71f,.48f)*line*(blade*4.4f*line_decay);
  }
  float width=1+.0019f*r,ax=fabsf(delta.x);
  float cyl=s->stellar ? width/hypot_fast(width,.055f*delta.x) : 1;
  stretch*=cyl;
  if (stock>0) {
    V u=(delta.y+v3(-.0026f,0,.0026f)*delta.x)*(cyl/width);
    point+=stock*v3(.43f,.67f,.95f)*stretch*exp_neg(ax*.0038f)/(1+u*u);
    point+=stock*v3(1,.40f,.09f)*exp_neg(r*.0087f)*.21f;
  }
  float f=delta.y*cyl/(1.3f+.002f*r);
  point+=v3(1,.51f,.25f)*stretch*.56f*exp_neg(ax*.0056f)/(1+f*f);
  if (stock<1.f) {
    float sc2=s->scale*s->scale;
    float a2=inner(p+.72f*s->centre,p+.72f*s->centre)*(sc2/900.f);
    float b2=inner(p+1.36f*s->centre,p+1.36f*s->centre)*(sc2/3364.f);
    float c2=inner(p-.38f*s->centre,p-.38f*s->centre)*(sc2/64.f);
    V halo=rgb(0);
    if (!(a2>104.f)) halo+=v3(.028f,.058f,.052f)*expf(-a2);
    if (!(b2>104.f)) halo+=v3(.014f,.004f,.002f)*expf(-b2);
    if (!(c2>104.f)) halo+=v3(.028f,.008f,.004f)*expf(-c2);
    point+=(1-stock)*halo;
  }
  return point;
}
V bs_diffraction(const Stop *s,float u,float v,const float *g) {
  if (!s || !g || !s->spread.px || !s->spread.w || !s->spread.h) return rgb(0);
  V4 d=field(s->spread,u*s->spread.w-.5f,v*s->spread.h-.5f);
  float a=d.x+d.y+d.z,stretch=fminf(6.f,fmaxf(0.f,g[BS_CINEMA_PYRAMID]-1.f)),stock=fminf(1.f,fmaxf(0.f,g[BS_CINEMA_STOCK]));
  V radiance=a*.11f*v3(1,.64f,.33f)+d.w*.083f*stretch*v3(1,.44f,.19f);
  radiance+=s->bundle*(a*1.09f*v3(1,.77f,.53f)+d.w*v3(.37f,.64f,.96f));
  V2 p=((V2){u,v}-.5f)*s->size;
  if (s->core>=.0001f) radiance+=s->core*core(s,p,stretch,stock);
  float star=g[BS_CINEMA_STAR]>=0.f ? fminf(BS_CINEMA_STAR_MAX,g[BS_CINEMA_STAR]) : fmaxf(0.f,g[BS_CINEMA_BLOOM]);
  V r=radiance*star;
  float veil=fminf(1.f,fmaxf(0.f,g[BS_CINEMA_VEIL])),coat=fminf(1.f,fmaxf(0.f,g[BS_CINEMA_COATING]));
  if (s->flux>0 && (veil>0 || coat>0)) r+=coating(s,p*s->scale,veil,coat);
  return r;
}
