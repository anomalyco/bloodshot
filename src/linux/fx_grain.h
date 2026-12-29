// Shared, coordinate-keyed specialization of bloodshot.Noise.fractal3 for
// ordered field and warp effects. No stream state across jobs or frames.
static unsigned pcg(unsigned input) {
  unsigned v=input*747796405u+2891336453u;
  unsigned u=(v^(v>>((v>>28)+4)))*277803737u;
  return (u>>22)^u;
}
static float clamp_value(float x,float a,float b) {return fmaxf(a,fminf(b,x));}
static uint32_t word(const float *p) {
  return (unsigned)clamp_value(p[0],0,65535) | (unsigned)clamp_value(p[1],0,65535)<<16;
}
static const unsigned hx=0x9e3779b1u, hy=0x85ebca77u, hz=0xc2b2ae3du;
static float knot(unsigned seed, unsigned i) {
  return (pcg(seed^i)>>8)*0x1p-23f-1;
}
static float sheet(unsigned seed, unsigned i, RGB t) {
  float a=(1-t.x)*knot(seed,i)+t.x*knot(seed,i+hx);
  float b=(1-t.x)*knot(seed,i+hy)+t.x*knot(seed,i+hy+hx);
  return (1-t.y)*a+t.y*b;
}
static float fbm(RGB p,unsigned seed,unsigned count) {
  float sum=0, weight=0, amp=1;
  for (unsigned i=0; i<count; ++i) {
    RGB cell=__builtin_elementwise_floor(p), f=p-cell;
    unsigned h=(int)cell.x*hx+(int)cell.y*hy+(int)cell.z*hz;
    RGB t=f*f*f*(f*(f*6-15)+10);
    float v=sheet(seed,h,t);
    if (t.z) v=(1-t.z)*v+t.z*sheet(seed,h+hz,t);
    sum+=amp*v;
    weight+=amp;
    amp*=.5f;
    p*=2;
  }
  return sum/weight;
}
typedef struct {
  Plane a;
  Pixel *dst;
  RGB freq;
  float dx,dy;
  float p0,p1,s0,s1;
  unsigned seed,count,ramp_mode;
  bool warp,transparent,smooth;
} Turbulence;
static float ramp_strength(const Turbulence *u, float coord) {
  float t=clamp_value((coord-u->p0)/(u->p1-u->p0),0.f,1.f);
  if (u->smooth) t=t*t*(3.f-2.f*t);
  return u->s0*(1.f-t)+u->s1*t;
}
static void apply_noise(void *ctx, unsigned y) {
  const Turbulence *u=ctx;
  Plane a=u->a;
  for (int x=0; x<a.w; ++x) {
    int i=y*a.w+x;
    float strength=1.f;
    if (u->warp && u->ramp_mode) {
      strength=ramp_strength(u, u->ramp_mode==2u ? x+.5f : y+.5f);
      if (strength==0.f) { u->dst[i]=a.v[i]; continue; }
    }
    RGB pos=u->freq*(RGB){x+.5f,y+.5f,1};
    float s=u->dx ? fbm(pos,u->seed,u->count) : 0;
    if (u->warp) {
      float t=u->dy ? fbm(pos,u->seed^0x68bc21eb,u->count) : 0;
      float ox=u->dx*s, oy=u->dy*t;
      if (u->ramp_mode && strength!=1.f) { ox*=strength; oy*=strength; }
      float px=x+ox, py=y+oy;
      if (!u->transparent) {
        px=clamp_value(px,0,a.w-1);
        py=clamp_value(py,0,a.h-1);
      }
      u->dst[i]=bilinear(a,px,py);
    } else {
      Pixel c=a.v[i];
      if (c.a>0) a.v[i].rgb=c.rgb*(1-u->dx)+unit(.5f+.5f*s)*(u->dx*c.a);
    }
  }
}
static bool turbulence(Plane a, Pixel *tmp, const float *p) {
  bool warp=p[0]==7;
  Turbulence job={.a=a,.dst=tmp,
                  .freq={1/clamp_value(p[1],1,65536),1/clamp_value(p[2],1,65536),
                         clamp_value(p[3],-65536,65536)},
                  .dx=warp ? clamp_value(p[7],-8192,8192) : unit(p[7]),
                  .dy=warp ? clamp_value(p[8],-8192,8192) : 0,
                  .seed=word(p+4),.count=(unsigned)clamp_value(p[6],0,8),
                  .warp=warp,.transparent=p[9]!=0};
  if (warp && job.count && (job.dx || job.dy)) {
    unsigned mode=p[10]==1.f ? 1u : (p[10]==2.f ? 2u : 0u);
    if (mode && isfinite(p[11]) && isfinite(p[12])) {
      float p0=clamp_value(p[11],-65536.f,65536.f);
      float p1=clamp_value(p[12],-65536.f,65536.f);
      float s0=isfinite(p[13]) ? clamp_value(p[13],0.f,1.f) : 0.f;
      float s1=isfinite(p[14]) ? clamp_value(p[14],0.f,1.f) : 0.f;
      if (fabsf(p1-p0)>1e-6f && !(s0==1.f && s1==1.f)) {
        if (s0==0.f && s1==0.f) return true;
        job.ramp_mode=mode;
        job.p0=p0; job.p1=p1;
        job.s0=s0; job.s1=s1;
        job.smooth=p[15]!=0.f;
      }
    }
  }
  if (job.count && (job.dx || job.dy)) {
    bs_rows(a.h, apply_noise, &job);
    if (warp) memcpy(a.v,tmp,a.w*a.h*sizeof(Pixel));
  }
  return true;
}

// Three independent triangular variates per cell. The L2 normalization
// keeps each lane at unit variance despite bilinear reconstruction.
static RGB grains(unsigned seed, unsigned i) {
  unsigned a=pcg(seed^i), b=pcg(seed^0x6c8e9cf5u^i);
  RGB delta;
  for (int k=0; k<3; ++k) {
    delta[k]=(float)(a&1023)-(float)(b&1023);
    a>>=10;
    b>>=10;
  }
  return delta*.00239208097f;
}
static RGB emulsion(float x,float y,unsigned seed) {
  int i=floorf(x), j=floorf(y);
  unsigned h=i*hx+j*hy;
  x-=i;
  y-=j;
  RGB a=(1-x)*grains(seed,h)+x*grains(seed,h+hx);
  RGB b=(1-x)*grains(seed,h+hy)+x*grains(seed,h+hy+hx);
  return ((1-y)*a+y*b)/sqrtf((1-2*x*(1-x))*(1-2*y*(1-y)));
}
typedef struct {
  Plane a;
  const float *p;
  unsigned seed;
  float fine, coarse, size;
} Grain;
static void apply_grain(void *ctx, unsigned row) {
  const Grain *g=ctx;
  const float *p=g->p;
  Pixel *out=g->a.v+row*g->a.w;
  for (int i=0; i<g->a.w; ++i) {
    Pixel c=out[i];
    if (c.a<=0) {out[i]=(Pixel){0}; continue;}
    RGB rgb=c.rgb/c.a;
    float lo=minimum(rgb), hi=maximum(rgb);
    if (lo<0 || hi>1) continue;
    RGB room={fminf(rgb.x,1-rgb.x),fminf(rgb.y,1-rgb.y),fminf(rgb.z,1-rgb.z)};
    if (maximum(room)<=0) continue;
    float u=(i+.5f)*g->size,v=(row+.5f)*g->size;
    float x=.92387953f*u-.38268343f*v, z=.92387953f*v+.38268343f*u;
    RGB n=g->fine*emulsion(x,z,g->seed);
    if (g->coarse) {
      x=(.79335334f*u+.60876143f*v)/2.4f;
      z=(.79335334f*v-.60876143f*u)/2.4f;
      n+=g->coarse*emulsion(x,z,g->seed^0xb5297a4du);
    }
    float y=hi, t=y/(y+.18f);
    float w=sqrtf(y/.18f)*(1-p[8]+p[8]*4*t*(1-t));
    w*=(1-p[6]*(1-smooth(y,.18f)))*(1-p[7]*smooth(y-.18f,.82f));
    RGB dye={n.y,-(.2126f*n.y+.0722f*n.z)/.7152f,n.z};
    RGB delta=(p[2]*n.x+p[3]*dye)*(p[1]*w);
    RGB lim={clamp_value(delta.x,-room.x,room.x),
             clamp_value(delta.y,-room.y,room.y),
             clamp_value(delta.z,-room.z,room.z)};
    out[i].rgb+=lim*c.a;
  }
}
static bool film_grain(Plane a,const float *p) {
  for (int i=1; i<=12; ++i) {
    float top=i>=9 ? 65535 : i==4 ? 4 : (i==2 || i==3) ? .08f : 1;
    if (p[i]<(i==4 ? .6f : 0) || p[i]>top || (i>=9 && floorf(p[i])!=p[i]))
      return reject("invalid film grain parameters");
  }
  if (!p[1] || (!p[2] && !p[3])) return true;
  Grain job={a,p,word(p+9)^word(p+11),sqrtf(1-p[5]),sqrtf(p[5]),1/p[4]};
  bs_rows(a.h,apply_grain,&job);
  return true;
}
