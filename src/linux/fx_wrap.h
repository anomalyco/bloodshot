// Exposed-light transfer in painter coordinates. Sample the backdrop
// through the forward layer pose *before* the stack composite inverse.
// The two filters have independent supports and normalizations.
typedef float Pair __attribute__((ext_vector_type(2)));
typedef struct {
  Plane src,back;
  Pixel *light;
  Pair *mass,weight[65];
  float ax,ay,bx,by,xx,xy,yx,yy;
  float strength,slope;
  int reach;
  bool lighten,matte;
} Wrap;
static void wrap_raster(void *context,unsigned y) {
  const Wrap *u=context;
  const int tile=256, w=u->src.w;
  for (int col=0;col<w;col+=tile) {
    Pixel donor[tile+128];
    Pair cover[tile+128];
    int n=w-col<tile ? w-col : tile;
    // Include the halo in this strip; clamp to the foreground edge,
    // not the edge of the possibly translated/scaled background.
    for (int i=0;i<n+2*u->reach;++i) {
      int x=bound(col+i-u->reach,w);
      float a=unit(u->src.v[y*w+x].a);
      cover[i]=(Pair){1-a,a};
      Pixel d=0;
      if (a<1) {
        float s=x+.5f-u->ax,t=y+.5f-u->ay;
        d=bilinear(u->back,u->bx+u->xx*s+u->xy*t-.5f,u->by+u->yx*s+u->yy*t-.5f);
      }
      donor[i]=d.a>0 ? (1-a)*d : (Pixel){0};
    }
    for (int i=0;i<n;++i) {
      int c=i+u->reach, at=y*w+col+i;
      Pair m=cover[c]*u->weight[0];
      Pixel v=donor[c]*u->weight[0].x;
      for (int k=1;k<=u->reach;++k) {
        m+=(cover[c-k]+cover[c+k])*u->weight[k];
        v+=(donor[c-k]+donor[c+k])*u->weight[k].x;
      }
      u->mass[at]=m;
      u->light[at]=v;
    }
  }
}
enum { WRAP_BAND=16, WRAP_TILE=64 };
static void wrap_transfer(void *context,unsigned band) {
  const Wrap *u=context;
  int w=u->src.w,h=u->src.h;
  int y0=(int)(band*WRAP_BAND), y1=y0+WRAP_BAND<h ? y0+WRAP_BAND : h;
  Pair m[WRAP_TILE];
  Pixel v[WRAP_TILE];
  for (int col=0;col<w;col+=WRAP_TILE) {
    int n=w-col<WRAP_TILE ? w-col : WRAP_TILE;
    for (int y=y0;y<y1;++y) {
      Pixel *src=u->src.v+(size_t)y*w+col;
      uint8_t idx[WRAP_TILE];
      int live=0;
      for (int i=0;i<n;++i)
        if (src[i].a>0) idx[live++]=(uint8_t)i;
      if (!live) continue;
      const Pair *m0=u->mass+(size_t)y*w+col;
      const Pixel *l0=u->light+(size_t)y*w+col;
      Pair w0=u->weight[0];
      if (live*2>=n) {
        for (int i=0;i<n;++i) {
          m[i]=m0[i]*w0;
          v[i]=l0[i]*w0.x;
        }
        for (int k=1;k<=u->reach;++k) {
          size_t lo=(size_t)bound(y-k,h)*w+col, hi=(size_t)bound(y+k,h)*w+col;
          const Pair *ml=u->mass+lo, *mr=u->mass+hi;
          const Pixel *ll=u->light+lo, *lr=u->light+hi;
          Pair wk=u->weight[k];
          for (int i=0;i<n;++i) {
            m[i]+=(ml[i]+mr[i])*wk;
            v[i]+=(ll[i]+lr[i])*wk.x;
          }
        }
      } else {
        for (int t=0;t<live;++t) {
          int i=idx[t];
          m[i]=m0[i]*w0;
          v[i]=l0[i]*w0.x;
        }
        for (int k=1;k<=u->reach;++k) {
          size_t lo=(size_t)bound(y-k,h)*w+col, hi=(size_t)bound(y+k,h)*w+col;
          const Pair *ml=u->mass+lo, *mr=u->mass+hi;
          const Pixel *ll=u->light+lo, *lr=u->light+hi;
          Pair wk=u->weight[k];
          for (int t=0;t<live;++t) {
            int i=idx[t];
            m[i]+=(ml[i]+mr[i])*wk;
            v[i]+=(ll[i]+lr[i])*wk.x;
          }
        }
      }
      for (int t=0;t<live;++t) {
        int i=idx[t];
        Pixel c=src[i];
        float edge=unit(2*(c.a-m[i].y));
        if (edge<4e-6f) edge=0;
        float amount=u->strength*edge/(edge+(1-edge)*u->slope);
        // Do not divide out the opacity of the backdrop. The same donor
        // painted with 50% coverage transfers half the energy, not all of it.
        float gain=amount/fmaxf(1.f/32,fmaxf(m[i].x,v[i].a));
        RGB delta=c.a*v[i].rgb-c.rgb*v[i].a;
        if (u->lighten)
          for (int k=0;k<3;++k)
            delta[k]=fmaxf(0,delta[k]);
        if (u->matte) c.rgb=(RGB)(c.a*gain*v[i].a);
        else c.rgb+=gain*delta;
        src[i]=c;
      }
    }
  }
}
static float wrap_scale(float x) {
  return fabsf(x)>=.001f ? x : x<0 ? -.001f : .001f;
}
static bool light_wrap(Plane a,Pixel *tmp,const float *p,const FxInputs *inputs) {
  if (!inputs || !inputs->backdrop) return reject("light_wrap requires a painter backdrop and layer pose");
  float radius=clamp_value(p[2],0,64),edge=clamp_value(p[3],0,64);
  float strength=edge ? unit(p[1])*unit(radius) : 0;
  if (!strength && !p[6]) return true;
  const float *pose=inputs->forward;
  Wrap u={.src=a,.back={(Pixel *)inputs->backdrop,a.w,a.h},.light=tmp,
          .slope=exp2f(-2*clamp_value(p[4],-1,1)),.reach=ceilf(fmaxf(radius,edge)),
          .strength=strength,.lighten=p[5],.matte=p[6],.ax=pose[5],.ay=pose[6],
          .bx=pose[5]+pose[0],.by=pose[6]+pose[1]};
  if (pose[14]==1) {
    u.xx=pose[10];
    u.xy=pose[11];
    u.yx=pose[12];
    u.yy=pose[13];
  } else {
    float angle=pose[4]*.01745329252f,c=cosf(angle),s=sinf(angle);
    float x=wrap_scale(pose[2]),y=wrap_scale(pose[3]);
    u.xx=c*x;
    u.xy=-s*y;
    u.yx=s*x;
    u.yy=c*y;
  }
  for (int k=0;k<2;++k) {
    float sum=0;
    for (int i=0;i<=u.reach;++i) {
      float t=i/(1+(k ? edge : radius)),v=fmaxf(0,1-t*t);
      u.weight[i][k]=v*v;
      sum+=(i ? 2 : 1)*v*v;
    }
    for (int i=0;i<=u.reach;++i)
      u.weight[i][k]/=sum;
  }
  u.mass=malloc(a.w*a.h*sizeof(Pair));
  if (!u.mass) return reject("cannot allocate light wrap field");
  bs_rows(a.h,wrap_raster,&u);
  bs_rows((unsigned)(a.h+WRAP_BAND-1)/WRAP_BAND,wrap_transfer,&u);
  free(u.mass);
  return true;
}
