// Display-referred layer glow, independent of the signed optical scatter
// of the linear renderer. Preserve the dry image and fit brightness, the
// intermediate rows and all octave levels in the existing RGBA scratch.
typedef struct {
  float *v;
  int w,h;
} Luma;
typedef struct {
  Plane a;
  Luma fine,coarse,rows;
  float threshold,knee,weight,intensity,falloff,mix;
  int pad_x,pad_y;
  Pixel tint;
} Pyramid;
static const float binomial[]={1,6,15,20,15,6,1};
static void glow_across(void *context,unsigned y) {
  const Pyramid *s=context;
  Luma in=s->fine;
  float *v=in.v+y*in.w;
  if (s->a.v) {
    // In associated units so even near-zero coverage is well behaved.
    for (int x=0;x<in.w;++x) {
      Pixel c=s->a.v[y*in.w+x];
      float d=fminf(c.a,maximum(c.rgb))-c.a*s->threshold;
      float k=c.a*s->knee, t=clamp_value(d+k,0,2*k);
      v[x]=fmaxf(d,t*t/fmaxf(4*k,1e-20f));
    }
  }
  for (int i=0;i<s->rows.w;++i) {
    float h=0;
    for (int k=0;k<7;++k) {
      int j=2*i-s->pad_x+k-3;
      if ((unsigned)j<(unsigned)in.w) h+=binomial[k]*v[j];
    }
    s->rows.v[y*s->rows.w+i]=h;
  }
}
static void glow_reduce(void *context,unsigned y) {
  const Pyramid *s=context;
  float *out=s->coarse.v+y*s->coarse.w;
  memset(out,0,s->coarse.w*sizeof(float));
  for (int k=0;k<7;++k) {
    int j=2*(int)y-s->pad_y+k-3;
    if ((unsigned)j>=(unsigned)s->rows.h) continue;
    const float *h=s->rows.v+j*s->rows.w;
    for (int i=0;i<s->coarse.w;++i)
      out[i]+=binomial[k]*(1.f/4096)*h[i];
  }
}
static float glow_expand(Luma src,int x,int y) {
  static const float parity[2][4]={{6,20,6,0},{1,15,15,1}};
  float total=0;
  for (int j=0;j<4;++j) {
    int r=y/2-1+j;
    if ((unsigned)r>=(unsigned)src.h) continue;
    float v=0;
    for (int i=0;i<4;++i) {
      int t=x/2-1+i;
      if ((unsigned)t<(unsigned)src.w) v+=src.v[r*src.w+t]*parity[x&1][i];
    }
    total+=parity[y&1][j]*v;
  }
  return total*(1.f/1024);
}
static void glow_merge(void *context,unsigned y) {
  const Pyramid *s=context;
  for (int x=0;x<s->fine.w;++x) {
    float light=glow_expand(s->coarse,x+s->pad_x,y+s->pad_y);
    unsigned i=y*s->fine.w+x;
    if (s->a.v) {
      Pixel dry=s->a.v[i],c=dry;
      for (int k=0;k<3;++k)
        c[k]=clamp_value(c[k],0,c.a);
      light*=s->intensity;
      Pixel wet=c+(1-c)*s->tint*powf(light/(1+light),s->falloff);
      s->a.v[i]=(1-s->mix)*dry+s->mix*wet;
    } else {
      s->fine.v[i]=s->fine.v[i]*(1-s->weight)+s->weight*light;
    }
  }
}
static void glow_rows(int w,int h,RowFn fn,Pyramid *s) {
  if (w*h>=32768) bs_rows(h,fn,s);
  else for (int y=0;y<h;++y)
    fn(s,y);
}
static bool layer_glow(Plane a,Pixel *tmp,const float *p,float mix) {
  float r=clamp_value(p[7],0,512),octaves=.5f*log2f(1+r*r*.25f);
  Pixel tint={unit(p[3]),unit(p[4]),unit(p[5]),0};
  tint.a=maximum(tint.rgb);
  tint*=unit(p[6]);
  float threshold=unit(p[1]),knee=clamp_value(p[2],0,threshold);
  if (!octaves || !tint.a || p[9]<=0 || (threshold==1 && !knee)) return true;
  Pyramid s={.a=a,.threshold=threshold,.knee=knee,.tint=tint,.mix=mix,
             .falloff=clamp_value(p[10],.5f,2),.intensity=fminf(p[9],16)*fminf(1,octaves)};
  // Same guard widths and cutoff as the packed Metal atlas, including
  // odd dimensions. Here the tiles are stored consecutively without gaps.
  int pad_x=bound(a.w/24,4),pad_y=bound(a.h/24,4),w=a.w,h=a.h;
  float *memory=(float *)tmp, *atlas=memory+2*w*h;
  Luma grid[9]={{memory,w,h}};
  float weight[8],energy=1,ratio=exp2f(1-2*unit(p[8]));
  int n=0,x=0,y=0,row=0;
  while (n<8 && n<octaves) {
    w=(w+1)/2; h=(h+1)/2;
    int cols=w+2*pad_x, lines=h+2*pad_y;
    if (x+cols>a.w) {
      x=0;
      y+=row;
      row=0;
    }
    if (y+lines>a.h) break;
    weight[n]=energy*fminf(1,octaves-n);
    s.pad_x=n ? pad_x : 2*pad_x;
    s.pad_y=n ? pad_y : 2*pad_y;
    s.fine=grid[n];
    s.coarse=grid[++n]=(Luma){atlas,cols,lines};
    s.rows=(Luma){memory+a.w*a.h,cols,s.fine.h};
    glow_rows(cols,s.rows.h,glow_across,&s);
    glow_rows(cols,lines,glow_reduce,&s);
    s.a.v=NULL;
    atlas+=cols*lines;
    energy*=ratio;
    x+=cols;
    if (row<lines) row=lines;
    if (w==1 && h==1) break;
  }
  float total=0;
  while (n) {
    s.coarse=grid[n--];
    s.fine=grid[n];
    total+=weight[n];
    if (n) s.weight=total/(total+weight[n-1]);
    else {
      s.pad_x=2*pad_x;
      s.pad_y=2*pad_y;
      s.a=a;
    }
    glow_rows(s.fine.w,s.fine.h,glow_merge,&s);
  }
  return true;
}
