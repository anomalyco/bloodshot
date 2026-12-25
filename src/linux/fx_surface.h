// Regular tracked grid, triangles share snapped screen-space vertices.
// Sided edges use the top-left convention. Evaluate the homogeneous
// gradients analytically, so helper lanes never cross the projective pole.
typedef struct {
  GridPoint origin;
  RGB stepX,stepY,base,b,c;
  double ax,ay,bx,by,det,idet;
  int x0,x1,y0,y1;
  bool edge[3];
} Face;
typedef struct {
  Plane a;
  Pixel *dst;
  float x,y,w,h,x0,x1,y0,y1;
  Face faces[2*16*16];
  int count;
  bool folded;
} Warp;
static bool inclusive(GridPoint a,GridPoint b) {
  return b.y<a.y || (b.y==a.y && b.x>a.x);
}
static RGB stq(GridPoint a) {return (RGB){a.u,a.v,a.q};}
static void add_face(Warp *u,GridPoint a,GridPoint b,GridPoint c) {
  double ax=(double)b.x-a.x,ay=(double)b.y-a.y,bx=(double)c.x-a.x,by=(double)c.y-a.y;
  double det=ax*by-ay*bx;
  if (det<=0) {u->folded=true; return;}
  int x0=fmax(0,ceil(fmin(a.x,fmin(b.x,c.x))-.5)),x1=fmin(u->a.w-1,floor(fmax(a.x,fmax(b.x,c.x))-.5));
  int y0=fmax(0,ceil(fmin(a.y,fmin(b.y,c.y))-.5)),y1=fmin(u->a.h-1,floor(fmax(a.y,fmax(b.y,c.y))-.5));
  if (x1<x0 || y1<y0) return;
  RGB s=stq(b)-stq(a),t=stq(c)-stq(a);
  Face *f=u->faces+u->count++;
  *f=(Face){.origin=a,.base=stq(a),.b=stq(b),.c=stq(c),.x0=x0,.x1=x1,.y0=y0,.y1=y1,
            .ax=ax,.ay=ay,.bx=bx,.by=by,.det=det,.idet=1.0/det,
            .edge={inclusive(a,b),inclusive(b,c),inclusive(c,a)}};
  for (int k=0;k<3;++k) {
    f->stepX[k]=(by*s[k]-ay*t[k])/det;
    f->stepY[k]=(ax*t[k]-bx*s[k])/det;
  }
}
static Pixel surface_tap(const Warp *u,float x,float y) {
  float s=clamp_value(x,u->x0,u->x1),t=clamp_value(y,u->y0,u->y1);
  return bilinear(u->a,s,t);
}
static Pixel surface_filter(const Warp *u,const Face *f,double l,double r,double idet) {
  // Use convex weights rather than extrapolating from a far-away origin.
  // A small determinant or very oblique face can magnify gradient error.
  RGB h=f->base*(float)(1-(l+r)*idet);
  h+=f->b*(float)(l*idet)+f->c*(float)(r*idet);
  float iz=1.f/h.z,s=h.x*iz,t=h.y*iz,x=u->x+s*u->w,y=u->y+t*u->h;
  float uw=u->w*iz,uh=u->h*iz;
  float dx=(f->stepX.x-s*f->stepX.z)*uw,dy=(f->stepX.y-t*f->stepX.z)*uh;
  float ex=(f->stepY.x-s*f->stepY.z)*uw,ey=(f->stepY.y-t*f->stepY.z)*uh;
  float span=fmaxf(dx*dx+dy*dy,ex*ex+ey*ey);
  if (span<=4) return surface_tap(u,x,y);
  Pixel box=0;
  for (int i=0;i<4;++i) {
    float a=i&1 ? .25f : -.25f,b=i&2 ? .25f : -.25f;
    box+=surface_tap(u,x+a*dx+b*ex,y+a*dy+b*ey)*.25f;
  }
  if (span>=5.0625f) return box;
  float k=smooth(span-4,1.0625f);
  return k*box+(1-k)*surface_tap(u,x,y);
}
static inline void clip_edge(double e0, double de, bool inc, int *lo, int *hi) {
  if (de == 0.0) {
    if (e0 < 0.0 || (e0 == 0.0 && !inc)) *hi = *lo - 1;
    return;
  }
  double t = -e0 / de;
  if (de > 0.0) {
    if (t > (double)*hi + 1.0) { *hi = *lo - 1; return; }
    int k = t <= (double)*lo ? *lo : (int)floor(t);
    while (k <= *hi && (e0 + k * de < 0.0 || (e0 + k * de == 0.0 && !inc))) k++;
    if (k > *lo) *lo = k;
  } else {
    if (t < (double)*lo - 1.0) { *hi = *lo - 1; return; }
    int k = t >= (double)*hi ? *hi : (int)ceil(t);
    while (k >= *lo && (e0 + k * de < 0.0 || (e0 + k * de == 0.0 && !inc))) k--;
    if (k < *hi) *hi = k;
  }
}
static inline bool edge_ok(const Face *f, double det, double bc, double cc) {
  double ac = det - bc - cc;
  return !(cc < 0 || ac < 0 || bc < 0 || (!cc && !f->edge[0]) || (!ac && !f->edge[1]) || (!bc && !f->edge[2]));
}
static void surface_row(void *context,unsigned row) {
  const Warp *u=context;
  Pixel *restrict dst=u->dst+row*u->a.w;
  memset(dst,0,u->a.w*sizeof(Pixel));
  for (int j=0;j<u->count;++j) {
    const Face *f=u->faces+j;
    if ((int)row<f->y0 || (int)row>f->y1) continue;
    double y=row+.5-f->origin.y;
    double det=f->det, idet=f->idet;
    double x0=.5-f->origin.x;
    double bc0=x0*f->by-y*f->bx, cc0=y*f->ax-x0*f->ay, ac0=det-bc0-cc0;
    int lo=f->x0, hi=f->x1;
    clip_edge(cc0, -f->ay, f->edge[0], &lo, &hi);
    if (lo>hi) continue;
    clip_edge(bc0, f->by, f->edge[2], &lo, &hi);
    if (lo>hi) continue;
    clip_edge(ac0, f->ay-f->by, f->edge[1], &lo, &hi);
    if (lo>hi) continue;
    // Widen by 1 px and tighten with exact edge math so clip_edge rounding cannot flip a boundary pixel.
    if (lo>f->x0) lo--;
    if (hi<f->x1) hi++;
    while (lo<=hi) {
      double x=lo+.5-f->origin.x;
      if (edge_ok(f, det, x*f->by-y*f->bx, y*f->ax-x*f->ay)) break;
      lo++;
    }
    while (hi>=lo) {
      double x=hi+.5-f->origin.x;
      if (edge_ok(f, det, x*f->by-y*f->bx, y*f->ax-x*f->ay)) break;
      hi--;
    }
    for (int i=lo;i<=hi;++i) {
      double x=i+.5-f->origin.x;
      double bc=x*f->by-y*f->bx,cc=y*f->ax-x*f->ay;
      dst[i]=surface_filter(u,f,bc,cc,idet);
    }
  }
}
static bool fits(double a,double b,double m) {return fmin(a,b)<=m-fmax(a,b);}
static bool surface_warp(Plane a,Pixel *tmp,const float *p,const FxInputs *in) {
  FxPatch grid;
  const char *error=bs_bind_patch(in ? in->grids : NULL,p,&grid);
  if (error) return reject(error);
  if (!fits(p[4],p[6],a.w) || !fits(p[5],p[7],a.h)) return reject("surface aperture outside canvas");
  float x=p[4]-.5f,y=p[5]-.5f,w=p[6],h=p[7];
  Warp u={.a=a,.dst=tmp,.x=x,.y=y,.w=w,.h=h};
  u.x0=clamp_value(x+fminf(.5f,.5f*w),0,a.w-1); u.x1=clamp_value(x+w-.5f,u.x0,a.w-1);
  u.y0=clamp_value(y+fminf(.5f,.5f*h),0,a.h-1); u.y1=clamp_value(y+h-.5f,u.y0,a.h-1);
  unsigned n=grid.cols;
  for (unsigned r=0;r<grid.rows-1;++r)
    for (unsigned c=0;c<n-1;++c) {
      GridPoint *g=grid.points+r*n+c;
      add_face(&u,g[0],g[1],g[n+1]);
      add_face(&u,g[0],g[n+1],g[n]);
    }
  if (u.folded) return reject("degenerate quantized surface triangle");
  bs_rows(a.h,surface_row,&u);
  memcpy(a.v,tmp,a.w*a.h*sizeof(Pixel));
  return true;
}
