// Exact exposure integral of the bilinear interpolant along a line. Sort
// the crossings of pixel centres once. Inside each cell, the tent-product
// weight is quadratic: its mean is midpoint + mixed term * (span^2/12).
typedef struct {
  int x,y;
  float weight;
} LineTap;
typedef struct {
  Plane src;
  Pixel *dst;
  bool clamp;
  int count;
  LineTap taps[928];
} Line;
static int by_time(const void *left,const void *right) {
  double a=*(const double *)left,b=*(const double *)right;
  return (a>b)-(a<b);
}
static void deposit(Line *u,int x,int y,double value) {
  if (value<=0) return;
  for (int i=u->count-1;i>=0;--i) {
    LineTap *t=&u->taps[i];
    if (x==t->x && y==t->y) {
      t->weight+=(float)value;
      return;
    }
  }
  u->taps[u->count++]=(LineTap){x,y,(float)value};
}
static void sweep(void *context,unsigned y) {
  const Line *u=context;
  int width=u->src.w;
  if (width<=0) return;
  Pixel *restrict row=u->dst+y*width;
  memset(row,0,width*sizeof(Pixel));
  // Add a whole scanline at a time. Handle clamping only at the rim.
  for (int i=0;i<u->count;++i) {
    LineTap t=u->taps[i];
    int sy=(int)y+t.y;
    if (!u->clamp && (unsigned)sy>=(unsigned)u->src.h) continue;
    const Pixel *restrict src=u->src.v+bound(sy,u->src.h)*width;
    int lo=bound(-t.x,width+1), hi=bound(width-t.x,width+1);
    if (u->clamp) {
      Pixel left=t.weight*src[0], right=t.weight*src[width-1];
      for (int j=0;j<lo;++j)
        row[j]+=left;
      for (int j=hi;j<width;++j)
        row[j]+=right;
    }
    for (int j=lo;j<hi;++j)
      row[j]+=t.weight*src[j+t.x];
  }
}
static bool directional(Plane a,Pixel *tmp,const float *p) {
  double length=fmin(160,p[1]);
  if (length<=0) return true;
  double angle=remainder(p[2],360),bias=clamp_value(p[3],-1,1);
  if (angle>=90) {angle-=180; bias=-bias;}
  else if (angle < -90) {angle+=180; bias=-bias;}
  double dx=angle==-90 ? 0 : cos(angle*(3.14159265358979323846/180)),dy=sin(angle*(3.14159265358979323846/180));
  double begin=-.5*length*(1+bias),end=.5*length*(1-bias);
  // At most length*(abs(dx)+abs(dy)) + 2 interior events. No more
  // than 231 spans and four possibly new weights per span.
  double time[232]={begin,end};
  int n=2;
  for (int k=0;k<2;++k) {
    double slope=k ? dy : dx;
    if (!slope) continue;
    for (int i=-160;i<=160;++i) {
      double t=i/slope;
      if (t>begin && t<end) time[n++]=t;
    }
  }
  qsort(time,n,sizeof(double),by_time);
  Line u={.src=a,.dst=tmp,.clamp=!p[4]};
  for (int i=1;i<n;++i) {
    double dt=time[i]-time[i-1], mid=.5*(time[i]+time[i-1]);
    double px=dx*mid,py=dy*mid;
    int x=floor(px),y=floor(py);
    double f=px-x,g=py-y,k=dx*dy*dt*dt/12,m=dt/length;
    deposit(&u,x,  y,  m*((1-f)*(1-g)+k));
    deposit(&u,x+1,y,  m*(   f *(1-g)-k));
    deposit(&u,x,  y+1,m*((1-f)*   g -k));
    deposit(&u,x+1,y+1,m*(   f *   g +k));
  }
  bs_rows(a.h,sweep,&u);
  memcpy(a.v,tmp,a.w*a.h*sizeof(Pixel));
  return true;
}
