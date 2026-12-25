// Clip-space windows evaluate the actual signed distance in pixels; the
// feather is independent of aspect. Frames instead integrate pixel areas.
typedef struct {
  Plane a;
  float x, y, w, h, r;
  float cs, sn, inner, outer, expand, opacity;
  bool invert, box;
  Pixel border;
  float width, shadow, dx, dy, soft;
} Window;
static float norm2(float x,float y) {return sqrtf(x*x+y*y);}
static float box_sdf(float x,float y,float w,float h,float r) {
  x=fabsf(x)-w+r;
  y=fabsf(y)-h+r;
  return norm2(fmaxf(0,x),fmaxf(0,y))+fminf(0,fmaxf(x,y))-r;
}
static float ellipse_sdf(float x,float y,float a,float b,float reach) {
  if (a==b) return norm2(x,y)-a;
  if (a<b) {
    float r=a,t=x;
    a=b;
    b=r;
    x=y;
    y=t;
  }
  float bound=norm2(x*(b/a),y)-b;
  if (fabsf(bound)>=reach) return bound;
  // Find the closest point in the folded quadrant. Parameterize by
  // tan(theta/2) as on Metal; the derivative of squared distance has
  // one negative-to-positive crossing (including the major-axis case).
  float k=(a-b)*(a+b), l=a*x-k, u=a*x+k, v=b*y, left=0, right=1;
  for (int i=0;i<23;++i) {
    float t=(left+right)*.5f;
    if (2*t*(l+t*t*u) < v*(1-t*t*t*t)) left=t;
    else right=t;
  }
  float t=(left+right)*.5f;
  return copysignf(norm2(x-a*(1-t*t)/(1+t*t), y-2*b*t/(1+t*t)),bound);
}
static void cut_row(void *context,unsigned y) {
  const Window *u=context;
  float reach=fabsf(u->expand)+fmaxf(u->inner,u->outer);
  for (int x=0;x<u->a.w;++x) {
    float c=0;
    if (u->w && u->h) {
      float i=x+.5f-u->x, j=y+.5f-u->y;
      float s=fabsf(i*u->cs+j*u->sn), t=fabsf(j*u->cs-i*u->sn);
      float d=(u->box ? box_sdf(s,t,u->w,u->h,u->r) : ellipse_sdf(s,t,u->w,u->h,reach))-u->expand;
      float w=d<0 ? u->inner : u->outer;
      c=smooth(w-d,2*w);
    }
    Pixel *v=u->a.v+y*u->a.w+x;
    *v*=u->opacity*(u->invert ? 1-c : c);
    if (v->a<=0) *v=(Pixel){0};
  }
}
static bool shape_mask(Plane a,const float *p) {
  double angle=remainder(p[6],360)*(3.14159265358979323846/180);
  float w=clamp_value(p[4],0,65536),h=clamp_value(p[5],0,65536);
  Window u={.a=a,.x=clamp_value(p[2],-65536,65536),.y=clamp_value(p[3],-65536,65536),
            .w=w,.h=h,.r=clamp_value(p[7],0,fminf(w,h)),.cs=cos(angle),.sn=sin(angle),
            .inner=clamp_value(p[9],.5f,65536),.outer=clamp_value(p[10],.5f,65536),
            .expand=clamp_value(p[8],-65536,65536),.opacity=unit(p[12]),.invert=p[11],.box=p[1]};
  bs_rows(a.h,cut_row,&u);
  return true;
}
// Clip to the bounding rectangle first. Integrate the circular segment
// along the flatter of the two projections only for actual corner pixels.
static float corner_area(float x0,float x1,float y0,float y1,float cx,float cy,float r) {
  float step=(y1-y0)/16, sum=0;
  for (int i=0;i<16;++i) {
    float y=fmaxf(0,fabsf(y0+(i+.5f)*step)-cy);
    float x=cx+sqrtf(fmaxf(0,(r-y)*(r+y)));
    sum+=fmaxf(0,fminf(x1,x)-fmaxf(x0,-x));
  }
  return sum*step;
}
static float coverage(float x,float y,float w,float h,float r) {
  float x0=fmaxf(-w,x-.5f),x1=fminf(w,x+.5f),y0=fmaxf(-h,y-.5f),y1=fminf(h,y+.5f);
  if (x1<=x0 || y1<=y0) return 0;
  float rect=(x1-x0)*(y1-y0), sx=w-r, sy=h-r, dx=fabsf(x)-sx,dy=fabsf(y)-sy;
  if (!r || dx<=-.5f || dy<=-.5f) return rect;
  float d=norm2(fmaxf(0,dx),fmaxf(0,dy))-r;
  if (d<-.708f) return rect;
  if (d>.708f) return 0;
  return fminf(rect,dy>dx ? corner_area(y0,y1,x0,x1,sy,sx,r) : corner_area(x0,x1,y0,y1,sx,sy,r));
}
static void frame_row(void *context,unsigned y) {
  const Window *u=context;
  for (int x=0;x<u->a.w;++x) {
    Pixel *v=u->a.v+y*u->a.w+x;
    float i=x+.5f-u->x, j=y+.5f-u->y, w=u->width;
    float area=coverage(i,j,u->w,u->h,u->r), ink=0;
    if (area && w && u->border.a) {
      float inside=coverage(i,j,u->w-w,u->h-w,fmaxf(0,u->r-w));
      ink=fmaxf(0,area-inside)*u->border.a;
    }
    *v*=area-ink;
    v->rgb+=u->border.rgb*ink;
    v->a+=ink;
    if (u->shadow && v->a<1) {
      i-=u->dx; j-=u->dy;
      float d=box_sdf(i,j,u->w,u->h,u->r), span=fmaxf(1,u->soft);
      float c=smooth(span-d,2*span);
      if (u->soft<1) c=u->soft*c+(1-u->soft)*coverage(i,j,u->w,u->h,u->r);
      v->a+=(1-v->a)*u->shadow*c;
    }
  }
}
static bool frame(Plane a,const float *p) {
  if (fabsf(p[1])>65536 || fabsf(p[2])>65536 || p[3]<=0 || p[3]>65536 || p[4]<=0 || p[4]>65536) {
    memset(a.v,0,a.w*a.h*sizeof(Pixel));
    return true;
  }
  float w=p[3]*.5f,h=p[4]*.5f,m=fminf(w,h);
  Window u={.a=a,.x=p[1]+w,.y=p[2]+h,.w=w,.h=h,.r=clamp_value(p[5],0,m),
            .border={unit(p[7]),unit(p[8]),unit(p[9]),unit(p[10])},
            .width=clamp_value(p[6],0,m),.shadow=unit(p[11]),.soft=clamp_value(p[14],0,512),
            .dx=clamp_value(p[12],-65536,65536),.dy=clamp_value(p[13],-65536,65536)};
  bs_rows(a.h,frame_row,&u);
  return true;
}
