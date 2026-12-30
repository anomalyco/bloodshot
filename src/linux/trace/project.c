// Reproject in the prior camera, at the prior pose of both endpoints.
// No grid velocity approximation: reflected subjects can travel farther
// than the search window, or be behind the plane of the real camera.
#include "history.h"
#include "air.h"

typedef struct {
  Guide g;
  Echo echo;
  V expected;
  float depth;
} Match;
static V in_pose(const World *w,unsigned id,V local) {
  return point(at_time(w->objects+id,.5f),local);
}
static V2 screen(Lens l,V p,int w,int h) {
  V q=p-l.eye;
  float z=dot(l.fwd,q);
  if (z<=0) return (V2){-2,-2};
  return (V2){(w-1)*.5f,(h-1)*.5f}+(V2){dot(l.right,q),-dot(l.up,q)}*(h/(2*z*l.slope));
}
static V virtual_hit(const World *w,Guide g,Echo echo,V n) {
  Pose front=at_time(w->objects+g.id,.5f);
  V real=in_pose(w,echo.target,echo.local);
  if (echo.kind==Transmit) return real+mul(front.b,echo.displacement);
  return real-2*dot(real-point(front,g.local),n)*n;
}
static V prior_normal(const Merge *m,Guide g) {
  Pose pose=at_time(m->e->world->objects+g.id,.5f);
  V local=project(pose.b,g.normal);
  return unit(mul(dual(at_time(m->past->objects+g.id,.5f).b),local));
}
static V2 location(const Merge *m,Match *match,int x,int y) {
  int w=m->e->width,h=m->e->height;
  Lens old=m->prior->lens;
  Guide g=match->g;
  Echo b=match->echo;
  V anchor=in_pose(m->past,g.id,g.local);
  match->depth=dot(old.fwd,anchor-old.eye);
  match->expected=prior_normal(m,g);
  if (b.kind!=Diffuse) {
    if (b.target!=Gap)
      return screen(old,virtual_hit(m->past,g,b,match->expected),w,h);
    // The principal ray passed beside an edge, but the pixel still collects
    // glossy/AA light from it. Extend the nearest virtual motion *vector*,
    // not colour or visibility, a few pixels into the missing footprint.
    for (int r=1;r<=4;r++)
      for (int j=-r;j<=r;j++)
        for (int i=-r;i<=r;i++) {
      int a=x+i,c=y+j;
      if ((abs(j)!=r && abs(i)!=r) || a<0 || a>=w || c<0 || c>=h) continue;
      unsigned q=a+w*c;
      Echo next=m->current->echo[q];
      if (next.kind!=b.kind || next.target==Gap) continue;
      Guide z=m->current->guide[q];
      if (g.id!=z.id || dot(g.normal,z.normal)<.995f) continue;
      V at=virtual_hit(m->past,z,next,prior_normal(m,z));
      return screen(old,at,w,h)-(V2){i,j};
    }
  }
  return screen(old,anchor,w,h);
}
static bool visible(const Merge *m,Match a,unsigned p) {
  Guide g=m->prior->guide[p];
  Echo b=m->prior->echo[p];
  if (g.id!=a.g.id || b.target!=a.echo.target || b.kind!=a.echo.kind ||
      fabsf(g.rough-a.g.rough)>.08f || dot(g.normal,a.expected)<.975f ||
      b.vis_mask!=a.echo.vis_mask || fabsf(b.visibility-a.echo.visibility)>.12f ||
      fabsf((float)b.mean_vis-(float)a.echo.mean_vis)>.12f*255.f ||
      peak(vabs(a.g.tint-g.tint))>.18f) return false;
  if (b.kind==Diffuse) {
    float size=m->prior->lens.slope*2/m->e->height;
    float tilt=hi(.1f,fabsf(dot(g.normal,m->prior->lens.fwd)));
    if (fabsf(a.depth-g.z)>a.depth*(.003f+2*size/tilt)) return false;
  } else if (b.target!=Gap) {
    Pose o=at_time(m->past->objects+b.target,.5f);
    V delta=mul(o.b,b.local-a.echo.local);
    float px=(g.z+g.second)*m->prior->lens.slope*2/m->e->height;
    if (dot(delta,delta)>sq(4*px)) return false;
  }
  return true;
}
static bool gather(const Merge *m,Match a,V2 q,V4 *result) {
  int w=m->e->width,h=m->e->height;
  if (!(q.x>-.75f && q.x<w-.25f && q.y>-.75f && q.y<h-.25f)) return false;
  int x=floorf(q.x),y=floorf(q.y);
  float u=q.x-x,v=q.y-y;
  bool cubic=x>0 && y>0 && x+2<w && y+2<h && a.echo.kind==Diffuse;
  for (int j=-1;cubic && j<=2;j++)
    for (int i=-1;i<=2;i++) {
    if (!visible(m,a,(y+j)*w+x+i)) { cubic=false; break; }
  }
  V4 kx=cubic ? catmull(u) : (V4){0,1-u,u,0};
  V4 ky=cubic ? catmull(v) : (V4){0,1-v,v,0};
  V4 sum={0};
  float mass=0;
  int left=cubic ? -1 : 0,right=cubic ? 2 : 1;
  for (int j=left;j<=right;j++)
    for (int i=left;i<=right;i++) {
    float weight=kx[i+1]*ky[j+1];
    if (!weight || x+i<0 || y+j<0 || x+i>=w || y+j>=h) continue;
    unsigned p=(y+j)*w+x+i;
    if (!cubic && !visible(m,a,p)) continue;
    V4 tap=m->prior->raw[p];
    V scale=vmax(a.g.tint,rgb(.015f))/vmax(m->prior->guide[p].tint,rgb(.015f));
    float past=m->prior->echo[p].flux;
    if (past>1.e-5f && a.echo.flux>0) {
      float ratio=a.echo.flux/past;
      if (ratio>1.5f || ratio<.66667f) return false;
      float direct=m->e->world->c[BS_CAM_BOUNCES]==1 ? 1 : sat(past*m->past->c[BS_CAM_EXPOSURE]/hi(.01f,lum(tap.xyz)));
      scale=rgb(lerp(1,ratio,direct));
    }
    sum.xyz+=tap.xyz*scale*weight;
    sum.w+=tap.w*sq(weight*lum(scale));
    mass+=weight;
  }
  if (mass<.4f) return false;
  sum/=mass;
  sum.xyz=vmax(sum.xyz,rgb(0));
  sum.w/=mass;
  *result=sum;
  return true;
}
static V clamp_history(const Merge *m,int x,int y,V4 tap) {
  int w=m->e->width,h=m->e->height;
  Slot *s=m->current;
  unsigned p=y*w+x;
  V sum=rgb(0),sum2=rgb(0);
  float n=0;
  for (int j=-1;j<=1;j++)
    for (int i=-1;i<=1;i++) {
    int a=x+i,b=y+j;
    if (a<0 || a>=w || b<0 || b>=h) continue;
    unsigned q=b*w+a;
    if (s->guide[q].id!=s->guide[p].id) continue;
    V v=s->raw[q].xyz;
    sum+=v;
    sum2+=v*v;
    n++;
  }
  V mean=sum/n;
  V dev=sqrt3(vmax(rgb(0),sum2/n-mean*mean+s->raw[p].w+tap.w));
  V radius=m->e->world->c[BS_CAM_TEMPORAL_GAMMA]*(dev+.01f+.05f*mean);
  return vmin(mean+radius,vmax(mean-radius,tap.xyz));
}
void pt_project_row(void *ptr,unsigned y) {
  Merge *m=ptr;
  for (unsigned x=0;x<m->e->width;x++) {
    unsigned p=y*m->e->width+x;
    Guide g=m->current->guide[p];
    if (g.id>=Mixed) continue;
    Match a={.g=g,.echo=m->current->echo[p]};
    V2 pos=location(m,&a,x,y);
    V4 tap;
    if (!gather(m,a,pos,&tap)) continue;
    tap.xyz=clamp_history(m,x,y,tap);
    m->mass[p]+=1;
    m->e->output[p]+=tap;
  }
}
