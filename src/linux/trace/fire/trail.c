// A cool, sub-cell sheet cannot survive repeated resampling of its
// concentration. Trace the material point back to its time of emission at
// each shutter endpoint. This contributes extinction and in-scatter only.
#include "domain.h"

static const float drag=.216f;
static float dot2(V2 a,V2 b) { return a.x*b.x+a.y*b.y; }
static V2 perpendicular(V2 p) { return (V2){-p.y,p.x}; }
static float fraction(float x) { return x-floorf(x); }

// A descending nozzle can supply a thermal crop without clipping global
// haze. Mark it on the owned camera packet, never in the borrowed input.
void pt_vent_bounds(float *c,unsigned words) {
  if (c[BS_CAM_AIR_BOX_ENABLED]) return;
  for (unsigned i=CameraWords;i<words;i+=DrawWords) {
    const float *q=c+i;
    if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_PLUME || !q[BS_PLUME_TRAIL_DOWN_SLOPE]) continue;
    V d=load3(q+BS_PLUME_VEL_X)*drag;
    float height=q[BS_PLUME_HEIGHT],r=q[BS_PLUME_TRAIL_RADIUS],side=.336f*height+9*r;
    float bottom=.58f*sqrtf(dot2(d.xz,d.xz))*q[BS_PLUME_TRAIL_DOWN_SLOPE]+9*r,top=height+3*r;
    V p=load3(q+BS_PLUME_BASE_X)+v3(.58f*d.x,.5f*(top-bottom),.58f*d.z);
    V half=v3(side+.58f*fabsf(d.x),.5f*(top+bottom),side+.58f*fabsf(d.z));
    for (unsigned j=0;j<3;j++) {
      c[BS_CAM_AIR_BOX_X+j]=p[j];
      c[BS_CAM_AIR_BOX_HX+j]=half[j];
    }
    c[BS_CAM_AIR_BOX_ENABLED]=-1;
    return;
  }
}
static float vent(const Fire *f,V p,V uv,float elapsed) {
  float speed=sqrtf(dot2(f->velocity.xz,f->velocity.xz)),rise=f->velocity.y;
  if (!(speed>0) || !(rise>0) || !(f->trail.y>0) || !(f->trail.z>0)) return 0;
  V2 axis=f->velocity.xz/speed;
  V2 q={dot2(p.xz,axis),p.y},kick={speed,-(rise+speed*f->slope)};
  float lateral=dot2(p.xz,perpendicular(axis)),life=(f->height-drag*kick.y)/rise;
  if (q.x<0 || q.y>f->height || elapsed>life+f->trail.y) return 0;
  // Eliminate the exponential on the centreline. Then project to the
  // nearest perpendicular section twice, including the turn at the lip.
  float age=bound((q.y-q.x*kick.y/speed)/rise,0,life);
  V2 v,delta;
  for (unsigned j=0;j<3;j++) {
    float e=expf(-age/drag);
    v=kick*e+(V2){0,rise};
    delta=q-(kick*(drag*(1-e))+(V2){0,rise*age});
    if (j<2) age=bound(age+dot2(delta,v)/dot2(v,v),0,life);
  }
  float born=elapsed-age;
  if (age<=0 || age>=life || born<-.27f || born>f->trail.y) return 0;
  float z=age/life,lifted=1-expf(-age/drag),r=f->trail.z;
  float opening=sat(born/f->trail.y);
  float blow=expf(-8.9f*opening),echo=expf(-136*sq(opening-.364f));
  float pressure=(.39f+.67f*blow+.428f*echo)*(1-smooth(.64f,1,opening));
  float w=r*(.82f+1.56f*lifted+4.54f*z)*(.892f+.27f*pressure);
  float length=sqrtf(dot2(v,v));
  V2 x=(V2){dot2(delta,perpendicular(v))/length,lateral}/w;
  if (dot2(x,x)>19) return 0;
  float seed=fraction(f->seed*.618034f);
  float sweep=TAU*seed+5.71f*age-1.897f*elapsed;
  float swirl=lifted*f->turbulence,nose=born*length/w;
  float head=expf(-.49f*sq(nose-.87f));
  x-=swirl*(V2){.73f*sinf(sweep+.77f*sinf(age*7.2f))-.69f*head,
                .51f*cosf(.73f*sweep+4.6f*born)+.34f*sinf(2.31f*sweep)};
  float a=swirl*(.94f*sweep+3.57f*expf(-.71f*dot2(x,x)));
  V2 b={cosf(a),sinf(a)},y={dot2(x,b),dot2(x,perpendicular(b))};
  V m=v3(.81f*y.x,.81f*y.y,3.71f*born+.39f*age)+seed*37.83f;
  V warp=v3(noise(m),noise(m.zxy+47.3f),noise(m.yzx+13.7f))-.5f;
  m+=1.12f*swirl*warp;
  float roll=noise(m*1.41f)-.5f;
  float lace=noise(m.zxy*3.27f+1.54f*roll)-.5f;
  float grain=noise(m.yzx*6.95f+1.43f*lace)-.5f;
  y+=swirl*(1.42f*warp.xy+.39f*(V2){lace,roll});
  float radius=sqrtf(dot2(y,y)),core=expf(-1.18f*dot2(y,y));
  float rim=expf(-8.4f*sq(radius-.94f)),knots=1.14f*roll+.72f*lace+.36f*grain;
  float fog=core*(1+.67f*knots)+rim*(.78f*head+.21f*swirl);
  float fray=smooth(-.366f,.165f,knots+.31f-.38f*radius);
  float mist=fog*lerp(1,.126f+1.17f*fray,swirl);
  float dose=smooth(-.62f,.66f,nose+.59f*warp.z)*smooth(0,.026f,elapsed);
  V edge=vmin(uv,1-uv);
  float fade=smooth(0,.89f*r,q.x)*(1-smooth(.57f,1,z))*smooth(0,.111f,-peak(-edge));
  return f->trail.w*pressure*dose*fade*mist*powf(r/w,.72f);
}
float fire_trail(const Fire *f,V cell,float time) {
  V4 trail=f->trail;
  float elapsed=time-trail.x;
  if (trail.w<=0 || elapsed<=0) return 0;
  V p=f->box.o+cell*f->box.pitch-f->base;
  if (f->slope>0) return vent(f,p,cell/vec3(f->box.n),elapsed);
  float h=f->height;
  if (!(h>0) || !(f->velocity.y>0) || !(trail.y>0) || !(trail.z>0)) return 0;
  float z=p.y/h;
  if (z<=0 || z>=1) return 0;
  float travel=z*(1+.33f*z)*h/f->velocity.y,born=(elapsed-travel)/trail.y;
  if (born<=0 || born>=1) return 0;
  V2 x=p.xz-travel*f->velocity.xz;
  float bend=h*(.037f+.134f*z)*smooth(0,.22f,z);
  float breadth=trail.z*(1.07f+2.91f*z+4.19f*z*z);
  if (dot2(x,x)>sq(bend+3.5f*breadth)) return 0;
  float up=elapsed*f->velocity.y/h,seed=fraction(.618034f*f->seed);
  V path=v3(4.2f*seed,3.76f*z-.92f*up,1.17f*z);
  float drift=noise(path)-.5f,tangle=noise(path.zxy*3.12f+drift)-.5f;
  float phase=8.63f*z*(1+.253f*z)-2.019f*up+2.77f+TAU*seed;
  phase+=1.29f*drift+.417f*tangle;
  x-=bend*(V2){sinf(phase+.29f*sinf(1.86f*phase+.52f)),.48f*cosf(.91f*phase)};
  float r2=dot2(x,x)/sq(breadth);
  if (r2>10) return 0;
  float roll=smooth(.08f,.85f,z)*(4.71f+1.21f*sinf(phase*.71f));
  float angle=.784f*phase+roll*expf(-.69f*r2);
  V2 axis={cosf(angle),sinf(angle)};
  V material=v3(x.x,x.y,(elapsed-travel)*f->velocity.y)/trail.z;
  float billow=noise(.203f*material)-.5f,fine=noise(.511f*material+1.64f*billow)-.5f;
  float along=dot2(axis,x)/breadth,across=dot2(perpendicular(axis),x)/trail.z;
  float curve=.47f*sinf(phase+2.64f*along)+(.48f+1.83f*z)*billow+.62f*z*fine;
  float fold=(across-curve)/(.534f+.301f*z);
  float split=smooth(.17f,.62f,z),wisp=(across+curve-2.37f*split)/.73f;
  float sheet=expf(-sq(along))*(expf(-sq(fold))+.47f*split*expf(-sq(wisp)));
  float dose=smooth(0,.18f,born)*(1-smooth(.48f,1,born));
  float fade=smooth(0,.024f,z)*(1-smooth(.59f,1,z));
  return trail.w*dose*fade*(sheet+.063f*expf(-.52f*r2))*sat(.82f+.65f*billow+.58f*fine);
}
