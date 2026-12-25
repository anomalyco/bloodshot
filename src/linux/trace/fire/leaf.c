// Both endpoints from rest, never a previously deformed pose. Foliage
// instances may share a rest mesh but their trajectories are independent.
#include "domain.h"

static V spin(V p,V axis,float a) {
  float c=cosf(a);
  return c*p+sinf(a)*cross(axis,p)+(1-c)*dot(axis,p)*axis;
}
static void store(float *v,V p) {
  v[0]=p.x;
  v[1]=p.y;
  v[2]=p.z;
}
static void blade(Fire *f,const Object *o,Instant at,unsigned id,const float *rest,float *out) {
  V root=load3(rest),axis=load3(rest+32)-root,lateral=load3(rest+24)-load3(rest+8);
  V forward=unit(axis+v3(0,1.e-10f,0)),right=unit(lateral+v3(1.e-10f,0,0));
  V n=unit(cross(right,forward)+v3(0,0,1.e-10f));
  float length=norm(axis),spent=0;
  V4 travel={0};
  Size3 size=f->box.n;
  for (int k=0;k<5;k++) {
    V p=grid(f->box,point(o->open,load3(rest+8*k)))+.5f;
    if (peak(-p)>0 || peak(p-vec3(size))>=0) continue;
    unsigned i=index3(size,p.x,p.y,p.z);
    spent=hi(spent,lerp(at.previous->skin[i].y,at.now->skin[i].y,at.blend));
    if (k==2) travel=lerp4(at.previous->ash[i],at.now->ash[i],at.blend);
  }
  unsigned key=id*317u+f->seed;
  float r=rand1(key),handed=2*rand1(key+11)-1;
  float roll=smooth(.044f,.549f+.148f*r,spent),radius=1-smooth(.312f+.281f*r,.692f+.269f*r,spent);
  float lift=rand1(key+1)<.119f ? travel.w : 0;
  if (lift>0) radius=hi(radius,.516f*(1-smooth(.082f,.48f+.694f*r,lift)));
  V flight=lift>0 ? project(o->dual,travel.xyz) : rgb(0);
  for (int k=0;k<5;k++) {
    const float *p=rest+8*k;
    float *v=out+8*k;
    memcpy(v,p,8*sizeof(float));
    if (roll>0) {
      V off=load3(p)-root;
      float part=k==4 ? 1 : k==0 ? 0 : .47f,side=k==1 ? -1 : k==3 ? 1 : 0;
      float fold=1.064f*roll,bend=(.986f+.341f*handed)*roll*part+lift*(6.475f+3.27f*r);
      V profile=off-.62f*roll*right*dot(off,right)+n*(.137f*fabsf(side)*fold*length);
      store(v,root+flight+spin(profile,right,bend)*radius);
      store(v+3,spin(spin(load3(p+3),forward,-side*fold),right,bend));
    }
    v[7]=spent;
  }
}
const char *fire_blades(Fire *f,World *w,Instant at,unsigned endpoint) {
  for (unsigned i=0;i<w->count;i++) {
    Object *o=w->objects+i;
    if (o->m.finish.w || o->m.close_x.w!=4) continue;
    Span span=w->bank->meshes[o->mesh].span;
    if (!endpoint) {
      o->canopy=calloc(1,sizeof(Mesh));
      if (!o->canopy) return "cannot allocate Scene3D canopy";
      o->canopy->span=span; o->canopy->span.count|=MotionBit;
      o->canopy->posed=malloc(16ull*span.count*sizeof(float));
      if (!o->canopy->posed) return "cannot allocate Scene3D blade poses";
    }
    const float *src=w->bank->vertices+8*span.start;
    float *dst=o->canopy->posed+endpoint*8*span.count;
    for (unsigned j=0;j<span.count;j+=5)
      blade(f,o,at,j/5,src+8*j,dst+8*j);
    if (endpoint && !pt_mesh(o->canopy,o->canopy->posed,w->bank->indices))
      return "cannot build Scene3D blade hierarchy";
  }
  return NULL;
}
void pt_char(const World *w,const Object *o,Surface *s,float spent) {
  if (o->canopy) {
    float dry=smooth(.014f,.326f,spent),charred=smooth(.221f,.57f,spent);
    s->base*=mix(rgb(1),v3(1.49f,.532f,.169f),dry);
    s->base=mix(s->base,v3(.012f,.007f,.004f),charred);
    s->rough=lerp(s->rough,.945f,dry);
    s->emission+=v3(1.79f,.217f,.012f)*smooth(.47f,.62f,spent)*(1-smooth(.63f,.967f,spent));
  } else {
    Fire *f=w->fire;
    V p=grid(f->box,s->p);
    if (peak(-p)>.5f || peak(p-vec3(f->box.n))>-.5f) return;
    float ash=smooth(.036f,.63f,sample4(f->scatter,stencil(f->box.n,p)).w);
    s->base*=mix(rgb(1),v3(.134f,.073f,.049f),ash);
    s->rough=lerp(s->rough,.901f,ash);
  }
}
