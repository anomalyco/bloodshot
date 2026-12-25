// Chiang et al. (2016) cylinder with cuticle shifts and a four-order
// importance sampler. Sweeps resolve one chord; ribbons integrate the
// same cylinder over its projected width. See pathtrace_fiber_mac.m.
#include "transport.h"

static V radial(V axis,V view) {
  V x=cross(axis,view);
  return dot(x,x)>1.e-14f ? unit(cross(x,axis)) : basis(axis).x;
}
float pt_fiber_impact(V axis,V view,V r,V edge,float turn) {
  V side=cross(radial(axis,view),axis),facet=cross(axis,edge);
  float h=dot(r,side);
  if (dot(facet,facet)<=0 || turn<=0x1p-23f) return h;
  // Condition h on the projected support of this polygon. A triangular
  // shaft must not brighten when a corner turns toward the camera.
  facet=unit(facet)*copysignf(1,dot(facet,r));
  float step=2*asinf(lo(.5f*turn,sinf(PI/3)));
  float a=acosf(bound(dot(side,facet),-1,1));
  float x=a-.5f*step,y=PI-a-.5f*step;
  float right=cosf(x-step*rintf(x/step)),left=cosf(y-step*rintf(y/step));
  return (2*h+left-right)/(right+left);
}
static HairChord chord(const Fiber *f,float h) {
  float t=h*f->ratio,ct;
  float fr=fresnel(f->cosine*sqrtf(sat(1-h*h)),1/1.55f,&ct);
  V beam=exp3(f->optical*sqrtf(1-t*t)),bounce=fr*beam;
  V tt=sq(1-fr)*beam,trt=tt*bounce;
  return (HairChord){tt,trt,trt*bounce/vmax(1-bounce,rgb(1.e-10f)),fr,-2*asinf(h),PI+2*asinf(t)};
}
static V4 energy(HairChord c) { return (V4){c.fr,lum(c.tt),lum(c.trt),lum(c.tail)}; }
static V power(HairChord c,V4 d) { return c.fr*d.x+c.tt*d.y+c.trt*d.z+c.tail*d.w; }
static float dot4(V4 a,V4 b) { V4 v=a*b; return v.x+v.y+v.z+v.w; }
// Two angular Gauss nodes, normalized to the exact projected width.
static V4 panel(float a,float w) {
  float x=a+w*(.5f-.5f/sqrtf(3)),y=a+w*(.5f+.5f/sqrtf(3));
  float k=(sinf(a+w)-sinf(a))/(cosf(x)+cosf(y));
  return (V4){sinf(x),sinf(y),k*cosf(x),k*cosf(y)};
}
static V centers(HairChord c) { return c.offset+c.step*v3(0,1,2); }
static V escape(V mu,float v) {
  mu=vmax(mu,rgb(0));
  return mu/vmax(mu+v,rgb(1.e-10f));
}
static V4 escaped(float v,float s,float tail,HairChord c,const float cl[16],const float sl[16]) {
  // Integrate first-collision escape over the trimmed logistic CDF
  // and both signs of impact. The uniform tail is analytic.
  V base=centers(c);
  V cc=v3(cosf(base.x),cosf(base.y),cosf(base.z));
  V sc=v3(sinf(base.x),sinf(base.y),sinf(base.z));
  V mass=rgb(0);
  for (unsigned j=0;j<16;j++) {
    float cj=cl[j],sj=sl[j];
    V x=v*(cc*cj-sc*sj);
    V y=s*(sc*cj+cc*sj);
    mass+=escape(x+y,v)+escape(x-y,v);
  }
  return (V4){mass.x/32,mass.y/32,mass.z/32,tail};
}
Fiber pt_fiber(const Surface *s,V view,float n) {
  Fiber f={0};
  V axis=s->frame.y;
  f.radial=radial(axis,view);
  f.sine=bound(dot(view,axis),-1,1);
  f.cosine=sqrtf(sat(1-sq(f.sine)));
  float ct=sqrtf(1-sq(f.sine/1.55f));
  f.ratio=f.cosine/(1.55f*ct);
  if (!(n>=.04f)) n=.04f; else if (n>1.f) n=1.f;
  f.scale=.626657069f*(.265f*n+1.194f*n*n+5.372f*powf(n,22));
  f.clip=1/(1+expf(PI/f.scale));
  float d=5.969f+n*(-.215f+n*(2.532f+n*(-10.73f+n*(5.574f+.245f*n))));
  V color=vmax(s->base,rgb(1.e-10f));
  V a=v3(logf(color.x),logf(color.y),logf(color.z))/d;
  f.optical=-a*a*(2/ct);
  float beta=bound(s->rough,.04f,1);
  f.variance=sq(.726f*beta+.812f*beta*beta+3.7f*powf(beta,20));
  if (fabsf(s->strand.y)!=RibbonRadius) {
    f.hit=chord(&f,s->strand.x);
    f.weights=energy(f.hit);
  } else {
    f.normal=s->frame.z;
    f.transverse=sat(dot(f.radial,f.normal));
    f.panels=(unsigned)hi(8,ceilf(.5f*PI/f.scale));
    float cl[16],sl[16];
    for (unsigned j=0;j<16;j++) {
      float q=lerp(f.clip,1-f.clip,(j+.5f)/16);
      float lg=f.scale*logf(q/(1-q));
      cl[j]=cosf(lg); sl[j]=sinf(lg);
    }
    float tv=f.transverse,ts=sqrtf(sat(1-tv*tv));
    float tail=.5f-tv/PI*(ts>0 ? logf((1+ts)/hi(tv,1.e-10f))/ts : 1);
    float width=.5f*PI/f.panels;
    for (unsigned i=0;i<f.panels;i++) {
      V4 q=panel(i*width,width);
      for (unsigned j=0;j<2;j++) {
        HairChord c=chord(&f,q[j]);
        V4 share=escaped(tv,ts,tail,c,cl,sl);
        f.weights+=q[j+2]*share*energy(c);
        f.bulk+=q[j+2]*power(c,1-share);
      }
    }
    f.bulk*=s->base;
    f.diffuse=lum(f.bulk);
  }
  float total=dot4(f.weights,(V4){1,1,1,1})+f.diffuse;
  f.weights/=total;
  f.diffuse/=total;
  return f;
}
// I0(x) exp(-x) avoids overflow even at the narrowest highlight.
static float i0e(float x) {
  if (x<8) {
    float sum=1,term=1;
    for (unsigned k=1;k<=14;k++) {
      term*=.25f*x*x/(k*k);
      sum+=term;
    }
    return sum*expf(-x);
  }
  float y=.125f/x;
  return (1+y*(1+y*(4.5f+y*(37.5f+y*459.375f))))/sqrtf(TAU*x);
}
static V2 mean(const Fiber *f,unsigned order) {
  float shift=((V4){-2,1,4,0})[order]*(PI/60);
  return (V2){f->cosine*sinf(shift)-f->sine*cosf(shift),
              fabsf(f->cosine*cosf(shift)+f->sine*sinf(shift))};
}
static float variance(const Fiber *f,unsigned order) {
  return f->variance*((V4){1,.25f,4,4})[order];
}
static V logistic(const Fiber *f,V angle) {
  V a=angle/TAU;
  V x=angle-TAU*v3(rintf(a.x),rintf(a.y),rintf(a.z));
  V e=exp3(-vabs(x)/f->scale);
  return e/(f->scale*(1+e)*(1+e)*(1-2*f->clip));
}
static V pair(const Fiber *f,HairChord c,V4 m,float phi) {
  V n=.5f*(logistic(f,phi-centers(c))+logistic(f,-phi-centers(c)));
  return power(c,m*(V4){n.x,n.y,n.z,.5f/PI});
}
Response pt_fiber_eval(const Fiber *f,V axis,V d) {
  float nl=dot(f->normal,d);
  if (f->panels && nl<=0) return (Response){0};
  float si=bound(dot(axis,d),-1,1),ci=sqrtf(sat(1-si*si));
  float phi=ci>0 ? atan2f(dot(cross(axis,f->radial),d),dot(f->radial,d)) : 0;
  V4 m;
  for (unsigned i=0;i<4;i++) {
    float v=variance(f,i);
    V2 mu=mean(f,i);
    float r2=sq(si-mu.x)+sq(ci-mu.y);
    m[i]=i0e(ci*mu.y/v)*expf(-.5f*r2/v)/(v*(1-expf(-2/v)));
  }
  if (!f->panels) {
    V n=logistic(f,phi-centers(f->hit));
    V4 density=m*(V4){n.x,n.y,n.z,.5f/PI};
    return (Response){rgb(0),power(f->hit,density),dot4(f->weights,density)};
  }
  V single=rgb(0);
  float width=.5f*PI/f->panels;
  for (unsigned i=0;i<f->panels;i++) {
    V4 q=panel(i*width,width);
    single+=q.z*pair(f,chord(f,q.x),m,phi)+q.w*pair(f,chord(f,q.y),m,phi);
  }
  float share=nl/(nl+ci*f->transverse);
  return (Response){rgb(0),single*share+f->bulk*(nl/PI),(dot4(f->weights,m)+nl*f->diffuse)/PI};
}
V pt_fiber_scatter(const Fiber *f,V axis,float x,float y,float z) {
  if (z<f->diffuse) {
    V2 p=disk(x,y);
    return sqrtf(1-y)*f->normal+p.x*axis+p.y*cross(axis,f->normal);
  }
  unsigned order=0;
  z-=f->diffuse;
  while (order<3 && z>=f->weights[order]) z-=f->weights[order++];
  float q=sat(z/hi(1.e-20f,f->weights[order]));
  float v=variance(f,order);
  V2 mu=mean(f,order);
  float c=bound(1+v*logf(hi(1.e-30f,lerp(expf(-2/v),1,x))),-1,1);
  float si=bound(mu.x*c+mu.y*sqrtf(sat(1-c*c))*cosf(TAU*y),-1,1);
  float phi=TAU*q;
  if (f->panels) phi=(q-.5f)*PI;
  else if (order<3) {
    float t=f->clip+(1-2*f->clip)*lo(q,1-q);
    float a=f->scale*logf(hi(1.e-30f,t)/(1-t));
    phi=f->hit.offset+order*f->hit.step+bound(q<.5f ? a : -a,-PI,PI);
  }
  V r=f->panels ? f->normal : f->radial;
  return si*axis+sqrtf(sat(1-si*si))*(cosf(phi)*r+sinf(phi)*cross(axis,r));
}
