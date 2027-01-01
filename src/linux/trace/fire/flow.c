// Midpoint semi-Lagrangian prediction, donor-limited MacCormack correction,
// fresh-air entrainment and two independent ignition mechanisms. Jets use
// 120 Hz, regular plumes 60 Hz. All fields derive from the previous tick.
#include "clock.h"

static V4 limited(const V4 *v,V4 candidate,Stencil s) {
  const V4 *a=v+s.i,*b=a+s.z;
  V4 lower=low4(low4(a[0],a[s.x]),low4(a[s.y],a[s.y+s.x]));
  V4 upper=high4(high4(a[0],a[s.x]),high4(a[s.y],a[s.y+s.x]));
  lower=low4(lower,low4(low4(b[0],b[s.x]),low4(b[s.y],b[s.y+s.x])));
  upper=high4(upper,high4(high4(b[0],b[s.x]),high4(b[s.y],b[s.y+s.x])));
  return high4(lower,low4(upper,candidate));
}
void fire_predict(const Slab *s) {
  Fire *f=s->f;
  State *a=s->before,*b=s->after;
  Size3 n=f->box.n;
  float dt=f->dt;
  V step=dt/f->box.pitch;
  unsigned phase=s->tick%24;
  for (unsigned z=s->begin;z<s->end;z++)
    for (unsigned y=0;y<n.y;y++)
      for (unsigned x=0;x<n.x;x++) {
    unsigned i=index3(n,x,y,z);
    V p=v3(x,y,z);
    V mid=p-.5f*step*a->wind[i].xyz;
    V from=p-step*sample4(a->wind,stencil(n,mid)).xyz;
    V trace=(from-p)*f->box.pitch;
    Stencil donor=stencil(n,from);
    b->a[i]=phase==0 ? (V4){0} : v4(trace+sample4(a->a,donor).xyz,0);
    b->b[i]=phase==12 ? (V4){0} : v4(trace+sample4(a->b,donor).xyz,0);
    f->predicted[i]=sample4(a->wind,donor);
    f->mixed[i]=sample4(a->gas,donor);
    Near h=around(n,i,x,y,z);
    V dx=a->wind[h.r].xyz-a->wind[h.l].xyz;
    V dy=a->wind[h.t].xyz-a->wind[h.b].xyz;
    V dz=a->wind[h.k].xyz-a->wind[h.f].xyz;
    V omega=.5f*v3(dy.z-dz.y,dz.x-dx.z,dx.y-dy.x);
    f->spin[i]=v4(omega,norm(omega));
    // Retain the donor through the barrier, before reusing this plane.
    f->motion[i]=v4(from,0);
  }
}
static float kindle(const Slab *s,unsigned i,V p,float temp,float oxygen,float dry,float age,float pre_decay) {
  Fire *f=s->f;
  V4 material=f->surface[i],skin=s->before->skin[i];
  float leaf=material.z,extent=material.y+leaf;
  if (extent<=0) return 0;
  float dt=f->dt,green=sat(leaf/extent);
  float pre=sat(skin.x*pre_decay+dt*(4.8f+7.8f*green)*hi(0,temp-.306f));
  float spent=skin.y,burn=skin.w,supply=0;
  if (burn>0 || age>=material.w || pre>.417f+.386f*dry) {
    float patch=noise(4.73f*p+.13f*(f->seed%79));
    float tau=lerp(3.03f,.861f,green)*(.466f+.77f*patch+.426f*dry);
    burn+=dt;
    spent=sat(spent+dt*(.42f+.58f*oxygen)/tau);
    float front=smooth(0,.096f,burn)*(1-smooth(.428f,1,spent));
    float load=smooth(.008f,.667f,extent);
    float pulse=noise(7.2f*p+v3(0,age*3.67f,p.z));
    supply=front*(.138f+.862f*load)*(.382f+1.127f*pulse)*(.73f+.48f*dry)*(.337f+.663f*oxygen);
  }
  s->after->skin[i]=(V4){pre,spent,supply,burn};
  if (f->ash && leaf>0 && spent>.562f) {
    V4 ash=s->before->ash[i];
    if (ash.w<1.68f) {
      Size3 n=f->box.n;
      V pos=pixel(n,i),step=dt/f->box.pitch,where=pos+ash.xyz/f->box.pitch;
      V4 *wind=s->before->wind;
      V mid=where+.5f*step*sample4(wind,stencil(n,where)).xyz;
      V drift=.712f*sample4(wind,stencil(n,mid)).xyz+v3(0,.306f-.641f*ash.w,0);
      V moved=where+step*drift;
      moved=vmax(.011f*vec3(n)-.5f,vmin(.989f*vec3(n)-.5f,moved));
      ash=v4((moved-pos)*f->box.pitch,ash.w+dt);
    }
    s->after->ash[i]=ash;
  }
  return supply;
}
// Integrate every active stream over the part of a solver tick it occupies.
// Only this injection tapers. Previously emitted fuel stays on the grid.
typedef struct {
  V a,b,axis;
  float radius,gain,speed;
} Sweep;
typedef struct {
  Sweep jets[BS_BURST_STREAMS];
  unsigned count;
  float limit;
} Sources;
static V stream(Jet j,float t) {
  float x=t*(1.79f-.79f*t);
  return x*j.reach.xyz+(4*x*(1-x))*j.bow.xyz;
}
static Sources sources(const Fire *f,float age,float dt) {
  Sources all={0};
  for (unsigned i=0;i<f->jets;i++) {
    Jet j=f->jet[i];
    float first=hi(j.shape.y,age-dt),last=lo(j.shape.z,age);
    if (last<=first) continue;
    float span=j.shape.z-j.shape.y;
    float a=(first-j.shape.y)/span,b=(last-j.shape.y)/span,t=(a+b)*.5f;
    V from=stream(j,a),to=stream(j,b);
    float radius=j.shape.x*(.419f+t*(1.089f-.508f*t));
    float wick=j.shape.x*(1-.938f*t*(1.45f-.45f*t));
    radius=lerp(radius,wick,j.reach.w);
    float gain=j.shape.w*sat((1-t)*3.1f)*((last-first)/dt);
    V v=(to-from)/hi(.00001f,last-first);
    float speed=norm(v);
    all.jets[all.count++]=(Sweep){from,to,v/hi(.001f,speed),radius,gain,speed};
    all.limit=hi(all.limit,sq(hi(norm(from),norm(to))+radius*1.98f));
  }
  return all;
}
static float jet_sweep(const Fire *f,const Sources *s,V p,V *wind,float *expansion) {
  if (!s->count || dot(p,p)>s->limit) return 0;
  V grain=3.91f*p+(float)(f->seed%83);
  float coarse=noise(grain)-.5f,fine=noise(grain.zxy*2.718f+coarse*2.51f)-.5f;
  float span=1+coarse*.827f+.497f*fine,load=0,flow=0;
  V impulse=rgb(0);
  for (unsigned i=0;i<s->count;i++) {
    Sweep j=s->jets[i];
    V trail=j.b-j.a;
    float u=sat(dot(p-j.a,trail)/hi(.000001f,dot(trail,trail)));
    V r=p-mix(j.a,j.b,u);
    float width=j.radius*span,q2=dot(r,r)/hi(sq(width),1.e-9f);
    if (q2>1.831f) continue;
    float q=sqrtf(q2);
    V d=j.axis,scaled=r/hi(width,.0001f);
    float along=dot(scaled,d);
    V side=scaled-along*d;
    float off=norm(side),field=(1-smooth(.481f,1.191f,q))*j.gain;
    float skin=expf(-32*sq(q-.699f));
    load=hi(load,field*(.31f+1.48f*skin));
    float core=1-smooth(.198f,.994f,off);
    V ring=(side*(along+.343f)*1.42f-d*(off-.417f))*.82f;
    V axis=d*(.22f+.78f*core)+ring+scaled*.512f;
    float carry=lo(1.41f,j.speed/hi(.1f,f->burst));
    impulse+=axis*(field*carry);
    flow+=field;
    *expansion=hi(*expansion,field*(.271f+.73f*skin));
  }
  if (flow>0) *wind=mix(*wind,impulse*(f->burst/hi(1,flow)),sat(79*f->dt*flow));
  return lo(2.241f,load*(1.071f+coarse*.71f+fine*.455f))*lo(1.319f,f->burst*.288f);
}
static inline V sine(V a) { return v3(sinf(a.x),sinf(a.y),sinf(a.z)); }
static inline V cosine(V a) { return v3(cosf(a.x),cosf(a.y),cosf(a.z)); }
float fire_reach(const Fire *f,V ray) {
  float seed=f->seed%87;
  V d=ray.yzx+v3(.63f,.47f,.16f)*seed;
  V g=sine(4.37f*d+1.32f*sine(6.56f*ray.zxy+seed));
  float e=dot(g,v3(.39f,.27f,.34f));
  float q=noise(3.43f*ray+seed+g*.31f);
  float r=noise(8.45f*ray+g*.357f+seed)-.5f;
  float s=noise(13.17f*ray+g*.483f+seed*2.849f)-.5f;
  float broad=smooth(-.42f,.53f,e+.858f*(q-.5f));
  return lerp(1,.389f+1.064f*sat(broad+.398f*r+.173f*s),f->breakup);
}
static float blast(const Fire *f,V delta,V *v,float age) {
  if (!f->burst || age>=.121f) return 0;
  float kick=f->breakup;
  float radius=f->radius+(.53f+.49f*kick)*f->burst*age;
  if (!(radius>0)) return 0;
  float r=norm(delta)/radius;
  if (r>=1.73f) return 0;
  V dir=delta/sqrtf(hi(1.e-6f,dot(delta,delta)));
  float angle=noise(dir*2.43f+(float)(f->seed%43));
  float drive=1-smooth(.021f,.12f,age);
  float front=drive*(1-smooth(.57f,1.32f,r))*(.31f+1.32f*angle);
  float speed=f->burst*front*smooth(.018f,.47f,r);
  V up=dir+v3(0,.224f,0);
  if (kick>0) {
    float reach=fire_reach(f,dir),relative=r/reach;
    float stretch=(.13f+1.19f*sat(reach-.239f))*(1-smooth(.71f,1.11f,relative));
    front=lerp(front,drive*(.275f+.928f*smooth(.08f,.63f,relative))*stretch,kick);
    speed=lerp(speed,f->burst*drive*stretch*smooth(.03f,.46f,relative),kick);
    up+=kick*(.357f-.756f*angle)*cross(dir,v3(-.39f,.627f,.481f));
  }
  *v+=up*(hi(0,speed-dot(*v,dir))*.723f);
  return front*lo(1.73f,f->burst*.288f);
}
static V disturb(V p,float age,float hot,float smoke,const Fire *f,Near r) {
  V world=p*9.28f+v3(.63f,-1.94f,.415f)*age+.437f*(f->seed%97);
  V eddy=cosine(world.yzx+.65f*sine(world.zxy))-sine(world.zxy-.544f*cosine(world.yzx));
  V fine=sine(2.57f*world.zxy+eddy)-cosine(2.87f*world.yzx);
  float rim=(.69f-hot)*sat(4*hot);
  V roll=f->turbulence*(v3(0,12.31f*rim,0)+(3.15f*eddy+2.27f*fine)*sat(1.41f*hot+.21f*smoke));
  if (f->breakup>0) {
    V q=p/hi(.01f,f->radius)+.312f*(f->seed%47);
    V sw=sine(q.zxy*4.71f+1.18f*cosine(q.yzx*2.92f)),d=p-f->base;
    V twist=cross(sw,d/sqrtf(.1f+dot(d,d)));
    roll+=f->breakup*twist*(36.87f*hot+7.52f*lo(smoke,1));
  }
  if (f->jets) {
    const V4 *u=f->predicted;
    V g=v3(u[r.r].w-u[r.l].w,u[r.t].w-u[r.b].w,u[r.k].w-u[r.f].w);
    V shear=cross(g/sqrtf(hi(1.e-6f,dot(g,g))),eddy);
    roll+=f->turbulence*sat(6.4f*norm(g))*(shear*10.72f+fine*6.71f);
  }
  return f->dt*roll;
}
void fire_react(const Slab *s) {
  Fire *f=s->f;
  State *a=s->before,*b=s->after;
  Size3 n=f->box.n;
  float dt=f->dt;
  V step=dt/f->box.pitch;
  float age=s->tick*dt,life=f->velocity.y>0 ? bound(f->height/f->velocity.y,.072f,5) : 5;
  float on=f->duration>0 ? 1-smooth(.68f,1,age/f->duration) : 1;
  float limit=hi(4.9f,1.12f*f->burst);
  bool cold=peak(f->radiance)==0;
  float v_decay=expf(-.38f*dt),s_decay=expf(-.044f*dt),pre_decay=expf(-dt*.531f);
  Sources taps=sources(f,age,dt);
  for (unsigned z=s->begin;z<s->end;z++)
    for (unsigned y=0;y<n.y;y++)
      for (unsigned x=0;x<n.x;x++) {
    unsigned i=index3(n,x,y,z);
    f->rhs[i]=0; // divergence source until fire_rhs consumes this slab
    V4 material=f->surface[i];
    if (material.x>.99f) {
      f->motion[i]=(V4){0}; b->gas[i]=(V4){0};
      if (b->skin) b->skin[i]=(V4){0};
      if (b->ash) b->ash[i]=(V4){0};
      continue;
    }
    V pos=v3(x,y,z),p=f->box.o+(pos+.5f)*f->box.pitch;
    V4 adv=f->predicted[i];
    Stencil donor=stencil(n,f->motion[i].xyz);
    V mid=pos+.5f*step*adv.xyz;
    Stencil home=stencil(n,pos+step*sample4(f->predicted,stencil(n,mid)).xyz);
    V4 u=limited(a->wind,adv+.5f*(a->wind[i]-sample4(f->predicted,home)),donor);
    V4 gas=limited(a->gas,f->mixed[i]+.5f*(a->gas[i]-sample4(f->mixed,home)),donor);
    V v=u.xyz,delta=p-f->base;
    float temp=u.w,oxygen=1-sat(gas.w),smoke=gas.y,vapor=gas.x;
    float dry=rand1(f->seed+x+631*y+136117*z);
    float pilot=f->radius>0 ? on*(1-smooth(.12f,1,norm(delta)/f->radius)) : 0;
    float front=f->jets ? jet_sweep(f,&taps,delta,&v,f->rhs+i) : blast(f,delta,&v,age);
    pilot*=(f->jets ? .46f : 1)*(1-.731f*f->breakup);
    float feed=hi(pilot,!cold && f->fuel ? kindle(s,i,p,temp,oxygen,dry,age,pre_decay) : 0)+front;
    v=mix(v,f->velocity*(.39f+.61f*dry),sat(3.7f*pilot*dt));
    float hot=0;
    if (cold) smoke+=dt*8.4f*pilot;
    else if (feed || vapor || temp || gas.z || smoke || oxygen!=1) {
      vapor=lo(1.72f,vapor+dt*12.68f*feed);
      temp+=dt*7.87f*feed;
      float ignition=smooth(.139f,.49f,temp+.442f*feed);
      float rate=ignition*smooth(.088f,.846f,oxygen)*lo(5.1f,12.35f*vapor);
      float mass=lo(vapor,rate*dt);
      vapor=(vapor-mass)*v_decay;
      float rich=sat(.91f*vapor+.74f*(1-oxygen));
      temp=lo(1.46f,temp+1.22f*mass)*expf(-dt*(1.21f+.68f*temp)/life);
      hot=hi(gas.z*expf(-dt*(2.41f+2.45f*oxygen)/life),dt>0 ? sat(mass/(dt*4.16f)) : 0);
      oxygen=sat(oxygen-.941f*mass+dt*(1-oxygen)*.482f);
      smoke=(smoke+mass*(.184f+.613f*rich))*expf(-dt*.781f*temp*oxygen);
      v.y+=dt*(8.82f*lo(1.139f,temp)-.14f*smoke);
    }
    b->gas[i]=(V4){vapor,lo(6,smoke*s_decay),hot,1-oxygen};
    Near r=around(n,i,x,y,z);
    V4 *spin=f->spin;
    V g=v3(spin[r.r].w-spin[r.l].w,spin[r.t].w-spin[r.b].w,spin[r.k].w-spin[r.f].w);
    V axis=g/sqrtf(hi(1.e-7f,dot(g,g)));
    v+=dt*((17.46f+6.18f*f->breakup)*f->turbulence)*cross(axis,spin[i].xyz);
    if (hot+smoke>.009f) v+=disturb(p,age,hot,smoke,f,r);
    v*=expf(-dt*(.296f+5.73f*material.y+1.06f*material.z));
    v*=lo(1,limit/sqrtf(hi(1.e-8f,dot(v,v))));
    f->motion[i]=v4(walls(n,v,x,y,z),temp);
  }
}
