#pragma once
#include "../fire.h"

enum { TickHz=60, Period=48, Anchors=8 };
typedef struct { V4 reach,bow,shape; } Jet;
typedef struct { unsigned x,y,z; } Size3;
typedef struct {
  V o,pitch;
  Size3 n;
} Domain;
typedef struct { V4 *block,*wind,*gas,*skin,*a,*b,*ash; } State;
typedef struct {
  V center,power;
  float radius2,cdf;
} Coal;
typedef struct {
  State *previous,*now;
  float time,blend;
  unsigned step;
} Instant;
struct Fire {
  Domain box;
  V base,velocity,radiance;
  float radius,turbulence,burst,duration,height,soot;
  V4 trail;
  float slope,breakup,dt;
  unsigned hz,jets;
  Jet jet[BS_BURST_STREAMS];
  unsigned seed;
  uint64_t version;
  float *key;
  size_t words;
  // surface: obstacle, timber, foliage, arrival time; passive tracers
  // and two independent rest maps are advanced with the same wind.
  V4 *surface,*predicted,*mixed,*spin,*motion;
  float *pressure[2],*rhs;
  State state[2],saved[Anchors];
  unsigned step,limit,tick[Anchors];
  V4 *heat[2],*scatter;
  Coal *lights;
  unsigned lamps;
  bool fuel,ash;
};
static inline unsigned volume(Size3 n) { return n.x*n.y*n.z; }
static inline unsigned index3(Size3 n,unsigned x,unsigned y,unsigned z) { return (z*n.y+y)*n.x+x; }
static inline V vec3(Size3 n) { return v3(n.x,n.y,n.z); }
static inline V pixel(Size3 n,unsigned i) { return v3(i%n.x,i/n.x%n.y,i/(n.x*n.y)); }
static inline V center(Domain b,unsigned k) { return b.o+(pixel(b.n,k)+.5f)*b.pitch; }
static inline V grid(Domain b,V p) { return (p-b.o)/b.pitch-.5f; }
static inline V4 v4(V v,float w) { return (V4){v.x,v.y,v.z,w}; }
static inline V4 lerp4(V4 a,V4 b,float u) { return a+(b-a)*u; }
static inline V4 low4(V4 a,V4 b) { return a<b ? a : b; }
static inline V4 high4(V4 a,V4 b) { return a>b ? a : b; }
static inline float rand1(unsigned x) { return (hash32(x)>>8)*0x1p-24f; }
static inline float noise(V p) {
  V i=__builtin_elementwise_floor(p),f=p-i;
  f=f*f*(3-2*f);
  unsigned k=(int)bound(i.x,-2.e9f,2.e9f)+631u*(int)bound(i.y,-2.e9f,2.e9f)+136117u*(int)bound(i.z,-2.e9f,2.e9f);
  float xy[2];
  for (int j=0;j<2;j++,k+=136117u)
    xy[j]=lerp(lerp(rand1(k),rand1(k+1),f.x),lerp(rand1(k+631),rand1(k+632),f.x),f.y);
  return lerp(xy[0],xy[1],f.z);
}
// Integer sample coordinates denote cell centres, not corners. Keep
// spatial clamps separate from the shutter mix, including the back wall.
typedef struct {
  unsigned i,x,y,z;
  V f;
} Stencil;
static inline Stencil stencil(Size3 n,V p) {
  p=vmin(vec3(n)-1,vmax(p,rgb(0)));
  unsigned x=p.x,y=p.y,z=p.z;
  return (Stencil){index3(n,x,y,z),x+1<n.x,y+1<n.y ? n.x : 0,z+1<n.z ? n.x*n.y : 0,p-v3(x,y,z)};
}
static inline V4 sample4(const V4 *v,Stencil s) {
  const V4 *a=v+s.i,*b=a+s.z;
  V t=s.f;
  V4 lo=lerp4(lerp4(a[0],a[s.x],t.x),lerp4(a[s.y],a[s.y+s.x],t.x),t.y);
  V4 hi=lerp4(lerp4(b[0],b[s.x],t.x),lerp4(b[s.y],b[s.y+s.x],t.x),t.y);
  return lerp4(lo,hi,t.z);
}
static inline V4 tween(const V4 *a,const V4 *b,Stencil s,float t) {
  return lerp4(sample4(a,s),sample4(b,s),t);
}
#pragma GCC visibility push(hidden)
const char *fire_bed(Fire *f,const World *w);
const char *fire_blades(Fire *f,World *w,Instant at,unsigned endpoint);
const char *fire_advance(Fire *f,unsigned end);
float fire_trail(const Fire *f,V cell,float time);
void fire_refine(Fire *f,Instant at,unsigned endpoint);
const char *fire_lights(Fire *f,Instant at,const World *w);
#pragma GCC visibility pop
