// Reconstruct a double-resolution radiance volume at each shutter endpoint.
// Keep hot carbon on the mean trajectory but wrinkle the reaction front in
// the advected coordinates. Cross-fade the maps around their staggered resets.
#include "domain.h"

typedef struct {
  Fire *f;
  Instant at;
  V4 *out;
} Refine;
// Wien-limit Planck RGB fit for incandescent soot, normalized to unit red at
// t_high_k. Exponents are c2/lambda_r (~610 nm) and channel-relative
// c2*(1/lambda - 1/lambda_r) for green (~526 nm) and blue (~437 nm), in K.
static const float k_planck_red_k=23587.f;
static const float k_planck_green_delta_k=3757.f;
static const float k_planck_blue_delta_k=9320.f;
static const float k_planck_green_gain=2.024f;
static const float k_planck_blue_gain=4.12f;
static const float k_carbon_min_k=1190.f;
static const float k_carbon_max_k=2310.f;
static const float k_jet_min_k=1170.f;
static const float k_jet_max_k=2945.f;
static V planck_rgb(float t_low_k,float t_high_k,float t) {
  float inv=1/lerp(t_low_k,t_high_k,t);
  float red=expf(k_planck_red_k*(1.f/t_high_k-inv));
  return red*v3(1,k_planck_green_gain*expf(-k_planck_green_delta_k*inv),
                k_planck_blue_gain*expf(-k_planck_blue_delta_k*inv));
}
static V carbon(float t) {
  return planck_rgb(k_carbon_min_k,k_carbon_max_k,t);
}
static V4 detail(V p) {
  V d=v3(noise(.179f*p),noise(.203f*p.yzx+27.31f),noise(.173f*p.zxy+1.113f))-.5f;
  return v4(d,noise(.478f*p+2.3f*d)-.5f);
}
// The transported release field owns the silhouette. The two advected
// rest maps break up the luminous sheet without sliding it off the fuel.
static float rate(Instant at,Size3 n,V p) {
  return tween(at.previous->gas,at.now->gas,stencil(n,p),at.blend).z;
}
static void sheet(const Refine *job,V pos,V a,V b,float mix_rest,V4 pattern,
                  V4 gas,V4 raw,float heat,float heat0,V *emission,float *absorption) {
  const Fire *f=job->f;
  V lift=pattern.xyz*1.84f+.77f*pattern.w;
  float ridge=lerp(noise(b*.089f+lift),noise(a*.089f+lift),mix_rest)-.5f;
  float fine=lerp(noise(b*.411f+1.811f*lift),noise(a*.411f+1.811f*lift),mix_rest)-.5f;
  float n=lerp(noise(b*.262f+2.433f*lift),noise(a*.262f+2.433f*lift),mix_rest)-.5f;
  float fold=ridge*1.09f+pattern.w*.923f+fine*.718f+.511f*n;
  float mixture=gas.z+.312f*gas.x-.579f*gas.w+fold*.32f+.129f*n;
  float surface=expf(-sq((mixture-.321f)*13.37f))*smooth(.033f,.169f,gas.z);
  float exposed=smooth(-.28f,.261f,fold);
  float intensity=sat(.122f+.361f*heat+.385f*gas.z+.361f*fold);
  float veil=sq(sat(gas.z*2.186f));
  float layer=(.027f+.189f*exposed)*sq(raw.z)+surface*(.082f+6.485f*exposed);
  float hot=smooth(.075f,.371f,gas.z+.131f*heat);
  V burn=carbon(.344f+.656f*intensity)*layer*hot+.0131f*veil*v3(1,.265f,.021f)*exposed*hot;
  float smoke=gas.y*f->soot*lerp(1.618f,.592f,exposed);
  if (f->jets) {
    V edge;
    for (int i=0;i<3;i++) {
      V delta=rgb(0);
      delta[i]=.5f;
      edge[i]=rate(job->at,f->box.n,pos+delta)-rate(job->at,f->box.n,pos-delta);
    }
    float release=raw.z,oxygen=1-sat(raw.w);
    float grade=smooth(.045f,.273f,norm(edge)),contact=1-smooth(.043f,.155f,job->at.time);
    exposed=smooth(-.259f,.241f,fold);
    float rich=sat(1.38f*raw.x+.46f*raw.w);
    float seam=release+.265f*raw.x-.52f*raw.w-.51f+.197f*fold+.092f*n;
    float film=expf(-116*sq(seam))*(.241f+.921f*grade);
    float fresh=smooth(.113f,.491f,release)*smooth(.069f,.355f,heat0);
    float quench=1-smooth(.311f,.782f,raw.y*(1.081f-.604f*exposed));
    float coat=grade*release*oxygen*(1-.65f*rich);
    float tracer=(.12f+3.38f*exposed)*film+coat*(.167f+.541f*exposed);
    float mist=(.029f+.119f*exposed)*release*(1-.893f*rich);
    float jet_intensity=sat(.589f+.19f*heat0+.143f*release+.266f*fold+.108f*ridge+.129f*contact);
    V hue=planck_rgb(k_jet_min_k,k_jet_max_k,jet_intensity);
    float power=(tracer+mist)*fresh*(.278f+.722f*release)*quench;
    burn=hue*power*(.974f+4.097f*contact)+carbon(.83f)*fresh*release*.017f*exposed;
    smoke=lerp(raw.y,gas.y,.414f)*f->soot*lerp(1.621f,.647f,exposed)+(1.64f-.861f*contact)*release*rich;
    surface=film*fresh;
  }
  *emission=mix(*emission,f->radiance*burn,f->breakup);
  *absorption=lerp(*absorption,smoke+.721f*surface,f->breakup);
}
static void refine(void *ptr,unsigned z) {
  Refine *job=ptr;
  Fire *f=job->f;
  Instant at=job->at;
  State *a=at.previous,*b=at.now;
  Domain box=f->box;
  Size3 n=box.n;
  float t=at.blend,w=.5f-.5f*cosf(at.time*f->hz*(TAU/24)),scale=1/box.pitch.y;
  unsigned phase=at.step%24;
  float ta=phase==0 && t<1 ? 0 : t,tb=phase==12 && t<1 ? 0 : t;
  for (unsigned y=0;y<2*n.y;y++)
    for (unsigned x=0;x<2*n.x;x++) {
    V pos=v3(x,y,z)*.5f-.25f;
    Stencil h=stencil(n,pos);
    V4 gas=tween(a->gas,b->gas,h,t);
    V4 *out=job->out+(z*2*n.y+y)*2*n.x+x;
    float trail=fire_trail(f,pos+.5f,at.time);
    if (gas.y+gas.z<.00012f) { *out=(V4){0,0,0,lo(trail,65000)}; continue; }
    V p=((pos+.5f)*box.pitch+box.o)*scale+.267f*(f->seed%257);
    V ra=tween(a->a,b->a,h,ta).xyz,rb=tween(a->b,b->b,h,tb).xyz;
    V4 pattern=lerp4(detail(p+rb*scale+29.375f),detail(p+ra*scale),w);
    float eddy=pattern.w;
    Stencil warp=stencil(n,pos+f->turbulence*(2.414f*pattern.xyz+.929f*eddy));
    float heat0=tween(a->wind,b->wind,h,t).w;
    V4 raw=gas;
    V glow=carbon(sat(.306f+.396f*heat0+.226f*gas.z))*(2.47f*sq(gas.z));
    gas=lerp4(gas,tween(a->gas,b->gas,warp,t),.896f);
    float heat=tween(a->wind,b->wind,warp,t).w;
    float phi=sat(.894f*gas.x+.428f*gas.w+.421f*gas.z+.248f*f->turbulence*eddy);
    float reaction=gas.z*sq(1-sq(2*phi-1));
    float flame=smooth(.051f,.427f,reaction)*(.194f+1.16f*reaction);
    float theta=sat(.223f+.412f*heat+.302f*gas.z+.271f*f->turbulence*eddy);
    V emission=f->radiance*(carbon(theta)*(14.9f*flame)+glow);
    float absorption=gas.y*f->soot+.748f*flame;
    if (f->breakup>0) sheet(job,pos,p+ra*scale,p+rb*scale+29.375f,w,pattern,gas,raw,
                            heat,heat0,&emission,&absorption);
    *out=v4(vmin(emission,rgb(65000)),lo(65000,absorption+trail));
  }
}
void fire_refine(Fire *f,Instant at,unsigned endpoint) {
  Refine r={f,at,f->heat[endpoint]};
  bs_rows(2*f->box.n.z,refine,&r);
}
