// A rotating stellar frame for the continuum, the electron/dust column and
// the footpoints of the hydrogen line. Background sources are inertial.
// Same emissivity model and coefficients as pathtrace_corona_mac.m.
#include "stellar.h"
#include "air.h"

static V rotate(V p,float t) {
  float a=.0047f*t,c=cosf(a),s=sinf(a);
  return v3(p.x*c-p.z*s,p.y,p.x*s+p.z*c);
}
V pt_continuum(const Material *m,V normal,V outgoing) {
  if (!m->base.y) return m->emit.xyz;
  float mu=sat(dot(normal,outgoing)),t=m->base.z;
  V center=1-v3(.43f,.61f,.78f)*(1-mu);
  V opacity=v3(lerp(.46f,1,smooth(.04f,.39f,mu)),lerp(.087f,1,smooth(.153f,.53f,mu)),
                lerp(.014f,1,smooth(.198f,.625f,mu)));
  V p=rotate(normal,t);
  float cells=pt_noise(415*p+.061f*t)-.5f;
  V flux=center*opacity*(1+(.39f-.27f*mu)*cells);
  if (m->finish.y>0) {
    float eddy=pt_noise(31*p+.047f*t),pores=pt_noise(128*p+.73f*eddy-.11f*t);
    float convection=.5f*pores+.28f*eddy+.22f*cells;
    float lane=expf(-sq((pores-.48f-.13f*cells)*13));
    float h=sat(mu+(.34f*(convection-.39f)-.034f*lane)*(1-mu));
    V rim=v3(lerp(.176f,1,smooth(.01f,.49f,h)),lerp(.043f,1,smooth(.086f,.71f,h)),
             lerp(.0032f,1,smooth(.24f,.89f,h)));
    flux=mix(flux,center*rim*(1+(.45f-.36f*mu)*cells-.13f*lane),m->finish.y);
  }
  return m->emit.xyz*mix(rgb(1),flux,m->base.y);
}
static inline float distance2(V2 x) { return x.x*x.x+x.y*x.y; }
static V galaxy(V d,float pitch) {
  V q=d*88;
  float cloud=pt_noise(q),wisp=pt_noise(3.3f*q+1.5f*cloud);
  float knot=pt_noise(11*q+.9f*wisp),dust=pt_noise(38*q+.65f*knot);
  float depth=.42f*cloud+.31f*wisp+.18f*knot+.09f*dust;
  float latitude=dot(unit(v3(.382f,.924f,.0089f)),d)+.009f*(cloud-.5f)+.002f*(wisp-.5f);
  float lane=expf(-sq(latitude/.0098f));
  float absorber=smooth(.31f,.66f,depth)*expf(-sq((latitude+.0014f)/.0043f));
  V mist=mix(v3(.41f,.54f,.88f),v3(1,.77f,.565f),wisp);
  mist*=.018f*lane*(.36f+1.85f*sq(depth))*(1-.93f*absorber);
  V2 uv=935*d.xy,tile=__builtin_elementwise_floor(uv);
  unsigned k=hash32((int)tile.x*1733u+(int)tile.y*0xa511e9b3u);
  V2 delta=uv-tile-(.16f+.68f*(V2){uniform(k+3),uniform(k+13)});
  V tint=mix(v3(.45f,.6f,1),v3(1,.61f,.34f),uniform(k+119));
  float power=powf(uniform(k+1),32)*(.038f+.18f*lane)*(1-.86f*absorber);
  return mist+tint*power*expf(-1.47f*distance2(delta/hi(1.e-6f,935*pitch)));
}
static V sky(V d,float pitch,float activity) {
  V a=vabs(d),f=a.x>hi(a.y,a.z) ? d.yzx : a.y>a.z ? d.zxy : d;
  V2 uv=255*f.xy/hi(1.e-10f,fabsf(f.z)),tile=__builtin_elementwise_floor(uv);
  unsigned k=hash32((int)tile.x+1733u*(int)tile.y+(f.z>0 ? 811u : 0));
  V2 delta=uv-tile-(.12f+.76f*(V2){uniform(k),uniform(k+23)});
  float mag=uniform(k+61),r=distance2(delta/hi(1.e-7f,255*pitch));
  V tint=mix(v3(.58f,.72f,1),v3(1,.82f,.62f),uniform(k+357));
  V s=tint*expf(-r*1.43f)*powf(mag,12);
  if (activity>0) {
    V hot=mix(v3(.42f,.59f,1),v3(1,.623f,.34f),uniform(k+357));
    float psf=expf(-r*1.02f)+.042f*expf(-r*.14f);
    s=mix(s,galaxy(d,pitch)+hot*psf*powf(mag,16),activity);
  }
  return s;
}

// Sheared loops anchored in the chromosphere.
static float filament(V p,V foot,float height,float lean,float width) {
  V center=unit(foot);
  float h=dot(p,center)-1;
  if (h<0 || h>height+4*width) return 0;
  V x=unit(cross(v3(0,0,1),center)),b=cross(center,x);
  float u=dot(p,x),v=dot(p,b),across=u*lean+v;
  float bend=u-(.35f+lean)*h+.009f*(pt_noise(63*p)-.5f);
  float dr=hypotf(bend*(1.49f+.52f*lean),h)-height+.016f*(pt_noise(47*p)-.5f);
  float core=expf(-sq(dr/width)-sq(across/(3*width)));
  float veil=expf(-sq((dr+2.9f*width)/(1.3f*width))-sq((across-width)/(5*width)));
  return (core+.46f*veil)*(.02f+2.3f*sq(pt_noise(p*157)));
}
static float hydrogen(V p,float h,bool active) {
  float strands=pt_noise(183*p)+.33f*pt_noise(478*p);
  float chromosphere=expf(-h/(.0028f+.0016f*strands))*(1+3*sq(strands));
  float loops=filament(p,v3(.906f,.422f,.048f),.046f,.39f,.0028f)
             +filament(p,v3(.349f,.937f,-.04f),.095f,-.27f,.0032f)
             +filament(p,v3(.420f,.907f,-.025f),.050f,.16f,.0021f)
             +filament(p,v3(-.967f,.253f,.025f),.101f,-.47f,.0030f)
             +filament(p,v3(-.246f,-.969f,.054f),.082f,.32f,.0025f)
             +filament(p,v3(.783f,-.622f,-.025f),.067f,.18f,.0021f);
  float extra=0;
  if (active) extra=filament(p,v3(-.958f,.288f,.044f),.138f,-.38f,.0022f)
                   +filament(p,v3(.398f,.919f,-.02f),.083f,-.21f,.0026f)
                   +filament(p,v3(-.285f,-.959f,.038f),.069f,.51f,.0021f)
                   +filament(p,v3(.829f,-.559f,-.051f),.091f,-.26f,.0021f);
  return 16*chromosphere+119*loops+126*extra;
}
// Local emissivity per stellar radius. Paths follow the magnetic footpoint
// rather than a polar texture; electrons and dust do not share a phase law.
static V quiet(V p,V rd,V c) {
  float inv=1/sqrtf(hi(1,dot(p,p))),r=1/inv,h=r-1;
  V n=p*inv,pole=unit(v3(-.251f,.959f,.13f));
  float mu=dot(pole,n),sheet=mu+.17f*n.x*n.z+.068f*(2*sq(n.z)-1);
  float helmet=expf(-sq(sheet/(.043f+.42f*expf(-h*3.7f))));
  V perp=n-mu*pole;
  V field=unit(n+.33f*(1-inv)*mu*perp+.053f*(1-inv)*cross(pole,n));
  V foot=field+.029f*(pt_noise(6*field)-.5f)*pole;
  foot.z*=.40f+.18f*mu*mu;
  float plume=pt_noise(8.1f*foot),wisps=pt_noise(29*foot+.62f*plume);
  float silk=pt_noise(104*foot+.8f*wisps);
  float structure=.09f+3.76f*powf(.44f*plume+.31f*wisps+.25f*silk,3);
  float wind=(.16f+1.35f*helmet+.29f*sq(1-mu*mu))*structure;
  float ct=dot(rd,n),thomson=.75f*(1+ct*ct);
  float electrons=powf(inv,3.5f)*wind,closed=9*powf(inv,28)*(.32f+.86f*structure);
  float k=c.x*thomson*inv*inv*(electrons+closed);
  float dust=c.y*powf(inv,3.1f)*(.08f+wind)*(.46f+1.6f*sq(.5f-.5f*ct));
  float line=c.z && h<.12f ? c.z*hydrogen(p,h,false) : 0;
  return (v3(.94f,1,1.083f)*k+v3(1,.012f,.036f)*dust+v3(1,.002f,.014f)*line)*(1-smooth(3.4f,5.5f,r));
}
static V magnetic(V p,V rd,V c) {
  float inv=1/sqrtf(hi(1,dot(p,p))),r=1/inv,h=r-1,freedom=1-inv;
  V n=p*inv,b=v3(.967f*p.x+.255f*p.y,.967f*p.y-.255f*p.x,p.z);
  V2 u=b.xy/sqrtf(hi(1.e-5f,distance2(b.xy)));
  float ct=dot(rd,n),mu=u.y+.068f*b.z*inv+.037f*u.x;
  float sheet=mu-.145f*u.x*n.z+.057f*sq(n.z);
  float cusp=expf(-sq(sheet/(.052f+.46f*expf(-2.5f*h))));
  float fan=expf(-sq((mu+.33f*u.x-.13f*n.z)/(.036f+.25f*inv)));
  float pole=fabsf(u.y),stretch=1+.94f*freedom*(1-pole);
  V tangent=v3(-u.y,u.x,0);
  V root=unit(v3(u.x,u.y*stretch,0))+tangent*(freedom*u.x*(.18f-.39f*u.y*u.y));
  root.z=.074f*b.z*inv;
  float weather=pt_noise(root*6.7f),tide=pt_noise(root*17+weather);
  V foot=root+tangent*(.069f*(weather-.5f)+.019f*(tide-.5f));
  float tilt=sinf(8*h+15*weather+1.3f*b.z);
  V strand=foot+tangent*(.012f*tilt+.013f*n.z);
  float ropes=pt_noise(57*strand+.22f*tide),threads=pt_noise(217*strand+.54f*ropes);
  V other=root-tangent*(.069f*freedom+.017f*tilt);
  float swirl=pt_noise(96*other+.8f*weather),silk=pt_noise(343*other+.45f*swirl);
  float broad=.13f+3.28f*sq(.59f*weather+.41f*tide);
  float braid=.09f+2.78f*sq(.53f*ropes+.47f*threads)+1.54f*sq(.7f*swirl+.3f*silk);
  float polar=.17f+.33f*pole+.26f*sq(1-pole);
  float height=hi(0,sqrtf(distance2(b.xy))-1),pinch=1-expf(-1.56f*height);
  float spine=u.y+u.x*(.034f-.095f*pinch)+.0023f*b.z;
  float label=spine*(1+.98f*pinch)+.029f*pinch*sinf(24*spine+3.8f*height+b.z*.6f);
  float loop=spine-.12f*u.x*pinch;
  float seat=expf(-sq(1.13f*label))*(.68f+.52f*sq(sinf(4.36f*label+u.x*1.46f)));
  V uvw=v3(label,1.68f*u.x+.31f*height,.21f*b.z);
  float clump=pt_noise(uvw*v3(15,1,1)),veil=pt_noise(uvw*v3(79,2,2)+.47f*clump);
  float fibre=pt_noise(uvw*v3(281,3,3)+.43f*veil);
  float helix=pt_noise(v3(loop*172,1.7f*u.x+height,b.z*.37f)+.31f*clump);
  float fibres=sq(.2f+clump)*(.24f+2.4f*sq(veil)+4.9f*sq(sq(fibre))+1.5f*sq(helix));
  float streamer=seat*fibres*expf(-sq(.86f*b.z));
  float wind=(.99f*polar+1.27f*cusp+.68f*fan)*broad*braid+1.42f*streamer;
  float closed=8.1f*powf(inv,28)*(.29f+.43f*braid);
  float k=c.x*.75f*(1+ct*ct)*(closed+powf(inv,4.72f)*wind);
  float dust=c.y*powf(inv,3.02f)*(.16f+.87f*wind)*(.49f+1.45f*sq(.5f-.5f*ct));
  float line=h<.15f && c.z ? c.z*hydrogen(p,h,true) : 0;
  V pearl=mix(v3(.76f,.948f,1.27f),v3(.98f,1.028f,1.037f),tide);
  V red=v3(1,.007f,.034f)*(dust*(.18f+1.32f*sq(freedom)+1.15f*sq(helix))+line);
  return (pearl*k+red)*(1-smooth(3.4f,5.5f,r));
}

// Clip in stellar radii, including observers inside the cloud. Share the
// same shifted-comb extinction on the camera and the light connections.
typedef struct {
  Ray axis;
  float b2,start,end;
} Column;
static Column column(const Material *m,Ray ray,float distance) {
  float radius=m->x.x;
  V o=(ray.o-m->origin.xyz)/radius;
  float t=-dot(o,ray.d);
  V p=o+t*ray.d;
  float b2=dot(p,p),extent=sqrtf(hi(0,5.5f*5.5f-b2));
  return (Column){{rotate(p,m->base.z),rotate(ray.d,m->base.z)},b2,hi(-t,-extent),lo(distance/radius-t,extent)};
}
static float transmission(Column q,float z,float density,unsigned key) {
  float d=z-q.start;
  return pt_comb(NULL,q.axis.o+q.start*q.axis.d,d*q.axis.d,d*density,key,8);
}
float pt_coronal_T(const Material *m,Ray ray,float distance,unsigned key) {
  if (!m->optic.w) return 1;
  Column q=column(m,ray,distance);
  return q.start<q.end ? transmission(q,q.end,m->optic.w,key) : 1;
}
static V integrate(const Material *m,Column q,unsigned s,unsigned strata,unsigned seed) {
  if (q.start>=q.end) return rgb(0);
  // Concentrate the quadrature around the closest approach, sharing it
  // between subpixel rays. Include dz/dx of the asinh substitution.
  float width=.045f+lo(1.9f,1.5f*fabsf(q.b2-1));
  float first=asinhf(q.start/width),end=asinhf(q.end/width),activity=m->finish.y;
  unsigned budget=q.b2<1.27f ? 144 : q.b2<3 ? 80 : 48;
  if (activity>0) budget=q.b2<1.39f ? 192 : q.b2<3 ? 48 : 28;
  unsigned steps=(budget+strata-1)/strata;
  float dx=(end-first)/steps;
  float tr=1,prev_z=q.start,span=q.end-q.start;
  V total=rgb(0);
  for (unsigned j=0;j<steps;j++) {
    float z=width*sinhf(first+dx*(j+(s+.5f)/strata));
    if (m->optic.w>0 && z>prev_z) {
      float d=z-prev_z;
      unsigned taps=steps==1 ? 8u : (unsigned)bound(ceilf(8.f*d/span),1.f,8.f);
      tr*=pt_comb(NULL,q.axis.o+prev_z*q.axis.d,d*q.axis.d,d*m->optic.w,hash32(seed+j),taps);
      prev_z=z;
    }
    V p=q.axis.o+z*q.axis.d;
    V color=activity<1 ? quiet(p,q.axis.d,m->cone.xyz) : rgb(0);
    if (activity>0) color=mix(color,magnetic(p,q.axis.d,m->cone.xyz),activity);
    if (m->optic.w>0) color*=tr;
    total+=color*sqrtf(sq(width)+sq(z));
  }
  return total*(dx*lum(m->emit.xyz)*m->base.x);
}
V pt_corona(const World *w,Ray r,float length,float pitch,unsigned s,unsigned strata,unsigned seed,
            PtLightGroups *lg) {
  V total=rgb(0);
  for (unsigned i=0;i<w->count;i++) {
    const Material *m=&w->objects[i].m;
    if (m->finish.w!=4) continue;
    if (peak(m->cone.xyz)>0) {
      V c=integrate(m,column(m,r,length),s%strata,strata,seed);
      total+=c;
      pt_lg_add(lg,pt_light_group(m),c);
    }
    if (m->cone.w && length==FLT_MAX) {
      V c=m->cone.w*sky(r.d,pitch,m->finish.y);
      total+=c;
      pt_lg_add(lg,0u,c);
    }
  }
  return total;
}
// Conservative coverage budget chosen before jitter. Never mask a pixel
// with the sphere estimate: both eye and shadow rays still see the mesh.
unsigned pt_limb(const Exposure *e,unsigned x,unsigned y,unsigned count) {
  const World *w=e->world;
  const float *c=w->c;
  Lens pin=pt_lens(c,.5f);
  V axis=unit(axis_ray(pin,x+.5f,y+.5f,e->width,e->height));
  bool edge=false;
  if (w->orbit) {
    const Object *o=w->orbit;
    float radius=o->m.cone.x,relief=o->m.cone.y ? o->m.cone.y : .017f*radius;
    V center=at_time(o,.5f).o-pin.eye;
    float height=norm(cross(center,axis))-radius;
    float width=2*pin.slope*norm(center)/e->height;
    float sweep=.5f*norm(at_time(o,1).o-o->open.o);
    edge=fabsf(height)<relief+3*width+sweep;
    if (edge) count=hi(count,64);
    else if (height>0) count=lo(count,2);
  }
  for (unsigned j=0;j<w->light_count && c[BS_CAM_EDGE_BUDGET]>count;j++) {
    const Material *m=&w->objects[w->lights[j]].m;
    if (m->finish.w!=4) continue;
    V delta=m->origin.xyz-pin.eye,mid=cross(delta,axis);
    float width=2*pin.slope*norm(delta)/e->height,sweep=0;
    if (c[BS_CAM_CLOSE_TAN_HALF_FOV]) for (int k=0;k<2;k++) {
      Lens end=pt_lens(c,k);
      V dir=unit(axis_ray(end,x+.5f,y+.5f,e->width,e->height));
      sweep=hi(sweep,norm(cross(m->origin.xyz-end.eye,dir)-mid));
    }
    if (fabsf(norm(mid)-m->x.x)<hi(1.68f*width,sweep+width))
      count=w->orbit && !edge && sweep<width ? lo(64,c[BS_CAM_EDGE_BUDGET]) : c[BS_CAM_EDGE_BUDGET];
  }
  return count;
}
