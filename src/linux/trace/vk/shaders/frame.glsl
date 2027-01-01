// Mirrors packet_layout.h. Only the tile changes between submissions.
layout(constant_id=0) const bool hasMaps=false;
layout(constant_id=1) const bool hasGloss=false;
layout(constant_id=2) const bool hasGlass=false;
layout(constant_id=3) const bool hasCoat=false;
layout(constant_id=4) const bool hasSun=false;
layout(constant_id=5) const bool hasAlpha=false;
layout(constant_id=6) const bool hasFog=false;
layout(constant_id=7) const bool clearShadows=false;
layout(constant_id=8) const bool hasPaint=false;
layout(constant_id=9) const bool hasHoldout=false;
layout(constant_id=10) const bool hasDispersion=false;
layout(constant_id=11) const bool hasTriplanar=false;
layout(constant_id=12) const bool hasSpecAa=false;
layout(constant_id=13) const bool hasFuzz=false;
layout(constant_id=14) const bool hasPom=false;
layout(constant_id=15) const bool hasPrint=false;
layout(constant_id=16) const bool hasCamMotion=false;
layout(constant_id=17) const bool hasScatter=false;
layout(constant_id=18) const bool hasMist=false;
layout(constant_id=19) const bool hasPrio=false;
layout(constant_id=20) const bool hasAir=false;
layout(constant_id=21) const bool hasSkin=false;
layout(constant_id=22) const bool hasPane=false;
layout(constant_id=23) const bool hasDetail=false;
layout(constant_id=24) const bool hasMatte=false;
layout(constant_id=25) const bool hasMedia=false;
layout(constant_id=26) const bool hasRock=false;
layout(constant_id=27) const bool hasFogAirExt=false;
layout(constant_id=28) const bool hasGroups=false;
layout(constant_id=29) const bool hasStellar=false;
layout(constant_id=30) const bool hasFiber=false;

struct Object {
    vec4 x,y,z,offset,base,emit,medium,finish,optic,detail,maps,pbr,coat,film;
    vec4 closeX,closeY,closeZ,closeOffset,cone,lamp,media,scatter;
    vec4 fuzz,surface,aux_maps,spec_tint,nx,ny,nz;
    uint mesh,mask,span,light;
};
struct Vertex { vec4 a,b; };
struct Pixel {
    vec4 total,normalZ,tintRough;
    uint id,samples;
    float second,third;
    vec4 worst,next;
};
layout(std430,binding=0) readonly buffer Camera {
    vec4 eye,aim,sky,quality,limits,tuning,dome,air,dust,env,reuse;
    vec4 closeEye,closeAim,shutter,lattice,probes,history,bank,box,extent;
    uvec2 size;
    uint top,lights,origin,rows,first,end,skyOffset,lightTree;
    uvec2 skySize;
    uint mode;
    float envP;
    uint backdrop,diBase,diOrigin,diRows,diFields,cells,iteration,panes;
    uint stellar,draws,orbit,count,coal,clusters;
    vec4 domain;
    float mapPitch;
    uint pilots,mists;
    float contactRange,contactLoss,fogSunInscatter,fogAnisotropy;
    uint extBase;
    vec4 fog0,fog1;
    uint tree[];
} cam;
layout(std430,binding=1) readonly buffer Instances { Object objects[]; };
layout(std430,binding=2) readonly buffer Indices { uint indices[]; };
layout(std430,binding=3) readonly buffer Vertices { Vertex vertices[]; };
layout(std430,binding=4) readonly buffer Metadata { vec4 metadata[]; };
layout(std430,binding=5) readonly buffer Tables { uint net[65536]; vec2 energy[39200]; float fuzz[3072]; } tables;
#ifdef SHAFTS
layout(std430,binding=6) buffer FogPixels { vec4 fogPixels[]; };
layout(std430,binding=7) buffer ShaftPlate { vec4 aux[]; };
#else
layout(std430,binding=6) buffer OutputPixels { Pixel pixels[]; };
layout(std430,binding=7) readonly buffer Backdrop { vec4 aux[]; };
#endif
layout(binding=8) uniform accelerationStructureEXT scene;
layout(binding=9) uniform sampler2D atlas;
layout(push_constant) uniform Tile { uint origin,rows,first,end; } tile;

const uint none=0xffffffffu,paneImage=0xfffffffdu;
// Per-sample light-group accumulator (mirrors PtLightGroups / pt_light_group in
// world.h); only accessed under hasGroups so specialization drops it when off.
vec3 sampleGroups[8];
uint lightGroup(Object m) {
    return (m.finish.w>=0. || m.finish.w==-3.) ? ((uint(m.offset.w)>>10u)&7u) : 0u;
}
void lgAdd(uint group,vec3 power) {
    if (hasGroups) sampleGroups[group&7u]+=power;
}
const float pi=3.141592653589793,tau=2.*pi,far=1.e30,ribbonRadius=1.e-30;
float copySign1(float x) { return (floatBitsToUint(x)&0x80000000u)!=0u ? -1. : 1.; }
struct Ray { vec3 o,d; };
struct Hit { float t; vec2 uv; uint id,tri; };
struct Net { uint seed,index; };
struct Surface {
    mat3 axes,coatAxes;
    vec3 point,geometric,base,emission;
    float rough,coatRough,coatWiden,metal,water,ao,footprint,err;
    bool front;
    vec3 level;
    vec2 tissue,strand;
};
float peak(vec3 v) { return max(v.x,max(v.y,v.z)); }
float sq(float x) { return x*x; }
float luma(vec3 v) { return dot(v,vec3(.2126,.7152,.0722)); }
float saturate(float x) { return clamp(x,0.,1.); }
vec3 saturate(vec3 x) { return clamp(x,0.,1.); }
vec3 unit(vec3 x) { return x*inversesqrt(max(1.e-32,dot(x,x))); }
mat3 basis(vec3 z) {
    vec3 x=unit(abs(z.y)<.99 ? vec3(z.z,0,-z.x) : vec3(0,z.z,-z.y));
    return mat3(x,cross(z,x),z);
}
vec3 offset(vec3 p,vec3 n) {
    ivec3 delta=ivec3(256.*n);
    vec3 bumped=intBitsToFloat(floatBitsToInt(p)+mix(delta,-delta,lessThan(p,vec3(0))));
    return mix(bumped,p+n/65536.,lessThan(abs(p),vec3(.03125)));
}
vec3 offsetErr(vec3 p,vec3 n,float err) {
    vec3 q=offset(p,n);
    if (dot(q-p,n)>=err) return q;
    return offset(p+n*err,n);
}
vec3 surfOffset(Surface s,vec3 n) { return offsetErr(s.point,n,s.err); }
float dielectric(float ci,float eta,float ct) {
    if (ct<=0.) return 1.;
    return .5*(sq((eta*ci-ct)/(eta*ci+ct))+sq((eta*ct-ci)/(eta*ct+ci)));
}
uint hash32(uint x) {
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    return x^(x>>16);
}
float number(uint x) { return (float(x>>9)+.5)/8388608.; }
float draw(Net n,uint dimension) {
    uint k=n.seed+dimension,axis=dimension;
    if (dimension>=96u) axis=(hasPane && dimension>=512u) ? dimension-512u+96u : 128u;
    if ((cam.mode&4u)!=0u || axis>=128u) return number(hash32(k+0x9e3779b9u*n.index));
    k=hash32(k);
    uint x=(tables.net[64u*n.index+axis/2u]>>(16u*(axis&1u)))&65535u;
    x^=x*0x3d20adeau;
    x=(x+k)*((k>>16)|1u);
    x^=x*0x05526c56u;
    x^=x*0x53a22864u;
    return number(bitfieldReverse(x));
}
vec2 disk(float a,float b) { return vec2(cos(tau*a),sin(tau*a))*sqrt(b); }
struct Lens { vec3 eye; mat3 axes; float slope,focus,aperture; };
vec3 cameraRight(vec3 f,float rollDeg) {
    vec3 r=vec3(-f.z,0,f.x);
    r=dot(r,r)>1.e-12 ? unit(r) : vec3(1,0,0);
    if (rollDeg==0.) return r;
    float roll=radians(rollDeg);
    return cos(roll)*r-sin(roll)*cross(r,f);
}
Lens lensAt(float time) {
    float t=(hasCamMotion && cam.closeEye.w!=0.) ? time : 0.;
    vec4 p=cam.eye+(cam.closeEye-cam.eye)*t;
    vec4 q=cam.aim+(cam.closeAim-cam.aim)*t;
    vec3 f=unit(q.xyz-p.xyz);
    float spin=cam.bank.y-cam.bank.x;
    float sa=abs(spin),sn=floor(sa/360.);
    float wrap=sign(spin)*(sn+step(180.,sa-360.*sn));
    vec3 r=cameraRight(f,cam.bank.x+t*(spin-360.*wrap));
    if (hasCamMotion && t>0.) {
        vec3 a=unit(cam.aim.xyz-cam.eye.xyz);
        if (max(abs(a.y),abs(f.y))>.997) {
            vec3 b=unit(cam.closeAim.xyz-cam.closeEye.xyz);
            vec3 h=mix(cameraRight(a,cam.bank.x),cameraRight(b,cam.bank.y),t);
            if (dot(h,h)>1.e-9) r=unit(h-f*dot(h,f));
        }
    }
    return Lens(p.xyz,mat3(r,cross(r,f),f),p.w,q.w,mix(cam.sky.w,cam.shutter.x,t));
}
vec3 pinhole(Lens l,vec2 p) {
    vec2 uv=(p*2.-vec2(cam.size))*vec2(1,-1)*l.slope/float(cam.size.y);
    return l.axes*vec3(uv,1);
}
float pixelFilter(float u,float width) {
    float x=(2.*u-1.)*.9901,y=-log(1.-x*x)/.147,a=2./(pi*.147)-.0735*y;
    return .5+width*sqrt(2.*y/(sqrt(a*a+y)+a))*copySign1(x);
}
Ray primary(Lens l,vec2 p,Net n) {
    vec2 j=vec2(draw(n,0u),draw(n,1u));
    if (hasStellar && cam.orbit!=none) j=vec2(pixelFilter(j.x,.4165),pixelFilter(j.y,.4165));
    vec3 d=pinhole(l,p+j);
    if (l.aperture<=0.) return Ray(l.eye,unit(d));
    float a=draw(n,2u),b=draw(n,3u),blades=cam.bank.z;
    vec2 q=disk(a,b);
    if (blades>=3.) {
        float k=a*blades,r=floor(k)/blades+cam.bank.w/360.;
        q=mix(disk(r,1.),disk(r+1./blades,1.),fract(k))*sqrt(b);
    }
    vec3 delta=(l.axes[0]*q.x+l.axes[1]*q.y)*l.aperture;
    return Ray(l.eye+delta,unit(d*l.focus-delta));
}
