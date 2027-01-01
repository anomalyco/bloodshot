// World-space Burley diffusion and volumetric 3D Random-Walk SSS (Chiang et al. 2016 /
// OpenPBR 1.0). Mirrors src/linux/trace/surface.c:pt_diffuse and subsurface_walk.h.
struct SkinPoint { vec3 p,n,g; };

void skinFootprint(vec2 st,vec2 u,vec2 v,vec2 bary,vec3 ab,vec3 ac,vec3 dir,
                   float mapScale,float width,out vec2 uv,out vec2 dx,out vec2 dy) {
    vec2 flip=vec2(1,-1)*mapScale;
    uv=(st+bary.x*u+bary.y*v)*flip+vec2(0,1);
    mat3 frame=basis(dir);
    vec3 x=cross(ac,dir),y=cross(dir,ab);
    float d=dot(x,ab);
    vec2 scale=flip*(abs(d)>1.e-24 ? width/d : 0.);
    dx=scale*(u*dot(x,frame[0])+v*dot(y,frame[0]));
    dy=scale*(u*dot(x,frame[1])+v*dot(y,frame[1]));
}
vec3 skinNormal(Object m,vec3 n,vec3 g,vec3 ab,vec3 ac,vec2 u,vec2 v,vec2 uv,vec2 dx,vec2 dy) {
    float det=u.x*v.y-u.y*v.x;
    mat3 tb=tangent(n,(ab*v.y-ac*u.y)*(det<0. ? -1. : 1.),(ac*u.x-ab*v.x)*det);
    float flipY=(floatBitsToUint(m.pbr.w)&0x80000000u)!=0u ? -1. : 1.;
    vec3 q=2.*footprintMap(m.maps.y,false,uv,dx,dy)-1.;
    vec3 slope=(tb[0]*q.x+tb[1]*(q.y*flipY))*(m.detail.y/max(.1,q.z));
    float z=dot(slope,g);
    if (z<0.) slope*=min(1.,-.8*dot(n,g)/z);
    return unit(n+slope);
}
bool skinReceiver(uint id,vec3 start,vec3 axis,float reach,float width,float side,
                  float metalU,out SkinPoint res) {
    vec3 dir=-axis;
    Hit h=traceRay(Ray(start,dir),2u,0.,reach,0u,false);
    if (h.id!=id) return false;
    Object m=objects[id];
    uvec3 ix=corners(id,h.tri);
    Vertex a=vertices[ix.x],b=vertices[ix.y],c=vertices[ix.z];
    mat3 tr=mat3(m.x.xyz,m.y.xyz,m.z.xyz);
    vec3 ab=tr*(b.a.xyz-a.a.xyz),ac=tr*(c.a.xyz-a.a.xyz);
    vec3 tg=unit(cross(ab,ac));
    vec3 n=normalAt(m,a,b,c,h.uv,tg);
    if (dot(n,axis)*side<.66 || abs(dot(tg,axis))<.66) return false;
    vec3 g=dot(n,tg)>0. ? tg : -tg;
    bool hasMetalMap=m.emit.w>0. && (m.pbr.x!=0. || m.pbr.z!=0.);
    if (hasMaps && (m.maps.y!=0. || m.maps.z!=0. || hasMetalMap)) {
        vec2 st=a.b.zw,u=b.b.zw-st,v=c.b.zw-st,uv,dx,dy;
        skinFootprint(st,u,v,h.uv,ab,ac,dir,m.maps.w,width,uv,dx,dy);
        if (m.maps.z!=0. && footprintMap(m.maps.z,false,uv,dx,dy).y<.5) return false;
        if (hasMetalMap) {
            float metal=m.emit.w;
            if (m.pbr.x!=0.) metal*=footprintMap(m.pbr.x,false,uv,dx,dy).z;
            if (m.pbr.z!=0.) metal*=footprintMap(m.pbr.z,false,uv,dx,dy).x;
            if (metal>=1. || (metal>0. && metalU<metal)) return false;
        }
        if (m.maps.y!=0.) n=skinNormal(m,n,g,ab,ac,u,v,uv,dx,dy);
    }
    res=SkinPoint(start-axis*h.t,n,g);
    return true;
}

bool rwFinite1(float x) { return (floatBitsToUint(x)&0x7fffffffu)<0x7f800000u; }
bool rwFinite3(vec3 v) { return rwFinite1(v.x) && rwFinite1(v.y) && rwFinite1(v.z); }
float rwRand(inout uint state) { state+=0x9e3779b9u; return number(hash32(state)); }
vec3 rwExpNeg(vec3 t) { return mix(exp(-min(t,vec3(80.))),vec3(0),greaterThan(t,vec3(80.))); }
vec3 rwHgDir(vec3 d,float g,float u0,float u1) {
    float mu=abs(g)<1.e-4 ? 2.*u0-1. : (1.+g*g-sq((1.-g*g)/(1.-g+2.*g*u0)))/(2.*g);
    mu=clamp(mu,-1.,1.);
    vec2 xy=disk(u1,max(0.,1.-mu*mu));
    mat3 b=basis(d);
    return unit(b[0]*xy.x+b[1]*xy.y+d*mu);
}
Hit rwSameInstanceHit(uint id,vec3 origin,vec3 dir,float tMax) {
    Ray r=Ray(origin,dir);
    float tMin=0.;
    for (uint skip=0u;skip<16u;skip++) {
        Hit h=traceRay(r,2u,tMin,tMax,0u,false);
        if (h.id==none) break;
        if (h.id==id && h.t>1.e-7) return h;
        float adv=h.t>0. ? uintBitsToFloat(floatBitsToUint(h.t)+1u) : 1.e-6;
        tMin=max(tMin,adv);
        if (tMin>tMax) break;
    }
    return Hit(tMax,vec2(0),none,none);
}
SkinPoint tissueRandomWalk(uint id,Surface s,vec3 d,float g,float width,vec3 u,out vec3 gain) {
    Object m=objects[id];
    vec3 axis=s.geometric;
    SkinPoint at=SkinPoint(s.point,m.maps.y!=0. ? s.axes[2] : s.level,axis);
    gain=vec3(0);
    vec3 A=saturate(s.base);
    if (peak(A)<=0. || !rwFinite3(A)) return at;
    vec3 sv=vec3(4.09712)+4.20863*A-sqrt(max(vec3(0),vec3(9.59217)+41.6808*A+17.7126*A*A));
    vec3 s2=saturate(sv*sv);
    vec3 alpha=min(vec3(.999999),max(vec3(0),(vec3(1)-s2)/max(vec3(1.e-6),vec3(1)-g*s2)));
    vec3 sigmaT=max(vec3(1)/max(d,vec3(1.e-5)),vec3(1.e-6));
    vec3 sigmaS=alpha*sigmaT;
    if (!rwFinite3(sigmaT) || !rwFinite3(sigmaS)) return at;
    uint rng=hash32(floatBitsToUint(u.x)^0xc2b2ae35u)
           ^ hash32(floatBitsToUint(u.y)^0x9e3779b9u)
           ^ hash32(floatBitsToUint(u.z)^0x85ebca6bu);
    vec3 inN=-axis,pos=surfOffset(s,inN);
    mat3 eb=basis(inN);
    float ur=rwRand(rng)*.9999,uphi=rwRand(rng);
    vec2 dxy=disk(uphi,ur);
    vec3 dir=unit(eb[0]*dxy.x+eb[1]*dxy.y+inN*sqrt(max(1.e-6,1.-ur)));
    vec3 throughput=vec3(1);
    for (int step=0;step<32;step++) {
        float wsum=throughput.x+throughput.y+throughput.z;
        if (!(wsum>1.e-20) || !rwFinite3(throughput)) break;
        vec3 pmf=throughput/wsum;
        float uc=rwRand(rng);
        int ch=uc<pmf.x ? 0 : (uc<pmf.x+pmf.y ? 1 : 2);
        if (pmf[ch]<=0.) ch=pmf.x>=pmf.y ? (pmf.x>=pmf.z ? 0 : 2) : (pmf.y>=pmf.z ? 1 : 2);
        float t=-log(max(1.e-7,1.-rwRand(rng)))/sigmaT[ch];
        if (!rwFinite1(t) || !(t>0.)) break;
        Hit h=rwSameInstanceHit(id,pos,dir,t);
        if (h.id!=none) {
            vec3 tr=rwExpNeg(sigmaT*h.t);
            float pdf=dot(pmf,tr);
            if (!(pdf>1.e-30)) break;
            throughput*=tr/pdf;
            if (!rwFinite3(throughput)) break;
            gain=clamp(throughput,vec3(0),vec3(64.));
            uvec3 ix=corners(id,h.tri);
            Vertex a=vertices[ix.x],b=vertices[ix.y],c=vertices[ix.z];
            mat3 xf=mat3(m.x.xyz,m.y.xyz,m.z.xyz);
            vec3 ab=xf*(b.a.xyz-a.a.xyz),ac=xf*(c.a.xyz-a.a.xyz);
            vec3 tg=unit(cross(ab,ac));
            vec3 facet=dot(tg,dir)>=0. ? tg : -tg;
            vec3 n=normalAt(m,a,b,c,h.uv,tg);
            if (dot(n,facet)<0.) n=-n;
            if (hasMaps && m.maps.y!=0.) {
                vec2 st=a.b.zw,du=b.b.zw-st,dv=c.b.zw-st,uv,dx,dy;
                skinFootprint(st,du,dv,h.uv,ab,ac,dir,m.maps.w,width,uv,dx,dy);
                n=skinNormal(m,n,facet,ab,ac,du,dv,uv,dx,dy);
            }
            return SkinPoint(pos+dir*h.t,n,facet);
        }
        pos+=dir*t;
        vec3 tr=rwExpNeg(sigmaT*t);
        float pdf=dot(pmf,sigmaT*tr);
        if (!(pdf>1.e-30)) break;
        throughput*=(sigmaS*tr)/pdf;
        if (!rwFinite3(throughput)) break;
        if (step>=4) {
            float q=clamp(peak(throughput),.05,.95);
            if (rwRand(rng)>=q) break;
            throughput/=q;
        }
        float u0=rwRand(rng),u1=rwRand(rng);
        dir=rwHgDir(dir,g,u0,u1);
    }
    return at;
}

vec3 applySubsurface(uint id,float width,Net n,uint key,inout Surface s,inout Closure l) {
    uint salt=n.seed+key+0x9e3779b9u*n.index;
    if (s.metal>=1. || number(hash32(salt^0xdd9d2471u))>=s.tissue.x) return vec3(1);
    bool fuzzRefl=hasFuzz && l.pf>0.;
    float spec=fuzzRefl ? clamp(l.ps+l.pc+l.pf,.25,.9)
                        : ((peak(l.f0)>0. || l.ps>0. || l.coat>0.) ? clamp(l.ps+l.pc,.25,.6) : 0.);
    if (number(hash32(salt^0x77ee963fu))<spec) {
        l.kd=vec3(0);
        l.through=0.;
        if (fuzzRefl) {
            float gsum=l.ps+l.pc+l.pf;
            l.ps/=gsum; l.pc/=gsum; l.pf=max(0.,1.-l.ps-l.pc);
        } else {
            float gsum=l.ps+l.pc;
            if (gsum>0.) { l.ps/=gsum; l.pc/=gsum; }
            else { l.ps=1.; l.pc=0.; }
        }
        return vec3(1./spec);
    }
    if (l.through>0.) {
        if (number(hash32(salt^0x6b3e19c5u))<l.through) {
            float dtGain=1.;
            if (hasFuzz && l.fuzzWeight>0.) {
                dtGain*=1.-l.fuzzWeight*l.fuzzLtc.z;
                l.fuzzWeight=0.;
                l.pf=0.;
            }
            l.through=1.;
            l.ps=0.; l.pc=0.;
            return vec3(dtGain/(1.-spec));
        }
        l.through=0.;
    }
    Object m=objects[id];
    float mm=m.closeZ.w;
    vec3 db=abs(s.base-.33),db2=db*db;
    vec3 d=peak(m.media.xyz)>0. ? max((mm>0. ? mm : 1.)*m.media.xyz,vec3(1.e-5))
                                : max(mm*vec3(2.353,.879,.666)/(3.5+100.*db2*db2),vec3(1.e-20));
    SkinPoint at;
    vec3 gain;
    if (m.lamp.z<=-1.) {
        float g=clamp(-m.lamp.z-2.,-.9,.9);
        vec3 u3=vec3(draw(n,key+10u),number(hash32(salt^0xa14159e3u)),number(hash32(salt^0x4da7bdbbu)));
        at=tissueRandomWalk(id,s,d,g,width,u3,gain);
        if (peak(gain)<=0.) return vec3(0);
        // Random-walk SSS already includes mapped pigment via single-scattering albedo.
        l.kd=vec3(s.ao*(1.-s.metal));
        l.diffuseRough=0.;
    } else {
        float u=draw(n,key+10u),a=3.*peak(d),k=.82;
        float tail=(1.-u)*(1.+k*u),r=-a*log(tail);
        float dr=a*(1.-k+2.*k*u)/tail;
        vec2 xy=r*disk(number(hash32(salt^0xa14159e3u)),1.);
        vec3 p=s.point,axis=s.geometric;
        at=SkinPoint(p,m.maps.y!=0. ? s.axes[2] : s.level,axis);
        float reach=.44*r,dist=r,jac=1.;
        vec3 start=p+basis(axis)*vec3(xy,reach);
        bool hasMetalMap=hasMaps && m.emit.w>0. && (m.pbr.x!=0. || m.pbr.z!=0.);
        float metalU=hasMetalMap ? number(hash32(salt^0x517cc1b7u)) : 1.;
        SkinPoint hitAt;
        if (reach>length(offset(p,axis)-p) && skinReceiver(id,start,axis,2.*reach,width,1.,metalU,hitAt)) {
            at=hitAt;
            dist=max(r,length(at.p-p));
            jac=r/(dist*abs(dot(axis,at.g)));
        }
        vec3 e=rwExpNeg(dist/(3.*d));
        gain=.25*(e+e*e*e)/d*(jac*dr);
        if (s.tissue.y>.15) {
            SkinPoint back;
            vec3 inside=offset(at.p,-at.g);
            float backU=hasMetalMap ? number(hash32(salt^0x27d4eb2fu)) : 1.;
            if (skinReceiver(id,inside,at.g,12.*max(mm,peak(d)),width,-1.,backU,back)) {
                vec3 share=.5*s.tissue.y*rwExpNeg(length(at.p-back.p)/(3.*d));
                float chance=peak(share);
                if (number(hash32(salt^0x4da7bdbbu))<chance) { gain*=share/chance; at=back; }
                else gain*=(1.-share)/(1.-chance);
            }
        }
    }
    if (hasFuzz && l.fuzzWeight>0.) {
        gain*=1.-l.fuzzWeight*l.fuzzLtc.z;
        l.fuzzWeight=0.;
        l.pf=0.;
    }
    s.point=at.p; s.geometric=at.g;
    s.axes=basis(at.n);
    s.coatAxes=s.axes;
    l.coatAxes=s.axes;
    if (hasCoat && l.coat>0.) {
        l.kd*=l.remaining*mix(vec3(1),l.coatReturn*coatPath(l.id,2./3.),l.coat);
        l.remaining=vec3(1);
    }
    l.view=vec3(0,0,1); l.coatView=vec3(0,0,1);
    l.ps=0.; l.pc=0.; l.coat=0.;
    return gain/(1.-spec);
}
