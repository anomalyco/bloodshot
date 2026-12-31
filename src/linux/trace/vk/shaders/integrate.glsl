// Local static Mist3D pockets (mirrors air.c:pt_mist; shares ptNoise in air.glsl).
vec2 mistEddy(vec2 p,vec2 axis,float strength) {
    vec2 d=p-axis;
    float a=strength/(.065+dot(d,d));
    return axis+cos(a)*d+sin(a)*vec2(-d.y,d.x);
}
float mistFilament(vec3 q,float roll,float seed) {
    float core=saturate(1.-dot(q,q)),a=seed+.47*roll;
    vec3 b=vec3(q.xy,.033*q.z)+vec3(.018,-.035,.04)*roll;
    vec2 curls=.012*vec2(ptNoise(121.*b+seed),ptNoise(139.*b-seed));
    curls+=.032*vec2(ptNoise(29.*b+seed),ptNoise(31.*b-seed));
    curls+=.085*vec2(ptNoise(9.*b+seed),ptNoise(11.*b-seed));
    vec2 p=q.xy+.811*(curls-.063);
    p+=.037*sin(11.*p.yx+cos(7.*p+seed)+a)+.008*sin(53.*p.yx+.12*q.z-a);
    p.x+=.10*sin(6.*p.y+.086*q.z-a);
    p.y+=.213*sin(5.*p.x+.108*q.z+seed)+.076*sin(10.*p.x+.38*q.z+a);
    p=mistEddy(p,vec2(-.32,.055+.018*q.z),.327+.372*roll);
    p=mistEddy(p,vec2(.31,-.053+.08*cos(2.*a)),-.363-.352*roll);
    p+=.067*sin(15.*p.yx+1.7*sin(6.*p+.14*q.z)+a);
    p=mistEddy(p,vec2(.19*cos(a),.103*sin(seed)),.125+.137*roll);
    p+=.021*sin(49.*p.yx+1.36*cos(23.*p+seed)+a);
    p+=.007*cos(119.*p.yx+.8*sin(47.*p+seed)+a);
    float u=p.y+.04*sin(12.*p.x+seed)+.019*q.z,group=.5+.5*cos(10.*p.x+.39*q.z-a);
    float edge=u-.017-.098*group,wisp=u+.064+.153*sin(6.23*p.x+.06*q.z+a);
    float body=.187*exp2(-17.*sq(u))+.479*exp2(-115.*sq(u))+1.27*exp2(-1921.*sq(u))+2.98*exp2(-18300.*sq(u));
    float fringe=1.36*exp2(-4600.*sq(edge))+1.23*exp2(-4190.*sq(wisp))+
                 .91*exp2(-8230.*sq(wisp+.093*group))+.24*exp2(-115.*sq(wisp));
    return core*(.001+body+fringe)*exp2(-2.26*sq(q.z));
}
vec2 mistColumn(Object o,Ray r,float end,float phase) {
    mat3 dual=mat3(o.nx.xyz,o.ny.xyz,o.nz.xyz);
    vec3 p=(r.o-o.offset.xyz)*dual,d=r.d*dual;
    float inv=inversesqrt(max(dot(d,d),1.e-24));
    d*=inv;
    float t=dot(p,d);
    vec3 h=p-d*t;
    float k=1.-dot(h,h);
    if (k<=0.) return vec2(0);
    float rk=sqrt(k),a=max(-rk,t),b=end<far ? min(rk,t+end/inv) : rk;
    if (b<=a) return vec2(0);
    float tMid=max(0.,(.5*(a+b)-t)*inv);
    float mid=sq(.5*(a+b)),v=sq(.5*(b-a));
    float mass=sq(k-mid)+(2.*mid-2.*k/3.)*v+.2*v*v;
    float span=(b-a)*inv;
    if (o.cone.y==0.) return vec2(span*mass,tMid);
    float seed=tau*fract(o.cone.z*.618034),sum=0.;
    for (uint j=0u;j<24u;j++) sum+=mistFilament(h+d*mix(a,b,(float(j)+phase)/24.),o.cone.x,seed);
    return vec2(span*mix(mass,sum/24.,o.cone.y),tMid);
}
void applyMist(Ray r,float end,Net n,uint turn,float fogDist,float fogOp,inout vec3 weight,inout vec3 sum) {
    float phase=draw(Net(n.seed+0x391b31u+7177u*turn,n.index),0u);
    vec3 optical=vec3(0),source=vec3(0);
    for (uint j=0u;j<cam.mists;j++) {
        Object o=objects[objects[cam.draws-1u-j].light];
        vec2 col=mistColumn(o,r,end,fract(phase+.618034*float(j)));
        vec3 depth=o.medium.xyz*col.x,src=o.base.xyz;
        if (hasFog && peak(depth)>0.) {
            vec4 f=fog(r,col.y,fogDist,fogOp);
            if (f.w>0.) src=mix(src,f.xyz,f.w);
        }
        optical+=depth; source+=depth*src;
    }
    vec3 trans=exp(-optical);
    sum+=weight*(1.-trans)*source/max(optical,vec3(1.e-10));
    weight*=trans;
}
// Inverse legacy AgX view transform for straight print ink (mirrors
// src/linux/trace/print.h and src/gpu/color_transfer_abi.h).
vec3 agxSigmoid(vec3 x) {
    vec3 a=x*x,b=a*a;
    return 15.5*b*a-40.14*b*x+31.96*b-6.868*a*x+0.4298*a+0.1191*x-0.00232;
}
vec3 printNegative(vec3 ink) {
    const mat3 inset=mat3(
        0.84247906, 0.04232824, 0.04237565,
        0.07843360, 0.87846864, 0.07843360,
        0.07922375, 0.07916613, 0.87914297);
    const mat3 outset=mat3(
        1.196879, -0.05289685, -0.05297164,
        -0.09802088, 1.151903, -0.09804345,
        -0.09902974, -0.09896118, 1.151074);
    vec3 c=saturate(ink);
    vec3 lin=mix(vec3(0),pow(max(c,vec3(1.e-30)),vec3(1./2.2)),greaterThan(c,vec3(0)));
    vec3 aim=inset*lin,a=vec3(0),b=vec3(1);
    for (int i=0;i<12;i++) {
        vec3 x=(a+b)*.5;
        bvec3 lo=lessThan(agxSigmoid(x),aim);
        a=mix(a,x,lo);
        b=mix(x,b,lo);
    }
    vec3 k=min(vec3(3.86),(.5*16.5)*(a+b)-12.47393);
    return max(vec3(0),outset*exp2(k));
}
struct Result { vec3 light,diff,vol,sky,trans; uint id; vec4 normalZ,tintRough; float second,meter; };
struct Path {
    Ray ray;
    uint mask,inside;
    vec3 weight,lastGloss;
    float spread;
    uint lampPath;
};
const uint noLampProposal=0u, surfaceProposal=1u, coveredLamp=2u;
// One 24-bit instance index and orientation per bounce (32 plus 16 free
// crossings). Ignored candidates don't consume even a visibility query, so
// the history can be longer than the query budget. Panes have no group.
uint crossings[48];
uint lampCoverage(uint proposal,uint hits,uint steps,uint skip) {
    if (proposal==noLampProposal || steps>=shadowQueries) return noLampProposal;
    if (hits==0u) return proposal;
    uint count=0u;
    MediumStack st=emptyMedia();
    for (uint i=0u;i<hits;i++) {
        uint id=crossings[i]>>1;
        Object m=objects[id];
        if (ignoredCaster(m,skip)) {
            proposal=coveredLamp;
            continue;
        }
        // Reserve the last query for the lamp or miss. Only explicit glass
        // changes the shadow stack, which starts empty at the proposal.
        if (++steps>=shadowQueries) return noLampProposal;
        if (!explicitFilter(m)) {
            if (m.finish.w==-6. || (autoClearShadow() && m.medium.w>1. && m.optic.z==0.)) continue;
            return noLampProposal;
        }
        if (m.media.w>0.) count++;
        else {
            bool front=(crossings[i]&1u)!=0u;
            uint prio=objPrio(id);
            if (!mediumFalseBoundary(st,id,prio,front) &&
                abs(mediumEta(st,id,prio,m.medium.w,front,0.)-1.)>=1.e-4) count++;
            mediumStep(st,id,front);
        }
        if (count>shadowInterfaces) return noLampProposal;
    }
    return proposal;
}

#include "pane.glsl"

Result integrate(Lens lens,float time,vec2 pos,uint pixel,Net n0,uint sampleCount) {
    Net n=n0;
    Result result=Result(vec3(0),vec3(0),vec3(0),vec3(0),vec3(0),none,vec4(0,0,0,60000),vec4(1,1,1,-1),0.,0.);
    bool split=cam.quality.z>0.;
    vec3 diffPart=vec3(0),sumAfter0=vec3(0);
    float baseSpread=2.*lens.slope/float(cam.size.y);
    Path p=Path(primary(lens,pos,n),1u,none,vec3(1),vec3(0),baseSpread,noLampProposal);
    MediumStack media=emptyMedia();
    uint thinCross=0u,maxDepth=uint(cam.quality.y);
    float pdf=0.,lastDist=0.,width=0.,minAlpha=0.,walked=0.,opacity=0.,lambda=0.,apparent=0.,start=0.;
    vec3 lastLtPos=vec3(0),lastLtN=vec3(0),guideTint=vec3(1);
    bool fogPath=true,keepGlassN=false;
    bool guideChain=hasGlass && (cam.mode&0x80000000u)!=0u && !split;
    bool splitActive=false;
    Ray splitRay=p.ray;
    vec3 splitWeight=vec3(0);
    float splitWidth=0.;
    uint splitMask=4u;
    for (uint branch=0u;branch<2u;branch++) {
        uint shadowHits=0u,paneHits=0u;
        if (branch==1u) {
            if (!splitActive) break;
            p=Path(splitRay,splitMask,none,splitWeight,vec3(1),baseSpread,noLampProposal);
            media=emptyMedia();
            thinCross=0u; maxDepth=uint(cam.quality.y);
            pdf=0.; lastDist=0.; width=splitWidth; minAlpha=0.; walked=0.; opacity=0.; lambda=0.; start=0.;
            fogPath=false; guideChain=false;
            n=Net(n0.seed^0x5bd1e995u,n0.index);
        }
        for (uint depth=branch;depth<=maxDepth;depth++) {
            uint key=depth*12u;
            bool terminal=depth==maxDepth;
            Ray r=p.ray;
            Hit hit=traceRay(r,p.mask,hasFiber ? start : 0.,far,0u,false);
            start=0.;
            if (hasStellar && depth==0u) {
                uint strata=(cam.history.y!=0. || cam.tuning.z!=0. || cam.limits.z!=0.) ? 1u : sampleCount;
                vec3 cor=starCorona(r,hit.t,hit.id==none,p.spread,n.index,strata,hash32(n.seed+n.index));
                result.light+=cor;
                if (hasMedia) result.vol+=cor;
            }
            if (hasAir && p.inside==none)
                p.weight*=airAttenuationWorld(r.o,r.d,hit.t,hash32(n.seed+n.index*53u+key));
            if (hasPane && cam.panes!=0u) {
                vec3 before=result.light;
                hit=walkPanes(hit,r,time,n,depth,p.spread,p.mask,p.weight,result.light,pdf,
                              p.inside==none,depth==0u ? 0. : walked,opacity,result.vol,paneHits);
                if (r.d!=p.ray.d) p.lampPath=noLampProposal;
                if (hasGroups) lgAdd(0u,result.light-before);
            } else if (hasMist && cam.mists!=0u && p.inside==none && (depth==0u || (depth==1u && pdf==0.))) {
                vec3 before=result.light;
                applyMist(r,hit.t,n,0u,depth==0u ? 0. : walked,opacity,p.weight,result.light);
                if (hasGroups) lgAdd(0u,result.light-before);
                if (hasMedia && depth==0u && p.mask==1u) result.vol+=result.light-before;
            }
            if (hasPane && depth==0u && p.mask==4u) { result.id=paneImage; p.lastGloss=vec3(1); }
            if (hasGlass && p.mask!=1u) guideChain=false;
            if (hasMedia && depth==0u && p.mask==1u) result.trans=p.weight;
            if (hit.id==none) {
                if (hasFog && hasFogAirExt) {
                    vec4 fm=fogMiss(r,depth==0u,terminal,fogPath,p.inside!=none,walked,opacity);
                    if (fm.w>0.) {
                        vec3 add=p.weight*(fm.w*fm.xyz);
                        result.light+=add;
                        if (hasGroups) lgAdd(0u,add);
                        p.weight*=1.-fm.w;
                        if (hasMedia && depth==0u && p.mask==1u) {
                            result.vol+=add;
                            result.trans*=1.-fm.w;
                        }
                    }
                }
                uint back=depth==0u && cam.backdrop!=none ? pixel : none;
                uint coverage=lampCoverage(p.lampPath,shadowHits,paneHits,0u);
                if (p.lampPath!=noLampProposal && coverage==noLampProposal) pdf=0.;
                vec3 esc=p.weight*escaped(r.d,pdf,back,terminal,hasGroups,p.weight,coverage==coveredLamp);
                result.light+=esc;
                if (hasMedia && depth==0u && p.mask==1u) result.sky=esc;
                break;
            }
            if (hasGlass && guideChain) apparent+=hit.t/(p.inside!=none ? objects[p.inside].medium.w : 1.);
            if (depth==0u) {
                if (!hasPane || result.id!=paneImage) result.id=hit.id;
                result.normalZ.w=hit.t*dot(r.d,lens.axes[2]);
            } else if (branch==0u && depth==1u) result.second=hit.t;
            Object m=objects[hit.id];
            if (hasHoldout && depth==0u && p.mask==1u && isHoldout(m)) {
                vec3 bg=cam.backdrop!=none ? aux[pixel].xyz : vec3(0);
                if (hasPrint && m.lamp.x>0.) bg*=1.-m.lamp.x;
                if (hasMedia) result.sky=p.weight*bg;
                if (hasPrint && m.lamp.x>0.) {
                    vec3 ink=m.cone.xyz;
                    if (hasMaps && m.maps.x>0.) {
                        Surface hs=surfaceAt(hit,r,width+p.spread*hit.t,lens.axes,true,false);
                        ink*=hs.base/max(m.base.xyz,vec3(1.e-5));
                    }
                    bg+=printNegative(ink)*(m.lamp.x/max(1.e-5,cam.quality.w));
                }
                vec3 hb=p.weight*bg;
                result.light+=hb;
                if (hasGroups) lgAdd(0u,hb);
                break;
            }
            if (hasFog && (depth==0u || (!terminal && fogPath)) && p.inside==none) {
                vec4 haze=fog(r,hit.t,walked,opacity);
                if (haze.w>0.) {
                    vec3 add=p.weight*(haze.w*haze.xyz);
                    result.light+=add;
                    if (hasGroups) lgAdd(0u,add);
                    p.weight*=1.-haze.w;
                    opacity=min(cam.fog1.w,opacity+(1.-opacity)*haze.w);
                    if (hasMedia && depth==0u && p.mask==1u) {
                        result.vol+=add;
                        result.trans*=1.-haze.w;
                    }
                }
                walked+=hit.t;
            }
            if (hasGlass && p.inside!=none) {
                Object med=objects[p.inside];
                vec3 sigmaA=med.medium.xyz,sigmaS=med.scatter.xyz;
                float flight=hit.t;
                if (hasScatter && (sigmaS.x!=sigmaS.y || sigmaS.y!=sigmaS.z)) {
                    vec3 sigmaT=sigmaA+sigmaS,trD=exp(-sigmaT*hit.t);
                    if (med.pbr.y==0. && peak(med.emit.xyz)>0.) {
                        vec3 integral=mix(vec3(hit.t),(1.-trD)/max(sigmaT,vec3(1.e-6)),greaterThan(sigmaT,vec3(1.e-6)));
                        vec3 em=p.weight*med.emit.xyz*integral;
                        result.light+=em;
                        if (hasGroups) lgAdd(lightGroup(med),em);
                    }
                    if (terminal) p.weight*=trD;
                    else {
                        vec3 cw=max(p.weight,vec3(0));
                        float wsum=cw.x+cw.y+cw.z;
                        vec3 cc=wsum>1.e-12 ? cw/wsum : vec3(1./3.);
                        float uCh=number(hash32((n.seed+key+0x9e3779b9u*n.index)^0x6b2f91d3u));
                        float uT=clamp(draw(n,key+4u),1.e-6,1.-1.e-6);
                        float stK=(uCh<cc.x || (cc.y<=0. && cc.z<=0.)) ? sigmaT.x :
                                  ((uCh<cc.x+cc.y || cc.z<=0.) ? sigmaT.y : sigmaT.z);
                        float t=stK>0. ? -log(uT)/stK : hit.t;
                        if (t<hit.t) {
                            flight=t;
                            vec3 tr=exp(-sigmaT*t);
                            p.weight*=(sigmaS*tr)/max(dot(cc,sigmaT*tr),1.e-20);
                        } else p.weight*=trD/max(dot(cc,trD),1.e-20);
                    }
                } else {
                    if (hasScatter) {
                        float sr=(hasAlpha && alphaBinding(med)!=0.) ? peak(sigmaS) : med.optic.w;
                        if (sr>0.) flight=min(flight,-log(draw(n,key+4u))/sr);
                    }
                    vec3 att=exp(-sigmaA*flight);
                    if (med.pbr.y==0. && peak(med.emit.xyz)>0.) {
                        vec3 integral=mix(vec3(flight),(1.-att)/max(sigmaA,vec3(1.e-6)),greaterThan(sigmaA,vec3(1.e-6)));
                        vec3 em=p.weight*med.emit.xyz*integral;
                        result.light+=em;
                        if (hasGroups) lgAdd(lightGroup(med),em);
                    }
                    p.weight*=att;
                }
                if (hasScatter && flight<hit.t) {
                    float a=draw(n,key+8u),g=med.detail.z;
                    float mu=abs(g)<.001 ? 2.*a-1. : (1.+g*g-sq((1.-g*g)/(1.-g+2.*g*a)))/(2.*g);
                    vec3 dir=basis(r.d)*vec3(disk(draw(n,key+9u),saturate(1.-mu*mu)),mu);
                    p.ray=Ray(r.o+flight*r.d,dir);
                    width+=flight*p.spread; p.spread=max(p.spread,.35);
                    float fg=cam.tuning.w;
                    if (fg>0.) minAlpha=max(minAlpha,saturate(.35*(fg/(fg+1.))));
                    p.lastGloss=vec3(0); p.lampPath=noLampProposal; fogPath=false; guideChain=false;
                    pdf=0.; lastDist=0.; lastLtPos=p.ray.o; lastLtN=vec3(0); p.mask=4u;
                    continue;
                }
                if (guideChain && peak(sigmaA)>0.) guideTint*=exp(-sigmaA*hit.t);
            }
            if (m.finish.w>0. || (!terminal && m.medium.w<=1. && m.pbr.y==0. && peak(m.emit.xyz)>0.)) {
                if (p.lampPath!=noLampProposal && m.finish.w>0.) {
                    uint coverage=lampCoverage(p.lampPath,shadowHits,paneHits,lampIgnore(m));
                    if (coverage==coveredLamp && m.ny.w>0.) break;
                    if (coverage==noLampProposal) pdf=0.;
                }
                float mis=1.;
                if (pdf>0. && m.finish.w>0. && (!hasStellar || m.finish.w!=4.)) {
                    Ray lr=Ray(r.o-r.d*lastDist,r.d);
                    mis=balance(pdf,lightPdf(hit.id,lr,hit.t+lastDist,lastLtPos,lastLtN));
                }
                if (hasStellar && m.finish.w==4.) {
                    float omega=tau*capHeight(m,m.offset.xyz-(r.o-r.d*lastDist));
                    if (pdf>0.) mis=balance(pdf,(1.-cam.envP)*m.ny.w/max(1.e-20,omega));
                    if (depth==0u) mis*=m.base.x;
                    float ct=coronalT(m,r,hit.t,hash32(n.seed+n.index*53u+key)+4u);
                    mis*=ct;
                    if (hasMedia && depth==0u && p.mask==1u) result.trans*=ct;
                }
                vec3 flux=emitted(hit.id,r.o+r.d*hit.t,-r.d);
                float ss=lampSpecScale(m),ds=lampDiffScale(m);
                if (ss<1. || ds<1.) flux*=mix(vec3(ds),vec3(ss),p.lastGloss);
                vec3 value=p.weight*flux*mis;
                if (hasStellar && depth==0u && m.finish.w==4. && (!hasPane || result.id!=paneImage))
                    result.meter+=dot(value,vec3(.6,.32,.08));
                result.light+=value;
                if (hasGroups) lgAdd(lightGroup(m),value);
                if (split && depth==1u && (ss<1. || ds<1.) && peak(diffPart)>0.) {
                    vec3 dp=(diffPart*ds)/max(diffPart*ds+(vec3(1)-diffPart)*ss,vec3(1.e-10));
                    result.diff+=value*dp;
                    sumAfter0+=value;
                }
                break;
            }
            if (terminal) break;
            width+=p.spread*hit.t;
            Surface s=surfaceAt(hit,r,width,depth==0u ? lens.axes : basis(r.d),depth==0u && p.mask==1u,depth<2u);
            uint hitPrio=(hasGlass && hasPrio) ? objPrio(hit.id) : 0u;
            bool solid=hasGlass && isDielectric(m,hitPrio);
            if (solid && p.lampPath!=noLampProposal)
                crossings[shadowHits++]=(hit.id<<1)|uint(s.front);
            if (solid && m.media.w==0. && mediumFalseBoundary(media,hit.id,hitPrio,s.front)) {
                if (p.lampPath!=noLampProposal) p.lampPath=coveredLamp;
                p.inside=mediumStep(media,hit.id,s.front);
                if (pdf>0.) lastDist+=hit.t;
                if (thinCross<16u) { thinCross++; maxDepth++; }
                p.ray=Ray(surfOffset(s,-s.geometric),r.d);
                continue;
            }
            if (m.pbr.y!=0. || (solid && m.finish.w==0. && m.media.w>0. && peak(m.emit.xyz)>0.)) {
                vec3 em=s.emission;
                float ss=1.,ds=1.;
                if (m.finish.w==-3.) {
                    if (studioBackface(m,-r.d)) em=vec3(0);
                    else {
                        ss=m.lamp.w; ds=lampDiffScale(m);
                        if (ss<1. || ds<1.) em*=mix(vec3(ds),vec3(ss),p.lastGloss);
                    }
                }
                vec3 value=p.weight*em;
                result.light+=value;
                if (hasGroups) lgAdd(lightGroup(m),value);
                if (split && depth==1u && (ss<1. || ds<1.) && peak(diffPart)>0.) {
                    vec3 dp=(diffPart*ds)/max(diffPart*ds+(vec3(1)-diffPart)*ss,vec3(1.e-10));
                    result.diff+=value*dp;
                    sumAfter0+=value;
                }
            }
            if (m.finish.w==-3. && m.pbr.y!=0.) break;
            float residual=draw(n,key+11u);
            float clear=solid ? m.lamp.w : 0.;
            bool isGlass=solid &&
                         (clear>=1. || (!s.front && p.inside!=none) || mediumHas(media,hit.id) || residual<clear);
            bool glassBumped=false,smoothCover=false;
            if (hasGlass && guideChain && solid && clear>=1.) {
                float tr=m.finish.w==0. ? m.lamp.y : 0.;
                glassBumped=(hasMaps && m.maps.y>0. && m.detail.y>0.) ||
                            (hasDetail && (m.finish.y>0. || m.z.w>0.)) || tr>.06;
                smoothCover=!glassBumped && (m.finish.w==0. || m.finish.w==-6.);
            }
            if (depth==0u || (hasGlass && guideChain && !smoothCover)) {
                if (!keepGlassN) result.normalZ.xyz=s.axes[2];
                if (depth==0u && glassBumped) keepGlassN=true;
                if (depth>0u) {
                    result.normalZ.w=apparent;
                    if (result.id!=paneImage) result.id=hit.id;
                }
                vec3 tint=s.base*mix(s.ao,1.,s.metal);
                if (hasFuzz && !isGlass && m.finish.w==0. && m.fuzz.w>0.) {
                    float ef=fuzzLtc(max(1.e-5,saturate(dot(-r.d,s.axes[2]))),clamp(m.surface.x,.01,1.)).z;
                    tint=mix(tint,saturate(m.fuzz.xyz)*s.ao,saturate(saturate(m.fuzz.w)*ef));
                }
                if (hasGlass && depth>0u && guideChain) tint*=guideTint;
                result.tintRough=isGlass ? vec4(1,1,1,-.5) : vec4(max(tint,vec3(.002)),s.rough);
                if (depth==0u && hasPrint && m.finish.w==0. && m.lamp.x>0.) {
                    vec3 ink=m.cone.xyz;
                    if (hasMaps && m.maps.x!=0.) ink*=s.base/max(m.base.xyz,vec3(1.e-5));
                    vec3 stamp=printNegative(ink)*(m.lamp.x/max(1.e-5,cam.quality.w));
                    result.light+=stamp;
                    if (hasGroups) lgAdd(0u,stamp);
                    if (m.lamp.x>=1.) break;
                    p.weight*=1.-m.lamp.x;
                }
            }
            if (hasGlass && !smoothCover) guideChain=false;
            uint bounce=4u|(4u<<uint(m.closeY.w));
            if (isGlass) {
                vec3 sn=s.axes[2];
                if (m.finish.w==0. && m.media.w>0.) {
                    float eta=1./m.medium.w;
                    float ci=saturate(abs(dot(r.d,sn)));
                    float ctRaw=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
                    vec3 R=m.film.x>0. ? reflectance(hit.id,ci) : vec3(dielectric(ci,eta,ctRaw));
                    R*=saturate(m.surface.z);
                    vec3 T=exp(-m.medium.xyz*(m.media.w/max(ctRaw,.1)));
                    vec3 denom=max(vec3(1)-(R*R)*(T*T),vec3(1.e-6));
                    vec3 oneM=vec3(1)-R;
                    vec3 rSlab=R+(oneM*oneM*R)*(T*T)/denom;
                    vec3 tSlab=(oneM*oneM)*T/denom;
                    vec3 refl=reflect(r.d,sn);
                    vec3 radiance;
                    if (p.inside==none && depth+1u<maxDepth && depth<4u && peak(rSlab)>1.e-7 &&
                        glint(Ray(surfOffset(s,s.geometric),refl),time,n,depth,bounce,width,p.spread,radiance,hasGroups ? p.weight*rSlab : vec3(0))) {
                        result.light+=p.weight*rSlab*radiance;
                        rSlab=vec3(0);
                    }
                    if (branch==0u && !splitActive && depth==0u && depth+1u<maxDepth &&
                        cam.shutter.z>0. && m.closeY.w==0. && peak(rSlab)>1.e-4) {
                        splitRay=Ray(surfOffset(s,s.geometric),refl);
                        splitWeight=p.weight*rSlab;
                        splitWidth=width;
                        splitMask=bounce;
                        splitActive=true;
                        rSlab=vec3(0);
                    }
                    float rr=peak(rSlab),tt=peak(tSlab),rt=rr+tt;
                    if (rt<=1.e-12) break;
                    bool transmit=rr==0. || (tt>0. && draw(n,key+7u)*rt>=rr);
                    vec3 d=r.d;
                    if (transmit) {
                        p.weight*=(tSlab/tt)*rt;
                        if (pdf>0.) lastDist+=hit.t;
                        if (thinCross<16u) { thinCross++; maxDepth++; }
                    } else {
                        p.weight*=(rSlab/rr)*rt;
                        d=refl;
                        p.mask=bounce;
                        p.lastGloss=vec3(1);
                        p.lampPath=noLampProposal;
                        if (guideChain) result.id=paneImage;
                        guideChain=false;
                        pdf=0.; lastDist=0.;
                    }
                    p.ray=Ray(surfOffset(s,transmit ? -s.geometric : s.geometric),d);
                    continue;
                }
                float ior=m.medium.w;
                bool spectral=hasDispersion && m.optic.z>0. && lambda==0.;
                uint band=(n.index+hash32(n.seed+31u)%3u)%3u;
                if (hasDispersion && m.optic.z>0.) {
                    if (spectral) {
                        float u=number(hash32(n.seed+47u*(n.index/3u)));
                        lambda=band==0u ? .600+.070*u : (band==1u ? .510+.090*u : .425+.085*u);
                    }
                    ior+=m.optic.z*(1./sq(lambda)-1./sq(.5876));
                }
                float eta=mediumEta(media,hit.id,hitPrio,ior,s.front,lambda);
                float trRough=m.finish.w==0. ? m.lamp.y : 0.;
                vec3 d=r.d;
                bool transmit=false,tir=false;
                if (trRough>0.) {
                    RoughDiel rd=roughDielectric(hit.id,s,r.d,eta,trRough,depth,
                                                 draw(n,key+8u),draw(n,key+9u),draw(n,key+7u));
                    if (!rd.ok) break;
                    p.weight*=rd.scale;
                    if (!(peak(p.weight)>0.)) break;
                    d=rd.dir; transmit=rd.transmit; tir=rd.tir;
                    if (transmit) {
                        if (spectral) { vec3 hero=vec3(0); hero[band]=3.; p.weight*=hero; }
                        p.inside=mediumStep(media,hit.id,s.front);
                        p.spread*=eta;
                    }
                    if (trRough>.06) guideChain=false;
                    float trAlpha=max(1.e-4,trRough*trRough);
                    p.spread=max(p.spread,trAlpha);
                    float fg=cam.tuning.w;
                    if (fg>0.) minAlpha=max(minAlpha,saturate(trAlpha*(fg/(fg+1.))));
                } else {
                    float ci=saturate(-dot(sn,r.d));
                    float ct=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
                    vec3 rho=ct>0. && m.film.x>0. ? reflectance(hit.id,s.front ? ci : ct) : vec3(dielectric(ci,eta,ct));
                    d=reflect(r.d,sn);
                    tir=!(ct>0.);
                    float chance=(rho.x+rho.y+rho.z)/3.;
                    vec3 radiance;
                    if (ct>0. && p.inside==none && depth+1u<maxDepth && depth<4u &&
                        glint(Ray(surfOffset(s,s.geometric),d),time,n,depth,bounce,width,p.spread,radiance,hasGroups ? p.weight*rho : vec3(0))) {
                        result.light+=p.weight*rho*radiance;
                        chance=0.;
                    }
                    transmit=ct>0. && draw(n,key+7u)>=chance;
                    if (transmit) {
                        p.weight*=(1.-rho)/(1.-chance);
                        d=unit(eta*r.d+(eta*ci-ct)*sn);
                        if (spectral) { vec3 hero=vec3(0); hero[band]=3.; p.weight*=hero; }
                        p.inside=mediumStep(media,hit.id,s.front);
                        p.spread*=eta;
                    } else if (ct>0.) {
                        p.weight*=rho/chance;
                    }
                }
                if (transmit) {
                    if (abs(eta-1.)<1.e-4 && thinCross<16u) { thinCross++; maxDepth++; }
                } else {
                    if (spectral) lambda=0.;
                    if (!tir && guideChain) result.id=paneImage;
                    guideChain=false;
                    p.mask=bounce;
                    p.lastGloss=vec3(1);
                }
                p.lampPath=transmit && p.lampPath!=noLampProposal ? coveredLamp : noLampProposal;
                p.ray=Ray(surfOffset(s,transmit ? -s.geometric : s.geometric),d);
                pdf=0.; lastDist=0.;
                continue;
            }
            if (clear>0.) residual=(residual-clear)/(1.-clear);
            p.mask=bounce;
            if (minAlpha>0. && m.medium.w<=1.) {
                s.rough=max(s.rough,sqrt(minAlpha));
                s.coatRough=max(s.coatRough,sqrt(minAlpha));
            }
            Closure l=finish(hit.id,s,-r.d);
            if (depth==0u && cam.contactRange>0. && peak(l.kd)>0.) {
                Net probe=Net(n.seed+0x7ebf5b1du,n.index);
                float b=draw(probe,1u);
                vec3 d=basis(s.geometric)*vec3(disk(draw(probe,0u),b),sqrt(1.-b));
                if (traceRay(Ray(surfOffset(s,s.geometric),d),2u,0.,cam.contactRange,0u,true).id!=none)
                    l.kd*=1.-cam.contactLoss;
            }
            if (hasSkin && (m.closeZ.w>0. || peak(m.media.xyz)>0.) && s.front) {
                p.weight*=applySubsurface(hit.id,width,n,key,s,l);
                if (m.lamp.z<=-1. && !(peak(p.weight)>0.)) break;
            }
            // If the last direct estimate competes with BSDF sampling,
            // trace that complementary ray all the way to a light or dome.
            float water=0.;
            vec3 waterN=s.geometric;
            if (hasDetail && s.water>0.) {
                if (hasMaps && m.scatter.w!=0.) waterN=s.coatAxes[2];
                float ci=saturate(-dot(r.d,waterN)),eta=1./1.333;
                float ct=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
                water=s.water*dielectric(ci,eta,ct);
            }
            bool sources=cam.lights!=0u || cam.envP>0.;
            bool last=depth+1u==maxDepth && !(depth>0u && sources && l.ps+l.pc>0.);
            bool primarySplit=split && depth==0u && (!hasPane || result.id!=paneImage);
            if (sources) {
                Split sun=direct(s,l,n,key,last);
                float dry=hasDetail ? 1.-water : 1.;
                vec3 add=p.weight*dry*sun.total;
                result.light+=add;
                if (hasGroups) lgAdd(sun.group,add);
                if (primarySplit) result.diff+=p.weight*dry*sun.diff;
            }
            if (last) break;
            if (hasDetail && water>0.) {
                float wp=min(.95,max(water,.56*s.water));
                if (residual<wp) {
                    p.weight*=water/wp;
                    p.ray=Ray(surfOffset(s,s.geometric),reflect(r.d,waterN));
                    p.lampPath=noLampProposal;
                    p.lastGloss=vec3(1);
                    pdf=0.; lastDist=0.;
                    continue;
                }
                residual=(residual-wp)/(1.-wp);
                p.weight*=(1.-water)/(1.-wp);
            }
            float z=draw(n,key+10u);
            vec3 d=scatter(l,n,key,z,s.axes);
            vec3 normal=hasCoat && z<l.pc ? s.coatAxes[2] : s.axes[2];
            bool isFiber=hasFiber && l.fiber;
            bool back=dot(d,normal)<0. || (!isFiber && l.through==0. && dot(d,s.geometric)<=0.);
            if (back && !isFiber && (l.through==0. || z<l.ps+l.pc)) break;
            Response f=evaluate(l,d,s.axes);
            pdf=f.pdf; lastDist=0.;
            if (!(pdf>1.e-9)) break;
            if (cam.lights!=0u) { lastLtPos=isFiber ? s.point : surfOffset(s,s.geometric); lastLtN=lightPickNormal(s,l); }
            vec3 total=f.matte+f.spec;
            p.lastGloss=f.spec/max(vec3(1.e-10),total);
            if (primarySplit) {
                diffPart=f.matte/max(vec3(1.e-10),total);
                sumAfter0=result.light;
            }
            p.weight*=total/pdf;
            if (peak(p.weight)<=0.) break;
            if (depth>=2u) {
                float survive=min(.96,sqrt(peak(p.weight)));
                if (residual>=survive) break;
                p.weight/=survive;
            }
            p.lampPath=sources ? surfaceProposal : noLampProposal;
            shadowHits=0u; paneHits=0u;
            float br=z<l.pc ? l.gloss : (z<l.ps+l.pc ? sq(s.rough) : 1.);
            fogPath=fogPath && z<l.ps+l.pc && br<.25;
            p.spread=max(p.spread,.32*br);
            float fg=cam.tuning.w;
            if (fg>0.) minAlpha=max(minAlpha,saturate(br*(fg/(fg+1.))));
            if (isFiber) {
                p.ray=Ray(fiberOrigin(s,d),d);
                start=fiberExit(s,hit.id,p.ray,far,p.mask);
            } else p.ray=Ray(surfOffset(s,back ? -s.geometric : s.geometric),d);
        }
    }
    if (split) {
        vec3 d=result.diff+(result.light-sumAfter0)*diffPart;
        result.diff=clamp(d,vec3(0),max(result.light,vec3(0)));
    }
    return result;
}
