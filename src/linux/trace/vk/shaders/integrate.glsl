// Height-exponential fog integrates over specular path length, respecting
// the near cutoff and the maximum opacity across all segments.
vec4 fog(Ray r,float t,float walked,float prior) {
    float start=max(0.,cam.fog0.w-walked);
    if (t<=start || prior>=cam.fog1.w) return vec4(0);
    float optical=cam.fog0.x*(t-start),falloff=cam.fog0.y;
    if (falloff>0.) {
        float a=-falloff*(r.o.y+start*r.d.y-cam.fog0.z);
        float b=-falloff*(r.o.y+t*r.d.y-cam.fog0.z);
        float u=max(a,b),d=abs(a-b);
        if (u< -80.) return vec4(0);
        float phi=d<1.e-4 ? 1.-.5*d+d*d/6. : (1.-exp(-min(d,80.)))/d;
        optical=u>80. ? far : optical*exp(u)*phi;
    }
    float opacity=min(1.-exp(-max(0.,optical)),(cam.fog1.w-prior)/max(1.e-6,1.-prior));
    vec3 color=cam.fog1.xyz;
    if (hasSun && cam.fogSunInscatter>0.) {
        for (uint j=0u;j<cam.lights;j++) {
            uint i=objects[j].light;
            if (objects[i].finish.w!=6.) continue;
            float g=cam.fogAnisotropy,mu=dot(r.d,unit(-objects[i].z.xyz));
            float den=max(.0001,1.+g*g-2.*g*mu);
            color+=objects[i].emit.xyz*(cam.fogSunInscatter*(1.-g*g)/(4.*pi*den*sqrt(den)));
        }
    }
    return vec4(color,opacity);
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
struct Result { vec3 light,diff; uint id; vec4 normalZ,tintRough; float second; };
struct Path {
    Ray ray;
    uint mask,inside;
    vec3 weight,lastGloss;
    float spread;
    bool receiver,caustic;
};

bool glint(Ray ray,uint mask,float width,float pitch,out vec3 color) {
    Hit h=traceRay(ray,mask,0.,far,0u,false);
    if (h.id==none) {
        if (cam.shutter.z==0.) return false;
        color=escaped(ray.d,0.,none,false);
        return true;
    }
    if (hasFog) return false;
    Object m=objects[h.id];
    if (hasMaps && m.finish.w==-3. && m.pbr.y!=0.) {
        if (studioBackface(m,-ray.d)) color=vec3(0);
        else color=surfaceAt(h,ray,width+pitch*h.t,basis(ray.d),false,false).emission*lampSpecScale(m);
        return true;
    }
    if (m.finish.w==4. || (m.finish.w<=0. && (m.medium.w>1. || m.pbr.y!=0. || peak(m.emit.xyz)<=0.))) return false;
    color=emitted(h.id,ray.o+h.t*ray.d,-ray.d)*lampSpecScale(m);
    return true;
}

bool autoClearShadow() {
    return !hasDispersion && cam.quality.z>0. && cam.history.y==0. && cam.limits.x>0. &&
           cam.reuse.z==0. && cam.quality.y>=4.;
}

Result integrate(mat3 axes,vec2 pos,uint pixel,Net n0) {
    Net n=n0;
    Result result=Result(vec3(0),vec3(0),none,vec4(0,0,0,60000),vec4(1,1,1,-1),0.);
    bool split=cam.quality.z>0.;
    vec3 diffPart=vec3(0),sumAfter0=vec3(0);
    float baseSpread=2.*cam.eye.w/float(cam.size.y);
    Path p=Path(primary(axes,pos,n),1u,none,vec3(1),vec3(0),baseSpread,false,false);
    MediumStack media=emptyMedia();
    uint thinCross=0u,maxDepth=uint(cam.quality.y);
    float pdf=0.,lastDist=0.,width=0.,minAlpha=0.,walked=0.,opacity=0.,lambda=0.;
    vec3 lastLtPos=vec3(0),lastLtN=vec3(0);
    bool fogPath=true;
    bool splitActive=false;
    Ray splitRay=p.ray;
    vec3 splitWeight=vec3(0);
    float splitWidth=0.;
    uint splitMask=4u;
    for (uint branch=0u;branch<2u;branch++) {
        if (branch==1u) {
            if (!splitActive) break;
            p=Path(splitRay,splitMask,none,splitWeight,vec3(1),baseSpread,false,false);
            media=emptyMedia();
            thinCross=0u; maxDepth=uint(cam.quality.y);
            pdf=0.; lastDist=0.; width=splitWidth; minAlpha=0.; walked=0.; opacity=0.; lambda=0.;
            fogPath=false;
            n=Net(n0.seed^0x5bd1e995u,n0.index);
        }
        for (uint depth=branch;depth<=maxDepth;depth++) {
            uint key=depth*12u;
            bool terminal=depth==maxDepth;
            Ray r=p.ray;
            Hit hit=traceRay(r,p.mask,0.,far,0u,false);
            if (hit.id==none) {
                uint back=depth==0u && cam.backdrop!=none ? pixel : none;
                result.light+=p.weight*escaped(r.d,pdf,back,terminal);
                break;
            }
            if (depth==0u) {
                result.id=hit.id;
                result.normalZ.w=hit.t*dot(r.d,axes[2]);
            } else if (branch==0u && depth==1u) result.second=hit.t;
            Object m=objects[hit.id];
            if (hasHoldout && depth==0u && p.mask==1u && isHoldout(m)) {
                vec3 bg=cam.backdrop!=none ? aux[pixel].xyz : vec3(0);
                if (hasPrint && m.lamp.x>0.) {
                    bg*=1.-m.lamp.x;
                    vec3 ink=m.cone.xyz;
                    if (hasMaps && m.maps.x>0.) {
                        Surface hs=surfaceAt(hit,r,width+p.spread*hit.t,axes,true,false);
                        ink*=hs.base/max(m.base.xyz,vec3(1.e-5));
                    }
                    bg+=printNegative(ink)*(m.lamp.x/max(1.e-5,cam.quality.w));
                }
                result.light+=p.weight*bg;
                break;
            }
            if (hasFog && !terminal && fogPath && p.inside==none) {
                vec4 haze=fog(r,hit.t,walked,opacity);
                result.light+=p.weight*haze.xyz*haze.w;
                p.weight*=1.-haze.w;
                opacity+=haze.w*(1.-opacity);
                walked+=hit.t;
            }
            if (hasGlass && p.inside!=none) {
                vec3 sigma=objects[p.inside].medium.xyz;
                vec3 att=exp(-sigma*hit.t);
                if (objects[p.inside].pbr.y==0.) {
                    vec3 integral=mix(vec3(hit.t),(1.-att)/max(sigma,vec3(1.e-6)),greaterThan(sigma,vec3(1.e-6)));
                    result.light+=p.weight*objects[p.inside].emit.xyz*integral;
                }
                p.weight*=att;
            }
            if (m.finish.w>0. || (!terminal && m.medium.w<=1. && m.pbr.y==0. && peak(m.emit.xyz)>0.)) {
                if (hasGlass && p.receiver && p.caustic && p.inside==none && autoClearShadow()) break;
                float mis=1.;
                if (pdf>0. && m.finish.w>0.) {
                    Ray lr=Ray(r.o-r.d*lastDist,r.d);
                    mis=balance(pdf,lightPdf(hit.id,lr,hit.t+lastDist,lastLtPos,lastLtN));
                }
                vec3 flux=emitted(hit.id,r.o+r.d*hit.t,-r.d);
                float ss=lampSpecScale(m),ds=lampDiffScale(m);
                if (ss<1. || ds<1.) flux*=mix(vec3(ds),vec3(ss),p.lastGloss);
                vec3 value=p.weight*flux*mis;
                result.light+=value;
                if (split && depth==1u && (ss<1. || ds<1.) && peak(diffPart)>0.) {
                    vec3 dp=(diffPart*ds)/max(diffPart*ds+(vec3(1)-diffPart)*ss,vec3(1.e-10));
                    result.diff+=value*dp;
                    sumAfter0+=value;
                }
                break;
            }
            if (terminal) break;
            width+=p.spread*hit.t;
            Surface s=surfaceAt(hit,r,width,depth==0u ? axes : basis(r.d),depth==0u && p.mask==1u,depth<2u);
            if (hasGlass && m.medium.w>1. && m.media.w==0. && !s.front &&
                media.n>0u && media.id[media.n-1u]!=hit.id) {
                p.inside=mediumStep(media,hit.id,false);
                if (pdf>0.) lastDist+=hit.t;
                if (thinCross<16u) { thinCross++; maxDepth++; }
                p.ray=Ray(surfOffset(s,-s.geometric),r.d);
                continue;
            }
            if (m.pbr.y!=0. || (hasGlass && m.finish.w==0. && m.medium.w>1. && m.media.w>0. && peak(m.emit.xyz)>0.)) {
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
                if (split && depth==1u && (ss<1. || ds<1.) && peak(diffPart)>0.) {
                    vec3 dp=(diffPart*ds)/max(diffPart*ds+(vec3(1)-diffPart)*ss,vec3(1.e-10));
                    result.diff+=value*dp;
                    sumAfter0+=value;
                }
            }
            if (m.finish.w==-3. && m.pbr.y!=0.) break;
            float residual=draw(n,key+11u);
            float clear=hasGlass && m.medium.w>1. ? m.lamp.w : 0.;
            bool isGlass=hasGlass && m.medium.w>1. &&
                         (clear>=1. || (!s.front && p.inside!=none) || mediumHas(media,hit.id) || residual<clear);
            if (depth==0u) {
                result.normalZ.xyz=s.axes[2];
                vec3 tint=s.base*mix(s.ao,1.,s.metal);
                if (hasFuzz && !isGlass && m.finish.w==0. && m.fuzz.w>0.) {
                    float ef=fuzzLtc(max(1.e-5,saturate(dot(-r.d,s.axes[2]))),clamp(m.surface.x,.01,1.)).z;
                    tint=mix(tint,saturate(m.fuzz.xyz)*s.ao,saturate(saturate(m.fuzz.w)*ef));
                }
                result.tintRough=isGlass ? vec4(1,1,1,-.5) : vec4(max(tint,vec3(.002)),s.rough);
                if (hasPrint && m.finish.w==0. && m.lamp.x>0.) {
                    vec3 ink=m.cone.xyz;
                    if (hasMaps && m.maps.x!=0.) ink*=s.base/max(m.base.xyz,vec3(1.e-5));
                    result.light+=printNegative(ink)*(m.lamp.x/max(1.e-5,cam.quality.w));
                    if (m.lamp.x>=1.) break;
                    p.weight*=1.-m.lamp.x;
                }
            }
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
                        glint(Ray(surfOffset(s,s.geometric),refl),bounce,width,p.spread,radiance)) {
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
                        bool cs=((uint(m.offset.w)&512u)!=0u) || (autoClearShadow() && m.optic.z==0.);
                        if (cs && pdf>0.) lastDist+=hit.t;
                        else { if (!cs) p.caustic=true; pdf=0.; lastDist=0.; }
                        if (thinCross<16u) { thinCross++; maxDepth++; }
                    } else {
                        p.weight*=(rSlab/rr)*rt;
                        d=refl;
                        p.mask=bounce;
                        p.lastGloss=vec3(1);
                        p.receiver=false;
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
                float eta=mediumEta(media,hit.id,ior,s.front,lambda);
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
                        p.caustic=true;
                    }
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
                        glint(Ray(surfOffset(s,s.geometric),d),bounce,width,p.spread,radiance)) {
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
                        p.caustic=true;
                    } else if (ct>0.) {
                        p.weight*=rho/chance;
                    }
                }
                if (transmit) {
                    if (abs(eta-1.)<1.e-4 && thinCross<16u) { thinCross++; maxDepth++; }
                } else {
                    if (spectral) lambda=0.;
                    if (!tir) p.receiver=false;
                    p.mask=bounce;
                    p.lastGloss=vec3(1);
                }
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
            // If the last direct estimate competes with BSDF sampling,
            // trace that complementary ray all the way to a light or dome.
            bool sources=cam.lights!=0u || cam.envP>0.;
            bool last=depth+1u==maxDepth && !(depth>0u && sources && l.ps+l.pc>0.);
            bool primarySplit=split && depth==0u;
            if (sources) {
                Split sun=direct(s,l,n,key,last);
                result.light+=p.weight*sun.total;
                if (primarySplit) result.diff+=p.weight*sun.diff;
            }
            if (last) break;
            float z=draw(n,key+10u);
            vec3 d=scatter(l,n,key,z,s.axes);
            vec3 normal=hasCoat && z<l.pc ? s.coatAxes[2] : s.axes[2];
            bool back=dot(d,normal)<0. || (l.through==0. && dot(d,s.geometric)<=0.);
            if (back && (l.through==0. || z<l.ps+l.pc)) break;
            Response f=evaluate(l,d,s.axes);
            pdf=f.pdf; lastDist=0.;
            if (!(pdf>1.e-9)) break;
            if (cam.lights!=0u) { lastLtPos=surfOffset(s,s.geometric); lastLtN=lightPickNormal(s,l); }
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
            p.receiver=depth==0u;
            float br=z<l.pc ? l.gloss : (z<l.ps+l.pc ? sq(s.rough) : 1.);
            fogPath=fogPath && z<l.ps+l.pc && br<.25;
            p.spread=max(p.spread,.32*br);
            float fg=cam.tuning.w;
            if (fg>0.) minAlpha=max(minAlpha,saturate(br*(fg/(fg+1.))));
            p.ray=Ray(surfOffset(s,back ? -s.geometric : s.geometric),d);
        }
    }
    if (split) {
        vec3 d=result.diff+(result.light-sumAfter0)*diffPart;
        result.diff=clamp(d,vec3(0),max(result.light,vec3(0)));
    }
    return result;
}
