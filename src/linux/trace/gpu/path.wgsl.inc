// One thread owns a pixel. Film moments and robust statistics stay on
// device across dispatches; no float atomics or cross-workgroup reductions.
const noLampProposal=0u;
const surfaceProposal=1u;
const coveredLamp=2u;
struct Sample {
    light:vec3f, diff:vec3f, id:u32, normalZ:vec4f, tintRough:vec4f, second:f32, meter:f32,
    vol:vec3f, sky:vec3f, trans:vec3f,
}
fn finiteVec(v:vec3f)->vec3f {
    return select(vec3f(0),v,all((bitcast<vec3u>(v)&vec3u(0x7fffffffu))<vec3u(0x7f800000u)));
}
fn validReflection(ng:vec3f,v:vec3f,n:vec3f)->vec3f {
    let r=2.*dot(v,n)*n-v;
    let rng=dot(r,ng);
    let thresh=min(.08,max(0.,dot(v,ng)));
    if(rng>=thresh) {return n;}
    let proj=r-ng*rng;
    let plen=length(proj);
    let rn=select(ng,proj*(sqrt(max(0.,1.-thresh*thresh))/max(plen,1.e-30))+ng*thresh,plen>1.e-6);
    let h=v+rn;
    return select(ng,unit(h),dot(h,h)>1.e-8);
}
fn filterGlossyAlpha(prev:f32,lobeAlpha:f32,fg:f32)->f32 {
    if(fg<=0.) {return prev;}
    let k=fg/(fg+1.);
    return max(prev,clamp(lobeAlpha*k,0.,1.));
}

fn path(lens0:Lens,p:vec2u,n0:Net,time:f32,count:u32)->Sample {
    if(hasAlpha) {covKey=hash32(n0.seed+n0.sample*0x85ebca6bu);}
    var n=n0;
    var sample=Sample(vec3f(0),vec3f(0),none,vec4f(0,0,0,60000),vec4f(1,1,1,-1),0.,0.,vec3f(0),vec3f(0),vec3f(0));
    let split=cam.quality.z>0.;
    var diffPart=vec3f(0);
    var sumAfter0=vec3f(0);
    var r=primary(lens0,p,n);
    var weight=vec3f(1);
    var lastGloss=vec3f(0);
    var pdf=0.;var lastDist=0.;var lastLtPos=vec3f(0);var lastLtN=vec3f(0);
    var fireShare=vec3f(1);
    var spread=2.*lens0.slope/f32(cam.size.y);
    var width=0.;
    var minAlpha=0.;
    let fg=cam.tuning.w;
    var mask=1u;
    var start=0.;
    var inside=none;
    var media=MediumStack();
    var thinCross=0u;
    var sheerSkip=0u;
    var sheerZ=0.;
    var medScatters=0u;
    var lambda=0.;
    var caustic=false;
    var receiver=false;
    var fogPath=true;
    var fogDist=0.;
    var fogOp=0.;
    var apparent=0.;
    var guideTint=vec3f(1);
    var keepGlassN=false;
    // Mirror integrate.c: forward primary guides through smooth clear glass covers
    // only when e->guide is active at denoise_passes == 0 with no temporal history.
    var guideChain=hasGlass && (cam.mode&0x10000u)!=0u && cam.quality.z==0. && cam.history.y==0.;
    var maxDepth=u32(cam.quality.y);
    if(hasMedTlas) {
        media=medInitNull(r.o,mask,time,0u);
        inside=mediumTop(&media);
    }
    var splitActive=false;
    var splitRay=r;
    var splitWeight=vec3f(0);
    var splitWidth=0.;
    var splitMask=4u;
    for(var branch=0u;branch<2u;branch++) {
    var lampPath=noLampProposal;
    var shadowHits=ShadowHits();
    if(branch==1u) {
        if(!splitActive) {break;}
        r=splitRay;weight=splitWeight;mask=splitMask;width=splitWidth;
        spread=2.*lens0.slope/f32(cam.size.y);minAlpha=0.;pdf=0.;lastDist=0.;lambda=0.;start=0.;
        lastGloss=vec3f(1);fireShare=vec3f(1);fogDist=0.;fogOp=0.;
        inside=none;media=MediumStack();thinCross=0u;sheerSkip=0u;sheerZ=0.;medScatters=0u;
        caustic=false;receiver=false;fogPath=false;guideChain=false;
        maxDepth=u32(cam.quality.y);n=Net(n0.seed^0x5bd1e995u,n0.sample);
    }
    for(var depth=branch;depth<=maxDepth;depth++) {
        let terminal=depth==maxDepth;
        let key=depth*12u;
        var hit=traverse(r,time,mask,start,far);
        start=0.;
        if(hasStar && depth==0u && cam.stellar!=0u) {
            let cor=corona(r,hit.t,spread,n,count);
            sample.light+=cor;
            if(hasMedia) {sample.vol+=cor;}
        }
        if(hasFire && inside==none) {
            let v=flame(r,hit.t,time,draw(n,key+12u),select(vec3f(1),fireShare,pdf>0.));
            let add=weight*v.xyz;
            sample.light+=add;lgAdd(0u,add);
            if(hasMedia && depth==0u) {sample.vol+=add;}
            weight*=v.w;
        }
        if(hasAir && inside==none) {
            weight*=attenuationWorld(r.o,r.d,hit.t,hash32(n.seed+n.sample*53u+key));
        }
        let firstSurf=select(depth==0u,depth==sheerSkip,hasMedium || hasMatExt);
        let hazy=hasLocal && cam.fog0.x>0. && firstSurf;
        if((hasLocal && cam.mists!=0u) ||
           (hasPane && cam.panes!=0u && hit.id!=none && objects[hit.id].finish.w==-4.)) {
            let tail=panes(Segment(r,hit,mask,weight,sample.light,pdf,vec3f(0),0u),time,n,depth,spread,fireShare,inside==none,select(fogDist,sheerZ,hazy),fogOp);
            shadowHits.steps+=tail.steps;
            if(any(r.d!=tail.r.d)) {lampPath=noLampProposal;}
            r=tail.r;
            hit=tail.h;
            mask=tail.mask;
            weight=tail.weight;
            lgAdd(0u,tail.sum-sample.light);sample.light=tail.sum;
            pdf=tail.pdf;
            if(hasMedia && depth==0u) {sample.vol+=tail.vol;}
            if(firstSurf && mask==4u) {sample.id=paneImage;lastGloss=vec3f(1);}
        }
        if(hasMedTlas && hit.id!=none) {hit=medResolveNullHit(r,mask,time,hit);}
        if(hasGlass && mask!=1u) {guideChain=false;}
        if(hasMedAnalytic && inside==none) {
            var mp=MedState(r,mask,weight,sample.light,width,spread,minAlpha,lastGloss,pdf,lastDist,fireShare,lastLtPos,lastLtN,receiver,caustic,fogPath,medScatters,maxDepth,fogOp,sample.vol,sample.trans,sheerZ,hazy);
            let act=medWalkAnalytic(hit.t,time,n,key,fg,firstSurf,terminal,&mp);
            r=mp.r;mask=mp.mask;weight=mp.weight;sample.light=mp.sum;width=mp.width;spread=mp.spread;minAlpha=mp.minAlpha;lastGloss=mp.lastGloss;
            pdf=mp.pdf;lastDist=mp.lastDist;fireShare=mp.fireShare;lastLtPos=mp.lastLtPos;lastLtN=mp.lastLtN;
            receiver=mp.receiver;caustic=mp.caustic;fogPath=mp.fogPath;medScatters=mp.scatters;maxDepth=mp.limit;fogOp=mp.fogOp;
            if(hasMedia) {sample.vol=mp.eyeVol;sample.trans=mp.eyeTrans;}
            if(act==1u) {
                lampPath=select(noLampProposal,surfaceProposal,pdf>0. && cam.lights!=0u);
                shadowReset(&shadowHits,r,0u);guideChain=false;continue;
            }
            if(act==2u) {break;}
        }
        if(hasMedia && firstSurf && mask==1u) {sample.trans=weight;}
        if(hit.id==none) {
            if(hasFogAirExt && hasLocal && cam.fog0.x>0.) {
                let fm=fogMiss(r,hazy,terminal,fogPath,inside!=none,sheerZ,fogDist,fogOp);
                if(fm.w>0.) {
                    let add=weight*(fm.w*fm.xyz);
                    sample.light+=add;lgAdd(0u,add);weight*=1.-fm.w;
                    if(hasMedia && hazy && mask==1u) {sample.vol+=add;sample.trans*=1.-fm.w;}
                }
            }
            if(shadowOverflow(&shadowHits,time,0u,&lampPath)) {lampPath=noLampProposal;pdf=0.;}
            var esc:vec3f;
            if(terminal) {
                esc=weight*escapeDirect(r.d,pdf,weight,lampPath==coveredLamp);
            } else {
                var back=none;
                if(firstSurf && cam.backdrop!=none) {
                    back=cam.backdrop+(p.y-cam.origin)*cam.size.x+p.x;
                }
                esc=weight*escape(r.d,pdf,back,weight,true,lampPath==coveredLamp);
            }
            sample.light+=esc;
            if(hasMedia && firstSurf && mask==1u) {sample.sky=esc;}
            break;
        }
        if(hasGlass && guideChain) {
            var inIor=1.;
            if(inside!=none) {inIor=max(objects[inside].medium.w,1.e-6);}
            apparent+=hit.t/inIor;
        }
        if(firstSurf) {
            if(sample.id!=paneImage) {sample.id=hit.id;}
            sample.normalZ.w=(sheerZ+hit.t)*dot(r.d,lens0.axes[2]);
        } else if(branch==0u && depth==sheerSkip+1u) {sample.second=hit.t;}
        let m=objects[hit.id];
        var heteroDone=false;
        if(hasMedium && (hasMedTlas || hasGlass) && inside!=none) {
            let top=mediumTop(&media);
            var mid=0u;if(top!=none) {mid=medOfObj(top);}
            if(mid!=0u) {
                heteroDone=true;
                let rkey=hash32(n.seed+key+0x9e3779b9u*n.sample);
                var mp=MedState(r,mask,weight,sample.light,width,spread,minAlpha,lastGloss,pdf,lastDist,fireShare,lastLtPos,lastLtN,receiver,caustic,fogPath,medScatters,maxDepth,fogOp,sample.vol,sample.trans,sheerZ,hazy);
                let act=medEvalHetero(top,mid,0.,hit.t,time,n,key,rkey^0x51a7c3e5u,rkey,fg,firstSurf,terminal,true,&mp);
                r=mp.r;mask=mp.mask;weight=mp.weight;sample.light=mp.sum;width=mp.width;spread=mp.spread;minAlpha=mp.minAlpha;lastGloss=mp.lastGloss;
                pdf=mp.pdf;lastDist=mp.lastDist;fireShare=mp.fireShare;lastLtPos=mp.lastLtPos;lastLtN=mp.lastLtN;
                receiver=mp.receiver;caustic=mp.caustic;fogPath=mp.fogPath;medScatters=mp.scatters;maxDepth=mp.limit;fogOp=mp.fogOp;
                if(hasMedia) {sample.vol=mp.eyeVol;sample.trans=mp.eyeTrans;}
                if(act==1u) {
                    lampPath=select(noLampProposal,surfaceProposal,pdf>0. && cam.lights!=0u);
                    shadowReset(&shadowHits,r,top+1u);guideChain=false;
                    if(firstSurf && sample.id!=paneImage) {sample.id=none;}
                    continue;
                }
                if(act==2u) {break;}
            }
        }
        if(hasGlass && inside!=none && !heteroDone) {
            let medium=objects[inside];
            var flight=hit.t;
            let sigmaA=medium.medium.xyz;let sigmaS=medium.scatter.xyz;
            if(sigmaS.x!=sigmaS.y || sigmaS.y!=sigmaS.z) {
                let sigmaT=sigmaA+sigmaS;
                let trD=exp(-sigmaT*hit.t);
                if(medium.pbr.y==0.) {
                    let integral=select(vec3f(hit.t),(1.-trD)/max(sigmaT,vec3f(1.e-6)),
                                        sigmaT>vec3f(1.e-6));
                    let em=weight*medium.emit.xyz*integral;sample.light+=em;lgAdd(lightGroup(medium),em);
                }
                if(terminal) {
                    weight*=trD;
                } else {
                    let cw=max(weight,vec3f(0));
                    let wsum=cw.x+cw.y+cw.z;
                    let cc=select(vec3f(1./3.),cw/max(wsum,1.e-12),wsum>1.e-12);
                    // Match integrate.c: key+4u is free inside a medium, leaving key+11u for residual.
                    let uCh=random01((n.seed+key+0x9e3779b9u*n.sample)^0x6b2f91d3u);
                    let uT=clamp(draw(n,key+4u),1.e-6,1.-1.e-6);
                    var stK=sigmaT.z;
                    if(uCh<cc.x || (cc.y<=0. && cc.z<=0.)) {stK=sigmaT.x;}
                    else if(uCh<cc.x+cc.y || cc.z<=0.) {stK=sigmaT.y;}
                    let t=select(hit.t,-log(uT)/max(stK,1.e-30),stK>0.);
                    if(t<hit.t) {
                        flight=t;
                        let tr=exp(-sigmaT*t);
                        weight*=(sigmaS*tr)/max(dot(cc,sigmaT*tr),1.e-20);
                    } else {
                        weight*=trD/max(dot(cc,trD),1.e-20);
                    }
                }
            } else {
                let sr=select(medium.optic.w,peak(medium.scatter.xyz),hasAlpha && alphaBinding(medium)!=0.);
                if(sr>0.) {flight=min(flight,-log(draw(n,key+4u))/sr);}
                let att=exp(-sigmaA*flight);
                let integral=select(vec3f(flight),(1.-att)/max(sigmaA,vec3f(1.e-6)),
                                    sigmaA>vec3f(1.e-6));
                if(medium.pbr.y==0.) {let em=weight*medium.emit.xyz*integral;sample.light+=em;lgAdd(lightGroup(medium),em);}
                weight*=att;
            }
            if(flight<hit.t) {
                let a=draw(n,key+8u);let g=medium.detail.z;
                var mu=2.*a-1.;
                if(abs(g)>=.001) {mu=(1.+g*g-sq((1.-g*g)/(1.-g+2.*g*a)))/(2.*g);}
                let dir=basis(r.d)*vec3f(disk(draw(n,key+9u),saturate(1.-mu*mu)),mu);
                width+=flight*spread;spread=max(spread,.35);
                if(fg>0.) {minAlpha=filterGlossyAlpha(minAlpha,.35,fg);}
                lastGloss=vec3f(0);
                fogPath=false;
                r=Ray(r.o+flight*r.d,dir);
                pdf=0.;
                mask=4u;
                receiver=false;lampPath=noLampProposal;
                guideChain=false;
                continue;
            }
            if(guideChain && peak(sigmaA)>0.) {guideTint*=exp(-sigmaA*hit.t);}
        }
        if(hasHoldout && firstSurf && mask==1u && isHoldout(m)) {
            var bg=vec3f(0);
            if(cam.backdrop!=none) {bg=aux[cam.backdrop+(p.y-cam.origin)*cam.size.x+p.x].xyz;}
            var backing=bg*(1.-m.lamp.x);
            if(hasMedia) {sample.sky=weight*backing;}
            if(m.lamp.x>0.) {
                var ink=m.cone.xyz;
                if(hasMaps && m.maps.x>0. && !(hasSpheres && isSphereHit(hit.id))) {
                    let hs=surface(hit,r,time,width+spread*hit.t,lens0.axes,true,false);
                    ink*=hs.base/max(m.base.xyz,vec3f(1.e-5));
                }
                backing+=negative(ink)*(m.lamp.x/max(1.e-5,cam.quality.w));
            }
            let hb=weight*backing;sample.light+=hb;lgAdd(0u,hb);
            break;
        }
        if(hasMedTlas && medIsNull(hit.id)) {
            // medVisibility integrates an immediate exit before its general walk.
            let front=medNullFront(hit,r.d,time);
            if(shadowHits.steps==0u && shadowHits.phaseBox==hit.id+1u && !front) {
                let next=hit.t+max(1./524288.,hit.t/262144.);
                shadowReset(&shadowHits,Ray(r.o+next*r.d,r.d),0u);
            } else {
                shadowHits.steps++;
                if(lampPath!=noLampProposal || pdf>0.) {
                    let t=dot(r.o+hit.t*r.d-shadowHits.ray.o,shadowHits.ray.d);
                    shadowCross(&shadowHits,hit.id,select(shadowExit,shadowEnter,front),t);
                }
            }
            if(firstSurf) {if(sample.id!=paneImage) {sample.id=none;} sheerSkip++;sheerZ+=hit.t;}
            width+=spread*hit.t;
            if(pdf>0.) {lastDist+=hit.t;}
            r=medCrossNull(hit,r,mask,time,&media,&inside);
            if(thinCross<16u) {thinCross++;maxDepth++;}
            continue;
        }
        if(hasLocal && cam.fog0.x>0.) {
            if(hazy) {
                let fog=analyticFog(select(r.o,r.o-sheerZ*r.d,sheerZ>0.),r.d,sheerZ+hit.t,0.,fogOp);
                if(fog.w>0.) {
                    let add=weight*(fog.w*fog.xyz);
                    sample.light+=add;lgAdd(0u,add);weight*=1.-fog.w;
                    if(hasMedia && mask==1u) {sample.vol+=add;sample.trans*=1.-fog.w;}
                    fogOp=min(cam.fog1.w,fogOp+(1.-fogOp)*fog.w);
                }
                fogDist=sheerZ+hit.t;
            } else if(!terminal && fogPath && inside==none) {
                let fog=analyticFog(r.o,r.d,hit.t,fogDist,fogOp);
                if(fog.w>0.) {
                    let add=weight*(fog.w*fog.xyz);
                    sample.light+=add;lgAdd(0u,add);weight*=1.-fog.w;
                    fogOp=min(cam.fog1.w,fogOp+(1.-fogOp)*fog.w);
                }
                fogDist+=hit.t;
            }
        }
        if(hasMatExt && hasPane && cam.panes!=0u && m.finish.w==0. && m.medium.w<=1. && thinCross<16u) {
            let sk=meSheerSkip(hit,r.d,time,(n.seed+key+0x9e3779b9u*n.sample)^0x6d2b79f5u);
            if(sk.w>0.) {
                shadowHits.steps++;
                if(shadowGroup(m)!=0u) {shadowCross(&shadowHits,hit.id,shadowGroupOnly,0.);}
                if(firstSurf) {if(sample.id!=paneImage) {sample.id=none;} sheerSkip++;sheerZ+=hit.t;}
                width+=spread*hit.t;if(pdf>0.) {lastDist+=hit.t;} r.o=sk.xyz;thinCross++;maxDepth++;continue;}
        }
        if(m.finish.w>0. || (!terminal && m.medium.w<=1. && m.pbr.y==0. && peak(m.emit.xyz)>0.)) {
            // The forward pass owns E→opaque→glass→tagged spot.
            if(receiver && caustic && inside==none && m.finish.w==5. && m.lamp.z>0. && cam.reuse.z>0.) {break;}
            if(shadowOverflow(&shadowHits,time,lampIgnore(m),&lampPath)) {lampPath=noLampProposal;pdf=0.;lastDist=0.;}
            if(lampPath==coveredLamp && m.finish.w>0. && m.ny.w>0.) {break;}
            var k=1.;
            if(pdf>0. && m.finish.w>0. && m.finish.w!=4.) {
                let lr=Ray(r.o-r.d*lastDist,r.d);
                k=balance(pdf,panelPdf(hit.id,lr.d,hit.t+lastDist,lastLtPos,lastLtN)*portalDensity(m,lr,hit.t+lastDist));
            }
            if(hasStar && m.finish.w==4.) {
                let omega=tau*cap(m,m.offset.xyz-(r.o-r.d*lastDist));
                if(pdf>0.) {k=balance(pdf,(1.-cam.envP)*m.ny.w/max(1.e-20,omega));}
                if(depth==0u) {k*=m.base.x;}
                let ct=coronaT(m,r,hit.t,hash32(n.seed+n.sample*53u+key)+4u);
                k*=ct;
                if(hasMedia && depth==0u && mask==1u) {sample.trans*=ct;}
            }
            var flux=emitted(hit.id,r.o+r.d*hit.t,-r.d);
            if(hasSpheres && isSphereHit(hit.id)) {flux*=sphereTint(hit.index);}
            let ss=lampSpecScale(m);
            let ds=lampDiffScale(m);
            if(ss<1. || ds<1.) {flux*=mix(vec3f(ds),vec3f(ss),lastGloss);}
            let value=weight*flux*k;
            if(hasStar && depth==0u && m.finish.w==4. && sample.id!=paneImage) {
                sample.meter=dot(value,vec3f(.6,.32,.08));
            }
            sample.light+=value;lgAdd(lightGroup(m),value);
            if(split && depth==1u && (ss<1. || ds<1.) && peak(diffPart)>0.) {
                let dp=(diffPart*ds)/max(diffPart*ds+(vec3f(1)-diffPart)*ss,vec3f(1.e-10));
                sample.diff+=value*dp;
                sumAfter0+=value;
            }
            break;
        }
        if(terminal) {break;}
        width+=spread*hit.t;
        var frame=lens0.axes;
        if(depth>0u) {frame=basis(r.d);}
        var s=surface(hit,r,time,width,frame,depth==0u && mask==1u,depth<2u);
        let hitPrio=select(0u,objPrio(hit.id),hasGlass && hasPrio);
        let solid=hasGlass && isDielectric(m,hitPrio);
        if(solid) {shadowHits.steps++;}
        let explicitShadow=explicitFilter(m);
        let passable=m.finish.w==-6. || explicitShadow || (autoClearShadow() && m.medium.w>1. && m.optic.z==0.);
        if(solid && (lampPath!=noLampProposal || pdf>0.)) {
            if(m.finish.w==0. && passable) {shadowCross(&shadowHits,hit.id,select(shadowExit,shadowEnter,s.front),0.);}
            else if(m.finish.w==0. && shadowGroup(m)!=0u) {shadowCross(&shadowHits,hit.id,shadowBlock,0.);}
            else if(!passable) {lampPath=noLampProposal;pdf=0.;lastDist=0.;}
        }
        if(solid && m.media.w==0. && mediumFalseBoundary(&media,hit.id,hitPrio,s.front)) {
            if(lampPath!=noLampProposal) {lampPath=coveredLamp;}
            inside=mediumStep(&media,hit.id,s.front); if(pdf>0.) {lastDist+=hit.t;}
            if(thinCross<16u) {thinCross++;maxDepth++;}
            r=Ray(surfOffset(s,-s.geometric),r.d);
            continue;
        }
        if(!solid && m.medium.w<=1. && !(hasFiber && s.strand.y!=0.)) {
            let vn=validReflection(s.geometric,-r.d,s.axes[2]);
            s.axes=tangent(vn,s.axes[0],s.axes[1]);
            if(hasMaps && m.scatter.w>0.) {
                let cvn=validReflection(s.geometric,-r.d,s.coatAxes[2]);
                s.coatAxes=tangent(cvn,s.coatAxes[0],s.coatAxes[1]);
            } else {s.coatAxes=s.axes;}
        }
        if(m.pbr.y!=0. || (hasFire && m.closeX.w==4. && m.finish.w==0.) || (solid && m.finish.w==0. && m.media.w>0. && peak(m.emit.xyz)>0.)) {
            var em=s.emission;
            var ss=1.;
            var ds=1.;
            if(m.finish.w==-3.) {
                if(studioBackface(m,-r.d)) {em=vec3f(0);}
                else {
                    ss=m.lamp.w;
                    ds=lampDiffScale(m);
                    if(ss<1. || ds<1.) {em*=mix(vec3f(ds),vec3f(ss),lastGloss);}
                }
            }
            let value=weight*em;
            sample.light+=value;lgAdd(lightGroup(m),value);
            if(split && depth==1u && (ss<1. || ds<1.) && peak(diffPart)>0.) {
                let dp=(diffPart*ds)/max(diffPart*ds+(vec3f(1)-diffPart)*ss,vec3f(1.e-10));
                sample.diff+=value*dp;
                sumAfter0+=value;
            }
        }
        if(m.finish.w==-3. && m.pbr.y!=0.) {break;}
        // Remap the residual interval before the next lottery, as in
        // integrate.c. An unconditioned re-test can kill *all* dark paths.
        var residual=draw(n,key+11u);
        var clear=select(0.,m.lamp.w,solid);var effIor=m.medium.w;
        if(hasMatExt && solid && m.finish.w==0.) {let gp=meGlassParams(clear,effIor);clear=gp.x;effIor=gp.y;}
        if(hasMedium && solid && s.front && medOfObj(hit.id)!=0u) {
            clear*=medSkinFrost(hit.id,s.point,s.geometric,time);
        }
        let glass=solid && (clear>=1. || (!s.front && inside!=none) || mediumHas(&media,hit.id) || residual<clear);
        if(hasMatExt && depth<2u && !solid && !(hasFiber && s.strand.y!=0.)) {meWeatherAo(hit.id,&s,time,n,key,depth);}
        var glassBumped=false;
        var smoothCover=false;
        if(hasGlass && guideChain && solid && clear>=1.) {
            let tr=select(0.,meTrRough(m.lamp.y),m.finish.w==0.);
            glassBumped=(m.maps.y>0. && (m.detail.y>0. || (hasMatExt && meHasBit(7u)))) || m.finish.y>0. || m.z.w>0. || (hasMatExt && meHasMottleBump()) || tr>.06;
            smoothCover=!glassBumped && (m.finish.w==-6. || m.finish.w==0.);
        }
        if(firstSurf || (hasGlass && guideChain && !smoothCover)) {
            if(!keepGlassN) {sample.normalZ=vec4f(s.axes[2],sample.normalZ.w);}
            if(firstSurf && glassBumped) {keepGlassN=true;}
            if(!firstSurf) {
                sample.normalZ.w=apparent;
                if(sample.id!=paneImage) {sample.id=hit.id;}
            }
            var ga=s.base;
            if(!glass) {
                if(s.ao<1.) {ga*=mix(s.ao,1.,s.metal);}
                if(hasFuzz && m.finish.w==0.) {
                    let fp=meFuzzParams(m);
                    if(fp.w>0.) {let ef=fuzzLtcLookup(max(1.e-5,saturate(dot(-r.d,s.axes[2]))),clamp(meFuzzRough(m),.01,1.)).z;ga=mix(ga,fp.xyz*s.ao,saturate(saturate(fp.w)*ef));}
                }
                if(hasGlass && !firstSurf && guideChain) {ga*=guideTint;}
            }
            sample.tintRough=select(vec4f(max(ga,vec3f(.002)),s.rough),vec4f(1,1,1,-.5),glass);
            if(firstSurf && hasDetail && m.finish.w==0. && m.lamp.x>0.) {
                var ink=m.cone.xyz;
                if(m.maps.x!=0.) {ink*=s.base/max(m.base.xyz,vec3f(1.e-5));}
                let stamp=negative(ink)*(m.lamp.x/max(1.e-5,cam.quality.w));sample.light+=stamp;lgAdd(0u,stamp);
                if(m.lamp.x>=1.) {break;}
                weight*=1.-m.lamp.x;
            }
        }
        if(hasGlass && !smoothCover) {guideChain=false;}
        let bounce=reflectionMask(m.closeY.w);
        if(glass) {
            if(m.finish.w==0. && m.media.w>0.) {
                let eta=1./effIor;
                let ci=saturate(abs(dot(r.d,s.axes[2])));
                let ctRaw=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
                var R=vec3f(dielectric(ci,eta,ctRaw));
                if(m.film.x>0.) {R=reflectance(hit.id,ci);}
                R*=saturate(meSpecWeight(m.surface.z));
                let ct=max(ctRaw,.1);
                let T=exp(-m.medium.xyz*(m.media.w/ct));
                let denom=max(vec3f(1.)-(R*R)*(T*T),vec3f(1.e-6));
                let oneM=vec3f(1.)-R;
                var rSlab=R+(oneM*oneM*R)*(T*T)/denom;
                let tSlab=(oneM*oneM)*T/denom;
                let refl=reflect(r.d,s.axes[2]);
                let skipPhoton=receiver && cam.reuse.z>0.;
                if(inside==none && !skipPhoton && depth+1u<maxDepth && depth<4u && peak(rSlab)>1.e-7) {
                    let light=glint(Ray(surfOffset(s,s.geometric),refl),time,n,depth,bounce,width,spread,weight*rSlab);
                    if(light.w!=0.) {sample.light+=weight*rSlab*light.xyz;rSlab=vec3f(0);}
                }
                if(branch==0u && !splitActive && depth==0u && depth+1u<maxDepth && cam.shutter.z>0. && m.closeY.w==0. && peak(rSlab)>1.e-4) {
                    splitRay=Ray(surfOffset(s,s.geometric),refl);splitWeight=weight*rSlab;
                    splitWidth=width;splitMask=bounce;splitActive=true;rSlab=vec3f(0);
                }
                let rr=peak(rSlab);let tt=peak(tSlab);let rt=rr+tt;
                if(rt<=1.e-12) {break;}
                let transmit=rr==0. || (tt>0. && draw(n,key+7u)*rt>=rr);
                var d=r.d;
                if(transmit) {
                    weight*=(tSlab/tt)*rt;
                    if(passable && pdf>0.) {lastDist+=hit.t;}
                    else {if(!passable) {caustic=true;} pdf=0.;lastDist=0.;}
                    if(thinCross<16u) {thinCross++;maxDepth++;}
                } else {
                    weight*=(rSlab/rr)*rt;
                    lampPath=noLampProposal;
                    d=refl;
                    mask=bounce;
                    lastGloss=vec3f(1);
                    if(cam.reuse.z>0.) {caustic=caustic || receiver;} else {receiver=false;}
                    if(guideChain) {sample.id=paneImage;}
                    guideChain=false;
                    pdf=0.;lastDist=0.;
                }
                r=Ray(surfOffset(s,select(s.geometric,-s.geometric,transmit)),d);
                continue;
            }
            var ior=effIor;
            let spectral=m.optic.z>0. && lambda==0.;
            let band=(n.sample+hash32(n.seed+31u)%3u)%3u;
            if(m.optic.z>0.) {
                if(spectral) {
                    let u=number(hash32(n.seed+47u*(n.sample/3u)));
                    lambda=select(select(.425+.085*u,.510+.090*u,band==1u),.600+.070*u,band==0u);
                }
                ior+=m.optic.z*(1./sq(lambda)-1./sq(.5876));
            }
            let eta=mediumEta(&media,hit.id,hitPrio,ior,s.front,lambda);
            let trRough=select(0.,meTrRough(m.lamp.y),m.finish.w==0.);
            var d=r.d;
            var transmit=false;
            var tir=false;
            if(trRough>0.) {
                let rd=roughDielectric(hit.id,s,r.d,eta,trRough,depth,
                                       draw(n,key+8u),draw(n,key+9u),draw(n,key+7u));
                if(!rd.ok) {break;}
                weight*=rd.scale;
                if(!(peak(weight)>0.)) {break;}
                d=rd.dir;transmit=rd.transmit;tir=rd.tir;
                if(transmit) {
                    if(spectral) {var hero=vec3f(0);hero[band]=3.;weight*=hero;}
                    inside=mediumStep(&media,hit.id,s.front);
                    spread*=eta;caustic=true;
                }
                if(trRough>.06) {guideChain=false;}
                let trAlpha=max(1.e-4,trRough*trRough);
                spread=max(spread,trAlpha);
                if(fg>0.) {minAlpha=filterGlossyAlpha(minAlpha,trAlpha,fg);}
            } else {
                let ci=saturate(-dot(s.axes[2],r.d));
                let ct=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
                let bare=dielectric(ci,eta,ct);
                var rho=vec3f(bare);
                if(ct>0. && m.film.x>0.) {rho=reflectance(hit.id,select(ct,ci,s.front));}
                let f=(rho.x+rho.y+rho.z)/3.;
                d=reflect(r.d,s.axes[2]);
                tir=!(ct>0.);
                var chance=f;
                if(ct>0. && inside==none && depth+1u<maxDepth && depth<4u) {
                    let q=surfOffset(s,s.geometric);
                    let light=glint(Ray(q,d),time,n,depth,bounce,width,spread,weight*rho);
                    if(light.w!=0.) {
                        sample.light+=weight*rho*light.xyz;
                        chance=0.;
                    }
                }
                transmit=ct>0. && draw(n,key+7u)>=chance;
                if(transmit) {
                    weight*=(1.-rho)/(1.-chance);
                    d=unit(eta*r.d+(eta*ci-ct)*s.axes[2]);
                    if(spectral) {var hero=vec3f(0);hero[band]=3.;weight*=hero;}
                    inside=mediumStep(&media,hit.id,s.front);
                    spread*=eta;caustic=true;
                } else if(ct>0.) {
                    weight*=rho/chance;
                }
            }
            if(transmit) {
                if(abs(eta-1.)<1.e-4 && thinCross<16u) {thinCross++;maxDepth++;}
            } else {
                if(spectral) {lambda=0.;}
                if(!tir) {receiver=false;if(guideChain) {sample.id=paneImage;}}
                guideChain=false;
                mask=bounce;
                lastGloss=vec3f(1);
            }
            lampPath=select(noLampProposal,coveredLamp,transmit && lampPath!=noLampProposal);
            r=Ray(surfOffset(s,select(s.geometric,-s.geometric,transmit)),d);
            pdf=0.;
            continue;
        }
        if(clear>0.) {residual=(residual-clear)/(1.-clear);}
        mask=bounce;
        if(depth>0u && fg>0. && minAlpha>0. && m.medium.w<=1.) {
            let fgRough=sqrt(minAlpha);
            s.rough=max(s.rough,fgRough);
            if(hasCoat) {s.coatRough=max(s.coatRough,fgRough);}
        }
        var l=finish(hit.id,s,-r.d);
        if(hasLocal && depth==0u && cam.contactRange>0. && m.cone.w!=6. && peak(l.kd)>0.) {
            let probe=Net(n.seed+0x7ebf5b1du,n.sample);
            let radial=draw(probe,1u);
            let dir=basis(s.geometric)*vec3f(disk(draw(probe,0u),radial),sqrt(1.-radial));
            let contact=Ray(surfOffset(s,s.geometric),dir);
            if(intersect(contact,time,2u,cam.contactRange).id!=none) {l.kd*=1.-cam.contactLoss;}
        }
        if(hasSkin && (m.closeZ.w>0. || any(m.media.xyz>vec3f(0))) && s.front && s.metal<1.) {
            let salt=n.seed+key+0x9e3779b9u*n.sample;
            if(random01(salt^0xdd9d2471u)<s.tissue.x) {
                let fuzzRefl=hasFuzz && l.pf>0.;
                let spec=select(select(0.,clamp(l.ps+l.pc,.25,.6),peak(l.f0)>0. || l.ps>0. || l.coat>0.),
                                clamp(l.ps+l.pc+l.pf,.25,.9),fuzzRefl);
                if(random01(salt^0x77ee963fu)<spec) {
                    l.kd=vec3f(0);
                    if(fuzzRefl) {
                        let gsum=l.ps+l.pc+l.pf;
                        l.ps/=gsum;l.pc/=gsum;l.pf=max(0.,1.-l.ps-l.pc);
                    } else {
                        let gsum=l.ps+l.pc;
                        if(gsum>0.) {l.ps/=gsum;l.pc/=gsum;}
                        else {l.ps=1.;l.pc=0.;}
                    }
                    weight/=spec;
                } else {
                    let event=diffusePatch(hit.id,s,time,width,draw(n,key+10u),salt);
                    var gain=event.gain;
                    let rw=m.lamp.z<=-1.;
                    if(rw) {
                        if(!(peak(gain)>0.)) {break;}
                        // Random-walk SSS already includes mapped pigment via single-scattering albedo.
                        l.kd=vec3f(s.ao*(1.-s.metal));
                        l.diffuseRough=0.;
                    }
                    if(hasFuzz && l.fuzzWeight>0.) {
                        gain*=1.-l.fuzzWeight*l.fuzzLtc.z;
                        l.fuzzWeight=0.;l.pf=0.;
                    }
                    weight*=gain/(1.-spec);
                    if(rw && !(peak(weight)>0.)) {break;}
                    s.point=event.at.point;s.geometric=event.at.facet;
                    s.axes=basis(event.at.n);
                    s.coatAxes=s.axes;
                    l.coatAxes=s.axes;
                    if(hasCoat && l.coat>0.) {l.kd*=mix(vec3f(1),l.coatReturn*coatPath(l.id,2./3.),l.coat);}
                    l.view=vec3f(0,0,1);l.coatView=vec3f(0,0,1);
                    l.ps=0.;
                    l.pc=0.;
                    l.coat=0.;
                }
            }
        }
        var water=0.;
        var waterN=s.geometric;
        if(hasDetail && s.water>0.) {
            if(hasMaps && m.scatter.w>0.) {waterN=s.coatAxes[2];}
            let ci=saturate(-dot(r.d,waterN));
            water=s.water*dielectric(ci,1./1.333,transmitted(ci,1.333));
        }
        var cached=vec3f(0);
        var probeW=0.;
        if(hasGrid && cam.cells!=0u) {
            probeW=probeWeight(s.point,s.axes[2]);
            if(probeW>0.) {
                if(l.ps>0.) {l.ps=mix(l.ps,1.-l.pc,probeW);}
                cached=diffuseAlbedo(l)*indirect(s,l,u32(cam.probes.w)-1u)*probeW;
            }
        }
        let hasDirect=cam.lights!=0u || cam.envP>0.;
        let finalMis=depth>sheerSkip && depth+1u==maxDepth && hasDirect && (l.ps+l.pc)>0. && probeW<1. && !hasFire;
        let last=depth+1u==maxDepth && !finalMis;
        let primarySplit=split && firstSurf && sample.id!=paneImage;
        var sun=Split();
        if(hasDirect) {sun=direct(s,l,n,key,time,last,p,hit.t);}
        let lampD=sun.total;var fireD=vec3f(0);
        if(hasFire) {
            let th=thermal(s,l,-r.d,n,key,time,last);
            fireD=th.total;sun.total+=th.total;sun.diff+=th.diff;
        }
        let ws=weight*(1.-water);
        sample.light+=ws*(sun.total+cached);
        if(hasGroups) {
            lgAdd(sun.group,ws*lampD);
            if(peak(fireD)>0. || peak(cached)>0.) {lgAdd(0u,ws*(fireD+cached));}
        }
        if(primarySplit) {sample.diff+=ws*(sun.diff+cached);}
        if(last) {break;}
        if(hasDetail && water>0.) {
            let chance=min(.95,max(water,.56*s.water));
            if(residual<chance) {
                weight*=water/chance;
                r=Ray(surfOffset(s,s.geometric),reflect(r.d,waterN));
                lampPath=noLampProposal;
                lastGloss=vec3f(1);
                pdf=0.;
                continue;
            }
            residual=(residual-chance)/(1.-chance);
            weight*=(1.-water)/(1.-chance);
        }
        if(probeW>=1. && l.ps==0.) {break;}
        receiver=depth==0u;
        let z=draw(n,key+10u);
        let d=scatter(l,n,key,z,s.axes);
        let refN=select(s.axes[2],s.coatAxes[2],hasCoat && l.coat>0. && z<l.pc);
        let back=dot(d,refN)<0. || (!l.fiber && l.through==0. && dot(d,s.geometric)<=0.);
        if(back && !l.fiber && (l.through==0. || z<l.ps+l.pc)) {break;}
        var f=evaluate(l,d,s.axes);
        pdf=f.pdf;lastDist=0.;
        lampPath=select(noLampProposal,surfaceProposal,cam.lights!=0u);
        if(!(pdf>1.e-9)) {break;}
        if(cam.lights!=0u) {lastLtPos=select(surfOffset(s,s.geometric),s.point,hasFiber && l.fiber);lastLtN=lightPickNormal(s,l);}
        if(probeW>0.) {f.matte*=1.-probeW;}
        if(hasFire) {fireShare=fireCone(l,s,-r.d,d)*f.spec/max(vec3f(1.e-12),f.matte+f.spec);}
        let total=f.matte+f.spec;
        lastGloss=f.spec/max(vec3f(1.e-10),total);
        if(primarySplit) {
            diffPart=f.matte/max(vec3f(1.e-10),total);
            sumAfter0=sample.light;
        }
        weight*=total/pdf;
        if(peak(weight)<=0.) {break;}
        if(depth>=2u) {
            let survive=min(.96,sqrt(peak(weight)));
            if(residual>=survive) {break;}
            weight/=survive;
        }
        let br=select(select(1.,sq(s.rough),z<l.ps+l.pc),l.gloss,z<l.pc);
        fogPath=fogPath && z<l.ps+l.pc && br<.25;
        spread=max(spread,.32*br);
        if(fg>0.) {minAlpha=filterGlossyAlpha(minAlpha,br,fg);}
        if(hasFiber && l.fiber) {
            r=Ray(fiberOrigin(s,d),d);
            start=fiberExit(s,l.id,r,time,far,mask);
        } else {r=Ray(surfOffset(s,select(s.geometric,-s.geometric,back)),d);}
        shadowReset(&shadowHits,r,0u);
    }
    }
    if(split) {
        let d=sample.diff+(sample.light-sumAfter0)*diffPart;
        sample.diff=clamp(d,vec3f(0),max(sample.light,vec3f(0)));
    }
    return sample;
}
