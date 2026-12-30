// One thread owns a pixel. Film moments and robust statistics stay on
// device across dispatches; no float atomics or cross-workgroup reductions.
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
    let rn=select(ng,proj*(sqrt(max(0.,1.-thresh*thresh))/plen)+ng*thresh,plen>1.e-6);
    let h=v+rn;
    return select(ng,unit(h),dot(h,h)>1.e-8);
}
fn filterGlossyAlpha(prev:f32,lobeAlpha:f32,fg:f32)->f32 {
    if(fg<=0.) {return prev;}
    let k=fg/(fg+1.);
    return max(prev,clamp(lobeAlpha*k,0.,1.));
}

fn path(lens0:Lens,p:vec2u,n0:Net,time:f32,count:u32)->Sample {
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
    var lambda=0.;
    var caustic=false;
    var receiver=false;
    var fogPath=true;
    var fogDist=0.;
    var fogOp=0.;
    var maxDepth=u32(cam.quality.y);
    var splitActive=false;
    var splitRay=r;
    var splitWeight=vec3f(0);
    var splitWidth=0.;
    var splitMask=4u;
    for(var branch=0u;branch<2u;branch++) {
    if(branch==1u) {
        if(!splitActive) {break;}
        r=splitRay;weight=splitWeight;mask=splitMask;width=splitWidth;
        spread=2.*lens0.slope/f32(cam.size.y);minAlpha=0.;pdf=0.;lastDist=0.;lambda=0.;start=0.;
        lastGloss=vec3f(1);fireShare=vec3f(1);fogDist=0.;fogOp=0.;
        inside=none;media=MediumStack();thinCross=0u;
        caustic=false;receiver=false;fogPath=false;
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
            sample.light+=add;
            if(hasMedia && depth==0u) {sample.vol+=add;}
            weight*=v.w;
        }
        if(hasAir && inside==none) {
            weight*=attenuation(r.o,r.d,hit.t,hash32(n.seed+n.sample*53u+key));
        }
        if((hasLocal && cam.mists!=0u) ||
           (hasPane && cam.panes!=0u && hit.id!=none && objects[hit.id].finish.w==-4.)) {
            let tail=panes(Segment(r,hit,mask,weight,sample.light,pdf,vec3f(0)),time,n,depth,spread,fireShare,inside==none,fogDist,fogOp);
            r=tail.r;
            hit=tail.h;
            mask=tail.mask;
            weight=tail.weight;
            sample.light=tail.sum;
            pdf=tail.pdf;
            if(hasMedia && depth==0u) {sample.vol+=tail.vol;}
            if(depth==0u && mask==4u) {sample.id=paneImage;lastGloss=vec3f(1);}
        }
        if(hasMedia && depth==0u && mask==1u) {sample.trans=weight;}
        if(hit.id==none) {
            var esc:vec3f;
            if(terminal) {
                esc=weight*escapeDirect(r.d,pdf);
            } else {
                var back=none;
                if(depth==0u && cam.backdrop!=none) {
                    back=cam.backdrop+(p.y-cam.origin)*cam.size.x+p.x;
                }
                esc=weight*escape(r.d,pdf,back);
            }
            sample.light+=esc;
            if(hasMedia && depth==0u && mask==1u) {sample.sky=esc;}
            break;
        }
        if(depth==0u) {
            if(sample.id!=paneImage) {sample.id=hit.id;}
            sample.normalZ.w=hit.t*dot(r.d,lens0.axes[2]);
        } else if(branch==0u && depth==1u) {sample.second=hit.t;}
        if(hasLocal && !terminal && fogPath && inside==none && cam.fog0.x>0.) {
            let fog=analyticFog(r.o,r.d,hit.t,fogDist,fogOp);
            if(fog.w>0.) {
                let add=weight*(fog.w*fog.xyz);
                sample.light+=add;
                weight*=1.-fog.w;
                if(hasMedia && depth==0u && mask==1u) {sample.vol+=add;sample.trans*=1.-fog.w;}
                fogOp=min(cam.fog1.w,fogOp+(1.-fogOp)*fog.w);
            }
            fogDist+=hit.t;
        }
        let m=objects[hit.id];
        if(hasGlass && inside!=none) {
            let medium=objects[inside];
            var flight=hit.t;
            let sigmaA=medium.medium.xyz;let sigmaS=medium.scatter.xyz;
            if(sigmaS.x!=sigmaS.y || sigmaS.y!=sigmaS.z) {
                let sigmaT=sigmaA+sigmaS;
                let trD=exp(-sigmaT*hit.t);
                if(medium.pbr.y==0.) {
                    let integral=select(vec3f(hit.t),(1.-trD)/max(sigmaT,vec3f(1.e-6)),
                                        sigmaT>vec3f(1.e-6));
                    sample.light+=weight*medium.emit.xyz*integral;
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
                    let t=select(hit.t,-log(uT)/stK,stK>0.);
                    if(t<hit.t) {
                        flight=t;
                        let tr=exp(-sigmaT*t);
                        weight*=(sigmaS*tr)/max(dot(cc,sigmaT*tr),1.e-20);
                    } else {
                        weight*=trD/max(dot(cc,trD),1.e-20);
                    }
                }
            } else {
                if(medium.optic.w>0.) {flight=min(flight,-log(draw(n,key+4u))/medium.optic.w);}
                let att=exp(-sigmaA*flight);
                let integral=select(vec3f(flight),(1.-att)/max(sigmaA,vec3f(1.e-6)),
                                    sigmaA>vec3f(1.e-6));
                if(medium.pbr.y==0.) {sample.light+=weight*medium.emit.xyz*integral;}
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
                receiver=false;
                continue;
            }
        }
        if(m.finish.w>0. || (!terminal && m.medium.w<=1. && m.pbr.y==0. && peak(m.emit.xyz)>0.)) {
            // The forward pass owns E→opaque→glass→tagged spot.
            if(receiver && caustic && inside==none &&
               ((m.finish.w==5. && m.lamp.z>0. && cam.reuse.z>0.) ||
                (hasGlass && lambda==0. && cam.quality.z>0. && cam.history.y==0. && cam.limits.x>0. &&
                 cam.reuse.z==0. && cam.quality.y>=4.))) {break;}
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
            let ss=lampSpecScale(m);
            let ds=lampDiffScale(m);
            if(ss<1. || ds<1.) {flux*=mix(vec3f(ds),vec3f(ss),lastGloss);}
            let value=weight*flux*k;
            if(hasStar && depth==0u && m.finish.w==4. && sample.id!=paneImage) {
                sample.meter=dot(value,vec3f(.6,.32,.08));
            }
            sample.light+=value;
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
        if(hasGlass && m.medium.w>1. && m.media.w==0. && !s.front && media.n>0u && media.id[media.n-1u]!=hit.id) {
            inside=mediumStep(&media,hit.id,false); if(pdf>0.) {lastDist+=hit.t;}
            if(thinCross<16u) {thinCross++;maxDepth++;}
            r=Ray(surfOffset(s,-s.geometric),r.d);
            continue;
        }
        if(m.medium.w<=1. && !(hasFiber && s.strand.y!=0.)) {
            let vn=validReflection(s.geometric,-r.d,s.axes[2]);
            s.axes=tangent(vn,s.axes[0],s.axes[1]);
            if(hasMaps && m.scatter.w>0.) {
                let cvn=validReflection(s.geometric,-r.d,s.coatAxes[2]);
                s.coatAxes=tangent(cvn,s.coatAxes[0],s.coatAxes[1]);
            } else {s.coatAxes=s.axes;}
        }
        if(m.pbr.y!=0. || (hasFire && m.closeX.w==4. && m.finish.w==0.) || (hasGlass && m.finish.w==0. && m.medium.w>1. && m.media.w>0. && peak(m.emit.xyz)>0.)) {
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
            sample.light+=value;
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
        let clear=select(0.,m.lamp.w,hasGlass && m.medium.w>1.);
        let glass=hasGlass && m.medium.w>1. && (clear>=1. || (!s.front && inside!=none) || mediumHas(&media,hit.id) || residual<clear);
        if(depth==0u) {
            sample.normalZ=vec4f(s.axes[2],sample.normalZ.w);
            var ga=s.base;
            if(!glass) {
                if(s.ao<1.) {ga*=mix(s.ao,1.,s.metal);}
                if(hasFuzz && m.finish.w==0. && m.fuzz.w>0.) {
                    let ef=fuzzLtcLookup(max(1.e-5,saturate(dot(-r.d,s.axes[2]))),clamp(m.surface.x,.01,1.)).z;
                    ga=mix(ga,saturate(m.fuzz.xyz),saturate(saturate(m.fuzz.w)*ef));
                }
            }
            sample.tintRough=select(vec4f(max(ga,vec3f(.002)),s.rough),vec4f(1,1,1,-.5),glass);
            if(hasDetail && m.finish.w==0. && m.lamp.x>0.) {
                var ink=m.cone.xyz;
                if(m.maps.x!=0.) {ink*=s.base/max(m.base.xyz,vec3f(1.e-5));}
                sample.light+=negative(ink)*(m.lamp.x/max(1.e-5,cam.quality.w));
                if(m.lamp.x>=1.) {break;}
                weight*=1.-m.lamp.x;
            }
        }
        let bounce=reflectionMask(m.closeY.w);
        if(glass) {
            if(m.finish.w==0. && m.media.w>0.) {
                let eta=1./m.medium.w;
                let ci=saturate(abs(dot(r.d,s.axes[2])));
                let ctRaw=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
                var R=vec3f(dielectric(ci,eta,ctRaw));
                if(m.film.x>0.) {R=reflectance(hit.id,ci);}
                R*=saturate(m.surface.z);
                let ct=max(ctRaw,.1);
                let T=exp(-m.medium.xyz*(m.media.w/ct));
                let denom=max(vec3f(1.)-(R*R)*(T*T),vec3f(1.e-6));
                let oneM=vec3f(1.)-R;
                var rSlab=R+(oneM*oneM*R)*(T*T)/denom;
                let tSlab=(oneM*oneM)*T/denom;
                let refl=reflect(r.d,s.axes[2]);
                let skipPhoton=receiver && cam.reuse.z>0.;
                if(inside==none && !skipPhoton && depth+1u<maxDepth && depth<4u && peak(rSlab)>1.e-7) {
                    let light=glint(Ray(surfOffset(s,s.geometric),refl),time,n,depth,bounce,width,spread);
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
                    let cs=((u32(m.offset.w)&512u)!=0u) || (cam.quality.z>0. && cam.history.y==0. && cam.limits.x>0. && cam.reuse.z==0. && cam.quality.y>=4. && m.optic.z==0.);
                    if(cs && pdf>0.) {lastDist+=hit.t;}
                    else {if(!cs) {caustic=true;} pdf=0.;lastDist=0.;}
                    if(thinCross<16u) {thinCross++;maxDepth++;}
                } else {
                    weight*=(rSlab/rr)*rt;
                    d=refl;
                    mask=bounce;
                    lastGloss=vec3f(1);
                    if(cam.reuse.z>0.) {caustic=caustic || receiver;} else {receiver=false;}
                    pdf=0.;lastDist=0.;
                }
                r=Ray(surfOffset(s,select(s.geometric,-s.geometric,transmit)),d);
                continue;
            }
            var ior=m.medium.w;
            let spectral=m.optic.z>0. && lambda==0.;
            let band=(n.sample+hash32(n.seed+31u)%3u)%3u;
            if(m.optic.z>0.) {
                if(spectral) {
                    let u=number(hash32(n.seed+47u*(n.sample/3u)));
                    lambda=select(select(.425+.085*u,.510+.090*u,band==1u),.600+.070*u,band==0u);
                }
                ior+=m.optic.z*(1./sq(lambda)-1./sq(.5876));
            }
            let eta=mediumEta(&media,hit.id,ior,s.front,lambda);
            let trRough=select(0.,m.lamp.y,m.finish.w==0.);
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
                    let light=glint(Ray(q,d),time,n,depth,bounce,width,spread);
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
                if(!tir) {receiver=false;}
                mask=bounce;
                lastGloss=vec3f(1);
            }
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
        let finalMis=depth>0u && depth+1u==maxDepth && hasDirect && (l.ps+l.pc)>0. && probeW<1. && !hasFire;
        let last=depth+1u==maxDepth && !finalMis;
        let primarySplit=split && depth==0u && sample.id!=paneImage;
        var sun=Split();
        if(hasDirect) {sun=direct(s,l,n,key,time,last,p,hit.t);}
        if(hasFire) {
            let th=thermal(s,l,-r.d,n,key,time,last);
            sun.total+=th.total;
            sun.diff+=th.diff;
        }
        sample.light+=weight*(1.-water)*(sun.total+cached);
        if(primarySplit) {sample.diff+=weight*(1.-water)*(sun.diff+cached);}
        if(last) {break;}
        if(hasDetail && water>0.) {
            let chance=min(.95,max(water,.56*s.water));
            if(residual<chance) {
                weight*=water/chance;
                r=Ray(surfOffset(s,s.geometric),reflect(r.d,waterN));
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
    }
    }
    if(split) {
        let d=sample.diff+(sample.light-sumAfter0)*diffPart;
        sample.diff=clamp(d,vec3f(0),max(sample.light,vec3f(0)));
    }
    return sample;
}
fn moment(v:vec3f)->vec4f {return vec4f(v,dot(v,v)/3.);}
fn limit(v:vec3f,knee:f32)->vec4f {
    if(peak(v)>knee) {
        let f=knee/peak(v);
        return moment(v*(f*(2.-f)))-moment(v);
    }
    return vec4f(0);
}
// Same independent coverage test as budget() in integrate.c. Keep the
// decision on the device, before the first jittered ray of the first batch.
fn budget(p:vec2u)->u32 {
    let count=u32(cam.quality.x);
    let cap=u32(cam.limits.z);
    if(cap==0u || cap>=count) {return count;}
    if(hasGlass || hasPane) {
        for(var i=0u;i<cam.pilots;i++) {
            let t=select(.125+.75*f32(i),.5,cam.pilots==1u);
            let h=intersect(pinhole(lens(t),p),t,1u,far);
            if(h.id!=none && objects[h.id].medium.w>1.) {return count;}
        }
    }
    return cap;
}
@compute @workgroup_size(8,8)
fn trace(@builtin(workgroup_id) block:vec3u,@builtin(local_invocation_index) lane:u32) {
    // Keep groups of eight lanes within 4 x 2 regions, even along
    // silhouettes, without changing tile addresses or sample streams.
    let x=(lane&3u)|((lane>>1u)&4u);
    let y=((lane>>2u)&1u)|((lane>>3u)&6u);
    let id=block.xy*8u+vec2u(x,y);
    if(id.x>=cam.size.x || id.y>=cam.rows) {return;}
    let p=vec2u(id.x,id.y+cam.origin);
    let i=id.y*cam.size.x+id.x;
    let seed=hash32(p.y*cam.size.x+p.x+u32(cam.history.x)*0x9e3779b9u);
    let split=cam.quality.z>0.;
    let strip=cam.size.x*cam.rows;
    let moff=select(strip,2u*strip,split);
    var pixel:Pixel;
    var gpix:Pixel;
    var mpix:Pixel;
    if(cam.first!=0u || cam.history.y>0.) {pixel=pixels[i];}
    else {
        pixel.samples=budget(p);
        if(hasStar && cam.stellar!=0u) {pixel.samples=limb(p,pixel.samples);}
    }
    if(split && cam.first!=0u) {gpix=pixels[i+strip];}
    if(hasMedia && cam.first!=0u) {mpix=pixels[i+moff];}
    let meter=hasStar && cam.stellar!=0u && cam.quality.z==0.;
    for(var j=cam.first;j<min(cam.end,pixel.samples);j++) {
        let n=Net(seed,j);
        let t=draw(n,select(2u,4u,cam.sky.w>0. || cam.shutter.x>0.));
        let s=path(lens(t),p,n,t,pixel.samples);
        if(j==0u || pixel.id==paneImage) {
            pixel.normalZ=s.normalZ;
            pixel.tintRough=s.tintRough;
            pixel.id=s.id;
            pixel.second=s.second;
        } else if(s.id!=paneImage && s.id!=pixel.id) {
            pixel.id=none-1u;
            pixel.tintRough=vec4f(1,1,1,pixel.tintRough.w);
        } else if(cam.quality.z>0. && cam.history.y==0. && s.id!=paneImage) {
            // Online mean over the footprint, persistent across batches.
            // As on the host, reflected pane rays hold the current mean.
            let inv=1./f32(j+1u);
            pixel.normalZ+=(s.normalZ-pixel.normalZ)*inv;
            pixel.tintRough+=(s.tintRough-pixel.tintRough)*inv;
            if(s.second>0.) {
                pixel.second=select(pixel.second+(s.second-pixel.second)*inv,s.second,pixel.second<=0.);
            }
        }
        if(cam.limits.x>0. && peak(s.light)>pixel.third) {
            var v=s.light;
            var vd=s.diff;
            if(peak(v)>peak(pixel.worst.xyz)) {
                let tmp=pixel.worst.xyz;
                pixel.worst=vec4f(v,pixel.worst.w);
                v=tmp;
                if(split) {let td=gpix.worst.xyz;gpix.worst=vec4f(vd,0.);vd=td;}
            }
            if(peak(v)>peak(pixel.next.xyz)) {
                let tmp=pixel.next.xyz;
                pixel.next=vec4f(v,pixel.next.w);
                v=tmp;
                if(split) {let td=gpix.next.xyz;gpix.next=vec4f(vd,0.);vd=td;}
            }
            pixel.third=peak(v);
        }
        if(hasMedia) {
            mpix.total+=vec4f(finiteVec(s.vol),0.);
            mpix.normalZ+=vec4f(finiteVec(s.sky),0.);
            mpix.tintRough+=vec4f(finiteVec(s.trans),0.);
        }
        if(meter) {pixel.total+=vec4f(s.light,s.meter);}
        else if(split) {pixel.total+=moment(s.diff);gpix.total+=moment(s.light-s.diff);}
        else {pixel.total+=moment(s.light);}
        if(cam.tuning.z>0. && pixel.tintRough.w>=0. &&
           (cam.history.y==0. || cam.shutter.w==0. || f32(pixel.samples)<cam.shutter.w)) {
            let count=f32(j+1u);
            let d=luma(s.light)-pixel.worst.w;
            pixel.worst.w+=d/count;
            pixel.next.w+=d*(luma(s.light)-pixel.worst.w);
            let tol=cam.tuning.z*max(.004,pixel.worst.w);
            if(count>=cam.limits.w && j%4u==3u && pixel.next.w<=f32(j)*count*tol*tol) {
                pixel.samples=j+1u;
            }
        }
    }
    if(cam.end==cam.count) {
        if(cam.limits.x>0. && pixel.samples>=4u) {
            let knee=max(cam.limits.x,4.*pixel.third);
            if(split) {
                for(var k=0u;k<2u;k++) {
                    let v=select(pixel.worst.xyz,pixel.next.xyz,k==1u);
                    if(peak(v)>knee) {
                        let f=knee/peak(v);
                        let sc=f*(2.-f);
                        let vd=select(gpix.worst.xyz,gpix.next.xyz,k==1u);
                        let vg=v-vd;
                        pixel.total+=moment(vd*sc)-moment(vd);
                        gpix.total+=moment(vg*sc)-moment(vg);
                    }
                }
            } else {
                let adjustment=limit(pixel.worst.xyz,knee)+limit(pixel.next.xyz,knee);
                pixel.total+=select(adjustment,vec4f(adjustment.xyz,0.),meter);
            }
        }
        let count=f32(pixel.samples);
        let denom=max(1.,count-1.);
        // Vulkan OpFDiv allows 2.5 ULP (e.g. x * rcp(count) -> 0.99999994 for 24/24).
        let v=select(pixel.total/count,vec4f(1.),pixel.total==vec4f(count));
        let variance=max(0.,v.w-dot(v.xyz,v.xyz)/3.)/denom;
        pixel.total=cam.quality.w*vec4f(v.xyz,select(cam.quality.w*variance,v.w,meter));
        if(split) {
            let gv=select(gpix.total/count,vec4f(1.),gpix.total==vec4f(count));
            let gvar=max(0.,gv.w-dot(gv.xyz,gv.xyz)/3.)/denom;
            gpix.total=cam.quality.w*vec4f(gv.xyz,cam.quality.w*gvar);
        }
        if(hasMedia) {
            let scale=cam.quality.w/count;
            mpix.total=vec4f(mpix.total.xyz*scale,0.);
            mpix.normalZ=vec4f(mpix.normalZ.xyz*scale,0.);
            mpix.tintRough=vec4f(saturate(mpix.tintRough.xyz/count),0.);
        }
    }
    pixels[i]=pixel;
    if(split) {pixels[i+strip]=gpix;}
    if(hasMedia) {pixels[i+moff]=mpix;}
}
