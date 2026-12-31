// Closed finite panes are delta boundaries, not diffuse bounces. Split
// proven terminal reflections. Sample the remaining front, ghost, pass or
// internally reflected tail by the peak of each RGB throughput.
const paneImage=none-2u;
fn onFace(m:Object,p:vec3f)->bool {
    let q=p-m.offset.xyz;
    return abs(dot(q,m.nx.xyz))<.5 && abs(dot(q,m.ny.xyz))<.5;
}
fn clearShare(m:Object,p:vec3f,ci:f32,width:f32)->f32 {
    var amount=m.lamp.x;
    if(hasMaps && m.maps.z!=0.) {
        let q=p-m.offset.xyz;
        let uv=.5+vec2f(m.cone.w*dot(q,m.nx.xyz),-dot(q,m.ny.xyz));
        let size=width/max(.054,ci);
        let area=UV(uv,vec2f(size*length(m.nx.xyz),0),vec2f(0,size*length(m.ny.xyz)));
        amount*=textureMap(m.maps.z,false,area).x;
    }
    return exp(-amount/max(1.e-5,ci));
}
fn plate(id:u32,ci:f32)->vec3f {
    let m=objects[id];
    let ct=transmitted(ci,m.medium.w);
    var rho=vec3f(dielectric(ci,1./m.medium.w,ct));
    if(m.film.x>0.) {rho=reflectance(id,ci);}
    let beer=exp(-m.medium.xyz*(m.cone.x/max(1.e-6,ct)));
    return beer*(1.-rho)*(1.-rho)/max(vec3f(1.e-8),1.-rho*rho*beer*beer);
}
fn visibility(r:Ray,dist:f32,time:f32)->vec3f {
    return visibilityFrom(r,dist,time,0.,0u);
}
struct VisHit { tau:vec3f, skipped:bool, t:f32 }
fn visibilityFrom(r:Ray,dist:f32,time:f32,first:f32,skip:u32)->vec3f {
    return visibilitySkipped(r,dist,time,first,skip,none).tau;
}
fn lastStretch(media:ptr<function,MediumStack>,p:vec3f,d:vec3f,t0:f32,t1:f32,time:f32,step:u32,seed:u32)->vec3f {
    if(hasMedium) {return medLastStretch(media,p,d,t0,t1,time,step,seed);}
    if(hasGlass && t1<0.9e5) {
        let top=mediumTop(media);
        if(top!=none) {
            let seg=max(0.,t1-t0);
            let sa=objects[top].medium.xyz;
            if(seg>0. && peak(sa)>0.) {return exp(-sa*seg);}
        }
    }
    return vec3f(1.);
}
// Mirrors pt_clear_shadow() in world.h; hasDispersion excludes mixed dispersive scenes.
fn autoClearShadow()->bool {
    return hasGlass && !hasDispersion && cam.quality.z>0. && cam.history.y==0. &&
           cam.limits.x>0. && cam.reuse.z==0. && cam.quality.y>=4.;
}
// Replay with the hit lamp's ignore group, including at stack initialization.
const shadowGroupOnly=0u;
const shadowBlock=1u;
const shadowExit=2u;
const shadowEnter=3u;
struct ShadowHits { steps:u32, n:u32, phaseBox:u32, ray:Ray, crossings:array<vec2u,32>, }
fn shadowReset(hits:ptr<function,ShadowHits>,ray:Ray,phaseBox:u32) {
    (*hits).steps=0u;(*hits).n=0u;(*hits).phaseBox=phaseBox;(*hits).ray=ray;
}
fn shadowGroup(m:Object)->u32 {return (u32(m.offset.w)>>1u)&255u;}
fn explicitFilter(m:Object)->bool {
    return m.finish.w==0. && (u32(m.offset.w)&512u)!=0u && m.lamp.w>0.;
}
fn shadowCross(hits:ptr<function,ShadowHits>,id:u32,kind:u32,t:f32) {
    if((*hits).n>=32u) {return;}
    (*hits).crossings[(*hits).n]=vec2u((id<<2u)|kind,bitcast<u32>(t));
    (*hits).n++;
}
fn shadowOverflow(hits:ptr<function,ShadowHits>,time:f32,skip:u32,lamp:ptr<function,u32>)->bool {
    // Visibility needs one final traversal to establish a clear path.
    if((*hits).steps>=32u) {return true;}
    if((*hits).n==0u) {return false;}
    // Surface rays start in null boxes only. A refractive phase proposal
    // also carries the within object, just as in visibilityMed.
    let r=(*hits).ray;
    var st=MediumStack();
    if(hasMedTlas) {st=medInitNull(r.o,2u,time,skip);}
    if((*hits).phaseBox!=0u) {
        let box=(*hits).phaseBox-1u;
        if(!(hasMedTlas && medIsNull(box))) {mediumPush(&st,box);}
    }
    var count=0u;
    for(var i=0u;i<(*hits).n;i++) {
        let entry=(*hits).crossings[i];
        let id=entry.x>>2u;
        let kind=entry.x&3u;
        let m=objects[id];
        if(skip!=0u && skip==shadowGroup(m)) {
            if(*lamp!=noLampProposal) {*lamp=coveredLamp;}
            continue;
        }
        if(kind==shadowBlock) {return true;}
        if(kind==shadowGroupOnly) {continue;}
        let front=kind==shadowEnter;
        if(hasMedTlas && medIsNull(id)) {
            let t=bitcast<f32>(entry.y);
            let eps=max(1./524288.,t/262144.);
            medCrossNullShadow(id,front,r.o,r.d,max(0.,t-eps),t+eps,time,skip,&st);
        } else if(!explicitFilter(m)) {
            if(!front && mediumTop(&st)==id) {mediumRemove(&st,id);}
        } else if(m.media.w>0.) {count++;}
        else {
            let prio=objPrio(id);
            if(!mediumFalseBoundary(&st,id,prio,front) && abs(mediumEta(&st,id,prio,m.medium.w,front,0.)-1.)>=1.e-4) {count++;}
            mediumStep(&st,id,front);
        }
        if(count>8u) {return true;}
    }
    return false;
}

// skipped marks ignored casters or a solid filter on a surface-to-lamp sample.
fn visibilitySkipped(r:Ray,dist:f32,time:f32,first:f32,skip:u32,star:u32)->VisHit {
    return visibilityMed(r,dist,time,first,skip,star,0u,0u,false);
}
fn visibilityMed(r:Ray,dist:f32,time:f32,first:f32,skip:u32,star:u32,within:u32,seed:u32,lamp:bool)->VisHit {
    let toStar=hasStar && star!=none;
    let end=select(dist*(1.-1./262144.),far,toStar);
    var start=first;var trans=vec3f(1);var skipped=false;
    var media=MediumStack();var segStart=first;var transHits=0u;
    if(hasMedium) {
        // Keep the enclosing null boxes below the refractive scatterer.
        if(hasMedTlas) {media=medInitNull(r.o+start*r.d,2u,time,skip);}
        if(within>0u) {mediumPush(&media,within-1u);}
    }
    // A casing, transparent pane, TLAS null medium, or target star requires the nearest hit.
    let clearShadow=autoClearShadow();
    let mask=select(2u,nearestShadow,toStar || skip!=0u || clearShadow || (hasPane && cam.panes!=0u) || hasMedTlas);
    var done=false;var doneT=end;var doneK=0u;
    for(var k=0u;k<32u;k++) {
        var h=traverse(r,time,mask,start,end);
        if(h.id==none) {
            if(toStar) {return VisHit();}
            done=true;doneT=end;doneK=k;break;
        }
        if(hasMedTlas && medIsNull(h.id)) {
            h=medNullShadowSolid(r.o,r.d,start,end,time,skip,h);
        }
        if(toStar && h.id==star) {done=true;doneT=h.t;doneK=k;break;}
        let m=objects[h.id];
        if(skip!=0u && m.finish.w==0. && ((u32(m.offset.w)>>1u)&255u)==skip) {
            // Step through this source's own casing only.
            skipped=true;
        } else if(hasPane && m.finish.w==-6.) {
            skipped=skipped || lamp;
            let b=pose(h.id,time).axis;
            let ci=saturate(abs(dot(r.d,unit(cross(b[0],b[1])))));
            trans*=sqrt(plate(h.id,ci));
        } else if(hasPane && m.finish.w==-4.) {
            let ci=-dot(r.d,m.z.xyz);
            if(ci>0.) {
                trans*=plate(h.id,ci);
                if(m.lamp.x>0.) {trans*=clearShare(m,r.o+h.t*r.d,ci,0.);}
            }
        } else if(hasMedTlas && medIsNull(h.id)) {
            let front=medNullFront(h,r.d,time);
            let cur=mediumTop(&media);
            let segObj=select(select(none,h.id,!front),cur,cur!=none);
            if(segObj!=none) {trans*=medShadowSegTau(segObj,r.o,r.d,segStart,h.t,time,k,seed);}
            let eps=max(1./524288.,h.t/262144.);
            medCrossNullShadow(h.id,front,r.o,r.d,max(start,h.t-eps),min(end,h.t+eps),time,skip,&media);
            segStart=h.t;
            if(peak(trans)<=0.) {return VisHit();}
        } else if(hasGlass && m.finish.w==0. && (u32(m.offset.w)&512u)!=0u && isDielectric(m,objPrio(h.id)) && m.lamp.w>0.) {
            skipped=skipped || (lamp && m.media.w<=0.);
            if(m.media.w>0.) {
                transHits+=1u;
                if(transHits>8u) {return VisHit();}
                let f0=sq((m.medium.w-1.)/(m.medium.w+1.));
                var R=vec3f(f0);
                if(m.film.x>0.) {R=reflectance(h.id,1.);}
                R*=saturate(m.surface.z);
                let T=exp(-m.medium.xyz*m.media.w);
                let omR=vec3f(1.)-R;
                trans*=((omR*omR)*T/max(vec3f(1.)-(R*R)*(T*T),vec3f(1.e-6)))*m.lamp.w;
            } else {
                var sfn:vec3f;var sfg:vec3f;
                if(hasSpheres && isSphereHit(h.id)) {
                    var sp=r.o+r.d*h.t;
                    sfn=sphereOutNormal(h.index,time,-r.d,&sp);sfg=sfn;
                } else {
                    let sf=face(h,time);sfn=sf.normal;sfg=sf.g;
                }
                let front=dot(sfn,r.d)<=0.;
                let hitPrio=objPrio(h.id);
                let cur=mediumTop(&media);
                let falseB=mediumFalseBoundary(&media,h.id,hitPrio,front);
                var eta=1.;
                if(!falseB) {eta=mediumEta(&media,h.id,hitPrio,m.medium.w,front,0.);}
                if(abs(eta-1.)>=1.e-4) {
                    transHits+=1u;
                    if(transHits>8u) {return VisHit();}
                    let f0=sq((eta-1.)/(eta+1.));
                    let omc=1.-saturate(abs(dot(r.d,sfg)));
                    let F=min(f0+(1.-f0)*sq(sq(omc))*omc,.92);
                    trans*=1.-F;
                }
                if(hasMedium) {
                    let segObj=select(select(none,h.id,!front),cur,cur!=none);
                    if(segObj!=none) {trans*=medShadowSegTau(segObj,r.o,r.d,segStart,h.t,time,k,seed);}
                    else if(hasMedAnalytic) {trans*=medAnalyticNullTau(r.o,r.d,segStart,h.t,time,k,seed);}
                } else {
                    let seg=max(0.,h.t-segStart);
                    if(seg>0.) {
                        if(cur!=none) {
                            let sa=objects[cur].medium.xyz;
                            if(peak(sa)>0.) {trans*=exp(-sa*seg);}
                        } else if(!front && peak(m.medium.xyz)>0.) {
                            trans*=exp(-m.medium.xyz*seg);
                        }
                    }
                }
                if(front) {
                    mediumPush(&media,h.id);
                } else {
                    mediumRemove(&media,h.id);
                    if(!falseB) {
                        trans*=m.lamp.w;
                        let hasHm=hasMedium && medOfObj(h.id)!=0u;
                        if(!hasHm && peak(m.medium.xyz)<=0.) {trans*=m.base.xyz;}
                    }
                }
                segStart=h.t;
                if(peak(trans)<=0.) {return VisHit();}
            }
        } else if(clearShadow && m.medium.w>1. && m.optic.z==0.) {
            skipped=skipped || (lamp && m.media.w<=0.);
            let f0=sq((m.medium.w-1.)/(m.medium.w+1.));
            if(m.finish.w==0. && m.media.w>0.) {
                if(m.lamp.w<=0.) {return VisHit();}
                var R=vec3f(f0);
                if(m.film.x>0.) {R=reflectance(h.id,1.);}
                R*=saturate(m.surface.z);
                let T=exp(-m.medium.xyz*m.media.w);
                let omR=vec3f(1.)-R;
                trans*=((omR*omR)*T/max(vec3f(1.)-(R*R)*(T*T),vec3f(1.e-6)))*m.lamp.w;
            } else {
                trans*=1.-f0;
                var cfn:vec3f;
                if(hasSpheres && isSphereHit(h.id)) {
                    var sp=r.o+r.d*h.t;
                    cfn=sphereOutNormal(h.index,time,-r.d,&sp);
                } else {
                    cfn=face(h,time).normal;
                }
                if(!(dot(cfn,r.d)<=0.)) {
                    if(hasMedium && medOfObj(h.id)!=0u) {trans*=medShadowSegTau(h.id,r.o,r.d,start,h.t,time,k,seed);}
                    else if(peak(m.medium.xyz)>0.) {trans*=exp(-m.medium.xyz*max(0.,h.t-start));}
                    else {trans*=m.base.xyz;}
                    if(hasMedium && mediumTop(&media)==h.id) {mediumRemove(&media,h.id);segStart=h.t;}
                }
            }
        } else if(hasMatExt && m.finish.w==0. && m.medium.w<=1.) {
            let sh=meSheer(h.id);
            if(sh==0u) {break;}
            let td=meSheerHit(h,sh,r.d,time).w;
            if(td<=0.) {return VisHit();}
            trans*=td;
            if(peak(trans)<1.e-6) {return VisHit();}
        } else {break;}
        start=h.t+max(1./524288.,h.t/262144.);
        if(start>=end) {
            if(toStar) {return VisHit();}
            done=true;doneT=end;doneK=k;break;
        }
    }
    if(done) {return VisHit(trans*lastStretch(&media,r.o,r.d,segStart,doneT,time,doneK,seed),skipped,doneT);}
    return VisHit();
}
fn dust(p:vec3f,n:vec3f,thick:f32,time:f32,u:vec2f)->vec3f {
    var sum=vec3f(0);
    for(var j=0u;j<cam.lights;j++) {
        let id=objects[j].light;
        let m=objects[id];
        if(m.lamp.x<=0. || m.finish.w==4. || m.finish.w==6.) {continue;}
        let isPoint=m.finish.w==8.;
        var at=m.offset.xyz;
        if(!isPoint) {at+=(u.x-.5)*m.x.xyz+(u.y-.5)*m.y.xyz;}
        let start=select(offset(p-thick*n,-n),offset(p,n),dot(at-p,n)>0.);
        let delta=at-start;
        let d2=dot(delta,delta);
        if(d2<=1.e-12) {continue;}
        let dist=sqrt(d2);
        let d=delta/dist;
        var flux=vec3f(0);
        if(isPoint) {flux=pointFlux(m,-d,d2);}
        else {flux=emitted(id,at,-d)*min(tau,abs(dot(m.z.xyz,d))*m.nx.w/d2);}
        if(peak(flux)>0.) {sum+=visibilityFrom(Ray(start,d),dist,time,0.,lampIgnore(m))*flux*m.lamp.x;}
    }
    return sum*(.25/pi);
}
// W records that the segment ends at an emitter or the visible sky. A
// completely black terminal is distinct from a path needing continuation.
fn terminal(r:Ray,hit:Hit,time:f32,sky:bool,width:f32,lgScale:vec3f,trackLg:bool)->vec4f {
    if(hit.id==none) {
        if(!sky) {return vec4f(0);}
        return vec4f(escape(r.d,0.,none,lgScale,trackLg,false),1);
    }
    let m=objects[hit.id];
    if(hasMaps && m.finish.w==-3. && m.pbr.y!=0.) {
        if(studioBackface(m,-r.d)) {return vec4f(0,0,0,1);}
        let v=surface(hit,r,time,width,basis(r.d),false,false).emission*lampSpecScale(m);
        if(hasGroups && trackLg) {lgAdd(lightGroup(m),lgScale*v);}
        return vec4f(v,1);
    }
    if(m.finish.w==4. || !(m.finish.w>0. || (m.medium.w<=1. && m.pbr.y==0. && peak(m.emit.xyz)>0.))) {
        return vec4f(0);
    }
    let v=emitted(hit.id,r.o+r.d*hit.t,-r.d)*lampSpecScale(m);
    if(hasGroups && trackLg) {lgAdd(lightGroup(m),lgScale*v);}
    return vec4f(v,1);
}
fn paneLight(r:Ray,time:f32,pitch:f32,walked:f32)->vec4f {
    if(hasFire || (hasLocal && cam.mists!=0u) || (hasMedium && medHasNulls())) {return vec4f(0);}
    let hit=intersect(r,time,4u,far);
    if(hasLocal && hit.id!=none && cam.fog0.x>0.) {return vec4f(0);}
    let light=terminal(r,hit,time,true,pitch*(walked+hit.t),vec3f(0),false);
    let trans=attenuationWorld(r.o,r.d,hit.t,hash32(u32(time*16777216.)));
    return vec4f(light.xyz*trans,light.w);
}
fn ripple(m:Object,incident:vec3f,norm:vec3f,a:f32,b:f32)->vec3f {
    let k=sqrt(1.-.94*abs(m.optic.x));
    let slope=disk(b,-2.*log(a))*m.cone.z*select(vec2f(1./k,k),vec2f(k,1./k),m.optic.x<0.);
    let x=unit(m.x.xyz);
    var delta=slope.x*x+slope.y*cross(norm,x);
    delta*=min(1.,-.45*dot(incident,norm)/max(1.e-8,length(delta)));
    return reflect(incident,unit(norm+delta));
}
struct Segment { r:Ray, h:Hit, mask:u32, weight:vec3f, sum:vec3f, pdf:f32, vol:vec3f, steps:u32, }
fn panes(start:Segment,time:f32,n:Net,depth:u32,pitch:f32,share:vec3f,exterior:bool,fogDist:f32,fogOp:f32)->Segment {
    var walked=0.;var s=start;
    for(var i=0u;i<32u;i++) {
        if(hasLocal && exterior && cam.mists!=0u && (depth==0u || (depth==1u && s.pdf==0.))) {
            let column=mist(s.r,s.h.t,time,n,i,fogDist+walked,fogOp);
            let add=s.weight*column.light;
            s.sum+=add;
            if(hasMedia && depth==0u && s.mask==1u) {s.vol+=add;}
            s.weight*=column.trans;
        }
        if(s.h.id==none) {break;}
        let m=objects[s.h.id];
        if(m.finish.w!=-4.) {break;}
        s.steps++;
        let k=512u+(depth*32u+i)*6u;
        let d=s.r.d;let p=s.r.o+s.h.t*d;
        let entry=dot(d,m.z.xyz)<0.;
        let norm=select(-m.z.xyz,m.z.xyz,entry);
        let ci=saturate(-dot(norm,d));let inv=1./m.medium.w;
        let eta=select(m.medium.w,inv,entry);
        let ct=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
        var rho=vec3f(dielectric(ci,eta,ct));
        if(m.film.x!=0. && ct>0.) {rho=reflectance(s.h.id,select(ct,ci,entry));}
        var mirror=reflect(d,norm);let through=eta*d+(eta*ci-ct)*norm;
        walked+=s.h.t*select(inv,1.,entry);
        if(entry && m.lamp.x>0.) {
            let clean=clearShare(m,p,ci,walked*pitch);
            if(depth==0u && clean<1.) {
                let v=dust(p,norm,m.cone.x,time,vec2f(draw(n,k+1u),draw(n,k+2u)));
                s.sum+=s.weight*(1.-clean)*saturate(m.base.xyz)*v;
            }
            s.weight*=clean;
        }
        if(!entry) {s.weight*=exp(-m.medium.xyz*s.h.t);}
        let choose=draw(n,k);let leg=m.cone.x/max(1.e-6,ct);
        let rear=p+leg*through;let back=rear+leg*reflect(through,norm);
        var outside=false;
        if(entry && m.cone.y>0. && onFace(m,rear) && onFace(m,back)) {
            if(m.cone.z>0.) {mirror=ripple(m,d,norm,draw(n,k+3u),draw(n,k+4u));}
            let beer=exp(-m.medium.xyz*leg);
            var front=rho;let transmit=(1.-rho)*(1.-rho)*beer;
            var ghost=transmit*rho*beer;let tail=(1.-rho)*rho*rho*beer*beer;
            if(depth==0u) {
                for(var j=0u;j<2u;j++) {
                    let light=paneLight(Ray(offset(select(p,back,j==1u),norm),mirror),
                                          time,pitch,walked+select(0.,2.*leg*inv,j==1u));
                    if(light.w!=0.) {
                        s.sum+=s.weight*select(front,ghost,j==1u)*light.xyz;
                        if(j==1u) {ghost=vec3f(0);} else {front=vec3f(0);}
                    }
                }
            }
            let a=peak(front);
            let b=peak(ghost);
            let c=peak(transmit);
            let t=peak(tail);
            let total=a+b+c+t;let pick=choose*total;
            if(pick<a+b) {
                let second=pick>=a;
                s.weight*=select(front,ghost,second)*(total/max(1.e-20,select(a,b,second)));
                s.r=Ray(offset(select(p,back,second),norm),mirror);
                if(second) {walked+=2.*leg*inv;}
                s.mask=4u;s.pdf=0.;
                outside=true;
            } else if(pick<a+b+c || t==0.) {
                s.steps++; // The shortcut skips the rear face.
                s.weight*=transmit*(total/max(c,1.e-20));
                s.r.o=offset(rear,-norm);
                walked+=leg*inv;
                outside=true;
            } else {
                s.weight*=tail*(total/t);
                s.r=Ray(offset(back,-norm),through);
                walked+=2.*leg*inv;
            }
        } else {
            let chance=saturate(luma(rho));
            let turn=ct<=0. || choose<chance;
            s.weight*=select((1.-rho)/max(1.-chance,1.e-8),rho/max(chance,1.e-8),turn);
            s.r=Ray(offset(p,select(-norm,norm,turn)),unit(select(through,mirror,turn)));
            if(turn) {s.mask=4u;}
            s.pdf=0.;
            outside=turn==entry;
        }
        s.h=intersect(s.r,time,s.mask,far);
        if(hasFire) {
            let v=flame(s.r,s.h.t,time,draw(n,k+5u),select(vec3f(1),share,s.pdf>0.));
            let add=s.weight*v.xyz;
            s.sum+=add;
            if(hasMedia && depth==0u && s.mask==1u) {s.vol+=add;}
            s.weight*=v.w;
        }
        if(hasAir && exterior && outside) {
            s.weight*=attenuationWorld(s.r.o,s.r.d,s.h.t,hash32(n.seed+k+n.sample*53u));
        }
    }
    if(s.h.id!=none) {
        if(objects[s.h.id].finish.w==-4.) {
            s.weight=vec3f(0);
            s.h.id=none;
            return s;
        }
        s.r.o-=walked*s.r.d;s.h.t+=walked;
    }
    return s;
}

// As in pt_glint, use the next bounce's sample keys for a cover. If the
// continuation does not terminate on light, discard the probe entirely.
fn glint(r:Ray,time:f32,n:Net,depth:u32,mask:u32,width:f32,pitch:f32,lgScale:vec3f)->vec4f {
    if(hasFire || (hasLocal && cam.mists!=0u) || (hasMedium && medHasNulls())) {return vec4f(0);}
    let hit=intersect(r,time,mask,far);
    let sky=cam.shutter.z>0.;
    var s=Segment(r,hit,mask,vec3f(1),vec3f(0),0.,vec3f(0),0u);
    if(hasPane && depth==0u && sky && cam.panes!=0u && hit.id!=none && objects[hit.id].finish.w==-4.) {
        s=panes(s,time,n,1u,pitch,vec3f(1),true,0.,0.);
    }
    if(hasLocal && s.h.id!=none && cam.fog0.x>0.) {return vec4f(0);}
    let trans=attenuationWorld(r.o,r.d,hit.t,hash32(n.seed+n.sample*53u+(depth+1u)*12u));
    let light=terminal(s.r,s.h,time,sky,width+pitch*s.h.t,lgScale*s.weight*trans,true);
    return vec4f(light.xyz*s.weight*trans,light.w);
}
