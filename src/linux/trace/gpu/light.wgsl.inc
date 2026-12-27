struct Light { d:vec3f, length:f32, power:vec3f, pdf:f32, delta:bool, star:u32, skip:u32, specularScale:f32, }
fn balance(a:f32,b:f32)->f32 {return 1./(1.+sq(b/max(1.e-30,a)));}
fn cell(i:u32)->vec4f {return bitcast<vec4f>(texelAt(cam.skyOffset+i));}
fn skyCell(i:u32,dir:vec3f)->Light {
    let v=cell(i);
    let a=pi/f32(cam.skySize.y);
    let b=(f32(i/cam.skySize.x)+.5)*a;
    let area=(2.*tau/f32(cam.skySize.x))*sin(b)*sin(.5*a);
    return Light(dir,far,v.xyz*cam.env.y,cam.envP*(cell(i+1u).w-v.w)/area,false,none,0u,1.);
}
fn escapeDirect(d:vec3f,pdf:f32)->vec3f {
    var sky=vec3f(0);
    if(cam.envP>0.) {
        let u=fract(.5+(cam.env.z-atan2(d.x,d.z))/tau);
        let v=acos(clamp(d.y,-1.,1.))/pi;
        let q=min(cam.skySize-1u,vec2u(vec2f(u,v)*vec2f(cam.skySize)));
        let light=skyCell(q.y*cam.skySize.x+q.x,d);
        sky+=light.power*select(1.,balance(pdf,light.pdf),pdf>0.);
    }
    for(var j=0u;j<cam.lights;j++) {
        let o=objects[objects[j].light];
        let k=o.cone.x;
        if(o.finish.w==6. && k<1. && -dot(d,o.z.xyz)>=k) {
            let p=(1.-cam.envP)*o.ny.w/(tau*(1.-k));
            sky+=o.emit.xyz*(select(1.,balance(pdf,p),pdf>0.)/(pi*(1.-k)*(1.+k)));
        }
    }
    return sky;
}
fn escape(d:vec3f,pdf:f32,back:u32)->vec3f {
    var sky=cam.sky.xyz+cam.dome.xyz*pow(saturate(d.y),cam.dome.w);
    if(back!=none) {sky=aux[back].xyz;}
    else if(cam.envP>0.) {
        let u=fract(.5+(cam.env.z-atan2(d.x,d.z))/tau);
        let v=acos(clamp(d.y,-1.,1.))/pi;
        let q=min(cam.skySize-1u,vec2u(vec2f(u,v)*vec2f(cam.skySize)));
        let light=skyCell(q.y*cam.skySize.x+q.x,d);
        sky+=light.power*select(1.,balance(pdf,light.pdf),pdf>0.);
    }
    for(var j=0u;j<cam.lights;j++) {
        let o=objects[objects[j].light];
        let k=o.cone.x;
        if(o.finish.w==6. && k<1. && -dot(d,o.z.xyz)>=k) {
            let p=(1.-cam.envP)*o.ny.w/(tau*(1.-k));
            sky+=o.emit.xyz*(select(1.,balance(pdf,p),pdf>0.)/(pi*(1.-k)*(1.+k)));
        }
    }
    return sky;
}
fn studioBackface(m:Object,outgoing:vec3f)->bool {
    return (m.finish.w==2. || m.finish.w==-3.) && m.cone.x>0. && dot(m.z.xyz,outgoing)<=0.;
}
fn lampSpecScale(m:Object)->f32 {
    let k=m.finish.w;
    return select(1.,m.lamp.w,k==1. || k==2. || k==3. || k==7. || k==8. || k==-3.);
}
fn lampDiffScale(m:Object)->f32 {
    return select(1.,0.,m.finish.w==-3. && m.cone.y>0.);
}
fn lampHiddenField(m:Object)->bool {
    let k=m.finish.w;
    return (k==5. && m.lamp.w==2.) || ((k==2. || k==7.) && m.lamp.w==0.);
}
fn lampIgnore(m:Object)->u32 {
    let k=m.finish.w;
    if(k==1. || k==2. || k==3. || k==7. || k==8.) {return u32(m.cone.w);}
    return 0u;
}
fn panelPdf(id:u32,d:vec3f,dist:f32)->f32 {
    let m=objects[id];
    if(studioBackface(m,-d)) {return 0.;}
    return (1.-cam.envP)*m.ny.w*sq(dist)/max(1.e-15,abs(dot(d,m.z.xyz))*m.nx.w);
}
fn pointFlux(m:Object,outgoing:vec3f,d2:f32)->vec3f {
    var cone=1.;
    if(m.cone.y>=0.) {cone=smoothstep(m.cone.y,m.cone.x,dot(outgoing,m.z.xyz));}
    if(hasMaps && m.lamp.y>0.) {
        // Match IesProfile.to_map: theta from nadir (+z) in [0,pi] -> v, phi = atan2(y,x) -> u.
        let v=acos(clamp(dot(outgoing,m.z.xyz),-1.,1.))/pi;
        let lx=dot(outgoing,m.x.xyz);let ly=dot(outgoing,m.y.xyz);
        var u=0.;
        if(lx*lx+ly*ly>1.e-12) {
            let phi=atan2(ly,lx);
            u=phi/tau+select(0.,1.,phi<0.);
        }
        let index=u32(m.lamp.y);
        let info=texelAt(2u*((index&4095u)-1u));
        cone*=max(0.,bilinear(info.z,info.xy,vec2f(u,v),index>>12u).x);
    }
    return m.emit.xyz*(cone/(m.cone.z+d2));
}
fn emitted(id:u32,p:vec3f,dir:vec3f)->vec3f {
    let m=objects[id];
    if(studioBackface(m,dir)) {return vec3f(0);}
    if(hasStar && m.finish.w==4.) {return continuum(m,unit(p-m.offset.xyz),dir);}
    if(m.finish.w==3. || m.finish.w==7.) {
        let q=p-m.offset.xyz;
        return m.emit.xyz*sq(cos(pi*dot(m.nx.xyz,q))*cos(pi*dot(m.ny.xyz,q)));
    }
    if(m.finish.w==5.) {
        let z=dot(m.z.xyz,dir);
        if(z<=m.cone.y) {return vec3f(0);}
        var k=smoothstep(m.cone.y,m.cone.x,z);
        let x=dot(unit(m.x.xyz),dir)/z;let y=dot(unit(m.y.xyz),dir)/z;
        if(m.cone.z>0.) {let e=min(.012,m.cone.z*.1);k*=1.-smoothstep(m.cone.z-e,m.cone.z,abs(x));}
        if(m.cone.w>0.) {let e=min(.012,m.cone.w*.1);k*=1.-smoothstep(m.cone.w-e,m.cone.w,abs(y));}
        if(hasMaps && m.lamp.y!=0.) {
            let radius=sqrt(1.-sq(m.cone.y))/m.cone.y;
            let uv=.5+vec2f(x,-y)*(.5/radius);
            let index=u32(m.lamp.y);
            let info=texelAt(2u*((index&4095u)-1u));
            k*=bilinear(info.z,info.xy,uv,index>>12u).x;
        }
        return m.emit.xyz*k;
    }
    return m.emit.xyz;
}
fn propose(p:vec3f,a:f32,b:f32,u:f32,last:bool,pilot:bool)->Light {
    var low=0u;
    if(u<cam.envP || cam.envP==1.) {
        var end=cam.skySize.x*cam.skySize.y;
        while(low+1u<end) {
            let mid=(low+end)/2u;
            if(cell(mid).w<=a) {low=mid;} else {end=mid;}
        }
        let t=(a-cell(low).w)/max(1.e-20,cell(low+1u).w-cell(low).w);
        let phi=tau*(.5-(f32(low%cam.skySize.x)+t)/f32(cam.skySize.x))+cam.env.z;
        let k=pi/f32(cam.skySize.y);let y=f32(low/cam.skySize.x);
        let mu=mix(cos(k*y),cos(k*(y+1.)),b);
        let r=sqrt(saturate(1.-mu*mu));
        return skyCell(low,vec3f(r*sin(phi),mu,r*cos(phi)));
    }
    if(cam.lights==0u) {return Light();}
    var high=cam.lights-1u;
    let choice=(u-cam.envP)/(1.-cam.envP);
    while(low<high) {
        let mid=(low+high)/2u;
        if(objects[objects[mid].light].nz.w>choice) {high=mid;} else {low=mid+1u;}
    }
    let id=objects[low].light;
    let m=objects[id];
    if(hasStar && m.finish.w==4.) {
        let to=m.offset.xyz-p;
        var height=cap(m,to);
        if(last) {height=min(m.lamp.w,height);}
        let k=a*height;
        let d=basis(unit(to))*vec3f(disk(b,k*(2.-k)),1.-k);
        let along=dot(to,d);let lateral=to-along*d;
        let dist=along-sqrt(max(0.,sq(m.x.x)-dot(lateral,lateral)));
        let pdf=(1.-cam.envP)*m.ny.w/max(1.e-20,tau*height);
        return Light(d,dist,continuum(m,unit(p+dist*d-m.offset.xyz),-d),pdf,false,id,0u,1.);
    }
    if(m.finish.w==8.) {
        let to=m.offset.xyz-p;
        let d2=dot(to,to);
        let r=m.lamp.z;
        var d=vec3f(0);var dist=0.;var gain=1.;
        if(r>0.) {
            let r2=r*r;
            if(d2>r2) {
                let s2=saturate(r2/d2);
                let h=s2/(1.+sqrt(max(0.,1.-s2)));
                let k=a*h;
                d=basis(to*inverseSqrt(d2))*vec3f(disk(b,max(0.,k*(2.-k))),1.-k);
                let along=dot(to,d);let lateral=to-along*d;
                dist=max(0.,along-sqrt(max(0.,r2-dot(lateral,lateral))));
                gain=2./(2.-h);
            } else {
                let z=1.-2.*a;
                let delta=to+r*vec3f(disk(b,max(0.,1.-z*z)),z);
                let sd2=dot(delta,delta);
                if(sd2<=1.e-12) {return Light();}
                dist=sqrt(sd2);
                d=delta/dist;
            }
        } else {
            if(d2<=0.) {return Light();}
            dist=sqrt(d2);
            d=to/dist;
        }
        return Light(d,dist,pointFlux(m,-d,d2)*gain,(1.-cam.envP)*m.ny.w,true,none,u32(m.cone.w),m.lamp.w);
    }
    if(m.finish.w==6.) {
        let pick=(1.-cam.envP)*m.ny.w;
        let c=m.cone.x;
        if(c>=1.) {return Light(-m.z.xyz,far,m.emit.xyz,pick,true,none,0u,1.);}
        let z=1.-a*(1.-c);
        let d=basis(-m.z.xyz)*vec3f(disk(b,1.-z*z),z);
        let pdf=1./(tau*(1.-c));
        return Light(d,far,m.emit.xyz*(2./(1.+c))*pdf,pick*pdf,false,none,0u,1.);
    }
    let point=portalDraw(m,p,a,b);
    let q=point.xyz;
    let length0=length(q-p);
    if(length0<1.e-8) {return Light();}
    let d=(q-p)/length0;
    // Keep a partly closed projector selectable for neighbours.
    var power=emitted(id,q,-d);
    if(pilot && m.finish.w==5.) {power=mix(power,m.emit.xyz,.5);}
    return Light(d,length0,power,panelPdf(id,d,length0)*point.w,lampHiddenField(m),none,lampIgnore(m),lampSpecScale(m));
}
struct Split { total:vec3f, diff:vec3f, }
struct Candidate { p:vec3f, d:vec3f, flux:vec3f, diff:vec3f, distance:f32, star:u32, skip:u32, misW:f32, diffW:f32, }
fn importance(flux:vec3f)->f32 {return (flux.x+flux.y+flux.z)*(1./3.);}
fn evaluateCandidate(s:Surface,l:Closure,u:vec3f,last:bool,pilot:bool)->Candidate {
    var p=offset(s.point,s.geometric);
    if(hasFiber && l.fiber) {p=s.point;}
    var light=propose(p,u.x,u.y,u.z,last,pilot);
    if(l.through>0. && dot(light.d,s.axes[2])<0.) {
        p=offset(s.point,-s.geometric);
        light=propose(p,u.x,u.y,u.z,last,pilot);
    }
    if(light.pdf<=0. || peak(light.power)<=0.) {return Candidate();}
    if(hasFiber && l.fiber) {p=fiberOrigin(s,light.d);}
    var e=evaluate(l,light.d,s.axes);
    e.spec*=light.specularScale;
    var probeW=0.;
    if(hasGrid && cam.cells!=0u) {probeW=probeWeight(s.point,s.axes[2]);}
    if(probeW>0. && u.z<cam.envP) {e.matte*=1.-probeW;}
    let w=select(balance(light.pdf,e.pdf),1.,last || light.delta);
    var dw=w;
    var flux=light.power*((w/light.pdf)*(e.matte+e.spec));
    var diff=light.power*((w/light.pdf)*e.matte);
    if(probeW>0. && u.z>=cam.envP && !last && !light.delta) {
        dw=mix(w,1.,probeW);
        diff=light.power*((dw/light.pdf)*e.matte);
        flux=light.power*((dw*e.matte+w*e.spec)/light.pdf);
    }
    return Candidate(p,light.d,flux,diff,light.length,light.star,light.skip,w,dw);
}
fn candidate(s:Surface,l:Closure,u:vec3f,last:bool)->Candidate {
    return evaluateCandidate(s,l,u,last,false);
}
fn connect(pick:Candidate,scale:f32,time:f32,key:u32,s:Surface,l:Closure)->Split {
    if(peak(pick.flux)<=0.) {return Split();}
    let ray=Ray(pick.p,pick.d);
    var start=0.;
    if(hasFiber && l.fiber) {start=fiberExit(s,l.id,ray,time,pick.distance,2u);}
    var vis=vec3f(1);
    var skipped=false;
    if(hasStar && pick.star!=none) {
        let h=traverse(ray,time,nearestShadow,start,far);
        if(h.id!=pick.star) {return Split();}
        vis*=coronaT(objects[pick.star],ray,h.t,key+4u);
    } else {
        let hit=visibilitySkipped(ray,pick.distance,time,start,pick.skip);
        vis=hit.xyz;
        skipped=hit.w>0.;
    }
    if(peak(vis)<=0.) {return Split();}
    var flux=pick.flux;
    var diff=pick.diff;
    // A BSDF continuation ray stops on an ignored shadow_group occluder, so NEE owns the full weight.
    if(skipped) {
        if(pick.diffW==pick.misW) {
            if(pick.misW>1.e-12 && pick.misW<1.) {
                flux/=pick.misW;
                diff/=pick.misW;
            }
        } else {
            var spec=flux-diff;
            if(pick.diffW>1.e-12 && pick.diffW<1.) {diff/=pick.diffW;}
            if(pick.misW>1.e-12 && pick.misW<1.) {spec/=pick.misW;}
            flux=diff+spec;
        }
    }
    vis*=attenuation(pick.p,pick.d,pick.distance,key);
    if(hasFire) {vis*=soot(ray,pick.distance,time,random01(key+47u));}
    return Split(vis*flux*scale,vis*diff*scale);
}
