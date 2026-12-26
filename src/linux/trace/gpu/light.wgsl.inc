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
        let u=fract(.5+(atan2(d.x,d.z)-cam.env.z)/tau);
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
        let u=fract(.5+(atan2(d.x,d.z)-cam.env.z)/tau);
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
fn panelPdf(id:u32,d:vec3f,dist:f32)->f32 {
    let m=objects[id];
    return (1.-cam.envP)*m.ny.w*sq(dist)/max(1.e-15,abs(dot(d,m.z.xyz))*m.nx.w);
}
struct MeshFace { a:vec3f, b:vec3f, c:vec3f, n:vec3f, area:f32, }
fn meshFace(id:u32,tri:u32,time:f32)->MeshFace {
    let m=objects[id];
    let base=m.triInfo.x+4u*tri;
    let delta=closeOffset(m.span);
    let at=pose(id,time);
    let a=at.origin+at.axis*position(indexAt(base),delta,time);
    let b=at.origin+at.axis*position(indexAt(base+1u),delta,time);
    let c=at.origin+at.axis*position(indexAt(base+2u),delta,time);
    let cr=cross(b-a,c-a);
    let area=.5*length(cr);
    return MeshFace(a,b,c,cr/max(1.e-30,2.*area),area);
}
fn meshPdf(id:u32,tri:u32,d:vec3f,dist:f32,time:f32)->f32 {
    let m=objects[id];
    if(m.finish.w!=0. || m.ny.w<=0. || tri>=m.triInfo.y) {return 0.;}
    let base=m.triInfo.x+4u*tri;
    let c0=select(bitcast<f32>(indexAt(base-1u)),0.,tri==0u);
    let weight=bitcast<f32>(indexAt(base+3u))-c0;
    let f=meshFace(id,tri,time);
    let cosine=abs(dot(d,f.n));
    if(weight<=0. || f.area<=1.e-20 || cosine<=1.e-6) {return 0.;}
    return (1.-cam.envP)*m.ny.w*(weight/f.area)*sq(dist)/cosine;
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
        if(m.cone.z>0.) {k*=1.-smoothstep(m.cone.z-.012,m.cone.z,abs(x));}
        if(m.cone.w>0.) {k*=1.-smoothstep(m.cone.w-.012,m.cone.w,abs(y));}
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
fn meshLight(id:u32,p:vec3f,a:f32,b:f32,time:f32)->Light {
    let m=objects[id];
    var low=0u;var high=m.triInfo.y-1u;
    while(low<high) {
        let mid=(low+high)>>1u;
        if(bitcast<f32>(indexAt(m.triInfo.x+4u*mid+3u))<=a) {low=mid+1u;} else {high=mid;}
    }
    let base=m.triInfo.x+4u*low;
    let c0=select(bitcast<f32>(indexAt(base-1u)),0.,low==0u);
    let weight=bitcast<f32>(indexAt(base+3u))-c0;
    if(weight<=0.) {return Light();}
    let r=clamp((a-c0)/weight,0.,0.99999994);
    let sr=sqrt(r);
    let f=meshFace(id,low,time);
    if(f.area<=1.e-20) {return Light();}
    let q=(1.-sr)*f.a+sr*(1.-b)*f.b+sr*b*f.c;
    let to=q-p;
    let dist=length(to);
    if(dist<1.e-7) {return Light();}
    let d=to/dist;
    let cosine=abs(dot(f.n,d));
    if(cosine<=1.e-6) {return Light();}
    let pdf=(1.-cam.envP)*m.ny.w*(weight/f.area)*sq(dist)/cosine;
    return Light(d,dist,emitted(id,q,-d),pdf,false,none,0u,1.);
}
fn propose(p:vec3f,a:f32,b:f32,u:f32,last:bool,pilot:bool,time:f32)->Light {
    var low=0u;
    if(u<cam.envP || cam.envP==1.) {
        var end=cam.skySize.x*cam.skySize.y;
        while(low+1u<end) {
            let mid=(low+end)/2u;
            if(cell(mid).w<=a) {low=mid;} else {end=mid;}
        }
        let t=(a-cell(low).w)/max(1.e-20,cell(low+1u).w-cell(low).w);
        let phi=tau*((f32(low%cam.skySize.x)+t)/f32(cam.skySize.x)-.5)+cam.env.z;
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
    if(m.finish.w==0.) {return meshLight(id,p,a,b,time);}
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
        if(d2<=0.) {return Light();}
        let dist=sqrt(d2);
        let d=to/dist;
        return Light(d,dist,pointFlux(m,-d,d2),(1.-cam.envP)*m.ny.w,true,none,u32(m.cone.w),m.lamp.w);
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
    return Light(d,length0,power,panelPdf(id,d,length0)*point.w,m.finish.w==5. && m.lamp.w==2.,none,0u,1.);
}
struct Candidate { p:vec3f, d:vec3f, flux:vec3f, distance:f32, star:u32, skip:u32, }
fn importance(flux:vec3f)->f32 {return (flux.x+flux.y+flux.z)*(1./3.);}
fn evaluateCandidate(s:Surface,l:Closure,u:vec3f,last:bool,pilot:bool,time:f32)->Candidate {
    var p=offset(s.point,s.geometric);
    if(hasFiber && l.fiber) {p=s.point;}
    var light=propose(p,u.x,u.y,u.z,last,pilot,time);
    if(l.through>0. && dot(light.d,s.axes[2])<0.) {
        p=offset(s.point,-s.geometric);
        light=propose(p,u.x,u.y,u.z,last,pilot,time);
    }
    if(light.pdf<=0. || peak(light.power)<=0.) {return Candidate();}
    if(hasFiber && l.fiber) {p=fiberOrigin(s,light.d);}
    var e=evaluate(l,light.d,s.axes);
    e.spec*=light.specularScale;
    if(hasGrid && cam.cells!=0u && u.z<cam.envP) {e.matte=vec3f(0);}
    let w=select(balance(light.pdf,e.pdf),1.,last || light.delta);
    var flux=light.power*((w/light.pdf)*(e.matte+e.spec));
    if(hasGrid && cam.cells!=0u && !last && !light.delta) {
        flux=light.power*((e.matte+w*e.spec)/light.pdf);
    }
    return Candidate(p,light.d,flux,light.length,light.star,light.skip);
}
fn candidate(s:Surface,l:Closure,u:vec3f,last:bool,time:f32)->Candidate {
    return evaluateCandidate(s,l,u,last,false,time);
}
fn connect(pick:Candidate,scale:f32,time:f32,key:u32,s:Surface,l:Closure)->vec3f {
    if(peak(pick.flux)<=0.) {return vec3f(0);}
    let ray=Ray(pick.p,pick.d);
    var start=0.;
    if(hasFiber && l.fiber) {start=fiberExit(s,l.id,ray,time,pick.distance,2u);}
    var vis=vec3f(1);
    if(hasStar && pick.star!=none) {
        let h=traverse(ray,time,nearestShadow,start,far);
        if(h.id!=pick.star) {return vec3f(0);}
        vis*=coronaT(objects[pick.star],ray,h.t,key+4u);
    } else {vis=visibilityFrom(ray,pick.distance,time,start,pick.skip);}
    if(peak(vis)<=0.) {return vec3f(0);}
    vis*=attenuation(pick.p,pick.d,pick.distance,key);
    if(hasFire) {vis*=soot(ray,pick.distance,time,random01(key+47u));}
    return vis*pick.flux*scale;
}
