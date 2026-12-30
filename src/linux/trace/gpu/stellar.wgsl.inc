// Clip an observer's column against real geometry. The projected photosphere
// sets the sample budget; it never substitutes for an actual mesh hit.
struct Column { axis:Ray, b2:f32, start:f32, end:f32, }
fn cap(m:Object,to:vec3f)->f32 {
    let s=saturate(sq(m.x.x)/max(1.e-30,dot(to,to)));
    return s/(1.+sqrt(1.-s));
}
fn column(m:Object,r:Ray,dist:f32)->Column {
    let radius=m.x.x;
    let o=(r.o-m.offset.xyz)/radius;
    let t=-dot(o,r.d);
    let p=o+t*r.d;
    let b2=dot(p,p);let extent=sqrt(max(0.,5.5*5.5-b2));
    let axis=Ray(orbitRotate(p,m.base.z),orbitRotate(r.d,m.base.z));
    return Column(axis,b2,max(-t,-extent),min(dist/radius-t,extent));
}
fn plasmaT(q:Column,z:f32,sigma:f32,key:u32)->f32 {
    let d=z-q.start;
    if(d<=0. || sigma==0.) {return 1.;}
    return comb(q.axis.o+q.start*q.axis.d,d*q.axis.d,d*sigma,key,8u,true);
}
fn coronaT(m:Object,r:Ray,dist:f32,key:u32)->f32 {
    if(m.optic.w==0.) {return 1.;}
    let q=column(m,r,dist);
    return plasmaT(q,q.end,m.optic.w,key);
}
fn integrate(m:Object,q:Column,s:u32,strata:u32,key:u32)->vec3f {
    if(q.start>=q.end) {return vec3f(0);}
    let width=.045+min(1.9,1.5*abs(q.b2-1.));
    let first=asinh(q.start/width);
    let end=asinh(q.end/width);
    let activity=m.finish.y;
    var budget=select(select(48u,80u,q.b2<3.),144u,q.b2<1.27);
    if(activity>0.) {budget=select(select(28u,48u,q.b2<3.),192u,q.b2<1.39);}
    let steps=(budget+strata-1u)/strata;
    let dx=(end-first)/f32(steps);
    var total=vec3f(0);
    for(var j=0u;j<steps;j++) {
        let z=width*sinh(first+dx*(f32(j)+(f32(s)+.5)/f32(strata)));
        let p=q.axis.o+z*q.axis.d;
        let inv=inverseSqrt(max(1.,dot(p,p)));let h=1./inv-1.;
        var line=vec2f(0);
        if(h<.15 && m.cone.z>0.) {line=m.cone.z*hydrogen(p,h,activity);}
        var color=vec3f(0);
        if(activity<1.) {color=quiet(p,q.axis.d,m.cone.xyz,inv,h,select(0.,line.x,h<.12));}
        if(activity>0.) {color=mix(color,magnetic(p,q.axis.d,m.cone.xyz,inv,h,line.y),activity);}
        color*=1.-smoothstep(3.4,5.5,h+1.);
        if(m.optic.w>0.) {color*=plasmaT(q,z,m.optic.w,hash32(key+j));}
        total+=color*sqrt(sq(width)+sq(z));
    }
    return total*(dx*luma(m.emit.xyz)*m.base.x);
}
fn corona(r:Ray,dist:f32,pitch:f32,n:Net,count:u32)->vec3f {
    let strata=select(count,1u,cam.history.y>0. || cam.tuning.z>0. || cam.limits.z>0.);
    let key=hash32(n.seed+n.sample);
    var sum=vec3f(0);
    for(var i=0u;i<cam.draws;i++) {
        let m=objects[i];
        if(m.finish.w!=4.) {continue;}
        if(peak(m.cone.xyz)>0.) {let c=integrate(m,column(m,r,dist),n.sample%strata,strata,key);sum+=c;lgAdd(lightGroup(m),c);}
        if(m.cone.w>0. && dist==far) {let c=m.cone.w*stars(r.d,pitch,m.finish.y);sum+=c;lgAdd(0u,c);}
    }
    return sum;
}
fn limb(p:vec2u,count:u32)->u32 {
    let pin=lens(.5);
    let uv=((vec2f(p)+.5)*2.-vec2f(cam.size))*vec2f(1,-1)/f32(cam.size.y);
    let axis=unit(pin.axes*vec3f(uv*pin.slope,1));
    var edge=false;var budget=count;
    if(cam.orbit!=none) {
        let m=objects[cam.orbit];
        let radius=m.cone.x;
        let height=select(.017*radius,m.cone.y,m.cone.y>0.);
        let center=pose(cam.orbit,.5).origin-pin.eye;
        let altitude=length(cross(center,axis))-radius;
        let width=2.*pin.slope*length(center)/f32(cam.size.y);
        let sweep=.5*length(pose(cam.orbit,1.).origin-m.offset.xyz);
        edge=abs(altitude)<height+3.*width+sweep;
        if(edge) {budget=max(budget,64u);} else if(altitude>0.) {budget=min(budget,2u);}
    }
    for(var j=0u;j<cam.lights && u32(cam.shutter.w)>budget;j++) {
        let m=objects[objects[j].light];
        if(m.finish.w!=4.) {continue;}
        let delta=m.offset.xyz-pin.eye;let mid=cross(delta,axis);
        let width=2.*pin.slope*length(delta)/f32(cam.size.y);
        var sweep=0.;
        if(cam.closeEye.w>0.) {
            for(var k=0;k<2;k++) {
                let end=lens(f32(k));let dir=unit(end.axes*vec3f(uv*end.slope,1));
                sweep=max(sweep,length(cross(m.offset.xyz-end.eye,dir)-mid));
            }
        }
        if(abs(length(mid)-m.x.x)<max(1.68*width,sweep+width)) {
            budget=u32(cam.shutter.w);
            if(cam.orbit!=none && !edge && sweep<width) {budget=min(64u,budget);}
        }
    }
    return budget;
}
fn pixelFilter(u:vec2f)->vec2f {
    let x=(2.*u-1.)*.9901;
    let y=-log(1.-x*x)/.147;
    let a=2./(pi*.147)-.0735*y;
    return .5+sign(x)*.4165*sqrt(2.*y/(sqrt(a*a+y)+a));
}
