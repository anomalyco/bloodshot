// Coordinates are in coarse cells with origin at the corner. In one
// filtered 3D image, [0,2) and [2,4) are hot shutter endpoints at 2x,
// [4,5) the late time in-scatter and spent matter at solver resolution.
fn domain(p:vec3f)->vec3f {
    return (p-(cam.box.xyz-cam.extent.xyz))*cam.domain.xyz/(2.*cam.extent.xyz);
}
fn heat(p:vec3f,time:f32)->vec4f {
    let q=clamp(p,vec3f(.25),cam.domain.xyz-.25)/cam.domain.xyz;
    let pos=q*vec3f(1,1,.4);
    return mix(sampleVolume(pos),sampleVolume(pos+vec3f(0,0,.4)),time);
}
fn fill(p:vec3f)->vec4f {
    let q=clamp(p,vec3f(.5),cam.domain.xyz-.5)/cam.domain.xyz;
    return sampleVolume(q*vec3f(.5,.5,.2)+vec3f(0,0,.8));
}
fn charSurface(s:ptr<function,Surface>,leaf:bool,spent:f32) {
    if(leaf) {
        let dry=smoothstep(.014,.326,spent);
        let black=smoothstep(.221,.57,spent);
        (*s).base*=mix(vec3f(1),vec3f(1.49,.532,.169),dry);
        (*s).base=mix((*s).base,vec3f(.012,.007,.004),black);
        (*s).rough=mix((*s).rough,.945,dry);
        (*s).emission+=vec3f(1.79,.217,.012)*smoothstep(.47,.62,spent)*(1.-smoothstep(.63,.967,spent));
    } else {
        let p=domain((*s).point);
        if(peak(-p)>0. || peak(p-cam.domain.xyz)>0.) {return;}
        let ash=smoothstep(.036,.63,fill(p).w);
        (*s).base*=mix(vec3f(1),vec3f(.134,.073,.049),ash);
        (*s).rough=mix((*s).rough,.901,ash);
    }
}
fn soot(r:Ray,end:f32,time:f32,phase:f32)->f32 {
    let h=chord(r.o,r.d,end,true);
    if(h.y<=0.) {return 1.;}
    let ds=h.y/9.;
    let start=domain(r.o+r.d*(h.x+ds*phase));
    let step=ds*r.d*cam.domain.xyz/(2.*cam.extent.xyz);
    var mass=0.;
    for(var i=0;i<9;i++) {mass+=heat(start+f32(i)*step,time).w;}
    return exp(-mass*ds);
}
// Integral over the actual clipped segment, before pane reprojection.
fn flame(r:Ray,end:f32,time:f32,phase:f32,share:vec3f)->vec4f {
    let h=chord(r.o,r.d,end,true);
    if(h.y<=0.) {return vec4f(0,0,0,1);}
    if(peak(share)<=0.) {return vec4f(0,0,0,soot(r,end,time,phase));}
    let start=domain(r.o+h.x*r.d);
    let axis=h.y*r.d*cam.domain.xyz/(2.*cam.extent.xyz);
    let n=clamp(ceil(peak(abs(axis))*1.62),1.,144.);
    let step=axis/n;let ds=h.y/n;
    var radiance=vec3f(0);var tr=1.;
    for(var i=0u;i<u32(n);i++) {
        let p=start+(f32(i)+phase)*step;
        let v=heat(p,time);
        var e=v.xyz;
        if(v.w>.0001) {e+=fill(p).xyz;}
        let tau0=ds*v.w;let t=exp(-tau0);
        let span=select((1.-t)/max(1.e-8,v.w),ds*(1.-.5*tau0),tau0<.001);
        radiance+=e*(tr*span);
        tr*=t;
    }
    return vec4f(share*radiance,tr);
}
fn fireCone(l:Closure,s:Surface,view:vec3f,d:vec3f)->f32 {
    var a=min(l.alpha.x,l.alpha.y);
    if(l.coat>0.) {a=min(a,l.gloss);}
    return (1.-smoothstep(.028,.103,a))*smoothstep(.813,.956,dot(reflect(-view,s.axes[2]),d));
}
// Shadow and attenuate one importance sampled heat cluster. Let the real
// continuation resolve the central lobe of nearly specular reflectors.
fn thermal(s:Surface,l:Closure,view:vec3f,n:Net,key:u32,time:f32,last:bool)->Split {
    let dim=key+13u;
    var low=0u;var high=cam.clusters-1u;
    let total=aux[cam.coal+2u*high+1u].w;
    if(!(total>0.)) {return Split();}
    let u=draw(n,dim)*total;
    while(low<high) {
        let mid=(low+high)/2u;
        if(aux[cam.coal+2u*mid+1u].w<=u) {low=mid+1u;} else {high=mid;}
    }
    let q=aux[cam.coal+2u*low];
    let power=aux[cam.coal+2u*low+1u].xyz;
    let flux=power*(total/max(1.e-20,power.x+power.y+power.z));
    if(peak(flux)<=0.) {return Split();}
    var d=q.xyz-s.point;
    let frame=basis(unit(d+vec3f(1.e-6,0,0)));
    let point=disk(draw(n,dim+2u),q.w*draw(n,dim+1u));
    d+=point.x*frame[0]+point.y*frame[1];
    let back=l.through>0. && dot(d,s.axes[2])<0.;
    var p=surfOffset(s,select(s.geometric,-s.geometric,back));
    if(hasFiber && l.fiber) {p=fiberOrigin(s,d);}
    d+=s.point-p;
    let d2=dot(d,d);let dist=sqrt(d2);
    if(d2<1.e-10) {return Split();}
    d/=dist;
    if(!l.fiber && l.through==0. && dot(d,s.axes[2])<=0. && !(hasCoat && l.coat>0. && dot(d,s.coatAxes[2])>0.)) {return Split();}
    let ray=Ray(p,d);
    var start=0.;
    if(hasFiber && l.fiber) {start=fiberExit(s,l.id,ray,time,dist,2u);}
    let vis=visibilityFrom(ray,dist,time,start,0u);
    if(peak(vis)<=0.) {return Split();}
    let t=soot(ray,dist,time,draw(n,dim+3u))*attenuation(p,d,dist,hash32(n.seed+n.sample*53u+dim));
    let f=evaluate(l,d,s.axes);
    let scale=flux*vis*(t/(d2+q.w));
    return Split((f.matte+f.spec*select(1.-fireCone(l,s,view,d),1.,last))*scale,f.matte*scale,0u);
}
