// Half-resolution Air3D single scattering and depth-aware bilateral upsample,
// mirroring src/linux/trace/shafts.c while reusing the wgpu tracer's BVH,
// light, pane/visibility, and medium helpers.
//
// Binding 8 (aux) holds the half-resolution (rgb, hit_t) fog buffer.
// Binding 9 (shaftPlate) holds the full-resolution output plate (compiled with
// hasFire=false so plume.wgsl.inc is absent and binding 9 is free).
@group(0) @binding(9) var<storage,read_write> shaftPlate:array<vec4f>;

fn shaftPhase(mu:f32,g:f32)->f32 {
    let a=max(1.e-10,1.+g*g-2.*g*clamp(mu,-1.,1.));
    return (1.-g*g)/(4.*pi*a*sqrt(a));
}

fn clipLampCone(m:Object,eye:vec3f,dir:vec3f,t0:ptr<function,f32>,t1:ptr<function,f32>)->bool {
    let isSpot=m.finish.w==5.;
    let isConedPoint=m.finish.w==8. && m.cone.y>=0.;
    if(!isSpot && !isConedPoint) {return true;}
    let cosO=m.cone.y;
    if(cosO>0.99999) {return true;}
    let rAp=select(0.,.5*(length(m.x.xyz)+length(m.y.xyz))*1.001,isSpot);
    let rPt=select(0.,m.lamp.z*1.001,isConedPoint && m.lamp.z>0.);
    let c=max(0.,cosO-1.e-4);
    let axis=unit(m.z.xyz);
    let h0=dot(eye-m.offset.xyz,axis)+rPt;
    let hd=dot(dir,axis);
    if(abs(hd)<1.e-9) {
        if(h0<0.) {return false;}
    } else {
        let tc=-h0/hd;
        if(hd>0.) {*t0=max(*t0,tc);}
        else {*t1=min(*t1,tc);}
    }
    if(*t1<=*t0) {return false;}
    if(c>0.) {
        let sO=sqrt(max(1.e-8,1.-c*c));
        let apex=m.offset.xyz-axis*(select(rPt,rAp*c,isSpot)/sO);
        var sLo=0.;var sHi=*t1-*t0;
        let co=(eye+(*t0)*dir)-apex;
        let dv=hd;let cv=dot(co,axis);let c2=c*c;
        let A=dv*dv-c2;let B=cv*dv-c2*dot(co,dir);let C=cv*cv-c2*dot(co,co);
        if(abs(A)<1.e-7) {
            if(abs(B)<1.e-9) {
                if(C<0.) {return false;}
            } else {
                let sr=-C/(2.*B);
                if(B>0.) {sLo=max(sLo,sr);}
                else {sHi=min(sHi,sr);}
            }
        } else {
            let disc=B*B-A*C;
            if(A<0.) {
                if(disc<=0.) {return false;}
                let r=sqrt(disc);
                sLo=max(sLo,(-B+r)/A);
                sHi=min(sHi,(-B-r)/A);
            } else if(disc>0.) {
                let r=sqrt(disc);
                if(dv>0.) {sLo=max(sLo,(-B+r)/A);}
                else {sHi=min(sHi,(-B-r)/A);}
            }
        }
        *t1=*t0+sHi;
        *t0=*t0+sLo;
        if(*t1<=*t0) {return false;}
    }
    return true;
}

fn mistTrans(r:Ray,end:f32,time:f32,phase:f32)->vec3f {
    var optical=vec3f(0);
    for(var j=0u;j<cam.mists;j++) {
        let o=objects[objects[cam.draws-1u-j].light];
        let col=mistColumn(o,r,end,time,fract(phase+.618034*f32(j)));
        optical+=o.medium.xyz*col.x;
    }
    return exp(-optical);
}

fn shaftScatter(ray:Ray,cStart:f32,cEnd:f32,seed:u32)->vec3f {
    let n=u32(cam.dust.x);
    if(n==0u) {return vec3f(0);}
    let nf=f32(n);
    var sum=vec3f(0);
    let shift=random01(seed);
    for(var j=0u;j<cam.lights;j++) {
        let id=objects[j].light;
        let m=objects[id];
        if(m.lamp.x==0. || m.finish.w==4.) {continue;}
        let sun=m.finish.w==6.;
        let isPoint=m.finish.w==8.;
        var t0=cStart;var t1=cEnd;
        if(cam.shutter.y>0. && !clipLampCone(m,ray.o,ray.d,&t0,&t1)) {continue;}
        let to=m.offset.xyz-ray.o;
        let mid=dot(ray.d,to);
        var radius=.35*sqrt(max(0.,m.nx.w));
        if(isPoint) {radius=max(sqrt(max(0.,m.cone.z)),m.lamp.z);}
        let d=max(length(to-ray.d*mid),max(.001,radius));
        let start=atan((t0-mid)/d);
        let span=atan((t1-mid)/d)-start;
        let key=hash32(seed+j*13u);
        let base=vec2f(f32(key&65535u)+.5,f32(key>>16u)+.5)/65536.;
        for(var k=0u;k<n;k++) {
            let kf=f32(k);
            let u=(kf+fract(shift+.618033989*kf+.381966*f32(j)))/nf;
            var jac=t1-t0;
            var t=t0+jac*u;
            if(cam.shutter.y>0. && !sun && span>1.e-6) {
                let a=tan(start+u*span);
                t=clamp(mid+d*a,t0,t1);
                jac=span*d*(1.+a*a);
            }
            let p=ray.o+ray.d*t;
            let x=fract(base.x+.754877666*kf);
            let y=fract(base.y+.569840296*kf);
            var flux=vec3f(0);
            var direction=vec3f(0);
            var distance=0.;
            if(sun) {
                let z=1.-x*(1.-m.cone.x);
                direction=basis(-m.z.xyz)*vec3f(disk(y,max(0.,1.-z*z)),z);
                flux=m.emit.xyz*(2./(1.+m.cone.x));
                distance=far;
            } else if(isPoint && m.lamp.z>0.) {
                let lto=m.offset.xyz-p;
                let d2=dot(lto,lto);
                let r=m.lamp.z;
                let r2=r*r;
                var gain=1.;
                if(d2>r2) {
                    let s2=saturate(r2/d2);
                    let h=s2/(1.+sqrt(max(0.,1.-s2)));
                    let hk=x*h;
                    direction=basis(lto*inverseSqrt(d2))*vec3f(disk(y,max(0.,hk*(2.-hk))),1.-hk);
                    let along=dot(lto,direction);
                    let lateral=lto-along*direction;
                    distance=max(0.,along-sqrt(max(0.,r2-dot(lateral,lateral))));
                    gain=2./(2.-h);
                } else {
                    let z=1.-2.*x;
                    let delta=lto+r*vec3f(disk(y,max(0.,1.-z*z)),z);
                    let sd2=dot(delta,delta);
                    if(sd2<=1.e-12) {continue;}
                    distance=sqrt(sd2);
                    direction=delta/distance;
                }
                flux=pointFlux(m,-direction,d2)*gain;
                if(peak(flux)<=0.) {continue;}
            } else {
                var at=m.offset.xyz;
                if(!isPoint) {at+=(x-.5)*m.x.xyz+(y-.5)*m.y.xyz;}
                let delta=at-p;
                distance=length(delta);
                if(distance<1.e-8) {continue;}
                direction=delta/distance;
                if(isPoint) {flux=pointFlux(m,-direction,dot(delta,delta));}
                else {
                    flux=emitted(id,at,-direction);
                    flux*=min(tau,abs(dot(m.z.xyz,direction))*m.nx.w/sq(distance));
                }
                if(peak(flux)<=0.) {continue;}
            }
            flux*=visibilityFrom(Ray(p,direction),distance,random01(key+k),0.,lampIgnore(m,id));
            if(peak(flux)<=0.) {continue;}
            let path=hash32(key+k+0x321au);
            if(hasLocal && cam.mists!=0u) {
                flux*=mistTrans(ray,t,.5,random01(path^0x51a7u));
                if(peak(flux)<=0.) {continue;}
            }
            let dp=volumeDensityWorld(p);
            if(dp==0.) {continue;}
            let eye=attenuationWorld(ray.o,ray.d,t,path);
            let mass=cam.air.x*dp*eye*jac/nf;
            let through=attenuationWorld(p,direction,distance,path^0x36184du);
            let mu=dot(direction,ray.d);
            var ph=shaftPhase(mu,cam.air.z);
            if(hasFogAirExt) {
                let a0=airExt0();
                if(a0.y>0.) {ph=mix(ph,shaftPhase(mu,a0.x),a0.y);}
            }
            var contrib=flux*(m.lamp.x*ph*mass*through);
            if(hasFogAirExt) {
                let cap=airExt1().y;
                if(cap>0.) {
                    let pk=peak(contrib)*nf;
                    if(pk>cap) {contrib*=cap/pk;}
                }
            }
            sum+=contrib;
        }
    }
    return sum;
}

@compute @workgroup_size(8,8)
fn shaft_shoot(@builtin(global_invocation_id) id:vec3u) {
    let fw=(cam.size.x+1u)/2u;
    let fh=(cam.size.y+1u)/2u;
    if(id.x>=fw || id.y>=cam.rows) {return;}
    let y=cam.origin+id.y;
    if(y>=fh) {return;}
    let x=id.x;
    let i=y*fw+x;
    let l=lens(.5);
    let r=pinhole(l,vec2u(x*2u,y*2u));
    let h=intersect(r,.5,1u,cam.air.w);
    let ch=chord(r.o,r.d,h.t,false);
    var v=vec3f(0);
    if(ch.y>0.) {
        v=shaftScatter(r,ch.x,ch.x+ch.y,hash32(i+u32(cam.history.x)*0x9e3779b9u));
    }
    aux[i]=vec4f(v,h.t);
}

@compute @workgroup_size(8,8)
fn shaft_composite(@builtin(global_invocation_id) id:vec3u) {
    if(id.x>=cam.size.x || id.y>=cam.rows) {return;}
    let y=cam.origin+id.y;
    if(y>=cam.size.y) {return;}
    let x=id.x;
    let fw=(cam.size.x+1u)/2u;
    let fh=(cam.size.y+1u)/2u;
    var sum=vec3f(0);
    if(cam.reuse.w==0.) {
        sum=aux[fw*(y/2u)+x/2u].xyz;
    } else {
        let l=lens(.5);
        let ray=pinhole(l,vec2u(x,y));
        let h=intersect(ray,.5,1u,cam.air.w);
        let range=max(.001,.035*h.t);
        var mass=0.;
        let hx=i32(x)/2;let hy=i32(y)/2;
        let fx=.5*f32(x);let fy=.5*f32(y);
        for(var j=-2;j<=2;j++) {
            for(var i=-2;i<=2;i++) {
                let a=hx+i;let b=hy+j;
                if(a<0 || b<0 || a>=i32(fw) || b>=i32(fh)) {continue;}
                let value=aux[u32(b)*fw+u32(a)];
                let k=exp2(-.44*(sq(f32(a)-fx)+sq(f32(b)-fy))-sq((h.t-value.w)/range));
                sum+=k*value.xyz;
                mass+=k;
            }
        }
        if(mass>1.e-7) {sum/=mass;}
        else {
            let ch=chord(ray.o,ray.d,h.t,false);
            if(ch.y>0.) {sum=shaftScatter(ray,ch.x,ch.x+ch.y,hash32(y*cam.size.x+x));}
        }
    }
    let add=sum*cam.quality.w;
    let idx=y*cam.size.x+x;
    if(cam.iteration!=0u) {
        let cur=shaftPlate[idx];
        shaftPlate[idx]=vec4f(cur.xyz+add,cur.w);
    } else {
        shaftPlate[idx]=vec4f(add,0.);
    }
}
