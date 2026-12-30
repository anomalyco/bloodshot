// World-space packet. Like air.c, clip both the eye ray and the light
// connector to the nearer of geometry, the authored horizon and the box.
fn rim(p:vec3f)->f32 {
    let x=1.-abs(p-cam.box.xyz)/cam.extent.xyz;
    let fade=smoothstep(vec3f(0),vec3f(cam.extent.w),x);
    return fade.x*fade.y*fade.z;
}
fn featherIntegral(p:vec3f,d:vec3f)->f32 {
    // Split at the inner faces and integrate a product of three cubics.
    let halfSize=cam.extent.xyz*(1.-cam.extent.w);
    let origin=cam.box.xyz-p;
    var cuts:array<f32,8>;
    cuts[1]=1.;
    var n=2u;
    for(var i=0u;i<3u;i++) {
        if(abs(d[i])<1.e-24) {continue;}
        for(var s=-1;s<=1;s+=2) {
            let t=(origin[i]+f32(s)*halfSize[i])/d[i];
            if(t<=0. || t>=1.) {continue;}
            var j=n;
            while(j>0u && cuts[j-1u]>t) {cuts[j]=cuts[j-1u];j--;}
            cuts[j]=t;n++;
        }
    }
    var total=0.;
    for(var j=1u;j<n;j++) {
        let m=p+d*((cuts[j]+cuts[j-1u])*.5);
        let arc=cuts[j]-cuts[j-1u];
        let a=.269234655*arc*d;let b=.453089923*arc*d;
        total+=arc*(.284444444*rim(m)+.239314335*(rim(m-a)+rim(m+a))+.118463443*(rim(m-b)+rim(m+b)));
    }
    return total;
}
fn billow(q:vec3f,t:f32)->vec3f {
    let p=q*1.51+vec3f(.19,-.14,.11)*t;
    let v=cos(p.yzx+.73*sin(p.zxy))-sin(p.zxy-.57*cos(p.yzx));
    let b=q+v*.46+vec3f(.13,-.106,.048)*t;
    return b+.18*sin(b.zxy*3.04+cos(b.yzx*2.37+.13*t));
}
fn volumeDensity(p:vec3f,stellar:bool)->f32 {
    if(stellar) {return (.5+noise(6.7*p))/sq(max(1.,dot(p,p)));}
    var fade=1.;
    if(cam.box.w>0. && cam.extent.w>0.) {fade=rim(p);}
    if(cam.dust.y==0. || fade==0.) {return fade;}
    let q=billow(p*cam.dust.z,cam.dust.w);
    let f=dot(vec3f(.59,.275,.135),.5+vec3f(relief(q).w,relief(2.71*q).w,relief(6.31*q).w));
    let smoke=.20+1.40*smoothstep(.26,.73,f)+.42*exp(-abs(f-.49)*24.);
    return fade*mix(1.,smoke,cam.dust.y);
}
fn comb(p:vec3f,d:vec3f,depth:f32,seed:u32,taps:u32,stellar:bool)->f32 {
    // Endpoint control for each stratified estimate. Apply the stochastic
    // Taylor remainder on selected paths, not a clamped optical depth.
    let order=hash32(seed^0x392c814bu);
    let ends=volumeDensity(p+d,stellar)-volumeDensity(p,stellar);
    let survival=clamp(depth*.15,1./64.,.1);
    var pivot=vec3f(0);
    var product=vec3f(0);
    var series=vec3f(0);
    for(var k=0u;;k++) {
        let shift=random01(seed+0x9e3779b9u*(k+1u));
        var sum=(.5-shift)*ends;
        for(var j=0u;j<taps;j++) {sum+=volumeDensity(p+d*((f32(j)+shift)/f32(taps)),stellar);}
        let y=-depth*(sum/f32(taps));
        if(random01(order)>=survival) {return exp(y);}
        if(k<2u) {pivot[k]=y;continue;}
        if(k==2u) {
            pivot.z=y;
            let a=pivot.yzx-pivot;let b=pivot.zxy-pivot;
            let scale=.5/survival;
            product=scale*a*b;
            series=1.+scale*(a+b)+product;
        } else {
            product*=.5*(y-pivot);
            series+=product;
        }
        if(random01((order^0x85ebca6bu)+k)*f32(k+1u)>=2.) {break;}
    }
    return dot(exp(pivot),series)/3.;
}
fn chord(p:vec3f,d:vec3f,dist:f32,thermal:bool)->vec2f {
    var start=0.;var end=min(dist,cam.air.w);
    if(cam.box.w>0. || (thermal && cam.box.w<0.)) {
        let q=cam.box.xyz-p;
        for(var i=0u;i<3u;i++) {
            if(abs(d[i])<1.e-24) {
                if(abs(q[i])>cam.extent[i]) {return vec2f(0);}
                continue;
            }
            let a=(q[i]-cam.extent[i])/d[i];let b=(q[i]+cam.extent[i])/d[i];
            start=max(start,min(a,b));end=min(end,max(a,b));
        }
    }
    return vec2f(start,end-start);
}
fn attenuation(p:vec3f,d:vec3f,dist:f32,seed:u32)->f32 {
    if(!hasAir || cam.air.x+cam.air.y<=0.) {return 1.;}
    let h=chord(p,d,dist,false);
    let start=h.x;let span=h.y;
    if(span<=0.) {return 1.;}
    let depth=(cam.air.x+cam.air.y)*span;
    if(cam.dust.y==0.) {
        if(cam.box.w>0. && cam.extent.w!=0.) {return exp(-depth*featherIntegral(p+d*start,d*span));}
        return exp(-depth);
    }
    let n=u32(clamp(ceil(min(span*cam.dust.z,22.*depth*max(cam.dust.y,cam.extent.w))),2.,8.));
    return comb(p+d*start,d*span,depth,seed,n,false);
}

fn eddy(p:vec2f,axis:vec2f,strength:f32)->vec2f {
    let d=p-axis;
    let a=strength/(.065+dot(d,d));
    return axis+cos(a)*d+sin(a)*vec2f(-d.y,d.x);
}
fn mistDensity(q:vec3f,roll:f32,seed:f32)->f32 {
    let core=saturate(1.-dot(q,q));let a=seed+.47*roll;
    let b=vec3f(q.xy,.033*q.z)+vec3f(.018,-.035,.04)*roll;
    // The relief field is centred around zero, unlike the pigment noise.
    var curls=.012*vec2f(relief(121.*b+seed).w,relief(139.*b-seed).w);
    curls+=.032*vec2f(relief(29.*b+seed).w,relief(31.*b-seed).w);
    curls+=.085*vec2f(relief(9.*b+seed).w,relief(11.*b-seed).w);
    var p=q.xy+.811*(curls+.0015);
    p+=.037*sin(11.*p.yx+cos(7.*p+seed)+a)+.008*sin(53.*p.yx+.12*q.z-a);
    p.x+=.10*sin(6.*p.y+.086*q.z-a);
    p.y+=.213*sin(5.*p.x+.108*q.z+seed)+.076*sin(10.*p.x+.38*q.z+a);
    p=eddy(p,vec2f(-.32,.055+.018*q.z),.327+.372*roll);
    p=eddy(p,vec2f(.31,-.053+.08*cos(2.*a)),-.363-.352*roll);
    p+=.067*sin(15.*p.yx+1.7*sin(6.*p+.14*q.z)+a);
    p=eddy(p,vec2f(.19*cos(a),.103*sin(seed)),.125+.137*roll);
    p+=.021*sin(49.*p.yx+1.36*cos(23.*p+seed)+a);
    p+=.007*cos(119.*p.yx+.8*sin(47.*p+seed)+a);
    let u=p.y+.04*sin(12.*p.x+seed)+.019*q.z;
    let group=.5+.5*cos(10.*p.x+.39*q.z-a);
    let edge=u-.017-.098*group;let wisp=u+.064+.153*sin(6.23*p.x+.06*q.z+a);
    let body=.187*exp2(-17.*sq(u))+.479*exp2(-115.*sq(u))+1.27*exp2(-1921.*sq(u))+2.98*exp2(-18300.*sq(u));
    let fringe=1.36*exp2(-4600.*sq(edge))+1.23*exp2(-4190.*sq(wisp))+
               .91*exp2(-8230.*sq(wisp+.093*group))+.24*exp2(-115.*sq(wisp));
    return core*(.001+body+fringe)*exp2(-2.26*sq(q.z));
}
fn analyticFog(origin:vec3f,dir:vec3f,tHit:f32,priorDist:f32,priorOp:f32)->vec4f {
    let density=cam.fog0.x;let falloff=cam.fog0.y;let baseY=cam.fog0.z;let t0=max(0.,cam.fog0.w-priorDist);
    let maxOp=cam.fog1.w;
    if(density<=0. || maxOp<=0. || priorOp>=maxOp || tHit<=t0) {return vec4f(0);}
    let len=tHit-t0;
    var tau=density*len;
    if(falloff>0.) {
        let u0=-falloff*(origin.y+t0*dir.y-baseY);
        let u1=-falloff*(origin.y+tHit*dir.y-baseY);
        let um=max(u0,u1);
        if(um<-80.) {return vec4f(0);}
        let du=abs(u0-u1);
        let phi=select((1.-exp(-min(du,80.)))/max(du,1.e-4),1.-.5*du+du*du*(1./6.),du<1.e-4);
        tau=select(density*len*exp(min(um,80.))*phi,1.e30,um>80.);
    }
    let raw=select(1.-exp(-max(0.,tau)),1.,tau>80.);
    let rem=1.-priorOp;
    let totalOp=min(maxOp,priorOp+rem*raw);
    let op=select(0.,max(0.,(totalOp-priorOp)/max(rem,1.e-6)),rem>1.e-6);
    if(op<=0.) {return vec4f(0);}
    var inscatter=cam.fog1.xyz;
    if(cam.fogSunInscatter>0.) {
        let g=cam.fogAnisotropy;let g2=g*g;
        for(var j=0u;j<cam.lights;j++) {
            let lm=objects[objects[j].light];
            if(lm.finish.w!=6.) {continue;}
            let mu=dot(dir,unit(-lm.z.xyz));
            let denom=max(1.e-4,1.+g2-2.*g*mu);
            let hg=(1.-g2)/(4.*pi*denom*sqrt(denom));
            inscatter+=lm.emit.xyz*(cam.fogSunInscatter*hg);
        }
    }
    return vec4f(inscatter,op);
}
fn mistColumn(o:Object,r:Ray,end:f32,time:f32,phase:f32)->vec2f {
    let dual=mat3x3f(o.nx.xyz,o.ny.xyz,o.nz.xyz);
    let p=(r.o-mix(o.offset.xyz,o.closeOffset.xyz,time))*dual;
    var d=r.d*dual;
    let inv=inverseSqrt(max(dot(d,d),1.e-24));
    d*=inv;
    let t=dot(p,d);
    let h=p-d*t;
    let k=1.-dot(h,h);
    if(k<=0.) {return vec2f(0);}
    let a=max(-sqrt(k),t);let b=min(sqrt(k),t+end/inv);
    if(b<=a) {return vec2f(0);}
    let tMid=max(0.,(.5*(a+b)-t)*inv);
    let mid=sq(.5*(a+b));let v=sq(.5*(b-a));
    let mass=sq(k-mid)+(2.*mid-2.*k/3.)*v+.2*v*v;
    let span=(b-a)*inv;
    if(o.cone.y==0.) {return vec2f(span*mass,tMid);}
    let seed=tau*fract(o.cone.z*.618034);
    var sum=0.;
    for(var j=0u;j<24u;j++) {sum+=mistDensity(h+d*mix(a,b,(f32(j)+phase)/24.),o.cone.x,seed);}
    return vec2f(span*mix(mass,sum/24.,o.cone.y),tMid);
}
struct Mist { trans:vec3f, light:vec3f, }
fn mist(r:Ray,end:f32,time:f32,n:Net,turn:u32,fogDist:f32,fogOp:f32)->Mist {
    let phase=draw(Net(n.seed+0x391b31u+7177u*turn,n.sample),0u);
    var optical=vec3f(0);var source=vec3f(0);
    for(var j=0u;j<cam.mists;j++) {
        let o=objects[objects[cam.draws-1u-j].light];
        let col=mistColumn(o,r,end,time,fract(phase+.618034*f32(j)));
        let depth=o.medium.xyz*col.x;
        var src=o.base.xyz;
        if(cam.fog0.x>0. && peak(depth)>0.) {
            let fog=analyticFog(r.o,r.d,col.y,fogDist,fogOp);
            if(fog.w>0.) {src=mix(src,fog.xyz,fog.w);}
        }
        optical+=depth;source+=depth*src;
    }
    let trans=exp(-optical);
    return Mist(trans,(1.-trans)*source/max(optical,vec3f(1.e-10)));
}
