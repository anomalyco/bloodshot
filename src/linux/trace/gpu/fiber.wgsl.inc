// Mirrored in fiber.c. Integrate cylinders in projected width, not in
// azimuth. A smooth ribbon is the boundary of an unresolved fibre bed.
const ribbonRadius=1.e-30;
fn fiberRadial(axis:vec3f,view:vec3f)->vec3f {
    let x=cross(axis,view);
    if(dot(x,x)>1.e-14) {return unit(cross(x,axis));}
    return basis(axis)[0];
}
fn fiberImpact(axis:vec3f,view:vec3f,r:vec3f,edge:vec3f,turn:f32)->f32 {
    let side=cross(fiberRadial(axis,view),axis);
    let h=dot(r,side);
    var facet=cross(axis,edge);
    if(dot(facet,facet)<=0. || turn<=1./8388608.) {return h;}
    facet=unit(facet)*select(1.,-1.,dot(facet,r)<0.);
    let delta=2.*asin(min(.5*turn,sin(pi/3.)));
    let a=acos(clamp(dot(side,facet),-1.,1.));
    let angle=vec2f(a,pi-a)-.5*delta;
    let support=cos(angle-delta*round(angle/delta));
    return (2.*h+support.y-support.x)/(support.x+support.y);
}
fn strand(s:Surface,f:Face,view:vec3f,time:f32)->Surface {
    var result=s;
    let a=vertexAt(f.a).b.zw;
    let b=vertexAt(f.b).b.zw;
    let c=vertexAt(f.c).b.zw;
    var x=f.a;var y=f.b;
    if(b.y==c.y) {x=f.c;} else if(a.y==c.y) {y=f.c;}
    let edge=f.pose0.axis*(position(x,f.delta,time)-position(y,f.delta,time));
    let turn=length(normal(x,f.delta,time)-normal(y,f.delta,time));
    var radius=length(edge)/max(.125,turn);var h=0.;
    let entry=dot(f.g,view)>=0.;
    var axis=s.axes[1];
    if(a.y==b.y && b.y==c.y) {
        axis=s.geometric*select(-1.,1.,entry==(a.y>.5));
    } else if(turn>0. && vertexAt(x).b.w==vertexAt(y).b.w && (a.x==b.x || b.x==c.x || a.x==c.x)) {
        let r=f.normal*select(-f.radial,f.radial,entry);
        h=fiberImpact(axis,view,r,edge,turn);
    } else {
        radius=ribbonRadius;
        var v=f.other*f.u.x-f.edge*f.v.x;
        v-=s.axes[2]*dot(v,s.axes[2]);
        if(dot(v,v)>1.e-24) {
            axis=unit(v)*select(1.,-1.,dot(axis,v)<0.);
            let t=cross(axis,s.axes[2]);
            result.axes[0]=t*select(1.,-1.,dot(t,s.axes[0])<0.);
        }
    }
    result.front=entry;result.axes[1]=axis;
    result.strand=vec2f(clamp(h,-1.,1.),select(-radius,radius,entry));
    result.base=saturate(s.base);
    result.rough=saturate(s.rough);
    result.metal=0.;
    return result;
}
fn fiberOrigin(s:Surface,d:vec3f)->vec3f {
    let bias=max(1.,peak(abs(s.point)))/1048576.;
    return s.point+s.geometric*select(bias,-bias,dot(d,s.geometric)<0.);
}
// Skip only the opposite face of this chord; another hair can be part
// of this same mesh and must still block both direct and bounced rays.
fn fiberExit(s:Surface,id:u32,r:Ray,t:f32,end:f32,mask:u32)->f32 {
    let radius=s.strand.y;
    if(radius==0. || abs(radius)==ribbonRadius || dot(r.d,s.geometric)>=0.) {return 0.;}
    let reach=3.*abs(radius)/max(.01,length(cross(r.d,s.axes[1])));
    let h=intersect(r,t,select(mask,nearestShadow,mask==2u),min(reach,end));
    if(h.id!=id) {return 0.;}
    if((dot(face(h,t).g,r.d)<0.)==(radius>0.)) {return 0.;}
    return min(end,h.t+max(1./524288.,h.t/262144.));
}
struct HairChord {
    tt:vec3f, trt:vec3f, tail:vec3f, fr:f32, offset:f32, step:f32,
}
struct Fiber {
    axis:vec3f, radial:vec3f, optical:vec3f, normal:vec3f, bulk:vec3f,
    ratio:f32, variance:f32, sine:f32, cosine:f32, scale:f32, clip:f32,
    transverse:f32, diffuse:f32, panels:u32, weights:vec4f, hit:HairChord,
}
fn fiberChord(f:Fiber,h:f32)->HairChord {
    let t=h*f.ratio;
    let c=f.cosine*sqrt(saturate(1.-h*h));
    let fr=dielectric(c,1./1.55,sqrt(saturate(1.-(1.-c*c)/sq(1.55))));
    let beam=exp(f.optical*sqrt(1.-t*t));let bounce=fr*beam;
    let tt=sq(1.-fr)*beam;let trt=tt*bounce;
    return HairChord(tt,trt,trt*bounce/max(1.-bounce,vec3f(1.e-10)),fr,-2.*asin(h),pi+2.*asin(t));
}
fn fiberEnergy(c:HairChord)->vec4f {return vec4f(c.fr,luma(c.tt),luma(c.trt),luma(c.tail));}
fn fiberPower(c:HairChord,d:vec4f)->vec3f {return c.fr*d.x+c.tt*d.y+c.trt*d.z+c.tail*d.w;}
fn fiberPanel(a:f32,w:f32)->vec4f {
    let t=a+w*(.5+vec2f(-.5,.5)*inverseSqrt(3.));
    let s=cos(t);
    return vec4f(sin(t),s*((sin(a+w)-sin(a))/(s.x+s.y)));
}
fn fiberCenters(c:HairChord)->vec3f {return c.offset+c.step*vec3f(0,1,2);}
fn fiberEscape(angle:vec3f,v:f32)->vec3f {
    let mu=max(angle,vec3f(0));
    return mu/max(mu+v,vec3f(1.e-10));
}
fn escapedWeight(f:Fiber,c:HairChord)->vec4f {
    let v=f.transverse;let s=sqrt(saturate(1.-v*v));
    var mass=vec3f(0);
    for(var j=0u;j<16u;j++) {
        let q=mix(f.clip,1.-f.clip,(f32(j)+.5)/16.);
        let phi=fiberCenters(c)+f.scale*log(q/(1.-q));
        let x=v*cos(phi);let y=s*sin(phi);
        mass+=fiberEscape(x+y,v)+fiberEscape(x-y,v);
    }
    let tail=.5-v/pi*select(1.,log((1.+s)/max(v,1.e-10))/s,s>0.);
    return vec4f(mass/32.,tail);
}
fn fiberFinish(s:Surface,view:vec3f,n:f32)->Fiber {
    var f:Fiber;
    f.axis=s.axes[1];
    f.radial=fiberRadial(f.axis,view);
    f.sine=clamp(dot(view,f.axis),-1.,1.);
    f.cosine=sqrt(saturate(1.-sq(f.sine)));
    let ct=sqrt(1.-sq(f.sine/1.55));
    f.ratio=f.cosine/(1.55*ct);
    f.scale=.626657069*(.265*n+1.194*n*n+5.372*pow(n,22.));
    f.clip=1./(1.+exp(pi/f.scale));
    let d=5.969+n*(-.215+n*(2.532+n*(-10.73+n*(5.574+.245*n))));
    let a=log(max(s.base,vec3f(1.e-10)))/d;
    f.optical=-a*a*(2./ct);
    let b=clamp(s.rough,.04,1.);
    f.variance=sq(.726*b+.812*b*b+3.7*pow(b,20.));
    if(abs(s.strand.y)!=ribbonRadius) {
        f.hit=fiberChord(f,s.strand.x);
        f.weights=fiberEnergy(f.hit);
    } else {
        f.normal=s.axes[2];
        f.transverse=saturate(dot(f.radial,f.normal));
        f.panels=max(8u,u32(ceil(.5*pi/f.scale)));
        let width=.5*pi/f32(f.panels);
        for(var i=0u;i<f.panels;i++) {
            let q=fiberPanel(f32(i)*width,width);
            for(var j=0u;j<2u;j++) {
                let c=fiberChord(f,q[j]);
                let share=escapedWeight(f,c);
                f.weights+=q[j+2u]*share*fiberEnergy(c);
                f.bulk+=q[j+2u]*fiberPower(c,1.-share);
            }
        }
        f.bulk*=s.base;
        f.diffuse=luma(f.bulk);
    }
    let total=dot(f.weights,vec4f(1))+f.diffuse;
    f.weights/=total;f.diffuse/=total;
    return f;
}
fn fiberI0e(x:f32)->f32 {
    if(x<8.) {
        var sum=1.;var term=1.;
        for(var k=1u;k<=14u;k++) {
            term*=.25*x*x/f32(k*k);
            sum+=term;
        }
        return sum*exp(-x);
    }
    let y=.125/x;
    return inverseSqrt(tau*x)*(1.+y*(1.+y*(4.5+y*(37.5+y*459.375))));
}
fn fiberMean(f:Fiber,i:u32)->vec2f {
    let shift=vec4f(-2,1,4,0)[i]*(pi/60.);
    return vec2f(f.cosine*sin(shift)-f.sine*cos(shift),abs(f.cosine*cos(shift)+f.sine*sin(shift)));
}
fn fiberVariance(f:Fiber,i:u32)->f32 {return f.variance*vec4f(1.,.25,4.,4.)[i];}
fn logistic(f:Fiber,angle:vec3f)->vec3f {
    let x=angle-tau*round(angle/tau);
    let e=exp(-abs(x)/f.scale);
    return e/(f.scale*(1.+e)*(1.+e)*(1.-2.*f.clip));
}
fn fiberPair(f:Fiber,c:HairChord,m:vec4f,phi:f32)->vec3f {
    let n=.5*(logistic(f,phi-fiberCenters(c))+logistic(f,-phi-fiberCenters(c)));
    return fiberPower(c,m*vec4f(n,.5/pi));
}
fn fiberEval(f:Fiber,d:vec3f)->Eval {
    let nl=dot(f.normal,d);
    if(f.panels!=0u && nl<=0.) {return Eval();}
    let si=clamp(dot(f.axis,d),-1.,1.);let ci=sqrt(saturate(1.-si*si));
    var phi=0.;
    if(ci>0.) {phi=atan2(dot(cross(f.axis,f.radial),d),dot(f.radial,d));}
    var m=vec4f(0);
    for(var i=0u;i<4u;i++) {
        let v=fiberVariance(f,i);
        let mean=fiberMean(f,i);
        let delta=vec2f(si,ci)-mean;
        m[i]=fiberI0e(ci*mean.y/v)*exp(-.5*dot(delta,delta)/v)/(v*(1.-exp(-2./v)));
    }
    if(f.panels==0u) {
        let n=logistic(f,phi-fiberCenters(f.hit));
        let density=m*vec4f(n,.5/pi);
        return Eval(vec3f(0),fiberPower(f.hit,density),dot(f.weights,density));
    }
    var single=vec3f(0);
    let width=.5*pi/f32(f.panels);
    for(var i=0u;i<f.panels;i++) {
        let q=fiberPanel(f32(i)*width,width);
        single+=q.z*fiberPair(f,fiberChord(f,q.x),m,phi);
        single+=q.w*fiberPair(f,fiberChord(f,q.y),m,phi);
    }
    let share=nl/(nl+ci*f.transverse);
    return Eval(vec3f(0),single*share+f.bulk*(nl/pi),(dot(f.weights,m)+nl*f.diffuse)/pi);
}
fn fiberScatter(f:Fiber,u:vec3f)->vec3f {
    if(u.z<f.diffuse) {
        let xy=disk(u.x,u.y);
        return sqrt(1.-u.y)*f.normal+xy.x*f.axis+xy.y*cross(f.axis,f.normal);
    }
    var i=0u;
    var z=u.z-f.diffuse;
    while(i<3u && z>=f.weights[i]) {z-=f.weights[i];i++;}
    let q=saturate(z/max(1.e-20,f.weights[i]));
    let v=fiberVariance(f,i);let mu=fiberMean(f,i);
    let c=clamp(1.+v*log(max(1.e-30,mix(exp(-2./v),1.,u.x))),-1.,1.);
    let si=clamp(mu.x*c+mu.y*sqrt(saturate(1.-c*c))*cos(tau*u.y),-1.,1.);
    var phi=tau*q;
    if(f.panels>0u) {phi=(q-.5)*pi;}
    else if(i<3u) {
        let t=f.clip+(1.-2.*f.clip)*min(q,1.-q);
        let a=f.scale*log(max(1.e-30,t)/(1.-t));
        phi=f.hit.offset+f32(i)*f.hit.step+clamp(select(-a,a,q<.5),-pi,pi);
    }
    let r=select(f.radial,f.normal,f.panels>0u);
    return si*f.axis+sqrt(saturate(1.-si*si))*(cos(phi)*r+sin(phi)*cross(f.axis,r));
}
