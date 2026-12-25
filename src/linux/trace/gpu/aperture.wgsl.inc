// Approximate solid-angle sampling for near orthogonal panels. Match
// aperture.h. All probabilities here are relative to uniform area.
struct Portal {u:vec3f,v:vec3f,w:f32,h:f32,x:f32,y:f32,z:f32,warp:f32,}
fn portal(m:Object,p:vec3f)->Portal {
    let x=m.x.xyz;
    let y=m.y.xyz;
    let d=m.offset.xyz-p;
    let w2=dot(x,x);let h2=dot(y,y);
    let r2=.25*max(w2,h2);
    let z=abs(dot(m.z.xyz,d));
    if(z*z>=r2 || abs(dot(x,y))>1.e-5*m.nx.w) {return Portal();}
    let w=sqrt(w2);let h=sqrt(h2);
    let u=x/w;let v=y/h;
    let a=dot(u,d);let b=dot(v,d);
    let d2=z*z+sq(max(0.,abs(a)-.5*w))+sq(max(0.,abs(b)-.5*h));
    if(d2>=r2) {return Portal();}
    return Portal(u,v,w,h,a,b,z,min(1.,1.5*(1.-d2/r2)));
}
fn stripX(l:Portal)->f32 {
    let y=max(0.,abs(l.y)-.5*l.h);
    return l.warp/max(.02*l.w,sqrt(l.z*l.z+y*y));
}
fn stripY(l:Portal,x:f32)->f32 {
    return l.warp/max(.02*l.h,sqrt(l.z*l.z+x*x));
}
// F(v)=v/(1+k|v|); cancel terms explicitly when the interval doesn't
// cross zero. The same warps must apply to both directions of MIS.
fn panelStrip(x:f32,w:f32,k:f32,u:f32)->vec2f {
    let a=x-.5*w;let b=x+.5*w;
    let left=1.+k*abs(a);let right=1.+k*abs(b);
    if(a>=0. || b<=0.) {
        let t=right+u*(left-right);
        return vec2f(a+u*w*(left/t),t*t/(left*right));
    }
    let low=a/left;let delta=b/right-low;
    let q=low+u*delta;let den=1.-k*abs(q);
    return vec2f(clamp(q/den,a,b),w*den*den/delta);
}
fn panelRatio(x:f32,w:f32,k:f32,v:f32)->f32 {
    let a=x-.5*w;let b=x+.5*w;
    let left=1.+k*abs(a);let right=1.+k*abs(b);
    var jac=left*right;
    if(a<0. && b>0.) {jac=w/(b/right-a/left);}
    return jac/sq(1.+k*abs(v));
}
fn portalDensity(m:Object,r:Ray,t:f32)->f32 {
    let l=portal(m,r.o);
    if(l.w==0.) {return 1.;}
    let x=dot(r.d*t,l.u);let y=dot(r.d*t,l.v);
    return panelRatio(l.x,l.w,stripX(l),x)*panelRatio(l.y,l.h,stripY(l,x),y);
}
fn portalDraw(m:Object,p:vec3f,a:f32,b:f32)->vec4f {
    let l=portal(m,p);
    if(l.w==0.) {return vec4f(m.offset.xyz+(a-.5)*m.x.xyz+(b-.5)*m.y.xyz,1.);}
    let x=panelStrip(l.x,l.w,stripX(l),a);
    let y=panelStrip(l.y,l.h,stripY(l,x.x),b);
    return vec4f(m.offset.xyz+(x.x-l.x)*l.u+(y.x-l.y)*l.v,x.y*y.y);
}
