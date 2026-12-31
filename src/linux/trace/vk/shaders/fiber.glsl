// Chiang et al. (2016) cylinder with cuticle shifts and a four-order
// importance sampler (mirrors src/linux/trace/fiber.c and transport.h).
// Sweeps resolve one chord; ribbons integrate over the projected width.
struct HairChord {
    vec3 tt,trt,tail;
    float fr,offset,step;
};
struct Fiber {
    vec3 radial,optical,normal,bulk;
    float ratio,variance,sine,cosine,scale,clip,transverse,diffuse;
    uint panels;
    vec4 weights;
    HairChord hit;
};
// Only one Closure is live per bounce; keep the ~120 B Fiber state out of
// Closure so non-fiber variants drop it completely under specialization.
Fiber activeFiber;

vec3 fiberOrigin(Surface s,vec3 d) {
    float bias=(1./1048576.)*max(1.,peak(abs(s.point)));
    return s.point+s.geometric*(bias*copySign1(dot(d,s.geometric)));
}
vec3 fiberRadial(vec3 axis,vec3 view) {
    vec3 x=cross(axis,view);
    return dot(x,x)>1.e-14 ? unit(cross(x,axis)) : basis(axis)[0];
}
float fiberImpact(vec3 axis,vec3 view,vec3 r,vec3 edge,float turn) {
    vec3 side=cross(fiberRadial(axis,view),axis),facet=cross(axis,edge);
    float h=dot(r,side);
    if (dot(facet,facet)<=0. || turn<=1./8388608.) return h;
    facet=unit(facet)*copySign1(dot(facet,r));
    float st=2.*asin(min(.5*turn,sin(pi/3.)));
    float a=acos(clamp(dot(side,facet),-1.,1.));
    float x=a-.5*st,y=pi-a-.5*st;
    float right=cos(x-st*roundEven(x/st)),left=cos(y-st*roundEven(y/st));
    return (2.*h+left-right)/(right+left);
}
HairChord fiberChord(Fiber f,float h) {
    float t=h*f.ratio,eta=1./1.55;
    float ci=saturate(f.cosine*sqrt(saturate(1.-h*h)));
    float ct=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
    float fr=dielectric(ci,eta,ct);
    vec3 beam=exp(f.optical*sqrt(max(0.,1.-t*t))),bounce=fr*beam;
    vec3 tt=sq(1.-fr)*beam,trt=tt*bounce;
    return HairChord(tt,trt,trt*bounce/max(1.-bounce,vec3(1.e-10)),fr,
                     -2.*asin(clamp(h,-1.,1.)),pi+2.*asin(clamp(t,-1.,1.)));
}
vec4 fiberEnergy(HairChord c) { return vec4(c.fr,luma(c.tt),luma(c.trt),luma(c.tail)); }
vec3 fiberPower(HairChord c,vec4 d) { return c.fr*d.x+c.tt*d.y+c.trt*d.z+c.tail*d.w; }
vec4 fiberPanel(float a,float w) {
    float x=a+w*(.5-.5/sqrt(3.)),y=a+w*(.5+.5/sqrt(3.));
    float k=(sin(a+w)-sin(a))/(cos(x)+cos(y));
    return vec4(sin(x),sin(y),k*cos(x),k*cos(y));
}
vec3 fiberCenters(HairChord c) { return c.offset+c.step*vec3(0,1,2); }
vec3 fiberEscape(vec3 mu,float v) {
    mu=max(mu,vec3(0));
    return mu/max(mu+v,vec3(1.e-10));
}
vec4 fiberEscaped(float v,float s,float tail,HairChord c,float cl[16],float sl[16]) {
    vec3 base=fiberCenters(c),cc=cos(base),sc=sin(base),mass=vec3(0);
    for (uint j=0u;j<16u;j++) {
        float cj=cl[j],sj=sl[j];
        vec3 x=v*(cc*cj-sc*sj),y=s*(sc*cj+cc*sj);
        mass+=fiberEscape(x+y,v)+fiberEscape(x-y,v);
    }
    return vec4(mass/32.,tail);
}
Fiber makeFiber(Surface s,vec3 view,float n) {
    Fiber f;
    f.normal=vec3(0); f.bulk=vec3(0); f.transverse=0.; f.diffuse=0.;
    f.panels=0u; f.weights=vec4(0);
    f.hit=HairChord(vec3(0),vec3(0),vec3(0),0.,0.,0.);
    vec3 axis=s.axes[1];
    f.radial=fiberRadial(axis,view);
    f.sine=clamp(dot(view,axis),-1.,1.);
    f.cosine=sqrt(saturate(1.-sq(f.sine)));
    float ct=sqrt(max(0.,1.-sq(f.sine/1.55)));
    f.ratio=f.cosine/(1.55*ct);
    if (!(n>=.04)) n=.04; else if (n>1.) n=1.;
    f.scale=.626657069*(.265*n+1.194*n*n+5.372*pow(n,22.));
    float ep=pi/f.scale;
    f.clip=ep>88.5 ? 0. : 1./(1.+exp(ep));
    float d=5.969+n*(-.215+n*(2.532+n*(-10.73+n*(5.574+.245*n))));
    vec3 color=max(s.base,vec3(1.e-10));
    vec3 a=log(color)/d;
    f.optical=-a*a*(2./ct);
    float beta=clamp(s.rough,.04,1.);
    f.variance=sq(.726*beta+.812*beta*beta+3.7*pow(beta,20.));
    if (abs(s.strand.y)!=ribbonRadius) {
        f.hit=fiberChord(f,s.strand.x);
        f.weights=fiberEnergy(f.hit);
    } else {
        f.normal=s.axes[2];
        f.transverse=saturate(dot(f.radial,f.normal));
        f.panels=uint(max(8.,ceil(.5*pi/f.scale)));
        float cl[16],sl[16];
        for (uint j=0u;j<16u;j++) {
            float q=mix(f.clip,1.-f.clip,(float(j)+.5)/16.);
            float lg=f.scale*log(q/(1.-q));
            cl[j]=cos(lg); sl[j]=sin(lg);
        }
        float tv=f.transverse,ts=sqrt(saturate(1.-tv*tv));
        float tail=.5-tv/pi*(ts>0. ? log((1.+ts)/max(tv,1.e-10))/ts : 1.);
        float width=.5*pi/float(f.panels);
        for (uint i=0u;i<f.panels;i++) {
            vec4 q=fiberPanel(float(i)*width,width);
            for (int j=0;j<2;j++) {
                HairChord c=fiberChord(f,q[j]);
                vec4 share=fiberEscaped(tv,ts,tail,c,cl,sl);
                f.weights+=q[j+2]*share*fiberEnergy(c);
                f.bulk+=q[j+2]*fiberPower(c,1.-share);
            }
        }
        f.bulk*=s.base;
        f.diffuse=luma(f.bulk);
    }
    float total=dot(f.weights,vec4(1))+f.diffuse;
    f.weights/=total;
    f.diffuse/=total;
    return f;
}
float fiberI0e(float x) {
    if (x<8.) {
        float sum=1.,term=1.;
        for (uint k=1u;k<=14u;k++) {
            float fk=float(k);
            term*=.25*x*x/(fk*fk);
            sum+=term;
        }
        return sum*exp(-x);
    }
    float y=.125/x;
    return (1.+y*(1.+y*(4.5+y*(37.5+y*459.375))))/sqrt(tau*x);
}
vec2 fiberMean(Fiber f,uint order) {
    float shift=vec4(-2,1,4,0)[order]*(pi/60.);
    return vec2(f.cosine*sin(shift)-f.sine*cos(shift),
                abs(f.cosine*cos(shift)+f.sine*sin(shift)));
}
float fiberVariance(Fiber f,uint order) { return f.variance*vec4(1,.25,4,4)[order]; }
vec3 fiberLogistic(Fiber f,vec3 angle) {
    vec3 x=angle-tau*roundEven(angle/tau);
    vec3 e=exp(-abs(x)/f.scale);
    return e/(f.scale*(1.+e)*(1.+e)*(1.-2.*f.clip));
}
vec3 fiberPair(Fiber f,HairChord c,vec4 m,float phi) {
    vec3 ctr=fiberCenters(c);
    vec3 n=.5*(fiberLogistic(f,phi-ctr)+fiberLogistic(f,-phi-ctr));
    return fiberPower(c,m*vec4(n,.5/pi));
}
// Returns (spec.rgb, pdf); fiber diffuse lobe is folded into spec (matte == 0).
vec4 fiberEval(Fiber f,vec3 axis,vec3 d) {
    float nl=dot(f.normal,d);
    if (f.panels!=0u && nl<=0.) return vec4(0);
    float si=clamp(dot(axis,d),-1.,1.),ci=sqrt(saturate(1.-si*si));
    float py=dot(cross(axis,f.radial),d),px=dot(f.radial,d);
    float phi=(ci>0. && (px!=0. || py!=0.)) ? atan(py,px) : 0.;
    vec4 m;
    for (uint i=0u;i<4u;i++) {
        float v=fiberVariance(f,i);
        vec2 mu=fiberMean(f,i);
        float r2=sq(si-mu.x)+sq(ci-mu.y);
        m[i]=fiberI0e(ci*mu.y/v)*exp(-.5*r2/v)/(v*(1.-exp(-2./v)));
    }
    if (f.panels==0u) {
        vec3 n=fiberLogistic(f,phi-fiberCenters(f.hit));
        vec4 dens=m*vec4(n,.5/pi);
        return vec4(fiberPower(f.hit,dens),dot(f.weights,dens));
    }
    vec3 single=vec3(0);
    float width=.5*pi/float(f.panels);
    for (uint i=0u;i<f.panels;i++) {
        vec4 q=fiberPanel(float(i)*width,width);
        single+=q.z*fiberPair(f,fiberChord(f,q.x),m,phi)+q.w*fiberPair(f,fiberChord(f,q.y),m,phi);
    }
    float share=nl/(nl+ci*f.transverse);
    return vec4(single*share+f.bulk*(nl/pi),(dot(f.weights,m)+nl*f.diffuse)/pi);
}
vec3 fiberScatter(Fiber f,vec3 axis,float x,float y,float z) {
    if (z<f.diffuse) {
        vec2 p=disk(x,y);
        return sqrt(max(0.,1.-y))*f.normal+p.x*axis+p.y*cross(axis,f.normal);
    }
    uint order=0u;
    z-=f.diffuse;
    while (order<3u && z>=f.weights[order]) z-=f.weights[order++];
    float q=saturate(z/max(1.e-20,f.weights[order]));
    float v=fiberVariance(f,order);
    vec2 mu=fiberMean(f,order);
    float c=clamp(1.+v*log(max(1.e-30,mix(exp(-2./v),1.,x))),-1.,1.);
    float si=clamp(mu.x*c+mu.y*sqrt(saturate(1.-c*c))*cos(tau*y),-1.,1.);
    float phi=tau*q;
    if (f.panels!=0u) phi=(q-.5)*pi;
    else if (order<3u) {
        float t=f.clip+(1.-2.*f.clip)*min(q,1.-q);
        float a=f.scale*log(max(1.e-30,t)/(1.-t));
        phi=f.hit.offset+float(order)*f.hit.step+clamp(q<.5 ? a : -a,-pi,pi);
    }
    vec3 r=f.panels!=0u ? f.normal : f.radial;
    return si*axis+sqrt(saturate(1.-si*si))*(cos(phi)*r+sin(phi)*cross(axis,r));
}
