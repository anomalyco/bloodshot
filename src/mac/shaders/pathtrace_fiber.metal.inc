// All directions point out. Elevation is positive toward the tip (+V),
// azimuth about V from the projected view. The triangle already paid for
// projected coverage. Evaluate per d(sin theta)d(phi), without a cosine.
struct Response {
    float3 diffuse, gloss;
    float pdf;
};
// A sweep resolves one chord. A tangent ribbon stands for a bed of
// parallel fibres, not one cylinder as wide as the lock. Its radius tag
// is positive (a fibre hit), with no representable exit wall to skip.
constant float ribbon_radius=0x1p-126f;
struct Chord {
    float3 tt,trt,tail;
    float F,offset,step;
};
struct Fiber {
    float3 radial, optical;
    float ratio,v,sine,cosine,scale,clip;
    uint panels;
    float4 weights;
    float3 normal, bulk;
    float transverse,diffuse,globalShare;
    Chord hit;
};
float3 fiber_radial(float3 axis,float3 view) {
    float3 x=cross(axis,view);
    return dot(x,x)>1e-14f ? normalize(cross(x,axis)) : basis_x(axis);
}

// The physical cylinder has uniform projected impact parameter h in
// [-1,1]. The hit already paid the polygon's actual coverage. A comb's
// triangular cross section, for example, can project to [-1,.5] or
// [-.866,.866]. Leaving h in those intervals steers the shine as the
// ring rolls. Condition on the visible chord, preserving its ordering.
float fiber_impact(float3 axis,float3 view,float3 radial,float3 edge,float turn) {
    float3 side=cross(fiber_radial(axis,view),axis);
    float h=dot(radial,side);
    float3 face=cross(axis,edge);
    float size=dot(face,face);
    if (!(size>1e-30f && size<1e36f) || turn<=0x1p-23f) return h;
    face*=copysign(rsqrt(size),dot(face,radial));
    // For a regular ring the support in each direction belongs to
    // the nearest vertex. The facet bisects a vertex pair.
    float step=2*asin(min(.5f*turn,sin(pi/3)));
    float a=acos(clamp(dot(side,face),-1.f,1.f));
    float2 angle=float2(a,pi-a)-.5f*step;
    float2 reach=cos(angle-step*rint(angle/step));
    return (2*h+reach.y-reach.x)/(reach.x+reach.y);
}

// Chiang et al., A Practical and Controllable Hair and Fur Model for
// Production Path Tracing (2016), sections 3-4. Use a unit-radius cylinder.
Chord fiber_chord(Fiber f,float h) {
    Chord c;
    h=clamp(h,-1.f,1.f);
    float gt=h*f.ratio;
    c.F=dielectric_boundary(f.cosine*sqrt(saturate(1-h*h)),1/1.55f).reflectance;
    c.offset=-2*asin(h);
    c.step=pi+2*asin(gt);
    float3 T=exp(f.optical*sqrt(1-gt*gt));
    float3 ft=c.F*T;
    c.tt=sq(1-c.F)*T;
    c.trt=c.tt*ft;
    // At exact grazing all energy is R, even when T=1.
    c.tail=c.trt*ft/max(1-ft,1e-10f);
    return c;
}
float4 fiber_energy(Chord c) {
    return float4(c.F,lum(c.tt),lum(c.trt),lum(c.tail));
}
float3 fiber_power(Chord c,float4 d) {
    return c.F*d.x+c.tt*d.y+c.trt*d.z+c.tail*d.w;
}

// A ray through an unresolved row of cylinders is uniform in h, not
// in surface angle. Pair +/- h. Two Gauss nodes per angular panel,
// weighted by cos(gamma) and normalized to its exact projected width.
float4 fiber_panel(float lo,float width) {
    float2 gamma=lo+width*(.5f+float2(-.5f,.5f)*rsqrt(3.f));
    float2 w=cos(gamma);
    w*=(sin(lo+width)-sin(lo))/(w.x+w.y);
    return float4(sin(gamma),w);
}

// A ribbon bounds a deep bed of aligned fibres. Extinction along a ray
// is proportional to |axis x ray|, so per unit depth it is k/mu, where
// mu is the cosine in the transverse plane. Integrating over the first
// collision depth gives single-scatter escape mu_i/(mu_i+mu_o). The
// unknown packing density k cancels. No extra cosine on this term.
float3 fiber_escape(float3 mu,float view) {
    mu=max(mu,0.f);
    return mu/max(mu+view,1e-10f);
}
float4 fiber_escaped(Fiber f,Chord c) {
    // Average escape over the trimmed logistic CDF and both signs of
    // h. Elevation integrates to one. The uniform tail integrates in
    // closed form: 1/2 - mu*atanh(sin psi)/(pi*sin psi).
    float v=f.transverse;
    float s=sqrt(saturate(1-v*v));
    float3 centers=c.offset+float3(0,1,2)*c.step;
    float3 cc, sc=sincos(centers,cc);
    float3 mass=0;
    // q_{15-j} = 1 - q_j, so logit(q_{15-j}) = -logit(q_j); pair +/- d via angle addition.
    [[unroll(1)]] for (uint j=0;j<8;j++) {
        float q=mix(f.clip,1-f.clip,(float(j)+.5f)/16);
        float d=f.scale*log(q/(1-q));
        float cd, sd=sincos(d,cd);
        float3 a=cc*cd, b=sc*sd, p=sc*cd, r=cc*sd;
        float3 xp=v*(a-b), yp=s*(p+r), xm=v*(a+b), ym=s*(p-r);
        mass+=fiber_escape(xp+yp,v)+fiber_escape(xp-yp,v)
             +fiber_escape(xm+ym,v)+fiber_escape(xm-ym,v);
    }
    float tail=.5f-v/pi*(s>0 ? log((1+s)/max(v,1e-10f))/s : 1.f);
    return float4(mass/32,tail);
}

Fiber fiber_finish(float3 axis,float3 view,float h,float3 normal,bool ribbon,
                   float3 color,float beta,float n,bool dual) {
    Fiber f={};
    f.radial=fiber_radial(axis,view);
    f.sine=clamp(dot(view,axis),-1.f,1.f);
    f.cosine=sqrt(saturate(1-sq(f.sine)));
    float ct=sqrt(1-sq(f.sine/1.55f));
    f.ratio=f.cosine/(1.55f*ct);
    n=clamp(n,.04f,1.f);
    // PBRT 4e sec 9.9 scales Chiang Eq 8 by sqrt(pi/8).
    f.scale=.626657069f*(.265f*n+1.194f*n*n+5.372f*powr(n,22.f));
    float clipExp=exp(-pi/f.scale);
    f.clip=clipExp/(1.f+clipExp);
    float d=5.969f+n*(-.215f+n*(2.532f+n*(-10.73f+n*(5.574f+.245f*n))));
    float3 a=log(max(color,1e-10f))/d;
    f.optical=-a*a*(2/ct);
    float b=clamp(beta,.04f,1.f);
    f.v=sq(.726f*b+.812f*b*b+3.7f*powr(b,20.f));
    if (!ribbon) {
        f.hit=fiber_chord(f,h);
        if (dual) {
            // Zinke et al. (2008), two-stream approximation. Move part
            // of TT into neighbouring fibres, leaving R and TRT sharp.
            // Two additional cortex crossings suppress the broad lobe
            // for dark fibres. The two terms sum to the original TT.
            // Use one split probability for RGB: separate channel-wise
            // weights would shift the hue of the remaining narrow TT.
            float a=saturate(lum(exp(f.optical)));
            f.bulk=f.hit.tt*(.75f*a*a);
            f.hit.tt-=f.bulk;
            f.diffuse=lum(f.bulk);
            // Sum repeated forward events, then one backward event.
            // Split the return equally between the two hemispheres.
            f.globalShare=.5f*.07f*a/(1-.93f*a);
        }
        f.weights=fiber_energy(f.hit);
    } else {
        f.normal=normal;
        f.transverse=saturate(dot(f.radial,normal));
        // Resolve the narrowest azimuthal peak in gamma=asin(h). Keep
        // eight panels for the Fresnel rise even on rough fibres.
        f.panels=min(256u,max(8u,uint(ceil(.5f*pi/f.scale))));
        float width=.5f*pi/f.panels;
        [[unroll(1)]] for (uint i=0;i<f.panels;i++) {
            float4 q=fiber_panel(i*width,width);
            for (uint j=0;j<2;j++) {
                Chord c=fiber_chord(f,q[j]);
                float4 escaped=fiber_escaped(f,c);
                f.weights+=q[j+2]*escaped*fiber_energy(c);
                f.bulk+=q[j+2]*fiber_power(c,1-escaped);
            }
        }
        // Trapped light encounters the bundle again. Close higher-order
        // transport with its authored linear reflectance, once. A clear
        // bundle returns all trapped energy in the white furnace.
        f.bulk*=color;
        f.diffuse=lum(f.bulk);
    }
    float total=dot(f.weights,float4(1))+f.diffuse;
    f.weights/=total;
    f.diffuse/=total;
    return f;
}

// Scaled I0(x) exp(-x). Sum (x/2)^(2k)/(k!)^2 for small arguments;
// large arguments use the asymptotic series, never form exp(+x).
float fiber_i0e(float x) {
    if (x<8) {
        float sum=1,term=1;
        for (int k=1;k<=14;k++) {
            term*=.25f*x*x/float(k*k);
            sum+=term;
        }
        return sum*exp(-x);
    }
    float y=.125f/x;
    return rsqrt(2*pi*x)*(1+y*(1+y*(4.5f+y*(37.5f+y*459.375f))));
}

// Marschner's R shifts rootward, TT and TRT toward the tip. Fold
// past the poles. The sampler and evaluator share the shifted means.
float2 fiber_mean(Fiber f,uint p) {
    const float4 shifts=float4(-2,1,4,0)*(pi/60);
    float shift=shifts[p];
    return float2(f.cosine*sin(shift)-f.sine*cos(shift),
                  abs(f.cosine*cos(shift)+f.sine*sin(shift)));
}
float fiber_variance(Fiber f,uint p) {
    return f.v*float4(1,.25f,4,4)[p];
}
float3 fiber_N(Fiber f,float3 angle) {
    float3 x=angle-2*pi*rint(angle/(2*pi));
    float3 e=exp(-abs(x)/f.scale);
    return e/(f.scale*(1+e)*(1+e)*(1-2*f.clip));
}
float3 fiber_pair(Fiber f,Chord c,float4 M,float phi) {
    float3 centers=c.offset+float3(0,1,2)*c.step;
    float3 N=.5f*(fiber_N(f,phi-centers)+fiber_N(f,-phi-centers));
    return fiber_power(c,M*float4(N,.5f/pi));
}
// Local forward scatter about the incident ray (cos^3, integral pi/2)
// plus global isotropic return. Both integrate to one over solid angle.
float3 fiber_forward(Fiber f,float3 axis) {
    return -(f.radial*f.cosine+axis*f.sine);
}
float fiber_phase(Fiber f,float3 axis,float3 light) {
    float mu=saturate(dot(fiber_forward(f,axis),light));
    return mix(2*mu*mu*mu,.25f,f.globalShare)/pi;
}
Response fiber_evaluate(Fiber f,float3 axis,float3 light) {
    float nl=dot(f.normal,light);
    if (f.panels && nl<=0) return Response{float3(0),float3(0),0};
    float si=clamp(dot(axis,light),-1.f,1.f);
    float ci=sqrt(saturate(1-si*si));
    float px=dot(f.radial,light), py=dot(cross(axis,f.radial),light);
    float phi=(ci>0 && (px!=0 || py!=0)) ? atan2(py,px) : 0.f;
    float4 M;
    [[unroll(1)]] for (uint p=0;p<4;p++) {
        float v=fiber_variance(f,p);
        float2 mean=fiber_mean(f,p);
        // d'Eon et al. (2011), Eq. 7, as a scaled Bessel times a
        // squared chord exponential. No cancellation for sharp lobes.
        float2 delta=float2(si,ci)-mean;
        M[p]=fiber_i0e(ci*mean.y/v)*exp(-.5f*dot(delta,delta)/v)/(v*(1-exp(-2/v)));
    }
    if (!f.panels) {
        float3 centers=f.hit.offset+float3(0,1,2)*f.hit.step;
        float4 d=M*float4(fiber_N(f,phi-centers),.5f/pi);
        float phase=f.diffuse>0 ? fiber_phase(f,axis,light) : 0.f;
        return Response{float3(0),fiber_power(f.hit,d)+f.bulk*phase,dot(f.weights,d)+f.diffuse*phase};
    }
    float3 single=0;
    float width=.5f*pi/f.panels;
    [[unroll(1)]] for (uint i=0;i<f.panels;i++) {
        float4 q=fiber_panel(i*width,width);
        single+=q.z*fiber_pair(f,fiber_chord(f,q.x),M,phi);
        single+=q.w*fiber_pair(f,fiber_chord(f,q.y),M,phi);
    }
    float escape=nl/(nl+ci*f.transverse);
    float3 value=single*escape+f.bulk*(nl/pi);
    // Sample each surviving order on its longitudinal cone with uniform
    // visible azimuth. The diffuse closure uses a cosine hemisphere.
    float pdf=(dot(M,f.weights)+nl*f.diffuse)/pi;
    return Response{float3(0),value,pdf};
}

float3 fiber_scatter(Fiber f,float3 axis,float3 u) {
    if (u.z<f.diffuse) {
        float a=2*pi*u.x;
        if (!f.panels) {
            float3 dir=fiber_forward(f,axis);
            float3 t=basis_x(dir);
            float mu=u.z<f.diffuse*f.globalShare ? 2*u.y-1 : sqrt(sqrt(u.y));
            return mu*dir+sqrt(saturate(1-mu*mu))*(cos(a)*t+sin(a)*cross(dir,t));
        }
        return sqrt(1-u.y)*f.normal+sqrt(u.y)*(cos(a)*axis+sin(a)*cross(axis,f.normal));
    }
    // Recycle the conditional position inside the chosen order's mass
    // as an independent azimuth variate. No fourth random dimension.
    uint p=0;
    float target=u.z-f.diffuse;
    while (p<3 && target>=f.weights[p]) {
        target-=f.weights[p];
        ++p;
    }
    float q=saturate(target/max(1e-20f,f.weights[p]));
    float v=fiber_variance(f,p);
    float2 mean=fiber_mean(f,p);
    float c=clamp(1+v*log(max(1e-30f,mix(exp(-2/v),1.f,u.x))),-1.f,1.f);
    float si=clamp(mean.x*c+mean.y*sqrt(saturate(1-c*c))*cos(2*pi*u.y),-1.f,1.f);
    float phi=2*pi*q;
    if (f.panels) phi=(q-.5f)*pi;
    else if (p<3) {
        float tail=f.clip+(1-2*f.clip)*min(q,1-q);
        float a=f.scale*log(max(1e-30f,tail)/(1-tail));
        phi=f.hit.offset+p*f.hit.step+clamp(q<.5f ? a : -a,-pi,pi);
    }
    float3 center=f.panels ? f.normal : f.radial;
    float3 radial=cos(phi)*center+sin(phi)*cross(axis,center);
    return si*axis+sqrt(saturate(1-si*si))*radial;
}
