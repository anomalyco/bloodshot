// Value noise and participating Air3D transmittance (mirrors transport.h:pt_noise
// and air.c:pt_chord/pt_density/pt_comb/rim_integral/pt_air). Single-scattering
// shafts are composited afterward by pt_shafts() in integrate_render.h.
float ptNoise(vec3 p) {
    vec3 a=floor(p),u=p-a;
    u=u*u*(3.-2.*u);
    ivec3 c=ivec3(clamp(a,vec3(-2.e9),vec3(2.e9)));
    uint k=uint(c.x)+379u*uint(c.y)+104729u*uint(c.z);
    vec4 lo=vec4(number(hash32(k)),number(hash32(k+1u)),number(hash32(k+379u)),number(hash32(k+380u)));
    k+=104729u;
    vec4 hi=vec4(number(hash32(k)),number(hash32(k+1u)),number(hash32(k+379u)),number(hash32(k+380u)));
    vec4 q=lo+u.z*(hi-lo);
    vec2 rows=q.xz+u.x*(q.yw-q.xz);
    return mix(rows.x,rows.y,u.y);
}
float airRim(vec3 p) {
    vec3 x=1.-abs(p-cam.box.xyz)/cam.extent.xyz;
    vec3 fade=smoothstep(vec3(0),vec3(cam.extent.w),x);
    return fade.x*fade.y*fade.z;
}
vec3 airBillow(vec3 q,float t) {
    vec3 p=q*1.51+vec3(.19,-.14,.11)*t;
    vec3 v=cos(p.yzx+.73*sin(p.zxy))-sin(p.zxy-.57*cos(p.yzx));
    vec3 b=q+v*.46+vec3(.13,-.106,.048)*t;
    return b+.18*sin(b.zxy*3.04+cos(b.yzx*2.37+.13*t));
}
float airDensity(vec3 p) {
    float fade=1.;
    if (cam.box.w>0. && cam.extent.w!=0.) fade=airRim(p);
    if (cam.dust.y==0. || fade==0.) return fade;
    vec3 q=airBillow(p*cam.dust.z,cam.dust.w);
    float f=.59*ptNoise(q)+.275*ptNoise(q*2.71)+.135*ptNoise(q*6.31);
    float smoke=.20+1.40*smoothstep(.26,.73,f)+.42*exp(-abs(f-.49)*24.);
    return fade*mix(1.,smoke,cam.dust.y);
}
// Exact 5-point Gauss quadrature per interval between the six inner feather faces.
float airFeatherIntegral(vec3 p,vec3 delta) {
    vec3 halfSize=cam.extent.xyz*(1.-cam.extent.w),o=cam.box.xyz-p;
    float cuts[8]=float[](0.,1.,0.,0.,0.,0.,0.,0.);
    uint count=2u;
    for (int i=0;i<3;i++) {
        if (abs(delta[i])<=1.e-24) continue;
        for (int s=-1;s<=1;s+=2) {
            float t=(o[i]+float(s)*halfSize[i])/delta[i];
            if (t<=0. || t>=1.) continue;
            uint j=count++;
            while (j>0u && cuts[j-1u]>t) { cuts[j]=cuts[j-1u]; j--; }
            cuts[j]=t;
        }
    }
    float total=0.;
    for (uint j=1u;j<count;j++) {
        vec3 m=p+delta*((cuts[j]+cuts[j-1u])*.5);
        float arc=cuts[j]-cuts[j-1u];
        vec3 a=.269234655*arc*delta,b=.453089923*arc*delta;
        total+=arc*(.284444444*airRim(m)+.239314335*(airRim(m-a)+airRim(m+a))+
                    .118463443*(airRim(m-b)+airRim(m+b)));
    }
    return total;
}
// Shifted comb with endpoint control and stochastic Taylor remainder (Kettunen et al. 2021).
float airComb(vec3 origin,vec3 delta,float depth,uint seed,uint taps) {
    if (depth==0.) return 1.;
    uint order=hash32(seed^0x392c814bu);
    float ends=airDensity(origin+delta)-airDensity(origin);
    float survival=clamp(depth*.15,1./64.,.1);
    bool correct=number(hash32(order))<survival;
    vec3 pivot=vec3(0),product=vec3(0),series=vec3(0);
    for (uint k=0u;k<64u;k++) {
        float shift=number(hash32(seed+0x9e3779b9u*(k+1u)));
        float sum=(.5-shift)*ends;
        for (uint j=0u;j<taps;j++) sum+=airDensity(origin+delta*((float(j)+shift)/float(taps)));
        float y=sum!=0. ? -depth*(sum/float(taps)) : 0.;
        if (!correct) return exp(y);
        if (k<2u) { pivot[k]=y; continue; }
        if (k==2u) {
            pivot.z=y;
            vec3 a=pivot.yzx-pivot,b=pivot.zxy-pivot;
            float scale=.5/survival;
            product=scale*a*b;
            series=1.+scale*(a+b)+product;
        } else {
            product*=.5*(y-pivot);
            series+=product;
        }
        if (number(hash32((order^0x85ebca6bu)+k))*float(k+1u)>=2.) break;
    }
    float acc=0.;
    for (int i=0;i<3;i++) {
        float e=exp(pivot[i]);
        if (e>0.) acc+=e*series[i];
    }
    return acc/3.;
}
vec2 airChord(vec3 p,vec3 d,float dist) {
    float start=0.,end=min(dist,cam.air.w);
    if (cam.box.w>0.) {
        vec3 q=cam.box.xyz-p;
        for (int i=0;i<3;i++) {
            if (abs(d[i])<1.e-24) {
                if (abs(q[i])>cam.extent[i]) return vec2(0);
                continue;
            }
            float a=(q[i]-cam.extent[i])/d[i],b=(q[i]+cam.extent[i])/d[i];
            start=max(start,min(a,b));
            end=min(end,max(a,b));
        }
    }
    return vec2(start,end-start);
}
float airAttenuation(vec3 p,vec3 d,float dist,uint seed) {
    if (!hasAir || cam.air.x+cam.air.y<=0.) return 1.;
    vec2 h=airChord(p,d,dist);
    if (!(h.y>0.)) return 1.;
    float depth=(cam.air.x+cam.air.y)*h.y;
    if (cam.dust.y==0.) {
        if (cam.box.w>0. && cam.extent.w!=0.) depth*=airFeatherIntegral(p+d*h.x,d*h.y);
        return exp(-depth);
    }
    uint n=uint(clamp(ceil(min(h.y*cam.dust.z,22.*depth*max(cam.dust.y,cam.extent.w))),2.,8.));
    return airComb(p+d*h.x,d*h.y,depth,seed,n);
}
float fogExtAt(uint i) { return uintBitsToFloat(cam.tree[cam.extBase-16u+i]); }
vec3 envCamGain() { return vec3(fogExtAt(13u),fogExtAt(14u),fogExtAt(15u)); }
vec4 fogExt3() { return vec4(fogExtAt(0u),fogExtAt(1u),fogExtAt(2u),fogExtAt(3u)); }
vec2 fogExt4() { return vec2(fogExtAt(4u),fogExtAt(5u)); }
vec4 airExt0() { return vec4(fogExtAt(6u),fogExtAt(7u),fogExtAt(8u),fogExtAt(9u)); }
vec2 airExt1() { return vec2(fogExtAt(10u),fogExtAt(11u)); }
vec4 loopPhaseWeights(float timeS,float loopHz) {
    float period=1./loopHz,x=timeS*loopHz;
    float u0=x-floor(x),u1=u0+.5;
    u1-=floor(u1);
    float s=sin(pi*u0),w0=s*s;
    return vec4(u0*period,u1*period,w0,1.-w0);
}
float airBillowFbm(vec3 q,float t) {
    vec3 b=airBillow(q,t);
    return .59*ptNoise(b)+.275*ptNoise(b*2.71)+.135*ptNoise(b*6.31);
}
float airDensityWorld(vec3 p) {
    if (!hasFogAirExt) return airDensity(p);
    vec4 a0=airExt0(); vec2 a1=airExt1();
    if (a0.z==0. && a1.x==0.) return airDensity(p);
    float fade=1.;
    if (cam.box.w>0. && cam.extent.w!=0.) fade=airRim(p);
    if (a0.z>0.) {
        float e=-a0.z*max(0.,p.y-a0.w);
        if (e<-80.) return 0.;
        fade*=exp(e);
    }
    if (cam.dust.y==0. || fade<=0.) return fade;
    vec3 q=p*cam.dust.z;
    float f;
    if (a1.x>0.) {
        vec4 lp=loopPhaseWeights(cam.dust.w,a1.x);
        float n0=airBillowFbm(q,lp.x);
        float n1=airBillowFbm(q+vec3(17.3,5.7,-11.9),lp.y);
        f=saturate(.5+(lp.z*(n0-.5)+lp.w*(n1-.5))/sqrt(lp.z*lp.z+lp.w*lp.w));
    } else {
        f=airBillowFbm(q,cam.dust.w);
    }
    float smoke=.20+1.40*smoothstep(.26,.73,f)+.42*exp(-abs(f-.49)*24.);
    return fade*mix(1.,smoke,cam.dust.y);
}
float airExpAboveMean(float k,float a,float b) {
    float u0=-k*a,u1=-k*b,um=max(u0,u1);
    if (um<-80.) return 0.;
    float du=abs(u0-u1);
    float phi=du<1.e-4 ? 1.-.5*du+du*du*(1./6.) : (1.-exp(-min(du,80.)))/du;
    return exp(um)*phi;
}
float airHeightMean(float k,float y0,float y1) {
    if (y0<=0. && y1<=0.) return 1.;
    if (y0>=0. && y1>=0.) return airExpAboveMean(k,y0,y1);
    float s=-y0/(y1-y0);
    if (y0<0.) return s+(1.-s)*airExpAboveMean(k,0.,y1);
    return s*airExpAboveMean(k,y0,0.)+(1.-s);
}
// Mirrors air.c:pt_air_world (called on primary/bounce path segments in
// integrate.glsl and exterior pane/glint segments in pane.glsl; shadow rays keep airAttenuation/pt_air).
float airAttenuationWorld(vec3 p,vec3 d,float dist,uint seed) {
    if (!hasAir || cam.air.x+cam.air.y<=0.) return 1.;
    if (!hasFogAirExt) return airAttenuation(p,d,dist,seed);
    vec4 a0=airExt0(); vec2 a1=airExt1();
    if (a0.z==0. && a1.x==0. && a1.y==0.) return airAttenuation(p,d,dist,seed);
    vec2 h=airChord(p,d,dist);
    if (!(h.y>0.)) return 1.;
    float depth=(cam.air.x+cam.air.y)*h.y;
    if (depth<=0.) return 1.;
    vec3 start=p+d*h.x;
    if (cam.dust.y==0. && !(cam.box.w>0. && cam.extent.w!=0.)) {
        if (a0.z>0.) depth*=airHeightMean(a0.z,start.y-a0.w,start.y+d.y*h.y-a0.w);
        return exp(-max(0.,depth));
    }
    float u=a1.y>0. ? .5 : number(hash32(seed)),sum=0.;
    for (uint i=0u;i<8u;i++)
        sum+=airDensityWorld(start+d*(h.y*((float(i)+u)/8.)));
    return exp(-max(0.,depth*(sum/8.)));
}
