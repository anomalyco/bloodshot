// Height-exponential and extended heterogeneous Fog (mirrors air.c:pt_fog and
// air.h:pt_fog_miss). Included after light.glsl so fogHorizonSky can read HDRI.
vec2 fogFbmEval(vec3 q,float t,float foot) {
    vec3 d=q+vec3(.085,-.008,.032)*t;
    d+=.46*(sin(d.zxy*1.15+vec3(.04,-.03,.025)*t)+.5*cos(d.yzx*1.9-.03*t));
    float vis0=1.-smoothstep(.55,1.65,foot);
    float vis1=1.-smoothstep(.55,1.65,foot*2.13);
    float vis2=1.-smoothstep(.55,1.65,foot*4.37);
    float o0=.5,o1=.5,o2=.5,ab0=.5,ab1=.5;
    if (vis0>0.) { o0=mix(.5,ptNoise(d),vis0); ab0=mix(.5,ptNoise(d+vec3(0.,.62,0.)),vis0); }
    if (vis1>0.) { o1=mix(.5,ptNoise(d*2.13),vis1); ab1=mix(.5,ptNoise(d*2.13+vec3(0.,.85,0.)),vis1); }
    if (vis2>0.) { o2=mix(.5,ptNoise(d*4.37),vis2); }
    return vec2(.56*o0+.29*o1+.15*o2,.68*ab0+.32*ab1);
}
vec2 fogFbm(vec3 q,float timeS,float loopHz,float foot) {
    if (loopHz<=0.) return fogFbmEval(q,timeS,foot);
    vec4 lp=loopPhaseWeights(timeS,loopHz);
    vec2 n0=fogFbmEval(q,lp.x,foot);
    vec2 n1=fogFbmEval(q+vec3(17.3,5.7,-11.9),lp.y,foot);
    float inv=1./sqrt(lp.z*lp.z+lp.w*lp.w);
    return vec2(saturate(.5+(lp.z*(n0.x-.5)+lp.w*(n1.x-.5))*inv),
                saturate(.5+(lp.z*(n0.y-.5)+lp.w*(n1.y-.5))*inv));
}
float fogLog1p(float x) {
    return abs(x)<1.e-3 ? x*(1.-x*(.5-x*(1./3.))) : log(max(1.+x,1.e-37));
}
float fogExpm1(float x) {
    return abs(x)<1.e-3 ? x*(1.+x*(.5+x*(1./6.))) : exp(min(x,80.))-1.;
}
float fogAnalyticTau(float density,float falloff,float baseY,vec3 origin,vec3 dir,float ta,float tb) {
    float len=tb-ta;
    if (len<=0.) return 0.;
    if (falloff<=0.) return min(density*len,far);
    float u0=-falloff*(origin.y+ta*dir.y-baseY);
    float u1=-falloff*(origin.y+tb*dir.y-baseY);
    float um=max(u0,u1);
    if (um<-80.) return 0.;
    if (um>80.) return far;
    float du=abs(u0-u1);
    float phi=du<1.e-4 ? 1.-.5*du+du*du*(1./6.) : (1.-exp(-min(du,80.)))/du;
    float base=density*(len*phi);
    if (um>0. && base>=far*exp(-um)) return far;
    return min(base*exp(um),far);
}
// Closed-form inverse of fogAnalyticTau(..., t0, t) = goal for goal in [0, tauTotal].
float fogInvTau(float density,float falloff,float baseY,float originY,float dirY,
                float t0,float t1,float tauTotal,float goal) {
    if (goal<=0.) return t0;
    if (goal>=tauTotal) return t1;
    if (falloff<=0.) return clamp(t0+goal/density,t0,t1);
    float u0=-falloff*(originY+t0*dirY-baseY);
    float u1=-falloff*(originY+t1*dirY-baseY);
    float a=-falloff*dirY,du=abs(u1-u0);
    if (du<1.e-4 || abs(a)<1.e-30) {
        if (max(u0,u1)>80. || tauTotal>=far) return t0;
        return clamp(t0+(goal/tauTotal)*(t1-t0),t0,t1);
    }
    if (a>0.) {
        if (goal<1.e-37) return t0;
        float lc=log(a)+log(goal)-log(max(density,1.e-37));
        if (lc<u0) {
            float d=lc-u0;
            float duT=d<-80. ? 0. : fogLog1p(exp(d));
            return clamp(t0+duT/a,t0,t1);
        }
        float d=u0-lc;
        float u=lc+(d<-80. ? 0. : fogLog1p(exp(d)));
        return clamp(u-u0<=u1-u ? t0+(u-u0)/a : t1+(u-u1)/a,t0,t1);
    }
    float b=-a;
    if (u0>80. || tauTotal>=far) {
        if (goal<1.e-37) return t0;
        float d=log(b)+log(goal)-log(max(density,1.e-37))-u0;
        if (d<-80.) return t0;
        float r=min(exp(min(d,0.)),1.-1.e-7);
        return clamp(t0-fogLog1p(-r)/b,t0,t1);
    }
    float f=saturate(goal/tauTotal);
    float em=du>80. ? 0. : exp(-du);
    float oneMinusEm=du>80. ? 1. : -fogExpm1(-du);
    float r=f*oneMinusEm;
    float duT=r<.5 ? -fogLog1p(-r) : -log(max((1.-f)+f*em,1.e-37));
    return clamp(t0+duT/b,t0,t1);
}
vec3 fogHorizonSky(vec3 dir) {
    vec3 raw=vec3(dir.x,max(dir.y,0.),dir.z);
    float hl=length(raw);
    vec3 hd=hl>1.e-6 ? raw/hl : vec3(0.,1.,0.);
    vec3 sky=cam.sky.xyz;
    if (any(notEqual(cam.dome.xyz,vec3(0.)))) {
        float dy=saturate(hd.y);
        float g=dy>0. ? pow(dy,cam.dome.w) : (cam.dome.w==0. ? 1. : 0.);
        sky+=cam.dome.xyz*g;
    }
    if (cam.envP>0.) {
        if (dir.y<0. && hl>1.e-6) {
            float sp=min(-dir.y*1.8,.36);
            if (sp>=1.e-4) {
                const float wt[5]=float[](.06,.24,.40,.24,.06);
                float stepA=sp*.5;
                vec3 acc=vec3(0.);
                for (int i=0;i<5;i++) {
                    float a=float(i-2)*stepA,ca=cos(a),sa=sin(a);
                    acc+=envRadiance(vec3(hd.x*ca-hd.z*sa,0.,hd.x*sa+hd.z*ca))*wt[i];
                }
                return sky+acc;
            }
        }
        sky+=envRadiance(hd);
    }
    return sky;
}
vec4 fog(Ray r,float t,float walked,float prior) {
    float density=cam.fog0.x,falloff=cam.fog0.y,baseY=cam.fog0.z;
    float start=max(0.,cam.fog0.w-walked),maxOp=cam.fog1.w;
    if (hasFogAirExt) { float maxD=fogExtAt(12u); if (maxD>0.) t=min(t,max(0.,maxD-walked)); }
    if (density<=0. || maxOp<=0. || prior>=maxOp || t<=start) return vec4(0);
    vec4 f3=hasFogAirExt ? fogExt3() : vec4(0);
    float variation=hasFogAirExt ? f3.z : 0.;
    float raw=0.,meanShade=1.;
    if (!hasFogAirExt || variation<=0.) {
        float optical=density*(t-start);
        if (falloff>0.) {
            float a=-falloff*(r.o.y+start*r.d.y-baseY);
            float b=-falloff*(r.o.y+t*r.d.y-baseY);
            float u=max(a,b),d=abs(a-b);
            if (u<-80.) return vec4(0);
            float phi=d<1.e-4 ? 1.-.5*d+d*d/6. : (1.-exp(-min(d,80.)))/d;
            optical=u>80. ? far : optical*exp(u)*phi;
        }
        raw=optical>80. ? 1. : 1.-exp(-max(0.,optical));
    } else {
        float t1=min(t,1.e20);
        float tauTotal=fogAnalyticTau(density,falloff,baseY,r.o,r.d,start,t1);
        if (!(tauTotal>0.)) return vec4(0);
        if (tauTotal<=1.e-6) {
            raw=1.-exp(-tauTotal);
        } else {
            const float tauCap=12.,tauScale=.75;
            float tauEnd=min(tauTotal,tauCap);
            float L=fogLog1p(tauEnd/tauScale);
            vec2 f4=fogExt4();
            float freq=f3.w,timeS=f4.x,loopHz=f4.y;
            float tr=1.,shadeSum=0.,tauA=0.,ta=start;
            for (uint k=0u;k<24u;k++) {
                float tauB=k==23u ? tauEnd : tauScale*fogExpm1((float(k+1u)*(1./24.))*L);
                float dtauBase=max(0.,tauB-tauA),tauMid=.5*(tauA+tauB);
                float tb=max(ta,fogInvTau(density,falloff,baseY,r.o.y,r.d.y,start,t1,tauTotal,tauB));
                float tMid=clamp(fogInvTau(density,falloff,baseY,r.o.y,r.d.y,start,t1,tauTotal,tauMid),ta,tb);
                vec3 pm=r.o+r.d*tMid;
                float dtEff=tb-ta;
                if (falloff>0.) {
                    float uMid=-falloff*(pm.y-baseY);
                    if (uMid>80.) dtEff=0.;
                    else if (uMid>-80.) {
                        float sigmaMid=density*exp(uMid);
                        if (sigmaMid>1.e-30) dtEff=min(dtEff,dtauBase/sigmaMid);
                    }
                }
                float varEff=variation*(1.-smoothstep(8.,tauCap,tauMid));
                vec2 ns=fogFbm(vec3(pm.x,pm.y*2.8,pm.z)*freq,timeS,loopHz,dtEff*freq*.28);
                float bank=.04+2.15*smoothstep(.28,.72,ns.x);
                float dtau=clamp(dtauBase*mix(1.,bank,varEff),0.,80.);
                float stepTr=exp(-dtau),stepA=1.-stepTr;
                float shade=.42+1.16*smoothstep(.22,.78,1.-ns.y);
                shadeSum+=tr*stepA*mix(1.,shade,varEff*.90);
                tr*=stepTr; tauA=tauB; ta=tb;
                if (tr<1.e-4) break;
            }
            if (tauTotal>tauEnd && tr>=1.e-4) {
                float tauTail=tauTotal-tauEnd;
                float tailTr=tauTail>80. ? 0. : exp(-tauTail);
                shadeSum+=tr*(1.-tailTr);
                tr*=tailTr;
            }
            raw=1.-tr;
            meanShade=raw>1.e-6 ? shadeSum/raw : 1.;
        }
    }
    float rem=1.-prior;
    float totalOp=min(maxOp,prior+rem*raw);
    float opacity=rem>1.e-6 ? max(0.,(totalOp-prior)/rem) : 0.;
    if (opacity<=0.) return vec4(0);
    vec3 color=cam.fog1.xyz;
    if (hasFogAirExt && f3.y>0.) color=mix(color,fogHorizonSky(r.d),f3.y);
    if (hasFogAirExt && variation>0.) color*=meanShade;
    if (hasSun && cam.fogSunInscatter>0.) {
        for (uint j=0u;j<cam.lights;j++) {
            uint i=objects[j].light;
            if (objects[i].finish.w!=6.) continue;
            float g=cam.fogAnisotropy,mu=dot(r.d,unit(-objects[i].z.xyz));
            float den=max(.0001,1.+g*g-2.*g*mu);
            color+=objects[i].emit.xyz*(cam.fogSunInscatter*(1.-g*g)/(4.*pi*den*sqrt(den)));
        }
    }
    return vec4(color,opacity);
}
vec4 fogMiss(Ray r,bool hazy,bool terminal,bool fogPath,bool inMed,float walked,float prior) {
    float skyDist=fogExtAt(0u);
    if (skyDist<=0.) return vec4(0);
    if (hazy) return fog(r,skyDist,0.,prior);
    if (!terminal && fogPath && !inMed) return fog(r,max(0.,skyDist-walked),walked,prior);
    return vec4(0);
}
