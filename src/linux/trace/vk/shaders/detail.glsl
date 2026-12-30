// Procedural surface detail: analytic-derivative value noise, grain, agate,
// knit, weave, wear, weathering, and wetness (mirrors surface.c and
// surface_detail.h; shares ptNoise from air.glsl).
float reliefVal(vec3 p) { return ptNoise(p)-.5; }
vec4 relief(vec3 p) {
    vec3 a=floor(p),u=p-a;
    vec3 du=6.*u*(1.-u);
    u=u*u*(3.-2.*u);
    ivec3 c=ivec3(clamp(a,vec3(-2.e9),vec3(2.e9)));
    uint k=uint(c.x)+379u*uint(c.y)+104729u*uint(c.z);
    vec4 lo=vec4(number(hash32(k)),number(hash32(k+1u)),number(hash32(k+379u)),number(hash32(k+380u)));
    k+=104729u;
    vec4 hi=vec4(number(hash32(k)),number(hash32(k+1u)),number(hash32(k+379u)),number(hash32(k+380u)));
    vec4 d=hi-lo,q=lo+u.z*d;
    vec2 rows=q.xz+u.x*(q.yw-q.xz);
    return vec4(du.x*mix(q.y-q.x,q.w-q.z,u.y),du.y*(rows.y-rows.x),
                du.z*mix(mix(d.x,d.y,u.x),mix(d.z,d.w,u.x),u.y),mix(rows.x,rows.y,u.y)-.5);
}
struct Domain { vec3 p,ab,ac,gu,gv; };
float domainWidth(inout Domain d,vec3 a,vec3 b,vec3 ray,float width,mat3 frame) {
    vec3 g=cross(a,b);
    float den=dot(g,g);
    if (den<1.e-32) return width;
    d.gu=cross(b,g)/den; d.gv=cross(g,a)/den;
    float det=dot(g,ray);
    if (abs(det)<1.e-24) return width;
    vec3 x=cross(b,ray),y=cross(ray,a);
    vec3 dx=d.ab*dot(x,frame[0])+d.ac*dot(y,frame[0]);
    vec3 dy=d.ab*dot(x,frame[1])+d.ac*dot(y,frame[1]);
    return width*sqrt(max(dot(dx,dx),dot(dy,dy)))/abs(det);
}
void detailFootprint(vec2 u,vec2 v,vec3 a,vec3 b,vec3 d,float scale,float width,mat3 frame,out vec2 dx,out vec2 dy) {
    vec3 x=cross(b,d),y=cross(d,a);
    float det=dot(a,x);
    if (abs(det)>1.e-24) {
        vec2 k=vec2(scale,-scale)*(width/det);
        dx=k*(u*dot(x,frame[0])+v*dot(y,frame[0]));
        dy=k*(u*dot(x,frame[1])+v*dot(y,frame[1]));
    } else {
        dx=vec2(0); dy=vec2(0);
    }
}
void detailAgate(inout Surface s,vec3 p,float width,float strength) {
    float fold=reliefVal(1.63*p+.51*(reliefVal(p.zxy*2.31)+.5))+.5;
    float u=dot(p,vec3(.39,.71,-.331))+.37*fold+.067*(reliefVal(p*4.19)+.5);
    float vein=sin(7.83*u+2.7*fold);
    float silk=width<.041 ? (1.-smoothstep(.008,.041,width))*pow(saturate(.5+.5*cos(29.7*u+vein)),12.) : 0.;
    s.base*=max(.12,1.+strength*(.269*vein+.67*(fold-.5)+.49*silk));
    s.rough=saturate(s.rough+.036*strength*(fold-.5));
}
// Dual-axis (du, dv) knit filter: preserves resolved axis at grazing angles
// and folds unresolved yarn-slope variance into roughness.
vec3 detailKnit(inout Surface s,vec3 p,vec2 wale,vec2 dx,vec2 dy,float strength) {
    if (strength<=0.) return vec3(0);
    float du=sqrt(sq(dx.x)+sq(dy.x)),dv=sqrt(sq(dx.y)+sq(dy.y));
    vec2 w=clamp(wale,vec2(-1.e9),vec2(1.e9));
    float fu=1.-smoothstep(.17,.63,du),fv=1.-smoothstep(.17,.63,dv);
    float su=1.-smoothstep(1.2,7.,du),sv=1.-smoothstep(1.2,7.,dv);
    float suv=su*sv,wsu=su*(1.-sv),wsv=sv*(1.-su),sline=max(su,sv),ff=.5*(su+sv);
    float wmix=0.;
    if (suv>0.) wmix+=suv*reliefVal(vec3(.23*w.x,.054*w.y,.2));
    if (wsu>0.) wmix+=wsu*reliefVal(vec3(.23*w.x,.008*w.y,1.7));
    if (wsv>0.) wmix+=wsv*reliefVal(vec3(.008*w.x,.054*w.y,3.1));
    float fleck=ff>0. ? reliefVal(p*.37) : 0.;
    float mu=0.,mv=0.,omSline=1.-sline;
    if (omSline>0.) {
        float fmu=1.-smoothstep(140.,700.,du),fmv=1.-smoothstep(140.,700.,dv);
        if (fmu>0.) mu=reliefVal(vec3(.0035*w.x,.0007*w.y,5.3))*fmu;
        if (fmv>0.) mv=reliefVal(vec3(.0007*w.x,.0035*w.y,7.9))*fmv;
    }
    float st=saturate(strength);
    float ao=1.-st*.08*(1.-.5*(fu+fv));
    float m=strength*(.42*wmix+.25*ff*fleck+omSline*.18*(mu+mv));
    s.base*=max(.2,(1.+m)*ao);
    float r0=saturate(s.rough+strength*(.093*wmix+.055*ff*fleck+omSline*.04*(mu+mv)));
    vec3 bump=vec3(0);
    if (fu>0. || fv>0.) {
        vec2 phase=tau*w;
        float cpx=fu>0. ? cos(phase.x) : 0.,loop=phase.y+.98*fu*cpx,sl=fv>0. ? sin(loop) : 0.;
        s.base*=max(.25,1.+strength*(.13*fu*cpx+(fv>0. ? .12*fv*cos(loop) : 0.)));
        bump=strength*((fu>0. ? .17*fu*s.axes[0]*sin(phase.x)*(1.-.63*fv*sl) : vec3(0))+.114*fv*s.axes[1]*sl);
    }
    float ks=min(strength,2.); ks*=ks;
    s.rough=sqrt(saturate(r0*r0+ks*(.09*(1.-fu*fu)+.05*(1.-fv*fv))));
    return bump;
}
float weaveHash(int ix,int iy,int mode) {
    return float(hash32(uint(ix)+379u*uint(iy)+104729u*uint(mode))>>8)*(1./16777216.)-.5;
}
vec3 detailWeave(inout Surface s,int mode,vec2 st0,float scale,vec2 dx,vec2 dy,float strength) {
    if (strength<=0. || scale<=0.) return vec3(0);
    vec2 freq=mode==12 ? vec2(1.,3.5) : vec2(1.);
    float ampU=mode==9 ? .28 : (mode==10 ? .30 : (mode==11 ? .12 : .24));
    float ampV=mode==9 ? .28 : (mode==10 ? .26 : (mode==11 ? .18 : .36));
    float twist=mode==9 ? .08 : (mode==10 ? .10 : (mode==11 ? .03 : .14));
    float crevice=mode==9 ? .18 : (mode==10 ? .16 : (mode==11 ? .08 : .24));
    float heather=mode==9 ? .07 : (mode==10 ? .09 : (mode==11 ? .025 : .12));
    float slub=mode==9 ? .04 : (mode==10 ? .05 : (mode==11 ? .015 : .16));
    float warpFrac=mode==11 ? .8 : (mode==12 ? .15 : .5);
    vec2 bvar=mode==9 ? vec2(.10) : (mode==10 ? vec2(.11,.09) : (mode==11 ? vec2(.035,.045) : vec2(.14,.18)));
    vec3 warpT=mode==10 ? vec3(1.,.99,.98) : (mode==12 ? vec3(.82,.80,.77) : vec3(1.));
    vec3 weftT=mode==9 ? vec3(.94) : (mode==10 ? vec3(.86,.87,.89) : (mode==11 ? vec3(.93,.93,.94) : vec3(1.,.99,.97)));
    float du=sqrt(sq(dx.x)+sq(dy.x))*freq.x,dv=sqrt(sq(dx.y)+sq(dy.y))*freq.y;
    vec2 w=clamp(st0*scale*freq,vec2(-1.e9),vec2(1.e9));
    if (mode==12) {
        float fslub=1.-smoothstep(2.,12.,du);
        if (fslub>0.) w.y+=slub*fslub*reliefVal(vec3(.19*w.x,.07*floor(w.y),2.3));
    }
    float flx=floor(w.x),fly=floor(w.y);
    int ix=int(flx),iy=int(fly);
    float fx=(w.x-flx)-.5,fy=(w.y-fly)-.5;
    bool warpUp=false; float flen=1.;
    if (mode==9) warpUp=((ix+iy)&1)==0;
    else if (mode==10) { warpUp=((ix+iy)&3)<2; flen=2.; }
    else if (mode==11) {
        int p5=(ix+2*iy)%5;
        if (p5<0) p5+=5;
        warpUp=p5<4;
        flen=warpUp ? 4. : 1.;
    }
    float fu=1.-smoothstep(.18,.65,du),fv=1.-smoothstep(.18,.65,dv),fcell=fu*fv;
    float su=fu>0. ? sin(pi*fx) : 0.,sv=fv>0. ? sin(pi*fy) : 0.;
    float csx=0.,csy=0.,crown=0.;
    if (fcell>0.) {
        float fply=(1.-smoothstep(.06,.22,du))*(1.-smoothstep(.06,.22,dv));
        float au=cos(pi*fx),av=cos(pi*fy);
        if (mode==12) {
            float bundle=1.+slub*.6*reliefVal(vec3(.31*float(ix),.04*w.y,4.1));
            float rib=((ix+iy)&1)==0 ? 1. : -1.;
            float ply=fply>0. ? sin(tau*(2.5*fx-1.5*fy))*twist*fply : 0.;
            csx=ampU*1.1*rib*su*bundle+ply*1.4;
            csy=ampV*1.15*sv*bundle-ply*.85;
            crown=av*(.35+.65*(.5+.5*rib*au));
        } else if (warpUp) {
            float ply=fply>0. ? sin(tau*(2.5*fy+1.5*fx))*twist*fply : 0.;
            csx=ampU*1.1*su+ply*.85;
            csy=ampV*(.48/flen)*sv+ply*1.4;
            crown=au*(.55+.45*av);
        } else {
            float ply=fply>0. ? sin(tau*(2.5*fx-1.5*fy))*twist*fply : 0.;
            csx=ampU*(.48/flen)*su+ply*1.4;
            csy=ampV*1.1*sv-ply*.85;
            crown=av*(.55+.45*au);
        }
    }
    float ribU=su*ampU*.55*(mode==12 ? .35 : 1.),ribV=sv*ampV*.55*(mode==12 ? 1.15 : 1.);
    vec3 bump=strength*(s.axes[0]*(mix(ribU,csx,fcell)*fu)+s.axes[1]*(mix(ribV,csy,fcell)*fv));
    float occ=mix(1.-crevice*.45,1.-crevice*(1.-crown),fcell);
    float fhu=1.-smoothstep(.6,3.,du),fhv=1.-smoothstep(.6,3.,dv);
    float hu=fhu>0. ? weaveHash(ix,17,mode)*fhu : 0.,hv=fhv>0. ? weaveHash(29,iy,mode)*fhv : 0.;
    float hval=(warpUp ? hu : hv)*fcell+(1.-fcell)*.5*(hu+hv);
    float mu=0.,mv=0.;
    if (fcell<1.) {
        float fmu=1.-smoothstep(25.,120.,du),fmv=1.-smoothstep(25.,120.,dv);
        float fsu=1.-smoothstep(140.,700.,du),fsv=1.-smoothstep(140.,700.,dv);
        if (fmu>0.) mu+=reliefVal(vec3(.012*w.x,.002*w.y,6.1))*fmu;
        if (fsu>0. && fmu<1.) mu+=reliefVal(vec3(.0025*w.x,.0005*w.y,11.3))*fsu*(1.-fmu);
        if (fmv>0.) mv+=reliefVal(vec3(.002*w.x,.012*w.y,8.7))*fmv;
        if (fsv>0. && fmv<1.) mv+=reliefVal(vec3(.0005*w.x,.0025*w.y,13.7))*fsv*(1.-fmv);
    }
    float sm=(mu+mv)*heather+mv*slub*1.4;
    vec3 avgT=mix(weftT,warpT,warpFrac);
    vec3 cellT=mode==12 ? avgT : (warpUp ? warpT : weftT);
    vec3 tint=mix(avgT,cellT,fcell);
    float lmod=clamp(1.-.5*heather+heather*hval+(1.-fcell)*.65*sm,.25,1.);
    float st=saturate(strength);
    s.base*=mix(vec3(1.),tint*(occ*lmod),st);
    float rv=saturate(s.rough+st*(.04*hval+.03*(1.-occ)+(1.-fcell)*.06*sm));
    float ks=min(strength,2.); ks*=ks;
    s.rough=sqrt(saturate(rv*rv+ks*(bvar.x*(1.-fu*fu)+bvar.y*(1.-fv*fv))));
    return bump;
}
vec3 detailGrain(inout Surface s,Object m,vec3 p,float width,bool hasDom,Domain d,float wear) {
    float strength=m.finish.y,freq=18.,amplitude=.17;
    vec3 stretch=vec3(1);
    int kind=int(m.cone.w);
    if (kind==1) { stretch=vec3(1,3,1); freq=76.; amplitude=.081; }
    else if (kind==2) { freq=58.; amplitude=.036; }
    else if (kind==3) { freq=28.; amplitude=.24; }
    else if (kind==4) { stretch=vec3(3,.35,3); freq=9.; amplitude=.58; }
    else if (kind==5) { freq=6.; amplitude=.44; }
    else if (m.emit.w>.5) stretch=vec3(.4,6,1);
    float roll=width*abs(m.detail.x)*freq;
    vec4 r=roll<1.5 ? relief(stretch*p*freq)*(1.-smoothstep(.4,1.5,roll)) : vec4(0);
    if (roll<.35) r+=.47*relief(stretch*p*(freq*3.81))*(1.-smoothstep(.1,.35,roll));
    float t=r.w*strength;
    s.base*=max(.1,1.+amplitude*t);
    s.rough=saturate(s.rough+.19*t+wear*saturate(.2+r.w));
    vec3 slope=s.axes[0]*r.x+s.axes[1]*r.y;
    if (hasDom) {
        vec3 gradient=r.xyz*stretch;
        slope=d.gu*dot(d.ab,gradient)+d.gv*dot(d.ac,gradient);
        slope-=s.axes[2]*dot(s.axes[2],slope);
        slope/=sqrt(max(1.,dot(slope,slope)));
    }
    return slope*(amplitude*strength*.5);
}
void applyDetail(inout Surface s,Object m,vec3 lp,vec2 st,vec2 u,vec2 v,vec3 ab,vec3 ac,
                 vec3 rd,float width,mat3 frame,mat3 f,bool source,Domain dom,
                 float baseCoatRough,float wetTex,inout vec3 bump) {
    if (m.finish.y>0. || m.detail.w>0.) {
        float pitch=source ? domainWidth(dom,ab,ac,rd,width,frame) : width;
        vec3 p=(source ? dom.p : lp)*m.detail.x;
        bool inst=m.finish.w==0.;
        if (inst && m.cone.w==7.) detailAgate(s,p,pitch*m.detail.x,m.finish.y);
        else if (inst && m.cone.w==8.) {
            if (m.detail.x>0.) {
                vec2 dx,dy;
                detailFootprint(u,v,ab,ac,rd,m.detail.x,width,frame,dx,dy);
                bump+=detailKnit(s,p,st*m.detail.x,dx,dy,m.finish.y);
            }
        } else if (inst && m.cone.w>=9. && m.cone.w<=12.) {
            if (m.detail.x>0.) {
                vec2 dx,dy;
                detailFootprint(u,v,ab,ac,rd,m.detail.x,width,frame,dx,dy);
                bump+=detailWeave(s,int(m.cone.w+.5),st,m.detail.x,dx,dy,m.finish.y);
            }
        } else bump+=detailGrain(s,m,p,pitch,source,dom,m.detail.w);
    }
    if (m.z.w>0. || m.x.w>0.) {
        vec4 q=relief(s.point*2.6)+.31*relief(s.point*11.7);
        float stain=saturate(.45+q.w)*m.z.w;
        s.base*=mix(vec3(1),vec3(.79,.66,.41),stain);
        s.rough=mix(s.rough,.87,stain);
        bump+=stain*(q.x*f[0]+q.y*f[1])*.24;
        float wetSrc=(hasMaps && m.y.w!=0.) ? wetTex : (1.-smoothstep(-.15,.28,q.w));
        s.water=m.x.w*wetSrc;
        float film=saturate(s.water);
        if (film>0.) {
            s.base*=1.-.60*film;
            s.rough=mix(s.rough,.39,film);
        }
        if (s.water>.45) {
            float pool=smoothstep(.45,.95,s.water);
            bump*=1.-pool;
            if (!(m.scatter.w>0.)) s.coatRough=mix(s.coatRough,baseCoatRough,pool);
            if (s.coatWiden>0.) s.coatWiden=min(s.coatWiden,max(0.,sq(sq(s.coatRough))-sq(sq(baseCoatRough))));
        }
    }
}
