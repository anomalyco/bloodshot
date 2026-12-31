// C1 trilinear field. The gradient drives the same surface slopes as the
// value driving pigment and varnish (no offset texture evaluations).
fn random01(i:u32)->f32 {return number(hash32(i));}
fn corner(k:u32)->vec4f {
    return vec4f(random01(k),random01(k+1u),random01(k+379u),random01(k+380u));
}
fn relief(p:vec3f)->vec4f {
    let cell0=vec3u(vec3i(clamp(floor(p),vec3f(-2.e9),vec3f(2.e9))));
    let k=cell0.x+379u*cell0.y+104729u*cell0.z;
    let v=fract(p);
    let du=6.*v*(1.-v);
    let u=v*v*(3.-2.*v);
    let a=corner(k);let b=corner(k+104729u);
    let q=mix(a,b,u.z);
    let rows=mix(q.xz,q.yw,u.x);
    let d=b-a;
    return vec4f(du.x*mix(q.y-q.x,q.w-q.z,u.y),du.y*(rows.y-rows.x),
                 du.z*mix(mix(d.x,d.y,u.x),mix(d.z,d.w,u.x),u.y),mix(rows.x,rows.y,u.y)-.5);
}
struct Domain { du:vec3f, dv:vec3f, gu:vec3f, gv:vec3f, }
fn domainWidth(d:ptr<function,Domain>,a:vec3f,b:vec3f,ray:vec3f,width:f32,frame:mat3x3f)->f32 {
    let g=cross(a,b);
    let den=dot(g,g);
    if(den<1.e-32) {return width;}
    (*d).gu=cross(b,g)/den; (*d).gv=cross(g,a)/den;
    let det=dot(g,ray);
    if(abs(det)<1.e-24) {return width;}
    let x=cross(b,ray);let y=cross(ray,a);
    let dx=(*d).du*dot(x,frame[0])+(*d).dv*dot(y,frame[0]);
    let dy=(*d).du*dot(x,frame[1])+(*d).dv*dot(y,frame[1]);
    return width*sqrt(max(dot(dx,dx),dot(dy,dy)))/abs(det);
}
// Keep the silhouette rigid and rotate the texture in its local basis.
fn rollGrain(m:Object,p:vec3f,b:mat3x3f,time:f32)->vec3f {
    let d=m.closeOffset.xyz-m.offset.xyz;
    let travel=length(d.xz);let radius=length(b[0]);
    if(travel<=1.e-7 || radius<=1.e-7) {return p;}
    let axis=(vec3f(d.z,0,-d.x)*b)/(radius*travel);
    let angle=-time*travel/radius;let c=cos(angle);
    return c*p+sin(angle)*cross(axis,p)+(1.-c)*dot(axis,p)*axis;
}
fn agate(s:ptr<function,Surface>,p:vec3f,width:f32,strength:f32) {
    let fold=relief(1.63*p+.51*(relief(p.zxy*2.31).w+.5)).w+.5;
    let u=dot(p,vec3f(.39,.71,-.331))+.37*fold+.067*(relief(p*4.19).w+.5);
    let vein=sin(7.83*u+2.7*fold);
    let silk=(1.-smoothstep(.008,.041,width))*pow(saturate(.5+.5*cos(29.7*u+vein)),12.);
    (*s).base*=max(.12,1.+strength*(.269*vein+.67*(fold-.5)+.49*silk));
    (*s).rough=saturate((*s).rough+.036*strength*(fold-.5));
}
fn knit(s:ptr<function,Surface>,p:vec3f,wale:vec2f,uv:UV,strength:f32)->vec3f {
    if(strength<=0.) {return vec3f(0);}
    let du=length(vec2f(uv.dx.x,uv.dy.x));
    let dv=length(vec2f(uv.dx.y,uv.dy.y));
    let w=clamp(wale,vec2f(-1.e9),vec2f(1.e9));
    let fu=1.-smoothstep(.17,.63,du);
    let fv=1.-smoothstep(.17,.63,dv);
    let su=1.-smoothstep(1.2,7.,du);
    let sv=1.-smoothstep(1.2,7.,dv);
    let suv=su*sv; let sline=max(su,sv);
    var wmix=0.;
    if(suv>0.) {wmix+=suv*relief(vec3f(.23*w.x,.054*w.y,.2)).w;}
    let wsu=su*(1.-sv); let wsv=sv*(1.-su);
    if(wsu>0.) {wmix+=wsu*relief(vec3f(.23*w.x,.008*w.y,1.7)).w;}
    if(wsv>0.) {wmix+=wsv*relief(vec3f(.008*w.x,.054*w.y,3.1)).w;}
    let ff=.5*(su+sv);
    var fleck=0.;
    if(ff>0.) {fleck=relief(p*.37).w;}
    let fmacro=1.-sline;
    var macroSum=0.;
    if(fmacro>0.) {
        let fmu=1.-smoothstep(140.,700.,du);
        let fmv=1.-smoothstep(140.,700.,dv);
        if(fmu>0.) {macroSum+=relief(vec3f(.0035*w.x,.0007*w.y,5.3)).w*fmu;}
        if(fmv>0.) {macroSum+=relief(vec3f(.0007*w.x,.0035*w.y,7.9)).w*fmv;}
    }
    let st=saturate(strength);
    let ao=1.-st*.08*(1.-.5*(fu+fv));
    let modv=strength*(.42*wmix+.25*ff*fleck+fmacro*.18*macroSum);
    (*s).base*=max(.2,(1.+modv)*ao);
    let r0=saturate((*s).rough+strength*(.093*wmix+.055*ff*fleck+fmacro*.04*macroSum));
    var bump=vec3f(0);
    if(fu>0. || fv>0.) {
        let phase=tau*w;
        let stitch=phase.y+.98*fu*cos(phase.x);
        let sl=sin(stitch);
        (*s).base*=max(.25,1.+strength*(.13*fu*cos(phase.x)+.12*fv*cos(stitch)));
        let f=(*s).axes;
        bump=strength*(.17*fu*f[0]*sin(phase.x)*(1.-.63*fv*sl)+.114*fv*f[1]*sl);
    }
    var ks=min(strength,2.); ks*=ks;
    (*s).rough=sqrt(saturate(r0*r0+ks*(.09*(1.-fu*fu)+.05*(1.-fv*fv))));
    return bump;
}
fn weaveHash(ix:i32,iy:i32,mode:i32)->f32 {
    return f32(hash32(u32(ix)+379u*u32(iy)+104729u*u32(mode))>>8u)/16777216.-.5;
}
fn weave(s:ptr<function,Surface>,mode:i32,st0:vec2f,scale:f32,uv:UV,strength:f32)->vec3f {
    if(strength<=0. || scale<=0.) {return vec3f(0);}
    let freq=select(vec2f(1.,1.),vec2f(1.,3.5),mode==12);
    var ampU=.24;
    var ampV=.36;
    var twist=.14;
    var crevice=.24;
    var heather=.12;
    var slub=.16;
    var warpFrac=.15;
    var bvar=vec2f(.14,.18);
    var warpT=vec3f(.82,.80,.77);
    var weftT=vec3f(1.,.99,.97);
    if(mode==9) {
        ampU=.28; ampV=.28;
        twist=.08; crevice=.18;
        heather=.07; slub=.04;
        warpFrac=.5; bvar=vec2f(.10,.10);
        warpT=vec3f(1.); weftT=vec3f(.94);
    } else if(mode==10) {
        ampU=.30; ampV=.26;
        twist=.10; crevice=.16;
        heather=.09; slub=.05;
        warpFrac=.5; bvar=vec2f(.11,.09);
        warpT=vec3f(1.,.99,.98); weftT=vec3f(.86,.87,.89);
    } else if(mode==11) {
        ampU=.12; ampV=.18;
        twist=.03; crevice=.08;
        heather=.025; slub=.015;
        warpFrac=.8; bvar=vec2f(.035,.045);
        warpT=vec3f(1.); weftT=vec3f(.93,.93,.94);
    }
    let du=length(vec2f(uv.dx.x,uv.dy.x))*freq.x;
    let dv=length(vec2f(uv.dx.y,uv.dy.y))*freq.y;
    var w=clamp(st0*scale*freq,vec2f(-1.e9),vec2f(1.e9));
    if(mode==12) {w.y+=slub*(1.-smoothstep(2.,12.,du))*relief(vec3f(.19*w.x,.07*floor(w.y),2.3)).w;}
    let ix=i32(floor(w.x)); let iy=i32(floor(w.y));
    let fx=fract(w.x)-.5; let fy=fract(w.y)-.5;
    var warpUp=false; var flen=1.;
    if(mode==9) {warpUp=((ix+iy)&1)==0;}
    else if(mode==10) {warpUp=((ix+iy)&3)<2; flen=2.;}
    else if(mode==11) {
        let r5=(ix+2*iy)%5;
        let p5=select(r5,r5+5,r5<0);
        warpUp=p5<4;
        flen=select(1.,4.,warpUp);
    }
    let fu=1.-smoothstep(.18,.65,du);
    let fv=1.-smoothstep(.18,.65,dv);
    let fcell=fu*fv;
    let fply=(1.-smoothstep(.06,.22,du))*(1.-smoothstep(.06,.22,dv));
    let au=cos(pi*fx);
    let av=cos(pi*fy);
    let su=sin(pi*fx);
    let sv=sin(pi*fy);
    var csx=0.;
    var csy=0.;
    var crown=0.;
    if(mode==12) {
        let bundle=1.+slub*.6*relief(vec3f(.31*f32(ix),.04*w.y,4.1)).w;
        let rib=select(-1.,1.,((ix+iy)&1)==0);
        let ply=sin(tau*(2.5*fx-1.5*fy))*twist*fply;
        csx=ampU*1.1*rib*su*bundle+ply*1.4;
        csy=ampV*1.15*sv*bundle-ply*.85;
        crown=av*(.35+.65*(.5+.5*rib*au));
    } else if(warpUp) {
        let ply=sin(tau*(2.5*fy+1.5*fx))*twist*fply;
        csx=ampU*1.1*su+ply*.85;
        csy=ampV*(.48/flen)*sv+ply*1.4;
        crown=au*(.55+.45*av);
    } else {
        let ply=sin(tau*(2.5*fx-1.5*fy))*twist*fply;
        csx=ampU*(.48/flen)*su+ply*1.4;
        csy=ampV*1.1*sv-ply*.85;
        crown=av*(.55+.45*au);
    }
    let ribU=su*ampU*.55*select(1.,.35,mode==12);
    let ribV=sv*ampV*.55*select(1.,1.15,mode==12);
    let f=(*s).axes;
    let bump=strength*(f[0]*(mix(ribU,csx,fcell)*fu)+f[1]*(mix(ribV,csy,fcell)*fv));
    let occ=mix(1.-crevice*.45,1.-crevice*(1.-crown),fcell);
    let hu=weaveHash(ix,17,mode); let hv=weaveHash(29,iy,mode);
    let fhu=1.-smoothstep(.6,3.,du); let fhv=1.-smoothstep(.6,3.,dv);
    let hval=select(hv*fhv,hu*fhu,warpUp)*fcell+(1.-fcell)*.5*(hu*fhu+hv*fhv);
    let fmacro=1.-fcell;
    var sm=0.;
    if(fmacro>0.) {
        let fmu=1.-smoothstep(25.,120.,du); let fmv=1.-smoothstep(25.,120.,dv);
        let fsu=1.-smoothstep(140.,700.,du); let fsv=1.-smoothstep(140.,700.,dv);
        var mu=0.; var mv=0.;
        if(fmu>0.) {mu+=relief(vec3f(.012*w.x,.002*w.y,6.1)).w*fmu;}
        if(fsu>0. && fmu<1.) {mu+=relief(vec3f(.0025*w.x,.0005*w.y,11.3)).w*fsu*(1.-fmu);}
        if(fmv>0.) {mv+=relief(vec3f(.002*w.x,.012*w.y,8.7)).w*fmv;}
        if(fsv>0. && fmv<1.) {mv+=relief(vec3f(.0005*w.x,.0025*w.y,13.7)).w*fsv*(1.-fmv);}
        sm=(mu+mv)*heather+mv*slub*1.4;
    }
    let avgT=mix(weftT,warpT,warpFrac);
    let cellT=select(select(weftT,warpT,warpUp),avgT,mode==12);
    let tint=mix(avgT,cellT,fcell);
    let lmod=clamp(1.-.5*heather+heather*hval+(1.-fcell)*.65*sm,.25,1.);
    let st=saturate(strength);
    (*s).base*=mix(vec3f(1.),tint*(occ*lmod),st);
    let rv=saturate((*s).rough+st*(.04*hval+.03*(1.-occ)+(1.-fcell)*.06*sm));
    var ks=min(strength,2.); ks*=ks;
    (*s).rough=sqrt(saturate(rv*rv+ks*(bvar.x*(1.-fu*fu)+bvar.y*(1.-fv*fv))));
    return bump;
}
fn grain(m:Object,local:vec3f,width:f32,s:ptr<function,Surface>,d:Domain,wear:f32)->vec3f {
    var freq=18.;
    var amount=.17;
    var stretch=vec3f(1);
    switch i32(m.cone.w) {
        case 1: {
            freq=76.;
            amount=.081;
            stretch=vec3f(1,3,1);
        }
        case 2: {freq=58.;amount=.036;}
        case 3: {freq=28.;amount=.24;}
        case 4: {
            freq=9.;
            amount=.58;
            stretch=vec3f(3,.35,3);
        }
        case 5: {freq=6.;amount=.44;}
        default: {if(m.emit.w>.5) {stretch=vec3f(.4,6,1);}}
    }
    let roll=width*abs(m.detail.x)*freq;
    let p=stretch*(local*m.detail.x)*freq;
    var r=relief(p)*(1.-smoothstep(.4,1.5,roll));
    if(roll<.35) {r+=.47*relief(p*3.81)*(1.-smoothstep(.1,.35,roll));}
    let t=r.w*m.finish.y;
    (*s).base*=max(.1,1.+amount*t);
    (*s).rough=saturate((*s).rough+.19*t+wear*saturate(.2+r.w));
    var slope=(*s).axes[0]*r.x+(*s).axes[1]*r.y;
    if(hasPaint && (m.span&BS_SPAN_PAINT)!=0u) {
        let gradient=r.xyz*stretch;
        slope=d.gu*dot(d.du,gradient)+d.gv*dot(d.dv,gradient);
        slope-=(*s).axes[2]*dot((*s).axes[2],slope);
        slope/=sqrt(max(1.,dot(slope,slope)));
    }
    return slope*(amount*m.finish.y*.5);
}
// Printed ink is specified on the positive: undo the neutral print before
// the exposure, in the same gamut as the scene-linear CPU negative.
fn negative(ink:vec3f)->vec3f {
    let x=pow(saturate(ink),vec3f(1./2.2));
    let aim=x.x*vec3f(.84247906,.04232824,.04237565)+x.y*vec3f(.07843360,.87846864,.07843360)
            +x.z*vec3f(.07922375,.07916613,.87914297);
    var low=vec3f(0);var high=vec3f(1);
    for(var i=0;i<12;i++) {
        let m=(low+high)*.5;
        let a=m*m;
        let b=a*a;
        let v=15.5*b*a-40.14*b*m+31.96*b-6.868*a*m+.4298*a+.1191*m-.00232;
        low=select(low,m,v<aim);high=select(m,high,v<aim);
    }
    let q=exp2(min(vec3f(3.86),8.25*(low+high)-12.47393));
    return max(vec3f(0),q.x*vec3f(1.196879,-.05289685,-.05297164)+q.y*vec3f(-.09802088,1.151903,-.09804345)
                       +q.z*vec3f(-.09902974,-.09896118,1.151074));
}
