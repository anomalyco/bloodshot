// Stellar-radii emissivity. Loops move with the magnetic footpoint, not
// the camera. Inertial background stars are integrated through the shutter.
fn noise(p:vec3f)->f32 {return relief(p).w+.5;}
fn orbitRotate(p:vec3f,t:f32)->vec3f {
    let c=cos(.0047*t);let s=sin(.0047*t);
    return vec3f(p.x*c-p.z*s,p.y,p.x*s+p.z*c);
}
fn continuum(m:Object,n:vec3f,d:vec3f)->vec3f {
    if(m.base.y==0.) {return m.emit.xyz;}
    let mu=saturate(dot(n,d));let t=m.base.z;
    let center=1.-vec3f(.43,.61,.78)*(1.-mu);
    let opacity=mix(vec3f(.46,.087,.014),vec3f(1),
                    smoothstep(vec3f(.04,.153,.198),vec3f(.39,.53,.625),vec3f(mu)));
    let p=orbitRotate(n,t);
    let cells=noise(415.*p+.061*t)-.5;
    var flux=center*opacity*(1.+(.39-.27*mu)*cells);
    if(m.finish.y>0.) {
        let eddy=noise(31.*p+.047*t);let pores=noise(128.*p+.73*eddy-.11*t);
        let convection=.5*pores+.28*eddy+.22*cells;
        let lane=exp(-sq((pores-.48-.13*cells)*13.));
        let h=saturate(mu+(.34*(convection-.39)-.034*lane)*(1.-mu));
        let limb=mix(vec3f(.176,.043,.0032),vec3f(1),
                     smoothstep(vec3f(.01,.086,.24),vec3f(.49,.71,.89),vec3f(h)));
        flux=mix(flux,center*limb*(1.+(.45-.36*mu)*cells-.13*lane),m.finish.y);
    }
    return m.emit.xyz*mix(vec3f(1),flux,m.base.y);
}
fn galaxy(d:vec3f,pitch:f32)->vec3f {
    let q=d*88.;
    let cloud=noise(q);let wisp=noise(3.3*q+1.5*cloud);
    let knot=noise(11.*q+.9*wisp);let smoke=noise(38.*q+.65*knot);
    let depth=.42*cloud+.31*wisp+.18*knot+.09*smoke;
    let latitude=dot(unit(vec3f(.382,.924,.0089)),d)+.009*(cloud-.5)+.002*(wisp-.5);
    let lane=exp(-sq(latitude/.0098));
    let absorber=smoothstep(.31,.66,depth)*exp(-sq((latitude+.0014)/.0043));
    let mist=mix(vec3f(.41,.54,.88),vec3f(1,.77,.565),wisp)*(.018*lane*(.36+1.85*sq(depth))*(1.-.93*absorber));
    let uv=935.*d.xy;let tile=vec2u(vec2i(floor(uv)));
    let k=hash32(tile.x*1733u+tile.y*0xa511e9b3u);
    let q0=(fract(uv)-(.16+.68*vec2f(random01(k+3u),random01(k+13u))))/max(1.e-6,935.*pitch);
    let tint=mix(vec3f(.45,.6,1),vec3f(1,.61,.34),random01(k+119u));
    let power=pow(random01(k+1u),32.)*(.038+.18*lane)*(1.-.86*absorber);
    return mist+tint*power*exp(-1.47*dot(q0,q0));
}
fn stars(d:vec3f,pitch:f32,activity:f32)->vec3f {
    let a=abs(d);
    let f=select(select(d,d.zxy,a.y>a.z),d.yzx,a.x>max(a.y,a.z));
    let uv=255.*f.xy/max(1.e-10,abs(f.z));let tile=vec2u(vec2i(floor(uv)));
    let k=hash32(tile.x+1733u*tile.y+select(0u,811u,f.z>0.));
    let q=(fract(uv)-(.12+.76*vec2f(random01(k),random01(k+23u))))/max(1.e-7,255.*pitch);
    let mag=random01(k+61u);let r=dot(q,q);
    let tint=mix(vec3f(.58,.72,1),vec3f(1,.82,.62),random01(k+357u));
    var s=tint*exp(-r*1.43)*pow(mag,12.);
    if(activity>0.) {
        let hot=mix(vec3f(.42,.59,1),vec3f(1,.623,.34),random01(k+357u));
        let psf=exp(-r*1.02)+.042*exp(-r*.14);
        s=mix(s,galaxy(d,pitch)+hot*psf*pow(mag,16.),activity);
    }
    return s;
}
fn filament(p:vec3f,foot:vec3f,height:f32,lean:f32,width:f32)->f32 {
    let center=unit(foot);
    let h=dot(p,center)-1.;
    if(h<0. || h>height+4.*width) {return 0.;}
    let x=unit(cross(vec3f(0,0,1),center));let b=cross(center,x);
    let u=dot(p,x);
    let v=dot(p,b);
    let across=u*lean+v;
    let bend=u-(.35+lean)*h+.009*(noise(63.*p)-.5);
    let dr=length(vec2f(bend*(1.49+.52*lean),h))-height+.016*(noise(47.*p)-.5);
    let core=exp(-sq(dr/width)-sq(across/(3.*width)));
    let veil=exp(-sq((dr+2.9*width)/(1.3*width))-sq((across-width)/(5.*width)));
    return (core+.46*veil)*(.02+2.3*sq(noise(p*157.)));
}
fn hydrogen(p:vec3f,h:f32,activity:f32)->vec2f {
    let strands=noise(183.*p)+.33*noise(478.*p);
    let chrome=exp(-h/(.0028+.0016*strands))*(1.+3.*sq(strands));
    let feet=array<vec3f,10>(vec3f(.906,.422,.048),vec3f(.349,.937,-.04),vec3f(.420,.907,-.025),
        vec3f(-.967,.253,.025),vec3f(-.246,-.969,.054),vec3f(.783,-.622,-.025),vec3f(-.958,.288,.044),
        vec3f(.398,.919,-.02),vec3f(-.285,-.959,.038),vec3f(.829,-.559,-.051));
    let shape=array<vec3f,10>(vec3f(.046,.39,.0028),vec3f(.095,-.27,.0032),vec3f(.050,.16,.0021),
        vec3f(.101,-.47,.0030),vec3f(.082,.32,.0025),vec3f(.067,.18,.0021),vec3f(.138,-.38,.0022),
        vec3f(.083,-.21,.0026),vec3f(.069,.51,.0021),vec3f(.091,-.26,.0021));
    var loops=0.;var extra=0.;
    for(var k=0u;k<select(6u,10u,activity>0.);k++) {
        let q=shape[k];let v=filament(p,feet[k],q.x,q.y,q.z);
        if(k<6u) {loops+=v;} else {extra+=v;}
    }
    let chroma=16.*chrome+119.*loops;
    return vec2f(chroma,chroma+126.*extra);
}
fn quiet(p:vec3f,rd:vec3f,c:vec3f,inv:f32,h:f32,line:f32)->vec3f {
    let n=p*inv;let pole=unit(vec3f(-.251,.959,.13));
    let mu=dot(pole,n);let sheet=mu+.17*n.x*n.z+.068*(2.*sq(n.z)-1.);
    let helmet=exp(-sq(sheet/(.043+.42*exp(-h*3.7))));
    let perp=n-mu*pole;
    let field=unit(n+.33*(1.-inv)*mu*perp+.053*(1.-inv)*cross(pole,n));
    var foot=field+.029*(noise(6.*field)-.5)*pole;
    foot.z*=.40+.18*mu*mu;
    let plume=noise(8.1*foot);let wisps=noise(29.*foot+.62*plume);
    let silk=noise(104.*foot+.8*wisps);
    let detail=.09+3.76*pow(.44*plume+.31*wisps+.25*silk,3.);
    let wind=(.16+1.35*helmet+.29*sq(1.-mu*mu))*detail;
    let ct=dot(rd,n);let thomson=.75*(1.+ct*ct);
    let electrons=pow(inv,3.5)*wind;let closed=9.*pow(inv,28.)*(.32+.86*detail);
    let k=c.x*thomson*inv*inv*(electrons+closed);
    let d=c.y*pow(inv,3.1)*(.08+wind)*(.46+1.6*sq(.5-.5*ct));
    return vec3f(.94,1,1.083)*k+vec3f(1,.012,.036)*d+vec3f(1,.002,.014)*line;
}
fn magnetic(p:vec3f,rd:vec3f,c:vec3f,inv:f32,h:f32,line:f32)->vec3f {
    let freedom=1.-inv;
    let n=p*inv;let b=vec3f(.967*p.x+.255*p.y,.967*p.y-.255*p.x,p.z);
    let u=b.xy*inverseSqrt(max(1.e-5,dot(b.xy,b.xy)));
    let ct=dot(rd,n);let mu=u.y+.068*b.z*inv+.037*u.x;
    let sheet=mu-.145*u.x*n.z+.057*sq(n.z);
    let cusp=exp(-sq(sheet/(.052+.46*exp(-2.5*h))));
    let fan=exp(-sq((mu+.33*u.x-.13*n.z)/(.036+.25*inv)));
    let pole=abs(u.y);let stretch=1.+.94*freedom*(1.-pole);
    let tangent0=vec3f(-u.y,u.x,0);
    var root=unit(vec3f(u.x,u.y*stretch,0))+tangent0*(freedom*u.x*(.18-.39*u.y*u.y));
    root.z=.074*b.z*inv;
    let weather=noise(root*6.7);let tide=noise(root*17.+weather);
    let foot=root+tangent0*(.069*(weather-.5)+.019*(tide-.5));
    let tilt=sin(8.*h+15.*weather+1.3*b.z);
    let strand=foot+tangent0*(.012*tilt+.013*n.z);
    let ropes=noise(57.*strand+.22*tide);let threads=noise(217.*strand+.54*ropes);
    let other=root-tangent0*(.069*freedom+.017*tilt);
    let swirl=noise(96.*other+.8*weather);let silk=noise(343.*other+.45*swirl);
    let broad=.13+3.28*sq(.59*weather+.41*tide);
    let braid=.09+2.78*sq(.53*ropes+.47*threads)+1.54*sq(.7*swirl+.3*silk);
    let polar=.17+.33*pole+.26*sq(1.-pole);
    let height=max(0.,length(b.xy)-1.);let pinch=1.-exp(-1.56*height);
    let spine=u.y+u.x*(.034-.095*pinch)+.0023*b.z;
    let stripe=spine*(1.+.98*pinch)+.029*pinch*sin(24.*spine+3.8*height+b.z*.6);
    let curve=spine-.12*u.x*pinch;
    let seat=exp(-sq(1.13*stripe))*(.68+.52*sq(sin(4.36*stripe+u.x*1.46)));
    let uvw=vec3f(stripe,1.68*u.x+.31*height,.21*b.z);
    let clump=noise(uvw*vec3f(15,1,1));let veil=noise(uvw*vec3f(79,2,2)+.47*clump);
    let fibre=noise(uvw*vec3f(281,3,3)+.43*veil);
    let helix=noise(vec3f(curve*172.,1.7*u.x+height,b.z*.37)+.31*clump);
    let fibres=sq(.2+clump)*(.24+2.4*sq(veil)+4.9*sq(sq(fibre))+1.5*sq(helix));
    let streamer=seat*fibres*exp(-sq(.86*b.z));
    let wind=(.99*polar+1.27*cusp+.68*fan)*broad*braid+1.42*streamer;
    let closed=8.1*pow(inv,28.)*(.29+.43*braid);
    let k=c.x*.75*(1.+ct*ct)*(closed+pow(inv,4.72)*wind);
    let d=c.y*pow(inv,3.02)*(.16+.87*wind)*(.49+1.45*sq(.5-.5*ct));
    let pearl=mix(vec3f(.76,.948,1.27),vec3f(.98,1.028,1.037),tide);
    let red=vec3f(1,.007,.034)*(d*(.18+1.32*sq(freedom)+1.15*sq(helix))+line);
    return pearl*k+red;
}
