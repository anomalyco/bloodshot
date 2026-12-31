// Rotating stellar continuum, quiet/magnetic corona, shifted-comb coronal
// extinction, inertial starfield/galaxy, and limb sample budget. Mirrors
// src/linux/trace/{stellar.h,stellar.c} and air.c:pt_density(NULL, p).
float capHeight(Object star,vec3 to) {
    float s=saturate(sq(star.x.x)/max(1.e-30,dot(to,to)));
    return s/(1.+sqrt(1.-s));
}
float starUniform(uint k) { return number(hash32(k)); }
vec3 starRotate(vec3 p,float t) {
    float a=.0047*t,c=cos(a),s=sin(a);
    return vec3(p.x*c-p.z*s,p.y,p.x*s+p.z*c);
}
vec3 starContinuum(Object m,vec3 normal,vec3 outgoing) {
    if (m.base.y==0.) return m.emit.xyz;
    float mu=saturate(dot(normal,outgoing)),t=m.base.z;
    vec3 center=1.-vec3(.43,.61,.78)*(1.-mu);
    vec3 opacity=vec3(mix(.46,1.,smoothstep(.04,.39,mu)),
                      mix(.087,1.,smoothstep(.153,.53,mu)),
                      mix(.014,1.,smoothstep(.198,.625,mu)));
    vec3 p=starRotate(normal,t);
    float cells=ptNoise(415.*p+.061*t)-.5;
    vec3 flux=center*opacity*(1.+(.39-.27*mu)*cells);
    if (m.finish.y>0.) {
        float eddy=ptNoise(31.*p+.047*t),pores=ptNoise(128.*p+.73*eddy-.11*t);
        float convection=.5*pores+.28*eddy+.22*cells;
        float lane=exp(-sq((pores-.48-.13*cells)*13.));
        float h=saturate(mu+(.34*(convection-.39)-.034*lane)*(1.-mu));
        vec3 rim=vec3(mix(.176,1.,smoothstep(.01,.49,h)),
                      mix(.043,1.,smoothstep(.086,.71,h)),
                      mix(.0032,1.,smoothstep(.24,.89,h)));
        flux=mix(flux,center*rim*(1.+(.45-.36*mu)*cells-.13*lane),m.finish.y);
    }
    return m.emit.xyz*mix(vec3(1),flux,m.base.y);
}
vec3 starGalaxy(vec3 d,float pitch) {
    vec3 q=d*88.;
    float cloud=ptNoise(q),wisp=ptNoise(3.3*q+1.5*cloud);
    float knot=ptNoise(11.*q+.9*wisp),dust=ptNoise(38.*q+.65*knot);
    float depth=.42*cloud+.31*wisp+.18*knot+.09*dust;
    float latitude=dot(unit(vec3(.382,.924,.0089)),d)+.009*(cloud-.5)+.002*(wisp-.5);
    float lane=exp(-sq(latitude/.0098));
    float absorber=smoothstep(.31,.66,depth)*exp(-sq((latitude+.0014)/.0043));
    vec3 mist=mix(vec3(.41,.54,.88),vec3(1,.77,.565),wisp);
    mist*=.018*lane*(.36+1.85*sq(depth))*(1.-.93*absorber);
    vec2 uv=935.*d.xy,cell=floor(uv);
    uint k=hash32(uint(int(cell.x))*1733u+uint(int(cell.y))*0xa511e9b3u);
    vec2 delta=uv-cell-(.16+.68*vec2(starUniform(k+3u),starUniform(k+13u)));
    vec3 tint=mix(vec3(.45,.6,1),vec3(1,.61,.34),starUniform(k+119u));
    float power=pow(starUniform(k+1u),32.)*(.038+.18*lane)*(1.-.86*absorber);
    vec2 sd=delta/max(1.e-6,935.*pitch);
    return mist+tint*power*exp(-1.47*dot(sd,sd));
}
vec3 starSky(vec3 d,float pitch,float activity) {
    vec3 a=abs(d),f=a.x>max(a.y,a.z) ? d.yzx : (a.y>a.z ? d.zxy : d);
    vec2 uv=255.*f.xy/max(1.e-10,abs(f.z)),cell=floor(uv);
    uint k=hash32(uint(int(cell.x))+1733u*uint(int(cell.y))+(f.z>0. ? 811u : 0u));
    vec2 delta=uv-cell-(.12+.76*vec2(starUniform(k),starUniform(k+23u)));
    vec2 sd=delta/max(1.e-7,255.*pitch);
    float mag=starUniform(k+61u),r=dot(sd,sd);
    vec3 tint=mix(vec3(.58,.72,1),vec3(1,.82,.62),starUniform(k+357u));
    vec3 s=tint*exp(-r*1.43)*pow(mag,12.);
    if (activity>0.) {
        vec3 hot=mix(vec3(.42,.59,1),vec3(1,.623,.34),starUniform(k+357u));
        float psf=exp(-r*1.02)+.042*exp(-r*.14);
        s=mix(s,starGalaxy(d,pitch)+hot*psf*pow(mag,16.),activity);
    }
    return s;
}
float starFilament(vec3 p,vec3 foot,float height,float lean,float width) {
    vec3 center=unit(foot);
    float h=dot(p,center)-1.;
    if (h<0. || h>height+4.*width) return 0.;
    vec3 x=unit(cross(vec3(0,0,1),center)),b=cross(center,x);
    float u=dot(p,x),v=dot(p,b),across=u*lean+v;
    float bend=u-(.35+lean)*h+.009*(ptNoise(63.*p)-.5);
    float dr=length(vec2(bend*(1.49+.52*lean),h))-height+.016*(ptNoise(47.*p)-.5);
    float core=exp(-sq(dr/width)-sq(across/(3.*width)));
    float veil=exp(-sq((dr+2.9*width)/(1.3*width))-sq((across-width)/(5.*width)));
    return (core+.46*veil)*(.02+2.3*sq(ptNoise(p*157.)));
}
float starHydrogen(vec3 p,float h,bool isActive) {
    float strands=ptNoise(183.*p)+.33*ptNoise(478.*p);
    float chromosphere=exp(-h/(.0028+.0016*strands))*(1.+3.*sq(strands));
    float loops=starFilament(p,vec3(.906,.422,.048),.046,.39,.0028)
               +starFilament(p,vec3(.349,.937,-.04),.095,-.27,.0032)
               +starFilament(p,vec3(.420,.907,-.025),.050,.16,.0021)
               +starFilament(p,vec3(-.967,.253,.025),.101,-.47,.0030)
               +starFilament(p,vec3(-.246,-.969,.054),.082,.32,.0025)
               +starFilament(p,vec3(.783,-.622,-.025),.067,.18,.0021);
    float extra=0.;
    if (isActive) extra=starFilament(p,vec3(-.958,.288,.044),.138,-.38,.0022)
                     +starFilament(p,vec3(.398,.919,-.02),.083,-.21,.0026)
                     +starFilament(p,vec3(-.285,-.959,.038),.069,.51,.0021)
                     +starFilament(p,vec3(.829,-.559,-.051),.091,-.26,.0021);
    return 16.*chromosphere+119.*loops+126.*extra;
}
vec3 starQuiet(vec3 p,vec3 rd,vec3 c) {
    float inv=1./sqrt(max(1.,dot(p,p))),r=1./inv,h=r-1.;
    vec3 n=p*inv,pole=unit(vec3(-.251,.959,.13));
    float mu=dot(pole,n),sheet=mu+.17*n.x*n.z+.068*(2.*sq(n.z)-1.);
    float helmet=exp(-sq(sheet/(.043+.42*exp(-h*3.7))));
    vec3 perp=n-mu*pole;
    vec3 field=unit(n+.33*(1.-inv)*mu*perp+.053*(1.-inv)*cross(pole,n));
    vec3 foot=field+.029*(ptNoise(6.*field)-.5)*pole;
    foot.z*=.40+.18*mu*mu;
    float plume=ptNoise(8.1*foot),wisps=ptNoise(29.*foot+.62*plume);
    float silk=ptNoise(104.*foot+.8*wisps);
    float ps=.44*plume+.31*wisps+.25*silk;
    float structure=.09+3.76*ps*ps*ps;
    float wind=(.16+1.35*helmet+.29*sq(1.-mu*mu))*structure;
    float ct=dot(rd,n),thomson=.75*(1.+ct*ct);
    float electrons=pow(inv,3.5)*wind,closed=9.*pow(inv,28.)*(.32+.86*structure);
    float k=c.x*thomson*inv*inv*(electrons+closed);
    float dust=c.y*pow(inv,3.1)*(.08+wind)*(.46+1.6*sq(.5-.5*ct));
    float line=(c.z!=0. && h<.12) ? c.z*starHydrogen(p,h,false) : 0.;
    return (vec3(.94,1,1.083)*k+vec3(1,.012,.036)*dust+vec3(1,.002,.014)*line)*(1.-smoothstep(3.4,5.5,r));
}
vec3 starMagnetic(vec3 p,vec3 rd,vec3 c) {
    float inv=1./sqrt(max(1.,dot(p,p))),r=1./inv,h=r-1.,freedom=1.-inv;
    vec3 n=p*inv,b=vec3(.967*p.x+.255*p.y,.967*p.y-.255*p.x,p.z);
    float bxy2=dot(b.xy,b.xy);
    vec2 u=b.xy/sqrt(max(1.e-5,bxy2));
    float ct=dot(rd,n),mu=u.y+.068*b.z*inv+.037*u.x;
    float sheet=mu-.145*u.x*n.z+.057*sq(n.z);
    float cusp=exp(-sq(sheet/(.052+.46*exp(-2.5*h))));
    float fan=exp(-sq((mu+.33*u.x-.13*n.z)/(.036+.25*inv)));
    float pole=abs(u.y),stretch=1.+.94*freedom*(1.-pole);
    vec3 tangent=vec3(-u.y,u.x,0);
    vec3 root=unit(vec3(u.x,u.y*stretch,0))+tangent*(freedom*u.x*(.18-.39*u.y*u.y));
    root.z=.074*b.z*inv;
    float weather=ptNoise(root*6.7),tide=ptNoise(root*17.+weather);
    vec3 foot=root+tangent*(.069*(weather-.5)+.019*(tide-.5));
    float tilt=sin(8.*h+15.*weather+1.3*b.z);
    vec3 strand=foot+tangent*(.012*tilt+.013*n.z);
    float ropes=ptNoise(57.*strand+.22*tide),threads=ptNoise(217.*strand+.54*ropes);
    vec3 other=root-tangent*(.069*freedom+.017*tilt);
    float swirl=ptNoise(96.*other+.8*weather),silk=ptNoise(343.*other+.45*swirl);
    float broad=.13+3.28*sq(.59*weather+.41*tide);
    float braid=.09+2.78*sq(.53*ropes+.47*threads)+1.54*sq(.7*swirl+.3*silk);
    float polar=.17+.33*pole+.26*sq(1.-pole);
    float height=max(0.,sqrt(bxy2)-1.),pinch=1.-exp(-1.56*height);
    float spine=u.y+u.x*(.034-.095*pinch)+.0023*b.z;
    float label=spine*(1.+.98*pinch)+.029*pinch*sin(24.*spine+3.8*height+b.z*.6);
    float loop=spine-.12*u.x*pinch;
    float seat=exp(-sq(1.13*label))*(.68+.52*sq(sin(4.36*label+u.x*1.46)));
    vec3 uvw=vec3(label,1.68*u.x+.31*height,.21*b.z);
    float clump=ptNoise(uvw*vec3(15,1,1)),veil=ptNoise(uvw*vec3(79,2,2)+.47*clump);
    float fibre=ptNoise(uvw*vec3(281,3,3)+.43*veil);
    float helix=ptNoise(vec3(loop*172.,1.7*u.x+height,b.z*.37)+.31*clump);
    float fibres=sq(.2+clump)*(.24+2.4*sq(veil)+4.9*sq(sq(fibre))+1.5*sq(helix));
    float streamer=seat*fibres*exp(-sq(.86*b.z));
    float wind=(.99*polar+1.27*cusp+.68*fan)*broad*braid+1.42*streamer;
    float closed=8.1*pow(inv,28.)*(.29+.43*braid);
    float k=c.x*.75*(1.+ct*ct)*(closed+pow(inv,4.72)*wind);
    float dust=c.y*pow(inv,3.02)*(.16+.87*wind)*(.49+1.45*sq(.5-.5*ct));
    float line=(h<.15 && c.z!=0.) ? c.z*starHydrogen(p,h,true) : 0.;
    vec3 pearl=mix(vec3(.76,.948,1.27),vec3(.98,1.028,1.037),tide);
    vec3 red=vec3(1,.007,.034)*(dust*(.18+1.32*sq(freedom)+1.15*sq(helix))+line);
    return (pearl*k+red)*(1.-smoothstep(3.4,5.5,r));
}
float starDensity(vec3 p) { return (.5+ptNoise(6.7*p))/sq(max(1.,dot(p,p))); }
float starComb(vec3 origin,vec3 delta,float depth,uint seed,uint taps) {
    if (depth==0.) return 1.;
    uint order=hash32(seed^0x392c814bu);
    float ends=starDensity(origin+delta)-starDensity(origin);
    float survival=clamp(depth*.15,1./64.,.1);
    bool correct=starUniform(order)<survival;
    vec3 pivot=vec3(0),product=vec3(0),series=vec3(0);
    for (uint k=0u;k<64u;k++) {
        float shift=starUniform(seed+0x9e3779b9u*(k+1u)),sum=(.5-shift)*ends;
        for (uint j=0u;j<taps;j++) sum+=starDensity(origin+delta*((float(j)+shift)/float(taps)));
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
        if (starUniform((order^0x85ebca6bu)+k)*float(k+1u)>=2.) break;
    }
    float acc=0.;
    for (int i=0;i<3;i++) {
        float e=exp(pivot[i]);
        if (e>0.) acc+=e*series[i];
    }
    return acc/3.;
}
struct StarColumn { Ray axis; float b2,start,end; };
StarColumn starColumn(Object m,Ray ray,float dist) {
    float radius=m.x.x;
    vec3 o=(ray.o-m.offset.xyz)/radius;
    float t=-dot(o,ray.d);
    vec3 p=o+t*ray.d;
    float b2=dot(p,p),extent=sqrt(max(0.,5.5*5.5-b2));
    float hiEnd=dist>=far ? extent : min(dist/radius-t,extent);
    return StarColumn(Ray(starRotate(p,m.base.z),starRotate(ray.d,m.base.z)),b2,max(-t,-extent),hiEnd);
}
float coronalT(Object m,Ray ray,float dist,uint key) {
    if (m.optic.w==0.) return 1.;
    StarColumn q=starColumn(m,ray,dist);
    if (!(q.start<q.end)) return 1.;
    float d=q.end-q.start;
    return starComb(q.axis.o+q.start*q.axis.d,d*q.axis.d,d*m.optic.w,key,8u);
}
vec3 starIntegrate(Object m,StarColumn q,uint s,uint strata,uint seed) {
    if (q.start>=q.end) return vec3(0);
    float width=.045+min(1.9,1.5*abs(q.b2-1.));
    float first=asinh(q.start/width),end=asinh(q.end/width),activity=m.finish.y;
    uint cap=q.b2<1.27 ? 144u : (q.b2<3. ? 80u : 48u);
    if (activity>0.) cap=q.b2<1.39 ? 192u : (q.b2<3. ? 48u : 28u);
    uint steps=(cap+strata-1u)/strata;
    float dx=(end-first)/float(steps);
    float tr=1.,prevZ=q.start,span=q.end-q.start;
    vec3 total=vec3(0);
    for (uint j=0u;j<steps;j++) {
        float z=width*sinh(first+dx*(float(j)+(float(s)+.5)/float(strata)));
        if (m.optic.w>0. && z>prevZ) {
            float d=z-prevZ;
            uint taps=steps==1u ? 8u : uint(clamp(ceil(8.*d/span),1.,8.));
            tr*=starComb(q.axis.o+prevZ*q.axis.d,d*q.axis.d,d*m.optic.w,hash32(seed+j),taps);
            prevZ=z;
        }
        vec3 p=q.axis.o+z*q.axis.d;
        vec3 color=activity<1. ? starQuiet(p,q.axis.d,m.cone.xyz) : vec3(0);
        if (activity>0.) color=mix(color,starMagnetic(p,q.axis.d,m.cone.xyz),activity);
        if (m.optic.w>0.) color*=tr;
        total+=color*sqrt(sq(width)+sq(z));
    }
    return total*(dx*luma(m.emit.xyz)*m.base.x);
}
vec3 starCorona(Ray r,float len,bool missed,float pitch,uint s,uint strata,uint seed) {
    vec3 total=vec3(0);
    for (uint i=0u;i<cam.draws;i++) {
        Object m=objects[i];
        if (m.finish.w!=4.) continue;
        if (peak(m.cone.xyz)>0.) {
            vec3 c=starIntegrate(m,starColumn(m,r,len),s%strata,strata,seed);
            total+=c;
            if (hasGroups) lgAdd(lightGroup(m),c);
        }
        if (m.cone.w!=0. && missed) {
            vec3 c=m.cone.w*starSky(r.d,pitch,m.finish.y);
            total+=c;
            if (hasGroups) lgAdd(0u,c);
        }
    }
    return total;
}
uint stellarLimb(vec2 p,uint count) {
    Lens pin=lensAt(.5);
    vec3 axis=unit(pinhole(pin,p+.5));
    bool edge=false;
    if (cam.orbit!=none) {
        Object o=objects[cam.orbit];
        float radius=o.cone.x,relief=o.cone.y!=0. ? o.cone.y : .017*radius;
        vec3 center=o.offset.xyz-pin.eye;
        float height=length(cross(center,axis))-radius;
        float width=2.*pin.slope*length(center)/float(cam.size.y);
        // Vulkan rejects moving regolith, so orbit sweep is 0.
        edge=abs(height)<relief+3.*width;
        if (edge) count=max(count,64u);
        else if (height>0.) count=min(count,2u);
    }
    uint edgeBudget=uint(cam.shutter.w);
    for (uint j=0u;j<cam.lights && edgeBudget>count;j++) {
        Object m=objects[objects[j].light];
        if (m.finish.w!=4.) continue;
        vec3 delta=m.offset.xyz-pin.eye,mid=cross(delta,axis);
        float width=2.*pin.slope*length(delta)/float(cam.size.y),sweep=0.;
        if (hasCamMotion && cam.closeEye.w!=0.) {
            for (int k=0;k<2;k++) {
                Lens end=lensAt(float(k));
                vec3 dir=unit(pinhole(end,p+.5));
                sweep=max(sweep,length(cross(m.offset.xyz-end.eye,dir)-mid));
            }
        }
        if (abs(length(mid)-m.x.x)<max(1.68*width,sweep+width))
            count=(cam.orbit!=none && !edge && sweep<width) ? min(64u,edgeBudget) : edgeBudget;
    }
    return count;
}
