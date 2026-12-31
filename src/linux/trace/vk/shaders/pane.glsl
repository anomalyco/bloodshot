// Finite parallel-plate panes (BS_DRAW_PANE = -4) and terminal glass glint
// probes (mirrors src/linux/trace/pane.c). Panes are delta boundaries and do
// not consume a scattering bounce; included by integrate.glsl after applyMist.
bool paneOnFace(Object m,vec3 p) {
    vec3 q=p-m.offset.xyz;
    return abs(dot(q,m.nx.xyz))<.5 && abs(dot(q,m.ny.xyz))<.5;
}
vec3 paneDust(vec3 p,vec3 n,float thick,float a,float b) {
    vec3 sum=vec3(0);
    for (uint j=0u;j<cam.lights;j++) {
        uint id=objects[j].light;
        Object m=objects[id];
        if (m.lamp.x<=0. || m.finish.w==4. || m.finish.w==6.) continue;
        bool isPoint=m.finish.w==8.;
        vec3 at=isPoint ? m.offset.xyz : m.offset.xyz+(a-.5)*m.x.xyz+(b-.5)*m.y.xyz;
        vec3 start=dot(at-p,n)>0. ? offset(p,n) : offset(p-thick*n,-n);
        vec3 delta=at-start;
        float d2=dot(delta,delta);
        if (d2<=1.e-12) continue;
        float dist=sqrt(d2);
        vec3 d=delta/dist;
        vec3 flux=isPoint ? pointFlux(m,-d,d2)
                          : emitted(id,at,-d)*min(tau,abs(dot(m.z.xyz,d))*m.nx.w/d2);
        if (peak(flux)>0.) sum+=visibilitySkipped(Ray(start,d),dist,lampIgnore(m),false).xyz*flux*m.lamp.x;
    }
    return sum*(.25/pi);
}
bool paneTerminal(Ray r,Hit h,bool sky,float width,out vec3 value,bool track,vec3 lgScale) {
    value=vec3(0);
    if (h.id==none) {
        if (!sky) return false;
        value=escaped(r.d,0.,none,false,track,lgScale,false);
        return true;
    }
    Object m=objects[h.id];
    if (hasMaps && m.finish.w==-3. && m.pbr.y!=0.) {
        value=studioBackface(m,-r.d) ? vec3(0)
              : surfaceAt(h,r,width,basis(r.d),false,false).emission*lampSpecScale(m);
        if (hasGroups && track) lgAdd(lightGroup(m),lgScale*value);
        return true;
    }
    if (m.finish.w==4. || !(m.finish.w>0. || (m.medium.w<=1. && m.pbr.y==0. && peak(m.emit.xyz)>0.)))
        return false;
    value=emitted(h.id,r.o+r.d*h.t,-r.d)*lampSpecScale(m);
    if (hasGroups && track) lgAdd(lightGroup(m),lgScale*value);
    return true;
}
bool paneLight(vec3 p,vec3 d,float time,float pitch,float walked,out vec3 value) {
    value=vec3(0);
    if (hasMist && cam.mists!=0u) return false;
    Ray r=Ray(p,d);
    Hit h=traceRay(r,4u,0.,far,0u,false);
    if (hasFog && h.id!=none) return false;
    if (!paneTerminal(r,h,true,pitch*(walked+h.t),value,false,vec3(0))) return false;
    if (hasAir) value*=airAttenuationWorld(p,d,h.t,hash32(uint(time*16777216.)));
    return true;
}
vec3 paneRipple(Object m,vec3 incident,vec3 normal,float a,float b) {
    vec2 slope=disk(b,-2.*log(a))*m.cone.z;
    float k=sqrt(1.-.94*abs(m.optic.x));
    slope*=m.optic.x<0. ? vec2(k,1./k) : vec2(1./k,k);
    vec3 x=unit(m.x.xyz),delta=slope.x*x+slope.y*cross(normal,x);
    delta*=min(1.,-.45*dot(incident,normal)/max(1.e-8,length(delta)));
    return reflect(incident,unit(normal+delta));
}
Hit walkPanes(Hit h,inout Ray r,float time,Net n,uint depth,float pitch,
              inout uint mask,inout vec3 weight,inout vec3 sum,inout float pdf,
              bool exterior,float fogDist,float fogOp,inout vec3 eyeVol,inout uint paneHits) {
    float walked=0.;
    for (uint i=0u;i<32u;i++) {
        if (hasMist && cam.mists!=0u && exterior && (depth==0u || (depth==1u && pdf==0.))) {
            vec3 before=sum;
            applyMist(r,h.t,n,i,fogDist+walked,fogOp,weight,sum);
            if (hasMedia && depth==0u && mask==1u) eyeVol+=sum-before;
        }
        if (h.id==none) break;
        Object m=objects[h.id];
        if (m.finish.w!=-4.) break;
        paneHits++;
        uint k=512u+(depth*32u+i)*6u;
        vec3 d=r.d,p=r.o+h.t*d;
        bool entry=dot(d,m.z.xyz)<0.;
        vec3 normal=entry ? m.z.xyz : -m.z.xyz;
        float ci=saturate(-dot(normal,d)),inv=1./m.medium.w,eta=entry ? inv : m.medium.w;
        float ct=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
        vec3 rho=vec3(dielectric(ci,eta,ct));
        if (m.film.x!=0. && ct>0.) rho=reflectance(h.id,entry ? ci : ct);
        vec3 mirror=reflect(d,normal),through=eta*d+(eta*ci-ct)*normal;
        walked+=h.t*(entry ? 1. : inv);
        if (entry && m.lamp.x>0.) {
            float clean=paneClean(m,p,ci,walked*pitch);
            if (depth==0u && clean<1.) {
                vec3 light=paneDust(p,normal,m.cone.x,draw(n,k+1u),draw(n,k+2u));
                sum+=weight*(1.-clean)*saturate(m.base.xyz)*light;
            }
            weight*=clean;
        }
        if (!entry) weight*=exp(-m.medium.xyz*h.t);
        float choose=draw(n,k),leg=m.cone.x/max(1.e-6,ct);
        vec3 rear=p+leg*through,back=rear+leg*reflect(through,normal);
        bool outside=false;
        if (entry && m.cone.y>0. && paneOnFace(m,rear) && paneOnFace(m,back)) {
            if (m.cone.z>0.) mirror=paneRipple(m,d,normal,draw(n,k+3u),draw(n,k+4u));
            vec3 beer=exp(-m.medium.xyz*leg);
            vec3 front=rho,pass=(1.-rho)*(1.-rho)*beer,ghost=pass*rho*beer,tail=(1.-rho)*rho*rho*beer*beer;
            vec3 light;
            if (depth==0u && paneLight(offset(p,normal),mirror,time,pitch,walked,light)) {
                sum+=weight*front*light; front=vec3(0);
            }
            if (depth==0u && paneLight(offset(back,normal),mirror,time,pitch,walked+2.*leg*inv,light)) {
                sum+=weight*ghost*light; ghost=vec3(0);
            }
            float a=peak(front),b=peak(ghost),c=peak(pass),t=peak(tail),total=a+b+c+t;
            float pick=choose*total;
            if (pick<a+b) {
                bool second=pick>=a;
                weight*=(second ? ghost : front)*(total/max(1.e-20,second ? b : a));
                r=Ray(offset(second ? back : p,normal),mirror);
                if (second) walked+=2.*leg*inv;
                mask=4u; pdf=0.;
                outside=true;
            } else if (pick<a+b+c || t==0.) {
                paneHits++; // This shortcut crosses both pane faces.
                weight*=pass*(total/max(c,1.e-20));
                r.o=offset(rear,-normal);
                walked+=leg*inv;
                outside=true;
            } else {
                weight*=tail*(total/t);
                r=Ray(offset(back,-normal),through);
                walked+=2.*leg*inv;
            }
        } else {
            float chance=saturate(luma(rho));
            bool turn=ct<=0. || choose<chance;
            weight*=turn ? rho/max(chance,1.e-8) : (1.-rho)/max(1.-chance,1.e-8);
            r=Ray(offset(p,turn ? normal : -normal),unit(turn ? mirror : through));
            if (turn) mask=4u;
            pdf=0.;
            outside=turn==entry;
        }
        h=traceRay(r,mask,0.,far,0u,false);
        if (hasAir && exterior && outside)
            weight*=airAttenuationWorld(r.o,r.d,h.t,hash32(n.seed+k+n.index*53u));
    }
    if (h.id!=none) {
        if (objects[h.id].finish.w==-4.) { weight=vec3(0); return Hit(far,vec2(0),none,none); }
        r.o-=walked*r.d;
        h.t+=walked;
    }
    return h;
}
bool glint(Ray ray,float time,Net n,uint depth,uint mask,float width,float pitch,out vec3 color,vec3 lgScale) {
    color=vec3(0);
    if (hasMist && cam.mists!=0u) return false;
    Hit h=traceRay(ray,mask,0.,far,0u,false);
    Ray start=ray;
    float reach=h.t;
    bool sky=cam.shutter.z>0.;
    vec3 cover=vec3(1);
    if (hasPane && depth==0u && sky && cam.panes!=0u && h.id!=none && objects[h.id].finish.w==-4.) {
        vec3 unused=vec3(0),unusedVol=vec3(0);
        float pdf=0.;
        uint paneHits=0u;
        h=walkPanes(h,ray,time,n,1u,pitch,mask,cover,unused,pdf,true,0.,0.,unusedVol,paneHits);
    }
    if (hasFog && h.id!=none) return false;
    if (hasAir && hasGroups) cover*=airAttenuationWorld(start.o,start.d,reach,hash32(n.seed+n.index*53u+(depth+1u)*12u));
    if (!paneTerminal(ray,h,sky,width+pitch*h.t,color,hasGroups,hasGroups ? lgScale*cover : vec3(0))) return false;
    if (hasAir && !hasGroups) cover*=airAttenuationWorld(start.o,start.d,reach,hash32(n.seed+n.index*53u+(depth+1u)*12u));
    color*=cover;
    return true;
}
