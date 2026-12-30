// Height-exponential fog integrates over specular path length, respecting
// the near cutoff and the maximum opacity across all segments.
vec4 fog(Ray r,float t,float walked,float prior) {
    float start=max(0.,cam.fog0.w-walked);
    if (t<=start || prior>=cam.fog1.w) return vec4(0);
    float optical=cam.fog0.x*(t-start),falloff=cam.fog0.y;
    if (falloff>0.) {
        float a=-falloff*(r.o.y+start*r.d.y-cam.fog0.z);
        float b=-falloff*(r.o.y+t*r.d.y-cam.fog0.z);
        float u=max(a,b),d=abs(a-b);
        if (u< -80.) return vec4(0);
        float phi=d<1.e-4 ? 1.-.5*d+d*d/6. : (1.-exp(-min(d,80.)))/d;
        optical=u>80. ? far : optical*exp(u)*phi;
    }
    float opacity=min(1.-exp(-max(0.,optical)),(cam.fog1.w-prior)/max(1.e-6,1.-prior));
    vec3 color=cam.fog1.xyz;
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

struct Result { vec3 light; uint id; vec4 normalZ,tintRough; float second; };
struct Path {
    Ray ray;
    uint mask,inside;
    vec3 weight,lastGloss;
    float spread;
    bool receiver,caustic;
};

bool glint(Ray ray,uint mask,out vec3 color) {
    Hit h=traceRay(ray,mask,0.,far,0u,false);
    if (h.id==none) {
        if (cam.shutter.z==0.) return false;
        color=escaped(ray.d,0.,none,false);
        return true;
    }
    if (hasFog) return false;
    Object m=objects[h.id];
    if (m.finish.w<=0. && (m.medium.w>1. || m.pbr.y!=0. || peak(m.emit.xyz)<=0.)) return false;
    color=emitted(h.id,ray.o+h.t*ray.d,-ray.d)*lampSpecScale(m);
    return true;
}

// Sample an interface or a finite absorbing slab. A split reflection
// contributes immediately only when it ends at a known emitter.
void glass(inout Path path,inout vec3 light,Hit h,Surface s,uint bounce,uint depth,float u) {
    Object m=objects[h.id];
    vec3 n=s.axes[2],incoming=path.ray.d;
    bool slab=m.finish.w==0. && m.media.w>0.;
    float eta=slab || s.front ? 1./m.medium.w : m.medium.w;
    float ci=saturate(-dot(n,incoming));
    float ct=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
    float R=dielectric(ci,eta,ct);
    vec3 d=reflect(incoming,n);
    bool transmit=false;
    if (slab) {
        R*=saturate(m.surface.z);
        vec3 T=exp(-m.medium.xyz*(m.media.w/max(ct,.1)));
        vec3 pass=sq(1.-R)*T/max(vec3(1.e-6),1.-sq(R)*T*T);
        vec3 reflected=R+pass*R*T;
        float prob=peak(reflected)>0. ? clamp(peak(reflected)/max(1.e-6,peak(reflected)+peak(pass)),.05,.95) : 0.;
        transmit=u>=prob;
        if (transmit) { path.weight*=pass/(1.-prob); d=incoming; }
        else path.weight*=reflected/prob;
    } else if (ct>0.) {
        vec3 rho=m.film.x>0. ? reflectance(h.id,s.front ? ci : ct) : vec3(R);
        float prob=(rho.x+rho.y+rho.z)/3.;
        vec3 radiance;
        if (path.inside==none && depth+1u<uint(cam.quality.y) && depth<4u &&
            glint(Ray(offset(s.point,s.geometric),d),bounce,radiance)) {
            light+=path.weight*rho*radiance;
            prob=0.;
        }
        transmit=u>=prob;
        if (transmit) {
            path.weight*=(1.-rho)/(1.-prob);
            d=unit(eta*incoming+(eta*ci-ct)*n);
            path.inside=s.front ? h.id : none;
            path.spread*=eta;
        } else path.weight*=rho/prob;
    }
    if (transmit) path.caustic=true;
    else {
        path.mask=bounce;
        path.lastGloss=vec3(1);
        if (ct>0. || slab) path.receiver=false;
    }
    path.ray=Ray(offset(s.point,transmit ? -s.geometric : s.geometric),d);
}

Result integrate(mat3 axes,vec2 pos,uint pixel,Net n) {
    Result result=Result(vec3(0),none,vec4(0,0,0,60000),vec4(1,1,1,-1),0.);
    Path p=Path(primary(axes,pos,n),1u,none,vec3(1),vec3(0),2.*cam.eye.w/float(cam.size.y),false,false);
    float pdf=0.,width=0.,minAlpha=0.,walked=0.,opacity=0.;
    vec3 lastLtPos=vec3(0),lastLtN=vec3(0);
    bool fogPath=true;
    uint limit=uint(cam.quality.y);
    for (uint depth=0u;depth<=limit;depth++) {
        uint key=depth*12u;
        bool terminal=depth==limit;
        Ray r=p.ray;
        Hit hit=traceRay(r,p.mask,0.,far,0u,false);
        if (hit.id==none) {
            uint back=depth==0u && cam.backdrop!=none ? pixel : none;
            result.light+=p.weight*escaped(r.d,pdf,back,terminal);
            break;
        }
        if (depth==0u) {
            result.id=hit.id;
            result.normalZ.w=hit.t*dot(r.d,axes[2]);
        } else if (depth==1u) result.second=hit.t;
        if (hasFog && !terminal && fogPath && p.inside==none) {
            vec4 haze=fog(r,hit.t,walked,opacity);
            result.light+=p.weight*haze.xyz*haze.w;
            p.weight*=1.-haze.w;
            opacity+=haze.w*(1.-opacity);
            walked+=hit.t;
        }
        if (hasGlass && p.inside!=none) {
            vec3 sigma=objects[p.inside].medium.xyz;
            vec3 att=exp(-sigma*hit.t);
            if (objects[p.inside].pbr.y==0.) {
                vec3 integral=mix(vec3(hit.t),(1.-att)/max(sigma,vec3(1.e-6)),greaterThan(sigma,vec3(1.e-6)));
                result.light+=p.weight*objects[p.inside].emit.xyz*integral;
            }
            p.weight*=att;
        }
        Object m=objects[hit.id];
        if (m.finish.w>0. || (!terminal && m.medium.w<=1. && m.pbr.y==0. && peak(m.emit.xyz)>0.)) {
            if (hasGlass && p.receiver && p.caustic && p.inside==none &&
                cam.quality.z>0. && cam.limits.x>0. && limit>=4u) break;
            float mis=pdf>0. && m.finish.w>0. ? balance(pdf,lightPdf(hit.id,r,hit.t,lastLtPos,lastLtN)) : 1.;
            vec3 flux=emitted(hit.id,r.o+r.d*hit.t,-r.d);
            vec3 scale=mix(vec3(lampDiffScale(m)),vec3(lampSpecScale(m)),p.lastGloss);
            result.light+=p.weight*flux*scale*mis;
            break;
        }
        if (terminal) break;
        width+=p.spread*hit.t;
        Surface s=surfaceAt(hit,r,width,depth==0u ? axes : basis(r.d),depth==0u);
        if (m.pbr.y!=0.) {
            vec3 em=s.emission;
            if (m.finish.w==-3.)
                em*=studioBackface(m,-r.d) ? vec3(0) : mix(vec3(lampDiffScale(m)),vec3(m.lamp.w),p.lastGloss);
            result.light+=p.weight*em;
            if (m.finish.w==-3.) break;
        }
        float residual=draw(n,key+11u);
        float clear=hasGlass && m.medium.w>1. ? m.lamp.w : 0.;
        bool transmit=hasGlass && m.medium.w>1. && (p.inside!=none || residual<clear);
        if (depth==0u) {
            result.normalZ.xyz=s.axes[2];
            vec3 tint=s.base*mix(s.ao,1.,s.metal);
            result.tintRough=transmit ? vec4(1,1,1,-.5) : vec4(max(tint,vec3(.015)),s.rough);
        }
        uint bounce=4u|(4u<<uint(m.closeY.w));
        if (transmit) {
            glass(p,result.light,hit,s,bounce,depth,draw(n,key+7u));
            pdf=0.;
            continue;
        }
        if (clear>0.) residual=(residual-clear)/(1.-clear);
        p.mask=bounce;
        if (minAlpha>0. && m.medium.w<=1.) {
            s.rough=max(s.rough,sqrt(minAlpha));
            s.coatRough=max(s.coatRough,sqrt(minAlpha));
        }
        Closure l=finish(hit.id,s,-r.d);
        if (depth==0u && cam.contactRange>0. && peak(l.kd)>0.) {
            Net probe=Net(n.seed+0x7ebf5b1du,n.index);
            float b=draw(probe,1u);
            vec3 d=basis(s.geometric)*vec3(disk(draw(probe,0u),b),sqrt(1.-b));
            if (traceRay(Ray(offset(s.point,s.geometric),d),2u,0.,cam.contactRange,0u,true).id!=none)
                l.kd*=1.-cam.contactLoss;
        }
        // If the last direct estimate competes with BSDF sampling,
        // trace that complementary ray all the way to a light or dome.
        bool sources=cam.lights!=0u || cam.envP>0.;
        bool last=depth+1u==limit && !(depth>0u && sources && l.ps+l.pc>0.);
        if (sources) result.light+=p.weight*direct(s,l,n,key,last);
        if (last) break;
        float z=draw(n,key+10u);
        vec3 d=scatter(l,n,key,z,s.axes);
        vec3 normal=hasCoat && z<l.pc ? s.coatAxes[2] : s.axes[2];
        bool back=dot(d,normal)<0. || (l.through==0. && dot(d,s.geometric)<=0.);
        if (back && (l.through==0. || z<l.ps+l.pc)) break;
        Response f=evaluate(l,d,s.axes);
        pdf=f.pdf;
        if (!(pdf>1.e-9)) break;
        if (cam.lights!=0u) { lastLtPos=offset(s.point,s.geometric); lastLtN=lightPickNormal(s,l); }
        vec3 total=f.matte+f.spec;
        p.lastGloss=f.spec/max(vec3(1.e-10),total);
        p.weight*=total/pdf;
        if (peak(p.weight)<=0.) break;
        if (depth>=2u) {
            float survive=min(.96,sqrt(peak(p.weight)));
            if (residual>=survive) break;
            p.weight/=survive;
        }
        p.receiver=depth==0u;
        float br=z<l.pc ? l.gloss : (z<l.ps+l.pc ? sq(s.rough) : 1.);
        fogPath=fogPath && z<l.ps+l.pc && br<.25;
        p.spread=max(p.spread,.32*br);
        float fg=cam.tuning.w;
        if (fg>0.) minAlpha=max(minAlpha,saturate(br*(fg/(fg+1.))));
        p.ray=Ray(offset(s.point,back ? -s.geometric : s.geometric),d);
    }
    return result;
}
