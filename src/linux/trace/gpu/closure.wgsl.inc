// Anisotropic GGX VNDF. Use the reference's directional furnace table,
// including incidence heading (a 2D roughness LUT would lose the brush).
fn smith(v:vec3f,a:vec2f)->f32 {
    return 2.*v.z/max(1.e-7,v.z+length(vec3f(v.xy*a,v.z)));
}
fn normalSample(view:vec3f,a:vec2f,xy:vec2f)->vec3f {
    let v=unit(vec3f(view.xy*a,view.z));
    let t=select(vec3f(1,0,0),unit(vec3f(-v.y,v.x,0)),v.z<.99999);
    let p=vec2f(xy.x,mix(sqrt(saturate(1.-xy.x*xy.x)),xy.y,.5*(1.+v.z)));
    let h=t*p.x+cross(v,t)*p.y+v*sqrt(saturate(1.-dot(p,p)));
    return unit(vec3f(h.xy*a,max(0.,h.z)));
}
fn grid(k:u32,xy:vec2f)->vec2f {
    let i=vec2u(min(vec2f(26),xy));
    let d=xy-vec2f(i);
    let p=k*784u+i.x+28u*i.y;
    let a=mix(tables.energy[p],tables.energy[p+1u],d.x);
    let b=mix(tables.energy[p+28u],tables.energy[p+29u],d.x);
    return mix(a,b,d.y);
}
fn energy(v:vec3f,rough:f32,aniso:f32)->vec2f {
    let xy=vec2f(sqrt(saturate(v.z)),saturate(rough))*27.;
    if(aniso==0.) {return grid(0u,xy);}
    let aspect=sqrt(1.-.92*abs(aniso));
    let s=saturate((1.-aspect)/(1.-sqrt(.08)))*9.;
    let t=saturate(sq(select(v.x,v.y,aniso<0.))/max(1.e-7,dot(v.xy,v.xy)))*4.;
    let i=min(u32(s),8u);let j=min(u32(t),3u);
    let k=i*5u+j;
    let a=mix(grid(k,xy),grid(k+1u,xy),t-f32(j));
    let b=mix(grid(k+5u,xy),grid(k+6u,xy),t-f32(j));
    return mix(a,b,s-f32(i));
}
struct Closure {
    f0:vec3f, f0Diel:vec3f, kd:vec3f, remaining:vec3f, boost:vec3f, view:vec3f,
    fuzzColor:vec3f, fuzzLtc:vec3f,
    alpha:vec2f, ps:f32, tail:f32, tailDiel:f32, diffuseRough:f32, fuzzWeight:f32, pf:f32, through:f32, kind:f32,
    coatAxes:mat3x3f, coatView:vec3f, coatBoost:vec3f, coatReturn:vec3f, coat:f32, gloss:f32, pc:f32, id:u32,
    fiber:bool, strand:Fiber,
}
fn finish(id:u32,s:Surface,view:vec3f)->Closure {
    var l:Closure;
    let m=objects[id];
    l.id=id;
    let inst=m.finish.w==0.;
    l.kd=s.base*s.ao;
    l.view=view*s.axes;
    l.view.z=max(.00001,l.view.z);
    l.coatAxes=s.coatAxes;
    l.coatView=view*s.coatAxes;
    l.coatView.z=max(.00001,l.coatView.z);
    l.remaining=vec3f(1);
    l.kind=m.finish.w;
    l.diffuseRough=select(0.,saturate(m.surface.y),inst);
    if(l.kind<0.) {
        let aniso=m.optic.x;
        let a=sqrt(1.-.92*abs(aniso));
        let axis=max(vec2f(.0004),sq(s.rough)*vec2f(1./a,a));
        l.alpha=select(axis,axis.yx,aniso<0.);
        return l;
    }
    if(hasFiber && s.strand.y!=0.) {
        let n=select(.30,max(.10,m.optic.x),m.optic.x>0.);
        l.fiber=true;l.strand=fiberFinish(s,view,n);
        l.kd=vec3f(0);
        l.ps=1.;
        l.gloss=s.rough;
        l.alpha=vec2f(s.rough,n);
        return l;
    }
    l.through=max(0.,m.lamp.z);
    if(hasMatExt) {meCloReset(m);}
    let mf=meFinishInit(m,&l);
    if(hasMatExt) {meTransScale(s.ao);}
    var under=peak(select(l.kd,meDiffWeight(l.kd,l.through),hasMatExt));
    if(hasGloss) {
        let n=select(m.film.w,mf.baseIor,hasMatExt);
        let coatW=select(m.finish.x,mf.coatW,hasMatExt);
        let coatIor=select(m.coat.w,mf.coatIor,hasMatExt);
        var f0=sq((1.-n)/(1.+n));
        var alpha=sq(s.rough);
        var rough=s.rough;
        var coatRough=s.coatRough;
        var coatAddFull=0.;
        if(hasCoat && coatW>0.) {
            l.coat=coatW;
            if(l.through>0. && s.footprint>0.) {
                let fp=saturate(s.footprint*18.);
                coatRough=sqrt(saturate(coatRough*coatRough+fp*fp*.14));
            }
            let q=n/coatIor;
            f0=mix(f0,sq((1.-q)/(1.+q)),l.coat);
            let coatAdd=select(sq(sq(coatRough)),max(0.,sq(sq(coatRough))-s.coatWiden),hasSpecAa);
            coatAddFull=2.*l.coat*coatAdd;
            alpha=sqrt(min(1.,sq(alpha)+coatAddFull));
            rough=sqrt(alpha);
        }
        l.kd*=1.-s.metal;
        if(hasMatExt) {meTransScale(1.-s.metal);}
        let diffW=select(l.kd,meDiffWeight(l.kd,l.through),hasMatExt);
        under=peak(diffW);
        var specOn=false;
        var albedo=vec3f(0.);
        if(hasMatExt) {
            let ms=meFinishSpec(&l,s,mf,f0,alpha,rough,coatAddFull);
            albedo=ms.xyz;specOn=ms.w>0.;
        } else {
            let sw=select(1.,max(0.,m.surface.z),inst);
            let st=select(vec3f(1),saturate(m.spec_tint.xyz),inst);
            let dielectric=min(1.,f0*sw);
            let wetScale=1.-.94*s.water;
            let dielF0=min(vec3f(1),dielectric*st);
            l.tailDiel=min(1.,sw*saturate(25.*f0));
            l.f0Diel=dielF0*wetScale;
            l.tail=mix(l.tailDiel,1.,s.metal);
            l.f0=mix(dielF0,s.base,s.metal)*wetScale;
            if(peak(l.f0)>0. || l.tail>0. || l.coat>0.) {
                specOn=true;
                let aniso=m.optic.x;
                let a=sqrt(1.-.92*abs(aniso));
                let axis=max(vec2f(.0004),alpha*vec2f(1./a,a));
                l.alpha=select(axis,axis.yx,aniso<0.);
                let e=energy(l.view,rough,aniso);
                l.boost=1.+l.f0*((1.-e.x)/max(.0001,e.x));
                albedo=l.boost*(l.f0*e.x+(1.-l.f0)*(l.tail*e.y));
                // Only the dielectric share sits above the (1 - metallic) diffuse substrate.
                let dielBoost=1.+l.f0Diel*((1.-e.x)/max(.0001,e.x));
                let dielAlbedo=dielBoost*(l.f0Diel*e.x+(1.-l.f0Diel)*(l.tailDiel*e.y));
                l.remaining=saturate(1.-dielAlbedo);
                if(s.metal>0. && s.metal<1.) {
                    l.remaining=min(l.remaining,saturate((1.-albedo)/(1.-s.metal)));
                }
            }
        }
        if(specOn) {
            var coatR=vec3f(0);
            var trans=vec3f(1);
            if(hasCoat && l.coat>0.) {
                let refl=coatFinish(&l,alpha,coatRough,albedo);
                coatR=l.coat*refl;
                trans=mix(vec3f(1),l.coatReturn,l.coat);
            }
            let wc=peak(coatR);
            let ws=peak(trans*albedo);
            let wd=peak(trans*l.remaining*diffW);
            let wt=wc+ws+wd;
            under=wt;
            if(wt>1.e-6) {
                if(hasCoat && l.coat>0.) {l.pc=clamp(wc/wt,l.coat*mix(.25,.05,coatRough),.95);}
                else {l.pc=0.;}
                l.ps=select((1.-l.pc)*select(clamp(ws/max(ws+wd,1.e-6),mix(.25,.05,rough),.98),1.,wd<=1.e-6),0.,ws<=1.e-6);
            } else {
                l.pc=0.;
                l.ps=0.;
            }
            if(hasMatExt && mf.fiberCloth && l.ps==0. && l.pc==0.) {
                l.kd*=l.remaining;meTransScale3(l.remaining);l.remaining=vec3f(1.);
            }
        }
    }
    if(hasFuzz && inst) {
        let fp=meFuzzParams(m);
        if(fp.w>0.) {
            let fw=saturate(fp.w);
            let ltc=fuzzLtcLookup(l.view.z,clamp(meFuzzRough(m),.01,1.));
            if(ltc.x>=1.e-5 && ltc.z>=1.e-5) {
                let fc=select(fp.xyz,fp.xyz*s.ao,hasMatExt);
                l.fuzzWeight=fw;
                l.fuzzColor=fc;
                l.fuzzLtc=ltc;
                let wf=fw*ltc.z*peak(fc);
                let wu=(1.-fw*ltc.z)*under;
                if(wf>1.e-6) {
                    let pf=select(clamp(wf/(wf+wu),.05*fw,.95),1.,wu<=1.e-6);
                    l.pf=pf;
                    let keep=1.-pf;
                    l.pc*=keep; l.ps*=keep;
                }
            }
        }
    }
    return l;
}
// OpenPBR 1.0 / Portsmouth et al. 2024 EON rough diffuse (BRDF * nl).
// Singularity-free Fujii G(mu) and analytic cancellation of (1 - E_f)/(1 - E_avg).
fn eonG(mu:f32)->f32 {
    let m=saturate(mu);
    let s=sqrt(max(0.,1.-m*m));
    let t1=s*(acos(m)-m*s);
    let t2=(2./3.)*s*(m*(1.+s+s*s)/(1.+s)-1.);
    return (t1+t2)/pi;
}
fn eonDiffuse(rho:vec3f,rough:f32,l:vec3f,v:vec3f,nl:f32,nv:f32)->vec3f {
    if(rough<=0.) {return rho*(nl/pi);}
    let r=saturate(rough);
    let c1=.5-2./(3.*pi);
    let c2=2./3.-28./(15.*pi);
    let af=1./(1.+c1*r);
    let s=l.x*v.x+l.y*v.y;
    let t=select(1.,max(1.e-6,max(nl,nv)),s>0.);
    let f_ss=(rho/pi)*(af*max(0.,1.+r*s/t));
    let e_avg=af*(1.+c2*r);
    let dv=max(0.,c1-eonG(nv));
    let dl=max(0.,c1-eonG(nl));
    let rho_ms=(rho*rho)*e_avg/max(vec3f(1.e-7),1.-rho*(1.-e_avg));
    let f_ms=(rho_ms/pi)*(af*r*dv*dl/(c1-c2));
    return (f_ss+f_ms)*nl;
}
fn phase(mu:f32,g:f32)->f32 {
    let q=1.+g*g-2.*g*mu;
    return (1.-g*g)/(q*sqrt(q));
}
fn rock(l:Closure,d:vec3f)->vec3f {
    let nv=l.view.z;
    let nl=d.z;
    let cosine=clamp(dot(d,l.view),-1.,1.);
    let r=l.alpha.x;
    let a=1.-.5*r/(r+.33);
    let b=.45*r/(r+.09);
    let rough=a+b*max(0.,cosine-nv*nl)/max(nl,nv);
    if(l.kind!=-2.) {return l.kd*(nl/pi)*rough;}
    let opposition=1.32/(1.+sqrt((1.-cosine)/max(1.e-6,1.+cosine))/.066);
    let p=.79*phase(cosine,.355)+.21*phase(cosine,-.32);
    let gamma=sqrt(1.-min(l.kd,vec3f(.76)));
    let h=(1.+2.*nl)*(1.+2.*nv)/((1.+2.*nl*gamma)*(1.+2.*nv*gamma));
    let dust=1.+.44*sq(sq(1.-nv))*(1.-nv)*saturate(-cosine);
    return l.kd*(dust*nl/(4.*pi*(nl+nv)))*(p*(1.+opposition)+(h-1.)*rough);
}
fn density(v:vec3f,h:vec3f,a:vec2f)->f32 {
    let u=vec3f(h.xy/a,h.z);
    let hPdf=1./(pi*a.x*a.y*sq(dot(u,u)));
    return hPdf*smith(v,a)/(4.*max(1.e-6,v.z));
}
struct Eval { matte:vec3f, spec:vec3f, pdf:f32, }
fn evaluate(l:Closure,world:vec3f,axes:mat3x3f)->Eval {
    if(hasFiber && l.fiber) {return fiberEval(l.strand,world);}
    let d=world*axes;
    let hasC=hasCoat && l.coat>0.;
    let dcDir=select(d,world*l.coatAxes,hasC);
    if(d.z<=0. && l.through==0. && !(hasC && dcDir.z>0.)) {return Eval();}
    var coat=vec3f(1);
    if(hasC) {coat=mix(coat,l.coatReturn*coatPath(l.id,max(1.e-5,abs(dcDir.z))),l.coat);}
    let pf=select(0.,min(l.pf,max(0.,1.-l.ps-l.pc)),hasFuzz && l.pf>0.);
    let pd=max(0.,1.-l.ps-l.pc-pf);
    var e=Eval();
    if(d.z>0. || l.through>0.) {
        var diffuse=select(l.through,1.-l.through,d.z>=0.)*abs(d.z)/pi;
        if(hasMatExt && d.z<0.) {diffuse=meTransPdf(l.view,d,l.through);}
        var kd=l.kd*l.remaining;
        if(d.z<0. && l.through>0.) {
            if(hasMatExt) {kd=meTransKd(l.kd,l.remaining);}
            else {kd*=pow(saturate(l.kd/max(peak(l.kd),1.e-4)),vec3f(.42));}
        }
        e=Eval(kd*diffuse,vec3f(0),diffuse*pd);
        if(l.kind<0.) {e.matte=rock(l,d);return e;}
        if(hasGloss && d.z>0. && l.ps>0.) {
            let h=unit(l.view+d);
            var pdf=0.;var diffScale=l.remaining;var gloss=vec3f(0.);
            if(hasMatExt) {
                let mg=meEvalGloss(l,d,h);
                gloss=mg.gloss;diffScale=mg.diffScale;pdf=mg.pdf;
            } else {
                pdf=density(l.view,h,l.alpha);
                let vh=saturate(dot(l.view,h));let cosI=1.-vh;
                let p5=sq(sq(cosI))*cosI;
                let f=mix(l.f0,vec3f(1),l.tail*p5);
                let fd=mix(l.f0Diel,vec3f(1),l.tailDiel*p5);
                diffScale=min(1.-fd,l.remaining);
                gloss=pdf*f*smith(d,l.alpha)*l.boost;
            }
            e.pdf+=l.ps*pdf;
            if(l.diffuseRough>0.) {
                e.matte=eonDiffuse(l.kd,l.diffuseRough,d,l.view,d.z,l.view.z)*diffScale*(1.-l.through)*coat;
            } else {
                e.matte=l.kd*diffScale*diffuse*coat;
            }
            e.spec=gloss*coat;
            if(hasDetail && l.kind==0. && objects[l.id].cone.w==8. && !(hasFuzz && l.fuzzWeight>0.)) {
                let power=2./(1.+sqrt(l.alpha.x*l.alpha.y));
                let pile=(2.+power)*pow(saturate(1.-h.z*h.z),.5*power)/tau;
                let w=.187*saturate(objects[l.id].finish.y)*(1.-objects[l.id].emit.w);
                let nv=l.view.z;
                e.matte*=1.-w;
                e.spec=mix(e.spec,coat*(pile*d.z/(4.*(d.z+nv-d.z*nv))),w);
            }
        } else {
            if(d.z>0. && l.diffuseRough>0.) {
                e.matte=eonDiffuse(l.kd,l.diffuseRough,d,l.view,d.z,l.view.z)*l.remaining*(1.-l.through);
            }
            if(hasC) {e.matte*=coat;}
        }
    }
    if(hasGloss && hasC && (l.ps>0. || l.pc>0.) && dcDir.z>0.) {
        let vc=l.coatView;let hc=unit(vc+dcDir);
        let axis=vec2f(l.gloss);
        let dc=density(vc,hc,axis);
        e.spec+=dc*l.coat*reflectanceExt(l.id,saturate(dot(vc,hc)),l.coat,meCoatParam(l.id).w,meFilmNm(l.id))*smith(dcDir,axis)*l.coatBoost;
        e.pdf+=l.pc*dc;
    }
    if(hasFuzz && l.fuzzWeight>0.) {
        let att=1.-l.fuzzWeight*l.fuzzLtc.z;
        e.matte*=att;
        e.spec*=att;
        if(d.z>0.) {
            let df=fuzzEvalLtc(l.view,d,l.fuzzLtc.x,l.fuzzLtc.y);
            e.matte+=l.fuzzColor*(l.fuzzWeight*l.fuzzLtc.z*df);
            e.pdf+=pf*df;
        }
    }
    return e;
}
fn scatter(l:Closure,n:Net,key:u32,z:f32,axes:mat3x3f)->vec3f {
    let b=draw(n,key+9u);
    let a=draw(n,key+8u);
    if(hasFiber && l.fiber) {return fiberScatter(l.strand,vec3f(a,b,z));}
    let xy=disk(a,b);
    let pf=select(0.,min(l.pf,max(0.,1.-l.ps-l.pc)),hasFuzz && l.pf>0.);
    if(hasFuzz && pf>0. && z>=1.-pf) {
        return axes*fuzzSampleLtc(l.view,xy,sqrt(max(0.,1.-b)),l.fuzzLtc.x,l.fuzzLtc.y);
    }
    if(hasGloss && z<l.ps+l.pc) {
        if(hasCoat && l.coat>0. && z<l.pc) {
            return l.coatAxes*reflect(-l.coatView,normalSample(l.coatView,vec2f(l.gloss),xy));
        }
        if(hasMatExt) {return meScatterGloss(l,a,b,z,xy,axes);}
        return axes*reflect(-l.view,normalSample(l.view,l.alpha,xy));
    }
    let side=select(-1.,1.,z<(1.-pf)-l.through*max(0.,1.-pf-l.ps-l.pc));
    if(hasMatExt && side<0.) {return meScatterTrans(l,a,b,z,pf,xy,axes);}
    return axes*vec3f(xy,side*sqrt(1.-b));
}
fn dielectric(c:f32,eta:f32,ct:f32)->f32 {
    if(ct<=0.) {return 1.;}
    return .5*(sq((eta*c-ct)/(eta*c+ct))+sq((eta*ct-c)/(eta*ct+c)));
}
struct RoughDiel { ok:bool, transmit:bool, tir:bool, dir:vec3f, scale:vec3f, }
// Isotropic GGX VNDF rough dielectric scatter (mirrors bsdf.c:pt_rough_dielectric).
fn roughDielectric(id:u32,s:Surface,inDir:vec3f,eta:f32,trRough:f32,depth:u32,
                   u0:f32,u1:f32,u2:f32)->RoughDiel {
    let alpha=max(1.e-4,trRough*trRough);
    let a=vec2f(alpha);
    let v=-inDir;
    let lv=v*s.axes;
    if(lv.z<=1.e-6) {return RoughDiel();}
    let lh=normalSample(lv,a,disk(u0,saturate(u1)));
    let h=unit(s.axes*lh);
    var vh=dot(v,h);
    if(vh<=1.e-6) {return RoughDiel();}
    vh=min(vh,1.);
    let ct=sqrt(saturate(1.-eta*eta*(1.-vh*vh)));
    let frRaw=dielectric(vh,eta,ct);
    var rho=vec3f(1.);
    if(ct>0.) {
        rho=vec3f(frRaw);
        if(objects[id].film.x>0.) {rho=reflectance(id,select(ct,vh,s.front));}
    }
    let fr=clamp((rho.x+rho.y+rho.z)*(1./3.),0.,1.);
    var p=select(fr,max(fr,.15),depth<4u);
    var isTir=false;
    if(fr<=1.e-6) {p=0.;}
    else if(fr>=1.-1.e-6 || ct<=0.) {p=1.;isTir=ct<=0.;}
    let doReflect=p>=1. || (p>0. && u2<p);
    var outDir=vec3f(0.);
    var scale=vec3f(0.);
    if(doReflect) {
        outDir=unit(reflect(inDir,h));
        let loV=outDir*s.axes;
        if(loV.z<=0. || dot(outDir,s.geometric)<=0.) {return RoughDiel();}
        scale=(rho/p)*smith(loV,a);
    } else {
        outDir=unit(eta*inDir+(eta*vh-ct)*h);
        let loV=outDir*s.axes;
        if(loV.z>=0. || dot(outDir,s.geometric)>=0. || dot(outDir,-h)<=0.) {return RoughDiel();}
        scale=((vec3f(1.)-rho)/max(1.-p,1.e-6))*smith(vec3f(loV.x,loV.y,-loV.z),a);
    }
    if(!(peak(scale)>0.)) {return RoughDiel();}
    return RoughDiel(true,!doReflect,isTir,outDir,scale);
}
// 8-slot priority-sorted nested dielectric stack (Schmidt & Budge 2002; mirrors mat_ext.h).
// When hasPrio is true, each slot packs (prio << 24u) | obj (draws < 2^24, checked in packet.c).
struct MediumStack { id:array<u32,8>, n:u32, }
fn objPrio(id:u32)->u32 {
    if(!hasPrio) {return 0u;}
    return objects[id].mask>>24u;
}
fn isDielectric(m:Object,prio:u32)->bool {
    return m.medium.w>1. || (hasPrio && prio>0u && m.finish.w==0. && m.medium.w==1. && m.media.w==0.);
}
fn mediumSlotId(v:u32)->u32 {
    if(!hasPrio) {return v;}
    return v&0x00ffffffu;
}
fn mediumTop(st:ptr<function,MediumStack>)->u32 {
    if((*st).n==0u) {return none;}
    return mediumSlotId((*st).id[(*st).n-1u]);
}
fn mediumTopPrio(st:ptr<function,MediumStack>)->u32 {
    if(!hasPrio || (*st).n==0u) {return 0u;}
    return (*st).id[(*st).n-1u]>>24u;
}
fn mediumHas(st:ptr<function,MediumStack>,obj:u32)->bool {
    var i=(*st).n;
    while(i>0u) {
        i--;
        if(mediumSlotId((*st).id[i])==obj) {return true;}
    }
    return false;
}
fn mediumPush(st:ptr<function,MediumStack>,obj:u32) {
    if(mediumHas(st,obj)) {return;}
    let n=(*st).n;
    if(!hasPrio) {
        if(n<8u) {(*st).id[n]=obj;(*st).n=n+1u;}
        else {(*st).id[7u]=obj;}
        return;
    }
    let prio=objPrio(obj);
    let entry=obj|(prio<<24u);
    var pos=n;
    while(pos>0u && ((*st).id[pos-1u]>>24u)>prio) {pos--;}
    if(n<8u) {
        var j=n;
        while(j>pos) {(*st).id[j]=(*st).id[j-1u];j--;}
        (*st).id[pos]=entry;(*st).n=n+1u;
    } else if(pos==0u) {
        return;
    } else if(prio>((*st).id[0u]>>24u)) {
        for(var j=0u;j+1u<pos;j++) {(*st).id[j]=(*st).id[j+1u];}
        (*st).id[pos-1u]=entry;
    } else {
        (*st).id[7u]=entry;
    }
}
fn mediumRemove(st:ptr<function,MediumStack>,obj:u32) {
    let n=(*st).n;
    var i=n;
    while(i>0u) {
        i--;
        if(mediumSlotId((*st).id[i])==obj) {
            for(var j=i;j+1u<n;j++) {(*st).id[j]=(*st).id[j+1u];}
            (*st).n=n-1u;
            return;
        }
    }
}
fn mediumAfterRemove(st:ptr<function,MediumStack>,obj:u32)->u32 {
    let n=(*st).n;
    var i=n;
    while(i>0u) {
        i--;
        if(mediumSlotId((*st).id[i])==obj) {
            if(i+1u==n) {
                if(n>=2u) {return mediumSlotId((*st).id[n-2u]);}
                return none;
            }
            return mediumSlotId((*st).id[n-1u]);
        }
    }
    return mediumTop(st);
}
fn mediumFalseBoundary(st:ptr<function,MediumStack>,hitId:u32,hitPrio:u32,entering:bool)->bool {
    if((*st).n==0u) {return false;}
    if(entering) {return hasPrio && hitPrio<mediumTopPrio(st);}
    return mediumSlotId((*st).id[(*st).n-1u])!=hitId;
}
fn mediumStep(st:ptr<function,MediumStack>,obj:u32,entering:bool)->u32 {
    if(entering) {mediumPush(st,obj);} else {mediumRemove(st,obj);}
    return mediumTop(st);
}
fn mediumIor(obj:u32,lambda:f32)->f32 {
    let m=objects[obj];
    if(m.optic.z>0. && lambda>0.) {return m.medium.w+m.optic.z*(1./sq(lambda)-1./sq(.5876));}
    return m.medium.w;
}
fn mediumEta(st:ptr<function,MediumStack>,hitId:u32,hitPrio:u32,ior:f32,entering:bool,lambda:f32)->f32 {
    let cur=mediumTop(st);
    if(entering) {
        if(cur==none) {return 1./ior;}
        if(hasPrio && hitPrio<mediumTopPrio(st)) {return 1.;}
        let nFrom=mediumIor(cur,lambda);
        return select(nFrom/ior,1.,nFrom==ior);
    }
    let outer=mediumAfterRemove(st,hitId);
    if(outer==none) {return ior;}
    if(cur!=none && cur==outer && cur!=hitId) {return 1.;}
    let nTo=mediumIor(outer,lambda);
    return select(ior/nTo,1.,ior==nTo);
}
