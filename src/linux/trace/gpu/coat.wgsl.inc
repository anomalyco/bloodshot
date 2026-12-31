// Two-interface Airy film in RGB. Roughness and aperture-scale thickness
// variation damp the fringes towards the incoherent multiple return.
fn transmitted(mu:f32,n:f32)->f32 {return sqrt(max(1.e-8,1.-(1.-mu*mu)/sq(n)));}
fn airy(a:f32,b:f32,phase:vec3f,weight:vec3f)->vec3f {
    let mean=sq(a)+sq(1.-sq(a))*sq(b)/max(1.e-8,1.-sq(a*b));
    let z=2.*a*b*cos(phase);
    return saturate(mix(vec3f(mean),(sq(a)+sq(b)+z)/max(vec3f(1.e-8),1.+sq(a*b)+z),weight));
}
fn reflectanceExt(id:u32,mu:f32,coatW:f32,coatIor:f32,filmNm:f32)->vec3f {
    let finish=objects[id].finish;
    let mediumW=objects[id].medium.w;
    let nc=select(mediumW,coatIor,(hasCoat && finish.w==0. && coatW>0.) || mediumW<=1.);
    let film=objects[id].film;
    let c0=max(1.e-5,saturate(mu));
    let c2=transmitted(c0,nc);
    if(filmNm==0.) {return vec3f(dielectric(c0,1./nc,c2));}
    let nf=film.y;let c1=transmitted(c0,nf);
    let as0=(c0-nf*c1)/(c0+nf*c1);let bs=(nf*c1-nc*c2)/(nf*c1+nc*c2);
    let ap=(nf*c0-c1)/(nf*c0+c1);let bp=(nc*c1-nf*c2)/(nc*c1+nf*c2);
    let wave=(tau*nf*c1)/vec3f(610,550,460);
    let variance=sq(film.z)+sq(filmNm)*(.0016+sq(sq(objects[id].optic.y)*(1.-c1)));
    let phase=2.*wave*filmNm;let vis=exp(-2.*wave*wave*variance);
    return .5*(airy(as0,bs,phase,vis)+airy(ap,bp,phase,vis));
}
fn reflectance(id:u32,mu:f32)->vec3f {
    return reflectanceExt(id,mu,objects[id].finish.x,objects[id].coat.w,objects[id].film.x);
}
fn coatPath(id:u32,mu:f32)->vec3f {
    let coat=meCoatParam(id);
    if(all(coat.xyz==vec3f(1))) {return vec3f(1);}
    return pow(coat.xyz,vec3f(.5/transmitted(mu,coat.w)));
}
fn internalReturn(id:u32,mu:f32,albedo:vec3f,fraction:vec3f)->vec3f {
    let coat=meCoatParam(id);
    let n=coat.w;
    let hemi=max(0.,log((10893.*n-1438.2)/(-774.4*n*n+10212.*n+1.)));
    let kr=1.-(1.-hemi)/(n*n);
    let ks=dielectric(mu,1./n,transmitted(mu,n));
    let k=kr+(ks-kr)*fraction;
    return (1.-k)/max(vec3f(1.e-6),1.-k*albedo*coat.xyz);
}
fn coatFinish(l:ptr<function,Closure>,alpha:f32,coatRough:f32,albedo:vec3f)->vec3f {
    let id=(*l).id;
    (*l).gloss=max(.0004,sq(coatRough));
    let e=energy((*l).coatView,coatRough,0.);
    let fc=reflectanceExt(id,1.,(*l).coat,meCoatParam(id).w,meFilmNm(id));
    (*l).coatBoost=1.+fc*((1.-e.x)/max(.0001,e.x));
    let refl=saturate((*l).coatBoost*(fc*e.x+(1.-fc)*e.y));
    let base=saturate(albedo+(*l).remaining*(*l).kd);
    let fraction=saturate(albedo/max(base,vec3f(1.e-6)))*(1.-alpha);
    let z=(*l).coatView.z;
    (*l).coatReturn=(1.-refl)*internalReturn(id,z,base,fraction)*coatPath(id,z);
    return refl;
}
