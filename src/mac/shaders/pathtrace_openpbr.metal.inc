// OpenPBR absorbing slab. All colour is linear; tint denotes *two*
// normal-incidence traversals. The normal Fresnel of the substrate is
// measured in the coat, not in vacuum.
// F0 is invariant under inversion of the IOR ratio.
float normal_R(float relative_ior) { return dielectric_boundary(1.f,relative_ior).reflectance; }
float refracted_cosine(float mu,float ior) {
    // Limit optical distance through a tangential coating.
    return max(1e-4f,dielectric_boundary(mu,1/ior).cos_t);
}
// Hemispherical external dielectric integral, OpenPBR appendix F (1..3).
float hemispherical_R(float eta) {
    if (eta<=1) return 0;
    return max(0.f,log((10893.f*eta-1438.2f)/(-774.4f*eta*eta+10212.f*eta+1.f)));
}
float3 coat_path(float4 coat,float mu) {
    if (!has_coat_tint || all(coat.xyz==1)) return 1;
    return pow(coat.xyz,.5f/refracted_cosine(mu,coat.w));
}
// Eq. 135 for diffuse return, Eq. 138 for smooth specular return. Blend
// internal reflectivities by the substrate's specular energy fraction.
float3 coat_delta(float4 coat,float mu,float3 albedo,float3 fraction) {
    float eta=coat.w;
    float kr=1-(1-hemispherical_R(eta))/sq(eta);
    float ks=dielectric_boundary(mu,1/eta).reflectance;
    float3 k=mix(float3(kr),float3(ks),fraction);
    return (1-k)/max(float3(1e-6f),1-k*albedo*coat.xyz);
}
// |(a + b exp(i 2β)) / (1 + ab exp(i 2β))|² for real s/p
// interface amplitudes. Evaluate complex numerator and denominator
// before squaring. The incoherent limit includes all internal orders.
float3 airy(float a,float b,float3 re,float3 im,float3 visibility) {
    float3 x=a+b*re, y=1+a*b*re, z=b*im;
    float3 full=(x*x+z*z)/max(float3(1e-8f),y*y+sq(a)*z*z);
    float mean=sq(a)+sq(1-sq(a))*sq(b)/max(1e-8f,1-sq(a*b));
    return saturate(mix(float3(mean),full,visibility));
}
float3 coat_fresnel_ext(float mu,device const Object &o,float coatW,float coatIor,float filmNm) {
    float nc=((has_coat && o.finish.w==0 && coatW>0) || o.medium.w<=1) ? coatIor : o.medium.w, c0=max(1e-5f,saturate(mu));
    if (!has_film || filmNm==0) return float3(dielectric_boundary(c0,1/nc).reflectance);
    float nf=o.film.y, c1=refracted_cosine(c0,nf), c2=refracted_cosine(c0,nc);
    float aS=(c0-nf*c1)/(c0+nf*c1), bS=(nf*c1-nc*c2)/(nf*c1+nc*c2);
    float aP=(nf*c0-c1)/(nf*c0+c1), bP=(nc*c1-nf*c2)/(nc*c1+nf*c2);
    float3 wave=2*pi*nf*c1/float3(610,550,460);
    // Add independent thickness, sensor bandwidth and microfacet slope
    // variances in phase space. Thick films lose colour, not energy.
    float var=sq(o.film.z)+sq(filmNm)*(.0016f+sq(sq(o.optic.y)*(1-c1)));
    float3 visibility=exp(-2*wave*wave*var);
    float3 phase=2*wave*filmNm, re=cos(phase), im=sin(phase);
    return .5f*(airy(aS,bS,re,im,visibility)+airy(aP,bP,re,im,visibility));
}
float3 coat_fresnel(float mu,device const Object &o) {
    return coat_fresnel_ext(mu,o,o.finish.x,o.coat.w,o.film.x);
}
// OpenPBR 1.0 / Portsmouth et al. 2024 EON rough diffuse (BRDF * nl).
// Singularity-free Fujii G(mu) and analytic cancellation of (1 - E_f)/(1 - E_avg).
float eon_g(float mu) {
    float m=saturate(mu);
    float s=sqrt(max(0.f,1.f-m*m));
    float t1=s*(acos(m)-m*s);
    float t2=(2.f/3.f)*s*(m*(1.f+s+s*s)/(1.f+s)-1.f);
    return (t1+t2)/pi;
}
float3 eon_diffuse(float3 rho,float rough,float3 l,float3 v,float nl,float nv) {
    if (rough<=0.f) return rho*(nl/pi);
    float r=saturate(rough);
    const float c1=.5f-2.f/(3.f*pi);
    const float c2=2.f/3.f-28.f/(15.f*pi);
    float af=1.f/(1.f+c1*r);
    float s=l.x*v.x+l.y*v.y;
    float t=s>0.f ? max(1e-6f,max(nl,nv)) : 1.f;
    float3 f_ss=(rho/pi)*(af*max(0.f,1.f+r*s/t));
    float e_avg=af*(1.f+c2*r);
    float dv=max(0.f,c1-eon_g(nv));
    float dl=max(0.f,c1-eon_g(nl));
    float3 rho_ms=(rho*rho)*e_avg/max(float3(1e-7f),1.f-rho*(1.f-e_avg));
    float3 f_ms=(rho_ms/pi)*(af*r*dv*dl/(c1-c2));
    return (f_ss+f_ms)*nl;
}
