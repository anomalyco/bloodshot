    // Standing water pools over base micro-bump and procedural grain; damp
    // surfaces (<= 0.45) keep full relief, while explicit coat/ripple normals
    // (o.scatter.w > 0) and the water free-surface level stay intact.
    if (has_water && water > .45f) {
        float pool = smoothstep(.45f, .95f, water);
        delta *= 1.f - pool;
        if (!(has_maps && o.scatter.w > 0)) coatRough = mix(coatRough, baseCoatRough, pool);
        coatWiden = min(coatWiden, max(0.f, sq(sq(coatRough))-sq(sq(baseCoatRough))));
    }
    // At grazing incidence a bump may not flip a closed interface.
    if ((has_maps || has_procedural || has_weather || has_mat_ext || has_regolith || has_water) && any(delta != 0.f)) {
        float slope = dot(delta,view);
        if (slope < 0) delta *= min(1.f,.8f*dot(n,view)/(-slope));
        f = reframe(f, normalize(n+delta));
    }
    if (!(has_maps && o.scatter.w > 0)) coatFrame = f;
    if (has_mat_ext && weftShare>0.f) weftRough=saturate(weftRough+(rough-weaveRoughPre));
    return Surface{f,coatFrame,saturate(base),saturate(rough),saturate(coatRough),front,water,ao,level,metallic,emission,pitch,geometric,
        tissue,float2(0),mc,effCoat,weft,coatWiden,swatch,weftShare,saturate(weftRough),
        tri_pos_err(basis,float3(a.p),float3(b.p),float3(c.p),geometric)};
}

float3 axes_local(Frame f, float3 x) { return float3(dot(x,f.t),dot(x,f.b),dot(x,f.n)); }
// Elliptical GGX in the material frame. The same axes enter D, Smith G,
// the visible-normal sampler and its solid-angle Jacobian.
struct Lobes { float3 kd, kt, f0, f0Diel, boost, substrate; float3 coatBoost, returnPath;
    float3 fuzzColor, fuzzLtc;
    device const Object *material;
    float3 tail, tailDiel;
    float footprint, diffuseRough, fuzzWeight, pf;
    float2 alpha, weftAlpha;
    float3 weftF0, weftBoost;
    float weftShare;
    float coat, gloss, ps, pc;
    Frame frame, coatFrame;
    bool regolith, hasKt;
    uchar clothMode; // 0 = GGX, 1 = microcylinder warp (along V), 2 = weft (along U)
    float through;
    float3 facet;
    float fiberRadius;
    Fiber strand;
    float4 coatParam;
    float filmNm;
    half2 fwd;         // x = forward_g, y = forward_weight
    half2 weftTtScale; // weft TT (s_long, s_az) when clothMode != 0
    float err;
    };
Lobes finish(Surface s, device const Object &o,float3 view,device const MapBank &bank) {
    Lobes m;
    m.frame = s.frame;
    m.coatFrame = s.coatFrame;
    m.through = has_diffuse_transmission && o.finish.w==0 ? max(0.f, o.lamp.z) : 0.f;
    m.facet = s.geometric;
    m.err = s.err;
    m.footprint=s.footprint;
    m.regolith = has_regolith && o.finish.w == -2;
    m.material=&o;
    m.fuzzColor=float3(0);
    m.fuzzLtc=float3(0);
    m.fuzzWeight=0.f;
    m.pf=0.f;
    m.weftShare=0.f;
    m.weftAlpha=float2(0);
    m.weftF0=float3(0);
    m.weftBoost=float3(1);
    m.clothMode=0;
    m.kt=float3(0);
    m.hasKt=false;
    m.fwd=half2(0);
    m.weftTtScale=half2(0);
    m.fiberRadius=has_fiber ? s.strand.y : 0.f;
    if (has_fiber && m.fiberRadius!=0) {
        float betaN=o.optic.x>0 ? max(.10f,o.optic.x) : .30f;
        m.strand=fiber_finish(s.frame.b,view,s.strand.x,s.frame.n,abs(s.strand.y)==ribbon_radius,
                              s.base,s.rough,betaN,o.lamp.x==0 && (o.cone.z==2 || o.cone.z==4));
        m.kd=0;
        m.ps=1;
        m.pc=0;
        m.coat=0;
        m.through=0;
        m.diffuseRough=0;
        m.alpha=float2(s.rough,betaN); m.gloss=s.rough;
        return m;
    }
    bool inst=o.finish.w==0;
    device const MatExt *ext=(has_mat_ext && inst) ? mat_ext_lookup(bank,o.label.x) : nullptr;
    uint eb=(has_mat_ext && ext) ? ext->present_bits : 0u;
    m.coat=has_coat && inst ? surface_coat(s,o) : 0.f;
    m.diffuseRough=has_diffuse_rough && inst ? saturate(o.surface.y) : 0.f;
    float sw=inst ? max(0.f,o.surface.z) : 1.f;
    float3 st=(has_spec_tint && inst) ? saturate(o.spec_tint.xyz) : float3(1.f);
    float baseIor=o.film.w;
    float4 coatParam=o.coat;
    float filmNm=o.film.x;
    float aniso=has_aniso ? o.optic.x : 0.f;
    if (has_mat_ext && eb!=0u) {
        if (eb & kExtDiffRough) m.diffuseRough=saturate(mask_apply1(bank,ext->diffuse_roughness,m.diffuseRough,s.mask));
        if (eb & kExtSpecWeight) sw=max(0.f,mask_apply1(bank,ext->specular_weight,sw,s.mask));
        if (eb & kExtSpecTint) st=saturate(mask_apply3(bank,ext->specular_tint,st,s.mask));
        if (eb & kExtBaseIor) baseIor=clamp(mask_apply1(bank,ext->base_ior,baseIor,s.mask),1.f,3.f);
        if (eb & kExtCoatColor) coatParam.xyz=saturate(mask_apply3(bank,ext->coat_color,coatParam.xyz,s.mask));
        if (eb & kExtCoatIor) coatParam.w=clamp(mask_apply1(bank,ext->coat_ior,coatParam.w,s.mask),1.f,3.f);
        if (eb & kExtFilmNm) filmNm=clamp(mask_apply1(bank,ext->film_thickness_nm,filmNm,s.mask),0.f,1e6f);
        if (eb & kExtAnisotropy) aniso=clamp(mask_apply1(bank,ext->anisotropy,aniso,s.mask),-1.f,1.f);
        if ((eb & kExtDiffTrans) && o.lamp.z>=0.f) m.through=saturate(mask_apply1(bank,ext->diffuse_transmission,m.through,s.mask));
    }
    bool dualWeave=has_mat_ext && s.weftShare>0.f;
    bool pureWeft=has_mat_ext && s.weft!=0.f && !dualWeave;
    if (pureWeft) aniso=s.weft;
    bool hasFiberCloth=has_mat_ext && ext && (ext->fiber_tt & 0x00ff00ffu)!=0u;
    if (has_mat_ext && ext && (ext->sheer & 0xff000000u)!=0u) {
        float4 sh=unpack_unorm4x8_to_float(ext->sheer);
        m.fwd=half2(min(sh.z,0.9f),sh.w);
    }
    m.coatParam=coatParam;
    m.filmNm=filmNm;
    float baseF=normal_R(baseIor);
    float relative=normal_R(baseIor/coatParam.w);
    float dielectric_raw=mix(baseF,relative,m.coat);
    float dielectric=min(1.f,dielectric_raw*sw);
    // A matched interface vanishes, including its grazing Fresnel tail.
    float wetScale=1-.94f*s.water;
    float3 dielF0=min(float3(1.f),dielectric*st);
    float tailS=min(1.f,sw*saturate(25*dielectric_raw));
    float d0=dielectric*wetScale;
    m.f0Diel=dielF0*wetScale;
    // OpenPBR specular_color tints the full dielectric Fresnel (F0 and F90):
    // f0Diel + (1 - f0Diel) * tailDiel * p5 == st * (d0 + (1 - d0) * tailS * p5).
    m.tailDiel=(!has_spec_tint || all(st==float3(1.f))) ? float3(tailS)
        : (tailS*(1.f-d0))*st/max(float3(1.f)-m.f0Diel,float3(1e-6f));
    m.tail=mix(m.tailDiel,float3(1.f),s.metallic);
    m.f0 = mix(dielF0,s.base,s.metallic)*wetScale;
    if (dualWeave) {
        m.weftShare=s.weftShare;
        m.weftF0=m.f0;
        if (s.metallic>0.f && ext) {
            float3 wt=unpack_unorm4x8_to_float(ext->weft_finish).rgb;
            float3 even=mix(wt,float3(1.f),1.f-s.weftShare);
            float3 baseW=saturate(s.base/max(even,float3(1e-4f)));
            m.f0=mix(dielF0,baseW,s.metallic)*wetScale;
            m.weftF0=mix(dielF0,baseW*wt,s.metallic)*wetScale;
        }
    }
    m.kd = s.base*(1-s.metallic)*s.ao;
    if (has_mat_ext && has_diffuse_transmission && ext && (ext->diffuse_trans_color >> 24u) == 1u) {
        m.kt = unpack_unorm4x8_to_float(ext->diffuse_trans_color).rgb * ((1-s.metallic)*s.ao);
        m.hasKt = true;
    }
    float aspect = has_aniso ? sqrt(1-.92f*abs(aniso)) : 1.f;
    float2 axes = has_aniso ? float2(1/aspect,aspect) : float2(1.f);
    float coatRough=s.coatRough;
    // Widen waxy clearcoat over large ray footprints on thin foliage to prevent sparkle.
    if (m.coat>0 && m.through>0 && s.footprint>0) {
        float fp=saturate(s.footprint*18.f);
        coatRough=sqrt(saturate(coatRough*coatRough+fp*fp*.14f));
    }
    float alpha=sq(s.rough);
    // Relief the coat shares with the base has widened the base already.
    float coatAdd=m.coat>0 ? 2*m.coat*max(0.f,sq(sq(coatRough))-s.coatWiden) : 0.f;
    if (m.coat>0) alpha=sqrt(min(1.f,sq(alpha)+coatAdd));
    m.alpha = max(float2(.0004f),alpha*(aniso<0 ? axes.yx : axes));
    float weftA=alpha;
    if (dualWeave) {
        float wa=sqrt(1-.92f*abs(s.weft));
        float2 wAxes=float2(1/wa,wa);
        weftA=sq(s.weftRough);
        if (m.coat>0) weftA=sqrt(min(1.f,sq(weftA)+coatAdd));
        m.weftAlpha=max(float2(.0004f),weftA*(s.weft<0 ? wAxes.yx : wAxes));
    }
    m.gloss = max(.0004f,sq(coatRough));
    bool lambert=has_standard && inst && o.cone.w==0 && m.coat==0 && s.metallic==0 && s.rough==0 && s.water==0 && baseIor==1 &&
        m.through==0 && all(m.tail==float3(0)) && all(m.f0==float3(0)) && !hasFiberCloth;
    m.pc = .15f*m.coat;
    m.ps = (1-m.pc)*clamp(peak(m.f0)/(peak(m.f0)+peak(m.kd)+1e-6f),.16f,1.f);
    if (!has_standard || o.finish.w < 0 || lambert || (peak(m.f0)==0 && m.coat==0 && peak(m.tail)==0 && !hasFiberCloth)) {
        m.ps = 0; m.pc = 0;
        if (!has_standard || o.finish.w < 0) m.kd = s.base;
        else if (lambert) m.alpha=float2(0);
    }
    // Turquin: the missing white-furnace energy is 1-Ess. Re-distribute
    // it over the visible lobe, tinting each extra event by F0. The PDF
    // stays the VNDF mixture; MIS and path throughput see the same BRDF.
    m.boost=float3(1);
    m.coatBoost=1; m.returnPath=1;
    float3 diffW=(has_mat_ext && has_diffuse_transmission && m.hasKt && m.through>0.f)
        ? mix(m.kd,m.kt,m.through) : m.kd;
    float underWeight=peak(diffW);
    if (m.ps>0) {
        float effRough=(has_coat && m.coat>0) ? sqrt(alpha) : s.rough;
        float3 v=axes_local(m.frame,view), coatR=0, trans=1, albedo=0;
        if (hasFiberCloth) {
            // Dual-lobe microcylinder R + TT: crisp Fresnel-scaled R above a
            // broad, dye-tinted internal TT lobe; exact unit-integral layering.
            float4 ft=unpack_unorm4x8_to_float(ext->fiber_tt);
            float ttW=ft.x, ttRough=max(0.04f,ft.y), rW=ft.z;
            float p5v=pow5(1.f-saturate(max(1e-5f,v.z)));
            float3 eRd=saturate(rW*mix(m.f0Diel,float3(1.f),m.tailDiel*p5v));
            float3 eR=saturate(rW*mix(m.f0,float3(1.f),m.tail*p5v));
            float3 tint=unpack_unorm4x8_to_float(ext->fiber_tint).rgb;
            float3 weftTint=ext->weave_warp!=0u ? unpack_unorm4x8_to_float(ext->weft_finish).rgb : float3(1.f);
            if (pureWeft) tint*=weftTint;
            float3 ttBase=(1.f-eRd)*((1.f-s.metallic)*ttW*s.ao);
            float rRough=effRough;
            // Reuse GGX-only Lobes slots (never read outside evaluate/scatter) to keep
            // Lobes compact for the all-branches PSO: f0Diel=eR, boost=eTt, weftAlpha=R scale,
            // tailDiel=(TT scale, pR), weftBoost=weft eTt, weftF0=(weft R scale, weft pR).
            float4 sc=cloth_microcyl_scales(rRough,max(ttRough,rRough),aniso);
            float3 eTt=ttBase*tint;
            m.clothMode=aniso<0.f ? uchar(2) : uchar(1);
            m.f0Diel=eR;
            m.boost=eTt;
            m.weftAlpha=sc.xy;
            m.tailDiel=float3(sc.zw,cloth_microcyl_pr(peak(eR),peak(eTt)));
            albedo=eR+eTt;
            if (dualWeave) {
                float wrRough=sqrt(weftA);
                float4 wsc=cloth_microcyl_scales(wrRough,max(ttRough,wrRough),s.weft);
                float3 weTt=ttBase*(tint*weftTint);
                m.weftBoost=weTt;
                m.weftF0=float3(wsc.xy,cloth_microcyl_pr(peak(eR),peak(weTt)));
                m.weftTtScale=half2(wsc.zw);
                albedo=mix(albedo,eR+weTt,m.weftShare);
            }
            m.substrate=saturate((1.f-eRd)*(1.f-ttW));
        } else {
            float2 E=directional_albedo(bank,v,effRough,aniso);
            m.boost+=m.f0*((1-E.x)/max(.0001f,E.x));
            // The second channel integrates the Schlick tail. Reserve that
            // energy too before allowing light to return through the pigment.
            albedo=m.boost*(m.f0*E.x+(1-m.f0)*(m.tail*E.y));
            // Only the dielectric share sits above the (1 - metallic) diffuse
            // substrate; using blended metal F0 darkens and hue-shifts partial metals.
            float3 dielAlbedo=albedo;
            if (has_partial_metal) {
                float3 dielBoost=1+m.f0Diel*((1-E.x)/max(.0001f,E.x));
                dielAlbedo=dielBoost*(m.f0Diel*E.x+(1-m.f0Diel)*(m.tailDiel*E.y));
                if (dualWeave) {
                    float2 Ef=directional_albedo(bank,v,sqrt(weftA),s.weft);
                    m.weftBoost=1+m.weftF0*((1-Ef.x)/max(.0001f,Ef.x));
                    float3 albedoF=m.weftBoost*(m.weftF0*Ef.x+(1-m.weftF0)*(m.tail*Ef.y));
                    float3 dielBoostF=1+m.f0Diel*((1-Ef.x)/max(.0001f,Ef.x));
                    float3 dielAlbedoF=dielBoostF*(m.f0Diel*Ef.x+(1-m.f0Diel)*(m.tailDiel*Ef.y));
                    albedo=mix(albedo,albedoF,m.weftShare);
                    dielAlbedo=mix(dielAlbedo,dielAlbedoF,m.weftShare);
                }
            }
            m.substrate=saturate(1-dielAlbedo);
            if (has_partial_metal && s.metallic>0.f && s.metallic<1.f)
                m.substrate=min(m.substrate,saturate((1-albedo)/(1-s.metallic)));
        }
        if (m.coat>0) {
            float3 vc=has_maps ? axes_local(m.coatFrame,view) : v;
            vc.z=max(1e-5f,vc.z);
            float2 Ec=directional_albedo(bank,vc,coatRough,0);
            float3 Fc=has_mat_ext ? coat_fresnel_ext(1.f,o,m.coat,coatParam.w,filmNm) : coat_fresnel(1.f,o);
            m.coatBoost+=Fc*((1-Ec.x)/max(.0001f,Ec.x));
            float3 reflected=saturate(m.coatBoost*(Fc*Ec.x+(1-Fc)*Ec.y));
            float3 base=saturate(albedo+m.substrate*m.kd);
            float3 fraction=saturate(albedo/max(base,float3(1e-6f)))*(1-alpha);
            m.returnPath=(1-reflected)*coat_delta(coatParam,vc.z,base,fraction)*coat_path(coatParam,vc.z);
            coatR=m.coat*reflected; trans=mix(float3(1),m.returnPath,m.coat);
        }
        float wc=peak(coatR), ws=peak(trans*albedo), wd=peak(trans*m.substrate*diffW), wt=wc+ws+wd;
        underWeight=wt;
        if (wt>1e-6f) {
            m.pc=m.coat>0 ? clamp(wc/wt,m.coat*mix(.25f,.05f,coatRough),.95f) : 0.f;
            m.ps=ws<=1e-6f ? 0.f : (1-m.pc)*(wd<=1e-6f ? 1.f : clamp(ws/max(ws+wd,1e-6f),mix(.25f,.05f,effRough),.98f));
        } else {
            m.pc=0.f; m.ps=0.f;
        }
        if (hasFiberCloth && m.ps==0.f && m.pc==0.f) {
            m.kd*=m.substrate;
            if (m.hasKt) m.kt*=m.substrate;
            m.substrate=float3(1.f);
        }
    } else m.substrate=float3(1);
    float fwRaw=inst ? o.fuzz.w : 0.f;
    if (has_fuzz && has_mat_ext && (eb & kExtFuzzWeight)) fwRaw=saturate(mask_apply1(bank,ext->fuzz_weight,fwRaw,s.mask));
    if (has_fuzz && inst && fwRaw>0.f) {
        float fw=saturate(fwRaw);
        float fr=o.surface.x;
        if (has_mat_ext && (eb & kExtFuzzRough)) fr=saturate(mask_apply1(bank,ext->fuzz_roughness,fr,s.mask));
        float3 v=axes_local(m.frame,view);
        float3 ltc=fuzz_ltc(max(1e-5f,v.z),clamp(fr,.01f,1.f));
        if (ltc.x>=1e-5f && ltc.z>=1e-5f) {
            float3 fc=saturate(o.fuzz.xyz);
            if (has_mat_ext && (eb & kExtFuzzColor)) fc=saturate(mask_apply3(bank,ext->fuzz_color,fc,s.mask));
            fc*=s.ao;
            m.fuzzWeight=fw;
            m.fuzzColor=fc;
            m.fuzzLtc=ltc;
            float wf=fw*ltc.z*peak(fc);
            float wu=(1.f-fw*ltc.z)*underWeight;
            if (wf>1e-6f) {
                float pf=wu<=1e-6f ? 1.f : clamp(wf/(wf+wu),.05f*fw,.95f);
                m.pf=pf;
                float keep=1.f-pf;
                m.pc*=keep; m.ps*=keep;
            }
        }
    }
    return m;
}
float ndf(float3 h, float2 a) {
    float2 t = h.xy/a;
    return 1/(pi*a.x*a.y*sq(dot(t,t)+sq(h.z)));
}
// Two-term Henyey-Greenstein particle phase function. The phase angle
// here is between the light and the observer, not the propagation vectors.
float particle_phase(float cosine, float g) {
    float d=1+g*g-2*g*cosine;
    return (1-g*g)/(d*sqrt(d));
}

// Hapke radiance factor times incident cosine, divided by pi. Shadow
// hiding gives the opposition surge; H(mu) accounts for multiple grain
// scattering. Preserve the Oren-Nayar rough facet term on the diffuse part.
float3 hapke(float3 w, float cosine, float nl, float nv, float rough) {
    float g=clamp(cosine,-1.f,1.f);
    float opposition=1.32f/(1+sqrt((1-g)/max(1e-6f,1+g))/.066f);
    float phase=.79f*particle_phase(g,.355f)+.21f*particle_phase(g,-.32f);
    float3 gamma=sqrt(1-min(w,.76f));
    float3 h=(1+2*nl)*(1+2*nv)/((1+2*nl*gamma)*(1+2*nv*gamma));
    float3 factor=phase*(1+opposition)+(h-1)*rough;
    float dust=1+.44f*pow5(1-nv)*saturate(-g);
    return w*(dust*nl/(4*pi*(nl+nv)))*factor;
}
// A lamina has two cosine lobes sharing one albedo; reflection by the
// waxy interface stays on the observer's side. Direct and continuation
// rays must leave from the same side of the actual triangle.
bool is_fiber(Lobes m) { return has_fiber && m.fiberRadius!=0; }
bool receives(Lobes m,float3 l) { return is_fiber(m) || m.through>0 || dot(m.frame.n,l)>0 || (has_maps && m.coat>0 && dot(m.coatFrame.n,l)>0); }
float3 light_origin(Lobes m,float3 p,float3 l) {
    if (is_fiber(m)) {
        // Here p is unshifted. The ordinary 256-ulp offset can cross
        // a fine shaft entirely. Keep a few ulps for triangle roundoff.
        float bias=0x1p-20f*max(1.f,peak(abs(p)));
        return p+m.facet*(dot(l,m.facet)<0 ? -bias : bias);
    }
    // p has already moved one offset toward the eye.
    if (has_diffuse_transmission && m.through>0 && dot(m.frame.n,l)<0) {
        float3 q=ray_origin(p,-2*m.facet);
        return dot(p-q,m.facet)>=2.f*m.err ? q : ray_origin(p-(2.f*m.err)*m.facet,-2*m.facet);
    }
    return p;
}
Response evaluate(Lobes m, float3 view, float3 light) {
    if (is_fiber(m)) return fiber_evaluate(m.strand,m.frame.b,light);
    float3 v=axes_local(m.frame,view), l=axes_local(m.frame,light);
    float3 vc=(has_coat && has_maps && m.coat>0) ? axes_local(m.coatFrame,view) : v;
    float3 lc=(has_coat && has_maps && m.coat>0) ? axes_local(m.coatFrame,light) : l;
    vc.z=max(1e-5f,vc.z);
    Response r={float3(0),float3(0),0.f};
    float pf=has_fuzz && m.pf>0.f ? min(m.pf,max(0.f,1.f-m.ps-m.pc)) : 0.f;
    float pd=has_fuzz && m.pf>0.f ? max(0.f,1.f-m.ps-m.pc-pf) : (1-m.ps-m.pc);
    if (l.z<=0) {
        if (has_diffuse_transmission && m.through>0 && l.z<0) {
            float amount=m.through*((has_mat_ext && m.fwd.y>half(0))
                ? mix(-l.z/pi,cloth_hg_hemi_pdf(float3(v.x,v.y,max(1e-5f,v.z)),l,float(m.fwd.x)),float(m.fwd.y))
                : (-l.z/pi));
            float3 kd;
            if (has_mat_ext && m.hasKt) {
                kd=m.kt*m.substrate;
            } else {
                // Energy-conserving Beer-Lambert chromatic enrichment for backlit lamina:
                // identity on neutral grays and on the peak channel, richer on colored leaves.
                float3 txTint=powr(saturate(m.kd/max(peak(m.kd),1e-4f)),float3(.42f));
                kd=m.kd*m.substrate*txTint;
            }
            if (has_coat && m.coat>0) {
                float4 cp=has_mat_ext ? m.coatParam : m.material->coat;
                kd*=mix(float3(1),m.returnPath*coat_path(cp,max(1e-5f,abs(lc.z))),m.coat);
            }
            r.diffuse=kd*amount;
            r.pdf=amount*pd;
        }
        if (has_standard && has_coat && (m.ps>0 || m.pc>0) && m.coat>0 && lc.z>0) {
            float3 hc=normalize(vc+lc);
            float2 a=float2(m.gloss);
            float dc=ndf(hc,a)*smith(vc,a)/(4*vc.z);
            float mu=saturate(dot(vc,hc));
            float3 cf=has_mat_ext ? coat_fresnel_ext(mu,*m.material,m.coat,m.coatParam.w,m.filmNm) : coat_fresnel(mu,*m.material);
            r.gloss=dc*m.coat*cf*smith(lc,a)*m.coatBoost;
            r.pdf+=m.pc*dc;
        }
        if (has_fuzz && m.fuzzWeight>0.f) {
            float att=1.f-m.fuzzWeight*m.fuzzLtc.z;
            r.diffuse*=att; r.gloss*=att;
        }
        return r;
    }
    float nv=max(1e-5f,v.z), nl=saturate(l.z);
    if (!has_standard || (m.ps == 0 && m.pc == 0)) {
        if (has_standard && m.material->finish.w == 0) {
            float3 pigment=(has_diffuse_rough && m.diffuseRough>0.f) ? eon_diffuse(m.kd,m.diffuseRough,l,v,nl,nv) : m.kd*(nl/pi);
            if (!(has_fuzz && m.fuzzWeight>0.f))
                return Response{pigment*(1-m.through),float3(0),(1-m.through)*nl/pi};
            float att=1.f-m.fuzzWeight*m.fuzzLtc.z;
            float df=fuzz_eval_ltc(float3(v.x,v.y,nv),l,m.fuzzLtc.x,m.fuzzLtc.y);
            return Response{pigment*(1-m.through)*att+m.fuzzColor*(m.fuzzWeight*m.fuzzLtc.z*df),
                            float3(0),
                            pd*(1-m.through)*nl/pi+pf*df};
        }
        float r2 = m.alpha.x;
        float a = 1-.5f*r2/(r2+.33f), b = .45f*r2/(r2+.09f);
        float s = max(0.f,dot(l,v)-nl*nv);
        float rough=a+b*s/max(nl,nv);
        float3 pigment=m.regolith ? hapke(m.kd,dot(l,v),nl,nv,rough) : m.kd*(nl/pi)*rough;
        return Response{pigment*(1-m.through),float3(0),(1-m.through)*nl/pi};
    }
    if (m.ps > 0) {
        float3 h=normalize(v+l);
        float3 diffScale, gloss;
        float d;
        if (has_mat_ext && m.clothMode!=0) {
            float3 vn=float3(v.x,v.y,nv);
            gloss=cloth_microcyl_eval(vn,l,m.clothMode==2,float4(m.weftAlpha,m.tailDiel.xy),m.f0Diel,m.boost,m.tailDiel.z,d);
            if (m.weftShare>0.f) {
                float dw=0.f;
                float3 gw=cloth_microcyl_eval(vn,l,true,float4(m.weftF0.xy,float2(m.weftTtScale)),m.f0Diel,m.weftBoost,m.weftF0.z,dw);
                gloss=mix(gloss,gw,m.weftShare);
                d=mix(d,dw,m.weftShare);
            }
            diffScale=m.substrate;
        } else {
            float vh=saturate(dot(v,h));
            float p5 = pow5(1-vh);
            float3 f = mix(m.f0,float3(1),m.tail*p5);
            float3 fd = has_partial_metal ? mix(m.f0Diel,float3(1),m.tailDiel*p5) : f;
            diffScale = min(1-fd,m.substrate);
            d = ndf(h,m.alpha)*smith(v,m.alpha)/(4*nv);
            gloss = d*f*smith(l,m.alpha)*m.boost;
            if (has_mat_ext && m.weftShare>0.f) {
                float dw = ndf(h,m.weftAlpha)*smith(v,m.weftAlpha)/(4*nv);
                float3 fw = mix(m.weftF0,float3(1),m.tail*p5);
                gloss = mix(gloss,dw*fw*smith(l,m.weftAlpha)*m.weftBoost,m.weftShare);
                d = mix(d,dw,m.weftShare);
            }
        }
        float3 baseDiff=(has_diffuse_rough && m.diffuseRough>0.f)
            ? eon_diffuse(m.kd,m.diffuseRough,l,v,nl,nv)*diffScale
            : m.kd*diffScale*(nl/pi);
        r = Response{baseDiff,gloss,pd*(1-m.through)*nl/pi+m.ps*d};
        if (has_procedural && m.material->finish.w==0 && m.material->cone.w==8 && !(has_fuzz && m.fuzzWeight>0.f)) {
            // Short pile: Charlie NDF and Neubelt visibility. A convex
            // mixture below the coat. For inverse width <= 2, D <= 2/pi
            // and nl/(nl+nv-nl*nv) <= 1, so this lobe returns at most one.
            // The existing cosine + VNDF proposal still covers both lobes.
            float inv=2/(1+sqrt(m.alpha.x*m.alpha.y));
            float pile=(2+inv)*pow(saturate(1-h.z*h.z),.5f*inv)/(2*pi);
            float w=.187f*saturate(m.material->finish.y)*(1-saturate(m.material->emit.w));
            r.diffuse*=1-w;
            r.gloss=mix(r.gloss,float3(pile*nl/(4*(nl+nv-nl*nv))),w);
        }
    } else {
        float3 baseDiff=(has_diffuse_rough && m.diffuseRough>0.f) ? eon_diffuse(m.kd,m.diffuseRough,l,v,nl,nv)*m.substrate : m.kd*m.substrate*(nl/pi);
        r = Response{baseDiff,float3(0),(has_fuzz && m.pf>0.f ? pd : (1-m.pc))*(1-m.through)*nl/pi};
    }
    if (has_coat && m.coat > 0) {
        device const Object &o=*m.material;
        float4 cp=has_mat_ext ? m.coatParam : o.coat;
        float3 transmit=mix(float3(1),m.returnPath*coat_path(cp,max(1e-5f,abs(lc.z))),m.coat);
        r.diffuse *= transmit;
        r.gloss *= transmit;
        if (lc.z > 0) {
            float3 hc=normalize(vc+lc);
            float2 a = float2(m.gloss);
            float dc = ndf(hc,a)*smith(vc,a)/(4*vc.z);
            float mu=saturate(dot(vc,hc));
            float3 fc=m.coat*(has_mat_ext ? coat_fresnel_ext(mu,o,m.coat,cp.w,m.filmNm) : coat_fresnel(mu,o));
            r.gloss += dc*fc*smith(lc,a)*m.coatBoost;
            r.pdf += m.pc*dc;
        }
    }
    r.diffuse*=1-m.through;
    if (has_fuzz && m.fuzzWeight>0.f) {
        float att=1.f-m.fuzzWeight*m.fuzzLtc.z;
        float df=fuzz_eval_ltc(float3(v.x,v.y,nv),l,m.fuzzLtc.x,m.fuzzLtc.y);
        r.diffuse=r.diffuse*att+m.fuzzColor*(m.fuzzWeight*m.fuzzLtc.z*df);
        r.gloss*=att;
        r.pdf+=pf*df;
    }
    return r;
}
float3 probe_albedo(Lobes m) {
    float4 cp=has_mat_ext ? m.coatParam : m.material->coat;
    float3 a=m.coat<=0 ? m.kd : m.kd*mix(float3(1),m.returnPath*coat_path(cp,2.f/3),m.coat);
    if (has_fuzz && m.fuzzWeight>0.f) {
        float fr=m.fuzzWeight*m.fuzzLtc.z;
        a=a*(1.f-fr)+m.fuzzColor*fr;
    }
    return a;
}
float3 probe_trans_albedo(Lobes m) {
    float4 cp=has_mat_ext ? m.coatParam : m.material->coat;
    float3 a=m.kt*m.substrate;
    if (m.coat>0) a*=mix(float3(1),m.returnPath*coat_path(cp,2.f/3),m.coat);
    if (has_fuzz && m.fuzzWeight>0.f) a*=1.f-m.fuzzWeight*m.fuzzLtc.z;
    return a;
}
float3 scatter(Lobes m, float3 view, float3 r) {
    if (is_fiber(m)) return fiber_scatter(m.strand,m.frame.b,r);
    Frame f = m.frame;
    float2 xy=polar(r.x)*sqrt(r.y);
    float pf=has_fuzz && m.pf>0.f ? min(m.pf,max(0.f,1.f-m.ps-m.pc)) : 0.f;
    if (has_fuzz && pf>0.f && r.z >= 1.f-pf) {
        float3 lv=axes_local(f,view);
        lv.z=max(1e-5f,lv.z);
        float3 ll=fuzz_sample_ltc(lv,xy,sqrt(max(0.f,1.f-r.y)),m.fuzzLtc.x,m.fuzzLtc.y);
        return f.t*ll.x+f.b*ll.y+f.n*ll.z;
    }
    if (r.z >= m.ps+m.pc) {
        float side = (has_fuzz && pf>0.f)
            ? (r.z < (1.f-pf)-m.through*max(0.f,1.f-pf-m.ps-m.pc) ? 1.f : -1.f)
            : (r.z < 1-m.through*(1-m.ps-m.pc) ? 1.f : -1.f);
        if (has_mat_ext && side<0.f && m.fwd.y>half(0)) {
            float pd=(has_fuzz && pf>0.f) ? max(0.f,1.f-pf-m.ps-m.pc) : (1.f-m.ps-m.pc);
            float span=m.through*pd;
            if (r.z-((1.f-pf)-span)<float(m.fwd.y)*span) {
                float3 lv=axes_local(f,view);
                lv.z=max(1e-5f,lv.z);
                float3 ll=cloth_hg_hemi_sample(lv,float(m.fwd.x),r.xy);
                return f.t*ll.x+f.b*ll.y+f.n*ll.z;
            }
        }
        return f.t*xy.x+f.b*xy.y+f.n*(side*sqrt(1-r.y));
    }
    // Heitz visible normals: stretch the view, sample the projected disk,
    // then unstretch the normal. Avoid wasted grazing-angle backface samples.
    bool coat = m.coat > 0 && r.z < m.pc;
    if (has_mat_ext && m.clothMode!=0 && !coat) {
        float u=clamp((r.z-m.pc)/max(m.ps,1e-7f),0.f,0.9999999f);
        bool useWeft=false;
        if (m.weftShare>0.f) {
            float ws=1.f-m.weftShare;
            if (u>=ws) { useWeft=true; u=(u-ws)/max(m.weftShare,1e-7f); }
            else u/=max(ws,1e-7f);
        }
        float2 rSc=useWeft ? m.weftF0.xy : m.weftAlpha;
        float2 tSc=useWeft ? float2(m.weftTtScale) : m.tailDiel.xy;
        float pr=useWeft ? m.weftF0.z : m.tailDiel.z;
        float3 lv=axes_local(f,view);
        lv.z=max(1e-5f,lv.z);
        float3 ll=cloth_microcyl_sample(lv,useWeft || m.clothMode==2,u<pr ? rSc : tSc,r.xy);
        return f.t*ll.x+f.b*ll.y+f.n*ll.z;
    }
    if (has_maps && coat) f = m.coatFrame;
    float2 a = coat ? float2(m.gloss)
        : ((has_mat_ext && m.weftShare>0.f && r.z>=m.pc+m.ps*(1.f-m.weftShare)) ? m.weftAlpha : m.alpha);
    float3 lv = axes_local(f,view);
    lv.z = max(1e-5f,lv.z);
    float3 h=visible_normal(lv,a,xy);
    return reflect(-view,f.t*h.x+f.b*h.y+f.n*h.z);
}
