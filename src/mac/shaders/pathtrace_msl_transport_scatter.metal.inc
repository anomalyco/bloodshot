        // Reflection adds the surface's private cards to the common set.
        // Refraction must keep the incident path's visibility, even on exit.
        uint reflection_mask=reflected_visibility(o);
        if (glass) {
            if (has_thin_glass && o.finish.w==0 && o.media.w>0) {
                float eta=1.f/effIor;
                float ci=saturate(abs(dot(r.direction,n)));
                DielectricBoundary b=dielectric_boundary(ci,eta);
                float sw=o.surface.z;
                if (has_mat_ext && (hitEb & kExtSpecWeight)) sw=mask_apply1(bank,hitExt->specular_weight,sw,surf.mask);
                float3 R=shell_reflectance(o,ci,b.reflectance)*saturate(sw);
                float ct=max(b.cos_t,.1f);
                float3 T=exp(-o.medium.rgb*(o.media.w/ct));
                float3 denom=max(float3(1.f)-(R*R)*(T*T),float3(1e-6f));
                float3 omR=1.f-R;
                float3 r_slab=R+(omR*omR*R)*(T*T)/denom;
                float3 t_slab=(omR*omR)*T/denom;
                float3 refl=reflect(r.direction,valid_reflection(surf.geometric,v,n));
#if BS_SURFACE_ONLY
                if (inside<0 && surfDepth<4 && depth+1<limit && peak(r_slab)>1e-7f) {
#else
                if (inside<0 && surfDepth<4 && depth+1<limit && peak(r_slab)>1e-7f && (!has_cryo || !cold.lo.w)) {
#endif
                    float3 start=ray_origin_err(pos,surf.geometric,surf.err);
                    PathHit spec=forward_first_hit(scene,objects,order,ray(start,refl,0.f,INFINITY),reflection_mask,time);
                    uint lampId=spec.instance_id;
                    float reach=lampId==~0u ? INFINITY : spec.distance;
                    float3 toward=refl, cover=1;
                    if (has_panes && primary && !surfDepth && split_glass(cam) &&
#if !BS_SURFACE_ONLY
                        (!has_thermal || is_null_texture(hot)) &&
#endif
                        (!has_local_light || localLight.w==0) &&
                        lampId!=~0u && objects[lampId].finish.w==-4) {
                        ray probe(start,refl,0.f,INFINITY);
                        uint flags=reflection_mask;
                        float pdf=0;
                        float3 flare=0, fog=0;
                        bool reflected=false;
                        uint dummySplits=0;
                        pass_panes(scene,objects,order,probe,spec,1,flags,time,net,bseed,s,cover,pdf,
                                   bank,cam,
#if !BS_SURFACE_ONLY
                                   hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,mx,cold,
#endif
                                   width,float3(0),spread,flare,fog,reflected,float2(0),nullptr,dummySplits);
                        lampId=spec.instance_id;
                        reach=spec.distance;
                        start=probe.origin;
                        toward=probe.direction;
                    }
                    bool skipPhotonLamp=!studio_mis && has_photons && cam.reuse.z>0 && receiver;
                    if (lampId==~0u) {
                        float3 reflW=weight*cover*(r_slab*transmittance(cam,start,toward,cam.air.w,airKey+1));
                        float smoke=1.f;
#if !BS_SURFACE_ONLY
                        if (has_thermal && !is_null_texture(hot)) smoke=thermal_shadow_all(bank,hot,cam,start,toward,INFINITY,time,vars.y,aether.excl,uint(aether.gndRad.w),aether.sunRad.w>0.5f,aether.ext.look1.w);
#endif
                        float3 flux=eval_mirror_sky(bank,objects,cam,env,cdf,toward,skipPhotonLamp,write_light_groups ? reflW*smoke : float3(0),lg);
#if !BS_SURFACE_ONLY
                        if (has_thermal && !is_null_texture(hot)) flux*=smoke;
#endif
                        float3 mirror=reflW*flux;
                        if (!surfDepth && protect) glint+=mirror;
                        else add_light(result,mirror,diffuse_part);
                        r_slab=0;
                    } else {
                        device const Object &lamp=objects[lampId];
                        bool card=screen_hit(lamp);
                        if (!(has_local_light && extra.fog0.x>0.f) && lamp.finish.w!=4 && (card || lampId<uint(cam.limits.y) ||
                            (lamp.medium.w<=1 && !lamp.pbr.y && any(lamp.emit.rgb>0)))) {
                            bool photonSpot=skipPhotonLamp && !card && lamp.finish.w==5 && lamp.lamp.z>0;
                            float3 flux=photonSpot ? float3(0) :
                                (card ? screen_flux(lamp,spec,vertices,indices,bank,toward,width+reach*spread,time) :
                                        emitted(lamp,start+toward*reach,-toward,bank,spread+width/max(reach,1e-6f)))
                                *lamp_specular_scale(lamp);
                            float tr=transmittance(cam,start,toward,reach,airKey+1);
#if !BS_SURFACE_ONLY
                            if (has_thermal && !is_null_texture(hot))
                                tr*=thermal_shadow_all(bank,hot,cam,start,toward,reach,time,vars.y,aether.excl,uint(aether.gndRad.w),aether.sunRad.w>0.5f,aether.ext.look1.w);
#endif
                            float3 mirror=weight*cover*(r_slab*tr)*flux;
                            if (!surfDepth && protect) glint+=mirror;
                            else add_light(result,mirror,diffuse_part);
                            lg_add(lg,object_light_group(lamp),mirror);
                            r_slab=0;
                        }
                    }
                }
                if (primary && !surfDepth && split_glass(cam) && splitCount<2u && o.closeY.w==0 && peak(r_slab)>1e-4f) {
                    splits[splitCount++]=PaneSplit{
                        ray_origin_err(pos,surf.geometric,surf.err), refl, weight*r_slab,
                        eyeChain ? apparent : (aired+hit.distance), false
                    };
                    r_slab=0;
                }
                float rr=peak(r_slab), tt=peak(t_slab), sum=rr+tt;
                if (sum<=1e-12f) break;
                bool transmit=rr==0.f || (tt>0.f && vars.w*sum>=rr);
                float3 out=r.direction;
                if (transmit) {
                    weight*=(t_slab/tt)*sum;
                    bool clearShadow=!studio_mis && has_glass && !key_light(cam) &&
                        (has_transparent_shadows(o) || (has_filter && spatial_filter(cam) &&
                        winsorize(cam) && !has_dispersion && !has_photons && uint(cam.quality.y)>=4u &&
                        o.optic.z==0));
                    if (clearShadow && last_pdf>0) last_dist+=hit.distance;
                    else {
                        if (!clearShadow) caustic=caustic || receiver;
                        last_pdf=0;
                        last_dist=0;
                    }
                    if (thinCrossings<16u) { ++thinCrossings; ++limit; }
                } else {
                    weight*=(r_slab/rr)*sum;
                    out=refl;
                    mask=reflection_mask;
                    reflectedPane|=eyeChain;
                    if (guideChain && !spatial_filter(cam) && !temporal_filter(cam)) guideSkip=true;
                    if (has_photons) caustic=caustic || receiver;
                    eyeChain=false;
                    guideChain=false;
                    last_gloss=float3(1.f);
                    last_pdf=0; last_dist=0;
                }
                r=ray(ray_origin_err(pos,transmit ? -surf.geometric : surf.geometric,surf.err),out,0.f,INFINITY);
                BS_PATH_CONTINUE;
            }
            bool split=has_dispersion && o.optic.z>0 && lambda==0;
            uint band=(s+lane+hash32(seed+31u)%3u)%3u;
            if (split) {
                if (temporal_filter(cam)) guide.spectral=true;
                // Each temporal lens sample evaluates all three bands. Scramble
                // a base-2 net within the bands, independent of the ray time.
                uint rank=owen_lk(uint4(s*0xa511e9b3u),owen_seed(seed+539u)).x;
                float u=(float(rank>>9)+.5f)*0x1p-23f;
                lambda=temporal_filter(cam) ? wavelength(band,u) : hero_wavelength(band,seed+47u*(s/3u));
            }
            float ior=(has_mat_ext && (hitEb & kExtIor))
                ? (has_dispersion && o.optic.z>0 && lambda>0 ? cauchy(effIor,o.optic.z,lambda) : effIor)
                : obj_ior(o,has_dispersion,lambda);
            int hitId=int(hit.instance_id);
            float eta=medium_eta(objects,media,inside,hitId,hitPrio,ior,surf.entering,has_dispersion,lambda);
            // The eta factors in radiance cancel across the closed solid.
            float ci=saturate(dot(v,n));
            float trRough=o.finish.w==0 ? o.lamp.y : 0.f;
            if (has_mat_ext && (hitEb & kExtTransRough))
                trRough=saturate(mask_apply1(bank,hitExt->transmission_roughness,trRough,surf.mask));
            if (surfDepth && filterGlossy>0.f && minAlpha>0.f && !eyeChain)
                trRough=max(trRough,sqrt(minAlpha));
            float3 out;
            bool isTir=false;
            if (has_rough_glass && trRough>0.f) {
                float alpha=max(1e-4f,trRough*trRough);
                float2 a=float2(alpha);
                float3 lv=axes_local(surf.frame,v);
                if (lv.z<=1e-6f) break;
                float2 disk=polar(vars.x)*sqrt(saturate(vars.y));
                float3 lh=visible_normal(lv,a,disk);
                float3 h=normalize(surf.frame.t*lh.x+surf.frame.b*lh.y+n*lh.z);
                float vh=dot(v,h);
                if (vh<=1e-6f) break;
                vh=min(vh,1.f);
                DielectricBoundary boundary=dielectric_boundary(vh,eta);
                float3 rho=boundary.cos_t>0.f
                    ? shell_reflectance(o,surf.entering ? vh : boundary.cos_t,boundary.reflectance)
                    : float3(1.f);
                float fr=clamp((rho.x+rho.y+rho.z)*(1.f/3.f),0.f,1.f);
                float p=surfDepth<4u ? max(fr,.15f) : fr;
                if (fr<=1e-6f) p=0.f;
                else if (fr>=1.f-1e-6f || boundary.cos_t<=0.f) { p=1.f; isTir=boundary.cos_t<=0.f; }
                bool doReflect=p>=1.f || (p>0.f && vars.w<p);
                if (doReflect) {
                    out=normalize(reflect(r.direction,h));
                    float3 lo=axes_local(surf.frame,out);
                    if (lo.z<=0.f || dot(out,surf.geometric)<=0.f) break;
                    weight*=(rho/p)*smith(lo,a);
                } else {
                    out=normalize(eta*r.direction+(eta*vh-boundary.cos_t)*h);
                    float3 lo=axes_local(surf.frame,out);
                    if (lo.z>=0.f || dot(out,surf.geometric)>=0.f || dot(out,-h)<=0.f) break;
                    weight*=((1.f-rho)/max(1.f-p,1e-6f))*smith(float3(lo.xy,-lo.z),a);
                }
                if (!(peak(weight)>0.f)) break;
                eyeChain=false;
                if (trRough>0.06f) guideChain=false;
            } else {
            DielectricBoundary boundary=dielectric_boundary(ci,eta);
            isTir=boundary.cos_t<=0.f;
            out=reflect(r.direction,n);
            if (boundary.cos_t>0) {
                float ct=boundary.cos_t, fr=boundary.reflectance;
                float3 rho=shell_reflectance(o,surf.entering ? ci : ct,fr);
                fr=(rho.x+rho.y+rho.z)/3.f;
                // Next-event estimation for a delta reflection. If the mirror
                // ray lands on a panel, integrate that branch exactly and use
                // the remaining path for transmission. Otherwise sample both
                // branches in proportion to power, with a floor for thin glints.
                float p=surfDepth<4 && !split_glass(cam) ? max(fr,.15f) : fr;
                if (abs(eta-1.f)<1e-4f && fr<=1e-6f) p=0.f;
#if BS_SURFACE_ONLY
                bool tryGlassNee=inside<0 && surfDepth<4 && surfDepth+1<uint(cam.quality.y);
#else
                bool tryGlassNee=inside<0 && surfDepth<4 && surfDepth+1<uint(cam.quality.y) && (!has_cryo || !cold.lo.w);
#endif
                if (tryGlassNee && planar_lights && !split_glass(cam))
                    tryGlassNee=glass_nee_may_hit(objects,uint(cam.limits.y),ray_origin_err(pos,surf.geometric,surf.err),out);
                if (tryGlassNee) {
                    float3 start=ray_origin_err(pos,surf.geometric,surf.err);
                    PathHit spec=forward_first_hit(scene,objects,order,ray(start,out,0.f,INFINITY),reflection_mask,time);
                    uint lampId=spec.instance_id;
                    float reach=lampId==~0u ? INFINITY : spec.distance;
                    float3 toward=out, cover=1;
                    // A cover plate often lies between a product and its
                    // reflection card. Look ahead with the *same* branch
                    // and sample keys the reflected path would use. Only
                    // remove the branch from roulette if it terminates on
                    // a light or sky. Volumes retain the full continuation.
                    if (has_panes && !surfDepth && split_glass(cam) &&
#if !BS_SURFACE_ONLY
                        (!has_thermal || is_null_texture(hot)) &&
#endif
                        (!has_local_light || localLight.w==0) && lampId!=~0u &&
                        objects[lampId].finish.w==-4) {
                        ray probe(start,out,0.f,INFINITY);
                        uint flags=reflection_mask;
                        float pdf=0;
                        float3 flare=0, fog=0;
                        bool reflected=false;
                        uint dummySplits=0;
                        pass_panes(scene,objects,order,probe,spec,1,flags,time,net,seed,s,cover,pdf,
                                   bank,cam,
#if !BS_SURFACE_ONLY
                                   hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,mx,cold,
#endif
                                   width,float3(0),spread,flare,fog,reflected,float2(0),nullptr,dummySplits);
                        lampId=spec.instance_id;
                        reach=spec.distance;
                        start=probe.origin;
                        toward=probe.direction;
                    }
                    bool skipPhotonLamp=!studio_mis && has_photons && cam.reuse.z>0 && receiver && o.finish.w!=-4 && o.finish.w!=-6;
                    if (lampId==~0u && split_glass(cam)) {
                        float3 reflW=weight*cover*(rho*transmittance(cam,start,toward,cam.air.w,airKey+1));
                        float smoke=1.f;
#if !BS_SURFACE_ONLY
                        if (has_thermal && !is_null_texture(hot)) smoke=thermal_shadow_all(bank,hot,cam,start,toward,INFINITY,time,vars.y,aether.excl,uint(aether.gndRad.w),aether.sunRad.w>0.5f,aether.ext.look1.w);
#endif
                        float3 flux=eval_mirror_sky(bank,objects,cam,env,cdf,toward,skipPhotonLamp,write_light_groups ? reflW*smoke : float3(0),lg);
#if !BS_SURFACE_ONLY
                        if (has_thermal && !is_null_texture(hot)) flux*=smoke;
#endif
                        float3 mirror=reflW*flux;
                        if (!surfDepth && protect) glint+=mirror;
                        else add_light(result,mirror,diffuse_part);
                        p=0;
                    }
                    if (lampId!=~0u && !(has_local_light && extra.fog0.x>0.f)) {
                        device const Object &lamp=objects[lampId];
                        bool card=screen_hit(lamp);
                        if (lamp.finish.w!=4 && (card || lampId<uint(cam.limits.y) ||
                            (lamp.medium.w<=1 && !lamp.pbr.y && any(lamp.emit.rgb>0)))) {
                            bool photonSpot=skipPhotonLamp && !card && lamp.finish.w==5 && lamp.lamp.z>0;
                            float3 flux=photonSpot ? float3(0) :
                                (card ? screen_flux(lamp,spec,vertices,indices,bank,toward,width+reach*spread,time) :
                                        emitted(lamp,start+toward*reach,-toward,bank,spread+width/reach))
                                *lamp_specular_scale(lamp);
                            float tr=transmittance(cam,start,toward,reach,airKey+1);
#if !BS_SURFACE_ONLY
                            if (has_thermal && !is_null_texture(hot))
                                tr*=thermal_shadow_all(bank,hot,cam,start,toward,reach,time,vars.y,aether.excl,uint(aether.gndRad.w),aether.sunRad.w>0.5f,aether.ext.look1.w);
#endif
                            float3 mirror=weight*cover*(rho*tr)*flux;
                            if (!surfDepth && protect) glint+=mirror;
                            else add_light(result,mirror,diffuse_part);
                            lg_add(lg,object_light_group(lamp),mirror);
                            p=0;
                        }
                    }
                }
                // Keep the reflection/transmission decision paired across RGB.
                float choice=vars.w;
                if (p>0 && temporal_filter(cam) && split_glass(cam) && surfDepth<6) {
                    // Different scrambles for the front, back and liquid.
                    // Reusing the same ramp across interfaces locks rare
                    // reflections together, making whole paths pulse.
                    uint dim=surfDepth<4 ? net.b[surfDepth] : net.c[surfDepth-4];
                    choice=nested(uint4(dim),salt+9527u,s).x;
                } else if (p>0 && split_glass(cam) && surfDepth<4 && guide.spectral) {
                    uint groups=uint(cam.quality.x)/3;
                    if (groups>=3) {
                        p=max(p,1.f/groups);
                        choice=fract(uniform01(salt+9527u)+float(s/3u)/groups);
                    }
                }
                if (!sphereHit && eyeChain && surfDepth==1 && hitId==inside && media.n==1 && depth+2<limit) {
                    RearPath branch;
                    ray bounce=ray(ray_origin_err(pos,surf.geometric,surf.err),out,0.f,INFINITY);
                    if (rear_light(scene,order,objects,vertices,indices,bank,cam,hit.instance_id,
                                   bounce,reflection_mask,time,width,spread,branch)) {
                        float3 mirror=weight*rho*branch.flux;
                        if (protect) glint+=mirror;
                        else result.glossy+=mirror;
                        lg_add(lg,branch.group,mirror);
                        float3 tail=rho*branch.rho;
                        p=peak(tail)/max(1e-9f,peak(tail)+peak(1-rho));
                        if (choice<p) {
                            weight*=tail/p;
                            r=branch.tail;
                            width+=spread*branch.distance;
                            mask=reflection_mask;
                            last_pdf=0; last_dist=0;
                            ++depth;
                            reflectedPane=true;
                            if (guideChain && !spatial_filter(cam) && !temporal_filter(cam)) guideSkip=true;
                            eyeChain=false;
                            guideChain=false;
                            BS_PATH_CONTINUE;
                        }
                    }
                }
                if (choice<p) weight*=rho/p;
                else {
                    weight*=(1-rho)/(1-p);
                    out=eta*r.direction+(eta*ci-ct)*n;
                }
            }
            }
            if (dot(out,n)<0) {
                if (split) weight*=select(float3(0),float3(3),uint3(0,1,2)==band);
                caustic=receiver;
                spread*=eta;
                if (surf.entering) medium_push(media,hitId,hitPrio);
                else medium_remove(media,hitId);
                inside=medium_top(media);
                // Index-matched and overlapped nested-dielectric transitions do not bend
                // the ray; grant a bounded free crossing like thin-wall glass and Vol3D.
                if (abs(eta-1.f)<1e-4f && thinCrossings<16u) { ++thinCrossings; ++limit; }
            } else {
                mask=reflection_mask;
                reflectedPane|=eyeChain;
                if (guideChain && !isTir && !spatial_filter(cam) && !temporal_filter(cam)) guideSkip=true;
                if (has_photons && o.finish.w!=-4 && o.finish.w!=-6) caustic=caustic || receiver;
                eyeChain=false;
                guideChain=false;
                last_gloss=float3(1.f);
                if (split) lambda=0;
            }
            if (has_rough_glass && trRough>0.f) {
                float trAlpha=max(1e-4f,trRough*trRough);
                spread=max(spread,trAlpha);
                if (filterGlossy>0.f) minAlpha=filter_glossy_alpha(minAlpha,trAlpha,filterGlossy);
            }
            r=ray(ray_origin_err(pos,dot(n,out)<0 ? -surf.geometric : surf.geometric,surf.err),out,0.f,INFINITY);
            // A transmitted connection remains a proposal in the launch
            // direction. TIR and sampled reflections are distinct paths.
            if (!studio_mis || o.finish.w!=-6 || dot(n,out)>=0) { last_pdf=0; last_dist=0; }
            BS_PATH_CONTINUE;
        }
        mask=reflection_mask;
        eyeChain=false;
        receiver=surfDepth==0 || (has_photons && cam.reuse.z>0 && extra.fog2.w>0.f);
        caustic=false;
        if (surfDepth && o.medium.w<=1) {
            if (filterGlossy>0.f && minAlpha>0.f) {
                float fgRough=sqrt(minAlpha);
                surf.rough=max(surf.rough,fgRough);
                if (has_coat) surf.coatRough=max(surf.coatRough,fgRough);
            }
        }
        Lobes m=finish(surf,o,v,bank);
        if (subject && !is_fiber(m)) {
            guide.diffuse=m.kd;
            float nv=saturate(dot(v,n));
            float3 F=mix(m.f0,float3(1),m.tail*pow5(1-nv));
            if (m.coat>0) {
                float3 cf=has_mat_ext ? coat_fresnel_ext(nv,o,m.coat,m.coatParam.w,m.filmNm) : coat_fresnel(nv,o);
                guide.specular=mix(F,cf+(1-cf)*F,m.coat);
            } else guide.specular=F;
        }
        float3 origin=is_fiber(m) ? pos : ray_origin_err(pos,surf.geometric,surf.err);
        if (has_local_light && localLight.x>0 && !surfDepth && primary && !is_fiber(m) && any(m.kd>0)) {
            float2 u=nested(net.c,salt+0x7ebf5b1du,s).xy;
            float2 disk=polar(u.x)*sqrt(u.y);
            float3 n0=surf.geometric, axis=basis_x(n0);
            float3 d=axis*disk.x+cross(n0,axis)*disk.y+n0*sqrt(1-u.y);
            if (occluded(scene,origin,d,localLight.x,time)) m.kd*=1-localLight.y;
        }
        if (has_subsurface && (o.closeZ.w>0 || any(o.media.xyz>0)) && surf.entering && surf.metallic<1.f &&
            surf.tissue.x>uniform01(randomKey^0xdd9d2471u)) {
            // Condition both NEE and BSDF sampling on the same event. The
            // original hit still owns the guide, all gloss and all pigment.
            float spec=tissue_surface_prob(m);
            if (vars.w<spec) {
                tissue_keep_surface(m);
                weight/=spec;
            } else {
                float3 gain;
                float3 u=float3(bs.z,uniform01(randomKey^0xa14159e3u),uniform01(randomKey^0x4da7bdbbu));
                SkinPoint at=tissue_sample(scene,o,vertices+o.span.x,indices+o.span.z,bank,
                                           hit.instance_id,pos,surf,time,u,gain);
                if (o.lamp.z<=-1.f) {
                    if (all(gain==0.f)) break;
                    // Random-walk SSS already includes mapped pigment via single-scattering albedo.
                    m.kd=float3(surf.ao*(1.f-surf.metallic));
                    m.diffuseRough=0.f;
                }
                if (has_fuzz && m.fuzzWeight>0.f) {
                    gain*=1.f-m.fuzzWeight*m.fuzzLtc.z;
                    m.fuzzWeight=0.f;
                    m.pf=0.f;
                }
                weight*=gain/(1-spec);
                pos=at.p;
                origin=ray_origin_err(pos,at.facet,surf.err);
                n=at.n;
                v=n;
                float3 tangent=basis_x(n);
                m.coatFrame=m.frame=Frame{n,tangent,cross(n,tangent)};
                m.facet=at.facet;
                m.kd*=m.substrate;
                if (m.coat>0) m.kd*=mix(float3(1),m.returnPath*coat_path(o.coat,2.f/3),m.coat);
                m.ps=0;
                m.pc=0;
                m.coat=0;
                m.alpha=0; // cosine exit; Oren-Nayar at zero RMS slope
            }
        }
        float probeW=probe_grid(cam) ? probe_weight(cam,pos,n) : 0.f;
        bool cached=probeW>=1.f;
        bool hasDirect=studio_mis || (runtime_features ? cam.limits.y>0 || cam.env.w>0 : has_lights || has_dome);
#if BS_SURFACE_ONLY
        bool finalMis=surfDepth>0 && depth+1==limit && hasDirect && (m.ps+m.pc)>0 && !cached;
#else
        bool finalMis=surfDepth>0 && depth+1==limit && hasDirect && (m.ps+m.pc)>0 && !cached && (!has_thermal || is_null_texture(hot)) &&
            (!has_cryo || !cold.lo.w);
#endif
        bool last=depth+1==limit && !finalMis;
        if (probeW>0.f && m.ps>0) m.ps=mix(m.ps,1-m.pc,probeW);
        // A thin water film splits into the real specular path and a
        // transmitted path to the wet substrate. The latter keeps its pores.
        float water=0;
        if (has_water && surf.water>0) {
            water=surf.water*dielectric_boundary(dot(surf.level,v),1/1.333f).reflectance;
        }
        float3 kd=probeW>0.f ? probe_albedo(m)*probeLight(probes,cam,pos,n)*probeW : float3(0);
        if (has_photons && extra.fog2.w>0.f && (!primary || surfDepth>0 || reflectedPane || inside>=0) && !is_fiber(m) && any(m.kd>0.f))
            kd+=probe_albedo(m)*caustic_hash_lookup(causticHash,pos,surf.geometric,extra.fog2.w);
        if (key_light(cam)) {
            Response key=solar(scene,objects,bank,cam,origin,v,m,vars.xy,time,airKey+2);
            float smoke=1.f;
#if !BS_SURFACE_ONLY
            if ((has_thermal && !is_null_texture(hot)) || (has_cryo && cold.lo.w>0)) {
                float3 toSun=normalize(-objects[uint(cam.tuning.w)-1].z.xyz);
                if (has_thermal && !is_null_texture(hot)) smoke=thermal_shadow_all(bank,hot,cam,origin,toSun,1e5f,time,uniform01(airKey.x),aether.excl,uint(aether.gndRad.w),aether.sunRad.w>0.5f,aether.ext.look1.w);
                if (has_cryo) smoke*=exp(-cryo_tau(cold,origin,toSun,1e5f));
            }
#endif
            float3 beam=(key.diffuse+key.gloss)*((1-water)*smoke);
            // Only the exaggerated studies approximate a second bounce.
            // Surveyed terrain sees visibility-tested emitters alone.
            if (m.regolith && o.cone.y<=0 && !probe_grid(cam)) {
                device const Object &disk=objects[uint(cam.tuning.w)-1];
                float3 radial=normalize(pos-mix(o.origin.xyz,o.closeOrigin.xyz,time));
                float nearLight=saturate(.29f-.71f*dot(radial,disk.z.xyz));
                kd+=m.kd*disk.emit.rgb*(nearLight*.008f);
            }
            if (!surfDepth && spatial_filter(cam)) glint+=weight*beam;
            else add_light(result,weight*beam,diffuse_part);
            lg_add(lg,object_light_group(objects[uint(cam.tuning.w)-1]),weight*beam);
        }
        float rough=bs.z<m.pc ? m.gloss : bs.z<m.ps+m.pc ? sq(surf.rough) : 1.f;
        if (hasDirect) {
            // Reusing one reservoir across a polished edge correlates all
            // of its subpixel samples. Take fresh MIS proposals instead.
            bool reuse=!surfDepth && primary && (!temporal_filter(cam) || surf.metallic<.75f);
            uint directGroup=0u;
            Response a=studio_mis ? studio_light(scene,order,objects,vertices,indices,bank,cam,origin,v,m,
                                        vars.xyz,max(spread,.32f*rough),time,surfDepth,last,directGroup) :
                direct_light(scene,objects,bank,cam,env,cdf,origin,v,m,vars.xyz,last,time,
                             pixel,hash32(salt+s*2039u),airKey+3,reuse ? (aired+hit.distance) : 0.f,samples,guides,directGroup
#if !BS_SURFACE_ONLY
                             ,hot,cold,aether.excl,uint(aether.gndRad.w),aether.sunRad.w>0.5f,aether.ext.look1.w
#endif
                             );
            if (subject) {
                result.diffuse+=weight*(kd+a.diffuse)*(1-water);
                result.glossy+=weight*a.gloss*(1-water);
            } else add_light(result,weight*(1-water)*(kd+a.diffuse+a.gloss),diffuse_part);
            if (write_light_groups) {
                lg_add(lg,0u,weight*(1-water)*kd);
                lg_add(lg,directGroup,weight*(1-water)*(a.diffuse+a.gloss));
            }
        } else add_light_g(result,lg,0u,weight*(1-water)*kd,diffuse_part);
#if !BS_SURFACE_ONLY
        if (has_thermal && !is_null_texture(hot)) {
            uint pc = plume_count(bank);
            if (pc > 1u) {
                device const PlumeTable *pt = plume_table(bank);
                uint nEmit = pt->header.y;
                if (nEmit > 0u && bank.plumeEmbers) {
                    float3 z=nested(net.c,salt+0x46d2fu,s).xyz;
                    Response f=fire_incident_multi(scene,objects,bank,cam,pt,pc,cold,origin,v,m,z,time,airKey+43,last,!surfDepth,aether.excl,uint(aether.gndRad.w));
                    float scale = 1 - water;
                    if (!surfDepth) {
                        result.diffuse+=weight*f.diffuse*scale;
                        result.glossy+=weight*f.gloss*scale;
                    } else add_light(result,weight*scale*(f.diffuse+f.gloss),diffuse_part);
                    lg_add(lg,0u,weight*scale*(f.diffuse+f.gloss));
                }
            } else if (!((uint(aether.mode.y) & 32u) != 0u && aether.mode.x > 0.5f && int(aether.mode.x + 0.5f) != 2 &&
                         int(aether.mode.x + 0.5f) != 5)) {
                uint fFlags = uint(aether.mode.y);
                float lScale = ((fFlags & 32u) == 0u) ? aether.ext.look4.y : 1.f;
                if (lScale > 0.f) {
                    float3 z=nested(net.c,salt+0x46d2fu,s).xyz;
                    uint fStrata = (fFlags & 64u) != 0u ? 8u : (((fFlags & 2048u) != 0u && !surfDepth) ? 4u : 1u);
                    Response f=fire_incident(scene,objects,bank,cam,hot,cold,embers,origin,v,m,z,time,airKey+43,last,fStrata,aether.excl,uint(aether.gndRad.w),aether.sunRad.w>0.5f,aether.ext.look1.w);
                    if (lScale != 1.f) { f.diffuse *= lScale; f.gloss *= lScale; }
                    if (!surfDepth) {
                        result.diffuse+=weight*f.diffuse*(1-water);
                        result.glossy+=weight*f.gloss*(1-water);
                    } else add_light(result,weight*(1-water)*(f.diffuse+f.gloss),diffuse_part);
                    lg_add(lg,0u,weight*(1-water)*(f.diffuse+f.gloss));
                }
            }
        }
#endif
        if (last) break;
        if (has_water && water>0) {
            // Allocate at least half the continuation budget to coherent
            // reflection at full coverage. Keep the probability in throughput.
            float prob=min(.95f,max(water,.56f*surf.water));
            if (vars.w<prob) {
                weight*=water/prob;
                r=ray(origin,reflect(-v,surf.level),0.f,INFINITY);
                last_gloss=float3(1.f);
                last_pdf=0; last_dist=0;
                BS_PATH_CONTINUE;
            }
            weight*=(1-water)/(1-prob);
        }
        if (cached && m.ps==0) break;

        fogPath=fogPath && bs.z<m.ps+m.pc && rough<.25f;
        spread=max(spread,.32f*rough);
        if (filterGlossy>0.f) minAlpha=filter_glossy_alpha(minAlpha,rough,filterGlossy);
        float3 l=scatter(m,v,bs.xyz);
        float3 refN=(m.coat>0 && bs.z<m.pc) ? m.coatFrame.n : n;
        if (!is_fiber(m) && (dot(refN,l)<=0 || (m.through==0 && dot(m.facet,l)<=0)) && (m.through==0 || bs.z<m.ps+m.pc)) break;
        Response f=evaluate(m,v,l);
        last_pdf=f.pdf; last_dist=0;
        if (has_light_tree || has_small_light_pick) { last_lt_pos=origin; last_lt_n=light_tree_normal(m); }
        if (last_pdf<1e-9f) break;
        if (probeW>0.f) f.diffuse*=1.f-probeW;
        float3 total=f.diffuse+f.gloss;
        last_gloss=f.gloss/max(total,1e-10f);
#if !BS_SURFACE_ONLY
        if ((has_thermal && !is_null_texture(hot)) || (has_cryo && cold.lo.w>0))
            fireMirror=thermal_cone(m,v,l)*f.gloss/max(total,1e-10f);
#endif
        if (subject) {
            diffuse_part=f.diffuse/max(total,1e-10f);
            followGloss=studio_mis && bs.z<m.ps+m.pc;
        }
        weight*=total/last_pdf;
        float survive=min(.96f,sqrt(peak(weight)));
        // Two delta crossings on the eye ray are not two diffuse bounces.
        // Give the first object under a clear shell its full reflection
        // budget, just as it gets without the shell. No change to depth.
        bool behindGlass=has_glass && split_glass(cam) && surfDepth==2u && guide.cover;
        if (surfDepth>=2u && !behindGlass) {
            if (bs.w>=survive) break;
            weight/=survive;
        }
        r=ray(light_origin(m,origin,l),l,0.f,INFINITY);
        if (studio_mis) launch=PanelRay{r.origin,r.direction,o.nz.w};
        if (is_fiber(m)) r.min_distance=fiber_bundle_exit(scene,objects,m,r.origin,l,INFINITY,time,mask,weight);
#if BS_SURFACE_ONLY
        stepAlive=true;
      } while (false);
      if (stepAlive && depth<limit) {
          ++depth;
      } else if (!flat_loop) {
          break;
      } else {
          if (guideSkip)
              guide=Guide{float3(0),float3(0),0,0,guide.spectral,pane_image,0,guide.cover,guide.window,0,float3(0),float3(0)};
          if (extra.pupil.x>0) {
              result.diffuse*=pupilFlux;
              result.glossy*=pupilFlux;
          }
          flat_deposit(cam,result,guide,eyeCos,s,flatAcc);
          ++s;
          laneActive=false;
      }
      }
      if (flat_loop) {
          // Keep every lane in uniform control flow across the ballots until
          // the whole SIMD group finishes. Hold finished lanes briefly while
          // > 12/32 peers are still on shallow bounces (depth < 3) to keep
          // primary-ray BVH coherence on open high-poly scenes; refill at once
          // once any peer reaches depth >= 3 or occupancy drops.
          uint aliveMask=ballot32(laneActive);
          uint wantMask=ballot32(!laneActive && s<sEnd);
          if (!aliveMask && !wantMask) break;
          uint deepMask=ballot32(laneActive && depth>=3u);
          uint activeCount=popcount(aliveMask | wantMask);
          bool doRefill=(aliveMask==0u) || (deepMask!=0u) ||
                        (popcount(aliveMask)*32u<=12u*activeCount);
          if (doRefill && !laneActive && s<sEnd) {
              tick=s;
              uint row0=tick&1023u;
              net=Net{sobol0[row0*3u],sobol0[row0*3u+1u],sobol0[row0*3u+2u]};
              float4 random=screen_net(net.a,seed+8u,lowKey,tick);
              time=random.z;
              if (cam.sky.w>0 || cam.shutter.x>0) {
                  uint index=tick^(tick>>3)^(tick>>4)^(tick>>6);
                  time=nested(uint4(index*0xa511e9b3u),seed+817u,tick).x;
              }
              Lens lens=has_motion ? lens_at(cam,time) : staticLens;
              PupilRay shot=through_pupil(lens,cam,extra.pupil,float2(pixel)+random.xy,imgSize,random.zw);
              pupilFlux=shot.flux;
              r=ray(lens.eye+shot.offset,shot.dir,0.f,INFINITY);
              pitch=2*lens.slope/imgSize.y;
              eyeCos=dot(shot.dir,lens.fwd);
              result={float3(0),float3(0)};
              glint=0;
              guide=Guide{float3(0),float3(1),60000.f,-1.f,false,~0u,0,0,float4(0),0,float3(0),float3(0)};
              weight=1;
              diffuse_part=0;
              last_gloss=0;
              fireMirror=0;
              width=0;
              spread=pitch;
              minAlpha=0;
              last_pdf=0; last_dist=0;
              mask=1u;
              media=medium_empty();
              inside=-1;
              reflectedPane=false;
              eyeChain=studio_mis && split_glass(cam);
              guideChain=eyeChain || (!spatial_filter(cam) && !temporal_filter(cam));
              guideSkip=false;
              keepGlassNormal=false;
              guideTint=1.f;
              apparent=0;
              followGloss=false;
              lambda=0;
              receiver=false;
              caustic=false;
              limit=baseLimit; thinCrossings=0; airCrossings=0; aired=0.f;
              fogPath=true; fogDist=0.f; fogOp=0.f;
              scene.coverage.key=hash32(seed+s*0x85ebca6bu);
              depth=0;
              laneActive=true;
          }
      }
    }
#else
    }
#endif
        if (!primary) {
            float3 refl=result.diffuse+result.glossy+glint;
            // Crisp float glass bypasses the transmitted surface's atrous kernel so
            // reflections are never smeared across flat background behind the pane.
            if (protect && !temporal_filter(cam) && !splits[br-1].rough) mainGlint+=refl;
            else mainResult.glossy+=refl;
        } else {
            if (has_panes && protect && !temporal_filter(cam) && reflectedPane) {
                // A diffuse mug seen *in* the pane is specular light at the pane.
                // Demodulating by the material behind it leaves bright pinholes.
                result.glossy+=result.diffuse;
                result.diffuse=0;
                guide=Guide{float3(0),float3(0),0,0,guide.spectral,pane_image,0,guide.cover,guide.window,0,float3(0),float3(0)};
            } else if (guideSkip) {
                guide=Guide{float3(0),float3(0),0,0,guide.spectral,pane_image,0,guide.cover,guide.window,0,float3(0),float3(0)};
            }
            if (!(has_panes || has_glass) || splitCount==0) break;
        }
    }
    if ((has_panes || has_glass) && splitCount>0) {
        result=mainResult;
        glint=mainGlint;
        guide=savedGuide;
    }
    return result;
}
#undef BS_PATH_CONTINUE
