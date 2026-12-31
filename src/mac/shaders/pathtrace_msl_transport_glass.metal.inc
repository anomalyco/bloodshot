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
                    bool transShadow=!studio_mis && has_glass && o.lamp.w>0.f && has_transparent_shadows(o);
                    bool clearShadow=transShadow ||
                        (!studio_mis && has_glass && o.lamp.w>0.f && !key_light(cam) && clear_shadows(cam) && o.optic.z==0);
                    // visibility_skipped() returns 0 on the 9th transparent_shadows crossing;
                    // leave caustic unchanged on overflow so clear_shadows/photons do not drop the BSDF hit.
                    bool withinCap=!transShadow || (last_pdf>0 && ++shadow_hits<=8u);
                    if (clearShadow && withinCap && last_pdf>0) last_dist+=hit.distance;
                    else {
                        if (!clearShadow) caustic=caustic || receiver;
                        last_pdf=0;
                        last_dist=0;
                        shadow_hits=0u;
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
                    last_pdf=0; last_dist=0; shadow_hits=0u;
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
                    tryGlassNee=glass_nee_may_hit(bank,objects,uint(cam.limits.y),ray_origin_err(pos,surf.geometric,surf.err),out);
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
                            last_pdf=0; last_dist=0; shadow_hits=0u;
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
            bool transmitted=dot(out,n)<0;
            bool shadowPass=false;
            if (transmitted) {
                if (split) weight*=select(float3(0),float3(3),uint3(0,1,2)==band);
                // Match visibility_skipped(): NEE already crosses optical shells,
                // transparent_shadows dielectrics (capped at 8 non-index-matched crossings),
                // and (outside solar()) clear_shadows glass.
                bool transShadow=!studio_mis && has_transparent_shadows(o) && o.lamp.w>0.f;
                bool shadowMat=transShadow || (!studio_mis && (o.finish.w==-6 ||
                    (!key_light(cam) && clear_shadows(cam) && o.optic.z==0)));
                // Leave caustic unchanged when only the 8-crossing cap overflows: NEE returned 0
                // and photons skip transparent_shadows, so the BSDF hit must survive.
                if (!shadowMat) caustic=caustic || receiver;
                bool withinCap=true;
                if (transShadow && last_pdf>0) {
                    // Only transparent_shadows solids (and ior==1 null media) enter visibility_skipped()'s
                    // media stack; clear_shadows-only glass and optical_shell do not.
                    float otherIor=1.f;
                    for (int k=media.n-1;k>=0;--k) {
                        int mid=media.id[k];
                        if (!surf.entering && mid==hitId) continue;
                        device const Object &mo=objects[mid];
                        if (has_transparent_shadows(mo) && mo.lamp.w>0.f) { otherIor=mo.medium.w; break; }
                    }
                    float shEta=surf.entering ? (otherIor/o.medium.w) : (o.medium.w/otherIor);
                    if (abs(shEta-1.f)>=1e-4f && ++shadow_hits>8u) withinCap=false;
                }
                shadowPass=shadowMat && withinCap;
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
            r=ray(ray_origin_err(pos,transmitted ? -surf.geometric : surf.geometric,surf.err),out,0.f,INFINITY);
            // A transmitted connection through a shadow-passable dielectric stays
            // paired with NEE via MIS. TIR and sampled reflections are distinct paths.
            if (transmitted && last_pdf>0 && (shadowPass || (studio_mis && o.finish.w==-6))) {
                last_dist+=hit.distance;
            } else {
                last_pdf=0; last_dist=0; shadow_hits=0u;
            }
            BS_PATH_CONTINUE;
        }
