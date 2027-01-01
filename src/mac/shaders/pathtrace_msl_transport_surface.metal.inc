        device const Object &o=objects[hit.instance_id];
        float3 pos=r.origin+hit.distance*r.direction;
#if SPECIALIZE
        bool sphereHit=has_spheres && sphere_is_hit(scene.spheres,hit.instance_id);
        float3 sphereOutN=float3(0.f,1.f,0.f), sphereUnitP=float3(0.f,1.f,0.f);
        if (sphereHit) sphereOutN=sphere_hit_frame(scene.spheres,hit.primitive_id,time,-r.direction,pos,sphereUnitP);
#else
        const bool sphereHit=false;
#endif
        if (!surfDepth) guide.instance=hit.instance_id;
        if (write_matte && has_mat_ext && primary && !surfDepth && mask==1u && o.finish.w==0) {
            device const MatExt *me=mat_ext_lookup(bank,o.label.x);
            if (me && me->matte_group>0u) {
                uint mg=me->matte_group;
                eye.matte=float3(mg==1u ? 1.f : 0.f, mg==2u ? 1.f : 0.f, mg==3u ? 1.f : 0.f);
            }
        }
        if (has_holdout && primary && !surfDepth && mask==1u && is_holdout(o)) {
            // Retain the depth and identity of the first solid for air, IDs
            // and filtering; only the supplied plate shows through the matte.
            guide.depth=aired+hit.distance;
            float3 backing=sky*(1-o.lamp.x);
            if (write_sky) eye.sky=weight*backing;
            if (o.lamp.x>0) {
                // Coverage was sampled by the intersector. Filter straight
                // print RGB once at the camera footprint, before front mist.
                float3 ink=o.cone.xyz;
                if (has_maps && o.maps.x>0 && !sphereHit) {
                    float2 bc=hit.triangle_barycentric_coord;
                    Facet f=surface_facet(o,vertices+o.span.x,indices+o.span.z+3*hit.primitive_id,bc,time);
                    float2 uv=f.a.uv+(f.b.uv-f.a.uv)*bc.x+(f.c.uv-f.a.uv)*bc.y;
                    Footprint foot=camera_footprint(lens_at(cam,time),r.direction,(aired+hit.distance)*pitch);
                    MapUV q=map_uv(f.a,f.b,f.c,object_basis(o,time),uv,o.maps.w,r.direction,foot);
                    ink*=image_map(bank,o.maps.x,q,true);
                }
                backing+=o.lamp.x*print_radiance(ink)/max(cam.quality.w,.00001f);
            }
            result.glossy+=weight*backing; lg_add(lg,0u,weight*backing);
            break;
        }
#if !BS_SURFACE_ONLY
        // Boundaryless, index-matched open-air Vol3D (ior == 1.0): cross straight through
        // with no Fresnel reflection/refraction, no split_glass, no guide overwrite, and
        // no consumed bounce budget.
        if (has_null_medium_tlas && !sphereHit && o.finish.w==0 && o.medium.w==1.f) {
            device const MatExt *vExt=mat_ext_lookup(bank,o.label.x);
            if (vExt && vExt->medium_id>0u) {
                if (!surfDepth) guide.instance=~0u;
                width+=spread*hit.distance;
                if (last_pdf>0.f) last_dist+=hit.distance;
                r=cross_null_medium(objects,vertices,indices,bank,hit,*vExt,r,mask,time,media,inside);
                if (thinCrossings<16u) { ++thinCrossings; ++limit; }
                ++airCrossings; aired+=hit.distance;
                BS_PATH_CONTINUE;
            }
        }
#endif
        // The haze runs from the lens across open-air volumes, then continues across exterior glass/mirror legs.
        if (hazy) {
            veil_env(extra,objects,cam,env,cdf,r,aired,hit.distance,mask==1u,weight,result,eye,eyeRay,0.f,fogOp,true,lg);
            fogDist=aired+hit.distance;
        } else if (has_local_light && extra.fog0.x>0.f && !terminal && fogPath && inside<0) {
            veil_env(extra,objects,cam,env,cdf,r,0.f,hit.distance,false,weight,result,eye,eyeRay,fogDist,fogOp,false,lg);
            fogDist+=hit.distance;
        }
        // Angle-dependent unscattered sheer-cloth gap transmission T_delta(theta, phi).
        if (has_mat_ext && has_panes && !sphereHit && o.finish.w==0 && o.medium.w<=1.f && thinCrossings<16u) {
            device const MatExt *sExt=mat_ext_lookup(bank,o.label.x);
            if (sExt && (sExt->sheer & 0xffffu)!=0u) {
                float3 sgRaw=0.f;
                float td=cloth_sheer_hit_tau(o,vertices,indices,hit.primitive_id,
                                             hit.triangle_barycentric_coord,sExt->sheer,r.direction,time,sgRaw);
                if (td>0.f && uniform01(hash32(randomKey^0x6d2b79f5u))<td) {
                    if (!surfDepth) {
                        guide.instance=~0u;
                        if (write_matte && primary && mask==1u) eye.matte=float3(0.f);
                    }
                    width+=spread*hit.distance;
                    if (last_pdf>0.f) last_dist+=hit.distance;
                    float3 sg=dot(sgRaw,r.direction)<0.f ? sgRaw : -sgRaw;
                    float3 hp=triangle_hit_pos(o,vertices+o.span.x,indices+o.span.z+3*hit.primitive_id,
                                               hit.triangle_barycentric_coord,time);
                    r=ray(ray_origin(hp,-sg),r.direction,0.f,INFINITY);
                    ++thinCrossings; ++limit;
                    ++airCrossings; aired+=hit.distance;
                    BS_PATH_CONTINUE;
                }
            }
        }
        bool screen=screen_hit(o);
        // A terminal query only completes the last direct estimate. It
        // can see a sampled screen via MIS, but cannot buy another glass
        // reflection or an unregistered emissive surface past the budget.
        if (terminal && screen && !(studio_mis && last_pdf>0 && o.ny.w>0)) break;
        device const MatExt *hitExt=(has_mat_ext && o.finish.w==0) ? mat_ext_lookup(bank,o.label.x) : nullptr;
        bool toon=primary && !surfDepth && mask==1u && has_mat_ext && hitExt && hitExt->toon;
        if (o.finish.w>0 || screen || (!toon && !terminal && o.medium.w<=1 && !o.pbr.y && any(o.emit.rgb>0))) {
            if (!studio_mis && !screen && receiver && caustic && ((has_photons && o.finish.w==5 && o.lamp.z>0 && cam.reuse.z>0) ||
                (has_glass && has_filter && spatial_filter(cam) && winsorize(cam) && !has_dispersion && !has_photons &&
                    uint(cam.quality.y)>=4u))) break;
            float balance=1;
            float3 flux;
            if (has_stars && o.finish.w==4) {
                float3 to=o.origin.xyz-(r.origin-last_dist*r.direction);
                float omega=cap_area(sq(o.x.x),dot(to,to));
                if (last_pdf>0) balance=mis(last_pdf,o.ny.w/omega);
                flux=stellar_flux(o,normalize(pos-o.origin.xyz),r.direction);
                if (!surfDepth && primary) flux*=o.base.x;
                float coronaT=photosphere_T(o,cam,r.origin,r.direction,hit.distance,airKey+4);
                if (write_transmittance && primary && !surfDepth) eye.transmittance*=coronaT;
                flux*=coronaT;
            } else {
                flux=screen ? screen_flux(o,hit,vertices,indices,bank,r.direction,width+spread*hit.distance,time) :
                              emitted(o,pos,-r.direction,bank,spread);
#if SPECIALIZE
                if (sphereHit) flux*=sphere_tint(scene.spheres,hit.primitive_id);
#endif
                if (last_pdf>0 && any(flux!=0.f)) {
                    if (studio_mis && (screen || o.finish.w>0))
                        balance=mis(last_pdf,projected_pdf(o,launch));
                    else if (o.finish.w>0) {
                        float d2=sq(hit.distance+last_dist);
                        const bool ltPosIsOrigin=!(has_fiber || has_panes || has_glass || has_hetero_medium || has_diffuse_transmission || has_medium);
                        float pmf=finite_light_pmf(bank,objects,uint(cam.limits.y),ltPosIsOrigin ? r.origin : last_lt_pos,last_lt_n,hit.instance_id);
                        float lp=light_pdf_with_pmf(o,pos,r.direction,d2,pmf);
                        balance=mis(last_pdf,lp);
                    }
                }
            }
            float3 dp=diffuse_part;
            if (has_light_scale) {
                float ss=lamp_specular_scale(o);
                float ds=lamp_diffuse_scale(o);
                if (ss<1.f || ds<1.f) {
                    flux*=mix(float3(ds),float3(ss),last_gloss);
                    if (surfDepth==1u && primary) dp=(diffuse_part*ds)/max(diffuse_part*ds+(1.f-diffuse_part)*ss,1e-10f);
                }
            }
            add_light_g(result,lg,object_light_group(o),weight*flux*balance,dp);
            if (!surfDepth) { guide.depth=aired+hit.distance; if (has_thermal && primary && volTr<1.f) blend_plume_guide(guide,eyeVol,volTr,-r.direction); }
            break;
        }
        if (terminal) break;
        // Primary rays use the two camera neighbours. Once a path turns,
        // propagate the cone across every segment, broadening only when
        // scattering actually selects a rough lobe.
        float3 v=-r.direction;
        width+=spread*hit.distance;
        Footprint foot={};
        if (has_maps || has_procedural) {
            Lens footLens=(!surfDepth || guideChain) ? lens_at(cam,time) : Lens{};
            foot=(!surfDepth || (guideChain && dot(r.direction,footLens.fwd)>0.5f)) ?
                camera_footprint(footLens,r.direction,surfDepth ? width : (aired+hit.distance)*pitch) :
                cone_footprint(r.direction,width);
        }
        bool allowPom=surfDepth<2 || guideChain;
        // The first two bounces never play roulette, so its number is free to pick a thread there.
        float yarn=surfDepth<2u ? bs.w : uniform01(randomKey^0x2f6e2b1du);
#if SPECIALIZE
        Surface surf=sphereHit ? sphere_surface(o,bank,scene.spheres,hit.primitive_id,sphereOutN,sphereUnitP,v,width,foot) :
                     filtered_surface(o,vertices+o.span.x,indices+o.span.z+3*hit.primitive_id,
                                      bank,hit.triangle_barycentric_coord,v,time,width,foot,allowPom,yarn);
#else
        Surface surf=filtered_surface(o,vertices+o.span.x,indices+o.span.z+3*hit.primitive_id,
                                      bank,hit.triangle_barycentric_coord,v,time,width,foot,allowPom,yarn);
#endif
        if (!sphereHit) {
            pos=triangle_hit_pos(o,vertices+o.span.x,indices+o.span.z+3*hit.primitive_id,
                                 hit.triangle_barycentric_coord,time);
        }
#if !BS_SURFACE_ONLY
        if (has_thermal && !is_null_texture(hot) && o.closeX.w>=2 && o.closeX.w<4) {
            float3 uv=grid_uv(cam,pos);
            if (all(uv>=0) && all(uv<=1)) {
                constexpr sampler char_at(coord::normalized,address::clamp_to_edge,filter::linear);
                float ash=smoothstep(.036f,.63f,float(soot.sample(char_at,uv,level(0.f)).w));
                surf.base*=mix(float3(1),float3(.134f,.073f,.049f),ash);
                surf.rough=mix(surf.rough,.901f,ash);
            }
        }
#endif
        bool subject=!surfDepth || (eyeChain && o.finish.w!=-6);
        if (!toon && (o.pbr.y>0 || (has_thermal && o.closeX.w==4) || (has_glass && o.finish.w==0 && o.medium.w>1 && o.media.w>0 && any(o.emit.rgb>0)))) {
            // A visible emissive texel is deterministic, even when the
            // illumination of the supporting surface is very noisy.
            if (subject && studio_mis && protect) glint+=weight*surf.emission;
            else add_light(result,weight*surf.emission,diffuse_part);
            lg_add(lg,object_light_group(o),weight*surf.emission);
        }
        uint hitEb=(has_mat_ext && hitExt) ? hitExt->present_bits : 0u;
        uchar hitPrio=(has_mat_ext && hitExt) ? uchar(hitExt->dielectric_priority&0xffu) : uchar(0);
        bool solid=has_glass && obj_is_dielectric(o,hitPrio);
        if (solid && o.media.w==0.f && medium_false_boundary(media,int(hit.instance_id),hitPrio,surf.entering)) {
            // Match visibility_skipped() before mutating `media`: a boundary hidden by a
            // clear_shadows-only or optical_shell enclosure is still counted on the shadow stack,
            // and a non-shadow-passable inner material blocks NEE.
            bool falseTrans=!studio_mis && has_transparent_shadows(o) && o.lamp.w>0.f;
            bool falsePass=studio_mis ? (o.finish.w==-6) : (falseTrans || o.finish.w==-6 ||
                (!key_light(cam) && clear_shadows(cam) && o.optic.z==0));
            if (falseTrans && last_pdf>0.f &&
                !shadow_solid_within_cap(objects,bank,media,int(hit.instance_id),hitPrio,o.medium.w,surf.entering,shadow_hits))
                falsePass=false;
            if (surf.entering) medium_push(media,int(hit.instance_id),hitPrio);
            else medium_remove(media,int(hit.instance_id));
            inside=medium_top(media);
            if (falsePass && last_pdf>0.f) last_dist+=hit.distance;
            else { last_pdf=0.f; last_dist=0.f; shadow_hits=0u; }
            if (thinCrossings<16u) { ++thinCrossings; ++limit; }
            r=ray(ray_origin_err(pos,-surf.geometric,surf.err),r.direction,0.f,INFINITY);
            BS_PATH_CONTINUE;
        }
        if (!solid && o.medium.w<=1 && (!has_fiber || surf.strand.y==0)) {
            surf.frame=reframe(surf.frame,valid_reflection(surf.geometric,v,surf.frame.n));
            if (has_maps && o.scatter.w>0) {
                surf.coatFrame=reframe(surf.coatFrame,valid_reflection(surf.geometric,v,surf.coatFrame.n));
                if (has_water && surf.water>0) surf.level=surf.coatFrame.n;
            } else surf.coatFrame=surf.frame;
        }
        float3 n=surf.frame.n;
        float effTrans=o.lamp.w;
        float effIor=o.medium.w;
        if (has_mat_ext && solid && hitEb!=0u) {
            if (hitEb & kExtTransmission) effTrans=saturate(mask_apply1(bank,hitExt->transmission,effTrans,surf.mask));
            if (hitEb & kExtIor) effIor=max(1.0001f,mask_apply1(bank,hitExt->ior,effIor,surf.mask));
        }
#if !BS_SURFACE_ONLY
        if (has_hetero_medium && solid && surf.entering && hitExt && hitExt->medium_id>0u) {
            device const HeteroMedium *shm=medium_by_id(bank,hitExt->medium_id);
            if (shm && shm->sigma_a_scale_frost.w>0.f) {
                float3 lp, ln;
                hetero_to_local_ray(o,time,pos,surf.geometric,lp,ln);
                float minHalf=min(shm->half_sigma_s.x,min(shm->half_sigma_s.y,shm->half_sigma_s.z));
                float lnLen=length(ln);
                if (lnLen>1e-8f) lp-=(ln/lnLen)*(0.012f*minHalf);
                HeteroSample hs=hetero_sample(bank,*shm,lp);
                float maj=max(shm->center_majorant.w,1e-6f);
                float frost=saturate(shm->sigma_a_scale_frost.w*smoothstep(0.15f*maj,0.9f*maj,hs.s));
                effTrans*=1.f-frost;
            }
        }
#endif
        bool glass=solid && (effTrans>=1 || (!surf.entering && inside>=0) || medium_has(media,int(hit.instance_id)));
        if (!glass && solid && effTrans>0) {
            uint index=s^(s>>2)^(s>>5)^(s>>7);
            glass=nested(uint4(index*0x9e3779b9u),salt+101u,s).x<effTrans;
        }
        // A transmission lottery is not a change of pigment. Guide the
        // diffuse term by the real substrate, even on a transmitted ray.
        if (has_mat_ext && has_weather && hitExt && (hitExt->weather_flags & kWeatherAo) &&
            surfDepth<2u && !solid && (!has_fiber || surf.strand.y==0.f)) {
            float aoStr=hitExt->ao.w, aoRad=hitExt->weather_params.x;
            uint aoRays=surfDepth==0u ? 2u : 1u;
            float3 aoOrg=ray_origin_err(pos,surf.geometric,surf.err);
            float3 aoT=basis_x(surf.geometric), aoB=cross(surf.geometric,aoT);
            float aoHits=0.f;
            World nook=scene;
            nook.coverage.within=0u; // smoke in the way is not a crevice
            for (uint k=0u;k<aoRays;++k) {
                uint rk=hash32(randomKey^(0x3c6ef372u+k*0x9e3779b9u));
                float u1=uniform01(rk), u2=uniform01(hash32(rk+0x85ebca6bu));
                float rad=sqrt(u1), phi=2.f*pi*u2;
                float3 ad=aoT*(rad*cos(phi))+aoB*(rad*sin(phi))+surf.geometric*sqrt(max(0.f,1.f-u1));
                float3 aoVis=visibility(nook,objects,bank,aoOrg,ad,aoRad,time,0.f,0u,has_glass);
                if (any(aoVis<1.f)) aoHits+=1.f-saturate(dot(aoVis,float3(0.2126f,0.7152f,0.0722f)));
            }
            float occ=(aoHits/float(aoRays))*aoStr;
            if (occ>0.f) {
                surf.base=mix(surf.base,surf.base*hitExt->ao.xyz,occ);
                surf.rough=mix(surf.rough,max(surf.rough,.92f),occ*.75f);
                surf.metallic*=1.f-.65f*occ;
            }
        }
        bool clear=solid && effTrans>=1;
        float guideTrRough=o.finish.w==0 ? o.lamp.y : 0.f;
        if (has_mat_ext && clear && (hitEb & kExtTransRough))
            guideTrRough=saturate(mask_apply1(bank,hitExt->transmission_roughness,guideTrRough,surf.mask));
        // Propagate OIDN guides through smooth clear solid dielectrics (transmission_roughness <= 0.06)
        // as well as thin-wall glass and optical shells; bumped or frosted glass keeps its own guide.
        // guideChain is already false when spatial_filter (a-trous) or temporal_filter is active.
        bool glassBumped=clear && ((has_maps && o.maps.y>0 && (o.detail.y>0.f || (has_mat_ext && (hitEb & kExtNormStr)))) ||
            (has_procedural && o.finish.y>0.f) || (has_weather && o.z.w>0.f) ||
            (has_mat_ext && hitExt && (hitExt->weather_flags & kWeatherMottle) && hitExt->mottle.z>0.f) ||
            guideTrRough>0.06f);
        bool smoothCover=clear && !glassBumped && (o.finish.w==-6 || o.finish.w==0);
        bool writeGuide=needGuideOut && (subject || (guideChain && !smoothCover));
        // Skip writing hard opaque guide discontinuities for faint stochastic alpha_map
        // hits (alpha_cutoff == 0, alpha < 0.35, e.g. steam/mist cards) so OIDN aux=clean
        // averages only the clean background behind them; foliage at alpha >= 0.35 is untouched.
        if (has_alpha && primary && !surfDepth && !sphereHit && !spatial_filter(cam) && !temporal_filter(cam) &&
            o.optic.w==0.f && alpha_binding(o)!=0u) {
            if (sample_coverage_alpha(vertices,indices,bank,o,alpha_binding(o),
                                      hit.primitive_id,hit.triangle_barycentric_coord)<0.35f) {
                guideSkip=true;
                guideChain=false;
                writeGuide=false;
            }
        }
        if (writeGuide) {
            // The refracted path owns the substrate. Keep the covering
            // interface as a separate sample-budget decision.
            if (!surfDepth && clear) {
                guide.cover=o.label.x+1;
                if (studio_mis) guide.window=float4(n,aired+hit.distance);
            }
            float3 gn=n;
            // Blend guide normal softly toward the smooth clearcoat normal so OIDN preserves sharp
            // coat reflections instead of blurring across underlying matte base bump.
            float effCoat=surface_coat(surf,o);
            if (!clear && has_coat && has_maps && o.finish.w==0 && effCoat>0.5f && surf.coatRough<0.25f) {
                float cw=smoothstep(0.5f,1.0f,effCoat)*(1.0f-smoothstep(0.0f,0.25f,surf.coatRough))*0.5f;
                float3 cn=mix(n,surf.coatFrame.n,cw);
                float cl2=dot(cn,cn);
                if (cl2>1.0e-8f) gn=cn*rsqrt(cl2);
            }
            if (!keepGlassNormal) guide.normal=gn;
            if (!surfDepth && glassBumped) keepGlassNormal=true;
            float3 ga=clear ? float3(1) : surf.base;
            if (!clear) {
                if (surf.ao<1.f) ga*=mix(surf.ao,1.f,surf.metallic);
                if (has_fuzz && o.finish.w==0) {
                    float fw=o.fuzz.w;
                    if (has_mat_ext && (hitEb & kExtFuzzWeight)) fw=saturate(mask_apply1(bank,hitExt->fuzz_weight,fw,surf.mask));
                    if (fw>0.f) {
                        float fr=o.surface.x;
                        float3 fc=saturate(o.fuzz.xyz);
                        if (has_mat_ext && (hitEb & kExtFuzzRough)) fr=saturate(mask_apply1(bank,hitExt->fuzz_roughness,fr,surf.mask));
                        if (has_mat_ext && (hitEb & kExtFuzzColor)) fc=saturate(mask_apply3(bank,hitExt->fuzz_color,fc,surf.mask));
                        float ef=fuzz_ltc(max(1.e-5f,saturate(dot(v,n))),clamp(fr,.01f,1.f)).z;
                        ga=mix(ga,fc*surf.ao,saturate(saturate(fw)*ef));
                    }
                }
            }
            if (has_mat_ext && !clear && hitExt && hitExt->weave_warp!=0u && any(surf.swatch>0.f)) ga*=surf.swatch;
            if (!clear && surfDepth>0u && guideChain && !spatial_filter(cam) && !temporal_filter(cam)) ga*=guideTint;
            guide.albedo=ga;
            // Keep the first-interface depth for scatter_air/soften_air/composite_air;
            // path() already applies Air3D extinction on exterior surfDepth > 0 legs.
            if (!surfDepth || !(has_volumetrics && cam.air.x+cam.air.y>0.f))
                guide.depth=(eyeChain || guideChain) ? apparent : (aired+hit.distance);
            guide.rough=clear ? -.5f : surf.rough;
            guide.spectral=guide.spectral || (has_dispersion && glass && o.optic.z>0);
            guide.instance=hit.instance_id;
            guide.metal=surf.metallic;
            if (clear) guide.specular=shell_reflectance(o,saturate(dot(v,n)),normal_R(effIor));
            if (has_thermal && primary && volTr < 1.0f) blend_plume_guide(guide, eyeVol, volTr, -r.direction);
        }
        if (!smoothCover) guideChain=false;
        if (!surfDepth && has_fiber && surf.strand.y!=0 && spatial_filter(cam) && !temporal_filter(cam) && (!has_thermal || volTr>=0.5f))
            guide.normal=fiber_guide_normal(cam,time,r.direction,surf.frame.b);
        if (toon) {
            float band=0.f;
            for (uint j=0;j<uint(cam.limits.y);++j) {
                device const Object &sun=objects[j];
                if (sun.finish.w!=6 || peak(sun.emit.rgb)<=0) continue;
                float3 d=-sun.z.xyz;
                float nl=dot(surf.frame.n,d);
                if (nl>0.f) {
                    float3 org=ray_origin_err(pos,surf.geometric,surf.err);
                    float start=0.f;
                    if (has_fiber && surf.strand.y!=0) {
                        Lobes fiber=finish(surf,o,v,bank);
                        org=light_origin(fiber,pos,d);
                        start=fiber_exit(scene,objects,fiber,org,d,1e5f,time,2u);
                    }
                    band=saturate(peak(visibility(scene,objects,bank,org,d,1e5f,time,start,0u,clear_shadows(cam))));
                    if (hitExt->toon_softness>0) band*=smoothstep(0.f,hitExt->toon_softness,nl);
                }
                break;
            }
            float3 tint=mix(unpack_unorm4x8_to_float(hitExt->toon_shade).rgb,
                            unpack_unorm4x8_to_float(hitExt->toon_lit).rgb,band);
            float3 stamp=weight*print_radiance(surf.base*tint)/max(cam.quality.w,.00001f);
            result.glossy+=stamp; lg_add(lg,0u,stamp);
            break;
        }
        if (!surfDepth && o.finish.w==0 && o.lamp.x>0) {
            float3 plate=o.cone.xyz;
            if (o.maps.x>0) plate*=surf.base/max(o.base.rgb,.00001f);
            float3 stamp=o.lamp.x*print_radiance(plate)/max(cam.quality.w,.00001f);
            result.glossy+=stamp; lg_add(lg,0u,stamp);
            if (o.lamp.x>=1) break;
            weight*=1-o.lamp.x;
        }
