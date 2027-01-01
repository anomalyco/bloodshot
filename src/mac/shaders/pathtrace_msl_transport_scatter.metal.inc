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
            guide.diffuse=(has_mat_ext && has_diffuse_transmission && m.hasKt && m.through>0.f)
                ? mix(m.kd,m.kt,m.through) : m.kd;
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
            } else if (has_diffuse_transmission && m.through>0.f && uniform01(randomKey^0x6b3e19c5u)<m.through) {
                float dtGain=1.f;
                if (has_fuzz && m.fuzzWeight>0.f) {
                    dtGain*=1.f-m.fuzzWeight*m.fuzzLtc.z;
                    m.fuzzWeight=0.f;
                    m.pf=0.f;
                }
                weight*=dtGain/(1-spec);
                m.through=1.f;
                m.ps=0;
                m.pc=0;
            } else {
                m.through=0.f;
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
        float3 kd=probeW>0.f ? probeIndirect(probes,cam,pos,n,m)*probeW : float3(0);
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
                             pixel,hash32(salt+s*2039u),airKey+3,reuse ? (aired+hit.distance) : 0.f,samples,guides,directGroup,
                             (!last && depth<limit) ? (limit-1u-depth) : 0u,16u-min(thinCrossings,16u),&media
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
                last_pdf=0; last_dist=0; shadow_hits=0u;
                BS_PATH_CONTINUE;
            }
            weight*=(1-water)/(1-prob);
        }
        if (cached && m.ps==0) break;

        if (has_local_light) fogPath=fogPath && bs.z<m.ps+m.pc && rough<.25f;
        spread=max(spread,.32f*rough);
        if (filterGlossy>0.f) minAlpha=filter_glossy_alpha(minAlpha,rough,filterGlossy);
        float3 l=scatter(m,v,bs.xyz);
        float3 refN=(has_maps && m.coat>0 && bs.z<m.pc) ? m.coatFrame.n : n;
        if (!is_fiber(m) && (dot(refN,l)<=0 || (m.through==0 && dot(m.facet,l)<=0)) && (m.through==0 || bs.z<m.ps+m.pc)) break;
        Response f=evaluate(m,v,l);
        last_pdf=f.pdf; last_dist=0; shadow_hits=0u;
        if (has_light_tree || has_small_light_pick) {
            if (has_fiber || has_panes || has_glass || has_hetero_medium || has_diffuse_transmission || has_medium) last_lt_pos=origin;
            last_lt_n=light_tree_normal(m);
        }
        if (last_pdf<1e-9f) break;
        if (probeW>0.f) f.diffuse*=1.f-probeW;
        float3 total=f.diffuse+f.gloss;
        if (has_light_scale) last_gloss=f.gloss/max(total,1e-10f);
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
              guide=Guide{float3(0),float3(0),(has_panes && has_volumetrics) ? guide.depth : 0.f,0,guide.spectral,pane_image,0,guide.cover,guide.window,0,float3(0),float3(0)};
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
              last_pdf=0; last_dist=0; shadow_hits=0u;
              mask=1u;
              media=medium_empty();
              inside=-1;
              reflectedPane=false;
              eyeChain=studio_mis && split_glass(cam);
              guideChain=wantGuideChain && (eyeChain || (!spatial_filter(cam) && !temporal_filter(cam)));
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
                guide=Guide{float3(0),float3(0),has_volumetrics ? guide.depth : 0.f,0,guide.spectral,pane_image,0,guide.cover,guide.window,0,float3(0),float3(0)};
            } else if (guideSkip) {
                if (has_panes && spatial_filter(cam)) {
                    result.glossy+=result.diffuse;
                    result.diffuse=0;
                }
                guide=Guide{float3(0),float3(0),(has_panes && has_volumetrics) ? guide.depth : 0.f,0,guide.spectral,pane_image,0,guide.cover,guide.window,0,float3(0),float3(0)};
            }
            if (!(has_split && (has_panes || has_glass)) || splitCount==0) break;
        }
    }
    if (has_split && (has_panes || has_glass) && splitCount>0) {
        result=mainResult;
        glint=mainGlint;
        guide=savedGuide;
    }
    return result;
}
#undef BS_PATH_CONTINUE
