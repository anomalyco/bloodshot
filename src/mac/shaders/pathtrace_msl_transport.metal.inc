// Mirror visibility_skipped()'s 8-crossing cap for solid transparent_shadows
// dielectrics. Only transparent_shadows solids (and ior==1 null media) enter
// visibility_skipped()'s media stack; clear_shadows-only glass and optical_shell
// do not. Call before updating `media` for `hitId`.
static inline bool shadow_solid_within_cap(device const Object *objects, device const MapBank &bank,
                                           thread const MediumStack &media, int hitId, uchar hitPrio,
                                           float ior, bool entering, thread uint &shadow_hits) {
    (void)bank;
    float otherIor=1.f;
    bool sawTop=false;
    for (int k=media.n-1;k>=0;--k) {
        int mid=media.id[k];
        device const Object &mo=objects[mid];
        bool inShadow=has_transparent_shadows(mo) && mo.lamp.w>0.f;
#if !BS_SURFACE_ONLY
        if (!inShadow && has_null_medium_tlas && mo.finish.w==0 && mo.medium.w==1.f &&
            medium_lookup(bank,mo.label.x)!=nullptr) inShadow=true;
#endif
        if (!inShadow) continue;
        if (!sawTop) {
            sawTop=true;
            uchar mp=(has_mat_ext || has_hetero_medium) ? media.prio[k] : uchar(0);
            if (entering ? (hitPrio<mp) : (mid!=hitId)) return true;
            if (!entering) continue;
        }
        otherIor=mo.medium.w;
        break;
    }
    float shEta=entering ? (otherIor/ior) : (ior/otherIor);
    return abs(shEta-1.f)<1e-4f || ++shadow_hits<=8u;
}
#if BS_SURFACE_ONLY
#define BS_PATH_CONTINUE do { stepAlive=true; } while (false); break
// Surface-only exposures carry no thermal or cold-vapor state, so inlining
// path() lets Metal drop unused guide/argument traffic safely.
inline Light path(World scene,TieTable order,device const Vertex *vertices,
           device const uint *indices, device const Object *objects, constant Camera &cam,
           device const MapBank &bank, ray r, Net net, device const uint4 *bounces, uint tick, uint seed, uint s, uint lane, uint4 key,
               float3 sky, float pitch,
           bool backdrop, thread EyeSample &eye, thread Guide &guide,thread PrimaryRay &eyeRay,thread float3 &glint,
               device const Probe *probes,device const uint4 *causticHash,float time,uint2 pixel,Dome env,device const float *cdf,
           texture2d<float,access::read> samples,texture2d<half,access::read> guides,
           float4 localLight,constant TraceExtra &extra,
           device const uint4 *sobol0,uint4 lowKey,float2 imgSize,float eyeCos,float pupilFlux,uint sEnd,thread FlatAcc &flatAcc,thread LightGroups *lg) {
#else
#define BS_PATH_CONTINUE continue
// Keep the camera moments outside the integrator's live state. Inlining
// this walk into the sample loop can lose individual color channels on
// a whole SIMD group in thermal or cold-vapor exposures.
__attribute__((noinline)) Light path(World scene,TieTable order,device const Vertex *vertices,
           device const uint *indices, device const Object *objects, constant Camera &cam,
           device const MapBank &bank, ray r, Net net, device const uint4 *bounces, uint tick, uint seed, uint s, uint lane, uint4 key,
               float3 sky, float pitch,
           bool backdrop, thread EyeSample &eye, thread Guide &guide,thread PrimaryRay &eyeRay,thread float3 &glint,
               device const Probe *probes,device const uint4 *causticHash,float time,uint2 pixel,Dome env,device const float *cdf,
           texture2d<float,access::read> samples,texture2d<half,access::read> guides,ThermalGrid hot,ThermalGrid soot,ThermalGrid sootDir,
               ThermalGrid majorant,ThermalGrid r5Ord,texture1d<float,access::sample> r5Lut,constant AetherUni &aether,
           AeMaps mx,thread AeMemo *memo,device const CoalLight *embers,float4 localLight,constant CryoSet &cold,constant TraceExtra &extra,thread LightGroups *lg) {
#endif
    const float filterGlossy=has_rough_glass ? extra.fog2.z : 0.f;
    Light result = {float3(0),float3(0)};
    float3 weight=1, diffuse_part=0, last_gloss=0, fireMirror=0;
    float width=0, spread=pitch, minAlpha=0;
    float last_pdf=0, last_dist=0;
    uint shadow_hits=0u;
    float3 last_lt_pos=0, last_lt_n=0;
    PanelRay launch={float3(0),float3(0),0};
    // Visibility follows the optical path, not the number of intersections.
    // Refraction alone must not reveal a camera-flagged softbox.
    uint mask=1u;
    MediumStack media=init_null_media(objects,bank,r.origin,mask,time);
    int inside=medium_top(media);
    // Preserve the continuous, analytically connected front reflection
    // outside the stochastic transmitted-light reconstruction.
    bool protect=split_glass(cam) && spatial_filter(cam);
    bool reflectedPane=false;
    bool eyeChain=studio_mis && split_glass(cam);
    const bool needGuideOut=!flat_loop || write_aov || has_photons || has_volumetrics;
    const bool wantGuideChain=needGuideOut || has_maps || has_pom;
    bool guideChain=wantGuideChain && (eyeChain || (!spatial_filter(cam) && !temporal_filter(cam)));
    bool guideSkip=false;
    bool keepGlassNormal=false;
    float3 guideTint=1.f;
    float apparent=0;
    bool followGloss=false;
    float lambda=0;
    bool receiver=false,caustic=false;
    uint baseLimit=has_bounces ? uint(cam.quality.y) : 1u;
    PaneSplit splits[2]={{float3(0),float3(0),float3(0),0.f,false},{float3(0),float3(0),float3(0),0.f,false}};
    uint splitCount=0;
    Light mainResult={float3(0),float3(0)};
    float3 mainGlint=0;
    Guide savedGuide=guide;
    scene.coverage.key=hash32(seed+s*0x85ebca6bu);
    [[unroll(1)]] for (uint br=0;br<3u;++br) {
        bool primary=br==0;
        if (!primary) {
            if (!(has_split && (has_panes || has_glass)) || br-1>=splitCount) break;
            if (br==1) {
                mainResult=result;
                mainGlint=glint;
                savedGuide=guide;
            }
            PaneSplit sp=splits[br-1];
            r=ray(sp.origin,sp.dir,0.f,INFINITY);
            weight=sp.weight;
            diffuse_part=0;
            last_gloss=float3(1.f);
            fireMirror=0;
            width=sp.walked*pitch;
            spread=pitch;
            minAlpha=0;
            last_pdf=0;
            last_dist=0;
            shadow_hits=0u;
            launch={float3(0),float3(0),0};
            mask=7u;
            media=init_null_media(objects,bank,r.origin,mask,time);
            inside=medium_top(media);
            apparent=sp.walked;
            reflectedPane=false;
            eyeChain=false;
            guideChain=false;
            guideSkip=false;
            keepGlassNormal=false;
            guideTint=1.f;
            followGloss=false;
            lambda=0;
            receiver=false;
            caustic=false;
            result={float3(0),float3(0)}; glint=0;
        }
        uint limit=primary ? baseLimit : min(baseLimit,3u);
        uint thinCrossings=0;
        bool fogPath=primary;
        float fogDist=0.f, fogOp=0.f;
        float airLeft=cam.air.w;
#if !BS_SURFACE_ONLY
        // While a path has only crossed the faces of open-air volumes the eye still looks straight on:
        // `depth==airCrossings`, with `aired` metres of that line behind the ray.
        uint heteroScatters=0, airCrossings=0;
        float aired=0, volTr=1.f; float4 eyeVol=float4(0.f);
#else
        uint airCrossings=0;
        float aired=0, volTr=1.f; float4 eyeVol=float4(0.f);
#endif
        uint bseed=seed+br*0x9e3779b9u;
#if BS_SURFACE_ONLY
    uint depth=0;
    bool laneActive=true;
    Lens staticLens=(flat_loop && !has_motion) ? lens_at(cam,0.f) : Lens{};
    [[unroll(1)]] for (;;) {
      if (!flat_loop || laneActive) {
      bool stepAlive=false;
      do {
#else
    [[unroll(1)]] for (uint depth=0;depth<=limit;++depth) {
#endif
        bool terminal=depth==limit;
        uint surfDepth=depth-airCrossings;
        bool hazy=has_local_light && extra.fog0.x>0.f && primary && !surfDepth;
#if !BS_SURFACE_ONLY
        if (has_hetero_medium) scene.coverage.within=
            inside>=0 && objects[inside].finish.w==0 && medium_lookup(bank,objects[inside].label.x) ? uint(inside)+1u : 0u;
#endif
        uint randomKey=hash32(bseed+s*0x85ebca6bu+depth*0x217cu);
#if !BS_SURFACE_ONLY
        // Inside a non-emissive volume on a continuation bounce, sample the free-flight
        // distance first so first_hit only traverses up to the scatter point.
        Stretch preW={-1.f,float3(0),float3(0),0.f,0.f,float3(0),float3(0),0.f,0.f};
        float3 preWeight=weight;
        float preReach=0.f;
        uint preInst=~0u;
        bool preTried=false, preWalked=false;
        if (has_hetero_medium && !terminal && !hazy && surfDepth>0u &&
            !(has_panes || has_thermal || has_cryo || (has_local_light && localLight.w>0))) {
            int pIdx=inside;
            float pExit=0.f;
            bool useAnalytic=!has_null_medium_tlas && inside<0 && analytic_null_media(bank);
            if (useAnalytic) {
                uint bi=0u; float bs0=0.f, bs1=0.f;
                if (next_null_box_seg(objects,bank,r.origin,r.direction,mask,time,0.f,INFINITY,bi,bs0,bs1) && bs0==0.f) {
                    pIdx=int(bi); pExit=bs1;
                }
            }
            if (pIdx>=0 && objects[pIdx].finish.w==0) {
                device const HeteroMedium *preHm=medium_lookup(bank,objects[pIdx].label.x);
                if (preHm && preHm->emit_color_scale.w<=0.f) {
                    float3 preLo, preLd;
                    hetero_to_local_ray(objects[pIdx],time,r.origin,r.direction,preLo,preLd);
                    preReach=useAnalytic ? pExit : medium_box_exit(*preHm,preLo,preLd);
                    if (preReach>0.f) {
                        float preSim=objects[pIdx].medium.w==1.f
                            ? medium_sim_scale(phase_lobe(*preHm,objects[pIdx],r.direction),heteroScatters) : 1.f;
                        float3 dd=0, dg=0;
                        preW=walk_medium(bank,*preHm,preLo,preLd,preReach,randomKey^0x51a7c3e5u,false,false,false,
                                         diffuse_part,preWeight,dd,dg,r,AirSegment{},preSim);
                        preInst=uint(pIdx);
                        preTried=true;
                        preWalked=preW.stop>0.f;
                    }
                }
            }
        }
        ray qr=r;
        if (preWalked) qr.max_distance=preW.stop;
        PathHit hit=forward_first_hit(scene,objects,order,qr,mask,time);
        if (has_null_medium_tlas) resolve_null_medium_hit(scene,objects,order,vertices,indices,bank,r,mask,time,hit);
        bool preScatter=preWalked && hit.instance_id==~0u;
#else
        PathHit hit=forward_first_hit(scene,objects,order,r,mask,time);
        const bool preScatter=false;
#endif
        // Share only the series ORDER inside a small space/sample
        // stratum. Rotations stay independent per ray. A shadow and a
        // continuation get different streams even when they share a vertex.
        uint stratum=(pixel.x>>2)+65537u*(pixel.y>>2)+uint(cam.temporal.x)*0xdf1e5u;
        uint2 airKey=uint2(randomKey,hash32(stratum+(s>>4)*479u+depth*313u));
        // Extinguish each camera sample before accumulation (including flat
        // refill and temporal history). Split reflections inherit the path
        // up to the interface and restart at surfDepth zero. Later exterior
        // bounces already handle extinction at the hit or environment miss.
        bool eyeAir=has_volumetrics && cam.air.x+cam.air.y>0.f && !surfDepth &&
                    (inside<0 || objects[inside].medium.w==1.f);
        // With active air, open volumes always use TLAS hulls. Pay to the
        // event selected inside the hull, or to its exit on transmission.
        bool deferAir=eyeAir && has_null_medium_tlas && inside>=0 && scene.coverage.within!=0u;
        AirSegment air={&cam,eyeAir ? &extra : nullptr,airLeft,airKey,0.f};
        if (write_primary && primary && !surfDepth) {
            eyeRay.distance=hit.instance_id==~0u ? 1e30f : aired+hit.distance;
            if (!depth) eyeRay.transmission=1.f;
        }
        float4 volHit = float4(0.0f);
        if (has_panes || has_thermal || has_cryo || (has_local_light && localLight.w>0)) {
            bool wasRefl=reflectedPane;
            float3 prevPane=write_light_groups ? (result.glossy+glint) : float3(0);
            pass_panes(scene,objects,order,r,hit,primary ? surfDepth : surfDepth+1,mask,time,net,bseed,s,weight,last_pdf,
                bank,cam,
#if !BS_SURFACE_ONLY
                hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,mx,cold,
#endif
                width,fireMirror,spread,protect ? glint : result.glossy,result.glossy,reflectedPane,inside<0 ? localLight.zw : float2(0),
                primary && !surfDepth ? splits : nullptr,splitCount, (primary && !surfDepth) ? &volHit : nullptr,
#if !BS_SURFACE_ONLY
                memo,
#else
                nullptr,
#endif
                (write_volume && primary && !surfDepth) ? &eye.volume : nullptr,
                write_primary && primary && !surfDepth ? &eyeRay.transmission : nullptr,
                (has_local_light && extra.fog0.x>0.f) ? &extra : nullptr,hazy ? aired : fogDist,fogOp,env,cdf,
                (has_thermal && primary && !surfDepth) ? &volTr : nullptr,
                air,eyeAir ? &air : nullptr,deferAir);
            if (last_pdf==0.f) shadow_hits=0u;
            if (write_light_groups) lg_add(lg,0u,(result.glossy+glint)-prevPane);
            if (!wasRefl && reflectedPane) { last_gloss=float3(1.f); guideChain=false; }
            if (has_panes && primary && !surfDepth && mask!=1u) {
                last_gloss=float3(1.f);
                guideChain=false;
                if (!temporal_filter(cam)) guideSkip=true;
            }
#if !BS_SURFACE_ONLY
            if (has_panes && has_null_medium_tlas) resolve_null_medium_hit(scene,objects,order,vertices,indices,bank,r,mask,time,hit);
#endif
            if (primary && !surfDepth) {
                if (volHit.w > 0.0f && eyeVol.w == 0.0f) eyeVol = float4(volHit.xyz, aired + volHit.w);
                if (hit.instance_id == ~0u) {
                    if (has_thermal && volTr < 1.0f) blend_plume_guide(guide, eyeVol, volTr, -r.direction);
                    else if (volHit.w > 0.0f) { guide.normal = volHit.xyz; guide.depth = aired + volHit.w; }
                }
            }
        } else if (eyeAir && !deferAir) {
            weight*=air_to(air,r,hit.instance_id==~0u ? cam.air.w : hit.distance);
            if (write_primary && primary) eyeRay.transmission=lum(weight);
        }
        if (eyeAir && hit.instance_id!=~0u)
            airLeft=max(0.f,air.reach-max(0.f,hit.distance-air.start));
#if !BS_SURFACE_ONLY
        if (has_hetero_medium && !has_null_medium_tlas && inside<0 && analytic_null_media(bank)) {
            float segEnd=preScatter ? preW.stop : (hit.instance_id==~0u ? INFINITY : hit.distance);
            float curT=0.f;
            uint cap=bank.mediums[1]==1u ? 1u : 16u;
            int action=0;
            bool haveVars=false;
            float4 mVars=float4(0), mBs=float4(0);
            for (uint seg=0u;seg<cap;++seg) {
                uint bInst=0u; float s0=0.f, s1=0.f;
                if (!next_null_box_seg(objects,bank,r.origin,r.direction,mask,time,curT,segEnd,bInst,s0,s1)) break;
                device const HeteroMedium *hm=medium_lookup(bank,objects[bInst].label.x);
                if (hm) {
                    if (!haveVars && !terminal) {
                        uint mSalt=bseed+surfDepth*0x9e3779b9u;
                        uint4 sb=net.b, sc=net.c;
                        if (surfDepth) {
                            uint slot=surfDepth<6u ? surfDepth-1u : (surfDepth-1u)%5u;
                            uint row=surfDepth<6u ? (tick&1023u) : ((tick^(tick>>3)^(tick>>4)^(tick>>6))&1023u);
                            sb=bounces[row*10u+slot*2u]; sc=bounces[row*10u+slot*2u+1u];
                        }
                        mVars=surfDepth ? nested(sb,mSalt,s) : screen_net(sb,mSalt,key,s);
                        mBs=nested(sc,mSalt+4u,s);
                        haveVars=true;
                    }
                    bool reuse=seg==0u && bInst==preInst && s0==0.f &&
                        (preScatter || (preTried && preW.stop<0.f && (s1==preReach || (s1<=preReach && all(preWeight==weight)))));
                    uint wk=seg==0u ? (randomKey^0x51a7c3e5u) : hash32(randomKey^(seg*0x9e3779b9u)^0x51a7c3e5u);
                    action=eval_hetero_segment(scene,objects,bank,cam,extra,env,cdf,hot,cold,bInst,*hm,s0,s1-s0,aired,
                        wk,randomKey,airKey,mVars,mBs,time,filterGlossy,primary,terminal,hazy,surfDepth,
                        reuse,preW,preWeight,AirSegment{},r,mask,weight,diffuse_part,result,eye,eyeRay,fogOp,
                        width,spread,minAlpha,last_gloss,last_pdf,last_dist,fireMirror,last_lt_pos,last_lt_n,
                        guideChain,fogPath,receiver,caustic,heteroScatters,limit,lg);
                    if (action!=0) break;
                }
                curT=s1;
            }
            if (action==1) { shadow_hits=0u; BS_PATH_CONTINUE; }
            if (action==2) break;
        }
#endif
        if (write_transmittance && primary && !surfDepth && mask==1u) eye.transmittance=weight;
        if (hit.instance_id==~0u && !preScatter) {
            veil_miss(extra,objects,cam,env,cdf,r,hazy,terminal,fogPath,inside,mask,aired,fogDist,
                      weight,result,eye,eyeRay,fogOp,lg);
            eval_ray_miss(bank,objects,cam,extra,env,cdf,r,sky,backdrop,terminal,primary,surfDepth,inside,mask,
                          last_pdf,receiver,caustic,airKey,weight,diffuse_part,result,eye,lg);
            break;
        }
        uint salt=bseed+surfDepth*0x9e3779b9u;
        if (!preScatter) {
            if (eyeChain || guideChain) apparent+=hit.distance/(inside<0 ? 1.f : objects[inside].medium.w);
            if (followGloss) {
                guide.second+=hit.distance;
                followGloss=objects[hit.instance_id].finish.w==-6;
            } else if (!studio_mis && surfDepth==1) guide.second=hit.distance;
        }
        uint4 sb=net.b, sc=net.c;
        if (surfDepth && !terminal) {
            uint slot=surfDepth<6u ? surfDepth-1u : (surfDepth-1u)%5u;
            uint row=surfDepth<6u ? (tick&1023u) : ((tick^(tick>>3)^(tick>>4)^(tick>>6))&1023u);
            sb=bounces[row*10u+slot*2u];
            sc=bounces[row*10u+slot*2u+1u];
        }
        float4 vars=terminal ? float4(0) : (surfDepth ? nested(sb,salt,s) : screen_net(sb,salt,key,s));
        float4 bs=terminal ? float4(0) : nested(sc,salt+4u,s);
        if ((has_glass || has_null_medium_tlas) && inside>=0) {
            device const Object &medium=objects[inside];
            float3 sigma_a=medium.medium.rgb, sigma_s=medium.scatter.rgb;
            float length=hit.distance;
#if !BS_SURFACE_ONLY
            device const HeteroMedium *hm=(has_hetero_medium && medium.finish.w==0) ? medium_lookup(bank,medium.label.x) : nullptr;
            if (hm) {
                bool reuse=preScatter || (preTried && preW.stop<0.f && hit.distance<=preReach && all(preWeight==weight));
                int action=eval_hetero_segment(scene,objects,bank,cam,extra,env,cdf,hot,cold,uint(inside),*hm,0.f,hit.distance,aired,
                    randomKey^0x51a7c3e5u,randomKey,airKey,vars,bs,time,filterGlossy,primary,terminal,hazy,surfDepth,
                    reuse,preW,preWeight,deferAir ? air : AirSegment{},r,mask,weight,diffuse_part,result,eye,eyeRay,fogOp,
                    width,spread,minAlpha,last_gloss,last_pdf,last_dist,fireMirror,last_lt_pos,last_lt_n,
                    guideChain,fogPath,receiver,caustic,heteroScatters,limit,lg);
                if (action==1) { shadow_hits=0u; BS_PATH_CONTINUE; }
                if (action==2) break;
            } else
#endif
            if (has_glass && has_medium && (sigma_s.x!=sigma_s.y || sigma_s.y!=sigma_s.z)) {
                float3 sigma_t=sigma_a+sigma_s;
                float3 tr_d=exp(-sigma_t*hit.distance);
                if (!medium.pbr.y) {
                    float3 integral=select(float3(hit.distance),(1-tr_d)/max(sigma_t,1e-6f),sigma_t>1e-6f);
                    add_light_g(result,lg,object_light_group(medium),weight*medium.emit.rgb*integral,diffuse_part);
                }
                if (terminal) {
                    weight*=tr_d;
                } else {
                    float3 w=max(weight,0.f);
                    float wsum=w.x+w.y+w.z;
                    float3 c=wsum>1e-12f ? w/wsum : float3(1.f/3.f);
                    float u_ch=uniform01(randomKey^0x6b2f91d3u);
                    float u_t=clamp(uniform01(randomKey^0x9c4e7a25u),1e-6f,1.f-1e-6f);
                    float st_k=(u_ch<c.x || (c.y<=0 && c.z<=0)) ? sigma_t.x :
                               ((u_ch<c.x+c.y || c.z<=0) ? sigma_t.y : sigma_t.z);
                    float t=st_k>0 ? -log(u_t)/st_k : hit.distance;
                    if (t<hit.distance) {
                        length=t;
                        float3 tr=exp(-sigma_t*t);
                        float pdf=max(dot(c,sigma_t*tr),1e-20f);
                        weight*=(sigma_s*tr)/pdf;
                    } else {
                        weight*=tr_d/max(dot(c,tr_d),1e-20f);
                    }
                }
            } else if (has_glass) {
                // Analog free flights account for out-scattering by survival.
                // Only absorption belongs in the Beer factor on this segment.
                float scatterRate=scatter_rate(medium);
                if (has_medium && !terminal && scatterRate>0) length=min(length,-log(uniform01(randomKey^0x9c4e7a25u))/scatterRate);
                float3 tr=exp(-sigma_a*length);
                float3 integral=select(float3(length),(1-tr)/max(sigma_a,1e-6f),sigma_a>1e-6f);
                if (!medium.pbr.y) add_light_g(result,lg,object_light_group(medium),weight*medium.emit.rgb*integral,diffuse_part);
                weight*=tr;
            }
            if (has_glass && has_medium && length<hit.distance) {
                width+=length*spread;
                spread=max(spread,.35f);
                if (filterGlossy>0.f) minAlpha=filter_glossy_alpha(minAlpha,.35f,filterGlossy);
                mask=7u;
                float3 d=phase_direction(r.direction,medium.detail.z,bs.xy);
                r=ray(r.origin+length*r.direction,d,0.f,INFINITY);
                last_gloss=0;
                last_pdf=0; last_dist=0; shadow_hits=0u;
                guideChain=false; fogPath=false;
                receiver=false; caustic=false;
                BS_PATH_CONTINUE;
            }
            if (has_glass && guideChain && any(sigma_a>0.f)) guideTint*=exp(-sigma_a*hit.distance);
        } else if (surfDepth) weight*=air_transmittance_ext(cam,extra,r.origin,r.direction,hit.distance,airKey);
