// One observation per camera sample, before turning or entering a solid.
// Spectral paths share the segment, as do orbital quadrature slices.
struct EyeSample { float3 volume, sky, transmittance, matte; };
struct Guide {
    float3 normal, albedo;
    float depth, rough;
    bool spectral;
    uint instance;
    float second;
    uint cover;
    float4 window;
    float metal;
    float3 diffuse, specular;
};
// A rough camera reflection contributes radiance, never the material
// or coverage of the transmitted image. ~0u still means a real escape.
constant uint pane_image=~1u;
struct PrimaryRay { float distance, transmission; };
struct Light { float3 diffuse, glossy; };
void add_light(thread Light &sum, float3 power, float3 diffuse_part) {
    sum.diffuse += power*diffuse_part;
    sum.glossy += power*(1-diffuse_part);
}
// Distance haze over the eye's straight line, `gone` metres of it already behind the ray and `ahead`
// to go: taken out of the light still to come, added to what the eye already has.
void veil(constant TraceExtra &extra,device const Object *objects,uint lights,ray r,float gone,float ahead,bool seen,
          thread float3 &weight,thread Light &result,thread EyeSample &eye,thread PrimaryRay &eyeRay,
          float priorDist,thread float &fogOp,bool eyeSeg) {
    float opacity=0.f;
    float3 haze=analytic_fog(extra,objects,lights,r.origin-gone*r.direction,r.direction,gone+ahead,opacity,priorDist,fogOp);
    if (opacity<=0.f) return;
    float3 add=weight*(opacity*haze);
    result.glossy+=add;
    if (write_volume && seen) eye.volume+=add;
    weight*=1.f-opacity;
    fogOp=min(extra.fog1.w,fogOp+(1.f-fogOp)*opacity);
    if (write_primary && eyeSeg) eyeRay.transmission*=1.f-opacity;
    if (write_transmittance && seen) eye.transmittance*=1.f-opacity;
}
// Bit-level checks stay intact under MTLMathModeFast (unlike isfinite()).
bool finite1(float v) { return (as_type<uint>(v)&0x7fffffffu)<0x7f800000u; }
float3 finite3(float3 v) { return all((as_type<uint3>(v)&0x7fffffffu)<0x7f800000u) ? v : float3(0.f); }
float4 moment(float3 c) { return float4(c,dot(c,c)/3); }
// Use exactly the serial comparison order, including ties and the third peak.
void deposit(constant Camera &cam,Light value,thread float4 &a,thread float4 &b,
             thread float &worst,thread float &second,thread float &third,
             thread Light &brightest,thread Light &runner) {
    float intensity=peak(value.diffuse+value.glossy);
    if (winsorize(cam) && intensity>second) {
        third=second;
        if (intensity>worst) {
            second=worst; runner=brightest;
            worst=intensity; brightest=value;
        } else { second=intensity; runner=value; }
    } else if (winsorize(cam)) third=max(third,intensity);
    a+=moment(value.diffuse);
    b+=moment(value.glossy);
}
// Conservative ray-vs-panel test for solid-glass mirror NEE when the host
// proved every visible non-star emitter is a static unit-square XY panel
// (planar_lights). Rejects only rays that cannot hit any emitter, keeping
// the actual first_hit result bit-identical.
inline bool glass_nee_may_hit(device const Object *objects, uint lightCount, float3 start, float3 dir) {
    for (uint li=0; li<lightCount; ++li) {
        device const Object &lp=objects[li];
        float kw=lp.finish.w;
        if (kw==4.f || kw==6.f || kw==8.f || lamp_is_hidden_field(lp)) continue;
        float3 toO=lp.origin.xyz-start;
        float denom=dot(dir,lp.nz.xyz);
        float num=dot(toO,lp.nz.xyz);
        if (abs(denom)<=1e-12f) {
            if (abs(num)<=1e-3f) return true;
            continue;
        }
        float tl=num/denom;
        if (!finite1(tl)) return true;
        if (tl>-1e-3f) {
            float3 rel=dir*tl-toO;
            if (abs(dot(rel,lp.nx.xyz))<=0.502f && abs(dot(rel,lp.ny.xyz))<=0.502f) return true;
        }
    }
    return false;
}
#if BS_SURFACE_ONLY
struct FlatAcc {
    float4 a, b, normal, base;
    float worst, second, third;
    Light brightest, runner;
    uint first, paneImages;
    bool mixed;
};
inline void flat_deposit(constant Camera &cam, Light value, thread const Guide &g,
                         float eyeCos, uint s, thread FlatAcc &acc) {
    value.diffuse=finite3(value.diffuse);
    value.glossy=finite3(value.glossy);
    bool needAov=write_aov;
    bool needGeo=has_photons || has_volumetrics || write_aov;
    if (needAov || needGeo) {
        uint id=g.instance;
        if ((has_panes || has_glass || has_alpha) && id==pane_image) ++acc.paneImages;
        else {
            if (s==acc.paneImages) acc.first=id;
            acc.mixed=acc.mixed || id!=acc.first;
        }
    }
    if (needGeo) {
        float gd=finite1(g.depth) ? g.depth : 60000.f;
        acc.normal+=float4(finite3(g.normal),clamp(gd*eyeCos,0.f,65000.f));
    }
    if (needAov) {
        float gr=finite1(g.rough) ? g.rough : -1.f;
        acc.base+=float4(finite3(g.albedo),gr);
    }
    deposit(cam,value,acc.a,acc.b,acc.worst,acc.second,acc.third,acc.brightest,acc.runner);
}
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
           device const uint4 *sobol0,uint4 lowKey,float2 imgSize,float eyeCos,float pupilFlux,uint sEnd,thread FlatAcc &flatAcc) {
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
           AeMaps mx,thread AeMemo *memo,device const CoalLight *embers,float4 localLight,constant CryoSet &cold,constant TraceExtra &extra) {
#endif
    const float filterGlossy=extra.fog2.z;
    Light result = {float3(0),float3(0)};
    float3 weight=1, diffuse_part=0, last_gloss=0, fireMirror=0;
    float width=0, spread=pitch, minAlpha=0;
    float last_pdf=0, last_dist=0;
    float3 last_lt_pos=0, last_lt_n=0;
    PanelRay launch={float3(0),float3(0),0};
    // Visibility follows the optical path, not the number of intersections.
    // Refraction alone must not reveal a camera-flagged softbox.
    uint mask=1u;
    MediumStack media=medium_empty();
    int inside=-1;
    // Preserve the continuous, analytically connected front reflection
    // outside the stochastic transmitted-light reconstruction.
    bool protect=split_glass(cam) && spatial_filter(cam);
    bool reflectedPane=false;
    bool eyeChain=studio_mis && split_glass(cam);
    bool guideChain=eyeChain || (!spatial_filter(cam) && !temporal_filter(cam));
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
            if (!(has_panes || has_glass) || br-1>=splitCount) break;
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
            launch={float3(0),float3(0),0};
            mask=7u;
            media=medium_empty();
            inside=-1;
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
#if !BS_SURFACE_ONLY
        // While a path has only crossed the faces of open-air volumes the eye still looks straight on:
        // `depth==airCrossings`, with `aired` metres of that line behind the ray.
        uint heteroScatters=0, airCrossings=0;
        float aired=0;
#else
        const uint airCrossings=0;
        const float aired=0;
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
        bool hazy=has_local_light && extra.fog0.x>0.f && primary && depth==airCrossings;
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
        bool preTried=false, preWalked=false;
        if (has_hetero_medium && has_glass && inside>=0 && !terminal && !hazy && depth>airCrossings &&
            !(has_panes || has_thermal || has_cryo || (has_local_light && localLight.w>0)) &&
            objects[inside].finish.w==0) {
            device const HeteroMedium *preHm=medium_lookup(bank,objects[inside].label.x);
            if (preHm && preHm->emit_color_scale.w<=0.f) {
                float3 preLo, preLd;
                hetero_to_local_ray(objects[inside],time,r.origin,r.direction,preLo,preLd);
                preReach=medium_box_exit(*preHm,preLo,preLd);
                if (preReach>0.f) {
                    float preSim=objects[inside].medium.w==1.f
                        ? medium_sim_scale(phase_lobe(*preHm,objects[inside],r.direction),heteroScatters) : 1.f;
                    float3 dd=0, dg=0;
                    preW=walk_medium(bank,*preHm,preLo,preLd,preReach,randomKey^0x51a7c3e5u,false,false,false,
                                     diffuse_part,preWeight,dd,dg,preSim);
                    preTried=true;
                    preWalked=preW.stop>0.f;
                }
            }
        }
        ray qr=r;
        if (preWalked) qr.max_distance=preW.stop;
        PathHit hit=first_hit(scene,objects,order,qr,mask,time);
        bool preScatter=preWalked && hit.instance_id==~0u;
#else
        PathHit hit=first_hit(scene,objects,order,r,mask,time);
        const bool preScatter=false;
#endif
        // Share only the series ORDER inside a small space/sample
        // stratum. Rotations stay independent per ray. A shadow and a
        // continuation get different streams even when they share a vertex.
        uint stratum=(pixel.x>>2)+65537u*(pixel.y>>2)+uint(cam.temporal.x)*0xdf1e5u;
        uint2 airKey=uint2(randomKey,hash32(stratum+(s>>4)*479u+depth*313u));
        // Save the first interface before pane traversal or a steam guide can replace it.
        if (write_primary && primary && !depth) {
            eyeRay.distance=hit.instance_id==~0u ? 1e30f : hit.distance;
            eyeRay.transmission=transmittance(cam,r.origin,r.direction,eyeRay.distance,airKey);
        }
        float4 volHit = float4(0.0f);
        if (has_panes || has_thermal || has_cryo || (has_local_light && localLight.w>0)) {
            bool wasRefl=reflectedPane;
            pass_panes(scene,objects,order,r,hit,primary ? depth : depth+1,mask,time,net,bseed,s,weight,last_pdf,
                bank,cam,
#if !BS_SURFACE_ONLY
                hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,mx,cold,
#endif
                width,fireMirror,spread,protect ? glint : result.glossy,result.glossy,reflectedPane,inside<0 ? localLight.zw : float2(0),
                primary && !depth ? splits : nullptr,splitCount, (primary && !depth) ? &volHit : nullptr,
#if !BS_SURFACE_ONLY
                memo,
#else
                nullptr,
#endif
                (write_volume && primary && !depth) ? &eye.volume : nullptr,
                write_primary && primary && !depth ? &eyeRay.transmission : nullptr,
                (has_local_light && extra.fog0.x>0.f) ? &extra : nullptr,hazy ? aired : fogDist,fogOp);
            if (!wasRefl && reflectedPane) { last_gloss=float3(1.f); guideChain=false; }
            if (primary && !depth && volHit.w > 0.0f && hit.instance_id == ~0u) {
                guide.normal = volHit.xyz;
                guide.depth = volHit.w;
            }
        }
        if (write_transmittance && primary && !depth && mask==1u) eye.transmittance=weight;
        if (hit.instance_id==~0u && !preScatter) {
            float3 flux=terminal ? env_miss(env,cdf,cam,r.direction,last_pdf) : (!depth && primary && backdrop) ? sky
                : sky_radiance(cam,r.direction)+env_miss(env,cdf,cam,r.direction,last_pdf);
            if (has_lights) {
                bool skipC=!studio_mis && has_photons && cam.reuse.z>0 && receiver && caustic;
                flux+=use_light_tree(bank) ? distant_disk_tree(bank,objects,r.direction,last_pdf,uint(cam.tuning.w),skipC)
                                           : distant_disk(objects,uint(cam.limits.y),r.direction,last_pdf,uint(cam.tuning.w),skipC);
            }
            if (depth && inside<0) flux*=transmittance(cam,r.origin,r.direction,cam.air.w,airKey);
            if (write_sky && primary && !depth && mask==1u) eye.sky=weight*flux;
            add_light(result,weight*flux,diffuse_part);
            break;
        }
        uint salt=bseed+depth*0x9e3779b9u;
        if (!preScatter) {
            if (eyeChain || guideChain) apparent+=hit.distance/(inside<0 ? 1.f : objects[inside].medium.w);
            if (followGloss) {
                guide.second+=hit.distance;
                followGloss=objects[hit.instance_id].finish.w==-6;
            } else if (!studio_mis && depth==1) guide.second=hit.distance;
        }
        uint4 sb=net.b, sc=net.c;
        if (depth && !terminal) {
            uint slot=depth<6u ? depth-1u : (depth-1u)%5u;
            uint row=depth<6u ? (tick&1023u) : ((tick^(tick>>3)^(tick>>4)^(tick>>6))&1023u);
            sb=bounces[row*10u+slot*2u];
            sc=bounces[row*10u+slot*2u+1u];
        }
        float4 vars=terminal ? float4(0) : (depth ? nested(sb,salt,s) : screen_net(sb,salt,key,s));
        float4 bs=terminal ? float4(0) : nested(sc,salt+4u,s);
        if (has_glass && inside>=0) {
            device const Object &medium=objects[inside];
            float3 sigma_a=medium.medium.rgb, sigma_s=medium.scatter.rgb;
            float length=hit.distance;
#if !BS_SURFACE_ONLY
            device const HeteroMedium *hm=(has_hetero_medium && medium.finish.w==0) ? medium_lookup(bank,medium.label.x) : nullptr;
            if (hm) {
                PhaseLobe baseLobe=phase_lobe(*hm,medium,r.direction);
                PhaseLobe lobe=baseLobe;
                bool lit=(hm->meta.w&kMediumLit)!=0u && !studio_mis && !probe_grid(cam);
                bool gather=lit && !terminal && primary && depth==airCrossings;
                bool canSim=!gather && medium.medium.w==1.f && hm->emit_color_scale.w<=0.f;
                float simScale=canSim ? medium_sim_scale(baseLobe,heteroScatters) : 1.f;
                if (simScale<1.f) { lobe.g=0.f; lobe.back=0.f; lobe.share=0.f; }
                Stretch w;
                if (preScatter || (preTried && preW.stop<0.f && hit.distance<=preReach && all(preWeight==weight))) {
                    w=preW; weight=preWeight;
                } else {
                    float3 lo, ld;
                    hetero_to_local_ray(medium,time,r.origin,r.direction,lo,ld);
                    w=walk_medium(bank,*hm,lo,ld,hit.distance,randomKey^0x51a7c3e5u,gather,terminal,hazy,
                                  diffuse_part,weight,result.diffuse,result.glossy,simScale);
                }
                float front=0;
                if (hazy && w.heft>0.f) {
                    // Dark smoke hides the haze behind it, never the haze in front.
                    float3 haze=analytic_fog(extra,objects,uint(cam.limits.y),r.origin-aired*r.direction,r.direction,aired+w.mid/w.heft,front);
                    float3 add=w.lost*(front*haze);
                    result.glossy+=add;
                    if (write_volume && mask==1u) eye.volume+=add;
                    add_light(result,w.glow*(1.f-front),diffuse_part);
                }
                if (w.sum>0.f) {
                    front=0;
                    if (hazy) analytic_fog(extra,objects,uint(cam.limits.y),r.origin-aired*r.direction,r.direction,aired+w.at,front);
                    add_light(result,(1.f-front)*w.sum*w.part*medium_direct(scene,objects,bank,cam,env,cdf,r.origin+w.at*r.direction,
                        lobe,vars.xyz,time,airKey,hot,cold,1.f,8.f),diffuse_part);
                }
                if (w.stop>=0.f) {
                    if (hazy) veil(extra,objects,uint(cam.limits.y),r,aired,w.stop,mask==1u,weight,result,eye,eyeRay,0.f,fogOp,true);
                    width+=w.stop*spread;
                    spread=max(spread,.35f);
                    if (filterGlossy>0.f) minAlpha=filter_glossy_alpha(minAlpha,.35f,filterGlossy);
                    mask=7u;
                    float3 p=r.origin+w.stop*r.direction, d=phase_sample(lobe,bs.xyz);
                    // Match NEE transmittance to the outgoing bounce's scatter scale so MIS stays
                    // energy-conserving across the transition into the similarity regime.
                    uint nextScatters=heteroScatters<hm->meta.z ? heteroScatters+1u : heteroScatters;
                    float outSim=canSim ? medium_sim_scale(baseLobe,nextScatters) : 1.f;
                    if (lit && !gather) add_light(result,weight*medium_direct(scene,objects,bank,cam,env,cdf,p,lobe,vars.xyz,time,airKey,hot,cold,outSim),diffuse_part);
                    r=ray(p,d,0.f,INFINITY);
                    last_gloss=0;
                    last_pdf=lit && !lobe.sealed ? phase_value(lobe,d) : 0.f; last_dist=0;
                    // Fire and cold jets are not sampled above, so the bounce still has to bring their light.
                    if (last_pdf>0.f) fireMirror=1;
                    if (has_light_tree) { last_lt_pos=p; last_lt_n=0; }
                    guideChain=false; fogPath=false;
                    receiver=false; caustic=false;
                    if (heteroScatters<hm->meta.z) { ++heteroScatters; ++limit; }
                    if (lit) {
                        // Deep bounces recycle Sobol dimensions. Draw a fresh roulette
                        // variate so the survival tests stay independent along the walk.
                        bool deep=heteroScatters>=8u;
                        float keep=min(1.f,(deep ? 1.f : 4.f)*peak(weight));
                        if ((deep ? uniform01(randomKey^0xbe5466cfu) : bs.w)>=keep) break;
                        weight/=keep;
                    }
                    BS_PATH_CONTINUE;
                }
            } else
#endif
            if (has_medium && (sigma_s.x!=sigma_s.y || sigma_s.y!=sigma_s.z)) {
                float3 sigma_t=sigma_a+sigma_s;
                float3 tr_d=exp(-sigma_t*hit.distance);
                if (!medium.pbr.y) {
                    float3 integral=select(float3(hit.distance),(1-tr_d)/max(sigma_t,1e-6f),sigma_t>1e-6f);
                    add_light(result,weight*medium.emit.rgb*integral,diffuse_part);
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
            } else {
                // Analog free flights account for out-scattering by survival.
                // Only absorption belongs in the Beer factor on this segment.
                float scatterRate=scatter_rate(medium);
                if (has_medium && !terminal && scatterRate>0) length=min(length,-log(uniform01(randomKey^0x9c4e7a25u))/scatterRate);
                float3 tr=exp(-sigma_a*length);
                float3 integral=select(float3(length),(1-tr)/max(sigma_a,1e-6f),sigma_a>1e-6f);
                if (!medium.pbr.y) add_light(result,weight*medium.emit.rgb*integral,diffuse_part);
                weight*=tr;
            }
            if (has_medium && length<hit.distance) {
                width+=length*spread;
                spread=max(spread,.35f);
                if (filterGlossy>0.f) minAlpha=filter_glossy_alpha(minAlpha,.35f,filterGlossy);
                mask=7u;
                float3 d=phase_direction(r.direction,medium.detail.z,bs.xy);
                r=ray(r.origin+length*r.direction,d,0.f,INFINITY);
                last_gloss=0;
                last_pdf=0; last_dist=0;
                guideChain=false; fogPath=false;
                receiver=false; caustic=false;
                BS_PATH_CONTINUE;
            }
            if (guideChain && any(sigma_a>0.f)) guideTint*=exp(-sigma_a*hit.distance);
        } else if (depth) weight*=transmittance(cam,r.origin,r.direction,hit.distance,airKey);
        device const Object &o=objects[hit.instance_id];
        float3 pos=r.origin+hit.distance*r.direction;
#if SPECIALIZE
        bool sphereHit=has_spheres && sphere_is_hit(scene.spheres,hit.instance_id);
        float3 sphereOutN=float3(0.f,1.f,0.f);
        if (sphereHit) sphereOutN=sphere_hit_frame(scene.spheres,hit.primitive_id,time,-r.direction,pos);
#else
        const bool sphereHit=false;
#endif
        if (!depth) guide.instance=hit.instance_id;
        if (write_matte && has_mat_ext && primary && !depth && mask==1u && o.finish.w==0) {
            device const MatExt *me=mat_ext_lookup(bank,o.label.x);
            if (me && me->matte_group>0u) {
                uint mg=me->matte_group;
                eye.matte=float3(mg==1u ? 1.f : 0.f, mg==2u ? 1.f : 0.f, mg==3u ? 1.f : 0.f);
            }
        }
        if (has_holdout && primary && !depth && mask==1u && is_holdout(o)) {
            // Retain the depth and identity of the first solid for air, IDs
            // and filtering; only the supplied plate shows through the matte.
            guide.depth=hit.distance;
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
                    Footprint foot=camera_footprint(lens_at(cam,time),r.direction,hit.distance*pitch);
                    MapUV q=map_uv(f.a,f.b,f.c,object_basis(o,time),uv,o.maps.w,r.direction,foot);
                    ink*=image_map(bank,o.maps.x,q,true);
                }
                backing+=o.lamp.x*print_radiance(ink)/max(cam.quality.w,.00001f);
            }
            result.glossy+=weight*backing;
            break;
        }
#if !BS_SURFACE_ONLY
        // Boundaryless, index-matched open-air Vol3D (ior == 1.0): cross straight through
        // with no Fresnel reflection/refraction, no split_glass, no guide overwrite, and
        // no consumed bounce budget.
        if (has_hetero_medium && !sphereHit && o.finish.w==0 && o.medium.w==1.f) {
            device const MatExt *vExt=mat_ext_lookup(bank,o.label.x);
            if (vExt && vExt->medium_id>0u) {
                if (!depth) guide.instance=~0u;
                Facet vf=surface_facet(o,vertices+o.span.x,indices+o.span.z+3*hit.primitive_id,
                                       hit.triangle_barycentric_coord,time);
                bool vEnter=dot(vf.n,-r.direction)>=0.f;
                float3 vGeo=dot(vf.geometric,-r.direction)<0.f ? -vf.geometric : vf.geometric;
                float3 vPos=triangle_hit_pos(o,vertices+o.span.x,indices+o.span.z+3*hit.primitive_id,
                                             hit.triangle_barycentric_coord,time);
                width+=spread*hit.distance;
                if (last_pdf>0.f) last_dist+=hit.distance;
                if (vEnter) medium_push(media,int(hit.instance_id),uchar(vExt->dielectric_priority&0xffu));
                else medium_remove(media,int(hit.instance_id));
                inside=medium_top(media);
                if (thinCrossings<16u) { ++thinCrossings; ++limit; }
                ++airCrossings; aired+=hit.distance;
                r=ray(ray_origin(vPos,-vGeo),r.direction,0.f,INFINITY);
                BS_PATH_CONTINUE;
            }
        }
#endif
        // The haze runs from the lens across open-air volumes, then continues across exterior glass/mirror legs.
        if (hazy) {
            veil(extra,objects,uint(cam.limits.y),r,aired,hit.distance,mask==1u,weight,result,eye,eyeRay,0.f,fogOp,true);
            fogDist=aired+hit.distance;
        } else if (has_local_light && extra.fog0.x>0.f && !terminal && fogPath && inside<0) {
            veil(extra,objects,uint(cam.limits.y),r,0.f,hit.distance,false,weight,result,eye,eyeRay,fogDist,fogOp,false);
            fogDist+=hit.distance;
        }
        bool screen=screen_hit(o);
        // A terminal query only completes the last direct estimate. It
        // can see a sampled screen via MIS, but cannot buy another glass
        // reflection or an unregistered emissive surface past the budget.
        if (terminal && screen && !(studio_mis && last_pdf>0 && o.ny.w>0)) break;
        if (o.finish.w>0 || screen || (!terminal && o.medium.w<=1 && !o.pbr.y && any(o.emit.rgb>0))) {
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
                if (!depth && primary) flux*=o.base.x;
                float coronaT=photosphere_T(o,cam,r.origin,r.direction,hit.distance,airKey+4);
                if (write_transmittance && primary && !depth) eye.transmittance*=coronaT;
                flux*=coronaT;
            } else {
                if (last_pdf>0 && studio_mis && (screen || o.finish.w>0))
                    balance=mis(last_pdf,projected_pdf(o,launch));
                else if (last_pdf>0 && o.finish.w>0) {
                    float d2=sq(hit.distance+last_dist);
                    float lp=use_light_tree(bank)
                        ? light_pdf_with_pmf(o,pos,r.direction,d2,light_tree_pmf(bank,last_lt_pos,last_lt_n,hit.instance_id))
                        : light_pdf(o,pos,r.direction,d2);
                    balance=mis(last_pdf,lp);
                }
                flux=screen ? screen_flux(o,hit,vertices,indices,bank,r.direction,width+spread*hit.distance,time) :
                              emitted(o,pos,-r.direction,bank,spread);
            }
            float ss=lamp_specular_scale(o);
            float ds=lamp_diffuse_scale(o);
            float3 dp=diffuse_part;
            if (ss<1.f || ds<1.f) {
                flux*=mix(float3(ds),float3(ss),last_gloss);
                if (depth==1u && primary) dp=(diffuse_part*ds)/max(diffuse_part*ds+(1.f-diffuse_part)*ss,1e-10f);
            }
            add_light(result,weight*flux*balance,dp);
            if (!depth) guide.depth=hit.distance;
            break;
        }
        if (terminal) break;
        // Primary rays use the two camera neighbours. Once a path turns,
        // propagate the cone across every segment, broadening only when
        // scattering actually selects a rough lobe.
        float3 v=-r.direction;
        width+=spread*hit.distance;
        Lens footLens=(!depth || guideChain) ? lens_at(cam,time) : Lens{};
        Footprint foot=(!depth || (guideChain && dot(r.direction,footLens.fwd)>0.5f)) ?
            camera_footprint(footLens,r.direction,depth ? width : hit.distance*pitch) :
            cone_footprint(r.direction,width);
        bool allowPom=depth<2 || guideChain;
        // The first two bounces never play roulette, so its number is free to pick a thread there.
        float yarn=depth<2u ? bs.w : uniform01(randomKey^0x2f6e2b1du);
#if SPECIALIZE
        Surface surf=sphereHit ? sphere_surface(o,sphereOutN,v,width,sphere_tint(scene.spheres,hit.primitive_id)) :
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
        bool subject=!depth || (eyeChain && o.finish.w!=-6);
        if (o.pbr.y>0 || (has_thermal && o.closeX.w==4)) {
            // A visible emissive texel is deterministic, even when the
            // illumination of the supporting surface is very noisy.
            if (subject && studio_mis && protect) glint+=weight*surf.emission;
            else add_light(result,weight*surf.emission,diffuse_part);
        }
        device const MatExt *hitExt=(has_mat_ext && o.finish.w==0) ? mat_ext_lookup(bank,o.label.x) : nullptr;
        uint hitEb=(has_mat_ext && hitExt) ? hitExt->present_bits : 0u;
        uchar hitPrio=(has_mat_ext && hitExt) ? uchar(hitExt->dielectric_priority&0xffu) : uchar(0);
        bool solid=has_glass && obj_is_dielectric(o,hitPrio);
        if (solid && o.media.w==0.f && medium_false_boundary(media,int(hit.instance_id),hitPrio,surf.entering)) {
            if (surf.entering) medium_push(media,int(hit.instance_id),hitPrio);
            else medium_remove(media,int(hit.instance_id));
            inside=medium_top(media);
            if (last_pdf>0.f) last_dist+=hit.distance;
            if (thinCrossings<16u) { ++thinCrossings; ++limit; }
            r=ray(ray_origin(pos,-surf.geometric),r.direction,0.f,INFINITY);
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
            depth<2u && !solid && (!has_fiber || surf.strand.y==0.f)) {
            float aoStr=hitExt->ao.w, aoRad=hitExt->weather_params.x;
            uint aoRays=depth==0u ? 2u : 1u;
            float3 aoOrg=ray_origin(pos,surf.geometric);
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
        bool writeGuide=subject || (guideChain && !smoothCover);
        // Skip writing hard opaque guide discontinuities for faint stochastic alpha_map
        // hits (alpha_cutoff == 0, alpha < 0.35, e.g. steam/mist cards) so OIDN aux=clean
        // averages only the clean background behind them; foliage at alpha >= 0.35 is untouched.
        if (has_alpha && primary && !depth && !sphereHit && !spatial_filter(cam) && !temporal_filter(cam) &&
            o.optic.w==0.f && alpha_binding(o)!=0u) {
            device const uint *atri=indices+o.span.z+3*hit.primitive_id;
            device const Vertex *amesh=vertices+o.span.x;
            float2 auv=amesh[atri[0]].uv+(amesh[atri[1]].uv-amesh[atri[0]].uv)*hit.triangle_barycentric_coord.x+
                       (amesh[atri[2]].uv-amesh[atri[0]].uv)*hit.triangle_barycentric_coord.y;
            MapUV ast={image_uv(auv,o.maps.w),float2(0),float2(0)};
            if (saturate(image_map(bank,float(alpha_binding(o)),ast,false).r)<0.35f) {
                guideSkip=true;
                guideChain=false;
                writeGuide=false;
            }
        }
        if (writeGuide) {
            // The refracted path owns the substrate. Keep the covering
            // interface as a separate sample-budget decision.
            if (!depth && clear) {
                guide.cover=o.label.x+1;
                if (studio_mis) guide.window=float4(n,hit.distance);
            }
            float3 gn=n;
            // Blend guide normal softly toward the smooth clearcoat normal so OIDN preserves sharp
            // coat reflections instead of blurring across underlying matte base bump.
            float effCoat=surface_coat(surf,o);
            if (!clear && has_coat && o.finish.w==0 && effCoat>0.5f && surf.coatRough<0.25f) {
                float cw=smoothstep(0.5f,1.0f,effCoat)*(1.0f-smoothstep(0.0f,0.25f,surf.coatRough))*0.5f;
                float3 cn=mix(n,surf.coatFrame.n,cw);
                float cl2=dot(cn,cn);
                if (cl2>1.0e-8f) gn=cn*rsqrt(cl2);
            }
            if (!keepGlassNormal) guide.normal=gn;
            if (!depth && glassBumped) keepGlassNormal=true;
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
                        ga=mix(ga,fc,saturate(saturate(fw)*ef));
                    }
                }
            }
            if (has_mat_ext && !clear && hitExt && hitExt->weave_warp!=0u && any(surf.swatch>0.f)) ga*=surf.swatch;
            if (!clear && depth>0u && guideChain && !spatial_filter(cam) && !temporal_filter(cam)) ga*=guideTint;
            guide.albedo=ga;
            guide.depth=(eyeChain || guideChain) ? apparent : hit.distance;
            guide.rough=clear ? -.5f : surf.rough;
            guide.spectral=guide.spectral || (has_dispersion && glass && o.optic.z>0);
            guide.instance=hit.instance_id;
            guide.metal=surf.metallic;
            if (clear) guide.specular=shell_reflectance(o,saturate(dot(v,n)),normal_R(effIor));
        }
        if (!smoothCover) guideChain=false;
        // First-hit radial normals decorrelate across a subpixel cylinder.
        // For spatial reconstruction carry its screen-space line instead.
        // Double the angle so opposite sweeps agree; crossing locks cancel.
        // z=-2 distinguishes this guide from any unit surface normal.
        if (!depth && has_fiber && surf.strand.y!=0 && spatial_filter(cam) && !temporal_filter(cam)) {
            Lens lens=lens_at(cam,time);
            float3 t=surf.frame.b;
            t-=r.direction*(dot(t,lens.fwd)/max(.001f,dot(r.direction,lens.fwd)));
            float2 a=float2(dot(t,lens.right),-dot(t,lens.up));
            guide.normal=float3(float2(a.x*a.x-a.y*a.y,2*a.x*a.y)/max(.01f,dot(a,a)),-2.f);
        }
        if (!depth && o.finish.w==0 && o.lamp.x>0) {
            float3 plate=o.cone.xyz;
            if (o.maps.x>0) plate*=surf.base/max(o.base.rgb,.00001f);
            result.glossy+=o.lamp.x*print_radiance(plate)/max(cam.quality.w,.00001f);
            if (o.lamp.x>=1) break;
            weight*=1-o.lamp.x;
        }
