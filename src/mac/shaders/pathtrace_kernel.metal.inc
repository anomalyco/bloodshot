// Monotone inverse Gaussian CDF, truncated at ±2.58 sigma. A vertical
// edge retains every Sobol x stratum (and a horizontal edge every y).
// A polar Gaussian would mix the two dimensions and lose that property.
// Winitzki's inverse-erf approximation, rationalized near the origin.
float2 pixel_filter(float2 u) {
    float2 x=(2*u-1)*.9901f;
    float2 y=-log(1-x*x)/.147f;
    float2 a=2/(pi*.147f)-.0735f*y;
    return .5f+copysign(.35f*sqrt(2*y/(sqrt(a*a+y)+a)),x);
}

// The lip of a cover can sweep over *one* substrate. Looking only at the
// transmitted ID would smear a thin internal reflection across that edge.
bool lens_edge(float4 cover,float hits,float count,float reflected) {
    if (hits<=0) return false;
    return hits<count || reflected>.2f*count ||
           sq(hits)-dot(cover.xyz,cover.xyz)>sq(.02f*hits);
}

// Reserve the full budget for optical edges and tight highlights. A thin
// material seam uses at least twice the ordinary count, up to the same cap.
uint edge_budget(constant Camera &cam,uint list) {
    uint peak=uint(cam.shutter.w);
    return list ? peak : min(peak,max(2*uint(cam.quality.x),(peak+3)/4));
}
// Only refinements share a pixel across lanes. Keep arbitrary budgets:
// the largest power of two dividing the sample count is a safe stride.
uint edge_lanes(uint n) { return min(32u,n&-n); }

// Keep the same pairwise sums for every combination of camera outputs.
inline void reduce_eye(thread EyeSample &eye,thread float &nearest,thread float &transmission,uint lanes) {
    if (!(write_primary || write_volume || write_sky || write_transmittance || write_matte)) return;
    for (ushort step=1;step<lanes;step*=2) {
        if (write_volume) eye.volume+=simd_shuffle_xor(eye.volume,step);
        if (write_sky) eye.sky+=simd_shuffle_xor(eye.sky,step);
        if (write_transmittance) eye.transmittance+=simd_shuffle_xor(eye.transmittance,step);
        if (write_matte) eye.matte+=simd_shuffle_xor(eye.matte,step);
        if (write_primary) {
            nearest=min(nearest,simd_shuffle_xor(nearest,step));
            transmission+=simd_shuffle_xor(transmission,step);
        }
    }
}

inline void lg_zero(thread LightGroups &lg) {
    #pragma unroll
    for (uint k=0;k<kLightGroupCount;++k) lg.g[k]=float3(0);
}
inline void reduce_light_groups(thread LightGroups &lg,uint lanes) {
    if (!write_light_groups) return;
    for (ushort step=1;step<lanes;step*=2) {
        #pragma unroll
        for (uint k=0;k<kLightGroupCount;++k) lg.g[k]+=simd_shuffle_xor(lg.g[k],step);
    }
}

// Exposed Reinhard + sRGB OETF maps HDR radiance into perceptual [0, 1] display space
// so adaptive error thresholds track visible noise instead of raw linear HDR swings.
inline float3 percept_tm(float3 c) {
    float3 x = clamp(finite3(c), 0.f, 65000.f);
    x = x / (1.f + x);
    return select(1.055f * pow(max(x, 0.0031308f), 1.f / 2.4f) - 0.055f, 12.92f * x, x <= 0.0031308f);
}

struct TraceGrid { uint2 start; uint2 origin; uint2 full; };

kernel void trace_paths(Tree tree [[buffer(0)]], TieTable order [[buffer(14)]],
                        device const Vertex *vertices [[buffer(1)]], device const uint *indices [[buffer(2)]],
                        device const Object *objects [[buffer(3)]], constant Camera &cam [[buffer(4)]],
                        device const uint4 *sobol [[buffer(5)]], device const MapBank &bank [[buffer(6)]],
                        Keys keys [[texture(13)]], Fast mask [[texture(14)]],
                        texture2d<half,access::write> dst [[texture(0)]],
                        texture2d<half,access::read_write> geometry [[texture(1)]],
                        texture2d<half,access::write> albedo [[texture(2)]],
                        texture2d<half,access::read> backdrop [[texture(3)]],
                        texture2d<half,access::write> glossy [[texture(4)]],
                        texture2d<half,access::write> front [[texture(5)]],
                        device const uint4 *causticHash [[buffer(10)]],
                        device const Probe *probes [[buffer(11)]],
                        device const float *cdf [[buffer(9)]],Dome env [[texture(6)]],
                        texture2d<float,access::read> samples [[texture(7)]],
                        texture2d<half,access::read> guides [[texture(8)]],
                        texture2d<float,access::read> anchor [[texture(9)]],
                        texture2d<uint,access::write> labels [[texture(10)]],
#if !BS_SURFACE_ONLY
                        ThermalGrid soot [[texture(11)]],ThermalGrid hot [[texture(12)]],
                        ThermalGrid sootDir [[texture(18)]],ThermalGrid majorant [[texture(19)]],ThermalGrid r5Ord [[texture(20)]],
                            texture1d<float,access::sample> r5Lut [[texture(21)]],
                        device const CoalLight *embers [[buffer(12)]],
                        ThermalGrid ao [[texture(22)]], ThermalGrid bo [[texture(23)]],
                        ThermalGrid ac [[texture(24)]], ThermalGrid bc [[texture(25)]],
                        AeLut lut [[texture(26)]], ThermalGrid flux36 [[texture(27)]],
                        constant AetherUni &aether [[buffer(18)]], constant CryoSet &cold [[buffer(19)]],
#elif SPECIALIZE && MOVING && !DEFORMING
                        instance_acceleration_structure staticTree [[buffer(12), function_constant(has_split_tlas)]],
#endif
                        constant TraceExtra &traceExtra [[buffer(13)]], constant float4 &localLight [[buffer(15)]],
                        texture2d<half,access::write> volumeOut [[texture(28)]],
                        texture2d<half,access::write> skyOut [[texture(29)]],
                        texture2d<half,access::write> transmissionOut [[texture(30)]],
                        texture2d<half,access::write> matteOut [[texture(31)]],
                        texture2d<half,access::write> group0Out [[texture(32)]], texture2d<half,access::write> group1Out [[texture(33)]],
                        texture2d<half,access::write> group2Out [[texture(34)]], texture2d<half,access::write> group3Out [[texture(35)]],
                        texture2d<half,access::write> group4Out [[texture(36)]], texture2d<half,access::write> group5Out [[texture(37)]],
                        texture2d<half,access::write> group6Out [[texture(38)]], texture2d<half,access::write> group7Out [[texture(39)]],
#if SPECIALIZE
                        SphereTree sphereTree [[buffer(20), function_constant(has_spheres)]],
                        SphereTable sphereIft [[buffer(21), function_constant(has_spheres)]],
                        device const float4 *sphereData [[buffer(22), function_constant(has_spheres)]],
                        device const SphereCloud *sphereClouds [[buffer(23), function_constant(has_spheres)]],
                        constant SphereHeader &sphereHdr [[buffer(24), function_constant(has_spheres)]],
#endif
                        texture2d<float,access::write> hitDistance [[texture(15)]],
                        texture2d<float,access::write> primary [[texture(16)]],
                        texture2d<half,access::write> specularAlbedo [[texture(17)]],
                        device atomic_uint *queue [[buffer(16)]],device uint2 *pending [[buffer(17)]],
                        device AdaptState *adaptState [[buffer(25)]], device float *adaptErr [[buffer(26)]],
                        device uint *adaptTag [[buffer(27)]], constant AdaptParams &ap [[buffer(28)]],
                        device uchar *adaptAlive [[buffer(29)]],
                        constant uint2 &batch [[buffer(7)]], device AdaptState *prefix [[buffer(30)]],
                        constant TraceGrid &tg [[buffer(8)]], uint2 grid [[thread_position_in_grid]],
                        uint2 dispatchSize [[threads_per_grid]], uint simdLane [[thread_index_in_simdgroup]]) {
    uint2 start=tg.start, origin=tg.origin, full=tg.full;
    bool refine=studio_mis && cam.shutter.w>cam.quality.x;
    bool extraPass=refine && start.y==~0u;
    bool temporal=temporal_filter(cam);
    bool ordered=sample_lanes==4u && !temporal;
    bool adaptWave=has_adaptive && ordered;
    uint count=extraPass ? edge_budget(cam,start.x) : uint(cam.quality.x);
    uint cohortLanes=extraPass ? edge_lanes(count) : sample_lanes;
    uint2 lp=uint2(0);
    uint2 p=start+uint2(grid.x/sample_lanes,grid.y);
    if (adaptWave) {
        if ((ap.outFlags & 128u) != 0u) {
            lp=uint2(grid.x>>2u,grid.y);
            if (lp.x>=ap.tileW || lp.y>=ap.tileH) return;
        } else {
            uint item=grid.x>>2u;
            if (item>=atomic_load_explicit(queue+4u*ap.inQ+3u,memory_order_relaxed)) return;
            lp=pending[ap.inOff+item];
        }
        p=start+lp;
        count=ap.waveEnd;
    } else if (extraPass) {
        uint item=grid.x/cohortLanes;
        if (item>=atomic_load_explicit(queue+4*start.x+3,memory_order_relaxed)) return;
        p=pending[item*2+start.x];
    }
    uint shard=grid.x&(cohortLanes-1u);
    uint2 wp=p-origin;
    if (p.x>=full.x || wp.x>=dst.get_width() || wp.y>=dst.get_height()) return;
    uint phase=uint(cam.temporal.x)*0x9e3779b9u;
    uint seed=hash32(p.y*full.x+p.x+phase);
#if SPECIALIZE
    SphereScene spheres={};
    if (has_spheres) spheres={sphereTree,sphereIft,sphereData,sphereClouds,sphereHdr};
#if MOVING && !DEFORMING && BS_SURFACE_ONLY
    World scene={tree,objects,{vertices,indices,&bank,seed},spheres,{}};
    if (has_split_tlas) scene.staticTree=staticTree;
#else
    World scene={tree,objects,{vertices,indices,&bank,seed},spheres};
#endif
#else
    World scene={tree,objects,{vertices,indices,&bank,seed}};
#endif
    scene.coverage.behindBound=traceExtra.air1.z;
    uint first=temporal ? uint(anchor.read(p).w)-1u : extraPass ? pane_image : ~0u;
    // Keep the temporal primary label out of a SIMD-uniform register across the
    // sample loop. On M5 a whole 32-lane SIMD group can otherwise clobber it
    // and publish another object's label (matching the !temporal guard below).
    thread volatile uint temporalFirst;
    if (temporal) temporalFirst=first;
    bool mixed=false, multiple=false, seen=false;
    uint other=~0u, outside=0, paneImages=0;
    float paneDepth=60000.f;
    float2 size=float2(full.x,full.y);
    EyeSample eyeSum={};
    LightGroups lgSum;
    if (write_light_groups) lg_zero(lgSum);
    float4 a=0, b=0, normal=0, base=0;
    float3 glint=0, fresnel=0;
    float3 sky=is_null_texture(backdrop) ? float3(0) : float3(backdrop.read(p).rgb);
    float4 window=0;
    uint covered=0, shell=0;
    // Choose the budget at the pinhole hit before jitter. Otherwise one
    // random AA sample decides how much weight it gets in a silhouette.
    bool dispersive=false;
    uint extra=0;
    if (temporal) {
        bool vitreous=has_glass && first!=~0u && objects[first].medium.w>1;
        dispersive=has_dispersion && vitreous && objects[first].optic.z>0;
        bool polished=first!=~0u && objects[first].emit.w>.75f && objects[first].base.w<.35f;
        if (!vitreous && !polished && cam.limits.z>0) count=min(count,uint(cam.limits.z));
        extra=uint(cam.shutter.w);
        if (extra>count) {
            int2 end=int2(size)-1;
            for (int k=0;k<4;++k) {
                int step=k<2 ? -1 : 1;
                int2 delta=(k&1) ? int2(step,0) : int2(0,step);
                uint2 q=uint2(clamp(int2(p)+delta,0,end));
                if (uint(anchor.read(q).w)-1u!=first) count=extra;
                // Inside a bevel, the ID may be constant even as the
                // reflection turns through several degrees in a pixel.
                if (polished) {
                    float3 dn=float3(geometry.read(p).xyz)-float3(geometry.read(q).xyz);
                    if (dot(dn,dn)>.008f) count=extra;
                }
            }
        }
        if (dispersive) { count=(count+2)/3; extra=(extra+2)/3; }
    }
    // Resolve thin crescents where a film pixel's cone straddles a star.
    // This changes only the quadrature budget; the TLAS decides every hit.
    uint firstStar=uint(cam.limits.y);
    // A single displaced spherical occulter. Select the budget before
    // jitter, independently of the first triangle hit. A bound never masks
    // or emits a pixel: all primary and shadow rays still query the TLAS.
    bool orbit=!temporal && !ordered && cam.temporal.z>0;
    bool lunarEdge=false;
    if (orbit) {
        Lens pin=lens_at(cam,.5f);
        float3 axis=normalize(film_axis(pin,float2(p)+.5f,size));
        device const Object &world=objects[firstStar];
        float3 centre=mix(world.origin.xyz,world.closeOrigin.xyz,.5f)-pin.eye;
        float radius=cam.temporal.z;
        float height=length(cross(centre,axis))-radius;
        float pixel=2*pin.slope*length(centre)/size.y;
        // Use a survey's measured displacement envelope when available.
        // The original relief studies reach 1.6% of radius after scaling.
        float relief=world.cone.y>0 ? world.cone.y : .017f*radius;
        lunarEdge=abs(height)<relief+3*pixel;
        if (lunarEdge) count=max(count,64u);
        else if (height>0) count=min(count,2u);
    }
    if (has_stars) for (uint j=0;j<uint(cam.limits.y);++j) {
        device const Object &star=objects[j];
        if (star.finish.w!=4) continue;
        if (any(star.cone>0)) firstStar=min(firstStar,j);
        if (!temporal && cam.shutter.w>count) {
            Lens pin=lens_at(cam,.5f);
            float3 axis=normalize(film_axis(pin,float2(p)+.5f,size));
            float3 delta=star.origin.xyz-pin.eye;
            float3 mid=cross(delta,axis);
            float clearance=abs(length(mid)-star.x.x);
            float width=2*pin.slope*length(delta)/size.y;
            // Allocate coverage samples over the entire shutter. A fast
            // banking camera can sweep the disk well beyond the pinhole
            // limb, where the ordinary two sky samples would sparkle.
            float sweep=0;
            if (orbit && cam.closeEye.w>0) {
                for (uint k=0;k<2;++k) {
                    Lens end=lens_at(cam,float(k));
                    float3 d=normalize(film_axis(end,float2(p)+.5f,size));
                    sweep=max(sweep,length(cross(star.origin.xyz-end.eye,d)-mid));
                }
            }
            float reach=orbit ? max(1.68f*width,sweep+width) : width;
            if (clearance<reach)
                count=orbit && !lunarEdge && sweep<width ? min(64u,uint(cam.shutter.w)) : uint(cam.shutter.w);
        }
    }
    float directStar=0;
    float worst=0, second=0, third=0, mean=0, m2=0;
    float3 auxRgb=float3(0);
    Light brightest={float3(0),float3(0)};
    Light runner=brightest;
    bool triplets=false, opaque=false, skyOrEmit=false;
    bool brightestInAux=false, runnerInAux=false;
    uint frame=uint(cam.temporal.x);
    uint4 low=fast_key(mask,p,frame);
    uint4 key=screen_key(keys,p,frame);
    float distanceSum=0, distances=0;
    float nearest=1e30f, transmission=0;
    // Sky pixels need just two intersections but up to 192 plasma
    // evaluations. Distribute those nodes over the otherwise idle lanes.
    // Every ray, quadrature weight and photosphere sample still occurs once.
    uint slices=orbit && count==2 ? max(1u,sample_lanes/2) : 1u;
    uint slice=shard%slices;
#if !BS_SURFACE_ONLY
    AeMaps mx = {ao,bo,ac,bc,lut,flux36,env};
    AeMemo eyeMemo = {};
    bool useMemo = has_thermal && (uint(aether.mode.y) & 64u) == 0u && plume_count(bank) <= 1u && ae_memo_eligible(aether) && count >= ae36Reps && (count % ae36Reps) == 0u
        && (sample_lanes == 1u || ordered) && !temporal && !extraPass && !studio_mis && !orbit
        && !has_stars && !has_panes && !has_dispersion && !has_adaptive && cam.limits.z <= 0.f;
#else
    bool useMemo = false;
#endif
    uint visit0=shard/slices;
    // A viewer batch is a uniform Sobol range. Continue the *unclipped*
    // moments in sampling order; the current display resolve is disposable.
    uint pixel=p.y*full.x+p.x;
    if (batch.y) {
        useMemo=false;
        visit0=batch.x+shard;
        // Fixed surface passes use absolute [start,end) sample IDs and
        // a tile-local prefix. Viewer batches keep their full-frame index.
        if (flat_loop) {
            pixel=grid.y*dispatchSize.x+grid.x;
            count=batch.y;
        } else count=batch.x+uint(cam.quality.x);
        if (batch.x && !shard) {
            AdaptState prev=prefix[pixel];
            a=prev.a; b=prev.b;
            normal=prev.normal; base=prev.base;
            glint=prev.glintW.xyz; worst=prev.glintW.w;
            second=prev.bGloss.w; third=prev.rDiff.w;
            brightest={prev.bDiff.xyz,prev.bGloss.xyz};
            runner={prev.rDiff.xyz,prev.rGloss.xyz};
            distanceSum=prev.aux.w; distances=prev.bDiff.w;
            fresnel=prev.aux.xyz;
            if (has_panes && has_volumetrics && !orbit) paneDepth=prev.rGloss.w; else directStar=prev.rGloss.w;
            first=prev.meta.x; paneImages=prev.meta.y & 65535u;
            mixed=(prev.meta.y & 65536u)!=0;
            triplets=(prev.meta.y & 131072u)!=0;
            multiple=(prev.meta.y & 262144u)!=0;
            other=prev.meta.z; outside=prev.meta.w;
        }
    }
    if (adaptWave) {
        visit0=ap.waveStart+shard;
        if (!shard && (ap.outFlags & 128u) == 0u) {
            AdaptState st=adaptState[lp.y*ap.tileW+lp.x];
            a=st.a; b=st.b;
            if ((ap.outFlags & 8u) != 0u) normal=st.normal;
            if (has_panes && has_volumetrics && (ap.outFlags & 8u) != 0u) paneDepth=st.rGloss.w;
            if ((ap.outFlags & 4u) != 0u) base=st.base;
            auxRgb=st.aux.xyz;
            if ((ap.outFlags & 1u) != 0u) distanceSum=st.aux.w;
            if ((ap.outFlags & 2u) != 0u) glint=st.glintW.xyz;
            worst=st.glintW.w;
            if ((ap.outFlags & 16u) != 0u) {
                brightest={st.bDiff.xyz,st.bGloss.xyz};
                runner={st.rDiff.xyz,st.rGloss.xyz};
            }
            if ((ap.outFlags & 1u) != 0u) distances=st.bDiff.w;
            second=st.bGloss.w; third=st.rDiff.w;
            first=st.meta.x;
            uint fl=st.meta.y;
            paneImages=fl & 0xffffu;
            mixed=(fl & 0x10000u) != 0u;
            brightestInAux=(fl & 0x20000u) != 0u;
            runnerInAux=(fl & 0x40000u) != 0u;
        }
    }
    [[unroll(1)]] for (uint visit=visit0;visit<count;visit+=cohortLanes/slices) {
        uint s=visit;
#if !BS_SURFACE_ONLY
        if (useMemo) {
            // A single lane visits 0,4,... then 1,5,...; ordered quartets already
            // assign one group per lane. Keep s for every Sobol and geometry sample.
            uint k = visit / cohortLanes, n = count / ae36Reps;
            s = shard + cohortLanes*(k/n) + ae36Reps*(k%n);
            if (s < ae36Reps) eyeMemo.valid = false;
        }
#endif
        uint tick=triplets ? s/3u : s;
        uint row0=tick&1023u;
        Net net={sobol[row0*3u],sobol[row0*3u+1u],sobol[row0*3u+2u]};
        float4 random=screen_net(net.a,seed+8u,low,tick);
        if (temporal) random.xy=pixel_filter(random.xy);
        if (orbit) random.xy=.5f+1.19f*(pixel_filter(random.xy)-.5f);
        // Pinhole exposures can give the entire third dimension to time.
        float time=random.z;
        if (cam.sky.w>0 || cam.shutter.x>0) {
            // The low bit of tick is also the leading Sobol Y digit.
            // Pair time with independent high bits instead. These upper
            // triangular xor shifts permute every power-of-two prefix.
            uint index=tick^(tick>>3)^(tick>>4)^(tick>>6);
            time=nested(uint4(index*0xa511e9b3u),seed+817u,tick).x;
        }
        Lens lens=lens_at(cam,time);
        PupilRay shot=through_pupil(lens,cam,traceExtra.pupil,float2(p)+random.xy,size,random.zw);
        float3 offset=shot.offset, dir=shot.dir;
        // If the path meets dispersion, finish the whole wavelength packet,
        // even through an opaque mirror. Form moments of the packet mean:
        // differences between colour bands are not Monte Carlo noise.
        Guide g;
        Light pathLight={float3(0),float3(0)};
        LightGroups sampleLg;
        if (write_light_groups) lg_zero(sampleLg);
        float3 mirrors=0;
        uint lanes=1;
        [[unroll(1)]] for (uint lane=0;lane<(has_dispersion ? lanes : 1u);++lane) {
            g=Guide{float3(0),float3(1),60000.f,-1.f,false,~0u,0,0,float4(0),0,float3(0),float3(0)};
            ray r(lens.eye+offset,dir,0.f,INFINITY);
            if (slice) break;
            float3 mirror=0;
            EyeSample eye={};
            LightGroups laneLg;
            if (write_light_groups) lg_zero(laneLg);
            PrimaryRay eyeRay={};
#if BS_SURFACE_ONLY
            FlatAcc flatAcc={a,b,normal,base,worst,second,third,paneDepth,brightest,runner,first,paneImages,mixed};
            Light l=path(scene,order,vertices,indices,objects,cam,bank,r,net,sobol+3072u,tick,seed,s,lane,key,sky,2*lens.slope/size.y,
                !is_null_texture(backdrop),
                         eye,g,eyeRay,mirror,probes,causticHash,time,p,env,cdf,samples,guides,localLight,traceExtra,
                         sobol,low,size,dot(dir,lens.fwd),shot.flux,count,flatAcc,write_light_groups ? &laneLg : nullptr);
            if (flat_loop) {
                a=flatAcc.a;
                b=flatAcc.b;
                normal=flatAcc.normal;
                base=flatAcc.base;
                worst=flatAcc.worst;
                second=flatAcc.second;
                third=flatAcc.third;
                brightest=flatAcc.brightest; runner=flatAcc.runner;
                first=flatAcc.first;
                paneImages=flatAcc.paneImages;
                if (has_panes && has_volumetrics) paneDepth=flatAcc.paneDepth;
                mixed=flatAcc.mixed;
                break;
            }
#else
            Light l=path(scene,order,vertices,indices,objects,cam,bank,r,net,sobol+3072u,tick,seed,s,lane,key,sky,2*lens.slope/size.y,
                !is_null_texture(backdrop),
                         eye,g,eyeRay,mirror,probes,causticHash,time,p,env,cdf,samples,guides,hot,soot,sootDir,majorant,r5Ord,r5Lut,aether,mx,
                             useMemo ? &eyeMemo : nullptr,embers,localLight,cold,traceExtra,write_light_groups ? &laneLg : nullptr);
#endif
            if (traceExtra.pupil.x>0) {
                l.diffuse*=shot.flux;
                l.glossy*=shot.flux;
                mirror*=shot.flux;
                eye.volume*=shot.flux;
                eye.sky*=shot.flux;
            }
            if (!lane) {
                if (write_volume) eyeSum.volume+=finite3(eye.volume);
                if (write_sky) eyeSum.sky+=finite3(eye.sky);
                if (write_transmittance) eyeSum.transmittance+=finite3(eye.transmittance);
                if (write_matte) eyeSum.matte+=finite3(eye.matte);
            }
            if (write_primary && !lane) {
                nearest=min(nearest,eyeRay.distance);
                transmission+=eyeRay.transmission;
            }
            if (write_light_groups) {
                #pragma unroll
                for (uint k=0;k<kLightGroupCount;++k) {
                    float3 gv=laneLg.g[k];
                    if (traceExtra.pupil.x>0) gv*=shot.flux;
                    sampleLg.g[k]+=finite3(gv);
                }
            }
            pathLight.diffuse+=finite3(l.diffuse);
            pathLight.glossy+=finite3(l.glossy);
            mirrors+=finite3(mirror);
            if (!finite1(g.second)) g.second=0.f;
            if (has_dispersion && temporal && g.spectral) lanes=3;
            if (!ordered && spatial_filter(cam) && !temporal && g.second>0) {
                distanceSum+=g.second; ++distances;
            }
        }
#if BS_SURFACE_ONLY
        if (flat_loop) break;
#endif
        if (has_dispersion && lanes>1u) {
            pathLight.diffuse=finite3(pathLight.diffuse);
            pathLight.glossy=finite3(pathLight.glossy);
            mirrors=finite3(mirrors);
        }
        g.normal=finite3(g.normal);
        g.albedo=finite3(g.albedo);
        if (!finite1(g.depth)) g.depth=60000.f;
        if (!finite1(g.rough)) g.rough=-1.f;
        g.specular=finite3(g.specular);
        if (studio_mis && g.cover && !all((as_type<uint4>(g.window)&0x7fffffffu)<0x7f800000u))
            g.window=float4(0,0,0,60000.f);
        if (write_light_groups) {
            float invL=(has_dispersion && lanes>1u) ? (1.f/float(lanes)) : 1.f;
            #pragma unroll
            for (uint k=0;k<kLightGroupCount;++k) lgSum.g[k]+=finite3(sampleLg.g[k])*invL;
        }
        if (ordered) {
            // Reduce the last full quartet while all peers still participate
            // in the light shuffles. After the loop Metal can return zeros
            // for peer lanes, losing both depth and transmittance.
            if (visit+cohortLanes>=count) {
                reduce_eye(eyeSum,nearest,transmission,cohortLanes);
                reduce_light_groups(lgSum,cohortLanes);
            }
            // Only shard zero publishes. XOR with 0,1,2,3 on that lane sees
            // ascending s. Every peer participates in every shuffle.
            // The first *transmitted* sample sets the surface label.
            // Gate unused convergent shuffles on uniform output predicates so
            // raw renders skip dead register traffic without changing outputs.
            bool needFilter=spatial_filter(cam);
            bool needGlint=needFilter && (split_glass(cam) || key_light(cam));
            bool needAov=needFilter || write_aov;
            bool needGeo=has_filter || has_photons || has_volumetrics || write_aov;
            float4 surface=float4(g.albedo,g.rough);
            float vz=(has_panes && has_volumetrics && g.instance==pane_image && g.depth>=60000.f)
                ? 60000.f : clamp(g.depth*dot(dir,lens.fwd),0.f,65000.f);
            bool inAux=adaptWave && ((visit & ((ap.outFlags & 32u) != 0u ? 8u : 4u)) == 0u);
            #pragma unroll
            for (ushort j=0;j<4;++j) {
                Light item={simd_shuffle_xor(pathLight.diffuse,j),simd_shuffle_xor(pathLight.glossy,j)};
                float3 itemGlint=needGlint ? simd_shuffle_xor(mirrors,j) : float3(0);
                if (needGlint) glint+=itemGlint;
                bool isPane=false;
                if (needAov || needGeo || adaptWave) {
                    uint id=simd_shuffle_xor(g.instance,j);
                    isPane=(has_panes || has_glass || has_alpha) && id==pane_image;
                    if (isPane) ++paneImages;
                    else {
                        if (s+j==paneImages) first=id;
                        mixed=mixed || id!=first;
                    }
                }
                if (needFilter) {
                    float d=simd_shuffle_xor(g.second,j);
                    if (d>0) { distanceSum+=d; ++distances; }
                }
                if (needGeo) {
                    float3 jn=simd_shuffle_xor(g.normal,j);
                    float jz=simd_shuffle_xor(vz,j);
                    if (has_panes && has_volumetrics && isPane) paneDepth=min(paneDepth,jz);
                    else normal+=float4(jn,jz);
                }
                if (needAov) base+=simd_shuffle_xor(surface,j);
                if (adaptWave && !shard && winsorize(cam)) {
                    float intensity=peak(item.diffuse+item.glossy);
                    if (intensity>worst) { runnerInAux=brightestInAux; brightestInAux=inAux; }
                    else if (intensity>second) { runnerInAux=inAux; }
                }
                deposit(cam,item,a,b,worst,second,third,brightest,runner);
                if (adaptWave && !shard && inAux) auxRgb+=item.diffuse+item.glossy+itemGlint;
            }
            continue;
        }
        if (slices>1) {
            g.instance=simd_shuffle(g.instance,ushort(simdLane-slice));
            g.depth=simd_shuffle(g.depth,ushort(simdLane-slice));
        }
        glint+=mirrors/lanes;
        pathLight.diffuse/=lanes;
        pathLight.glossy/=lanes;
        if (studio_mis && g.cover) {
            if (!covered) shell=g.cover;
            ++covered;
            window+=g.window;
        }
        bool image=(has_panes || has_glass || has_alpha) && g.instance==pane_image;
        if (extraPass) {
            // Every lane uses the same earliest transmitted material, even
            // if the first batch contained only Fresnel reflections.
            uint peers=(~0u>>(32u-cohortLanes))<<(simdLane-shard);
            uint visible=ballot32(!image)&peers;
            if (first==pane_image && visible) first=simd_shuffle(g.instance,ushort(ctz(visible)));
        } else if (!temporal && !image && (sample_lanes>1 ? (!slice && !seen) : s==paneImages)) {
            // Keep the first surface label across scalar path samples. On M5 a
            // SIMD group can otherwise publish zero for a uniform nonzero ID.
            if (spatial_filter(cam) || write_aov) {
                thread volatile uint &surfaceID=first;
                surfaceID=g.instance;
            } else first=g.instance;
            seen=true;
        }
        if (image) ++paneImages;
        else if (!(sample_lanes>1 && !temporal && slice) && g.instance!=(temporal ? temporalFirst : first)) {
            if (mixed && other!=g.instance) multiple=true;
            mixed=true;
            other=g.instance;
            ++outside;
        }
        if (temporal && extra>count) {
            uint cohort=((1u<<sample_lanes)-1u)<<(simdLane-shard);
            if (sample_lanes==1 ? mixed : (ballot32(mixed)&cohort)!=0) count=extra;
        }
        if (!s) {
            triplets=!temporal && g.spectral;
            opaque=!g.cover && g.rough>=0;
            skyOrEmit=!g.cover && g.rough<-.99f;
            bool polished=has_adaptive && cam.tuning.z>0 && g.metal>.5f && g.rough<.45f;
            if (!extraPass && !temporal && !polished && (opaque || g.rough<-.99f) && cam.limits.z>0)
                count=min(count,uint(cam.limits.z));
        }
        // Meter direct photosphere *before* adding plasma or stars. Even a
        // fraction of a pixel of radiance can light a stop reflection.
        if (orbit && g.instance<uint(cam.limits.y) && objects[g.instance].finish.w==4)
            directStar+=dot(pathLight.glossy,float3(.6f,.32f,.08f));
        // Interleave volume samples only for fixed budgets. Adaptive and
        // temporal paths may stop at a different point in the sequence.
        if (has_corona) for (uint j=firstStar;j<uint(cam.limits.y);++j) {
            device const Object &star=objects[j];
            if (star.finish.w!=4) continue;
            uint strata=temporal || cam.tuning.z>0 || cam.limits.z>0 ? 1u:count;
            // These two sources bypass path() and join before sample deposit.
            AirSegment starAir={&cam,has_volumetrics ? &traceExtra : nullptr,cam.air.w,uint2(hash32(seed+s),seed),0.f};
            ray eye(lens.eye+offset,dir,0.f,INFINITY);
            if (any(star.cone.xyz>0)) {
                float limit=g.instance==~0u ? eye.max_distance : g.depth;
                float3 corona=finite3(coronal_radiance(star,cam,eye,limit,s%strata,strata,hash32(seed+s),slice,slices,starAir));
                if (traceExtra.pupil.x>0) corona*=shot.flux;
                if (write_volume) eyeSum.volume+=corona;
                if (write_light_groups) lg_add(&lgSum,object_light_group(star),corona);
                pathLight.glossy+=corona;
            }
            if (!slice && star.cone.w>0 && g.instance==~0u) {
                float3 stars=finite3(star.cone.w*stellar_sky(dir,2*lens.slope/size.y,star.finish.y));
                stars*=air_to(starAir,eye,cam.air.w);
                if (traceExtra.pupil.x>0) stars*=shot.flux;
                if (write_sky) eyeSum.sky+=stars;
                if (write_light_groups) lg_add(&lgSum,0u,stars);
                pathLight.glossy+=stars;
            }
        }
        if (has_corona) pathLight.glossy=finite3(pathLight.glossy);
        float3 rgb=pathLight.diffuse+pathLight.glossy;
        deposit(cam,pathLight,a,b,worst,second,third,brightest,runner);
        float vz=clamp(g.depth*dot(dir,lens.fwd),0.f,65000.f);
        if (has_panes && has_volumetrics && image) {
            if (g.depth<60000.f) paneDepth=min(paneDepth,vz);
        } else normal+=float4(g.normal,vz);
        base+=float4(g.albedo,g.rough);
        if (studio_mis && spatial_filter(cam)) fresnel+=g.specular;
        if (has_adaptive) {
            float value=lum(percept_tm((rgb+mirrors/lanes)*cam.quality.w)), delta=value-mean;
            mean+=delta/float(visit+1);
            m2+=delta*(value-mean);
        }
        uint done=visit+1;
        // Curvature is the variance of unit normals over the actual lens
        // samples. When it exceeds the reflection lobe there are few safe
        // neighbours. Never base eligibility on whether we saw a bright hit.
        if (refine && !extraPass && (done==16 || done==count)) {
            float n=float(done-paneImages);
            float rough=base.w/max(1.f,n);
            float sigma=max(.009f,sq(rough));
            float spread2=n*n-dot(normal.xyz,normal.xyz);
            bool curved=n>1 && rough>=0 && rough<.25f && spread2>sq(n*sigma);
            bool rim=lens_edge(window,covered,done,paneImages);
            // A contact reflection subtends less than one tap of the
            // spatial kernel. Use its physical GGX footprint, in world
            // units, to identify it even on a completely flat mirror.
            float footprint=distanceSum*sigma*sqrt(19.f);
            float pitch=2*lens.slope*normal.w/(size.y*max(1.f,n));
            bool contact=!mixed && rough>0 && rough<.25f && distances>0 &&
                         footprint<1.5f*pitch*distances;
            bool steep=curved && !mixed && spread2>sq(3*n*sigma);
            if (mixed || curved || rim || contact) {
                // Re-evaluate the prefix for exact moments and order
                // statistics. Only surfaces without usable neighbours
                // need the longer of the two queues.
                uint list=uint(rim || contact || steep);
                uint slot=atomic_fetch_add_explicit(queue+4*list+3,1u,memory_order_relaxed);
                pending[slot*2+list]=p;
                uint group=32u/edge_lanes(edge_budget(cam,list));
                if (!(slot&(group-1u))) atomic_fetch_add_explicit(queue+4*list,1u,memory_order_relaxed);
                return;
            }
        }
        bool clear=!temporal && has_glass && split_glass(cam) && !triplets && !has_dispersion;
        bool narrow=studio_mis && g.metal>.5f && g.rough<.2f;
        bool edgeOk=temporal || !mixed || (!studio_mis && done>=32u);
        if (has_adaptive && !extraPass && (!narrow || done>=64u) &&
            (opaque || clear || skyOrEmit) && (!temporal || count<extra || extra==0) &&
            cam.tuning.z>0 && edgeOk && done>=uint(cam.limits.w) &&
            (done&3u)==0u && done>=4u && m2<=s*done*sq(cam.tuning.z)) {
            count=done;
            break;
        }
    }
