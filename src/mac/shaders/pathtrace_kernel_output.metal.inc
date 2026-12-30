    if (adaptWave && (ap.outFlags & 64u) == 0u) {
        if (!shard) {
            uint idx=lp.y*ap.tileW+lp.x;
            bool needFilter=(ap.outFlags & 1u) != 0u;
            bool needGlint=(ap.outFlags & 2u) != 0u;
            bool needAov=(ap.outFlags & 4u) != 0u;
            bool needGeo=(ap.outFlags & 8u) != 0u;
            AdaptState st;
            st.a=a; st.b=b;
            st.normal=needGeo ? normal : float4(0);
            st.base=needAov ? base : float4(0);
            st.aux=float4(auxRgb,needFilter ? distanceSum : 0.f);
            st.glintW=float4(needGlint ? glint : float3(0),worst);
            st.bDiff=float4(winsorize(cam) ? brightest.diffuse : float3(0),needFilter ? distances : 0.f);
            st.bGloss=float4(winsorize(cam) ? brightest.glossy : float3(0),second);
            st.rDiff=float4(winsorize(cam) ? runner.diffuse : float3(0),third);
            st.rGloss=float4(winsorize(cam) ? runner.glossy : float3(0),
                            (has_panes && has_volumetrics && needGeo) ? paneDepth : 60000.f);
            uint fl=(paneImages & 0xffffu) | (mixed ? 0x10000u : 0u) |
                    (brightestInAux ? 0x20000u : 0u) | (runnerInAux ? 0x40000u : 0u);
            uint2 lbl=first==~0u ? uint2(~0u) : objects[first].label.xy;
            st.meta=uint4(first,fl,lbl.x,lbl.y);
            adaptState[idx]=st;
            // Estimate error on the un-winsorized half-buffer so rare caustic or
            // specular hits are not hidden at low sample counts; percept_tm still
            // bounds extreme outliers to [0, 1], and the published output keeps
            // its own winsorization knee.
            float3 totRgb=a.xyz+b.xyz+(needGlint ? glint : float3(0));
            float3 halfSum=auxRgb;
            float invN=1.f/float(ap.waveEnd);
            float expv=cam.quality.w;
            float3 d=percept_tm(max(totRgb,0.f)*(invN*expv))-percept_tm(max(halfSum,0.f)*(2.f*invN*expv));
            // For uncorrelated half-buffers (rho = 0, typical of noisy indirect
            // and caustic paths), Var(I - I_half) = Var(I). Keep the full RGB L2
            // squared error (no 1/9 Sobol-correlation or 1/3 channel-mean discount)
            // so saturated single-channel surfaces, steeper AgX midtone contrast,
            // and sequential-wave optional stopping do not terminate pixels early.
            float err2=dot(d,d);
            if (!finite1(err2)) err2=1.f;
            adaptErr[idx]=err2;
            uint tagObj=first==~0u ? 0x3fffffffu : min(first, 0x3ffffffeu);
            adaptTag[idx]=(mixed ? 2u : 0u) | (tagObj << 2u);
            if ((ap.outFlags & 128u) != 0u) adaptAlive[idx]=1u;
        }
        return;
    }
    // Reduce the camera estimates before any non-publishing lanes exit.
    // A refinement replays its prefix; only the final sample count applies.
    if (!ordered) {
        reduce_eye(eyeSum,nearest,transmission,cohortLanes);
        reduce_light_groups(lgSum,cohortLanes);
    }
    if (!shard) {
        float scale=cam.quality.w/count;
        if (write_volume && !is_null_texture(volumeOut)) volumeOut.write(half4(clamp_plate(float4(eyeSum.volume*scale,1))),p);
        if (write_sky && !is_null_texture(skyOut)) skyOut.write(half4(clamp_plate(float4(eyeSum.sky*scale,1))),p);
        if (write_transmittance && !is_null_texture(transmissionOut))
            transmissionOut.write(half4(half3(saturate(eyeSum.transmittance/count)),1),p);
        if (write_matte && !is_null_texture(matteOut)) matteOut.write(half4(half3(saturate(eyeSum.matte/count)),1),p);
        if (write_light_groups) {
            if (!is_null_texture(group0Out)) group0Out.write(half4(clamp_plate(float4(lgSum.g[0]*scale,1))),p);
            if (!is_null_texture(group1Out)) group1Out.write(half4(clamp_plate(float4(lgSum.g[1]*scale,1))),p);
            if (!is_null_texture(group2Out)) group2Out.write(half4(clamp_plate(float4(lgSum.g[2]*scale,1))),p);
            if (!is_null_texture(group3Out)) group3Out.write(half4(clamp_plate(float4(lgSum.g[3]*scale,1))),p);
            if (!is_null_texture(group4Out)) group4Out.write(half4(clamp_plate(float4(lgSum.g[4]*scale,1))),p);
            if (!is_null_texture(group5Out)) group5Out.write(half4(clamp_plate(float4(lgSum.g[5]*scale,1))),p);
            if (!is_null_texture(group6Out)) group6Out.write(half4(clamp_plate(float4(lgSum.g[6]*scale,1))),p);
            if (!is_null_texture(group7Out)) group7Out.write(half4(clamp_plate(float4(lgSum.g[7]*scale,1))),p);
        }
        // Keep the nearest surface at silhouettes. Average transmittance over camera
        // samples, counting each spectral packet and split orbital quadrature once.
        if (write_primary) primary.write(float4(nearest,saturate(transmission/count),0,0),p);
    }
    // An unfiltered orbital exposure meters only the direct photosphere
    // in alpha. No first-hit attributes or higher moments are consumed.
    if (ordered && shard) return;
    if (sample_lanes>1 && !temporal && !ordered) {
        float4 sum=float4(a.xyz+b.xyz,directStar);
        for (ushort lane=1;lane<sample_lanes;lane*=2)
            sum+=simd_shuffle_xor(sum,lane);
        if (!shard) dst.write(half4(clamp_plate(sum*(cam.quality.w/count))),wp);
        if (write_aov) {
            float4 gn=slice ? float4(0) : normal, gb=slice ? float4(0) : base;
            // Orbital cohorts never contain panes; pane_image marks an idle lane
            // distinct from a real sky miss (~0u) so mixed silhouettes stay exact.
            uint gid=seen ? first : pane_image, gmix=seen ? uint(mixed) : 0u;
            for (ushort lane=1;lane<sample_lanes;lane*=2) {
                gn+=simd_shuffle_xor(gn,lane);
                gb+=simd_shuffle_xor(gb,lane);
                uint pid=simd_shuffle_xor(gid,lane);
                gmix|=simd_shuffle_xor(gmix,lane) | uint(gid!=pane_image && pid!=pane_image && gid!=pid);
                if (gid==pane_image) gid=pid;
            }
            if (!shard) {
                float inv=1.f/float(max(1u,count));
                float4 ab=gb*inv;
                geometry.write(half4(float4(gn.xyz*inv,clamp(gn.w*inv,0.f,65000.f))),wp);
                // Undemodulated guide/AOV path: keep a deep 0.002 floor for dark albedo detail.
                albedo.write(half4(float4(clamp(ab.rgb,.002f,65000.f),clamp(ab.w,-1.f,65000.f))),wp);
                uint2 lid=gid==~0u || gid==pane_image ? uint2(~0u) : objects[gid].label.xy;
                if (gmix) lid.x|=0x80000000u;
                labels.write(uint4(lid,0,0),wp);
            }
        }
        return;
    }
    // Cohorts are aligned, power-of-two subsets of one SIMD group. Merge
    // complete moments and the exact top three order statistics in a fixed
    // tree. Only the root writes. Queue order cannot affect a sum.
    if (cohortLanes>1 && !ordered) {
        [[unroll(1)]] for (ushort xorLane=1;xorLane<cohortLanes;xorLane*=2) {
            a+=simd_shuffle_xor(a,xorLane);
            b+=simd_shuffle_xor(b,xorLane);
            base+=simd_shuffle_xor(base,xorLane);
            if (spatial_filter(cam) && (split_glass(cam) || key_light(cam))) glint+=simd_shuffle_xor(glint,xorLane);
            if (extraPass) {
                normal+=simd_shuffle_xor(normal,xorLane);
                window+=simd_shuffle_xor(window,xorLane);
                covered+=simd_shuffle_xor(covered,xorLane);
                shell=max(shell,simd_shuffle_xor(shell,xorLane));
                paneImages+=simd_shuffle_xor(paneImages,xorLane);
                if (has_panes && has_volumetrics) paneDepth=min(paneDepth,simd_shuffle_xor(paneDepth,xorLane));
                fresnel+=simd_shuffle_xor(fresnel,xorLane);
                distanceSum+=simd_shuffle_xor(distanceSum,xorLane);
                distances+=simd_shuffle_xor(distances,xorLane);
            }
            uint weight=simd_shuffle_xor(outside,xorLane);
            uint neighbor=simd_shuffle_xor(other,xorLane);
            bool more=simd_shuffle_xor(uint(multiple),xorLane)!=0;
            multiple=multiple || more || (outside && weight && neighbor!=other);
            if (!outside) other=neighbor;
            outside+=weight;
            if (winsorize(cam)) {
                float3 v=simd_shuffle_xor(float3(worst,second,third),xorLane);
                Light top={simd_shuffle_xor(brightest.diffuse,xorLane),simd_shuffle_xor(brightest.glossy,xorLane)};
                Light next={simd_shuffle_xor(runner.diffuse,xorLane),simd_shuffle_xor(runner.glossy,xorLane)};
                if (v.x>worst) {
                    third=v.y>worst ? max(v.z,worst) : max(v.y,second);
                    runner=v.y>worst ? next : brightest;
                    second=max(v.y,worst);
                    brightest=top; worst=v.x;
                } else {
                    third=second>v.x ? max(third,v.x) : max(second,v.y);
                    if (v.x>second) { second=v.x; runner=top; }
                }
            }
        }
        if (shard) return;
        mixed=outside!=0;
    }
    if (temporal) first=temporalFirst;
    if (extraPass && first==pane_image) first=~0u;
    if (batch.y) {
        AdaptState next;
        next.a=a; next.b=b;
        next.normal=normal; next.base=base;
        next.aux=float4(fresnel,distanceSum);
        next.glintW=float4(glint,worst);
        next.bDiff=float4(brightest.diffuse,distances);
        next.bGloss=float4(brightest.glossy,second);
        next.rDiff=float4(runner.diffuse,third);
        next.rGloss=float4(runner.glossy,(has_panes && has_volumetrics && !orbit) ? paneDepth : directStar);
        next.meta=uint4(first,paneImages | (uint(mixed)<<16u) |
                        (uint(triplets)<<17u) | (uint(multiple)<<18u),other,outside);
        prefix[pixel]=next;
    }
    // Winsorize at most two isolated paths. Require both a large absolute
    // value and a large gap from the rest of the sample population. The
    // shoulder is continuous, and repeated HDR highlights are never capped.
    if (winsorize(cam) && count>=4) {
        float knee=max(cam.limits.x,third*4);
        if (worst>knee) {
            float factor=knee*(2-knee/worst)/worst;
            clamp_moment(a,brightest.diffuse,factor);
            clamp_moment(b,brightest.glossy,factor);
        }
        if (second>knee) {
            float factor=knee*(2-knee/second)/second;
            clamp_moment(a,runner.diffuse,factor);
            clamp_moment(b,runner.glossy,factor);
        }
    }
    // Trace moments average over all paths, surface guides over the
    // transmitted paths only. A reflection cannot manufacture a silhouette.
    float guidesN=float(max(1u,count-paneImages));
    normal/=guidesN;
    base/=guidesN;
    bool mirrorSky=paneImages>0 && !mixed && first==~0u;
    if (mirrorSky) {
        base=float4(1,1,1,-.5f);
        // When every sample reflected off a pane, keep the nearest reflected hit
        // depth for Air3D (pass_panes stays at surfDepth == 0); sky misses stay 60000.
        float z=(has_panes && has_volumetrics && paneImages==count && paneDepth<60000.f) ? paneDepth : 60000.f;
        normal=float4(0,0,0,z);
    }
    bool rim=studio_mis && spatial_filter(cam) && lens_edge(window,covered,count,paneImages);
    if (rim) {
        normal=window/covered;
        base=float4(1,1,1,-.5f);
    }
    float3 tint=clamp(base.rgb,.015f,65000.f);
    float exposure=cam.quality.w;
    float4 scale=float4(float3(exposure),exposure*exposure);
    if (spatial_filter(cam)) {
        if (split_glass(cam) || key_light(cam)) front.write(half4(clamp_plate(float4(glint*(exposure/count),0))),wp);
        dst.write(half4(average(a*scale,count,tint)),wp);
        glossy.write(half4(average(b*scale,count,float3(1))),wp);
    } else {
        float4 plate=average((a+b)*scale,count,float3(1));
        // No spatial filter on this path: variance is spare, and this
        // channel gets exactly the same shutter integral as the colour.
        if (orbit) plate.w=clamp_plate(float4(0,0,0,directStar*exposure/count)).w;
        dst.write(half4(plate),wp);
    }
    if (spatial_filter(cam) || write_aov) {
        uint2 id=first==~0u ? uint2(~0u) : objects[first].label.xy;
        if (mirrorSky) id=uint2(0x7ffffffeu,0u);
        // The high bit excludes silhouettes from history. Within one
        // exposure, placement ordinals identify the materials too. A pair
        // can share light along its tangent with matching coverage.
        if (mixed) {
            id.x|=0x80000000u;
            uint back=other==~0u ? 0u : objects[other].label.x+1;
            // Canonicalize a spatial pair: the order of the first two
            // subpixel hits is random and must not break a continuous seam.
            uint coverage=uint(round(255.f*outside/max(1u,count-paneImages)));
            if (studio_mis && first!=~0u && back>0 && back<objects[first].label.x+1) {
                id.x=(back-1)|0x80000000u;
                back=objects[first].label.x+1;
                coverage=255u-coverage;
            }
            id.y=multiple || !(studio_mis || temporal) || back>=0xffffffu ? ~0u :
                 (back<<8) | coverage;
            if (first==~0u && !studio_mis && !temporal) id.y=0xfffffffeu;
        }
        if (rim) {
            // Keep the optical lip separate from face pairs. Only share
            // light at matching coverage, front depth and surface normal.
            uint coverage=uint(round(255.f*covered/count));
            id=uint2((shell-1u)|0x80000000u,0xfffffe00u|coverage);
        }
        labels.write(uint4(id,0,0),wp);
    }
    if (!temporal && (has_filter || has_photons || has_volumetrics || write_aov))
        geometry.write(half4(float4(normal.xyz,clamp(normal.w,0.f,65000.f))),wp);
    if (spatial_filter(cam) || write_aov) {
        // Keep the 0.015 demodulation floor when dst was divided by tint (so remodulation is exact
        // and firefly-free); lower to 0.002 only when writing an undemodulated guide/AOV (e.g. OIDN at passes=0).
        float3 guideAlbedo = spatial_filter(cam) ? tint : clamp(base.rgb,.002f,65000.f);
        albedo.write(half4(float4(guideAlbedo,clamp(base.w,-1.f,65000.f))),wp);
    }
    if (spatial_filter(cam)) {
        if (studio_mis) {
            float angular=sqrt(saturate(1-dot(normal.xyz,normal.xyz)));
            specularAlbedo.write(half4(half3(saturate(fresnel/guidesN)),half(angular)),wp);
        }
        if (!temporal) hitDistance.write(float4(distanceSum/max(distances,1.f)),wp);
    }
}
