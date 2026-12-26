    if (has_regolith && o.finish.w==-2) {
        float3 local=float3(a.p)+(float3(b.p)-float3(a.p))*bc.x+(float3(c.p)-float3(a.p))*bc.y;
        float k=o.detail.x;
        if (o.finish.y>0 && k>0 && pitch*k<.05f) {
            float4 dust=regolith_relief(local*k,pitch*k)*o.finish.y;
            float3 chips=basis*dust.xyz;
            delta+=chips-n*dot(n,chips);
            base*=exp(clamp(dust.w,-.73f,.56f));
        }
    } else if (has_procedural && (o.finish.y > 0 || effWear > 0)) {
        float3 p = (painted ? source : float3(a.p)+(float3(b.p)-float3(a.p))*bc.x+(float3(c.p)-float3(a.p))*bc.y)*o.detail.x;
#if MOVING
        // Invert the rolling pose of a sphere at the path time. Hold the
        // geometric frame rigid: opposing affine endpoints can shrink to
        // a disc. Translation, occlusion and the BRDF use the same time.
        if (o.closeOrigin.w==2 && (o.cone.w==3 || o.cone.w==7)) {
            float3 d=o.closeOrigin.xyz-o.origin.xyz;
            float travel=length(d.xz), radius=length(basis[0]);
            if (travel>1e-7f && radius>1e-7f) {
                float3 axis=transpose(basis)*float3(d.z,0,-d.x)/(radius*travel);
                float angle=-time*travel/radius;
                float c0=cos(angle);
                p=c0*p+sin(angle)*cross(axis,p)+(1-c0)*dot(axis,p)*axis;
            }
        }
#endif
        float strength = max(0.f, o.finish.y);
        float b1 = dot(basis[1], basis[1]);
        float3 axis = (b1>1e-24f && b1<1e36f) ? basis[1]*rsqrt(b1) : f.b;
        float3 crossGrain = axis-n*dot(n,axis);
        if (dot(crossGrain,crossGrain)<1e-5f) crossGrain = f.b;
        crossGrain = normalize(crossGrain);
        float3 along = cross(crossGrain,n);
        // Fibre contrast belongs to the sheet, not to broad changes in
        // formation. Keep those in the width of the specular lobe only.
        if (o.finish.w==0 && o.cone.w==1) {
            float coarse=plasma_noise(p*1.31f)-.5f;
            rough+=strength*.079f*coarse;
            float radius=grainPitch*o.detail.x;
            if (radius<.04f) {
                float fade=1-smoothstep(.009f,.04f,radius);
                float fine=1-smoothstep(.004f,.017f,radius);
                float4 tooth=pulp(p*46.f);
                float fleck=plasma_noise(p*112.f)-.5f;
                float grain=fade*.218f*tooth.w+fine*.118f*fleck;
                base*=max(.15f,1+strength*grain);
                float3 slope=basis*tooth.xyz;
                delta-=strength*.046f*fade*(slope-n*dot(slope,n));
            }
        } else if (o.finish.w==0 && o.cone.w==8) {
            // Dual-axis (du, dv) filtering preserves the resolved knit axis at grazing angles
            // and folds unresolved yarn-slope variance into roughness instead of flat plastic.
            if (strength>0.f && o.detail.x>0.f) {
                MapUV stitches=map_uv(a,b,c,basis,uv,o.detail.x,-view,foot);
                float du=length(float2(stitches.dx.x,stitches.dy.x));
                float dv=length(float2(stitches.dx.y,stitches.dy.y));
                float2 wale=clamp(uv*o.detail.x,-1e9f,1e9f);
                float fu=1.f-smoothstep(.17f,.63f,du);
                float fv=1.f-smoothstep(.17f,.63f,dv);
                float su=1.f-smoothstep(1.2f,7.f,du);
                float sv=1.f-smoothstep(1.2f,7.f,dv);
                float suv=su*sv, sline=max(su,sv);
                float wool=plasma_noise(float3(.23f*wale.x,.054f*wale.y,.2f))-.5f;
                float yu=plasma_noise(float3(.23f*wale.x,.008f*wale.y,1.7f))-.5f;
                float yv=plasma_noise(float3(.008f*wale.x,.054f*wale.y,3.1f))-.5f;
                float fleck=plasma_noise(clamp(p*.37f,-1e9f,1e9f))-.5f;
                float fmu=1.f-smoothstep(140.f,700.f,du);
                float fmv=1.f-smoothstep(140.f,700.f,dv);
                float macroU=(plasma_noise(float3(.0035f*wale.x,.0007f*wale.y,5.3f))-.5f)*fmu;
                float macroV=(plasma_noise(float3(.0007f*wale.x,.0035f*wale.y,7.9f))-.5f)*fmv;
                float wmix=suv*wool+su*(1.f-sv)*yu+sv*(1.f-su)*yv;
                float ff=.5f*(su+sv);
                float st=saturate(strength);
                float ao=1.f-st*.08f*(1.f-.5f*(fu+fv));
                float mod=strength*(.42f*wmix+.25f*ff*fleck+(1.f-sline)*.18f*(macroU+macroV));
                base*=max(.2f,(1.f+mod)*ao);
                rough+=strength*(.093f*wmix+.055f*ff*fleck+(1.f-sline)*.04f*(macroU+macroV));
                if (fu>0.f || fv>0.f) {
                    float2 cycle=2.f*pi*wale;
                    float loop=cycle.y+.98f*fu*cos(cycle.x);
                    float sl=sin(loop);
                    base*=max(.25f,1.f+strength*(.13f*fu*cos(cycle.x)+.12f*fv*cos(loop)));
                    delta+=strength*(.17f*fu*f.t*sin(cycle.x)*(1.f-.63f*fv*sl)+.114f*fv*f.b*sl);
                }
                float ks=min(strength,2.f); ks*=ks;
                float r0=saturate(rough);
                rough=sqrt(saturate(r0*r0+ks*(.09f*(1.f-fu*fu)+.05f*(1.f-fv*fv))));
            }
        } else if (o.finish.w==0 && o.cone.w>=9 && o.cone.w<=12) {
            if (strength>0.f && o.detail.x>0.f) {
                int mode=int(o.cone.w+.5f);
                float2 freq=mode==12 ? float2(1.f,3.5f) : float2(1.f,1.f);
                float ampU=mode==9 ? .28f : mode==10 ? .30f : mode==11 ? .12f : .24f;
                float ampV=mode==9 ? .28f : mode==10 ? .26f : mode==11 ? .18f : .36f;
                float twist=mode==9 ? .08f : mode==10 ? .10f : mode==11 ? .03f : .14f;
                float crevice=mode==9 ? .18f : mode==10 ? .16f : mode==11 ? .08f : .24f;
                float heather=mode==9 ? .07f : mode==10 ? .09f : mode==11 ? .025f : .12f;
                float slub=mode==9 ? .04f : mode==10 ? .05f : mode==11 ? .015f : .16f;
                float warpFrac=mode==11 ? .8f : mode==12 ? .15f : .5f;
                float2 bvar=mode==9 ? float2(.10f,.10f) : mode==10 ? float2(.11f,.09f) : mode==11 ? float2(.035f,.045f) : float2(.14f,.18f);
                float3 warpTint=mode==10 ? float3(1.f,.99f,.98f) : mode==12 ? float3(.82f,.80f,.77f) : float3(1.f);
                float3 weftTint=mode==9 ? float3(.94f) : mode==10 ? float3(.86f,.87f,.89f) : mode==11 ? float3(.93f,.93f,.94f)
                    : float3(1.f,.99f,.97f);
                MapUV wm=map_uv(a,b,c,basis,uv,o.detail.x,-view,foot);
                float du=length(float2(wm.dx.x,wm.dy.x))*freq.x;
                float dv=length(float2(wm.dx.y,wm.dy.y))*freq.y;
                float2 wuv=clamp(uv*o.detail.x*freq,-1e9f,1e9f);
                if (mode==12) wuv.y+=slub*(1.f-smoothstep(2.f,12.f,du))*(plasma_noise(float3(.19f*wuv.x,.07f*floor(wuv.y),2.3f))-.5f);
                int ix=int(floor(wuv.x)), iy=int(floor(wuv.y));
                float fx=fract(wuv.x)-.5f, fy=fract(wuv.y)-.5f;
                bool warpUp=false;
                float flen=1.f;
                if (mode==9) { warpUp=((ix+iy)&1)==0; }
                else if (mode==10) { warpUp=((ix+iy)&3)<2; flen=2.f; }
                else if (mode==11) {
                    int p5=(ix+2*iy)%5;
                    if (p5<0) p5+=5;
                    warpUp=p5<4;
                    flen=warpUp ? 4.f : 1.f;
                }
                float fu=1.f-smoothstep(.18f,.65f,du);
                float fv=1.f-smoothstep(.18f,.65f,dv);
                float fcell=fu*fv;
                float fply=(1.f-smoothstep(.06f,.22f,du))*(1.f-smoothstep(.06f,.22f,dv));
                float au=cos(pi*fx), av=cos(pi*fy), su=sin(pi*fx), sv=sin(pi*fy);
                float csx=0.f, csy=0.f, crown=0.f;
                if (mode==12) {
                    float bundle=1.f+slub*.6f*(plasma_noise(float3(.31f*float(ix),.04f*wuv.y,4.1f))-.5f);
                    float rib=((ix+iy)&1)==0 ? 1.f : -1.f;
                    float ply=sin(2.f*pi*(2.5f*fx-1.5f*fy))*twist*fply;
                    csx=ampU*1.1f*rib*su*bundle+ply*1.4f;
                    csy=ampV*1.15f*sv*bundle-ply*.85f;
                    crown=av*(.35f+.65f*(.5f+.5f*rib*au));
                } else if (warpUp) {
                    float ply=sin(2.f*pi*(2.5f*fy+1.5f*fx))*twist*fply;
                    csx=ampU*1.1f*su+ply*.85f;
                    csy=ampV*(.48f/flen)*sv+ply*1.4f;
                    crown=au*(.55f+.45f*av);
                } else {
                    float ply=sin(2.f*pi*(2.5f*fx-1.5f*fy))*twist*fply;
                    csx=ampU*(.48f/flen)*su+ply*1.4f;
                    csy=ampV*1.1f*sv-ply*.85f;
                    crown=av*(.55f+.45f*au);
                }
                float ribU=su*ampU*.55f*(mode==12 ? .35f : 1.f);
                float ribV=sv*ampV*.55f*(mode==12 ? 1.15f : 1.f);
                delta+=strength*(f.t*(mix(ribU,csx,fcell)*fu)+f.b*(mix(ribV,csy,fcell)*fv));
                float occ=mix(1.f-crevice*.45f,1.f-crevice*(1.f-crown),fcell);
                float hu=float(hash32(uint(ix)+379u*17u+104729u*uint(mode))>>8)*0x1p-24f-.5f;
                float hv=float(hash32(29u+379u*uint(iy)+104729u*uint(mode))>>8)*0x1p-24f-.5f;
                float fhu=1.f-smoothstep(.6f,3.f,du), fhv=1.f-smoothstep(.6f,3.f,dv);
                float hval=(warpUp ? hu*fhu : hv*fhv)*fcell+(1.f-fcell)*.5f*(hu*fhu+hv*fhv);
                float fmu=1.f-smoothstep(25.f,120.f,du), fmv=1.f-smoothstep(25.f,120.f,dv);
                float fsu=1.f-smoothstep(140.f,700.f,du), fsv=1.f-smoothstep(140.f,700.f,dv);
                float mu=(plasma_noise(float3(.012f*wuv.x,.002f*wuv.y,6.1f))-.5f)*fmu+
                    (plasma_noise(float3(.0025f*wuv.x,.0005f*wuv.y,11.3f))-.5f)*fsu*(1.f-fmu);
                float mv=(plasma_noise(float3(.002f*wuv.x,.012f*wuv.y,8.7f))-.5f)*fmv+
                    (plasma_noise(float3(.0005f*wuv.x,.0025f*wuv.y,13.7f))-.5f)*fsv*(1.f-fmv);
                float sm=(mu+mv)*heather+mv*slub*1.4f;
                float3 avgT=mix(weftTint,warpTint,warpFrac);
                float3 cellT=mode==12 ? avgT : (warpUp ? warpTint : weftTint);
                float3 tint=mix(avgT,cellT,fcell);
                float lmod=clamp(1.f-.5f*heather+heather*hval+(1.f-fcell)*.65f*sm,.25f,1.f);
                float st=saturate(strength);
                base*=mix(float3(1.f),tint*(occ*lmod),st);
                float rv=saturate(rough+st*(.04f*hval+.03f*(1.f-occ)+(1.f-fcell)*.06f*sm));
                float ks=min(strength,2.f); ks*=ks;
                rough=sqrt(saturate(rv*rv+ks*(bvar.x*(1.f-fu*fu)+bvar.y*(1.f-fv*fv))));
            }
        } else if (o.finish.w==0 && o.cone.w==2) {
            // Fired slip. A smooth coat over pigmented, slightly uneven body.
            float pebble=plasma_noise(110*p)-.5f;
            float clay=plasma_noise(6*p)-.5f;
            float fade=1-smoothstep(.004f,.023f,grainPitch*o.detail.x);
            base*=max(.15f,1+strength*(.28f*clay+.15f*fade*pebble));
            delta+=strength*fade*.089f*(pebble*f.t+(plasma_noise(113*p.zxy)-.5f)*f.b);
            rough+=strength*(.071f*clay+.053f*fade*pebble);
        } else if (o.finish.w==0 && o.cone.w==3) {
            // Pigment is underneath the clear interface. Never dye specular light.
            float density=.68f*plasma_noise(3.83f*p)+.32f*plasma_noise(9.17f*p)-.5f;
            base*=max(.12f,1+strength*1.42f*density);
            rough+=strength*.076f*density;
            delta+=strength*.018f*(f.t*(plasma_noise(14*p)-.5f)+f.b*(plasma_noise(17*p.zxy)-.5f));
        } else if (o.finish.w==0 && o.cone.w==7) {
            // Coloured strata in a vitreous body, below a continuous
            // polish. The ray footprint suppresses unresolved fine lines.
            float fold=plasma_noise(1.63f*p+.51f*plasma_noise(p.zxy*2.31f));
            float u=dot(p,float3(.39f,.71f,-.331f))+.37f*fold+.067f*plasma_noise(p*4.19f);
            float vein=sin(7.83f*u+2.7f*fold);
            float fine=1-smoothstep(.008f,.041f,pitch*o.detail.x);
            float silk=fine*powr(saturate(.5f+.5f*cos(29.7f*u+vein)),12.f);
            base*=max(.12f,1+strength*(.269f*vein+.67f*(fold-.5f)+.49f*silk));
            rough+=.036f*strength*(fold-.5f);
        } else if (o.finish.w==0 && o.cone.w==4) {
            // Longitudinal fissures, warped by slow growth, and lifting
            // scales across the grain. Suppress frequencies the ray cone
            // cannot resolve instead of glittering at a distance.
            float width=grainPitch*o.detail.x;
            float fine=1-smoothstep(.003f,.022f,width);
            // Follow the limb axis encoded by arc-length uv.y so horizontal branches
            // carry longitudinal fissures instead of vertical rings (seam-free projection).
            float3 limb=float3(0,1,0);
            if (a.uv.y!=b.uv.y || b.uv.y!=c.uv.y) {
                float3 abp=float3(b.p)-float3(a.p), acp=float3(c.p)-float3(a.p);
                float2 dv=float2(b.uv.y-a.uv.y,c.uv.y-a.uv.y);
                float e00=dot(abp,abp), e01=dot(abp,acp), e11=dot(acp,acp);
                float det=e00*e11-e01*e01;
                if (det>1e-18f) {
                    float3 gv=abp*(e11*dv.x-e01*dv.y)+acp*(e00*dv.y-e01*dv.x);
                    if (dot(gv,gv)>1e-18f) limb=normalize(gv);
                }
            }
            float axial=dot(p,limb);
            float3 q=(p-axial*limb)*31.f+axial*limb*5.5f;
            float swell=plasma_noise(q*.29f);
            float3 perp=float3(2.9f,0.f,-1.3f);
            perp-=limb*dot(perp,limb);
            q+=perp*swell;
            float fiber=plasma_noise(q);
            float ridge=plasma_noise(q*float3(.73f,2.41f,1.2f)+.56f*fiber);
            float cleft=1-smoothstep(.018f,.146f,abs(fiber-.48f)+.16f*(ridge-.5f));
            float scale=plasma_noise(q*float3(2.4f,5.97f,2.4f))-.5f;
            float shadow=.75f*(ridge-.48f)+.57f*(swell-.5f)+fine*(.59f*scale-.71f*cleft);
            base*=max(.09f,1+strength*shadow);
            float3 wLimb=basis*limb;
            float3 bCross=wLimb-n*dot(n,wLimb);
            if (dot(bCross,bCross)<1e-5f) bCross=crossGrain;
            bCross=normalize(bCross);
            float3 bAlong=cross(bCross,n);
            float ridgeSlope=plasma_noise(q+bAlong*.46f)-fiber;
            delta+=strength*(bAlong*ridgeSlope*(.42f+fine*.96f*cleft)+bCross*scale*fine*.21f);
            rough+=strength*(.105f*cleft-.092f*scale);
        } else if (o.finish.w==0 && o.cone.w==5) {
            // Rolled, tarnished metal. The oxide grows around cavities in
            // the rolling marks. It dulls the metal below the surface and
            // widens its specular response; exposed islands stay polished.
            float3 q=p*float3(15.1f,22.7f,14.9f);
            float broad=plasma_noise(.267f*q);
            float stain=plasma_noise(q+1.39f*broad);
            float grain=plasma_noise(4.81f*q);
            float pit=1-smoothstep(.17f,.386f,grain+.112f*(stain-.5f));
            float score=plasma_noise(p*float3(11,272,14))-.5f;
            float oxide=smoothstep(.284f,.738f,.57f*stain+.43f*broad+.26f*pit+.19f*score);
            float fade=1-smoothstep(.0032f,.028f,grainPitch*o.detail.x);
            float wear=saturate(strength*oxide);
            base*=mix(float3(1),float3(.34f,.295f,.247f),wear);
            base*=max(.14f,1+strength*fade*(.45f*(grain-.5f)+.28f*score-.51f*pit));
            metallic*=1-.48f*wear;
            rough+=strength*(.276f*oxide-.123f+fade*(.062f*score+.129f*pit));
            delta+=strength*(crossGrain*(.059f*score+.21f*fade*(grain-.5f))
                              +along*(.18f*(stain-.5f)+.08f*fade*pit));
        } else if (metallic > .5f) {
            // Long turned cuts, two pitches and a slowly wandering tool.
            // Follow the axis even around the shoulder of a turned part.
            float face = smoothstep(.76f,.98f,abs(dot(n,axis)));
            float channel = abs(p.y);
            if (face>0) channel = mix(channel,length(p.xz),face);
            float3 q = float3(p.x*4,channel*415,p.z*4);
            q.y += .55f*plasma_noise(p*6);
            float mfade = 1-smoothstep(.0015f,.012f,grainPitch*o.detail.x);
            float groove = 0.f, cut = 0.f;
            if (mfade>0.f) {
                float fine = (plasma_noise(q)-.5f)*mfade;
                groove = fine+.64f*(plasma_noise(q*float3(.27f,.33f,.27f))-.5f)*mfade;
                cut = (plasma_noise(q+float3(0,.63f,0))-.5f)*mfade-fine;
            }
            delta += strength*(.063f*cut*crossGrain+.007f*groove*along);
            base *= max(.12f,1+strength*(.62f*groove-.22f*abs(cut)));
            rough += strength*(.14f*groove+.062f*abs(cut)+.045f*(1-mfade));
            if (!o.maps.y) { f.t=along; f.b=crossGrain; }
        } else if (o.medium.w <= 1) {
            // The low tail of a continuous height field cuts actual pits.
            // Water bridges the pores in the low parts of the slate. Broad,
            // stretched mineral bands survive the fine normal-map filtering.
            if (has_weather && !painted && effWeather>0) p=basis*p+o.origin.xyz;
            float3 q = p*108;
            if (effCoat>0 && o.x.w==0) {
                float3 grain=p*float3(1.75f,2.4f,3.2f)+(painted ? float3(0) : o.origin.xyz);
                float low=plasma_noise(grain+.43f*plasma_noise(3*grain));
                // A hint of lacquer cannot flood the pores. The dry limit
                // must also be continuous as the texture fades to zero.
                float wet=saturate(effCoat*strength);
                float sheen=wet*smoothstep(.33f,.72f,low+.19f*(plasma_noise(7*grain)-.5f));
                base*=1-.39f*sheen;
                rough=mix(rough,.17f,sheen);
                strength*=1-.71f*sheen;
            }
            float sfade = 1-smoothstep(.003f,.022f,grainPitch*o.detail.x);
            float grit = plasma_noise(q);
            float broad = plasma_noise(p*6.3f)-.5f;
            float pit = (1-smoothstep(.105f,.34f,grit+.072f*broad))*(.35f+.65f*sfade);
            float sand = 0.f, dx = 0.f, dy = 0.f;
            if (sfade>0.f) {
                sand = (plasma_noise(q*2.53f)-.5f)*sfade;
                dx = (plasma_noise(q+.37f*float3(1,.37f,.1f))-grit)*sfade;
                dy = (plasma_noise(q+.37f*float3(.16f,1,.91f))-grit)*sfade;
            }
            delta -= (f.t*dx+f.b*dy)*strength*(.17f+.70f*pit);
            base *= max(.08f,1+strength*(.45f*broad+.49f*sand-.76f*pit));
            rough += strength*(.14f*broad+.18f*sand+.21f*pit+.035f*(1-sfade));
        } else {
            delta += strength*.003f*(f.t*(plasma_noise(47*p)-.5f)+f.b*(plasma_noise(39*p.zxy)-.5f));
        }
        if (effWear > 0) {
            // Roundovers have changing vertex normals. Break up their polish
            // without changing the silhouette or the inside/outside decision.
            float bend = saturate(8.f*(length(float3(a.n)-float3(b.n))+length(float3(a.n)-float3(c.n))));
            if (bend>0.f) {
                float wear = effWear*bend*smoothstep(.48f,.83f,plasma_noise(73*p));
                if (wear>0.f) {
                    float2 nick = float2(plasma_noise(287*p),plasma_noise(231*p.zxy))-.5f;
                    delta += wear*.062f*(f.t*nick.x+f.b*nick.y);
                    rough += .12f*wear;
                }
            }
        }
    }
    // Centimetre-scale efflorescence and longer damp streaks on masonry.
    // Use physical distances after nonuniform scaling, not the box UVs.
    if (has_weather && effWeather>0) {
        float3 local=float3(a.p)+(float3(b.p)-float3(a.p))*bc.x+(float3(c.p)-float3(a.p))*bc.y;
        float3 p=local*float3(length(basis[0]),length(basis[1]),length(basis[2]))+o.origin.xyz;
        float3 q=p*float3(3.7f,.95f,3.7f);
        float dust=plasma_noise(18*p);
        float vein=plasma_noise(q+.61f*dust);
        float mineral=plasma_noise(p*2.1f+vein);
        float stain=smoothstep(.34f,.69f,.51f*mineral+.34f*vein+.15f*plasma_noise(q*7));
        float pallor=smoothstep(.69f,.91f,dust+.23f*vein);
        float3 tint=mix(float3(.37f,.414f,.387f),float3(1.23f,1.1f,.913f),stain);
        base*=mix(float3(1),tint+pallor*.32f,effWeather);
        delta+=(f.t*(dust-.5f)+f.b*(plasma_noise(27*p)-.5f))*.117f*effWeather;
        rough+=effWeather*(.14f*stain-.19f*pallor);
    }
    // Layered, UV-free shader-time weathering (MatExt side-table, world space).
    // Runs before wetness so standing water darkens and pools over weathered stone.
    if (has_mat_ext && has_weather && ext && (ext->weather_flags & kWeatherLayerMask) != 0u) {
        uint wf = ext->weather_flags;
        float3 local = float3(a.p)+(float3(b.p)-float3(a.p))*bc.x+(float3(c.p)-float3(a.p))*bc.y;
        float3 origin = o.origin.xyz;
#if MOVING
        if (o.closeOrigin.w>0) origin = mix(origin,o.closeOrigin.xyz,time);
#endif
        float3 wp = origin + basis*local;
        float sc = max(ext->mottle.w, 1e-4f);
        if (wf & kWeatherMottle) {
            float3 q = wp * sc;
            float fp = pitch * sc;
            float f0 = 1.f - smoothstep(.25f, .9f, fp);
            float f1 = 1.f - smoothstep(.25f, .9f, fp * 3.17f);
            float f2 = 1.f - smoothstep(.25f, .9f, fp * 11.3f);
            float4 n0 = f0 > 0.f ? rock_noise(q) : float4(0.f);
            float4 n1 = f1 > 0.f ? rock_noise(q.yzx * 3.17f + .65f * n0.w).zxyw : float4(0.f);
            float4 n2 = f2 > 0.f ? rock_noise(q.zxy * 11.3f + .45f * n1.w).yzxw : float4(0.f);
            float val = f0 * .55f * n0.w + f1 * .30f * n1.w + f2 * .15f * n2.w;
            if (ext->mottle.x > 0.f) {
                float3 shift = float3(1.f) + ext->mottle.x * (1.15f * val + float3(.08f, .01f, -.09f) * (f0 * n0.w));
                base = saturate(base * max(float3(.12f), shift));
            }
            if (ext->mottle.y > 0.f) {
                rough = saturate(rough + ext->mottle.y * (.65f * val + .25f * f1 * n1.w));
            }
            if (ext->mottle.z > 0.f) {
                float3 grad = f0 * .35f * n0.xyz + f1 * .45f * n1.xyz + f2 * .55f * n2.xyz;
                delta -= ext->mottle.z * (grad - n * dot(n, grad));
                float mb = min(ext->mottle.z, 1.5f);
                float unres = (1.f - f2 * f2) * .04f * mb * mb;
                rough = sqrt(saturate(rough * rough + unres));
            }
        }
        if (wf & kWeatherGrime) {
            float baseMask = 0.f;
            if (ext->grime.w > 0.f && ext->weather_params.z > 0.f) {
                float h = (wp.y - ext->grime_base_y) / max(ext->weather_params.z, 1e-4f);
                float gn = .65f * rock_noise(wp * float3(1.8f, .9f, 1.8f) * sc).w
                         + .35f * rock_noise(wp * float3(6.1f, 2.7f, 6.1f) * sc).w;
                baseMask = ext->grime.w * (1.f - smoothstep(0.f, 1.f, h + .55f * gn));
            }
            float streakMask = 0.f;
            if (ext->weather_params.w > 0.f) {
                float wall = smoothstep(.15f, .65f, 1.f - abs(n.y));
                if (wall > 0.f) {
                    float3 sq = wp * float3(6.5f, .38f, 6.5f) * max(ext->streak_scale, 1e-4f);
                    float s0 = plasma_noise(sq);
                    float s1 = plasma_noise(sq * float3(2.7f, 1.6f, 2.7f) + float3(0.f, 1.3f * s0, 0.f));
                    float drip = smoothstep(.46f, .78f, .62f * s0 + .38f * s1);
                    streakMask = ext->weather_params.w * wall * drip;
                }
            }
            float gm = saturate(baseMask + streakMask * (1.f - baseMask));
            if (gm > 0.f) {
                base = mix(base, ext->grime.xyz, gm);
                rough = mix(rough, max(rough, .86f), gm * .75f);
                metallic *= 1.f - .85f * gm;
            }
        }
        if (wf & kWeatherTop) {
            float3 upRaw = n + delta;
            float upLen2 = dot(upRaw, upRaw);
            float3 upN = upLen2 > 1e-12f ? upRaw * rsqrt(upLen2) : n;
            float tn = .6f * rock_noise(wp * 2.3f * sc + float3(13.7f, 0.f, 7.1f)).w
                     + .4f * rock_noise(wp * 8.9f * sc).w;
            float tm = ext->top.w * smoothstep(ext->top_threshold - .18f, ext->top_threshold + .18f, upN.y + .42f * tn);
            if (tm > 0.f) {
                base = mix(base, ext->top.xyz, tm);
                rough = mix(rough, ext->weather_params.y, tm);
                metallic *= 1.f - tm;
                delta *= 1.f - .35f * tm;
            }
        }
    }
    // A waterline, not a second layer of dark paint. A continuous world
    // height field fills the lower patches across tile boundaries. A linear
    // image mask can supply a surveyed shoreline instead. Preserve the dry
    // normal on the substrate; the free surface has its own capillary slope.
    float water=0;
    float3 level=n;
    if (has_water && o.x.w>0) {
        float3 local=float3(a.p)+(float3(b.p)-float3(a.p))*bc.x+(float3(c.p)-float3(a.p))*bc.y;
        float3 origin=o.origin.xyz;
#if MOVING
        if (o.closeOrigin.w>0) origin=mix(origin,o.closeOrigin.xyz,time);
#endif
        float3 world=origin+basis*local;
        float3 q=world*float3(.39f,.8f,.63f)*o.detail.x;
        bool mapped=o.y.w>0;
        float seam=0.f, grit=0.f, mask=0.f;
        if (mapped) {
            bool wetMeshUv=has_mat_ext && ext && (ext->weather_flags & kWeatherWetnessMeshUv)!=0u;
            if (useTri && !wetMeshUv) {
                mask=o.x.w*triplanar_map(bank,o.y.w,world,n,triScale,pitch,false).r;
            } else {
                MapUV wtex=(wetMeshUv && o.maps.w!=1.f) ? map_uv(a,b,c,basis,uv,1.f,-view,foot) : tex;
                mask=o.x.w*image_map(bank,o.y.w,wtex,false).r;
            }
        } else {
            seam=plasma_noise(q*5+plasma_noise(11*q));
            bool needExtent=n.y>.85f;
            grit=(needExtent || seam>.42f) ? plasma_noise(q*57) : 0.f;
            if (needExtent) {
                float extent=.65f*plasma_noise(q+.12f*seam)+.21f*seam+.10f*plasma_noise(q*19)+.04f*grit;
                mask=smoothstep(extent-.021f,extent+.021f,o.x.w)*smoothstep(.85f,.98f,n.y);
            }
        }
        water=mask;
        // A bound wetness_map owns its shoreline; skip the procedural seam halo
        // and branching fissures so wetness_map == 0 stays strictly dry.
        float film=mapped ? saturate(mask) : saturate(mask+.4f*smoothstep(.42f,.71f,seam));
        if (film>0.f) {
            base*=1-.60f*film;
            rough=mix(rough,.39f,film);
        }
        if (water>0.f) {
            if (has_maps && o.scatter.w>0) {
                level=coatFrame.n;
            } else {
                float2 ripple=float2(plasma_noise(32*q),plasma_noise(47*q.zxy))-.5f;
                float2 swell=float2(plasma_noise(7*q),plasma_noise(6*q.zxy))-.5f;
                float3 tilt=float3(ripple.x,0,ripple.y)*.006f+float3(swell.x,0,swell.y)*.011f;
                level=normalize(n+tilt);
            }
        }
        // Abrade the arris, with granular pits and branching fissures (unbound wetness only).
        if (!mapped && seam>.42f) {
            float fault=abs(plasma_noise(2.3f*world+.18f*seam+.057f*grit)-.51f);
            float split=(1-smoothstep(.001f,.010f,fault))*smoothstep(.42f,.64f,seam);
            delta+=(f.t-f.b)*split*.083f;
            base*=1-.62f*split;
        }
    }
