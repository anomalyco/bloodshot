// Single scattering on the actual camera segment. The integration variable
// for a finite aperture is angle about the point closest to the aperture;
// dt/du = (theta1-theta0) * (D^2+(t-t0)^2)/D. D includes a finite source
// radius so a camera crossing the lamp axis does not collapse all strata.
// Conservative exact clip of [t0, t1] to a Spot3D or coned PointLight3D outer cone.
inline bool clip_lamp_cone(device const Object &lamp,float3 eye,float3 dir,thread float &t0,thread float &t1) {
    bool isSpot=lamp.finish.w==5;
    bool isConedPoint=lamp.finish.w==8 && lamp.cone.y>=0.f;
    if (!isSpot && !isConedPoint) return true;
    float cosO=lamp.cone.y;
    if (cosO>0.99999f) return true;
    float rAp=isSpot ? 0.5f*(length(lamp.x.xyz)+length(lamp.y.xyz))*1.001f : 0.f;
    float rPt=isConedPoint && lamp.lamp.z>0.f ? lamp.lamp.z*1.001f : 0.f;
    float c=max(0.f,cosO-1e-4f);
    float3 axis=normalize(lamp.z.xyz);
    float h0=dot(eye-lamp.origin.xyz,axis)+rPt, hd=dot(dir,axis);
    if (abs(hd)<1e-9f) {
        if (h0<0.f) return false;
    } else {
        float tc=-h0/hd;
        if (hd>0.f) t0=max(t0,tc);
        else t1=min(t1,tc);
    }
    if (t1<=t0) return false;
    if (c>0.f) {
        float sO=sqrt(max(1e-8f,1.f-c*c));
        float3 apex=lamp.origin.xyz-axis*((isSpot ? rAp*c : rPt)/sO);
        float sLo=0.f, sHi=t1-t0;
        float3 co=(eye+t0*dir)-apex;
        float dv=hd, cv=dot(co,axis), c2=c*c;
        float A=dv*dv-c2, B=cv*dv-c2*dot(co,dir), C=cv*cv-c2*dot(co,co);
        if (abs(A)<1e-7f) {
            if (abs(B)<1e-9f) {
                if (C<0.f) return false;
            } else {
                float sr=-C/(2.f*B);
                if (B>0.f) sLo=max(sLo,sr);
                else sHi=min(sHi,sr);
            }
        } else {
            float disc=B*B-A*C;
            if (A<0.f) {
                if (disc<=0.f) return false;
                float r=sqrt(disc);
                sLo=max(sLo,(-B+r)/A);
                sHi=min(sHi,(-B-r)/A);
            } else if (disc>0.f) {
                float r=sqrt(disc);
                if (dv>0.f) sLo=max(sLo,(-B+r)/A);
                else sHi=min(sHi,(-B-r)/A);
            }
        }
        t1=t0+sHi;
        t0=t0+sLo;
        if (t1<=t0) return false;
    }
    return true;
}
kernel void scatter_air(Tree tree [[buffer(0)]],device const Vertex *vertices [[buffer(1)]],
                        device const uint *indices [[buffer(2)]],device const Object *objects [[buffer(3)]],
                        constant Camera &cam [[buffer(4)]],device const MapBank &bank [[buffer(6)]],
                        Fast mask [[texture(14)]],
                        texture2d<half,access::read> geometry [[texture(0)]],
                        texture2d<half,access::write> fog [[texture(1)]],
                        constant uint2 &originPx [[buffer(8)]],
                        constant TraceExtra &extra [[buffer(13)]],
                        constant float4 &localLight [[buffer(15)]],uint2 p [[thread_position_in_grid]]) {
    p+=originPx;
    Lens lens=lens_at(cam,.5f);
    float2 size=float2(geometry.get_width(),geometry.get_height());
    float3 dir=normalize(film_axis(lens,2*float2(p)+.5f,size));
    float depth=float(geometry.read(2*p).w);
    float reach=min(cam.air.w,depth/dot(dir,lens.fwd));
    float2 interval=cam.aerosol.w>0 ? air_chord(cam,lens.eye,dir,reach) : float2(0,reach);
    float enter=interval.x, stop=interval.y;
    if (stop<=enter) { fog.write(half4(0,0,0,1),p); return; }
    uint tick=uint(cam.temporal.x);
    uint seed=hash32(p.x+p.y*fog.get_width()+tick*0x9e3779b9u);
    float shift=(float(fast_key(mask,p,tick).x)+.5f)/256.f;
    uint n=uint(cam.dust.x);
    uint stratum=hash32((p.x>>3)+65537u*(p.y>>3)+tick*0x713937u);
    float transmission=air_segment_ext(cam,extra,lens.eye,dir,stop,uint2(seed,stratum)^0xb74de39bu,8);
    float3 sum=0;
    for (uint j=0;j<uint(cam.limits.y) && cam.air.x>0;++j) {
        device const Object &lamp=objects[j];
        if (lamp.lamp.x==0 || peak(lamp.emit.rgb)==0 || lamp.finish.w==4) continue;
        bool distant=lamp.finish.w==6;
        bool pointLight=lamp.finish.w==8;
        float t0=enter, t1=stop;
        if (cam.shutter.y>0 && !clip_lamp_cone(lamp,lens.eye,dir,t0,t1)) continue;
        float3 to=lamp.origin.xyz-lens.eye;
        float centre=dot(dir,to);
        float radius=pointLight ? max(sqrt(lamp.cone.z),lamp.lamp.z) : .35f*sqrt(lamp.nx.w);
        float D=max(length(to-centre*dir),max(.001f,radius));
        float start=atan((t0-centre)/D), span=atan((t1-centre)/D)-start;
        bool angular=cam.shutter.y>0 && !distant && span>1e-5f;
        uint key=hash32(seed+13u*j);
        float2 base=(float2(uint2(key,key>>16)&65535u)+.5f)/65536.f;
        [[unroll(1)]] for (uint i=0;i<n;++i) {
            float u=(i+fract(shift+.618033989f*i+.381966f*j))/n;
            float t=t0+(t1-t0)*u, jac=t1-t0;
            if (angular) {
                float a=tan(clamp(start+u*span,-1.57079f,1.57079f));
                t=clamp(centre+D*a,t0,t1);
                jac=span*D*(1+a*a);
            }
            float3 pos=lens.eye+dir*t;
            float2 xy=fract(base+float(i)*float2(.754877666f,.569840296f));
            float3 l,flux;
            float dist;
            if (distant) {
                l=cone_direction(-lamp.z.xyz,1-lamp.cone.x,xy);
                flux=lamp.emit.rgb*2/(1+lamp.cone.x);
                dist=1e5f;
            } else if (pointLight && lamp.lamp.z>0.f) {
                float d2=0.f, gain=1.f;
                if (!sample_point_sphere(lamp,pos,xy,l,dist,d2,gain)) continue;
                flux=point_flux(lamp,-l,d2,bank)*gain;
                if (peak(flux)<=0) continue;
            } else {
                float3 point=lamp.origin.xyz;
                if (!pointLight) point+=(xy.x-.5f)*lamp.x.xyz+(xy.y-.5f)*lamp.y.xyz;
                float3 delta=point-pos;
                float d2=dot(delta,delta);
                if (d2<=1e-16f) continue;
                dist=sqrt(d2);
                l=delta/dist;
                if (pointLight) flux=point_flux(lamp,-l,d2,bank);
                else {
                    flux=emitted(lamp,point,-l,bank,4*lens.slope*t/(size.y*dist));
                    flux*=min(2*pi,abs(dot(lamp.z.xyz,l))*lamp.nx.w/d2);
                }
                if (peak(flux)<=0) continue;
            }
            World scene={tree,objects,{vertices,indices,&bank,key+i}};
            flux*=visibility(scene,objects,bank,pos,l,dist,uniform01(key+i),0,lamp_ignore(lamp));
            if (peak(flux)<=0) continue;
            uint2 streams=uint2(hash32(key+i+0x321au),hash32(stratum+i+257*j));
            if (localLight.w>0) {
                flux*=mist_transmittance(objects,localLight.zw,ray(lens.eye,dir,0.f,t),t,.5f,uniform01(streams.x^0x51a7u));
                if (peak(flux)<=0) continue;
            }
            float eye=air_segment_ext(cam,extra,lens.eye,dir,t,streams,8);
            float mass=cam.air.x*air_density_ext(cam,extra,pos)*eye*jac/n;
            float mu=dot(l,dir);
            float ph=phase_hg(mu,cam.air.z);
            if (extra.air0.y>0.f) ph=mix(ph,phase_hg(mu,extra.air0.x),extra.air0.y);
            float through=air_transmittance_ext(cam,extra,pos,l,dist,streams^0x36184du);
            float3 contrib=mass*ph*lamp.lamp.x*flux*through;
            if (extra.air1.y>0.f) {
                float pk=peak(contrib)*float(n);
                if (pk>extra.air1.y) contrib*=extra.air1.y/pk;
            }
            sum+=contrib;
        }
    }
    fog.write(half4(clamp(float4(sum*cam.quality.w,transmission),-65000.f,65000.f)),p);
}
