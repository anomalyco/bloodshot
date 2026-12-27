// Single scattering on the actual camera segment. The integration variable
// for a finite aperture is angle about the point closest to the aperture;
// dt/du = (theta1-theta0) * (D^2+(t-t0)^2)/D. D includes a finite source
// radius so a camera crossing the lamp axis does not collapse all strata.
kernel void scatter_air(Tree tree [[buffer(0)]],device const Vertex *vertices [[buffer(1)]],
                        device const uint *indices [[buffer(2)]],device const Object *objects [[buffer(3)]],
                        constant Camera &cam [[buffer(4)]],device const MapBank &bank [[buffer(6)]],
                        Fast mask [[texture(14)]],
                        texture2d<half,access::read> geometry [[texture(0)]],
                        texture2d<half,access::write> fog [[texture(1)]],
                        constant uint2 &originPx [[buffer(8)]],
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
    float transmission=air_segment(cam,lens.eye,dir,stop,uint2(seed,stratum)^0xb74de39bu,8);
    float3 sum=0;
    for (uint j=0;j<uint(cam.limits.y) && cam.air.x>0;++j) {
        device const Object &lamp=objects[j];
        if (lamp.lamp.x==0 || peak(lamp.emit.rgb)==0 || lamp.finish.w==4) continue;
        bool distant=lamp.finish.w==6;
        bool pointLight=lamp.finish.w==8;
        float3 to=lamp.origin.xyz-lens.eye;
        float centre=dot(dir,to);
        float radius=pointLight ? sqrt(lamp.cone.z) : .35f*sqrt(lamp.nx.w);
        float D=max(length(to-centre*dir),max(.001f,radius));
        float start=atan((enter-centre)/D), span=atan((stop-centre)/D)-start;
        bool angular=cam.shutter.y>0 && !distant && span>1e-5f;
        uint key=hash32(seed+13u*j);
        float2 base=(float2(uint2(key,key>>16)&65535u)+.5f)/65536.f;
        [[unroll(1)]] for (uint i=0;i<n;++i) {
            float u=(i+fract(shift+.618033989f*i+.381966f*j))/n;
            float t=enter+(stop-enter)*u, jac=stop-enter;
            if (angular) {
                float a=tan(clamp(start+u*span,-1.57079f,1.57079f));
                t=clamp(centre+D*a,enter,stop);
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
            float eye=air_segment(cam,lens.eye,dir,t,streams,8);
            float mass=cam.air.x*density(cam,pos)*eye*jac/n;
            sum+=mass*phase_hg(dot(l,dir),cam.air.z)*lamp.lamp.x*flux*transmittance(cam,pos,l,dist,streams^0x36184du);
        }
    }
    fog.write(half4(clamp(float4(sum*cam.quality.w,transmission),-65000.f,65000.f)),p);
}
