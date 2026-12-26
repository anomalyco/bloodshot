// Add positive Q16.16 radiance. Saturating integer addition is associative,
// unlike the floating-point atomics available on recent GPUs. Clear each
// exposure, including when reusing a larger scratch allocation.
void deposit(device atomic_uint *dst,float value) {
    if (!(value>0)) return;
    uint step=uint(min(value,65000.f)*65536.f+.5f);
    if (!step) return;
    uint old=atomic_load_explicit(dst,memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(dst,&old,old+min(~old,step),
                                                  memory_order_relaxed,memory_order_relaxed)) {}
}

kernel void photons(Tree tree [[buffer(0)]],device const Vertex *vertices [[buffer(1)]],
                    device const uint *indices [[buffer(2)]],device const Object *objects [[buffer(3)]],
                    constant Camera &cam [[buffer(4)]],device const MapBank &bank [[buffer(6)]],
                    constant uint &source [[buffer(8)]],device atomic_uint *energy [[buffer(10)]],
                    texture2d<half,access::read> geo [[texture(1)]],uint id [[thread_position_in_grid]]) {
    device const Object &lamp=objects[source];
    uint count=uint(cam.reuse.z), key=hash32(id+source*0x9e3779b9u);
    float2 aperture=float2(uniform01(key),uniform01(key+1))-.5f;
    float3 pos=ray_origin(lamp.origin.xyz+aperture.x*lamp.x.xyz+aperture.y*lamp.y.xyz,lamp.z.xyz);
    // The integer Weyl sequence retains angular precision beyond 2^18
    // photons. Floating-point fract(id*phi) made radial spokes there.
    float2 u=float2((id+.5f)/count,(float((id*0x9e3779b9u+source*0x21ac7315u)>>9)+.5f)*0x1p-23f);
    float height=1-lamp.cone.y, solid=2*pi*height;
    float3 d=cone_direction(lamp.z.xyz,height,u);
    float radius=sqrt(1-sq(lamp.cone.y))/lamp.cone.y;
    float2 extent=select(float2(radius),min(float2(radius),lamp.cone.zw),lamp.cone.zw>0);
    if (4*extent.x*extent.y<solid) {
        // Sample the barn-door rectangle rather than throwing away the
        // sides of a wide cone. dOmega = cos(theta)^3 dx dy.
        float2 xy=(2*u-1)*extent;
        d=normalize(lamp.z.xyz+normalize(lamp.x.xyz)*xy.x+normalize(lamp.y.xyz)*xy.y);
        float cosine=dot(d,lamp.z.xyz);
        solid=4*extent.x*extent.y*cosine*sq(cosine);
    }
    float3 flux=emitted(lamp,pos,d,bank,sqrt(solid/count))*(lamp.nx.w*dot(lamp.z.xyz,d)*solid/count);
    if (peak(flux)<=0) return;
    uint band=id%3u;
    float lambda=hero_wavelength(band,key+19);
    float time=uniform01(key+3);
    MediumStack media={{-1,-1,-1,-1},0};
    int inside=-1;
    bool spectral=false,through=false;
    Query test;
    test.assume_geometry_type(geometry_type::triangle);
    [[unroll(1)]] for (uint depth=0;depth<12;++depth) {
        World scene={tree,objects,{vertices,indices,&bank,key+depth*0x1323u}};
        // Use shadow visibility (bit 1) so cast_shadow=false panel lights and
        // bounce cards/scrims (including reflection_set 0) do not block photons.
        auto hit=visible_hit(test,ray(pos,d,0.f,INFINITY),scene,2u,time);
        if (hit.type==intersection_type::none) return;
        device const Object &o=objects[hit.instance_id];
        if (o.finish.w>0) return;
        if (inside>=0) {
            device const Object &medium=objects[inside];
            float3 ss=(medium.scatter.x==medium.scatter.y && medium.scatter.y==medium.scatter.z) ? float3(scatter_rate(medium))
                : medium.scatter.rgb;
            flux*=exp(-(medium.medium.rgb+ss)*hit.distance);
        } else flux*=transmittance(cam,pos,d,hit.distance,uint2(key,hash32((id>>5)+source*0xac31u))+depth*541u);
        pos+=d*hit.distance;
        float diameter=hit.distance*sqrt(solid/count);
        Surface s=filtered_surface(o,vertices+o.span.x,indices+o.span.z+3*hit.primitive_id,
                          bank,hit.triangle_barycentric_coord,-d,time,diameter,cone_footprint(d,diameter),false);
        float3 n=s.frame.n;
        if (o.medium.w>1 && o.lamp.w>0) {
            if (o.finish.w==0 && o.media.w>0) {
                float ci=saturate(dot(n,-d));
                DielectricBoundary boundary=dielectric_boundary(ci,1.f/o.medium.w);
                float R=boundary.reflectance*saturate(o.surface.z), ct=max(boundary.cos_t,.1f);
                float3 T=exp(-o.medium.rgb*(o.media.w/ct));
                float3 denom=max(float3(1.f)-(R*R)*(T*T),float3(1e-6f));
                flux*=sq(1.f-R)*T/denom;
                if (inside<0) flux*=o.lamp.w;
                pos=ray_origin(pos,-s.geometric);
                through=true;
                continue;
            }
            if (!spectral && o.optic.z>0) {
                flux*=select(float3(0),float3(3),uint3(0,1,2)==band);
                spectral=true;
            }
            int hitId=int(hit.instance_id);
            if (!s.entering && o.finish.w==-4) {
                // Pane3D emits each face as a separate instance; pop the entered pane face.
                for (int k=media.n-1;k>=0;--k)
                    if (objects[media.id[k]].finish.w==-4) { hitId=media.id[k]; break; }
            }
            float ior=obj_ior(o,true,lambda);
            float eta=medium_eta(objects,media,inside,hitId,ior,s.entering,true,lambda);
            float ci=saturate(dot(n,-d));
            DielectricBoundary boundary=dielectric_boundary(ci,eta);
            if (boundary.cos_t==0) {
                d=reflect(d,n);
                pos=ray_origin(pos,s.geometric);
            } else {
                flux*=1-boundary.reflectance;
                if (s.entering) flux*=o.lamp.w;
                d=normalize(eta*d+(eta*ci-boundary.cos_t)*n);
                pos=ray_origin(pos,-s.geometric);
                if (s.entering) medium_push(media,hitId);
                else medium_remove(media,hitId);
                inside=medium_top(media);
                // visibility() already transmits panes (-4) and optical shells (-6).
                if (o.finish.w!=-4 && o.finish.w!=-6) through=true;
            }
            continue;
        }
        if (!through || inside>=0) return;
        Lens lens=lens_at(cam,time);
        float3 delta=pos-lens.eye;
        float z=dot(delta,lens.fwd);
        if (z<=0) return;
        uint2 size=uint2(geo.get_width(),geo.get_height());
        float pitch=2*lens.slope*z/size.y;
        if (!(pitch>0)) return;
        float2 q=.5f*float2(size)+float2(dot(delta,lens.right),-dot(delta,lens.up))/pitch;
        if (!all(q>=0 && q<float2(size))) return;
        uint2 p=uint2(q);
        float4 guide=float4(geo.read(p));
        float3 view=-normalize(delta);
        float nv=dot(n,view), nl=dot(n,-d);
        if (nv<=0 || nl<=0 || dot(guide.xyz,n)<.7f ||
            abs(guide.w-z)>max(.002f*z,3*pitch/max(.05f,nv))) return;
        // f includes the incident cosine. Photon flux already includes that
        // projection. Pixel area on a tilted receiver is pitch²*cos(camera)/nv.
        Response f=evaluate(finish(s,o,view,bank),view,-d);
        float area=sq(pitch)*dot(-view,lens.fwd)/nv;
        if (!(area>0)) return;
        float3 result=(f.diffuse+f.gloss)*flux*(cam.quality.w/(max(.002f,nl)*area));
        device atomic_uint *out=energy+3*(p.y*size.x+p.x);
        deposit(out,result.x);
        deposit(out+1,result.y);
        deposit(out+2,result.z);
        return;
    }
}

// Narrow normalized screen-space kernel. Read only after the last photon
// encoder. Both axes test the receiver surface; no surface à-trous pass ever
// sees a focused highlight.
kernel void gather_photons(device const uint *energy [[buffer(10)]],
                           texture2d<half,access::read> geo [[texture(1)]],
                           texture2d<half,access::read> src [[texture(0)]],
                           texture2d<half,access::read> horizontal [[texture(2)]],
                           texture2d<half,access::write> dst [[texture(3)]],
                           constant uint &axis [[buffer(8)]],uint2 p [[thread_position_in_grid]]) {
    int2 size=int2(geo.get_width(),geo.get_height());
    float4 center=float4(geo.read(p));
    float cw=min(center.w,65000.f);
    float3 sum=0;
    float norm=0;
    for (int i=-5;i<=5;++i) {
        int2 coord=int2(p)+(axis==0 ? int2(i,0) : int2(0,i));
        if (any(coord<0) || any(coord>=size)) continue;
        uint2 q=uint2(coord);
        float4 g=float4(geo.read(q));
        float gw=min(g.w,65000.f);
        float w=exp2(-.209f*i*i-min(30.f,abs(gw-cw)/max(.0001f,.009f*cw)
                                    +12*sq(length(g.xyz-center.xyz))));
        if (axis==0) {
            uint j=3*(q.y*size.x+q.x);
            sum+=w*float3(energy[j],energy[j+1],energy[j+2])*(1.f/65536);
        } else sum+=w*float3(horizontal.read(q).rgb);
        norm+=w;
    }
    float4 c=axis==0 ? float4(0) : float4(src.read(p));
    dst.write(half4(min(c+float4(sum/norm,0),65000.f)),p);
}
