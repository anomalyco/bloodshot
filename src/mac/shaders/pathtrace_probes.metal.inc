// RGB = incident irradiance / pi for a unit diffuse reflector. W = first
// moment of visibility distance. Two extra vectors store second moments.
struct Probe {
    float4 face[6];
    float4 variance[2];
};

uint grid_index(uint3 q,uint3 dims) { return q.x+dims.x*(q.y+dims.y*q.z); }

float3 probeLight(device const Probe *field,constant Camera &cam,float3 pos,float3 n) {
    float3 grid=(pos-cam.lattice.xyz)/cam.lattice.w;
    float3 q=clamp(grid+.16f*n,0.f,cam.grid.xyz-1.0001f);
    uint3 cell=uint3(q);
    float3 t=fract(q), sum=0;
    float total=0;
    [[unroll(1)]] for (uint k=0;k<8;++k) {
        uint3 bit=(uint3(k)>>uint3(0,1,2))&1u;
        uint3 at=cell+bit;
        float3 w=select(1-t,t,bit!=0u);
        float3 delta=(grid+.16f*n-float3(at))*cam.lattice.w;
        float dist=max(.00001f,length(delta));
        float3 dir=delta/dist;
        device const Probe &p=field[grid_index(at,uint3(cam.grid.xyz))];
        float3 light=0;
        float mean=0, second=0;
        for (uint j=0;j<3;++j) {
            uint a=2*j+(n[j]<0), b=2*j+(dir[j]<0);
            light+=sq(n[j])*p.face[a].rgb;
            mean+=sq(dir[j])*p.face[b].w;
            second+=sq(dir[j])*p.variance[b/4][b&3u];
        }
        float var=max(max(sq(.035f*cam.lattice.w),1e-30f),second-sq(mean));
        float tail=var/(var+sq(max(0.f,dist-mean)));
        float facing=saturate(.5f-.5f*dot(n,dir));
        float weight=w.x*w.y*w.z*(.016f+sq(facing))*tail*tail*tail;
        sum+=weight*light;
        total+=weight;
    }
    return sum/max(total,.001f);
}

float3 probeIndirect(device const Probe *field,constant Camera &cam,float3 pos,float3 n,Lobes m) {
    float3 kd=probe_albedo(m);
    if (has_diffuse_transmission && m.through>0.f) {
        float3 front=(1.f-m.through)*probeLight(field,cam,pos,n);
        float3 back=m.through*probeLight(field,cam,pos,-n);
        if (has_mat_ext && m.hasKt) return kd*front+probe_trans_albedo(m)*back;
        return kd*(front+back);
    }
    return kd*probeLight(field,cam,pos,n);
}

// Integrate the directional key separately from RIS. Its cast shadow never
// gets averaged into a noisy sky or area-light estimate by the spatial filter.
Response solar(World scene,device const Object *objects,device const MapBank &bank,constant Camera &cam,
               float3 pos,float3 view,Lobes m,float2 u,float time,uint2 seed) {
    device const Object &sun=objects[uint(cam.tuning.w)-1];
    float3 l=cone_direction(-sun.z.xyz,1-sun.cone.x,u);
    if (!receives(m,l))
        return Response{float3(0),float3(0),0};
    float3 p=light_origin(m,pos,l);
    float first=fiber_exit(scene,objects,m,p,l,1e5f,time,2u);
    float3 E=visibility(scene,objects,bank,p,l,1e5f,time,first)*sun.emit.rgb*(2/(1+sun.cone.x)*transmittance(cam,pos,l,cam.air.w,seed));
    Response a=evaluate(m,view,l);
    return Response{E*a.diffuse,E*a.gloss,0};
}

#if !BS_SURFACE_ONLY
// Defined in pathtrace_msl_transport_volume.metal.inc, concatenated after probes.
inline MediumStack init_null_media(device const Object *objects, device const MapBank &bank,
                                   float3 origin, uint mask, float time);
#endif

kernel void bake_probes(Tree tree [[buffer(0)]],device const Vertex *vertices [[buffer(1)]],
                       device const uint *indices [[buffer(2)]],device const Object *objects [[buffer(3)]],
                       constant Camera &cam [[buffer(4)]],device const MapBank &bank [[buffer(6)]],
                       constant uint &iteration [[buffer(8)]],device const float *cdf [[buffer(9)]],
                       device const Probe *prev [[buffer(11)]],device Probe *next [[buffer(12)]],
                       Dome env [[texture(6)]],uint3 q [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    uint id=grid_index(q,uint3(cam.grid.xyz));
    float3 origin=cam.lattice.xyz+float3(q)*cam.lattice.w;
    float limit=2.5f*cam.lattice.w;
    float4 values[6]={};
    float second[6]={},mass[6]={};
    Query test;
    test.assume_geometry_type(geometry_type::triangle);
    // A Fibonacci sphere with a fixed azimuth scramble per cell. Identical
    // directions on each Jacobi step keep the distance moments stationary.
    for (uint k=lane;k<64;k+=32) {
        float y=(k+.5f)/32.f-1;
        float2 xz=polar(fract(.618033989f*k+uniform01(id)))*sqrt(1-y*y);
        float3 d=float3(xz.x,y,xz.y);
        uint seed=hash32(id*64+k);
        uint2 stream=uint2(seed,hash32(2*id+(k>>5)));
        float time=uniform01(seed);
        World scene={tree,objects,{vertices,indices,&bank,seed}};
        auto hit=forward_visible_hit(test,ray(origin,d,0.f,INFINITY),scene,7u,time);
        float3 L=0;
        float dist=limit;
        if (hit.type==intersection_type::none) {
            L=(sky_radiance(cam,d)+env_miss(env,cdf,cam,d,0))*transmittance(cam,origin,d,cam.air.w,stream+59);
        } else {
            dist=min(limit,hit.distance);
            device const Object &o=objects[hit.instance_id];
            // Finite emitters are already integrated at the receiver. Gather
            // only diffusely reflected energy here; delta paths remain exact.
            if (o.finish.w<=0 && o.medium.w<=1 && !o.pbr.y && any(o.emit.rgb>0))
                L=o.emit.rgb*transmittance(cam,origin,d,hit.distance,stream+61);
            else if (o.finish.w<=0 && o.medium.w<=1) {
                device const Vertex *mesh=vertices+o.span.x;
                device const uint *tri=indices+o.span.z+3*hit.primitive_id;
                Surface s=filtered_surface(o,mesh,tri,
                                  bank,hit.triangle_barycentric_coord,-d,time,dist*.125f,cone_footprint(d,dist*.125f),false);
                float3 rawPos=hit.type==intersection_type::triangle
                    ? triangle_hit_pos(o,mesh,tri,hit.triangle_barycentric_coord,time)
                    : origin+d*hit.distance;
                float3 n=s.frame.n, p=ray_origin_err(rawPos,s.geometric,s.err);
                if (o.pbr.y>0) L=s.emission;
                Lobes m=finish(s,o,-d,bank);
                float3 pkd=probe_albedo(m);
                if (has_mat_ext && has_diffuse_transmission && m.hasKt) m.kt=probe_trans_albedo(m);
                m.kd=pkd;
                m.substrate=float3(1);
                m.ps=0;
                m.pc=0;
                m.coat=0;
                m.fuzzWeight=0;
                m.pf=0;
#if !BS_SURFACE_ONLY
                if (has_hetero_medium && has_null_medium_tlas && (cam.tuning.w>0 || cam.limits.y>0)) {
                    int inside=medium_top(init_null_media(objects,bank,p,2u,time));
                    scene.coverage.within=
                        inside>=0 && objects[inside].finish.w==0 && medium_lookup(bank,objects[inside].label.x) ? uint(inside)+1u : 0u;
                }
#endif
                if (cam.tuning.w>0)
                    L+=solar(scene,objects,bank,cam,p,-d,m,float2(uniform01(seed+4),uniform01(seed+5)),time,stream+631u).diffuse;
                if (cam.limits.y>0) {
                    float3 u=float3(uniform01(seed+1),uniform01(seed+2),uniform01(seed+3));
                    u.z=cam.env.w+(1-cam.env.w)*u.z;
                    Direct a=proposal(objects,bank,cam,env,cdf,p,-d,m,u,true);
                    if (a.f.pdf>0)
                        L+=visibility(scene,objects,bank,light_origin(m,p,a.dir),a.dir,a.distance,time,0.f,a.ignore)*a.f.diffuse*
                            (1-cam.env.w)*transmittance(cam,p,a.dir,a.distance,stream+331u);
                }
                if (iteration) L+=probeIndirect(prev,cam,p,n,m);
                L*=transmittance(cam,origin,d,hit.distance,stream+61);
            }
        }
        for (uint a=0;a<6;++a) {
            float w=max(0.f,d[a/2]*(a&1u ? -1.f : 1.f));
            values[a]+=float4(L,dist)*w;
            second[a]+=w*dist*dist;
            mass[a]+=w;
        }
    }
    for (uint a=0;a<6;++a) {
        float inv=1/simd_sum(mass[a]);
        float4 l=simd_sum(values[a])*inv;
        float moment=simd_sum(second[a])*inv;
        if (!lane) {
            next[id].face[a]=l;
            next[id].variance[a/4][a&3u]=moment;
        }
    }
}
