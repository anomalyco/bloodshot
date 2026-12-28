// Evaluate the actual triangle UVs, including on a curved, skew or
// nonuniformly scaled flag. Used on both sides of MIS and by delta NEE.
bool screen_hit(device const Object &o) {
    return o.finish.w==-3 && all(o.base.xyz==0);
}
float3 screen_flux(device const Object &o,PathHit h,device const Vertex *vertices,
                   device const uint *indices,device const MapBank &bank,
                   float3 direction,float width,float time) {
    if (studio_backface(o,-direction)) return 0;
    if (o.pbr.y<=0 || peak(o.emit.rgb)==0) return o.emit.rgb;
    device const uint *ix=indices+o.span.z+3*h.primitive_id;
    Facet f=surface_facet(o,vertices+o.span.x,ix,h.triangle_barycentric_coord,time);
    float2 bc=h.triangle_barycentric_coord;
    float2 uv=f.a.uv+(f.b.uv-f.a.uv)*bc.x+(f.c.uv-f.a.uv)*bc.y;
    MapUV st=map_uv(f.a,f.b,f.c,object_basis(o,time),uv,o.maps.w,direction,cone_footprint(direction,width));
    return o.emit.rgb*image_map(bank,o.pbr.y,st,true);
}

float3 shell_reflectance(device const Object &o,float exterior,float bare) {
    return has_film && o.film.x>0 ? coat_fresnel(exterior,o) : float3(bare);
}

// Both proposals live in solid angle at the scattering vertex. The endpoint
// can move on its plane after Snell refraction, or miss the sheet altogether.
// Test support on the unbent launch ray, never on the emergent segment.
struct PanelRay {
    float3 origin,dir;
    float mass;
};
float panel_pdf(device const Object &lamp,float3 d,float d2,float mass,float2 uv) {
    if (studio_backface(lamp,-d)) return 0.f;
    float projected=abs(dot(d,normalize(lamp.nz.xyz)))*lamp.nx.w;
    return panel_density(lamp,uv)*(lamp.ny.w/mass)*d2/max(1e-12f,projected);
}
float projected_pdf(device const Object &lamp,PanelRay proposal) {
    if (proposal.mass<=0 || lamp.ny.w<=0) return 0;
    float c=dot(proposal.dir,lamp.nz.xyz);
    if (abs(c)<1e-12f) return 0;
    float t=dot(lamp.origin.xyz-proposal.origin,lamp.nz.xyz)/c;
    float3 delta=proposal.origin+proposal.dir*t-lamp.origin.xyz;
    float2 uv=float2(dot(delta,lamp.nx.xyz),dot(delta,lamp.ny.xyz));
    if (!(t>0) || any(abs(uv)>.5f)) return 0;
    return panel_pdf(lamp,proposal.dir,t*t,proposal.mass,uv);
}

Response studio_light(World scene,TieTable order,device const Object *objects,
                      device const Vertex *vertices,device const uint *indices,device const MapBank &bank,
                      constant Camera &cam,float3 origin,float3 v,Lobes m,float3 u,
                      float spread,float time,uint depth,bool last,thread uint &outGroup) {
    Response none={float3(0),float3(0),0};
    device const Object &receiver=*m.material;
    float total=receiver.nz.w;
    if (total<=0) return none;
    float pick=u.z*total;
    uint id=0;
    if (cam.limits.y>0 && pick<1) {
        uint lo=0, hi=uint(cam.limits.y)-1;
        while (lo<hi) {
            uint mid=(lo+hi)>>1;
            if (pick>=objects[mid].nz.w) lo=mid+1;
            else hi=mid;
        }
        id=lo;
    } else {
        if (cam.limits.y>0) pick-=1;
        uint node=receiver.label.z;
        while (node) {
            id=node-1;
            pick-=objects[id].ny.w;
            if (pick<=0 || !objects[id].label.w) break;
            node=objects[id].label.w;
        }
        if (!node) return none;
    }
    device const Object &lamp=objects[id];
    float2 uv=sample_panel(lamp,u.xy);
    float3 point=lamp.origin.xyz+uv.x*lamp.x.xyz+uv.y*lamp.y.xyz;
    float3 delta=point-origin;
    float dd=dot(delta,delta);
    if (dd<=1e-12f) return none;
    float3 l=delta*rsqrt(dd);
    if (dot(l,m.frame.n)<=0 || dot(l,m.facet)<=0) return none;
    float pl=panel_pdf(lamp,l,dd,total,uv);
    if (pl<=0) return none;
    // A private flag shadows its linked screens. Conventional lamp queries
    // retain their independent bit, even through the clear cover.
    uint mask=reflected_visibility(receiver);
    bool competes=!last;
    // Survival at a dielectric is a compensated roulette decision, just
    // like path termination. Condition both weights on the launch density.
    float3 d=l,p=origin,tau=1;
    float width=m.footprint;
    bool inside=false;
    uint crossings=0;
    [[unroll(1)]] for (;;) {
        PathHit h=first_hit(scene,objects,order,ray(p,d,0.f,INFINITY),mask,time);
        if (h.instance_id==~0u) return none;
        width+=spread*h.distance;
        p+=h.distance*d;
        if (h.instance_id==id) {
            float3 flux=lamp.finish.w==-3 ? screen_flux(lamp,h,vertices,indices,bank,d,width,time) :
                        emitted(lamp,p,-d,bank,spread);
            if (peak(flux)<=0) return none;
            Response f=evaluate(m,v,l);
            float balance=competes ? mis(pl,f.pdf) : 1.f;
            float3 scale=flux*tau*(balance/pl);
            if (write_light_groups) outGroup=object_light_group(lamp);
            return Response{f.diffuse*(scale*lamp_diffuse_scale(lamp)),f.gloss*(scale*lamp_specular_scale(lamp)),pl};
        }
        device const Object &o=objects[h.instance_id];
        // Studio lamps still illuminate through camera flags. If a flag
        // blocks the continuation proposal, assign the entire lamp to NEE.
        if (lamp.finish.w>0 && o.finish.w==-3) {
            competes=false;
            mask=2u;
            p=ray_origin(p,d);
            continue;
        }
        if (!has_glass || o.finish.w!=-6 || ++crossings>32) return none;
        if (depth+crossings+1>uint(cam.quality.y)) competes=false;
        Facet f=surface_facet(o,vertices+o.span.x,indices+o.span.z+3*h.primitive_id,h.triangle_barycentric_coord,time);
        bool entry=dot(f.n,d)<=0;
        float3 n=entry ? f.n : -f.n;
        float3 face=dot(f.geometric,d)<=0 ? f.geometric : -f.geometric;
        float eta=entry ? 1.f/o.medium.w : o.medium.w;
        float ci=saturate(-dot(n,d));
        DielectricBoundary b=dielectric_boundary(ci,eta);
        if (b.cos_t<=0 || inside==entry) return none;
        if (inside) tau*=exp(-o.medium.rgb*h.distance);
        tau*=1-shell_reflectance(o,entry ? ci : b.cos_t,b.reflectance);
        inside=entry;
        spread*=eta;
        d=eta*d+(eta*ci-b.cos_t)*n;
        p=ray_origin(p,-face);
    }
}
// At the back of a clear cover the reflected ray can escape through the
// *actual* front facet onto an emitter. Separate that branch; leave the
// higher internal returns in the Monte Carlo path, with their own origin.
struct RearPath {
    ray tail;
    float3 flux,rho;
    float distance;
    uint group;
};
bool rear_light(World scene,TieTable order,device const Object *objects,device const Vertex *vertices,
                device const uint *indices,device const MapBank &bank,constant Camera &cam,
                uint id,ray inside,uint mask,float time,float width,float spread,thread RearPath &branch) {
    PathHit front=first_hit(scene,objects,order,inside,mask,time);
    if (front.instance_id!=id) return false;
    device const Object &o=objects[id];
    Facet face=surface_facet(o,vertices+o.span.x,indices+o.span.z+3*front.primitive_id,
                             front.triangle_barycentric_coord,time);
    float3 d=inside.direction;
    float ci=dot(face.n,d);
    if (ci<=0) return false;
    DielectricBoundary boundary=dielectric_boundary(saturate(ci),o.medium.w);
    if (boundary.cos_t<=0) return false;
    float3 t=o.medium.w*d-(o.medium.w*ci-boundary.cos_t)*face.n;
    float3 p=inside.origin+d*front.distance;
    float3 outward=dot(face.geometric,d)>0 ? face.geometric : -face.geometric;
    float3 start=ray_origin(p,outward);
    PathHit spec=first_hit(scene,objects,order,ray(start,t,0.f,INFINITY),mask,time);
    float3 source=sky_radiance(cam,t);
    uint srcGroup=0u;
    if (spec.instance_id!=~0u) {
        device const Object &light=objects[spec.instance_id];
        if (screen_hit(light)) {
            float extent=width+spread*(front.distance+o.medium.w*spec.distance);
            source=screen_flux(light,spec,vertices,indices,bank,t,extent,time);
        } else if (light.finish.w>0 || (light.medium.w<=1 && !light.pbr.y && any(light.emit.rgb>0))) {
            source=emitted(light,start+t*spec.distance,-t,bank,spread*o.medium.w);
        } else return false;
        source*=lamp_specular_scale(light);
        srcGroup=object_light_group(light);
    }
    float3 fresnel=shell_reflectance(o,boundary.cos_t,boundary.reflectance);
    float3 D=exp(-o.medium.rgb*front.distance);
    branch.flux=D*(1-fresnel)*source;
    branch.rho=D*fresnel;
    branch.tail=ray(ray_origin(p,-outward),reflect(d,face.n),0.f,INFINITY);
    branch.distance=front.distance;
    branch.group=srcGroup;
    return true;
}
