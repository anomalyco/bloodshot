// Wächter & Binder: the integer representation runs backwards on the
// negative half-line. Move away from the *triangle*, never a texture normal.
// Near zero the exponent is too small to absorb the ray/triangle roundoff.
float3 ray_origin(float3 p,float3 n) {
    int3 step=int3(256.f*n);
    int3 bits=as_type<int3>(p)+select(step,-step,p<0.f);
    return select(as_type<float3>(bits),p+n*0x1p-16f,abs(p)<0x1p-5f);
}
float before_light(float distance) {
    // Unsigned compare avoids INT_MIN-16 signed overflow on -0.0f and drops NaN.
    uint bits=as_type<uint>(distance);
    return bits>16u && bits<=0x7f800000u ? as_type<float>(bits-16u) : 0.f;
}

// Masked rays need access to the same immutable UVs as the surface. Carry
// device pointers with the ray so shadow kernels can use their own bindings.
struct Coverage {
    device const Vertex *vertices;
    device const uint *indices;
    device const MapBank *bank;
    uint key;
    uint within; // 1 + the volume these rays start inside, or 0 in open air
};
template <typename T> struct RayScene {
    T tree;
    device const Object *objects;
    Coverage coverage;
#if SPECIALIZE
    SphereScene spheres;
#endif
};
using World=RayScene<Tree>;
using Pinhole=RayScene<instance_acceleration_structure>;

// BS_DRAW_HOLDOUT_BIT in the shared draw ABI. The sign still flips normal Y.
constant uint holdout_bit=1u<<16;
bool is_holdout(device const Object &o) { return abs(o.pbr.w)>holdout_bit; }
uint alpha_binding(device const Object &o) { return (uint(abs(o.pbr.w))-1u)&(holdout_bit-1); }
float scatter_rate(device const Object &o) {
    return has_alpha && alpha_binding(o) ? peak(o.scatter.rgb) : o.optic.w;
}

// Glass may probe the reflected ray for an emitter, then trace that same
// ray as a continuation or a split path. Draw coverage once per geometric
// ray and sample; a second lottery would turn a half-open mask into 75%.
Coverage ray_coverage(Coverage c,ray r) {
    uint3 p=as_type<uint3>(r.origin), d=as_type<uint3>(r.direction);
    uint3 v=p*uint3(0x9e3779b9u,0x85ebca6bu,0xc2b2ae35u)^d*uint3(0x27d4eb2du,0x94d049bbu,0x369dea0fu);
    c.key^=hash32(v.x^v.y^v.z);
    return c;
}

// Use the same V flip, UV scale and sampler as a linear data map. Each
// triangle gets one stable draw per ray, independent of traversal order.
bool covered(Coverage c,device const Object &o,uint primitive,float2 bc) {
    uint binding=alpha_binding(o);
    if (!binding) return true;
    device const uint *tri=c.indices+o.span.z+3*primitive;
    device const Vertex *mesh=c.vertices+o.span.x;
    float2 a=mesh[tri[0]].uv;
    float2 uv=a+(mesh[tri[1]].uv-a)*bc.x+(mesh[tri[2]].uv-a)*bc.y;
    MapUV st={image_uv(uv,o.maps.w),float2(0),float2(0)};
    float alpha=saturate(image_map(*c.bank,float(binding),st,false).r);
    if (o.optic.w>0) return alpha>=o.optic.w;
    return alpha>uniform01(c.key^hash32(o.label.x+0x1cc3u)^hash32(primitive+0x2351u));
}

// Auxiliary rays have no intersection function table. Advance by the
// smallest representable distance so a rejected mask costs no pane or
// bounce budget and cannot hide another layer immediately behind it.
template <typename T, typename Q>
auto visible_hit(Q q,ray r,RayScene<T> s,uint mask,float time) {
    auto hit=intersect_ray(q,r,s.tree,mask,time);
    if (has_alpha) {
        while (hit.type==intersection_type::triangle &&
               !covered(ray_coverage(s.coverage,r),s.objects[hit.instance_id],hit.primitive_id,hit.triangle_barycentric_coord)) {
            r.min_distance=as_type<float>(as_type<uint>(abs(hit.distance))+1u);
            if (r.min_distance>r.max_distance) { hit.type=intersection_type::none; break; }
            hit=intersect_ray(q,r,s.tree,mask,time);
        }
    }
    return hit;
}

uint ballot32(bool yes) { return uint(simd_vote::vote_t(simd_ballot(yes))); }
struct PathHit {
    uint instance_id, primitive_id;
    float distance;
    float2 triangle_barycentric_coord;
};
using TieTable=intersection_function_table<triangle_data,WORLD_TAGS>;
struct HitOrder {
    device const Object *objects;
    PathHit nearest;
    Coverage coverage;
};
// Committing the closest hit can prune the other side of a shared edge.
// Keep it in the payload instead. Only a farther hit shortens traversal.
// The guard band is for pruning alone; even a one-ulp lead wins outright.
[[intersection(triangle, triangle_data, WORLD_TAGS)]]
bool first_face(uint i [[instance_id]], uint p [[primitive_id]], float t [[distance]],
                float2 uv [[barycentric_coord]], ray_data HitOrder &best [[payload]]) {
    uint id=best.nearest.instance_id;
    if (id!=~0u) {
        float d=best.nearest.distance;
        if (t>d) return t-d>d*0x1p-18f;
        if (t==d) {
            // The light sampler permutes the instance array. label.x is
            // the original draw index, stable across acceleration builds.
            if (i==id ? p>=best.nearest.primitive_id : best.objects[i].label.x>best.objects[id].label.x)
                return false;
        }
    }
    if (best.coverage.bank && !covered(best.coverage,best.objects[i],p,uv)) return false;
    best.nearest=PathHit{i,p,t,uv};
    return false;
}

PathHit first_hit(World world,device const Object *objects,TieTable order,ray r,uint mask,float time) {
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    PathHit out={~0u,0,0,float2(0)};
    if (!has_ties && !has_alpha) {
        q.force_opacity(forced_opacity::opaque);
#if MOVING
        auto h=q.intersect(r,world.tree,mask,time);
#else
        auto h=q.intersect(r,world.tree,mask);
#endif
        if (h.type==intersection_type::triangle)
            out=PathHit{h.instance_id,h.primitive_id,h.distance,h.triangle_barycentric_coord};
    } else {
        q.force_opacity(forced_opacity::non_opaque);
        HitOrder best={objects,{~0u,0,0,float2(0)},world.coverage};
        if (has_alpha) best.coverage=ray_coverage(world.coverage,r);
        else best.coverage.bank=nullptr;
#if MOVING
        q.intersect(r,world.tree,mask,time,order,best);
#else
        q.intersect(r,world.tree,mask,order,best);
#endif
        out=best.nearest;
    }
#if SPECIALIZE
    if (has_spheres) {
        float max_t=out.instance_id==~0u ? r.max_distance : out.distance;
        SphereQueryHit sh=sphere_query_closest(world.spheres,r,mask,max_t,time);
        if (sh.hit) out=PathHit{sh.instance_id,sh.primitive_id,sh.distance,float2(0)};
    }
#endif
    return out;
}
