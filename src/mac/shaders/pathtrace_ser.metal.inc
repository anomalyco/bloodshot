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
    float behindBound; // 0 = always verify; > 0 skips tri_hit_behind past this distance
};
using TieTable=intersection_function_table<triangle_data,WORLD_TAGS>;
template <typename T> struct RayScene {
    T tree;
    device const Object *objects;
    Coverage coverage;
#if SPECIALIZE
    SphereScene spheres;
#endif
#if SPECIALIZE && MOVING && !DEFORMING && defined(BS_SURFACE_ONLY) && BS_SURFACE_ONLY
    instance_acceleration_structure staticTree;
#endif
#if MOVING
    TieTable order;
#endif
};
using World=RayScene<Tree>;
#if DEFORMING
using PinholeTree=Tree;
using PinholeQuery=Query;
#else
using PinholeTree=instance_acceleration_structure;
using PinholeQuery=intersector<triangle_data,instancing>;
#endif
using Pinhole=RayScene<PinholeTree>;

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

// Paint3D word 7 (uv.y) stores metallic_delta in [-1, 1], or 2 + alpha in
// [2, 3] for per-vertex coverage alpha (metallic_delta == 0); see
// bs_paint_word7_valid in pathtrace_draw_abi.h.
inline float paint_vertex_alpha(float w7) { return w7>=2.f ? (w7-2.f) : 1.f; }
inline float paint_metallic_delta(float w7) { return w7>=2.f ? 0.f : w7; }

// Use the same V flip, UV scale and sampler as a linear data map, multiplied
// by barycentric per-vertex coverage alpha when present on a painted mesh.
inline float sample_coverage_alpha(device const Vertex *vertices,device const uint *indices,
                                   device const MapBank &bank,device const Object &o,
                                   uint binding,uint primitive,float2 bc) {
    device const uint *tri=indices+o.span.z+3*primitive;
    device const Vertex *mesh=vertices+o.span.x;
    float2 a=mesh[tri[0]].uv;
    float2 uv=a+(mesh[tri[1]].uv-a)*bc.x+(mesh[tri[2]].uv-a)*bc.y;
    MapUV st={image_uv(uv,o.maps.w),float2(0),float2(0)};
    float alpha=saturate(image_map(bank,float(binding),st,false).r);
    if ((o.span.y&kBsPaint)!=0u) {
        uint offset=(o.span.y&kBsCountMask)*((o.span.y&kBsTwoPoses)!=0u ? 2u : 1u);
        device const Vertex *paint=mesh+offset;
        float a0=paint_vertex_alpha(paint[tri[0]].uv.y);
        float a1=paint_vertex_alpha(paint[tri[1]].uv.y);
        float a2=paint_vertex_alpha(paint[tri[2]].uv.y);
        alpha*=saturate(a0+(a1-a0)*bc.x+(a2-a0)*bc.y);
    }
    return alpha;
}

// Each triangle gets one stable draw per ray, independent of traversal order.
bool covered(Coverage c,device const Object &o,uint primitive,float2 bc,float3 localDir,float time) {
    if (culls_backfaces(o) && !front_face(c.vertices,c.indices,o,primitive,localDir,time)) return false;
    uint binding=alpha_binding(o);
    if (!binding) return true;
    float alpha=sample_coverage_alpha(c.vertices,c.indices,*c.bank,o,binding,primitive,bc);
    if (o.optic.w>0) return alpha>=o.optic.w;
    return alpha>uniform01(c.key^hash32(o.label.x+0x1cc3u)^hash32(primitive+0x2351u));
}

// Auxiliary rays have no intersection function table. On non-motion trees,
// walk one intersection_query so overlapping transparent alpha_map cards are
// tested in a single O(N) traversal instead of restarting closest-hit BVH
// traversal O(N^2) times (and stop immediately on the first covered hit for
// shadow any-hit queries). Keep it out-of-line so software-BVH lowering does
// not duplicate the query frame across every caller; !has_alpha eliminates it.
__attribute__((noinline)) intersector<triangle_data,instancing>::result_type
visible_hit_alpha(ray r,RayScene<instance_acceleration_structure> s,uint mask,bool any_hit) {
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.force_opacity(forced_opacity::non_opaque);
    params.accept_any_intersection(any_hit);
    intersection_query<triangle_data,instancing> iq(r,s.tree,mask,params);
    Coverage cov=ray_coverage(s.coverage,r);
    while (iq.next()) {
        uint i=iq.get_candidate_instance_id();
        uint p=iq.get_candidate_primitive_id();
        float2 bc=iq.get_candidate_triangle_barycentric_coord();
        if (covered(cov,s.objects[i],p,bc,iq.get_candidate_ray_direction(),0.f)) {
            iq.commit_triangle_intersection();
            if (any_hit) break;
        }
    }
    intersector<triangle_data,instancing>::result_type out = {};
    out.type=iq.get_committed_intersection_type();
    if (out.type==intersection_type::triangle) {
        out.distance=iq.get_committed_distance();
        out.instance_id=iq.get_committed_instance_id();
        out.primitive_id=iq.get_committed_primitive_id();
        out.geometry_id=iq.get_committed_geometry_id();
        out.triangle_barycentric_coord=iq.get_committed_triangle_barycentric_coord();
        out.triangle_front_facing=iq.is_committed_triangle_front_facing();
    }
    return out;
}

inline auto visible_hit(intersector<triangle_data,instancing> q,ray r,
                        RayScene<instance_acceleration_structure> s,uint mask,float time,
                        bool any_hit=false) {
    if (has_alpha) return visible_hit_alpha(r,s,mask,any_hit);
    return intersect_ray(q,r,s.tree,mask,time);
}

#if MOVING
// Metal's intersection_query does not accept motion tags. Keep the opaque
// fast path, but retry a rejected hit with the original interval: advancing
// even one ULP would discard a coplanar front face or covered alpha card.
inline Query::result_type filtered_hit(Query q,ray r,World s,uint mask,float time,Coverage cov);
inline auto visible_hit(Query q,ray r,RayScene<Tree> s,uint mask,float time,bool any_hit=false) {
#if SPECIALIZE && !DEFORMING && defined(BS_SURFACE_ONLY) && BS_SURFACE_ONLY
    if (has_split_tlas) {
        intersector<triangle_data,instancing> sq;
        sq.assume_geometry_type(geometry_type::triangle);
        sq.force_opacity(forced_opacity::opaque);
        sq.accept_any_intersection(any_hit);
        auto sh=sq.intersect(r,s.staticTree,mask);
        Query::result_type out={};
        out.type=intersection_type::none;
        if (sh.type==intersection_type::triangle) {
            out.type=intersection_type::triangle;
            out.distance=sh.distance;
            out.instance_id=sh.user_instance_id;
            out.primitive_id=sh.primitive_id;
            out.geometry_id=sh.geometry_id;
            out.triangle_barycentric_coord=sh.triangle_barycentric_coord;
            out.triangle_front_facing=sh.triangle_front_facing;
            if (any_hit) return out;
            r.max_distance=sh.distance;
        }
        auto mh=q.intersect(r,s.tree,mask,time);
        if (mh.type==intersection_type::triangle &&
            (out.type==intersection_type::none || mh.distance<out.distance)) {
            out=mh;
            out.instance_id=mh.user_instance_id;
        }
        return out;
    }
#endif
    (void)any_hit;
    auto hit=intersect_ray(q,r,s.tree,mask,time);
    if (has_alpha && hit.type==intersection_type::triangle) {
        Coverage cov=ray_coverage(s.coverage,r);
        device const Object &o=s.objects[hit.instance_id];
        if (!covered(cov,o,hit.primitive_id,hit.triangle_barycentric_coord,
                     local_direction(o,r.direction,time),time))
            return filtered_hit(q,r,s,mask,time,cov);
    }
    return hit;
}
#endif

uint ballot32(bool yes) { return uint(simd_vote::vote_t(simd_ballot(yes))); }
struct PathHit {
    uint instance_id, primitive_id;
    float distance;
    float2 triangle_barycentric_coord;
};
struct HitOrder {
    device const Object *objects;
    PathHit nearest;
    Coverage coverage;
#if MOVING && defined(BS_SURFACE_ONLY) && !BS_SURFACE_ONLY
    device const MapBank *nullBank;
#endif
#if MOVING
    bool filterOnly;
#endif
};
#if MOVING
inline Query::result_type filtered_hit(Query q,ray r,World s,uint mask,float time,Coverage cov) {
    HitOrder filter={};
    filter.objects=s.objects;
    filter.coverage=cov;
    filter.filterOnly=true;
    q.force_opacity(forced_opacity::non_opaque);
    return q.intersect(r,s.tree,mask,time,s.order,filter);
}
#endif
#if MOVING && defined(BS_SURFACE_ONLY) && !BS_SURFACE_ONLY
// Function-constant-free check for first_face(), which is fetched unspecialized.
inline bool is_null_medium_raw(device const MapBank *bank, device const Object &o) {
    if (!bank || o.finish.w != 0.f || o.medium.w != 1.f) return false;
    device const uint *tbl = bank->matExt;
    if (!tbl || o.label.x >= tbl[0]) return false;
    uint extId = tbl[4u + o.label.x];
    if (extId == 0u || extId > tbl[1]) return false;
    device const MatExt *ext = (device const MatExt *)(tbl + tbl[2] + (extId - 1u) * kMatExtWords);
    return ext->medium_id > 0u;
}
#endif
// Committing the closest hit can prune the other side of a shared edge.
// Keep it in the payload instead. Only a farther hit shortens traversal.
// The guard band is for pruning alone; even a one-ulp lead wins outright.
[[intersection(triangle, triangle_data, WORLD_TAGS)]]
bool first_face(uint i [[instance_id]], uint p [[primitive_id]], float t [[distance]],
                float3 localDir [[direction]],
#if DEFORMING
                float time [[time]],
#endif
                float2 uv [[barycentric_coord]], ray_data HitOrder &best [[payload]]) {
#if !DEFORMING
    constexpr float time=0.f;
#endif
#if MOVING && defined(BS_SURFACE_ONLY) && !BS_SURFACE_ONLY
    if (best.nullBank && is_null_medium_raw(best.nullBank, best.objects[i])) return false;
#endif
#if MOVING
    if (best.filterOnly)
        return !best.coverage.bank || covered(best.coverage,best.objects[i],p,uv,localDir,time);
#endif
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
    if (best.coverage.bank && !covered(best.coverage,best.objects[i],p,uv,localDir,time)) return false;
    best.nearest=PathHit{i,p,t,uv};
    return false;
}

PathHit first_hit(World world,device const Object *objects,TieTable order,ray r,uint mask,float time) {
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    PathHit out={~0u,0,0,float2(0)};
    if (!has_ties && !has_alpha) {
        q.force_opacity(forced_opacity::opaque);
#if SPECIALIZE && MOVING && !DEFORMING && defined(BS_SURFACE_ONLY) && BS_SURFACE_ONLY
        if (has_split_tlas) {
            intersector<triangle_data,instancing> sq;
            sq.assume_geometry_type(geometry_type::triangle);
            sq.force_opacity(forced_opacity::opaque);
            auto sh=sq.intersect(r,world.staticTree,mask);
            ray mr=r;
            if (sh.type==intersection_type::triangle) {
                out=PathHit{sh.user_instance_id,sh.primitive_id,sh.distance,sh.triangle_barycentric_coord};
                mr.max_distance=sh.distance;
            }
            auto mh=q.intersect(mr,world.tree,mask,time);
            if (mh.type==intersection_type::triangle &&
                (out.instance_id==~0u || mh.distance<out.distance))
                out=PathHit{mh.user_instance_id,mh.primitive_id,mh.distance,mh.triangle_barycentric_coord};
        } else
#endif
        {
#if MOVING
            auto h=q.intersect(r,world.tree,mask,time);
#else
            auto h=q.intersect(r,world.tree,mask);
#endif
            if (h.type==intersection_type::triangle)
                out=PathHit{h.instance_id,h.primitive_id,h.distance,h.triangle_barycentric_coord};
        }
    } else {
        q.force_opacity(forced_opacity::non_opaque);
#if MOVING && defined(BS_SURFACE_ONLY) && !BS_SURFACE_ONLY
        HitOrder best={objects,{~0u,0,0,float2(0)},world.coverage,nullptr};
#else
        HitOrder best={objects,{~0u,0,0,float2(0)},world.coverage};
#endif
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

#if defined(BS_SURFACE_ONLY) && !BS_SURFACE_ONLY
// When a ray lands on an index-matched (ior == 1) volume-box face, stepping past
// it with ray_origin() or past_pane() would jump over a coplanar or tightly
// intersecting solid (e.g. a dust box resting flush on an opaque y = 0 floor).
// Probe [tLo, tHi] along the ray for the nearest non-null-medium triangle.
inline bool null_medium_solid_hit(World world, device const Object *objects,
                                  device const MapBank &bank, float3 origin, float3 dir,
                                  float tLo, float tHi, uint mask, float time,
                                  thread PathHit &out, thread bool &front) {
    if (!has_hetero_medium || tHi < tLo) return false;
    ray slab(origin, dir, max(0.f, tLo), tHi);
#if !MOVING
    (void)time;
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.force_opacity(forced_opacity::non_opaque);
    intersection_query<triangle_data, instancing> q(slab, world.tree, mask, params);
    Coverage cov = has_alpha ? ray_coverage(world.coverage, slab) : world.coverage;
    bool found = false;
    PathHit best = {~0u, 0u, tHi, float2(0.f)};
    bool bestFront = true;
    while (q.next()) {
        uint i = q.get_candidate_instance_id();
        if (is_null_medium(bank, objects[i])) continue;
        float t = q.get_candidate_triangle_distance();
        uint p = q.get_candidate_primitive_id();
        if (found) {
            if (t > best.distance) continue;
            if (t == best.distance &&
                (i == best.instance_id ? p >= best.primitive_id
                                       : objects[i].label.x > objects[best.instance_id].label.x))
                continue;
        }
        float2 bc = q.get_candidate_triangle_barycentric_coord();
        if (has_alpha && !covered(cov, objects[i], p, bc, q.get_candidate_ray_direction(), 0.f)) continue;
        best = PathHit{i, p, t, bc};
        bestFront = q.is_candidate_triangle_front_facing();
        found = true;
    }
    if (found) { out = best; front = bestFront; }
    return found;
#else
    // Reject null boundaries in traversal so both winding sides at the
    // exact same t remain eligible, even with overlapping alpha masks.
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    q.force_opacity(forced_opacity::non_opaque);
    HitOrder filter={objects,{},world.coverage,&bank,true};
    if (has_alpha) filter.coverage=ray_coverage(world.coverage,slab);
    else filter.coverage.bank=nullptr;
    auto h=q.intersect(slab,world.tree,mask,time,world.order,filter);
    if (h.type!=intersection_type::triangle) return false;
    out=PathHit{h.instance_id,h.primitive_id,h.distance,h.triangle_barycentric_coord};
    front=h.triangle_front_facing;
    return true;
#endif
}

// With motion, first_face's nullBank filter preserves same-winding
// coplanar ties in path() rays that carry the TieTable.
inline bool null_medium_solid_hit_ordered(World world, device const Object *objects,
                                          TieTable order, device const MapBank &bank,
                                          float3 origin, float3 dir, float tLo, float tHi,
                                          uint mask, float time, thread PathHit &out) {
#if !MOVING
    (void)order;
    bool front = true;
    return null_medium_solid_hit(world, objects, bank, origin, dir, tLo, tHi, mask, time, out, front);
#else
    if (!has_hetero_medium || tHi < tLo) return false;
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    q.force_opacity(forced_opacity::non_opaque);
    ray slab(origin, dir, max(0.f, tLo), tHi);
    HitOrder best = {objects, {~0u, 0u, 0.f, float2(0.f)}, world.coverage, &bank};
    if (has_alpha) best.coverage = ray_coverage(world.coverage, slab);
    else best.coverage.bank = nullptr;
    q.intersect(slab, world.tree, mask, time, order, best);
    if (best.nearest.instance_id == ~0u) return false;
    out = best.nearest;
    return true;
#endif
}

// Triangle occlusion test that steps past index-matched (ior == 1) volume-box
// faces without skipping a coplanar solid behind them (used by contact shadows).
inline bool null_medium_occluded(World scene, ray shadow, uint mask, float time) {
    Query test;
    test.assume_geometry_type(geometry_type::triangle);
    test.accept_any_intersection(false);
    device const MapBank &bank = *scene.coverage.bank;
    for (uint k = 0u; k < 16u; ++k) {
        auto h = visible_hit(test, shadow, scene, mask, time);
        if (h.type == intersection_type::none) return false;
        if (!is_null_medium(bank, scene.objects[h.instance_id])) return true;
        float eps = max(0x1p-19f, h.distance * 0x1p-18f);
        float next = h.distance + eps;
        PathHit sh; bool sf = true;
        if (null_medium_solid_hit(scene, scene.objects, bank, shadow.origin, shadow.direction,
                                  max(shadow.min_distance, h.distance - eps),
                                  min(shadow.max_distance, next), mask, time, sh, sf))
            return true;
        if (next >= shadow.max_distance) return false;
        shadow.min_distance = next;
    }
    return false;
}
#endif
