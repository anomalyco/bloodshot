// Hardware-accelerated MetalRT analytic sphere primitive (bounding-box BLAS +
// precision-safe RT Gems I Ch. 7 ray-sphere intersection).
// Active only in the specialized path-tracing kernel when `has_spheres` is true;
// when false, Metal dead-code-eliminates all branches and bindings.
// --- CORE ---
struct SphereCloud {
    uint first;
    uint count;
    uint objectIndex;
    uint mask;
};

struct SphereHeader {
    uint totalSpheres;
    uint cloudCount;
    uint unionMask;
    uint objectBase;
    uint flags; // bit 0: clouds have differing visibility masks
    uint pad0, pad1, pad2;
};

#if SPECIALIZE
using SphereTree = primitive_acceleration_structure;
using SphereTable = intersection_function_table<>;

struct SphereScene {
    SphereTree tree;
    SphereTable ift;
    device const float4 *spheres;
    device const SphereCloud *clouds;
    SphereHeader header;
};

static inline bool sphere_is_hit(SphereScene s, uint instance_id) {
    return instance_id != ~0u && instance_id >= s.header.objectBase;
}

static inline uint sphere_find_cloud(device const SphereCloud *clouds, uint cloudCount, uint prim) {
    if (cloudCount <= 1u) return 0u;
    uint lo = 0u, hi = cloudCount - 1u;
    while (lo < hi) {
        uint mid = (lo + hi + 1u) >> 1;
        if (clouds[mid].first <= prim) lo = mid;
        else hi = mid - 1u;
    }
    return lo;
}

static inline bool sphere_intersect_roots(float3 origin, float3 direction, float4 sp,
                                          float min_t, float max_t, thread float &out_t) {
    float3 f = origin - sp.xyz;
    float a = dot(direction, direction);
    if (a <= 0.0f) return false;
    float inv_a = 1.0f / a;
    float b = -dot(f, direction);
    float3 qc = f + (b * inv_a) * direction;
    float r2 = sp.w * sp.w;
    float disc = r2 - dot(qc, qc);
    if (disc < 0.0f) return false;
    float c = dot(f, f) - r2;
    float q = b + copysign(sqrt(a * disc), b);
    float t0, t1;
    if (q == 0.0f) {
        float rt = sqrt(max(0.0f, disc * inv_a));
        t0 = -rt;
        t1 = rt;
    } else {
        t0 = c / q;
        t1 = q * inv_a;
    }
    if (t0 > t1) {
        float tmp = t0;
        t0 = t1;
        t1 = tmp;
    }
    if (t0 >= min_t && t0 <= max_t) { out_t = t0; return true; }
    if (t1 >= min_t && t1 <= max_t) { out_t = t1; return true; }
    return false;
}

struct SphereHitResult {
    bool accept [[accept_intersection]];
    float distance [[distance]];
};

[[intersection(bounding_box)]]
SphereHitResult isect_sphere(float3 origin [[origin]],
                             float3 direction [[direction]],
                             float min_t [[min_distance]],
                             float max_t [[max_distance]],
                             uint prim [[primitive_id]],
                             ray_data uint &rayMask [[payload]],
                             device const float4 *spheres [[buffer(0)]],
                             device const SphereCloud *clouds [[buffer(1)]],
                             constant SphereHeader &hdr [[buffer(2)]]) {
    if ((hdr.flags & 1u) != 0u) {
        uint ci = sphere_find_cloud(clouds, hdr.cloudCount, prim);
        if ((clouds[ci].mask & rayMask) == 0u) return {false, 0.0f};
    }
    float t = 0.0f;
    if (!sphere_intersect_roots(origin, direction, spheres[prim], min_t, max_t, t))
        return {false, 0.0f};
    return {true, t};
}

struct SphereQueryHit {
    uint instance_id;
    uint primitive_id;
    float distance;
    bool hit;
};

static inline SphereQueryHit sphere_query_closest(SphereScene s, ray r, uint mask, float max_t) {
    SphereQueryHit out = {~0u, 0u, max_t, false};
    if ((s.header.unionMask & mask) == 0u || max_t < r.min_distance) return out;
    intersector<> q;
    q.assume_geometry_type(geometry_type::bounding_box);
    q.force_opacity(forced_opacity::opaque);
    ray sr(r.origin, r.direction, r.min_distance, max_t);
    uint rayMask = mask;
    auto h = q.intersect(sr, s.tree, s.ift, rayMask);
    if (h.type == intersection_type::bounding_box) {
        uint ci = sphere_find_cloud(s.clouds, s.header.cloudCount, h.primitive_id);
        out.instance_id = s.clouds[ci].objectIndex;
        out.primitive_id = h.primitive_id;
        out.distance = h.distance;
        out.hit = true;
    }
    return out;
}

static inline bool sphere_occluded(SphereScene s, ray r, uint mask) {
    if ((s.header.unionMask & mask) == 0u || r.max_distance < r.min_distance) return false;
    intersector<> q;
    q.assume_geometry_type(geometry_type::bounding_box);
    q.force_opacity(forced_opacity::opaque);
    q.accept_any_intersection(true);
    uint rayMask = mask;
    return q.intersect(r, s.tree, s.ift, rayMask).type == intersection_type::bounding_box;
}

static inline float3 sphere_outward_normal(float4 sp, float3 pos, float3 fallback) {
    float3 dp = pos - sp.xyz;
    float l2 = dot(dp, dp);
    return l2 > 0.0f ? dp * rsqrt(l2) : fallback;
}
#endif
// --- SURFACE ---
#if SPECIALIZE
static inline Surface sphere_surface(device const Object &o, float3 outwardN, float3 view, float pitch) {
    bool front = dot(outwardN, view) >= 0.0f;
    float3 n = front ? outwardN : -outwardN;
    float3 t = basis_x(n);
    Frame f = Frame{n, t, cross(n, t)};
    return Surface{
        f, f,
        saturate(o.base.rgb),
        saturate(o.base.w),
        saturate(o.optic.y),
        front,
        saturate(o.x.w),
        1.0f,
        n,
        o.emit.w,
        o.emit.rgb,
        pitch,
        n,
        float2(1.0f, 0.0f),
        float2(0.0f),
        {},
        o.finish.x
    };
}
#endif
// --- GEN_AABB ---
#include <metal_stdlib>
using namespace metal;

struct SphereXform {
    float4 cx;     // world column 0, first sphere index (as uint)
    float4 cy;     // world column 1, sphere count (as uint)
    float4 cz;     // world column 2, uniform scale
    float4 origin; // world translation, is_identity (1/0)
};

kernel void bs_sphere_gen_aabb(device const float4 *raw [[buffer(0)]],
                               device float4 *worldOut [[buffer(1)]],
                               device packed_float3 *aabbs [[buffer(2)]],
                               constant SphereXform *xforms [[buffer(3)]],
                               constant uint4 &meta [[buffer(4)]], // total, cloudCount, writeWorld, pad
                               uint gid [[thread_position_in_grid]]) {
    uint total = meta.x;
    if (gid >= total) return;
    float4 s = raw[gid];
    if (meta.z != 0u) {
        uint cc = meta.y;
        uint ci = 0u;
        if (cc > 1u) {
            uint lo = 0u, hi = cc - 1u;
            while (lo < hi) {
                uint mid = (lo + hi + 1u) >> 1;
                if (as_type<uint>(xforms[mid].cx.w) <= gid) lo = mid;
                else hi = mid - 1u;
            }
            ci = lo;
        }
        SphereXform xf = xforms[ci];
        if (xf.origin.w == 0.0f) {
            float3 c = xf.cx.xyz * s.x + xf.cy.xyz * s.y + xf.cz.xyz * s.z + xf.origin.xyz;
            s = float4(c, s.w * xf.cz.w);
        }
        worldOut[gid] = s;
    }
    bool ok = all(isfinite(s)) && s.w > 0.0f;
    if (ok) {
        aabbs[gid * 2u + 0u] = packed_float3(s.xyz - float3(s.w));
        aabbs[gid * 2u + 1u] = packed_float3(s.xyz + float3(s.w));
    } else {
        float nanv = as_type<float>(0x7fc00000u);
        aabbs[gid * 2u + 0u] = packed_float3(nanv);
        aabbs[gid * 2u + 1u] = packed_float3(nanv);
    }
}