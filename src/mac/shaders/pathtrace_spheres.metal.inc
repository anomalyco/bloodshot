// Hardware-accelerated MetalRT analytic sphere and motion-blurred ellipsoid
// primitive (bounding-box BLAS + precision-safe RT Gems I Ch. 7 intersection).
// Active only in the specialized path-tracing kernel when `has_spheres` is true;
// when false, Metal dead-code-eliminates all branches and bindings.
//
// Buffer layout of `spheres` (device const float4 *):
//   [0 .. totalSpheres - 1]                       : float4(cx, cy, cz, radius)
//   When (header.flags & 2u) != 0u (optional 32-byte extended sidecar):
//   [totalSpheres + prim * 2 + 0]                 : float4(vel.xyz, stretch)
//   [totalSpheres + prim * 2 + 1]                 : float4(axis.xyz, as_float(tint_rgba8))
// `vel` is world-space displacement across the shutter interval t in [0, 1],
// centered at mid-shutter: c(t) = c0 + vel * (t - 0.5). `axis` is unit-length.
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
    uint flags; // bit 0: differing visibility masks; bit 1: extended sidecar present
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

struct SphereRayPayload {
    uint mask;
    float time;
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

static inline bool sphere_intersect_ext(float3 origin, float3 direction, float4 sp,
                                        float4 e0, float3 axis, float time,
                                        float min_t, float max_t, thread float &out_t) {
    float3 center = sp.xyz + e0.xyz * (time - 0.5f);
    float k = e0.w;
    if (k == 1.0f) {
        return sphere_intersect_roots(origin, direction, float4(center, sp.w), min_t, max_t, out_t);
    }
    // Map world offset x -> x + (1/k - 1) * dot(x, axis) * axis so the spheroid
    // becomes a sphere of radius sp.w while preserving the world-space ray t.
    float s = (1.0f / k) - 1.0f;
    float3 f = origin - center;
    float3 fs = f + (s * dot(f, axis)) * axis;
    float3 ds = direction + (s * dot(direction, axis)) * axis;
    return sphere_intersect_roots(fs, ds, float4(0.0f, 0.0f, 0.0f, sp.w), min_t, max_t, out_t);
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
                             ray_data SphereRayPayload &payload [[payload]],
                             device const float4 *spheres [[buffer(0)]],
                             device const SphereCloud *clouds [[buffer(1)]],
                             constant SphereHeader &hdr [[buffer(2)]]) {
    if ((hdr.flags & 1u) != 0u) {
        uint ci = sphere_find_cloud(clouds, hdr.cloudCount, prim);
        if ((clouds[ci].mask & payload.mask) == 0u) return {false, 0.0f};
    }
    float4 sp = spheres[prim];
    float t = 0.0f;
    if ((hdr.flags & 2u) != 0u) {
        uint eo = hdr.totalSpheres + prim * 2u;
        float4 e0 = spheres[eo];
        float4 e1 = spheres[eo + 1u];
        if (!sphere_intersect_ext(origin, direction, sp, e0, e1.xyz, payload.time, min_t, max_t, t))
            return {false, 0.0f};
    } else {
        if (!sphere_intersect_roots(origin, direction, sp, min_t, max_t, t))
            return {false, 0.0f};
    }
    return {true, t};
}

struct SphereQueryHit {
    uint instance_id;
    uint primitive_id;
    float distance;
    bool hit;
};

static inline SphereQueryHit sphere_query_closest(SphereScene s, ray r, uint mask, float max_t, float time) {
    SphereQueryHit out = {~0u, 0u, max_t, false};
    if ((s.header.unionMask & mask) == 0u || max_t < r.min_distance) return out;
    intersector<> q;
    q.assume_geometry_type(geometry_type::bounding_box);
    q.force_opacity(forced_opacity::opaque);
    ray sr(r.origin, r.direction, r.min_distance, max_t);
    SphereRayPayload payload = {mask, time};
    auto h = q.intersect(sr, s.tree, s.ift, payload);
    if (h.type == intersection_type::bounding_box) {
        uint ci = sphere_find_cloud(s.clouds, s.header.cloudCount, h.primitive_id);
        out.instance_id = s.clouds[ci].objectIndex;
        out.primitive_id = h.primitive_id;
        out.distance = h.distance;
        out.hit = true;
    }
    return out;
}

static inline bool sphere_occluded(SphereScene s, ray r, uint mask, float time) {
    if ((s.header.unionMask & mask) == 0u || r.max_distance < r.min_distance) return false;
    intersector<> q;
    q.assume_geometry_type(geometry_type::bounding_box);
    q.force_opacity(forced_opacity::opaque);
    q.accept_any_intersection(true);
    SphereRayPayload payload = {mask, time};
    return q.intersect(r, s.tree, s.ift, payload).type == intersection_type::bounding_box;
}

static inline float3 sphere_outward_normal(float4 sp, float3 pos, float3 fallback) {
    float3 dp = pos - sp.xyz;
    float l2 = dot(dp, dp);
    return l2 > 0.0f ? dp * rsqrt(l2) : fallback;
}

// Returns the exact outward unit normal at shutter fraction `time` and
// re-projects `pos` onto the analytic sphere/ellipsoid surface to avoid acne.
static inline float3 sphere_hit_frame(SphereScene s, uint prim, float time,
                                      float3 fallback, thread float3 &pos) {
    float4 sp = s.spheres[prim];
    if ((s.header.flags & 2u) == 0u) {
        float3 n = sphere_outward_normal(sp, pos, fallback);
        pos = sp.xyz + n * sp.w;
        return n;
    }
    uint eo = s.header.totalSpheres + prim * 2u;
    float4 e0 = s.spheres[eo];
    float3 center = sp.xyz + e0.xyz * (time - 0.5f);
    float k = e0.w;
    if (k == 1.0f) {
        float3 n = sphere_outward_normal(float4(center, sp.w), pos, fallback);
        pos = center + n * sp.w;
        return n;
    }
    float3 u = s.spheres[eo + 1u].xyz;
    float inv_k = 1.0f / k;
    float3 dp = pos - center;
    float dp_u = dot(dp, u);
    float3 q = (dp - dp_u * u) + (dp_u * inv_k) * u;
    float ql2 = dot(q, q);
    float3 qn = ql2 > 0.0f ? q * rsqrt(ql2) : fallback;
    float qn_u = dot(qn, u);
    float3 qn_perp = qn - qn_u * u;
    pos = center + sp.w * (qn_perp + (qn_u * k) * u);
    // Outward normal is proportional to M^{-T} qn (axial component divided by k^2 from dp).
    float3 ng = qn_perp + (qn_u * inv_k) * u;
    float nl2 = dot(ng, ng);
    return nl2 > 0.0f ? ng * rsqrt(nl2) : fallback;
}

static inline float3 sphere_tint(SphereScene s, uint prim) {
    if ((s.header.flags & 2u) == 0u) return float3(1.0f);
    uint bits = as_type<uint>(s.spheres[s.header.totalSpheres + prim * 2u + 1u].w);
    if (bits == 0xFFFFFFFFu) return float3(1.0f);
    return float3(float(bits & 0xFFu),
                  float((bits >> 8u) & 0xFFu),
                  float((bits >> 16u) & 0xFFu)) * (1.0f / 255.0f);
}
#endif
// --- SURFACE ---
#if SPECIALIZE
static inline Surface sphere_surface(device const Object &o, float3 outwardN, float3 view, float pitch, float3 tint) {
    bool front = dot(outwardN, view) >= 0.0f;
    float3 n = front ? outwardN : -outwardN;
    float3 t = basis_x(n);
    Frame f = Frame{n, t, cross(n, t)};
    return Surface{
        f, f,
        saturate(o.base.rgb * tint),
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
                               constant uint4 &meta [[buffer(4)]], // total, cloudCount, writeWorld, hasExt
                               uint gid [[thread_position_in_grid]]) {
    uint total = meta.x;
    if (gid >= total) return;
    bool writeWorld = meta.z != 0u;
    bool hasExt = meta.w != 0u;
    float4 s = raw[gid];
    float4 e0 = float4(0.0f, 0.0f, 0.0f, 1.0f);
    float4 e1 = float4(0.0f, 1.0f, 0.0f, as_type<float>(0xFFFFFFFFu));
    if (hasExt) {
        uint eo = total + gid * 2u;
        e0 = raw[eo];
        e1 = raw[eo + 1u];
    }
    if (writeWorld) {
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
            if (hasExt) {
                float3 v = xf.cx.xyz * e0.x + xf.cy.xyz * e0.y + xf.cz.xyz * e0.z;
                float3 a = xf.cx.xyz * e1.x + xf.cy.xyz * e1.y + xf.cz.xyz * e1.z;
                e0.xyz = v;
                e1.xyz = a;
            }
        }
        worldOut[gid] = s;
        if (hasExt) {
            float al2 = dot(e1.xyz, e1.xyz);
            e1.xyz = al2 > 0.0f ? e1.xyz * rsqrt(al2) : float3(0.0f, 1.0f, 0.0f);
            uint eo = total + gid * 2u;
            worldOut[eo] = e0;
            worldOut[eo + 1u] = e1;
        }
    }
    bool ok = all(isfinite(s)) && s.w > 0.0f;
    float3 lo = s.xyz - float3(s.w);
    float3 hi = s.xyz + float3(s.w);
    if (ok && hasExt) {
        float k = e0.w;
        float3 u = e1.xyz;
        float3 u2 = u * u;
        // Exact, cancellation-free spheroid half-extent: r * sqrt((1 - u_i^2) + k^2 * u_i^2).
        float3 h = s.w * sqrt(max(float3(0.0f), float3(1.0f) - u2) + (k * k) * u2);
        float3 halfV = 0.5f * abs(e0.xyz);
        float3 pad = h * 1.0e-5f + halfV * 1.0e-6f;
        lo = s.xyz - halfV - h - pad;
        hi = s.xyz + halfV + h + pad;
        ok = all(isfinite(e0)) && k > 0.0f && all(isfinite(u)) && all(isfinite(lo)) && all(isfinite(hi));
    }
    if (ok) {
        aabbs[gid * 2u + 0u] = packed_float3(lo);
        aabbs[gid * 2u + 1u] = packed_float3(hi);
    } else {
        float nanv = as_type<float>(0x7fc00000u);
        aabbs[gid * 2u + 0u] = packed_float3(nanv);
        aabbs[gid * 2u + 1u] = packed_float3(nanv);
    }
}
