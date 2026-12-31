// Opt-in 3D CG pass reveal-pulse composite (MetalRT).
// Runs in scene-linear HDR after path tracing / denoising / aerial perspective
// and before CinemaGrade so HDR pulse rims and wireframe edges bloom and halate.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct Vertex {
    packed_float3 p, n;
    float2 uv;
};

struct Object {
    float4 x, y, z, origin, base, emit, medium, finish;
    float4 optic, detail, maps, pbr, coat, film, closeX, closeY, closeZ, closeOrigin, cone, lamp, media, scatter;
    float4 fuzz, surface, aux_maps, spec_tint;
    float4 nx, ny, nz;
    uint4 span, label;
};
static_assert(sizeof(Object) == 496, "Object ABI mismatch");
constant bool has_srt=true, has_instance_motion=true;
float3x3 object_basis(device const Object &,float);
inline bool culls_backfaces(device const Object &);
inline float3 local_direction(device const Object &,float3,float);
inline bool front_face(device const Vertex *,device const uint *,device const Object &,uint,float3,float);

struct RevealUniform {
    float4 eye;    // xyz = eye, w = slope
    float4 fwd;    // xyz = unit forward, w = 0
    float4 right;  // xyz = unit right, w = 0
    float4 up;     // xyz = unit up, w = 0
    float4 du_dx;  // xyz = film axis step per +1 x px, w = width
    float4 du_dy;  // xyz = film axis step per +1 y px, w = height
    float4 origin; // xyz = wave origin, w = radius
    float4 plane;  // xyz = unit plane normal, w = planar (1/0)
    float4 edge;   // rgb = HDR edge color, w = edge width (m)
    float4 wire;   // rgb = HDR wire color, w = wire width (px)
    float4 params; // x = band_width, y = depth_scale, z = strength, w = mode (1..7)
};

// Mirrors BS_SPAN_* in src/gpu/pathtrace_draw_abi.h (checked by tools/layouts/constants.blood;
// compiled via newLibraryWithSource:options:nil so repo headers cannot be #included).
constant uint kBsGroom = 1u << 29;
constant uint kBsPaint = 1u << 30;
constant uint kBsTwoPoses = 1u << 31;
constant uint kBsCountMask = kBsGroom - 1u;
static_assert(kBsGroom == 0x20000000u && kBsPaint == 0x40000000u &&
              kBsTwoPoses == 0x80000000u && kBsCountMask == 0x1fffffffu,
              "Span tag ABI");
static_assert((kBsGroom | kBsPaint | kBsTwoPoses | kBsCountMask) == 0xffffffffu &&
              (kBsGroom & kBsPaint) == 0u && (kBsGroom & kBsTwoPoses) == 0u &&
              (kBsGroom & kBsCountMask) == 0u && (kBsPaint & kBsTwoPoses) == 0u &&
              (kBsPaint & kBsCountMask) == 0u && (kBsTwoPoses & kBsCountMask) == 0u,
              "Span tag coverage ABI");

static inline float sq(float x) { return x * x; }
static inline float luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

static inline bool finite1(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u;
}
static inline float3 finite3(float3 v) {
    return all((as_type<uint3>(v) & 0x7fffffffu) < 0x7f800000u) ? v : float3(0.0f);
}

static inline auto reveal_intersect(intersector<triangle_data, instancing> q, ray r,
                                    instance_acceleration_structure tree, uint mask, float) {
    return q.intersect(r, tree, mask);
}
#if MOVING
struct RevealFaces {
    device const Vertex *vertices;
    device const uint *indices;
    device const Object *objects;
};
[[intersection(triangle, triangle_data, WORLD_TAGS)]]
bool first_face(uint i [[instance_id]], uint p [[primitive_id]], float3 localDir [[direction]],
                ray_data RevealFaces &faces [[payload]]) {
    device const Object &o=faces.objects[i];
    return !culls_backfaces(o) || front_face(faces.vertices,faces.indices,o,p,localDir,.5f);
}
static inline auto reveal_intersect(intersector<triangle_data, WORLD_TAGS> q, ray r,
                                    acceleration_structure<WORLD_TAGS> tree, uint mask, float t) {
    return q.intersect(r, tree, mask, t);
}
#endif

// Exact analytical screen-space barycentric distance via ray-plane differentials.
// Unlike quad-level derivatives, this never smears across triangle seams.
static inline float eval_wireframe(float3 a, float3 e1, float3 e2, float3 ng,
                                   float2 bc, float3 eye, float3 axis,
                                   float3 du_dx, float3 du_dy, float wire_px) {
    float denom = dot(ng, ng);
    if (denom <= 1e-20f) return 0.0f;
    float inv_denom = 1.0f / denom;
    float num = dot(a - eye, ng);
    float dna = dot(axis, ng);
    if (abs(dna) <= 1e-12f) return 0.0f;
    float3 bc3 = float3(1.0f - bc.x - bc.y, bc.x, bc.y);
    float3 dx = axis + du_dx;
    float3 dy = axis + du_dy;
    float dnx = dot(dx, ng);
    float dny = dot(dy, ng);
    bool ok_x = (dnx * dna) > 0.0f && abs(dnx) > 1e-9f * abs(dna);
    bool ok_y = (dny * dna) > 0.0f && abs(dny) > 1e-9f * abs(dna);
    float3 hit_rel = eye + axis * (num / dna) - a;
    float3 rx = ok_x ? (eye + dx * (num / dnx) - a) : hit_rel;
    float3 ry = ok_y ? (eye + dy * (num / dny) - a) : hit_rel;
    float3 bx = float3(0.0f, dot(cross(rx, e2), ng) * inv_denom, dot(cross(e1, rx), ng) * inv_denom);
    bx.x = 1.0f - bx.y - bx.z;
    float3 by = float3(0.0f, dot(cross(ry, e2), ng) * inv_denom, dot(cross(e1, ry), ng) * inv_denom);
    by.x = 1.0f - by.y - by.z;
    float3 fw = sqrt(max((bx - bc3) * (bx - bc3) + (by - bc3) * (by - bc3), float3(1e-12f)));
    float3 dist_px = max(bc3, float3(0.0f)) / fw;
    float hw = max(wire_px, 0.2f) * 0.5f;
    float3 cov = 1.0f - smoothstep(max(0.0f, hw - 0.45f), hw + 0.55f, dist_px);
    // Sub-pixel hairline attenuation + per-edge density fade so dense micro-meshes
    // stay sculptural charcoal instead of merging into a solid bright fill.
    float thin = min(wire_px, 1.0f);
    float3 span_px = 1.0f / fw;
    float3 density = mix(float3(0.04f), float3(1.0f), smoothstep(2.0f, 8.5f, span_px));
    float3 w3 = cov * density * thin;
    return max(w3.x, max(w3.y, w3.z));
}

static inline float3 safe_normal(float3 guide_n, float3 geo_n) {
    float3 gn = finite3(guide_n);
    // Guide packs fiber tangent orientation when z < -1.25.
    if (gn.z >= -1.25f && dot(gn, gn) > 1e-6f) return normalize(gn);
    float3 fg = finite3(geo_n);
    return dot(fg, fg) > 1e-6f ? normalize(fg) : float3(0.0f, 1.0f, 0.0f);
}

static inline float pulse_rim(float dist, float center, float width) {
    float t = (dist - center) / width;
    // Tight HDR filament core over a soft skirt for bloom and halation.
    return 0.72f * exp(-sq(t) * 5.0f) + 0.28f * exp(-sq(t));
}

kernel void pass_reveal(acceleration_structure<WORLD_TAGS> tree [[buffer(0)]],
#if MOVING
                        intersection_function_table<triangle_data,WORLD_TAGS> order [[buffer(14)]],
#endif
                        device const Vertex *vertices [[buffer(1)]],
                        device const uint *indices [[buffer(2)]],
                        device const Object *objects [[buffer(3)]],
                        constant RevealUniform &u [[buffer(4)]],
                        texture2d<half, access::read> beautyTex [[texture(0)]],
                        texture2d<half, access::read> guideTex [[texture(1)]],
                        texture2d<half, access::read> albedoTex [[texture(2)]],
                        texture2d<half, access::write> dstTex [[texture(3)]],
                        uint2 p [[thread_position_in_grid]]) {
    uint w = uint(u.du_dx.w), h = uint(u.du_dy.w);
    if (p.x >= w || p.y >= h) return;

    float4 beauty4 = float4(beautyTex.read(p));
    float3 beauty = max(finite3(beauty4.rgb), float3(0.0f));
    float alpha = finite1(beauty4.a) ? beauty4.a : 1.0f;

    uint mode = uint(u.params.w + 0.5f);
    bool need_wire = (mode == 1u || mode == 7u);
    bool planar = u.plane.w > 0.5f;
    float radius = u.origin.w;
    float band = u.params.x;
    float ew = max(u.edge.w, 1e-4f);
    float2 size = float2(u.du_dx.w, u.du_dy.w);
    float slope = u.eye.w;
    float3 eye = u.eye.xyz;

    intersector<triangle_data, WORLD_TAGS> q;
    q.assume_geometry_type(geometry_type::triangle);
    q.force_opacity(forced_opacity::opaque);

    // 2x2 rotated-grid supersampling for crisp silhouettes, wave rim and wireframe.
    constexpr float2 rgss[4] = {
        float2(0.125f, 0.375f), float2(0.625f, 0.125f),
        float2(0.875f, 0.625f), float2(0.375f, 0.875f),
    };

    float inside_sum = 0.0f, rim_sum = 0.0f, wire_sum = 0.0f;
    float z_sum = 0.0f, d_sum = 0.0f, hits = 0.0f;
    float3 geo_n_sum = float3(0.0f);

    for (uint s = 0u; s < 4u; ++s) {
        float2 uv = (float2(p) + rgss[s] - 0.5f * size) * float2(2.0f, -2.0f) * slope / size.y;
        float3 axis = u.fwd.xyz + u.right.xyz * uv.x + u.up.xyz * uv.y;
        float3 dir = normalize(axis);
        ray r(eye, dir, 0.0f, INFINITY);
        auto hit = reveal_intersect(q, r, tree, 1u, 0.5f);
        if (hit.type == intersection_type::triangle) {
            device const Object &candidate = objects[hit.instance_id];
            if (culls_backfaces(candidate) && !front_face(vertices, indices, candidate,
                hit.primitive_id, local_direction(candidate, dir, .5f), .5f)) {
#if MOVING
                RevealFaces faces={vertices,indices,objects};
                auto filtered=q;
                filtered.force_opacity(forced_opacity::non_opaque);
                hit=filtered.intersect(r,tree,1u,.5f,order,faces);
#else
                // A rejected shell may share a plane with a visible triangle.
                intersection_params params;
                params.assume_geometry_type(geometry_type::triangle);
                params.force_opacity(forced_opacity::non_opaque);
                intersection_query<triangle_data,instancing> iq(r,tree,1u,params);
                while (iq.next()) {
                    device const Object &o = objects[iq.get_candidate_instance_id()];
                    if (!culls_backfaces(o) || front_face(vertices, indices, o,
                        iq.get_candidate_primitive_id(), iq.get_candidate_ray_direction(), .5f))
                        iq.commit_triangle_intersection();
                }
                hit.type = iq.get_committed_intersection_type();
                if (hit.type == intersection_type::triangle) {
                    hit.instance_id = iq.get_committed_instance_id();
                    hit.primitive_id = iq.get_committed_primitive_id();
                    hit.distance = iq.get_committed_distance();
                    hit.triangle_barycentric_coord = iq.get_committed_triangle_barycentric_coord();
                }
#endif
            }
        }
        if (hit.type == intersection_type::none) continue;

        hits += 1.0f;
        float3 wp = eye + dir * hit.distance;
        z_sum += hit.distance * dot(dir, u.fwd.xyz);
        float d = planar ? dot(wp - u.origin.xyz, u.plane.xyz) : length(wp - u.origin.xyz);
        d_sum += d;

        float lead = 1.0f - smoothstep(radius - ew * 0.5f, radius + ew * 0.5f, d);
        float rim = u.edge.w > 0.0f ? pulse_rim(d, radius, ew) : 0.0f;
        float inside = lead;
        if (band > 0.0f) {
            float tail_pos = radius - band;
            float trail = smoothstep(tail_pos - ew * 0.5f, tail_pos + ew * 0.5f, d);
            inside = lead * trail;
            if (u.edge.w > 0.0f && (planar || tail_pos > -ew * 2.0f)) {
                rim = max(rim, 0.65f * pulse_rim(d, tail_pos, ew * 1.05f));
            }
        }
        inside_sum += inside;
        rim_sum += rim;

        device const Object &o = objects[hit.instance_id];
        if ((o.span.y & kBsGroom) == 0u) {
            device const Vertex *mesh = vertices + o.span.x;
            device const uint *tri = indices + o.span.z + 3u * hit.primitive_id;
            float3 la = float3(mesh[tri[0]].p);
            float3 lb = float3(mesh[tri[1]].p);
            float3 lc = float3(mesh[tri[2]].p);
#if DEFORMING
            if ((o.span.y & kBsTwoPoses) != 0u) {
                device const Vertex *end_v = mesh + (o.span.y & kBsCountMask);
                la = 0.5f * (la + float3(end_v[tri[0]].p));
                lb = 0.5f * (lb + float3(end_v[tri[1]].p));
                lc = 0.5f * (lc + float3(end_v[tri[2]].p));
            }
#endif
            float3x3 basis = object_basis(o, .5f);
            float3 bo = o.origin.xyz;
#if MOVING
            if (o.closeOrigin.w > 0.0f) {
                bo = 0.5f * (bo + o.closeOrigin.xyz);
            }
#endif
            float3 wa = basis * la + bo;
            float3 wb = basis * lb + bo;
            float3 wc = basis * lc + bo;
            float3 e1 = wb - wa, e2 = wc - wa;
            float3 ng = cross(e1, e2);
            float ng2 = dot(ng, ng);
            float3 gn = ng2 > 1e-20f ? ng * rsqrt(ng2) : -dir;
            if (dot(gn, dir) > 0.0f) gn = -gn;
            geo_n_sum += gn;

            if (need_wire) {
                wire_sum += eval_wireframe(wa, e1, e2, ng, hit.triangle_barycentric_coord,
                                           eye, axis, u.du_dx.xyz, u.du_dy.xyz, u.wire.w);
            }
        } else {
            geo_n_sum += -dir;
        }
    }

    if (hits <= 0.0f) {
        dstTex.write(half4(beauty4), p);
        return;
    }

    float inv_hits = 1.0f / hits;
    float inside_avg = inside_sum * 0.25f;
    float rim_avg = rim_sum * 0.25f;
    float wire_avg = wire_sum * inv_hits;
    float z_avg = z_sum * inv_hits;
    float d_avg = d_sum * inv_hits;

    float4 g4 = float4(guideTex.read(p));
    float4 a4 = float4(albedoTex.read(p));
    float3 alb = clamp(finite3(a4.rgb), 0.0f, 1.0f);
    float rough = finite1(a4.w) ? (a4.w < 0.0f ? 0.0f : clamp(a4.w, 0.0f, 1.0f)) : 0.5f;
    float3 n = safe_normal(g4.xyz, geo_n_sum * inv_hits);

    // Center-pixel view vector for subtle wireframe Fresnel silhouette contour.
    float2 cuv = (float2(p) + 0.5f - 0.5f * size) * float2(2.0f, -2.0f) * slope / size.y;
    float3 view_dir = normalize(-(u.fwd.xyz + u.right.xyz * cuv.x + u.up.xyz * cuv.y));

    // Neutral matte studio clay: blend demodulated scene irradiance with soft wrap light.
    float a_lum = max(luma(alb), 0.14f);
    float b_lum = luma(beauty);
    float irrad = clamp(b_lum / a_lum, 0.0f, 2.2f);
    float ndl = saturate(dot(n, normalize(float3(0.45f, 0.78f, 0.43f))) * 0.65f + 0.35f);
    float hemi = mix(0.20f, 0.82f, n.y * 0.5f + 0.5f);
    float ao_proxy = clamp(sqrt(irrad * 0.75f + 0.04f), 0.26f, 1.15f);
    float studio = (0.58f * ndl + 0.42f * hemi) * ao_proxy;
    float shade = mix(studio, irrad * 0.72f + 0.05f, 0.42f);
    float3 clay_rgb = float3(0.32f, 0.305f, 0.285f) * shade;

    float fresnel = pow(saturate(1.0f - abs(dot(n, view_dir))), 3.0f);
    float3 wire_base = clay_rgb * 0.10f + u.wire.rgb * (fresnel * 0.05f);
    float3 wire_rgb = wire_base + u.wire.rgb * (wire_avg * (1.0f + 0.55f * rim_avg));
    float3 norm_rgb = clamp(0.5f * n + 0.5f, 0.0f, 1.0f);
    float3 depth_rgb = float3(1.0f / (1.0f + max(z_avg, 0.0f) * max(u.params.y, 1e-5f)));

    float3 pass_rgb = beauty;
    if (mode == 1u) {
        pass_rgb = wire_rgb;
    } else if (mode == 2u) {
        pass_rgb = clay_rgb;
    } else if (mode == 3u) {
        pass_rgb = norm_rgb;
    } else if (mode == 4u) {
        pass_rgb = alb;
    } else if (mode == 5u) {
        pass_rgb = float3(rough);
    } else if (mode == 6u) {
        pass_rgb = depth_rgb;
    } else if (mode == 7u) {
        float phase = band > 0.0f ? saturate((radius - d_avg) / band)
                                  : fract(max(0.0f, radius - d_avg) * (1.0f / 3.0f));
        float t1 = smoothstep(0.26f, 0.38f, phase);
        float t2 = smoothstep(0.58f, 0.70f, phase);
        float w_wire = 1.0f - t1;
        float w_clay = t1 * (1.0f - t2);
        float w_norm = t2;
        if (band <= 0.0f) {
            float t3 = smoothstep(0.84f, 0.96f, phase);
            w_norm *= (1.0f - t3);
            pass_rgb = w_wire * wire_rgb + w_clay * clay_rgb + w_norm * norm_rgb + t3 * beauty;
        } else {
            pass_rgb = w_wire * wire_rgb + w_clay * clay_rgb + w_norm * norm_rgb;
        }
    }

    float strength = saturate(u.params.z);
    float3 out_rgb = mix(beauty, pass_rgb, inside_avg * strength) + u.edge.rgb * (rim_avg * strength);
    out_rgb = clamp(finite3(out_rgb), 0.0f, 65000.0f);
    dstTex.write(half4(half3(out_rgb), half(alpha)), p);
}
