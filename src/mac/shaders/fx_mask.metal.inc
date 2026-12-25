#include <metal_stdlib>
using namespace metal;
struct Mask {
    float2 center, radius, turn, feather;
    float corner, expansion, opacity;
    uint box, invert;
};

inline float box_distance(float2 p, float2 r, float corner) {
    float2 d = p - (r - corner);
    return length(max(d, 0.0f)) + min(max(d.x, d.y), 0.0f) - corner;
}

// Folded into the first quadrant. A circle scaled by the minor radius
// bounds the distance from below in magnitude. Use it only to reject
// pixels outside the transition; radial distance distorts thin ellipses.
inline float ellipse_distance(float2 p, float2 r, float reach) {
    if (r.x == r.y) return length(p) - r.x;
    if (r.x < r.y) { p = p.yx; r = r.yx; }
    float bound = length(float2(p.x * (r.y / r.x), p.y)) - r.y;
    if (abs(bound) >= reach) return bound;

    // Minimise |p - (a cos theta, b sin theta)|^2. With t = tan(theta/2)
    // its derivative has the sign of this convex quartic on [0,1].
    // Keep the last root, including the two-nearest-points case on the
    // major axis. No division by a vanishing gradient at the centre.
    float ax = r.x * p.x, by = r.y * p.y;
    float k = (r.x - r.y) * (r.x + r.y);
    float lo = 0.0f, hi = 1.0f;
    for (uint i = 0; i < 23; ++i) {
        float t = (lo + hi) * 0.5f, t2 = t * t;
        float f = 2.0f * t * ((ax - k) + (ax + k) * t2) - by * (1.0f - t2 * t2);
        if (f < 0.0f) lo = t; else hi = t;
    }
    float t = (lo + hi) * 0.5f;
    float2 nearest = r * float2(1.0f - t*t, 2.0f*t) / (1.0f + t*t);
    return copysign(length(p - nearest), bound);
}

kernel void fx_mask(texture2d<float, access::read> src [[texture(0)]],
                    texture2d<float, access::write> dst [[texture(1)]],
                    constant Mask &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float coverage = 0.0f;
    if (all(u.radius > 0.0f)) {
        float2 v = float2(q) + 0.5f - u.center;
        float2 p = abs(float2(dot(v, u.turn), dot(v, float2(-u.turn.y, u.turn.x))));
        float reach = abs(u.expansion) + max(u.feather.x, u.feather.y);
        float d = u.box ? box_distance(p, u.radius, u.corner) : ellipse_distance(p, u.radius, reach);
        d -= u.expansion;
        float width = d < 0.0f ? u.feather.x : u.feather.y;
        coverage = smoothstep(-width, width, -d);
    }
    float weight = (u.invert ? 1.0f - coverage : coverage) * u.opacity;
    float4 c = src.read(q) * weight;
    dst.write(c.a > 0.0f ? c : float4(0.0f), q);
}
