#include <metal_stdlib>
using namespace metal;
struct Frame {
    float2 center, extent;
    float radius, width, shadow, softness;
    float4 border;
    float2 offset;
};

// Pixel/box intersection is exact on straight edges, even for a subpixel box.
// Only pixels cut by a corner arc integrate strips, along the flatter axis.
inline float coverage(float2 p, float2 h, float r) {
    float2 lo = max(p - 0.5f, -h), hi = min(p + 0.5f, h);
    if (any(hi <= lo)) return 0.0f;
    float area = (hi.x - lo.x) * (hi.y - lo.y);
    float2 c = h - r, d = abs(p) - c;
    if (r == 0.0f || any(d <= -0.5f)) return area;
    float dist = length(max(d, 0.0f)) - r;
    if (dist < -0.708f) return area;
    if (dist > 0.708f) return 0.0f;
    if (d.y > d.x) {
        lo = lo.yx;
        hi = hi.yx;
        c = c.yx;
    }
    float dy = (hi.y - lo.y) / 16.0f, sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float y = max(0.0f, abs(lo.y + (float(i) + 0.5f) * dy) - c.y);
        float x = c.x + sqrt(max(0.0f, (r - y) * (r + y)));
        sum += max(0.0f, min(hi.x, x) - max(lo.x, -x));
    }
    return min(area, sum * dy);
}

inline float silhouette(float2 p, constant Frame &u) {
    float s = u.softness;
    float2 d = abs(p) - u.extent + u.radius;
    float dist = length(max(d, 0.0f)) + min(max(d.x, d.y), 0.0f) - u.radius;
    float reach = max(s, 1.0f);
    float soft = smoothstep(-reach, reach, -dist);
    if (s >= 1.0f) return soft;
    return mix(coverage(p, u.extent, u.radius), soft, s);
}

kernel void fx_frame(texture2d<float, access::read> src [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]],
                     constant Frame &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float2 p = float2(q) + 0.5f - u.center;
    float outer = coverage(p, u.extent, u.radius);
    float4 out = 0;
    if (outer > 0.0f) {
        float ink = 0.0f;
        if (u.width > 0.0f && u.border.a > 0.0f) {
            float inner = coverage(p, u.extent - u.width, max(0.0f, u.radius - u.width));
            ink = max(outer - inner, 0.0f) * u.border.a;
        }
        // Paint over the clip within the ring, then apply outer coverage ONCE.
        out = src.read(q) * (outer - ink) + float4(u.border.rgb, 1.0f) * ink;
    }
    if (u.shadow > 0.0f && out.a < 1.0f)
        out.a += (1.0f - out.a) * u.shadow * silhouette(p - u.offset, u);
    dst.write(out, q);
}
