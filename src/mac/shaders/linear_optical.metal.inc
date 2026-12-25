#include <metal_stdlib>
using namespace metal;
struct Step {
    float4 fraction;
    float threshold, knee, mixWide;
    uint flags;
};

// A lens sees already-associated light, including emission when coverage is
// zero. Signed undershoots stay in the residual, never in the emission field.
inline float3 donor(float3 rgb, constant Step &s) {
    float3 light = max(rgb, 0.0f);
    if (s.threshold == 0) return light;
    float y = dot(light, float3(.2126f, .7152f, .0722f));
    float d = y - s.threshold;
    if (d <= -s.knee) return float3(0);
    float a = d + s.knee;
    float excess = d < s.knee ? a*a / (4.0f*s.knee) : d;
    return light * min(1.0f, excess / y);
}

// U reconstructs an even pixel from [5, 10, 1]/16, odd from [1, 10, 5]/16.
// D = U^T/4, including border folds. Carry D(1) to normalize a partial
// cell on an odd grid. The fourth lane here is area, never scene alpha.
constant float h[6] = {1, 5, 10, 10, 5, 1};
inline float tap(uint k, uint j, uint n) {
    float t = h[k];
    if (k == 2) t += (j == 0 ? 5 : 0) + (j + 1 == n ? 1 : 0);
    if (k == 3) t += (j == 0 ? 1 : 0) + (j + 1 == n ? 5 : 0);
    return t;
}

kernel void optical_reduce(texture2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           constant Step &s [[buffer(0)]],
                           uint2 q [[thread_position_in_grid]], uint2 t [[thread_position_in_threadgroup]],
                           uint2 n [[threads_per_threadgroup]]) {
    // bs_metal_dispatch uses 16x16 groups. Load a two-texel halo for the 6 taps.
    threadgroup float4 tile[36][36];
    threadgroup float4 rows[36][16];
    uint2 base = (q - t)*2;
    uint2 size = uint2(src.get_width(), src.get_height());
    for (uint y = t.y; y < 2*n.y + 4; y += n.y) {
        for (uint x = t.x; x < 2*n.x + 4; x += n.x) {
            uint2 p = base + uint2(x, y) - 2;
            float4 v = 0;
            if (all(p < size)) {
                v = src.read(p);
                if (s.flags & 1) v = float4(donor(v.rgb, s), 1);
            }
            tile[y][x] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint y = t.y; y < 2*n.y + 4; y += n.y) {
        float4 v = 0;
        for (uint i = 0; i < 6; ++i)
            v += tap(i, q.x, dst.get_width())*tile[y][2*t.x + i];
        rows[y][t.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 v = 0;
    for (uint i = 0; i < 6; ++i)
        v += tap(i, q.y, dst.get_height())*rows[2*t.y + i][t.x];
    v *= 1.0f/1024.0f;
    if (s.flags & 2) v.rgb /= v.a;
    dst.write(v, q);
}

inline float3 project(texture2d<float, access::read> low, uint2 q) {
    uint2 b = q/2, a = max(b, uint2(1))-1;
    uint2 c = min(b + 1, uint2(low.get_width(), low.get_height())-1);
    uint x[3] = {a.x, b.x, c.x}, y[3] = {a.y, b.y, c.y};
    float3 e = float3(5, 10, 1), o = float3(1, 10, 5);
    float3 wx = (q.x & 1) ? o : e, wy = (q.y & 1) ? o : e;
    float3 v = 0;
    for (uint j = 0; j < 3; ++j) {
        float3 row = 0;
        for (uint i = 0; i < 3; ++i)
            row += wx[i]*low.read(uint2(x[i], y[j])).rgb;
        v += wy[j]*row;
    }
    return v * (1.0f/256.0f);
}

// No two threads share a destination. Only read neighbours in a different level.
kernel void optical_expand(texture2d<float, access::read> low [[texture(0)]],
                           texture2d<float, access::read_write> fine [[texture(1)]],
                           constant Step &s [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float4 f = fine.read(q);
    float3 wide = project(low, q);
    fine.write(float4(mix(f.rgb/f.a, wide, s.mixWide), 1), q);
}

kernel void optical_scatter(texture2d<float, access::read> low [[texture(0)]],
                            texture2d<half, access::read_write> frame [[texture(1)]],
                            constant Step &s [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    half4 original = frame.read(q);
    float3 c = float3(original.rgb);
    float3 dry = donor(c, s), wet = project(low, q);
    // Tint is a channel-wise scattering probability, not a light multiplier.
    float3 f = s.fraction.rgb;
    float3 rgb = fma(f, wet, fma(-f, dry, c));
    half3 value = half3(clamp(rgb, -65504.0f, 65504.0f));
    original.rgb = select(original.rgb, value, (dry != wet) & (f > 0));
    frame.write(original, q);
}
