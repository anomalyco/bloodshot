#include <metal_stdlib>
using namespace metal;
struct Gaussian {
    uint vertical, transparent, step, pairs, ox, oy;
    float centre;
    float taps[376];
};
static_assert(sizeof(Gaussian) == 1532 && __builtin_offsetof(Gaussian, centre) == 24 &&
    __builtin_offsetof(Gaussian, taps) == 28, "Gaussian ABI");
struct GaussianTg {
    uint transparent, reach, ox, oy, w, h;
    float centre;
    float weights[24];
};
static_assert(sizeof(GaussianTg) == 124 && __builtin_offsetof(GaussianTg, weights) == 28, "GaussianTg ABI");
constexpr sampler edge(coord::pixel, address::clamp_to_edge, filter::linear);
constexpr sampler zero(coord::pixel, address::clamp_to_zero, filter::linear);

kernel void fx_gaussian(texture2d<float, access::sample> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant Gaussian &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    uint2 dst_q = q + uint2(u.ox, u.oy);
    float2 axis = u.vertical ? float2(0,1) : float2(1,0);
    float2 p = float2(dst_q) + 0.5f;
    // On the filtered axis output i is centred at source pixel (i - 1) * step.
    if (u.step > 1) {
        uint axisIndex = u.vertical ? 1 : 0;
        p[axisIndex] = (float(q[axisIndex]) - 1.0f) * u.step + 0.5f;
    }
    float4 sum = (u.transparent ? src.sample(zero,p) : src.sample(edge,p)) * u.centre;
    for (uint i = 0; i < u.pairs; i++) {
        float2 d = axis * u.taps[2*i];
        float4 pair = u.transparent ? src.sample(zero,p-d) + src.sample(zero,p+d)
                                    : src.sample(edge,p-d) + src.sample(edge,p+d);
        sum += pair * u.taps[2*i+1];
    }
    dst.write(sum, dst_q);
}

// SoA threadgroup-tiled unit-step Gaussian for RGBA32Float sources (where repeated filtered
// fetches bottleneck L1 and AoS float4 tiles hit bank conflicts).
kernel void fx_gaussian_tg_h(texture2d<float, access::read> src [[texture(0)]],
                             texture2d<float, access::write> dst [[texture(1)]],
                             constant GaussianTg &u [[buffer(0)]],
                             uint2 tid [[thread_position_in_threadgroup]],
                             uint2 gid [[threadgroup_position_in_grid]]) {
    // 32x4 group, span <= 80, SoA keeps all 32 SIMD lanes conflict-free (5 KB total).
    threadgroup float tr[4][80], tg[4][80], tb[4][80], ta[4][80];
    const uint r = u.reach;
    const uint2 q0 = gid * uint2(32u, 4u);
    const uint2 q = q0 + tid;
    const int sw = int(src.get_width()), sh = int(src.get_height());
    const int sy = int(q.y + u.oy);
    const bool y_oob = sy < 0 || sy >= sh;
    const uint cy = uint(clamp(sy, 0, sh - 1));
    const uint span = 32u + 2u * r;
    for (uint i = tid.x; i < span; i += 32u) {
        const int sx = int(q0.x + u.ox) + int(i) - int(r);
        const float4 v = (u.transparent && (y_oob || sx < 0 || sx >= sw))
            ? float4(0.0f)
            : src.read(uint2(uint(clamp(sx, 0, sw - 1)), cy));
        tr[tid.y][i] = v.r;
        tg[tid.y][i] = v.g;
        tb[tid.y][i] = v.b;
        ta[tid.y][i] = v.a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q.x >= u.w || q.y >= u.h) return;
    const uint c = tid.x + r;
    float sr = tr[tid.y][c] * u.centre, sg = tg[tid.y][c] * u.centre;
    float sb = tb[tid.y][c] * u.centre, sa = ta[tid.y][c] * u.centre;
    for (uint i = 0; i < r; i++) {
        const float w = u.weights[i];
        const uint a = c - (i + 1u), b = c + (i + 1u);
        sr += (tr[tid.y][a] + tr[tid.y][b]) * w;
        sg += (tg[tid.y][a] + tg[tid.y][b]) * w;
        sb += (tb[tid.y][a] + tb[tid.y][b]) * w;
        sa += (ta[tid.y][a] + ta[tid.y][b]) * w;
    }
    dst.write(float4(sr, sg, sb, sa), q + uint2(u.ox, u.oy));
}

kernel void fx_gaussian_tg_v(texture2d<float, access::read> src [[texture(0)]],
                             texture2d<float, access::write> dst [[texture(1)]],
                             constant GaussianTg &u [[buffer(0)]],
                             uint2 tid [[thread_position_in_threadgroup]],
                             uint2 gid [[threadgroup_position_in_grid]]) {
    // 8x32 group, span <= 80, SoA keeps all 32 SIMD lanes conflict-free (10 KB total).
    threadgroup float tr[80][8], tg[80][8], tb[80][8], ta[80][8];
    const uint r = u.reach;
    const uint2 q0 = gid * uint2(8u, 32u);
    const uint2 q = q0 + tid;
    const int sw = int(src.get_width()), sh = int(src.get_height());
    const int sx = int(q.x + u.ox);
    const bool x_oob = sx < 0 || sx >= sw;
    const uint cx = uint(clamp(sx, 0, sw - 1));
    const uint span = 32u + 2u * r;
    for (uint i = tid.y; i < span; i += 32u) {
        const int sy = int(q0.y + u.oy) + int(i) - int(r);
        const float4 v = (u.transparent && (x_oob || sy < 0 || sy >= sh))
            ? float4(0.0f)
            : src.read(uint2(cx, uint(clamp(sy, 0, sh - 1))));
        tr[i][tid.x] = v.r;
        tg[i][tid.x] = v.g;
        tb[i][tid.x] = v.b;
        ta[i][tid.x] = v.a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q.x >= u.w || q.y >= u.h) return;
    const uint c = tid.y + r;
    float sr = tr[c][tid.x] * u.centre, sg = tg[c][tid.x] * u.centre;
    float sb = tb[c][tid.x] * u.centre, sa = ta[c][tid.x] * u.centre;
    for (uint i = 0; i < r; i++) {
        const float w = u.weights[i];
        const uint a = c - (i + 1u), b = c + (i + 1u);
        sr += (tr[a][tid.x] + tr[b][tid.x]) * w;
        sg += (tg[a][tid.x] + tg[b][tid.x]) * w;
        sb += (tb[a][tid.x] + tb[b][tid.x]) * w;
        sa += (ta[a][tid.x] + ta[b][tid.x]) * w;
    }
    dst.write(float4(sr, sg, sb, sa), q + uint2(u.ox, u.oy));
}

kernel void fx_reconstruct(texture2d<float, access::sample> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           constant uint &step [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float2 x = float2(q) / float(step) + 1.0f;
    float2 i = floor(x), t = x - i, s = 1.0f - t;
    float2 w0 = s*s*s / 6.0f, w3 = t*t*t / 6.0f;
    float2 a = w0 + (4.0f - 6.0f*t*t + 3.0f*t*t*t) / 6.0f, b = 1.0f - a;
    float2 lo = i + 0.5f - w0/a, hi = i + 1.5f + w3/b;
    float4 top = mix(src.sample(edge, lo), src.sample(edge, float2(hi.x,lo.y)), b.x);
    float4 bot = mix(src.sample(edge, float2(lo.x,hi.y)), src.sample(edge, hi), b.x);
    dst.write(mix(top, bot, b.y), q);
}
