#include <metal_stdlib>
using namespace metal;
struct Tap {
    float x;
    float y;
    float weight;
};
struct Directional {
    uint count, transparent;
    Tap taps[336];
};
static_assert(sizeof(Tap) == 12 && __builtin_offsetof(Tap, weight) == 8, "DirectionalTap ABI");
static_assert(sizeof(Directional) == 4040 && __builtin_offsetof(Directional, taps) == 8, "Directional ABI");
constexpr sampler edge(coord::pixel, address::clamp_to_edge, filter::linear);
constexpr sampler zero(coord::pixel, address::clamp_to_zero, filter::linear);

template<bool Transparent>
inline float4 dir_blur_run(texture2d<float, access::sample> src, constant Directional &u, float2 centre) {
    // Four shorter sums limit rounding at long exposures. The last group
    // is padded with zero weights by the host.
    float4 sum[4] = {};
    for (uint i = 0; i < u.count; i += 4) {
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            Tap tap = u.taps[i + j];
            float2 p = centre + float2(tap.x, tap.y);
            float4 c = Transparent ? src.sample(zero, p) : src.sample(edge, p);
            sum[j] += c * tap.weight;
        }
    }
    return (sum[0] + sum[1]) + (sum[2] + sum[3]);
}

kernel void fx_directional_blur(texture2d<float, access::sample> src [[texture(0)]],
                                texture2d<float, access::write> dst [[texture(1)]],
                                constant Directional &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float2 centre = float2(q) + 0.5f;
    float4 out = u.transparent ? dir_blur_run<true>(src, u, centre) : dir_blur_run<false>(src, u, centre);
    dst.write(out, q);
}
