#import "fx_noise_internal.h"

#pragma GCC visibility push(hidden)

static NSString *const kTurbulentDisplace = @
"constexpr sampler edge(coord::pixel, address::clamp_to_edge, filter::linear);\n"
"constexpr sampler zero(coord::pixel, address::clamp_to_zero, filter::linear);\n"
"kernel void fx_turbulent_displace(texture2d<float, access::sample> src [[texture(0)]],\n"
"                                  texture2d<float, access::write> dst [[texture(1)]],\n"
"                                  constant Field &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {\n"
"    float2 p = float2(q) + 0.5f;\n"
"    float dx = u.x == 0.0f ? 0.0f : u.x * fbm(p, u, u.seed);\n"
"    float dy = u.y == 0.0f ? 0.0f : u.y * fbm(p, u, u.seed ^ 0x68bc21ebu);\n"
"    float2 uv = p + float2(dx, dy);\n"
"    dst.write(u.transparent ? src.sample(zero, uv) : src.sample(edge, uv), q);\n"
"}\n";

bool bs_fx_turbulent_displace(BsFx *fx, const float *p) {
    BsFxNoise u = bs_fx_noise_params(p);
    u.x = fminf(fmaxf(p[7], -8192), 8192);
    u.y = fminf(fmaxf(p[8], -8192), 8192);
    u.transparent = p[9] != 0;
    if ((!u.x && !u.y) || !u.octaves) return true;
    static id<MTLComputePipelineState> pipeline;
    static NSString *source;
    if (!source) source = bs_fx_noise_source(kTurbulentDisplace);
    return bs_fx_pass(fx, &pipeline, source, @"fx_turbulent_displace", &u, sizeof(u), fx->src.width, fx->src.height);
}
