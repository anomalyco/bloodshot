#import "fx_noise_internal.h"

#pragma GCC visibility push(hidden)

static NSString *const kFractalNoise = @
"kernel void fx_fractal_noise(texture2d<float, access::read> src [[texture(0)]],\n"
"                             texture2d<float, access::write> dst [[texture(1)]],\n"
"                             constant Field &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {\n"
"    float4 c = src.read(q);\n"
"    if (c.a > 0.0f) {\n"
"        float grey = saturate(0.5f + 0.5f * fbm(float2(q) + 0.5f, u, u.seed));\n"
"        c.rgb = mix(c.rgb, float3(grey * c.a), u.x);\n"
"    }\n"
"    dst.write(c, q);\n"
"}\n";

bool bs_fx_fractal_noise(BsFx *fx, const float *p) {
    BsFxNoise u = bs_fx_noise_params(p);
    u.x = fminf(p[7], 1.0f);
    if (u.x <= 0 || !u.octaves) return true;
    static id<MTLComputePipelineState> pipeline;
    static NSString *source;
    if (!source) source = bs_fx_noise_source(kFractalNoise);
    return bs_fx_pass(fx, &pipeline, source, @"fx_fractal_noise", &u, sizeof(u), fx->src.width, fx->src.height);
}
