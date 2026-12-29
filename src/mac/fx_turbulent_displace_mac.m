#import "fx_noise_internal.h"

#pragma GCC visibility push(hidden)

typedef struct {
    BsFxNoise field;
    float p0, p1, s0, s1;
    uint32_t ramp_mode; // 0 off, 1 Y, 2 X
    uint32_t smooth;    // 0 linear, 1 Hermite smoothstep
} BsFxDisplace;

static_assert(sizeof(BsFxDisplace) == 56, "BsFxDisplace must match MSL Displace layout");

static NSString *const kTurbulentDisplace = @
"struct Displace { Field field; float p0, p1, s0, s1; uint ramp_mode, smooth; };\n"
"constexpr sampler edge(coord::pixel, address::clamp_to_edge, filter::linear);\n"
"constexpr sampler zero(coord::pixel, address::clamp_to_zero, filter::linear);\n"
"kernel void fx_turbulent_displace(texture2d<float, access::sample> src [[texture(0)]],\n"
"                                  texture2d<float, access::write> dst [[texture(1)]],\n"
"                                  constant Displace &u [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {\n"
"    float2 p = float2(q) + 0.5f;\n"
"    float strength = 1.0f;\n"
"    if (u.ramp_mode != 0u) {\n"
"        float coord = u.ramp_mode == 2u ? p.x : p.y;\n"
"        float t = clamp((coord - u.p0) / (u.p1 - u.p0), 0.0f, 1.0f);\n"
"        if (u.smooth != 0u) t = t * t * (3.0f - 2.0f * t);\n"
"        strength = u.s0 * (1.0f - t) + u.s1 * t;\n"
"        if (strength == 0.0f) {\n"
"            dst.write(src.read(q), q);\n"
"            return;\n"
"        }\n"
"    }\n"
"    float dx = u.field.x == 0.0f ? 0.0f : u.field.x * fbm(p, u.field, u.field.seed);\n"
"    float dy = u.field.y == 0.0f ? 0.0f : u.field.y * fbm(p, u.field, u.field.seed ^ 0x68bc21ebu);\n"
"    if (u.ramp_mode != 0u && strength != 1.0f) {\n"
"        dx *= strength;\n"
"        dy *= strength;\n"
"    }\n"
"    float2 uv = p + float2(dx, dy);\n"
"    dst.write(u.field.transparent ? src.sample(zero, uv) : src.sample(edge, uv), q);\n"
"}\n";

bool bs_fx_turbulent_displace(BsFx *fx, const float *p) {
    BsFxDisplace u = { .field = bs_fx_noise_params(p) };
    u.field.x = fminf(fmaxf(p[7], -8192), 8192);
    u.field.y = fminf(fmaxf(p[8], -8192), 8192);
    u.field.transparent = p[9] != 0;
    if ((!u.field.x && !u.field.y) || !u.field.octaves) return true;
    const uint32_t mode = p[10] == 1.0f ? 1u : (p[10] == 2.0f ? 2u : 0u);
    if (mode != 0u && isfinite(p[11]) && isfinite(p[12])) {
        const float p0 = fminf(fmaxf(p[11], -65536.0f), 65536.0f);
        const float p1 = fminf(fmaxf(p[12], -65536.0f), 65536.0f);
        const float s0 = isfinite(p[13]) ? fminf(fmaxf(p[13], 0.0f), 1.0f) : 0.0f;
        const float s1 = isfinite(p[14]) ? fminf(fmaxf(p[14], 0.0f), 1.0f) : 0.0f;
        if (fabsf(p1 - p0) > 1e-6f && !(s0 == 1.0f && s1 == 1.0f)) {
            if (s0 == 0.0f && s1 == 0.0f) return true;
            u.ramp_mode = mode;
            u.p0 = p0;
            u.p1 = p1;
            u.s0 = s0;
            u.s1 = s1;
            u.smooth = p[15] != 0.0f ? 1u : 0u;
        }
    }
    static id<MTLComputePipelineState> pipeline;
    static NSString *source;
    if (!source) source = bs_fx_noise_source(kTurbulentDisplace);
    return bs_fx_pass(fx, &pipeline, source, @"fx_turbulent_displace", &u, sizeof(u), fx->src.width, fx->src.height);
}
