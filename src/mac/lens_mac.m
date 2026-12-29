#import "metal_shared.h"
// MacroLens: a two-pass Metal compute post-pass for bloodshot on Apple Silicon.
//
//   Pass 1 `lens_warp_coc`      Every output pixel casts a ray at the rendered frame, treated as a
//                               physical display plane tilted by R = Rz(roll) * Ry(yaw) * Rx(pitch)
//                               through (0, 0, focal_len). The exact ray-plane hit picks the source
//                               texel (Catmull-Rom, sRGB decoded to linear by the hardware) and its
//                               depth off the focal plane sets the circle of confusion (CoC, px).
//   mip chain                   The linear RGB + CoC texture is box-filtered into mips, so each
//                               bokeh tap reads a footprint as wide as the spacing between taps.
//   Pass 2 `lens_bokeh_resolve` A 64-tap golden-angle (Vogel) disc gather in linear light with
//                               scatter-as-gather weights (a tap counts only where its own CoC
//                               reaches the pixel), so the focal plane stays razor sharp and nothing
//                               sharp leaks into the defocused field. Then the optical vignette, the
//                               upright HUD layer (premultiplied, linear) composited on top, and
//                               linear -> sRGB with screen-static TPDF IGN dither into BGRA8 (or
//                               unquantized, unclamped linear RGBA for RGBA16Float/RGBA32Float).
//
// The device, queue and pipeline compiler are the shared runtime's (metal_shared.h); the library
// is compiled once from the source below and the size-keyed textures are reused across frames.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// Parameter slots (`LensPose.gpu_params` in src/camera/lens.blood writes them in this order).
enum {
    BS_LP_PITCH = 0,
    BS_LP_YAW = 1,
    BS_LP_ROLL = 2,
    BS_LP_ZOOM = 3,
    BS_LP_FOCUS_U = 4,
    BS_LP_FOCUS_V = 5,
    BS_LP_SCREEN_U = 6,
    BS_LP_SCREEN_V = 7,
    BS_LP_FOCAL = 8,
    BS_LP_BOKEH_PX = 9,
    BS_LP_BAND = 10,
    BS_LP_SLOPE = 11,
    BS_LP_VIGNETTE = 12,
    BS_LP_SHEEN = 13,
    BS_LP_HAS_HUD = 14,
};

typedef struct {
    float u[4];    // plane x axis (camera space)
    float v[4];    // plane y axis
    float n[4];    // plane normal
    float a[4];    // focal_len, zoom, aspect, bokeh_px
    float b[4];    // focus_u, focus_v, screen_u, screen_v
    float c[4];    // focus_band, dof_slope, vignette, sheen
    uint32_t d[4]; // width, height, has_hud, float_out
} BsLensGpu;

_Static_assert(sizeof(BsLensGpu) == 112, "BsLensGpu must be 112 bytes");
_Static_assert(offsetof(BsLensGpu, v) == 16, "v offset");
_Static_assert(offsetof(BsLensGpu, n) == 32, "n offset");
_Static_assert(offsetof(BsLensGpu, a) == 48, "a offset");
_Static_assert(offsetof(BsLensGpu, b) == 64, "b offset");
_Static_assert(offsetof(BsLensGpu, c) == 80, "c offset");
_Static_assert(offsetof(BsLensGpu, d) == 96, "d offset");

// With a 32 px cap (exact in RGBA16F), linear mip filtering reaches at most
// ceil(log2(32 * spacing)) = 3. A unit-disc tap moves at most R on either
// axis, plus one texel at the coarsest mip and a pixel for coordinate rounding.
#define BS_LENS_SPACING 0.2215567f
#define BS_LENS_STR_IMPL(x) #x
#define BS_LENS_STR(x) BS_LENS_STR_IMPL(x)
enum {
    BS_LENS_MIN_RADIUS = 5, BS_LENS_MAX_RADIUS = 32,
    BS_LENS_TOP_MIP = 3, BS_LENS_TILE = 32,
    BS_LENS_SUPPORT = BS_LENS_MAX_RADIUS + (1 << BS_LENS_TOP_MIP) + 1,
    BS_LENS_HALO = (BS_LENS_SUPPORT + BS_LENS_TILE - 1) / BS_LENS_TILE,
};
static_assert(BS_LENS_MAX_RADIUS * BS_LENS_SPACING < (1 << BS_LENS_TOP_MIP));
static_assert(BS_LENS_TILE % (1 << BS_LENS_TOP_MIP) == 0);
static_assert(BS_LENS_MIN_RADIUS * BS_LENS_SPACING > 1.0f);

static NSString *const kBsLensMslSource = @
"struct BsLensGpu {\n"
"    float4 u;\n"
"    float4 v;\n"
"    float4 n;\n"
"    float4 a;\n"
"    float4 b;\n"
"    float4 c;\n"
"    uint4 d;\n"
"};\n"
"static_assert(sizeof(BsLensGpu) == 112, \"BsLensGpu ABI\");\n"
"static_assert(__builtin_offsetof(BsLensGpu, v) == 16 && __builtin_offsetof(BsLensGpu, n) == 32 && "
"__builtin_offsetof(BsLensGpu, a) == 48 && __builtin_offsetof(BsLensGpu, b) == 64 && "
"__builtin_offsetof(BsLensGpu, c) == 80 && __builtin_offsetof(BsLensGpu, d) == 96, \"BsLensGpu ABI offsets\");\n"
"\n"
"constexpr sampler lin_clamp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);\n"
"\n"
"// #0A0A0C in linear light: what lies beyond the display edge.\n"
"constant float3 OBSIDIAN = float3(0.0030353f, 0.0030353f, 0.0036765f);\n"
"\n"
"constant float4 kVogel64[64] = {\n"
"    float4(8.83883461e-2f, 0.00000000e+0f, 8.83883461e-2f, 0.0f),\n"
"    float4(-1.12886086e-1f, 1.03412926e-1f, 1.53093114e-1f, 0.0f),\n"
"    float4(1.72789898e-2f, -1.96885601e-1f, 1.97642356e-1f, 0.0f),\n"
"    float4(1.42285705e-1f, 1.85586318e-1f, 2.33853593e-1f, 0.0f),\n"
"    float4(-2.61111587e-1f, -4.61868681e-2f, 2.65165031e-1f, 0.0f),\n"
"    float4(2.47347668e-1f, -1.57342404e-1f, 2.93150991e-1f, 0.0f),\n"
"    float4(-8.27326477e-2f, 3.07762593e-1f, 3.18688720e-1f, 0.0f),\n"
"    float4(-1.57781005e-1f, -3.03797066e-1f, 3.42326611e-1f, 0.0f),\n"
"    float4(3.42321157e-1f, 1.25014856e-1f, 3.64434481e-1f, 0.0f),\n"
"    float4(-3.56127948e-1f, 1.47004679e-1f, 3.85275871e-1f, 0.0f),\n"
"    float4(1.71677098e-1f, -3.66864353e-1f, 4.05046284e-1f, 0.0f),\n"
"    float4(1.26865238e-1f, 4.04465973e-1f, 4.23895627e-1f, 0.0f),\n"
"    float4(-3.82373393e-1f, -2.21592173e-1f, 4.41941738e-1f, 0.0f),\n"
"    float4(4.48566824e-1f, -9.86170396e-2f, 4.59279329e-1f, 0.0f),\n"
"    float4(-2.73752779e-1f, 3.89386594e-1f, 4.75985825e-1f, 0.0f),\n"
"    float4(-6.32441491e-2f, -4.88044739e-1f, 4.92125481e-1f, 0.0f),\n"
"    float4(3.88252854e-1f, 3.27218950e-1f, 5.07752419e-1f, 0.0f),\n"
"    float4(-5.22465944e-1f, 2.16062758e-2f, 5.22912502e-1f, 0.0f),\n"
"    float4(3.81098419e-1f, -3.79244655e-1f, 5.37645340e-1f, 0.0f),\n"
"    float4(-2.54964456e-2f, 5.51395893e-1f, 5.51985025e-1f, 0.0f),\n"
"    float4(-3.62617105e-1f, -4.34535801e-1f, 5.65961599e-1f, 0.0f),\n"
"    float4(5.74425042e-1f, 7.72876814e-2f, 5.79601169e-1f, 0.0f),\n"
"    float4(-4.86708939e-1f, 3.38639796e-1f, 5.92927039e-1f, 0.0f),\n"
"    float4(1.32996708e-1f, -5.91184735e-1f, 6.05960011e-1f, 0.0f),\n"
"    float4(3.07617158e-1f, 5.36827922e-1f, 6.18718445e-1f, 0.0f),\n"
"    float4(-6.01358533e-1f, -1.91847205e-1f, 6.31219029e-1f, 0.0f),\n"
"    float4(5.84141612e-1f, -2.69890904e-1f, 6.43476903e-1f, 0.0f),\n"
"    float4(-2.53062993e-1f, 6.04687214e-1f, 6.55505538e-1f, 0.0f),\n"
"    float4(-2.25857258e-1f, -6.27933919e-1f, 6.67317390e-1f, 0.0f),\n"
"    float4(6.00977182e-1f, 3.15854251e-1f, 6.78923786e-1f, 0.0f),\n"
"    float4(-6.67532682e-1f, 1.75961733e-1f, 6.90335035e-1f, 0.0f),\n"
"    float4(3.79428744e-1f, -5.90102792e-1f, 7.01560736e-1f, 0.0f),\n"
"    float4(1.20701097e-1f, 7.02313125e-1f, 7.12609649e-1f, 0.0f),\n"
"    float4(-5.72009027e-1f, -4.42993462e-1f, 7.23489821e-1f, 0.0f),\n"
"    float4(7.31701791e-1f, -6.06218800e-2f, 7.34208763e-1f, 0.0f),\n"
"    float4(-5.05758941e-1f, 5.46713233e-1f, 7.44773448e-1f, 0.0f),\n"
"    float4(3.68232187e-3f, -7.55181432e-1f, 7.55190372e-1f, 0.0f),\n"
"    float4(5.14306188e-1f, 5.66945076e-1f, 7.65465558e-1f, 0.0f),\n"
"    float4(-7.72294998e-1f, -7.15745986e-2f, 7.75604606e-1f, 0.0f),\n"
"    float4(6.25786424e-1f, -4.74951416e-1f, 7.85612822e-1f, 0.0f),\n"
"    float4(-1.42379269e-1f, 7.82649815e-1f, 7.95495152e-1f, 0.0f),\n"
"    float4(-4.28885013e-1f, -6.81538880e-1f, 8.05256188e-1f, 0.0f),\n"
"    float4(7.85920441e-1f, 2.15387046e-1f, 8.14900279e-1f, 0.0f),\n"
"    float4(-7.33485043e-1f, 3.76413524e-1f, 8.24431598e-1f, 0.0f),\n"
"    float4(2.89860845e-1f, -7.81852424e-1f, 8.33854020e-1f, 0.0f),\n"
"    float4(3.17912191e-1f, 7.80941367e-1f, 8.43171120e-1f, 0.0f),\n"
"    float4(-7.70264208e-1f, -3.65041852e-1f, 8.52386355e-1f, 0.0f),\n"
"    float4(8.23263168e-1f, -2.53821373e-1f, 8.61503065e-1f, 0.0f),\n"
"    float4(-4.40150440e-1f, 7.51052678e-1f, 8.70524287e-1f, 0.0f),\n"
"    float4(-1.84650064e-1f, -8.59849870e-1f, 8.79452944e-1f, 0.0f),\n"
"    float4(7.24181354e-1f, 5.14416039e-1f, 8.88291895e-1f, 0.0f),\n"
"    float4(-8.90156507e-1f, 1.10945404e-1f, 8.97043765e-1f, 0.0f),\n"
"    float4(5.87049127e-1f, -6.89699829e-1f, 9.05711055e-1f, 0.0f),\n"
"    float4(3.33266184e-2f, 9.13688600e-1f, 9.14296150e-1f, 0.0f),\n"
"    float4(-6.47731721e-1f, -6.57271743e-1f, 9.22801435e-1f, 0.0f),\n"
"    float4(9.30014491e-1f, 4.75456901e-2f, 9.31229055e-1f, 0.0f),\n"
"    float4(-7.24318981e-1f, 5.98476827e-1f, 9.39581037e-1f, 0.0f),\n"
"    float4(1.30968973e-1f, -9.38767612e-1f, 9.47859406e-1f, 0.0f),\n"
"    float4(5.42210042e-1f, 7.87445664e-1f, 9.56066132e-1f, 0.0f),\n"
"    float4(-9.39650416e-1f, -2.16204986e-1f, 9.64203060e-1f, 0.0f),\n"
"    float4(8.45933735e-1f, -4.79279250e-1f, 9.72271800e-1f, 0.0f),\n"
"    float4(-3.02486151e-1f, 9.32437479e-1f, 9.80274200e-1f, 0.0f),\n"
"    float4(-4.10102487e-1f, -8.99098635e-1f, 9.88211751e-1f, 0.0f),\n"
"    float4(9.16978121e-1f, 3.89022589e-1f, 9.96086061e-1f, 0.0f)\n"
"};\n"

"\n"
"// Catmull-Rom bicubic in 9 bilinear taps: stays crisp at ~1:1 resampling.\n"
"inline float3 sample_cr(texture2d<float, access::sample> tex, float2 uv, float2 size) {\n"
"    float2 sp = uv * size;\n"
"    float2 t1 = floor(sp - 0.5f) + 0.5f;\n"
"    float2 f = sp - t1;\n"
"    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));\n"
"    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);\n"
"    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));\n"
"    float2 w3 = f * f * (-0.5f + 0.5f * f);\n"
"    float2 w12 = w1 + w2;\n"
"    float2 t12 = (t1 + w2 / w12) / size;\n"
"    float2 t0 = (t1 - 1.0f) / size;\n"
"    float2 t3 = (t1 + 2.0f) / size;\n"
"    float3 r = float3(0.0f);\n"
"    r += tex.sample(lin_clamp, float2(t0.x, t0.y), level(0.0f)).rgb * (w0.x * w0.y);\n"
"    r += tex.sample(lin_clamp, float2(t12.x, t0.y), level(0.0f)).rgb * (w12.x * w0.y);\n"
"    r += tex.sample(lin_clamp, float2(t3.x, t0.y), level(0.0f)).rgb * (w3.x * w0.y);\n"
"    r += tex.sample(lin_clamp, float2(t0.x, t12.y), level(0.0f)).rgb * (w0.x * w12.y);\n"
"    r += tex.sample(lin_clamp, float2(t12.x, t12.y), level(0.0f)).rgb * (w12.x * w12.y);\n"
"    r += tex.sample(lin_clamp, float2(t3.x, t12.y), level(0.0f)).rgb * (w3.x * w12.y);\n"
"    r += tex.sample(lin_clamp, float2(t0.x, t3.y), level(0.0f)).rgb * (w0.x * w3.y);\n"
"    r += tex.sample(lin_clamp, float2(t12.x, t3.y), level(0.0f)).rgb * (w12.x * w3.y);\n"
"    r += tex.sample(lin_clamp, float2(t3.x, t3.y), level(0.0f)).rgb * (w3.x * w3.y);\n"
"    return max(r, float3(0.0f));\n"
"}\n"
"\n"
"kernel void lens_warp_coc(\n"
"    texture2d<float, access::sample> src [[texture(0)]],\n"
"    texture2d<float, access::write> mid [[texture(1)]],\n"
"    constant BsLensGpu &p [[buffer(0)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") {\n"
"    uint W = p.d.x;\n"
"    uint H = p.d.y;\n"
"    if (gid.x >= W || gid.y >= H) return;\n"
"    float2 size = float2(float(W), float(H));\n"
"    float f = p.a.x;\n"
"    float zoom = p.a.y;\n"
"    float asp = p.a.z;\n"
"    float bokeh = p.a.w;\n"
"    float ou = (float(gid.x) + 0.5f) / size.x;\n"
"    float ov = (float(gid.y) + 0.5f) / size.y;\n"
"    float3 d = float3((ou - p.b.z) * asp, ov - p.b.w, f);\n"
"    float3 N = p.n.xyz;\n"
"    float dn = dot(d, N);\n"
"    float3 col = OBSIDIAN;\n"
"    float coc = bokeh;\n"
"    if (dn > 1.0e-5f) {\n"
"        float3 P0 = float3(0.0f, 0.0f, f);\n"
"        float t = dot(P0, N) / dn;\n"
"        float3 h = d * t;\n"
"        float3 r = h - P0;\n"
"        float a = dot(r, p.u.xyz);\n"
"        float b = dot(r, p.v.xyz);\n"
"        float2 uv = float2(p.b.x + a / (asp * zoom), p.b.y + b / zoom);\n"
"        float dz = h.z - f;\n"
"        coc = clamp((abs(dz) - p.c.x) * p.c.y, 0.0f, 1.0f) * bokeh;\n"
"        // Anti-aliased display edge: inside distance in output pixels (~1 px ramp).\n"
"        float2 px = uv * size;\n"
"        float inside = min(min(px.x, size.x - px.x), min(px.y, size.y - px.y));\n"
"        float edge = clamp(inside * zoom / max(t, 0.05f) + 0.5f, 0.0f, 1.0f);\n"
"        if (edge > 0.0f) {\n"
"            float3 c = sample_cr(src, uv, size);\n"
"            col = mix(OBSIDIAN, c, edge);\n"
"            // A faint diagonal specular sheen lying on the glass, defocused with it.\n"
"            if (p.c.w > 0.0f) {\n"
"                float s = (a * 0.62f + b * 0.78f + 0.18f) / 0.34f;\n"
"                col += float3(p.c.w * 0.16f * exp(-s * s) * edge);\n"
"            }\n"
"        }\n"
"    }\n"
"    mid.write(float4(col, coc), gid);\n"
"}\n"
"\n"
"inline uint lens_out_mask(float2 gp, float2 size, constant BsLensGpu &p) {\n"
"    float f = p.a.x, zoom = p.a.y, asp = p.a.z;\n"
"    float3 d = float3((gp.x / size.x - p.b.z) * asp, gp.y / size.y - p.b.w, f);\n"
"    float dn = dot(d, p.n.xyz);\n"
"    if (dn <= 1.0e-5f) return 15u;\n"
"    float3 P0 = float3(0.0f, 0.0f, f);\n"
"    float t = dot(P0, p.n.xyz) / dn;\n"
"    float3 r = d * t - P0;\n"
"    float2 px = float2(p.b.x + dot(r, p.u.xyz) / (asp * zoom), p.b.y + dot(r, p.v.xyz) / zoom) * size;\n"
"    float pad = 0.5f * max(t, 0.05f) / zoom + 1.0f;\n"
"    return (px.x < -pad ? 1u : 0u) | (px.x > size.x + pad ? 2u : 0u)\n"
"         | (px.y < -pad ? 4u : 0u) | (px.y > size.y + pad ? 8u : 0u);\n"
"}\n"
"\n"
"inline void lens_resolve_pixel(texture2d<half, access::sample> mid, texture2d<float, access::read> hud,\n"
"                               texture2d<float, access::write> dst, constant BsLensGpu &p, uint2 gid) {\n"
"    uint W = p.d.x;\n"
"    uint H = p.d.y;\n"
"    if (gid.x >= W || gid.y >= H) return;\n"
"    float3 col;\n"
"    float4 h = float4(0.0f);\n"
"    bool hud_opaque = false;\n"
"    if (p.d.z != 0u) {\n"
"        h = hud.read(gid);\n"
"        if (h.a >= 1.0f) { col = h.rgb; hud_opaque = true; }\n"
"    }\n"
"    if (!hud_opaque) {\n"
"        float2 size = float2(float(W), float(H));\n"
"        float2 uv = (float2(gid) + 0.5f) / size;\n"
"        float4 c0 = float4(mid.read(gid, 0));\n"
"        float R = c0.a;\n"
"        col = c0.rgb;\n"
"        if (R >= 0.5f) {\n"
"            float spacing = R * " BS_LENS_STR(BS_LENS_SPACING) ";\n"
"            float lod = spacing <= 1.0f ? 0.0f : clamp(log2(spacing), 0.0f, 6.0f);\n"
"            bool skip = false;\n"
"            if (all(abs(c0.rgb - float3(half3(OBSIDIAN))) <= 1.0e-5f)) {\n"
"                float2 gc = float2(gid) + 0.5f;\n"
"                float reach = R + float(1u << uint(ceil(lod))) + 2.0f;\n"
"                uint m = lens_out_mask(clamp(gc + float2(-reach, -reach), 0.0f, size), size, p)\n"
"                       & lens_out_mask(clamp(gc + float2( reach, -reach), 0.0f, size), size, p)\n"
"                       & lens_out_mask(clamp(gc + float2(-reach,  reach), 0.0f, size), size, p)\n"
"                       & lens_out_mask(clamp(gc + float2( reach,  reach), 0.0f, size), size, p);\n"
"                skip = m != 0u;\n"
"            }\n"
"            if (!skip) {\n"
"                float3 acc = c0.rgb;\n"
"                float wsum = 1.0f;\n"
"                float2 r_uv = (1.0f / size) * R;\n"
"                for (int i = 0; i < 64; i++) {\n"
"                    float4 v = kVogel64[i];\n"
"                    float r = R * v.z;\n"
"                    half4 sh = mid.sample(lin_clamp, uv + v.xy * r_uv, level(lod));\n"
"                    // Scatter-as-gather: a tap lands here only if its own disc reaches this pixel.\n"
"                    float w = smoothstep(r - 1.0f, r + 1.0f, float(sh.a));\n"
"                    acc += float3(sh.rgb) * w;\n"
"                    wsum += w;\n"
"                }\n"
"                col = acc / wsum;\n"
"            }\n"
"        }\n"
"        if (p.c.z > 0.0f) {\n"
"            float asp = p.a.z;\n"
"            float2 q = (uv - 0.5f) * float2(asp, 1.0f);\n"
"            float dn = length(q) / length(float2(asp, 1.0f) * 0.5f);\n"
"            float k = smoothstep(0.30f, 1.08f, dn);\n"
"            col *= 1.0f - p.c.z * k * k;\n"
"        }\n"
"        if (p.d.z != 0u) col = h.rgb + (1.0f - h.a) * col;\n"
"    }\n"
"    if (p.d.w != 0u) {\n"
"        // Stay in linear light (unclamped above 1.0) for the float canvas; film_output encodes once.\n"
"        dst.write(float4(col, 1.0f), gid);\n"
"        return;\n"
"    }\n"
"    float delta = bs_tpdf(gid);\n"
"    float r8 = clamp(floor(bs_lin_to_srgb(col.r) * 255.0f + delta + 0.5f), 0.0f, 255.0f) * (1.0f / 255.0f);\n"
"    float g8 = clamp(floor(bs_lin_to_srgb(col.g) * 255.0f + delta + 0.5f), 0.0f, 255.0f) * (1.0f / 255.0f);\n"
"    float b8 = clamp(floor(bs_lin_to_srgb(col.b) * 255.0f + delta + 0.5f), 0.0f, 255.0f) * (1.0f / 255.0f);\n"
"    dst.write(float4(r8, g8, b8, 1.0f), gid);\n"
"}\n"
"\n"
"kernel void lens_bokeh_resolve(\n"
"    texture2d<half, access::sample> mid [[texture(0)]],\n"
"    texture2d<float, access::read> hud [[texture(1)]],\n"
"    texture2d<float, access::write> dst [[texture(2)]],\n"
"    constant BsLensGpu &p [[buffer(0)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") {\n"
"    lens_resolve_pixel(mid, hud, dst, p, gid);\n"
"}\n";

static NSString *bs_msl_lens_cache(void) {
    static const char k_msl[] = {
#embed "shaders/lens_cache.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

typedef struct {
    pthread_mutex_t mu;
    char err[BS_ERR_CAP];
    id<MTLComputePipelineState> warp, resolve, changes, reuse;
    BsSharedTex src, hud, dst;
    id<MTLTexture> mid;
} BsLensState;
static BsLensState g_lens = { .mu = PTHREAD_MUTEX_INITIALIZER };

// Copies the last MacroLens error into `out` and returns the number of bytes written.
BLOODSHOT_EXPORT uint64_t bloodshot_lens_last_error(uint8_t *out_ptr, uint64_t out_len) {
    pthread_mutex_lock(&g_lens.mu);
    const uint64_t n = bs_err_copy(g_lens.err, sizeof(g_lens.err), out_ptr, out_len);
    pthread_mutex_unlock(&g_lens.mu);
    return n;
}

static NSString *lens_msl(void) {
    static NSString *src = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ src = [bs_metal_msl_common() stringByAppendingString:kBsLensMslSource]; });
    return src;
}

static bool lens_ensure_pipelines(void) {
    if (!g_lens.warp || !g_lens.resolve) {
        static NSString *const names[2] = { @"lens_warp_coc", @"lens_bokeh_resolve" };
        id<MTLComputePipelineState> built[2] = { nil, nil };
        if (!bs_metal_compile_pipelines(lens_msl(), "lens", names, 2, built, g_lens.err, sizeof(g_lens.err)))
            return false;
        g_lens.warp = built[0];
        g_lens.resolve = built[1];
    }
    return g_lens.warp && g_lens.resolve && bs_metal_queue();
}

static bool lens_ensure_mid(uint32_t w, uint32_t h) {
    if (g_lens.mid && g_lens.mid.width == w && g_lens.mid.height == h) return true;
    NSUInteger mips = 1u;
    for (uint32_t m = (w > h ? w : h); m > 1u && mips < 8u; m >>= 1u)
        mips++;
    g_lens.mid = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, mips);
    if (!g_lens.mid) bs_err_set(g_lens.err, sizeof(g_lens.err), "failed allocating MacroLens mid texture");
    return g_lens.mid != nil;
}

static bool lens_ensure_textures(uint32_t w, uint32_t h) {
    if (!lens_ensure_mid(w, h)) return false;
    if (bs_shared_tex_ensure(&g_lens.src, MTLPixelFormatBGRA8Unorm_sRGB, w, h, MTLTextureUsageShaderRead)
        && bs_shared_tex_ensure(&g_lens.hud, MTLPixelFormatBGRA8Unorm_sRGB, w, h, MTLTextureUsageShaderRead)
        && bs_shared_tex_ensure(&g_lens.dst, MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderWrite)) {
        return true;
    }
    bs_err_set(g_lens.err, sizeof(g_lens.err), "failed allocating MacroLens shared textures");
    return false;
}

static inline float lens_finite(float v, float fallback) {
    return isfinite(v) ? v : fallback;
}

static void lens_fill_gpu(BsLensGpu *g, const float *pp, uint32_t w, uint32_t h) {
    const float d2r = 0.017453292519943295f;
    const float pitch = lens_finite(pp[BS_LP_PITCH], 0.0f) * d2r;
    const float yaw = lens_finite(pp[BS_LP_YAW], 0.0f) * d2r;
    const float roll = lens_finite(pp[BS_LP_ROLL], 0.0f) * d2r;
    const float cx = cosf(pitch), sx = sinf(pitch);
    const float cy = cosf(yaw), sy = sinf(yaw);
    const float cz = cosf(roll), sz = sinf(roll);
    // M = Rz * Ry * Rx; U, V, N are its columns.
    memset(g, 0, sizeof(*g));
    g->u[0] = cz * cy;
    g->u[1] = sz * cy;
    g->u[2] = -sy;
    g->v[0] = cz * sy * sx - sz * cx;
    g->v[1] = sz * sy * sx + cz * cx;
    g->v[2] = cy * sx;
    g->n[0] = cz * sy * cx + sz * sx;
    g->n[1] = sz * sy * cx - cz * sx;
    g->n[2] = cy * cx;
    float zoom = lens_finite(pp[BS_LP_ZOOM], 1.0f);
    if (zoom < 0.05f) zoom = 0.05f;
    float focal = lens_finite(pp[BS_LP_FOCAL], 1.9f);
    if (focal < 0.2f) focal = 0.2f;
    float bokeh = lens_finite(pp[BS_LP_BOKEH_PX], 0.0f);
    if (bokeh < 0.0f) bokeh = 0.0f;
    if (bokeh > 96.0f) bokeh = 96.0f;
    g->a[0] = focal;
    g->a[1] = zoom;
    g->a[2] = (float)w / (float)h;
    g->a[3] = bokeh;
    g->b[0] = lens_finite(pp[BS_LP_FOCUS_U], 0.5f);
    g->b[1] = lens_finite(pp[BS_LP_FOCUS_V], 0.5f);
    g->b[2] = lens_finite(pp[BS_LP_SCREEN_U], 0.5f);
    g->b[3] = lens_finite(pp[BS_LP_SCREEN_V], 0.5f);
    g->c[0] = fmaxf(lens_finite(pp[BS_LP_BAND], 0.07f), 0.0f);
    g->c[1] = fmaxf(lens_finite(pp[BS_LP_SLOPE], 2.6f), 0.0f);
    g->c[2] = fminf(fmaxf(lens_finite(pp[BS_LP_VIGNETTE], 0.0f), 0.0f), 1.0f);
    g->c[3] = fminf(fmaxf(lens_finite(pp[BS_LP_SHEEN], 0.0f), 0.0f), 1.0f);
    g->d[0] = w;
    g->d[1] = h;
    g->d[2] = (pp[BS_LP_HAS_HUD] > 0.5f) ? 1u : 0u;
}

static MTLSize lens_grid(uint32_t w, uint32_t h) {
    return MTLSizeMake((w + BS_LENS_TILE - 1) / BS_LENS_TILE, (h + BS_LENS_TILE - 1) / BS_LENS_TILE, 1);
}

// This library and its private storage are optional. Failure here leaves the
// ordinary resolve usable, without publishing a partial reference.
static bool lens_cache_prepare(BsLensCache *cache, uint32_t w, uint32_t h) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *src = [lens_msl() stringByAppendingFormat:
            @"\nconstant uint kTile = %d, kTopMip = %d;\nconstant int kHalo = %d;\n%@",
            BS_LENS_TILE, BS_LENS_TOP_MIP, BS_LENS_HALO, bs_msl_lens_cache()];
        char err[BS_ERR_CAP];
        g_lens.changes = bs_metal_compile_pipeline(src, @"lens_mark_changes", err, sizeof(err));
        g_lens.reuse = bs_metal_compile_pipeline(src, @"lens_reuse_resolve", err, sizeof(err));
    });
    if (!g_lens.changes || !g_lens.reuse) return false;
    if (cache->mid && cache->resolved && cache->dirty && cache->mid.width == w && cache->mid.height == h) return true;
    const MTLSize grid = lens_grid(w, h);
    cache->dirty = [bs_metal_device() newBufferWithLength:grid.width * grid.height * sizeof(uint32_t)
                                                 options:MTLResourceStorageModePrivate];
    cache->mid = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                  g_lens.mid.mipmapLevelCount);
    cache->resolved = bs_metal_texture(MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderRead, 1u);
    return cache->mid && cache->resolved && cache->dirty;
}

static bool lens_cache_eligible(const BsLensGpu *g, id<MTLTexture> hud, id<MTLTexture> dst, uint32_t flags) {
    // The 2x2 comparisons and mip-to-tile mapping require dimensions divisible
    // by 2^topMip. Gate on 1080p+ mip-generating shutter captures where bokeh dominates.
    const uint32_t align = (1u << BS_LENS_TOP_MIP) - 1u;
    return (uint64_t)g->d[0] * g->d[1] >= 1920uLL * 1080uLL
        && (g->d[0] & align) == 0u && (g->d[1] & align) == 0u && !hud && !g->d[2]
        && dst.pixelFormat == MTLPixelFormatBGRA8Unorm && g_lens.mid.mipmapLevelCount > BS_LENS_TOP_MIP
        && g->a[3] >= BS_LENS_MIN_RADIUS && g->a[3] <= BS_LENS_MAX_RADIUS
        && (flags & (BS_BLUR_FIRST | BS_BLUR_LAST)) != (BS_BLUR_FIRST | BS_BLUR_LAST);
}

typedef struct {
    id<MTLCommandBuffer> cb;
    id<MTLTexture> src_srgb, hud_srgb, dst_unorm;
    const BsLensGpu *gpu;
    uint32_t width, height;
    bool need_buf_barrier, record;
    BsLensCache *cache;
    char *err_buf;
    size_t err_cap;
} BsLensEncodeSpec;

// Encodes the warp, the bokeh mips and the resolve onto `s->cb`. False, with the reason in
// `s->err_buf`, when Metal will not hand out an encoder: the pass is then not on `s->cb` at all.
static bool lens_encode_locked(const BsLensEncodeSpec *s) {
    id<MTLTexture> mid = s->record ? s->cache->mid : g_lens.mid;
    const bool replay = s->cache && !s->record;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(s->cb, "MacroLens warp", s->err_buf, s->err_cap);
    if (!ce) return false;
    if (s->need_buf_barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:g_lens.warp];
    [ce setTexture:s->src_srgb atIndex:0];
    [ce setTexture:mid atIndex:1];
    [ce setBytes:s->gpu length:sizeof(*s->gpu) atIndex:0];
    bs_metal_dispatch(ce, s->width, s->height);

    if (mid.mipmapLevelCount > 1u && s->gpu->a[3] * BS_LENS_SPACING > 1.0f) {
        id<MTLBlitCommandEncoder> be = bs_metal_blit(s->cb, "MacroLens mipmap", s->err_buf, s->err_cap);
        if (!be) return false;
        [be generateMipmapsForTexture:mid];
        if (replay) [be fillBuffer:s->cache->dirty range:NSMakeRange(0, s->cache->dirty.length) value:0];
        [be endEncoding];
    }

    id<MTLComputeCommandEncoder> re = bs_metal_compute(s->cb, "MacroLens resolve", s->err_buf, s->err_cap);
    if (!re) return false;
    if (replay) {
        [re setComputePipelineState:g_lens.changes];
        [re setTexture:mid atIndex:0];
        [re setTexture:s->cache->mid atIndex:1];
        [re setBuffer:s->cache->dirty offset:0 atIndex:0];
        [re dispatchThreadgroups:lens_grid(s->width, s->height) threadsPerThreadgroup:MTLSizeMake(BS_LENS_TILE / 2, BS_LENS_TILE / 2, 1)];
        [re memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [re setComputePipelineState:replay ? g_lens.reuse : g_lens.resolve];
    if (replay) {
        [re setTexture:s->cache->resolved atIndex:3];
        [re setBuffer:s->cache->dirty offset:0 atIndex:1];
    }
    [re setTexture:mid atIndex:0];
    [re setTexture:((s->gpu->d[2] != 0u && s->hud_srgb) ? s->hud_srgb : s->src_srgb) atIndex:1];
    [re setTexture:s->dst_unorm atIndex:2];
    [re setBytes:s->gpu length:sizeof(*s->gpu) atIndex:0];
    if (!bs_metal_dispatch(re, s->width, s->height)) return false;
    if (s->record) {
        // Keep the post-warp chain untouched. Subsequent samples use g_lens.mid.
        id<MTLBlitCommandEncoder> be = bs_metal_blit(s->cb, "MacroLens shutter reference", s->err_buf, s->err_cap);
        if (!be) return false;
        [be copyFromTexture:s->dst_unorm sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(s->width, s->height, 1) toTexture:s->cache->resolved
           destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [be endEncoding];
        s->cache->source = s->cb;
    }
    return true;
}

bool bs_lens_encode_tex(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> src_srgb,
    id<MTLTexture> hud_srgb,
    id<MTLTexture> dst_unorm,
    uint32_t width,
    uint32_t height,
    const float *params,
    bool need_buf_barrier,
    BsLensCache *cache,
    uint32_t blur_flags,
    char *err_buf,
    size_t err_cap
) {
    if (cache && (!params || !width || !height)) *cache = (BsLensCache){0};
    if (width == 0u || height == 0u) return true;
    if (!params) {
        bs_err_set(err_buf, err_cap, "MacroLens params pointer is NULL");
        return false;
    }
    pthread_mutex_lock(&g_lens.mu);
    bool ok = lens_ensure_pipelines() && lens_ensure_mid(width, height);
    if (ok) {
        BsLensGpu g;
        lens_fill_gpu(&g, params, width, height);
        g.d[3] = (dst_unorm.pixelFormat == MTLPixelFormatRGBA16Float
                  || dst_unorm.pixelFormat == MTLPixelFormatRGBA32Float) ? 1u : 0u;
        const bool first = (blur_flags & BS_BLUR_FIRST) != 0u;
        BsLensCache *use = NULL;
        if (cache && (!lens_cache_eligible(&g, hud_srgb, dst_unorm, blur_flags)
                      || (first && !lens_cache_prepare(cache, width, height)))) {
            *cache = (BsLensCache){0};
        } else if (cache && first) {
            memcpy(cache->params, params, sizeof(cache->params));
            use = cache;
        } else if (cache && cache->source && cache->source.status == MTLCommandBufferStatusCompleted
                   && cache->source.commandQueue == cb.commandQueue && !memcmp(cache->params, params, sizeof(cache->params))) {
            use = cache;
        }
        const BsLensEncodeSpec spec = {
            .cb = cb, .src_srgb = src_srgb, .hud_srgb = hud_srgb, .dst_unorm = dst_unorm,
            .gpu = &g, .width = width, .height = height, .need_buf_barrier = need_buf_barrier,
            .cache = use, .record = first && use, .err_buf = err_buf, .err_cap = err_cap,
        };
        ok = lens_encode_locked(&spec);
    } else {
        bs_err_set(err_buf, err_cap, g_lens.err);
    }
    if (cache && !ok) *cache = (BsLensCache){0};
    else if (cache && (blur_flags & BS_BLUR_LAST)) cache->source = nil;
    pthread_mutex_unlock(&g_lens.mu);
    return ok;
}

// Applies MacroLens in place on tightly packed premultiplied BGRA8 `bgra` (`width x height`, the
// opaque base layer). When params[BS_LP_HAS_HUD] is set, `hud` (same size, rendered on a
// transparent clear) is composited upright over the lensed frame. Returns 1 on success.
// Blood lowers each `[T]` / `mut [T]` argument to `(T *ptr, uint64_t len)`.
BLOODSHOT_EXPORT uint64_t bloodshot_lens_apply_bgra_slice(
    uint8_t *bgra_ptr,
    uint64_t bgra_len,
    const uint8_t *hud_ptr,
    uint64_t hud_len,
    uint32_t width,
    uint32_t height,
    const float *params_ptr,
    uint64_t params_len
) {
    if (width == 0u || height == 0u) return 1uLL;
    const uint64_t need = (width <= 16384u && height <= 16384u) ? (uint64_t)width * (uint64_t)height * 4uLL : 0uLL;
    pthread_mutex_lock(&g_lens.mu);
    uint64_t ok = 0uLL;
    @autoreleasepool {
        if (!need) {
            bs_err_set(g_lens.err, sizeof(g_lens.err), "MacroLens frame dimensions exceed 16384");
        } else if (!bgra_ptr || bgra_len < need) {
            bs_err_set(g_lens.err, sizeof(g_lens.err), "MacroLens BGRA slice shorter than width * height * 4");
        } else if (!params_ptr || params_len < (uint64_t)BS_LP_COUNT) {
            bs_err_set(g_lens.err, sizeof(g_lens.err), "MacroLens params slice shorter than 16 floats");
        } else if (params_ptr[BS_LP_HAS_HUD] > 0.5f && (!hud_ptr || hud_len < need)) {
            bs_err_set(g_lens.err, sizeof(g_lens.err), "MacroLens HUD slice shorter than width * height * 4");
        } else if (lens_ensure_pipelines() && lens_ensure_textures(width, height)) {
            BsLensGpu g;
            lens_fill_gpu(&g, params_ptr, width, height);
            const MTLRegion region = MTLRegionMake2D(0, 0, width, height);
            bs_shared_tex_upload(&g_lens.src, bgra_ptr, region);
            if (g.d[2] != 0u) bs_shared_tex_upload(&g_lens.hud, hud_ptr, region);
            id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
            const BsLensEncodeSpec spec = {
                .cb = cb, .src_srgb = g_lens.src.tex, .hud_srgb = g_lens.hud.tex, .dst_unorm = g_lens.dst.tex,
                .gpu = &g, .width = width, .height = height, .err_buf = g_lens.err, .err_cap = sizeof(g_lens.err),
            };
            if (lens_encode_locked(&spec)
                && bs_metal_finish(cb, "MacroLens command buffer failed", g_lens.err, sizeof(g_lens.err))) {
                bs_shared_tex_download(&g_lens.dst, bgra_ptr, region);
                ok = 1uLL;
            }
        }
    }
    pthread_mutex_unlock(&g_lens.mu);
    return ok;
}
