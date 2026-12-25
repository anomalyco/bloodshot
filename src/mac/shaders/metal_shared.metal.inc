#include <metal_stdlib>
using namespace metal;

// Mirrors BS_SRGB_* in src/gpu/color_transfer_abi.h (checked by tools/layouts/constants.blood).
#define BS_SRGB_LIN_KNEE 0.0031308f
#define BS_SRGB_SIG_KNEE 0.04045f
#define BS_SRGB_SLOPE 12.92f
#define BS_SRGB_SCALE 1.055f
#define BS_SRGB_OFFSET 0.055f
#define BS_SRGB_GAMMA 2.4f

inline float3 sf_to_lin(float3 c) {
    return select(pow((c + BS_SRGB_OFFSET) / BS_SRGB_SCALE, float3(BS_SRGB_GAMMA)),
                  c / BS_SRGB_SLOPE, c <= float3(BS_SRGB_SIG_KNEE));
}
inline float3 sf_to_srgb(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    return select(BS_SRGB_SCALE * pow(c, float3(1.0f / BS_SRGB_GAMMA)) - BS_SRGB_OFFSET,
                  c * BS_SRGB_SLOPE, c <= float3(BS_SRGB_LIN_KNEE));
}
inline float bs_lin_to_srgb(float c) {
    c = clamp(c, 0.0f, 1.0f);
    return (c <= BS_SRGB_LIN_KNEE) ? (c * BS_SRGB_SLOPE)
        : (BS_SRGB_SCALE * powr(max(c, 0.0f), 1.0f / BS_SRGB_GAMMA) - BS_SRGB_OFFSET);
}

// Interleaved gradient noise: one value in [0, 1) per pixel.
inline float bs_ign(float2 px) { return fract(52.9829189f * fract(0.06711056f * px.x + 0.00583715f * px.y)); }
// PCG's output hash: a white uniform per pixel, independent of the IGN.
inline uint bs_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
// TPDF in (-1, 1): IGN less an independent white uniform. (IGN less IGN shifted by any offset
// is not: IGN is linear in x and y, so the pair move together and their difference is nearly
// constant: it takes about four values and bands.)
inline float bs_tpdf(uint2 g) {
    float white = float(bs_pcg(bs_pcg(g.x) + g.y) >> 8) * (1.0f / 16777216.0f);
    return bs_ign(float2(float(g.x), float(g.y))) - white;
}

// BGRA8 in memory: uchar4(B, G, R, A). The bytes are sRGB; alpha is straight.
inline float3 bs_bgra_rgb(uchar4 d8) { return float3(float(d8.z), float(d8.y), float(d8.x)) * (1.0f / 255.0f); }
inline float bs_bgra_a(uchar4 d8) { return float(d8.w) * (1.0f / 255.0f); }
inline uchar4 bs_bgra(float3 rgb, float a) {
    float3 c = clamp(rgb, 0.0f, 1.0f) * 255.0f;
    return uchar4(uchar(clamp(c.b, 0.0f, 255.0f) + 0.5f), uchar(clamp(c.g, 0.0f, 255.0f) + 0.5f),
                  uchar(clamp(c.r, 0.0f, 255.0f) + 0.5f), uchar(clamp(a, 0.0f, 1.0f) * 255.0f + 0.5f));
}
