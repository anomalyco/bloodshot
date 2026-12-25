#include <metal_stdlib>
using namespace metal;

struct BsBlurParams {
    uint width;
    uint height;
    float weight;
    uint flags; // bit 0: is_first, bit 1: is_last, bit 2: enable_dither
};

kernel void bs_blur_accum(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::read_write> accum [[texture(1)]],
    texture2d<uint, access::read_write> minmax [[texture(2)]],
    constant BsBlurParams &p [[buffer(0)]],
    device const float *srgb_lut [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    float4 raw = src.read(gid);
    uint4 q = uint4(clamp(floor(raw * 255.0f + 0.5f), 0.0f, 255.0f));
    float4 lin = float4(srgb_lut[q.x], srgb_lut[q.y], srgb_lut[q.z], raw.w);
    bool is_first = (p.flags & 1u) != 0u;
    bool track_mm = (p.flags & 4u) != 0u;
    float4 acc = is_first ? (lin * p.weight) : (accum.read(gid) + lin * p.weight);
    accum.write(acc, gid);
    if (track_mm) {
        uint y = (54u * q.x + 183u * q.y + 19u * q.z + 128u) >> 8;
        if (is_first) {
            minmax.write(uint4(y, y, 0u, 0u), gid);
        } else {
            uint2 mm = minmax.read(gid).xy;
            minmax.write(uint4(min(mm.x, y), max(mm.y, y), 0u, 0u), gid);
        }
    }
}

kernel void bs_blur_accum_resolve(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::read> accum [[texture(1)]],
    texture2d<uint, access::read> minmax [[texture(2)]],
    texture2d<float, access::write> dst [[texture(3)]],
    constant BsBlurParams &p [[buffer(0)]],
    device const float *srgb_lut [[buffer(1)]],
    device const uchar *lin_lut [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    float4 raw = src.read(gid);
    uint4 q = uint4(clamp(floor(raw * 255.0f + 0.5f), 0.0f, 255.0f));
    float4 lin = float4(srgb_lut[q.x], srgb_lut[q.y], srgb_lut[q.z], raw.w);
    bool is_first = (p.flags & 1u) != 0u;
    bool do_dither = (p.flags & 4u) != 0u;
    float4 acc = is_first ? (lin * p.weight) : (accum.read(gid) + lin * p.weight);
    bool dithered = false;
    float delta = 0.0f;
    if (do_dither && !is_first) {
        uint y = (54u * q.x + 183u * q.y + 19u * q.z + 128u) >> 8;
        uint2 mm = minmax.read(gid).xy;
        uint lo = min(mm.x, y);
        uint hi = max(mm.y, y);
        // The sum is off this sub-frame's colour: some channel moved, if not the luma code.
        bool tint_moved = any(abs(acc.rgb - lin.rgb) > 1.0e-5f + 2.0e-3f * lin.rgb);
        if (hi <= 48u ? (hi > lo || tint_moved) : (hi - lo) >= 2u) {
            delta = bs_tpdf(gid);
            dithered = true;
        }
    }
    float r8, g8, b8;
    if (dithered) {
        r8 = clamp(floor(bs_lin_to_srgb(acc.r) * 255.0f + delta + 0.5f), 0.0f, 255.0f);
        g8 = clamp(floor(bs_lin_to_srgb(acc.g) * 255.0f + delta + 0.5f), 0.0f, 255.0f);
        b8 = clamp(floor(bs_lin_to_srgb(acc.b) * 255.0f + delta + 0.5f), 0.0f, 255.0f);
    } else {
        r8 = float(lin_lut[uint(clamp(acc.r, 0.0f, 1.0f) * 65535.0f + 0.5f)]);
        g8 = float(lin_lut[uint(clamp(acc.g, 0.0f, 1.0f) * 65535.0f + 0.5f)]);
        b8 = float(lin_lut[uint(clamp(acc.b, 0.0f, 1.0f) * 65535.0f + 0.5f)]);
    }
    float a8 = clamp(floor(clamp(acc.a, 0.0f, 1.0f) * 255.0f + 0.5f), 0.0f, 255.0f);
    dst.write(float4(r8, g8, b8, a8) * (1.0f / 255.0f), gid);
}
