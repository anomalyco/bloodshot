#include <metal_stdlib>
using namespace metal;
struct Step {
    uint crop_x, crop_y, crop_w, crop_h;
    uint dst_w, dst_h;
    uint transparent, nearest;
};
// Linear Rec.709 to BT.709 code value, the pair the ProRes writer shares.
inline float3 oetf709(float3 x) {
    return select(4.5f * x, 1.0992968268f * powr(x, float3(0.45f)) - 0.0992968268f,
                  x >= float3(0.0180539685f));
}
kernel void linear_to_bgra8(texture2d<half, access::read> src [[texture(0)]],
                            device uchar4 *dst [[buffer(0)]],
                            constant Step &s [[buffer(1)]],
                            uint2 q [[thread_position_in_grid]]) {
    // Check raw HALF exponent bits before float arithmetic so default fast math cannot fold it away.
    float4 v;
    bool4 ok;
    if (s.nearest) {
        half4 h = src.read(q + uint2(s.crop_x, s.crop_y));
        ok = (as_type<ushort4>(h) & 0x7c00u) != 0x7c00u;
        v = float4(select(half4(0), h, ok));
    } else {
        // Pixel centres, so an equal-size window lands on one source pixel exactly.
        float2 p = (float2(q) + 0.5f) * float2(s.crop_w, s.crop_h) / float2(s.dst_w, s.dst_h)
            + float2(s.crop_x, s.crop_y) - 0.5f;
        float2 f = floor(p), t = p - f;
        int2 span = int2(s.crop_w, s.crop_h);
        int2 minp = int2(s.crop_x, s.crop_y), maxp = minp + span - 1;
        int2 lo = clamp(int2(f), minp, maxp), hi = clamp(int2(f) + 1, minp, maxp);
        half4 ha = src.read(uint2(lo)), hb = src.read(uint2(hi.x, lo.y));
        half4 hc = src.read(uint2(lo.x, hi.y)), hd = src.read(uint2(hi));
        ok = ((as_type<ushort4>(ha) & 0x7c00u) != 0x7c00u)
           & ((as_type<ushort4>(hb) & 0x7c00u) != 0x7c00u)
           & ((as_type<ushort4>(hc) & 0x7c00u) != 0x7c00u)
           & ((as_type<ushort4>(hd) & 0x7c00u) != 0x7c00u);
        float4 a = float4(select(half4(0), ha, ok)), b = float4(select(half4(0), hb, ok));
        float4 c = float4(select(half4(0), hc, ok)), d = float4(select(half4(0), hd, ok));
        v = mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
    }
    float3 rgb = select(float3(0), v.rgb, ok.rgb);
    float alpha = 1.0f;
    if (s.transparent) {
        float a = ok.a ? v.a : 0.0f;
        rgb = a > 0 ? rgb / a : float3(0);
        alpha = saturate(a);
    }
    dst[(size_t)q.y * s.dst_w + q.x] = bs_bgra(oetf709(saturate(rgb)), alpha);
}
