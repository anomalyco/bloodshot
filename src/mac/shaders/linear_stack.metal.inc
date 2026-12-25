#include <metal_stdlib>
using namespace metal;
#pragma clang fp reassociate(off) contract(off)
enum { MaxLayers = 8 };
struct Gain { float rgb, coverage, tail; };
struct Stack {
    Gain layer[MaxLayers];
    uint mode[MaxLayers];
    uint count, transparent;
};
inline bool invalid(half4 v) {
    ushort4 u = as_type<ushort4>(v);
    return any((u & 0x7c00u) == 0x7c00u) || (u.a > 0x3c00u && u.a != 0x8000u);
}
kernel void sim_stack(texture2d<half, access::write> dst [[texture(0)]],
                      array<texture2d<half, access::read>, MaxLayers> src [[texture(1)]],
                      constant Stack &k [[buffer(0)]], device atomic_uint *bad [[buffer(1)]],
                      uint2 q [[thread_position_in_grid]]) {
    half4 exact = half4(0, 0, 0, k.transparent ? 0 : 1);
    float4 acc = float4(exact), carry = 0;
    // Track overflow before multiplying so default fast math never sees Inf/NaN (acc holds ±65504 when set).
    bool3 ovf = bool3(false);
    bool mixed = false, matte_scaled = false;
    uint mask = 0;
    for (uint i = 0; i < k.count; ++i) {
        half4 s = src[i].read(q);
        if (invalid(s)) { mask |= 1u << i; continue; }
        Gain g = k.layer[i];
        if (k.mode[i] > 1u) {
            if (k.mode[i] == 2u) {
                // A covered source is its own shadow, an open one is no shadow at all.
                float a = float(s.a) * g.coverage;
                float3 v = float3(s.rgb);
                float3 f = (a == 1 && g.rgb == 1 && g.tail == 0) ? v
                    : fma(v, g.tail, fma(v, g.rgb, 1.0f - a));
                if (all(f == 1.0f)) continue;
                float3 af = abs(f);
                bool3 will_ovf = (af > 1.0f) & (abs(acc.rgb) > (0x1.fff000p+127f / max(af, 1.0f)));
                bool3 is_ovf = ovf | will_ovf;
                float3 sa = select(acc.rgb, float3(1.0f), is_ovf);
                float3 sc = select(carry.rgb, float3(0.0f), is_ovf);
                float3 prod = sa * f;
                float3 rem = fma(sa, f, -prod) + sc * f;
                float3 sum = prod + rem;
                float3 tail = rem - (sum - prod);
                uint3 sign = (as_type<uint3>(acc.rgb) ^ as_type<uint3>(f)) & 0x80000000u;
                float3 sat = as_type<float3>(sign | select(uint3(as_type<uint>(65504.0f)), uint3(0u), f == 0.0f));
                ovf = is_ovf & (f != 0.0f);
                acc.rgb = select(sum, sat, is_ovf);
                carry.rgb = select(tail, float3(0.0f), is_ovf);
            } else {
                float m = mix(1.0f, float(s.a), g.coverage);
                if (m == 1.0f) continue;
                if (m == 0.0f) {
                    acc.rgb = select(acc.rgb * m, copysign(float3(0.0f), acc.rgb), ovf);
                    ovf = bool3(false);
                } else {
                    acc.rgb = select(acc.rgb * m, acc.rgb, ovf);
                }
                acc.a *= m;
                carry *= m;
                matte_scaled = true;
            }
            mixed = true;
            continue;
        }
        float a = float(s.a) * g.coverage;
        bool unit = g.coverage == 1 && g.rgb == 1 && g.tail == 0;
        bool empty = a == 0 && (g.rgb == 0 || all((as_type<ushort4>(s).rgb & 0x7fffu) == 0));
        // Copy even signed zeros from a first unit OVER; later empty inputs are no-ops.
        if (empty && !(i == 0 && k.transparent && unit)) continue;
        if (unit && (a == 1 || (!mixed && all((as_type<ushort4>(exact) & 0x7fffu) == 0)))) {
            exact = s;
            acc = float4(s);
            carry = 0;
            ovf = bool3(false);
            mixed = false;
            continue;
        }
        // Keep product and sum residuals so opposite HDR lights don't erase the backdrop.
        float4 v = float4(s), gain = float4(float3(g.rgb), g.coverage);
        float4 light = v * gain;
        float4 dl = fma(v, gain, -light) + v * float4(float3(g.tail), 0);
        float keep = 1.0f - light.a;
        float dk = ((1.0f - keep) - light.a) - dl.a;
        float4 bg = acc * keep;
        float4 db = fma(acc, keep, -bg) + acc * dk + carry * keep;
        float4 sum = bg + light, z = sum - bg;
        float4 rem = ((bg - (sum - z)) + (light - z)) + (db + dl);
        float4 next = sum + rem;
        float4 tail = rem - (next - sum);
        acc = select(next, keep == 0.0f ? light : acc, bool4(ovf, false));
        carry = select(tail, keep == 0.0f ? dl : float4(0.0f), bool4(ovf, false));
        if (keep == 0.0f) ovf = bool3(false);
        mixed = true;
    }
    if (mask != 0) {
        atomic_fetch_or_explicit(bad, mask, memory_order_relaxed);
        dst.write(half4(0), q);
    } else if (!mixed) {
        dst.write(exact, q);
    } else {
        // Round to odd before HALF conversion to avoid double rounding at a midpoint.
        uint4 bits = as_type<uint4>(acc);
        uint4 step = 1u - 2u * ((bits ^ as_type<uint4>(carry)) >> 31u);
        bool4 sticky = ((bits & 1u) == 0u) & (carry != 0.0f) & (acc != 0.0f);
        float4 value = as_type<float4>(select(bits, bits + step, sticky));
        half4 result = half4(clamp(value, -65504.0f, 65504.0f));
        if (acc.a == 0 && !matte_scaled) result.a = exact.a;
        dst.write(result, q);
    }
}
