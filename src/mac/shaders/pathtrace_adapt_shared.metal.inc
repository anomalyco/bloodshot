// Shared adaptive-sampling ABI and plate-moment helpers for trace_paths and adapt_step.
// Per-pixel accumulator snapshot carried across compacted adaptive quartet waves.
// AdaptState matches AdaptStateBytes (176 bytes) and AdaptParams matches BsAdaptParams
// (64 bytes) in src/mac/pathtrace_strips.h.
struct AdaptState {
    float4 a, b, normal, base, aux;
    float4 glintW, bDiff, bGloss, rDiff, rGloss;
    uint4 meta; // x: first, y: paneImages | mixed<<16 | bInAux<<17 | rInAux<<18, zw: label
};
static_assert(sizeof(AdaptState) == 176, "AdaptState ABI");

struct AdaptParams {
    uint tileW, tileH, waveStart, waveEnd;
    uint inQ, outQ, inOff, outOff;
    uint outFlags, pad0;
    float exposure, fireflyLimit, adaptiveError, pad1, pad2, pad3;
};
static_assert(sizeof(AdaptParams) == 64, "AdaptParams ABI");

#ifdef BS_ADAPT_STANDALONE
// Standalone adapt_step compiles without pathtrace_msl_common/transport.
static inline bool finite1(float v) { return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u; }
static inline float lum(float3 c) { return dot(c, float3(.2126f, .7152f, .0722f)); }
static inline float sq(float x) { return x * x; }
static inline float4 moment(float3 c) { return float4(c, dot(c, c) / 3); }
#endif

// Bit-level NaN/Inf check stays intact under MTLMathModeFast. Scale RGB
// uniformly when peak > 65000 to preserve HDR hue; values <= 65000 stay exact.
static inline float4 clamp_plate(float4 v) {
    uint4 bits = as_type<uint4>(v);
    bool4 nan4 = (bits & 0x7fffffffu) > 0x7f800000u;
    bool4 bad = nan4 || bits == 0xff800000u;
    bool4 posInf = bits == 0x7f800000u;
    float3 rgb = select(max(v.xyz, 0.f), float3(0.f), bad.xyz);
    if (any(nan4.xyz)) {
        rgb = float3(0.f);
    } else if (any(posInf.xyz)) {
        rgb = select(min(rgb, 65000.f), float3(65000.f), posInf.xyz);
    } else {
        float hi = max(rgb.x, max(rgb.y, rgb.z));
        if (hi > 65000.f) rgb = min(rgb * (65000.f / hi), 65000.f);
    }
    float w = bad.w ? 0.f : (posInf.w ? 65000.f : clamp(v.w, 0.f, 65000.f));
    return float4(rgb, w);
}

static inline void clamp_moment(thread float4 &m, float3 raw, float factor) {
    float4 d0 = moment(raw), d1 = moment(factor * raw);
    m.xyz += d1.xyz - d0.xyz;
    float dw = d1.w - d0.w;
    m.w = finite1(dw) ? m.w + dw : d1.w;
}

static inline float4 average(float4 m, float count, float3 tint) {
    float3 rgb = m.xyz / count;
    float3 unlit = rgb / tint;
    float raw2 = m.w / count, mean2 = dot(rgb, rgb) / 3;
    float variance = finite1(raw2) && finite1(mean2) ? max(0.f, raw2 - mean2) / max(1.f, count - 1) : 65000.f;
    float lu = lum(unlit), lr = lum(rgb);
    variance = finite1(lu) && finite1(lr) ? variance * sq(lu / max(.000001f, lr)) : 65000.f;
    return clamp_plate(float4(unlit, variance));
}
