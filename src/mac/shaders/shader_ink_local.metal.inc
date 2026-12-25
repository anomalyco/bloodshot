#include <metal_stdlib>
using namespace metal;

struct BsInkUni {
    uint w;
    uint h;
    uint x0;
    uint y0;
    uint stride;
    float scale;
    uint phase;
    float pad0;
    float ex0;
    float ey0;
    float ex1;
    float ey1;
};
static_assert(sizeof(BsInkUni) == 48, "BsInkUni ABI");
static_assert(__builtin_offsetof(BsInkUni, h) == 4 && __builtin_offsetof(BsInkUni, x0) == 8 &&
              __builtin_offsetof(BsInkUni, y0) == 12 && __builtin_offsetof(BsInkUni, stride) == 16 &&
              __builtin_offsetof(BsInkUni, scale) == 20 && __builtin_offsetof(BsInkUni, phase) == 24 &&
              __builtin_offsetof(BsInkUni, pad0) == 28 && __builtin_offsetof(BsInkUni, ex0) == 32 &&
              __builtin_offsetof(BsInkUni, ey0) == 36 && __builtin_offsetof(BsInkUni, ex1) == 40 &&
              __builtin_offsetof(BsInkUni, ey1) == 44, "BsInkUni ABI offsets");

constant float3 BG = float3(10.0f / 255.0f);
constant float3 WINE = float3(28.0f, 7.0f, 11.0f) / 255.0f;
constant float3 WARM = float3(28.0f, 4.0f, 8.0f) / 255.0f;
constant float UNIT = 900.0f;
constant float PULSE = 2.5f;
constexpr sampler nz(coord::normalized, address::repeat, filter::linear);

inline float fbm(texture2d<float> t, float2 p) {
    return t.sample(nz, p).r * 0.5f
        + t.sample(nz, p * 2.07f + float2(0.31f, 0.67f)).g * 0.3f
        + t.sample(nz, p * 4.13f + float2(0.83f, 0.19f)).b * 0.2f;
}
constant float INK_TAU = 6.283185307179586f;
// Linear drift when period <= 0; closed circular orbit of speed |v| when period > 0.
inline float2 ink_drift(float vx, float vy, float t, float period, float ph, float angle) {
    if (period <= 0.0f) return float2(t * vx, t * vy);
    float r = length(float2(vx, vy)) * period * (1.0f / INK_TAU);
    return float2(r * cos(ph + angle), r * sin(ph + angle));
}
// Pulse i (x, y, age_s, strength) from the two pulse rects after the head.
inline float4 ink_pulse(constant float *s, int i) {
    constant float *q = s + 16 + (i / 3) * 16;
    int k = i % 3;
    if (k == 0) return float4(q[1], q[2], q[3], q[4]);
    if (k == 1) return float4(q[5], q[6], q[7], q[9]);
    return float4(q[10], q[11], q[12], q[13]);
}

kernel void ink_water_pass(
    device uchar4 *img [[buffer(0)]],
    constant float *s [[buffer(1)]],
    constant BsInkUni &u [[buffer(2)]],
    texture2d<float> noise [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint gx = gid.x + u.x0;
    uint gy = gid.y + u.y0;
    if (gx >= u.w || gy >= u.h) return;
    // Under what the buffer holds: an opaque pixel already hides the water and stays bit for bit.
    uint idx = gy * u.stride + gx;
    uchar4 d8 = img[idx];
    if (d8.w == 255u) return;
    // The share of the pixel inside the rect.
    float cov = clamp(min(float(gx) + 1.0f, u.ex1) - max(float(gx), u.ex0), 0.0f, 1.0f)
              * clamp(min(float(gy) + 1.0f, u.ey1) - max(float(gy), u.ey0), 0.0f, 1.0f);
    float al = clamp(s[8], 0.0f, 1.0f) * cov;
    if (al <= 0.0f) return;
    float2 px = float2(float(gx), float(gy)) + 0.5f;
    float2 lo = px / u.scale - float2(s[1], s[2]);
    float zoom = max(s[6], 1.0e-3f);
    // The site's CSS px in its canvas, top-left origin.
    float2 p = lo / zoom;
    float2 view = float2(s[3], s[4]) / zoom;
    float U = min(view.x, view.y);
    float t = s[5];
    float period = s[14] > 0.0f ? s[14] : 0.0f;
    float ph = 0.0f;
    if (period > 0.0f) {
        // Wrap t / period into [0, 1) so t == 0 and t == period produce the exact same 0.0f phase.
        float q = t / period;
        float frac = q - floor(q);
        if (frac >= 1.0f || frac < 0.0f) frac = 0.0f;
        ph = frac * INK_TAU;
    }
    float2 drop = float2(s[11], s[12]);
    float2 sc = p / UNIT;
    // Printed: the murk's edges wobble a pixel or two, fixed to the page like #bs-ink on the type.
    float2 wob = (float2(noise.sample(nz, sc * 2.4f).r, noise.sample(nz, sc * 2.4f + 0.5f).g) - 0.5f) * 3.8f;

    // Stacking pulses: each wave warps and swirls the plumes outward as it rolls past and warms them.
    float2 pulseDisp = float2(0.0f);
    float rawSwell = 0.0f;
    for (int i = 0; i < 6; i++) {
        float4 pl = ink_pulse(s, i);
        float age = pl.z;
        if (age < 0.0f || age >= PULSE) continue;
        float k = age / PULSE;
        float2 dp = p - pl.xy;
        float dist = length(dp);
        float2 dir = dp / max(dist, 1.0f);
        float reach = (0.015f + 0.66f * (1.0f - pow(1.0f - k, 2.0f))) * UNIT;
        float band = (0.09f + 0.18f * k) * UNIT;
        float2 pw = ink_drift(0.0f, 0.018f, t, period, ph, 2.5f + float(i) * 0.7f);
        float warpN = (fbm(noise, sc * 0.85f + float2(float(i) * 0.19f, 0.0f) + pw) - 0.5f) * 92.0f;
        float off = (dist + warpN - reach) / band;
        float w = exp(-off * off) * pow(1.0f - k, 1.35f) * smoothstep(0.0f, 0.08f, k) * pl.w;
        float2 tang = float2(-dir.y, dir.x);
        pulseDisp += (dir * 54.0f + tang * (warpN * 0.24f)) * w;
        rawSwell += w;
    }
    // Soft saturation, so stacked pulses build depth without clipping; pulse_boost scales it.
    float swell = (1.0f - exp(-rawSwell * 1.15f)) * max(s[13], 0.0f);

    float2 sq = (p - pulseDisp + wob) / UNIT;
    // Each region arrives on its own time, then everything drifts on one slow flow.
    float a = clamp((noise.sample(nz, sc * 0.3f + float2(0.17f, 0.53f)).a * 0.75f
        + noise.sample(nz, sc * 0.7f + float2(0.6f, 0.2f)).r * 0.25f - 0.25f) / 0.5f, 0.0f, 1.0f);
    float lc = smoothstep(a * 0.6f, a * 0.6f + 0.4f, clamp(s[7], 0.0f, 1.0f));
    float2 flow = float2(fbm(noise, sq * 0.45f + ink_drift(0.011f, 0.0f, t, period, ph, 0.0f)),
                         fbm(noise, sq * 0.45f + float2(0.5f, 0.9f) + ink_drift(0.0f, -0.009f, t, period, ph, 1.9f))) - 0.5f;

    // A few tall, soft plumes, the way ink sinks through still water, and silt between them.
    float2 sp = sq * float2(0.3f, 0.16f);
    float m = noise.sample(nz, sp + flow * 0.16f + ink_drift(0.0009f, -0.0013f, t, period, ph, 0.7f)).r * 0.66f
        + noise.sample(nz, sp * 2.07f + flow * 0.22f + float2(0.31f, 0.67f) + ink_drift(0.0f, -0.0021f, t, period, ph, 3.1f)).g * 0.26f
        + noise.sample(nz, sp * 4.13f + flow * 0.2f + float2(0.83f, 0.19f)).b * 0.08f;
    // The drop is where the ink comes from: the water under and beside it is the most stained.
    float2 sd = (p - drop - float2(150.0f, 190.0f)) / float2(520.0f, 430.0f);
    m += 0.17f * exp(-dot(sd, sd));
    float pool = smoothstep(0.45f, 0.75f, m);
    float body = 0.8f + 0.2f * fbm(noise, sq * 1.1f + flow * 0.4f + ink_drift(0.0f, 0.004f, t, period, ph, 4.4f));
    float silt = 0.035f + 0.085f *
        smoothstep(0.35f, 0.8f, fbm(noise, sq * 0.35f + flow * 0.6f + ink_drift(-0.003f, 0.002f, t, period, ph, 5.2f)));
    float dens = (pool * body + silt) * pow(lc, 0.7f);

    // The drop is the only light in the room; stirring the water or pulsing it lifts the clouds.
    float2 rd = p - drop;
    float near = exp(-dot(rd, rd) / (0.11f * UNIT * UNIT));
    float stir = clamp(length(pulseDisp * 0.5f) / (0.025f * U), 0.0f, 1.0f);
    dens *= 0.62f + 0.58f * near + 0.34f * stir + 0.2f * max(s[9], 0.0f) * near + 0.68f * swell;
    dens = clamp(dens, 0.0f, 1.0f);
    uint flags = s[47] > 0.0f ? uint(s[47] + 0.5f) : 0u;
    bool hasBg = (flags & 1u) != 0u;
    bool linOut = (flags & 2u) != 0u;
    float3 bg = hasBg ? sf_to_srgb(clamp(float3(s[30], s[31], s[46]), 0.0f, 1.0f)) : BG;
    float3 wine = bg + (WINE - bg) * max(s[10], 0.0f);
    float3 col = mix(bg, wine, dens);
    // Crimson warmth strictly inside the existing plumes (none on the empty ground).
    col += WARM * swell * smoothstep(0.05f, 0.48f, dens);
    if (linOut) col = sf_to_lin(clamp(col, 0.0f, 1.0f));
    // IGN at this sub-frame's phase (5.588238 px per step decorrelates successive phases).
    float2 gp = px + float(u.phase) * 5.588238f;
    float g = bs_ign(gp);
    col += (g - 0.5f) / 255.0f * smoothstep(0.0f, 0.04f, dens);

    // Under what the buffer holds: premultiplied, in linear light.
    float da = bs_bgra_a(d8);
    float3 o;
    if (d8.w == 0 && al >= 1.0f) {
        o = col;
    } else if (linOut) {
        o = bs_bgra_rgb(d8) + (1.0f - da) * al * clamp(col, 0.0f, 1.0f);
    } else {
        float3 dl = sf_to_lin(bs_bgra_rgb(d8));
        o = sf_to_srgb(dl + (1.0f - da) * al * sf_to_lin(clamp(col, 0.0f, 1.0f)));
    }
    float oa = da + (1.0f - da) * al;
    img[idx] = bs_bgra(o, oa);
}
