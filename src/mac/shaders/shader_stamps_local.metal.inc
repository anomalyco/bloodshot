#include <metal_stdlib>
using namespace metal;

struct BsShaderUni {
    uint w;
    uint h;
    uint count;
    uint y0;
    uint x0;
    uint stride;
    float scale;
    float pad1;
};
static_assert(sizeof(BsShaderUni) == 32, "BsShaderUni ABI");
static_assert(__builtin_offsetof(BsShaderUni, h) == 4 && __builtin_offsetof(BsShaderUni, count) == 8 &&
              __builtin_offsetof(BsShaderUni, y0) == 12 && __builtin_offsetof(BsShaderUni, x0) == 16 &&
              __builtin_offsetof(BsShaderUni, stride) == 20 && __builtin_offsetof(BsShaderUni, scale) == 24 &&
              __builtin_offsetof(BsShaderUni, pad1) == 28, "BsShaderUni ABI offsets");

constant float3 BG = float3(0.0f);
constant float3 RED = float3(1.0f, 42.0f / 255.0f, 42.0f / 255.0f);
constant float3 CORAL = float3(1.0f, 0.56f, 0.48f);
constant float3 SHEET_BG = float3(10.0f / 255.0f);
constant float3 SHEET_RED = float3(220.0f, 31.0f, 58.0f) / 255.0f;
constant float3 SHEET_WET = float3(244.0f, 104.0f, 118.0f) / 255.0f;
// The site's HATCH 0.11 / FRAME 0.14, lifted so the void survives H.264 at 1080p.
constant float3 HATCH = float3(0.18f);
constant float3 FRAME = float3(0.22f);

// A rounded rect with continuous-curvature corners: an L^2.6 superellipse of radius 1.2 r.
inline float sdSurface(float2 p, float2 hs, float r) {
    float rr = min(r * 1.2f, min(hs.x, hs.y));
    float2 q = abs(p) - (hs - rr);
    if (q.x <= 0.0f || q.y <= 0.0f) return max(q.x, q.y) - rr;
    return pow(pow(q.x, 2.6f) + pow(q.y, 2.6f), 1.0f / 2.6f) - rr;
}
// A Gaussian-blurred edge at signed distance d (a logistic fit to the normal CDF).
inline float sf_shadow(float d, float sigma) { return 1.0f / (1.0f + exp(1.702f * d / max(sigma, 0.01f))); }

inline float hash(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}
inline float noise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return mix(mix(hash(i), hash(i + float2(1.0f, 0.0f)), u.x), mix(hash(i + float2(0.0f, 1.0f)), hash(i + float2(1.0f, 1.0f)), u.x), u.y);
}
// GLSL mat2(0.8, 0.6, -0.6, 0.8) is column-major: r * p = (0.8 x - 0.6 y, 0.6 x + 0.8 y).
inline float2 rot(float2 p) { return float2(0.8f * p.x - 0.6f * p.y, 0.6f * p.x + 0.8f * p.y); }
inline float fbm4(float2 p) {
    float v = 0.0f; float a = 0.5f;
    for (int i = 0; i < 4; i++) {
        v += a * noise(p);
        p = rot(p) * 2.03f + 11.7f;
        a *= 0.5f;
    }
    return v;
}
inline float fbm5(float2 p) {
    float v = 0.0f; float a = 0.5f;
    for (int i = 0; i < 5; i++) {
        v += a * noise(p);
        p = rot(p) * 2.03f + 11.7f;
        a *= 0.5f;
    }
    return v;
}
// GLSL mod (floored), not C fmod (truncated): the hatch must not mirror across x + y = 0.
inline float gmod(float x, float m) { return x - m * floor(x / m); }
inline float sstep(float e0, float e1, float x) { float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }

inline float causticAt(float2 css, float seed, float t) {
    float2 p = float2(css.x / 30.0f, css.y / 14.0f) + float2(seed * 3.1f, seed * 1.7f);
    float w1 = sin(p.x * 2.1f - t * 1.1f + fbm4(p + float2(-t * 0.35f, 0.0f)) * 3.6f);
    float w2 = sin(p.y * 2.8f + t * 0.85f + fbm4(p * 1.2f + float2(0.0f, t * 0.25f)) * 3.0f);
    return pow(clamp(0.5f + 0.5f * (w1 * w2), 0.0f, 1.0f), 1.3f);
}

inline float sdBloodDrop(float2 p) {
    float r1 = 0.376f;
    p.y += r1 * 0.3068f;
    p.x = abs(p.x);
    float r2 = r1 * 0.1266f;
    float h = r1 * 1.487f;
    float b = (r1 - r2) / h;
    float a = sqrt(max(0.0f, 1.0f - b * b));
    float k = dot(p, float2(-b, a));
    if (k < 0.0f) return length(p) - r1;
    if (k > a * h) return length(p - float2(0.0f, h)) - r2;
    return dot(p, float2(a, b)) - r1;
}

// exp(-d^2 / 2 sigma^2)
inline float ob_gauss(float d, float sigma) { float q = d / max(sigma, 1.0e-3f); return exp(-0.5f * q * q); }
// Lands HDR emission E on linear dst through a filmic shoulder: additive in the dark, never past 1.
inline float3 ob_expose(float3 dl, float3 E) { return 1.0f - (1.0f - clamp(dl, 0.0f, 1.0f)) * exp(-E); }

// The destination pixel, read only once a stamp reaches it: most of a stamp's band is untouched.
inline void sh_load(device uchar4 *img, uint idx, thread float3 &dst, thread float &da, thread bool &loaded) {
    if (loaded) return;
    uchar4 d8 = img[idx];
    dst = bs_bgra_rgb(d8);
    da = bs_bgra_a(d8);
    loaded = true;
}

kernel void shader_stamp_pass(
    device uchar4 *img [[buffer(0)]],
    constant float *rects [[buffer(1)]],
    constant BsShaderUni &u [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint gx = gid.x + u.x0;
    uint gy = gid.y + u.y0;
    if (gx >= u.w || gy >= u.h) return;
    float2 px = float2(float(gx), float(gy)) + 0.5f;
    float2 css = px / u.scale;
    uint idx = gy * u.stride + gx;
    float3 dst = float3(0.0f);
    float da = 0.0f;
    bool loaded = false;
    bool touched = false;
    float grain = 0.0f;
    for (uint r = 0; r < u.count; r++) {
        constant float *s = rects + r * 16u;
        float kind = s[0];
        float alpha = s[8];
        if (alpha < 0.004f || kind > 5.5f) continue;
        float rx = s[1];
        float ry = s[2];
        float rw = s[3];
        float rh = s[4];
        if (kind < 1.5f) {
            // CAUSTIC_BAR (BenchCharts.tsx)
            float halfH = rh * 0.5f;
            float lx = css.x - rx;
            float ly = css.y - (ry + halfH);
            if (abs(ly) > halfH || lx < 0.0f) continue;
            float rightEdge = rw - 1.0f;
            if (lx > rightEdge) continue;
            float f = clamp(s[7], 0.006f, 1.0f);
            float barEnd = max(3.0f, f * rightEdge);
            float ux = clamp(lx / max(barEnd, 1.0f), 0.0f, 1.0f);
            float t = s[5] * 0.8f;
            float muted = clamp(s[12], 0.0f, 1.0f);
            bool sheet = s[15] >= 1.0f;
            if (lx <= barEnd) {
                loaded = true;
                float thresh = bs_ign(floor(px / max(s[6], 1.0f)));
                float e = clamp(s[9], 0.0f, 1.0f);
                float c = causticAt(float2(lx, ly), s[10], t + e * 1.4f);
                float tip = sstep(0.68f, 1.0f, ux) * (0.28f + e * 0.42f);
                float lit = clamp((0.44f + 0.60f * c + tip + e * 0.36f) * alpha, 0.0f, 1.0f);
                float3 ink = mix(sheet ? SHEET_RED : RED, sheet ? SHEET_WET : CORAL, sstep(0.55f, 1.0f, ux) * e * 0.65f);
                float3 winCol = mix(sheet ? SHEET_BG : BG, ink, step(thresh, lit));
                float3 mutedCol = float3(0.20f) * alpha;
                dst = mix(winCol, mutedCol, muted);
                da = 1.0f;
                touched = true;
            } else {
                // The wake of a sheet bar that is shortening, printed over the void in the bar's ink.
                float wakeLen = clamp(s[15] - 1.0f, 0.0f, 1.0f) * rightEdge - barEnd;
                if (sheet && wakeLen > 0.5f && lx <= barEnd + wakeLen) {
                    float wet = pow(1.0f - (lx - barEnd) / wakeLen, 1.5f) * sstep(0.0f, 26.0f, wakeLen);
                    if (wet * (0.36f + 0.62f * causticAt(float2(lx, ly), s[10], t)) * alpha > bs_ign(floor(px / max(s[6], 1.0f)))) {
                        dst = SHEET_RED;
                        da = 1.0f;
                        loaded = true;
                        touched = true;
                    }
                }
                float va = clamp(s[11], 0.0f, 1.0f) * alpha * (1.0f - muted);
                if (va < 0.004f) continue;
                sh_load(img, idx, dst, da, loaded);
                float3 col = BG;
                bool knocked = lx >= s[13] && lx <= s[14];
                float diag = gmod(lx + ly, 6.0f);
                if (diag < 1.1f && !knocked) col = HATCH * va;
                if (abs(abs(ly) - (halfH - 0.4f)) < 0.55f || lx >= rightEdge - 0.8f) col = FRAME * va;
                // The void lightens: brackets and labels drawn inside it stay on top.
                dst = max(dst, col);
                da = 1.0f;
                touched = true;
            }
        } else if (kind > 4.5f) {
            // HATCH_SPAN (src/gpu/shader.blood): translucent 45-degree hairlines, added in linear light.
            float lx = css.x - rx;
            float ly = css.y - ry;
            float reveal = clamp(s[7], 0.0f, 1.0f) * rw;
            if (lx < -1.0f || lx > reveal + 1.0f || ly < -1.0f || ly > rh + 1.0f) continue;
            float sc = u.scale;
            float cov = clamp(lx * sc + 0.5f, 0.0f, 1.0f) * clamp((reveal - lx) * sc + 0.5f, 0.0f, 1.0f)
                      * clamp(ly * sc + 0.5f, 0.0f, 1.0f) * clamp((rh - ly) * sc + 0.5f, 0.0f, 1.0f);
            if (cov <= 0.0f) continue;
            float pitch = max(s[5], 1.0f);
            float lw = clamp(s[6], 0.1f, pitch);
            // Lines run along x + y = const (rising to the right), `pitch` apart across.
            float period = pitch * 1.41421356f;
            float dist = abs(gmod(lx + ly, period) - 0.5f * period) * 0.70710678f;
            float line = clamp((0.5f * lw - dist) * sc + 0.5f, 0.0f, 1.0f);
            if (s[15] > s[14]) line *= 1.0f - sstep(s[14] - 5.0f, s[14], lx) * (1.0f - sstep(s[15], s[15] + 5.0f, lx));
            float hair = clamp((lw - ly) * sc + 0.5f, 0.0f, 1.0f);
            float lead = 1.0f + clamp(s[9], 0.0f, 4.0f) * exp(-(reveal - lx) / 28.0f);
            float fill = clamp(s[10], 0.0f, 1.0f);
            float3 E = max(float3(s[11], s[12], s[13]), float3(0.0f)) * (alpha * cov * lead * max(max(line, hair * 1.25f), fill));
            if (max(E.r, max(E.g, E.b)) < 2.0e-4f) continue;
            sh_load(img, idx, dst, da, loaded);
            dst = sf_to_srgb(ob_expose(sf_to_lin(dst), E));
            grain = max(grain, 1.0f);
            touched = true;
        } else if (kind > 3.5f) {
            // OPTICAL_BEAM (src/gpu/shader.blood): a volumetric beam and its impact flare, added in linear light.
            float half_h = rh * 0.5f;
            float needle = max(s[14], 1.0f);
            float reach = max(2.0f * needle, 48.0f);
            float lx = css.x - rx;
            float dy = css.y - (ry + half_h);
            float ady = abs(dy);
            float out_x = max(max(-lx, lx - rw), 0.0f);
            if (ady >= half_h || out_x >= reach) continue;
            float head = clamp(s[7], 0.0f, 1.0f) * rw;
            float core = max(s[6], 0.2f);
            if (lx - head > max(80.0f * core, 6.5f * needle)) continue;
            float e = clamp(s[9], 0.0f, 3.0f);
            float t = s[5];
            float seed = s[10];
            float3 tint = max(float3(s[11], s[12], s[13]), float3(0.0f));
            float tmax = max(tint.r, max(tint.g, tint.b));
            // A warm beam burns incandescent where it is hottest: its flare leans to orange,
            // unless flags >= 0.5 (preserve_hue) keeps the core, fringe and halation on tint's hue.
            float warmth = s[15] >= 0.5f ? 0.0f : clamp((tint.r - tint.b) / max(tmax, 1.0e-4f), 0.0f, 1.0f);
            float3 hot = tint + warmth * tmax * float3(0.0f, 0.13f, 0.07f);
            float3 ember = tint + warmth * tmax * float3(0.0f, 0.21f, 0.09f);
            // The core is white-hot: a warm white on a warm beam, a faintly cool one on a cool beam.
            float3 white = mix(mix(float3(1.0f), tint / max(tmax, 1.0e-4f), 0.3f), float3(1.0f, 0.85f, 0.62f), warmth);
            float lum = min(tmax, 1.0f);
            float3 E = float3(0.0f);
            if (head > 0.01f) {
                // The body: distance to the segment origin..head, a comet brightest (and widest) at its head.
                float ax = clamp(lx, 0.0f, head);
                float d = length(float2(lx - ax, dy));
                float along = ax / head;
                float taper = 0.08f + 0.92f * pow(along, 1.4f);
                float ripple = 1.0f + 0.05f * sin(6.2831853f * (lx / 41.0f - t) + seed * 2.4f)
                                    + 0.03f * sin(6.2831853f * (lx / 13.0f - t * 1.6f) + seed * 5.1f);
                float body = taper * ripple;
                E += white * (2.5f * pow(lum, 0.3f) * body * ob_gauss(d, core * (0.95f + 0.45f * along)));
                // The sheath, a mid glow and a wide volumetric haze, all of the tint.
                // Gaussian caps keep zero slope at the head (no vertical crease) and vanish before 80 * core.
                float past_head = max(lx - head, 0.0f);
                float cap_mid = ob_gauss(past_head, 8.0f * core);
                float cap_haze = ob_gauss(past_head, 18.0f * core);
                E += tint * (body * (7.5f * exp(-d / (core * (1.6f + 1.6f * along))) +
                    cap_mid * 0.82f * exp(-d / (5.0f * core)) +
                    cap_haze * 0.13f * exp(-d / (30.0f * core))));
            }
            if (e > 0.001f) {
                // The impact flare at the head. Every term decays below float32 noise past its Gaussian/exp tail.
                float dx = lx - head;
                float adx = abs(dx);
                float grow = 0.8f + 0.2f * e;
                bool near_needle = adx < 40.0f * core;
                bool near_halo = adx < 4.5f * needle * grow && ady < 8.0f * needle * grow;
                bool near_hstreak = ady < 6.0f * core && adx < 12.0f * needle;
                if (near_needle || near_halo || near_hstreak) {
                    float e_lum2 = e * lum * lum;
                    float hsum = 0.0f;
                    if (near_needle) {
                        // A saturating Gaussian needle: at full radiance its amplitude is far past white, so
                        // it reads as a hard white-hot spindle 'needle' points tall each way; a dim beam's
                        // is a soft glint of the same shape.
                        float hn = needle * (0.55f + 0.45f * e) * (1.0f + 0.025f * sin(6.2831853f * t * 2.2f + seed));
                        float sy = 0.272f * hn;
                        if (adx < 5.0f * core) {
                            E += white * (430.0f * e * pow(lum, 2.85f) * ob_gauss(dy, sy) * ob_gauss(dx, 0.5f * core));
                        }
                        float v = ady / hn;
                        float v2 = min(v * v, 1.0f);
                        // Its hot fringe, narrowing toward the tips.
                        float fringe = 2.7f * (1.0f - sstep(0.8f, 1.15f, v)) * ob_gauss(dx, 3.3f * core * (1.0f - 0.6f * v2));
                        // The vertical streak off each tip, and a hairline of it out to the edge of the field.
                        float past = max(ady - 0.85f * hn, 0.0f);
                        float streak = 1.0f * sstep(0.7f, 0.95f, v) * exp(-past / (0.3f * needle)) * ob_gauss(dx, 4.0f * core)
                                     + 0.07f * exp(-ady / (1.6f * needle)) * ob_gauss(dx, 1.5f * core);
                        hsum += fringe + streak;
                    }
                    if (near_halo) {
                        float rr = length(float2(dx, dy));
                        hsum += 1.4f * ob_gauss(rr, 0.11f * needle);
                        // Halation, an ember orange: a tall oval round the needle, and the beam's light
                        // piled up against the needle's near side.
                        float2 hq = float2(dx / (0.42f * needle * grow), dy / (0.78f * needle * grow));
                        float2 pq = float2((dx + 0.45f * needle) / (0.23f * needle), dy / (0.6f * needle * grow));
                        E += ember * (e_lum2 * (0.24f * exp(-0.5f * dot(hq, hq)) + 0.36f * exp(-0.5f * dot(pq, pq))));
                    }
                    if (near_hstreak) {
                        hsum += 0.2f * ob_gauss(dy, 0.6f * core) * exp(-adx / (0.5f * needle));
                    }
                    E += hot * (e_lum2 * hsum);
                }
            }
            // The field closes smoothly at its top and bottom edges and `reach` past its ends.
            E *= alpha * (1.0f - sstep(0.72f * half_h, half_h, ady)) * (1.0f - sstep(0.5f * reach, reach, out_x));
            if (max(E.r, max(E.g, E.b)) < 2.0e-4f) continue;
            sh_load(img, idx, dst, da, loaded);
            dst = sf_to_srgb(ob_expose(sf_to_lin(dst), E));
            grain = max(grain, 1.0f);
            touched = true;
        } else if (kind > 2.5f) {
            // SURFACE (src/gpu/surface.blood): a lit material, composited in linear light.
            float2 hs = float2(rw, rh) * 0.5f;
            float2 p = css - float2(rx + hs.x, ry + hs.y);
            float elev = max(s[7], 0.0f);
            float reach = 4.0f + 52.0f * elev;
            float top_reach = 4.0f + 30.0f * elev;
            if (abs(p.x) > hs.x + reach || p.y < -hs.y - top_reach || p.y > hs.y + reach) continue;
            float rad = max(s[5], 0.0f);
            float d = sdSurface(p, hs, rad);
            float cov = 1.0f;
            float sh = 0.0f;
            float2 nrm = float2(0.0f);
            float dpt = d;
            // ||grad sdSurface||_2 <= 1 everywhere, so d < -9.5 guarantees cov == 1 and zero rim/bevel/shadow.
            bool deep_inside = d < -9.5f;
            if (!deep_inside) {
                // Each central-difference component is <= 1, so length(g) <= sqrt(2) and
                // d > 0.75 / scale guarantees dpt > 0.5 / scale (cov == 0); skip the 4 SDF taps.
                if (d > 0.75f / u.scale) {
                    if (elev <= 0.001f) continue;
                    cov = 0.0f;
                } else {
                    float2 g = float2(sdSurface(p + float2(0.25f, 0.0f), hs, rad) - sdSurface(p - float2(0.25f, 0.0f), hs, rad),
                                      sdSurface(p + float2(0.0f, 0.25f), hs, rad) - sdSurface(p - float2(0.0f, 0.25f), hs, rad)) * 2.0f;
                    float gl = max(length(g), 0.0001f);
                    nrm = g / gl;
                    dpt = d / gl;
                    cov = clamp(0.5f - dpt * u.scale, 0.0f, 1.0f);
                }
                // Drop shadows on the SDF: only visible where cov < 1.
                if (elev > 0.001f && cov < 1.0f) {
                    float amb = 0.30f * sf_shadow(sdSurface(p - float2(0.0f, 1.5f * elev), hs, rad), 3.0f * elev + 0.5f);
                    float key = 0.42f * sf_shadow(sdSurface(p - float2(0.0f, 11.0f * elev), max(hs - 3.0f, 0.0f),
                        max(rad - 3.0f, 0.0f)), 13.0f * elev + 0.5f);
                    sh = clamp(amb + key * (1.0f - amb), 0.0f, 1.0f);
                }
                if (cov <= 0.0f && sh < 0.003f) continue;
            }
            float3 body = float3(0.0f);
            float fa = 1.0f;
            float rim = 0.0f;
            if (cov > 0.0f) {
                float v = clamp(p.y / max(rh, 1.0f) + 0.5f, 0.0f, 1.0f);
                float vs = v * v * (3.0f - 2.0f * v);
                float style = s[6];
                if (style < 0.5f) {
                    // Glass: a clear smoked pane, a touch denser toward the lit top.
                    body = float3(1.0f);
                    fa = mix(0.030f, 0.010f, vs);
                } else if (style < 1.5f) {
                    // Sculpted dark: graphite that falls from #17181B at the lit top to #0B0B0D.
                    body = mix(float3(0.00857f, 0.00913f, 0.01096f), float3(0.00335f, 0.00335f, 0.00402f), vs);
                } else {
                    // Brushed ink: surface-local horizontal streaks (+-14%), fading the 5.1 knots/pt
                    // fine octave below Nyquist so moving or low-scale cards neither swim nor shimmer.
                    float streak = noise(float2(p.x * 0.021f + s[10] * 7.3f, p.y * 2.3f + s[10] * 3.1f));
                    float fw = sstep(2.0f, 5.1f, u.scale);
                    float fine = fw > 0.0f ? (noise(float2(p.x * 0.09f + s[10], p.y * 5.1f)) - 0.5f) * fw : 0.0f;
                    body = mix(float3(0.00700f, 0.00750f, 0.00972f), float3(0.00368f, 0.00402f, 0.00518f), vs)
                         * (1.0f + 0.28f * (0.65f * (streak - 0.5f) + 0.35f * fine));
                }
                body *= float3(max(s[11], 0.0f), max(s[12], 0.0f), max(s[13], 0.0f));
                if (!deep_inside) {
                    // The rim: a ~1 pt hairline whose light follows the surface normal round the corners.
                    float di = max(-dpt, 0.0f);
                    float2 L = normalize(float2(-0.14f, -1.0f));
                    float lit = clamp(dot(nrm, L), 0.0f, 1.0f);
                    float back = clamp(-dot(nrm, L), 0.0f, 1.0f);
                    float hair = 1.0f - sstep(0.15f, 1.15f, di);
                    float bevel = 1.0f - sstep(0.0f, 9.0f, di);
                    float rimk = max(s[9], 0.0f) * (style < 0.5f ? 1.25f : 1.0f);
                    rim = rimk * (hair * (0.030f + 0.250f * pow(lit, 1.6f) + 0.012f * back) + bevel * bevel * 0.016f * lit);
                }
            }
            float al = clamp(alpha, 0.0f, 1.0f);
            sh_load(img, idx, dst, da, loaded);
            float3 C = (body * fa + float3(rim)) * cov * al;
            float A = (cov * fa + sh * (1.0f - cov)) * al;
            float3 dl = sf_to_lin(dst);
            if (s[15] > 0.5f) {
                dl = dl + (1.0f - da) * C;
                da = da + (1.0f - da) * A;
            } else {
                dl = C + (1.0f - A) * dl;
                da = A + (1.0f - A) * da;
            }
            dst = sf_to_srgb(dl);
            grain = max(grain, clamp(s[14], 0.0f, 1.0f));
            touched = true;
        } else {
            // CAUSTIC_DROP (CausticDrop.tsx)
            float2 c = float2(rx + rw * 0.5f, ry + rh * 0.5f);
            float res = rh / 0.98272f;
            if (abs(css.x - c.x) > res * 0.5f || abs(css.y - c.y) > res * 0.5f) continue;
            float2 uv = float2(css.x - c.x, c.y - css.y) / res;
            float d = sdBloodDrop(uv);
            if (s[15] >= 1.5f) {
                // The solid drop: flat ink under 0.75 px of analytic coverage, nothing dithered.
                float cov = clamp(0.5f - d * res * u.scale / 1.5f, 0.0f, 1.0f) * clamp(alpha, 0.0f, 1.0f);
                if (cov <= 0.0f) continue;
                sh_load(img, idx, dst, da, loaded);
                dst = mix(dst, SHEET_RED, cov);
                da = da + (1.0f - da) * cov;
                touched = true;
                continue;
            }
            if (d > 0.004f) continue;
            sh_load(img, idx, dst, da, loaded);
            float thresh = bs_ign(floor(px / max(s[6], 1.0f)));
            float t = s[5] * s[11];
            float2 p = uv * (3.6f + d * 4.0f);
            float w1 = sin(p.x * 2.6f + t * 1.1f + fbm5(p + t * 0.25f) * 4.2f);
            float w2 = sin(p.y * 3.1f - t * 0.9f + fbm5(p * 1.3f - t * 0.2f) * 3.8f);
            float caust = pow(clamp(0.5f + 0.5f * (w1 * w2), 0.0f, 1.0f), 1.4f);
            float rim = sstep(-0.04f, 0.0f, d) * 0.65f;
            float lit = clamp(0.38f + 0.68f * caust + rim + s[9], 0.0f, 1.0f) * alpha;
            float edge = sstep(0.004f, -0.004f, d);
            float printed = step(thresh, lit);
            bool sheet = s[15] >= 1.0f;
            dst = mix(dst, mix(sheet ? SHEET_BG : BG, sheet ? SHEET_RED : RED, printed), edge);
            da = da + (1.0f - da) * edge;
            touched = true;
        }
    }
    if (!touched) return;
    // A surface's and a beam's slow gradients are dithered 1 bit (screen-static TPDF) so they never
    // band, fading out within one code of black and white so exact 0 and 255 stay clean.
    float3 v = clamp(dst, 0.0f, 1.0f) * 255.0f;
    if (grain > 0.0f) {
        v += (grain * bs_tpdf(uint2(gx, gy))) * clamp(min(v, 255.0f - v), 0.0f, 1.0f);
    }
    float3 o = clamp(floor(v + 0.5f), 0.0f, 255.0f);
    img[idx] = uchar4(uchar(o.z), uchar(o.y), uchar(o.x), uchar(clamp(da, 0.0f, 1.0f) * 255.0f + 0.5f));
}
