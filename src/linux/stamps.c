// CPU reference for the procedural stamp wire format. Uses clang vectors so
// the math can follow shader_stamps_mac.m and shader_ink_mac.m directly.
#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include "custom.h"
#include "rows.h"
#include <math.h>
#ifdef _WIN32
// pthread_once and the C11 once cell water.h seeds; no POSIX headers on Windows.
#include "../win/compat.h"
#else
#include <pthread.h>
#endif
#include <stddef.h>
#include <stdlib.h>

#include "stamps_internal.h"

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
_Static_assert(sizeof(struct BsShaderUni) == 32, "BsShaderUni must be 32 bytes");
_Static_assert(offsetof(struct BsShaderUni, h) == 4 && offsetof(struct BsShaderUni, count) == 8 &&
               offsetof(struct BsShaderUni, y0) == 12 && offsetof(struct BsShaderUni, x0) == 16 &&
               offsetof(struct BsShaderUni, stride) == 20 && offsetof(struct BsShaderUni, scale) == 24 &&
               offsetof(struct BsShaderUni, pad1) == 28, "BsShaderUni offsets");

static void shader_stamp_pass(uchar4 *img, const float *rects,
                              struct BsShaderUni u, uint2 gid) {
  uint gx = gid.x + u.x0;
  uint gy = gid.y + u.y0;
  if (gx >= u.w || gy >= u.h)
    return;
  float2 px = float2((float)(gx), (float)(gy)) + 0.5f;
  float2 css = px / u.scale;
  uint idx = gy * u.stride + gx;
  float3 dst = ((float3)(0.0f));
  float da = 0.0f;
  bool loaded = false, from_byte = false; uchar4 dst8 = {0};
  bool touched = false;
  float grain = 0.0f;
  for (uint r = 0; r < u.count; r++) {
    const float *s = rects + r * 16u;
    float kind = s[0];
    float alpha = s[8];
    if (alpha < 0.004f || kind > 5.5f)
      continue;
    float rx = s[1];
    float ry = s[2];
    float rw = s[3];
    float rh = s[4];
    if (kind < 1.5f) {
      // CAUSTIC_BAR (BenchCharts.tsx)
      float halfH = rh * 0.5f;
      float lx = css.x - rx;
      float ly = css.y - (ry + halfH);
      if (abs(ly) > halfH || lx < 0.0f)
        continue;
      float rightEdge = rw - 1.0f;
      if (lx > rightEdge)
        continue;
      float f = clamp(s[7], 0.006f, 1.0f);
      float barEnd = max(3.0f, f * rightEdge);
      float ux = clamp(lx / max(barEnd, 1.0f), 0.0f, 1.0f);
      float t = s[5] * 0.8f;
      float muted = clamp(s[12], 0.0f, 1.0f);
      bool sheet = s[15] >= 1.0f;
      if (lx <= barEnd) {
        sh_load(img, idx, dst, da, loaded, dst8, from_byte);
        float thresh = bs_ign(floor(px / max(s[6], 1.0f)));
        float e = clamp(s[9], 0.0f, 1.0f);
        float c = causticAt(float2(lx, ly), s[10], t + e * 1.4f);
        float tip = sstep(0.68f, 1.0f, ux) * (0.28f + e * 0.42f);
        float lit =
            clamp((0.44f + 0.60f * c + tip + e * 0.36f) * alpha, 0.0f, 1.0f);
        float3 ink = mix(sheet ? SHEET_RED : RED, sheet ? SHEET_WET : CORAL,
                         sstep(0.55f, 1.0f, ux) * e * 0.65f);
        float3 winCol = mix(sheet ? SHEET_BG : BG, ink, step(thresh, lit));
        float3 mutedCol = ((float3)(0.20f)) * alpha;
        dst = mix(winCol, mutedCol, muted);
        da = 1.0f;
        touched = true; from_byte = false;
      } else {
        // The wake of a sheet bar that is shortening, printed over the void in
        // the bar's ink.
        float wakeLen = clamp(s[15] - 1.0f, 0.0f, 1.0f) * rightEdge - barEnd;
        if (sheet && wakeLen > 0.5f && lx <= barEnd + wakeLen) {
          float wet = powf(1.0f - (lx - barEnd) / wakeLen, 1.5f) *
                      sstep(0.0f, 26.0f, wakeLen);
          if (wet * (0.36f + 0.62f * causticAt(float2(lx, ly), s[10], t)) *
                  alpha >
              bs_ign(floor(px / max(s[6], 1.0f)))) {
            dst = SHEET_RED;
            da = 1.0f;
            loaded = true;
            touched = true; from_byte = false;
          }
        }
        float va = clamp(s[11], 0.0f, 1.0f) * alpha * (1.0f - muted);
        if (va < 0.004f)
          continue;
        sh_load(img, idx, dst, da, loaded, dst8, from_byte);
        float3 col = BG;
        bool knocked = lx >= s[13] && lx <= s[14];
        float diag = gmod(lx + ly, 6.0f);
        if (diag < 1.1f && !knocked)
          col = HATCH * va;
        if (abs(abs(ly) - (halfH - 0.4f)) < 0.55f || lx >= rightEdge - 0.8f)
          col = FRAME * va;
        // The void lightens: brackets and labels drawn inside it stay on top.
        dst = max(dst, col);
        da = 1.0f;
        touched = true; from_byte = false;
      }
    } else if (kind > 4.5f) {
      // HATCH_SPAN (src/gpu/shader.blood): translucent 45-degree hairlines,
      // added in linear light.
      float lx = css.x - rx;
      float ly = css.y - ry;
      float reveal = clamp(s[7], 0.0f, 1.0f) * rw;
      if (lx < -1.0f || lx > reveal + 1.0f || ly < -1.0f || ly > rh + 1.0f)
        continue;
      float sc = u.scale;
      float cov = clamp(lx * sc + 0.5f, 0.0f, 1.0f) *
                  clamp((reveal - lx) * sc + 0.5f, 0.0f, 1.0f) *
                  clamp(ly * sc + 0.5f, 0.0f, 1.0f) *
                  clamp((rh - ly) * sc + 0.5f, 0.0f, 1.0f);
      if (cov <= 0.0f)
        continue;
      float pitch = max(s[5], 1.0f);
      float lw = clamp(s[6], 0.1f, pitch);
      // Lines run along x + y = const (rising to the right), `pitch` apart
      // across.
      float period = pitch * 1.41421356f;
      float dist = abs(gmod(lx + ly, period) - 0.5f * period) * 0.70710678f;
      float line = clamp((0.5f * lw - dist) * sc + 0.5f, 0.0f, 1.0f);
      if (s[15] > s[14])
        line *= 1.0f - sstep(s[14] - 5.0f, s[14], lx) *
                           (1.0f - sstep(s[15], s[15] + 5.0f, lx));
      float hair = clamp((lw - ly) * sc + 0.5f, 0.0f, 1.0f);
      float lead = 1.0f + clamp(s[9], 0.0f, 4.0f) * exp(-(reveal - lx) / 28.0f);
      float fill = clamp(s[10], 0.0f, 1.0f);
      float3 E = max(float3(s[11], s[12], s[13]), ((float3)(0.0f))) *
                 (alpha * cov * lead * max(max(line, hair * 1.25f), fill));
      if (max(E.r, max(E.g, E.b)) < 2.0e-4f)
        continue;
      sh_load(img, idx, dst, da, loaded, dst8, from_byte);
      dst = sf_to_srgb(ob_expose((from_byte ? bs_bgra_lin(dst8) : sf_to_lin(dst)), E));
      grain = max(grain, 1.0f);
      touched = true; from_byte = false;
    } else if (kind > 3.5f) {
      // OPTICAL_BEAM (src/gpu/shader.blood): a volumetric beam and its impact
      // flare, added in linear light.
      float half_h = rh * 0.5f;
      float needle = max(s[14], 1.0f);
      float reach = max(2.0f * needle, 48.0f);
      float lx = css.x - rx;
      float dy = css.y - (ry + half_h);
      float ady = abs(dy);
      float out_x = max(max(-lx, lx - rw), 0.0f);
      if (ady >= half_h || out_x >= reach)
        continue;
      float head = clamp(s[7], 0.0f, 1.0f) * rw;
      float core = max(s[6], 0.2f);
      if (lx - head > max(80.0f * core, 6.5f * needle))
        continue;
      float e = clamp(s[9], 0.0f, 3.0f);
      float t = s[5];
      float seed = s[10];
      float3 tint = max(float3(s[11], s[12], s[13]), ((float3)(0.0f)));
      float tmax = max(tint.r, max(tint.g, tint.b));
      // A warm beam burns incandescent where it is hottest: its flare leans to
      // orange, unless flags >= 0.5 (preserve_hue) keeps it on tint's hue.
      float warmth = s[15] >= 0.5f ? 0.0f : clamp((tint.r - tint.b) / max(tmax, 1.0e-4f), 0.0f, 1.0f);
      float3 hot = tint + warmth * tmax * float3(0.0f, 0.13f, 0.07f);
      float3 ember = tint + warmth * tmax * float3(0.0f, 0.21f, 0.09f);
      // The core is white-hot: a warm white on a warm beam, a faintly cool one
      // on a cool beam.
      float3 white = mix(mix(((float3)(1.0f)), tint / max(tmax, 1.0e-4f), 0.3f),
                         float3(1.0f, 0.85f, 0.62f), warmth);
      float lum = min(tmax, 1.0f);
      float3 E = ((float3)(0.0f));
      if (head > 0.01f) {
        // The body: distance to the segment origin..head, a comet brightest
        // (and widest) at its head.
        float ax = clamp(lx, 0.0f, head);
        float d = length(float2(lx - ax, dy));
        float along = ax / head;
        float taper = 0.08f + 0.92f * powf(along, 1.4f);
        float ripple =
            1.0f + 0.05f * sinf(6.2831853f * (lx / 41.0f - t) + seed * 2.4f) +
            0.03f * sinf(6.2831853f * (lx / 13.0f - t * 1.6f) + seed * 5.1f);
        float body = taper * ripple;
        E += white * (2.5f * powf(lum, 0.3f) * body *
                      ob_gauss(d, core * (0.95f + 0.45f * along)));
        // The sheath, a mid glow and a wide volumetric haze, all of the tint.
        // Gaussian caps keep zero slope at the head (no vertical crease) and
        // vanish before 80 * core.
        float past_head = max(lx - head, 0.0f);
        float cap_mid = past_head == 0.0f ? 1.0f : ob_gauss(past_head, 8.0f * core);
        float cap_haze = past_head == 0.0f ? 1.0f : ob_gauss(past_head, 18.0f * core);
        E += tint * (body * (7.5f * exp(-d / (core * (1.6f + 1.6f * along))) +
                             cap_mid * 0.82f * exp(-d / (5.0f * core)) +
                             cap_haze * 0.13f * exp(-d / (30.0f * core))));
      }
      if (e > 0.001f) {
        // The impact flare at the head.
        float dx = lx - head;
        float rr = length(float2(dx, dy));
        float lum2 = lum * lum;
        // A saturating Gaussian needle: at full radiance its amplitude is far
        // past white, so it reads as a hard white-hot spindle 'needle' points
        // tall each way; a dim beam's is a soft glint of the same shape.
        float hn = needle * (0.55f + 0.45f * e) *
                   (1.0f + 0.025f * sinf(6.2831853f * t * 2.2f + seed));
        float sy = 0.272f * hn;
        E += white * (430.0f * e * powf(lum, 2.85f) * ob_gauss(dy, sy) *
                      ob_gauss(dx, 0.5f * core));
        float v = ady / hn;
        float v2 = min(v * v, 1.0f);
        // Its hot fringe, narrowing toward the tips.
        float fringe = 2.7f * (1.0f - sstep(0.8f, 1.15f, v)) *
                       ob_gauss(dx, 3.3f * core * (1.0f - 0.6f * v2));
        // The vertical streak off each tip, and a hairline of it out to the
        // edge of the field.
        float past = max(ady - 0.85f * hn, 0.0f);
        float streak =
            1.0f * sstep(0.7f, 0.95f, v) * exp(-past / (0.3f * needle)) *
                ob_gauss(dx, 4.0f * core) +
            0.07f * exp(-ady / (1.6f * needle)) * ob_gauss(dx, 1.5f * core);
        // A tight bloom on the impact point and a short horizontal streak.
        float bloom = 1.4f * ob_gauss(rr, 0.11f * needle);
        float hstreak =
            0.2f * ob_gauss(dy, 0.6f * core) * exp(-abs(dx) / (0.5f * needle));
        E += hot * (e * lum2 * (fringe + streak + bloom + hstreak));
        // Halation, an ember orange: a tall oval round the needle, and the
        // beam's light piled up against the needle's near side.
        float grow = 0.8f + 0.2f * e;
        float2 hq =
            float2(dx / (0.42f * needle * grow), dy / (0.78f * needle * grow));
        float2 pq = float2((dx + 0.45f * needle) / (0.23f * needle),
                           dy / (0.6f * needle * grow));
        E += ember * (e * lum2 *
                      (0.24f * exp(-0.5f * dot(hq, hq)) +
                       0.36f * exp(-0.5f * dot(pq, pq))));
      }
      // The field closes smoothly at its top and bottom edges and `reach` past
      // its ends.
      E *= alpha * (1.0f - sstep(0.72f * half_h, half_h, ady)) *
           (1.0f - sstep(0.5f * reach, reach, out_x));
      if (max(E.r, max(E.g, E.b)) < 2.0e-4f)
        continue;
      sh_load(img, idx, dst, da, loaded, dst8, from_byte);
      dst = sf_to_srgb(ob_expose((from_byte ? bs_bgra_lin(dst8) : sf_to_lin(dst)), E));
      grain = max(grain, 1.0f);
      touched = true; from_byte = false;
    } else if (kind > 2.5f) {
      // SURFACE (src/gpu/surface.blood): a lit material, composited in linear
      // light.
      float2 hs = float2(rw, rh) * 0.5f;
      float2 p = css - float2(rx + hs.x, ry + hs.y);
      float elev = max(s[7], 0.0f);
      float reach = 4.0f + 52.0f * elev, top_reach = 4.0f + 30.0f * elev;
      if (abs(p.x) > hs.x + reach || p.y < -hs.y - top_reach || p.y > hs.y + reach) continue;
      float rad = max(s[5], 0.0f);
      float d = sdSurface(p, hs, rad), dpt = d, cov = 0.0f, sh = 0.0f;
      float2 nrm = float2(0.0f, 0.0f);
      // Each central-diff component is <= 1 (|g| <= sqrt(2)), so d > 0.75/scale gives cov == 0.
      if (d > 0.75f / u.scale) {
        if (elev <= 0.001f) continue;
      } else {
        float2 g = float2(sdSurface(p + float2(0.25f, 0.0f), hs, rad) - sdSurface(p - float2(0.25f, 0.0f), hs, rad),
                          sdSurface(p + float2(0.0f, 0.25f), hs, rad) - sdSurface(p - float2(0.0f, 0.25f), hs, rad)) * 2.0f;
        float gl = max(length(g), 0.0001f);
        nrm = g / gl; dpt = d / gl;
        cov = clamp(0.5f - dpt * u.scale, 0.0f, 1.0f);
      }
      // Drop shadows on the SDF: only visible where cov < 1.
      if (elev > 0.001f && cov < 1.0f) {
        float amb = 0.30f * sf_shadow(sdSurface(p - float2(0.0f, 1.5f * elev), hs, rad), 3.0f * elev + 0.5f);
        float2 khs = float2(max(hs.x - 3.0f, 0.0f), max(hs.y - 3.0f, 0.0f));
        float key = 0.42f * sf_shadow(sdSurface(p - float2(0.0f, 11.0f * elev), khs, max(rad - 3.0f, 0.0f)), 13.0f * elev + 0.5f);
        sh = clamp(amb + key * (1.0f - amb), 0.0f, 1.0f);
      }
      if (cov <= 0.0f && sh < 0.003f) continue;
      float v = clamp(p.y / max(rh, 1.0f) + 0.5f, 0.0f, 1.0f);
      float vs = v * v * (3.0f - 2.0f * v);
      float style = s[6];
      float3 body;
      float fa = 1.0f;
      if (style < 0.5f) {
        // Glass: a clear smoked pane, a touch denser toward the lit top.
        body = ((float3)(1.0f));
        fa = mix(0.030f, 0.010f, vs);
      } else if (style < 1.5f) {
        // Sculpted dark: graphite that falls from #17181B at the lit top to
        // #0B0B0D.
        body = mix(float3(0.00857f, 0.00913f, 0.01096f),
                   float3(0.00335f, 0.00335f, 0.00402f), vs);
      } else {
        // Brushed ink: long horizontal streaks, +-14% of a deep ink body.
        float streak = noise(float2(p.x * 0.021f + s[10] * 7.3f, p.y * 2.3f + s[10] * 3.1f));
        float fw = sstep(2.0f, 5.1f, u.scale);
        float fine = fw > 0.0f ? (noise(float2(p.x * 0.09f + s[10], p.y * 5.1f)) - 0.5f) * fw : 0.0f;
        body = mix(float3(0.00700f, 0.00750f, 0.00972f), float3(0.00368f, 0.00402f, 0.00518f), vs) *
               (1.0f + 0.28f * (0.65f * (streak - 0.5f) + 0.35f * fine));
      }
      body *= float3(max(s[11], 0.0f), max(s[12], 0.0f), max(s[13], 0.0f));
      // The rim: a ~1 pt hairline whose light follows the surface normal round
      // the corners.
      float di = max(-dpt, 0.0f);
      float2 L = normalize(float2(-0.14f, -1.0f));
      float lit = clamp(dot(nrm, L), 0.0f, 1.0f);
      float back = clamp(-dot(nrm, L), 0.0f, 1.0f);
      float hair = 1.0f - sstep(0.15f, 1.15f, di);
      float bevel = 1.0f - sstep(0.0f, 9.0f, di);
      float rimk = max(s[9], 0.0f) * (style < 0.5f ? 1.25f : 1.0f);
      float rim_hair = hair > 0.0f
          ? hair * (0.030f + 0.250f * powf(lit, 1.6f) + 0.012f * back)
          : 0.0f;
      float rim = rimk * (rim_hair + bevel * bevel * 0.016f * lit);
      float al = clamp(alpha, 0.0f, 1.0f);
      sh_load(img, idx, dst, da, loaded, dst8, from_byte);
      float3 C = (body * fa + ((float3)(rim))) * cov * al;
      float A = (cov * fa + sh * (1.0f - cov)) * al;
      float3 dl = (from_byte ? bs_bgra_lin(dst8) : sf_to_lin(dst));
      if (s[15] > 0.5f) {
        dl = dl + (1.0f - da) * C;
        da = da + (1.0f - da) * A;
      } else {
        dl = C + (1.0f - A) * dl;
        da = A + (1.0f - A) * da;
      }
      dst = sf_to_srgb(dl);
      grain = max(grain, clamp(s[14], 0.0f, 1.0f));
      touched = true; from_byte = false;
    } else {
      // CAUSTIC_DROP (CausticDrop.tsx)
      float2 c = float2(rx + rw * 0.5f, ry + rh * 0.5f);
      float res = rh / 0.98272f;
      if (abs(css.x - c.x) > res * 0.5f || abs(css.y - c.y) > res * 0.5f)
        continue;
      float2 uv = float2(css.x - c.x, c.y - css.y) / res;
      float d = sdBloodDrop(uv);
      if (s[15] >= 1.5f) {
        // The solid drop: flat ink under 0.75 px of analytic coverage, nothing
        // dithered.
        float cov = clamp(0.5f - d * res * u.scale / 1.5f, 0.0f, 1.0f) *
                    clamp(alpha, 0.0f, 1.0f);
        if (cov <= 0.0f)
          continue;
        sh_load(img, idx, dst, da, loaded, dst8, from_byte);
        dst = mix(dst, SHEET_RED, cov);
        da = da + (1.0f - da) * cov;
        touched = true; from_byte = false;
        continue;
      }
      if (d > 0.004f)
        continue;
      sh_load(img, idx, dst, da, loaded, dst8, from_byte);
      float thresh = bs_ign(floor(px / max(s[6], 1.0f)));
      float t = s[5] * s[11];
      float2 p = uv * (3.6f + d * 4.0f);
      float w1 = sinf(p.x * 2.6f + t * 1.1f + fbm5(p + t * 0.25f) * 4.2f);
      float w2 = sinf(p.y * 3.1f - t * 0.9f + fbm5(p * 1.3f - t * 0.2f) * 3.8f);
      float caust = powf(clamp(0.5f + 0.5f * (w1 * w2), 0.0f, 1.0f), 1.4f);
      float rim = sstep(-0.04f, 0.0f, d) * 0.65f;
      float lit = clamp(0.38f + 0.68f * caust + rim + s[9], 0.0f, 1.0f) * alpha;
      float edge = sstep(0.004f, -0.004f, d);
      float printed = step(thresh, lit);
      bool sheet = s[15] >= 1.0f;
      dst =
          mix(dst, mix(sheet ? SHEET_BG : BG, sheet ? SHEET_RED : RED, printed),
              edge);
      da = da + (1.0f - da) * edge;
      touched = true; from_byte = false;
    }
  }
  if (!touched)
    return;
  // A surface's and a beam's slow gradients are dithered 1 bit (screen-static
  // TPDF) so they never band.
  float3 v = clamp(dst, 0.0f, 1.0f) * 255.0f;
  if (grain > 0.0f) v += (grain * bs_tpdf(uint2(gx, gy))) * clamp(min(v, 255.0f - v), 0.0f, 1.0f);
  float3 o = clamp(floor(v + 0.5f), 0.0f, 255.0f);
  img[idx] = uchar4(uchar(o.z), uchar(o.y), uchar(o.x),
                    uchar(clamp(da, 0.0f, 1.0f) * 255.0f + 0.5f));
}

#include "water.h"
static _Thread_local char diagnostic[BS_ERROR_CAP];
extern bool bs_consume_fault(void);
static _Thread_local unsigned phase;
enum { STAMP_PAR_PIXELS = 16384u };
typedef struct {
  uchar4 *img;
  const float *rect;
  struct BsShaderUni u;
  unsigned ux0, ux1, uy0;
} StampJob;
static void stamp_row(void *ctx, unsigned ri) {
  const StampJob *j = ctx;
  unsigned y = j->uy0 + ri;
  for (unsigned x = j->ux0; x < j->ux1; x++)
    shader_stamp_pass(j->img, j->rect, j->u, uint2(x, y));
}
typedef struct {
  uchar4 *img;
  const float *p;
  struct BsInkUni u;
  unsigned w;
} InkJob;
static void ink_row(void *ctx, unsigned y) {
  const InkJob *j = ctx;
  for (unsigned x = 0; x < j->w; x++)
    ink_water_pass(j->img, j->p, j->u, uint2(x, y));
}
uint64_t bloodshot_shader_last_error(uint8_t *out, uint64_t n) {
  return bs_err_copy(diagnostic, sizeof diagnostic, out, n);
}
uint64_t bloodshot_shader_apply_slice(uint8_t *data, uint64_t n, uint32_t w,
                                         uint32_t h, float scale,
                                         const float *rect, uint64_t nr,
                                         uint32_t count) {
  return bs_stamps(data,n,w,h,scale,rect,nr,count,NULL);
}
uint64_t bs_stamps(uint8_t *data,uint64_t n,uint32_t w,uint32_t h,float scale,
                   const float *rect,uint64_t nr,uint32_t count,const float *plate) {
  diagnostic[0]=0;
  if (w > 8192 || h > 8192) {
    bs_err_set(diagnostic, sizeof diagnostic,
               "ShaderStamp frame dimensions exceed 8192");
    return 0;
  }
  if (!data || !w || !h || n < 4ull * w * h ||
      count > 256 || nr < 16ull * count || (!rect && count))
    return 0;
  if (!(scale > 0) || !isfinite(scale)) {
    bs_err_set(diagnostic, sizeof diagnostic,
               "ShaderStamp scale must be a finite positive number");
    return 0;
  }
  for (unsigned i = 0; i < 16u * count; i++) {
    if (!isfinite(rect[i])) {
      bs_err_set(diagnostic, sizeof diagnostic, "non-finite stamp parameter");
      return 0;
    }
  }
  bool stamps = false;
  for (unsigned k = 0; k < count; k++) {
    const float *p = rect + 16 * k;
    if (p[0] == 7.f) {
      if (count - k < 2)
        return 0;
      k++;
      continue;
    }
    if (p[0] == 6) {
      if (count - k < 3) return 0;
      k += 2;
      continue;
    }
    stamps |= p[0] <= 5.5f;
  }
  if (bs_consume_fault()) {
    bs_err_set(diagnostic, sizeof diagnostic,
               stamps ? "ShaderStamp compute encoder failed"
                      : "InkWater compute encoder failed");
    return 0;
  }
  if (stamps) {
    float bx0 = (float)w, by0 = (float)h, bx1 = 0.f, by1 = 0.f;
    for (unsigned k = 0; k < count; k++) {
      const float *s = rect + 16 * k;
      if (s[8] < 0.004f || s[0] > 5.5f) continue;
      float rx = s[1], ry = s[2], rw = s[3], rh = s[4], x0 = rx, y0 = ry, x1 = rx + rw, y1 = ry + rh;
      if (s[0] > 4.5f) {
        x0 -= 1.f;
        y0 -= 1.f;
        x1 = rx + clamp(s[7], 0.f, 1.f) * rw + 1.f;
        y1 += 1.f;
      }
      else if (s[0] > 3.5f) {
        float rch = fmaxf(2.f * fmaxf(s[14], 1.f), 48.f);
        x0 -= rch;
        x1 += rch;
      }
      else if (s[0] > 2.5f) {
        float el = fmaxf(s[7], 0.f), rch = 4.f + 52.f * el;
        x0 -= rch;
        x1 += rch;
        y0 -= 4.f + 30.f * el;
        y1 += rch;
      }
      else if (s[0] >= 1.5f) {
        float hr = rh / (2.f * 0.98272f), cx = rx + rw * .5f, cy = ry + rh * .5f;
        x0 = cx - hr;
        x1 = cx + hr;
        y0 = cy - hr;
        y1 = cy + hr;
      }
      bx0 = fminf(bx0, x0 * scale);
      by0 = fminf(by0, y0 * scale);
      bx1 = fmaxf(bx1, x1 * scale);
      by1 = fmaxf(by1, y1 * scale);
    }
    unsigned ux0 = bx0 > 1.f ? (unsigned)fminf(floorf(bx0) - 1.f, (float)w) : 0u,
        ux1 = bx1 > 0.f ? (unsigned)fminf(ceilf(bx1) + 1.f, (float)w) : 0u;
    unsigned uy0 = by0 > 1.f ? (unsigned)fminf(floorf(by0) - 1.f, (float)h) : 0u,
        uy1 = by1 > 0.f ? (unsigned)fminf(ceilf(by1) + 1.f, (float)h) : 0u;
    pthread_once(&srgb_lut_once, init_srgb_lut);
    struct BsShaderUni u = {w, h, count, 0, 0, w, scale, 0};
    if (ux1 > ux0 && uy1 > uy0) {
      StampJob job = {(uchar4 *)data, rect, u, ux0, ux1, uy0};
      unsigned rows = uy1 - uy0;
      if ((uint64_t)(ux1 - ux0) * rows >= STAMP_PAR_PIXELS) bs_rows(rows, stamp_row, &job);
      else for (unsigned r = 0; r < rows; r++) stamp_row(&job, r);
    }
  }
  for (unsigned k = 0; k < count; k++) {
    const float *p = rect + 16 * k;
    if (p[0] == 7) {
      if (count - k < 2) return 0;
      const char *error=bs_custom(data,false,plate,w,h,scale,p);
      if (error) {
        bs_err_set(diagnostic,sizeof diagnostic,error);
        return 0;
      }
      k++;
      continue;
    }
    if (p[0] != 6) continue;
    if (count - k < 3) return 0;
    k += 2;
    if (p[8] < .004f) continue;
    pthread_once(&once, init_noise);
    unsigned ink_ph = p[15] >= 1 && p[15] < 65536 ? (unsigned)p[15] - 1 : phase;
    struct BsInkUni u = {w, h, 0, 0, w, scale, ink_ph, 0, p[1] * scale, p[2] * scale, (p[1] + p[3]) * scale, (p[2] + p[4]) * scale};
    if (u.ex0 < 1)
      u.ex0 = fminf(0, u.ex0);
    if (u.ey0 < 1)
      u.ey0 = fminf(0, u.ey0);
    if (u.ex1 > w - 1)
      u.ex1 = fmaxf(w, u.ex1);
    if (u.ey1 > h - 1)
      u.ey1 = fmaxf(h, u.ey1);
    InkJob job = {(uchar4 *)data, p, u, w};
    if ((uint64_t)w * h >= STAMP_PAR_PIXELS) bs_rows(h, ink_row, &job);
    else for (unsigned y = 0; y < h; y++) ink_row(&job, y);
  }
  return 1;
}
typedef struct {
  float4 sum;
  unsigned lo, hi;
} Tap;
static _Thread_local Tap *taps;
static _Thread_local uint32_t width, height;
typedef struct {
  const uchar4 *src;
  uchar4 *dst;
  Tap *taps;
  uint32_t w;
  float weight;
  bool first, last, want_dither;
} ShutterJob;
static void shutter_row(void *ctx, unsigned py) {
  const ShutterJob *j = ctx;
  unsigned row = py * j->w;
  for (unsigned px = 0; px < j->w; px++) {
    unsigned i = row + px;
    Tap *t = j->taps + i;
    uchar4 b = j->src[i];
    float4 v = {srgb_lin_lut[b.z], srgb_lin_lut[b.y], srgb_lin_lut[b.x], b.w / 255.f};
    unsigned y = (54 * b.z + 183 * b.y + 19 * b.x + 128) >> 8;
    t->lo = j->first ? y : min(y, t->lo);
    t->hi = max(y, t->hi);
    t->sum += v * j->weight;
    if (j->last) {
      bool moved = fabsf(t->sum[0] - v[0]) > 1e-5f + .002f * v[0] ||
          fabsf(t->sum[1] - v[1]) > 1e-5f + .002f * v[1] ||
          fabsf(t->sum[2] - v[2]) > 1e-5f + .002f * v[2];
      bool dither = j->want_dither && (t->hi <= 48 ? (t->hi != t->lo || moved) : t->hi - t->lo >= 2);
      float d = dither ? bs_tpdf(uint2(px, py)) * (1.f / 255.f) : 0.f;
      j->dst[i] = bs_bgra(sf_to_srgb(t->sum.rgb) + d, t->sum.a);
    }
  }
}
uint64_t bloodshot_shutter_step_slice(const uint8_t *data, uint64_t n,
                                         uint32_t w, uint32_t h, float weight,
                                         uint32_t flags, uint8_t *out,
                                         uint64_t cap) {
  bool first = flags & 1, last = flags & 2;
  if (!data || !w || !h || w > 8192 || h > 8192 || n < 4ull * w * h ||
      (last && (!out || cap < 4ull * w * h)) || bs_consume_fault()) {
    phase = 0;
    return 0;
  }
  if (first) {
    free(taps);
    taps = calloc(w * h, sizeof(*taps));
    width = w;
    height = h;
    phase = 0;
  }
  if (!taps || width != w || height != h)
    return 0;
  pthread_once(&srgb_lut_once, init_srgb_lut);
  ShutterJob job = {(const uchar4 *)data, (uchar4 *)out, taps, w, weight,
                    first, last, (flags & 4) && !first};
  if ((uint64_t)w * h >= STAMP_PAR_PIXELS) bs_rows(h, shutter_row, &job);
  else for (unsigned py = 0; py < h; py++) shutter_row(&job, py);
  phase = !last && (flags & 4) ? phase + 1 : 0;
  if (last) {
    free(taps);
    taps = NULL;
  }
  return 1;
}
