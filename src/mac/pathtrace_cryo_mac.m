// Lit droplet fields are optical only. Build their bounds once per exposure,
// independently of the fluid checkpoints, air box and legacy mist pockets.
#import "pathtrace_internal.h"
#include <math.h>
#include <stdio.h>

#pragma GCC visibility push(hidden)

NSString *bs_trace_cryo(void) {
    static const char bytes[] = {
#embed "shaders/pathtrace_cryo.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(bytes, sizeof(bytes));
    return s;
}

// Scene3D.cryo_pose uses base = albedo/turbulence, medium = two
// extinctions + growth, detail.z = phase. The four control rows are:
//   cone: end/radius, lamp: bow/width, media: velocity/time,
//   scatter: frequency/tear or peel/seed/shape (jet = 1, shell = 2).
bool bs_cryo_validate(const BsObject *o, char *why, size_t cap) {
    bool jet = o->scatter.w == 1;
    const char *reason = NULL;
    float length2 = simd_length_squared(o->cone.xyz - o->origin.xyz);
    if (!jet && o->scatter.w != 2) reason = "unknown cryo field shape";
    else if (length2 < 1e-12f || !isfinite(length2))
        reason = "cryo field needs distinct endpoints";
    else if (o->cone.w <= 0 || o->lamp.w <= 0 || (jet && o->lamp.w < o->cone.w))
        reason = "cryo field needs positive radii and width, r_sheath >= r_core";
    else if (simd_reduce_min(o->medium.xyz) < 0 || o->scatter.x <= 0)
        reason = "cryo field needs nonnegative extinction and expansion, positive curl_freq";
    else if (simd_reduce_min(o->base) < 0 || simd_reduce_max(o->base) > 1 ||
             o->scatter.y < 0 || o->scatter.y > 1 || fabsf(o->detail.z) > .95f)
        reason = "cryo albedo, turbulence and tear/peel must be in [0, 1], phase_g in [-0.95, 0.95]";
    if (reason && why && cap) snprintf(why, cap, "%s", reason);
    return !reason;
}

bool bs_cryo_add(BsCryoSet *set, const BsObject *o, NSUInteger index, char *err, size_t cap) {
    unsigned count = (unsigned)set->lo.w;
    // Fading a field to zero must restore the pure-steam sampling schedule.
    if (o->medium.x==0 && o->medium.y==0) return true;
    if (count >= BsCryoMax || index >= 16777216) {
        bs_err_set(err, cap, "Scene3D supports up to 32 active cryo fields and 24-bit field indices");
        return false;
    }
    bool jet = o->scatter.w == 1;
    simd_float3 a = o->origin.xyz, b = o->cone.xyz, axis = b - a, bend = 4 * o->lamp.xyz;
    simd_float3 lo = simd_min(a, b), hi = simd_max(a, b);
    float growth = 0;
    if (jet) {
        simd_float3 mid = .5f * axis + o->lamp.xyz;
        growth = o->medium.z * (simd_length(mid) + simd_length(axis-mid));
        // Extremize the two sides of the expanding sweep separately.
        // Padding the entire centerline by the tail radius would admit
        // many empty chords around a narrow outlet.
        for (int side = -1; side <= 1; side += 2) {
            float scale = 1.5f * side;
            for (int k = 0; k < 3; ++k) {
                float d = axis[k] + scale * growth;
                float t = bend[k]==0 ? 0 : fminf(1, fmaxf(0, .5f * (1 + d / bend[k])));
                float edge = a[k] + scale * o->lamp.w;
                float v = edge + t * (d + (1-t) * bend[k]);
                if (side < 0) lo[k] = fminf(v, fminf(edge, edge+d));
                else hi[k] = fmaxf(v, fmaxf(edge, edge+d));
            }
        }
    } else {
        // The cylinder ends are planes. Only its transverse axes widen.
        float r = o->cone.w + o->lamp.w * (2 + 5 * o->scatter.y);
        simd_float3 n = simd_normalize(axis);
        simd_float3 pad;
        for (int k = 0; k < 3; ++k)
            pad[k] = r * sqrtf(fmaxf(0, 1-n[k]*n[k]));
        lo -= pad; hi += pad;
    }
    float freq = o->scatter.x, time = o->media.w, seed = o->scatter.z;
    simd_float3 shift = simd_fract(seed * simd_make_float3(.618034f, .414214f, .732051f)) * 97;
    shift -= time * freq * o->media.xyz;
    if (!isfinite(growth) || !isfinite(simd_reduce_max(simd_abs(shift))) ||
        !isfinite(simd_reduce_max(simd_abs(lo) + simd_abs(hi)))) {
        bs_err_set(err, cap, "Scene3D cryo bounds or advection overflow");
        return false;
    }
    set->field[count] = (BsCryoField){
        .lo = simd_make_float4(lo, (float)index), .hi = simd_make_float4(hi, o->scatter.w),
        .origin = simd_make_float4(a, o->cone.w), .axis = simd_make_float4(axis, o->lamp.w),
        .bend = simd_make_float4(bend, growth), .flow = simd_make_float4(shift, freq),
        .medium = simd_make_float4(o->medium.xy, o->base.w, o->scatter.y)
    };
    set->lo = simd_make_float4(count ? simd_min(set->lo.xyz, lo) : lo, (float)(count + 1));
    set->hi = simd_make_float4(count ? simd_max(set->hi.xyz, hi) : hi, 0);
    return true;
}

#pragma GCC visibility pop
