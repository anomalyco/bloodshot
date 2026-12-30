// Physical light sources, inhomogeneous volumes, and SAOH many-light BVH host.
#import "media_shared.h"
#import "pathtrace_internal.h"
#include "../gpu/light_tree.h"
#include "../gpu/pathtrace_map_abi.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_light(void) {
    static const char k_tracking[] = {
#embed "shaders/pathtrace_medium_tracking.metal.inc"
    };
    static const char k_vis[] = {
#embed "shaders/pathtrace_light_visibility.metal.inc"
    };
    static const char k_msl[] = {
#embed "shaders/pathtrace_light.metal.inc"
    };
    static const char k_tree[] = {
#embed "shaders/pathtrace_light_tree.metal.inc"
    };
    static NSString *s;
    if (!s) {
        s = [@[
            bs_embed_msl(k_tracking, sizeof(k_tracking)),
            bs_embed_msl(k_vis, sizeof(k_vis)),
            bs_embed_msl(k_msl, sizeof(k_msl)),
            bs_embed_msl(k_tree, sizeof(k_tree)),
        ] componentsJoinedByString:@"\n"];
    }
    return s;
}

static id<MTLBuffer> g_lt_buf;
static NSData *g_lt_key;
static uint32_t g_lt_count;
static float g_lt_env_prob;
static uint64_t g_lt_gobo_gen;
static id<MTLDevice> g_lt_dev;

typedef struct {
    uint64_t gen;
    uint32_t offset;
    bool valid;
    float mean;
} BsGoboMeanEntry;

enum { BS_GOBO_CACHE_CAP = 64 };
static BsGoboMeanEntry g_gobo_cache[BS_GOBO_CACHE_CAP];

// Mean linear red-channel transmittance of a Spot3D gobo binding, cached by
// (maps_gen, map_offset) under the caller's canvas lock (same as bs_trace_dome).
// Returns 0.0 only when every texel has R <= 0 (truly black); otherwise clamps
// to [1e-4, 1e6] so importance sampling stays unbiased without fireflies.
float bs_spot_gobo_mean(float binding, uint64_t *outGen) {
    if (!(binding > 0.f) || binding >= (float)BS_MAP_BIND_MAX || binding != floorf(binding))
        return 1.f;
    const uint32_t index = (uint32_t)binding & BS_MAP_BIND_MASK;
    const uint32_t *record = bs_map_record((float)index);
    if (!record) return 1.f;

    uint64_t gen = 0;
    uint32_t off = 0;
    const bool hasKey = bs_map_key(record, &gen, &off);
    if (outGen && hasKey) *outGen = gen;
    const uint32_t slot = (off ^ (off >> 6)) & (BS_GOBO_CACHE_CAP - 1u);
    if (hasKey && g_gobo_cache[slot].valid &&
        g_gobo_cache[slot].gen == gen && g_gobo_cache[slot].offset == off) {
        return g_gobo_cache[slot].mean;
    }

    const uint32_t raw = record[0];
    if ((raw & BS_MAP_VOL3D_BIT) != 0u) return 1.f;
    const bool slope = (raw & BS_MAP_SLOPE_BIT) != 0u;
    const bool norm16 = (raw & BS_MAP_NORM16_BIT) != 0u;
    const bool hdr16 = (raw & BS_MAP_HDR16_BIT) != 0u;
    const bool r16 = (raw & BS_MAP_R16_BIT) != 0u;
    size_t w = raw & ~(uint32_t)BS_MAP_FLAGS_MASK;
    size_t h = record[1];
    const void *pixels = record + 2;
    uint8_t *decoded = NULL;
    if (!w) {
        decoded = bs_image_decode_embedded(pixels, h, &w, &h);
        if (!decoded) return 1.f;
        pixels = decoded;
    }
    const size_t n = w * h;
    if (n == 0) { free(decoded); return 1.f; }

    double mean = 0.0;
    bool any = false;
    if (hdr16) {
        const _Float16 *p = (const _Float16 *)pixels;
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float r = (float)p[i * 4u];
            if (isfinite(r) && r > 0.f) { sum += (double)r; any = true; }
        }
        mean = sum / (double)n;
    } else if (norm16 || slope || r16) {
        const uint16_t *p = (const uint16_t *)pixels;
        const size_t stride = norm16 ? 4u : (slope ? 2u : 1u);
        uint64_t sum = 0;
        for (size_t i = 0; i < n; ++i) sum += (uint64_t)p[i * stride];
        any = sum > 0;
        mean = ((double)sum / (double)n) * (1.0 / 65535.0);
    } else {
        const uint8_t *p = (const uint8_t *)pixels;
        uint64_t sum = 0;
        for (size_t i = 0; i < n; ++i) sum += (uint64_t)p[i * 4u];
        any = sum > 0;
        mean = ((double)sum / (double)n) * (1.0 / 255.0);
    }
    free(decoded);

    const float result = !any ? 0.f
        : (!isfinite(mean) ? 1.f : fminf(1e6f, fmaxf(1e-4f, (float)mean)));
    if (hasKey) {
        g_gobo_cache[slot] = (BsGoboMeanEntry){ .gen = gen, .offset = off, .valid = true, .mean = result };
    }
    return result;
}

static inline float lt_emit_energy(simd_float3 e) {
    float r = fmaxf(0.f, e.x), g = fmaxf(0.f, e.y), b = fmaxf(0.f, e.z);
    float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float peak = fmaxf(r, fmaxf(g, b));
    // Blend luminance and peak so saturated emitters (e.g. blue neon) stay well sampled.
    return 0.5f * (lum + peak);
}

static inline void lt_fill_finite(const BsObject *o, uint32_t idx, BsLightTreeInput *out) {
    const float pi = bs_lt_pi();
    const float kind = o->finish.w;
    const float energy = lt_emit_energy(o->emit.xyz);
    *out = (BsLightTreeInput){0};
    out->light_idx = idx;

    simd_float3 z = o->z.xyz;
    float zlen = simd_length(z);
    bool valid_z = zlen > 1e-12f && isfinite(zlen);
    if (valid_z) z /= zlen;

    if (kind == BS_DRAW_POINT_LIGHT) {
        float r = fmaxf(0.f, o->lamp.z);
        simd_float3 c = o->origin.xyz;
        out->bmin[0] = c.x - r; out->bmin[1] = c.y - r; out->bmin[2] = c.z - r;
        out->bmax[0] = c.x + r; out->bmax[1] = c.y + r; out->bmax[2] = c.z + r;
        out->flux = energy;
        if (o->cone.y < 0.f || !valid_z) {
            out->axis[2] = 1.f;
            out->theta_o = pi;
            out->theta_e = 0.5f * pi;
            out->flags = BS_LIGHT_TREE_FLAG_OMNI;
        } else {
            out->axis[0] = z.x; out->axis[1] = z.y; out->axis[2] = z.z;
            out->theta_o = 0.f;
            out->theta_e = fminf(pi, acosf(bs_lt_clampf(o->cone.y, 0.f, 1.f)) + 1e-4f);
        }
    } else {
        // Rectangular aperture: origin + u*x + v*y, u,v in [-0.5, 0.5].
        simd_float3 c = o->origin.xyz;
        simd_float3 h = 0.5f * (simd_abs(o->x.xyz) + simd_abs(o->y.xyz));
        out->bmin[0] = c.x - h.x; out->bmin[1] = c.y - h.y; out->bmin[2] = c.z - h.z;
        out->bmax[0] = c.x + h.x; out->bmax[1] = c.y + h.y; out->bmax[2] = c.z + h.z;
        float flux = o->nx.w * energy;
        if (kind == BS_DRAW_DIFFUSER || kind == BS_DRAW_SILK) flux *= 0.25f;
        if (!valid_z) {
            out->axis[2] = 1.f;
            out->theta_o = pi;
            out->theta_e = 0.5f * pi;
            out->flags = BS_LIGHT_TREE_FLAG_OMNI;
        } else if (kind == BS_DRAW_SPOT) {
            out->axis[0] = z.x; out->axis[1] = z.y; out->axis[2] = z.z;
            out->theta_o = 0.f;
            float theta_e = fminf(pi, acosf(bs_lt_clampf(o->cone.y, -1.f, 1.f)) + 1e-4f);
            if ((o->cone.z > 0.f || o->cone.w > 0.f) && o->cone.y > 0.f) {
                float r = sqrtf(fmaxf(0.f, 1.f - o->cone.y * o->cone.y)) / o->cone.y;
                float dx = o->cone.z > 0.f ? fminf(o->cone.z, r) : r;
                float dy = o->cone.w > 0.f ? fminf(o->cone.w, r) : r;
                float rect = (4.f / pi) * atanf((dx * dy) / sqrtf(1.f + dx * dx + dy * dy));
                float corner = hypotf(dx, dy);
                float boundOmega = 2.f * (1.f - o->cone.y);
                if (corner < r) {
                    // Tighten the bounding cone to the barn-door rectangle corner (exact,
                    // zero false pruning) and normalize the opening fraction against it so
                    // we do not double-count the cone shrinkage inside the beam.
                    theta_e = fminf(theta_e, atanf(corner) + 1e-4f);
                    float s = sqrtf(1.f + corner * corner);
                    boundOmega = 2.f * (corner * corner) / (s * (1.f + s));
                }
                // sqrt(fraction) is Cauchy-Schwarz optimal for binary masks/slits
                // (minimizing E[m * L^2 / p]), avoiding fireflies inside narrow openings.
                if (boundOmega > 0.f) {
                    float doorFrac = fminf(1.f, rect / boundOmega);
                    flux *= sqrtf(fmaxf(1e-4f, doorFrac));
                }
            }
            if (o->lamp.y > 0.f) flux *= sqrtf(bs_spot_gobo_mean(o->lamp.y, NULL));
            out->theta_e = theta_e;
        } else {
            out->axis[0] = z.x; out->axis[1] = z.y; out->axis[2] = z.z;
            out->theta_o = 0.f;
            out->theta_e = 0.5f * pi;
            bool one_sided = (kind == BS_DRAW_STUDIO_LIGHT && o->cone.x > 0.f);
            if (!one_sided) out->flags = BS_LIGHT_TREE_FLAG_TWO_SIDED;
        }
        out->flux = flux;
    }
    if (!isfinite(out->flux) || out->flux <= 0.f) out->flux = 1e-20f;
    else if (out->flux > 1e30f) out->flux = 1e30f;
}

// The global CDF already samples in proportion to sqrt(peak flux). When
// similar panels look like one source from the camera target, descending
// a tree per bounce buys little additional spatial discrimination. Keep
// local importance for mixed rigs, widely separated lamps and large sets.
static bool compact_panel_array(const BsObject *objects, uint32_t count, const float *camera) {
    simd_float3 lo = simd_make_float3(INFINITY, INFINITY, INFINITY), hi = -lo;
    float low = INFINITY, high = 0.f;
    simd_float3 target = simd_make_float3(camera[BS_CAM_TARGET_X], camera[BS_CAM_TARGET_Y], camera[BS_CAM_TARGET_Z]);
    simd_float3 axis = simd_normalize(objects[0].z.xyz);
    for (uint32_t j = 0; j < count; ++j) {
        const BsObject *o = objects + j;
        if (o->finish.w != BS_DRAW_STUDIO_LIGHT || !(o->ny.w > 0.f) ||
            (o->cone.x > 0.f) != (objects[0].cone.x > 0.f) ||
            !(simd_dot(axis, simd_normalize(o->z.xyz)) > 0.95f)) return false;
        float flux = o->nx.w * lt_emit_energy(o->emit.xyz);
        // Even aligned panels can straddle a one-sided cutoff at grazing angles.
        simd_float3 toward = simd_normalize(target - o->origin.xyz);
        float facing = simd_dot(simd_normalize(o->z.xyz), toward);
        if (!((o->cone.x > 0.f ? facing : fabsf(facing)) > 0.5f)) return false;
        low = fminf(low, flux);
        high = fmaxf(high, flux);
        simd_float3 halfSize = 0.5f * (simd_abs(o->x.xyz) + simd_abs(o->y.xyz));
        lo = simd_min(lo, o->origin.xyz - halfSize);
        hi = simd_max(hi, o->origin.xyz + halfSize);
    }
    simd_float3 center = 0.5f * (lo + hi);
    // One stop of flux variation, with the enclosing sphere subtending
    // at most ~40 degrees (radius <= one third of the distance).
    return low > 0.f && high <= 2.f * low &&
           2.25f * simd_length_squared(hi - lo) <= simd_length_squared(center - target);
}

bool bs_trace_light_tree_prepare(BsTrace *frame, uint32_t lights, bool hasPower,
                                 char *err, size_t cap) {
    frame->lightTree = nil;
    BsLightTreeMode mode = BS_LIGHT_TREE_MODE_AUTO;
    if (!bs_light_tree_parse_env(&mode, err, cap)) return false;
    if (mode == BS_LIGHT_TREE_MODE_OFF || !hasPower || lights == 0u || frame->studioMIS)
        return true;

    const float envProb = frame->camera[BS_CAM_HDRI_PROB];
    const float rest = 1.f - envProb;
    if (!(rest > 0.f)) return true;

    const BsObject *objects = (const BsObject *)frame->objects.contents;
    uint32_t finiteCount = 0u, distantCount = 0u;
    double distSum = 0.0, finSum = 0.0;
    uint64_t goboGen = 0;
    for (uint32_t j = 0u; j < lights; ++j) {
        const float w = objects[j].ny.w;
        if (!(w > 0.f)) continue;
        const float kind = objects[j].finish.w;
        if (kind == BS_DRAW_DIRECTIONAL || kind == BS_DRAW_STAR) {
            ++distantCount;
            distSum += (double)w;
        } else {
            ++finiteCount;
            finSum += (double)w;
            if (kind == BS_DRAW_SPOT && objects[j].lamp.y > 0.f && goboGen == 0)
                (void)bs_spot_gobo_mean(objects[j].lamp.y, &goboGen);
        }
    }
    const uint32_t minFinite = (mode == BS_LIGHT_TREE_MODE_ON) ? 1u : BS_LIGHT_TREE_AUTO_MIN;
    if (finiteCount < minFinite || !(finSum > 0.0)) return true;
    if (mode == BS_LIGHT_TREE_MODE_AUTO && lights > BsSmallLightPickMax && lights < 64u &&
        finiteCount == lights && compact_panel_array(objects, lights, frame->camera)) return true;

    id<MTLDevice> dev = bs_metal_device();
    const size_t keyBytes = (size_t)lights * sizeof(BsObject);
    if (g_lt_buf && g_lt_dev == dev && g_lt_count == lights && g_lt_env_prob == envProb &&
        g_lt_gobo_gen == goboGen &&
        g_lt_key.length == keyBytes && memcmp(g_lt_key.bytes, objects, keyBytes) == 0) {
        frame->lightTree = g_lt_buf;
        return true;
    }

    const double allSum = distSum + finSum;
    const float pDistCond = distantCount > 0u ? (float)(distSum / allSum) : 0.f;
    if (!(pDistCond < 1.f)) return true;
    const float pFinJoint = (float)((double)rest * (1.0 - (double)pDistCond));
    if (!(pFinJoint > 0.f)) return true;

    const size_t bufBytes = bs_light_tree_buffer_size(finiteCount, lights, distantCount, NULL, NULL);
    if (bufBytes == 0) return bs_trace_err(err, cap, "Scene3D light tree size overflow");

    BsLightTreeInput *inputs = (BsLightTreeInput *)malloc((size_t)finiteCount * sizeof(BsLightTreeInput));
    BsLightTreeDistant *distant = distantCount > 0u
        ? (BsLightTreeDistant *)malloc((size_t)distantCount * sizeof(BsLightTreeDistant))
        : NULL;
    if (!inputs || (distantCount > 0u && !distant)) {
        free(inputs);
        free(distant);
        return bs_trace_err(err, cap, "Scene3D light tree scratch allocation failed");
    }

    uint32_t fi = 0u, di = 0u;
    double run = 0.0;
    for (uint32_t j = 0u; j < lights; ++j) {
        const float w = objects[j].ny.w;
        if (!(w > 0.f)) continue;
        const float kind = objects[j].finish.w;
        if (kind == BS_DRAW_DIRECTIONAL || kind == BS_DRAW_STAR) {
            run += (double)w;
            distant[di].light_idx = j;
            distant[di].cdf = (di + 1u == distantCount) ? 1.f : (float)(run / distSum);
            ++di;
        } else {
            lt_fill_finite(&objects[j], j, &inputs[fi++]);
        }
    }

    id<MTLBuffer> buf = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
    bool ok = buf != nil && bs_light_tree_build(inputs, finiteCount, distant, distantCount,
                                                lights, pDistCond, pFinJoint,
                                                buf.contents, bufBytes);
    free(inputs);
    free(distant);
    if (!ok) return bs_trace_err(err, cap, "Scene3D light tree build failed");

    g_lt_buf = buf;
    g_lt_key = [NSData dataWithBytes:objects length:keyBytes];
    g_lt_count = lights;
    g_lt_env_prob = envProb;
    g_lt_gobo_gen = goboGen;
    g_lt_dev = dev;
    frame->lightTree = buf;
    return true;
}

#pragma GCC visibility pop
