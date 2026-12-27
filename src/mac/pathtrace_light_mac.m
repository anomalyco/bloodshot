// Physical light sources, inhomogeneous volumes, and SAOH many-light BVH host.
#import "pathtrace_internal.h"
#include "../gpu/light_tree.h"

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
static id<MTLDevice> g_lt_dev;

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
        out->flux = flux;
        if (!valid_z) {
            out->axis[2] = 1.f;
            out->theta_o = pi;
            out->theta_e = 0.5f * pi;
            out->flags = BS_LIGHT_TREE_FLAG_OMNI;
        } else if (kind == BS_DRAW_SPOT) {
            out->axis[0] = z.x; out->axis[1] = z.y; out->axis[2] = z.z;
            out->theta_o = 0.f;
            out->theta_e = fminf(pi, acosf(bs_lt_clampf(o->cone.y, -1.f, 1.f)) + 1e-4f);
        } else {
            out->axis[0] = z.x; out->axis[1] = z.y; out->axis[2] = z.z;
            out->theta_o = 0.f;
            out->theta_e = 0.5f * pi;
            bool one_sided = (kind == BS_DRAW_STUDIO_LIGHT && o->cone.x > 0.f);
            if (!one_sided) out->flags = BS_LIGHT_TREE_FLAG_TWO_SIDED;
        }
    }
    if (!isfinite(out->flux) || out->flux <= 0.f) out->flux = 1e-20f;
    else if (out->flux > 1e30f) out->flux = 1e30f;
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
        }
    }
    const uint32_t minFinite = (mode == BS_LIGHT_TREE_MODE_ON) ? 1u : BS_LIGHT_TREE_AUTO_MIN;
    if (finiteCount < minFinite || !(finSum > 0.0)) return true;

    id<MTLDevice> dev = bs_metal_device();
    const size_t keyBytes = (size_t)lights * sizeof(BsObject);
    if (g_lt_buf && g_lt_dev == dev && g_lt_count == lights && g_lt_env_prob == envProb &&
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
    g_lt_dev = dev;
    frame->lightTree = buf;
    return true;
}

#pragma GCC visibility pop
