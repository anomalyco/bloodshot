// Optional process-level Scene3D trace overrides for fast iteration:
//   BLOODSHOT_SPP=<1..1024>           overrides Trace3D.spp (caps min/opaque/edge <= spp)
//   BLOODSHOT_BOUNCES=<1..32>         overrides Trace3D.bounces
//   BLOODSHOT_ADAPTIVE_ERROR=<0..0.5> overrides Trace3D.adaptive_error
//   BLOODSHOT_FILTER_GLOSSY=<0..10>   path-space roughness regularization (0 = off, 1 = Cycles-like)
//
// Applied at the host submission boundary so Scene3D remains pure and
// pathtrace_mac.m / pathtrace_blas_mac.m stay untouched. Both macOS and Linux
// backends validate BS_CAM_SPP in 1..=1024. When all variables are unset or
// empty, no allocation or copy occurs and the packet passes through untouched.
#pragma once

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pathtrace_camera_abi.h"
#include "pathtrace_draw_abi.h"

enum {
    BS_TRACE_OVERRIDE_MIN_SPP = 1,
    BS_TRACE_OVERRIDE_MAX_SPP = 1024,
    BS_TRACE_OVERRIDE_MIN_BOUNCES = 1,
    BS_TRACE_OVERRIDE_MAX_BOUNCES = 32,
};

static inline void bs_trace_ovr_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) (void)snprintf(err, cap, "%s", msg);
}

static inline bool bs_trace_parse_u32_env(const char *name, const char *raw,
                                          unsigned long long lo, unsigned long long hi,
                                          uint32_t *out, char *err, size_t cap) {
    if (raw[0] < '0' || raw[0] > '9') {
        if (err && cap > 0) (void)snprintf(err, cap, "%s must be an integer in %llu..=%llu", name, lo, hi);
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || v < lo || v > hi) {
        if (err && cap > 0) (void)snprintf(err, cap, "%s must be an integer in %llu..=%llu", name, lo, hi);
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static inline bool bs_trace_parse_f32_env(const char *name, const char *raw,
                                          float lo, float hi,
                                          float *out, char *err, size_t cap) {
    unsigned char c0 = (unsigned char)raw[0];
    if (c0 == ' ' || c0 == '\t' || c0 == '\n' || c0 == '\r' || c0 == '\v' || c0 == '\f') {
        if (err && cap > 0) (void)snprintf(err, cap, "%s must be a finite number in %g..=%g", name, (double)lo, (double)hi);
        return false;
    }
    errno = 0;
    char *end = NULL;
    float v = strtof(raw, &end);
    if (errno == ERANGE || end == raw || *end != '\0' || !isfinite(v) || v < lo || v > hi) {
        if (err && cap > 0) (void)snprintf(err, cap, "%s must be a finite number in %g..=%g", name, (double)lo, (double)hi);
        return false;
    }
    *out = v;
    return true;
}

static inline bool bs_trace_apply_env_overrides(const float *p, uint64_t np,
                                                const float **out_p, float **out_owned,
                                                char *err, size_t cap) {
    *out_p = p;
    *out_owned = NULL;
    const char *s_spp = getenv("BLOODSHOT_SPP");
    const char *s_bounces = getenv("BLOODSHOT_BOUNCES");
    const char *s_err = getenv("BLOODSHOT_ADAPTIVE_ERROR");
    bool has_spp = s_spp && s_spp[0] != '\0';
    bool has_bounces = s_bounces && s_bounces[0] != '\0';
    bool has_err = s_err && s_err[0] != '\0';
    if (!has_spp && !has_bounces && !has_err) return true;

    uint32_t spp = 0, bounces = 0;
    float adaptive = 0.0f;
    if (has_spp && !bs_trace_parse_u32_env("BLOODSHOT_SPP", s_spp, BS_TRACE_OVERRIDE_MIN_SPP, BS_TRACE_OVERRIDE_MAX_SPP, &spp, err, cap)) return false;
    if (has_bounces && !bs_trace_parse_u32_env("BLOODSHOT_BOUNCES", s_bounces, BS_TRACE_OVERRIDE_MIN_BOUNCES, BS_TRACE_OVERRIDE_MAX_BOUNCES, &bounces, err, cap)) return false;
    if (has_err && !bs_trace_parse_f32_env("BLOODSHOT_ADAPTIVE_ERROR", s_err, 0.0f, 0.5f, &adaptive, err, cap)) return false;

    if (!p || np < (uint64_t)(BS_CAM_WORDS + BS_DRAW_WORDS) || np > UINT32_MAX) return true;
    float extra = p[BS_CAM_HISTORY_EXTRA];
    if (!isfinite(extra) || extra < 0.0f || extra > (float)BS_CAM_MAX_HISTORY || floorf(extra) != extra) return true;
    size_t records = (size_t)extra + 1u;
    if (np % records != 0) return true;
    size_t stride = (size_t)(np / records);
    if (stride < (size_t)(BS_CAM_WORDS + BS_DRAW_WORDS) || (stride - (size_t)BS_CAM_WORDS) % (size_t)BS_DRAW_WORDS != 0) return true;
    if ((size_t)np > SIZE_MAX / sizeof(float)) {
        bs_trace_ovr_err(err, cap, "Scene3D override buffer size overflow");
        return false;
    }

    float *copy = (float *)malloc((size_t)np * sizeof(float));
    if (!copy) {
        bs_trace_ovr_err(err, cap, "Scene3D override buffer allocation failed");
        return false;
    }
    memcpy(copy, p, (size_t)np * sizeof(float));
    for (size_t r = 0; r < records; ++r) {
        float *c = copy + r * stride;
        if (has_spp) {
            float fspp = (float)spp;
            c[BS_CAM_SPP] = fspp;
            if (isfinite(c[BS_CAM_MIN_SPP]) && c[BS_CAM_MIN_SPP] > fspp) c[BS_CAM_MIN_SPP] = fspp;
            if (isfinite(c[BS_CAM_OPAQUE_SPP]) && c[BS_CAM_OPAQUE_SPP] > fspp) c[BS_CAM_OPAQUE_SPP] = fspp;
            if (isfinite(c[BS_CAM_IN_EDGE_SPP]) && c[BS_CAM_IN_EDGE_SPP] > fspp) c[BS_CAM_IN_EDGE_SPP] = fspp;
            if (isfinite(c[BS_CAM_EDGE_BUDGET]) && c[BS_CAM_EDGE_BUDGET] > fspp) c[BS_CAM_EDGE_BUDGET] = fspp;
        }
        if (has_bounces) c[BS_CAM_BOUNCES] = (float)bounces;
        if (has_err) c[BS_CAM_ADAPTIVE_ERROR] = adaptive;
    }
    *out_p = copy;
    *out_owned = copy;
    return true;
}

// Parses optional BLOODSHOT_FILTER_GLOSSY in [0, 10] without altering the 80-float
// Camera ABI. Defaults to 0.0 (crisp, unbiased, bit-identical to existing frames).
static inline bool bs_trace_filter_glossy_env(float *out, char *err, size_t cap) {
    *out = 0.0f;
    const char *raw = getenv("BLOODSHOT_FILTER_GLOSSY");
    if (!raw || raw[0] == '\0') return true;
    return bs_trace_parse_f32_env("BLOODSHOT_FILTER_GLOSSY", raw, 0.0f, 10.0f, out, err, cap);
}