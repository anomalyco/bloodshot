// Clean-room SAOH (Surface Area Orientation Heuristic) binary light BVH for
// unbiased, deterministic many-light importance sampling.
//
// Based on Conty Estevez & Kulla (2018), "Importance Sampling of Many Lights
// with Adaptive Tree Splitting", Proc. ACM CGIT 1(2), Article 18 (HPG 2018).
//
// Portable C23 header (no Obj-C, Metal, SIMD, or atomics) so both the MetalRT
// and Vulkan ray-tracing hosts can share the exact same GPU buffer layout and
// deterministic binned SAOH builder.
//
// Buffer layout (single contiguous 64-byte-aligned allocation):
//   [0, 64)                              BsLightTreeHeader
//   [64, 64 + node_count * 64)           BsLightTreeNode[node_count] (pre-order DFS)
//   uint32 offset order_offset           uint32_t order_of_light[light_count]
//   uint32 offset distant_offset         BsLightTreeDistant[distant_count]
//
// Every leaf has count == 1 and stores its original light index in
// child_or_light. Every interior node has count > 1, left child at idx + 1,
// right child at child_or_light, and covers sorted leaf ranks [first, first+count).
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    BS_LIGHT_TREE_MAGIC = 0x42534C54u, // "BSLT"
    BS_LIGHT_TREE_AUTO_MIN = 16u,
    BS_LIGHT_TREE_BINS = 12u,
    BS_LIGHT_TREE_MAX_SAOH_DEPTH = 40u,
    BS_LIGHT_TREE_STACK_CAP = 128u,
    BS_LIGHT_TREE_INVALID_RANK = 0xFFFFFFFFu,
    BS_LIGHT_TREE_FLAG_TWO_SIDED = 1u << 0,
    BS_LIGHT_TREE_FLAG_OMNI = 1u << 1,
};

typedef enum {
    BS_LIGHT_TREE_MODE_AUTO = 0,
    BS_LIGHT_TREE_MODE_OFF = 1,
    BS_LIGHT_TREE_MODE_ON = 2,
} BsLightTreeMode;

typedef struct {
    uint32_t magic;
    uint32_t node_count;
    uint32_t finite_count;
    uint32_t distant_count;
    uint32_t light_count;
    uint32_t order_offset;
    uint32_t distant_offset;
    uint32_t max_depth;
    float p_distant_cond;
    float p_finite_joint;
    float pad[6];
} BsLightTreeHeader;
static_assert(sizeof(BsLightTreeHeader) == 64, "BsLightTreeHeader must be 64 bytes");

typedef struct {
    float bmin[3];
    float flux;
    float bmax[3];
    float cos_theta_o;
    float axis[3];
    float cos_theta_e;
    uint32_t child_or_light;
    uint32_t first;
    uint32_t count;
    uint32_t flags;
} BsLightTreeNode;
static_assert(sizeof(BsLightTreeNode) == 64, "BsLightTreeNode must be 64 bytes");
static_assert(offsetof(BsLightTreeNode, flux) == 12, "BsLightTreeNode.flux offset");
static_assert(offsetof(BsLightTreeNode, bmax) == 16, "BsLightTreeNode.bmax offset");
static_assert(offsetof(BsLightTreeNode, cos_theta_o) == 28, "BsLightTreeNode.cos_theta_o offset");
static_assert(offsetof(BsLightTreeNode, axis) == 32, "BsLightTreeNode.axis offset");
static_assert(offsetof(BsLightTreeNode, cos_theta_e) == 44, "BsLightTreeNode.cos_theta_e offset");
static_assert(offsetof(BsLightTreeNode, child_or_light) == 48, "BsLightTreeNode.child_or_light offset");
static_assert(offsetof(BsLightTreeNode, first) == 52, "BsLightTreeNode.first offset");
static_assert(offsetof(BsLightTreeNode, count) == 56, "BsLightTreeNode.count offset");
static_assert(offsetof(BsLightTreeNode, flags) == 60, "BsLightTreeNode.flags offset");

typedef struct {
    uint32_t light_idx;
    float cdf;
} BsLightTreeDistant;
static_assert(sizeof(BsLightTreeDistant) == 8, "BsLightTreeDistant must be 8 bytes");

// Per-finite-light input record prepared by the host backend.
typedef struct {
    float bmin[3];
    float bmax[3];
    float axis[3];    // unit emission axis (ignored when omni)
    float theta_o;    // orientation bounding half-angle in [0, pi]
    float theta_e;    // emission half-angle in [0, pi]
    float flux;       // positive finite peak radiant intensity (W/sr scale)
    uint32_t light_idx;
    uint32_t flags;   // BS_LIGHT_TREE_FLAG_*
} BsLightTreeInput;

// Parses optional BLOODSHOT_LIGHT_TREE=auto|0|1 (unset/empty -> auto).
static inline bool bs_light_tree_parse_env(BsLightTreeMode *out, char *err, size_t cap) {
    const char *raw = getenv("BLOODSHOT_LIGHT_TREE");
    if (!raw || raw[0] == '\0' || strcmp(raw, "auto") == 0) {
        *out = BS_LIGHT_TREE_MODE_AUTO;
        return true;
    }
    if (strcmp(raw, "0") == 0) {
        *out = BS_LIGHT_TREE_MODE_OFF;
        return true;
    }
    if (strcmp(raw, "1") == 0) {
        *out = BS_LIGHT_TREE_MODE_ON;
        return true;
    }
    if (err && cap > 0) (void)snprintf(err, cap, "BLOODSHOT_LIGHT_TREE must be auto, 0, or 1");
    return false;
}

static inline float bs_lt_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float bs_lt_pi(void) { return 3.14159265358979323846f; }

typedef struct {
    float axis[3];
    float theta_o;
    float theta_e;
    bool two_sided;
    bool omni;
    bool empty;
} BsLtCone;

typedef struct {
    float bmin[3];
    float bmax[3];
    double flux;
    BsLtCone cone;
    uint32_t count;
} BsLtBounds;

static inline BsLtBounds bs_lt_bounds_empty(void) {
    BsLtBounds b;
    b.bmin[0] = b.bmin[1] = b.bmin[2] = INFINITY;
    b.bmax[0] = b.bmax[1] = b.bmax[2] = -INFINITY;
    b.flux = 0.0;
    b.cone = (BsLtCone){ .axis = {0.f, 0.f, 1.f}, .theta_o = 0.f, .theta_e = 0.f,
                        .two_sided = false, .omni = false, .empty = true };
    b.count = 0u;
    return b;
}

static inline BsLtCone bs_lt_cone_from_input(const BsLightTreeInput *in) {
    const float pi = bs_lt_pi();
    const bool omni = (in->flags & BS_LIGHT_TREE_FLAG_OMNI) != 0u || in->theta_o >= pi - 1e-5f;
    const bool two = (in->flags & BS_LIGHT_TREE_FLAG_TWO_SIDED) != 0u;
    if (omni) {
        return (BsLtCone){ .axis = {0.f, 0.f, 1.f}, .theta_o = pi,
                           .theta_e = bs_lt_clampf(in->theta_e, 0.f, pi),
                           .two_sided = false, .omni = true, .empty = false };
    }
    return (BsLtCone){
        .axis = {in->axis[0], in->axis[1], in->axis[2]},
        .theta_o = bs_lt_clampf(in->theta_o, 0.f, pi),
        .theta_e = bs_lt_clampf(in->theta_e, 0.f, pi),
        .two_sided = two,
        .omni = false,
        .empty = false,
    };
}

static inline BsLtCone bs_lt_cone_union(BsLtCone a, BsLtCone b) {
    if (a.empty) return b;
    if (b.empty) return a;
    const float pi = bs_lt_pi();
    const float theta_e = fmaxf(a.theta_e, b.theta_e);
    if (a.omni || b.omni) {
        return (BsLtCone){ .axis = {0.f, 0.f, 1.f}, .theta_o = pi, .theta_e = theta_e,
                           .two_sided = false, .omni = true, .empty = false };
    }
    const bool two = a.two_sided || b.two_sided;
    if (b.theta_o > a.theta_o) {
        BsLtCone tmp = a;
        a = b;
        b = tmp;
    }
    float bx = b.axis[0], by = b.axis[1], bz = b.axis[2];
    double cos_d = (double)a.axis[0] * (double)bx +
                   (double)a.axis[1] * (double)by +
                   (double)a.axis[2] * (double)bz;
    // A two-sided merged cone contains both +axis and -axis, so aligning b into
    // a's hemisphere stays strictly conservative while keeping parallel panels tight.
    if (two && cos_d < 0.0) {
        bx = -bx; by = -by; bz = -bz;
        cos_d = -cos_d;
    }
    // Use double-precision atan2(|a x b|, a . b) instead of acosf(dot): float32
    // products are exact in double, preserving small angles near 0 and pi where
    // float32 dot rounds to +-1 and acosf collapses theta_d.
    const double ax = (double)a.axis[0], ay = (double)a.axis[1], az = (double)a.axis[2];
    const double cx = ay * (double)bz - az * (double)by;
    const double cy = az * (double)bx - ax * (double)bz;
    const double cz = ax * (double)by - ay * (double)bx;
    const double clen = sqrt(cx * cx + cy * cy + cz * cz);
    const float theta_d = (float)atan2(clen, cos_d);
    if (fminf(theta_d + b.theta_o, pi) <= a.theta_o + 1e-6f) {
        a.theta_e = theta_e;
        a.two_sided = two;
        return a;
    }
    float theta_o = 0.5f * (a.theta_o + theta_d + b.theta_o);
    if (theta_o >= pi - 1e-5f) {
        return (BsLtCone){ .axis = {0.f, 0.f, 1.f}, .theta_o = pi, .theta_e = theta_e,
                           .two_sided = false, .omni = true, .empty = false };
    }
    const float theta_r = fmaxf(0.f, theta_o - a.theta_o);
    float rx = a.axis[0], ry = a.axis[1], rz = a.axis[2];
    const double alen = sqrt(ax * ax + ay * ay + az * az);
    // Rotate a toward b in the (a, b) plane via the orthogonal tangent c x a in
    // double precision so near-antiparallel float32 normals do not suffer slerp
    // cancellation when |a| and |b| differ by a float32 ULP.
    if (clen > 1e-12 && alen > 1e-12) {
        const double tx = cy * az - cz * ay;
        const double ty = cz * ax - cx * az;
        const double tz = cx * ay - cy * ax;
        const double tlen = sqrt(tx * tx + ty * ty + tz * tz);
        const double cr = cos((double)theta_r), sr = sin((double)theta_r);
        rx = (float)((ax / alen) * cr + (tx / tlen) * sr);
        ry = (float)((ay / alen) * cr + (ty / tlen) * sr);
        rz = (float)((az / alen) * cr + (tz / tlen) * sr);
    } else if (cos_d < 0.0) {
        // Antiparallel axes: pick a deterministic perpendicular axis and rotate by theta_r.
        float ux = fabsf(a.axis[1]) < 0.9f ? 0.f : 1.f;
        float uy = fabsf(a.axis[1]) < 0.9f ? 1.f : 0.f;
        float px = a.axis[1] * 0.f - a.axis[2] * uy;
        float py = a.axis[2] * ux - a.axis[0] * 0.f;
        float pz = a.axis[0] * uy - a.axis[1] * ux;
        float plen = sqrtf(px * px + py * py + pz * pz);
        if (plen > 1e-12f) {
            px /= plen; py /= plen; pz /= plen;
            const float cr = cosf(theta_r), sr = sinf(theta_r);
            rx = a.axis[0] * cr + px * sr;
            ry = a.axis[1] * cr + py * sr;
            rz = a.axis[2] * cr + pz * sr;
        }
    }
    const float rlen = sqrtf(rx * rx + ry * ry + rz * rz);
    if (rlen > 1e-12f) {
        rx /= rlen; ry /= rlen; rz /= rlen;
    } else {
        return (BsLtCone){ .axis = {0.f, 0.f, 1.f}, .theta_o = pi, .theta_e = theta_e,
                           .two_sided = false, .omni = true, .empty = false };
    }
    // Small conservative pad so trig/normalization rounding never shrinks the cone.
    theta_o = fminf(pi, theta_o + 1e-5f);
    if (theta_o >= pi - 1e-5f) {
        return (BsLtCone){ .axis = {0.f, 0.f, 1.f}, .theta_o = pi, .theta_e = theta_e,
                           .two_sided = false, .omni = true, .empty = false };
    }
    return (BsLtCone){ .axis = {rx, ry, rz}, .theta_o = theta_o, .theta_e = theta_e,
                       .two_sided = two, .omni = false, .empty = false };
}

static inline void bs_lt_bounds_add_input(BsLtBounds *b, const BsLightTreeInput *in) {
    for (int k = 0; k < 3; ++k) {
        if (in->bmin[k] < b->bmin[k]) b->bmin[k] = in->bmin[k];
        if (in->bmax[k] > b->bmax[k]) b->bmax[k] = in->bmax[k];
    }
    b->flux += (double)in->flux;
    b->cone = bs_lt_cone_union(b->cone, bs_lt_cone_from_input(in));
    b->count += 1u;
}

static inline BsLtBounds bs_lt_bounds_union(const BsLtBounds *a, const BsLtBounds *b) {
    if (a->count == 0u) return *b;
    if (b->count == 0u) return *a;
    BsLtBounds r;
    for (int k = 0; k < 3; ++k) {
        r.bmin[k] = a->bmin[k] < b->bmin[k] ? a->bmin[k] : b->bmin[k];
        r.bmax[k] = a->bmax[k] > b->bmax[k] ? a->bmax[k] : b->bmax[k];
    }
    r.flux = a->flux + b->flux;
    r.cone = bs_lt_cone_union(a->cone, b->cone);
    r.count = a->count + b->count;
    return r;
}

// Conty Estevez & Kulla (2018) Eq. (2): orientation measure M_Omega(theta_o, theta_e).
static inline double bs_lt_measure_omega(const BsLtCone *c) {
    const double pi = 3.14159265358979323846;
    if (c->empty) return 0.0;
    if (c->omni || (double)c->theta_o >= pi) return 4.0 * pi;
    const double to = (double)c->theta_o;
    const double te = fmin((double)c->theta_e, 0.5 * pi);
    const double tw = fmin(to + te, pi);
    const double so = sin(to), co = cos(to);
    double m = 2.0 * pi * (1.0 - co) +
               0.5 * pi * (2.0 * tw * so - cos(to - 2.0 * tw) - 2.0 * to * so + co);
    if ((double)c->theta_e > 0.5 * pi + 1e-5) {
        const double tw_full = fmin(to + (double)c->theta_e, pi);
        m += 2.0 * pi * fmax(0.0, cos(tw) - cos(tw_full));
    }
    if (c->two_sided) m = fmin(4.0 * pi, 2.0 * m);
    return m > 1e-6 ? m : 1e-6;
}

static inline double bs_lt_surface_area(const float bmin[3], const float bmax[3]) {
    const double dx = fmax(0.0, (double)bmax[0] - (double)bmin[0]);
    const double dy = fmax(0.0, (double)bmax[1] - (double)bmin[1]);
    const double dz = fmax(0.0, (double)bmax[2] - (double)bmin[2]);
    return 2.0 * (dx * dy + dy * dz + dz * dx);
}

static inline double bs_lt_measure_area(const BsLtBounds *b, bool use_len) {
    if (b->count == 0u) return 0.0;
    if (use_len) {
        const double dx = fmax(0.0, (double)b->bmax[0] - (double)b->bmin[0]);
        const double dy = fmax(0.0, (double)b->bmax[1] - (double)b->bmin[1]);
        const double dz = fmax(0.0, (double)b->bmax[2] - (double)b->bmin[2]);
        return fmax(dx + dy + dz, 1e-12);
    }
    return fmax(bs_lt_surface_area(b->bmin, b->bmax), 1e-12);
}

static inline float bs_lt_centroid(const BsLightTreeInput *in, int axis) {
    return 0.5f * (in->bmin[axis] + in->bmax[axis]);
}

// Compute exact byte size for a serialized light-tree buffer (0 on overflow/invalid).
static inline size_t bs_light_tree_buffer_size(uint32_t finite_count, uint32_t light_count,
                                               uint32_t distant_count,
                                               uint32_t *out_order_off,
                                               uint32_t *out_distant_off) {
    if (finite_count == 0u || finite_count > (1u << 24) || light_count < finite_count) return 0;
    const uint64_t node_count = 2ull * (uint64_t)finite_count - 1ull;
    const uint64_t order_words = (uint64_t)sizeof(BsLightTreeHeader) / 4ull +
                                 node_count * ((uint64_t)sizeof(BsLightTreeNode) / 4ull);
    const uint64_t order_pad = ((uint64_t)light_count + 1ull) & ~1ull; // 8-byte align distant[]
    const uint64_t distant_words = order_words + order_pad;
    const uint64_t total_words = distant_words + (uint64_t)distant_count * 2ull;
    if (total_words > (uint64_t)(UINT32_MAX / 4u)) return 0;
    const uint64_t total_bytes = (total_words * 4ull + 63ull) & ~63ull;
    if (total_bytes > (uint64_t)SIZE_MAX) return 0;
    if (out_order_off) *out_order_off = (uint32_t)order_words;
    if (out_distant_off) *out_distant_off = (uint32_t)distant_words;
    return (size_t)total_bytes;
}

static inline void bs_lt_write_node(BsLightTreeNode *dst, const BsLtBounds *b,
                                    uint32_t first, uint32_t count, uint32_t child_or_light) {
    for (int k = 0; k < 3; ++k) {
        dst->bmin[k] = b->bmin[k];
        dst->bmax[k] = b->bmax[k];
        dst->axis[k] = b->cone.axis[k];
    }
    const double f = b->flux;
    dst->flux = (f > 1e30) ? 1e30f : (f > 0.0 ? (float)f : 0.f);
    // cosf((float)(pi/2)) rounds to -4.37e-8f in float32; snap exact hemispheres to 0.
    float ce = cosf(b->cone.theta_e);
    if (fabsf(ce) < 1e-6f) ce = 0.f;
    if (b->cone.omni) {
        dst->cos_theta_o = -1.f;
        dst->cos_theta_e = ce;
        dst->flags = BS_LIGHT_TREE_FLAG_OMNI;
    } else {
        dst->cos_theta_o = cosf(b->cone.theta_o);
        dst->cos_theta_e = ce;
        dst->flags = b->cone.two_sided ? BS_LIGHT_TREE_FLAG_TWO_SIDED : 0u;
    }
    dst->child_or_light = child_or_light;
    dst->first = first;
    dst->count = count;
}

// Deterministic stable partition of perm[start..end) using binned SAOH.
static inline uint32_t bs_lt_partition(const BsLightTreeInput *inputs, uint32_t *perm,
                                       uint32_t *scratch, uint32_t start, uint32_t end,
                                       const BsLtBounds *parent, uint32_t depth) {
    const uint32_t count = end - start;
    if (count <= 2u || depth >= BS_LIGHT_TREE_MAX_SAOH_DEPTH) return start + count / 2u;

    float cmin[3] = {INFINITY, INFINITY, INFINITY};
    float cmax[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (uint32_t i = start; i < end; ++i) {
        const BsLightTreeInput *in = &inputs[perm[i]];
        for (int ax = 0; ax < 3; ++ax) {
            const float c = bs_lt_centroid(in, ax);
            if (c < cmin[ax]) cmin[ax] = c;
            if (c > cmax[ax]) cmax[ax] = c;
        }
    }
    const double pdx = fmax(0.0, (double)parent->bmax[0] - (double)parent->bmin[0]);
    const double pdy = fmax(0.0, (double)parent->bmax[1] - (double)parent->bmin[1]);
    const double pdz = fmax(0.0, (double)parent->bmax[2] - (double)parent->bmin[2]);
    const double pext[3] = {pdx, pdy, pdz};
    const double max_ext = fmax(pdx, fmax(pdy, pdz));
    const double pdiag2 = pdx * pdx + pdy * pdy + pdz * pdz;
    const double psa = bs_lt_surface_area(parent->bmin, parent->bmax);
    // Collinear 1D emitters (e.g. string lights along one axis) have zero surface area.
    const bool use_len = psa <= 1e-10 * pdiag2 + 1e-20;

    int best_axis = -1;
    uint32_t best_split = 0u;
    double best_cost = INFINITY;
    float best_cmin = 0.f, best_inv = 0.f;

    for (int ax = 0; ax < 3; ++ax) {
        const float span = cmax[ax] - cmin[ax];
        const float tol = 1e-7f * fmaxf(1.f, fmaxf(fabsf(cmin[ax]), fabsf(cmax[ax])));
        if (!(span > tol) || !(pext[ax] > 0.0)) continue;
        const float inv = (float)BS_LIGHT_TREE_BINS / span;
        BsLtBounds bins[BS_LIGHT_TREE_BINS];
        for (uint32_t b = 0; b < BS_LIGHT_TREE_BINS; ++b) bins[b] = bs_lt_bounds_empty();
        for (uint32_t i = start; i < end; ++i) {
            const BsLightTreeInput *in = &inputs[perm[i]];
            float t = (bs_lt_centroid(in, ax) - cmin[ax]) * inv;
            uint32_t bi = t <= 0.f ? 0u : (uint32_t)t;
            if (bi >= BS_LIGHT_TREE_BINS) bi = BS_LIGHT_TREE_BINS - 1u;
            bs_lt_bounds_add_input(&bins[bi], in);
        }
        BsLtBounds right_acc[BS_LIGHT_TREE_BINS];
        right_acc[BS_LIGHT_TREE_BINS - 1u] = bins[BS_LIGHT_TREE_BINS - 1u];
        for (uint32_t b = BS_LIGHT_TREE_BINS - 1u; b > 0u; --b)
            right_acc[b - 1u] = bs_lt_bounds_union(&bins[b - 1u], &right_acc[b]);

        const double kr = max_ext / pext[ax];
        BsLtBounds left_acc = bs_lt_bounds_empty();
        for (uint32_t s = 0; s + 1u < BS_LIGHT_TREE_BINS; ++s) {
            left_acc = bs_lt_bounds_union(&left_acc, &bins[s]);
            const BsLtBounds *ra = &right_acc[s + 1u];
            if (left_acc.count == 0u || ra->count == 0u) continue;
            const double cl = left_acc.flux * bs_lt_measure_area(&left_acc, use_len) * bs_lt_measure_omega(&left_acc.cone);
            const double cr = ra->flux * bs_lt_measure_area(ra, use_len) * bs_lt_measure_omega(&ra->cone);
            const double cost = kr * (cl + cr);
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = ax;
                best_split = s;
                best_cmin = cmin[ax];
                best_inv = inv;
            }
        }
    }

    if (best_axis >= 0) {
        uint32_t nl = 0u, nr = 0u;
        for (uint32_t i = start; i < end; ++i) {
            const BsLightTreeInput *in = &inputs[perm[i]];
            float t = (bs_lt_centroid(in, best_axis) - best_cmin) * best_inv;
            uint32_t bi = t <= 0.f ? 0u : (uint32_t)t;
            if (bi >= BS_LIGHT_TREE_BINS) bi = BS_LIGHT_TREE_BINS - 1u;
            if (bi <= best_split) perm[start + nl++] = perm[i];
            else scratch[nr++] = perm[i];
        }
        for (uint32_t k = 0; k < nr; ++k) perm[start + nl + k] = scratch[k];
        if (nl > 0u && nr > 0u) return start + nl;
    }

    // Co-located centroids: split stably along the widest orientation-axis component.
    int dir_axis = -1;
    float dir_span = 1e-4f, dir_mid = 0.f;
    for (int ax = 0; ax < 3; ++ax) {
        float lo = INFINITY, hi = -INFINITY;
        for (uint32_t i = start; i < end; ++i) {
            const float v = inputs[perm[i]].axis[ax];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (hi - lo > dir_span) {
            dir_span = hi - lo;
            dir_axis = ax;
            dir_mid = 0.5f * (lo + hi);
        }
    }
    if (dir_axis >= 0) {
        uint32_t nl = 0u, nr = 0u;
        for (uint32_t i = start; i < end; ++i) {
            if (inputs[perm[i]].axis[dir_axis] <= dir_mid) perm[start + nl++] = perm[i];
            else scratch[nr++] = perm[i];
        }
        for (uint32_t k = 0; k < nr; ++k) perm[start + nl + k] = scratch[k];
        if (nl > 0u && nr > 0u) return start + nl;
    }
    return start + count / 2u;
}

typedef struct {
    uint32_t parent;
    uint32_t start;
    uint32_t end;
    uint32_t depth;
    bool is_right;
} BsLtTask;

// Build a serialized SAOH light tree into `out_buf` (must hold at least
// `bs_light_tree_buffer_size(...)` bytes). Returns true on success.
static inline bool bs_light_tree_build(const BsLightTreeInput *inputs, uint32_t finite_count,
                                       const BsLightTreeDistant *distant, uint32_t distant_count,
                                       uint32_t light_count, float p_distant_cond,
                                       float p_finite_joint, void *out_buf, size_t out_bytes) {
    uint32_t order_off = 0u, distant_off = 0u;
    const size_t need = bs_light_tree_buffer_size(finite_count, light_count, distant_count,
                                                  &order_off, &distant_off);
    if (!inputs || !out_buf || need == 0 || out_bytes < need) return false;
    if (distant_count > 0u && !distant) return false;

    uint32_t *perm = (uint32_t *)malloc((size_t)finite_count * 2u * sizeof(uint32_t));
    if (!perm) return false;
    uint32_t *scratch = perm + finite_count;
    for (uint32_t i = 0; i < finite_count; ++i) perm[i] = i;

    memset(out_buf, 0, need);
    uint32_t *words = (uint32_t *)out_buf;
    BsLightTreeHeader *hdr = (BsLightTreeHeader *)out_buf;
    BsLightTreeNode *nodes = (BsLightTreeNode *)((uint8_t *)out_buf + sizeof(BsLightTreeHeader));
    uint32_t *order = words + order_off;
    for (uint32_t j = 0; j < light_count; ++j) order[j] = BS_LIGHT_TREE_INVALID_RANK;

    BsLtTask stack[BS_LIGHT_TREE_STACK_CAP];
    uint32_t sp = 0u;
    stack[sp++] = (BsLtTask){ .parent = 0u, .start = 0u, .end = finite_count, .depth = 0u, .is_right = false };

    uint32_t next_node = 0u, max_depth = 0u;
    const uint32_t expected_nodes = 2u * finite_count - 1u;
    while (sp > 0u) {
        const BsLtTask task = stack[--sp];
        if (next_node >= expected_nodes) { free(perm); return false; }
        const uint32_t idx = next_node++;
        if (task.is_right) nodes[task.parent].child_or_light = idx;
        if (task.depth > max_depth) max_depth = task.depth;

        const uint32_t count = task.end - task.start;
        BsLtBounds b = bs_lt_bounds_empty();
        for (uint32_t i = task.start; i < task.end; ++i)
            bs_lt_bounds_add_input(&b, &inputs[perm[i]]);

        if (count == 1u) {
            const uint32_t li = inputs[perm[task.start]].light_idx;
            if (li >= light_count) { free(perm); return false; }
            bs_lt_write_node(&nodes[idx], &b, task.start, 1u, li);
            order[li] = task.start;
            continue;
        }
        bs_lt_write_node(&nodes[idx], &b, task.start, count, 0u);
        const uint32_t mid = bs_lt_partition(inputs, perm, scratch, task.start, task.end, &b, task.depth);
        if (mid <= task.start || mid >= task.end || sp + 2u > BS_LIGHT_TREE_STACK_CAP) {
            free(perm);
            return false;
        }
        // Push right first so left is popped immediately at idx + 1 (pre-order DFS).
        stack[sp++] = (BsLtTask){ .parent = idx, .start = mid, .end = task.end, .depth = task.depth + 1u, .is_right = true };
        stack[sp++] = (BsLtTask){ .parent = idx, .start = task.start, .end = mid, .depth = task.depth + 1u, .is_right = false };
    }
    free(perm);
    if (next_node != expected_nodes) return false;

    if (distant_count > 0u)
        memcpy(words + distant_off, distant, (size_t)distant_count * sizeof(BsLightTreeDistant));

    hdr->magic = BS_LIGHT_TREE_MAGIC;
    hdr->node_count = next_node;
    hdr->finite_count = finite_count;
    hdr->distant_count = distant_count;
    hdr->light_count = light_count;
    hdr->order_offset = order_off;
    hdr->distant_offset = distant_off;
    hdr->max_depth = max_depth;
    hdr->p_distant_cond = p_distant_cond;
    hdr->p_finite_joint = p_finite_joint;
    return true;
}

#include "light_tree_sample.h"
