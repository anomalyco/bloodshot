// Reference CPU traversal mirroring src/mac/shaders/pathtrace_light_tree.metal.inc
// (used by unit tests and available to CPU/Vulkan backends).
// Included at the end of src/gpu/light_tree.h; also self-contained via #pragma once.
#pragma once

#include "light_tree.h"

static inline float bs_lt_cos_sub(float sa, float ca, float sb, float cb) {
    return ca >= cb ? 1.f : bs_lt_clampf(ca * cb + sa * sb, -1.f, 1.f);
}

static inline float bs_lt_sin_sub(float sa, float ca, float sb, float cb) {
    return ca >= cb ? 0.f : bs_lt_clampf(sa * cb - ca * sb, 0.f, 1.f);
}

static inline float bs_lt_importance(const BsLightTreeNode *nd, const float p[3], const float n[3]) {
    if (!(nd->flux > 0.f)) return 0.f;
    const float pcx = 0.5f * (nd->bmin[0] + nd->bmax[0]);
    const float pcy = 0.5f * (nd->bmin[1] + nd->bmax[1]);
    const float pcz = 0.5f * (nd->bmin[2] + nd->bmax[2]);
    const float hx = 0.5f * (nd->bmax[0] - nd->bmin[0]);
    const float hy = 0.5f * (nd->bmax[1] - nd->bmin[1]);
    const float hz = 0.5f * (nd->bmax[2] - nd->bmin[2]);
    const float r2 = hx * hx + hy * hy + hz * hz;
    const float tx = pcx - p[0], ty = pcy - p[1], tz = pcz - p[2];
    const float d2_c = tx * tx + ty * ty + tz * tz;
    const float dx = p[0] - bs_lt_clampf(p[0], nd->bmin[0], nd->bmax[0]);
    const float dy = p[1] - bs_lt_clampf(p[1], nd->bmin[1], nd->bmax[1]);
    const float dz = p[2] - bs_lt_clampf(p[2], nd->bmin[2], nd->bmax[2]);
    const float d2_box = dx * dx + dy * dy + dz * dz;
    const bool has_n = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) > 0.25f;
    const bool omni = (nd->flags & BS_LIGHT_TREE_FLAG_OMNI) != 0u;
    const bool two = (nd->flags & BS_LIGHT_TREE_FLAG_TWO_SIDED) != 0u;
    const float scale_eps = 1e-5f * fmaxf(1.f, sqrtf(d2_c) + sqrtf(r2));

    float max_nd = 0.f;
    if (has_n) {
        max_nd = (n[0] * tx + n[1] * ty + n[2] * tz) +
                 (fabsf(n[0]) * hx + fabsf(n[1]) * hy + fabsf(n[2]) * hz);
        if (max_nd <= -scale_eps) return 0.f;
    }
    const float cos_o = nd->cos_theta_o, cos_e = nd->cos_theta_e;
    const float sin_o = sqrtf(fmaxf(0.f, 1.f - cos_o * cos_o));
    float max_ad = 0.f;
    if (!omni && !two && cos_o > 0.f && cos_e >= 0.f) {
        const float sin_e = sqrtf(fmaxf(0.f, 1.f - cos_e * cos_e));
        const float cos_oe = cos_o * cos_e - sin_o * sin_e;
        if (cos_oe >= 0.f) {
            max_ad = -(nd->axis[0] * tx + nd->axis[1] * ty + nd->axis[2] * tz) +
                     (fabsf(nd->axis[0]) * hx + fabsf(nd->axis[1]) * hy + fabsf(nd->axis[2]) * hz);
            const float req = fmaxf(0.f, cos_oe - 2e-4f) * sqrtf(d2_box);
            if (max_ad <= req - scale_eps) return 0.f;
        }
    }
    float emit_f = 1.f, recv_f = 1.f;
    if (d2_c > r2 * 1.0002f && d2_c > 1e-20f) {
        const float inv_dc = 1.f / sqrtf(d2_c);
        const float wix = tx * inv_dc, wiy = ty * inv_dc, wiz = tz * inv_dc;
        const float sin_u = fminf(1.f, sqrtf(r2) * inv_dc);
        const float cos_u = sqrtf(fmaxf(0.f, 1.f - sin_u * sin_u));
        if (!omni) {
            float cos_t = -(nd->axis[0] * wix + nd->axis[1] * wiy + nd->axis[2] * wiz);
            if (two) cos_t = fabsf(cos_t);
            cos_t = bs_lt_clampf(cos_t, -1.f, 1.f);
            const float sin_t = sqrtf(fmaxf(0.f, 1.f - cos_t * cos_t));
            const float cos_t1 = bs_lt_cos_sub(sin_t, cos_t, sin_o, cos_o);
            const float sin_t1 = bs_lt_sin_sub(sin_t, cos_t, sin_o, cos_o);
            const float cos_tp = bs_lt_cos_sub(sin_t1, cos_t1, sin_u, cos_u);
            if (cos_tp <= cos_e - 2e-4f) return 0.f;
            emit_f = cos_e >= 0.f ? fmaxf(cos_tp, 1e-4f) : fmaxf(cos_tp, 0.25f);
        }
        if (has_n) {
            const float cos_i = bs_lt_clampf(n[0] * wix + n[1] * wiy + n[2] * wiz, -1.f, 1.f);
            const float sin_i = sqrtf(fmaxf(0.f, 1.f - cos_i * cos_i));
            const float cos_ip = bs_lt_cos_sub(sin_i, cos_i, sin_u, cos_u);
            if (cos_ip <= -2e-4f) return 0.f;
            recv_f = fmaxf(cos_ip, 1e-4f);
        }
    } else {
        if (has_n && d2_box > 1e-12f) {
            const float c = max_nd / sqrtf(fmaxf(d2_box, max_nd * max_nd));
            recv_f = bs_lt_clampf(c, 1e-4f, 1.f);
        }
        if (!omni && !two && cos_o > 0.9999f && cos_e >= 0.f && d2_box > 1e-12f) {
            const float ad = -(nd->axis[0] * tx + nd->axis[1] * ty + nd->axis[2] * tz) +
                             (fabsf(nd->axis[0]) * hx + fabsf(nd->axis[1]) * hy + fabsf(nd->axis[2]) * hz);
            const float c = ad / sqrtf(fmaxf(d2_box, ad * ad));
            emit_f = bs_lt_clampf(c, 1e-4f, 1.f);
        }
    }
    const float d2_eff = fmaxf(d2_c, fmaxf(0.25f * r2, 1e-4f));
    const float imp = (nd->flux * emit_f * recv_f) / d2_eff;
    if (isnan(imp) || imp <= 0.f) return 0.f;
    return imp > 1e30f ? 1e30f : imp;
}

static inline float bs_lt_branch_prob(const BsLightTreeNode *left, const BsLightTreeNode *right,
                                      const float p[3], const float n[3]) {
    float wl = bs_lt_importance(left, p, n);
    float wr = bs_lt_importance(right, p, n);
    if (wl <= 0.f && wr <= 0.f) {
        wl = left->flux;
        wr = right->flux;
        if (wl <= 0.f && wr <= 0.f) return 0.5f;
    }
    if (wr <= 0.f) return 1.f;
    if (wl <= 0.f) return 0.f;
    float pl = (wl >= wr) ? (1.f / (1.f + wr / wl)) : ((wl / wr) / (1.f + wl / wr));
    return bs_lt_clampf(pl, 1e-6f, 1.f - 1e-6f);
}

static inline bool bs_lt_sample_finite(const void *buf, const float p[3], const float n[3],
                                       float u, uint32_t *out_light, float *out_pmf) {
    const BsLightTreeHeader *hdr = (const BsLightTreeHeader *)buf;
    const BsLightTreeNode *nodes = (const BsLightTreeNode *)((const uint8_t *)buf + sizeof(BsLightTreeHeader));
    if (!hdr || hdr->finite_count == 0u) return false;
    u = bs_lt_clampf(u, 0.f, 1.f - 0x1p-24f);
    uint32_t idx = 0u;
    float pmf = 1.f;
    const uint32_t guard = hdr->max_depth + 2u;
    for (uint32_t step = 0u; step < guard; ++step) {
        const BsLightTreeNode *nd = &nodes[idx];
        if (nd->count <= 1u) {
            *out_light = nd->child_or_light;
            *out_pmf = pmf;
            return true;
        }
        const uint32_t li = idx + 1u, ri = nd->child_or_light;
        const float pl = bs_lt_branch_prob(&nodes[li], &nodes[ri], p, n);
        if (pl >= 1.f) {
            idx = li;
        } else if (pl <= 0.f) {
            idx = ri;
        } else if (u < pl) {
            u = fminf(u / pl, 1.f - 0x1p-24f);
            pmf *= pl;
            idx = li;
        } else {
            const float pr = 1.f - pl;
            u = fminf((u - pl) / pr, 1.f - 0x1p-24f);
            pmf *= pr;
            idx = ri;
        }
    }
    return false;
}

static inline float bs_lt_pmf_finite(const void *buf, const float p[3], const float n[3],
                                     uint32_t light_idx) {
    const BsLightTreeHeader *hdr = (const BsLightTreeHeader *)buf;
    if (!hdr || light_idx >= hdr->light_count) return 0.f;
    const uint32_t *order = (const uint32_t *)buf + hdr->order_offset;
    const uint32_t rank = order[light_idx];
    if (rank >= hdr->finite_count) return 0.f;
    const BsLightTreeNode *nodes = (const BsLightTreeNode *)((const uint8_t *)buf + sizeof(BsLightTreeHeader));
    uint32_t idx = 0u;
    float pmf = 1.f;
    const uint32_t guard = hdr->max_depth + 2u;
    for (uint32_t step = 0u; step < guard; ++step) {
        const BsLightTreeNode *nd = &nodes[idx];
        if (nd->count <= 1u) return pmf;
        const uint32_t li = idx + 1u, ri = nd->child_or_light;
        const float pl = bs_lt_branch_prob(&nodes[li], &nodes[ri], p, n);
        if (rank < nodes[li].first + nodes[li].count) {
            pmf *= pl;
            idx = li;
        } else {
            pmf *= (1.f - pl);
            idx = ri;
        }
        if (pmf <= 0.f) return 0.f;
    }
    return 0.f;
}
