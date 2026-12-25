// Internal types, cylinder geometry, pyramid reduction, and feature-sampling
// helpers for cylinder_track.m. Included strictly by cylinder_track.m (and
// transitively by src/linux/cylinder.c) so both share one pure-C23 unit.
#pragma once

#include "cylinder_track.h"

#include <math.h>
#include <stddef.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#pragma GCC visibility push(hidden)
#pragma clang fp contract(off)

enum { N = 11, LEVELS = 6, NX = 4, NY = 6, TILES = NX * NY, MAX_VERTICES = 9 * 9 };
typedef struct {
    double x, y;
} BsCtPoint;
typedef struct {
    unsigned width, height, axis, max_gap;
    BsCtPoint art_tl, art_br;
    double interior;
} BsCtSpec;
typedef struct {
    unsigned matches, inliers;
    double support, min_area_ratio;
    BsCtPoint vertices[MAX_VERTICES];
    double confidence[MAX_VERTICES];
} BsCtFrame;
typedef struct {
    double a, b, z;
} BsCtWall;
typedef struct {
    BsCtPoint center, u, v, depth;
    double p, q, r;
} BsCtPose;
typedef struct {
    BsCtWall wall;
    double value, weight;
    unsigned cell;
} BsCtSite;
typedef struct {
    BsCtSite *site;
    int count, rows, cols;
} BsCtSamples;
typedef struct {
    const uint8_t *pixels;
    uint8_t *owned;
    size_t stride;
    int x, y, width, height;
} BsCtImage;
typedef struct {
    double xx, xy, yy;
    unsigned count, agree;
} BsCtEvidence;
typedef struct {
    double m[N][N + 1];
} BsCtNormal;
struct BsCylinderTrack {
    BsCtSpec spec;
    BsCtPose seed, last, prior;
    double scale, radius, taper, half_height;
    uint64_t index;
    unsigned missed, elapsed;
    bool ended;
    int coarsest;
    BsCtImage level[LEVELS];
    uint16_t *temporary;
    BsCtSamples fit[LEVELS], check;
    unsigned population[TILES];
    BsCtWall material[MAX_VERTICES];
    BsCtPoint previous[MAX_VERTICES];
};

static double sq(double a) {
    return a * a;
}
static double clamp(double x, double lo, double hi) {
    return x < lo ? lo : x > hi ? hi : x;
}
static BsCtPoint add(BsCtPoint a, BsCtPoint b) {
    return (BsCtPoint){a.x + b.x, a.y + b.y};
}
static BsCtPoint sub(BsCtPoint a, BsCtPoint b) {
    return (BsCtPoint){a.x - b.x, a.y - b.y};
}
static BsCtPoint mul(BsCtPoint a, double s) {
    return (BsCtPoint){a.x * s, a.y * s};
}
static double dot(BsCtPoint a, BsCtPoint b) {
    return a.x * b.x + a.y * b.y;
}
static double cross(BsCtPoint a, BsCtPoint b) {
    return a.x * b.y - a.y * b.x;
}
static double length(BsCtPoint a) {
    return sqrt(dot(a, a));
}
static bool inside(const BsCtSpec *s, BsCtPoint p) {
    return p.x >= 0 && p.x <= s->width - 1 && p.y >= 0 && p.y <= s->height - 1;
}

// A point is fixed in the reference cylinder, with depth from its front generator.
// a and b are coordinates in the possibly skewed transverse/axial reference basis.
static BsCtWall lift(double a, double b, double taper) {
    double radius = 1 + b * taper;
    return (BsCtWall){a, b, radius - sqrt(fmax(0, sq(radius) - sq(a)))};
}

static BsCtWall material(const BsCylinderTrack *t, BsCtPoint p) {
    BsCtPoint d = sub(p, t->seed.center);
    double det = cross(t->seed.u, t->seed.v);
    return lift(cross(d, t->seed.v) / det, cross(t->seed.u, d) / det, t->taper);
}

static BsCtPoint project(BsCtPose pose, BsCtWall w, double *inv) {
    double z = 1 + pose.p * w.a + pose.q * w.b + pose.r * w.z;
    *inv = 1 / z;
    BsCtPoint d = add(add(mul(pose.u, w.a), mul(pose.v, w.b)), mul(pose.depth, w.z));
    return add(pose.center, mul(d, *inv));
}

static BsCtPoint ref_vertex(const BsCtSpec *s, unsigned i) {
    BsCtPoint d = sub(s->art_br, s->art_tl);
    double n = s->axis - 1;
    return add(s->art_tl, (BsCtPoint){(i % s->axis) * d.x / n, (i / s->axis) * d.y / n});
}

static bool reduce(BsCylinderTrack *t, BsCtImage *dst, const BsCtImage *src) {
    int w = src->width / 2, h = src->height / 2;
    if (!w || !h) return false;
    dst->pixels = dst->owned;
    dst->stride = (size_t)w;
    dst->x = src->x / 2;
    dst->y = src->y / 2;
    dst->width = w;
    dst->height = h;
    for (int j = 0; j < 2 * h; j++) {
        const uint8_t *r = src->pixels + (size_t)j * src->stride;
        uint16_t *out = t->temporary + (size_t)j * (size_t)w;
        if (w == 1) {
            out[0] = (uint16_t)(11 * r[0] + 5 * r[1]);
            continue;
        }
        out[0] = (uint16_t)(11 * r[0] + 4 * r[1] + r[2]);
        int i = 1;
#if defined(__ARM_NEON)
        const uint16x8_t v6 = vdupq_n_u16(6);
        for (; i + 16 < w; i += 16) {
            const uint8_t *p = r + 2 * i;
            uint8x16x2_t prev = vld2q_u8(p - 2);
            uint8x16x2_t curr = vld2q_u8(p);
            uint8x16x2_t next = vld2q_u8(p + 2);
            uint16x8_t lo = vaddl_u8(vget_low_u8(prev.val[0]), vget_low_u8(next.val[0]));
            lo = vmlaq_u16(lo, vmovl_u8(vget_low_u8(curr.val[0])), v6);
            lo = vaddq_u16(lo, vshlq_n_u16(vaddl_u8(vget_low_u8(prev.val[1]), vget_low_u8(curr.val[1])), 2));
            uint16x8_t hi = vaddl_u8(vget_high_u8(prev.val[0]), vget_high_u8(next.val[0]));
            hi = vmlaq_u16(hi, vmovl_u8(vget_high_u8(curr.val[0])), v6);
            hi = vaddq_u16(hi, vshlq_n_u16(vaddl_u8(vget_high_u8(prev.val[1]), vget_high_u8(curr.val[1])), 2));
            vst1q_u16(out + i, lo);
            vst1q_u16(out + i + 8, hi);
        }
#endif
        for (; i < w - 1; i++) {
            int x = 2 * i;
            out[i] = (uint16_t)(r[x - 2] + r[x + 2] + 4 * (r[x - 1] + r[x + 1]) + 6 * r[x]);
        }
        int x = 2 * (w - 1);
        out[w - 1] = (uint16_t)(r[x - 2] + 4 * r[x - 1] + 6 * r[x] + 5 * r[x + 1]);
    }
    for (int j = 0; j < h; j++) {
        size_t step = (size_t)w;
        const uint16_t *r = t->temporary + 2 * (size_t)j * step;
        const uint16_t *a = j ? r - 2 * step : r, *b = j ? r - step : r, *c = r + step,
                       *d = j + 1 < h ? r + 2 * step : c;
        uint8_t *out = dst->owned + (size_t)j * step;
        int i = 0;
#if defined(__ARM_NEON)
        // Each input tap is at most 16*255 = 4080, so max sum + 128 = 65408 fits in uint16_t.
        const uint16x8_t v6 = vdupq_n_u16(6);
        for (; i + 8 <= w; i += 8) {
            uint16x8_t sum = vaddq_u16(vld1q_u16(a + i), vld1q_u16(d + i));
            uint16x8_t bc = vaddq_u16(vld1q_u16(b + i), vld1q_u16(c + i));
            sum = vaddq_u16(sum, vshlq_n_u16(bc, 2));
            sum = vmlaq_u16(sum, vld1q_u16(r + i), v6);
            vst1_u8(out + i, vrshrn_n_u16(sum, 8));
        }
#endif
        for (; i < w; i++)
            out[i] = (uint8_t)((a[i] + d[i] + 4 * (b[i] + c[i]) + 6 * r[i] + 128) >> 8);
    }
    return true;
}

static bool pyramid(BsCylinderTrack *t, const uint8_t *gray, BsCtPose pose) {
    size_t stride = t->spec.width;
    int k = 1 << t->coarsest, w = (int)t->spec.width, h = (int)t->spec.height;
    double pad = .45 * t->radius + 7 * k;
    double dx = 1.35 * (fabs(pose.u.x) + fabs(pose.v.x)) + .9 * fabs(pose.depth.x) + pad;
    double dy = 1.35 * (fabs(pose.u.y) + fabs(pose.v.y)) + .9 * fabs(pose.depth.y) + pad;
    int x = (int)clamp(pose.center.x - dx, 0, w - 1) / k * k;
    int y = (int)clamp(pose.center.y - dy, 0, h - 1) / k * k;
    int r = (int)clamp(ceil(pose.center.x + dx), x + 1, w);
    int b = (int)clamp(ceil(pose.center.y + dy), y + 1, h);
    t->level[0] = (BsCtImage){.pixels = gray + (size_t)y * stride + (size_t)x,
                          .stride = stride,
                          .x = x,
                          .y = y,
                          .width = r - x,
                          .height = b - y};
    for (int l = 1; l <= t->coarsest; l++)
        if (!reduce(t, &t->level[l], &t->level[l - 1])) return false;
    return true;
}

// Each axial tap is at most 3.9 pixels away. Allow for central differences
// and the neighboring bilinear samples too.
static bool safe(const BsCtImage *im, BsCtPoint p) {
    return p.x >= im->x + 6 && p.x < im->x + im->width - 7 && p.y >= im->y + 6 && p.y < im->y + im->height - 7;
}

static inline double bilinear(const uint8_t *p, size_t stride, double a, double b) {
    return (1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * p[stride] + a * p[stride + 1]);
}

static inline double sample(const BsCtImage *im, BsCtPoint p, BsCtPoint *grad) {
    int x = (int)p.x, y = (int)p.y;
    size_t s = im->stride;
    const uint8_t *r1 = im->pixels + (size_t)(y - im->y) * s + (size_t)(x - im->x);
    const uint8_t *r0 = r1 - s, *r2 = r1 + s, *r3 = r2 + s;
    double a = p.x - x, b = p.y - y, wa = 1 - a, wb = 1 - b;
    double p10 = r1[0], p11 = r1[1], p20 = r2[0], p21 = r2[1];
    double h0 = wa * r0[0] + a * r0[1];
    double h1 = wa * p10 + a * p11;
    double h2 = wa * p20 + a * p21;
    double h3 = wa * r3[0] + a * r3[1];
    double dx1 = wa * (p11 - r1[-1]) + a * (r1[2] - p10);
    double dx2 = wa * (p21 - r2[-1]) + a * (r2[2] - p20);
    *grad = (BsCtPoint){.5 * (wb * dx1 + b * dx2), .5 * (wb * (h2 - h0) + b * (h3 - h1))};
    return wb * h1 + b * h2;
}

static inline double sample_val(const BsCtImage *im, BsCtPoint p) {
    int x = (int)p.x, y = (int)p.y;
    size_t s = im->stride;
    const uint8_t *r = im->pixels + (size_t)(y - im->y) * s + (size_t)(x - im->x);
    return bilinear(r, s, p.x - x, p.y - y);
}

// Axial bandpass suppresses highlights running along the wall. Soft normalization
// bounds the influence of specular edges; its derivative is used in the solve.
static inline double feature(const BsCtImage *im, BsCtPoint p, BsCtPoint off, BsCtPoint *g) {
    BsCtPoint g0, g1, g2;
    double f = sample(im, p, &g0);
    double a = sample(im, add(p, off), &g1), b = sample(im, sub(p, off), &g2);
    double x = f - .5 * (a + b), z = 1 / sqrt(900 + x * x);
    *g = mul(sub(g0, mul(add(g1, g2), .5)), 900 * z * z * z);
    return x * z;
}

static inline double feature_val(const BsCtImage *im, BsCtPoint p, BsCtPoint off) {
    double f = sample_val(im, p);
    double a = sample_val(im, add(p, off)), b = sample_val(im, sub(p, off));
    double x = f - .5 * (a + b), z = 1 / sqrt(900 + x * x);
    return x * z;
}

static BsCtPoint axial(const BsCylinderTrack *t, BsCtPose p) {
    return mul(p.v, 3. / fmax(length(p.v) / 1.3, t->half_height));
}

// Fit and verification sites use staggered lattices in the wall's own frame.
static bool make_samples(BsCylinderTrack *t, int l, BsCtSamples *set, bool check) {
    int k = 1 << l, cols = set->cols, rows = set->rows;
    double xx = 0, xy = 0, yy = 0, energy = 0;
    BsCtPoint off = axial(t, t->seed);
    double shift = check ? .76 : .26, inv_cols = 1. / cols, inv_rows = 1. / rows, inv_k = 1. / k;
    for (int j = 0; j < rows; j++) {
        double v = (j + shift) * inv_rows, y = 2 * v - 1;
        double radius = 1 + y * t->taper, r2 = sq(radius), x_scale = t->spec.interior * radius;
        double zb = 1 + t->seed.q * y;
        BsCtPoint vb = mul(t->seed.v, y);
        unsigned row_bin = (unsigned)(v * (double)NY) * NX;
        for (int i = 0; i < cols; i++) {
            double u = (i + shift) * inv_cols, x = (2 * u - 1) * x_scale;
            BsCtWall wall = {x, y, radius - sqrt(fmax(0, r2 - sq(x)))};
            double inv = 1. / (zb + t->seed.p * x + t->seed.r * wall.z);
            BsCtPoint d = add(add(mul(t->seed.u, x), vb), mul(t->seed.depth, wall.z));
            BsCtPoint q = mul(add(t->seed.center, mul(d, inv)), inv_k), g;
            if (!safe(&t->level[l], q)) continue;
            double val = feature(&t->level[l], q, off, &g);
            double weight = fmin(1., 1.6 * (fabs(val) + length(g)));
            if (weight < .17) continue;
            unsigned bin = row_bin + (unsigned)(u * (double)NX);
            set->site[set->count++] = (BsCtSite){wall, val, weight, bin};
            if (check) {
                t->population[bin]++;
                energy += sq(val);
                xx += sq(g.x);
                xy += g.x * g.y;
                yy += sq(g.y);
            }
        }
    }
    if (check) {
        unsigned used = 0;
        for (int i = 0; i < TILES; i++)
            used += t->population[i] >= 5;
        return set->count >= 100 && used >= 10 && energy > .013 * set->count
               && xx * yy - xy * xy > .008 * sq(xx + yy);
    }
    return true;
}

#pragma GCC visibility pop
