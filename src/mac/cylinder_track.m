// Single-reference cylinder alignment. A projective pose follows the printed
// wall; the independent artwork grid samples fixed material points on it.
#include "cylinder_track.h"
#include "err_shared.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cylinder_track_internal.h"

#pragma GCC visibility push(hidden)
#pragma clang fp contract(off)

BLOODSHOT_EXPORT void bloodshot_cylinder_free(BsCylinderTrack *t) {
    if (!t) return;
    for (int i = 0; i < LEVELS; ++i) {
        free(t->level[i].owned);
        free(t->fit[i].site);
    }
    free(t->temporary);
    free(t->check.site);
    free(t);
}

static bool reserve_samples(const BsCylinderTrack *t, BsCtSamples *set, int level) {
    double a = 2 * t->radius * t->spec.interior, b = 2 * t->half_height;
    double spacing = fmax(1 << level, sqrt(a * b / 4300.));
    set->cols = (int)clamp(round(a / spacing), 4, 192);
    set->rows = (int)clamp(round(b / spacing), 6, 192);
    set->site = malloc((size_t)set->cols * (size_t)set->rows * sizeof(*set->site));
    return set->site != NULL;
}

// Reserve the largest possible crop at each scale. Step never allocates,
// even when a zoom or rotation widens the search region.
static bool reserve(BsCylinderTrack *t) {
    size_t w = t->spec.width, h = t->spec.height;
    if (t->coarsest) {
        t->temporary = malloc(2 * (w / 2) * (h / 2) * sizeof(*t->temporary));
        if (!t->temporary) return false;
    }
    for (int l = 0; l <= t->coarsest; l++) {
        if (!reserve_samples(t, &t->fit[l], l)) return false;
        if (l > 0) {
            t->level[l].owned = malloc((w >> l) * (h >> l));
            if (!t->level[l].owned) return false;
        }
    }
    return reserve_samples(t, &t->check, 0);
}

BLOODSHOT_EXPORT BsCylinderTrack *bloodshot_cylinder_create(uint64_t width, uint64_t height,
                                                        uint64_t x, uint64_t y, uint64_t w, uint64_t h,
                                                        uint64_t axis, const double *params, uint64_t params_len) {
    if (width < 129 || height < 129 || width > 8192 || height > 8192 || width * height > 16777216
        || (axis != 5 && axis != 9) || x >= width || y >= height || w < axis - 1 || h < axis - 1 || w >= width - x
        || h >= height - y || !params || params_len != 9)
        return NULL;
    for (int i = 0; i < 9; i++)
        if (!isfinite(params[i])) return NULL;
    BsCtPoint top = {params[0], params[1]}, bottom = {params[3], params[4]};
    double rt = params[2], rb = params[5], interior = params[7], gap = params[8];
    double limit = (double)(width + height);
    if (rt < 14 || rb < 14 || rt > limit || rb > limit || interior < .4 || interior > .94 || gap < 0 || gap > 8
        || gap != trunc(gap))
        return NULL;
    BsCtSpec spec = {.width = (unsigned)width,
                 .height = (unsigned)height,
                 .axis = (unsigned)axis,
                 .max_gap = (unsigned)gap,
                 .art_tl = {(double)x, (double)y},
                 .art_br = {(double)(x + w), (double)(y + h)},
                 .interior = interior};
    if (!inside(&spec, top) || !inside(&spec, bottom)) return NULL;
    double angle = params[6] * (M_PI / 180.);
    double radius = .5 * (rt + rb), taper = (rb - rt) / (2 * radius);
    BsCtPoint u = {cos(angle) * radius, sin(angle) * radius};
    BsCtPoint v = mul(sub(bottom, top), .5);
    double half_height = length(v);
    if (half_height < 20 || cross(u, v) < .45 * radius * half_height || fabs(taper) > .4) return NULL;

    BsCylinderTrack *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->spec = spec;
    t->seed = (BsCtPose){.center = mul(add(top, bottom), .5), .u = u, .v = v};
    t->prior = t->last = t->seed;
    t->half_height = half_height;
    t->taper = taper;
    t->radius = radius;
    t->scale = fmax(radius, half_height);
    t->elapsed = 1;
    for (unsigned i = 0; i < spec.axis * spec.axis; i++) {
        BsCtPoint p = ref_vertex(&spec, i);
        BsCtWall wall = material(t, p);
        if (fabs(wall.b) > 1.000001 || fabs(wall.a) > .97 * (1 + taper * wall.b)) {
            free(t);
            return NULL;
        }
        t->material[i] = wall;
        t->previous[i] = p;
    }
    double narrow = fmin(half_height, radius * interior);
    while (t->coarsest + 1 < LEVELS && narrow >= 9 * (1 << (t->coarsest + 1))) t->coarsest++;
    if (!reserve(t)) {
        bloodshot_cylinder_free(t);
        return NULL;
    }
    return t;
}

static void add_row(BsCtNormal *s, const double *j, double residual, double w, int n) {
    for (int i = 0; i < n; i++) {
        double a = j[i] * w;
        for (int k = i; k < n; k++)
            s->m[i][k] += a * j[k];
        s->m[i][N] -= a * residual;
    }
}

static void apply(BsCtPose *p, const double *x, double a, double scale) {
    p->center = add(p->center, mul((BsCtPoint){x[0], x[1]}, a));
    p->u = add(p->u, mul((BsCtPoint){x[2], x[3]}, a));
    p->v = add(p->v, mul((BsCtPoint){x[4], x[5]}, a));
    p->depth = add(p->depth, mul((BsCtPoint){x[6], x[7]}, a));
    p->p += a * x[8] / scale;
    p->q += a * x[9] / scale;
    p->r += a * x[10] / scale;
}

static void delta(BsCtPose p, BsCtPose q, double scale, double *d) {
    BsCtPoint c = sub(p.center, q.center), u = sub(p.u, q.u), v = sub(p.v, q.v), z = sub(p.depth, q.depth);
    d[0] = c.x;
    d[1] = c.y;
    d[2] = u.x;
    d[3] = u.y;
    d[4] = v.x;
    d[5] = v.y;
    d[6] = z.x;
    d[7] = z.y;
    d[8] = (p.p - q.p) * scale;
    d[9] = (p.q - q.q) * scale;
    d[10] = (p.r - q.r) * scale;
}

// Damped normal equations. A flat image has no gradient energy, distinct
// from a singular system with actual observations.
static int solve(BsCtNormal *s, int n, int k, const double *change, double *out) {
    static const double prior[N] = {0, 0, .00045, .00045, .00025, .00025, .00065, .00065, .0009, .0009, .0018};
    double (*a)[N + 1] = s->m;
    double scale = .5 * (a[0][0] + a[1][1]);
    if (!(scale > 1e-5)) return BS_SURFACE_WEAK_SUPPORT;
    for (int i = 0; i < n; i++) {
        a[i][i] += scale * (prior[i] + (k == 1 ? .00015 : .0006));
        a[i][N] -= scale * prior[i] * change[i];
    }
    for (int i = 0; i < n; i++) {
        double p = a[i][i];
        if (!(p > scale * 1e-7)) return BS_SURFACE_SINGULAR;
        for (int j = i + 1; j <= N; j++)
            a[i][j] /= p;
        for (int j = i + 1; j < n; j++) {
            double q = p * a[i][j];
            for (int l = j; l <= N; l++)
                a[j][l] -= a[i][l] * q;
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double r = a[i][N];
        for (int j = i + 1; j < n; j++)
            r -= a[i][j] * out[j];
        if (!isfinite(r)) return BS_SURFACE_SINGULAR;
        out[i] = r;
    }
    return BS_SURFACE_NONE;
}

static bool regular(const BsCylinderTrack *t, BsCtPose p) {
    double w = length(p.u) / t->radius, h = length(p.v) / t->half_height;
    return w > .2 && w < 3.5 && h > .3 && h < 3.5 && cross(p.u, p.v) > .1 * t->radius * t->half_height
           && length(p.depth) < 3.5 * t->radius && 1.4 * fabs(p.p) + fabs(p.q) + 1.4 * fabs(p.r) < .68;
}

// Coarse translation, then affine, then all eleven projected cylinder
// parameters. Cauchy weights limit the influence of occluders at each scale.
static int refine(const BsCylinderTrack *t, BsCtPose start, BsCtPose *pose) {
    static const double loss[] = {.27, .35, .45, .65};
    for (int l = t->coarsest; l >= 0; l--) {
        const BsCtSamples set = t->fit[l];
        if (set.count < 32) {
            if (l > 0) continue;
            return BS_SURFACE_TEXTURE;
        }
        int k = 1 << l;
        double c = loss[l < 3 ? l : 3];
        for (int it = 0; it < (l > 1 ? 6 : 8); it++) {
            int n = l > 2 ? 2 : l == 2 ? (it ? 6 : 2) : N;
            if (l == t->coarsest && it < 2) n = 2;
            BsCtNormal normal = {};
            BsCtPoint off = axial(t, *pose);
            int used = 0;
            for (int i = 0; i < set.count; i++) {
                BsCtSite s = set.site[i];
                double inv;
                BsCtPoint p = project(*pose, s.wall, &inv), q = mul(p, 1. / k), g;
                if (!safe(&t->level[l], q)) continue;
                double e = feature(&t->level[l], q, off, &g) - s.value;
                g = mul(g, 1. / k);
                BsCtWall a = s.wall;
                double z = -dot(g, sub(p, pose->center)) * inv / t->scale;
                double j[N] = {g.x,
                               g.y,
                               g.x * a.a * inv,
                               g.y * a.a * inv,
                               g.x * a.b * inv,
                               g.y * a.b * inv,
                               g.x * a.z * inv,
                               g.y * a.z * inv,
                               z * a.a,
                               z * a.b,
                               z * a.z};
                add_row(&normal, j, e, s.weight / (1 + sq(e / c)), n);
                used++;
            }
            double d[N] = {}, prior[N];
            delta(*pose, start, t->scale, prior);
            if (used < set.count / 3) return BS_SURFACE_WEAK_SUPPORT;
            int reason = solve(&normal, n, k, prior, d);
            if (reason) return reason;
            double dist = 0;
            for (int i = 0; i < n; i++)
                dist = fmax(dist, fabs(d[i]) * (i < 6 ? 1. : .25));
            apply(pose, d, fmin(1., 1.35 * k / fmax(dist, 1e-8)), t->scale);
            if (!regular(t, *pose)) return cross(pose->u, pose->v) <= 0 ? BS_SURFACE_FOLD : BS_SURFACE_WEAK_SUPPORT;
            if (it >= 2 && dist < .028) break;
        }
    }
    return BS_SURFACE_NONE;
}

static double agreement(BsCtEvidence e) {
    return e.xx * e.yy > 1e-12 ? clamp(e.xy / sqrt(e.xx * e.yy), -1, 1) : 0;
}

static void observe(BsCtEvidence *b, double x, double y) {
    b->count++;
    b->agree += fabs(x - y) < .33;
    b->xy += x * y;
    b->xx += x * x;
    b->yy += y * y;
}

static double local_support(const BsCylinderTrack *t, BsCtWall w, const double *tiles) {
    if (fabs(w.a) > t->spec.interior * (1 + w.b * t->taper)) return 0;
    double u = (w.a / (t->spec.interior * (1 + w.b * t->taper)) + 1) * (double)NX * .5 - .5;
    double v = (w.b + 1) * (double)NY * .5 - .5;
    double ans = 0;
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX; i++)
            ans += tiles[j * NX + i] * fmax(0, 1 - fabs(i - u)) * fmax(0, 1 - fabs(j - v));
    return clamp(ans, 0, 1);
}

// Require agreement across at least three quadrants of the reference,
// including after a gap. Only supported tiles contribute vertex confidence.
static bool verify(const BsCylinderTrack *t, BsCtPose pose, BsCtFrame *result) {
    BsCtEvidence bin[TILES] = {}, all = {};
    double tiles[TILES] = {};
    BsCtPoint off = axial(t, pose);
    for (int i = 0; i < t->check.count; i++) {
        BsCtSite s = t->check.site[i];
        double inv;
        BsCtPoint p = project(pose, s.wall, &inv);
        if (!safe(&t->level[0], p)) continue;
        double v = feature_val(&t->level[0], p, off);
        observe(&bin[s.cell], s.value, v);
        observe(&all, s.value, v);
    }
    unsigned group[4] = {}, accepted = 0;
    for (int i = 0; i < TILES; i++) {
        BsCtEvidence b = bin[i];
        unsigned total = t->population[i];
        if (total < 5) continue;
        result->matches++;
        double corr = agreement(b);
        if (b.count < 5 || corr < .28 || b.yy < .032 * b.xx || b.agree * 10 < 4 * b.count) continue;
        result->inliers++;
        group[((i % NX) >= NX / 2) + 2 * ((i / NX) >= NY / 2)]++;
        accepted += b.agree;
        tiles[i] = corr * b.agree / total;
    }
    unsigned covered = 0;
    for (int i = 0; i < 4; i++)
        covered += group[i] > 0;
    result->support = (double)accepted / t->check.count;
    if (covered < 3 || result->inliers < 7 || result->inliers * 5 < result->matches * 2
        || all.count * 5 < (unsigned)t->check.count * 3 || all.yy < .055 * all.xx
        || agreement(all) < (t->missed ? .50 : .415) || result->support < .33)
        return false;
    for (unsigned i = 0; i < t->spec.axis * t->spec.axis; i++)
        result->confidence[i] = local_support(t, t->material[i], tiles);
    return true;
}

// Minimum double area of a triangle throughout the linearly interpolated edit.
static double swept(const BsCtPoint *v, const BsCtPoint *prev, unsigned a, unsigned b, unsigned c) {
    BsCtPoint u = sub(v[b], v[a]), w = sub(v[c], v[a]);
    double s = cross(u, w);
    if (!prev) return s;
    BsCtPoint du = sub(sub(prev[b], prev[a]), u), dw = sub(sub(prev[c], prev[a]), w);
    double d = cross(u, dw) + cross(du, w), q = cross(du, dw);
    if (q > 0 && d < 0 && d > -2 * q) return s - d * d / (4 * q);
    return fmin(s, s + d + q);
}

static int geometry(const BsCylinderTrack *t, BsCtPose start, BsCtPose pose, BsCtFrame *f) {
    const BsCtSpec *s = &t->spec;
    unsigned axis = s->axis;
    double area = (s->art_br.x - s->art_tl.x) * (s->art_br.y - s->art_tl.y) / sq(axis - 1);
    double min_area = INFINITY;
    double radius = length(t->last.u);
    const BsCtPoint *previous = t->missed ? NULL : t->previous;
    if (!inside(s, pose.center)) return BS_SURFACE_WEAK_SUPPORT;
    for (unsigned i = 0; i < axis * axis; i++) {
        double q;
        BsCtPoint v = project(pose, t->material[i], &q);
        BsCtPoint pred = project(start, t->material[i], &q);
        if (!(fabs(v.x) <= 65536 && fabs(v.y) <= 65536)) return BS_SURFACE_SINGULAR;
        if (!inside(s, v)) f->confidence[i] = 0;
        if (length(sub(v, t->previous[i])) > .55 * radius * (1 + t->missed) || length(sub(v, pred)) > .34 * radius)
            return BS_SURFACE_WEAK_SUPPORT;
        f->vertices[i] = v;
        if (i < axis || i % axis == 0) continue;
        unsigned k = i - axis - 1;
        double a = swept(f->vertices, previous, k, k + 1, i) / area;
        double b = swept(f->vertices, previous, k, i, i - 1) / area;
        min_area = fmin(min_area, fmin(a, b));
        if (!(min_area >= .145)) return BS_SURFACE_FOLD;
    }
    f->min_area_ratio = min_area;
    return BS_SURFACE_NONE;
}

static int seed(BsCylinderTrack *t, BsCtFrame *f) {
    for (int l = 0; l <= t->coarsest; l++)
        make_samples(t, l, &t->fit[l], false);
    if (!make_samples(t, 0, &t->check, true) || t->fit[0].count < 100 || !verify(t, t->seed, f))
        return BS_SURFACE_TEXTURE;
    f->support = f->min_area_ratio = 1;
    for (unsigned i = 0; i < t->spec.axis * t->spec.axis; i++) {
        f->vertices[i] = t->previous[i];
        f->confidence[i] = 1;
    }
    return BS_SURFACE_NONE;
}

static int advance(BsCylinderTrack *t, const uint8_t *gray, BsCtFrame *f) {
    if (t->ended) return BS_SURFACE_WEAK_SUPPORT;
    double d[N];
    delta(t->last, t->prior, t->scale, d);
    for (int i = 0; i < N; i++)
        d[i] *= (i < 2 ? .94 : i < 6 ? .52 : .16) * (1 + t->missed) / t->elapsed;
    BsCtPose start = t->last;
    apply(&start, d, 1., t->scale);
    if (!regular(t, start)) start = t->last;
    if (!pyramid(t, gray, start)) return BS_SURFACE_WEAK_SUPPORT;
    if (!t->index) return seed(t, f);

    BsCtPose pose = start;
    int reason = refine(t, start, &pose);
    if (reason) return reason;
    if (!verify(t, pose, f)) return BS_SURFACE_WEAK_SUPPORT;
    reason = geometry(t, start, pose, f);
    if (reason) return reason;

    // Never move the prediction origin or change velocity on a rejected fit.
    memcpy(t->previous, f->vertices, sizeof(t->previous));
    t->prior = t->last;
    t->last = pose;
    t->elapsed = 1 + t->missed;
    t->missed = 0;
    return BS_SURFACE_NONE;
}

BLOODSHOT_EXPORT uint64_t bloodshot_cylinder_step(BsCylinderTrack *t, const uint8_t *gray, uint64_t gray_len,
                                              uint64_t *meta, uint64_t meta_len, double *stats, uint64_t stats_len,
                                              double *xy, uint64_t xy_len, double *confidence, uint64_t confidence_len) {
    if (!t || !gray || !meta || !stats || !xy || !confidence || t->index >= 10000) return BS_SURFACE_INVALID;
    uint64_t count = t->spec.axis * t->spec.axis;
    if (gray_len != (uint64_t)t->spec.width * t->spec.height || meta_len < 4 || stats_len < 2 || xy_len < 2 * count
        || confidence_len < count)
        return BS_SURFACE_INVALID;

    BsCtFrame f = {};
    int reason = advance(t, gray, &f);
    t->level[0].pixels = NULL;
    if (reason && !t->ended) {
        t->missed++;
        t->ended = !t->index || t->missed > t->spec.max_gap;
    }

    meta[0] = t->index++;
    meta[1] = (uint64_t)reason;
    meta[2] = f.matches;
    meta[3] = f.inliers;
    stats[0] = f.support;
    stats[1] = reason ? 0 : f.min_area_ratio;
    for (uint64_t i = 0; i < count; i++) {
        xy[2 * i] = reason ? 0 : f.vertices[i].x;
        xy[2 * i + 1] = reason ? 0 : f.vertices[i].y;
        confidence[i] = reason ? 0 : f.confidence[i];
    }
    if (reason) return BS_SURFACE_LOST;
    return meta[0] == 0 ? BS_SURFACE_REFERENCE : BS_SURFACE_TRACKED;
}

#pragma GCC visibility pop
