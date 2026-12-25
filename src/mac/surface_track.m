// Single-reference surface tracking. A patch follows the moving basis of its
// triangle, but never learns new pixels from a prediction or an occluder.
#include "surface_track.h"
#include "err_shared.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)
#pragma clang fp contract(off)

enum {
    MAX_VERTICES = 9 * 9,
    BUCKET_COLS = 24,
    BUCKET_ROWS = 16,
    MAX_PATCHES = BUCKET_COLS * BUCKET_ROWS,
    PATCH_SAMPLES = 9 * 9,
};

typedef struct { double x, y; } Point;
typedef struct {
    int index[3];
    double weight[3];
} Row;
typedef struct {
    int axis, count;
    Point origin, span, center;
    double dx, dy, scale;
    Point reference[MAX_VERTICES];
} Grid;

typedef struct {
    Point p;
    Row row;
    double rms;
    float unit[PATCH_SAMPLES];
} Patch;

typedef struct {
    const Patch *patch;
    Point target;
    double quality;
} Match;

typedef struct {
    double a[MAX_VERTICES][MAX_VERTICES];
    Point rhs[MAX_VERTICES];
} Normal;

typedef struct {
    int matches, inliers;
    double support, area;
    Point vertices[MAX_VERTICES];
    double confidence[MAX_VERTICES];
} Frame;

struct BsSurfaceTrack {
    int width, height, frame, lost;
    Grid grid;
    Point previous[MAX_VERTICES], velocity[MAX_VERTICES];
    int count;
    Patch patches[MAX_PATCHES];
    Match matches[MAX_PATCHES];
    Normal normal;
    float image[];
};

static Point add(Point a, Point b) { return (Point){a.x + b.x, a.y + b.y}; }
static Point sub(Point a, Point b) { return (Point){a.x - b.x, a.y - b.y}; }
static Point mul(Point a, double s) { return (Point){a.x * s, a.y * s}; }
static double norm2(Point a) { return a.x * a.x + a.y * a.y; }
static double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }
static double saturate(double x) { return fmin(1, fmax(0, x)); }

// Reference patch centers and their finite-difference probes are strictly
// interior. Each datum constrains exactly three vertices, not a bilinear quad.
static Row grid_row(const Grid *g, Point p) {
    double u = (p.x - g->origin.x) / g->dx, v = (p.y - g->origin.y) / g->dy;
    int col = (int)u, row = (int)v;
    u -= col;
    v -= row;
    int tl = row * g->axis + col, br = tl + g->axis + 1;
    if (u >= v) return (Row){{tl, tl + 1, br}, {1 - u, u - v, v}};
    return (Row){{tl, br, tl + g->axis}, {1 - v, u, v - u}};
}

static Point at(const Row *row, const Point *v) {
    const int *i = row->index;
    const double *w = row->weight;
    return add(add(mul(v[i[0]], w[0]), mul(v[i[1]], w[1])), mul(v[i[2]], w[2]));
}

// Downward Y: TL-TR-BR and TL-BR-BL have positive signed double area.
static double min_area(const Grid *g, const Point *v) {
    double low = INFINITY;
    for (int y = 0; y < g->axis - 1; ++y) {
        for (int x = 0; x < g->axis - 1; ++x) {
            int i = y * g->axis + x;
            Point diagonal = sub(v[i + g->axis + 1], v[i]);
            double a = cross(sub(v[i + 1], v[i]), diagonal) / (g->dx * g->dy);
            double b = cross(diagonal, sub(v[i + g->axis], v[i])) / (g->dx * g->dy);
            if (!isfinite(a) || !isfinite(b)) return -1;
            low = fmin(low, fmin(a, b));
        }
    }
    return low;
}

// Weighted least squares. Factor once for both coordinates. The plane's
// eight unknowns use just the x component of the same solver.
static void constrain(Normal *eq, int count, const int *ids, const double *coeff, double weight, Point target) {
    for (int j = 0; j < count; ++j) {
        int k = ids[j];
        double r = weight * coeff[j];
        eq->rhs[k] = add(eq->rhs[k], mul(target, r));
        for (int t = 0; t < count; ++t)
            eq->a[k][ids[t]] += r * coeff[t];
    }
}

static bool solve(Normal *eq, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = eq->a[i][j];
            for (int k = 0; k < j; ++k)
                v -= eq->a[i][k] * eq->a[j][k];
            if (i == j) {
                if (!(v > 1e-11) || !isfinite(v)) return false;
                eq->a[i][i] = sqrt(v);
            } else {
                eq->a[i][j] = v / eq->a[j][j];
            }
        }
        for (int j = 0; j < i; ++j)
            eq->rhs[i] = sub(eq->rhs[i], mul(eq->rhs[j], eq->a[i][j]));
        eq->rhs[i] = mul(eq->rhs[i], 1 / eq->a[i][i]);
    }
    for (int i = n - 1; i >= 0; --i) {
        for (int j = i + 1; j < n; ++j)
            eq->rhs[i] = sub(eq->rhs[i], mul(eq->rhs[j], eq->a[j][i]));
        eq->rhs[i] = mul(eq->rhs[i], 1 / eq->a[i][i]);
        if (!isfinite(eq->rhs[i].x) || !isfinite(eq->rhs[i].y)) return false;
    }
    return true;
}

static int compare_error(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static Point unit(const Grid *g, Point p) {
    return mul(sub(p, g->center), 1 / g->scale);
}

static bool project(const double *h, Point p, double min_den, Point *q) {
    double d = 1 + h[6] * p.x + h[7] * p.y;
    if (!(d > min_den)) return false;
    q->x = (h[0] * p.x + h[1] * p.y + h[2]) / d;
    q->y = (h[3] * p.x + h[4] * p.y + h[5]) / d;
    return isfinite(q->x) && isfinite(q->y);
}

// Normalized homography with Cauchy weights from the previous reprojection
// errors. Reject a horizon approaching the reference rectangle.
static bool planar_prior(BsSurfaceTrack *t, int count, Point *prior) {
    const Grid *g = &t->grid;
    Normal *eq = &t->normal;
    double errors[MAX_PATCHES] = {}, h[8], cutoff = 3.5;
    const int ids[] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int pass = 0; pass < 5; ++pass) {
        memset(eq, 0, sizeof(*eq));
        for (int i = 0; i < count; ++i) {
            const Match *m = &t->matches[i];
            Point a = unit(g, m->patch->p), b = unit(g, m->target);
            double ratio = errors[i] / cutoff, weight = m->quality / (1 + ratio * ratio);
            double rx[] = {a.x, a.y, 1, 0, 0, 0, -a.x * b.x, -a.y * b.x};
            double ry[] = {0, 0, 0, a.x, a.y, 1, -a.x * b.y, -a.y * b.y};
            constrain(eq, 8, ids, rx, weight, (Point){b.x, 0});
            constrain(eq, 8, ids, ry, weight, (Point){b.y, 0});
        }
        if (!solve(eq, 8)) return false;
        for (int j = 0; j < 8; ++j)
            h[j] = eq->rhs[j].x;
        if (pass == 4) break;
        double sorted[MAX_PATCHES];
        for (int i = 0; i < count; ++i) {
            const Match *m = &t->matches[i];
            Point p;
            if (!project(h, unit(g, m->patch->p), 0, &p)) return false;
            errors[i] = sqrt(norm2(sub(p, unit(g, m->target)))) * g->scale;
            if (!isfinite(errors[i])) return false;
            sorted[i] = errors[i];
        }
        qsort(sorted, count, sizeof(double), compare_error);
        cutoff = fmax(3.5, sorted[count / 2] * 2.3);
    }
    for (int i = 0; i < g->count; ++i) {
        Point p;
        if (!project(h, unit(g, g->reference[i]), .2, &p)) return false;
        prior[i] = add(g->center, mul(p, g->scale));
    }
    return true;
}

// Solve for offsets from the plane. Penalize stretch, bending and twist in
// those offsets. Only lean on the velocity prediction where data is weak.
static void regularize(const Grid *g, Normal *eq, const Point *prior, const Point *prediction, double density) {
    const double edge[] = {1, -1}, curve[] = {1, -2, 1}, twist[] = {1, -1, -1, 1};
    int n = g->axis;
    for (int i = 0; i < g->count; ++i) {
        int x = i % n, y = i / n;
        if (prediction) {
            double missing = 1 - saturate(eq->a[i][i] / (.28 * density));
            double weight = density * (.007 + .19 * missing * missing);
            eq->a[i][i] += weight;
            eq->rhs[i] = add(eq->rhs[i], mul(sub(prediction[i], prior[i]), weight));
        }
        eq->a[i][i] += density * .002;
        for (int axis = 0; axis < 2; ++axis) {
            int step = axis ? n : 1, pos = axis ? y : x;
            int ids[] = {i, i + step, i + 2 * step};
            if (pos + 1 < n) constrain(eq, 2, ids, edge, .008 * density, (Point){0, 0});
            if (pos + 2 < n) constrain(eq, 3, ids, curve, .016 * density, (Point){0, 0});
        }
        if (x + 1 < n && y + 1 < n) {
            int ids[] = {i, i + 1, i + n, i + n + 1};
            constrain(eq, 4, ids, twist, .018 * density, (Point){0, 0});
        }
    }
}

static void spread(const Grid *g, Point p, double *support, double weight) {
    for (int i = 0; i < g->count; ++i) {
        Point d = sub(p, g->reference[i]);
        double u = d.x / g->dx, v = d.y / g->dy;
        double k = 1 - (u * u + v * v) / 1.9;
        if (k > 0) support[i] += weight * k * k;
    }
}

// Interpolation is not evidence. Compare robust local support with the
// patches seeded nearby, with a floor for poorly textured neighborhoods.
static bool supported(const BsSurfaceTrack *t, Frame *f, double density) {
    const Grid *g = &t->grid;
    double possible[MAX_VERTICES] = {};
    for (int i = 0; i < t->count; ++i)
        spread(g, t->patches[i].p, possible, 1);
    for (int i = 0; i < f->matches; ++i) {
        const Match *m = &t->matches[i];
        double error = sqrt(norm2(sub(at(&m->patch->row, f->vertices), m->target)));
        if (error > 3.5) continue;
        ++f->inliers;
        double weight = m->quality / (1 + error * error / 8);
        spread(g, m->patch->p, f->confidence, weight);
        f->support += weight;
    }
    f->support /= t->count;
    int strong = 0;
    for (int i = 0; i < g->count; ++i) {
        f->confidence[i] = saturate(f->confidence[i] / fmax(possible[i], .21 * density));
        if (f->confidence[i] >= .28) ++strong;
    }
    return f->support >= .30 && f->inliers >= 18 && strong >= g->count * .41;
}

static int fit(BsSurfaceTrack *t, const Point *prediction, Frame *f) {
    if (t->count < 32) return BS_SURFACE_TEXTURE;
    if (f->matches < 18 || f->matches < t->count * .32) return BS_SURFACE_WEAK_SUPPORT;
    const Grid *g = &t->grid;
    Point prior[MAX_VERTICES];
    if (!planar_prior(t, f->matches, prior)) return BS_SURFACE_PLANAR_DEGENERATE;
    if (min_area(g, prior) < .12) return BS_SURFACE_PLANAR_FOLD;

    Normal *eq = &t->normal;
    double density = (double)t->count / ((g->axis - 1) * (g->axis - 1));
    const double cutoff[] = {0, 5, 3, 2.1};
    for (int pass = 0; pass < 4; ++pass) {
        memset(eq, 0, sizeof(*eq));
        for (int i = 0; i < f->matches; ++i) {
            const Match *m = &t->matches[i];
            const Row *row = &m->patch->row;
            double weight = m->quality;
            if (pass) {
                double r2 = norm2(sub(at(row, f->vertices), m->target));
                weight *= 1 / (1 + r2 / (cutoff[pass] * cutoff[pass]));
            }
            constrain(eq, 3, row->index, row->weight, weight, sub(m->target, at(row, prior)));
        }
        regularize(g, eq, prior, pass ? prediction : NULL, density);
        if (!solve(eq, g->count)) return BS_SURFACE_SINGULAR;
        for (int i = 0; i < g->count; ++i)
            f->vertices[i] = add(prior[i], eq->rhs[i]);
        // Check the initial fit too: reweighting can otherwise erase the
        // evidence of a coherent local inversion as if it were an outlier.
        f->area = min_area(g, f->vertices);
        if (f->area < .14) return BS_SURFACE_FOLD;
    }
    return supported(t, f, density) ? BS_SURFACE_NONE : BS_SURFACE_WEAK_SUPPORT;
}

static void smooth(BsSurfaceTrack *t, const uint8_t *gray) {
    int w = t->width;
    for (int y = 1; y < t->height - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            int k = y * w + x;
            t->image[k] = (4 * gray[k] + 2 * (gray[k-1] + gray[k+1] + gray[k-w] + gray[k+w]) +
                           gray[k-w-1] + gray[k-w+1] + gray[k+w-1] + gray[k+w+1]) * (1.f / 16);
        }
    }
}

// Smaller eigenvalue of the local structure tensor: prefer corners to edges.
static double corner(const BsSurfaceTrack *t, int x, int y) {
    const float *image = t->image;
    int w = t->width;
    double a = 0, b = 0, c = 0;
    for (int j = -8; j <= 8; j += 2) {
        for (int i = -8; i <= 8; i += 2) {
            int k = (y + j) * w + x + i;
            double dx = image[k + 1] - image[k - 1], dy = image[k + w] - image[k - w];
            a += dx * dx;
            b += dy * dy;
            c += dx * dy;
        }
    }
    return .5 * (a + b - sqrt((a - b) * (a - b) + 4 * c * c)) / 81;
}

static bool make_patch(const BsSurfaceTrack *t, Point p, Patch *patch) {
    patch->p = p;
    patch->row = grid_row(&t->grid, p);
    double sum = 0, squares = 0;
    int k = 0, w = t->width;
    for (int j = -4; j <= 4; ++j) {
        for (int i = -4; i <= 4; ++i) {
            double x = p.x + i * 2.5, y = p.y + j * 2.5;
            float u = (float)(x - (int)x), v = (float)(y - (int)y);
            const float *a = t->image + (int)y * w + (int)x;
            float value = (a[0] * (1 - u) + u * a[1]) * (1 - v) + (a[w] * (1 - u) + u * a[w+1]) * v;
            patch->unit[k++] = value;
            sum += value;
            squares += value * value;
        }
    }
    double norm = sqrt(fmax(0, squares - sum * sum / PATCH_SAMPLES));
    patch->rms = norm / sqrt(PATCH_SAMPLES);
    if (patch->rms < 2.35) return false;
    for (int i = 0; i < PATCH_SAMPLES; ++i) {
        patch->unit[i] = (float)((patch->unit[i] - sum / PATCH_SAMPLES) / norm);
    }
    return true;
}

// One immutable template per bucket. The 12-pixel border covers the 10-pixel
// sample radius, bilinear neighbor and smoothing kernel even at a frame edge.
static void seed(BsSurfaceTrack *t) {
    const Grid *g = &t->grid;
    int nx = (int)g->span.x / 13, ny = (int)g->span.y / 13;
    if (nx > BUCKET_COLS) nx = BUCKET_COLS;
    if (ny > BUCKET_ROWS) ny = BUCKET_ROWS;
    double bw = (g->span.x - 24) / nx, bh = (g->span.y - 24) / ny;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double best = .75;
            Point point = {};
            for (int y = 0; y < 5; ++y) {
                for (int x = 0; x < 5; ++x) {
                    int px = (int)round(g->origin.x + 12 + (i + .1 + x * .2) * bw);
                    int py = (int)round(g->origin.y + 12 + (j + .1 + y * .2) * bh);
                    double score = corner(t, px, py);
                    if (score > best) {
                        best = score;
                        point = (Point){px, py};
                    }
                }
            }
            if (best > .75 && make_patch(t, point, &t->patches[t->count])) ++t->count;
        }
    }
}

typedef struct {
    int index;
    float u, v;
} Sample;

// Zero-mean normalized correlation. Integer translations reuse a patch's
// interpolation weights. Reject a large contrast change before normalization.
static double correlate(const BsSurfaceTrack *t, const Patch *patch, const Sample *samples, int x, int y) {
    int offset = y * t->width + x;
    double sum = 0, squares = 0, dot = 0;
    for (int i = 0; i < PATCH_SAMPLES; ++i) {
        Sample s = samples[i];
        const float *a = t->image + (s.index + offset);
        float top = a[0] + (a[1] - a[0]) * s.u;
        float bottom = a[t->width] + (a[t->width + 1] - a[t->width]) * s.u;
        double value = top + (bottom - top) * s.v;
        sum += value;
        squares += value * value;
        dot += value * patch->unit[i];
    }
    double energy = squares - sum * sum / PATCH_SAMPLES;
    double variance = patch->rms * patch->rms;
    if (energy < PATCH_SAMPLES * fmax(1.25, variance * .13) || energy > PATCH_SAMPLES * variance * 6.25) return -2;
    return dot / sqrt(energy);
}

static double subpixel(double left, double peak, double right) {
    double d = 2 * peak - left - right;
    if (d < 1e-5 || left < -1.1 || right < -1.1) return 0;
    return fmin(.65, fmax(-.65, .5 * (right - left) / d));
}

static bool match_patch(const BsSurfaceTrack *t, const Patch *patch, const Point *prediction, Match *match) {
    Point origin = at(&patch->row, prediction), a = at(&patch->row, t->previous);
    // A 1/8 px finite difference maps the template's 2.5 px sample spacing.
    Row rx = grid_row(&t->grid, add(patch->p, (Point){.125, 0}));
    Row ry = grid_row(&t->grid, add(patch->p, (Point){0, .125}));
    Point ex = mul(sub(at(&rx, t->previous), a), 20);
    Point ey = mul(sub(at(&ry, t->previous), a), 20);
    int radius = t->lost ? 14 : 6, k = 0;
    Sample samples[PATCH_SAMPLES];
    for (int j = -4; j <= 4; ++j) {
        for (int i = -4; i <= 4; ++i) {
            Point q = add(add(origin, mul(ex, i)), mul(ey, j));
            // Leave space for coarse search, +/-1 refinement, +/-1 peak
            // neighbors and the bilinear tap. Reject NaN before integer casts.
            int pad = radius + 3;
            if (!(q.x > pad && q.y > pad && q.x < t->width - pad - 1 && q.y < t->height - pad - 1)) return false;
            int x = (int)q.x, y = (int)q.y;
            samples[k++] = (Sample){y * t->width + x, (float)(q.x - x), (float)(q.y - y)};
        }
    }

    int ax = 0, ay = 0;
    double peak = -3, penalty = t->lost ? .00035 : .0018;
    for (int y = -radius; y <= radius; y += 2) {
        for (int x = -radius; x <= radius; x += 2) {
            double score = correlate(t, patch, samples, x, y) - penalty * (x * x + y * y);
            if (score > peak) {
                peak = score;
                ax = x;
                ay = y;
            }
        }
    }
    int bx = ax, by = ay;
    double best = -3;
    for (int y = ay - 1; y <= ay + 1; ++y) {
        for (int x = ax - 1; x <= ax + 1; ++x) {
            double score = correlate(t, patch, samples, x, y);
            if (score > best) {
                best = score;
                bx = x;
                by = y;
            }
        }
    }
    if (best < .67) return false;
    double dx = subpixel(correlate(t, patch, samples, bx - 1, by), best, correlate(t, patch, samples, bx + 1, by));
    double dy = subpixel(correlate(t, patch, samples, bx, by - 1), best, correlate(t, patch, samples, bx, by + 1));
    double quality = saturate((best - .65) / .29);
    *match = (Match){patch, add(origin, (Point){bx + dx, by + dy}), quality * quality};
    return true;
}

static int advance(BsSurfaceTrack *t, Frame *f) {
    Point predicted[MAX_VERTICES];
    int count = t->grid.count;
    for (int i = 0; i < count; ++i) {
        predicted[i] = add(t->previous[i], mul(t->velocity[i], fmin(4, t->lost + 1)));
    }
    for (int i = 0; i < t->count; ++i) {
        if (match_patch(t, &t->patches[i], predicted, &t->matches[f->matches])) ++f->matches;
    }
    int reason = fit(t, t->lost ? NULL : predicted, f);
    if (reason) {
        ++t->lost;
        return reason;
    }
    // Only accepted geometry can change the search basis or velocity.
    for (int i = 0; i < count; ++i) {
        Point delta = mul(sub(f->vertices[i], t->previous[i]), 1. / (t->lost + 1));
        Point v = add(mul(t->velocity[i], .22), mul(delta, .78));
        if (f->confidence[i] < .15) v = mul(v, .84);
        double speed = sqrt(norm2(v));
        t->velocity[i] = speed > 9 ? mul(v, 9 / speed) : v;
        t->previous[i] = f->vertices[i];
    }
    t->lost = 0;
    return BS_SURFACE_NONE;
}

BLOODSHOT_EXPORT BsSurfaceTrack *bloodshot_surface_create(uint64_t width, uint64_t height,
                                                      uint64_t x, uint64_t y, uint64_t w, uint64_t h,
                                                      uint64_t axis) {
    // Reject invalid dimensions before any products, differences or narrowing.
    if (width > 8192 || height > 8192 || width * height > 16777216 ||
        x >= width || y >= height || w < 128 || h < 128 || w >= width - x || h >= height - y ||
        (axis != 5 && axis != 9)) return NULL;
    BsSurfaceTrack *t = calloc(1, sizeof(*t) + width * height * sizeof(float));
    if (!t) return NULL;
    t->width = (int)width;
    t->height = (int)height;
    Grid *g = &t->grid;
    g->axis = (int)axis;
    g->count = g->axis * g->axis;
    g->origin = (Point){(double)x, (double)y};
    g->span = (Point){(double)w, (double)h};
    g->center = add(g->origin, mul(g->span, .5));
    g->scale = fmax(g->span.x, g->span.y) * .5;
    g->dx = g->span.x / (g->axis - 1);
    g->dy = g->span.y / (g->axis - 1);
    for (int i = 0; i < g->count; ++i) {
        Point offset = {(i % g->axis) * g->dx, (i / g->axis) * g->dy};
        g->reference[i] = add(g->origin, offset);
        t->previous[i] = g->reference[i];
    }
    return t;
}

BLOODSHOT_EXPORT uint64_t bloodshot_surface_step(BsSurfaceTrack *t, const uint8_t *gray, uint64_t gray_len,
                                             uint64_t *meta, uint64_t meta_len, double *stats, uint64_t stats_len,
                                             double *xy, uint64_t xy_len, double *confidence, uint64_t confidence_len) {
    if (!t || !gray || !meta || !stats || !xy || !confidence || t->frame >= 10000) return BS_SURFACE_INVALID;
    uint64_t count = (uint64_t)t->grid.count;
    if (gray_len != (uint64_t)t->width * t->height || meta_len < 4 || stats_len < 2 ||
        xy_len < 2 * count || confidence_len < count) return BS_SURFACE_INVALID;

    smooth(t, gray);
    Frame f = {};
    int reason = BS_SURFACE_NONE;
    if (t->frame == 0) {
        seed(t);
        if (t->count < 32) {
            reason = BS_SURFACE_TEXTURE;
            ++t->lost;
        } else {
            f.area = f.support = 1;
            for (int i = 0; i < t->grid.count; ++i) {
                f.vertices[i] = t->grid.reference[i];
                f.confidence[i] = 1;
            }
        }
    } else if (t->count < 32) {
        reason = BS_SURFACE_TEXTURE;
        ++t->lost;
    } else {
        reason = advance(t, &f);
    }

    meta[0] = (uint64_t)t->frame++;
    meta[1] = (uint64_t)reason;
    meta[2] = (uint64_t)f.matches;
    meta[3] = (uint64_t)f.inliers;
    stats[0] = f.support;
    stats[1] = reason ? 0 : f.area;
    for (uint64_t i = 0; i < count; ++i) {
        xy[2 * i] = reason ? 0 : f.vertices[i].x;
        xy[2 * i + 1] = reason ? 0 : f.vertices[i].y;
        confidence[i] = reason ? 0 : f.confidence[i];
    }
    if (reason) return BS_SURFACE_LOST;
    return meta[0] == 0 ? BS_SURFACE_REFERENCE : BS_SURFACE_TRACKED;
}

BLOODSHOT_EXPORT void bloodshot_surface_free(BsSurfaceTrack *track) {
    free(track);
}

#pragma GCC visibility pop
