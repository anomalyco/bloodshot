// One reference plane, one automatically promoted key, and two working frames.
// Adjacent motion predicts a search only. Every reported homography has to
// register current image patches to verified reference support.
#include "plane_track.h"
#include "err_shared.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)
#pragma clang fp contract(off)

typedef struct { double x, y; } Pt;
typedef struct { double x, y, w, h; } Rect;
enum { LEVELS = 4, IMAGES = 4, MAX_POINTS = 400, MAX_VERT = 32, SIDE = 12, K = SIDE * SIDE };
typedef struct { double a, b, t, c, d, u, p, q, w; } H;
typedef struct {
    int w, h;
    float *v;
} Level;
typedef struct {
    Level l[LEVELS];
    uint64_t id;
    H h;
    bool clear[MAX_POINTS];
} Picture;
typedef struct {
    Pt p, v;
    double rho, weight;
    int index;
    bool root;
} Pair;
typedef struct { double a[8][9]; } Normal;
typedef struct {
    H correction;
    int count, used, direct;
    double rms, rho, width, merit;
    bool valid;
} Fit;
struct BsPlaneTrack {
    int w, h, direction;
    uint64_t ref, frame;
    Rect roi;
    Pt center;
    Pt poly[MAX_VERT], normals[MAX_VERT], points[MAX_POINTS];
    int nv, np;
    double radius;
    Picture root, key, prev, next;
    bool seeded, key_valid, prev_valid, lost;
    H pose, velocity;
    Pair pairs[MAX_POINTS];
    double scratch[2][MAX_POINTS];
    float *line;
    float storage[];
};

static const H I = {1, 0, 0, 0, 1, 0, 0, 0, 1};
static inline double sq(double a) { return a * a; }
static inline double clamp(double x, double a, double b) { return x < a ? a : x > b ? b : x; }
static inline Pt add(Pt a, Pt b) { return (Pt){a.x + b.x, a.y + b.y}; }
static inline Pt sub(Pt a, Pt b) { return (Pt){a.x - b.x, a.y - b.y}; }
static inline Pt scale(Pt a, double d) { return (Pt){a.x * d, a.y * d}; }
static inline double mag(Pt a) { return a.x * a.x + a.y * a.y; }
static inline double dot(Pt a, Pt b) { return a.x * b.x + a.y * b.y; }
static inline Pt map(H m, Pt a) {
    double z = m.p * a.x + m.q * a.y + m.w;
    return (Pt){(m.a * a.x + m.b * a.y + m.t) / z, (m.c * a.x + m.d * a.y + m.u) / z};
}

static H norm(H h) {
    double z = 1. / h.w;
    return (H){h.a * z, h.b * z, h.t * z, h.c * z, h.d * z, h.u * z, h.p * z, h.q * z, 1};
}

static H inv(H h) {
    return norm((H){h.d - h.u * h.q, h.t * h.q - h.b, h.b * h.u - h.t * h.d, h.u * h.p - h.c, h.a - h.t * h.p,
                    h.t * h.c - h.a * h.u, h.c * h.q - h.d * h.p, h.b * h.p - h.a * h.q,
                    h.a * h.d - h.b * h.c});
}

static H mul(H A, H B) {
    return norm((H){A.a * B.a + A.b * B.c + A.t * B.p, A.a * B.b + A.b * B.d + A.t * B.q,
                    A.a * B.t + A.b * B.u + A.t, A.c * B.a + A.d * B.c + A.u * B.p,
                    A.c * B.b + A.d * B.d + A.u * B.q, A.c * B.t + A.d * B.u + A.u,
                    A.p * B.a + A.q * B.c + B.p, A.p * B.b + A.q * B.d + B.q, A.p * B.t + A.q * B.u + 1});
}

static H shift(Pt a) {
    H h = I;
    h.t = a.x;
    h.u = a.y;
    return h;
}

static Pt corner(Rect r, int k) { return (Pt){r.x + (k & 1 ? r.w : 0), r.y + (k & 2 ? r.h : 0)}; }

static bool good_transform(const BsPlaneTrack *s, H m) {
    double det = m.a * (m.d - m.u * m.q) - m.b * (m.c - m.u * m.p) + m.t * (m.c * m.q - m.d * m.p);
    if (!isfinite(det) || !(det > 0.)) return false;
    for (int i = -4; i < s->nv; i++) {
        Pt p = i < 0 ? corner(s->roi, i + 4) : s->poly[i];
        double z = m.p * p.x + m.q * p.y + 1.;
        double jac = det / (z * z * z);
        if (!(z > .075 && jac > .045 && jac < 20)) return false;
        Pt q = map(m, p);
        double frob = sq(m.a - q.x * m.p) + sq(m.b - q.x * m.q) + sq(m.c - q.y * m.p) + sq(m.d - q.y * m.q);
        if (!(frob < 6. * z * z * jac)) return false;
    }
    return true;
}

static double distance(const BsPlaneTrack *s, H a, H b) {
    double largest = 0;
    for (int i = 0; i < 4; i++) {
        Pt p = corner(s->roi, i);
        largest = fmax(largest, mag(sub(map(a, p), map(b, p))));
    }
    return sqrt(largest);
}

static bool inside(const BsPlaneTrack *s, Pt p, double margin) {
    for (int i = 0; i < s->nv; i++)
        if (!(dot(s->normals[i], sub(p, s->poly[i])) >= margin)) return false;
    return true;
}

// Using each edge as a separating line also rejects crossed or multiply
// wound rings. Consecutive collinear or repeated vertices are not a support.
static bool support(BsPlaneTrack *s, const double *polygon, int n) {
    const int order[] = {0, 1, 3, 2};
    s->nv = n ? n : 4;
    for (int i = 0; i < s->nv; i++) {
        Pt v = n ? (Pt){polygon[2 * i], polygon[2 * i + 1]} : corner(s->roi, order[i]);
        if (!(v.x >= 0 && v.x <= s->w && v.y >= 0 && v.y <= s->h)) return false;
        s->poly[i] = v;
    }
    double area = 0;
    for (int i = 0; i < s->nv; i++) {
        Pt a = s->poly[i], b = s->poly[(i + 1) % s->nv];
        area += a.x * b.y - a.y * b.x;
    }
    if (fabs(area) < 2 * 4096) return false;
    for (int i = 0; i < s->nv; i++) {
        int next = (i + 1) % s->nv;
        Pt e = sub(s->poly[next], s->poly[i]);
        if (mag(e) < 1.e-8) return false;
        Pt normal = scale((Pt){-e.y, e.x}, copysign(1., area) / sqrt(mag(e)));
        for (int j = 0; j < s->nv; j++) {
            if (j != i && j != next && dot(normal, sub(s->poly[j], s->poly[i])) <= 1.e-8) return false;
        }
        s->normals[i] = normal;
    }
    s->radius = .5 * sqrt(fabs(area) * .5);
    return true;
}

BLOODSHOT_EXPORT BsPlaneTrack *bloodshot_plane_create(uint64_t width, uint64_t height, uint64_t x, uint64_t y,
                                                  uint64_t w, uint64_t h, uint64_t reference,
                                                  const double *polygon, uint64_t polygon_len) {
    if (width < 96 || width > 8192 || height < 96 || height > 8192 || width * height > 16777216 || w < 64 ||
        h < 64 || w > width || h > height || x > width - w || y > height - h)
        return NULL;
    if (polygon_len && (!polygon || polygon_len < 6 || polygon_len > 2 * MAX_VERT || polygon_len % 2 ||
                        (uintptr_t)polygon % alignof(double)))
        return NULL;

    // Four bounded pyramids and five horizontal filter rows. The caps above
    // bound the float storage to 340 MiB plus at most 80 KiB of filter state.
    size_t pixels = 0;
    for (int i = 0; i < LEVELS; i++)
        pixels += (width >> i) * (height >> i);
    size_t floats = IMAGES * pixels + 5 * ((width + 1) / 2);
    BsPlaneTrack *s = calloc(1, sizeof(*s) + sizeof(float) * floats);
    if (!s) return NULL;
    s->w = (int)width;
    s->h = (int)height;
    s->ref = reference;
    s->roi = (Rect){x, y, w, h};
    s->center = (Pt){x + w * .5, y + h * .5};
    if (!support(s, polygon, (int)(polygon_len / 2))) {
        free(s);
        return NULL;
    }

    float *data = s->storage;
    Picture *v[] = {&s->root, &s->key, &s->prev, &s->next};
    for (int i = 0; i < IMAGES; i++) {
        for (int j = 0; j < LEVELS; j++) {
            int cols = s->w >> j, rows = s->h >> j;
            v[i]->l[j] = (Level){cols, rows, data};
            data += (size_t)cols * rows;
        }
        v[i]->h = I;
    }
    s->line = data;
    s->velocity = s->pose = I;
    return s;
}

BLOODSHOT_EXPORT void bloodshot_plane_free(BsPlaneTrack *s) { free(s); }

#include "plane_track_match.h"

static double mid(double *v, int n) {
    for (int i = 1; i < n; i++) {
        double t = v[i];
        int j = i;
        while (j && t < v[j - 1]) {
            v[j] = v[j - 1];
            j--;
        }
        v[j] = t;
    }
    return v[n / 2];
}

static void equation(Normal *m, const double *v, double t, double w) {
    for (int i = 0; i < 8; i++) {
        double a = w * v[i];
        for (int j = 0; j < 8; j++)
            m->a[i][j] += a * v[j];
        m->a[i][8] += a * t;
    }
}

static bool solve(Normal *m, double *x, double damp) {
    for (int i = 0; i < 8; i++)
        m->a[i][i] += i < 2 ? 1.e-9 : (i < 6 ? damp : 4 * damp);
    for (int i = 0; i < 8; i++) {
        double *p = m->a[i];
        if (!(p[i] > 1.e-10)) return false;
        double z = 1. / p[i];
        for (int j = i + 1; j < 9; j++)
            p[j] *= z;
        for (int k = 0; k < 8; k++)
            if (k != i) {
                double *q = m->a[k], u = q[i];
                for (int j = i + 1; j < 9; j++)
                    q[j] -= u * p[j];
            }
    }
    for (int i = 0; i < 8; i++)
        x[i] = m->a[i][8];
    return true;
}

static double residual(const Pair *t, H d) { return mag(sub(sub(map(d, t->p), t->p), t->v)); }

// Fit a correction in target pixels around the median translation. Reducing
// the residual scale at each solve suppresses outliers. Check the minor axis
// of the inlier cloud in seed space to reject near-collinear support.
static Fit estimate(BsPlaneTrack *s, int count, double limit, double damp) {
    Fit f = {.count = count, .correction = I};
    if (count < 7) return f;
    Pt c = {0};
    double R = s->radius;
    for (int i = 0; i < count; i++) {
        Pair t = s->pairs[i];
        s->scratch[0][i] = t.v.x;
        s->scratch[1][i] = t.v.y;
        c = add(c, t.p);
    }
    c = scale(c, 1. / count);
    H d = shift((Pt){mid(s->scratch[0], count), mid(s->scratch[1], count)});
    for (int i = 0; i < count; i++)
        s->scratch[0][i] = residual(&s->pairs[i], d);
    double start = fmax(limit, sqrt(mid(s->scratch[0], count)) * 2.5);
    for (int it = 0; it < 6; it++) {
        Normal m = {0};
        double cut = fmax(start, .8 * limit);
        start *= .52;
        for (int j = 0; j < count; j++) {
            const Pair *t = s->pairs + j;
            double e = residual(t, d) / sq(cut), w = t->weight / sq(1 + e);
            double x = (t->p.x - c.x) / R, y = (t->p.y - c.y) / R, rx = x + t->v.x / R, ry = y + t->v.y / R;
            double a[] = {1, 0, x, y, 0, 0, -x * rx, -y * rx}, b[] = {0, 1, 0, 0, x, y, -x * ry, -y * ry};
            equation(&m, a, t->v.x, w);
            equation(&m, b, t->v.y, w);
        }
        double p[8];
        if (!solve(&m, p, damp)) return f;
        H h = {1 + p[2] / R, p[3] / R, p[0], p[4] / R, 1 + p[5] / R, p[1], p[6] / sq(R), p[7] / sq(R), 1};
        d = mul(mul(shift(c), h), shift(scale(c, -1)));
    }
    double err = 0, xx = 0, xy = 0, yy = 0;
    Pt mean = {0};
    for (int i = 0; i < count; i++) {
        Pair *t = &s->pairs[i];
        double e = residual(t, d);
        if (!(e <= sq(limit))) continue;
        Pt v = s->points[t->index];
        mean = add(mean, v);
        xx += v.x * v.x;
        xy += v.x * v.y;
        yy += v.y * v.y;
        f.used++;
        f.direct += t->root;
        f.rho += t->rho;
        err += e;
        f.merit += t->weight / (1 + e / sq(limit));
    }
    if (f.used < 6) return f;
    mean = scale(mean, 1. / f.used);
    xx = xx / f.used - sq(mean.x);
    xy = xy / f.used - mean.x * mean.y;
    yy = yy / f.used - sq(mean.y);
    f.width = sqrt(fmax(0, .5 * (xx + yy - hypot(xx - yy, 2 * xy)))) / R;
    f.rms = sqrt(err / f.used);
    f.rho /= f.used;
    f.correction = d;
    f.valid = f.width > .076 && f.used >= 8 && f.used >= .27 * count;
    return f;
}

typedef enum { FROM_PREV, FROM_BANK } Mode;

static Fit stage(BsPlaneTrack *s, H *h, Mode mode, int lev, int radius, int skip, double tol, double damp) {
    Fit reject = {0};
    if (!good_transform(s, *h)) return reject;
    const Picture *src = mode == FROM_BANK ? &s->root : &s->prev;
    View a = view(src, *h), b = view(&s->key, *h);
    int m = 0, step = 1 << lev, pad = SIDE / 2 + radius + 4;
    Level dst = s->next.l[lev];
    for (int i = 0; i < s->np; i += skip) {
        Pt p = map(*h, s->points[i]);
        if (!(p.x >= 0 && p.y >= 0 && p.x < s->w && p.y < s->h)) continue;
        int x = (int)(p.x / step + 1), y = (int)(p.y / step + 1);
        if (x < pad || y < pad || x >= dst.w - pad || y >= dst.h - pad) continue;
        Pair q = {0}, u;
        bool ok = match(s, i, a, lev, radius, x, y, &q);
        if (mode == FROM_BANK && s->key_valid && s->key.clear[i] && (!ok || q.rho < .84)) {
            if (match(s, i, b, lev, radius, x, y, &u) && (!ok || u.rho > q.rho + .05)) {
                q = u;
                ok = true;
            }
        }
        if (ok) s->pairs[m++] = q;
    }
    Fit f = estimate(s, m, tol, damp);
    if (!f.valid) return f;
    H n = mul(f.correction, *h);
    if (!good_transform(s, n) || distance(s, *h, n) > step * (radius + 1.5) * 2.8) {
        f.valid = false;
        return f;
    }
    *h = n;
    return f;
}

static bool supported(const BsPlaneTrack *s, Fit f) {
    return f.valid && f.used >= 12 && f.used >= .085 * s->np && f.used >= .49 * f.count && f.rho >= .705 &&
           f.width >= .11 && f.rms <= 1.32;
}

static Fit refine(BsPlaneTrack *s, H *h) {
    if (!good_transform(s, *h)) return (Fit){0};
    stage(s, h, FROM_BANK, 1, 3, 1, 3.2, .05);
    Fit aligned = stage(s, h, FROM_BANK, 1, 1, 1, 2.15, .015);
    if (!aligned.valid || aligned.used < 10) return aligned;
    H q = *h;
    Fit fine = stage(s, &q, FROM_BANK, 0, 2, 1, 1.48, .025);
    if (fine.valid && fine.used >= .45 * aligned.used && fine.width >= .68 * aligned.width &&
        distance(s, *h, q) < 3)
        *h = q;
    // Independently measure each current picture again at the accepted pose.
    Fit check = stage(s, h, FROM_BANK, 1, 1, 1, 1.85, .009);
    if (!check.valid || !good_transform(s, *h)) check.valid = false;
    return check;
}

static bool promote(const BsPlaneTrack *s, Fit f, H h, uint64_t n) {
    if (f.used < .43 * s->np || f.direct < .26 * s->np || f.rho < .78 || f.rms > 1.1 || f.width < .21)
        return false;
    const Picture *a = s->key_valid ? &s->key : &s->root;
    uint64_t delta = n > a->id ? n - a->id : a->id - n;
    return delta >= 10 && distance(s, h, a->h) > .065 * s->radius;
}

// Let an anchor stand in for the seed only at points verified against the seed
// on the promotion frame, never at points inherited from the preceding anchor.
static void keep(BsPlaneTrack *s, Fit f, H h) {
    Picture *k = &s->key;
    for (int j = 0; j < LEVELS; j++) {
        Level l = s->next.l[j];
        memcpy(k->l[j].v, l.v, (size_t)l.w * l.h * sizeof(float));
    }
    k->id = s->next.id;
    k->h = h;
    memset(k->clear, 0, sizeof(k->clear));
    for (int j = 0; j < f.count; j++) {
        const Pair *p = s->pairs + j;
        if (p->root && p->rho > .74 && residual(p, f.correction) < sq(1.45)) k->clear[p->index] = true;
    }
    s->key_valid = true;
}

static Fit locate(BsPlaneTrack *s, H *pose) {
    H h = mul(s->velocity, s->pose);
    if (!good_transform(s, h)) h = s->pose;
    if (s->prev_valid && !s->lost) {
        Fit f_near = stage(s, &h, FROM_PREV, 2, 4, 2, 7, .22);
        if (!f_near.valid) stage(s, &h, FROM_PREV, 1, 4, 2, 4, .18);
    } else if (!s->lost) {
        stage(s, &h, FROM_BANK, 2, 5, 2, 7, .15);
    }
    Fit f = s->lost ? (Fit){0} : refine(s, &h);
    if (!supported(s, f)) {
        // Re-enter from coarse scales after disappearance. A weak local
        // maximum must compete with the seed basin before promotion.
        Pair verified[MAX_POINTS];
        bool relocated = false;
        for (int trial = 0; trial < 2; trial++) {
            if (trial && distance(s, s->pose, I) < 1) break;
            H q = trial ? I : s->pose;
            int lev = s->radius >= 128 ? 3 : 2;
            Fit coarse = stage(s, &q, FROM_BANK, lev, 12, 2, 2. * (1 << lev), .6);
            if (!coarse.valid) q = trial ? I : s->pose;
            stage(s, &q, FROM_BANK, 2, 7, 1, 7, .12);
            Fit r = refine(s, &q);
            if (supported(s, r)) {
                if (!supported(s, f) || r.merit > f.merit) {
                    h = q;
                    f = r;
                    relocated = true;
                    memcpy(verified, s->pairs, sizeof(Pair) * f.count);
                }
                if (f.used >= .55 * s->np && f.rho > .84) break;
            } else if (!supported(s, f) && r.used > f.used)
                f = r;
        }
        if (relocated) memcpy(s->pairs, verified, sizeof(Pair) * f.count);
    }
    *pose = h;
    return f;
}

static bool overlaps(const void *a, size_t an, const void *b, size_t bn) {
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? y - x < an : x - y < bn;
}

BLOODSHOT_EXPORT uint64_t bloodshot_plane_step(BsPlaneTrack *s, uint64_t frame, const uint8_t *gray,
                                           uint64_t gray_len, uint64_t *meta, uint64_t meta_len,
                                           double *values, uint64_t values_len) {
    if (!s || !gray || gray_len != (uint64_t)s->w * s->h || !meta || meta_len < 4 || !values ||
        values_len < 10 || (uintptr_t)meta % alignof(uint64_t) || (uintptr_t)values % alignof(double) ||
        overlaps(meta, 4 * sizeof(*meta), values, 10 * sizeof(*values)) ||
        overlaps(gray, gray_len, meta, 4 * sizeof(*meta)) ||
        overlaps(gray, gray_len, values, 10 * sizeof(*values)))
        return BS_PLANE_INVALID;
    if (!s->seeded) {
        if (frame != s->ref) return BS_PLANE_INVALID;
    } else {
        // Subtract in increasing order: neither endpoint wraps to the other.
        int dir = frame > s->frame ? 1 : -1;
        uint64_t gap = dir > 0 ? frame - s->frame : s->frame - frame;
        if (gap != 1 || (s->direction && dir != s->direction)) return BS_PLANE_INVALID;
        s->direction = dir;
    }
    s->frame = frame;
    meta[0] = meta[1] = meta[3] = 0;
    meta[2] = s->key_valid ? s->key.id : s->ref;
    memset(values, 0, 10 * sizeof(*values));
    if (!s->seeded) {
        s->seeded = true;
        pyramid(s, &s->root, gray, frame);
        select_points(s);
        if (s->np < 12) return BS_PLANE_NO_TEXTURE;
        meta[0] = meta[1] = s->np;
        values[0] = values[2] = values[6] = 1;
        return BS_PLANE_OK;
    }
    if (s->np < 12) return BS_PLANE_NO_TEXTURE;
    pyramid(s, &s->next, gray, frame);
    H h;
    Fit f = locate(s, &h);
    meta[0] = f.count;
    meta[1] = f.used;
    Pt center = map(h, s->center);
    bool in = center.x >= 0 && center.y >= 0 && center.x < s->w && center.y < s->h;
    bool accepted = supported(s, f);
    if (!accepted || !in) {
        s->lost = true;
        s->velocity = I;
        if (!f.count) return BS_PLANE_NO_TEXTURE;
        if (f.used < 12) return BS_PLANE_TOO_FEW;
        if (!f.valid || f.width < .11) return BS_PLANE_DEGENERATE;
        return accepted ? BS_PLANE_OUTSIDE : BS_PLANE_WEAK;
    }
    double ratio = (double)f.used / s->np;
    double confidence = sqrt(ratio * clamp((f.rho - .5) * 2., .01, 1.)) * clamp(f.width / .26, .25, 1.) *
                        exp(-.16 * sq(f.rms)) * (.8 + .2 * f.direct / f.used);
    double out[] = {confidence, f.rms, h.a, h.b, h.t, h.c, h.d, h.u, h.p, h.q};
    memcpy(values, out, sizeof(out));
    if (promote(s, f, h, frame)) {
        keep(s, f, h);
        meta[3] = 1;
    }
    s->velocity = s->lost || distance(s, h, s->pose) > .32 * s->radius ? I : mul(h, inv(s->pose));
    s->pose = h;
    s->lost = false;
    Picture tmp = s->prev;
    s->prev = s->next;
    s->next = tmp;
    s->prev.h = h;
    s->prev_valid = true;
    return BS_PLANE_OK;
}

#pragma GCC visibility pop
