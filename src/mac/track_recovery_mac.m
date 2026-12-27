// Bounded planar recovery for track_recovery.blood. One Blood-owned allocation holds
// the immutable first-frame key and reusable search space. Coordinates are packed
// grey pixel centres. No frame history or current image becomes part of the key.
#include "err_shared.h"
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

#pragma GCC visibility push(hidden)

enum {
    GRID = 256,
    CHIPS = 12,
    PEAKS = 6,
    MARKS = 60,
    PATCH = 11,
    AREA = PATCH * PATCH,
    TILE = 8,
    SAMPLES = TILE * TILE
};
typedef float Float4 __attribute__((ext_vector_type(4)));
typedef struct {
    float x, y, score;
} Peak;
typedef struct {
    float x, y;
    Float4 ref[SAMPLES / 4];
} Chip;
typedef struct {
    float x, y, ref[AREA];
} Mark;
typedef struct {
    int width, height, left, top, w, h, pitch, nx, ny, chipCount, markCount, step;
    float cx, cy;
    Chip chip[CHIPS];
    Mark mark[MARKS];
} Key;
typedef struct {
    Key key;
    float coarse[GRID * GRID];
    Peak hits[CHIPS][PEAKS];
} Recovery;

// Poses are similarity proposals about the key centre, never emitted as homographies.
typedef struct {
    double x, y, score, a, b;
    int support;
} Pose;

// The byte slice need not have SIMD alignment. Keep offsets, never retained pointers.
BLOODSHOT_EXPORT uint64_t bloodshot_recovery_bytes(void) {
    return sizeof(Recovery) + alignof(Recovery) - 1;
}

static Recovery *workspace(uint8_t *bytes, uint64_t len) {
    if (!bytes || len < bloodshot_recovery_bytes()) return NULL;
    const uintptr_t mask = alignof(Recovery) - 1;
    return (Recovery *)(((uintptr_t)bytes + mask) & ~mask);
}

// The template has zero mean and unit norm. Its dot with a target needs only
// division by the target's centred norm. Reject low variance before division.
static inline float sq(float x) {
    return x * x;
}

static inline float inv_norm(float sum, float sum2, int n, float minstd) {
    float ss = sum2 - sum * sum / n;
    return ss < n * minstd * minstd ? 0 : 1.f / sqrtf(ss);
}

static inline float normalize(float *a, int n, float minstd) {
    float m = 0, v = 0;
    for (int i = 0; i < n; i++) {
        m += a[i];
        v += a[i] * a[i];
    }
    float inv = inv_norm(m, v, n, minstd);
    m /= n;
    for (int i = 0; i < n; i++)
        a[i] = (a[i] - m) * inv;
    return inv;
}

// Prefer a corner in each cell over an edge. Grid quotas prevent one logo dominating.
static float strength(const float *p, int w) {
    float xx = 0, xy = 0, yy = 0;
    for (int y = 1; y < w - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            int i = y * w + x;
            float a = p[i + 1] - p[i - 1], b = p[i + w] - p[i - w];
            xx += a * a;
            xy += a * b;
            yy += b * b;
        }
    return (xx * yy - xy * xy) / (xx + yy + 1);
}

static void shrink(const Key *s, const uint8_t *g, float *coarse) {
    int d = s->pitch, w = s->width;
    for (int y = 0; y < s->ny; y++)
        for (int x = 0; x < s->nx; x++) {
            const uint8_t *a = g + y * d * w + x * d;
            int sum = 0;
            for (int j = 0; j < d; j++)
                for (int i = 0; i < d; i++)
                    sum += a[j * w + i];
            coarse[y * s->nx + x] = (float)sum / (d * d);
        }
}

static void make_key(Key *s, const uint8_t *g, const float *coarse) {
    int d = s->pitch;
    // Twelve nonoverlapping voting regions. The coarse grid has at most 256^2 entries.
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 3; i++) {
            float best = 330.f;
            Chip *c = &s->chip[s->chipCount];
            for (int y = 0; y <= s->ny - TILE; y++) {
                float cy = (y + 4) * d - .5f, fy = (cy - s->top) / s->h;
                if (fy < .075 || fy > .925 || (int)(fy * 4) != j || cy - 4 * d < s->top ||
                    cy + 4 * d >= s->top + s->h)
                    continue;
                for (int x = 0; x <= s->nx - TILE; x++) {
                    float cx = (x + 4) * d - .5f, fx = (cx - s->left) / s->w;
                    if (fx < .12 || fx > .88 || (int)(fx * 3) != i || cx - 4 * d < s->left ||
                        cx + 4 * d >= s->left + s->w)
                        continue;
                    float p[SAMPLES];
                    for (int k = 0; k < TILE; k++)
                        memcpy(p + k * TILE, coarse + (y + k) * s->nx + x, TILE * sizeof(float));
                    float z = strength(p, TILE);
                    if (z <= best || !normalize(p, SAMPLES, 6)) continue;
                    best = z;
                    c->x = cx;
                    c->y = cy;
                    memcpy(c->ref, p, sizeof(p));
                }
            }
            if (c->x) s->chipCount++;
        }
    // Separate tighter photometric patches at original resolution.
    int u = s->step, edge = (PATCH / 2) * u + 1;
    for (int j = 0; j < 10; j++)
        for (int i = 0; i < 6; i++) {
            Mark *m = &s->mark[s->markCount];
            float best = 900;
            for (int y = s->top + s->h * j / 10 + 4; y < s->top + s->h * (j + 1) / 10 - 3; y += d) {
                if (y < s->top + edge || y >= s->top + s->h - edge) continue;
                for (int x = s->left + s->w * i / 6 + 4; x < s->left + s->w * (i + 1) / 6 - 3; x += d) {
                    if (x < s->left + edge || x >= s->left + s->w - edge) continue;
                    float p[AREA];
                    for (int k = 0; k < AREA; k++)
                        p[k] =
                            g[(y + (k / PATCH - PATCH / 2) * u) * s->width + x + (k % PATCH - PATCH / 2) * u];
                    float z = strength(p, PATCH);
                    if (z <= best || !normalize(p, AREA, 7)) continue;
                    best = z;
                    m->x = x;
                    m->y = y;
                    memcpy(m->ref, p, sizeof(p));
                }
            }
            if (m->x) s->markCount++;
        }
}

// A low fitting error on a logo, an edge or one end of a clipped plane says
// little about the other corners. Require area AND local support at every end.
// Coordinates here are in the seed, so the test is invariant to the fitted warp.
static bool distributed(const Key *s, const double *xy, int count) {
    int quadrants[4] = {0};
    unsigned corners = 0;
    double left = 1, right = -1, top = 1, bottom = -1, xx = 0, yy = 0, xySum = 0, u = 0, v = 0;
    for (int i = 0; i < count; i++) {
        double x = (xy[2 * i] - s->cx) / s->w, y = (xy[2 * i + 1] - s->cy) / s->h;
        int q = (x > 0) + 2 * (y > 0);
        quadrants[q]++;
        if (fabs(x) >= .10 && fabs(y) >= .10) corners |= 1u << q;
        left = fmin(left, x);
        right = fmax(right, x);
        top = fmin(top, y);
        bottom = fmax(bottom, y);
        u += x;
        v += y;
        xx += x * x;
        yy += y * y;
        xySum += x * y;
    }
    if (corners != 15 || right - left < .60 || bottom - top < .60) return false;
    for (int i = 0; i < 4; i++)
        if (quadrants[i] < 2) return false;
    u /= count;
    v /= count;
    double cov = xySum / count - u * v;
    return (xx / count - u * u) * (yy / count - v * v) - cov * cov >= .027 * .027;
}

BLOODSHOT_EXPORT uint64_t bloodshot_recovery_init(uint8_t *mem, uint64_t len, const uint8_t *gray, uint64_t n,
                                              uint64_t width, uint64_t height, uint64_t left, uint64_t top,
                                              uint64_t w, uint64_t h, uint64_t pitch) {
    Recovery *work = workspace(mem, len);
    if (!work || !gray || width > 8192 || height > 8192 || width * height != n || left >= width ||
        top >= height || w > width - left || h > height - top || w < 96 || h < 96 || pitch < 2 || pitch > 32 ||
        width / pitch > GRID || height / pitch > GRID || w < 22 * pitch || h < 22 * pitch)
        return 0;
    Key *s = &work->key;
    *s = (Key){.width = width,
               .height = height,
               .left = left,
               .top = top,
               .w = w,
               .h = h,
               .cx = left + w * .5,
               .cy = top + h * .5,
               .pitch = pitch,
               .step = pitch / 2,
               .nx = width / pitch,
               .ny = height / pitch};
    shrink(s, gray, work->coarse);
    make_key(s, gray, work->coarse);
    if (s->markCount < 18 || s->chipCount < 5) return 0;
    double xy[MARKS * 2];
    for (int i = 0; i < s->markCount; i++) {
        xy[2 * i] = s->mark[i].x;
        xy[2 * i + 1] = s->mark[i].y;
    }
    return distributed(s, xy, s->markCount) ? s->markCount : 0;
}

// Nonmaximum suppression bounds both the pose search and repeat detections.
static inline void peak(Peak *hits, float x, float y, float v, float sep) {
    int q = 0;
    for (int i = 0; i < PEAKS; i++) {
        Peak z = hits[i];
        if (z.score && sq(x - z.x) + sq(y - z.y) < sep * sep) {
            q = i;
            break;
        }
        if (z.score < hits[q].score) q = i;
    }
    if (v > hits[q].score) hits[q] = (Peak){x, y, v};
}

static inline float sum4(Float4 x) {
    return (x[0] + x[1]) + (x[2] + x[3]);
}

static void search(Recovery *work) {
    const Key *s = &work->key;
    const float *coarse = work->coarse;
    memset(work->hits, 0, sizeof(work->hits));
    for (int y = 0; y <= s->ny - TILE; y++)
        for (int x = 0; x <= s->nx - TILE; x++) {
            Float4 f[16], sum = 0, ss = 0;
            for (int k = 0; k < TILE; k++) {
                memcpy(f + 2 * k, coarse + (y + k) * s->nx + x, TILE * sizeof(float));
                Float4 a = f[2 * k], b = f[2 * k + 1];
                sum += a + b;
                ss += a * a + b * b;
            }
            float inv = inv_norm(sum4(sum), sum4(ss), SAMPLES, 3.0f);
            if (!inv) continue;
            for (int j = 0; j < s->chipCount; j++) {
                const Chip *c = &s->chip[j];
                Float4 a = 0, b = 0;
                for (int k = 0; k < 16; k += 2) {
                    a += f[k] * c->ref[k];
                    b += f[k + 1] * c->ref[k + 1];
                }
                float r = sum4(a + b) * inv;
                if (r >= .64f)
                    peak(work->hits[j], (x + 4) * s->pitch - .5f, (y + 4) * s->pitch - .5f, r, 4 * s->pitch);
            }
        }
}

static bool distinct(const Key *s, Pose a, Pose b) {
    // Match search()'s 4 * pitch NMS separation so a jittered duplicate of the
    // true pose on a near-minimum ROI (22 * pitch) cannot defeat itself.
    float radius = fmaxf(.115f * fminf((float)s->w, (float)s->h), 4.f * (float)s->pitch);
    return sq(a.x - b.x) + sq(a.y - b.y) + .25 * (sq(a.a - b.a) + sq(a.b - b.b)) * (sq(s->w) + sq(s->h)) >
           sq(radius);
}

static void vote(const Recovery *work, Pose *v) {
    const Key *s = &work->key;
    float tol = 2.3f * s->pitch;
    for (int j = 0; j < s->chipCount; j++) {
        const Chip *c = &s->chip[j];
        float x = c->x - s->cx, y = c->y - s->cy, best = 0;
        for (int k = 0; k < PEAKS; k++) {
            Peak p = work->hits[j][k];
            if (!p.score) continue;
            float r = sq(v->x + v->a * x - v->b * y - p.x) + sq(v->y + v->b * x + v->a * y - p.y);
            if (r <= tol * tol) best = fmaxf(best, p.score * (1 - .35f * r / (tol * tol)));
        }
        if (best > 0) {
            v->score += best;
            v->support++;
        }
    }
}

// A pair votes a similarity, never a final transform. Score one vote per source chip,
// and find the best *distinct* explanation over the same peaks, globally, even on re-lock.
static Pose pose(const Recovery *work, const Pose *avoid) {
    const Key *s = &work->key;
    Pose best = {0};
    for (int i = 0; i < s->chipCount; i++)
        for (int j = i + 1; j < s->chipCount; j++) {
            const Chip *c = &s->chip[i], *e = &s->chip[j];
            double dx = e->x - c->x, dy = e->y - c->y, dd = dx * dx + dy * dy;
            if (dd < .05 * (sq(s->h) + sq(s->w))) continue;
            for (int u = 0; u < PEAKS; u++)
                for (int z = 0; z < PEAKS; z++) {
                    Peak p = work->hits[i][u], q = work->hits[j][z];
                    if (!p.score || !q.score) continue;
                    double rx = q.x - p.x, ry = q.y - p.y, a = (dx * rx + dy * ry) / dd,
                           b = (dx * ry - dy * rx) / dd;
                    if (a * a + b * b < .72 * .72 || a * a + b * b > 1.35 * 1.35 || a < 0 || fabs(b) > .47 * a)
                        continue;
                    Pose v = {p.x + a * (s->cx - c->x) - b * (s->cy - c->y),
                              p.y + b * (s->cx - c->x) + a * (s->cy - c->y),
                              0,
                              a,
                              b,
                              0};
                    if (avoid && !distinct(s, v, *avoid)) continue;
                    vote(work, &v);
                    if (v.score > best.score) best = v;
                }
        }
    return best;
}

static bool project(const double *t, double x, double y, double *u, double *v) {
    double z = 1 + x * t[6] + y * t[7];
    if (!(z > .12 && z < 8.0)) return false;
    *u = (t[0] * x + t[1] * y + t[2]) / z;
    *v = (t[3] * x + t[4] * y + t[5]) / z;
    return isfinite(*u) && isfinite(*v) && fabs(*u) < 32768 && fabs(*v) < 32768;
}
typedef struct {
    int index[AREA];
    float x[AREA], y[AREA];
} Footprint;
static bool footprint(const Key *s, const double *h, const Mark *m, Footprint *f, int r) {
    for (int i = 0; i < AREA; i++) {
        double x, y;
        if (!project(h, m->x + (i % PATCH - PATCH / 2) * s->step, m->y + (i / PATCH - PATCH / 2) * s->step, &x,
                     &y) ||
            x < r || y < r || x >= s->width - r - 1 || y >= s->height - r - 1)
            return false;
        f->index[i] = (int)y * s->width + (int)x;
        f->x[i] = x - (int)x;
        f->y[i] = y - (int)y;
    }
    return true;
}

static inline float score(const uint8_t *g, int w, const Mark *m, const Footprint *f, int off) {
    float a = 0, b = 0, v = 0;
    for (int i = 0; i < AREA; i++) {
        const uint8_t *z = g + (f->index[i] + off);
        float t = z[0] + f->x[i] * (z[1] - z[0]), u = z[w] + f->x[i] * (z[w + 1] - z[w]);
        float val = t + f->y[i] * (u - t);
        a += val;
        b += val * val;
        v += val * m->ref[i];
    }
    return v * inv_norm(a, b, AREA, 3.f);
}

static inline float peak_offset(float l, float m, float r) {
    return m > l && m > r ? .5f * (r - l) / (2 * m - l - r) : 0;
}

// Discrete peak in warped patch coordinates, then a subpixel quadratic along each axis.
// Out-of-frame patches provide no evidence. All searches read the original key.
static int matches(const Key *s, const uint8_t *g, const double *h, double *out, bool fine) {
    int n = 0, stride = fine ? 1 : (int)fmaxf(2, s->step), rad = fine ? 3 : 4 * stride;
    for (int j = 0; j < s->markCount; j++) {
        const Mark *m = &s->mark[j];
        Footprint f;
        if (!footprint(s, h, m, &f, rad + stride + 1)) continue;
        float best = -1;
        int x = 0, y = 0;
        for (int v = -rad; v <= rad; v += stride)
            for (int u = -rad; u <= rad; u += stride) {
                float r = score(g, s->width, m, &f, u + v * s->width);
                if (r > best) {
                    best = r;
                    x = u;
                    y = v;
                }
            }
        if (best < (fine ? .70 : .50)) continue;
        for (int step = stride / 2; step >= 1; step /= 2) {
            int ox = x, oy = y;
            for (int v = oy - step; v <= oy + step; v += step)
                for (int u = ox - step; u <= ox + step; u += step) {
                    float r = score(g, s->width, m, &f, u + v * s->width);
                    if (r > best) {
                        best = r;
                        x = u;
                        y = v;
                    }
                }
        }
        if (best < (fine ? .70 : .61)) continue;
        int o = x + y * s->width;
        float du = peak_offset(score(g, s->width, m, &f, o - 1), best, score(g, s->width, m, &f, o + 1));
        float dv =
            peak_offset(score(g, s->width, m, &f, o - s->width), best, score(g, s->width, m, &f, o + s->width));
        if (fine && (abs(x) == rad || abs(y) == rad)) continue;
        double cx, cy;
        if (!project(h, m->x, m->y, &cx, &cy)) continue;
        out[n * 4] = m->x;
        out[n * 4 + 1] = m->y;
        out[n * 4 + 2] = cx + x + du;
        out[n * 4 + 3] = cy + y + dv;
        n++;
    }
    return n;
}

// First pass: find the strongest global pose and reject a competing location.
// Second pass: refine only around the Blood homography. Output (x,y,u,v) rows.
BLOODSHOT_EXPORT uint64_t bloodshot_recovery_matches(uint8_t *mem, uint64_t len, const uint8_t *gray, uint64_t n,
                                                 const double *h, uint64_t nh, double *out, uint64_t cap) {
    Recovery *work = workspace(mem, len);
    if (!work || !gray || !out || cap < 4 * MARKS) return 0;
    const Key *s = &work->key;
    if (n != (uint64_t)s->width * s->height || s->chipCount < 5 || s->chipCount > CHIPS || s->markCount < 18 ||
        s->markCount > MARKS)
        return 0;
    if (nh == 8) return h ? matches(s, gray, h, out, true) : 0;
    if (nh != 0) return 0;
    shrink(s, gray, work->coarse);
    search(work);
    Pose best = pose(work, NULL);
    if (best.support < 5 || best.score < 3.8) return 0;
    Pose runner = pose(work, &best);
    if (runner.support >= 4 && runner.score >= .72 * best.score) return 0;
    double guess[] = {best.a, -best.b, best.x - best.a * s->cx + best.b * s->cy,
                      best.b, best.a,  best.y - best.b * s->cx - best.a * s->cy,
                      0,      0};
    return matches(s, gray, guess, out, false);
}

// Use the same half-open ROI boundaries as TrackPin. Do not infer a missing
// corner from a small visible patch, even when the centre remains in frame.
static bool supported_quad(const Key *s, const double *h) {
    double x[4], y[4];
    for (int i = 0; i < 4; i++) {
        double u = s->left + (i == 1 || i == 2 ? s->w : 0) - .5, v = s->top + (i >= 2 ? s->h : 0) - .5;
        if (!project(h, u, v, &x[i], &y[i]) || x[i] < -.5 || y[i] < -.5 || x[i] > s->width - .5 ||
            y[i] > s->height - .5)
            return false;
    }
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) % 4, k = (i + 3) % 4;
        double dx = x[j] - x[i], dy = y[j] - y[i], ax = x[k] - x[i], ay = y[k] - y[i];
        double length = hypot(dx, dy), ratio = length / (i % 2 ? s->h : s->w);
        if (ratio < .65 || ratio > 1.45 || dx * ay - dy * ax < .89 * length * hypot(ax, ay)) return false;
    }
    return true;
}

// Re-score the actual warp without local shifts, including unmatched key marks.
// Otherwise a few well-fitting patches can "verify" their own false hypothesis.
BLOODSHOT_EXPORT uint64_t bloodshot_recovery_verify(uint8_t *mem, uint64_t len, const uint8_t *gray, uint64_t n,
                                                const double *h, uint64_t nh, const double *xy,
                                                uint64_t coords) {
    const Recovery *work = workspace(mem, len);
    if (!work || !gray || !h || !xy || nh != 8 || coords % 2 || coords < 28 || coords > 2 * MARKS) return 0;
    const Key *s = &work->key;
    if (n != (uint64_t)s->width * s->height || s->markCount < 18 || s->markCount > MARKS ||
        !supported_quad(s, h) || !distributed(s, xy, coords / 2))
        return 0;
    int seen = 0;
    double agreement = 0;
    for (int i = 0; i < s->markCount; i++) {
        Footprint f;
        const Mark *m = &s->mark[i];
        if (!footprint(s, h, m, &f, 0)) continue;
        float z = score(gray, s->width, m, &f, 0);
        if (z >= .68) seen++;
        agreement += fmax(0, z);
    }
    return seen * 2 >= s->markCount && agreement >= .58 * s->markCount;
}
