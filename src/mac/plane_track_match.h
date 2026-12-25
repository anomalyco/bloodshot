// Pyramid, seed selection, warped patch extraction, and bounded NCC/subpixel
// matching for plane_track.m. Included strictly by plane_track.m after its
// types and `#pragma clang fp contract(off)` so Linux/Windows `linux/plane.c`
// shares the same pure-C23 unit without extra platform manifest entries.
#ifndef BLOODSHOT_PLANE_TRACK_MATCH_H
#define BLOODSHOT_PLANE_TRACK_MATCH_H

static void pyramid(BsPlaneTrack *s, Picture *p, const uint8_t *img, uint64_t frame) {
    p->id = frame;
    for (int j = 0; j < s->h; j++) {
        const uint8_t *src = img + j * s->w;
        float *dst = p->l[0].v + j * s->w;
        for (int x = 0; x < s->w; x++)
            dst[x] = src[x] - 128.f;
    }
    for (int k = 1; k < LEVELS; k++) {
        Level a = p->l[k - 1], b = p->l[k];
        int w = b.w;
        for (int y = 0; y < a.h; y++) {
            const float *r = a.v + y * a.w;
            float *t = s->line + (y % 5) * w;
            t[0] = r[0];
            int end = (a.w & 1) ? w : w - 1;
            if (!(a.w & 1)) t[w - 1] = r[2 * w - 2];
            for (int x = 1; x < end; x++) {
                int i = 2 * x;
                t[x] = (r[i - 2] + r[i + 2] + 4 * (r[i - 1] + r[i + 1]) + 6 * r[i]) * (1.f / 16);
            }
            if (y < 4 || (y & 1)) continue;
            float *d = b.v + (y / 2 - 1) * w;
            float *l0 = s->line + ((y - 4) % 5) * w, *l1 = s->line + ((y - 3) % 5) * w;
            float *l2 = s->line + ((y - 2) % 5) * w, *l3 = s->line + ((y - 1) % 5) * w;
            for (int x = 0; x < w; x++)
                d[x] = (l0[x] + t[x] + 4 * (l1[x] + l3[x]) + 6 * l2[x]) * (1.f / 16);
        }
        if (b.h >= 2) {
            memcpy(b.v, b.v + w, sizeof(float) * w);
            if (!(a.h & 1)) memcpy(b.v + (b.h - 1) * w, b.v + (b.h - 2) * w, sizeof(float) * w);
        }
    }
}

static inline float bilinear(Level a, double x, double y) {
    int i = (int)x, j = (int)y;
    float rx = (float)(x - i), ry = (float)(y - j);
    const float *t = a.v + j * a.w + i;
    return (t[0] + rx * (t[1] - t[0])) * (1 - ry) + (t[a.w] + rx * (t[a.w + 1] - t[a.w])) * ry;
}

// Smallest eigenvalue of the local gradient covariance.
static double strength(Level a, int x, int y) {
    double xx = 0, xy = 0, yy = 0;
    for (int j = y - 4; j <= y + 4; j++)
        for (int i = x - 4; i <= x + 4; i++) {
            const float *p = a.v + j * a.w + i;
            double dx = p[1] - p[-1], dy = p[a.w] - p[-a.w];
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
        }
    return (xx + yy - hypot(xx - yy, 2 * xy)) / 162;
}

// At most one textured position per seed cell. All support stays in seed coordinates.
static void select_points(BsPlaneTrack *s) {
    double x0 = s->w, y0 = s->h, x1 = 0, y1 = 0;
    for (int i = 0; i < s->nv; i++) {
        x0 = fmin(x0, s->poly[i].x);
        y0 = fmin(y0, s->poly[i].y);
        x1 = fmax(x1, s->poly[i].x);
        y1 = fmax(y1, s->poly[i].y);
    }
    double pitch = clamp(sqrt((x1 - x0) * (y1 - y0) / 300.), 10, 1e5);
    int nx = (int)ceil((x1 - x0) / pitch), ny = (int)ceil((y1 - y0) / pitch);
    while (nx * ny > MAX_POINTS) {
        if (nx > ny)
            nx--;
        else
            ny--;
    }
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++) {
            double top = .35;
            Pt best = {0};
            for (int v = -1; v <= 1; v++)
                for (int u = -1; u <= 1; u++) {
                    Pt p = {x0 + (x1 - x0) * (i + .5 + u * .22) / nx,
                            y0 + (y1 - y0) * (j + .5 + v * .22) / ny};
                    if (!inside(s, p, 12)) continue;
                    double f = strength(s->root.l[1], (int)(p.x * .5), (int)(p.y * .5));
                    if (f > top) {
                        top = f;
                        best = p;
                    }
                }
            if (top > .35) s->points[s->np++] = best;
        }
}

typedef struct {
    float v[K];
    double texture;
} Patch;
typedef struct {
    const Picture *a;
    H back, src;
} View;

static View view(const Picture *p, H h) {
    H b = inv(h);
    return (View){p, b, mul(p->h, b)};
}

// Construct a reference patch on the predicted target lattice. Check the
// inverse footprint, not just its centre, against the original mask.
static bool patch(const BsPlaneTrack *s, View v, int lev, int x, int y, Patch *a) {
    int k = 1 << lev;
    double inv_k = 1. / k;
    Level src = v.a->l[lev];
    double mu = 0, ss = 0, xx = 0, xy = 0, yy = 0;
    for (int j = 0; j < 4; j++) {
        Pt u = {(x - SIDE / 2 + ((j & 1) ? SIDE - 1 : 0)) * k, (y - SIDE / 2 + ((j & 2) ? SIDE - 1 : 0)) * k};
        if (!inside(s, map(v.back, u), 2 * k)) return false;
        Pt p = scale(map(v.src, u), inv_k);
        if (!(p.x >= 2 && p.y >= 2 && p.x < src.w - 3 && p.y < src.h - 3)) return false;
    }
    for (int j = 0; j < SIDE; j++)
        for (int i = 0; i < SIDE; i++) {
            Pt q = map(v.src, (Pt){(x - SIDE / 2 + i) * k, (y - SIDE / 2 + j) * k});
            double px = q.x * inv_k, py = q.y * inv_k;
            if (!(px >= 1 && py >= 1 && px < src.w - 2 && py < src.h - 2)) return false;
            int l = j * SIDE + i;
            float z = bilinear(src, px, py);
            a->v[l] = z;
            mu += z;
            ss += (double)z * z;
            if (i && j) {
                double dx = z - a->v[l - 1], dy = z - a->v[l - SIDE];
                xx += dx * dx;
                xy += dx * dy;
                yy += dy * dy;
            }
        }
    double var = ss - mu * mu / K;
    if (var < .45 * K) return false;
    a->texture = sqrt(fmax(0, (xx + yy - hypot(xx - yy, 2 * xy)) * .5 / var));
    if (a->texture < .045) return false;
    double sf = 1. / sqrt(var);
    mu /= K;
    for (int i = 0; i < K; i++)
        a->v[i] = (float)((a->v[i] - mu) * sf);
    return true;
}

// Zero-mean normalized correlation against the predicted, warped patch.
static inline double ncc(const Patch *a, Level b, int x, int y) {
    float sum = 0, ss = 0, dot = 0;
    for (int j = 0; j < SIDE; j++) {
        const float *t = b.v + (y + j - SIDE / 2) * b.w + x - SIDE / 2;
        for (int i = 0; i < SIDE; i++) {
            float d = t[i];
            sum += d;
            ss += d * d;
            dot += d * a->v[j * SIDE + i];
        }
    }
    double var = ss - (double)sum * sum / K;
    return var < .36 * K ? -2 : clamp(dot / sqrt(var), -1, 1);
}

// Inverse- and forward-gradient average on locally normalized pixels.
// Double-precision displacement is never rounded at a pyramid transition.
static bool subpixel(const Patch *a, Level b, int x, int y, Pt *delta, double *rho) {
    Pt d = {0};
    float t[K];
    for (int it = 0; it < 4; it++) {
        double x0 = x - SIDE / 2 + d.x, y0 = y - SIDE / 2 + d.y;
        double x1 = x + (SIDE - 1 - SIDE / 2) + d.x, y1 = y + (SIDE - 1 - SIDE / 2) + d.y;
        if (!(x0 >= 0 && y0 >= 0 && x1 < b.w - 1 && y1 < b.h - 1)) return false;
        double mu = 0, ss = 0, c = 0;
        for (int j = 0; j < SIDE; j++)
            for (int i = 0; i < SIDE; i++) {
                int l = j * SIDE + i;
                float v = bilinear(b, x + i - SIDE / 2 + d.x, y + j - SIDE / 2 + d.y);
                t[l] = v;
                mu += v;
                ss += (double)v * v;
                c += v * a->v[l];
            }
        double var = ss - mu * mu / K;
        if (!(var >= .36 * K)) return false;
        double scale = 1 / sqrt(var);
        *rho = clamp(c * scale, -1, 1);
        if (*rho < .43) return false;
        if (it == 3) break;
        for (int i = 0; i < K; i++)
            t[i] = (float)((t[i] - mu / K) * scale);
        double xx = 0, xy = 0, yy = 0, g = 0, h = 0;
        for (int j = 1; j < SIDE - 1; j++)
            for (int i = 1; i < SIDE - 1; i++) {
                int k = j * SIDE + i;
                const float *p = a->v + k, *q = t + k;
                double gx = (q[1] - q[-1] + p[1] - p[-1]) * .25;
                double gy = (q[SIDE] - q[-SIDE] + p[SIDE] - p[-SIDE]) * .25;
                double e = *q - *p;
                xx += gx * gx;
                xy += gx * gy;
                yy += gy * gy;
                g += gx * e;
                h += gy * e;
            }
        double det = xx * yy - xy * xy;
        if (!(det >= 1.e-6)) return false;
        Pt step = {(xy * h - yy * g) / det, (xy * g - xx * h) / det};
        if (mag(step) < .00015) break;
        d = add(d, (Pt){step.x * .85, step.y * .85});
        if (!(mag(d) <= 3.8)) return false;
    }
    *delta = d;
    return true;
}

static bool match(const BsPlaneTrack *s, int k, View v, int lev, int r, int x, int y, Pair *pair) {
    Patch a;
    Level b = s->next.l[lev];
    int half = SIDE / 2, hi = SIDE - half;
    if (r < 0 || r > 8192 || b.w < SIDE || b.h < SIDE || (int64_t)x + r < half || (int64_t)x - r > b.w - hi ||
        (int64_t)y + r < half || (int64_t)y - r > b.h - hi)
        return false;
    int i0 = -r > half - x ? -r : half - x, i1 = r < b.w - hi - x ? r : b.w - hi - x;
    int j0 = -r > half - y ? -r : half - y, j1 = r < b.h - hi - y ? r : b.h - hi - y;
    int stride = 1 << lev;
    if (!patch(s, v, lev, x, y, &a)) return false;
    int mx = 0, my = 0;
    double best = -1;
    for (int j = j0; j <= j1; j++)
        for (int i = i0; i <= i1; i++) {
            double value = ncc(&a, b, x + i, y + j);
            if (value > best) {
                best = value;
                mx = i;
                my = j;
            }
        }
    if (best < (r > 5 ? .65 : r > 2 ? .56 : .48)) return false;
    Pt shift;
    double rho;
    if (!subpixel(&a, b, x + mx, y + my, &shift, &rho) || rho < (r > 5 ? .74 : r > 2 ? .66 : .60))
        return false;
    double w = clamp((rho - .47) * 2.5, .05, 1) * clamp(a.texture * 4, .12, 1);
    *pair = (Pair){.p = {(x - .5) * stride, (y - .5) * stride},
                   .v = {(mx + shift.x) * stride, (my + shift.y) * stride},
                   .rho = rho,
                   .weight = w,
                   .index = k,
                   .root = v.a == &s->root};
    return true;
}

#endif
