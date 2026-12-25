// Pure geometry shared by the Metal and Linux bank validators. Coordinates
// are tracking pixels; shared 1/256px snapping and the outer homography
// must agree before the platform rasterizer sees any material vertices.
#pragma once
#include <math.h>

// All offsets must be exact integer floats, including the final record.
enum { MAX_AXIS = 17, MAX_POINTS = MAX_AXIS * MAX_AXIS, MAX_WORDS = 1 << 24 };
typedef struct { double x, y; } Pt;
typedef struct { float x, y, q; } Vertex;

static Pt sub(Pt a, Pt b) { return (Pt){a.x - b.x, a.y - b.y}; }
static double dot(Pt a, Pt b) { return a.x * b.x + a.y * b.y; }
static double cross(Pt a, Pt b) { return a.x * b.y - a.y * b.x; }
static double orient(Pt a, Pt b, Pt c) { return cross(sub(b, a), sub(c, a)); }

static bool triangle(Pt a, Pt b, Pt c) {
    Pt u = sub(b, a), v = sub(c, a), w = sub(c, b);
    double area = cross(u, v);
    // Keep the shortest altitude at least 1/32 pixel, even after raster snapping.
    return area > 0 && area * area * 1024 >= fmax(dot(u, u), fmax(dot(v, v), dot(w, w)));
}

static bool intersects(Pt a, Pt b, Pt c, Pt d) {
    if (fmax(a.x,b.x) < fmin(c.x,d.x) || fmax(c.x,d.x) < fmin(a.x,b.x) ||
        fmax(a.y,b.y) < fmin(c.y,d.y) || fmax(c.y,d.y) < fmin(a.y,b.y)) return false;
    return orient(a,b,c) * orient(a,b,d) <= 0 && orient(c,d,a) * orient(c,d,b) <= 0;
}

// For a triangulated disk with positive faces, a simple perimeter gives winding
// one inside and zero outside. Checking just local folds would allow double covers.
static bool embedded(const Pt *p, int cols, int rows) {
    for (int y = 0; y < rows - 1; ++y) {
        for (int x = 0; x < cols - 1; ++x) {
            const Pt *v = p + y * cols + x;
            if (!triangle(v[0], v[1], v[cols+1]) || !triangle(v[0], v[cols+1], v[cols])) return false;
        }
    }
    Pt edge[4 * (MAX_AXIS - 1)];
    int n = 0;
    for (int i = 0; i < cols - 1; ++i)
        edge[n++] = p[i];
    for (int i = 0; i < rows - 1; ++i)
        edge[n++] = p[(i+1)*cols-1];
    for (int i = cols - 1; i > 0; --i)
        edge[n++] = p[(rows-1)*cols+i];
    for (int i = rows - 1; i > 0; --i)
        edge[n++] = p[i*cols];
    for (int i = 0; i < n; ++i) {
        Pt a = edge[i], b = edge[(i+1)%n], c = edge[(i+2)%n];
        if (orient(a,b,c) == 0 && dot(sub(b,a), sub(c,b)) < 0) return false;
        for (int j = i + 2; j < n; ++j) {
            if (i == 0 && j == n-1) continue;
            if (intersects(a, b, edge[j], edge[(j+1)%n])) return false;
        }
    }
    return true;
}

// Validate every stored key and the actual shutter pose. Interpolation can fold
// even when both keys are valid. Only the coefficient of the outer plane's
// denominator follows the material vertex; its screen position keeps the bend.
static bool pose(const float *first, const float *second, double t, Vertex *out, bool folded) {
    if (!first || !second || !(t >= 0 && t <= 1)) return false;
    if (!(first[0] >= 2 && first[0] <= MAX_AXIS && first[1] >= 2 && first[1] <= MAX_AXIS) ||
        first[0] != floorf(first[0]) || first[1] != floorf(first[1]) ||
        second[0] != first[0] || second[1] != first[1]) return false;
    const int cols = (int)first[0], rows = (int)first[1];
    Pt p[MAX_POINTS], snapped[MAX_POINTS];
    for (int k = 0; k < cols * rows; ++k) {
        const float *a = first + 2 + 2*k, *b = second + 2 + 2*k;
        double x = (1-t) * a[0] + t * b[0], y = (1-t) * a[1] + t * b[1];
        if (!(fabs(x) <= 1048576 && fabs(y) <= 1048576)) return false;
        p[k] = (Pt){x, y};
        snapped[k] = (Pt){round(x * 256) / 256, round(y * 256) / 256};
    }
    if (folded) {
        // Explicit projected XYZ. Unlike a relief map, Z belongs to the
        // material vertex even when another part of the sheet hides it.
        const unsigned base = 2 + 2*cols*rows;
        double low = 1, high = 0;
        for (int k = 0; k < cols*rows; ++k) {
            double z = (1-t)*first[base+k] + t*second[base+k];
            if (!(z >= 0 && z <= 1)) return false;
            low = fmin(low, z);
            high = fmax(high, z);
            if (out) out[k] = (Vertex){snapped[k].x + .5, snapped[k].y + .5, (float)z};
        }
        // Exact ties between valid observations use the later triangle
        // in index order, including when two layers exchange front/back.
        return high > low || (t > 0 && t < 1) || embedded(snapped, cols, rows);
    }
    if (!embedded(p, cols, rows) || !embedded(snapped, cols, rows)) return false;

    Pt tl = p[0], tr = p[cols-1], bl = p[(rows-1)*cols], br = p[rows*cols-1];
    Pt dx = sub(tr, br), dy = sub(bl, br), r = sub(sub(tl, tr), sub(bl, br));
    double det = cross(dx, dy);
    if (det >= 0) return false;
    double a = cross(r, dy) / det, b = cross(dx, r) / det;
    double low = 1 + fmin(0, a) + fmin(0, b), high = 1 + fmax(0, a) + fmax(0, b);
    if (!(low > 0 && high <= 1024 * low)) return false;
    if (!out) return true;

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            int k = y * cols + x;
            double q = 1 / (1 + a * x / (cols-1) + b * y / (rows-1));
            out[k] = (Vertex){snapped[k].x + 0.5, snapped[k].y + 0.5, q};
        }
    }
    return true;
}
