// Shape a line once. Its carets and its positioned, fallback-resolved glyph outlines come from
// the same CTLine. Only plain cluster-local triangles cross the ABI; drawing needs no host calls.
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#include "text_metrics_internal.h"
#include "err_shared.h"
#include <math.h>
#include <stdlib.h>

#pragma GCC visibility push(hidden)

// TextInkTri and ui.TRI_SHARP_*: internal edges use Metal's top-left rule so adjacent
// triangles never blend a translucent fill twice. Exposed edges retain analytical AA.
typedef struct {
    float ax, ay, bx, by, cx, cy;
    uint32_t cluster, flags;
} InkTri;
enum { SHARP_AB = 8, SHARP_BC = 16, SHARP_CA = 32 };
enum { MAX_EDGES = 4096 };
typedef struct { CGPoint lo, hi; } Edge;
typedef struct { double top, bottom; } Crossing;
typedef struct {
    CGPoint first, last;
    size_t count;
    Edge edges[MAX_EDGES];
    double levels[MAX_EDGES * 2];
    Crossing cuts[MAX_EDGES];
} Outline;

static void add_edge(void *ctx, const CGPathElement *e) {
    Outline *p = ctx;
    if (p->count > MAX_EDGES) return;
    if (e->type == kCGPathElementMoveToPoint) { p->first = p->last = e->points[0]; return; }
    CGPoint a = p->last;
    CGPoint b = e->type == kCGPathElementCloseSubpath ? p->first : e->points[0];
    p->last = b;
    if (CGPointEqualToPoint(a, b)) return;
    if (p->count == MAX_EDGES) { p->count++; return; }
    size_t i = p->count++;
    p->edges[i] = a.y < b.y ? (Edge){a, b} : (Edge){b, a};
    p->levels[2*i] = a.y;
    p->levels[2*i+1] = b.y;
}

static int compare_y(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int compare_cut(const void *a, const void *b) {
    const Crossing *l = a, *r = b;
    double x = l->top + l->bottom, y = r->top + r->bottom;
    return (x > y) - (x < y);
}

static double edge_x(Edge e, double y) {
    if (y == e.lo.y) return e.lo.x;
    if (y == e.hi.y) return e.hi.x;
    return e.lo.x + (e.hi.x - e.lo.x) * ((y - e.lo.y) / (e.hi.y - e.lo.y));
}

static bool exposed(const Outline *p, double y, double x0, double x1) {
    for (size_t i = 0; i < p->count; i++) {
        Edge e = p->edges[i];
        if (e.lo.y == y && e.hi.y == y && fmin(e.lo.x, e.hi.x) <= x0 && fmax(e.lo.x, e.hi.x) >= x1) return true;
    }
    return false;
}

// Normalize the nonzero glyph path before pairing intersections. Between successive vertex
// heights no edges cross, so spans are trapezoids, including those either side of a counter.
static bool fill_outline(Outline *p, InkTri *out, uint64_t cap, uint64_t *used, uint32_t cluster) {
    if (p->count > MAX_EDGES) return false;
    qsort(p->levels, p->count * 2, sizeof(double), compare_y);
    for (size_t j = 1; j < p->count * 2; j++) {
        double top = p->levels[j-1], bottom = p->levels[j];
        if ((float)bottom == (float)top) continue;
        size_t n = 0;
        for (size_t k = 0; k < p->count; k++) {
            Edge e = p->edges[k];
            if (e.lo.y <= top && e.hi.y >= bottom)
                p->cuts[n++] = (Crossing){edge_x(e, top), edge_x(e, bottom)};
        }
        if (n % 2 != 0) return false;
        qsort(p->cuts, n, sizeof(Crossing), compare_cut);
        for (size_t k = 0; k < n; k += 2) {
            Crossing left = p->cuts[k], right = p->cuts[k+1];
            bool upper = (float)right.top > (float)left.top;
            bool lower = (float)right.bottom > (float)left.bottom;
            if (*used + upper + lower > cap) return false;
            if (upper) {
                uint32_t flags = (lower ? SHARP_CA : 0) | (exposed(p, top, left.top, right.top) ? 0 : SHARP_AB);
                out[(*used)++] = (InkTri){left.top, top, right.top, top, right.bottom, bottom, cluster, flags};
            }
            if (lower) {
                uint32_t flags = (upper ? SHARP_AB : 0) | (exposed(p, bottom, left.bottom, right.bottom) ? 0 : SHARP_BC);
                out[(*used)++] = (InkTri){left.top, top, right.bottom, bottom, left.bottom, bottom, cluster, flags};
            }
        }
    }
    return true;
}

// Triangulate the normalized contours themselves. Splitting an entire glyph at every
// vertex height wastes most of Stage's budget on slivers, especially around counters.
// Each directed boundary retains its AA bit; both halves of a bridge or a diagonal are
// sharp. The only new boundary vertex is where a counter joins its enclosing contour.
typedef struct {
    CGPoint pt;
    uint32_t prev, next;
    bool sharp;
    double score;
} Corner;
typedef struct {
    uint32_t left;
    double area;
} Contour;
typedef struct {
    uint32_t count, start, rings;
    // Each ring has >= 3 corners and needs at most 3 extra corners to bridge it.
    Corner v[MAX_EDGES * 2];
    Contour contours[MAX_EDGES / 3];
} Polygon;

static double turn(CGPoint a, CGPoint b, CGPoint c) {
    return (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x);
}

static void finish_contour(Polygon *p) {
    uint32_t first = p->start;
    if (first == p->count || p->count > MAX_EDGES) return;
    Corner *v = p->v;
    if (CGPointEqualToPoint(v[first].pt, v[p->count-1].pt)) p->count--;
    if (p->count - first < 3) { p->count = first; return; }
    double area = 0;
    uint32_t left = first;
    for (uint32_t i = first; i < p->count; i++) {
        uint32_t j = i+1 == p->count ? first : i+1;
        v[i].next = j;
        v[j].prev = i;
        area += turn(v[first].pt, v[i].pt, v[j].pt);
        if (v[i].pt.x < v[left].pt.x) left = i;
    }
    if (!area) { p->count = first; return; }
    p->contours[p->rings++] = (Contour){left, area};
    p->start = p->count;
}

static void add_corner(void *ctx, const CGPathElement *e) {
    Polygon *p = ctx;
    if (p->count > MAX_EDGES) return;
    if (e->type == kCGPathElementCloseSubpath) { finish_contour(p); return; }
    if (e->type == kCGPathElementMoveToPoint) finish_contour(p);
    CGPoint a = e->points[0];
    if (p->count > p->start && CGPointEqualToPoint(a, p->v[p->count-1].pt)) return;
    if (p->count == MAX_EDGES) { p->count++; return; }
    p->v[p->count++] = (Corner){.pt = a};
}

static int contour_order(void *ctx, const void *a, const void *b) {
    const Corner *v = ctx;
    uint32_t i = ((const Contour *)a)->left, j = ((const Contour *)b)->left;
    double x = v[i].pt.x, y = v[j].pt.x;
    return x < y ? -1 : x > y ? 1 : (i > j) - (i < j);
}

// Join holes from left to right. The nearest boundary hit by a left ray already belongs
// to an exterior ring; it can be a previous counter in an 8 or a B. A slight shear keeps
// the ray off horizontal stems without perturbing any point of the glyph itself.
static bool join_counter(Polygon *p, uint32_t hole) {
    Corner *v = p->v;
    CGPoint h = v[hole].pt, cut = {-INFINITY, 0};
    uint32_t hit = 0;
    for (uint32_t i = 0; i < p->count; i++) {
        if (v[i].sharp) continue;
        CGPoint a = v[i].pt, b = v[v[i].next].pt;
        if (a.x >= h.x && b.x >= h.x) continue;
        double ay = a.y-h.y + (a.x-h.x)*0.01357, by = b.y-h.y + (b.x-h.x)*0.01357;
        if ((ay > 0) == (by > 0)) continue;
        double t = ay / (ay - by);
        double x = a.x + t*(b.x-a.x);
        if (x < h.x && x > cut.x) { hit = i; cut = CGPointMake(x, a.y + t*(b.y-a.y)); }
    }
    if (!isfinite(cut.x) || p->count+3 > MAX_EDGES*2) return false;
    uint32_t end = v[hit].next;
    if (CGPointEqualToPoint(cut, v[end].pt)) hit = end;
    else if (!CGPointEqualToPoint(cut, v[hit].pt)) {
        uint32_t split = p->count++;
        v[split] = (Corner){.pt = cut, .prev = hit, .next = end};
        v[hit].next = v[end].prev = split;
        hit = split;
    }
    uint32_t back = p->count++, resume = p->count++;
    v[back] = (Corner){.pt = h, .prev = v[hole].prev, .next = resume, .sharp = true};
    v[resume] = (Corner){.pt = v[hit].pt, .prev = back, .next = v[hit].next};
    v[v[hole].prev].next = back;
    v[v[hit].next].prev = resume;
    v[hit].next = hole;
    v[hit].sharp = true;
    v[hole].prev = hit;
    return true;
}

static double distance_sq(CGPoint a, CGPoint b) {
    return (a.x-b.x)*(a.x-b.x) + (a.y-b.y)*(a.y-b.y);
}

// Only reflex corners can block a convex ear. Prefer well-proportioned triangles:
// long fans over convex arcs have terrible overdraw in the bounding-quad shader.
static double ear_score(const Corner *v, uint32_t i) {
    uint32_t l = v[i].prev, r = v[i].next;
    CGPoint a = v[l].pt, b = v[i].pt, c = v[r].pt;
    double area = turn(a, b, c);
    if (area <= 0) return 0;
    for (uint32_t k = v[r].next; k != l; k = v[k].next) {
        CGPoint t = v[k].pt;
        if (turn(c, a, t) < 0 || turn(a, b, t) < 0 || turn(b, c, t) < 0) continue;
        if (CGPointEqualToPoint(t, a) || CGPointEqualToPoint(t, b) || CGPointEqualToPoint(t, c)) continue;
        if (turn(v[v[k].prev].pt, t, v[v[k].next].pt) <= 0) return 0;
    }
    return area / (distance_sq(a,b) + distance_sq(b,c) + distance_sq(c,a));
}

static bool triangulate_ring(Corner *v, uint32_t head, InkTri *out, uint64_t cap, uint64_t *used, uint32_t cluster) {
    uint32_t n = 0, i = head;
    do {
        n++;
        i = v[i].next;
    } while (i != head);
    if (n < 3 || n - 2 > cap - *used) return false;
    do {
        v[i].score = ear_score(v, i);
        i = v[i].next;
    } while (i != head);
    for (; n >= 3; n--) {
        uint32_t best = head;
        for (i = v[head].next; i != head; i = v[i].next) {
            if (v[i].score > v[best].score) best = i;
        }
        if (v[best].score <= 0) return false;
        uint32_t l = v[best].prev, r = v[best].next;
        CGPoint a = v[l].pt, b = v[best].pt, c = v[r].pt;
        uint32_t flags = (v[l].sharp ? SHARP_AB : 0) | (v[best].sharp ? SHARP_BC : 0)
                       | (n > 3 || v[r].sharp ? SHARP_CA : 0);
        out[(*used)++] = (InkTri){a.x,a.y,b.x,b.y,c.x,c.y,cluster,flags};
        if (n == 3) break;
        v[l].next = r;
        v[r].prev = l;
        v[l].sharp = true;
        v[l].score = ear_score(v, l);
        v[r].score = ear_score(v, r);
        head = r;
    }
    return true;
}

static bool compact_mesh(CGPathRef flat, Polygon *p, InkTri *out, uint64_t cap, uint64_t *used, uint32_t cluster) {
    p->start = p->count = p->rings = 0;
    CGPathApply(flat, p, add_corner);
    finish_contour(p);
    if (p->count > MAX_EDGES || !p->rings) return false;
    double largest = 0;
    for (uint32_t k = 0; k < p->rings; k++) {
        if (fabs(p->contours[k].area) > fabs(largest)) largest = p->contours[k].area;
    }
    if (largest < 0) {
        for (uint32_t i = 0; i < p->count; i++) {
            uint32_t next = p->v[i].next;
            p->v[i].next = p->v[i].prev;
            p->v[i].prev = next;
        }
        for (uint32_t k = 0; k < p->rings; k++)
            p->contours[k].area *= -1;
    }
    qsort_r(p->contours, p->rings, sizeof(Contour), p->v, contour_order);
    for (uint32_t k = 0; k < p->rings; k++) {
        Contour c = p->contours[k];
        if (c.area < 0 && !join_counter(p, c.left)) return false;
    }
    for (uint32_t k = 0; k < p->rings; k++) {
        Contour c = p->contours[k];
        if (c.area > 0 && !triangulate_ring(p->v, c.left, out, cap, used, cluster)) return false;
    }
    return true;
}

typedef union {
    Polygon polygon;
    Outline bands;
} MeshScratch;

static uint32_t owner(const uint32_t *bounds, uint64_t count, CFIndex index) {
    uint32_t lo = 0, hi = (uint32_t)count - 1;
    while (lo + 1 < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (bounds[mid] <= index) lo = mid; else hi = mid;
    }
    return lo;
}

// At a change of direction the same UTF-16 boundary has two carets. Use a pair per cluster:
// the exit of the preceding run and the entry of the following run may be a word apart.
static bool line_edges(CTLineRef line, const uint32_t *bounds, uint64_t count, float *edges) {
    for (uint64_t i = 0; i < count; i++) {
        float x = (float)CTLineGetOffsetForStringIndex(line, bounds[i], NULL);
        if (!isfinite(x)) return false;
        if (i) edges[2*i-1] = x;
        if (i+1 < count) edges[2*i] = x;
    }
    CFArrayRef runs = CTLineGetGlyphRuns(line);
    if (CFArrayGetCount(runs) < 2) return true;
    for (CFIndex r = 0; r < CFArrayGetCount(runs); r++) {
        CTRunRef run = CFArrayGetValueAtIndex(runs, r);
        CFRange range = CTRunGetStringRange(run);
        if (range.length < 1 || !CTRunGetGlyphCount(run)) continue;
        CFIndex end = range.location + range.length;
        uint32_t a = owner(bounds, count, range.location);
        uint32_t b = owner(bounds, count, end - 1);
        CGPoint origin;
        CTRunGetPositions(run, CFRangeMake(0, 1), &origin);
        double right = origin.x + CTRunGetTypographicBounds(run, CFRangeMake(0, 0), NULL, NULL, NULL);
        if (!isfinite(origin.x) || !isfinite(right)) return false;
        bool rtl = (CTRunGetStatus(run) & kCTRunStatusRightToLeft) != 0;
        if (bounds[a] == range.location) edges[2*a] = rtl ? right : origin.x;
        if (bounds[b+1] == end) edges[2*b+1] = rtl ? origin.x : right;
    }
    return true;
}

// The source index of the shaped glyph owns it, even when several graphemes made one
// ligature. Keep each glyph's original run position relative to its owner's left caret.
static uint64_t line_mesh(CTLineRef line, const uint32_t *bounds, uint64_t count, const float *edges,
                          InkTri *out, uint64_t cap, MeshScratch *p) {
    uint64_t used = 0;
    CFArrayRef runs = CTLineGetGlyphRuns(line);
    for (CFIndex r = 0; r < CFArrayGetCount(runs); r++) {
        CTRunRef run = CFArrayGetValueAtIndex(runs, r);
        CTFontRef font = CFDictionaryGetValue(CTRunGetAttributes(run), kCTFontAttributeName);
        if (!font) return 0;
        for (CFIndex i = 0; i < CTRunGetGlyphCount(run); i++) {
            CFRange one = CFRangeMake(i, 1);
            CGGlyph glyph;
            CGPoint pos;
            CFIndex index;
            CTRunGetGlyphs(run, one, &glyph);
            CTRunGetPositions(run, one, &pos);
            CTRunGetStringIndices(run, one, &index);
            if (index < 0 || index >= bounds[count-1] || !isfinite(pos.x) || !isfinite(pos.y)) return 0;
            uint32_t c = owner(bounds, count, index);
            CGFloat x = pos.x - fmin(edges[2*c], edges[2*c+1]);
            CGAffineTransform local = CGAffineTransformMake(1, 0, 0, -1, x, -pos.y);
            CGPathRef path = CTFontCreatePathForGlyph(font, glyph, &local);
            if (!path || CGPathIsEmpty(path)) {
                if (path) CGPathRelease(path);
                CGRect ink = CTFontGetBoundingRectsForGlyphs(font, kCTFontOrientationHorizontal, &glyph, NULL, 1);
                if (!CGRectIsEmpty(ink)) return UINT64_MAX; // Bitmap glyph, not a space.
                continue;
            }
            CGPathRef normalized = CGPathCreateCopyByNormalizing(path, false);
            CGPathRelease(path);
            if (!normalized) return UINT64_MAX;
            // Preserve the old 0.12 pt ceiling and keep 4x display type close to a
            // quarter pixel. Never coarsen curves in response to a nearly-full buffer.
            CGFloat tolerance = fmax(0.06, fmin(0.12, CTFontGetSize(font) / 1120.0));
            CGPathRef flat = CGPathCreateCopyByFlattening(normalized, tolerance);
            CGPathRelease(normalized);
            if (!flat) return UINT64_MAX;
            uint64_t start = used;
            bool ok = compact_mesh(flat, &p->polygon, out, cap, &used, c);
            if (!ok) {
                // A weakly simple path can touch itself. Rewind this glyph only and
                // preserve the previous even-odd sweep for degenerate contours.
                used = start;
                p->bands.count = 0;
                CGPathApply(flat, &p->bands, add_edge);
                ok = fill_outline(&p->bands, out, cap, &used, c);
            }
            CGPathRelease(flat);
            if (!ok) return cap + 2;
        }
    }
    return used + 1;
}

// 0: invalid shape; 1 + triangle count: complete; cap + 2: would exceed Stage's budget;
// UINT64_MAX: no vector outline. In the latter two cases the carets are still usable.
BLOODSHOT_EXPORT uint64_t bloodshot_text_anim_line(
    const uint8_t *bytes, uint64_t len, float pt, uint32_t face, const uint32_t *bounds, uint64_t count,
    float *edges, uint64_t edge_cap, InkTri *out, uint64_t cap
) {
    if (!bytes || !len || len > 1048576 || !(pt >= 6 && pt <= 4096) || face >= BS_FACE_SLOTS ||
        !bounds || count < 2 || count > len + 1 || bounds[0] || !edges || edge_cap < 2*(count-1) || (!out && cap)) return 0;
    @autoreleasepool {
        CFStringRef str = CFStringCreateWithBytes(NULL, bytes, (CFIndex)len, kCFStringEncodingUTF8, false);
        if (!str) return 0;
        bool valid = bounds[count-1] == CFStringGetLength(str);
        for (uint64_t i = 1; i < count; i++)
            valid &= bounds[i] > bounds[i-1];
        CTFontRef font = NULL;
        if (valid) {
            pthread_mutex_lock(&g_tm_mu);
            if (face < BS_FACE_USER || g_user_faces[face]) {
                font = bs_tm_get_font_locked(size_milli_bucket_c(pt), (uint8_t)face);
                if (font) CFRetain(font);
            }
            pthread_mutex_unlock(&g_tm_mu);
        }
        CTLineRef line = font ? bs_line_of_string(font, str) : NULL;
        if (font) CFRelease(font);
        CFRelease(str);
        if (!line) return 0;
        if (!line_edges(line, bounds, count, edges)) { CFRelease(line); return 0; }
        MeshScratch *p = malloc(sizeof(MeshScratch));
        uint64_t result = p ? line_mesh(line, bounds, count, edges, out, cap, p) : 0;
        free(p);
        CFRelease(line);
        return result;
    }
}
