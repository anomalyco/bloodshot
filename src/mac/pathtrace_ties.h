// Coplanar triangle tie detection for Scene3D meshes and instances.
// Included once from pathtrace_blas_mac.m (matching pathtrace_strips.h).
#pragma once

static inline simd_float3 mvtx(const float *v, uint32_t idx) {
    return simd_make_float3(v[idx*8], v[idx*8+1], v[idx*8+2]);
}

typedef struct {
    simd_float3 n;
    simd_float3 bmin, bmax;
    float d;
    uint32_t i0, i1, i2;
} BsTriPlane;

static inline simd_double2 tie_proj(simd_float3 p, int u, int w) {
    return simd_make_double2((double)p[u], (double)p[w]);
}

static inline double tie_cross2(simd_double2 p, simd_double2 q, simd_double2 r) {
    return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
}

static inline double tie_extent(const simd_double2 t[3], double *max_coord) {
    double minx = fmin(t[0].x, fmin(t[1].x, t[2].x));
    double maxx = fmax(t[0].x, fmax(t[1].x, t[2].x));
    double miny = fmin(t[0].y, fmin(t[1].y, t[2].y));
    double maxy = fmax(t[0].y, fmax(t[1].y, t[2].y));
    double c = fmax(fmax(fabs(minx), fabs(maxx)), fmax(fabs(miny), fabs(maxy)));
    if (c > *max_coord) *max_coord = c;
    return fmax(maxx - minx, maxy - miny);
}

// True when all vertices of b lie on or outside at least one directed edge of
// CCW triangle a (within scale-relative epsilon), so their interiors are disjoint.
static inline bool tie_edge_separates(const simd_double2 a[3], const simd_double2 b[3],
                                      double tol, double area_cap) {
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3;
        const double ex = a[j].x - a[i].x;
        const double ey = a[j].y - a[i].y;
        const double elen = sqrt(ex * ex + ey * ey);
        const double eps = fmin(tol * elen, area_cap);
        if (tie_cross2(a[i], a[j], b[0]) <= eps &&
            tie_cross2(a[i], a[j], b[1]) <= eps &&
            tie_cross2(a[i], a[j], b[2]) <= eps) {
            return true;
        }
    }
    return false;
}

static bool tris_coplanar_tie(const float *v, const BsTriPlane *ta, const BsTriPlane *tb) {
    float s = simd_dot(ta->n, tb->n);
    if (fabsf(s) < 0.99999f) return false;
    float diff = (s < 0.0f) ? (ta->d + tb->d) : (ta->d - tb->d);
    if (fabsf(diff) > 1e-5f) return false;
    simd_float3 amin = ta->bmin, amax = ta->bmax, bmin = tb->bmin, bmax = tb->bmax;
    if (amax.x < bmin.x - 1e-5f || bmax.x < amin.x - 1e-5f ||
        amax.y < bmin.y - 1e-5f || bmax.y < amin.y - 1e-5f ||
        amax.z < bmin.z - 1e-5f || bmax.z < amin.z - 1e-5f) return false;

    // Drop the dominant axis of ta->n (|n_dom| >= 1/sqrt(3)) for a well-conditioned
    // 2D projection, then normalize both triangles to CCW so back-to-back (s < 0)
    // coplanar faces cannot invert the separating-axis half-planes.
    const float ax = fabsf(ta->n.x), ay = fabsf(ta->n.y), az = fabsf(ta->n.z);
    int u = 0, w = 1;
    if (ax >= ay && ax >= az) { u = 1; w = 2; }
    else if (ay >= az) { u = 0; w = 2; }

    simd_double2 a[3] = {
        tie_proj(mvtx(v, ta->i0), u, w),
        tie_proj(mvtx(v, ta->i1), u, w),
        tie_proj(mvtx(v, ta->i2), u, w),
    };
    simd_double2 b[3] = {
        tie_proj(mvtx(v, tb->i0), u, w),
        tie_proj(mvtx(v, tb->i1), u, w),
        tie_proj(mvtx(v, tb->i2), u, w),
    };
    double areaA = tie_cross2(a[0], a[1], a[2]);
    double areaB = tie_cross2(b[0], b[1], b[2]);
    if (areaA < 0.0) {
        simd_double2 t = a[1];
        a[1] = a[2];
        a[2] = t;
        areaA = -areaA;
    }
    if (areaB < 0.0) {
        simd_double2 t = b[1];
        b[1] = b[2];
        b[2] = t;
        areaB = -areaB;
    }
    if (!(areaA > 0.0) || !(areaB > 0.0)) return false;

    // Tolerance-based double SAT: scale-relative epsilon keeps edge/vertex-touching
    // pairs (fans, rings, adjacent quads) false without dropping mm-scale overlaps
    // or slivers, capped at 1e-4 m so >100 m triangles keep sub-mm overlap checks.
    double max_coord = 0.0;
    const double extA = tie_extent(a, &max_coord);
    const double extB = tie_extent(b, &max_coord);
    const double tol = fmin(1e-6 * fmin(extA, extB), 1e-4) + 1e-12 * max_coord;
    const double area_cap = 1e-3 * fmin(areaA, areaB);
    return !tie_edge_separates(a, b, tol, area_cap) &&
           !tie_edge_separates(b, a, tol, area_cap);
}

static BsMeshMeta tie_mesh_meta(const float *v, NSUInteger n, const uint32_t *idx, NSUInteger count, bool pair) {
    BsMeshMeta m = { .bmin = simd_make_float3(INFINITY), .bmax = simd_make_float3(-INFINITY) };
    NSUInteger verts = pair ? n * 2 : n;
    for (NSUInteger j = 0; j < verts; ++j) {
        simd_float3 p = mvtx(v, (uint32_t)j);
        m.bmin = simd_min(m.bmin, p);
        m.bmax = simd_max(m.bmax, p);
    }
    NSUInteger tris = count / 3;
    bool havePlane = false;
    for (NSUInteger t = 0; t < tris; ++t) {
        simd_float3 p0 = mvtx(v, idx[t*3]), p1 = mvtx(v, idx[t*3+1]), p2 = mvtx(v, idx[t*3+2]);
        simd_float3 fn = simd_cross(p1-p0, p2-p0);
        float len = simd_length(fn);
        if (len > 1e-12f) {
            m.normal = fn / len;
            m.offset = simd_dot(m.normal, p0);
            havePlane = true;
            break;
        }
    }
    // Worst triangle aspect ratio L / h = longest_edge^2 / (2 * area) across
    // all poses; 1.0 marks a scanned mesh with no non-degenerate triangles,
    // while 0.0 (zero-initialized BsMeshMeta) means unscanned.
    double maxAspect = 1.0;
    const NSUInteger poses = pair ? 2u : 1u;
    for (NSUInteger pose = 0; pose < poses; ++pose) {
        const float *pv = v + pose * n * 8u;
        for (NSUInteger t = 0; t < tris; ++t) {
            simd_float3 p0 = mvtx(pv, idx[t*3]), p1 = mvtx(pv, idx[t*3+1]), p2 = mvtx(pv, idx[t*3+2]);
            simd_double3 e0 = simd_make_double3((double)p1.x - p0.x, (double)p1.y - p0.y, (double)p1.z - p0.z);
            simd_double3 e1 = simd_make_double3((double)p2.x - p0.x, (double)p2.y - p0.y, (double)p2.z - p0.z);
            simd_double3 e2 = simd_make_double3((double)p2.x - p1.x, (double)p2.y - p1.y, (double)p2.z - p1.z);
            double l2 = fmax(simd_length_squared(e0), fmax(simd_length_squared(e1), simd_length_squared(e2)));
            if (!(l2 > 0.0)) continue;
            double area2 = simd_length(simd_cross(e0, e1));
            if (!(area2 > 0.0)) continue;
            double asp = l2 / area2;
            if (asp > maxAspect) maxAspect = asp;
        }
    }
    m.maxTriAspect = isfinite(maxAspect) ? (float)fmin(maxAspect, 1.0e30) : INFINITY;
    if (havePlane && !pair) {
        bool flat = true;
        for (NSUInteger j = 0; j < n; ++j) {
            if (fabsf(simd_dot(m.normal, mvtx(v, (uint32_t)j)) - m.offset) > 1e-4f) { flat = false; break; }
        }
        m.isFlat = flat;
    }
    if (tris >= 2 && tris <= 256) {
        BsTriPlane planes[256];
        float absd[256];
        uint16_t order[256];
        NSUInteger np = 0;
        for (NSUInteger t = 0; t < tris; ++t) {
            uint32_t i0 = idx[t*3], i1 = idx[t*3+1], i2 = idx[t*3+2];
            simd_float3 p0 = mvtx(v, i0), p1 = mvtx(v, i1), p2 = mvtx(v, i2);
            simd_float3 fn = simd_cross(p1-p0, p2-p0);
            float len = simd_length(fn);
            if (len < 1e-12f) continue;
            simd_float3 un = fn / len;
            float d = simd_dot(un, p0);
            planes[np] = (BsTriPlane){
                .n = un,
                .bmin = simd_min(p0, simd_min(p1, p2)),
                .bmax = simd_max(p0, simd_max(p1, p2)),
                .d = d, .i0 = i0, .i1 = i1, .i2 = i2,
            };
            float ad = fabsf(d);
            absd[np] = ad;
            NSUInteger pos = np;
            while (pos > 0 && absd[order[pos - 1]] > ad) { order[pos] = order[pos - 1]; --pos; }
            order[pos] = (uint16_t)np++;
        }
        // Sort by |d| (invariant to normal flip): ||da| - |db|| <= |da +/- db|.
        for (NSUInteger a = 0; a < np && !m.selfTies; ++a) {
            uint16_t ia = order[a];
            float limit = absd[ia] + 1.5e-5f;
            for (NSUInteger b = a + 1; b < np; ++b) {
                uint16_t ib = order[b];
                if (absd[ib] > limit) break;
                if (tris_coplanar_tie(v, &planes[ia], &planes[ib])) { m.selfTies = true; break; }
            }
        }
    }
    return m;
}

static void world_aabb(const BsObject *o, BsMeshMeta m, simd_float3 *wmin, simd_float3 *wmax) {
    simd_float3 c = 0.5f * (m.bmin + m.bmax);
    simd_float3 e = 0.5f * (m.bmax - m.bmin);
    simd_float3 wc = o->x.xyz*c.x + o->y.xyz*c.y + o->z.xyz*c.z + o->origin.xyz;
    simd_float3 we = simd_abs(o->x.xyz)*e.x + simd_abs(o->y.xyz)*e.y + simd_abs(o->z.xyz)*e.z;
    *wmin = wc - we;
    *wmax = wc + we;
}

// Preserve the finish.w < -4 skip (CRYO..PLUME, including OPTICAL_SHELL = -6)
// and skip every mask == 0 field/emitter record shared with pathtrace_mac.m.
static inline bool tie_ignored(const BsObject *o) {
    return o->finish.w < -4.0f || bs_trace_is_field(o->finish.w, o->lamp.w);
}

static bool tie_has_ties(const BsMeshMeta *meta, NSUInteger meshCount, const BsObject *objects, NSUInteger count) {
    if (!meta || !meshCount) return false;
    for (NSUInteger k = 0; k < count; ++k) {
        if (tie_ignored(&objects[k])) continue;
        uint32_t mi = (uint32_t)objects[k].finish.z;
        if (mi < meshCount && meta[mi].selfTies) return true;
    }
    if (count > 512) return false;
    uint32_t vMesh[512];
    uint16_t vObj[512], vOrder[512], fOrder[512];
    simd_float3 fn[512], fwmin[512], fwmax[512];
    float fd[512], fAbsD[512];
    NSUInteger nv = 0, nf = 0;
    for (NSUInteger k = 0; k < count; ++k) {
        const BsObject *o = objects + k;
        if (tie_ignored(o)) continue;
        uint32_t mi = (uint32_t)o->finish.z;
        if (mi >= meshCount) continue;
        vMesh[nv] = mi;
        vObj[nv] = (uint16_t)k;
        NSUInteger vp = nv;
        while (vp > 0 && vMesh[vOrder[vp - 1]] > mi) { vOrder[vp] = vOrder[vp - 1]; --vp; }
        vOrder[vp] = (uint16_t)nv++;
        if (!meta[mi].isFlat) continue;
        simd_float3 n = o->nx.xyz*meta[mi].normal.x + o->ny.xyz*meta[mi].normal.y + o->nz.xyz*meta[mi].normal.z;
        float len = simd_length(n);
        if (len < 1e-12f) continue;
        n /= len;
        simd_float3 p = o->x.xyz*meta[mi].bmin.x + o->y.xyz*meta[mi].bmin.y + o->z.xyz*meta[mi].bmin.z + o->origin.xyz;
        float d = simd_dot(n, p);
        float ad = fabsf(d);
        fn[nf] = n;
        fd[nf] = d;
        fAbsD[nf] = ad;
        world_aabb(o, meta[mi], &fwmin[nf], &fwmax[nf]);
        NSUInteger fp = nf;
        while (fp > 0 && fAbsD[fOrder[fp - 1]] > ad) { fOrder[fp] = fOrder[fp - 1]; --fp; }
        fOrder[fp] = (uint16_t)nf++;
    }
    for (NSUInteger a = 0; a < nv; ++a) {
        uint16_t va = vOrder[a];
        uint32_t ma = vMesh[va];
        const BsObject *oa = objects + vObj[va];
        for (NSUInteger b = a + 1; b < nv && vMesh[vOrder[b]] == ma; ++b) {
            const BsObject *ob = objects + vObj[vOrder[b]];
            if (simd_all(oa->x.xyz == ob->x.xyz) && simd_all(oa->y.xyz == ob->y.xyz) &&
                simd_all(oa->z.xyz == ob->z.xyz) && simd_all(oa->origin.xyz == ob->origin.xyz))
                return true;
        }
    }
    for (NSUInteger a = 0; a < nf; ++a) {
        uint16_t ia = fOrder[a];
        float limit = fAbsD[ia] + 1.5e-5f;
        simd_float3 na = fn[ia], amin = fwmin[ia], amax = fwmax[ia];
        float da = fd[ia];
        for (NSUInteger b = a + 1; b < nf; ++b) {
            uint16_t ib = fOrder[b];
            if (fAbsD[ib] > limit) break;
            float s = simd_dot(na, fn[ib]);
            if (fabsf(s) < 0.99999f) continue;
            float diff = (s < 0.0f) ? (da + fd[ib]) : (da - fd[ib]);
            if (fabsf(diff) > 1e-5f) continue;
            simd_float3 bmin = fwmin[ib], bmax = fwmax[ib];
            int over = 0;
            if (fminf(amax.x, bmax.x) - fmaxf(amin.x, bmin.x) > 1e-4f) ++over;
            if (fminf(amax.y, bmax.y) - fmaxf(amin.y, bmin.y) > 1e-4f) ++over;
            if (fminf(amax.z, bmax.z) - fmaxf(amin.z, bmin.z) > 1e-4f) ++over;
            if (over >= 2) return true;
        }
    }
    return false;
}
