// Conservative 26-separating triangle-mesh obstacle voxelization and closed-mesh
// interior fill for `bs_fire_surface`.
//
// References (clean-room):
//   - Akenine-Möller (2001), "Fast 3D Triangle-Box Overlap Testing", JGT 6(1).
//   - Schwarz & Seidel (2010), "Fast Parallel Surface and Solid Voxelization on
//     GPUs", ACM TOG 29(6) (13-axis SAT surface + XOR scanline parity solid).
#pragma once
#import "plume_internal.h"
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    simd_float4 *cells;
    simd_float4 *vel;
    simd_uint3 n;
    simd_float3 lo;
    simd_float3 pitch;
} BsFireVoxelGrid;

typedef struct {
    double nu, nv, d;
} BsFvEdge2D;

typedef struct {
    uint32_t bx, by, bz, id; // id == 0 is empty (stored 1-based)
} BsFvVertSlot;

typedef struct {
    uint64_t key;
    uint8_t state; // 0 = empty, 1 = odd, 2 = even
} BsFvEdgeSlot;

typedef struct {
    simd_double3x3 poseM;
    simd_double3 poseO;
    simd_double3 lo;
    simd_double3 invPitch;
    const float *verts;
    const uint32_t *indices;
    size_t vstep;
    size_t vcount;
    size_t triCount;
    bool moving;
} BsFvMesh;

static inline uint64_t bs_fv_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static inline simd_double3 bs_fv_d3(simd_float3 v) {
    return simd_make_double3((double)v.x, (double)v.y, (double)v.z);
}

static inline bool bs_fv_finite3(const double p[3]) {
    return isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
}

static inline void bs_fv_grid_vert(const BsFvMesh *m, uint32_t idx, double out[3]) {
    const float *va = m->verts + 8ul * (size_t)idx;
    simd_double3 lp;
    if (m->vstep) {
        const float *vb = va + m->vstep;
        lp = simd_make_double3(0.5 * ((double)va[0] + (double)vb[0]),
                               0.5 * ((double)va[1] + (double)vb[1]),
                               0.5 * ((double)va[2] + (double)vb[2]));
    } else {
        lp = simd_make_double3((double)va[0], (double)va[1], (double)va[2]);
    }
    simd_double3 wp = m->poseO + simd_mul(m->poseM, lp);
    simd_double3 gp = (wp - m->lo) * m->invPitch;
    out[0] = gp.x;
    out[1] = gp.y;
    out[2] = gp.z;
}

static inline bool bs_fv_edges_ok(const BsFvEdge2D e[3], double iu, double iv) {
    return e[0].nu * iu + e[0].nv * iv + e[0].d >= 0.0 &&
           e[1].nu * iu + e[1].nv * iv + e[1].d >= 0.0 &&
           e[2].nu * iu + e[2].nv * iv + e[2].d >= 0.0;
}

static inline bool bs_fv_clamp_span(double dlo, double dhi, int limLo, int limHi,
                                    int *outLo, int *outHi) {
    if (!(dlo <= dhi) || dhi < (double)limLo || dlo > (double)limHi) return false;
    int a = dlo <= (double)limLo ? limLo : (int)dlo;
    int b = dhi >= (double)limHi ? limHi : (int)dhi;
    if (a > b) return false;
    *outLo = a;
    *outHi = b;
    return true;
}

// Conservative 26-separating 13-axis SAT voxelization of one triangle against
// closed voxel cubes [i - eps, i + 1 + eps]^3. Iterates over the dominant-axis
// 2D projection and computes the exact plane-slab [k0, k1] per column (O(area)).
static void bs_fv_stamp_tri(const BsFireVoxelGrid *g,
                            const double v0[3], const double v1[3], const double v2[3],
                            bool hasVel, simd_float3 va, simd_float3 vc, simd_float3 vd) {
    if (!bs_fv_finite3(v0) || !bs_fv_finite3(v1) || !bs_fv_finite3(v2)) return;
    const double eps = 1e-5;
    const double half = 0.5 + eps;

    const double u[3] = { v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2] };
    const double w[3] = { v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2] };
    const double n[3] = {
        u[1] * w[2] - u[2] * w[1],
        u[2] * w[0] - u[0] * w[2],
        u[0] * w[1] - u[1] * w[0],
    };
    const double nlen2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if (!(nlen2 > 0.0) || !isfinite(nlen2)) return;

    // 3 box-axis tests via clamped AABB.
    const int dim[3] = { (int)g->n.x, (int)g->n.y, (int)g->n.z };
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
        double tmin = fmin(v0[a], fmin(v1[a], v2[a]));
        double tmax = fmax(v0[a], fmax(v1[a], v2[a]));
        if (!bs_fv_clamp_span(ceil(tmin - 1.0 - eps), floor(tmax + eps),
                              0, dim[a] - 1, &lo[a], &hi[a]))
            return;
    }

    // 9 edge x axis tests, grouped into the 3 cyclic coordinate planes.
    const double *verts[3] = { v0, v1, v2 };
    const double edges[3][3] = {
        { u[0], u[1], u[2] },
        { v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2] },
        { -w[0], -w[1], -w[2] },
    };
    BsFvEdge2D proj[3][3];
    for (int p = 0; p < 3; ++p) {
        int au = (p + 1) % 3, av = (p + 2) % 3;
        double sgn = n[p] >= 0.0 ? 1.0 : -1.0;
        for (int m = 0; m < 3; ++m) {
            double nu = -sgn * edges[m][av];
            double nv = sgn * edges[m][au];
            double d = 0.5 * (nu + nv) + half * (fabs(nu) + fabs(nv))
                       - (nu * verts[m][au] + nv * verts[m][av]);
            proj[p][m] = (BsFvEdge2D){ nu, nv, d };
        }
    }

    // Dominant normal axis for O(area) column traversal.
    const double an0 = fabs(n[0]), an1 = fabs(n[1]), an2 = fabs(n[2]);
    const int ak = (an0 >= an1 && an0 >= an2) ? 0 : (an1 >= an2 ? 1 : 2);
    const int ai = (ak + 1) % 3, aj = (ak + 2) % 3;
    const double invNk = 1.0 / n[ak];
    const double halfK = half * (an0 + an1 + an2) * fabs(invNk);
    const bool writeVel = hasVel && g->vel != NULL;

    for (int ci = lo[ai]; ci <= hi[ai]; ++ci) {
        const double dci = (double)ci;
        double jLo = (double)lo[aj], jHi = (double)hi[aj];
        bool skipCol = false;
        for (int m = 0; m < 3; ++m) {
            const BsFvEdge2D *e = &proj[ak][m];
            double rhs = e->nu * dci + e->d;
            if (e->nv > 0.0) {
                double bound = -rhs / e->nv - 1e-9;
                if (bound > jLo) jLo = bound;
            } else if (e->nv < 0.0) {
                double bound = -rhs / e->nv + 1e-9;
                if (bound < jHi) jHi = bound;
            } else if (rhs < 0.0) {
                skipCol = true;
                break;
            }
        }
        int j0, j1;
        if (skipCol || !bs_fv_clamp_span(ceil(jLo), floor(jHi), lo[aj], hi[aj], &j0, &j1))
            continue;

        const double di = dci + 0.5 - v0[ai];
        for (int cj = j0; cj <= j1; ++cj) {
            const double dcj = (double)cj;
            if (!bs_fv_edges_ok(proj[ak], dci, dcj)) continue;
            const double dj = dcj + 0.5 - v0[aj];
            // 1 triangle-plane normal axis -> exact [k0, k1] slab in this column.
            const double ckMid = v0[ak] - 0.5 - (n[ai] * di + n[aj] * dj) * invNk;
            int k0, k1;
            if (!bs_fv_clamp_span(ceil(ckMid - halfK), floor(ckMid + halfK),
                                  lo[ak], hi[ak], &k0, &k1))
                continue;

            simd_float4 vStamp = { 0 };
            if (writeVel) {
                double w1 = (di * w[aj] - dj * w[ai]) * invNk;
                double w2 = (u[ai] * dj - u[aj] * di) * invNk;
                double w0 = 1.0 - w1 - w2;
                w0 = w0 > 0.0 ? w0 : 0.0;
                w1 = w1 > 0.0 ? w1 : 0.0;
                w2 = w2 > 0.0 ? w2 : 0.0;
                double ws = w0 + w1 + w2;
                if (ws > 0.0 && isfinite(ws)) {
                    double inv = 1.0 / ws;
                    w0 *= inv; w1 *= inv; w2 *= inv;
                } else {
                    w0 = w1 = w2 = 1.0 / 3.0;
                }
                simd_float3 vp = va * (float)w0 + vc * (float)w1 + vd * (float)w2;
                vStamp = simd_make_float4(vp, 1.0f);
            }

            for (int ck = k0; ck <= k1; ++ck) {
                const double dck = (double)ck;
                if (!bs_fv_edges_ok(proj[ai], dcj, dck)) continue;
                if (!bs_fv_edges_ok(proj[aj], dck, dci)) continue;
                int c[3];
                c[ai] = ci; c[aj] = cj; c[ak] = ck;
                uint32_t id = ((uint32_t)c[2] * g->n.y + (uint32_t)c[1]) * g->n.x + (uint32_t)c[0];
                g->cells[id].x = 1.0f;
                if (writeVel) g->vel[id] = vStamp;
            }
        }
    }
}

static bool bs_fv_pow2_cap(size_t need, size_t *outCap) {
    if (need > (SIZE_MAX >> 2)) return false;
    size_t target = need * 2;
    size_t cap = 16;
    while (cap < target) {
        if (cap > (SIZE_MAX >> 1)) return false;
        cap <<= 1;
    }
    *outCap = cap;
    return true;
}

static inline uint32_t bs_fv_canon_bits(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t b = 0;
    memcpy(&b, &f, sizeof b);
    return b;
}

static uint32_t bs_fv_weld(BsFvVertSlot *tab, size_t mask, float x, float y, float z,
                           uint32_t *nextId) {
    uint32_t bx = bs_fv_canon_bits(x), by = bs_fv_canon_bits(y), bz = bs_fv_canon_bits(z);
    uint64_t h = bs_fv_mix64(((uint64_t)bx << 32) | by);
    h = bs_fv_mix64(h ^ bz);
    size_t s = (size_t)h & mask;
    for (;;) {
        if (tab[s].id == 0) {
            uint32_t id = ++(*nextId);
            tab[s] = (BsFvVertSlot){ bx, by, bz, id };
            return id;
        }
        if (tab[s].bx == bx && tab[s].by == by && tab[s].bz == bz) return tab[s].id;
        s = (s + 1) & mask;
    }
}

static void bs_fv_toggle_edge(BsFvEdgeSlot *tab, size_t mask, uint32_t a, uint32_t b,
                              size_t *oddCount) {
    uint32_t lo = a < b ? a : b, hi = a < b ? b : a;
    uint64_t key = ((uint64_t)lo << 32) | hi;
    size_t s = (size_t)bs_fv_mix64(key) & mask;
    for (;;) {
        if (tab[s].state == 0) {
            tab[s].key = key;
            tab[s].state = 1;
            ++(*oddCount);
            return;
        }
        if (tab[s].key == key) {
            if (tab[s].state == 1) { tab[s].state = 2; --(*oddCount); }
            else { tab[s].state = 1; ++(*oddCount); }
            return;
        }
        s = (s + 1) & mask;
    }
}

// Returns false only on allocation failure. Sets *outClosed when the mesh is a
// Z_2 2-cycle under exact-coincident vertex welding (all undirected edges have
// even incidence and at least 4 triangles are non-degenerate).
static bool bs_fv_is_closed(const BsFvMesh *m, bool *outClosed) {
    *outClosed = false;
    if (m->triCount < 4) return true;
    if (m->triCount > SIZE_MAX / 3) return false;
    size_t maxRefs = m->triCount * 3;
    size_t maxVerts = (m->vcount > 0 && m->vcount < maxRefs) ? m->vcount : maxRefs;
    if (maxVerts < 4) return true;

    size_t vcap = 0, ecap = 0;
    if (!bs_fv_pow2_cap(maxVerts, &vcap) || !bs_fv_pow2_cap(maxRefs, &ecap)) return false;
    BsFvVertSlot *vtab = calloc(vcap, sizeof *vtab);
    BsFvEdgeSlot *etab = calloc(ecap, sizeof *etab);
    if (!vtab || !etab) {
        free(vtab);
        free(etab);
        return false;
    }

    const size_t vmask = vcap - 1, emask = ecap - 1;
    uint32_t nextId = 0;
    size_t odd = 0, nonDegen = 0;
    bool allFinite = true;
    for (size_t t = 0; t < m->triCount; ++t) {
        float lp[3][3];
        uint32_t uid[3];
        for (int k = 0; k < 3; ++k) {
            const float *va = m->verts + 8ul * (size_t)m->indices[3 * t + (size_t)k];
            if (m->vstep) {
                const float *vb = va + m->vstep;
                lp[k][0] = 0.5f * (va[0] + vb[0]);
                lp[k][1] = 0.5f * (va[1] + vb[1]);
                lp[k][2] = 0.5f * (va[2] + vb[2]);
            } else {
                lp[k][0] = va[0]; lp[k][1] = va[1]; lp[k][2] = va[2];
            }
            if (!isfinite(lp[k][0]) || !isfinite(lp[k][1]) || !isfinite(lp[k][2])) {
                allFinite = false;
                break;
            }
            uid[k] = bs_fv_weld(vtab, vmask, lp[k][0], lp[k][1], lp[k][2], &nextId);
        }
        if (!allFinite) break;
        if (uid[0] == uid[1] || uid[1] == uid[2] || uid[2] == uid[0]) continue;
        double ux = (double)lp[1][0] - lp[0][0], uy = (double)lp[1][1] - lp[0][1], uz = (double)lp[1][2] - lp[0][2];
        double wx = (double)lp[2][0] - lp[0][0], wy = (double)lp[2][1] - lp[0][1], wz = (double)lp[2][2] - lp[0][2];
        double cx = uy * wz - uz * wy, cy = uz * wx - ux * wz, cz = ux * wy - uy * wx;
        double c2 = cx * cx + cy * cy + cz * cz;
        if (c2 > 0.0 && isfinite(c2)) ++nonDegen;
        bs_fv_toggle_edge(etab, emask, uid[0], uid[1], &odd);
        bs_fv_toggle_edge(etab, emask, uid[1], uid[2], &odd);
        bs_fv_toggle_edge(etab, emask, uid[2], uid[0], &odd);
    }
    free(vtab);
    free(etab);
    *outClosed = allFinite && nonDegen >= 4 && odd == 0;
    return true;
}

// Canonicalized-endpoint 2D CCW edge function with deterministic top-left tie
// breaking so shared edges between adjacent triangles are counted exactly once.
static inline bool bs_fv_edge_inside(double p0u, double p0v, double p1u, double p1v,
                                     double su, double sv) {
    bool flip = (p0u > p1u) || (p0u == p1u && p0v > p1v);
    double au = flip ? p1u : p0u, av = flip ? p1v : p0v;
    double bu = flip ? p0u : p1u, bv = flip ? p0v : p1v;
    double e = (bu - au) * (sv - av) - (bv - av) * (su - au);
    if (flip) e = -e;
    if (e > 0.0) return true;
    if (e < 0.0) return false;
    double du = p1u - p0u, dv = p1v - p0v;
    return dv > 0.0 || (dv == 0.0 && du < 0.0);
}

static void bs_fv_parity_tri(uint8_t *votes, const int bLo[3], const int bHi[3],
                             const size_t stride[3], const double v0[3],
                             const double v1[3], const double v2[3],
                             const double n[3], int ak) {
    double nk = n[ak];
    if (nk == 0.0 || !isfinite(nk)) return;
    if (fmin(v0[ak], fmin(v1[ak], v2[ak])) >= (double)bHi[ak] + 0.5) return;

    const int ai = (ak + 1) % 3, aj = (ak + 2) % 3;
    const double *a = v0, *b = v1, *c = v2;
    double na = n[ai], nb = n[aj];
    if (nk < 0.0) {
        b = v2; c = v1;
        na = -na; nb = -nb; nk = -nk;
    }

    int i0, i1, jMin, jMax;
    double umin = fmin(a[ai], fmin(b[ai], c[ai]));
    double umax = fmax(a[ai], fmax(b[ai], c[ai]));
    double vmin = fmin(a[aj], fmin(b[aj], c[aj]));
    double vmax = fmax(a[aj], fmax(b[aj], c[aj]));
    if (!bs_fv_clamp_span(ceil(umin - 0.5), floor(umax - 0.5), bLo[ai], bHi[ai], &i0, &i1) ||
        !bs_fv_clamp_span(ceil(vmin - 0.5), floor(vmax - 0.5), bLo[aj], bHi[aj], &jMin, &jMax))
        return;

    const double pu[3] = { a[ai], b[ai], c[ai] };
    const double pv[3] = { a[aj], b[aj], c[aj] };
    const double invNk = 1.0 / nk;
    const uint8_t mask = (uint8_t)(1u << ak);

    for (int ci = i0; ci <= i1; ++ci) {
        const double su = (double)ci + 0.5;
        double jLo = (double)jMin, jHi = (double)jMax;
        bool skip = false;
        for (int m = 0; m < 3; ++m) {
            int mn = (m + 1) % 3;
            double du = pu[mn] - pu[m], dv = pv[mn] - pv[m];
            double rhs = dv * (su - pu[m]);
            if (du > 0.0) {
                double bound = pv[m] + rhs / du - 0.5 - 1e-9;
                if (bound > jLo) jLo = bound;
            } else if (du < 0.0) {
                double bound = pv[m] + rhs / du - 0.5 + 1e-9;
                if (bound < jHi) jHi = bound;
            } else if (rhs > 0.0) {
                skip = true;
                break;
            }
        }
        int j0, j1;
        if (skip || !bs_fv_clamp_span(ceil(jLo), floor(jHi), jMin, jMax, &j0, &j1)) continue;

        const size_t baseI = (size_t)(ci - bLo[ai]) * stride[ai];
        for (int cj = j0; cj <= j1; ++cj) {
            const double sv = (double)cj + 0.5;
            if (!bs_fv_edge_inside(pu[0], pv[0], pu[1], pv[1], su, sv) ||
                !bs_fv_edge_inside(pu[1], pv[1], pu[2], pv[2], su, sv) ||
                !bs_fv_edge_inside(pu[2], pv[2], pu[0], pv[0], su, sv))
                continue;
            double zk = a[ak] - (na * (su - a[ai]) + nb * (sv - a[aj])) * invNk;
            if (!isfinite(zk) || zk >= (double)bHi[ak] + 0.5) continue;
            // Crossings before bLo[ak] + 0.5 clamp to bLo[ak], so closed meshes
            // clipped by the AirBox3D boundary keep exact interior parity.
            double dks = floor(zk - 0.5) + 1.0;
            int ks = dks <= (double)bLo[ak] ? bLo[ak] : (int)dks;
            if (ks > bHi[ak]) continue;
            size_t li = baseI + (size_t)(cj - bLo[aj]) * stride[aj]
                        + (size_t)(ks - bLo[ak]) * stride[ak];
            votes[li] ^= mask;
        }
    }
}

static bool bs_fv_fill_closed(const BsFireVoxelGrid *g, const BsFvMesh *m,
                              const BsObject *o, float dtPose,
                              const double mmin[3], const double mmax[3]) {
    const int dim[3] = { (int)g->n.x, (int)g->n.y, (int)g->n.z };
    int bLo[3], bHi[3];
    for (int a = 0; a < 3; ++a) {
        if (!bs_fv_clamp_span(ceil(mmin[a] - 0.5), floor(mmax[a] - 0.5),
                              0, dim[a] - 1, &bLo[a], &bHi[a]))
            return true;
    }
    const size_t bw = (size_t)(bHi[0] - bLo[0] + 1);
    const size_t bh = (size_t)(bHi[1] - bLo[1] + 1);
    const size_t bd = (size_t)(bHi[2] - bLo[2] + 1);
    const size_t bslice = bw * bh;
    uint8_t *votes = calloc(bslice * bd, 1);
    if (!votes) return false;

    const size_t stride[3] = { 1, bw, bslice };
    for (size_t t = 0; t < m->triCount; ++t) {
        double p0[3], p1[3], p2[3];
        bs_fv_grid_vert(m, m->indices[3 * t + 0], p0);
        bs_fv_grid_vert(m, m->indices[3 * t + 1], p1);
        bs_fv_grid_vert(m, m->indices[3 * t + 2], p2);
        if (!bs_fv_finite3(p0) || !bs_fv_finite3(p1) || !bs_fv_finite3(p2)) continue;
        double ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
        double wx = p2[0] - p0[0], wy = p2[1] - p0[1], wz = p2[2] - p0[2];
        double n[3] = { uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx };
        for (int ak = 0; ak < 3; ++ak)
            bs_fv_parity_tri(votes, bLo, bHi, stride, p0, p1, p2, n, ak);
    }

    const bool writeVel = m->moving && g->vel != NULL;
    const double detM = simd_determinant(m->poseM);
    const bool hasInvM = writeVel && isfinite(detM) && fabs(detM) > 1e-18;
    const simd_double3x3 invM = hasInvM ? simd_inverse(m->poseM) : matrix_identity_double3x3;
    const simd_double3x3 openM = { .columns = { bs_fv_d3(o->x.xyz), bs_fv_d3(o->y.xyz), bs_fv_d3(o->z.xyz) } };
    const simd_double3x3 closeM = { .columns = { bs_fv_d3(o->closeX.xyz), bs_fv_d3(o->closeY.xyz), bs_fv_d3(o->closeZ.xyz) } };
    const simd_double3 openO = bs_fv_d3(o->origin.xyz), closeO = bs_fv_d3(o->closeOrigin.xyz);
    const simd_double3 pitchD = bs_fv_d3(g->pitch);
    const double invDt = 1.0 / (double)dtPose;
    simd_double3 meanHalfDv = simd_make_double3(0.0, 0.0, 0.0);
    if (hasInvM && m->vstep && m->vcount > 0) {
        for (size_t i = 0; i < m->vcount; ++i) {
            const float *va = m->verts + 8ul * i, *vb = va + m->vstep;
            meanHalfDv += simd_make_double3((double)vb[0] - va[0],
                                            (double)vb[1] - va[1],
                                            (double)vb[2] - va[2]);
        }
        meanHalfDv *= 0.5 / (double)m->vcount;
    }

    // Single sequential pass: XOR prefix-sum along X (bit 0), Y (bit 1), Z (bit 2)
    // followed by 2-of-3 majority vote on non-surface cells.
    for (size_t z = 0; z < bd; ++z) {
        const uint32_t gz = (uint32_t)(bLo[2] + (int)z);
        for (size_t y = 0; y < bh; ++y) {
            const uint32_t gy = (uint32_t)(bLo[1] + (int)y);
            const size_t rowL = z * bslice + y * bw;
            const uint32_t rowG = (gz * g->n.y + gy) * g->n.x + (uint32_t)bLo[0];
            for (size_t x = 0; x < bw; ++x) {
                size_t li = rowL + x;
                uint8_t v = votes[li];
                if (x > 0) v ^= (uint8_t)(votes[li - 1] & 1u);
                if (y > 0) v ^= (uint8_t)(votes[li - bw] & 2u);
                if (z > 0) v ^= (uint8_t)(votes[li - bslice] & 4u);
                votes[li] = v;
                unsigned pop = (unsigned)(v & 1u) + (unsigned)((v >> 1) & 1u) + (unsigned)((v >> 2) & 1u);
                if (pop < 2u) continue;
                uint32_t gi = rowG + (uint32_t)x;
                if (g->cells[gi].x >= 1.0f) continue;
                g->cells[gi].x = 1.0f;
                if (writeVel && g->vel[gi].w < 0.5f) {
                    simd_double3 vd;
                    if (hasInvM) {
                        simd_double3 cc = simd_make_double3((double)(bLo[0] + (int)x) + 0.5,
                                                            (double)gy + 0.5, (double)gz + 0.5);
                        simd_double3 q = simd_mul(invM, m->lo + cc * pitchD - m->poseO);
                        simd_double3 w0 = openO + simd_mul(openM, q - meanHalfDv);
                        simd_double3 w1 = closeO + simd_mul(closeM, q + meanHalfDv);
                        vd = (w1 - w0) * invDt;
                    } else {
                        vd = (closeO - openO) * invDt;
                    }
                    if (isfinite(vd.x) && isfinite(vd.y) && isfinite(vd.z))
                        g->vel[gi] = simd_make_float4((float)vd.x, (float)vd.y, (float)vd.z, 1.0f);
                }
            }
        }
    }
    free(votes);
    return true;
}

static bool bs_fire_voxelize_obstacle(const BsFireVoxelGrid *g, const BsObject *o,
                                      const float *verts, const uint32_t *indices,
                                      bool moving, BsPose mid, float dtPose,
                                      char *err, size_t cap) {
    if (!(g->pitch.x > 0.0f && g->pitch.y > 0.0f && g->pitch.z > 0.0f)) return true;
    const size_t triCount = (size_t)o->span.w / 3;
    if (triCount == 0) return true;

    BsFvMesh m = {
        .lo = bs_fv_d3(g->lo),
        .invPitch = simd_make_double3(1.0 / (double)g->pitch.x,
                                      1.0 / (double)g->pitch.y,
                                      1.0 / (double)g->pitch.z),
        .verts = verts,
        .indices = indices,
        .vstep = (o->span.y & BsTwoPoses) ? 8ul * (size_t)(o->span.y & BsCountMask) : 0,
        .vcount = (size_t)(o->span.y & BsCountMask),
        .triCount = triCount,
        .moving = moving,
    };
    if (moving) {
        m.poseM = (simd_double3x3){ .columns = {
            bs_fv_d3(mid.columns[0].xyz), bs_fv_d3(mid.columns[1].xyz), bs_fv_d3(mid.columns[2].xyz)
        }};
        m.poseO = bs_fv_d3(mid.columns[3].xyz);
    } else {
        m.poseM = (simd_double3x3){ .columns = {
            bs_fv_d3(o->x.xyz), bs_fv_d3(o->y.xyz), bs_fv_d3(o->z.xyz)
        }};
        m.poseO = bs_fv_d3(o->origin.xyz);
    }

    double mmin[3] = { INFINITY, INFINITY, INFINITY };
    double mmax[3] = { -INFINITY, -INFINITY, -INFINITY };
    for (size_t t = 0; t < triCount; ++t) {
        double p[3][3];
        simd_float3 pv[3] = { 0 };
        for (int k = 0; k < 3; ++k) {
            uint32_t vi = indices[3 * t + (size_t)k];
            bs_fv_grid_vert(&m, vi, p[k]);
            if (bs_fv_finite3(p[k])) {
                for (int a = 0; a < 3; ++a) {
                    if (p[k][a] < mmin[a]) mmin[a] = p[k][a];
                    if (p[k][a] > mmax[a]) mmax[a] = p[k][a];
                }
            }
            if (moving) {
                const float *va = verts + 8ul * (size_t)vi;
                const float *vb = va + m.vstep;
                simd_float3 w0 = o->origin.xyz + va[0] * o->x.xyz + va[1] * o->y.xyz + va[2] * o->z.xyz;
                simd_float3 w1 = o->closeOrigin.xyz + vb[0] * o->closeX.xyz + vb[1] * o->closeY.xyz + vb[2] * o->closeZ.xyz;
                pv[k] = (w1 - w0) / dtPose;
            }
        }
        bs_fv_stamp_tri(g, p[0], p[1], p[2], moving, pv[0], pv[1], pv[2]);
    }

    // Skip closedness check if the instance misses the grid or is flattened to 2D.
    if (!(mmin[0] < (double)g->n.x && mmax[0] > 0.0 &&
          mmin[1] < (double)g->n.y && mmax[1] > 0.0 &&
          mmin[2] < (double)g->n.z && mmax[2] > 0.0))
        return true;
    double det = simd_determinant(m.poseM);
    if (!isfinite(det) || fabs(det) <= 1e-18) return true;

    bool closed = false;
    if (!bs_fv_is_closed(&m, &closed)) {
        bs_err_set(err, cap, "Scene3D obstacle voxelization allocation failed");
        return false;
    }
    if (closed && !bs_fv_fill_closed(g, &m, o, dtPose, mmin, mmax)) {
        bs_err_set(err, cap, "Scene3D obstacle interior fill allocation failed");
        return false;
    }
    return true;
}
