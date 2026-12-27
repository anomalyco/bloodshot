// AetherVol D3 pressure solve on the sparse pool: -div(beta grad phi) = b with phi = pi dt / h,
// so that u <- u* - beta (phi_R - phi_L). Level 0 builds beta = 2 / (rho_L + rho_R) on the fly
// from smoke (one read per cell instead of three stored coefficients); levels 1..3 hold the
// Galerkin piecewise-constant operator (P^T A P, P = injection) as float4 (beta on the -x, -y,
// -z faces, diagonal). PCG is preconditioned by a V-cycle whose pre-smoother is red-then-black
// Gauss-Seidel and whose post-smoother is its adjoint (black-then-red), with a palindromic
// sweep sequence on the coarsest level and a positive coarse weight: the preconditioner is
// symmetric positive definite, so PCG never diverges. Every dot product is a fixed-order
// per-brick tree followed by one fixed-order pass over the bricks.

constant uint SP_ZERO = 1u;  // mg_smooth: first pass from a zero guess (other colour unread)
constant uint SP_UPD = 2u;   // mg_smooth level 0: fold in r -= alpha Ap
constant uint SP_DOT = 4u;   // mg_smooth level 0: per-brick partial of r . z
constant uint SP_PROL = 8u;  // mg_smooth: neighbours read x + omega_c * parent (fused prolongation)
constant uint SP_INIT = 16u; // mg_smooth level 0: first form r = rhs - A phi (warm start)

inline float sp_rho(constant SpUni &u, float s) {
    return (u.flags & SP_IMPACT) ? s : u.rho_l + (u.rho_h - u.rho_l) * clamp(s, 0.0f, 1.0f);
}
inline float sp_rho_at(constant SpUni &u, device const float *sm, uint i) {
    return (u.flags & SP_VARRHO) ? sp_rho(u, sm[i]) : 1.0f;
}
inline uint sp_loff(constant SpUni &u, uint L) { return L <= 1u ? 0u : (L == 2u ? u.stride * 64u : u.stride * 72u); }
// Cell `h` of one colour in a brick of side 1 << ln (ln >= 1).
inline uint3 sp_rb_cell(uint h, uint ln, uint color) {
    uint hx = h & ((1u << (ln - 1u)) - 1u);
    uint ly = (h >> (ln - 1u)) & ((1u << ln) - 1u);
    uint lz = h >> (2u * ln - 1u);
    return uint3((hx << 1) | ((ly + lz + color) & 1u), ly, lz);
}

// Index of the parent (level with side n / 2) of pool cell n at side 1 << ln.
inline uint sp_parent(uint n, uint ln) {
    uint3 lc = sp_lcell(n & ((1u << (3u * ln)) - 1u), ln);
    return ((n >> (3u * ln)) << (3u * ln - 3u)) | sp_local(lc >> 1, ln - 1u);
}

// xyz are the three negative face apertures between wet cells. Keep the
// one-sided Dirichlet term separate in w at *every* level. Restricting a
// sealed region then sums exact zeros instead of subtracting two large
// nearly equal diagonals. A negative w marks an inactive fine cell.
#ifdef BS_D3_LIQUID
inline float3 sp_l0_row(constant SpUni &u, device const uchar *, device const uint *nbr,
                        device const float *sm, device const float *x,
                        uint slot, uint3 lc, float, bool want_off, device const float *pc = nullptr) {
    device const float4 *a = (device const float4 *)sm;
    uint i = (slot << 9) | sp_local(lc, 3u);
    float4 c = a[i];
    if (c.w < 0.0f) return float3(0.0f);
    float diag = c.w, off = 0.0f, ax = 0.0f;
    float xi = want_off ? x[i] : 0.0f;
    for (uint d = 0; d < 6; ++d) {
        uint j = sp_nbr_cell(nbr, slot, lc, 3u, d);
        if (j >= SP_CODE) continue;
        float w = (d & 1) ? a[j][d >> 1] : c[d >> 1];
        diag += w;
        if (want_off) {
            float xj = pc ? x[j] + u.omega_c * pc[sp_parent(j, 3u)] : x[j];
            off += w * xj;
            ax += w * (xi - xj);
        }
    }
    return float3(diag, off, ax + c.w * xi);
}
inline float4 sp_l0_coef(constant SpUni &, device const uchar *, device const uint *,
                         device const float *sm, uint slot, uint3 lc) {
    return max(((device const float4 *)sm)[(slot << 9) | sp_local(lc, 3u)], 0.0f);
}
#else
// Level-0 row: (diagonal, sum beta_n x_n, (A x)_i). Dirichlet faces add 1/rho_i to the diagonal
// only. (A x)_i is summed as beta (x_i - x_n) so a large closed-box pressure offset cannot cancel.
inline float3 sp_l0_row(constant SpUni &u, device const uchar *wall, device const uint *nbr,
                        device const float *sm, device const float *x,
                        uint slot, uint3 lc, float ri, bool want_off, device const float *pc = nullptr) {
    if ((u.flags & SP_IMPACT) && ri <= 0.0f) return float3(0.0f);
    float diag = 0.0f, off = 0.0f, ax = 0.0f;
    float xi = want_off ? x[(slot << 9) | sp_local(lc, 3u)] : 0.0f;
    bool vd = (u.flags & SP_VARRHO) != 0u;
    uint mask = (u.flags & SP_IMPACT) ? wall[(slot << 9) | sp_local(lc, 3u)] : 0u;
    for (uint d = 0u; d < 6u; ++d) {
        uint n = sp_nbr_cell(nbr, slot, lc, 3u, d);
        if (n == SP_WALL || ((mask >> d) & 1u)) continue;
        if (n >= SP_CODE) {
            diag += sp_boundary_beta(u,ri);
            ax += (u.flags & SP_IMPACT) ? xi * sp_boundary_beta(u,ri) : xi / ri;
            continue;
        }
        float b = vd ? 2.0f / (ri + sp_rho(u, sm[n])) : 1.0f;
        diag += b;
        if (want_off) {
            float xn = pc ? x[n] + u.omega_c * pc[sp_parent(n, 3u)] : x[n];
            off += b * xn; ax += b * (xi - xn);
        }
    }
    return float3(diag, off, ax);
}

// Level-0 coefficients as a float4: beta on the -x, -y, -z faces when they couple to a cell, diagonal.
inline float4 sp_l0_coef(constant SpUni &u, device const uchar *wall, device const uint *nbr,
                         device const float *sm, uint slot, uint3 lc) {
    float ri = sp_rho_at(u, sm, (slot << 9) | sp_local(lc, 3u));
    bool vd = (u.flags & SP_VARRHO) != 0u;
    float4 c = float4(0.0f);
    bool impact = (u.flags & SP_IMPACT) != 0u;
    if (impact && ri <= 0.0f) return c;
    uint mask = impact ? wall[(slot << 9) | sp_local(lc, 3u)] : 0u;
    for (uint d = 0u; d < 6u; ++d) {
        uint n = sp_nbr_cell(nbr, slot, lc, 3u, d);
        if (n == SP_WALL || ((mask >> d) & 1u)) continue;
        float rn = (n < SP_CODE && (vd || impact)) ? sp_rho(u, sm[n]) : 1.0f;
        float b = n >= SP_CODE ? sp_boundary_beta(u,ri) : (vd ? 2.0f / (ri + rn) : 1.0f);
        c.w += b;
        if ((d & 1u) == 0u && n < SP_CODE && !(impact && rn <= 0.0f)) c[d >> 1] = b;
    }
    return c;
}

#endif

// Coarse row (levels 1..3); x and cf already offset to the level.
inline float2 sp_lc_row(device const uint *nbr, device const float4 *cf, device const float *x,
                        uint slot, uint3 lc, uint ln, bool want_off, device const float *pc = nullptr, float om = 0.0f) {
    float4 c = cf[(slot << (3u * ln)) | sp_local(lc, ln)];
    float off = 0.0f;
#ifdef BS_D3_LIQUID
    for (uint d = 0u; d < 6u; ++d) {
        uint n = sp_nbr_cell(nbr, slot, lc, ln, d);
        if (n >= SP_CODE) continue;
        float b = (d & 1u) ? cf[n][d >> 1] : c[d >> 1];
        c.w += b;
        if (want_off) off += b * (pc ? x[n] + om * pc[sp_parent(n, ln)] : x[n]);
    }
#else
    if (want_off) {
        for (uint d = 0u; d < 6u; ++d) {
            uint n = sp_nbr_cell(nbr, slot, lc, ln, d);
            if (n >= SP_CODE) continue;
            float b = (d & 1u) ? cf[n][d >> 1] : c[d >> 1];
            off += b * (pc ? x[n] + om * pc[sp_parent(n, ln)] : x[n]);
        }
    }
#endif
    return float2(c.w, off);
}

// Galerkin coarse operator of level u.level from the level below.
kernel void mg_coef(constant SpUni &u [[buffer(0)]],
                    device const uchar *wall [[buffer(29)]],
                    device const uint *live [[buffer(28)]], device const uint *nbr [[buffer(2)]],
                    device const float *s1 [[buffer(12)]], device float4 *cf [[buffer(24)]],
                    uint gid [[thread_position_in_grid]]) {
    uint L = u.level, ln = 3u - L, lnf = ln + 1u;
    uint slot = gid >> (3u * ln);
    if (slot >= live[0]) return;
    uint3 lc = sp_lcell(gid & ((1u << (3u * ln)) - 1u), ln);
    device const float4 *cff = cf + sp_loff(u, L - 1u);
    float4 acc = float4(0.0f);
    float inner = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        uint3 o = uint3(k & 1u, (k >> 1) & 1u, k >> 2);
        uint3 fc = lc * 2u + o;
        float4 c = L == 1u ? sp_l0_coef(u, wall, nbr, s1, slot, fc) : cff[(slot << (3u * lnf)) | sp_local(fc, lnf)];
        acc.w += c.w;
        if (o.x == 0u) acc.x += c.x; else inner += c.x;
        if (o.y == 0u) acc.y += c.y; else inner += c.y;
        if (o.z == 0u) acc.z += c.z; else inner += c.z;
    }
#ifndef BS_D3_LIQUID
    acc.w -= 2.0f * inner;
#else
    (void)inner;
#endif
    cf[sp_loff(u, L) + gid] = acc;
}

// One red-black Gauss-Seidel half sweep of colour u.color on level u.level.
kernel void mg_smooth(constant SpUni &u [[buffer(0)]],
                      device const uchar *wall [[buffer(29)]],
                      device const uint *live [[buffer(28)]], device const uint *nbr [[buffer(2)]],
                      device const uint *bco [[buffer(3)]], device const float *s1 [[buffer(12)]],
                      device float *phi [[buffer(14)]], device float *r [[buffer(16)]], device float *z [[buffer(17)]],
                      device const float *ap [[buffer(19)]],
                      device float *partial [[buffer(20)]], device const float4 *scal [[buffer(21)]],
                      device const float *rhs [[buffer(15)]],
                      device float *lx [[buffer(22)]], device const float *lb [[buffer(23)]],
                      device const float4 *cf [[buffer(24)]],
                      uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float tg[8];
    uint L = u.level, ln = 3u - L;
    bool zero = (u.mode & SP_ZERO) != 0u;
    if (L == 0u) {
        uint slot = gid >> 8;
        uint i = (slot << 9) | (u.color << 8) | (gid & 255u), j = i ^ 256u;
        uint3 lc = sp_lcell(i & 511u, 3u);
        if (u.mode & SP_UPD) {
            float a = scal[0].y;
            r[i] -= a * ap[i]; r[j] -= a * ap[j];
        }
        if (u.mode & SP_INIT) {
            r[i] = rhs[i] - sp_l0_row(u, wall, nbr, s1, phi, slot, lc, sp_rho_at(u, s1, i), true).z;
            r[j] = rhs[j] - sp_l0_row(u, wall, nbr, s1, phi, slot, sp_lcell(j & 511u, 3u), sp_rho_at(u, s1, j), true).z;
        }
        float3 row = sp_l0_row(u, wall, nbr, s1, z, slot, lc, sp_rho_at(u, s1, i), !zero,
                               (u.mode & SP_PROL) ? lx : nullptr);
        float zi = row.x > 0.0f ? (r[i] + row.y) / row.x : 0.0f;
        z[i] = zi;
        if (u.mode & SP_DOT) {
            float s = sp_tg_sum(r[i] * zi + r[j] * z[j], tg, tid);
            if (tid == 0u) partial[slot] = s;
#ifdef BS_D3_LIQUID
            // The two halves together cover every fine residual exactly once.
            float m = simd_max(max(abs(r[i]), abs(r[j])));
            if ((tid & 31u) == 0u) tg[tid >> 5] = m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                for (uint k = 0; k < 8; ++k) m = max(m, tg[k]);
                partial[u.stride + slot] = m;
            }
#endif
        }
        return;
    }
    uint off = sp_loff(u, L);
    device float *x = lx + off;
    device const float *b = lb + off;
    device const float4 *c = cf + off;
    device const float *pc = (u.mode & SP_PROL) ? lx + sp_loff(u, L + 1u) : nullptr;
    if (ln == 0u) {
        if (gid >= live[0]) return;
        uint3 bc = sp_unpack(bco[gid]);
        if (((bc.x + bc.y + bc.z) & 1u) != u.color) return;
        float2 row = sp_lc_row(nbr, c, x, gid, uint3(0u), 0u, !zero);
        x[gid] = row.x > 0.0f ? (b[gid] + row.y) / row.x : 0.0f;
        return;
    }
    uint sh = 3u * ln - 1u, slot = gid >> sh;
    if (slot >= live[0]) return;
    uint3 lc = sp_rb_cell(gid & ((1u << sh) - 1u), ln, u.color);
    uint i = (slot << (3u * ln)) | sp_local(lc, ln);
    float2 row = sp_lc_row(nbr, c, x, slot, lc, ln, !zero, pc, u.omega_c);
    x[i] = row.x > 0.0f ? (b[i] + row.y) / row.x : 0.0f;
}

// Residual of level u.level - 1 summed onto its parents (P^T) as level u.level's right-hand side.
// The black pre-smoothing pass just zeroed the black residuals, so only red children are summed.
kernel void mg_restrict(constant SpUni &u [[buffer(0)]],
                        device const uchar *wall [[buffer(29)]],
                        device const uint *live [[buffer(28)]], device const uint *nbr [[buffer(2)]],
                        device const float *s1 [[buffer(12)]], device const float *r [[buffer(16)]],
                        device const float *z [[buffer(17)]], device const float *lx [[buffer(22)]],
                        device float *lb [[buffer(23)]], device const float4 *cf [[buffer(24)]],
                        uint gid [[thread_position_in_grid]]) {
    uint L = u.level, ln = 3u - L, lnf = ln + 1u;
    uint slot = gid >> (3u * ln);
    if (slot >= live[0]) return;
    uint3 lc = sp_lcell(gid & ((1u << (3u * ln)) - 1u), ln);
    uint offf = sp_loff(u, L - 1u);
    float sum = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        uint3 fc = lc * 2u + uint3(k & 1u, (k >> 1) & 1u, k >> 2);
        if ((fc.x + fc.y + fc.z) & 1u) continue;
        uint fi = (slot << (3u * lnf)) | sp_local(fc, lnf);
        if (L == 1u) {
            sum += r[fi] - sp_l0_row(u, wall, nbr, s1, z, slot, fc, sp_rho_at(u, s1, fi), true).z;
        } else {
            float2 row = sp_lc_row(nbr, cf + offf, lx + offf, slot, fc, lnf, true);
            sum += lb[offf + fi] - (row.x * lx[offf + fi] - row.y);
        }
    }
    lb[sp_loff(u, L) + gid] = sum;
}

// The next search direction and its image in one pass: phi += alpha p (the deferred update of
// the previous iteration), p = z + beta p, Ap = A z + beta Ap, and the per-brick partial of
// p . Ap. 256 threads per brick, two cells each.
kernel void pcg_apply_dot(constant SpUni &u [[buffer(0)]],
                          device const uchar *wall [[buffer(29)]],
                          device const uint *nbr [[buffer(2)]],
                          device const float *s1 [[buffer(12)]], device float *phi [[buffer(14)]],
                          device const float *z [[buffer(17)]], device float *p [[buffer(18)]],
                          device float *ap [[buffer(19)]], device float *partial [[buffer(20)]],
                          device const float4 *scal [[buffer(21)]],
                          uint tid [[thread_position_in_threadgroup]], uint slot [[threadgroup_position_in_grid]]) {
    threadgroup float tg[8];
    float4 q = scal[0];
    float acc = 0.0f;
    for (uint h = 0u; h < 2u; ++h) {
        uint i = (slot << 9) | (tid + 256u * h);
        float az = sp_l0_row(u, wall, nbr, s1, z, slot, sp_lcell(i & 511u, 3u), sp_rho_at(u, s1, i), true).z;
        float pn = z[i], an = az;
        if (q.z != 0.0f) {
            float po = p[i];
            pn += q.z * po;
            an += q.z * ap[i];
        }
        if (q.y != 0.0f) phi[i] += q.y * p[i];
        p[i] = pn;
        ap[i] = an;
        acc += pn * an;
    }
    float s = sp_tg_sum(acc, tg, tid);
    if (tid == 0u) partial[slot] = s;
}

// One threadgroup folds the brick partials in a fixed order. mode 0: alpha = rz / pAp;
// 1: rz = sum, beta = 0 (first direction); 2: beta = sum / rz, rz = sum; 3: scal[1] = the means
// of the float2 partials of sp_sum2 (closed box).
kernel void pcg_reduce(constant SpUni &u [[buffer(0)]],
                       device uint *live [[buffer(28)]], device const float *partial [[buffer(20)]],
                       device float4 *scal [[buffer(21)]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float tg[8];
    if (!live[0]) return;
    if (u.mode == 3u) {
        if (live[0] != u.npages) return;
        device const float2 *p2 = (device const float2 *)partial;
        float2 a2 = float2(0.0f);
        for (uint i = tid; i < live[0]; i += 256u)
            a2 += p2[i];
        float sx = sp_tg_sum(a2.x, tg, tid), sy = sp_tg_sum(a2.y, tg, tid);
        if (tid == 0u) scal[1] = float4(sx, sy, 0.0f, 0.0f) / float(live[0] * 512u);
        return;
    }
    float acc = 0.0f;
    for (uint i = tid; i < live[0]; i += 256u)
        acc += partial[i];
    float s = sp_tg_sum(acc, tg, tid);
#ifdef BS_D3_LIQUID
    // scal[2]: iterations, stopped, peak residual. Once converged the
    // remaining indirect passes of this batch have zero threadgroups.
    if (scal[2].y != 0.0f) return;
    float m = 0.0f;
    if (u.mode != 0u) {
        for (uint i = tid; i < live[0]; i += 256u) m = max(m, partial[u.stride+i]);
        m = simd_max(m);
        if ((tid & 31u) == 0u) tg[tid >> 5] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            for (uint k = 0; k < 8; ++k) m = max(m, tg[k]);
            bool done = m <= u.thresh;
            scal[2] = float4(scal[2].x + float(u.mode == 2u), float(done), m, 0.0f);
            if (done) sp_dispatch_sizes(live, 0u);
        }
    }
#endif
    if (tid != 0u) return;
    float4 q = scal[0];
    if (u.mode == 0u) q.y = s > 1e-30f ? q.x / s : 0.0f;
    else if (u.mode == 1u) {
        q.x = s;
        q.y = 0.0f;
        q.z = 0.0f;
    }
    else { q.z = q.x > 1e-30f ? s / q.x : 0.0f; q.x = s; }
#ifdef BS_D3_LIQUID
    if (u.mode == 2u) q.y = 0.0f; // already applied by pcg_update_xr
#endif
    q.w = s;
    scal[0] = q;
}

// Closed box: per-brick sums of (phi, rhs) as float2 partials, then both are re-centred to
// zero mean so the singular Neumann system stays consistent and phi cannot drift.
kernel void sp_sum2(device const float *phi [[buffer(14)]],
                    device const float *rhs [[buffer(15)]], device float2 *partial [[buffer(20)]],
                    uint tid [[thread_position_in_threadgroup]], uint slot [[threadgroup_position_in_grid]]) {
    threadgroup float tg[8];
    uint i = (slot << 9) | tid;
    float a = sp_tg_sum(phi[i] + phi[i + 256u], tg, tid);
    float b = sp_tg_sum(rhs[i] + rhs[i + 256u], tg, tid);
    if (tid == 0u) partial[slot] = float2(a, b);
}

kernel void sp_center(constant SpUni &u [[buffer(0)]],
                     device const uint *live [[buffer(28)]], device float *phi [[buffer(14)]],
                      device float *rhs [[buffer(15)]], device const float4 *scal [[buffer(21)]],
                      uint gid [[thread_position_in_grid]]) {
    if (live[0] != u.npages) return;
    float4 m = scal[1];
    phi[gid] -= m.x;
    rhs[gid] -= m.y;
}

kernel void pcg_update_xr(constant SpUni &u [[buffer(0)]], device float *phi [[buffer(14)]],
                          device float *r [[buffer(16)]], device const float *p [[buffer(18)]],
                          device const float *ap [[buffer(19)]], device const float4 *scal [[buffer(21)]],
                          uint gid [[thread_position_in_grid]]) {
    if ((gid >> 9) >= u.stride) return;
    float a = scal[0].y;
    phi[gid] += a * p[gid];
    r[gid] -= a * ap[gid];
}

// Per brick (two float4 into ap): (sum res^2, sum b^2, max |res|, max |b|), (sum smoke, 0, 0, 0),
// with res = b - A phi the true residual of the solve.
kernel void sp_stats(constant SpUni &u [[buffer(0)]],
                     device const uchar *wall [[buffer(29)]],
                     device const uint *nbr [[buffer(2)]],
                     device const float *s1 [[buffer(12)]], device const float *phi [[buffer(14)]],
                     device const float *rhs [[buffer(15)]], device float4 *out [[buffer(19)]],
                     uint tid [[thread_position_in_threadgroup]], uint slot [[threadgroup_position_in_grid]]) {
    threadgroup float tg[8];
    float rr = 0.0f, bb = 0.0f, rm = 0.0f, bm = 0.0f, ms = 0.0f;
    for (uint h = 0u; h < 2u; ++h) {
        uint i = (slot << 9) | (tid + 256u * h);
        float res = rhs[i] - sp_l0_row(u, wall, nbr, s1, phi, slot, sp_lcell(i & 511u, 3u), sp_rho_at(u, s1, i), true).z;
        rr += res * res;
        bb += rhs[i] * rhs[i];
        ms += s1[i];
        rm = max(rm, abs(res)); bm = max(bm, abs(rhs[i]));
    }
    rm = simd_max(rm); bm = simd_max(bm);
    threadgroup float mx[16];
    if ((tid & 31u) == 0u) { mx[tid >> 5] = rm; mx[8u + (tid >> 5)] = bm; }
    float srr = sp_tg_sum(rr, tg, tid);
    float sbb = sp_tg_sum(bb, tg, tid);
    float sms = sp_tg_sum(ms, tg, tid);
    if (tid != 0u) return;
    for (uint k = 0u; k < 8u; ++k) {
        rm = max(rm, mx[k]);
        bm = max(bm, mx[8u + k]);
    }
    out[2u * slot] = float4(srr, sbb, rm, bm);
    out[2u * slot + 1u] = float4(sms, 0.0f, 0.0f, 0.0f);
}
