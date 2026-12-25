// AetherVol D3 staggered MAC transport on the sparse pool. Each cell owns its negative-axis
// faces: u0[i] sits at x = i (between cells i-1 and i), v0 at y = j, w0 at z = k. A face across a
// wall holds 0; a +face into an inactive brick or an open domain face is not stored and reads
// as the cell's own -face (zero-gradient outflow). Smoke and temperature move by a conservative
// flux-limited (van Leer) Lax-Wendroff update, so closed-box mass changes only by rounding;
// velocity moves by RK2 semi-Lagrangian advection. The projection matches its divergence and
// gradient to the operator in pathtrace_sparse_mgpcg.metal.inc, which is what makes the
// baroclinic torque grad(rho) x grad(pi) / rho^2 appear without any explicit kick.

inline float2 sp_vl(float2 a, float2 b) {
    float2 ab = a * b;
    float2 den = select(a + b, float2(1.0f), ab <= 0.0f);
    return select(2.0f * ab / den, float2(0.0f), ab <= 0.0f);
}

// Flux through the face between cells m1 | p0 at Courant number c (cells per tick).
inline float2 sp_flux(float c, float2 m2, float2 m1, float2 p0, float2 p1) {
    bool pos = c >= 0.0f;
    float2 su = pos ? m1 : p0, suu = pos ? m2 : p1, sd = pos ? p0 : m1;
    return c * (su + 0.5f * (1.0f - abs(c)) * sp_vl(su - suu, sd - su));
}

inline float2 sp_fetch2(constant SpUni &u, device const uint *page, device const float *a, device const float *b, int3 g) {
    return float2(sp_fetch(u, page, a, g, 0.0f), sp_fetch(u, page, b, g, 0.0f));
}

// Face velocity on the + side of a cell along `ax` (see the header for the unstored cases).
inline float sp_face_plus(device const uint *nbr, device const float *vel, uint gid, uint ax, float own) {
    uint n = sp_nbr_cell(nbr, gid >> 9, sp_cell_lc(gid), 3u, 2u * ax + 1u);
    return n == SP_WALL ? 0.0f : (n >= SP_CODE ? own : vel[n]);
}

// Also leaves the cell-centred velocity in free scratch (rhs, ap, u1) for mac_mid.
kernel void mac_adv_scalar(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                           device const uint *nbr [[buffer(2)]], device const uint *bco [[buffer(3)]],
                           device const float *u0 [[buffer(4)]], device const float *v0 [[buffer(5)]],
                           device const float *w0 [[buffer(6)]], device const float *s0 [[buffer(10)]],
                           device const float *t0 [[buffer(11)]], device float *s1 [[buffer(12)]],
                           device float *t1 [[buffer(13)]], device float *cu [[buffer(15)]],
                           device float *cv [[buffer(19)]], device float *cw [[buffer(7)]],
                           uint gid [[thread_position_in_grid]]) {
    if ((gid >> 9) >= u.stride) return;
    int3 g = sp_cell_g(bco, gid);
    float k = u.dt / u.h;
    float2 c0 = float2(s0[gid], t0[gid]), acc = c0;
    for (uint ax = 0u; ax < 3u; ++ax) {
        device const float *vel = ax == 0u ? u0 : (ax == 1u ? v0 : w0);
        int3 e = int3(ax == 0u, ax == 1u, ax == 2u);
        float2 m2 = sp_fetch2(u, page, s0, t0, g - 2 * e), m1 = sp_fetch2(u, page, s0, t0, g - e);
        float2 p1 = sp_fetch2(u, page, s0, t0, g + e), p2 = sp_fetch2(u, page, s0, t0, g + 2 * e);
        float um = vel[gid];
        float up = sp_face_plus(nbr, vel, gid, ax, um);
        acc -= sp_flux(up * k, m1, c0, p1, p2) - sp_flux(um * k, m2, m1, c0, p1);
        device float *cc = ax == 0u ? cu : (ax == 1u ? cv : cw);
        cc[gid] = 0.5f * (um + up);
    }
    s1[gid] = acc.x;
    t1[gid] = acc.y;
}

// Cell-centred velocity at x (cell units): one set of page lookups for all three components.
inline float3 sp_vel(constant SpUni &u, device const uint *page, device const float *cu,
                     device const float *cv, device const float *cw, float3 x) {
    float3 q = x - 0.5f, fl = floor(q), t = q - fl;
    int3 dm = sp_cdim(u) - 1;
    int3 a = clamp(int3(fl), int3(0), dm), b = clamp(int3(fl) + 1, int3(0), dm);
    float3 acc = float3(0.0f);
    bool one = all((a >> 3) == (b >> 3));
    uint s = one ? page[sp_page_lin(u, uint3(a) >> 3)] : 0u;
    if (one && s == SP_NONE) return acc;
    for (uint k = 0u; k < 8u; ++k) {
        int3 g = int3((k & 1u) ? b.x : a.x, (k & 2u) ? b.y : a.y, (k & 4u) ? b.z : a.z);
        uint i = one ? ((s << 9) | sp_local(uint3(g) & 7u, 3u)) : sp_cell_index(u, page, g);
        float3 w3 = select(1.0f - t, t, bool3((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u));
        if (i != SP_NONE) acc += (w3.x * w3.y * w3.z) * float3(cu[i], cv[i], cw[i]);
    }
    return acc;
}

// RK2 midpoint velocity at each cell centre, v(x_c - dt/2 v(x_c)), into scratch (r, z, p).
kernel void mac_mid(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                    device const uint *bco [[buffer(3)]], device const float *cu [[buffer(15)]],
                    device const float *cv [[buffer(19)]], device const float *cw [[buffer(7)]],
                    device float *mu [[buffer(16)]], device float *mv [[buffer(17)]],
                    device float *mw [[buffer(18)]], uint gid [[thread_position_in_grid]]) {
    if ((gid >> 9) >= u.stride) return;
    float3 xc = float3(sp_cell_g(bco, gid)) + 0.5f;
    float3 vc = float3(cu[gid], cv[gid], cw[gid]);
    float3 vm = sp_vel(u, page, cu, cv, cw, clamp(xc - 0.5f * (u.dt / u.h) * vc, 0.0f, float3(sp_cdim(u))));
    mu[gid] = vm.x;
    mv[gid] = vm.y;
    mw[gid] = vm.z;
}

// u* = RK2 semi-Lagrangian advection of u0 plus Boussinesq buoyancy and gravity on v. With
// SP_HYDRO gravity acts on rho - rho_l, so pi is the perturbation from the ambient hydrostatic
// column and an open or inactive face at pi = 0 stays in equilibrium.
kernel void mac_adv_vel(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                        device const uint *nbr [[buffer(2)]], device const uint *bco [[buffer(3)]],
                        device const float *u0 [[buffer(4)]], device const float *v0 [[buffer(5)]],
                        device const float *w0 [[buffer(6)]], device float *u1 [[buffer(7)]],
                        device float *v1 [[buffer(8)]], device float *w1 [[buffer(9)]],
                        device const float *s1 [[buffer(12)]], device const float *t1 [[buffer(13)]],
                        device const float *cu [[buffer(16)]], device const float *cv [[buffer(17)]],
                        device const float *cw [[buffer(18)]], uint gid [[thread_position_in_grid]]) {
    uint slot = gid >> 9;
    if (slot >= u.stride) return;
    uint3 lc = sp_cell_lc(gid);
    float3 g = float3(sp_cell_g(bco, gid));
    float3 hi = float3(sp_cdim(u));
    float k = u.dt / u.h;
    for (uint ax = 0u; ax < 3u; ++ax) {
        device float *out = ax == 0u ? u1 : (ax == 1u ? v1 : w1);
        device const float *src = ax == 0u ? u0 : (ax == 1u ? v0 : w0);
        uint nm = sp_nbr_cell(nbr, slot, lc, 3u, 2u * ax);
        if (nm == SP_WALL) { out[gid] = 0.0f; continue; }
        float3 x = g + 0.5f;
        x[ax] = g[ax];
        // Midpoint velocity at the face: the mean of the two cell-centred midpoint velocities.
        uint jm = nm >= SP_CODE ? gid : nm;
        float3 vm = 0.5f * (float3(cu[gid], cv[gid], cw[gid]) + float3(cu[jm], cv[jm], cw[jm]));
        float3 xb = clamp(x - k * vm, 0.0f, hi);
        float3 q = xb - 0.5f;
        q[ax] = xb[ax];
        float val = sp_trilerp(u, page, src, q, 0.0f);
        if (ax == 1u) {
            uint j = nm >= SP_CODE ? gid : nm;
            float sf = 0.5f * (s1[gid] + s1[j]), tf = 0.5f * (t1[gid] + t1[j]);
            float g = u.gravity;
            if (u.flags & SP_HYDRO) g *= 1.0f - 2.0f * u.rho_l / (sp_rho_at(u, s1, gid) + sp_rho_at(u, s1, j));
            val += u.dt * (u.buoy_s * sf + u.buoy_t * tf - g);
        }
        out[gid] = val;
    }
}

// Dirichlet data supplied by the exterior solve. On the physical edge the clamped
// page carries the coarse pressure just outside the impact box.
inline float sp_boundary_phi(constant SpUni &u, device const uint *bco, device const float *bg,
                             uint slot, uint d, uint n) {
    uint3 b = sp_unpack(bco[slot]);
    if (n == SP_NONE) return bg[sp_page_across(u, b, d)];
    return (u.flags & SP_IMPACT) ? bg[sp_page_lin(u, b)] : 0.0f;
}

// Both sides of the projection must use the same unprojected normal.
// A hole in sparse support still exchanges with the ambient reservoir.
inline float sp_open_predictor(constant SpUni &u, device const float *outer,
                               uint slot, uint3 lc, uint ax, uint n) {
    return n == SP_OPEN && !u.mode ? outer[sp_outer_index(slot,lc,ax)] : sp_wind(u)[ax];
}

// b = h Sdiv - sum(u*_+ - u*_-) + sum over Dirichlet faces of beta * phi_bg.
kernel void mac_rhs(constant SpUni &u [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                    device const uint *bco [[buffer(3)]], device const float *u1 [[buffer(7)]],
                    device const float *v1 [[buffer(8)]], device const float *w1 [[buffer(9)]],
                    device const float *s1 [[buffer(12)]], device const float *t1 [[buffer(13)]],
                    device float *rhs [[buffer(15)]], device const float *bg [[buffer(25)]],
                    device const uchar *wall [[buffer(29)]], device const float *outer [[buffer(27)]],
                    uint gid [[thread_position_in_grid]]) {
    uint slot = gid >> 9;
    if (slot >= u.stride) return;
    uint3 lc = sp_cell_lc(gid);
    bool impact = (u.flags & SP_IMPACT) != 0u;
    if (impact && (s1[gid] <= 0.0f || (u.mode && (wall[gid] & 128u)))) { rhs[gid] = 0.0f; return; }
    float div = 0.0f;
    for (uint ax = 0u; ax < 3u; ++ax) {
        device const float *vel = ax == 0u ? u1 : (ax == 1u ? v1 : w1);
        float um = vel[gid];
        bool closed = impact && ((wall[gid] >> (2*ax+1)) & 1u);
        uint n = sp_nbr_cell(nbr,slot,lc,3u,2*ax+1);
        float up = n < SP_CODE ? vel[n] : (impact ? sp_open_predictor(u,outer,slot,lc,ax,n) : um);
        div += (closed || n == SP_WALL ? 0.f : up) - um;
    }
    float dir = 0.0f;
    for (uint d = 0u; d < 6u; ++d) {
        uint n = sp_nbr_cell(nbr, slot, lc, 3u, d);
        if (impact && ((wall[gid] >> d) & 1u)) continue;
        if (n == SP_NONE || n == SP_OPEN) dir += sp_boundary_phi(u, bco, bg, slot, d, n);
    }
    if (dir != 0.0f) {
        float ri = sp_rho_at(u,s1,gid);
        dir = impact ? dir * sp_boundary_beta(u,ri) : dir / ri;
    }
    float expansion = impact ? t1[gid] : (u.sdiv_t != 0.0f ? u.h * u.sdiv_t * t1[gid] : 0.0f);
    rhs[gid] = expansion - div + dir;
}

// u0 = u* - beta (phi_i - phi_n) on each owned face; walls hold 0.
kernel void mac_grad(constant SpUni &u [[buffer(0)]],
                     device const uchar *wall [[buffer(29)]],
                     device float *outer [[buffer(27)]], device const uint *nbr [[buffer(2)]],
                     device const uint *bco [[buffer(3)]], device float *u0 [[buffer(4)]],
                     device float *v0 [[buffer(5)]], device float *w0 [[buffer(6)]],
                     device const float *u1 [[buffer(7)]], device const float *v1 [[buffer(8)]],
                     device const float *w1 [[buffer(9)]], device const float *s1 [[buffer(12)]],
                     device const float *phi [[buffer(14)]], device const float *bg [[buffer(25)]],
                     uint gid [[thread_position_in_grid]]) {
    uint slot = gid >> 9;
    if (slot >= u.stride) return;
    uint3 lc = sp_cell_lc(gid);
    float ri = sp_rho_at(u, s1, gid), pi = phi[gid];
    bool vd = (u.flags & SP_VARRHO) != 0u;
    for (uint ax = 0u; ax < 3u; ++ax) {
        device float *out = ax == 0u ? u0 : (ax == 1u ? v0 : w0);
        device const float *src = ax == 0u ? u1 : (ax == 1u ? v1 : w1);
        uint n = sp_nbr_cell(nbr, slot, lc, 3u, 2u * ax);
        if (u.flags & SP_IMPACT) {
            uint d = 2u * ax + 1u;
            uint np = sp_nbr_cell(nbr, slot, lc, 3u, d);
            if (np >= SP_CODE) {
                // A +face on an open boundary has no owning neighbour. Store it on
                // this brick; transport and the CFL reduction consume this same flux.
                outer[sp_outer_index(slot, lc, ax)] = (np == SP_WALL || ((wall[gid] >> d) & 1u)) ? 0.0f :
                    sp_open_predictor(u,outer,slot,lc,ax,np) - (sp_boundary_phi(u, bco, bg, slot, d, np) - pi) * sp_boundary_beta(u,ri);
            }
            if ((wall[gid] >> (ax*2u)) & 1u) { out[gid] = 0.0f; continue; }
        }
        if (n == SP_WALL) { out[gid] = 0.0f; continue; }
        float b, pn;
        if (n >= SP_CODE) {
            b = sp_boundary_beta(u,ri);
            pn = sp_boundary_phi(u, bco, bg, slot, 2u * ax, n);
        } else {
            b = vd ? 2.0f / (ri + sp_rho(u, s1[n])) : 1.0f;
            pn = phi[n];
        }
        out[gid] = src[gid] - b * (pi - pn);
    }
}
