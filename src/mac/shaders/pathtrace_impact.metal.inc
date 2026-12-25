// Moist, low-Mach D3 extension. Physical SI except enthalpy in kJ. The dry
// carrier includes the CO2 fraction of CH4 + 2 O2 -> CO2 + 2 H2O. Its effective
// cp and gas constant use the dry-air approximation. No surrogate sphere sources.
struct Impact {
    SpUni u, other;
    BsSparseInfo grid, peer;
    float4 ambient; // dry, total water, enthalpy, dust per m^3
    float4 origin;  // cluster centre + bell radius
    float4 axis;    // direction, axial speed
    float4 water;   // plate and header mass rates/m^3, water K, spray speed
    float4 gas;     // jet K, dust rate/m^3, confinement (1/s), seeded port clock
    float4 time;    // interval, effective inlet speed, ratio, step CFL
    float2 backing; // radius and standoff of an optional impermeable injector back face
    float4 bell[33]; // positions + kg m^-3 s^-1 per unit footprint
};
struct ImpactClock {
    float dt, elapsed, group, previous_far;
    uint speed[2], steps[2];
    float cfl, peak;
    uint failure, pending;
};
constant float IM_P = 101325.0f;
constant float IM_T0 = 373.15f;
constant float IM_LV = 2260.0f;
constant float IM_SETTLE = 0.22f;
inline float im_sat(float t) {
    float c = max(t - 273.15f, -100.0f);
    float e = min(IM_P - 1.0f, 610.94f * exp(17.625f * c / (243.04f + c)));
    return t >= IM_T0 ? 1.e8f : (287.05f / 461.5f) * e / (IM_P - e);
}
inline float im_cp(float4 q, float vapor) {
    return 1.005f * q.x + 4.184f * (q.y - vapor) + 1.86f * vapor + 0.8f * q.w;
}
inline float im_temp(float4 q, float vapor) {
    return IM_T0 + (q.z - IM_LV * vapor) / max(im_cp(q, vapor), 1.e-8f);
}
// Solve the enthalpy equality at q_v = min(q_t,q_sat(T)), not a latent-heat
// multiplier. The final temperature is recovered from exactly the stored H.
inline float4 im_phase(float4 q) {
    float vapor = q.y, t = im_temp(q, vapor);
    if (t < IM_T0 && q.y > q.x * im_sat(t)) {
        float lo = max(t, 150.0f), hi = min(IM_T0, im_temp(q, 0.0f));
        for (ushort k = 0; k < 17; ++k) {
            float mid = (lo + hi) * 0.5f;
            float v = min(q.y, q.x * im_sat(mid));
            if (im_temp(q, v) > mid) lo = mid; else hi = mid;
        }
        // Invert the same caloric law at the root. This also conditions the
        // boiling limit, where d q_sat / dT diverges.
        float d = 0.5f * (lo + hi) - IM_T0;
        vapor = clamp((q.z - im_cp(q, 0.0f) * d) / (IM_LV - 2.324f * d), 0.0f, q.y);
        t = im_temp(q, vapor);
    }
    float liquid = q.y - vapor;
    float vol = (287.05f * q.x + 461.5f * vapor) * t / IM_P + liquid / 1000.0f + q.w / 2600.0f;
    // Cell density is the transported mass per Eulerian volume, including
    // droplets and dust. Expansion, not an instantaneous mass reset, brings
    // it back to the equilibrium EOS density.
    return float4(t, liquid, q.x + q.y + q.w, vol);
}
inline float3 im_pos(constant Impact &a, int3 g) {
    return a.grid.origin_h.xyz + a.u.h * (float3(g) + 0.5f);
}
inline uint im_peer(constant Impact &a, device const uint *map, float3 p) {
    int3 g = int3(floor((p - a.peer.origin_h.xyz) / a.other.h));
    return any(g < 0) || any(g >= sp_cdim(a.other)) ? SP_NONE : sp_cell_index(a.other, map, g);
}
inline int3 im_lo(int3 fineBox, int3 farDim) { return (farDim - fineBox) / 2 * int3(1,0,1); }
inline bool im_owned(constant Impact &a, int3 g) {
    if (!a.u.mode) return true;
    int3 box = sp_cdim(a.other)/int(a.time.z);
    int3 rel = g - im_lo(box,sp_cdim(a.u));
    return any(rel < 0) || any(rel >= box);
}
inline bool im_solid(constant SpUni &u, device const uint *bits, int3 g) {
    if (g.y < 0) return true;
    if (any(g < 0) || any(g >= sp_cdim(u))) return false;
    uint i = uint(g.x) + u.dimx * (uint(g.y) + u.dimy * uint(g.z));
    return (bits[i >> 5] & (1u << (i & 31u))) != 0;
}
inline float3 im_vel(device const float *u, device const float *v, device const float *w, uint i) {
    return float3(u[i], v[i], w[i]);
}
inline float3 im_plus(device const uint *nbr, device const float *u, device const float *v,
                      device const float *w, device const float *outer, uint i) {
    return float3(sp_positive(nbr, u, outer, i, 0), sp_positive(nbr, v, outer, i, 1),
                  sp_positive(nbr, w, outer, i, 2));
}
// Always retain the previous support. A new slot starts with the exterior state.
// Allocate around the inlet before advection, even if the old plume is empty.
kernel void im_seed(constant Impact &a [[buffer(0)]], device const uint *page [[buffer(1)]],
                    device const float4 *ghost [[buffer(8)]], device const uchar *solid [[buffer(20)]],
                    device uint *flag [[buffer(26)]], uint j [[thread_position_in_grid]]) {
    uint3 b = uint3(j % a.u.bx, j / a.u.bx % a.u.by, j / (a.u.bx * a.u.by));
    float3 p = a.grid.origin_h.xyz + (float3(b) * 8.0f + 4.0f) * a.u.h;
    float guard = 12.0f * a.u.h;
    bool pad = length(p.xz) <= 10.0f + guard && p.y <= 13.0f + guard;
    float3 d = abs(p - a.origin.xyz);
    bool jet = (a.bell[0].w>0 || a.bell[13].w>0) && all(d <= (5.0f + a.origin.w + guard));
    jet |= a.backing.x > 0 && all(d <= a.backing.x + a.backing.y + guard);
    bool edge = any(b+1 == sp_bdim(a.u)) || b.x == 0 || b.z == 0;
    bool incoming = !a.u.mode && edge && ghost[j].x > 0 && abs(ghost[j].y - ghost[j].x * (a.ambient.y/a.ambient.x)) > 2.e-5f;
    flag[j] = uint(pad || jet || incoming || page[j] != SP_NONE || solid[64u*a.u.npages+j]);
}
kernel void im_grow(constant Impact &a [[buffer(0)]], device const uint *bco [[buffer(3)]],
                    device const float4 *q [[buffer(10)]],
                    device const uchar *wall [[buffer(21)]], device atomic_uint *flag [[buffer(26)]],
                    uint slot [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    bool live = false;
    for (uint k = 0; k < 2; ++k) {
        uint i = (slot << 9) | (tid + k * 256u);
        // Use mixing ratios: a pressure correction changes carrier density
        // without creating moisture, heat or dust.
        float4 delta = abs(q[i] - a.ambient * (q[i].x / a.ambient.x));
        // A potential-flow pressure change can extend across the whole
        // exterior. Refine the transported material and every solid surface.
        live |= (wall[i] & 64u) != 0 || delta.y > 2.e-5f || delta.z > 0.2f || delta.w > 1.e-6f;
    }
    threadgroup float tg[8];
    float n = sp_tg_sum(float(live), tg, tid);
    if (tid || n == 0.0f) return;
    int3 b = int3(sp_unpack(bco[slot]));
    for (int k = 0; k < 27; ++k) {
        int3 nb = b + int3(k % 3, (k / 3) % 3, k / 9) - 1;
        if (all(nb >= 0) && all(nb < int3(sp_bdim(a.u))))
            atomic_store_explicit(flag + sp_page_lin(a.u, uint3(nb)), 1u, memory_order_relaxed);
    }
}
// Allocate coarse overlap by projecting every live fine brick (including halo).
kernel void im_cover(constant Impact &a [[buffer(0)]], device const uint *bco [[buffer(3)]],
                     device atomic_uint *flag [[buffer(26)]], device const uint *blk [[buffer(28)]],
                     uint j [[thread_position_in_grid]]) {
    if (j >= blk[0]) return;
    int3 lo = int3(sp_unpack(bco[j]) * 8u);
    for (uint k = 0; k < 8; ++k) {
        int r = int(a.time.z);  // one coarse cell of pressure support outside the fine boundary
        int3 c = lo - r + (7+2*r) * int3(k & 1u, (k >> 1u) & 1u, k >> 2u);
        c.y = max(0,c.y);
        float3 fp = (im_pos(a, c) - a.peer.origin_h.xyz) / (8.0f * a.other.h);
        atomic_store_explicit(flag + sp_page_lin(a.other, uint3(fp)), 1u, memory_order_relaxed);
    }
}
// Infinitesimally thin injector backing. The pressure stencil and both
// flux owners must agree even under an oblique, moving bore: evaluate the
// segment from the lower-index cell, with a half-open sign convention.
inline uint im_inlet_mask(constant Impact &a, int3 g) {
    float3 c = im_pos(a,g) - a.origin.xyz;
    if (a.backing.x <= 0 || any(abs(c) > a.backing.x + a.backing.y + a.u.h)) return 0;
    float3 axis = a.axis.xyz;
    float back = a.backing.y;
    uint mask = 0;
    for (uint d = 0; d < 6; ++d) {
        uint ax = d >> 1;
        float dh = a.u.h * axis[ax];
        if (dh == 0.0f) continue;
        int3 e = sp_dir(ax*2+1);
        float3 p = im_pos(a, g - ((d & 1) ? int3(0) : e)) - a.origin.xyz;
        float z = dot(p,axis) + back;
        if ((z >= 0.0f) == (z+dh >= 0.0f)) continue;
        p[ax] -= a.u.h*z/dh;
        if (length(p+axis*back) <= a.backing.x) mask |= 1u << d;
    }
    return mask;
}
kernel void im_move(constant Impact &a [[buffer(0)]], device const uint *bco [[buffer(3)]],
                    device float *u [[buffer(4)]], device float *v [[buffer(5)]], device float *w [[buffer(6)]],
                    device const float *pu [[buffer(7)]], device const float *pv [[buffer(8)]],
                    device const float *pw [[buffer(9)]], device const float4 *src [[buffer(10)]],
                    device float4 *dst [[buffer(11)]], device const uint *map [[buffer(16)]],
                    device const float4 *pq [[buffer(17)]], device const float *oldOuter [[buffer(18)]],
                    device const uint *bits [[buffer(20)]], device uchar *wall [[buffer(21)]], device float4 *ledger [[buffer(24)]],
                    device float *outer [[buffer(27)]], device const uint *old [[buffer(29)]],
                    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int3 g = sp_cell_g(bco, i);
    uint os = old[sp_page_lin(a.u, uint3(g) >> 3)];
    uint mask = im_solid(a.u, bits, g) ? 127u : 0u;
    if (!mask)
        for (uint d = 0; d < 6; ++d)
            mask |= uint(im_solid(a.u, bits, g + sp_dir(d))) << d;
    mask |= im_inlet_mask(a,g);
    wall[i] = uchar(mask);
    uint peer = (a.u.mode == 0 && os == SP_NONE) ? im_peer(a, map, im_pos(a,g)) : SP_NONE;
    float3 wind = a.grid.ambient.xyz;
    float3 vel = os != SP_NONE ? im_vel(u,v,w,i) : (peer == SP_NONE ? wind : im_vel(pu,pv,pw,peer));
    dst[i] = os != SP_NONE ? src[(os << 9) | (i & 511u)] : (peer == SP_NONE ? a.ambient : pq[peer]);
    // Activation brings ambient (or coarse) inventory into the Eulerian
    // control volume. Account for it separately from true source and flux.
    float4 carried = (os == SP_NONE && !(mask & 64u) && im_owned(a,g)) ? dst[i] : float4(0);
    carried = simd_sum(carried);
    if (!lane) ledger[16u*a.u.cap + (i>>5)] += carried;
    u[i] = (mask & 1u) ? 0.0f : vel.x;
    v[i] = (mask & 4u) ? 0.0f : vel.y;
    w[i] = (mask & 16u) ? 0.0f : vel.z;
    uint3 c = uint3(g) & 7u;
    for (uint ax = 0; ax < 3; ++ax) if (c[ax] == 7u) {
        float face = os == SP_NONE ? wind[ax] : oldOuter[sp_outer_index(os,c,ax)];
        outer[sp_outer_index(i >> 9, c, ax)] = (mask >> (2*ax+1)) & 1u ? 0.0f : face;
    }
}

// Multidimensional FV bound includes both outgoing faces when flow diverges,
// the largest per-axis speed and relative particle settling.
kernel void im_speed(constant Impact &a [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                     device const float *u [[buffer(4)]], device const float *v [[buffer(5)]],
                     device const float *w [[buffer(6)]], device const float *outer [[buffer(27)]],
                     device atomic_uint *counter [[buffer(30)]], uint i [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float3 m = im_vel(u,v,w,i), p = im_plus(nbr,u,v,w,outer,i);
    float3 rate = max(max(abs(p), abs(m)), max(p, 0.0f) + max(-m, 0.0f));
    float speed = simd_max(rate.x + rate.y + rate.z + IM_SETTLE);
    if (!lane) atomic_fetch_max_explicit(counter + 4u + a.u.mode, as_type<uint>(speed), memory_order_relaxed);
}
kernel void im_begin(device ImpactClock *c [[buffer(30)]]) {
    if (c->pending) c->failure |= 1u;
    c->dt = c->group = c->elapsed = c->cfl = c->peak = 0.0f;
    c->steps[0] = c->steps[1] = c->speed[0] = c->speed[1] = 0u;
    c->pending = 1u;
}
kernel void im_tick(constant Impact &a [[buffer(0)]], device uint *blk [[buffer(28)]],
                    device ImpactClock *c [[buffer(30)]]) {
    bool far = a.u.mode != 0;
    float rate = as_type<float>(c->speed[a.u.mode]);
    c->peak = max(rate, c->peak);
    float h = a.u.h;
    if (far) {
        c->dt = c->group;
        if (c->dt > 0) c->previous_far = c->dt;
        c->group = 0.0f;
    } else {
        float speed = max(max(rate, a.time.y), as_type<float>(c->speed[1]) * (3.0f / a.time.z));
        float left = max(a.time.x - c->elapsed, 0.0f);
        c->dt = left / max(1.0f, ceil(left * speed / (a.time.w * h)));
        if (left > 0 && !(c->elapsed+c->dt > c->elapsed)) c->failure |= 1u;
        c->group += c->dt;
        c->elapsed = c->dt == left ? a.time.x : c->elapsed + c->dt;
        c->pending = uint(c->elapsed < a.time.x);
    }
    c->speed[a.u.mode] = 0u;
    if (c->dt > 0) {
        c->steps[a.u.mode]++;
        c->cfl = max(c->cfl, rate * c->dt / h);
        if (c->cfl > a.time.w + 1.e-4f) c->failure |= 2u;
    }
    sp_dispatch_sizes(blk, c->dt > 0 ? blk[0] : 0u);
}
kernel void im_restore(device uint *blk [[buffer(28)]]) { sp_dispatch_sizes(blk, blk[0]); }

// FV flux in cell units. One common reconstruction on both sides of a face.
// minmod limits positive outgoing mass to 1.5 times donor mass; CFL <= .64.
inline float4 im_face(float vel, float k, float4 left, float4 right, float4 ll, float4 rr, bool vertical) {
    float4 c = float4(vel) * k;
    if (vertical) c.w -= IM_SETTLE * k;
    bool4 pos = c >= 0.0f;
    float4 up = select(right, left, pos);
    float4 a = up - select(rr, ll, pos), b = select(left, right, pos) - up;
    float4 slope = select(float4(0), copysign(min(abs(a),abs(b)),a), a*b > 0.0f);
    return c * (up + 0.5f * (1.0f - abs(c)) * slope);
}
inline float4 im_fetch(constant Impact &a, device const uint *page, device const float4 *q,
                       device const float4 *ghost, int3 g, float4 fallback) {
    if (any(g < 0) || any(g >= sp_cdim(a.u))) return fallback;
    uint pg = sp_page_lin(a.u, uint3(g) >> 3);
    uint s = page[pg];
    if (s == SP_NONE) return a.u.mode ? a.ambient : ghost[pg];
    return q[(s << 9) | sp_local(uint3(g) & 7u, 3u)];
}
struct ImRegister {
    float4 amount;
    float coverage, volume, normal;
    float4 exterior;
};
static_assert(sizeof(ImRegister)==48, "BsImpactFaceBytes");
inline uint im_area(int3 dim, uint ax) { return uint(dim[(ax+1)%3] * dim[(ax+2)%3]); }
inline uint im_plane_offset(int3 dim, uint d) {
    uint ax = d >> 1;
    uint base = ax == 0 ? 0 : 2 * im_area(dim,0) + (ax == 2 ? 2 * im_area(dim,1) : 0);
    return base + (d & 1) * im_area(dim,ax);
}
inline uint im_reg_id(int3 dim, int3 g, uint ax) {
    uint j = (ax + 1) % 3, k = (ax + 2) % 3;
    if (uint(g[j]) >= uint(dim[j]) || uint(g[k]) >= uint(dim[k]) || (g[ax] != 0 && g[ax] != dim[ax]))
        return SP_NONE;
    uint d = 2 * ax + uint(g[ax] != 0);
    return im_plane_offset(dim,d) + uint(g[j] + dim[j]*g[k]);
}
// A brick spans several coarse cells, and at a corner it sees multiple
// faces. Return the donor that will actually be debited by the register.
inline float4 im_donor(constant Impact &a, device const ImRegister *reg, int3 g, uint ax,
                        float4 fallback) {
    if (a.u.mode || uint(g[ax])<uint(sp_cdim(a.u)[ax])) return fallback;
    int r=int(a.time.z);
    int3 box=sp_cdim(a.u)/r, at=g/r;
    at[ax]=g[ax]<0 ? 0 : box[ax];
    return reg[im_reg_id(box,at,ax)].exterior;
}

// Reflux at the fixed nesting boundary. One owner per coarse face integrates
// the same upwind fine flux across r*r fine faces for all fine substeps. Coverage
// handles incomplete bricks. Momentum sees the time-averaged volume flux.
kernel void im_register(constant Impact &a [[buffer(0)]], device const uint *page [[buffer(1)]],
                        device const uint *nbr [[buffer(2)]], device const float *u [[buffer(4)]],
                        device const float *v [[buffer(5)]], device const float *w [[buffer(6)]],
                        device ImRegister *reg [[buffer(7)]], device const float4 *ghost [[buffer(8)]],
                        device const float *fu [[buffer(22)]], device const float *fv [[buffer(23)]],
                        device const float *fw [[buffer(20)]],
                        device const uint *farPage [[buffer(9)]], device const float4 *farQ [[buffer(14)]],
                        device const float4 *q [[buffer(10)]], device const uchar *wall [[buffer(21)]],
                        device const float *outer [[buffer(27)]], device const ImpactClock *c [[buffer(30)]],
                        uint i [[thread_position_in_grid]]) {
    if (c->dt == 0.0f) return;
    int r = int(a.time.z);
    int3 dim = sp_cdim(a.u)/r;
    uint d = 0;
    while (d < 5 && i >= im_plane_offset(dim,d+1)) ++d;
    uint ix = i - im_plane_offset(dim,d), ax = d >> 1, j = (ax + 1) % 3, k = (ax + 2) % 3;
    bool pos = d & 1;
    int3 g;
    g[ax] = pos ? sp_cdim(a.u)[ax] - 1 : 0;
    g[j] = int(ix % uint(dim[j])) * r;
    g[k] = int(ix / uint(dim[j])) * r;
    ImRegister f = c->group == c->dt ? ImRegister{} : reg[i];
    int3 donor = g/r + im_lo(dim,sp_cdim(a.other)) + sp_dir(d);
    uint donorId = donor.y<0 ? SP_NONE : sp_cell_index(a.other,farPage,donor);
    f.exterior = donorId==SP_NONE ? a.ambient : farQ[donorId];
    int3 next = donor + (pos ? sp_dir(d) : int3(0));
    uint upstream = next.y<0 ? SP_NONE : sp_cell_index(a.other,farPage,next);
    f.normal = upstream==SP_NONE ? a.grid.ambient[ax] : im_vel(fu,fv,fw,upstream)[ax];
    int3 last = g + r - 1; last[ax] = g[ax];
    if (page[sp_page_lin(a.u, uint3(g) >> 3)] == SP_NONE && all((last >> 3) == (g >> 3))) {
        reg[i] = f; return;
    }
    float area = 1.0f / float(r * r);
    device const float *vel = ax == 0 ? u : (ax == 1 ? v : w);
    for (int l = 0; l < r*r; ++l) {
        int3 h = g;
        h[j] += l%r; h[k] += l/r;
        uint n = sp_cell_index(a.u,page,h);
        if (n == SP_NONE) continue;
        if (c->group == c->dt) f.coverage += area;
        if ((wall[n] >> d) & 1) continue;
        float s = pos ? sp_positive(nbr,vel,outer,n,ax) : vel[n];
        float4 bg = f.exterior;
        float4 inside = im_fetch(a,page,q,ghost,h - sp_dir(d),bg);
        float4 flow = pos ? im_face(s, c->dt/a.u.h, q[n],bg,inside,bg, ax==1)
                          : im_face(s, c->dt/a.u.h, bg,q[n],bg,inside, ax==1);
        f.amount += flow * (area / float(r));
        f.volume += area * s * c->dt;
    }
    reg[i] = f;
}
inline float4 im_reflux(device const ImRegister *reg, int3 dim, int3 g, uint ax, float4 flux) {
    uint j = im_reg_id(dim,g,ax);
    if (j == SP_NONE) return flux;
    return flux * (1.0f - saturate(reg[j].coverage)) + reg[j].amount;
}
