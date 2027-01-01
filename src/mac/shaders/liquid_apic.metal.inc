// Staggered full-particle APIC on the sparse pressure pool. Grid coordinates
// include two low ghost cells. Distance is in cells; q = p dt/(rho h) and
// all velocity fields are in m/s. A face belongs to its right-hand cell.
constant float LIQUID_SOLID = 4.0f;
struct LiquidFaces {
    packed_float3 before, star, area, wall;
};
inline int3 liquid_coord(device const uint *bco, uint i) {
    return int3(8*sp_unpack(bco[i >> 9]) + sp_lcell(i & 511u, 3u));
}
inline uint liquid_adj(device const uint *nbr, uint i, uint d) {
    return sp_nbr_cell(nbr, i >> 9, sp_lcell(i & 511u, 3u), 3u, d);
}
inline float liquid_weight(float x) {
    float a = abs(x), t = max(1.5f-a, 0.0f);
    return a < 0.5f ? 0.75f - a*a : 0.5f*t*t;
}
inline float liquid_weight(float3 x) {
    return liquid_weight(x.x)*liquid_weight(x.y)*liquid_weight(x.z);
}
inline int3 liquid_tap(uint k) {
    return int3(int(k%3), int((k/3)%3), int(k/9)) - 1;
}
inline float3 liquid_affine(LiquidParticle p, uint a) {
    return a == 0 ? float3(p.cx) : (a == 1 ? float3(p.cy) : float3(p.cz));
}

kernel void liquid_p2g(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                       device const uint *bco [[buffer(3)]], constant LiquidParams &l [[buffer(4)]],
                       device const LiquidParticle *particles [[buffer(5)]], device const uint2 *pairs [[buffer(6)]],
                       device const uint2 *range [[buffer(9)]], device const LiquidSolid *solids [[buffer(10)]],
                       device LiquidFaces *faces [[buffer(11)]], device float *phi [[buffer(13)]],
                       device uint *support [[buffer(18)]], uint i [[thread_position_in_grid]]) {
    int3 g = liquid_coord(bco,i), cell = g-2;
    float3 m = 0.0f, mv = 0.0f;
    float d2 = 4.0f;
    for (uint k = 0; k < 27; ++k) {
        uint n = liquid_neighbor(u,page,g+liquid_tap(k));
        if (n >= SP_CODE) continue;
        for (uint a = 0; a < 4; ++a) {
            uint2 r = range[4*n+a];
            for (uint j = r.x; j < r.y; ++j) {
                LiquidParticle p = particles[pairs[j].y];
                float3 delta = float3(g) + liquid_offset(a) - liquid_grid(l,p.pos);
                if (a == 3) {
                    d2 = min(d2,dot(delta,delta));
                } else {
                    float w = p.mass*liquid_weight(delta);
                    float v = float3(p.vel)[a];
                    if (l.solve.z > 0.0f) v += dot(liquid_affine(p,a),delta*u.h);
                    mv[a] += w*v;
                    m[a] += w;
                }
            }
        }
    }
    float3 base = select(float3(0),mv/max(m,1e-12f),m > 1e-12f);
    float3 area, wall;
    for (uint a = 0; a < 3; ++a) {
        float3 fp = l.originH.xyz + u.h*(float3(cell) + liquid_offset(a));
        float2 w = liquid_aperture(l,solids,cell,a,fp,u.h);
        area[a] = w.x;
        wall[a] = w.y;
    }
    bool inside = all(cell >= 0) && all(cell < int3(l.extentWalls.xyz));
    float dist = inside ? sqrt(d2) - l.fluid.y : 0.5f;
    float3 center = l.originH.xyz + u.h*(float3(cell)+0.5f);
    for (uint j = 0; j < l.solids && inside; ++j) {
        if (liquid_distance(solids[j],center,l.elapsed) < 0.0f) dist = LIQUID_SOLID;
    }
    phi[i] = dist;
    uint mask = uint(m.x > 1e-4f) | (uint(m.y > 1e-4f)<<1) | (uint(m.z > 1e-4f)<<2);
    if (!inside) {
        mask |= 16u;
        for (uint a = 0; a < 3; ++a) {
            uint w = uint(l.extentWalls.w) >> (2*a);
            if ((cell[a]<0 && (w&1u)) || (cell[a]>=int(l.extentWalls[a]) && (w&2u))) mask |= 8u;
        }
    }
    support[i] = dist == LIQUID_SOLID ? mask | 8u : mask;
    LiquidFaces f;
    f.before = base;
    f.star = select(wall,base + u.dt*l.gravityRho.xyz,area > 0.0f);
    f.area = area;
    f.wall = wall;
    faces[i] = f;
}

// A solid-centred pressure sample can still border a wet partial aperture.
// Extend the interface a single cell, reading an immutable distance field.
// Otherwise this cut acts like an atmospheric-pressure drain in a full tank.
kernel void liquid_cut_cells(device const uint *nbr [[buffer(2)]], device const LiquidFaces *f [[buffer(11)]],
                             device const float *raw [[buffer(13)]], device float *phi [[buffer(19)]],
                             uint i [[thread_position_in_grid]]) {
    float d = raw[i];
    if (d == LIQUID_SOLID) {
        d = 0.5f;
        for (uint k = 0; k < 6; ++k) {
            uint j = liquid_adj(nbr,i,k);
            if (j >= SP_CODE || raw[j] >= 0.0f) continue;
            if (float3(f[(k&1) ? j : i].area)[k>>1] > 0.0f) d = -0.5f;
        }
    }
    phi[i] = d;
}

inline bool3 liquid_supported(uint mask) {
    return (mask & uint3(1,2,4)) != 0u;
}

// Explicit Newtonian diffusion. CFL selection guarantees nu dt/h² <= 1/6.
// Read only the immutable P2G field while writing the predicted velocity.
kernel void liquid_diffuse(constant SpUni &u [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                           constant LiquidParams &l [[buffer(4)]], device LiquidFaces *f [[buffer(11)]],
                           device const uint *bco [[buffer(3)]], device const uint *support [[buffer(18)]],
                           uint i [[thread_position_in_grid]]) {
    int3 g = liquid_coord(bco,i)-2;
    float3 v = f[i].before, lap = 0;
    for (uint d = 0; d < 6; ++d) {
        uint j = liquid_adj(nbr,i,d);
        if (j >= SP_CODE) continue;
        float3 w = f[j].area;
        float3 n = mix(v,float3(f[j].wall),l.solve.w);
        // Zero shear at unsupported air samples. At a domain wall the
        // tangential ghost is also solid, even though its normal is not.
        float3 neighbor = select(v,float3(f[j].before),liquid_supported(support[j]));
        uint a = d>>1;
        int x = g[a] + ((d&1) ? 1 : -1);
        if ((x < 0 || x >= int(l.extentWalls[a])) && (uint(l.extentWalls.w) & (1u<<d))) {
            for (uint k = 0; k < 3; ++k) if (k != a) {
                n[k] = (1.0f-l.solve.w)*v[k];
                w[k] = 0.0f;
            }
        }
        lap += mix(n,neighbor,w) - v;
    }
    float mu = l.fluid.w*u.dt/(l.gravityRho.w*u.h*u.h);
    f[i].star = float3(f[i].star) + float3(f[i].area)*mu*lap;
}

// Overflow-safe Carreau-Yasuda viscosity (Carreau 1972 is a = 2):
//   mu(g) = mu_inf + (mu_0 - mu_inf) * (1 + (lambda * g)^a)^((n - 1) / a)
// Clamped to [0, mu_cap] so explicit diffusion stays strictly monotone even
// for shear-thickening (n > 1) fluids at arbitrarily large shear rates.
inline float liquid_carreau(float4 c, float a, float g, float mu_cap) {
    float m0 = c.x, mi = c.y, lam = c.z, n = c.w;
    if (!(g > 0.0f) || !(lam > 0.0f) || m0 == mi || n == 1.0f) return clamp(m0, 0.0f, mu_cap);
    if (!isfinite(g)) return n > 1.0f ? (m0 > mi ? mu_cap : 0.0f) : clamp(mi, 0.0f, mu_cap);
    float log_lg = log(lam) + log(g);
    float al = a * log_lg;
    float log_factor;
    if (al > 40.0f) {
        log_factor = (n - 1.0f) * log_lg;
    } else if (al < -40.0f) {
        log_factor = 0.0f;
    } else {
        log_factor = ((n - 1.0f) / a) * log(1.0f + exp(al));
    }
    if (log_factor > 80.0f) return m0 > mi ? mu_cap : 0.0f;
    float factor = log_factor < -80.0f ? 0.0f : exp(log_factor);
    float mu = mi + (m0 - mi) * factor;
    if (!isfinite(mu)) return (m0 > mi && n > 1.0f) ? mu_cap : clamp(mi, 0.0f, mu_cap);
    return clamp(mu, 0.0f, mu_cap);
}

inline float liquid_face_sample(device const LiquidFaces *f, device const uint *support,
                                uint c, uint a, float fallback, float no_slip) {
    float w = float3(f[c].area)[a];
    float solid_v = mix(fallback, float3(f[c].wall)[a], no_slip);
    float fluid_v = (support[c] & (1u << a)) ? float3(f[c].before)[a] : fallback;
    return mix(solid_v, fluid_v, w);
}

// Centered tangential difference (before dividing by h) of face component `a`
// at cell `c` along orthogonal axis `b != a`, matching CPU `viscosity.blood`.
inline float liquid_tdiff(device const uint *nbr, constant LiquidParams &l,
                          device const LiquidFaces *f, device const uint *support,
                          uint c, int3 g, uint a, uint b) {
    float w = float3(f[c].area)[a];
    float fc = w <= 0.0f ? float3(f[c].wall)[a] : float3(f[c].before)[a];
    float no_slip = l.solve.w;
    float refl = (1.0f - 2.0f * no_slip) * fc;
    uint walls = uint(l.extentWalls.w);
    float fm = fc, fp = fc;
    if (g[b] <= 0 && (walls & (1u << (2u * b)))) {
        fm = refl;
    } else {
        uint cm = liquid_adj(nbr, c, 2u * b);
        if (cm < SP_CODE) fm = liquid_face_sample(f, support, cm, a, fc, no_slip);
    }
    if (g[b] + 1 >= int(l.extentWalls[b]) && (walls & (1u << (2u * b + 1u)))) {
        fp = refl;
    } else {
        uint cp = liquid_adj(nbr, c, 2u * b + 1u);
        if (cp < SP_CODE) fp = liquid_face_sample(f, support, cp, a, fc, no_slip);
    }
    return 0.5f * (fp - fm);
}

// Per-cell effective dynamic viscosity mu(gamma_dot) from the symmetric
// strain-rate tensor D = 0.5 * (grad u + (grad u)^T), gamma_dot = sqrt(2 D:D).
kernel void liquid_viscosity(constant SpUni &u [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                             device const uint *bco [[buffer(3)]], constant LiquidParams &l [[buffer(4)]],
                             device const LiquidFaces *f [[buffer(11)]], device const float *phi [[buffer(13)]],
                             device float *mu_out [[buffer(16)]], device const uint *support [[buffer(18)]],
                             uint i [[thread_position_in_grid]]) {
    float mu_cap = l.carreauExtra.z;
    if (phi[i] >= 0.0f) {
        mu_out[i] = clamp(l.carreau.x, 0.0f, mu_cap);
        return;
    }
    int3 g = liquid_coord(bco, i) - 2;
    float inv_h = 1.0f / u.h;
    float grad[3][3];
    for (uint a = 0; a < 3; ++a) {
        uint ip = liquid_adj(nbr, i, 2u * a + 1u);
        bool lo_ok = ((support[i] & (1u << a)) != 0u) || float3(f[i].area)[a] <= 0.0f;
        bool hi_ok = ip < SP_CODE && (((support[ip] & (1u << a)) != 0u) || float3(f[ip].area)[a] <= 0.0f);
        float u_lo = float3(f[i].area)[a] <= 0.0f ? float3(f[i].wall)[a] : float3(f[i].before)[a];
        float u_hi = ip < SP_CODE ? (float3(f[ip].area)[a] <= 0.0f ? float3(f[ip].wall)[a] : float3(f[ip].before)[a]) : u_lo;
        grad[a][a] = (lo_ok && hi_ok) ? (u_hi - u_lo) * inv_h : 0.0f;
        for (uint b = 0; b < 3; ++b) {
            if (b == a) continue;
            float t0 = lo_ok ? liquid_tdiff(nbr, l, f, support, i, g, a, b) : 0.0f;
            float t1 = hi_ok ? liquid_tdiff(nbr, l, f, support, ip, g, a, b) : 0.0f;
            float t = (lo_ok && hi_ok) ? 0.5f * (t0 + t1) : (lo_ok ? t0 : (hi_ok ? t1 : 0.0f));
            grad[a][b] = t * inv_h;
        }
    }
    float dxy = 0.5f * (grad[0][1] + grad[1][0]);
    float dxz = 0.5f * (grad[0][2] + grad[2][0]);
    float dyz = 0.5f * (grad[1][2] + grad[2][1]);
    float d2 = grad[0][0]*grad[0][0] + grad[1][1]*grad[1][1] + grad[2][2]*grad[2][2]
             + 2.0f * (dxy*dxy + dxz*dxz + dyz*dyz);
    float gamma_dot = sqrt(max(2.0f * d2, 0.0f));
    mu_out[i] = liquid_carreau(l.carreau, l.carreauExtra.x, gamma_dot, mu_cap);
}

inline float liquid_face_mu(device const uint *nbr, device const float *phi,
                            device const float *mu_cell, uint i, uint a, thread bool &wet) {
    bool wi = phi[i] < 0.0f;
    uint im = liquid_adj(nbr, i, 2u * a);
    bool wm = im < SP_CODE && phi[im] < 0.0f;
    wet = wi || wm;
    if (wi && wm) return 0.5f * (mu_cell[i] + mu_cell[im]);
    return wm ? mu_cell[im] : mu_cell[i];
}

// Conservative explicit variable-viscosity diffusion: div(mu grad u) with
// symmetric staggered-face conductances bounded by mu_cap = rho h^2 / (6 dt).
// Reduces identically to `liquid_diffuse` when `mu_cell` is uniform.
kernel void liquid_diffuse_var(constant SpUni &u [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                               device const uint *bco [[buffer(3)]], constant LiquidParams &l [[buffer(4)]],
                               device LiquidFaces *f [[buffer(11)]], device const float *phi [[buffer(13)]],
                               device const float *mu_cell [[buffer(16)]], device const uint *support [[buffer(18)]],
                               uint i [[thread_position_in_grid]]) {
    int3 g = liquid_coord(bco, i) - 2;
    float3 v = f[i].before, flux = 0.0f, mu_i;
    bool wi[3];
    for (uint k = 0; k < 3; ++k) mu_i[k] = liquid_face_mu(nbr, phi, mu_cell, i, k, wi[k]);
    for (uint d = 0; d < 6; ++d) {
        uint j = liquid_adj(nbr, i, d);
        if (j >= SP_CODE) continue;
        float3 w = f[j].area;
        float3 n = mix(v, float3(f[j].wall), l.solve.w);
        float3 neighbor = select(v, float3(f[j].before), liquid_supported(support[j]));
        uint a = d >> 1;
        int x = g[a] + ((d & 1) ? 1 : -1);
        bool wall_ghost = (x < 0 || x >= int(l.extentWalls[a])) && ((uint(l.extentWalls.w) & (1u << d)) != 0u);
        for (uint k = 0; k < 3; ++k) {
            if (wall_ghost && k != a) {
                n[k] = (1.0f - l.solve.w) * v[k];
                w[k] = 0.0f;
            }
            float mk = mu_i[k];
            if (k == a) {
                uint c = (d & 1u) ? i : j;
                if (phi[c] < 0.0f) mk = mu_cell[c];
            } else if (!wall_ghost) {
                bool wj = false;
                float mj = liquid_face_mu(nbr, phi, mu_cell, j, k, wj);
                if (wi[k] && wj) mk = 0.5f * (mu_i[k] + mj);
                else if (!wi[k] && wj) mk = mj;
                else if (!wi[k]) mk = 0.5f * (mu_i[k] + mj);
            }
            flux[k] += mk * (mix(n[k], neighbor[k], w[k]) - v[k]);
        }
    }
    float scale = u.dt / (l.gravityRho.w * u.h * u.h);
    f[i].star = float3(f[i].star) + float3(f[i].area) * (scale * flux);
}

// Smooth for curvature only. A wall ghost imposes d(phi)/dn = cos(angle);
// the unsmoothed interface stays frozen for both ghost-fluid distance uses.
inline float liquid_sample_phi(device const float *src, device const uint *support,
                               uint i, uint j, float contact) {
    if (j >= SP_CODE) return src[i];
    if (support[j] & 8u) return src[i]-contact;
    return (support[j] & 16u) ? src[i] : src[j];
}
kernel void liquid_smooth(device const uint *nbr [[buffer(2)]], constant LiquidParams &l [[buffer(4)]],
                          device const float *src [[buffer(16)]], device float *dst [[buffer(17)]],
                          device const uint *support [[buffer(18)]], uint i [[thread_position_in_grid]]) {
    float s = 6.0f*src[i];
    for (uint d = 0; d < 6; ++d) {
        uint j = liquid_adj(nbr,i,d);
        s += liquid_sample_phi(src,support,i,j,l.contact);
    }
    dst[i] = s/12.0f;
}
kernel void liquid_normals(device const uint *nbr [[buffer(2)]], constant LiquidParams &l [[buffer(4)]],
                           device const float *phi [[buffer(16)]], device const uint *support [[buffer(18)]],
                           device float4 *normal [[buffer(23)]], uint i [[thread_position_in_grid]]) {
    float3 g = 0;
    for (uint a = 0; a < 3; ++a) {
        uint lo = liquid_adj(nbr,i,2*a), hi = liquid_adj(nbr,i,2*a+1);
        g[a] = liquid_sample_phi(phi,support,i,hi,l.contact) - liquid_sample_phi(phi,support,i,lo,l.contact);
    }
    normal[i] = float4(g * rsqrt(max(dot(g,g),1e-12f)),0.0f);
}
kernel void liquid_jump(constant SpUni &u [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                        constant LiquidParams &l [[buffer(4)]], device const uint *support [[buffer(18)]],
                        device float *jump [[buffer(22)]], device const float4 *normal [[buffer(23)]],
                        uint i [[thread_position_in_grid]]) {
    float k = 0.0f;
    for (uint d = 0; d < 6; ++d) {
        uint j = liquid_adj(nbr,i,d), a = d >> 1;
        float sign = (d & 1) ? 1.0f : -1.0f;
        float n = normal[i][a];
        if (j < SP_CODE) {
            if (!(support[j] & 24u)) n = normal[j][a];
            else if (support[j] & 8u) n = -sign*l.contact;
        }
        k += 0.5f*sign*n;
    }
    float rho = l.gravityRho.w;
    float cap = 0.5f*rho*u.h*u.h*u.h/(6.2831853f*u.dt*u.dt);
    jump[i] = min(l.fluid.x, cap)*clamp(k,-2.0f,2.0f)*u.dt/(rho*u.h*u.h);
}

inline float liquid_theta(float wet, float air) {
    return clamp(wet/(wet-air),0.01f,1.0f);
}
inline float liquid_flux(LiquidFaces f, uint a, float v) {
    return mix(float3(f.wall)[a],v,float3(f.area)[a]);
}

// -div(w grad q) = -div(w u* + (1-w) u_s). On an air face eliminate
// the ghost pressure: w/theta on the diagonal and w*q_IF/theta on RHS.
kernel void liquid_system(device const uint *nbr [[buffer(2)]], device const LiquidFaces *f [[buffer(11)]],
                          device float4 *matrix [[buffer(12)]], device const float *phi [[buffer(13)]],
                          device float *rhs [[buffer(15)]], device const float *jump [[buffer(22)]],
                          device atomic_uint *stats [[buffer(29)]], uint i [[thread_position_in_grid]]) {
    float4 row = 0;
    float b = 0, area = 0;
    if (phi[i] < 0.0f) {
        for (uint d = 0; d < 6; ++d) {
            uint j = liquid_adj(nbr,i,d), a = d >> 1;
            if (j >= SP_CODE) continue;
            LiquidFaces face = f[(d & 1) ? j : i];
            float w = float3(face.area)[a];
            b += ((d & 1) ? -1.0f : 1.0f)*liquid_flux(face,a,float3(face.star)[a]);
            area += w;
            if (phi[j] < 0.0f) {
                if (!(d & 1)) row[a] = w;
            } else {
                float t = liquid_theta(phi[i],phi[j]);
                row.w += w/t;
                b += (w/t)*mix(jump[i],jump[j],t);
            }
        }
    }
    if (area > 0.0f) {
        atomic_fetch_add_explicit(stats,1u,memory_order_relaxed);
        atomic_fetch_max_explicit(stats+4,~i,memory_order_relaxed);
        if (row.w > 0.0f) atomic_store_explicit(stats+3,1u,memory_order_relaxed);
    } else {
        row.w = -1.0f;
        b = 0.0f;
    }
    matrix[i] = row;
    rhs[i] = b;
}

// A completely sealed tank has no pressure reference. Remove the constant
// RHS mode in a fixed order, then pin the first active pressure to zero.
// The single workgroup returns immediately on a free surface.
kernel void liquid_gauge(constant SpUni &u [[buffer(0)]], device float4 *matrix [[buffer(12)]],
                         device float *rhs [[buffer(15)]], device const uint *stats [[buffer(29)]],
                         uint tid [[thread_position_in_threadgroup]]) {
    if (stats[3] || !stats[0]) return;
    threadgroup float tg[8];
    threadgroup float mean;
    uint n = 512*u.stride;
    float sum = 0.0f;
    for (uint i = tid; i < n; i += 256) sum += rhs[i];
    sum = sp_tg_sum(sum,tg,tid);
    if (!tid) mean = sum/float(stats[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += 256) {
        if (matrix[i].w < 0.0f) continue;
        rhs[i] -= mean;
        if (i == ~stats[4]) matrix[i].w = 1.0f;
    }
}

// Carry the pressure/body-force delta into the halo, not the affine
// velocity itself. This preserves rotations near unsupported air samples.
kernel void liquid_gradient(device const uint *nbr [[buffer(2)]], device const LiquidFaces *f [[buffer(11)]],
                            device const float *phi [[buffer(13)]], device const float *q [[buffer(14)]],
                            device const float *jump [[buffer(22)]], device float4 *out [[buffer(23)]],
                            uint i [[thread_position_in_grid]]) {
    float3 dv = float3(f[i].star) - float3(f[i].before);
    uint valid = 0;
    for (uint a = 0; a < 3; ++a) {
        uint j = liquid_adj(nbr,i,2*a);
        // Blocked faces keep their prescribed value but must not seed the
        // extrapolation. A wall's normal speed is not an air sample.
        if (float3(f[i].area)[a] <= 0.0f) { valid |= 8u << a; continue; }
        if (j >= SP_CODE || (phi[i] >= 0.0f && phi[j] >= 0.0f)) continue;
        valid |= 1u << a;
        if (phi[i] < 0.0f && phi[j] < 0.0f) dv[a] -= q[i] - q[j];
        else {
            bool right = phi[i] < 0.0f;
            uint wet = right ? i : j, air = right ? j : i;
            float t = liquid_theta(phi[wet],phi[air]);
            dv[a] -= (right ? 1.0f : -1.0f)*(q[wet] - mix(jump[wet],jump[air],t))/t;
        }
    }
    out[i] = float4(dv,float(valid));
}

// First extend only the projected change across the supported APIC halo.
// Then supply full velocities to empty samples for RK3. Mixing the two
// propagations lets an isolated drop add its own velocity at every step.
kernel void liquid_extend(constant SpUni &u [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                          device const LiquidFaces *f [[buffer(11)]], device const uint *support [[buffer(18)]],
                          device const float4 *src [[buffer(23)]], device float4 *dst [[buffer(24)]],
                          uint i [[thread_position_in_grid]]) {
    float4 v = src[i];
    uint bits = uint(v.w);
    uint blocked = bits >> 3;
    uint owned = support[i] & 7u;
    bool velocity = u.mode != 0;
    if (velocity) bits |= owned & ~blocked;
    uint missing = (velocity ? 7u : owned) & ~(bits | blocked);
    if (missing) {
        float3 sum = 0, n = 0;
        for (uint d = 0; d < 6; ++d) {
            uint j = liquid_adj(nbr,i,d);
            if (j >= SP_CODE) continue;
            float4 s = src[j];
            uint valid = uint(s.w);
            if (velocity) {
                valid |= (support[j] & 7u) & ~(valid >> 3);
                s.xyz += float3(f[j].before) - float3(f[i].before);
            }
            float3 ok = float3(liquid_supported(valid));
            sum += s.xyz*ok;
            n += ok;
        }
        for (uint a = 0; a < 3; ++a) {
            if ((missing & (1u << a)) && n[a] > 0.0f) {
                v[a] = sum[a]/n[a];
                bits |= 1u << a;
            }
        }
    }
    dst[i] = float4(v.xyz,float(bits));
}

kernel void liquid_finish(constant SpUni &u [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                          constant LiquidParams &l [[buffer(4)]], device const LiquidFaces *f [[buffer(11)]],
                          device const float4 *matrix [[buffer(12)]], device const float *q [[buffer(14)]],
                          device const float4 *dv [[buffer(23)]], device float *vx [[buffer(25)]],
                          device float *vy [[buffer(26)]], device float *vz [[buffer(27)]],
                          device atomic_uint *stats [[buffer(29)]], uint i [[thread_position_in_grid]]) {
    float3 vel = float3(f[i].before) + dv[i].xyz;
    vx[i] = vel.x;
    vy[i] = vel.y;
    vz[i] = vel.z;
    if (matrix[i].w < 0.0f) return;
    float div = 0.0f;
    for (uint a = 0; a < 3; ++a) {
        uint j = liquid_adj(nbr,i,2*a+1);
        if (j >= SP_CODE) continue;
        float v = float3(f[j].before)[a] + dv[j][a];
        div += liquid_flux(f[j],a,v) - liquid_flux(f[i],a,vel[a]);
    }
    // IEEE-754 non-negative floats compare in unsigned bit order.
    atomic_fetch_max_explicit(stats+1,as_type<uint>(abs(div)/u.h),memory_order_relaxed);
    if (q[i] > 0.0f) atomic_fetch_max_explicit(stats+2,as_type<uint>(q[i]*l.gravityRho.w*u.h/u.dt),memory_order_relaxed);
}

inline float3 liquid_velocity(constant SpUni &u, device const uint *page, float3 x, float3 hi,
                              device const float *vx, device const float *vy, device const float *vz) {
    // The complete MAC field ends at its own face, not at a ghost cell.
    float3 lo = float3(2.0f);
    return float3(sp_trilerp(u,page,vx,clamp(x-liquid_offset(0),lo,hi+float3(1,0,0)),0),
                  sp_trilerp(u,page,vy,clamp(x-liquid_offset(1),lo,hi+float3(0,1,0)),0),
                  sp_trilerp(u,page,vz,clamp(x-liquid_offset(2),lo,hi+float3(0,0,1)),0));
}
kernel void liquid_g2p(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                       constant LiquidParams &l [[buffer(4)]], device LiquidParticle *particles [[buffer(5)]],
                       device const LiquidSolid *solids [[buffer(10)]], device const LiquidFaces *f [[buffer(11)]],
                       device const float4 *dv [[buffer(23)]], device const float *vx [[buffer(25)]],
                       device const float *vy [[buffer(26)]], device const float *vz [[buffer(27)]],
                       uint i [[thread_position_in_grid]]) {
    LiquidParticle p = particles[i];
    float3 x = liquid_grid(l,p.pos), vel = p.vel;
    float3 rows[3];
    for (uint a = 0; a < 3; ++a) {
        float3 gp = x-liquid_offset(a);
        int3 bin = int3(floor(gp+0.5f));
        float total = 0, pic = 0, delta = 0;
        float3 affine = 0, centroid = 0;
        for (uint k = 0; k < 27; ++k) {
            int3 g = bin+liquid_tap(k);
            int3 limit = int3(l.extentWalls.xyz);
            limit[a]++;
            if (any(g < 2) || any(g-2 >= limit)) continue;
            uint j = liquid_neighbor(u,page,g);
            if (j >= SP_CODE) continue;
            float3 d = float3(g)-gp;
            float w = liquid_weight(d), v = float3(f[j].before)[a] + dv[j][a];
            total += w;
            pic += w*v;
            delta += w*dv[j][a];
            affine += (w*v)*d;
            centroid += w*d;
        }
        total = max(total,1e-12f);
        pic /= total;
        vel[a] = mix(pic,vel[a]+delta/total,l.fluid.z);
        rows[a] = (affine-pic*centroid)*(4.0f*l.solve.z/(total*u.h));
    }
    // Ralston RK3, sampled on the staggered, extrapolated grid.
    float s = u.dt/u.h;
    float3 hi = l.extentWalls.xyz+1.0f;
    float3 a = liquid_velocity(u,page,x,hi,vx,vy,vz);
    float3 b = liquid_velocity(u,page,x+0.5f*s*a,hi,vx,vy,vz);
    float3 c = liquid_velocity(u,page,x+0.75f*s*b,hi,vx,vy,vz);
    float3 end = float3(p.pos) + (u.dt/9.0f)*(2.0f*a+3.0f*b+4.0f*c);
    liquid_collide(l,solids,p.pos,end,vel);
    p.pos = end;
    p.vel = vel;
    p.cx = rows[0];
    p.cy = rows[1];
    p.cz = rows[2];
    particles[i] = p;
}
