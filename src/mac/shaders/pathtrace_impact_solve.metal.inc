// Momentum control volumes span half of each of the adjacent scalar cells.
// The six mass fluxes below are the same limited FV fluxes used for q. Their
// arithmetic mean is the flux through the corresponding MAC dual face; hence
// a translating constant velocity remains constant across a density contact.
inline float im_mass(float4 q) { return q.x + q.y + q.w; }
inline uint im_adjacent(device const uint *nbr, uint i, uint d) {
    return sp_nbr_cell(nbr, i >> 9, sp_cell_lc(i), 3, d);
}
inline float im_face_value(device const uint *nbr, device const float *f, uint i, uint d,
                           float v, float flux, float wind) {
    uint j = im_adjacent(nbr,i,d);
    if (j >= SP_CODE) return flux > 0.0f ? v : wind;
    // flux is positive out of i. Reversing the face reverses flux and
    // swaps the two donors, giving both cells the same transported velocity.
    uint donor = flux >= 0.0f ? i : j;
    uint back = im_adjacent(nbr,donor,d ^ uint(flux >= 0.0f));
    float a = f[donor];
    float b = flux >= 0.0f ? f[j] : v;
    float dl = a - f[back >= SP_CODE ? donor : back], dr = b - a;
    float slope = dl * dr > 0.0f ? copysign(min(abs(dl),abs(dr)),dl) : 0.0f;
    return a + 0.5f*slope;
}
// At an open refinement face, propagate the upwind normal characteristic
// over the distance to the next MAC face. Resetting the predictor to wind
// every fine tick removes the outgoing impulse before it can be refluxed.
// The inflow donor is one coarse spacing away, the outflow donor one fine.
inline float im_interface(constant Impact &a, device const ImRegister *reg,
                          int3 g, uint d, float face, float interior, float dt) {
    int r = int(a.time.z);
    int3 box = sp_cdim(a.u)/r;
    uint ax = d >> 1;
    int3 at = g/r;
    if (d & 1u) at[ax] = box[ax];
    float exterior = reg[im_reg_id(box,at,ax)].normal;
    float sign = (d & 1u) ? 1.f : -1.f;
    float outflow = max(0.f, sign * (face + interior) * .5f);
    float inflow = max(0.f, -sign * (face + exterior) * .5f);
    return face + dt * (outflow * (interior - face) / a.u.h
                      + inflow * (exterior - face) / a.other.h);
}
kernel void im_momentum(constant Impact &a [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                        device const float *u [[buffer(4)]], device const float *v [[buffer(5)]],
                        device const float *w [[buffer(6)]], device float *pu [[buffer(7)]],
                        device float *pv [[buffer(8)]], device float *pw [[buffer(9)]],
                        device const uint *bco [[buffer(3)]], device const ImRegister *reg [[buffer(25)]],
                        device float *outer [[buffer(27)]], device const ImpactClock *clock [[buffer(30)]],
                        device const float4 *advected [[buffer(11)]], device const float *mx [[buffer(13)]],
                        device const float *px [[buffer(15)]], device const float *my [[buffer(16)]],
                        device const float *py [[buffer(17)]], device const float *mz [[buffer(18)]],
                        device const float *pz [[buffer(19)]], device const uchar *wall [[buffer(21)]],
                        uint i [[thread_position_in_grid]]) {
    float3 wind = a.grid.ambient.xyz;
    float3 pred;
    for (uint ax = 0; ax < 3; ++ax) {
        uint j = im_adjacent(nbr,i,ax*2);
        device const float *src = ax==0 ? u : (ax==1 ? v : w);
        if (!a.u.mode && sp_cell_lc(i)[ax] == 7u && im_adjacent(nbr,i,2*ax+1) == SP_OPEN) {
            uint k = sp_outer_index(i>>9,sp_cell_lc(i),ax);
            outer[k] = im_interface(a,reg,sp_cell_g(bco,i),2*ax+1,outer[k],src[i],clock->dt);
        }
        if (wall[i] & (1u<<(ax*2))) { pred[ax]=0; continue; }
        if (j >= SP_CODE) {
            pred[ax] = j == SP_OPEN && !a.u.mode
                ? im_interface(a,reg,sp_cell_g(bco,i),2*ax,src[i],src[im_adjacent(nbr,i,2*ax+1)],clock->dt)
                : wind[ax];
            continue;
        }
        float face = src[i], dm = 0.0f;
        float mass = im_mass(advected[i]) + im_mass(advected[j]);
        for (uint d=0; d<6; ++d) {
            device const float *mf = d==0 ? mx : (d==1 ? px : (d==2 ? my : (d==3 ? py : (d==4 ? mz : pz))));
            float flux = (d&1 ? 1.0f : -1.0f)*(mf[i] + mf[j]);
            float transported = im_face_value(nbr,src,i,d,face,flux,wind[ax]);
            dm += flux * (face - transported);
        }
        pred[ax] = face + dm / max(mass,1.e-8f);
    }
    pu[i]=pred.x;
    pv[i]=pred.y;
    pw[i]=pred.z;
}

kernel void im_transport(constant Impact &a [[buffer(0)]], device const uint *page [[buffer(1)]],
                         device const uint *nbr [[buffer(2)]], device const uint *bco [[buffer(3)]],
                         device const float *u [[buffer(4)]], device const float *v [[buffer(5)]],
                         device const float *w [[buffer(6)]], device const ImRegister *reg [[buffer(7)]],
                         device const float4 *ghost [[buffer(8)]], device const float4 *q [[buffer(10)]],
                         device float4 *next [[buffer(11)]], device float *mx [[buffer(13)]],
                         device float *px [[buffer(15)]], device float *my [[buffer(16)]],
                         device float *py [[buffer(17)]], device float *mz [[buffer(18)]],
                         device float *pz [[buffer(19)]],
                         device const uchar *wall [[buffer(21)]], device float4 *ledger [[buffer(24)]],
                         device const float *outer [[buffer(27)]], device const ImpactClock *c [[buffer(30)]],
                         uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float k = c->dt / a.u.h;
    int3 g = sp_cell_g(bco,i);
    float3 um = im_vel(u,v,w,i), up = im_plus(nbr,u,v,w,outer,i);
    float4 self = q[i], acc = self;
    float2 out = float2(0);
    int3 box = sp_cdim(a.other) / int(a.time.z);
    int3 rel = g - im_lo(box,sp_cdim(a.u));
    float4 bg = a.u.mode ? a.ambient : ghost[sp_page_lin(a.u,uint3(g)>>3)];
    for (uint ax = 0; ax < 3; ++ax) {
        int3 e = sp_dir(ax*2+1);
        float4 low=im_donor(a,reg,g-2*e,ax,bg), high=im_donor(a,reg,g+2*e,ax,bg);
        float4 m = im_fetch(a,page,q,ghost,g-e,low), p = im_fetch(a,page,q,ghost,g+e,high);
        float4 mm = im_fetch(a,page,q,ghost,g-2*e,low), pp = im_fetch(a,page,q,ghost,g+2*e,high);
        float4 fm = im_face(um[ax],k,m,self,mm,p,ax==1), fp = im_face(up[ax],k,self,p,m,pp,ax==1);
        if (a.u.mode) {
            fm = im_reflux(reg,box,rel,ax,fm);
            fp = im_reflux(reg,box,rel+e,ax,fp);
        }
        if ((wall[i] >> (2*ax)) & 1u) fm = 0;
        if ((wall[i] >> (2*ax+1)) & 1u) fp = 0;
        device float *neg = ax==0 ? mx : (ax==1 ? my : mz);
        device float *pos = ax==0 ? px : (ax==1 ? py : pz);
        neg[i] = im_mass(fm);
        pos[i] = im_mass(fp);
        acc += fm - fp;
        // The two ledgers use opposite normals on the fixed nesting box.
        // The registered contribution cancels in their sum, including when
        // this coarse face is only partly covered by active fine cells.
        if (im_owned(a,g)) {
            if (im_adjacent(nbr,i,2*ax)>=SP_CODE || (a.u.mode && im_reg_id(box,rel,ax)!=SP_NONE))
                out -= fm.yz;
            if (im_adjacent(nbr,i,2*ax+1)>=SP_CODE || (a.u.mode && im_reg_id(box,rel+e,ax)!=SP_NONE))
                out += fp.yz;
        }
    }
    next[i] = acc;
    out = simd_sum(out);
    if (!lane) ledger[i>>5].zw += out;
}

inline float im_bell(float3 wp, float3 axis, float4 bell, float radius, float h) {
    float3 d = wp - bell.xyz;
    float z = dot(d,axis);
    return bell.w * saturate(1.0f - abs(z) / h) * saturate(0.5f + (radius - length(d - z*axis)) / h);
}
kernel void im_phase_change(constant Impact &a [[buffer(0)]], device const uint *bco [[buffer(3)]],
                            device float4 *q [[buffer(10)]], device float4 *next [[buffer(11)]],
                            device float *rho [[buffer(12)]], device float *expand [[buffer(13)]],
                            device const uchar *wall [[buffer(21)]], device float *temp [[buffer(22)]],
                            device float *liquid [[buffer(23)]], device float4 *ledger [[buffer(24)]],
                            device atomic_uint *status [[buffer(30)]], uint i [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    float dt = as_type<float>(atomic_load_explicit(status, memory_order_relaxed));
    float3 p = im_pos(a, sp_cell_g(bco,i));
    float4 m = next[i];
    bool solid = wall[i] & 64u;
    float jet = 0, spray = 0, dust = 0;
    float3 sprayVel = float3(0);
    bool covered = !im_owned(a,sp_cell_g(bco,i));
    if (!solid && !covered && (a.bell[0].w>0 || a.bell[13].w>0) && all(abs(p - a.origin.xyz) < 5.0f + a.origin.w + 2.0f*a.u.h)) {
        for (uint j = 0; j < 33; ++j)
            jet += im_bell(p,a.axis.xyz,a.bell[j],a.origin.w,a.u.h);
    }
    if (!solid && !a.u.mode && p.y < 13.0f) {
        float r = length(p.xz);
        float2 radial = p.xz / max(r,0.001f);
        if (r <= 7.0f && (wall[i] & 4u) && p.y < 2.0f) {
            spray = a.water.x;
            // Inward cant, with alternating ports. Momentum is limited by the
            // supplied spray mass and header speed.
            float spin = 0.08f * sin(12.0f * atan2(p.z,p.x) + a.gas.w);
            float2 horiz = -0.2f * radial + spin * float2(-radial.y,radial.x);
            sprayVel = a.water.w * normalize(float3(horiz.x,1.0f,horiz.y));
        } else if (abs(r - 7.5f) <= a.u.h && abs(p.y - 11.3f) < 0.5f * a.u.h) {
            spray = a.water.y;
            sprayVel = a.water.w * normalize(float3(-radial.x,-1.0f,-radial.y));
        }
        if (r > 8 && r < 12 && p.y < a.u.h) dust = a.gas.y;
    }
    // Product water fraction = 36/80 = .45. The hot inlet already contains
    // vaporization enthalpy. A droplet arrives as liquid with sensible heat only.
    float4 dm = dt * float4(0.55f * jet, 0.45f * jet + spray, 0.0f, dust);
    float vap = dt * 0.45f * jet;
    dm.z = (1.005f * dm.x + 1.86f * vap) * (a.gas.x - IM_T0) + vap * IM_LV +
           (spray * dt * 4.184f) * (a.water.z - IM_T0) + dm.w * 0.8f * (a.grid.ambient.w - IM_T0);
    m += dm;
    q[i] = m;
    next[i] = float4(jet*a.axis.xyz*a.axis.w + spray*sprayVel, jet + spray + dust) * dt;
    float4 state = im_phase(m);
    if (!(as_type<uint>(state.x) < as_type<uint>(20000.0f)) || state.x < 100.0f || m.y < -1.e-6f || m.x <= 0)
        atomic_fetch_or_explicit(status+10, 4u, memory_order_relaxed);
    temp[i] = state.x;
    liquid[i] = solid ? 0.0f : state.y;
    rho[i] = solid ? -1.0f : state.z;
    // D(volume)/Dt = -volume * div(u). Relax over the sound crossing of
    // a cell, or of the expanded inlet diameter for an underexpanded jet.
    // Resolving the density transient avoids dumping the whole pressure
    // change into the source voxel in a single tick.
    float acoustic = a.u.h / 343.0f;
    float relax = max(acoustic,a.u.release_s*state.w);
    expand[i] = solid ? 0.0f : a.u.h * (state.w - 1.0f) / (dt * state.w + relax);
    float2 injected = simd_sum(dm.yz);
    if (!lane) ledger[i>>5].xy += injected;
}

// Curl lives on MAC edges. The backward face differences below share a common
// edge for each component. Interpolate the confinement impulse to the owned face.
inline float im_minus(device const uint *nbr, device const float *vel, uint i, uint ax) {
    uint n = sp_nbr_cell(nbr, i>>9, sp_cell_lc(i), 3, ax*2);
    return vel[n >= SP_CODE ? i : n];
}
inline float3 im_curl(device const uint *nbr, device const float *u, device const float *v,
                      device const float *w, uint i, float h) {
    float3 back = float3(im_minus(nbr,w,i,1), im_minus(nbr,u,i,2), im_minus(nbr,v,i,0));
    float3 side = float3(im_minus(nbr,v,i,2), im_minus(nbr,w,i,0), im_minus(nbr,u,i,1));
    float3 vel = im_vel(u,v,w,i);
    return ((vel.zxy - back) - (vel.yzx - side)) / h;
}
kernel void im_vorticity(constant Impact &a [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                         device const float *u [[buffer(4)]], device const float *v [[buffer(5)]],
                         device const float *w [[buffer(6)]], device float *x [[buffer(16)]],
                         device float *y [[buffer(17)]], device float *z [[buffer(18)]],
                         device float *norm [[buffer(19)]], uint i [[thread_position_in_grid]]) {
    float3 omega = im_curl(nbr,u,v,w,i,a.u.h);
    x[i]=omega.x;
    y[i]=omega.y;
    z[i]=omega.z;
    norm[i]=length(omega);
}
inline float3 im_confine(device const uint *nbr, device const float *x, device const float *y,
                         device const float *z, device const float *norm, uint i) {
    float3 grad;
    for (uint ax = 0; ax < 3; ++ax) {
        uint n = sp_nbr_cell(nbr,i>>9,sp_cell_lc(i),3,2*ax+1);
        grad[ax] = norm[n >= SP_CODE ? i : n] - im_minus(nbr,norm,i,ax);
    }
    return cross(grad / max(1.e-5f,length(grad)),im_vel(x,y,z,i));
}
kernel void im_force(constant Impact &a [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                     device float *u [[buffer(7)]], device float *v [[buffer(8)]], device float *w [[buffer(9)]],
                     device const float4 *q [[buffer(10)]], device const float4 *impulse [[buffer(11)]],
                     device const float *rho [[buffer(12)]], device const float *x [[buffer(16)]],
                     device const float *y [[buffer(17)]], device const float *z [[buffer(18)]],
                     device const float *norm [[buffer(19)]], device const uchar *wall [[buffer(21)]],
                     device const ImpactClock *c [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    float3 omega = im_confine(nbr,x,y,z,norm,i);
    float3 vel = im_vel(u,v,w,i);
    for (uint ax = 0; ax < 3; ++ax) {
        uint n = sp_nbr_cell(nbr,i>>9,sp_cell_lc(i),3,2*ax);
        if ((wall[i] >> (2*ax)) & 1u) { vel[ax] = 0.0f; continue; }
        uint j = n >= SP_CODE ? i : n;
        float4 s = (impulse[i] + impulse[j]) / max(1.e-8f, im_mass(q[i])+im_mass(q[j]));
        if (ax == 1) vel.y += c->dt*a.u.gravity*(2.0f*a.u.rho_l/(rho[i]+rho[j])-1.0f);
        float vort = omega[ax] + im_confine(nbr,x,y,z,norm,j)[ax];
        vel[ax] += s[ax] - s.w*vel[ax] + 0.5f*a.gas.z*a.u.h*c->dt*vort;
    }
    u[i]=vel.x;
    v[i]=vel.y;
    w[i]=vel.z;
}

// Coarse pressure is pi * dt_far / h_far. Convert back to the fine impulse;
// initial values and exterior inflow use the same physical sampling transform.
kernel void im_feedback(constant Impact &a [[buffer(0)]], device float4 *ghost [[buffer(15)]],
                        device const uint *map [[buffer(16)]], device const float4 *q [[buffer(17)]],
                        device const float *phi [[buffer(18)]], device float *bg [[buffer(25)]],
                        device const ImpactClock *c [[buffer(30)]], uint j [[thread_position_in_grid]]) {
    if (c->dt == 0) return;
    uint3 b = uint3(j%a.u.bx, j/a.u.bx%a.u.by, j/(a.u.bx*a.u.by));
    int3 d = int3(sp_bdim(a.u));
    int3 g = int3(b)*8 + 4;
    for (uint k = 0; k < 3; ++k) {
        if (b[k] == 0 && k != 1) g[k] = -1;
        if (int(b[k])+1 == d[k]) g[k] = 8*d[k];
    }
    uint i = im_peer(a,map,im_pos(a,g));
    ghost[j] = i == SP_NONE ? a.ambient : q[i];
    bg[j] = i == SP_NONE || c->previous_far <= 0 ? 0.0f : phi[i]*a.time.z*c->dt/c->previous_far;
}
// Finite-volume restriction. Integrated scalar densities divide by volume;
// only geometrically coincident normal faces divide by area. No trilinear
// interpolation of momentum across a solid. Uncovered cells retain the exterior.
kernel void im_restrict(constant Impact &a [[buffer(0)]], device const uint *bco [[buffer(3)]],
                        device float *u [[buffer(4)]], device float *v [[buffer(5)]], device float *w [[buffer(6)]],
                        device const float *pu [[buffer(7)]], device const float *pv [[buffer(8)]],
                        device const float *pw [[buffer(9)]], device float4 *q [[buffer(10)]],
                        device float *rho [[buffer(12)]],
                        device const uint *pnbr [[buffer(15)]], device const uint *map [[buffer(16)]],
                        device const float4 *pq [[buffer(17)]], device const uchar *mask [[buffer(18)]],
                        device const ImRegister *reg [[buffer(19)]], device const float *outer [[buffer(20)]],
                        device uchar *wall [[buffer(21)]],
                        device float *temp [[buffer(22)]], device float *liquid [[buffer(23)]],
                        device const ImpactClock *c [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    int r = int(a.time.z);
    int3 box = sp_cdim(a.other)/r;
    int3 g = sp_cell_g(bco,i) - im_lo(box,sp_cdim(a.u));
    if (any(g < 0) || any(g > box) || (wall[i] & 64u)) return;
    float3 vel = im_vel(u,v,w,i), sum = 0;
    int3 count = 0;
    float4 acc = 0;
    int n = 0, covered = 0;
    if (all(g < box)) {
        for (int z = 0; z < r; ++z)
        for (int y = 0; y < r; ++y)
        for (int x = 0; x < r; ++x) {
            int3 o = int3(x,y,z);
            uint j = sp_cell_index(a.other,map,g*r+o);
            if (j == SP_NONE) continue;
            ++covered;
            if (!(mask[j] & 64u)) { acc += pq[j]; ++n; }
            sum += select(float3(0),im_vel(pu,pv,pw,j),o == 0);
            count += int3(o == 0);
        }
        if (n) {
            float4 m = (acc + float(r*r*r-n)*q[i]) / float(r*r*r);
            q[i] = m;
            float4 th = im_phase(m);
            temp[i] = th.x;
            liquid[i] = th.y;
            rho[i] = th.z;
        }
    }
    // A single composite pressure correction. Restricted velocities already
    // contain their physical expansion. Solve for an extension of the exterior
    // correction through them (zero defect); never apply that expansion twice.
    if (covered == r*r*r) wall[i] |= 128u;
    for (uint ax = 0; ax < 3; ++ax) {
        // A fine patch ending on this coarse face stores its positive
        // boundary value in the preceding cell's brick, not in map[g*r].
        if (count[ax] != r*r && g[ax] > 0 && all(g < box)) {
            for (int k=0; k<r*r; ++k) {
                int3 f = g*r;
                f[(ax+1)%3] += k%r; f[(ax+2)%3] += k/r;
                if (sp_cell_index(a.other,map,f) != SP_NONE) continue;
                uint old = sp_cell_index(a.other,map,f-sp_dir(2*ax+1));
                if (old == SP_NONE) continue;
                device const float *vel = ax==0?pu:(ax==1?pv:pw);
                sum[ax] += sp_positive(pnbr,vel,outer,old,ax);
                ++count[ax];
            }
        }
        uint j = im_reg_id(box,g,ax);
        if (j != SP_NONE) vel[ax] = reg[j].volume/c->dt + vel[ax]*(1.0f - saturate(reg[j].coverage));
        else if (count[ax]) vel[ax] = (sum[ax] + float(r*r-count[ax])*vel[ax]) / float(r*r);
    }
    u[i] = (wall[i] & 1u) ? 0 : vel.x;
    v[i] = (wall[i] & 4u) ? 0 : vel.y;
    w[i] = (wall[i] & 16u) ? 0 : vel.z;
}

// 10 micrometre diameter drops, Qext=2: 3 Qext / (4 rho_water r) = 300 m^2/kg.
// The maximum is reduced AFTER half conversion. A neighbouring page can
// contribute at a corner even when this entire page is empty at one endpoint.
kernel void im_capture(constant SpUni &g [[buffer(0)]], device const uint *nbr [[buffer(2)]],
                       device const uint *bco [[buffer(3)]], device const float *u [[buffer(4)]],
                       device const float *v [[buffer(5)]], device const float *w [[buffer(6)]],
                       device BsSparseOptic *out [[buffer(7)]], device float *raw [[buffer(8)]],
                       device const float4 *q [[buffer(10)]], device const uchar *wall [[buffer(21)]],
                       device const float *temp [[buffer(22)]], device const float *liquid [[buffer(23)]],
                       device const float *outer [[buffer(27)]], device atomic_uint *status [[buffer(30)]],
                       uint slot [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    float mx = 0;
    for (uint k=0;k<2;++k) {
        uint i = (slot<<9) | (tid + k*256);
        float3 vel = 0.5f * (im_vel(u,v,w,i) + im_plus(nbr,u,v,w,outer,i));
        float sigma = (wall[i] & 64u) ? 0 : 300.0f*liquid[i] + 34.61538f*q[i].w;
        float om = length(im_curl(nbr,u,v,w,i,g.h));
        float perCm = 0.01f*sigma;
        if (as_type<uint>(perCm)>as_type<uint>(65504.0f) || om>65504.0f || any(abs(vel)>65504.0f))
            atomic_fetch_or_explicit(status+10,8u,memory_order_relaxed);
        out[i] = {half(perCm),half(temp[i]),half(vel.x),half(vel.y),half(vel.z),half(om)};
        mx = max(mx,100.0f*float(half(perCm)));
    }
    threadgroup float tg[8];
    mx = simd_max(mx);
    if ((tid & 31u)==0) tg[tid>>5]=mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;
    for (uint k=0;k<8;++k)
        mx = max(mx,tg[k]);
    raw[sp_page_lin(g,sp_unpack(bco[slot]))]=mx;
}
kernel void im_majorant(constant SpUni &g [[buffer(0)]], device const uint *p0 [[buffer(1)]],
                        device const uint *p1 [[buffer(2)]], device const float *raw0 [[buffer(3)]],
                        device const float *raw1 [[buffer(4)]], device float *majorant [[buffer(5)]],
                        uint j [[thread_position_in_grid]]) {
    int3 base = int3(j%g.bx, j/g.bx%g.by, j/(g.bx*g.by));
    float bound = 0.0f;
    for (int k = 0; k < 27; ++k) {
        int3 b = base + int3(k%3, (k/3)%3, k/9) - 1;
        if (any(b<0) || any(b>=int3(sp_bdim(g)))) continue;
        uint p = sp_page_lin(g,uint3(b));
        if (p0[p]!=SP_NONE) bound=max(bound,raw0[p]);
        if (p1[p]!=SP_NONE) bound=max(bound,raw1[p]);
    }
    majorant[j] = bound*1.002f;
}
kernel void im_dense(constant float4 *probe [[buffer(0)]],
                     constant BsSparseInfo &n [[buffer(1)]], device const uint *n0 [[buffer(2)]],
                     device const uint *n1 [[buffer(3)]], device const BsSparseOptic *na [[buffer(4)]],
                     device const BsSparseOptic *nb [[buffer(5)]], device const float *nm [[buffer(6)]],
                     constant BsSparseInfo &f [[buffer(7)]], device const uint *f0 [[buffer(8)]],
                     device const uint *f1 [[buffer(9)]], device const BsSparseOptic *fa [[buffer(10)]],
                     device const BsSparseOptic *fb [[buffer(11)]], device const float *fm [[buffer(12)]],
                     device float4 *out [[buffer(13)]], device atomic_uint *status [[buffer(30)]],
                     uint3 g [[thread_position_in_grid]], uint3 dim [[threads_per_grid]]) {
    BsSparseView fine = {n,n0,n1,na,nb,nm}, coarse = {f,f0,f1,fa,fb,fm};
    float3 p = mix(probe[0].xyz,probe[1].xyz,(float3(g)+0.5f)/float3(dim));
    BsSparseValue x = bs_sparse_sample(fine,coarse,p,probe[0].w);
    if (x.sigma_t > bs_sparse_majorant(fine,coarse,p))
        atomic_fetch_or_explicit(status+10,16u,memory_order_relaxed);
    out[g.x+dim.x*(g.y+dim.y*g.z)] = float4(x.sigma_t,x.temp_k,x.curl,length(x.velocity));
}
