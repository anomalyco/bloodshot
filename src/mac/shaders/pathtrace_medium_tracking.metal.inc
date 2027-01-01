float phase_hg(float mu, float g) {
    float d = max(.000001f,1+g*g-2*g*clamp(mu,-1.f,1.f));
    return ((1-g*g)*(.25f/pi))*(rsqrt(d)/d);
}
float3 phase_direction(float3 d, float g, float2 u) {
    float mu = abs(g)<.001f ? 2*u.x-1 : (1+g*g-sq((1-g*g)/(1-g+2*g*u.x)))/(2*g);
    float2 xy = polar(u.y)*sqrt(saturate(1-mu*mu));
    float3 t=basis_x(d);
    return normalize(mu*d+xy.x*t+xy.y*cross(d,t));
}

#if !BS_SURFACE_ONLY
// Native 3D heterogeneous solid medium sampling & ratio-tracking shadow transmittance.
// Channel contract: R = scatter, G = absorption, B = emission, A = density/mask in [0, 1].
constexpr sampler kVol3dSampler(coord::normalized, address::clamp_to_edge, filter::linear);
struct HeteroSample {
    float s;
    float3 a, e;
};

inline void hetero_to_local_ray(device const Object &o, float time, float3 origin, float3 dir,
                                thread float3 &lo, thread float3 &ld) {
    float3x3 B = object_basis(o, time);
    float3 org = o.origin.xyz;
#if MOVING
    if (o.closeOrigin.w > 0) org = mix(org, o.closeOrigin.xyz, time);
#endif
    float3 inv = 1.f / max(float3(dot(B[0], B[0]), dot(B[1], B[1]), dot(B[2], B[2])), float3(1e-20f));
    lo = ((origin - org) * B) * inv;
    ld = (dir * B) * inv;
}

inline HeteroSample hetero_sample(device const MapBank &bank, device const HeteroMedium &m, float3 localPos) {
    float3 halfExt = max(m.half_sigma_s.xyz, float3(1e-6f));
    float3 uvw = (localPos - m.center_majorant.xyz) / (2.f * halfExt) + 0.5f;
    float4 v = float4(bank.volumes[m.meta.x].sample(kVol3dSampler, uvw));
    float mask = saturate(v.w);
    HeteroSample h;
    h.s = max(v.x, 0.f) * mask * m.half_sigma_s.w;
    h.a = m.sigma_a_base_g.xyz + max(v.y, 0.f) * mask * m.sigma_a_scale_frost.xyz;
    h.e = max(v.z, 0.f) * mask * m.emit_color_scale.w * m.emit_color_scale.xyz;
    return h;
}

// The medium box maps the texture, but the actual solid can extend past it.
// Edge bricks extend to infinity, just like the sampler's clamp_to_edge.
// Work in brick coordinates per world metre; leave ld unnormalised.
struct MediumDDA {
    int3 cell, stride, last;
    uint2 dims;
    float3 next, delta;
    float t, end, rate, budget;
};

inline MediumDDA medium_dda(device const MapBank &bank, device const HeteroMedium &m, float3 lo, float3 ld,
                            float reach, uint steps) {
    auto v = bank.volumes[m.meta.x];
    int3 size = int3(v.get_width(), v.get_height(), v.get_depth());
    float3 inv = .5f / max(m.half_sigma_s.xyz, 1e-6f);
    float3 origin = ((lo - m.center_majorant.xyz) * inv + .5f) * (float3(size) / 8.f);
    float3 slope = ld * inv * (float3(size) / 8.f);
    int3 high = (size - 1) / 8;
    bool3 forward = slope > 0.f;
    MediumDDA d = {};
    // Budget extra null collisions like the eye gather. Leave room for
    // Poisson fluctuations and denser cells later along the ray.
    d.budget = .25f * float(steps) / max(reach, 1e-4f);
    d.cell = int3(clamp(origin, float3(0), float3(high)));
    d.dims = uint2(high.xy) + 1u;
    d.last = select(int3(0), high, forward);
    d.stride = select(int3(-1), int3(1), forward);
    float3 face = float3(d.cell) + select(float3(0), float3(1), forward);
    float3 invSlope = 1.f / select(slope, float3(1), slope == 0.f);
    d.delta = abs(invSlope);
    d.next = select(max((face - origin) * invSlope, 0.f), float3(INFINITY),
                    (d.cell == d.last) | (slope == 0.f));
    return d;
}

// Consume one exponential variate in optical depth. A face crossing costs
// neither a collision from max_steps nor a random draw. Crossing tied axes
// together handles edges and corners without a world-space epsilon.
// Always inline into hetero_transmittance so MediumDDA stays in SSA registers
// instead of passing a 112-byte thread-stack alloca across a helper call.
__attribute__((always_inline)) inline bool medium_collision(
    thread MediumDDA &d, device const MapBank &bank, device const HeteroMedium &m,
    float reach, float floorRate, bool emission, thread uint &key) {
    key = hash32(key + 0x9e3779b9u);
    float tau = -precise::log(1.f - (float(key >> 9) + .5f) * 0x1p-23f);
    for (;;) {
        float span = (d.end - d.t) * d.rate;
        if (d.rate > 0.f && tau < span) break;
        if (!(d.end < reach)) return false;
        tau = max(0.f, tau - span);
        d.t = d.end;
        uint3 c = uint3(d.cell);
        float4 upper = float4(bank.volumeBounds[m.meta.x][(c.z * d.dims.y + c.y) * d.dims.x + c.x]);
        float mask = saturate(upper.w);
        float scatter = upper.x * mask * m.half_sigma_s.w;
        float3 absorption = m.sigma_a_base_g.xyz + upper.y * mask * m.sigma_a_scale_frost.xyz;
        float global = max(m.center_majorant.w, 1e-6f);
        float bound = scatter + peak(absorption);
        // In wisps a tight rate makes ratio estimates almost binary. Aim
        // for at most 1/8 extinction per sample when the budget allows it.
        // Always cover the bound (plus half-filter rounding), even if it
        // exceeds that budget. The authored global bound may be tighter.
        float rate = max(1.002f * bound, min(8.f * bound, d.budget));
        // Emission still needs samples even in a transparent brick.
        if (emission && upper.z * mask > 0.f) rate = max(rate, d.budget);
        d.rate = rate > 0.f ? max(min(rate, global), floorRate) : 0.f;

        float edge = reach;
        if (d.next.x < edge) edge = d.next.x;
        if (d.next.y < edge) edge = d.next.y;
        if (d.next.z < edge) edge = d.next.z;
        d.end = edge;
        bool3 crossFace = d.next <= d.end;
        d.cell += select(int3(0), d.stride, crossFace);
        d.next = select(d.next, d.next + d.delta, crossFace);
        d.next = select(d.next, float3(INFINITY), d.cell == d.last);
    }
    if (!(d.rate > 0.f)) return false;
    float nextT = d.t + tau / d.rate;
    d.t = nextT < d.end ? nextT : d.end;
    return d.t < reach;
}

// Keep the brick-DDA ratio-tracking walk outside visibility_skipped()'s
// ray-query loop (where software BVH lowering expands intersection_query into
// the caller's stack frame) so analytic OBB and TLAS-hull paths share one body.
__attribute__((noinline)) float3 hetero_transmittance(
    device const MapBank &bank, device const HeteroMedium &m,
    device const Object &o, float time, float3 origin, float3 dir, float dist, uint key) {
    if (!(dist > 0.f)) return float3(1.f);
    float3 lo, ld;
    hetero_to_local_ray(o, time, origin, dir, lo, ld);
    float3 tr = float3(1.f);
    uint steps = (m.meta.w & kMediumLit) != 0u ? m.meta.y : min(m.meta.y, 256u);
    MediumDDA d = medium_dda(bank, m, lo, ld, dist, steps);
    for (uint i = 0u; i < steps; ++i) {
        if (!medium_collision(d, bank, m, dist, 0.f, false, key)) break;
        HeteroSample h = hetero_sample(bank, m, lo + d.t * ld);
        tr *= max(1.f - (h.s + h.a) / d.rate, 0.f);
        // Kill black paths immediately. Roulette preserves the expectation
        // of all three channels on faint paths through dense cores.
        float best = peak(tr);
        if (best <= 0.f) return float3(0);
        if (best < .025f) {
            key = hash32(key + 0x6a09e667u);
            if ((key & 3u) != 0u) return float3(0);
            tr *= 4.f;
        }
    }
    return tr;
}

// Exact ray-vs-OBB slab intersection for an orthogonal (shear-free) ior == 1
// Medium3D box. Returns world-space [out0, out1] clipped to [tMin, tMax].
inline bool null_box_span(device const Object &o, float3 bmin, float3 bmax,
                          float3 origin, float3 dir, float time,
                          float tMin, float tMax, thread float &out0, thread float &out1) {
    float3 lo, ld;
    hetero_to_local_ray(o, time, origin, dir, lo, ld);
    bool3 flat = abs(ld) < 1e-12f;
    if (any(flat & ((lo <= bmin) | (lo >= bmax)))) return false;
    float3 inv = 1.f / select(ld, float3(1.f), flat);
    float3 a = (bmin - lo) * inv, b = (bmax - lo) * inv;
    float3 tNear = select(min(a, b), float3(-INFINITY), flat);
    float3 tFar  = select(max(a, b), float3( INFINITY), flat);
    float enter = max(tMin, max(tNear.x, max(tNear.y, tNear.z)));
    float exit  = min(tMax, min(tFar.x,  min(tFar.y,  tFar.z)));
    if (!(exit > enter)) return false;
    out0 = enter;
    out1 = exit;
    return true;
}

// Reconcile coplanar ior == 1 Medium3D faces skipped by past_pane(hdist) on a
// shadow ray. Remove exiting boxes before pushing entering ones in
// outermost-first bank.mediums order so coplanar ties are independent of
// draw/BVH order and exits free stack slots before new entries are inserted.
inline void cross_null_medium_shadow(device const Object *objects, device const MapBank &bank,
                                     uint hitId, bool enter, uchar hitPrio,
                                     float3 p, float3 d, float tPrev, float tNext,
                                     float time, uint ignore, thread MediumStack &media) {
    device const uint *tbl = bank.mediums;
    if (!tbl || tbl[1] <= 1u) {
        if (enter) medium_push(media, int(hitId), hitPrio);
        else medium_remove(media, int(hitId));
        return;
    }
    uint n = tbl[1];
    device const float4 *entries = (device const float4 *)(tbl + tbl[2]);
    for (uint pass = 0u; pass < 2u; ++pass) {
        for (uint k = 0u; k < n; ++k) {
            float4 lo4 = entries[2u * k];
            float4 hi4 = entries[2u * k + 1u];
            uint inst = as_type<uint>(lo4.w);
            bool nowIn = false;
            if (inst == hitId) {
                nowIn = enter;
            } else {
                device const Object &co = objects[inst];
                if ((uint(co.origin.w) & kCameraOnlyBit) != 0u) continue;
                if (ignore && shadow_group_ignored(objects, ignore, (uint(co.origin.w) >> 1u) & 255u)) continue;
                float s0 = 0.f, s1 = 0.f;
                if (!null_box_span(co, lo4.xyz, hi4.xyz, p, d, time, -INFINITY, INFINITY, s0, s1))
                    continue;
                bool wasIn = s0 <= tPrev && tPrev < s1;
                nowIn = s0 <= tNext && tNext < s1;
                if (wasIn == nowIn) continue;
            }
            if (pass == 0u && !nowIn) medium_remove(media, int(inst));
            else if (pass == 1u && nowIn) medium_push(media, int(inst), uchar(as_type<uint>(hi4.w) & 0xffu));
        }
    }
}

// Next non-empty active-medium interval [outT0, outT1] inside [curT, tEnd] across
// the host-sorted analytic ior == 1 OBB list (outermost first; later entry wins,
// ties break toward higher index = innermost/later-drawn, matching LIFO).
inline bool next_null_box_seg(device const Object *objects, device const MapBank &bank,
                              float3 origin, float3 dir, uint mask, float time,
                              float curT, float tEnd,
                              thread uint &outInst, thread float &outT0, thread float &outT1) {
    if (!(tEnd > curT)) return false;
    device const uint *tbl = bank.mediums;
    uint n = tbl[1];
    device const float4 *entries = (device const float4 *)(tbl + tbl[2]);
    if (n == 1u) {
        float4 lo4 = entries[0], hi4 = entries[1];
        uint inst = as_type<uint>(lo4.w);
        device const Object &o = objects[inst];
        if (mask == 1u && ((uint(o.origin.w) & 1u) == 0u)) return false;
        if (mask != 1u && ((uint(o.origin.w) & kCameraOnlyBit) != 0u)) return false;
        if (!null_box_span(o, lo4.xyz, hi4.xyz, origin, dir, time, curT, tEnd, outT0, outT1)) return false;
        outInst = inst;
        return true;
    }
    for (uint pass = 0u; pass < 2u; ++pass) {
        bool have = false;
        uint bestInst = 0u;
        float bestEnter = -1.f, bestExit = tEnd, nextEnter = tEnd;
        for (uint k = 0u; k < n; ++k) {
            float4 lo4 = entries[2u * k], hi4 = entries[2u * k + 1u];
            uint inst = as_type<uint>(lo4.w);
            device const Object &o = objects[inst];
            if (mask == 1u && ((uint(o.origin.w) & 1u) == 0u)) continue;
            if (mask != 1u && ((uint(o.origin.w) & kCameraOnlyBit) != 0u)) continue;
            float s0, s1;
            if (!null_box_span(o, lo4.xyz, hi4.xyz, origin, dir, time, 0.f, tEnd, s0, s1)) continue;
            if (s1 <= curT) continue;
            if (s0 <= curT) {
                if (!have || s0 >= bestEnter) {
                    have = true; bestInst = inst; bestEnter = s0; bestExit = s1;
                }
            } else if (s0 < nextEnter) {
                nextEnter = s0;
            }
        }
        if (have) {
            outInst = bestInst;
            outT0 = curT;
            outT1 = min(bestExit, nextEnter);
            return outT1 > outT0;
        }
        if (!(nextEnter < tEnd)) return false;
        curT = nextEnter;
    }
    return false;
}

inline float3 analytic_null_media_tau(World scene, device const Object *objects, device const MapBank &bank,
                                      float3 p, float3 d, float t0, float t1, float time, uint step) {
    float3 tau = float3(1.f);
    float curT = t0;
    uint n = bank.mediums[1];
    uint cap = n == 1u ? 1u : 16u;
    for (uint seg = 0u; seg < cap; ++seg) {
        uint inst = 0u; float s0 = 0.f, s1 = 0.f;
        if (!next_null_box_seg(objects, bank, p, d, 2u, time, curT, t1, inst, s0, s1)) break;
        device const Object &o = objects[inst];
        device const HeteroMedium *hm = medium_lookup(bank, o.label.x);
        if (hm) {
            uint skey = hash32(as_type<uint>(p.x) ^ (as_type<uint>(p.y) * 0x9e3779b9u) ^
                               (as_type<uint>(p.z) * 0x85ebca6bu) ^ ((step + seg) * 0x27d4eb2fu) ^
                               scene.coverage.key);
            tau *= hetero_transmittance(bank, *hm, o, time, p + s0 * d, d, s1 - s0, skey);
            if (peak(tau) <= 0.f) return float3(0.f);
        }
        curT = s1;
    }
    return tau;
}
#endif

// BS_DRAW_TRANSPARENT_SHADOWS_BIT (origin.w bit 9) on ordinary instances.
constant uint transparent_shadows_bit=1u<<9;
inline bool has_transparent_shadows(device const Object &o) {
    return o.finish.w==0 && (uint(o.origin.w)&transparent_shadows_bit)!=0u;
}

inline float3 shadow_segment_tau(device const Object &o,device const MapBank &bank,World scene,
                                 float3 p,float3 d,float t0,float t1,float time,uint step) {
    float seg=max(0.f,t1-t0);
    if (seg<=0.f) return float3(1.f);
#if !BS_SURFACE_ONLY
    device const HeteroMedium *hm=(has_hetero_medium && o.finish.w==0) ? medium_lookup(bank,o.label.x) : nullptr;
    if (hm) {
        uint skey=hash32(as_type<uint>(p.x)^(as_type<uint>(p.y)*0x9e3779b9u)^(as_type<uint>(p.z)*0x85ebca6bu)^
            (step*0x27d4eb2fu)^scene.coverage.key);
        return hetero_transmittance(bank,*hm,o,time,p+t0*d,d,seg,skey);
    }
#else
    (void)bank; (void)scene; (void)p; (void)d; (void)time; (void)step;
#endif
    return any(o.medium.rgb>0.f) ? exp(-o.medium.rgb*seg) : float3(1.f);
}

// A lamp inside a volume ends the shadow ray before the far wall, with the last stretch still to pay.
float3 last_stretch(World scene,device const Object *objects,device const MapBank &bank,MediumStack media,
                    float3 p,float3 d,float t0,float t1,float time,uint step) {
#if !BS_SURFACE_ONLY
    int top=(has_glass || has_hetero_medium) ? medium_top(media) : -1;
#else
    int top=has_glass ? medium_top(media) : -1;
#endif
    if (top>=0) {
        if (t1<.9e5f)
            return shadow_segment_tau(objects[top],bank,scene,p,d,t0,t1,time,step);
#if !BS_SURFACE_ONLY
    } else if (has_hetero_medium && analytic_null_media(bank)) {
        return analytic_null_media_tau(scene,objects,bank,p,d,t0,t1,time,step);
#endif
    }
    return 1.f;
}
