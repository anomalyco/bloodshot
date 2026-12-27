// Analytic local SDFs and rigid motion. Pose is specified at the start
// of the public step; elapsed includes all preceding CFL substeps.
struct LiquidSolid {
    float4 centerKind, rotation, velocityFriction, angular, args;
};
inline float3 liquid_rotate(float4 q, float3 p) {
    return p + 2.0f * cross(q.xyz, cross(q.xyz, p) + q.w*p);
}
inline float4 liquid_turn(LiquidSolid c, float t) {
    float w = length(c.angular.xyz);
    float a = 0.5f*w*t;
    return float4(c.angular.xyz * (sin(a) / max(w, 1e-20f)), cos(a));
}
inline float3 liquid_center(LiquidSolid c, float t) {
    return c.centerKind.xyz + t * c.velocityFriction.xyz;
}
inline float3 liquid_to_world(LiquidSolid c, float3 p, float t) {
    return liquid_rotate(liquid_turn(c,t), liquid_rotate(c.rotation,p));
}
inline float3 liquid_local(LiquidSolid c, float3 p, float t) {
    float4 turn = liquid_turn(c,t);
    turn.xyz *= -1.0f;
    float4 q = c.rotation;
    q.xyz *= -1.0f;
    return liquid_rotate(q, liquid_rotate(turn,p-liquid_center(c,t)));
}
inline float3 liquid_motion(LiquidSolid c, float3 p, float t) {
    return c.velocityFriction.xyz + cross(c.angular.xyz, p - liquid_center(c,t));
}
inline float liquid_capped(float2 v) {
    return length(max(v, 0.0f)) + min(max(v.x,v.y), 0.0f);
}
inline float liquid_sdf(LiquidSolid c, float3 p) {
    float4 a = c.args;
    switch (uint(c.centerKind.w)) {
        case 0: {
            float3 d = abs(p) - a.xyz;
            return length(max(d, 0.0f)) + min(max(d.x,max(d.y,d.z)), 0.0f);
        }
        case 1: return length(p) - a.x;
        case 2: return liquid_capped(float2(length(p.xz), abs(p.y)) - a.xy);
        case 3: {
            float r = length(p.xz);
            float outside = liquid_capped(float2(r - a.x - a.y, abs(p.y - 0.5f*a.z) - 0.5f*a.z));
            float cavity = liquid_capped(float2(r - a.x, a.w - p.y));
            return max(outside, -cavity);
        }
        default: return dot(normalize(a.xyz),p) - a.w;
    }
}
inline float liquid_distance(LiquidSolid c, float3 p, float t) {
    return liquid_sdf(c, liquid_local(c,p,t));
}

// Conservative advancement: bound the speed in the collider's local space
// over the entire segment. A thin wall cannot be skipped even if both ends
// are in air. At a grazing contact keep the last safe point on exhaustion.
inline bool liquid_sweep(LiquidSolid c, float3 p, float3 end, float t, float dt,
                         float epsilon, thread float3 &hit) {
    float3 a = p - liquid_center(c,t), b = end - liquid_center(c,t+dt);
    float speed = length(b-a) + dt*length(c.angular.xyz)*max(length(a),length(b));
    // Exact relative segment for a translating plane. A near-parallel
    // slide would take arbitrarily many distance-bound steps.
    if (c.centerKind.w == 4.0f && all(c.angular.xyz == 0.0f)) {
        float3 x = liquid_local(c,p,t), y = liquid_local(c,end,t+dt);
        float da = liquid_sdf(c,x), db = liquid_sdf(c,y);
        if (db > epsilon && da >= 0.0f) return false;
        hit = da > epsilon ? mix(x,y,clamp(da/(da-db),0.0f,1.0f)) : x;
        return true;
    }
    float s = 0.0f;
    for (uint k = 0; k < 48; ++k) {
        hit = liquid_local(c,mix(p,end,s),t+dt*s);
        float dist = liquid_sdf(c,hit);
        if (dist <= epsilon) return true;
        if (dist > speed*(1.0f-s)) return false;
        s += dist / max(speed, 1e-20f);
    }
    return true;
}

// Area of the positive portion of a triangle under linear interpolation.
inline float liquid_triangle(float a, float b, float c) {
    float lo = min(a,min(b,c)), hi = max(a,max(b,c));
    if (lo >= 0.0f) return 1.0f;
    if (hi <= 0.0f) return 0.0f;
    float mid = clamp(c, min(a,b), max(a,b));
    if (mid >= 0.0f) return 1.0f - (lo/(lo-mid))*(lo/(lo-hi));
    return (hi/(hi-lo))*(hi/(hi-mid));
}

// Batty et al. (2007): sample the solid union at the four face corners
// and centre, integrating four triangles to disambiguate saddle cuts.
// A fully missed sub-grid wall across the pressure edge still blocks it.
inline float2 liquid_aperture(constant LiquidParams &l, device const LiquidSolid *solids,
                              int3 cell, uint axis, float3 fp, float h) {
    uint walls = uint(l.extentWalls.w);
    if ((cell[axis] <= 0 && ((walls >> (2*axis)) & 1u)) ||
        (cell[axis] >= int(l.extentWalls[axis]) && ((walls >> (2*axis+1)) & 1u))) return float2(0);
    if (l.solids == 0) return float2(1,0);
    float3 step = float3(sp_dir(2*axis+1)) * (0.5f*h);
    float3 a = step.zxy, b = step.yzx;
    float4 d = float4(1e20f);
    float mid = 1e20f, v = 0.0f, t = l.elapsed;
    bool block = false;
    for (uint j = 0; j < l.solids; ++j) {
        LiquidSolid c = solids[j];
        float s = liquid_distance(c,fp,t);
        if (s > h) continue;
        if (s < mid) { mid = s; v = liquid_motion(c,fp,t)[axis]; }
        float4 corners = float4(liquid_distance(c,fp+a+b,t), liquid_distance(c,fp-a+b,t),
                                liquid_distance(c,fp-a-b,t), liquid_distance(c,fp+a-b,t));
        d = min(d,corners);
        if (s <= 0.5f*h && liquid_distance(c,fp-step,t) >= 0.0f &&
            liquid_distance(c,fp+step,t) >= 0.0f) {
            float3 hit;
            if (liquid_sweep(c,fp-step,fp+step,t,0.0f,h*1e-5f,hit)) {
                block = true;
                v = liquid_motion(c,fp,t)[axis];
                break;
            }
        }
    }
    if (block) return float2(0.0f,v);
    float w = 0.25f*(liquid_triangle(d.x,d.y,mid) + liquid_triangle(d.y,d.z,mid) +
                     liquid_triangle(d.z,d.w,mid) + liquid_triangle(d.w,d.x,mid));
    return float2(w < 1e-4f ? 0.0f : w,v);
}

inline void liquid_collide(constant LiquidParams &l, device const LiquidSolid *solids,
                           float3 p, thread float3 &end, thread float3 &vel) {
    float h = l.originH.w, eps = h*1e-4f, t = l.elapsed, dt = l.step.x;
    for (uint j = 0; j < l.solids; ++j) {
        LiquidSolid c = solids[j];
        float3 hit;
        if (!liquid_sweep(c,p,end,t,dt,eps,hit)) continue;
        float3 e = float3(eps,0,0);
        float3 n = float3(liquid_sdf(c,hit+e) - liquid_sdf(c,hit-e),
                          liquid_sdf(c,hit+e.yxz) - liquid_sdf(c,hit-e.yxz),
                          liquid_sdf(c,hit+e.yzx) - liquid_sdf(c,hit-e.yzx));
        n = dot(n,n) > 0.0f ? normalize(n) : float3(0,1,0);
        float d = liquid_sdf(c,hit);
        if (d > eps) {
            // Conservative advancement exhausted its budget before contact.
            // Keep the safe point without snapping to the wall or adding drag.
            end = liquid_center(c,t+dt) + liquid_to_world(c,hit,t+dt);
            continue;
        }
        if (c.centerKind.w == 4.0f) {
            float3 rest = liquid_local(c,end,t+dt)-hit;
            hit += (1.0f-c.velocityFriction.w)*(rest-dot(n,rest)*n);
        }
        hit += n*max(0.0f,4*eps-d);
        end = liquid_center(c,t+dt) + liquid_to_world(c,hit,t+dt);
        n = liquid_to_world(c,n,t+dt);
        float3 v = liquid_motion(c,end,t+dt), rel = vel-v;
        float normal = dot(n,rel);
        vel = v + max(normal,0.0f)*n + (1.0f-c.velocityFriction.w)*(rel-normal*n);
    }
    uint walls = uint(l.extentWalls.w);
    for (uint a = 0; a < 3; ++a) {
        float lo = l.originH[a], hi = lo + h*l.extentWalls[a];
        if (((walls >> (2*a)) & 1u) && end[a] < lo+eps) {
            end[a] = lo+eps;
            vel[a] = max(vel[a],0.0f);
        }
        if (((walls >> (2*a+1)) & 1u) && end[a] > hi-eps) {
            end[a] = hi-eps;
            vel[a] = min(vel[a],0.0f);
        }
    }
}
