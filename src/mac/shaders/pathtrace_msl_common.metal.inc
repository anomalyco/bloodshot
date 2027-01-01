#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct Vertex {
    packed_float3 p, n;
    float2 uv;
};
struct Object {
    float4 x, y, z, origin, base, emit, medium, finish;
    float4 optic, detail, maps, pbr, coat, film, closeX, closeY, closeZ, closeOrigin, cone, lamp, media, scatter;
    float4 fuzz, surface, aux_maps, spec_tint;
    float4 nx, ny, nz;
    uint4 span, label;
};
static_assert(sizeof(Object) == 496, "Object ABI");
struct Camera {
    float4 eye, target, sky, quality, limits, tuning, dome, air, dust, env, reuse, closeEye, closeTarget, shutter, lattice, grid, temporal,
    bank, aerosol, extent;
};
static_assert(sizeof(Camera) == 320, "Camera ABI");
static_assert(__builtin_offsetof(Camera, target) == 16 && __builtin_offsetof(Camera, sky) == 32 &&
              __builtin_offsetof(Camera, quality) == 48 && __builtin_offsetof(Camera, limits) == 64 &&
              __builtin_offsetof(Camera, tuning) == 80 && __builtin_offsetof(Camera, dome) == 96 &&
              __builtin_offsetof(Camera, air) == 112 && __builtin_offsetof(Camera, dust) == 128 &&
              __builtin_offsetof(Camera, env) == 144 && __builtin_offsetof(Camera, reuse) == 160 &&
              __builtin_offsetof(Camera, closeEye) == 176 && __builtin_offsetof(Camera, closeTarget) == 192 &&
              __builtin_offsetof(Camera, shutter) == 208 && __builtin_offsetof(Camera, lattice) == 224 &&
              __builtin_offsetof(Camera, grid) == 240 && __builtin_offsetof(Camera, temporal) == 256 &&
              __builtin_offsetof(Camera, bank) == 272 && __builtin_offsetof(Camera, aerosol) == 288 &&
              __builtin_offsetof(Camera, extent) == 304, "Camera ABI offsets");
struct TraceExtra { float4 fog0, fog1, fog2, pupil, fog3, fog4, air0, air1, envCam; };
static_assert(sizeof(TraceExtra) == 144, "TraceExtra ABI");
struct Net { uint4 a,b,c; };
// Active as well as inactive branches are constant in the trace PSO.
// The control pipeline and non-trace entry points inspect the packet.
bool temporal_filter(constant Camera &c) { return runtime_features ? c.temporal.y>0 : has_temporal; }
bool spatial_filter(constant Camera &c) { return runtime_features ? c.quality.z>0 : has_filter; }
bool split_glass(constant Camera &c) { return runtime_features ? c.shutter.z>0 : has_split; }
bool probe_grid(constant Camera &c) { return runtime_features ? c.grid.w>0 : has_probes; }
float probe_weight(constant Camera &c, float3 pos, float3 n) {
    if (!probe_grid(c)) return 0.f;
    float3 coord = (pos - c.lattice.xyz) / c.lattice.w + .16f * n;
    float3 upper = max(float3(0.f), c.grid.xyz - 1.f);
    float3 clamped = clamp(coord, float3(0.f), upper);
    return 1.f - smoothstep(.5f, 1.5f, length(coord - clamped));
}
// Tagged shadow-ignore token: 0 = none, 1..255 = single shadow_group,
// kIgnoreMaskTag | obj_idx = light carries a 32-bit ignore_mask in fuzz.xy
// (bit g-1 = shadow_group g for g in 1..=32), unioned with its single ignore.
constant uint kIgnoreMaskTag = 0x80000000u;
constant uint kCameraOnlyBit = 1u << 18u;
inline uint lamp_ignore_single(device const Object &lamp) {
    float k = lamp.finish.w;
    if (k == 5) return (uint(lamp.origin.w) >> 1u) & 255u;
    return (k == 1 || k == 2 || k == 3 || k == 7 || k == 8) ? uint(lamp.cone.w) : 0u;
}
inline uint lamp_ignore_mask(device const Object &lamp) {
    float k = lamp.finish.w;
    if (k == 1 || k == 2 || k == 3 || k == 5 || k == 7 || k == 8)
        return uint(lamp.fuzz.x) | (uint(lamp.fuzz.y) << 16u);
    return 0u;
}
inline uint lamp_ignore(device const Object &lamp, uint id) {
    if (!has_shadow_groups) return 0u;
    if (lamp_ignore_mask(lamp) != 0u) return kIgnoreMaskTag | id;
    return lamp_ignore_single(lamp);
}
inline bool shadow_group_ignored(device const Object *objects, uint ignore, uint group) {
    if (!has_shadow_groups || !ignore || !group) return false;
    if ((ignore & kIgnoreMaskTag) == 0u) return group == ignore;
    device const Object &lamp = objects[ignore & ~kIgnoreMaskTag];
    if (group == lamp_ignore_single(lamp)) return true;
    return group <= 32u && ((lamp_ignore_mask(lamp) >> (group - 1u)) & 1u) != 0u;
}
constant uint kLightGroupCount = 8u;
struct LightGroups { float3 g[kLightGroupCount]; };
inline uint object_light_group(device const Object &o) {
    if (!write_light_groups) return 0u;
    return (o.finish.w >= 0.f || o.finish.w == -3.f) ? ((uint(o.origin.w) >> 10u) & 7u) : 0u;
}
inline void lg_add(thread LightGroups *lg, uint group, float3 power) {
    if (write_light_groups && lg) lg->g[group & 7u] += power;
}
bool key_light(constant Camera &c) { return runtime_features ? c.tuning.w>0 : has_sun; }
bool winsorize(constant Camera &c) { return runtime_features ? c.limits.x>0 : has_knee; }
constant float pi = M_PI_F;

float peak(float3 c) { return max(c.r,max(c.g,c.b)); }
float lum(float3 c) { return dot(c,float3(.2126f,.7152f,.0722f)); }
float sq(float x) { return x*x; }
float pow5(float x) { return sq(sq(x))*x; }
float mis(float p, float q) {
    // Bit-level checks stay intact under MTLMathModeFast (unlike isfinite/NaN compares).
    uint bp = as_type<uint>(p), bq = as_type<uint>(q);
    if ((bp & 0x7fffffffu) > 0x7f800000u || (bq & 0x7fffffffu) > 0x7f800000u) return 0.f;
    if (bp == 0x7f800000u) return bq == 0x7f800000u ? .5f : 1.f;
    if (bq == 0x7f800000u || bp == 0u || bp >= 0x80000000u) return 0.f;
    if (bq == 0u || bq >= 0x80000000u) return 1.f;
    if (bp == bq) return .5f;
    // Scale both operands by an exact power of two away from subnormals and FLT_MAX
    // so MTLMathModeFast reciprocal divides cannot flush or overflow.
    uint bm = max(bp, bq);
    if (bm < 0x0c000000u) {
        p = bp < 0x00800000u ? float(bp) * 0x1p-85f : p * 0x1p+64f;
        q = bq < 0x00800000u ? float(bq) * 0x1p-85f : q * 0x1p+64f;
    } else if (bm > 0x7d000000u) {
        p *= 0x1p-64f;
        q *= 0x1p-64f;
    }
    float r = bp > bq ? q / p : p / q;
    float r2 = r * r;
    return (bp > bq ? 1.f : r2) / (1.f + r2);
}

uint hash32(uint a) {
    a ^= a>>16;
    a *= 0x7feb352du;
    a ^= a>>15;
    a *= 0x846ca68bu;
    return a^(a>>16);
}
float3 basis_x(float3 n) {
    return normalize(cross(abs(n.y) < .999f ? float3(0,1,0) : float3(0,0,1),n));
}
// A surface tangent can switch poles. A crane shot must keep north up.
float3 lens_right(float3 n) { float3 r=float3(n.z,0.f,-n.x);
    return dot(r,r)>1e-12f ? normalize(r) : float3(1,0,0); }
float2 polar(float angle) { return float2(cos(2*pi*angle),sin(2*pi*angle)); }

float4 plasma_hash(uint4 k) {
    k ^= k>>16;
    k *= 0x7feb352du;
    k ^= k>>15;
    k *= 0x846ca68bu;
    return float4(k>>8)*0x1p-24f;
}
float plasma_noise(float3 p) {
    int3 i = int3(floor(p));
    float3 f = fract(p);
    f = f*f*(3-2*f);
    uint4 k = uint4(0,1,379,380)+uint(i.x)+379u*uint(i.y)+104729u*uint(i.z);
    float4 v = mix(plasma_hash(k),plasma_hash(k+104729u),f.z);
    float2 u = mix(v.xz,v.yw,f.x);
    return mix(u.x,u.y,f.y);
}

using Tree=acceleration_structure<WORLD_TAGS>;
using Query=intersector<triangle_data,WORLD_TAGS>;
auto intersect_ray(intersector<triangle_data,instancing> q,ray r,instance_acceleration_structure tree,uint mask,float) {
    return q.intersect(r,tree,mask);
}
#if MOVING
auto intersect_ray(Query q,ray r,Tree tree,uint mask,float time) {
    return q.intersect(r,tree,mask,time);
}
#endif

float2 pupil(float2 u, float blades, float turn) {
    if (blades<3) return polar(u.x)*sqrt(u.y);
    // Choose a fan triangle uniformly, then draw uniformly in its area.
    float t=u.x*blades;
    float a=floor(t)/blades+turn/360.f;
    return mix(polar(a),polar(a+1/blades),fract(t))*sqrt(u.y);
}
struct Lens {
    float3 eye, fwd, right, up;
    float slope, focus, radius;
    float2 shift; // principal ray offset in raster units divided by image size
};
Lens lens_at(constant Camera &c, float time) {
    float t=has_motion && c.closeEye.w>0 ? time : 0;
    float4 e=mix(c.eye,c.closeEye,t), target=mix(c.target,c.closeTarget,t);
    float3 diff=target.xyz-e.xyz;
    if (dot(diff,diff)<=1e-20f) diff=c.target.xyz-c.eye.xyz;
    float3 f=dot(diff,diff)>1e-20f ? normalize(diff) : float3(0,0,1), right=lens_right(-f);
    float spin=c.bank.y-c.bank.x;
    // Keep IEEE division under MTLMathModeRelaxed so near-half-turn wraps match CPU and PassReveal3D.
    float a=(c.bank.x+t*(spin-360.f*round(precise::divide(spin,360.f))))*.01745329252f;
    right=cos(a)*right-sin(a)*cross(right,f);
    if (t>0) {
        float3 open_diff=c.target.xyz-c.eye.xyz;
        float3 open_f=dot(open_diff,open_diff)>1e-20f ? normalize(open_diff) : float3(0,0,1);
        if (max(abs(f.y),abs(open_f.y))>.997f) {
            // Interpolate endpoint frames rather than crossing the zenith
            // reference-axis change in the middle of a single shutter.
            float3 close_diff=c.closeTarget.xyz-c.closeEye.xyz;
            float3 first=-open_f, last=-(dot(close_diff,close_diff)>1e-20f ? normalize(close_diff) : open_f);
            float3 r0=lens_right(first),r1=lens_right(last);
            float2 a=c.bank.xy*.01745329252f;
            float3 b=mix(cos(a.x)*r0+sin(a.x)*cross(r0,first),cos(a.y)*r1+sin(a.y)*cross(r1,last),t);
            if (dot(b,b)>1e-9f) {
                float3 proj=b-f*dot(b,f);
                if (dot(proj,proj)>1e-12f) right=normalize(proj);
            }
        }
    }
    return Lens{e.xyz,f,right,cross(right,f),e.w,target.w,mix(c.sky.w,c.shutter.x,t),c.tuning.xy*float2(1,-1)};
}
float3 film_axis(Lens l,float2 p,float2 size) {
    float2 uv=(p-.5f*size+l.shift*size)*float2(2,-2)*l.slope/size.y;
    return l.fwd+l.right*uv.x+l.up*uv.y;
}

// Both the initial ray and a refilled path lane must sample the same lens.
struct PupilRay { float3 offset, dir; float flux; };
inline PupilRay through_pupil(Lens l, constant Camera &c, float4 optics,
                              float2 p, float2 size, float2 u) {
    float3 axis=film_axis(l,p,size);
    float2 disk=0;
    float flux=1;
    if (l.radius>0) {
        if (optics.x>0) {
            // A second circular stop walks across the exit pupil with the
            // chief ray's field tangent. Keep the origin inside both stops.
            float2 field=(p-.5f*size+l.shift*size)*float2(2,-2)/length(size);
            float2 d=field*min(.60f*optics.x,.95f/max(length(field),1e-6f));
            float2 rim=pupil(float2(u.x,1),c.bank.z,c.bank.w);
            float t;
            if (c.bank.z<3) {
                // Equal circles: sample about their midpoint for low variance.
                // The nearer of the two rims bounds each radial sector.
                float b=abs(dot(rim,d))*.5f;
                t=sqrt(1.f-.25f*dot(d,d)+b*b)-b;
                disk=rim*(sqrt(u.y)*t)-.5f*d;
            } else {
                // Fan triangle: intersect its radial segment with |t*rim+d|=1.
                float a=dot(rim,rim), b=dot(rim,d);
                t=min(1.f,(sqrt(b*b+a*(1.f-dot(d,d)))-b)/a);
                disk=rim*(sqrt(u.y)*t);
            }
            // Area Jacobian of the clipped sector. No rejection, singular
            // inverse-area gain or extra random dimensions at the corners.
            flux=t*t;
        } else disk=pupil(u,c.bank.z,c.bank.w);
        disk.x*=optics.y;
        disk*=l.radius;
    }
    float3 offset=l.right*disk.x+l.up*disk.y;
    // Intersect the pinhole ray with z = focus + dot(slope,xy).
    // Multiply through by the denominator: even a grazing ray through
    // the tilted focal plane has a well-defined direction at infinity.
    if (any(optics.zw!=0)) {
        float2 xy=float2(dot(axis,l.right),dot(axis,l.up));
        return PupilRay{offset,normalize(axis*l.focus-offset*(1.f-dot(xy,optics.zw))),flux};
    }
    return PupilRay{offset,normalize(axis*l.focus-offset),flux};
}
float uniform01(uint key) { return (float(hash32(key)>>9)+.5f)*0x1p-23f; }

// Piecewise-constant sensor bands. Sample one wavelength within each band,
// sharing the lens and path decisions across a triplet for primary glass.
// Collapse RGB only at the first dispersive interface; later shells keep λ.
float wavelength(uint band, float u) {
    return band==0 ? .600f+.070f*u : band==1 ? .510f+.090f*u : .425f+.085f*u;
}
float hero_wavelength(uint band, uint seed) {
    return wavelength(band,uniform01(seed));
}
float cauchy(float nd, float b, float lambda) {
    return nd+b*(1/sq(lambda)-1/sq(.5876f));
}
// 8-slot priority-sorted nested dielectric stack (Schmidt & Budge 2002).
// Entries stay sorted ascending by priority; equal priorities keep LIFO order
// (most-recently-entered at the top), so default priority 0 preserves LIFO.
constant int kMediumStackCap = 8;
struct MediumStack {
    int id[8];
    uchar prio[8];
    int n;
};
static inline MediumStack medium_empty() {
    return MediumStack{{-1,-1,-1,-1,-1,-1,-1,-1},{0,0,0,0,0,0,0,0},0};
}
static inline int medium_top(thread const MediumStack &st) { return st.n>0 ? st.id[st.n-1] : -1; }
static inline uchar medium_top_prio(thread const MediumStack &st) { return (has_mat_ext || has_hetero_medium) && st.n>0 ? st.prio[st.n-1] : uchar(0); }
static inline bool medium_has(thread const MediumStack &st, int obj) {
    for (int i=st.n-1;i>=0;--i)
        if (st.id[i]==obj) return true;
    return false;
}
static inline void medium_push(thread MediumStack &st, int obj, uchar prio=0) {
    if (medium_has(st,obj)) return;
    if (!has_mat_ext && !has_hetero_medium) {
        // All priorities tie. Preserve the eight-slot overflow rule.
        if (st.n<kMediumStackCap) ++st.n;
        st.id[st.n-1]=obj;
        return;
    }
    int pos=st.n;
    while (pos>0 && st.prio[pos-1]>prio) --pos;
    if (st.n<kMediumStackCap) {
        for (int j=st.n;j>pos;--j) {
            st.id[j]=st.id[j-1];
            st.prio[j]=st.prio[j-1];
        }
        st.id[pos]=obj;
        st.prio[pos]=prio;
        ++st.n;
    } else if (pos==0) {
        return; // strictly lower priority than all 8 active media
    } else if (prio>st.prio[0]) {
        for (int j=0;j+1<pos;++j) {
            st.id[j]=st.id[j+1];
            st.prio[j]=st.prio[j+1];
        }
        st.id[pos-1]=obj;
        st.prio[pos-1]=prio;
    } else {
        st.id[kMediumStackCap-1]=obj;
        st.prio[kMediumStackCap-1]=prio;
    }
}
static inline int medium_remove(thread MediumStack &st, int obj) {
    if (st.n && medium_top(st)==obj) { --st.n; return medium_top(st); }
    for (int i=st.n-2;i>=0;--i) if (st.id[i]==obj) {
        for (int j=i;j+1<st.n;++j) {
            st.id[j]=st.id[j+1];
            if (has_mat_ext || has_hetero_medium) st.prio[j]=st.prio[j+1];
        }
        --st.n;
        return medium_top(st);
    }
    return medium_top(st);
}
static inline int medium_after_remove(thread const MediumStack &st, int obj) {
    // Removing a buried or absent medium leaves the active medium unchanged.
    int top=medium_top(st);
    return top==obj ? (st.n>=2 ? st.id[st.n-2] : -1) : top;
}
// True when crossing an interior boundary occluded by a higher-priority (or,
// on exit, currently active) enclosing dielectric. Callers still push/remove
// the entry so the stack stays accurate once the outer medium is exited.
static inline bool medium_false_boundary(thread const MediumStack &st, int hitId, uchar hitPrio, bool entering) {
    if (st.n<=0) return false;
    return entering ? (hitPrio<medium_top_prio(st)) : (st.id[st.n-1]!=hitId);
}
static inline float obj_ior(device const Object &o, bool disp, float lambda) {
    return disp && o.optic.z>0 && lambda>0 ? cauchy(o.medium.w,o.optic.z,lambda) : o.medium.w;
}
static inline float medium_eta(device const Object *objects, thread const MediumStack &media,
                               int inside, int hitId, uchar hitPrio, float ior, bool entering, bool disp, float lambda) {
    if (entering) {
        if (inside<0) return 1.f/ior;
        if (hitPrio<medium_top_prio(media)) return 1.f;
        float n_from=obj_ior(objects[inside],disp,lambda);
        return n_from==ior ? 1.f : n_from/ior;
    }
    int outer=medium_after_remove(media,hitId);
    if (outer<0) return ior;
    if (inside>=0 && inside==outer && inside!=hitId) return 1.f;
    float n_to=obj_ior(objects[outer],disp,lambda);
    return ior==n_to ? 1.f : ior/n_to;
}

// World-space spatial-hash caustic cache shared by photons() and path().
// Each slot stores uint4(tag, r, g, b) with Q16.16 irradiance / pi.
constant uint kCausticHashSlots = 1u << 20;
constant uint kCausticHashMask = kCausticHashSlots - 1u;
constant uint kCausticHashProbes = 8u;

// Overlap band for the 6 signed-axis normal buckets, as |n[ax]| / max(|n|).
// Lookup blends faces smoothly above kCausticReadRatio (~36.9..53.1 deg across
// a 45 deg seam); deposit fills a wider guard band above kCausticDepositRatio
// (~21.8..68.2 deg) so bilinear neighbors stay full, while cardinal 0/90 deg
// receivers still touch a single bucket with no cross-talk.
constant float kCausticDepositRatio = 0.40f;
constant float kCausticReadRatio = 0.75f;

inline float3 caustic_axis_weights(float3 a, float amax) {
    float3 w = smoothstep(float3(kCausticReadRatio), float3(1.f), a / amax);
    return w / (w.x + w.y + w.z);
}
// Chain non-linear hash32 mixes per axis: plain XOR of (coord * odd_prime)
// cancels two's-complement negation on pairs of odd coordinates ((-x, -z) == (x, z)).
inline uint caustic_cell_hash(int3 c, uint nb) {
    uint h = hash32(uint(c.x) ^ 0x8da6b343u);
    h = hash32(h ^ uint(c.y));
    h = hash32(h ^ uint(c.z));
    return hash32(h ^ nb);
}
inline uint caustic_cell_tag(int3 c, uint nb) {
    uint h = hash32(uint(c.z) ^ 0x27d4eb2du);
    h = hash32(h + uint(c.x) * 0x165667b1u);
    h = hash32(h + uint(c.y) * 0x85ebca6bu);
    h = hash32(h + (nb + 1u) * 0xc2b2ae35u);
    return h == 0u ? 1u : h;
}
inline float3 caustic_hash_read(device const uint4 *table, int3 c, uint nb) {
    uint slot = caustic_cell_hash(c, nb) & kCausticHashMask;
    uint tag = caustic_cell_tag(c, nb);
    for (uint k = 0; k < kCausticHashProbes; ++k) {
        uint4 e = table[(slot + k) & kCausticHashMask];
        if (e.x == 0u) return float3(0.f);
        if (e.x == tag) return float3(e.yzw) * (1.f / 65536.f);
    }
    return float3(0.f);
}
inline int3 caustic_cell_coord(uint ax, int cu, int cv, int ck) {
    if (ax == 0u) return int3(ck, cu, cv);
    if (ax == 1u) return int3(cv, ck, cu);
    return int3(cu, cv, ck);
}
// Bilinear in the two tangent axes of one signed geometric-normal face. Each
// neighbor column projects onto the receiver's tangent plane and sums the two
// nearest normal-axis slices (three when tilted so a sloped cell stays covered),
// keeping both exact cell boundaries (such as y == 0) and sloped walls lossless.
inline float3 caustic_hash_lookup_face(device const uint4 *table, float3 q, float3 n, uint ax) {
    float nn = ax == 0u ? n.x : (ax == 1u ? n.y : n.z);
    uint nb = (ax << 1u) | (nn < 0.f ? 1u : 0u);
    float qn = ax == 0u ? q.x : (ax == 1u ? q.y : q.z);
    float2 quv0 = ax == 0u ? q.yz : (ax == 1u ? q.zx : q.xy);
    float2 nuv = ax == 0u ? n.yz : (ax == 1u ? n.zx : n.xy);
    float2 slope = nuv / nn;
    bool threeSlice = 0.5f * (abs(slope.x) + abs(slope.y)) > 0.25f;
    float2 quv = quv0 - 0.5f;
    int2 i0 = int2(floor(quv));
    float2 f = quv - float2(i0);
    float3 sum = float3(0.f);
    for (int dv = 0; dv < 2; ++dv) {
        float wv = dv == 0 ? (1.f - f.y) : f.y;
        for (int du = 0; du < 2; ++du) {
            float w = wv * (du == 0 ? (1.f - f.x) : f.x);
            int cu = i0.x + du, cv = i0.y + dv;
            float2 d = float2(float(cu) + 0.5f, float(cv) + 0.5f) - quv0;
            float qnc = qn - dot(slope, d);
            int kc = int(floor(qnc));
            int k1 = (qnc - float(kc)) < 0.5f ? kc - 1 : kc + 1;
            float3 v = caustic_hash_read(table, caustic_cell_coord(ax, cu, cv, kc), nb)
                     + caustic_hash_read(table, caustic_cell_coord(ax, cu, cv, k1), nb);
            if (threeSlice)
                v += caustic_hash_read(table, caustic_cell_coord(ax, cu, cv, 2 * kc - k1), nb);
            sum += w * v;
        }
    }
    return sum;
}
inline float3 caustic_hash_lookup(device const uint4 *table, float3 pos, float3 ng, float cell) {
    float len2 = dot(ng, ng);
    if (!(len2 > 0.f) || !(cell > 0.f)) return float3(0.f);
    float3 n = ng * rsqrt(len2);
    float3 a = abs(n);
    float amax = max(a.x, max(a.y, a.z));
    if (!(amax > 0.f)) return float3(0.f);
    float3 w = caustic_axis_weights(a, amax);
    float3 q = pos / cell;
    float3 sum = float3(0.f);
    for (uint ax = 0u; ax < 3u; ++ax)
        if (w[ax] > 0.f) sum += w[ax] * caustic_hash_lookup_face(table, q, n, ax);
    return sum;
}
