// Yu & Turk reconstruction. One thread owns each sum: the stable APIC radix
// sort orders each cell range by original particle index. Only extrema, page
// flags and failure bits use integer atomics. No mesh stream is appended.
struct Surface {
    float voxel, h, iso, centerSmooth;
    float kr, ks, kn, lambda;
    float mu;
    uint isolated, minimum, count;
    uint side;
    float radius;
    uint vertices;
    float factor;
    float4 origin, low;
};

struct SamplePoint { float4 pos, velocity; }; // radius in pos.w
struct Ellipsoid {
    float4 center; // weight in w
    packed_float3 diag, off, extent, velocity; // symmetric off-diagonal: xy, yz, zx
};

// Periodic indexing bounds the directory by particle count even for distant
// spray. Each of the 27 bins is distinct (side >= 4); the metric test rejects
// every alias. A second sort uses the actual longest support after fitting.
inline int3 bin_coord(float3 p, float h) {
    return int3(clamp(floor(p / h), -1e9f, 1e9f));
}
inline uint bin_index(constant Surface &s, int3 c) {
    uint3 b = uint3(c) & (s.side - 1u);
    return b.x + s.side * (b.y + s.side * b.z);
}
inline int3 bin_delta(uint k) {
    return int3(int(k%3), int((k/3)%3), int(k/9)) - 1;
}

kernel void surface_keys(constant Surface &s [[buffer(4)]], device const SamplePoint *p [[buffer(5)]],
                         device uint2 *pairs [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    pairs[i] = uint2(bin_index(s, bin_coord(p[i].pos.xyz, s.h)), i);
}

// The monotone float encoding lets us take exact, commutative minima by
// integer comparison, including negative coordinates. UINT_MAX means empty.
inline void take_min(device atomic_uint *dst, float x) {
    uint bits = as_type<uint>(x);
    uint key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    uint reduced = simd_min(key);
    if (simd_is_first()) atomic_fetch_min_explicit(dst, reduced, memory_order_relaxed);
}
inline float decode_min(uint key) {
    return as_type<float>(key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu));
}

kernel void surface_classify(device atomic_uint *bounds [[buffer(2)]], constant Surface &s [[buffer(4)]],
                             device const SamplePoint *p [[buffer(5)]], device const uint2 *pairs [[buffer(6)]],
                             device const uint2 *ranges [[buffer(9)]], device uint *keep [[buffer(10)]],
                             uint t [[thread_position_in_grid]]) {
    uint i = pairs[t].y, n = 0;
    float3 x = p[i].pos.xyz;
    int3 b = bin_coord(x, s.h);
    for (uint k = 0; k < 27 && n < s.isolated; ++k) {
        uint2 r = ranges[bin_index(s, b + bin_delta(k))];
        for (uint j = r.x; j < r.y; ++j) {
            uint other = pairs[j].y;
            float3 d = p[other].pos.xyz - x;
            n += uint(other != i && dot(d,d) < s.h*s.h);
        }
    }
    keep[i] = uint(n >= s.isolated);
    if (n >= s.isolated) {
        for (uint a = 0; a < 3; ++a) take_min(bounds+a, x[a]);
    }
}

// Maximum-pivot symmetric Jacobi. Columns stay paired with their eigenvalues;
// the spectral reconstruction only needs the largest, not a sorted basis.
inline float3 eigenframe(float3 diag, float3 off, thread float3x3 &v) {
    float3x3 a = float3x3(float3(diag.x,off.x,off.z), float3(off.x,diag.y,off.y),
                          float3(off.z,off.y,diag.z));
    for (uint step = 0; step < 24; ++step) {
        uint p = 0, q = abs(a[0][2]) > abs(a[0][1]) ? 2 : 1;
        if (abs(a[1][2]) > abs(a[p][q])) { p = 1; q = 2; }
        float apq = a[p][q];
        if (abs(apq) <= max(1e-30f, 1e-7f*(abs(a[0][0])+abs(a[1][1])+abs(a[2][2])))) break;
        float tau = (a[q][q] - a[p][p]) / (2 * apq);
        float t = (tau >= 0 ? 1.f : -1.f) / (abs(tau) + sqrt(1 + tau*tau));
        float c = rsqrt(1 + t*t), sn = c*t;
        uint r = 3 - p - q;
        float arp = a[p][r], arq = a[q][r];
        a[p][p] -= t*apq;
        a[q][q] += t*apq;
        a[p][q] = a[q][p] = 0;
        a[p][r] = a[r][p] = c*arp - sn*arq;
        a[q][r] = a[r][q] = sn*arp + c*arq;
        float3 vp = v[p], vq = v[q];
        v[p] = c*vp - sn*vq;
        v[q] = sn*vp + c*vq;
    }
    return sqrt(max(float3(a[0][0],a[1][1],a[2][2]), 0.f));
}

kernel void surface_fit(device atomic_uint *bounds [[buffer(2)]], constant Surface &s [[buffer(4)]],
                        device const SamplePoint *p [[buffer(5)]], device const uint2 *pairs [[buffer(6)]],
                        device const uint2 *ranges [[buffer(9)]], device const uint *keep [[buffer(10)]],
                        device Ellipsoid *fitted [[buffer(11)]], uint t [[thread_position_in_grid]]) {
    uint i = pairs[t].y;
    if (!keep[i]) return;
    float3 origin;
    for (uint a = 0; a < 3; ++a)
        origin[a] = decode_min(atomic_load_explicit(bounds+a, memory_order_relaxed));
    float4 point = p[i].pos;
    float3 x = point.xyz - origin;
    int3 b = bin_coord(point.xyz, s.h);
    float3 mean = 0, diag = 0, off = 0;
    float sum = 0, rho = 0;
    uint others = 0;
    // Accumulate dimensionless moments relative to this particle. Subtracting
    // the small mean's outer product gives covariance about the weighted mean.
    for (uint k = 0; k < 27; ++k) {
        uint2 r = ranges[bin_index(s, b + bin_delta(k))];
        for (uint j = r.x; j < r.y; ++j) {
            uint other = pairs[j].y;
            float4 q = p[other].pos;
            float3 d = ((q.xyz - origin) - x) / s.h;
            float d2 = dot(d,d);
            if (d2 >= 1 || !keep[other]) continue;
            float w = 1 - d2*sqrt(d2);
            mean += w*d;
            diag += w*d*d;
            off += w*d*d.yzx;
            sum += w;
            float u = (1 - d2) * (q.w / point.w);
            rho += u*u*u;
            others += uint(other != i);
        }
    }
    mean /= sum;
    float3 center = x + s.centerSmooth * s.h * mean;
    float scale = s.kn;
    float3 extent = s.h * scale;
    float3 g = 1.f / extent, crossTerms = 0;
    float longest = extent.x;
    if (others >= s.minimum) {
        float3x3 v = float3x3(1.f);
        float3 sigma = eigenframe(diag/sum - mean*mean, off/sum - mean*mean.yzx, v);
        float top = max(sigma.x, max(sigma.y,sigma.z));
        if (top > 1e-12f) {
            scale = s.ks;
            sigma = max(sigma, top / s.kr);
            float3 axes = s.h * scale * sigma / powr(sigma.x*sigma.y*sigma.z, 1.f/3.f);
            longest = max(axes.x, max(axes.y,axes.z));
            float3 extent2 = 0;
            g = 0;
            for (uint a = 0; a < 3; ++a) {
                float3 axis = v[a];
                g += axis * axis / axes[a];
                crossTerms += axis * axis.yzx / axes[a];
                extent2 += axis * axis * (axes[a]*axes[a]);
            }
            extent = sqrt(extent2);
        }
    }
    fitted[i] = {float4(center, 1.f/(rho*scale*scale*scale)), packed_float3(g),
                 packed_float3(crossTerms), packed_float3(extent), packed_float3(p[i].velocity.xyz)};
    for (uint a = 0; a < 3; ++a) {
        take_min(bounds+3+a, center[a]-extent[a]);
        take_min(bounds+6+a, -center[a]-extent[a]);
    }
    take_min(bounds+9, -longest);
}

// Mark the exact support AABB plus a one-voxel halo. This also covers every
// incident cube of every crossing edge, including at brick corners.
kernel void surface_mark(constant SpUni &u [[buffer(0)]], constant Surface &s [[buffer(4)]],
                         device uint2 *pairs [[buffer(6)]], device const uint *keep [[buffer(10)]],
                         device const Ellipsoid *fitted [[buffer(11)]], device atomic_uint *flags [[buffer(26)]],
                         uint i [[thread_position_in_grid]]) {
    if (!keep[i]) {
        pairs[i] = uint2(s.side*s.side*s.side, i);
        return;
    }
    Ellipsoid e = fitted[i];
    pairs[i] = uint2(bin_index(s, bin_coord(e.center.xyz, s.radius)), i);
    float3 r = e.extent;
    int3 last = int3(sp_bdim(u)) - 1;
    int3 lo = clamp(int3(floor((e.center.xyz-r-s.voxel-s.low.xyz)/(8*s.voxel))), int3(0), last);
    int3 hi = clamp(int3(floor((e.center.xyz+r+s.voxel-s.low.xyz)/(8*s.voxel))), int3(0), last);
    for (int z = lo.z; z <= hi.z; ++z)
        for (int y = lo.y; y <= hi.y; ++y)
            for (int x = lo.x; x <= hi.x; ++x)
                atomic_store_explicit(flags + sp_page_lin(u,uint3(x,y,z)), 1u, memory_order_relaxed);
}

kernel void surface_order(device const uint2 *pairs [[buffer(6)]], device const uint *keep [[buffer(10)]],
                          device const Ellipsoid *fitted [[buffer(11)]], device Ellipsoid *ordered [[buffer(12)]],
                          uint i [[thread_position_in_grid]]) {
    uint src = pairs[i].y;
    if (keep[src]) ordered[i] = fitted[src];
}

inline float3 transform_offset(thread const Ellipsoid &e, float3 d) {
    float3 off = e.off;
    return float3(e.diag)*d + off*d.yzx + off.zxy*d.zxy;
}

// x-fastest within each canonical 8^3 slot. Each lattice sample, including
// those on brick seams, is evaluated once.
inline uint3 lattice(device const uint *bco, uint i) {
    return 8*sp_unpack(bco[i >> 9]) + uint3(i & 7, (i >> 3) & 7, (i >> 6) & 7);
}
inline uint slot_of(constant SpUni &u, device const uint *page, uint3 x) {
    if (any(x >= uint3(sp_cdim(u)))) return SP_NONE;
    uint slot = page[sp_page_lin(u, x >> 3)];
    if (slot == SP_NONE) return SP_NONE;
    return slot*512 + (x.x & 7) + 8*(x.y & 7) + 64*(x.z & 7);
}
kernel void surface_field(device const uint *bco [[buffer(3)]], constant Surface &s [[buffer(4)]],
                          device const uint2 *ranges [[buffer(9)]], device const Ellipsoid *ordered [[buffer(12)]],
                          device float *field [[buffer(13)]], uint i [[thread_position_in_grid]]) {
    float3 x = s.low.xyz + float3(lattice(bco,i))*s.voxel;
    int3 b = bin_coord(x, s.radius);
    float sum = 0;
    for (uint k = 0; k < 27; ++k) {
        uint2 r = ranges[bin_index(s, b + bin_delta(k))];
        for (uint j = r.x; j < r.y; ++j) {
            Ellipsoid e = ordered[j];
            float3 d = x - e.center.xyz;
            if (any(abs(d) > float3(e.extent))) continue;
            float3 q = transform_offset(e,d);
            float u = max(0.f, 1 - dot(q,q));
            sum += e.center.w*u*u*u;
        }
    }
    field[i] = s.iso - sum;
}
// Marching Cubes uses the Blood table verbatim: bit c marks an inside corner
// x + 2y + 4z, and each nibble names one edge (axis * 4 + transverse bits).
struct Cell { uint mask, firstVertex, firstTriangle; };

inline uint3 corner(uint c) { return uint3(c & 1, (c >> 1) & 1, c >> 2); }
inline uint3 edge_start(uint edge) {
    uint a = edge >> 2, b = edge & 3;
    return corner(a == 0 ? b*2 : (a == 1 ? (b & 1) + (b & 2)*2 : b));
}
inline uint crossings(uint mask) {
    return (mask ^ (0u - (mask & 1))) & 0x16u; // corners 1, 2, 4 against 0
}
inline uint edge_bit(uint axis) { return 1u << (1u << axis); }

inline uint2 exclusive(uint2 counts, uint tid, threadgroup uint2 *parts) {
    uint2 prefix = simd_prefix_exclusive_sum(counts);
    if ((tid & 31) == 31) parts[tid >> 5] = prefix + counts;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < (tid >> 5); ++k) prefix += parts[k];
    return prefix;
}

kernel void surface_count(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                          device const uint *bco [[buffer(3)]], device const float *field [[buffer(13)]],
                          constant ulong *cases [[buffer(14)]], device Cell *cells [[buffer(15)]],
                          device uint2 *blocks [[buffer(16)]], uint i [[thread_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]]) {
    threadgroup uint2 parts[8];
    uint3 x = lattice(bco,i);
    uint mask = 0;
    for (uint c = 0; c < 8; ++c) {
        uint j = slot_of(u,page,x+corner(c));
        if (j != SP_NONE && field[j] <= 0) mask |= 1u << c;
    }
    uint2 count = uint2(popcount(crossings(mask)), uint(cases[mask] >> 60));
    uint2 base = exclusive(count,tid,parts);
    cells[i] = {mask,base.x,base.y};
    if (tid == 255) blocks[i >> 8] = base + count;
}

// One group scans contiguous runs of 256-cell totals. The extra entry gives
// exact allocation sizes without reading back the field or individual counts.
kernel void surface_prefix(constant SpUni &u [[buffer(0)]], device uint2 *blocks [[buffer(16)]],
                           uint tid [[thread_position_in_threadgroup]]) {
    threadgroup uint2 parts[8];
    uint n = 2*u.stride, first = n*tid/256, end = n*(tid+1)/256;
    uint2 count = 0;
    for (uint j = first; j < end; ++j) count += blocks[j];
    uint2 base = exclusive(count,tid,parts);
    for (uint j = first; j < end; ++j) {
        uint2 value = blocks[j];
        blocks[j] = base;
        base += value;
    }
    if (tid == 255) blocks[n] = base;
}

inline uint edge_id(device const Cell *cells, device const uint2 *blocks, uint i, uint axis) {
    Cell c = cells[i];
    return blocks[i >> 8].x + c.firstVertex + popcount(crossings(c.mask) & (edge_bit(axis)-1));
}

kernel void surface_emit(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                         device const uint *bco [[buffer(3)]], constant Surface &s [[buffer(4)]],
                         device const float *field [[buffer(13)]], constant ulong *cases [[buffer(14)]],
                         device const Cell *cells [[buffer(15)]], device const uint2 *blocks [[buffer(16)]],
                         device float3 *pos [[buffer(17)]], device uint *indices [[buffer(18)]],
                         device uint *owners [[buffer(19)]], uint i [[thread_position_in_grid]]) {
    Cell c = cells[i];
    if (c.mask == 0 || c.mask == 255) return;
    uint3 x = lattice(bco,i);
    float3 start = s.low.xyz + float3(x)*s.voxel;
    for (uint a = 0; a < 3; ++a) {
        if (!(crossings(c.mask) & edge_bit(a))) continue;
        uint id = edge_id(cells,blocks,i,a);
        uint j = slot_of(u,page,x + corner(1u << a));
        float f = field[i], delta = (j == SP_NONE ? s.iso : field[j]) - f;
        // Keep distinct edge vertices distinct after translation to world f32.
        float bound = abs(s.origin[a]+start[a]) + abs(start[a]) + s.voxel;
        float eps = clamp(2*FLT_EPSILON*bound/s.voxel, 1e-5f, 0.25f);
        float t = abs(delta) > 1e-20f ? clamp(-f/delta, eps, 1-eps) : 0.5f;
        float3 v = start;
        v[a] += t*s.voxel;
        pos[id] = v;
        owners[id] = 3*i+a;
    }
    ulong row = cases[c.mask];
    uint out = 3*(blocks[i >> 8].y + c.firstTriangle), n = 3*uint(row >> 60);
    for (uint k = 0; k < n; ++k, row >>= 4) {
        uint edge = uint(row & 15);
        uint j = slot_of(u,page,x + edge_start(edge));
        indices[out+k] = edge_id(cells,blocks,j,edge >> 2);
    }
}

// Four cubes share each oriented lattice edge, with at most five triangles
// per cube. In an outward closed mesh the outgoing half-edges visit each
// one-ring neighbor exactly once. Record the corner offsets in cube order.
struct Ring { uint count, corner[20]; };

kernel void surface_ring(constant SpUni &u [[buffer(0)]], device const uint *page [[buffer(1)]],
                         device const uint *bco [[buffer(3)]], constant ulong *cases [[buffer(14)]],
                         device const Cell *cells [[buffer(15)]], device const uint2 *blocks [[buffer(16)]],
                         device const uint *indices [[buffer(18)]], device const uint *owners [[buffer(19)]],
                         device Ring *rings [[buffer(20)]], uint v [[thread_position_in_grid]]) {
    uint owner = owners[v], axis = owner % 3;
    uint3 x = lattice(bco,owner/3);
    uint count = 0;
    for (uint k = 0; k < 4; ++k) {
        uint i = slot_of(u,page,x - edge_start(axis*4+k));
        if (i == SP_NONE) continue;
        Cell c = cells[i];
        uint base = 3*(blocks[i >> 8].y + c.firstTriangle);
        uint n = 3*uint(cases[c.mask] >> 60);
        for (uint j = 0; j < n; ++j) {
            if (indices[base+j] == v) rings[v].corner[count++] = base+j;
        }
    }
    rings[v].count = count;
}

inline uint next_corner(uint j) { return (j%3 == 2) ? j-2 : j+1; }
kernel void surface_taubin(constant Surface &s [[buffer(4)]], device const float3 *src [[buffer(17)]],
                           device const uint *indices [[buffer(18)]], device const Ring *rings [[buffer(20)]],
                           device float3 *dst [[buffer(21)]], uint v [[thread_position_in_grid]]) {
    float3 x = src[v], sum = 0;
    uint count = rings[v].count;
    for (uint j = 0; j < count; ++j) sum += src[indices[next_corner(rings[v].corner[j])]] - x;
    dst[v] = x + sum * (s.factor / max(count,1u));
}

struct SurfaceVertex { packed_float3 pos, normal, velocity; packed_float2 uv; };
kernel void surface_finish(constant SpUni &u [[buffer(0)]], constant Surface &s [[buffer(4)]],
                           device const uint2 *ranges [[buffer(9)]], device const Ellipsoid *ordered [[buffer(12)]],
                           device const float3 *pos [[buffer(17)]], device const uint *indices [[buffer(18)]],
                           device const Ring *rings [[buffer(20)]], device SurfaceVertex *out [[buffer(22)]],
                           uint v [[thread_position_in_grid]]) {
    float3 x = pos[v], grad = 0, velocity = 0, nearest = 0;
    float best = FLT_MAX, sum = 0;
    int3 b = bin_coord(x,s.radius);
    for (uint k = 0; k < 27; ++k) {
        uint2 r = ranges[bin_index(s,b+bin_delta(k))];
        for (uint j = r.x; j < r.y; ++j) {
            Ellipsoid e = ordered[j];
            float3 d = x - e.center.xyz;
            float d2 = dot(d,d);
            if (d2 < best) { best = d2; nearest = e.velocity; }
            if (d2 >= s.radius*s.radius) continue;
            float f = 1 - d2/(s.radius*s.radius), w = f*f*f;
            velocity += w*float3(e.velocity);
            sum += w;
            // Exact gradient of iso - sum w (1 - |G d|^2)^3; G is symmetric.
            float3 q = transform_offset(e,d);
            float t = max(0.f, 1 - dot(q,q));
            grad += (6*e.center.w*t*t)*transform_offset(e,q);
        }
    }
    if (sum > 1e-15f) velocity /= sum;
    else {
        if (best == FLT_MAX) {
            uint2 spray = ranges[s.side*s.side*s.side];
            uint bulkCount = spray.y ? spray.x : s.count;
            for (uint j = 0; j < bulkCount; ++j) {
                float3 d = x - ordered[j].center.xyz;
                if (dot(d,d) < best) { best = dot(d,d); nearest = ordered[j].velocity; }
            }
        }
        velocity = nearest;
    }
    if (dot(grad,grad) < 1e-16f) {
        grad = 0;
        for (uint j = 0; j < rings[v].count; ++j) {
            uint a = next_corner(rings[v].corner[j]), c = next_corner(a);
            grad += cross(pos[indices[a]]-x, pos[indices[c]]-x);
        }
    }
    float3 normal = dot(grad,grad) > 0 ? normalize(grad) : float3(0,1,0);
    float3 axis = abs(normal), rel = (x - s.low.xyz) / (float3(sp_cdim(u))*s.voxel);
    float2 uv = axis.y >= max(axis.x,axis.z) ? rel.xz : (axis.x >= axis.z ? rel.zy : rel.xy);
    out[v] = {packed_float3(x+s.origin.xyz), packed_float3(normal), packed_float3(velocity), packed_float2(uv)};
}

// Reject a mesh that lost a triangle to f32 rounding at the world origin.
// Dropping individual triangles here would open a hole in a closed surface.
kernel void surface_check(device const uint *indices [[buffer(18)]], device const SurfaceVertex *out [[buffer(22)]],
                          device atomic_uint *invalid [[buffer(23)]], uint t [[thread_position_in_grid]]) {
    float3 a = out[indices[3*t]].pos;
    float3 b = out[indices[3*t+1]].pos;
    float3 c = out[indices[3*t+2]].pos;
    if (all(cross(b-a,c-a) == 0)) atomic_store_explicit(invalid,1u,memory_order_relaxed);
}

static_assert(sizeof(Surface) == 96 && __builtin_offsetof(Surface,origin) == 64, "surface uniforms");
static_assert(sizeof(SamplePoint) == 32 && sizeof(Ellipsoid) == 64, "surface kernels");
static_assert(sizeof(Cell) == 12 && sizeof(Ring) == 84 && sizeof(SurfaceVertex) == 44, "surface mesh");
