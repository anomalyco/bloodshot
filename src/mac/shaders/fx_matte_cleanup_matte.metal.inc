#include <metal_stdlib>
using namespace metal;

struct Tap {
    int offset;
    float weight;
};
struct Matte {
    uint halo, inner, count, mode, pad;
    float blend, protection;
    Tap taps[440];
};
static_assert(sizeof(Tap) == 8 && __builtin_offsetof(Tap, weight) == 4, "BsMatteTap ABI");
static_assert(sizeof(Matte) == 3548 && __builtin_offsetof(Matte, blend) == 20 && __builtin_offsetof(Matte, taps) == 28, "BsMatte ABI");

// Only newly covered area needs a colour donor. Reducing coverage never pulls
// RGB from the screen or blurs the surviving subject's texture.
inline float4 cover(float4 c, float a, float4 donor) {
    if (a == c.a) return c;
    if (a <= 0.0f) return float4(0);
    if (a < c.a) return float4(c.rgb * (a / c.a), a);
    return float4(c.rgb + (a - c.a) * (donor.rgb / max(donor.a, 1e-20f)), a);
}

inline float4 extreme(threadgroup const float4 *tile, int centre, constant Matte &u,
                      float4 best, uint start, uint end) {
    bool spread = u.mode == 1;
    float limit = spread ? 1.0f : 0.0f;
    for (uint i = start; i < end && best.a != limit; ++i) {
        float4 v = tile[centre + u.taps[i].offset];
        if (spread ? v.a > best.a : v.a < best.a) best = v;
    }
    return best;
}

inline float4 feather(threadgroup const float4 *tile, int centre, constant Matte &u, float4 c) {
    float mass = 1.0f, change = 0.0f;
    float4 donors = 0;
    for (uint i = 0; i < u.count; ++i) {
        float4 v = tile[centre + u.taps[i].offset];
        float d = v.a - c.a;
        float range = 1.0f - u.protection * d * d;
        float w = u.taps[i].weight * range * range;
        mass += w;
        change += w * d;
        donors += v * (d > 0.0f ? w : 0.0f);
    }
    return cover(c, saturate(c.a + u.blend * change / mass), donors);
}

kernel void fx_matte_cleanup(texture2d<float, access::read> src [[texture(0)]],
                             texture2d<float, access::write> dst [[texture(1)]],
                             constant Matte &u [[buffer(0)]], uint2 q [[thread_position_in_grid]],
                             uint2 local [[thread_position_in_threadgroup]],
                             uint2 size [[threads_per_threadgroup]]) {
    // bs_metal_dispatch uses up to 16 x 16 threads. Include the disk halo, even
    // on partial groups. Flat-alpha tiles need neither neighbourhood reduction.
    threadgroup float4 tile[40 * 40];
    threadgroup atomic_uint varied;
    if (all(local == 0)) atomic_store_explicit(&varied, 0u, memory_order_relaxed);
    int2 origin = int2(q - local) - int(u.pad + u.halo);
    int2 hi = int2(src.get_width(), src.get_height()) - 1;
    float anchor = src.read(uint2(clamp(origin + int(u.halo), int2(0), hi))).a;
    bool changed = false;
    for (uint y = local.y; y < size.y + 2 * u.halo; y += size.y) {
        for (uint x = local.x; x < size.x + 2 * u.halo; x += size.x) {
            int2 p = origin + int2(x,y), inside = clamp(p, int2(0), hi);
            float4 v = u.pad && any(p != inside) ? float4(0) : src.read(uint2(inside));
            v.rgb = clamp(v.rgb, 0.0f, v.a);
            tile[y * 40 + x] = v;
            changed |= v.a != anchor;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_any(changed) && simd_is_first()) atomic_store_explicit(&varied, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int centre = int((local.y + u.halo) * 40 + local.x + u.halo);
    float4 c = tile[centre], out = c;
    if (atomic_load_explicit(&varied, memory_order_relaxed)) {
        if (u.mode == 2) {
            out = feather(tile, centre, u, c);
        } else {
            float4 best = extreme(tile, centre, u, c, 0, u.inner);
            out = cover(c, best.a, best);
            if (u.inner < u.count) {
                float4 next = extreme(tile, centre, u, best, u.inner, u.count);
                out = mix(out, cover(c, next.a, next), u.blend);
            }
        }
    }
    dst.write(u.pad ? out.aaaa : out, q);
}
