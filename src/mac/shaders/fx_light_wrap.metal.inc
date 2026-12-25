#include <metal_stdlib>
using namespace metal;
struct Args {
    float4 basis, at;
    uint2 size;
    uint reach, edge;
    float strength, slope;
    uint lighten, matte;
    float2 taps[65];
};
static_assert(sizeof(Args) == 592 && alignof(Args) == 16 && __builtin_offsetof(Args, size) == 32 &&
    __builtin_offsetof(Args, reach) == 40 && __builtin_offsetof(Args, taps) == 64, "WrapParams ABI");
struct Cell {
    float2 mass;
    half4 light;
};
constexpr sampler linearZero(coord::pixel, filter::linear, address::clamp_to_zero);

// Each tile is classified from this exact input, not an estimated pre-FX
// rectangle. Bit 0: contains a receiver. Bit 1: contains a potential donor.
kernel void wrap_tiles(texture2d<float,access::read> src [[texture(0)]],
                       constant Args &u [[buffer(0)]], device uint *flags [[buffer(1)]],
                       uint2 g [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint bits;
    if (all(t == 0)) atomic_store_explicit(&bits, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint hit = 0;
    for (uint j=0; j<4; ++j) {
        uint2 q = g*32 + t + 16*uint2(j&1,j>>1);
        if (all(q < u.size)) {
            float a = src.read(q).a;
            hit |= (a > 0 ? 1u : 0u) | (a < 1 ? 2u : 0u);
        }
    }
    uint v = simd_or(hit);
    if (simd_is_first()) atomic_fetch_or_explicit(&bits,v,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (all(t == 0)) flags[g.y*((u.size.x+31)/32)+g.x] = atomic_load_explicit(&bits,memory_order_relaxed);
}

kernel void wrap_rows(texture2d<float,access::read> src [[texture(0)]],
                      texture2d<float,access::sample> back [[texture(1)]],
                      constant Args &u [[buffer(0)]], device const uint *flags [[buffer(1)]],
                      device Cell *rows [[buffer(2)]], uint2 t [[thread_position_in_threadgroup]],
                      uint2 g [[threadgroup_position_in_grid]]) {
    uint2 start = g*uint2(32,8), q = start+t;
    uint stride = (u.size.x+31)/32;
    uint lo = max(int(start.y)-int(u.reach),0)/32;
    uint hi = min(start.y+7+u.reach,u.size.y-1)/32;
    uint need = 0;
    for (uint y=lo; y<=hi; ++y)
        need |= flags[y*stride+g.x];
    if (!(need&1)) return; // no vertical reader can reach any of these rows
    lo = max(int(start.x)-int(u.reach),0)/32;
    hi = min(start.x+31+u.reach,u.size.x-1)/32;
    uint donate = 0;
    for (uint x=lo; x<=hi; ++x)
        donate |= flags[(start.y/32)*stride+x];
    if (!(donate&2)) {
        if (all(q < u.size)) rows[q.y*u.size.x+q.x] = Cell{float2(0,1),half4(0)};
        return;
    }
    threadgroup float4 light[8*160];
    threadgroup float cover[8*160];
    for (uint i=t.x; i < 32+2*u.reach; i+=32) {
        uint2 p = uint2(clamp(int(start.x+i)-int(u.reach),0,int(u.size.x)-1), min(q.y,u.size.y-1));
        float a = saturate(src.read(p).a);
        uint j = t.y*160+i;
        cover[j] = a;
        float2 d = float2(p)+0.5f-u.at.xy;
        float2 place = u.at.zw + float2(dot(u.basis.xy,d), dot(u.basis.zw,d));
        // Multiply before filtering so a completely occluded color cannot leak.
        float4 b = a == 1.0f ? float4(0) : back.sample(linearZero,place);
        light[j] = b.a > 0.0f ? (1.0f-a)*b : float4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any(q >= u.size)) return;
    uint j = t.y*160+t.x+u.reach;
    float2 mass = float2(1.0f-cover[j],cover[j])*u.taps[0];
    float4 lum = light[j]*u.taps[0].x;
    for (uint i=1; i<=u.reach; ++i) {
        float pair = cover[j-i]+cover[j+i];
        mass += float2(2.0f-pair,pair)*u.taps[i];
        lum += (light[j-i]+light[j+i])*u.taps[i].x;
    }
    rows[q.y*u.size.x+q.x] = Cell{mass,half4(lum)};
}

kernel void wrap_resolve(texture2d<float,access::read> src [[texture(0)]],
                         texture2d<float,access::write> dst [[texture(1)]],
                         constant Args &u [[buffer(0)]], device const uint *flags [[buffer(1)]],
                         device const Cell *rows [[buffer(2)]], uint2 t [[thread_position_in_threadgroup]],
                         uint2 g [[threadgroup_position_in_grid]]) {
    uint2 start = g*uint2(8,32), q = start+t;
    uint stride = (u.size.x+31)/32;
    uint mask = flags[g.y*stride+start.x/32];
    if (mask == 1) {
        uint2 lo = uint2(max(int2(start)-int(u.edge),0))/32;
        uint2 hi = min(start+uint2(7,31)+u.edge,u.size-1)/32;
        for (uint y=lo.y; y<=hi.y; ++y)
            for (uint x=lo.x; x<=hi.x; ++x)
                mask |= flags[y*stride+x];
    }
    // Always fill the ping-pong target. Empty regions never read stale rows.
    if (mask != 3 || u.strength == 0) {
        if (all(q < u.size)) {
            float4 c = src.read(q);
            dst.write(u.matte ? float4(0,0,0,c.a) : c, q);
        }
        return;
    }
    threadgroup Cell stripe[8*160];
    for (uint j=t.y; j < 32+2*u.reach; j+=32) {
        uint y = clamp(int(start.y+j)-int(u.reach),0,int(u.size.y)-1);
        stripe[j*8+t.x] = rows[y*u.size.x+min(q.x,u.size.x-1)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any(q >= u.size)) return;
    float4 c = src.read(q);
    if (c.a <= 0) { dst.write(c,q); return; }
    uint j = (t.y+u.reach)*8+t.x;
    float2 mass = stripe[j].mass*u.taps[0];
    float4 lum = float4(stripe[j].light)*u.taps[0].x;
    for (uint i=1; i<=u.reach; ++i) {
        Cell a = stripe[j-8*i], b = stripe[j+8*i];
        mass += (a.mass+b.mass)*u.taps[i];
        lum += (float4(a.light)+float4(b.light))*u.taps[i].x;
    }
    // Normalize by exposed foreground area, not backdrop alpha. A clear
    // backdrop transfers no energy; a half-covered one transfers half.
    float m = saturate(2.0f*(c.a-mass.y));
    if (m < 0.000004f) m = 0;
    m = u.strength*m/(m+(1.0f-m)*u.slope);
    float k = m/max(max(mass.x,lum.a),1.0f/32.0f);
    float3 delta = c.a*lum.rgb-c.rgb*lum.a;
    if (u.lighten) delta = max(delta,0.0f);
    float3 rgb = u.matte ? float3(c.a*k*lum.a) : c.rgb + k*delta;
    dst.write(float4(rgb,c.a),q);
}
