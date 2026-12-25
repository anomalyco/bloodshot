#include <metal_stdlib>
using namespace metal;

// Compiled under Metal's default fast math, where isfinite() may be folded away.
inline float4 he_fin4(float4 v) {
    return select(v, float4(0.0f), (as_type<uint4>(v) & 0x7fffffffu) >= 0x7f800000u);
}

kernel void integrate(texture2d<float, access::read> plate [[texture(0)]],
                      texture2d<float, access::read> ink [[texture(1)]],
                      texture2d<float, access::read_write> sum [[texture(2)]],
                      texture2d<float, access::read_write> titles [[texture(3)]],
                      constant float2 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= sum.get_width() || p.y >= sum.get_height()) return;
    float4 a = k.x * he_fin4(plate.read(p)), b = k.x * he_fin4(ink.read(p));
    if (k.y == 0) { a += he_fin4(sum.read(p)); b += he_fin4(titles.read(p)); }
    sum.write(a, p);
    titles.write(clamp(b, -65504.0f, 65504.0f), p);
}

// Threshold at sensor resolution, *then* bin, so even a sub-pixel glint survives.
kernel void peaks(texture2d<float, access::read> src [[texture(0)]],
                  constant uint &stellar [[buffer(0)]],
                  texture2d<float, access::write> dst [[texture(1)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= dst.get_width() || p.y >= dst.get_height()) return;
    uint2 size = uint2(src.get_width(), src.get_height());
    float a = 0;
    for (uint i = 0; i < 4; i++) {
        uint2 q = 2u*p + uint2(i & 1u, i >> 1u);
        if (any(q >= size)) continue;
        float4 sample = he_fin4(src.read(q));
        if (stellar) { a += clamp(sample.w, 0.0f, 262016.0f); continue; }
        float3 c = clamp(sample.rgb, 0.0f, 262020.0f);
        float l = max(c.r, max(c.g, c.b));
        a += max(l - 4.0f, 0.0f) * smoothstep(4.0f, 10.0f, l);
    }
    dst.write(float4(min(a * 0.25f, 65504.0f)), p);
}

// The diaphragm's curved edges spread the long exposure over a finite
// cross section. Use a binomial cascade (unit integral at every scale)
// on direct light alone. The focused image and point core stay sharp.
kernel void scatter(texture2d<float> src [[texture(0)]],
                    texture2d<float, access::write> dst [[texture(1)]],
                    constant float &d [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= dst.get_width() || p.y >= dst.get_height()) return;
    constexpr sampler s(coord::pixel, address::clamp_to_zero, filter::linear);
    float2 q=float2(p)+.5f;
    float2 x=float2(d,0), y=float2(0,d);
    float a=4*src.read(p).x;
    a+=2*(src.sample(s,q-x).x+src.sample(s,q+x).x+src.sample(s,q-y).x+src.sample(s,q+y).x);
    a+=src.sample(s,q+x+y).x+src.sample(s,q-x-y).x+src.sample(s,q+x-y).x+src.sample(s,q-x+y).x;
    dst.write(float4(a/16),p);
}

// Factor a long two-sided line spread into dilated five-tap filters. RGBA are four
// independent irradiance channels here, not colours. The blade normals are 60° apart.
// The cylinder's much longer decay is independent of the diaphragm rotation.
kernel void blades(texture2d<float> src [[texture(0)]],
                   texture2d<float, access::write> dst [[texture(1)]],
                   constant float4 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= dst.get_width() || p.y >= dst.get_height()) return;
    constexpr sampler s(coord::pixel, address::clamp_to_zero, filter::linear);
    float2 pos = float2(p) + 0.5f;
    const float2 axes[] = { float2(.956305f,.292372f), float2(.224951f,.974370f),
                            float2(-.731354f,.681998f), float2(1,0) };
    float4 v = src.read(p);
    for (int i = 0; i < 4; ++i) {
        float2 d = axes[i] * k.x;
        float f = i == 3 ? k.z : k.y;
        float a = src.sample(s,pos-d)[i] + src.sample(s,pos+d)[i];
        float b = src.sample(s,pos-2*d)[i] + src.sample(s,pos+2*d)[i];
        v[i] = (v[i] + f*(a + f*b))/(1 + 2*f*(1 + f));
    }
    dst.write(v, p);
}
// First and second moments of the specular excess in sensor pixels. The fixed
// reduction tree is independent of thread scheduling; no atomics or CPU readback.
kernel void aperture_moments(texture2d<float, access::read> src [[texture(0)]],
                             texture2d<float, access::write> dst [[texture(1)]],
                             constant uint &first [[buffer(0)]], uint2 id [[thread_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float4 tile[256];
    float4 v=0;
    uint2 size=uint2(src.get_width(),src.get_height());
    if (all(id<size)) {
        v=he_fin4(src.read(id));
        if (first) {
            float3 c=clamp(v.rgb,0.f,1.0e6f);
            float energy=first==2u ? max(0.f,v.w) : max(0.f,dot(c,float3(.38f,.52f,.1f))-4.f);
            energy=min(energy,65504.f);
            float2 q=float2(id)+.5f-.5f*float2(size);
            v=energy*float4(q,dot(q,q),1);
        }
    }
    tile[lane]=v;
    for(uint n=128;n>0;n>>=1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<n) tile[lane]+=tile[lane+n];
    }
    if(lane==0) dst.write(tile[0],group);
}
