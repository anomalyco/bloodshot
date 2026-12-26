struct Grain {
    float y, c, invSize, fine, coarse, shadow, highlight, response;
    uint seed;
};
// Independent triangular variates: each stream uses disjoint 10-bit lanes.
// Var(A-B) = (1024^2-1)/6. No DC offset, even before spatial filtering.
inline float3 grains(uint cell, uint seed) {
    uint3 k = uint3(0u, 10u, 20u);
    uint3 a = (uint3(bs_pcg(seed ^ cell)) >> k) & 1023u;
    uint3 b = (uint3(bs_pcg((seed ^ 0x6c8e9cf5u) ^ cell)) >> k) & 1023u;
    return (float3(a) - float3(b)) * 0.00239208097f;
}
// L2 rather than DC normalization keeps the variance constant between knots.
inline float3 emulsion(float2 p, uint seed) {
    uint2 ij = as_type<uint2>(int2(floor(p)));
    uint h = ij.x * 0x9e3779b1u + ij.y * 0x85ebca77u;
    uint j = h + 0x85ebca77u;
    float2 t = fract(p);
    float2 var = 1.0f - 2.0f*t*(1.0f - t);
    float3 a = mix(grains(h,seed), grains(h+0x9e3779b1u,seed), t.x);
    float3 b = mix(grains(j,seed), grains(j+0x9e3779b1u,seed), t.x);
    return mix(a,b,t.y) * rsqrt(var.x*var.y);
}
kernel void fx_film_grain(texture2d<float, access::read> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          constant Grain &g [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    float4 p = src.read(q);
    if (p.a <= 0.0f) { dst.write(float4(0),q); return; }
    float3 rgb = p.rgb / p.a;
    float lo = min3(rgb.r,rgb.g,rgb.b), hi = max3(rgb.r,rgb.g,rgb.b);
    // Leave extended-range samples and exact gamut corners intact.
    if (lo < 0.0f || hi > 1.0f) { dst.write(p,q); return; }
    float3 room = min(rgb, 1.0f - rgb);
    if (max3(room.r,room.g,room.b) <= 0.0f) { dst.write(p,q); return; }
    // Weight by the largest channel so dark saturated colours keep grain
    // while neutral greys match Rec.709 luma identically.
    float y = hi;
    float2 pos = (float2(q)+0.5f) * g.invSize;
    float2 f = pos * 0.92387953f + float2(-pos.y,pos.x) * 0.38268343f;
    float2 b = pos * 0.79335334f + float2(pos.y,-pos.x) * 0.60876143f;
    float3 n = g.fine * emulsion(f,g.seed) + g.coarse * emulsion(b / 2.4f,g.seed ^ 0xb5297a4du);
    // Fluctuation in developed density, largest at the half-developed point.
    float t = y / (y + 0.18f);
    float w = sqrt(y / 0.18f) * mix(1.0f, 4.0f*t*(1.0f-t), g.response);
    w *= 1.0f - g.shadow * (1.0f - smoothstep(0.0f,0.18f,y));
    w *= 1.0f - g.highlight * smoothstep(0.18f,1.0f,y);
    // Two opponent dyes with exactly zero Rec.709 luma. Per-channel symmetric
    // limiting stays zero-mean without letting a near-zero channel choke grain
    // on a saturated channel.
    float3 dye = float3(n.y, -dot(n.yz,float2(0.2126f,0.0722f))/0.7152f, n.z);
    float3 delta = (g.y*n.x + g.c*dye) * w;
    p.rgb += clamp(delta, -room, room) * p.a;
    dst.write(p,q);
}
