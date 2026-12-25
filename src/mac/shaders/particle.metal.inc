#include <metal_stdlib>
using namespace metal;
struct ParticleInst {
    float4 position_size, velocity_rotation, rgba;
    ulong index;
    float age_s, life_s;
};
static_assert(sizeof(ParticleInst) == 64 && alignof(ParticleInst) == 16, "ParticleInst ABI");
struct Params {
    float4 camera;
    float4 view;
};
struct Sprite {
    float4 position [[position]];
    float2 local;
    float2 radius_tail [[flat]];
    float4 rgba [[flat]];
};
inline Sprite particle_sprite(uint v, float2 pos, float size, float2 velocity, float4 rgba, constant Params &p) {
    const float px = p.view.x;
    // Bound extreme finite inputs before squaring or projecting; zero area emits no ink.
    const float r = min(size * (0.5f * px), 1e7f);
    const float2 head = clamp(pos - p.camera.xy, -1e15f, 1e15f) * px + p.camera.zw;
    float2 axis = float2(1, 0);
    float tail = 0;
    if (p.view.y > 0) {
        const float2 d = clamp(velocity * (p.view.y * px), -1e7f, 1e7f);
        tail = length(d);
        if (tail > 0) axis = d / tail;
    }
    const float pad = r > 0 ? r + 0.5f : 0;
    const float2 local = float2((v & 1) ? pad : -tail - pad, (v & 2) ? pad : -pad);
    const float2 xy = head + axis * local.x + float2(-axis.y, axis.x) * local.y;
    return {float4(xy * p.view.zw + float2(-1, 1), 0, 1), local, float2(r, tail), rgba};
}
vertex Sprite particle_quad(uint v [[vertex_id]], uint i [[instance_id]],
                            device const ParticleInst *xs [[buffer(0)]], constant Params &p [[buffer(1)]]) {
    const float4 pos = xs[i].position_size;
    return particle_sprite(v, pos.xy, pos.w, xs[i].velocity_rotation.xy, xs[i].rgba, p);
}
fragment float4 particle_ink(Sprite in [[stage_in]]) {
    float2 d = in.local;
    d.x -= clamp(d.x, -in.radius_tail.y, 0.0f);
    const float coverage = saturate(in.radius_tail.x + 0.5f - length(d));
    return in.rgba * (coverage * saturate(2.0f * in.radius_tail.x));
}
