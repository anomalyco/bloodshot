// The backdrop is already a composited canvas pixel. All four rays share it.
#include <metal_stdlib>
using namespace metal;

kernel void detail_backdrop(texture2d<half, access::read> src [[texture(0)]],
                            texture2d<half, access::write> dst [[texture(1)]],
                            uint2 p [[thread_position_in_grid]]) {
    dst.write(src.read(p / 2u), p);
}

// Check half bits before converting: fast math can assume finite floats.
static float4 finite_sample(half4 h) {
    ushort4 exponent = as_type<ushort4>(h) & 0x7c00u;
    return float4(select(h, half4(0), exponent == 0x7c00u));
}

kernel void detail_resolve(texture2d<half, access::read> src [[texture(0)]],
                           texture2d<half, access::write> dst [[texture(1)]],
                           texture2d<float, access::read> primary [[texture(2)]],
                           texture2d<float, access::write> guide [[texture(3)]],
                           constant uint4 &offsets [[buffer(0)]],
                           uint2 p [[thread_position_in_grid]]) {
    uint2 a = offsets.xy + p * 2u, b = a + uint2(1,0), c = a + uint2(0,1), d = a + 1u;
    uint2 dp = offsets.zw + p;
    // Keep all four channels linear. Sum in float so hot half values cannot overflow.
    float4 sum = finite_sample(src.read(a)) + finite_sample(src.read(b))
               + finite_sample(src.read(c)) + finite_sample(src.read(d));
    dst.write(half4(sum * 0.25f), dp);
    if (!is_null_texture(primary)) {
        // Match the integrator: nearest hit and mean transmission over the footprint.
        float2 x = primary.read(a).xy, y = primary.read(b).xy;
        float2 z = primary.read(c).xy, w = primary.read(d).xy;
        guide.write(float4(min(min(x.x,y.x),min(z.x,w.x)), (x.y+y.y+z.y+w.y)*0.25f, 0, 0), dp);
    }
}
