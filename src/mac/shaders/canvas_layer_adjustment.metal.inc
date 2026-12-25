struct Adjust {
    float4 clear;
    uint4 roi;
    float strength;
    uint route;
    uint2 pad;
};
static_assert(sizeof(Adjust) == 48, "Adjust ABI");
kernel void adjust_film(texture2d<float, access::read> fx [[texture(0)]],
                        texture2d<float, access::read_write> film [[texture(1)]], constant Adjust &p [[buffer(0)]],
                        device const half2 *coverage [[buffer(1)]], uint2 q [[thread_position_in_grid]]) {
    float t = p.strength;
    if (p.route) {
        uint2 r = q - p.roi.xy;
        float k = 0.0f;
        if (all(r < p.roi.zw)) k = float(coverage[r.y * p.roi.z + r.x][p.route & 1u]);
        t *= (p.route & 2u) ? 1.0f - k : k;
        if (t <= 0.0f) return;
    }
    float4 result = mix(film.read(q), fx.read(q), t);
    if (p.clear.a > 0.0f) { result.rgb += (1.0f - result.a) * p.clear.rgb; result.a = 1.0f; }
    film.write(saturate(result), q);
}
