// Exact primary-hit draw_index cache for viewer-worker traces only.
// Compiled lazily on top of common + maps + ser (without SPECIALIZE) so offline
// path tracing and progressive accumulation never pay for or vary with it.
kernel void viewer_ids(Tree tree [[buffer(0)]],
#if MOVING
    TieTable order [[buffer(14)]],
#endif
                       device const Vertex *vertices [[buffer(1)]],
                       device const uint *indices [[buffer(2)]],
                       device const Object *objects [[buffer(3)]],
                       constant Camera &cam [[buffer(4)]],
                       device const MapBank &bank [[buffer(6)]],
                       constant uint2 &dims [[buffer(8)]],
                       device uint *outIds [[buffer(10)]],
                       uint2 p [[thread_position_in_grid]]) {
    if (p.x >= dims.x || p.y >= dims.y) return;
    uint pixel = p.y * dims.x + p.x;
    Lens lens = lens_at(cam, .5f);
    float3 d = normalize(film_axis(lens, float2(p) + .5f, float2(dims)));
    Query q;
    q.assume_geometry_type(geometry_type::triangle);
    World scene = {tree, objects, {vertices, indices, &bank, 0x51a7e1du ^ hash32(pixel)}};
#if MOVING
    scene.order=order;
#endif
    auto hit = visible_hit(q, ray(lens.eye, d, 0.f, INFINITY), scene, 1u, .5f);
    outIds[pixel] = hit.type == intersection_type::triangle ? objects[hit.instance_id].label.x : ~0u;
}
