kernel void lens_mark_changes(
    texture2d<half, access::read> cur [[texture(0)]],
    texture2d<half, access::read> ref [[texture(1)]],
    device atomic_uint *dirty [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]]
) {
    threadgroup atomic_uint changed;
    if (tid == 0) atomic_store_explicit(&changed, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One thread owns 2x2 base texels. Each aligned mip texel belongs to
    // exactly one such thread, in the same tile as its base-space centre.
    uint2 px = gid * 2u;
    uint2 dims = uint2(cur.get_width(), cur.get_height());
    if (all(px < dims)) {
        bool diff = false;
        for (uint i = 0; i < 4; ++i) {
            uint2 t = px + uint2(i & 1u, i >> 1);
            if (all(t < dims))
                diff |= any(as_type<ushort4>(cur.read(t)) != as_type<ushort4>(ref.read(t)));
        }
        uint mips = min(cur.get_num_mip_levels(), ref.get_num_mip_levels());
        for (uint m = 1; m <= kTopMip && m < mips; ++m) {
            if (((px.x | px.y) & ((1u << m) - 1u)) == 0) {
                uint2 mp = px >> m;
                if (all(mp < uint2(cur.get_width(m), cur.get_height(m))))
                    diff |= any(as_type<ushort4>(cur.read(mp, m)) != as_type<ushort4>(ref.read(mp, m)));
            }
        }
        if (diff) atomic_store_explicit(&changed, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && atomic_load_explicit(&changed, memory_order_relaxed)) {
        int2 lo = max(int2(0), int2(tile) - kHalo);
        int2 hi = min(int2(grid) - 1, int2(tile) + kHalo);
        for (int y = lo.y; y <= hi.y; ++y)
            for (int x = lo.x; x <= hi.x; ++x)
                atomic_store_explicit(&dirty[y * grid.x + x], 1u, memory_order_relaxed);
    }
}

kernel void lens_reuse_resolve(
    texture2d<half, access::sample> mid [[texture(0)]],
    texture2d<float, access::read> hud [[texture(1)]],
    texture2d<float, access::write> dst [[texture(2)]],
    texture2d<float, access::read> ref [[texture(3)]],
    constant BsLensGpu &p [[buffer(0)]], device const uint *dirty [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cols = (p.d.x + kTile - 1) / kTile;
    if (dirty[(gid.y / kTile) * cols + gid.x / kTile] == 0)
        dst.write(ref.read(gid), gid);
    else
        lens_resolve_pixel(mid, hud, dst, p, gid);
}
