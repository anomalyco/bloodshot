#include <metal_stdlib>
using namespace metal;

// One conservative bound per 8³ texels, including the one-voxel halo needed
// by trilinear filtering. Bound each channel BEFORE multiplying by the mask:
// neighbouring texels can have nonzero R and A even if every R*A is zero.
// Keep these maxima independent of the material sharing this volume.
// One 32-lane simdgroup cooperates on each brick (4 bricks per threadgroup)
// so reads stay coalesced inside one 10³ neighbourhood without a barrier.
kernel void volume_bounds(texture3d<half, access::read> voxels [[texture(0)]],
                          device half4 *bounds [[buffer(0)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint3 size = uint3(voxels.get_width(), voxels.get_height(), voxels.get_depth());
    uint3 dims = (size + 7u) / 8u;
    uint3 cell = uint3(tg.x * 4u + sg, tg.y, tg.z);
    if (cell.x >= dims.x) return;
    uint3 base = cell * 8u;
    uint3 lo = select(base - 1u, uint3(0u), base == 0u);
    uint3 hi = min(base + 9u, size);
    uint3 ext = hi - lo;
    half4 upper = 0;
    if (all(ext == 10u)) {
        for (uint i = lane; i < 1000u; i += 32u) {
            uint z = i / 100u, rem = i - z * 100u;
            uint y = rem / 10u, x = rem - y * 10u;
            upper = max(upper, voxels.read(lo + uint3(x, y, z)));
        }
    } else {
        uint xy = ext.x * ext.y, total = xy * ext.z;
        for (uint i = lane; i < total; i += 32u) {
            uint z = i / xy, rem = i - z * xy;
            uint y = rem / ext.x, x = rem - y * ext.x;
            upper = max(upper, voxels.read(lo + uint3(x, y, z)));
        }
    }
    upper = simd_max(upper);
    if (lane == 0u) bounds[(cell.z * dims.y + cell.y) * dims.x + cell.x] = upper;
}
