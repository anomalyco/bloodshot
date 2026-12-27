#include <metal_stdlib>
using namespace metal;

// One conservative bound per 8³ texels, including the one-voxel halo needed
// by trilinear filtering. Bound each channel BEFORE multiplying by the mask:
// neighbouring texels can have nonzero R and A even if every R*A is zero.
// Keep these maxima independent of the material sharing this volume.
kernel void volume_bounds(texture3d<half, access::read> voxels [[texture(0)]],
                          device half4 *bounds [[buffer(0)]],
                          uint3 cell [[thread_position_in_grid]]) {
    int3 size = int3(voxels.get_width(), voxels.get_height(), voxels.get_depth());
    int3 base = int3(cell) * 8;
    int3 lo = max(base - 1, int3(0)), hi = min(base + 8, size - 1);
    half4 upper = 0;
    for (int z = lo.z; z <= hi.z; ++z)
    for (int y = lo.y; y <= hi.y; ++y)
    for (int x = lo.x; x <= hi.x; ++x)
        upper = max(upper, voxels.read(uint3(x, y, z)));
    uint3 dims = (uint3(size) + 7u) / 8u;
    bounds[(cell.z * dims.y + cell.y) * dims.x + cell.x] = upper;
}
