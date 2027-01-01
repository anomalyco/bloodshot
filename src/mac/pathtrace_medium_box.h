// Host-side check for index-matched (ior == 1) Medium3D box hulls eligible for
// analytic ray-vs-OBB traversal instead of TLAS triangle hits.
// Included once from pathtrace_medium_mac.m (matching pathtrace_ties.h).
#pragma once

static inline bool bs_basis_is_orthogonal(simd_float3 x, simd_float3 y, simd_float3 z) {
    const float lx = simd_length(x), ly = simd_length(y), lz = simd_length(z);
    if (lx <= 1e-6f || ly <= 1e-6f || lz <= 1e-6f) return false;
    return fabsf(simd_dot(x, y)) <= 1e-4f * lx * ly &&
           fabsf(simd_dot(y, z)) <= 1e-4f * ly * lz &&
           fabsf(simd_dot(z, x)) <= 1e-4f * lz * lx;
}

// True when an ior == 1 Medium3D instance is a closed, shear-free 12-triangle
// axis-aligned box matching [bmin, bmax] (2 triangles covering all 4 corners
// and the full area of each of the 6 faces).
static inline bool bs_is_analytic_null_box(const BsObject *o, const BsMatExt *ext,
                                           const BsTraceBank *bank,
                                           simd_float3 bmin, simd_float3 bmax) {
    if (ext->dielectric_priority != 0u || ext->matte_group != 0u) return false;
    if (fabsf(o->pbr.w) > BS_DRAW_HOLDOUT_BIT || bs_alpha_binding(o) != 0.f) return false;
    if ((((uint32_t)o->origin.w >> 1u) & 255u) != 0u) return false;
    if (((uint32_t)o->origin.w & BS_DRAW_CAMERA_ONLY_BIT) != 0u) return false;
    if ((o->span.y & (BS_SPAN_MOVING | BS_SPAN_GROOM)) != 0u || o->span.w != 36u) return false;
    if (!bs_basis_is_orthogonal(o->x.xyz, o->y.xyz, o->z.xyz)) return false;
    if (o->closeOrigin.w > 0.f) {
        if (o->closeOrigin.w == BS_MOTION_SRT) {
            if (!bs_basis_is_orthogonal(o->closeX.xyz, o->closeY.xyz, o->closeZ.xyz)) return false;
        } else if (!simd_all(o->closeX.xyz == o->x.xyz) || !simd_all(o->closeY.xyz == o->y.xyz) ||
                   !simd_all(o->closeZ.xyz == o->z.xyz)) {
            return false;
        }
    }
    const simd_float3 e = bmax - bmin;
    if (e.x <= 1e-6f || e.y <= 1e-6f || e.z <= 1e-6f) return false;
    if (!bank->vertices || !bank->indices ||
        bank->vertices.storageMode == MTLStorageModePrivate ||
        bank->indices.storageMode == MTLStorageModePrivate) return false;
    const NSUInteger vcap = bank->vertices.length / (8u * sizeof(float));
    const NSUInteger icap = bank->indices.length / sizeof(uint32_t);
    const uint32_t vcnt = o->span.y & BS_SPAN_COUNT_MASK;
    if ((NSUInteger)o->span.x + vcnt > vcap || (NSUInteger)o->span.z + 36u > icap) return false;
    const float *vb = (const float *)bank->vertices.contents + (size_t)o->span.x * 8u;
    const uint32_t *ib = (const uint32_t *)bank->indices.contents + o->span.z;
    const simd_float3 tol = e * 1e-5f;
    float area[6] = {0};
    uint8_t corners[6] = {0}, tris[6] = {0};
    for (uint32_t t = 0u; t < 12u; ++t) {
        simd_float3 p[3];
        uint32_t onLo = 7u, onHi = 7u;
        uint8_t tMask = 0u;
        for (uint32_t c = 0u; c < 3u; ++c) {
            const uint32_t vi = ib[t * 3u + c];
            if (vi >= vcnt) return false;
            const float *vp = vb + (size_t)vi * 8u;
            p[c] = simd_make_float3(vp[0], vp[1], vp[2]);
            uint32_t code = 0u;
            for (int a = 0; a < 3; ++a) {
                const bool lo = fabsf(p[c][a] - bmin[a]) <= tol[a];
                const bool hi = fabsf(p[c][a] - bmax[a]) <= tol[a];
                if (!lo && !hi) return false;
                if (!lo) onLo &= ~(1u << a);
                if (!hi) onHi &= ~(1u << a);
                if (hi) code |= 1u << a;
            }
            tMask |= (uint8_t)(1u << code);
        }
        const uint32_t faces = onLo | (onHi << 3u);
        if (!faces || (faces & (faces - 1u)) != 0u) return false;
        const int f = __builtin_ctz(faces);
        area[f] += 0.5f * simd_length(simd_cross(p[1] - p[0], p[2] - p[0]));
        corners[f] |= tMask;
        ++tris[f];
    }
    const float want[3] = { e.y * e.z, e.x * e.z, e.x * e.y };
    for (int f = 0; f < 6; ++f) {
        const float w = want[f % 3];
        if (tris[f] != 2u || __builtin_popcount(corners[f]) != 4 || fabsf(area[f] - w) > 1e-4f * w)
            return false;
    }
    return true;
}