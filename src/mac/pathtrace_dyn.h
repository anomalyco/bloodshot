#pragma once
// Internal dynamic BLAS slot pool and vertex-patch parser for pathtrace_mac.m.
// Bounded per-slot GPU scratch and BLAS pool for deforming meshes (under bs_cv_mu).
// Refitting always starts from the immutable rest-pose baseAccel so random-access
// frame evaluation is strictly history-independent (t_ns -> Frame).
enum { BsDynSlotCap = 64 };
static const NSUInteger kDynSlotMaxTotal = 192u << 20;
static const NSUInteger kDynRefitMinIndices = 64u * 3u;
static const NSUInteger kDynRefitMaxVerts = 524288u;
static const NSUInteger kDynRefitMaxIndices = 1048576u * 3u;

typedef struct {
    bool used, pair, hasBase;
    uint32_t mesh;
    uint64_t n, count, tick, stamp;
    uint8_t restDigest[CC_SHA256_DIGEST_LENGTH];
    id<MTLDevice> dev;
    id<MTLBuffer> stageVb;
    Accel baseAccel, liveAccel;
} BsDynSlot;

static BsDynSlot g_dyn[BsDynSlotCap];
static uint64_t g_dyn_clock = 0, g_dyn_stamp = 0, g_dyn_refits = 0, g_dyn_rebuilds = 0;

static NSUInteger dyn_total_bytes(uint64_t *outCount) {
    NSUInteger total = 0; uint64_t cnt = 0;
    for (int j = 0; j < BsDynSlotCap; ++j) if (g_dyn[j].used) {
        ++cnt;
        total += g_dyn[j].stageVb.length + g_dyn[j].baseAccel.size + g_dyn[j].liveAccel.size;
    }
    if (outCount) *outCount = cnt;
    return total;
}

static void dyn_clear(BsDynSlot *sl) {
    sl->stageVb = nil;
    sl->baseAccel = nil;
    sl->liveAccel = nil;
    sl->dev = nil;
    sl->used = sl->pair = sl->hasBase = false; sl->n = sl->count = sl->tick = sl->stamp = 0;
}

static void dyn_evict_lru(uint64_t activeStamp, NSUInteger budget) {
    while (dyn_total_bytes(NULL) > budget) {
        int victim = -1; uint64_t oldest = UINT64_MAX;
        for (int j = 0; j < BsDynSlotCap; ++j) {
            if (!g_dyn[j].used || g_dyn[j].stamp == activeStamp) continue;
            if (g_dyn[j].tick < oldest) { oldest = g_dyn[j].tick; victim = j; }
        }
        if (victim < 0) break;
        dyn_clear(&g_dyn[victim]);
    }
}

static BsDynSlot *dyn_acquire(id<MTLDevice> dev, uint32_t mesh, NSUInteger n,
                              NSUInteger count, bool pair, uint64_t stamp) {
    int empty = -1, victim = -1; uint64_t oldest = UINT64_MAX;
    for (int j = 0; j < BsDynSlotCap; ++j) {
        BsDynSlot *sl = &g_dyn[j];
        if (!sl->used) { if (empty < 0) empty = j; continue; }
        if (sl->dev == dev && sl->mesh == mesh) {
            if (sl->n != n || sl->count != count || sl->pair != pair) {
                sl->baseAccel = nil; sl->hasBase = false;
                sl->n = n;
                sl->count = count;
                sl->pair = pair;
            }
            sl->tick = ++g_dyn_clock; sl->stamp = stamp;
            return sl;
        }
        if (sl->stamp != stamp && sl->tick < oldest) { oldest = sl->tick; victim = j; }
    }
    int pick = empty >= 0 ? empty : victim;
    if (pick < 0) return NULL;
    BsDynSlot *sl = &g_dyn[pick];
    dyn_clear(sl);
    sl->used = true;
    sl->dev = dev;
    sl->mesh = mesh;
    sl->n = n;
    sl->count = count;
    sl->pair = pair;
    sl->tick = ++g_dyn_clock; sl->stamp = stamp;
    return sl;
}

static id<MTLBuffer> dyn_stage_copy(BsDynSlot *sl, id<MTLDevice> dev, const float *src, NSUInteger bytes) {
    if (!sl) return shared(src, bytes);
    id<MTLBuffer> b = sl->stageVb;
    bool oversize = b && b.length > (16u << 20) && b.length > bytes * 4u;
    if (!b || b.device != dev || b.length < bytes || oversize) {
        NSUInteger cap = bytes < 4096u ? 4096u : (bytes <= (16u << 20) ? bytes + (bytes >> 3) : bytes);
        b = shared(NULL, cap);
        if (!b) return nil;
        sl->stageVb = b;
    }
    memcpy(b.contents, src, bytes);
    return b;
}

static bool dyn_bounds_ok(const float *v, NSUInteger verts, simd_float3 *loOut, simd_float3 *hiOut) {
    simd_float3 lo = simd_make_float3(INFINITY), hi = simd_make_float3(-INFINITY);
    for (NSUInteger j = 0; j < verts; ++j) {
        const float x = v[j*8], y = v[j*8+1], z = v[j*8+2];
        if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return false;
        simd_float3 p = simd_make_float3(x, y, z);
        lo = simd_min(lo, p); hi = simd_max(hi, p);
    }
    simd_float3 e = hi - lo;
    int axes = (e.x > 1e-6f) + (e.y > 1e-6f) + (e.z > 1e-6f);
    *loOut = lo; *hiOut = hi;
    return axes >= 2;
}

static Accel dyn_build_blas(id<MTLCommandBuffer> cb, BsDynSlot *sl, id<MTLBuffer> vb, NSUInteger offset,
                            NSUInteger n, id<MTLBuffer> ib, NSUInteger off, NSUInteger count, bool pair,
                            const float *restPtr, const float *posePtr, const uint32_t *idxPtr, bool allowRefit,
                            char *err, size_t cap) {
    bool refitted = false;
    if (!allowRefit) {
        Accel a = bs_trace_blas_into(cb, vb, offset, n, ib, off, count, pair, bs_trace_blas_default_usage(pair), nil,
            sl ? &sl->liveAccel : NULL, NULL, &refitted, err, cap);
        if (a) ++g_dyn_rebuilds;
        return a;
    }
    const NSUInteger verts = pair ? n * 2u : n;
    simd_float3 rmin, rmax, pmin, pmax;
    bool wantRefit = sl && count >= kDynRefitMinIndices && n <= kDynRefitMaxVerts && count <= kDynRefitMaxIndices &&
                     dyn_bounds_ok(restPtr, verts, &rmin, &rmax) && dyn_bounds_ok(posePtr, verts, &pmin, &pmax);
    if (wantRefit) {
        const float rd = simd_length(rmax - rmin), pd = simd_length(pmax - pmin);
        wantRefit = isfinite(rd) && isfinite(pd) && rd > 1e-6f && pd >= rd * 0.25f && pd <= rd * 4.0f;
    }
    if (wantRefit) {
        const MTLAccelerationStructureUsage u = MTLAccelerationStructureUsagePreferFastBuild | MTLAccelerationStructureUsageRefit;
        const NSUInteger vbytes = verts * 32u, ibytes = count * 4u;
        uint8_t dig[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_CTX ctx;
        if (CC_SHA256_Init(&ctx) && CC_SHA256_Update(&ctx, restPtr, (CC_LONG)vbytes) &&
            CC_SHA256_Update(&ctx, idxPtr, (CC_LONG)ibytes) && CC_SHA256_Final(dig, &ctx)) {
            if (!sl->hasBase || !sl->baseAccel || memcmp(sl->restDigest, dig, sizeof(dig)) != 0) {
                id<MTLBuffer> restVb = shared(restPtr, vbytes); bool dummy = false;
                if (!restVb || !bs_trace_blas_into(cb, restVb, 0, n, ib, off, count, pair, u, nil, &sl->baseAccel, NULL, &dummy, err, cap)) {
                    sl->hasBase = false; return nil;
                }
                memcpy(sl->restDigest, dig, sizeof(dig)); sl->hasBase = true;
            }
            Accel live = bs_trace_blas_into(cb, vb, offset, n, ib, off, count, pair, u, sl->baseAccel, &sl->liveAccel, NULL, &refitted, err, cap);
            if (live) { if (refitted) ++g_dyn_refits; else ++g_dyn_rebuilds; }
            return live;
        }
    }
    Accel live = bs_trace_blas_into(cb, vb, offset, n, ib, off, count, pair, MTLAccelerationStructureUsagePreferFastBuild,
        nil, sl ? &sl->liveAccel : NULL, NULL, &refitted, err, cap);
    if (live) ++g_dyn_rebuilds;
    return live;
}

typedef struct {
    uint32_t mesh;
    const float *data;
    NSUInteger words;
} BsPatchRec;
static inline uint32_t patch_u32(const float *p, uint64_t idx) {
    uint32_t u = 0;
    memcpy(&u, p + idx, sizeof(u));
    return u;
}

static bool parse_patch(const BsVertexPatch *pose, const uint32_t *s, NSUInteger ns, NSUInteger nv,
                        BsPatchRec *out, NSUInteger *outCount, bool *outMulti, char *err, size_t cap) {
    *outCount = 0; *outMulti = false;
    if (!pose) return true;
    const NSUInteger meshCount = ns / 4;
    if (pose->mesh != BsPatchMultiTag) {
        const NSUInteger last = ns - 4, cut = (NSUInteger)s[last] * 8;
        const uint32_t tag = s[last + 1], icount = s[last + 3];
        const NSUInteger n = tag & BsCountMask;
        if (cut >= nv || bs_span_vertices(tag) * 8 > nv - cut)
            return error(err, cap, "invalid Scene3D final range");
        if ((tag & (BsTwoPoses | BsGroom | BsPaint)) || !pose->data || pose->mesh != last / 4 ||
            pose->length != nv - cut || n > BsDynMaxVerts || icount > BsDynMaxIndices ||
            bs_span_vertices(tag) * 8 != nv - cut)
            return error(err, cap, "Scene3D pose must replace the complete final mesh");
        out[0] = (BsPatchRec){ .mesh = pose->mesh, .data = pose->data, .words = (NSUInteger)pose->length };
        *outCount = 1;
        return true;
    }
    if (!pose->data || pose->length < 4)
        return error(err, cap, "invalid Scene3D dynamic mesh packet");
    const uint32_t magic = patch_u32(pose->data, 0), nrec = patch_u32(pose->data, 1);
    const uint32_t rsvd = patch_u32(pose->data, 3);
    if (magic != BsPatchMultiMagic || nrec == 0 || nrec > BsDynMaxPerFrame || rsvd != 0)
        return error(err, cap, "invalid Scene3D dynamic mesh header");
    uint64_t at = 4;
    for (uint32_t r = 0; r < nrec; ++r) {
        if (pose->length - at < 4) return error(err, cap, "truncated Scene3D dynamic mesh record");
        const uint32_t mid = patch_u32(pose->data, at), vcount = patch_u32(pose->data, at + 1);
        const uint32_t poses = patch_u32(pose->data, at + 2), rr = patch_u32(pose->data, at + 3);
        at += 4;
        if ((rr & ~1u) != 0 || mid >= meshCount || (poses != 1u && poses != 2u))
            return error(err, cap, "invalid Scene3D dynamic mesh record");
        for (uint32_t q = 0; q < r; ++q)
            if (out[q].mesh == mid) return error(err, cap, "duplicate Scene3D dynamic mesh writer");
        const uint32_t tag = s[4u * mid + 1u], icount = s[4u * mid + 3u];
        const bool pair = (tag & BsTwoPoses) != 0;
        const bool painted = (tag & BsPaint) != 0;
        if ((tag & BsGroom) || painted != ((rr & 1u) != 0) || pair != (poses == 2u) || (tag & BsCountMask) != vcount ||
            vcount == 0 || vcount > BsDynMaxVerts || icount == 0 || icount > BsDynMaxIndices || icount % 3u)
            return error(err, cap, "Scene3D dynamic mesh does not match bank layout");
        const uint64_t words = ((uint64_t)poses + (painted ? 1u : 0u)) * (uint64_t)vcount * 8u;
        const NSUInteger firstW = (NSUInteger)s[4u * mid] * 8u;
        if (words > pose->length - at || firstW > nv || words > nv - firstW)
            return error(err, cap, "Scene3D dynamic mesh payload out of range");
        out[r] = (BsPatchRec){ .mesh = mid, .data = pose->data + at, .words = (NSUInteger)words };
        at += words;
    }
    if (at != pose->length) return error(err, cap, "trailing data in Scene3D dynamic mesh packet");
    *outCount = nrec; *outMulti = true;
    return true;
}

static inline const BsPatchRec *find_patch(const BsPatchRec *recs, NSUInteger nrec, uint32_t mesh) {
    for (NSUInteger r = 0; r < nrec; ++r)
        if (recs[r].mesh == mesh) return &recs[r];
    return NULL;
}
