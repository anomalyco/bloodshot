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
    uint64_t n, count, tick, stamp, idxGen, idxOff;
    uint8_t restDigest[CC_SHA256_DIGEST_LENGTH];
    uint8_t idxDigest[CC_SHA256_DIGEST_LENGTH];
    simd_float3 restMin, restMax;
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
    sl->used = sl->pair = sl->hasBase = false;
    sl->n = sl->count = sl->tick = sl->stamp = sl->idxGen = sl->idxOff = 0;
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
                sl->idxGen = sl->idxOff = 0;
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

// Non-zero idxGen asserts idxPtr[0..count) matches the immutable resident index
// buffer at that generation and offset, so a matching slot skips hashing indices.
static Accel dyn_build_blas(id<MTLCommandBuffer> cb, BsDynSlot *sl, id<MTLBuffer> vb, NSUInteger offset,
                            NSUInteger n, id<MTLBuffer> ib, NSUInteger off, NSUInteger count, bool pair,
                            const float *restPtr, const float *posePtr, const uint32_t *idxPtr,
                            uint64_t idxGen, bool allowRefit, char *err, size_t cap) {
    bool refitted = false;
    if (!allowRefit) {
        Accel a = bs_trace_blas_into(cb, vb, offset, n, ib, off, count, pair, bs_trace_blas_default_usage(pair), nil,
            sl ? &sl->liveAccel : NULL, NULL, &refitted, err, cap);
        if (a) ++g_dyn_rebuilds;
        return a;
    }
    const NSUInteger verts = pair ? n * 2u : n;
    simd_float3 rmin = simd_make_float3(0.f), rmax = simd_make_float3(0.f);
    simd_float3 pmin = simd_make_float3(0.f), pmax = simd_make_float3(0.f);
    uint8_t rdig[CC_SHA256_DIGEST_LENGTH];
    bool haveRdig = false, restSame = false;
    bool wantRefit = sl && count >= kDynRefitMinIndices && n <= kDynRefitMaxVerts &&
                     count <= kDynRefitMaxIndices && dyn_bounds_ok(posePtr, verts, &pmin, &pmax);
    if (wantRefit) {
        const NSUInteger vbytes = verts * 32u;
        // Caller-supplied restPtr carries no generation token and the resident vertex
        // buffer stores posed vertices, so keep hashing restPtr for soundness; when it
        // matches the cached baseAccel, reuse the cached rest-pose bounds.
        if (sl->hasBase && sl->baseAccel && CC_SHA256(restPtr, (CC_LONG)vbytes, rdig)) {
            haveRdig = true;
            restSame = memcmp(sl->restDigest, rdig, sizeof(rdig)) == 0;
        }
        if (restSame) {
            rmin = sl->restMin; rmax = sl->restMax;
        } else {
            wantRefit = dyn_bounds_ok(restPtr, verts, &rmin, &rmax);
        }
    }
    if (wantRefit) {
        const float rd = simd_length(rmax - rmin), pd = simd_length(pmax - pmin);
        wantRefit = isfinite(rd) && isfinite(pd) && rd > 1e-6f && pd >= rd * 0.25f && pd <= rd * 4.0f;
    }
    if (wantRefit && (haveRdig || CC_SHA256(restPtr, (CC_LONG)(verts * 32u), rdig))) {
        const MTLAccelerationStructureUsage u = MTLAccelerationStructureUsagePreferFastBuild | MTLAccelerationStructureUsageRefit;
        const NSUInteger vbytes = verts * 32u, ibytes = count * 4u;
        const bool idxGenHit = sl->hasBase && sl->baseAccel && idxGen != 0 &&
                               sl->idxGen == idxGen && sl->idxOff == off;
        uint8_t idig[CC_SHA256_DIGEST_LENGTH];
        bool idxOk = idxGenHit, idxSame = idxGenHit;
        if (!idxGenHit && CC_SHA256(idxPtr, (CC_LONG)ibytes, idig)) {
            idxOk = true;
            idxSame = sl->hasBase && sl->baseAccel && memcmp(sl->idxDigest, idig, sizeof(idig)) == 0;
        }
        if (idxOk) {
            if (!restSame || !idxSame) {
                id<MTLBuffer> restVb = shared(restPtr, vbytes); bool dummy = false;
                if (!restVb || !bs_trace_blas_into(cb, restVb, 0, n, ib, off, count, pair, u, nil, &sl->baseAccel, NULL, &dummy, err, cap)) {
                    sl->hasBase = false; sl->idxGen = 0; return nil;
                }
                memcpy(sl->restDigest, rdig, sizeof(rdig));
                if (!idxGenHit) memcpy(sl->idxDigest, idig, sizeof(idig));
                sl->restMin = rmin; sl->restMax = rmax;
                sl->hasBase = true;
            }
            sl->idxGen = idxGen; sl->idxOff = off;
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
    if (!s || !out || ns < 4 || ns % 4 || ns > UINT32_MAX || !nv || nv % 8)
        return error(err, cap, "invalid Scene3D mesh range");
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
        const NSUInteger base = (NSUInteger)mid * 4u;
        const uint32_t tag = s[base + 1u], icount = s[base + 3u];
        const bool pair = (tag & BsTwoPoses) != 0;
        const bool painted = (tag & BsPaint) != 0;
        if ((tag & BsGroom) || painted != ((rr & 1u) != 0) || pair != (poses == 2u) || (tag & BsCountMask) != vcount ||
            vcount == 0 || vcount > BsDynMaxVerts || icount == 0 || icount > BsDynMaxIndices || icount % 3u)
            return error(err, cap, "Scene3D dynamic mesh does not match bank layout");
        const uint64_t words = ((uint64_t)poses + (painted ? 1u : 0u)) * (uint64_t)vcount * 8u;
        const NSUInteger firstW = (NSUInteger)s[base] * 8u;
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

static bool dyn_parse_patch_window(const float *data, uint64_t length, NSUInteger records,
                                   BsVertexPatch *out, char *err, size_t cap) {
    if (!data || length < 4 || records < 2 || records > BsMergeSlots)
        return error(err, cap, "invalid Scene3D merge patch window");
    if (patch_u32(data, 0) != BsPatchWindowMagic || patch_u32(data, 1) != (uint32_t)records ||
        patch_u32(data, 2) != 0 || patch_u32(data, 3) != 0)
        return error(err, cap, "invalid Scene3D merge patch window header");
    uint64_t at = 4;
    for (NSUInteger j = 0; j < records; ++j) {
        if (length - at < 2) return error(err, cap, "truncated Scene3D merge patch entry");
        const uint32_t mesh = patch_u32(data, at), wlen = patch_u32(data, at + 1);
        at += 2;
        if (wlen > length - at || mesh == BsPatchWindowTag)
            return error(err, cap, "invalid Scene3D merge patch entry");
        if (mesh == BsPatchNoneTag) {
            if (wlen != 0) return error(err, cap, "invalid empty Scene3D merge patch entry");
            out[j] = (BsVertexPatch){ NULL, 0, BsPatchNoneTag };
        } else {
            out[j] = (BsVertexPatch){ data + at, wlen, mesh };
        }
        at += wlen;
    }
    if (at != length) return error(err, cap, "trailing data in Scene3D merge patch window");
    return true;
}

static bool dyn_check_pose(const BsVertexPatch *pose, const float *p, NSUInteger np,
                           NSUInteger records, const float *v, NSUInteger nv,
                           const uint32_t *s, NSUInteger ns,
                           BsVertexPatch *centerOut, const BsVertexPatch **usePose,
                           NSData * __strong *outPatches, NSData * __strong *outRest,
                           char *err, size_t cap) {
    *usePose = pose; *outPatches = nil; *outRest = nil;
    if (!pose) return true;
    if (pose->mesh != BsPatchWindowTag || !(p[BS_CAM_HISTORY_COUNT] < 0)) {
        if (pose->mesh == BsPatchWindowTag || p[BS_CAM_HISTORY_COUNT] || p[BS_CAM_HISTORY_EXTRA] ||
            (pose->mesh != BsPatchMultiTag && p[BS_CAM_CLOSE_TAN_HALF_FOV]))
            return error(err, cap, "Scene3D sampled mesh needs a single spatial pose");
        if (pose->mesh != BsPatchMultiTag)
            for (NSUInteger k = BsCameraFloats; k < np; k += BsInstanceFloats)
                if (p[k + BsCloseOffset + 15]) return error(err, cap, "Scene3D sampled mesh cannot mix shutter endpoints");
        return true;
    }
    const float tag = -p[BS_CAM_HISTORY_COUNT];
    if (records < 2 || records > BsMergeSlots || tag < 1 || tag > 3 || tag > records ||
        records - tag > 2 || floorf(tag) != tag)
        return error(err, cap, "invalid Scene3D merge window");
    if (!pose->data || !v || !s || !nv || !ns || nv % 8 || ns % 4 || pose->length > SIZE_MAX / sizeof(float))
        return error(err, cap, "invalid Scene3D merge patch bank");
    NSData *owned = [NSData dataWithBytes:pose->data length:(NSUInteger)(pose->length * sizeof(float))];
    if (!owned) return error(err, cap, "Scene3D merge patch allocation failed");
    BsVertexPatch sub[BsMergeSlots] = {0};
    if (!dyn_parse_patch_window(owned.bytes, pose->length, records, sub, err, cap)) return false;
    const NSUInteger center = (NSUInteger)tag - 1, stride = np / records;
    BsPatchRec cRecs[BsDynMaxPerFrame]; NSUInteger cCount = 0; bool cMulti = false;
    if (!sub[center].data || !parse_patch(&sub[center], s, ns, nv, cRecs, &cCount, &cMulti, err, cap))
        return (err && cap && err[0]) ? false : error(err, cap, "invalid Scene3D merge center patch");
    for (NSUInteger j = 0; j < records; ++j) {
        const float *pj = p + j * stride;
        if (!sub[j].data) return error(err, cap, "inconsistent Scene3D merge patch layout");
        if (sub[j].mesh != BsPatchMultiTag) {
            if (pj[BS_CAM_CLOSE_TAN_HALF_FOV])
                return error(err, cap, "Scene3D sampled mesh needs a single spatial pose");
            for (NSUInteger k = BsCameraFloats; k < stride; k += BsInstanceFloats)
                if (pj[k + BsCloseOffset + 15])
                    return error(err, cap, "Scene3D sampled mesh cannot mix shutter endpoints");
        }
        BsPatchRec recs[BsDynMaxPerFrame]; NSUInteger nrec = 0; bool isMulti = false;
        if (!parse_patch(&sub[j], s, ns, nv, recs, &nrec, &isMulti, err, cap)) return false;
        if (nrec != cCount || isMulti != cMulti)
            return error(err, cap, "inconsistent Scene3D merge patch layout");
        for (NSUInteger r = 0; r < nrec; ++r)
            if (recs[r].mesh != cRecs[r].mesh || recs[r].words != cRecs[r].words)
                return error(err, cap, "inconsistent Scene3D merge patch layout");
    }
    // Snapshot only the patched meshes' immutable rest poses so refitting any
    // neighbour exposure stays strictly history-independent (t_ns -> Frame).
    NSUInteger restBytes = sizeof(uint32_t);
    for (NSUInteger r = 0; r < cCount; ++r) restBytes += 2 * sizeof(uint32_t) + cRecs[r].words * sizeof(float);
    NSMutableData *rest = [NSMutableData dataWithCapacity:restBytes];
    if (!rest) return error(err, cap, "Scene3D merge rest allocation failed");
    const uint32_t cnt32 = (uint32_t)cCount;
    [rest appendBytes:&cnt32 length:sizeof(cnt32)];
    for (NSUInteger r = 0; r < cCount; ++r) {
        const uint32_t hdr[2] = { cRecs[r].mesh, (uint32_t)cRecs[r].words };
        [rest appendBytes:hdr length:sizeof(hdr)];
        [rest appendBytes:v + (NSUInteger)s[4 * cRecs[r].mesh] * 8 length:cRecs[r].words * sizeof(float)];
    }
    *centerOut = sub[center];
    *usePose = centerOut;
    *outPatches = owned;
    *outRest = rest;
    return true;
}

static const float *dyn_find_rest(NSData *rest, uint32_t mesh, NSUInteger words) {
    if (!rest || rest.length < sizeof(uint32_t)) return NULL;
    const uint8_t *p = rest.bytes, *end = p + rest.length;
    uint32_t cnt = 0; memcpy(&cnt, p, sizeof(cnt)); p += sizeof(cnt);
    for (uint32_t r = 0; r < cnt; ++r) {
        if ((size_t)(end - p) < 2 * sizeof(uint32_t)) return NULL;
        uint32_t hdr[2]; memcpy(hdr, p, sizeof(hdr)); p += sizeof(hdr);
        const size_t bytes = (size_t)hdr[1] * sizeof(float);
        if ((size_t)(end - p) < bytes) return NULL;
        if (hdr[0] == mesh && hdr[1] == words) return (const float *)p;
        p += bytes;
    }
    return NULL;
}

static bool dyn_paint_ok(const float *paint, NSUInteger n) {
    for (NSUInteger j = 0; j < n; ++j) {
        for (NSUInteger c = 0; c < 3; ++c)
            if (!(paint[8*j + c] >= 0.f && paint[8*j + c] <= 1.f)) return false;
        if (!(paint[8*j + 6] >= -1.f && paint[8*j + 6] <= 1.f) ||
            !(paint[8*j + 7] >= -1.f && paint[8*j + 7] <= 1.f)) return false;
    }
    return true;
}

// Install one already-validated merge-window exposure's vertex patch into the
// resident bank without discarding the symmetric merge cache (whose slot keys
// carry each exposure's patch SHA-256 digest).
static bool dyn_apply_merge_patch(const BsVertexPatch *pose, NSData *rest, char *err, size_t cap) {
    if (!pose || !pose->data || !meshes || !vertices || !indices || !ranges || !slots || !meshMeta)
        return error(err, cap, "Scene3D merge patch bank unavailable");
    const uint32_t *s = ranges.bytes, *slotMap = slots.bytes, *idx = indices.contents;
    const NSUInteger ns = ranges.length / 4, nv = vertices.length / 4;
    BsPatchRec recs[BsDynMaxPerFrame]; NSUInteger nrec = 0; bool isMulti = false;
    if (!parse_patch(pose, s, ns, nv, recs, &nrec, &isMulti, err, cap)) return false;
    const float *curV = (const float *)vertices.contents;
    const uint64_t stamp = ++g_dyn_stamp;
    id<MTLDevice> dev = bs_metal_device();
    bool dirty[BsDynMaxPerFrame] = {0};
    NSUInteger ndirty = 0;
    for (NSUInteger r = 0; r < nrec; ++r) {
        const uint32_t m = recs[r].mesh, tag = s[4*m + 1];
        const NSUInteger firstW = (NSUInteger)s[4*m] * 8, n = tag & BsCountMask;
        if (memcmp(curV + firstW, recs[r].data, recs[r].words * 4) == 0) {
            (void)dyn_acquire(dev, m, n, s[4*m + 3], (tag & BsTwoPoses) != 0, stamp);
            continue;
        }
        for (NSUInteger j = 0; j < recs[r].words; ++j)
            if (!isfinite(recs[r].data[j])) return error(err, cap, "non-finite Scene3D vertex");
        if ((tag & BsPaint) && !dyn_paint_ok(recs[r].data + n * ((tag & BsTwoPoses) ? 2u : 1u) * 8u, n))
            return error(err, cap, "Scene3D paint outside [0,1]");
        dirty[r] = true; ++ndirty;
    }
    if (ndirty == 0) { dyn_evict_lru(stamp, kDynSlotMaxTotal); return true; }
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    NSMutableArray<Accel> *list = [meshes mutableCopy];
    NSMutableData *metas = [meshMeta mutableCopy];
    if (!cb || !list || !metas) return error(err, cap, "Scene3D geometry allocation failed");
    BsMeshMeta *metaOut = metas.mutableBytes;
    for (NSUInteger r = 0; r < nrec; ++r) {
        if (!dirty[r]) continue;
        const uint32_t m = recs[r].mesh, tag = s[4*m + 1];
        const bool pair = (tag & BsTwoPoses) != 0;
        const NSUInteger n = tag & BsCountMask, off = s[4*m + 2], count = s[4*m + 3];
        const float *restPtr = dyn_find_rest(rest, m, recs[r].words);
        if (!restPtr) return error(err, cap, "Scene3D merge rest pose missing");
        BsDynSlot *sl = dyn_acquire(dev, m, n, count, pair, stamp);
        id<MTLBuffer> svb = dyn_stage_copy(sl, dev, recs[r].data, recs[r].words * 4);
        if (err && cap) err[0] = '\0';
        Accel blas = !svb ? nil : dyn_build_blas(cb, sl, svb, 0, n, indices, off, count, pair,
                                                 restPtr, recs[r].data, idx + off, indexGen, isMulti, err, cap);
        if (!blas) {
            if (svb && err && cap && err[0]) return false;
            return error(err, cap, svb ? "Scene3D BLAS build failed" : "Scene3D geometry allocation failed");
        }
        metaOut[m] = bs_trace_mesh_meta(recs[r].data, n, idx + off, count, pair);
        list[slotMap[m]] = blas;
    }
    if (!bs_metal_finish(cb, "Scene3D geometry", err, cap)) return false;
    for (NSUInteger r = 0; r < nrec; ++r) {
        if (!dirty[r]) continue;
        memcpy((float *)vertices.contents + (NSUInteger)s[4*recs[r].mesh] * 8, recs[r].data, recs[r].words * 4);
    }
    bs_history_forget_causal();
    bs_fire_forget();
    ++geomGen;
    bs_trace_tlas_invalidate();
    meshes = [list copy];
    meshMeta = [metas copy];
    dyn_evict_lru(stamp, kDynSlotMaxTotal);
    return true;
}
