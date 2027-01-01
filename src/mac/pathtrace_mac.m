// One packed mesh bank per device. An isolated last mesh can supply a
// new pose without rebuilding its static siblings. The shader sees the
// same packed layout; only tiled dispatches return a two-texel receipt.
#import "pathtrace_frame_internal.h"
#import <CommonCrypto/CommonDigest.h>
#import <simd/simd.h>
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

typedef id<MTLAccelerationStructure> Accel;
typedef BsObject Object;

static id<MTLBuffer> vertices, indices;
static NSArray<Accel> *meshes;
static NSData *ranges, *slots, *meshMeta, *posedMask;
static uint64_t geomGen, groomGen, indexGen, indexGenSeq;

BsTraceBank bs_trace_bank(void) {
    return (BsTraceBank){ .vertices = vertices, .indices = indices, .meshes = meshes, .meshMeta = meshMeta, .ranges = ranges, .gen = geomGen, .groomGen = groomGen };
}

NSData *bs_trace_bank_slots(void) { return slots; }

static inline id<MTLBuffer> shared(const void *src, NSUInteger n) { return bs_trace_shared(src, n); }
static inline bool error(char *err, size_t cap, const char *msg) { return bs_trace_err(err, cap, msg); }

#include "pathtrace_dyn.h"

void bs_trace_dyn_stats(uint64_t *outSlots, uint64_t *outBytes, uint64_t *outRefits, uint64_t *outRebuilds) {
    uint64_t cnt = 0; NSUInteger bytes = dyn_total_bytes(&cnt);
    if (outSlots) *outSlots = cnt;
    if (outBytes) *outBytes = (uint64_t)bytes;
    if (outRefits) *outRefits = g_dyn_refits;
    if (outRebuilds) *outRebuilds = g_dyn_rebuilds;
}

static void drop_bank_and_stamp(uint64_t stamp) {
    meshes = nil;
    vertices = nil;
    indices = nil;
    ranges = nil;
    slots = nil;
    meshMeta = nil;
    posedMask = nil;
    indexGen = 0;
    ++groomGen;
    bs_groom_forget();
    for (int j = 0; j < BsDynSlotCap; ++j)
        if (g_dyn[j].used && g_dyn[j].stamp == stamp) dyn_clear(&g_dyn[j]);
}

static inline bool paint_ok(const float *paint, NSUInteger n) { return dyn_paint_ok(paint, n); }
bool bs_trace_parse_patch_window(const float *data, uint64_t length, NSUInteger records,
                                 BsVertexPatch *out, char *err, size_t cap) {
    return dyn_parse_patch_window(data, length, records, out, err, cap);
}
bool bs_trace_apply_merge_patch(const BsVertexPatch *pose, NSData *rest, char *err, size_t cap) {
    return dyn_apply_merge_patch(pose, rest, err, cap);
}

// Each descriptor indexes a compact array, including masked light/field
// records. Pin the union of all exposures (history and symmetric replay)
// plus merge patch targets. Outside this working set the bounded content
// cache alone owns reusable immutable BLASes. Grooms expand separately.
static NSData *exposure_slots(const uint32_t *s, NSUInteger meshCount,
                              const float *p, NSUInteger stride, NSUInteger records,
                              const BsPatchRec *recs, NSUInteger nrec) {
    NSMutableData *ids = [NSMutableData dataWithLength:meshCount * sizeof(uint32_t)];
    if (!ids) return nil;
    uint32_t *map = ids.mutableBytes;
    memset(map, 0xff, ids.length);
    for (NSUInteger j = 0; j < records; ++j) {
        const float *packet = p + j * stride;
        for (NSUInteger k = BsCameraFloats; k < stride; k += BsInstanceFloats) {
            // Full packet validation follows in bs_trace_exposure.
            float idf = packet[k + BS_DRAW_MESH_SLOT];
            if (idf >= 0 && idf < meshCount && floorf(idf) == idf)
                map[(NSUInteger)idf] = 0;
        }
    }
    for (NSUInteger r = 0; r < nrec; ++r) map[recs[r].mesh] = 0;
    uint32_t next = 0;
    for (NSUInteger m = 0; m < meshCount; ++m)
        if (map[m] != UINT32_MAX) map[m] = (s[4*m + 1] & BsGroom) ? UINT32_MAX : next++;
    return ids;
}

// An endpoint pair occupies two consecutive blocks of eight-float vertices.
// Each pose and optional paint block shares the same local indices.
// Compare bytes, not addresses: allocator reuse must never turn a different scene into a cache hit.
static bool geometry(const float *v, NSUInteger nv, const uint32_t *i, NSUInteger ni,
                     const uint32_t *s, NSUInteger ns, const BsVertexPatch *pose,
                     const float *p, NSUInteger stride, NSUInteger records, char *err, size_t cap) {
    if (!nv && !ni && !ns && !pose) {
        if (meshes && ranges.length == 0 && vertices && indices) return true;
        id<MTLBuffer> vb = shared(NULL, 32);
        id<MTLBuffer> ib = shared(NULL, 16);
        if (!vb || !ib) return error(err, cap, "Scene3D geometry allocation failed");
        memset(vb.contents, 0, 32);
        memset(ib.contents, 0, 16);
        bs_history_forget();
        bs_fire_forget();
        ++geomGen;
        ++groomGen;
        bs_trace_tlas_invalidate();
        bs_groom_forget();
        slots = [NSData data];
        vertices = vb;
        indices = ib;
        indexGen = ++indexGenSeq;
        meshes = @[];
        ranges = [NSData data];
        meshMeta = [NSData data];
        posedMask = [NSData data];
        dyn_evict_lru(++g_dyn_stamp, 0u);
        return true;
    }
    if (!v || !i || !s || !nv || !ni || !ns || nv % 8 || ns % 4 || ns > UINT32_MAX || nv > UINT32_MAX || ni > UINT32_MAX)
        return error(err, cap, "Scene3D needs interleaved vertices, triangle indices and mesh ranges");
    const NSUInteger meshCount = ns / 4, last = ns - 4, cut = (NSUInteger)s[last] * 8;
    if (cut >= nv || bs_span_vertices(s[last + 1]) * 8 > nv - cut)
        return error(err, cap, "invalid Scene3D final range");
    BsPatchRec recs[BsDynMaxPerFrame];
    NSUInteger nrec = 0; bool isMulti = false;
    if (!parse_patch(pose, s, ns, nv, recs, &nrec, &isMulti, err, cap)) return false;
    NSData *ids = exposure_slots(s, meshCount, p, stride, records, recs, nrec);
    if (!ids) return error(err, cap, "Scene3D slot allocation failed");
    const uint32_t *map = ids.bytes;
    bool contiguous = true; NSUInteger cursor = 0;
    for (NSUInteger m = 0; m < meshCount; ++m) {
        NSUInteger sv = bs_span_vertices(s[4*m + 1]);
        if (s[4*m] != cursor || sv > nv / 8 - cursor) { contiguous = false; break; }
        cursor += sv;
    }
    if (cursor != nv / 8) contiguous = false;
    if (nrec && !contiguous) {
        for (NSUInteger r = 0; r < nrec; ++r) {
            NSUInteger pm = recs[r].mesh, a0 = s[4*pm], a1 = a0 + bs_span_vertices(s[4*pm + 1]);
            for (NSUInteger m = 0; m < meshCount; ++m) {
                if (m == pm) continue;
                NSUInteger b0 = s[4*m], b1 = b0 + bs_span_vertices(s[4*m + 1]);
                if (a0 < b1 && b0 < a1) return error(err, cap, "Scene3D sampled vertices overlap another mesh");
            }
        }
    }
    const uint64_t stamp = ++g_dyn_stamp;
    id<MTLDevice> dev = bs_metal_device();
    const bool sameLayout = meshes && vertices.length == nv*4 && indices.length == ni*4 &&
        ranges.length == ns*4 && posedMask.length == meshCount &&
        !memcmp(ranges.bytes, s, ns*4) && !memcmp(indices.contents, i, ni*4);
    if (sameLayout && contiguous) {
        const uint8_t *prevMode = posedMask.bytes;
        const float *curV = (const float *)vertices.contents;
        NSMutableData *dirtyBuf = [NSMutableData data], *modeBuf = [NSMutableData dataWithLength:meshCount];
        if (!dirtyBuf || !modeBuf) return error(err, cap, "Scene3D slot allocation failed");
        uint8_t *curMode = modeBuf.mutableBytes;
        bool hasDirtyGroom = false, allDirtyPatched = nrec > 0;
        for (NSUInteger m = 0; m < meshCount; ++m) {
            const BsPatchRec *pr = nrec ? find_patch(recs, nrec, (uint32_t)m) : NULL;
            const NSUInteger firstW = (NSUInteger)s[4*m] * 8, words = bs_span_vertices(s[4*m + 1]) * 8;
            const float *src = pr ? pr->data : v + firstW;
            curMode[m] = pr ? (isMulti ? 2u : 1u) : 0u;
            if (prevMode[m] != curMode[m] || memcmp(curV + firstW, src, words * 4) != 0) {
                if (s[4*m + 1] & BsGroom) { hasDirtyGroom = true; break; }
                if (!pr) allDirtyPatched = false;
                uint32_t mu = (uint32_t)m;
                [dirtyBuf appendBytes:&mu length:sizeof(mu)];
            } else if (pr) {
                (void)dyn_acquire(dev, (uint32_t)m, s[4*m + 1] & BsCountMask, s[4*m + 3],
                                  (s[4*m + 1] & BsTwoPoses) != 0, stamp);
            }
        }
        if (!hasDirtyGroom) {
            const NSUInteger ndirty = dirtyBuf.length / sizeof(uint32_t);
            if (!ndirty && [slots isEqualToData:ids]) { dyn_evict_lru(stamp, kDynSlotMaxTotal); return true; }
            const uint32_t *dirty = dirtyBuf.bytes, *prior = slots.bytes;
            id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
            NSMutableArray<Accel> *list = [NSMutableArray array];
            NSMutableData *metas = [meshMeta mutableCopy];
            if (!cb || !list || !metas) return error(err, cap, "Scene3D geometry allocation failed");
            BsMeshMeta *metaOut = metas.mutableBytes;
            // Validate every dirty mesh before encoding so a bad vertex leaves the bank intact.
            for (NSUInteger d = 0; d < ndirty; ++d) {
                const uint32_t m = dirty[d], tag = s[4*m + 1];
                const NSUInteger firstW = (NSUInteger)s[4*m] * 8, n = tag & BsCountMask, words = bs_span_vertices(tag) * 8;
                const BsPatchRec *pr = nrec ? find_patch(recs, nrec, m) : NULL;
                const float *src = pr ? pr->data : v + firstW;
                for (NSUInteger j = 0; j < words; ++j)
                    if (!isfinite(src[j])) return error(err, cap, "non-finite Scene3D vertex");
                if ((tag & BsPaint) && !paint_ok(src + n * ((tag & BsTwoPoses) ? 2u : 1u) * 8u, n))
                    return error(err, cap, "Scene3D paint outside [0,1]");
            }
            // The dirty list is sorted by mesh ID. Reuse live, unchanged
            // entries even when an adjacent slot appears or disappears.
            NSUInteger changed = 0;
            for (uint32_t m = 0; m < meshCount; ++m) {
                bool update = changed < ndirty && dirty[changed] == m;
                if (update) ++changed;
                if (map[m] == UINT32_MAX) continue;
                if (!update && prior[m] != UINT32_MAX) {
                    [list addObject:meshes[prior[m]]];
                    continue;
                }
                const uint32_t tag = s[4*m + 1];
                const bool pair = (tag & BsTwoPoses) != 0;
                const NSUInteger firstW = (NSUInteger)s[4*m] * 8, n = tag & BsCountMask;
                const NSUInteger off = s[4*m + 2], count = s[4*m + 3], words = bs_span_vertices(tag) * 8;
                const BsPatchRec *pr = nrec ? find_patch(recs, nrec, m) : NULL;
                const float *src = pr ? pr->data : v + firstW;
                const bool staticPair = pair && !pr && memcmp(src, src + n * 8u, n * 32u) == 0;
                const bool blasPair = pair && !staticPair;
                BsDynSlot *sl = pr ? dyn_acquire(dev, m, n, count, pair, stamp) : NULL;
                id<MTLBuffer> svb = update ? dyn_stage_copy(sl, dev, src, words * 4) : vertices;
                const NSUInteger offset = update ? 0 : firstW * 4;
                if (err && cap) err[0] = '\0';
                Accel blas = !svb ? nil : pr
                    ? dyn_build_blas(cb, sl, svb, offset, n, indices, off, count, pair, v + firstW, src, i + off, indexGen, isMulti, err, cap)
                    : bs_trace_blas(cb, svb, offset, n, indices, off, count, blasPair, err, cap);
                if (!blas) {
                    drop_bank_and_stamp(stamp);
                    if (svb && err && cap && err[0]) return false;
                    return error(err, cap, svb ? "Scene3D BLAS build failed" : "Scene3D geometry allocation failed");
                }
                metaOut[m] = bs_trace_mesh_meta(src, n, i + off, count, blasPair);
                metaOut[m].staticPair = staticPair;
                [list addObject:blas];
            }
            if (!bs_metal_finish(cb, "Scene3D geometry", err, cap)) { drop_bank_and_stamp(stamp); return false; }
            for (NSUInteger d = 0; d < ndirty; ++d) {
                const uint32_t m = dirty[d];
                const NSUInteger firstW = (NSUInteger)s[4*m] * 8, words = bs_span_vertices(s[4*m + 1]) * 8;
                const BsPatchRec *pr = nrec ? find_patch(recs, nrec, m) : NULL;
                memcpy((float *)vertices.contents + firstW, pr ? pr->data : v + firstW, words * 4);
            }
            if (ndirty) {
                if (allDirtyPatched) bs_history_forget_causal(); else bs_history_forget();
            }
            slots = ids;
            bs_fire_forget();
            ++geomGen;
            bs_trace_tlas_invalidate();
            meshes = [list copy];
            meshMeta = [metas copy];
            posedMask = [modeBuf copy];
            dyn_evict_lru(stamp, kDynSlotMaxTotal);
            return true;
        }
    }
    bool prevClean = true;
    if (posedMask) {
        const uint8_t *pm = posedMask.bytes;
        for (NSUInteger m = 0; m < posedMask.length; ++m)
            if (pm[m]) { prevClean = false; break; }
    }
    bool growth = meshes && ranges.length > 0 && !pose && prevClean && ranges.length < ns*4 &&
        vertices.length <= cut*4 && indices.length <= ni*4 &&
        !memcmp(ranges.bytes, s, ranges.length) && !memcmp(slots.bytes, map, slots.length) &&
        !memcmp(indices.contents, i, indices.length) &&
        !memcmp(vertices.contents, v, vertices.length);
    const NSUInteger begin = growth ? ranges.length / 4 : 0;
    const NSUInteger checked = growth ? vertices.length / 4 : 0;
    id<MTLBuffer> vb = shared(nrec ? NULL : v, nv * 4);
    if (vb && nrec) {
        memcpy(vb.contents, v, nv * 4);
        for (NSUInteger r = 0; r < nrec; ++r)
            memcpy((float *)vb.contents + (NSUInteger)s[4*recs[r].mesh] * 8, recs[r].data, recs[r].words * 4);
    }
    id<MTLBuffer> ib = shared(i, ni * 4);
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    if (!vb || !ib || !cb) return error(err, cap, "Scene3D geometry allocation failed");
    const float *vbPtr = (const float *)vb.contents;
    for (NSUInteger j = checked; j < nv; ++j)
        if (!isfinite(vbPtr[j])) return error(err, cap, "non-finite Scene3D vertex");
    NSMutableArray<Accel> *list = growth ? [meshes mutableCopy] : [NSMutableArray array];
    NSMutableData *metas = growth ? [meshMeta mutableCopy] : [NSMutableData dataWithLength:meshCount * sizeof(BsMeshMeta)];
    NSMutableData *modeBuf = [NSMutableData dataWithLength:meshCount];
    if (growth) [metas setLength:meshCount * sizeof(BsMeshMeta)];
    if (!list || !metas || !modeBuf) return error(err, cap, "Scene3D slot allocation failed");
    BsMeshMeta *metaOut = metas.mutableBytes;
    uint8_t *curMode = modeBuf.mutableBytes;
    const uint64_t buildIdxGen = ++indexGenSeq;
    for (NSUInteger k = begin; k < ns; k += 4) {
        const uint32_t m = (uint32_t)(k / 4), tag = s[k + 1];
        const bool pair = (tag & BsTwoPoses) != 0;
        const NSUInteger first = s[k], n = tag & BsCountMask, off = s[k + 2], count = s[k + 3];
        if (!n || first + bs_span_vertices(tag) > nv / 8 || !count || off + count > ni) {
            drop_bank_and_stamp(stamp);
            return error(err, cap, "invalid Scene3D mesh range");
        }
        if (tag & BsGroom) {
            if (pair || (tag & BsPaint) || !bs_groom_check(v + first * 8, n, count)) {
                drop_bank_and_stamp(stamp);
                return error(err, cap, "invalid Scene3D hair guide tape");
            }
            continue;
        }
        if (count % 3) { drop_bank_and_stamp(stamp); return error(err, cap, "invalid Scene3D triangle range"); }
        for (NSUInteger j = off; j < off + count; ++j)
            if (i[j] >= n) { drop_bank_and_stamp(stamp); return error(err, cap, "Scene3D index outside mesh"); }
        if ((tag & BsPaint) && !paint_ok(vbPtr + (first + n * (pair ? 2u : 1u)) * 8u, n)) {
            drop_bank_and_stamp(stamp);
            return error(err, cap, "Scene3D paint outside [0,1]");
        }
        if (map[m] == UINT32_MAX) continue;
        const BsPatchRec *pr = nrec ? find_patch(recs, nrec, m) : NULL;
        curMode[m] = pr ? (isMulti ? 2u : 1u) : 0u;
        const float *src = vbPtr + first * 8;
        const bool staticPair = pair && !pr && memcmp(src, src + n * 8u, n * 32u) == 0;
        const bool blasPair = pair && !staticPair;
        BsDynSlot *sl = pr ? dyn_acquire(dev, m, n, count, pair, stamp) : NULL;
        if (err && cap) err[0] = '\0';
        Accel blas = pr ? dyn_build_blas(cb, sl, vb, first * 32, n, ib, off, count, pair,
                                         v + first * 8, pr->data, i + off, buildIdxGen, isMulti, err, cap)
                        : bs_trace_blas(cb, vb, first * 32, n, ib, off, count, blasPair, err, cap);
        if (!blas) { drop_bank_and_stamp(stamp); return (err && cap && err[0]) ? false : error(err, cap, "Scene3D BLAS build failed"); }
        metaOut[m] = bs_trace_mesh_meta(src, n, i + off, count, blasPair);
        metaOut[m].staticPair = staticPair;
        [list addObject:blas];
    }
    if (!bs_metal_finish(cb, "Scene3D geometry", err, cap)) { drop_bank_and_stamp(stamp); return false; }
    bs_history_forget();
    bs_fire_forget();
    ++geomGen;
    ++groomGen;
    bs_trace_tlas_invalidate();
    bool hasAnyGroom = false;
    for (NSUInteger k = 0; k < ns; k += 4) if (s[k + 1] & BsGroom) { hasAnyGroom = true; break; }
    if (hasAnyGroom) bs_groom_forget_static(); else bs_groom_forget();
    slots = ids;
    vertices = vb;
    indices = ib;
    indexGen = buildIdxGen;
    meshes = [list copy];
    ranges = [NSData dataWithBytes:s length:ns * 4];
    meshMeta = [metas copy]; posedMask = [modeBuf copy];
    dyn_evict_lru(stamp, growth ? kDynSlotMaxTotal : 0u);
    return true;
}


// Canonicalize *before* the cache key and pipeline specialization. Zero
// disables the optional opaque/edge caps. Leave invalid inputs for validation.
static void detail_budget(float *c) {
    const unsigned fields[] = { BS_CAM_SPP, BS_CAM_OPAQUE_SPP, BS_CAM_MIN_SPP,
                                BS_CAM_IN_EDGE_SPP, BS_CAM_EDGE_BUDGET };
    for (unsigned i = 0; i < sizeof(fields)/sizeof(*fields); ++i) {
        float n = c[fields[i]];
        if (n > 0 && n <= 1024 && floorf(n) == n) c[fields[i]] = ceilf(n * .25f);
    }
}

bool bs_trace_prepare(BsTrace *frame, const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                      const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
                      const float *p, uint64_t np, const BsVertexPatch *pose, char *err, size_t cap) {
    frame->active = false;
    if (!bs_metal_device().supportsRaytracing)
        return error(err, cap, "Scene3D requires a Metal device with ray tracing");
    if (!p || np < BsCameraFloats || np > UINT32_MAX ||
        !isfinite(p[BS_CAM_HISTORY_EXTRA]) || p[BS_CAM_HISTORY_EXTRA]<0 ||
        p[BS_CAM_HISTORY_EXTRA]>BsMaxHistory || floorf(p[BS_CAM_HISTORY_EXTRA])!=p[BS_CAM_HISTORY_EXTRA])
        return error(err, cap, "Scene3D needs a camera and a valid history window");
    NSUInteger records = (NSUInteger)p[BS_CAM_HISTORY_EXTRA]+1;
    if (np%records || (np/records)<BsCameraFloats ||
        (np/records-BsCameraFloats)%BsInstanceFloats)
        return error(err, cap, "inconsistent Scene3D exposure sizes");
    frame->mergePatches = nil; frame->mergeRest = nil;
    BsVertexPatch centerPose = {0}; const BsVertexPatch *usePose = pose;
    NSData *mergePatches __attribute__((objc_precise_lifetime)) = nil, *mergeRest = nil;
    if (!dyn_check_pose(pose, p, np, records, v, nv, s, ns, &centerPose, &usePose, &mergePatches, &mergeRest, err, cap))
        return false;
    if (!geometry(v,nv,i,ni,s,ns,usePose,p,np/records,records,err,cap) || !bs_maps_prepare(maps,nm,err,cap)) return false;
    // UI flush can outlive the caller's slice. Share the owned copy between
    // sample overrides and history so every replay uses the same ray budget.
    NSUInteger stride = np/records;
    NSMutableData *window __attribute__((objc_precise_lifetime)) = nil;
    if (p[BS_CAM_HISTORY_COUNT] || frame->detail2x) {
        window = [NSMutableData dataWithBytes:p length:np*sizeof(float)];
        if (!window) return error(err,cap,"Scene3D window allocation failed");
        if (frame->detail2x) {
            float *raw = window.mutableBytes;
            for (NSUInteger j = 0; j < records; ++j) detail_budget(raw + j*stride);
            p = raw;
        }
    }
    // Ordered merge packets reuse the existing length word. Restore the
    // independent spatial cameras (including the first) before validation,
    // cache lookup, specialization or tracing. Never upload a window tag.
    if (p[BS_CAM_HISTORY_COUNT]<0) {
        float tag=-p[BS_CAM_HISTORY_COUNT];
        if (records<2 || records>BsMergeSlots || tag<1 || tag>3 || tag>records ||
            records-tag>2 || floorf(tag)!=tag)
            return error(err,cap,"invalid Scene3D merge window");
        NSUInteger center=(NSUInteger)tag-1;
        float *raw=window.mutableBytes;
        raw[BS_CAM_HISTORY_COUNT]=raw[BS_CAM_HISTORY_EXTRA]=0;
        for (NSUInteger j=1;j<records;++j)
            if (raw[j*stride+BS_CAM_HISTORY_COUNT] || raw[j*stride+BS_CAM_HISTORY_EXTRA])
                return error(err,cap,"Scene3D merge requires raw exposures");
        if (!bs_trace_exposure(frame,raw+center*stride,stride,err,cap)) return false;
        frame->window=window;
        frame->mergePatches=mergePatches;
        frame->mergeRest=mergeRest;
        frame->mergeCount=(uint32_t)records;
        frame->mergeCenter=(uint32_t)center;
        return true;
    }
    if (!bs_trace_exposure(frame,p,stride,err,cap)) return false;
    if (p[BS_CAM_HISTORY_COUNT]>0) {
        ((float *)window.mutableBytes)[BS_CAM_HISTORY_EXTRA]=0;
        frame->window=window;
    }
    return true;
}

#pragma GCC visibility pop
