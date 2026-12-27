// One packed mesh bank per device. An isolated last mesh can supply a
// new pose without rebuilding its static siblings. The shader sees the
// same packed layout; only tiled dispatches return a two-texel receipt.
#import "pathtrace_internal.h"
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
static uint64_t geomGen;

static double det3_d(simd_double3 x, simd_double3 y, simd_double3 z) {
    return simd_dot(x, simd_cross(y, z));
}

// Reject any moving basis whose linear shutter interpolation det(A + t*(B - A)) flips sign
// or drops below 1e-12 anywhere in t in [0, 1], matching src/linux/trace/scene.c:invertible.
static bool motion_basis_invertible(simd_float3x3 a_f, simd_float3x3 b_f) {
    const simd_double3 ax = simd_double(a_f.columns[0]), ay = simd_double(a_f.columns[1]), az = simd_double(a_f.columns[2]);
    const simd_double3 bx = simd_double(b_f.columns[0]), by = simd_double(b_f.columns[1]), bz = simd_double(b_f.columns[2]);
    const simd_double3 dx = bx - ax, dy = by - ay, dz = bz - az;
    const double f = det3_d(ax, ay, az), end = det3_d(bx, by, bz);
    if (!(fabs(f) > 1e-12 && fabs(end) > 1e-12 && f * end > 0.0 && isfinite(f + end))) return false;
    const double r = det3_d(dx, dy, dz);
    const double p = det3_d(dx, ay, az) + det3_d(ax, dy, az) + det3_d(ax, ay, dz);
    const double q = end - f - r - p;
    double roots[2];
    int nroots = 0;
    if (fabs(r) > 1e-18) {
        const double disc = q * q - 3.0 * r * p;
        if (disc >= 0.0) {
            const double s = sqrt(disc);
            const double t1 = (-q - copysign(s, q)) / (3.0 * r);
            roots[nroots++] = t1;
            if (fabs(t1) > 1e-18) roots[nroots++] = p / (3.0 * r * t1);
            else if (fabs(q) > 1e-18) roots[nroots++] = -2.0 * q / (3.0 * r);
        }
    } else if (fabs(q) > 1e-18) {
        roots[nroots++] = -p / (2.0 * q);
    }
    for (int i = 0; i < nroots; ++i) {
        const double t = roots[i];
        if (t > 0.0 && t < 1.0) {
            const double det = f + t * (p + t * (q + t * r));
            if (!(det * f > 0.0 && fabs(det) > 1e-12)) return false;
        }
    }
    return true;
}

BsTraceBank bs_trace_bank(void) {
    return (BsTraceBank){ .vertices = vertices, .indices = indices, .meshes = meshes, .meshMeta = meshMeta, .ranges = ranges, .gen = geomGen };
}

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

// An endpoint pair occupies two consecutive blocks of eight-float vertices.
// Each pose and optional paint block shares the same local indices.
// Compare bytes, not addresses: allocator reuse must never turn a different scene into a cache hit.
static bool geometry(const float *v, NSUInteger nv, const uint32_t *i, NSUInteger ni,
                     const uint32_t *s, NSUInteger ns, const BsVertexPatch *pose, char *err, size_t cap) {
    if (!v || !i || !s || !nv || !ni || !ns || nv % 8 || ns % 4 || ns > UINT32_MAX || nv > UINT32_MAX || ni > UINT32_MAX)
        return error(err, cap, "Scene3D needs interleaved vertices, triangle indices and mesh ranges");
    const NSUInteger meshCount = ns / 4, last = ns - 4, cut = (NSUInteger)s[last] * 8;
    if (cut >= nv || bs_span_vertices(s[last + 1]) * 8 > nv - cut)
        return error(err, cap, "invalid Scene3D final range");
    BsPatchRec recs[BsDynMaxPerFrame];
    NSUInteger nrec = 0; bool isMulti = false;
    if (!parse_patch(pose, s, ns, nv, recs, &nrec, &isMulti, err, cap)) return false;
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
            if (ndirty == 0) { dyn_evict_lru(stamp, kDynSlotMaxTotal); return true; }
            const uint32_t *dirty = dirtyBuf.bytes, *slotMap = slots.bytes;
            id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
            NSMutableArray<Accel> *list = [meshes mutableCopy];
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
            for (NSUInteger d = 0; d < ndirty; ++d) {
                const uint32_t m = dirty[d], tag = s[4*m + 1];
                const bool pair = (tag & BsTwoPoses) != 0;
                const NSUInteger firstW = (NSUInteger)s[4*m] * 8, n = tag & BsCountMask;
                const NSUInteger off = s[4*m + 2], count = s[4*m + 3], words = bs_span_vertices(tag) * 8;
                const BsPatchRec *pr = nrec ? find_patch(recs, nrec, m) : NULL;
                const float *src = pr ? pr->data : v + firstW;
                BsDynSlot *sl = pr ? dyn_acquire(dev, m, n, count, pair, stamp) : NULL;
                id<MTLBuffer> svb = dyn_stage_copy(sl, dev, src, words * 4);
                if (err && cap) err[0] = '\0';
                Accel blas = !svb ? nil : pr
                    ? dyn_build_blas(cb, sl, svb, 0, n, indices, off, count, pair, v + firstW, src, i + off, isMulti, err, cap)
                    : bs_trace_blas(cb, svb, 0, n, indices, off, count, pair, err, cap);
                if (!blas) {
                    drop_bank_and_stamp(stamp);
                    if (svb && err && cap && err[0]) return false;
                    return error(err, cap, svb ? "Scene3D BLAS build failed" : "Scene3D geometry allocation failed");
                }
                metaOut[m] = bs_trace_mesh_meta(src, n, i + off, count, pair);
                list[slotMap[m]] = blas;
            }
            if (!bs_metal_finish(cb, "Scene3D geometry", err, cap)) { drop_bank_and_stamp(stamp); return false; }
            for (NSUInteger d = 0; d < ndirty; ++d) {
                const uint32_t m = dirty[d];
                const NSUInteger firstW = (NSUInteger)s[4*m] * 8, words = bs_span_vertices(s[4*m + 1]) * 8;
                const BsPatchRec *pr = nrec ? find_patch(recs, nrec, m) : NULL;
                memcpy((float *)vertices.contents + firstW, pr ? pr->data : v + firstW, words * 4);
            }
            if (allDirtyPatched) bs_history_forget_causal(); else bs_history_forget();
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
    bool growth = meshes && !pose && prevClean && ranges.length < ns*4 &&
        vertices.length <= cut*4 && indices.length <= ni*4 &&
        !memcmp(ranges.bytes, s, ranges.length) &&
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
    NSMutableData *ids = [NSMutableData dataWithLength:ns];
    NSMutableData *metas = growth ? [meshMeta mutableCopy] : [NSMutableData dataWithLength:meshCount * sizeof(BsMeshMeta)];
    NSMutableData *modeBuf = [NSMutableData dataWithLength:meshCount];
    if (growth) [metas setLength:meshCount * sizeof(BsMeshMeta)];
    if (!ids || !metas || !modeBuf) return error(err, cap, "Scene3D slot allocation failed");
    BsMeshMeta *metaOut = metas.mutableBytes;
    uint32_t *map = ids.mutableBytes;
    uint8_t *curMode = modeBuf.mutableBytes;
    if (growth) memcpy(map, slots.bytes, slots.length);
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
            map[m] = UINT32_MAX; continue;
        }
        if (count % 3) { drop_bank_and_stamp(stamp); return error(err, cap, "invalid Scene3D triangle range"); }
        for (NSUInteger j = off; j < off + count; ++j)
            if (i[j] >= n) { drop_bank_and_stamp(stamp); return error(err, cap, "Scene3D index outside mesh"); }
        if ((tag & BsPaint) && !paint_ok(vbPtr + (first + n * (pair ? 2u : 1u)) * 8u, n)) {
            drop_bank_and_stamp(stamp);
            return error(err, cap, "Scene3D paint outside [0,1]");
        }
        const BsPatchRec *pr = nrec ? find_patch(recs, nrec, m) : NULL;
        curMode[m] = pr ? (isMulti ? 2u : 1u) : 0u;
        BsDynSlot *sl = pr ? dyn_acquire(dev, m, n, count, pair, stamp) : NULL;
        if (err && cap) err[0] = '\0';
        Accel blas = pr ? dyn_build_blas(cb, sl, vb, first * 32, n, ib, off, count, pair,
                                         v + first * 8, pr->data, i + off, isMulti, err, cap)
                        : bs_trace_blas(cb, vb, first * 32, n, ib, off, count, pair, err, cap);
        if (!blas) { drop_bank_and_stamp(stamp); return (err && cap && err[0]) ? false : error(err, cap, "Scene3D BLAS build failed"); }
        metaOut[m] = bs_trace_mesh_meta(vbPtr + first * 8, n, i + off, count, pair);
        map[m] = (uint32_t)list.count;
        [list addObject:blas];
    }
    if (!bs_metal_finish(cb, "Scene3D geometry", err, cap)) { drop_bank_and_stamp(stamp); return false; }
    bs_history_forget();
    bs_fire_forget();
    ++geomGen;
    bs_trace_tlas_invalidate();
    slots = ids;
    vertices = vb;
    indices = ib;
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
    if (!bs_metal_device().supportsRaytracing)
        return error(err, cap, "Scene3D requires a Metal device with ray tracing");
    if (!p || np < BsCameraFloats || np > UINT32_MAX ||
        !isfinite(p[BS_CAM_HISTORY_EXTRA]) || p[BS_CAM_HISTORY_EXTRA]<0 ||
        p[BS_CAM_HISTORY_EXTRA]>BsMaxHistory || floorf(p[BS_CAM_HISTORY_EXTRA])!=p[BS_CAM_HISTORY_EXTRA])
        return error(err, cap, "Scene3D needs a camera and a valid history window");
    NSUInteger records = (NSUInteger)p[BS_CAM_HISTORY_EXTRA]+1;
    if (np%records == 0 && np/records == BsCameraFloats)
        return error(err, cap, "Scene3D needs at least one instance");
    if (np%records || (np/records)<BsCameraFloats+BsInstanceFloats ||
        (np/records-BsCameraFloats)%BsInstanceFloats)
        return error(err, cap, "inconsistent Scene3D exposure sizes");
    frame->mergePatches = nil; frame->mergeRest = nil;
    BsVertexPatch centerPose = {0}; const BsVertexPatch *usePose = pose;
    NSData *mergePatches __attribute__((objc_precise_lifetime)) = nil, *mergeRest = nil;
    if (!dyn_check_pose(pose, p, np, records, v, nv, s, ns, &centerPose, &usePose, &mergePatches, &mergeRest, err, cap))
        return false;
    if (!geometry(v,nv,i,ni,s,ns,usePose,err,cap) || !bs_maps_prepare(maps,nm,err,cap)) return false;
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

bool bs_trace_exposure(BsTrace *frame,const float *p,NSUInteger np,char *err,size_t cap) {
    frame->lightTree = nil;
    frame->mergeCount=0;
    frame->mergePatches=nil;
    frame->mergeRest=nil;
    const uint32_t *s=ranges.bytes, *map=slots.bytes;
    NSUInteger meshCount=ranges.length/16;
    for (NSUInteger k = 0; k < np; ++k)
        if (!isfinite(p[k])) return error(err, cap, "non-finite Scene3D parameter");
    if (p[BS_CAM_TAN_HALF_FOV] <= 0 || p[BS_CAM_FOCUS] <= 0 || p[BS_CAM_LENS_RADIUS] < 0 ||
        p[BS_CAM_SPP] < 1 || p[BS_CAM_SPP] > 1024 || p[BS_CAM_BOUNCES] < 1 || p[BS_CAM_BOUNCES] > 32 ||
        p[BS_CAM_DENOISE_PASSES] < 0 || p[BS_CAM_DENOISE_PASSES] > 6 || p[BS_CAM_EXPOSURE] < 0 || p[BS_CAM_FIREFLY_LIMIT] < 0 ||
        p[BS_CAM_IN_EDGE_SPP] < 0 || p[BS_CAM_IN_EDGE_SPP] > 1024 || floorf(p[BS_CAM_IN_EDGE_SPP]) != p[BS_CAM_IN_EDGE_SPP] ||
        p[BS_CAM_OPAQUE_SPP] < 0 || p[BS_CAM_OPAQUE_SPP] > 1024 || p[BS_CAM_OPAQUE_SPP] != floorf(p[BS_CAM_OPAQUE_SPP]) ||
        p[BS_CAM_MIN_SPP] < 1 || p[BS_CAM_MIN_SPP] > 1024 || p[BS_CAM_PHI_N] <= 0 || p[BS_CAM_PHI_Z] <= 0 ||
        p[BS_CAM_ADAPTIVE_ERROR] < 0 || p[BS_CAM_IN_FILTER_GLOSSY] < 0 || p[BS_CAM_IN_FILTER_GLOSSY] > 10 || p[BS_CAM_DOME_POWER] <= 0 ||
        p[BS_CAM_AIR_SIGMA_S] < 0 || p[BS_CAM_AIR_SIGMA_A] < 0 || fabsf(p[BS_CAM_AIR_G]) >= 1 || p[BS_CAM_AIR_DISTANCE] <= 0 ||
        p[BS_CAM_AIR_STEPS] < 1 || p[BS_CAM_AIR_STEPS] > 256 || p[BS_CAM_AIR_VARIATION] < 0 ||
            p[BS_CAM_AIR_VARIATION] > 1 || p[BS_CAM_AIR_FREQUENCY] <= 0 ||
        p[BS_CAM_HDRI_STRENGTH] < 0 || p[BS_CAM_HDRI_PROB] <= 0 || p[BS_CAM_HDRI_PROB] >= 1 ||
        p[BS_CAM_DI_CANDIDATES] < 0 || p[BS_CAM_DI_CANDIDATES] > 64 || p[BS_CAM_DI_NEIGHBOURS] < 0 || p[BS_CAM_DI_NEIGHBOURS] > 8 ||
        p[BS_CAM_PHOTONS] < 0 || p[BS_CAM_PHOTONS] > (1<<25) || p[BS_CAM_CLOSE_TAN_HALF_FOV] < 0 ||
            p[BS_CAM_CLOSE_FOCUS] <= 0 || p[BS_CAM_CLOSE_LENS_RADIUS] < 0 ||
        (p[BS_CAM_CLOSE_TAN_HALF_FOV] > 0 && p[BS_CAM_CLOSE_EYE_X] == p[BS_CAM_CLOSE_TARGET_X] &&
            p[BS_CAM_CLOSE_EYE_Y] == p[BS_CAM_CLOSE_TARGET_Y] && p[BS_CAM_CLOSE_EYE_Z] == p[BS_CAM_CLOSE_TARGET_Z]) ||
        (p[BS_CAM_EYE_X] == p[BS_CAM_TARGET_X] && p[BS_CAM_EYE_Y] == p[BS_CAM_TARGET_Y] && p[BS_CAM_EYE_Z] == p[BS_CAM_TARGET_Z]))
        return error(err, cap, "invalid Scene3D camera or trace settings");
    if (p[BS_CAM_SAMPLE_TICK]<0 || p[BS_CAM_SAMPLE_TICK]>16777215 || floorf(p[BS_CAM_SAMPLE_TICK])!=p[BS_CAM_SAMPLE_TICK] ||
        p[BS_CAM_EDGE_BUDGET]<0 || p[BS_CAM_EDGE_BUDGET]>1024 || floorf(p[BS_CAM_EDGE_BUDGET])!=p[BS_CAM_EDGE_BUDGET] ||
        p[BS_CAM_HISTORY_COUNT]<0 || p[BS_CAM_HISTORY_COUNT]>BsMaxHistory+1 || floorf(p[BS_CAM_HISTORY_COUNT])!=p[BS_CAM_HISTORY_COUNT] ||
        (p[BS_CAM_HISTORY_COUNT]>0 &&
            (p[BS_CAM_DENOISE_PASSES]<1 || p[BS_CAM_DENOISE_PASSES]>6 ||
            floorf(p[BS_CAM_DENOISE_PASSES])!=p[BS_CAM_DENOISE_PASSES] || p[BS_CAM_TEMPORAL_GAMMA]<=0 || p[BS_CAM_TEMPORAL_GAMMA]>8)) ||
        p[BS_CAM_HISTORY_EXTRA]>p[BS_CAM_SAMPLE_TICK] || (p[BS_CAM_HISTORY_EXTRA]>0 && p[BS_CAM_HISTORY_EXTRA]>=p[BS_CAM_HISTORY_COUNT]))
        return error(err,cap,"invalid Scene3D temporal settings (1-6 spatial passes, 0-12 prior ticks)");
    if (p[BS_CAM_AIR_BOX_ENABLED] && (p[BS_CAM_AIR_BOX_HX]<=0 || p[BS_CAM_AIR_BOX_HY]<=0 || p[BS_CAM_AIR_BOX_HZ]<=0 ||
        p[BS_CAM_AIR_BOX_FEATHER]<0 || p[BS_CAM_AIR_BOX_FEATHER]>1))
        return error(err,cap,"invalid Scene3D air box extents or feather");
    if (p[BS_CAM_PROBE_ITERS] < 0 || p[BS_CAM_PROBE_ITERS] > 4 || floorf(p[BS_CAM_PROBE_ITERS]) != p[BS_CAM_PROBE_ITERS] ||
        (p[BS_CAM_PROBE_ITERS] && p[BS_CAM_PROBE_SPACING] <= 0))
        return error(err,cap,"invalid Scene3D probe iterations or spacing");
    if (p[BS_CAM_PROBE_ITERS]) for (unsigned j=BS_CAM_PROBE_W;j<=BS_CAM_PROBE_D;++j)
        if (p[j] < 2 || p[j] > 64 || p[j] != floorf(p[j]))
            return error(err,cap,"invalid Scene3D probe grid extent");
    const uint32_t *dome=p[BS_CAM_HDRI_SOURCE]>0 ? bs_map_record(p[BS_CAM_HDRI_SOURCE]) : NULL;
    if (p[BS_CAM_HDRI_SOURCE] && p[BS_CAM_HDRI_SOURCE]!=-2 && p[BS_CAM_HDRI_SOURCE]!=-1 && (!dome || !dome[0] || dome[0]>16384))
        return error(err,cap,"invalid Scene3D environment index");
    NSUInteger count = (np-BsCameraFloats)/BsInstanceFloats, lights = 0;
    // All instances in a moving TLAS must use motion descriptors, including
    // fixed neighbours. Static exposures keep compact descriptors and fast traversal.
    frame->deforming = false;
    frame->hasGroom = false;
    frame->groomStaticToken = 0;
    bool pyro=false,leaf=false;
    NSUInteger pockets=0, solids=0;
    frame->localLight=(simd_float4){0};
    frame->extra.fog0=(simd_float4){0};
    frame->extra.fog1=(simd_float4){0};
    frame->extra.fog2=simd_make_float4(0.f,0.f,p[BS_CAM_IN_FILTER_GLOSSY],0.f);
    frame->extra.pupil=simd_make_float4(0,1,0,0);
    simd_float2 shift={0};
    bool hasFog=false, hasLens=false;
    for (NSUInteger k=0;k<count;++k) {
        const float *q=p+BsCameraFloats+k*BsInstanceFloats;
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_LENS) {
            const float *ctl=q+BS_DRAW_CTL_OFFSET;
            if (hasLens || ctl[0]<0 || ctl[0]>1.5f || ctl[1]<1 || ctl[1]>4 ||
                fabsf(ctl[2])>1.4f || fabsf(ctl[3])>1.4f || fabsf(ctl[4])>1 || fabsf(ctl[5])>1)
                return error(err,cap,"invalid Scene3D lens settings");
            hasLens=true;
            frame->extra.pupil=simd_make_float4(ctl[0],1.f/ctl[1],tanf(ctl[3]),tanf(ctl[2]));
            shift=simd_make_float2(ctl[4],ctl[5]);
            continue;
        }
        if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_FOG && q[BS_DRAW_MESH_SLOT]>=0 && q[BS_DRAW_MESH_SLOT]<meshCount &&
            !bs_trace_is_field(q[BS_DRAW_KIND_SLOT], q[BS_DRAW_CTL_OFFSET+7]) && (s[4*(NSUInteger)q[BS_DRAW_MESH_SLOT]+1]&BsTwoPoses))
            frame->deforming = true;
        if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_FOG && q[BS_DRAW_MESH_SLOT]>=0 && q[BS_DRAW_MESH_SLOT]<meshCount && (s[4*(NSUInteger)q[BS_DRAW_MESH_SLOT]+1]&BsGroom)) {
            if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_INSTANCE || q[BsCloseOffset+3]!=0)
                return error(err,cap,"Scene3D groom requires a non-burning surface");
            const NSUInteger gm = (NSUInteger)q[BS_DRAW_MESH_SLOT];
            frame->hasGroom = true;
            if (!bs_groom_is_static((const float *)vertices.contents + (NSUInteger)s[4*gm]*8u,
                                    s[4*gm+1] & BsCountMask, s[4*gm+3]))
                frame->deforming = true;
        }
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_MIST) ++pockets;
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_CONTACT_SHADOWS) {
            if (frame->localLight.x!=0 || q[BS_DRAW_CTL_OFFSET]<=0 || q[BS_DRAW_CTL_OFFSET+1]<0 || q[BS_DRAW_CTL_OFFSET+1]>1)
                return error(err,cap,"Scene3D needs one positive contact range and strength in 0..1");
            frame->localLight.xy=simd_make_float2(q[BS_DRAW_CTL_OFFSET],q[BS_DRAW_CTL_OFFSET+1]);
        }
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_FOG) {
            const float *ctl=q+BS_DRAW_CTL_OFFSET;
            if (hasFog || ctl[0]<0 || ctl[1]<0 || ctl[3]<0 || ctl[4]<0 || ctl[7]<0 || ctl[7]>1 ||
                fabsf(q[38])>=1 || q[20]<0 || q[21]<0 || q[22]<0)
                return error(err,cap,"invalid Scene3D fog settings");
            hasFog=true;
            frame->extra.fog0=simd_make_float4(ctl[0],ctl[1],ctl[2],ctl[3]);
            frame->extra.fog1=simd_make_float4(q[20],q[21],q[22],ctl[7]);
            frame->extra.fog2.x=ctl[4];
            frame->extra.fog2.y=q[38];
        }
        pyro |= q[BS_DRAW_KIND_SLOT]==BS_DRAW_PLUME && q[BS_PLUME_RESOLUTION]>0;
        leaf |= q[BS_DRAW_KIND_SLOT]==BS_DRAW_INSTANCE && q[BsCloseOffset+3]==4;
    }
    if (pockets && count>16777216) return error(err,cap,"Scene3D mist record index overflow");
    NSUInteger firstMist=count-pockets, nextMist=firstMist;
    frame->localLight.zw=simd_make_float2((float)firstMist,(float)pockets);
    frame->deforming |= pyro && leaf;
    if (frame->deforming && (p[BS_CAM_HISTORY_COUNT] || p[BS_CAM_DI_CANDIDATES]))
        return error(err,cap,"Scene3D shutter meshes need spatial paths without guide reuse");
    if (p[BS_CAM_BLADES]<0 || p[BS_CAM_BLADES]>64 || floorf(p[BS_CAM_BLADES])!=p[BS_CAM_BLADES] ||
        (p[BS_CAM_BLADES]>0 && p[BS_CAM_BLADES]<3))
        return error(err,cap,"Scene3D pupil needs zero or 3 to 64 blades");
    bool moving = frame->deforming;
    NSUInteger totalKeys = 0;
    for (NSUInteger k=0;k<count;++k) {
        float mm = p[BsCameraFloats+k*BsInstanceFloats+BsCloseOffset+15];
        moving |= mm > 0;
        totalKeys += (mm == BS_MOTION_SRT) ? BS_MOTION_SRT_KEYS : 2u;
    }
    NSUInteger stride = moving ? sizeof(MTLAccelerationStructureMotionInstanceDescriptor)
                               : sizeof(MTLAccelerationStructureInstanceDescriptor);
    frame->objects = shared(NULL,count*sizeof(Object));
    frame->descriptors = shared(NULL,count*stride);
    frame->transforms = moving ? shared(NULL,totalKeys*sizeof(MTLPackedFloat4x3)) : nil;
    NSUInteger nextKey = 0;
    if (!frame->objects || !frame->descriptors || (moving && !frame->transforms))
        return error(err,cap,"Scene3D instance allocation failed");
    Object *objects = frame->objects.contents;
    // A distant star can have enormous area but subtend only a tiny cone.
    // When mixing astronomical and local lights, estimate their angular
    // power from the point of interest rather than just the emitter areas.
    bool stellar = false;
    for (NSUInteger k = 0; k < count; ++k)
        stellar |= p[BsCameraFloats+BsInstanceFloats*k+BS_DRAW_KIND_SLOT] == BS_DRAW_STAR;
    float total = 0;
    for (NSUInteger k = 0; k < count; ++k) {
        const float *data = p + BsCameraFloats + BsInstanceFloats*k;
        float kind = data[BS_DRAW_KIND_SLOT];
        bool lamp = kind > 0;
        // Keep field handles contiguous behind the opaque records. Without
        // mist the light prefix and reversed geometry order are identical.
        NSUInteger slot = lamp ? lights++ : kind==BS_DRAW_MIST ? nextMist++ : firstMist-1-solids++;
        Object *o = &objects[slot];
        memcpy(o, data, BsInstanceFloats*sizeof(float));
        // The lens payload has been consumed. These same slots can name
        // textures or material properties on geometry and light records.
        if (kind == BS_DRAW_LENS) o->cone=o->lamp=(simd_float4){0};
        o->label=(simd_uint4){(uint32_t)k,bs_material_id(data),0,0};
        if (!bs_maps_material(o,err,cap)) { bs_maps_discard(); return false; }
        char why[256];
        if (!bs_material_validate(o, why, sizeof(why))) {
            bs_maps_discard();
            if (err && cap) snprintf(err, cap, "invalid Scene3D material, image or beam (object %zu: %s)", (size_t)k, why);
            return false;
        }
        float idf = data[BS_DRAW_MESH_SLOT];
        if (idf < 0 || idf >= meshCount || floorf(idf) != idf) {
            bs_maps_discard();
            return error(err, cap, "invalid Scene3D mesh id");
        }
        uint32_t mesh = (uint32_t)idf;
        memcpy(&o->span, s+mesh*4, sizeof(o->span));
        if (o->finish.w==BS_DRAW_INSTANCE && o->closeX.w==4 && (o->span.y&BsPaint)) {
            bs_maps_discard();
            return error(err,cap,"Scene3D burning foliage requires unpainted blades");
        }
        simd_float3x3 basis = { .columns = {o->x.xyz, o->y.xyz, o->z.xyz} };
        if (fabsf(simd_determinant(basis)) < 1e-12f) {
            bs_maps_discard();
            return error(err, cap, "singular Scene3D transform");
        }
        simd_float3x3 n = simd_transpose(simd_inverse(basis));
        float area = simd_length(simd_cross(o->x.xyz, o->y.xyz));
        if (kind == BS_DRAW_STAR) area *= (float)M_PI; // projected area of the sphere
        float power = lamp ? sqrtf(area * fmaxf(0, simd_reduce_max(o->emit.xyz))) : 0;
        if (stellar && lamp && kind != BS_DRAW_DIRECTIONAL) {
            simd_float3 target = simd_make_float3(p[BS_CAM_TARGET_X], p[BS_CAM_TARGET_Y], p[BS_CAM_TARGET_Z]);
            power /= fmaxf(sqrtf(area), simd_distance(o->origin.xyz, target));
        }
        if (lamp && kind == BS_DRAW_SPOT) {
            float omega = 2.f * (1.f - o->cone.y); // cone solid angle / pi
            if ((o->cone.z > 0.f || o->cone.w > 0.f) && o->cone.y > 0.f) {
                float r = sqrtf(fmaxf(0.f, 1.f - o->cone.y * o->cone.y)) / o->cone.y;
                float dx = o->cone.z > 0.f ? fminf(o->cone.z, r) : r;
                float dy = o->cone.w > 0.f ? fminf(o->cone.w, r) : r;
                float rect = (4.f / (float)M_PI) * atanf((dx * dy) / sqrtf(1.f + dx * dx + dy * dy));
                omega = fminf(omega, rect);
            }
            power *= sqrtf(fmaxf(.0001f, omega));
        }
        if (lamp && (kind == BS_DRAW_DIFFUSER || kind == BS_DRAW_SILK))
            power *= 0.5f; // mean of cos^2(pi*u)*cos^2(pi*v) over [-0.5,0.5]^2 is 1/4
        total += power;
        o->nx = simd_make_float4(n.columns[0], area);
        o->ny = simd_make_float4(n.columns[1], power);
        o->nz = simd_make_float4(n.columns[2], 0);
        // Bit 0 is primary visibility; bit 1, direct shadow visibility.
        // A bounce card participates only in indirect transport.
        bool flagged = kind == BS_DRAW_STUDIO_LIGHT || (kind == BS_DRAW_SPOT && o->lamp.w > 0) || kind == BS_DRAW_SILK;
        bool field = bs_trace_is_field(kind, o->lamp.w);
        // Low three bits carry eye, shadow and common bounce paths.
        // Five additional bits link scrims to their own reflection sets.
        uint32_t link = (uint32_t)o->closeY.w;
        uint32_t mask = kind == BS_DRAW_BOUNCE_CARD ? 4u<<link : field ? 0 : (flagged ? 0xfe : 0xff);
        if (kind == BS_DRAW_INSTANCE && !((uint32_t)o->origin.w & 1u)) mask &= ~1u;
        bool panelLight = kind == BS_DRAW_SOFTBOX || kind == BS_DRAW_STUDIO_LIGHT ||
                          kind == BS_DRAW_DIFFUSER || kind == BS_DRAW_SILK;
        if (panelLight && o->cone.y > 0.f) mask &= ~2u;
        if (!moving) {
            MTLAccelerationStructureInstanceDescriptor *descs = frame->descriptors.contents;
            MTLAccelerationStructureInstanceDescriptor *d = &descs[slot];
            *d = (MTLAccelerationStructureInstanceDescriptor){0};
            for (int col=0;col<4;++col)
                memcpy(&d->transformationMatrix.columns[col],data+col*4,3*sizeof(float));
            d->mask = mask;
            d->options = MTLAccelerationStructureInstanceOptionOpaque;
            d->accelerationStructureIndex = map[mesh];
        } else {
            simd_float3x3 end = { .columns = {o->closeX.xyz,o->closeY.xyz,o->closeZ.xyz} };
            bool isSrt = o->closeOrigin.w == BS_MOTION_SRT;
            simd_float3 s0 = 0, s1 = 0; simd_float4 q0 = 0, q1 = 0; float g0 = 1, g1 = 1;
            if (isSrt) {
                if (!bs_srt_decompose(basis, &s0, &q0, &g0) || !bs_srt_decompose(end, &s1, &q1, &g1) || g0 != g1) {
                    bs_maps_discard();
                    return error(err,cap,"Scene3D moving_instance_trs requires orthogonal (shear-free) transforms with matching handedness");
                }
            } else if (!motion_basis_invertible(basis, end)) {
                bs_maps_discard();
                return error(err,cap,"singular Scene3D motion transform");
            }
            uint32_t nkeys = isSrt ? BS_MOTION_SRT_KEYS : 2u;
            uint32_t keyStart = (uint32_t)nextKey;
            nextKey += nkeys;
            MTLAccelerationStructureMotionInstanceDescriptor *descs = frame->descriptors.contents;
            descs[slot] = (MTLAccelerationStructureMotionInstanceDescriptor){
                .options = MTLAccelerationStructureInstanceOptionOpaque, .mask = mask,
                .accelerationStructureIndex = map[mesh], .motionTransformsStartIndex = keyStart,
                .motionTransformsCount = nkeys, .motionStartTime = 0, .motionEndTime = 1,
            };
            MTLPackedFloat4x3 *keys = frame->transforms.contents;
            if (isSrt) {
                for (uint32_t key=0;key<nkeys;++key) {
                    float t = (float)key / (float)(nkeys - 1u);
                    simd_float3x3 km = bs_srt_eval(q0, q1, s0, s1, t);
                    simd_float3 ko = simd_mix(o->origin.xyz, o->closeOrigin.xyz, t);
                    for (int col=0;col<3;++col)
                        memcpy(&keys[keyStart+key].columns[col],&km.columns[col],3*sizeof(float));
                    memcpy(&keys[keyStart+key].columns[3],&ko,3*sizeof(float));
                }
            } else {
                for (int key=0;key<2;++key)
                    for (int col=0;col<4;++col)
                    memcpy(&keys[keyStart+(uint32_t)key].columns[col],data+key*BsCloseOffset+col*4,3*sizeof(float));
            }
        }
    }
    if (!bs_maps_flush(err, cap)) return false;
    const BsMeshMeta *metas = meshMeta.bytes;
    const NSUInteger metaCount = meshMeta.length / sizeof(BsMeshMeta);
    frame->hasTies = bs_trace_has_ties(metas, metaCount, objects, count);
    if (p[BS_CAM_PHOTONS] > 0) {
        bs_photon_bounds(metas, metaCount, objects, count, moving,
                         &frame->causticCaster, &frame->sceneMin, &frame->sceneMax);
    } else {
        frame->causticCaster = (simd_float4){0};
        frame->sceneMin = frame->sceneMax = (simd_float3){0};
    }
    // Conservative check for the glass mirror-NEE analytic panel pre-test:
    // every visible non-star emitter must be one of <= 8 static unit-square
    // XY panels, with no screen cards or unregistered emissive meshes.
    bool planarLights = !moving && lights <= 8 && metas != NULL;
    for (NSUInteger k = 0; planarLights && k < lights; ++k) {
        const Object *o = &objects[k];
        if (o->finish.w == BS_DRAW_STAR || bs_trace_is_field(o->finish.w, o->lamp.w)) continue;
        uint32_t mi = (uint32_t)o->finish.z;
        if (mi >= metaCount) { planarLights = false; break; }
        const BsMeshMeta *mm = &metas[mi];
        if (mm->bmin.x < -0.5001f || mm->bmax.x > 0.5001f ||
            mm->bmin.y < -0.5001f || mm->bmax.y > 0.5001f ||
            mm->bmin.z < -1e-4f   || mm->bmax.z > 1e-4f) {
            planarLights = false;
        }
    }
    for (NSUInteger k = lights; planarLights && k < count; ++k) {
        const Object *o = &objects[k];
        if (bs_trace_is_field(o->finish.w, o->lamp.w)) continue;
        bool screen = o->finish.w == BS_DRAW_BOUNCE_CARD &&
                      o->base.x == 0.f && o->base.y == 0.f && o->base.z == 0.f;
        bool emissive = o->medium.w <= 1.f && o->pbr.y == 0.f && simd_reduce_max(o->emit.xyz) > 0.f;
        if (screen || emissive) planarLights = false;
    }
    frame->planarLightsOnly = planarLights;
    // Keep a single small directional sun from being starved by intense local or large distant emitters (unbiased: MIS uses ny.w).
    if (!p[BS_CAM_PROBE_ITERS] && !stellar && lights > 1 && total > 0) {
        NSUInteger sun = lights, nDir = 0;
        bool hasDir = false;
        for (NSUInteger k = 0; k < lights; ++k) {
            if (objects[k].finish.w == BS_DRAW_DIRECTIONAL && objects[k].ny.w > 0) {
                hasDir = true;
                if (objects[k].cone.x > 0.9995f) { sun = k; ++nDir; }
            }
        }
        if (hasDir) {
            simd_float3 target = simd_make_float3(p[BS_CAM_TARGET_X], p[BS_CAM_TARGET_Y], p[BS_CAM_TARGET_Z]);
            double scaled = 0;
            for (NSUInteger k = 0; k < lights; ++k) {
                if (objects[k].finish.w != BS_DRAW_DIRECTIONAL) {
                    float dist = fmaxf(1e-6f, fmaxf(sqrtf(objects[k].nx.w), simd_distance(objects[k].origin.xyz, target)));
                    objects[k].ny.w /= dist;
                }
                scaled += objects[k].ny.w;
            }
            total = (float)scaled;
        }
        if (nDir == 1 && total > 0) {
            float rest = total - objects[sun].ny.w, floorW = rest * (0.35f / 0.65f);
            if (rest > 0 && objects[sun].ny.w < floorW) { total = rest + floorW; objects[sun].ny.w = floorW; }
        }
    }
    float cdf = 0;
    for (NSUInteger k = 0; k < lights && total > 0; ++k) {
        objects[k].ny.w /= total;
        cdf += objects[k].ny.w;
        objects[k].nz.w = k+1 == lights ? 1 : cdf;
    }
    memcpy(frame->camera, p, sizeof(frame->camera));
    frame->denoisePhi=simd_make_float2(p[BS_CAM_PHI_N],p[BS_CAM_PHI_Z]);
    frame->camera[BS_CAM_GPU_SHIFT_X]=shift.x;
    frame->camera[BS_CAM_GPU_SHIFT_Y]=shift.y;
    frame->camera[BS_CAM_GPU_LIGHT_COUNT] = total > 0 ? (float)lights : 0;
    frame->camera[BS_CAM_GPU_SUN_INDEX] = 0;
    frame->coverageFilter = p[BS_CAM_HISTORY_COUNT] ? 0 : fminf(1.f,fmaxf(0.f,p[BS_CAM_IN_COVERAGE_FILTER]));
    // In fixed-budget spatial exposures, temporal.z holds the occulter's AA envelope.
    if (!p[BS_CAM_HISTORY_COUNT]) {
        bool orbit = stellar && count == lights+1 && objects[lights].finish.w == BS_DRAW_REGOLITH &&
                     objects[lights].medium.w<=1 &&
                     total > 0 && !p[BS_CAM_OPAQUE_SPP] && !p[BS_CAM_ADAPTIVE_ERROR] && !p[BS_CAM_DENOISE_PASSES] &&
                     p[BS_CAM_BOUNCES] == 1 && !p[BS_CAM_AIR_SIGMA_S] && !p[BS_CAM_AIR_SIGMA_A] &&
                     !p[BS_CAM_PHOTONS] && !p[BS_CAM_FIREFLY_LIMIT];
        frame->camera[BS_CAM_GPU_OCCULTER_AA] = orbit ? objects[lights].cone.x : 0;
    }
    // A dim secondary disk (e.g. earthshine) needs a separate visibility
    // sample rather than a rare lottery ticket against the photosphere.
    if (p[BS_CAM_PROBE_ITERS] || stellar) for (NSUInteger j=0;j<lights;++j) {
        if (objects[j].finish.w == BS_DRAW_DIRECTIONAL && objects[j].ny.w > 0) {
            frame->camera[BS_CAM_GPU_SUN_INDEX] = (float)(j+1);
            break;
        }
    }
    frame->count = count;
    if (!bs_trace_dome(frame,dome,err,cap)) return false;
    frame->studioMIS=bs_trace_studio(frame,vertices.contents,indices.contents,total);
    // Only static panel scenes reuse the temporal/stellar refinement slot for edge_spp.
    if (frame->studioMIS) frame->camera[BS_CAM_EDGE_BUDGET]=p[BS_CAM_IN_EDGE_SPP];
    // CDF is conditional on choosing a finite source. MIS needs the joint PDF.
    for (NSUInteger j=0;j<lights;++j)
        objects[j].ny.w *= 1-frame->camera[BS_CAM_HDRI_PROB];
    if (!bs_trace_light_tree_prepare(frame,(uint32_t)lights,total>0,err,cap)) return false;
    return true;
}
#pragma GCC visibility pop
