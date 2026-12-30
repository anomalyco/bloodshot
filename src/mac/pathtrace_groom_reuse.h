// Included once from pathtrace_groom_mac.m.
// Completion-tracked single-entry caches for Groom3D GPU resources:
//   1. Static grooms: VB/IB and compacted single-pose BLASes across frames.
//   2. Moving grooms: VB/IB, scratch, and 2-keyframe motion BLAS (which exceed
//      pathtrace_blas_pool.h's 64/128 MiB caps). By default every frame performs
//      a full rebuild into the reused buffers so rendering stays bit-exact and
//      strictly history-independent (t_ns -> Frame, matching pathtrace_dyn.h;
//      Groom3D has no immutable rest-pose baseAccel). Setting
//      BLOODSHOT_GROOM_REFIT=1 opts into bounded in-place BLAS refit across
//      consecutive frames sharing guide topology and modest root/tip
//      displacement (also disabled when BLOODSHOT_NO_BLAS_CACHE=1).
#pragma once
#import <CommonCrypto/CommonDigest.h>

// Cap moving-groom tail capacity promoted into the single-entry static cache on
// a grow hit so a one-off huge moving groom does not stay pinned indefinitely.
static const NSUInteger kGroomMaxCachedTailBytes = 64u << 20;
// Skip refit on tiny grooms whose full rebuild is sub-millisecond.
static const NSUInteger kGroomRefitMinIndices = 4096u * 3u;
// Periodic full rebuild and displacement guard keep BVH traversal quality tight.
static const uint32_t kGroomMaxRefits = 12u;
static const float kGroomMaxDispRatio = 0.75f;

typedef struct {
    uint64_t token, groomGen, prefixGen, pendingPrefixGen;
    bool ready;
    id<MTLDevice> dev;
    __weak id<MTLBuffer> srcVb, srcIb;
    __weak NSArray<BsAccel> *baseMeshes;
    __weak id<MTLCommandBuffer> buildCb, prefixCb;
    NSUInteger keepV, keepI, staticV, staticI;
    NSData *key;
    id<MTLBuffer> vertices, indices;
    NSArray<BsAccel> *staticAccels, *liveMeshes;
} GroomCache;

typedef struct {
    id<MTLBuffer> vertices, indices;
    NSArray<BsAccel> *staticAccels, *liveMeshes;
} GroomDrop;

typedef struct {
    uint64_t token, prefixGen;
    NSUInteger keepV, keepI, staticV, staticI;
    id<MTLBuffer> vertices, indices;
    NSArray<BsAccel> *staticAccels, *liveMeshes;
} GroomHit;

typedef struct {
    simd_float3 r0, t0, r1, t1; // open/close root and tip centers
} GroomGuideEnds;

typedef struct {
    uint64_t token;
    bool used, ready, canRefit, hasEnds;
    uint32_t refits;
    id<MTLDevice> dev;
    __weak id<MTLCommandBuffer> ownerCb;
    NSUInteger totalV, totalI;
    NSUInteger guides, strands, vertices, indices;
    MTLAccelerationStructureUsage usage;
    uint8_t topoDigest[CC_SHA256_DIGEST_LENGTH];
    float refLen, refDiag;
    NSData *refEnds;
    id<MTLBuffer> vb, ib, scratch;
    BsAccel accel;
} GroomMotionSlot;

typedef struct {
    id<MTLBuffer> vb, ib, scratch;
    BsAccel accel;
    NSData *refEnds;
} GroomMotionDrop;

static pthread_mutex_t g_groom_mu = PTHREAD_MUTEX_INITIALIZER;
static GroomCache g_groom_cache;
static GroomMotionSlot g_groom_mot;
static uint64_t g_groom_token_seq = 0, g_groom_mot_seq = 0;
static uint64_t g_groom_static_builds = 0, g_groom_cache_hits = 0;
static uint64_t g_groom_motion_builds = 0, g_groom_motion_refits = 0;

static void groom_cache_clear_locked(GroomDrop *drop) {
    if (drop) {
        drop->vertices = g_groom_cache.vertices;
        drop->indices = g_groom_cache.indices;
        drop->staticAccels = g_groom_cache.staticAccels;
        drop->liveMeshes = g_groom_cache.liveMeshes;
    }
    g_groom_cache = (GroomCache){0};
}

static void groom_motion_clear_locked(GroomMotionDrop *drop) {
    if (drop) {
        drop->vb = g_groom_mot.vb;
        drop->ib = g_groom_mot.ib;
        drop->scratch = g_groom_mot.scratch;
        drop->accel = g_groom_mot.accel;
        drop->refEnds = g_groom_mot.refEnds;
    }
    g_groom_mot = (GroomMotionSlot){0};
}

static void groom_motion_forget(void) {
    GroomMotionDrop drop = {0};
    pthread_mutex_lock(&g_groom_mu);
    if (g_groom_mot.used) groom_motion_clear_locked(&drop);
    pthread_mutex_unlock(&g_groom_mu);
    drop = (GroomMotionDrop){0};
}

void bs_groom_forget_static(void) {
    GroomDrop drop = {0};
    pthread_mutex_lock(&g_groom_mu);
    groom_cache_clear_locked(&drop);
    pthread_mutex_unlock(&g_groom_mu);
    drop = (GroomDrop){0};
}

void bs_groom_forget(void) {
    bs_groom_forget_static();
    groom_motion_forget();
}

void bs_groom_stats(uint64_t *staticBuilds, uint64_t *cacheHits, uint64_t *motionBuilds) {
    pthread_mutex_lock(&g_groom_mu);
    if (staticBuilds) *staticBuilds = g_groom_static_builds;
    if (cacheHits) *cacheHits = g_groom_cache_hits;
    if (motionBuilds) *motionBuilds = g_groom_motion_builds;
    pthread_mutex_unlock(&g_groom_mu);
}

void bs_groom_motion_stats(uint64_t *refits, uint64_t *slotBytes) {
    pthread_mutex_lock(&g_groom_mu);
    if (refits) *refits = g_groom_motion_refits;
    if (slotBytes) {
        *slotBytes = g_groom_mot.used
            ? (uint64_t)(g_groom_mot.vb.length + g_groom_mot.ib.length +
                         g_groom_mot.scratch.length + g_groom_mot.accel.size)
            : 0u;
    }
    pthread_mutex_unlock(&g_groom_mu);
}

static inline bool groom_cache_disabled(void) {
    const char *v = getenv("BLOODSHOT_NO_BLAS_CACHE");
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

static inline bool groom_refit_enabled(void) {
    if (groom_cache_disabled()) return false;
    const char *v = getenv("BLOODSHOT_GROOM_REFIT");
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

static bool groom_alloc_buffers(id<MTLDevice> dev, NSUInteger nv, NSUInteger ni,
                                id<MTLBuffer> __strong *outV, id<MTLBuffer> __strong *outI,
                                char *err, size_t cap) {
    if (nv > UINT32_MAX || ni > UINT32_MAX ||
        nv * 32 > dev.maxBufferLength || ni * 4 > dev.maxBufferLength) {
        bs_err_set(err, cap, "Scene3D active groom exceeds device buffers");
        return false;
    }
    id<MTLBuffer> v = [dev newBufferWithLength:nv * 32 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ix = [dev newBufferWithLength:ni * 4 options:MTLResourceStorageModePrivate];
    if (!v || !ix) { bs_err_set(err, cap, "Scene3D groom allocation failed"); return false; }
    *outV = v; *outI = ix;
    return true;
}

static bool groom_cache_lookup(id<MTLCommandBuffer> cb, uint64_t groomGen, id<MTLBuffer> vb,
                               id<MTLBuffer> ib, NSArray<BsAccel> *meshes, NSData *key,
                               GroomHit *out) {
    GroomDrop drop = {0};
    bool hit = false;
    pthread_mutex_lock(&g_groom_mu);
    if (g_groom_cache.token != 0 && g_groom_cache.dev == cb.device &&
        g_groom_cache.groomGen == groomGen && g_groom_cache.srcVb == vb &&
        g_groom_cache.srcIb == ib && [g_groom_cache.key isEqualToData:key]) {
        bool usable = g_groom_cache.ready;
        if (!usable) {
            id<MTLCommandBuffer> owner = g_groom_cache.buildCb;
            if (!owner) {
                groom_cache_clear_locked(&drop);
            } else if (owner == cb) {
                usable = true;
            } else {
                MTLCommandBufferStatus st = owner.status;
                if (st == MTLCommandBufferStatusCompleted && owner.error == nil) {
                    g_groom_cache.ready = true;
                    g_groom_cache.buildCb = nil;
                    usable = true;
                } else if (st == MTLCommandBufferStatusError || st == MTLCommandBufferStatusCompleted) {
                    groom_cache_clear_locked(&drop);
                }
            }
        }
        if (usable) {
            uint64_t pgen = g_groom_cache.prefixGen;
            id<MTLCommandBuffer> pcb = g_groom_cache.prefixCb;
            if (pcb == cb) {
                pgen = g_groom_cache.pendingPrefixGen;
            } else if (pcb) {
                MTLCommandBufferStatus st = pcb.status;
                if (st == MTLCommandBufferStatusCompleted && pcb.error == nil) {
                    g_groom_cache.prefixGen = pgen = g_groom_cache.pendingPrefixGen;
                    g_groom_cache.pendingPrefixGen = 0;
                    g_groom_cache.prefixCb = nil;
                } else if (st == MTLCommandBufferStatusError || st == MTLCommandBufferStatusCompleted) {
                    g_groom_cache.pendingPrefixGen = 0;
                    g_groom_cache.prefixCb = nil;
                }
            }
            *out = (GroomHit){
                .token = g_groom_cache.token, .prefixGen = pgen,
                .keepV = g_groom_cache.keepV, .keepI = g_groom_cache.keepI,
                .staticV = g_groom_cache.staticV, .staticI = g_groom_cache.staticI,
                .vertices = g_groom_cache.vertices, .indices = g_groom_cache.indices,
                .staticAccels = g_groom_cache.staticAccels,
                .liveMeshes = (g_groom_cache.baseMeshes == meshes) ? g_groom_cache.liveMeshes : nil,
            };
            hit = true;
        }
    }
    pthread_mutex_unlock(&g_groom_mu);
    drop = (GroomDrop){0};
    return hit;
}

static void groom_cache_mark_prefix(uint64_t token, id<MTLCommandBuffer> cb, uint64_t bankGen) {
    pthread_mutex_lock(&g_groom_mu);
    if (g_groom_cache.token == token) {
        g_groom_cache.prefixGen = 0;
        g_groom_cache.pendingPrefixGen = bankGen;
        g_groom_cache.prefixCb = cb;
    }
    pthread_mutex_unlock(&g_groom_mu);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        const bool ok = done.status == MTLCommandBufferStatusCompleted && done.error == nil;
        pthread_mutex_lock(&g_groom_mu);
        if (g_groom_cache.token == token && g_groom_cache.prefixCb == done) {
            g_groom_cache.prefixGen = ok ? bankGen : 0;
            g_groom_cache.pendingPrefixGen = 0;
            g_groom_cache.prefixCb = nil;
        }
        pthread_mutex_unlock(&g_groom_mu);
    }];
}

static void groom_cache_update_live(uint64_t token, NSArray<BsAccel> *meshes,
                                    NSArray<BsAccel> *liveMeshes) {
    NSArray<BsAccel> *oldLive __attribute__((objc_precise_lifetime)) = nil;
    pthread_mutex_lock(&g_groom_mu);
    if (g_groom_cache.token == token) {
        oldLive = g_groom_cache.liveMeshes;
        g_groom_cache.baseMeshes = meshes;
        g_groom_cache.liveMeshes = liveMeshes;
    }
    pthread_mutex_unlock(&g_groom_mu);
    (void)oldLive;
}

static uint64_t groom_cache_store(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
                                  uint64_t groomGen, uint64_t bankGen,
                                  id<MTLBuffer> vb, id<MTLBuffer> ib, NSArray<BsAccel> *meshes,
                                  NSUInteger keepV, NSUInteger keepI,
                                  NSUInteger staticV, NSUInteger staticI, NSData *key,
                                  id<MTLBuffer> vertices, id<MTLBuffer> indices,
                                  NSArray<BsAccel> *staticAccels, NSArray<BsAccel> *liveMeshes) {
    GroomDrop drop = {0};
    const bool ready = (cb == nil);
    pthread_mutex_lock(&g_groom_mu);
    groom_cache_clear_locked(&drop);
    const uint64_t token = ++g_groom_token_seq;
    g_groom_cache = (GroomCache){
        .token = token, .groomGen = groomGen,
        .prefixGen = ready ? bankGen : 0, .pendingPrefixGen = ready ? 0 : bankGen,
        .ready = ready, .dev = dev, .srcVb = vb, .srcIb = ib, .baseMeshes = meshes,
        .buildCb = cb, .prefixCb = cb,
        .keepV = keepV, .keepI = keepI, .staticV = staticV, .staticI = staticI,
        .key = [key copy], .vertices = vertices, .indices = indices,
        .staticAccels = staticAccels, .liveMeshes = liveMeshes,
    };
    pthread_mutex_unlock(&g_groom_mu);
    drop = (GroomDrop){0};
    if (cb) {
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            const bool ok = done.status == MTLCommandBufferStatusCompleted && done.error == nil;
            GroomDrop d = {0};
            pthread_mutex_lock(&g_groom_mu);
            if (g_groom_cache.token == token) {
                if (ok) {
                    g_groom_cache.ready = true;
                    g_groom_cache.buildCb = nil;
                    if (g_groom_cache.prefixCb == done) {
                        g_groom_cache.prefixGen = bankGen;
                        g_groom_cache.pendingPrefixGen = 0;
                        g_groom_cache.prefixCb = nil;
                    }
                } else {
                    groom_cache_clear_locked(&d);
                }
            }
            pthread_mutex_unlock(&g_groom_mu);
            d = (GroomDrop){0};
        }];
    }
    return token;
}

// Resolve completion state of g_groom_mot under g_groom_mu. Returns true only
// when the slot is idle and safe to overwrite on `cur`.
static bool groom_motion_poll_locked(id<MTLCommandBuffer> cur, GroomMotionDrop *drop) {
    if (!g_groom_mot.used || g_groom_mot.ready) return true;
    id<MTLCommandBuffer> owner = g_groom_mot.ownerCb;
    if (!owner) {
        // Owner vanished before reporting completion (e.g. uncommitted CB).
        groom_motion_clear_locked(drop);
        return true;
    }
    if (owner == cur) return false;
    const MTLCommandBufferStatus st = owner.status;
    if (st == MTLCommandBufferStatusCompleted) {
        if (owner.error != nil) g_groom_mot.canRefit = false;
        g_groom_mot.ready = true;
        g_groom_mot.ownerCb = nil;
        return true;
    }
    if (st == MTLCommandBufferStatusError) {
        g_groom_mot.canRefit = false;
        g_groom_mot.ready = true;
        g_groom_mot.ownerCb = nil;
        return true;
    }
    return false;
}

static bool groom_motion_topo(const float *tape, const uint32_t *seeds, simd_uint4 span,
                              GroomSize s, uint8_t digest[CC_SHA256_DIGEST_LENGTH],
                              NSMutableData *endsOut, float *outMeanLen, float *outDiag) {
    const float *base = tape + 8ul * span.x;
    CC_SHA256_CTX ctx;
    if (!CC_SHA256_Init(&ctx)) return false;
    const uint64_t hdr[4] = { (uint64_t)span.w, (uint64_t)s.strands, (uint64_t)s.vertices, (uint64_t)s.indices };
    if (!CC_SHA256_Update(&ctx, hdr, (CC_LONG)sizeof(hdr))) return false;
    // Hash the 64-byte soft-stop header plus every guide's header and seed so
    // any topology, radius, styling, or seed change triggers a clean rebuild.
    if (!CC_SHA256_Update(&ctx, base, 16u * sizeof(float))) return false;
    GroomGuideEnds *ends = endsOut.mutableBytes;
    simd_float3 lo = simd_make_float3(INFINITY), hi = simd_make_float3(-INFINITY);
    double lenSum = 0.0;
    const float *p = base + 16;
    for (NSUInteger k = 0; k < span.w; ++k) {
        const NSUInteger n = (NSUInteger)p[0];
        if (!CC_SHA256_Update(&ctx, p, 8u * sizeof(float))) return false;
        const uint32_t seed = seeds[span.z + k];
        if (!CC_SHA256_Update(&ctx, &seed, (CC_LONG)sizeof(seed))) return false;
        const float *k0 = p + 8;
        const float *k1 = p + 8 + 20 * (n - 1);
        const simd_float3 r0 = simd_make_float3(k0[0], k0[1], k0[2]);
        const simd_float3 r1 = simd_make_float3(k0[10], k0[11], k0[12]);
        const simd_float3 t0 = simd_make_float3(k1[0], k1[1], k1[2]);
        const simd_float3 t1 = simd_make_float3(k1[10], k1[11], k1[12]);
        ends[k] = (GroomGuideEnds){ r0, t0, r1, t1 };
        lo = simd_min(lo, simd_min(simd_min(r0, t0), simd_min(r1, t1)));
        hi = simd_max(hi, simd_max(simd_max(r0, t0), simd_max(r1, t1)));
        lenSum += 0.5 * (double)(simd_length(t0 - r0) + simd_length(t1 - r1));
        p += stride(n);
    }
    if (!CC_SHA256_Final(digest, &ctx)) return false;
    *outMeanLen = span.w ? (float)(lenSum / (double)span.w) : 0.f;
    *outDiag = simd_length(hi - lo);
    return true;
}

static bool groom_motion_disp_ok(const GroomGuideEnds *ref, const GroomGuideEnds *cur,
                                 NSUInteger guides, float refLen, float refDiag, float curDiag,
                                 float *outRatio) {
    if (!ref || !cur || !guides || !isfinite(refDiag) || !isfinite(curDiag) || refDiag <= 1e-6f)
        return false;
    if (curDiag < refDiag * 0.25f || curDiag > refDiag * 4.0f) return false;
    float maxD2 = 0.f;
    for (NSUInteger k = 0; k < guides; ++k) {
        maxD2 = fmaxf(maxD2, simd_length_squared(cur[k].r0 - ref[k].r0));
        maxD2 = fmaxf(maxD2, simd_length_squared(cur[k].t0 - ref[k].t0));
        maxD2 = fmaxf(maxD2, simd_length_squared(cur[k].r1 - ref[k].r1));
        maxD2 = fmaxf(maxD2, simd_length_squared(cur[k].t1 - ref[k].t1));
    }
    const float scale = fmaxf(refLen, refDiag * 0.02f);
    const float ratio = sqrtf(maxD2) / fmaxf(scale, 1e-6f);
    if (outRatio) *outRatio = ratio;
    return isfinite(ratio) && ratio <= kGroomMaxDispRatio;
}

// Acquire (or evict-then-allocate) VB/IB for a moving-only groom exposure.
// Mismatched buffers are released before allocating so peak RAM never doubles.
static bool groom_motion_acquire_vb(id<MTLCommandBuffer> cb, NSUInteger totalV, NSUInteger totalI,
                                    id<MTLBuffer> __strong *outV, id<MTLBuffer> __strong *outI,
                                    char *err, size_t cap) {
    id<MTLDevice> dev = cb.device;
    GroomMotionDrop drop = {0};
    id<MTLBuffer> v = nil, ix = nil;
    pthread_mutex_lock(&g_groom_mu);
    if (groom_motion_poll_locked(cb, &drop) && g_groom_mot.used) {
        if (g_groom_mot.dev == dev && g_groom_mot.totalV == totalV &&
            g_groom_mot.totalI == totalI && g_groom_mot.vb && g_groom_mot.ib) {
            v = g_groom_mot.vb;
            ix = g_groom_mot.ib;
        } else if (g_groom_mot.dev != dev) {
            groom_motion_clear_locked(&drop);
        } else {
            drop.vb = g_groom_mot.vb;
            drop.ib = g_groom_mot.ib;
            g_groom_mot.vb = nil;
            g_groom_mot.ib = nil;
            g_groom_mot.totalV = 0;
            g_groom_mot.totalI = 0;
        }
    }
    pthread_mutex_unlock(&g_groom_mu);
    drop = (GroomMotionDrop){0};
    if (v && ix) { *outV = v; *outI = ix; return true; }
    return groom_alloc_buffers(dev, totalV, totalI, outV, outI, err, cap);
}

static BsAccel groom_motion_build_one(id<MTLCommandBuffer> cb, const float *tape, const uint32_t *seeds,
                                      id<MTLBuffer> vertices, id<MTLBuffer> indices,
                                      NSUInteger totalV, NSUInteger totalI, bool keepVbIb,
                                      NSUInteger first, NSUInteger base, NSUInteger prefixBytes,
                                      simd_uint4 span, GroomSize s, char *err, size_t cap) {
    id<MTLDevice> dev = cb.device;
    const bool wantRefit = groom_refit_enabled() && s.indices >= kGroomRefitMinIndices;
    const MTLAccelerationStructureUsage usage = MTLAccelerationStructureUsagePreferFastBuild |
        (wantRefit ? MTLAccelerationStructureUsageRefit : MTLAccelerationStructureUsageNone);
    uint8_t digest[CC_SHA256_DIGEST_LENGTH] = {0};
    NSMutableData *ends = wantRefit ? [NSMutableData dataWithLength:span.w * sizeof(GroomGuideEnds)] : nil;
    float meanLen = 0.f, diag = 0.f;
    const bool haveTopo = wantRefit && ends &&
        groom_motion_topo(tape, seeds, span, s, digest, ends, &meanLen, &diag);

    BsAccel dst = nil, srcRefit = nil;
    id<MTLBuffer> scratch = nil;
    bool canClaim = true;
    uint32_t prevRefits = 0;
    float dispRatio = -1.f;
    GroomMotionDrop drop = {0};
    pthread_mutex_lock(&g_groom_mu);
    if (!groom_motion_poll_locked(cb, &drop)) {
        canClaim = false;
    } else if (g_groom_mot.used) {
        const bool sameShape = g_groom_mot.dev == dev &&
            g_groom_mot.guides == span.w && g_groom_mot.strands == s.strands &&
            g_groom_mot.vertices == s.vertices && g_groom_mot.indices == s.indices &&
            g_groom_mot.usage == usage;
        if (sameShape) {
            dst = g_groom_mot.accel;
            scratch = g_groom_mot.scratch;
            prevRefits = g_groom_mot.refits;
            if (haveTopo && g_groom_mot.canRefit && g_groom_mot.hasEnds && dst &&
                prevRefits < kGroomMaxRefits &&
                memcmp(g_groom_mot.topoDigest, digest, sizeof(digest)) == 0 &&
                groom_motion_disp_ok(g_groom_mot.refEnds.bytes, ends.bytes, span.w,
                                     g_groom_mot.refLen, g_groom_mot.refDiag, diag, &dispRatio)) {
                srcRefit = dst;
            }
        } else {
            drop.accel = g_groom_mot.accel;
            drop.scratch = g_groom_mot.scratch;
            drop.refEnds = g_groom_mot.refEnds;
            g_groom_mot.accel = nil;
            g_groom_mot.scratch = nil;
            g_groom_mot.refEnds = nil;
            g_groom_mot.canRefit = false;
            g_groom_mot.hasEnds = false;
            g_groom_mot.refits = 0;
        }
    }
    pthread_mutex_unlock(&g_groom_mu);
    drop = (GroomMotionDrop){0};

    bool refitted = false;
    BsAccel out = bs_trace_blas_into_scratch(cb, vertices, first * 32, s.vertices,
                                             indices, base, s.indices, true, usage,
                                             srcRefit, &dst, canClaim ? &scratch : NULL,
                                             NULL, &refitted, err, cap);
    if (!out) {
        if (canClaim) groom_motion_forget();
        return nil;
    }
    if (canClaim) {
        uint64_t token = 0;
        pthread_mutex_lock(&g_groom_mu);
        token = ++g_groom_mot_seq;
        g_groom_mot.token = token;
        g_groom_mot.used = true;
        g_groom_mot.ready = false;
        g_groom_mot.dev = dev;
        g_groom_mot.ownerCb = cb;
        g_groom_mot.guides = span.w;
        g_groom_mot.strands = s.strands;
        g_groom_mot.vertices = s.vertices;
        g_groom_mot.indices = s.indices;
        g_groom_mot.usage = usage;
        g_groom_mot.accel = dst;
        g_groom_mot.scratch = scratch;
        if (keepVbIb) {
            g_groom_mot.vb = vertices;
            g_groom_mot.ib = indices;
            g_groom_mot.totalV = totalV;
            g_groom_mot.totalI = totalI;
        } else {
            drop.vb = g_groom_mot.vb;
            drop.ib = g_groom_mot.ib;
            g_groom_mot.vb = nil;
            g_groom_mot.ib = nil;
            g_groom_mot.totalV = 0;
            g_groom_mot.totalI = 0;
        }
        if (refitted) {
            g_groom_mot.refits = prevRefits + 1u;
            ++g_groom_motion_refits;
        } else {
            g_groom_mot.refits = 0;
            g_groom_mot.canRefit = haveTopo;
            g_groom_mot.hasEnds = haveTopo;
            if (haveTopo) {
                memcpy(g_groom_mot.topoDigest, digest, sizeof(digest));
                g_groom_mot.refLen = meanLen;
                g_groom_mot.refDiag = diag;
                g_groom_mot.refEnds = [ends copy];
            } else {
                g_groom_mot.refEnds = nil;
            }
        }
        pthread_mutex_unlock(&g_groom_mu);
        drop = (GroomMotionDrop){0};
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            const bool ok = done.status == MTLCommandBufferStatusCompleted && done.error == nil;
            pthread_mutex_lock(&g_groom_mu);
            if (g_groom_mot.used && g_groom_mot.token == token) {
                if (!ok) g_groom_mot.canRefit = false;
                g_groom_mot.ready = true;
                g_groom_mot.ownerCb = nil;
            }
            pthread_mutex_unlock(&g_groom_mu);
        }];
    }
    if (getenv("BLOODSHOT_GROOM_STATS"))
        fprintf(stderr, "groom: %lu guides, %lu hairs, %lu segments, %lu triangles, %lu VB+IB bytes "
                "(%lu prefix), %lu BLAS bytes (%s)\n", (unsigned long)span.w, s.strands,
                s.indices / 18, s.indices / 3, vertices.length + indices.length,
                (unsigned long)prefixBytes, out.size, refitted ? "motion-refit" : "motion");
    return out;
}