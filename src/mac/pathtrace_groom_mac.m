// Packed groom tapes are inert in the immutable bank. Expand just the
// instanced poses before the TLAS, preserving the static and foliage prefix.
// Static grooms (bit-identical open and close knots) expand to a single pose
// and reuse one completion-tracked VB/IB/BLAS cache across frames.
#import "pathtrace_internal.h"
#import "pathtrace_blas_compact.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma GCC visibility push(hidden)

static NSString *groom_source(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_groom.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// One guide header and two 10-float knots per row, padded to whole
// 32-byte records. Validate all dispatch sizes before committing a bank.
static NSUInteger stride(NSUInteger knots) { return 8+20*knots+4*(knots&1); }

bool bs_groom_check(const float *p,NSUInteger words,NSUInteger guides) {
    if (words<2 || !guides) return false;
    const float *end=p+8*words;
    const float *box=p;
    if (!(p[14]>=0 && p[14]<=1) || (p[15]!=0 && p[15]!=1) || !isfinite(p[3])) return false;
    if (p[3] && !(isfinite(p[8]) && p[8]>0 && isfinite(p[9]) && p[9]>0 && isfinite(p[10]) && p[10]>0 &&
                  isfinite(p[11]) && p[11]>=0 && !(p[11]>0 && !(p[7]<=p[5])))) return false;
    p+=16;
    for (NSUInteger k=0;k<guides;++k) {
        if (end-p<8 || !(p[0]>=2 && p[0]<=4096) || p[0]!=truncf(p[0]) ||
            !(p[1]>=1 && p[1]<=1048576) || p[1]!=truncf(p[1]) || !(p[2]>0 && isfinite(p[2]))) return false;
        // Require the broadest root to fit between both soft stops.
        if (box[3]) for (unsigned d=0;d<3;++d) {
            float hi=d==1 && box[11]>0 ? box[7] : box[d+4];
            if (!isfinite(box[d]) || !isfinite(hi) || !(hi-box[d]>=2*(box[8+d]+1.36f*p[2]))) return false;
        }
        NSUInteger n=(NSUInteger)p[0];
        if ((NSUInteger)(end-p)<stride(n)) return false;
        for (unsigned j=3;j<8;++j)
            if (!(p[j]>=0 && p[j]<=(j==7 ? .5f : 1.f))) return false;
        for (unsigned e=0;e<2;++e) {
            const float *v=p+8+10*e+3;
            float span=v[20*(n-1)]-v[0];
            if (!isfinite(v[0]) || !(span>0 && isfinite(span))) return false;
            for (NSUInteger j=1;j<n;++j)
                if (!isfinite(v[20*j]) || !(v[20*j]>=v[20*(j-1)])) return false;
        }
        p+=stride(n);
    }
    return p==end;
}

bool bs_groom_is_static(const float *p,NSUInteger words,NSUInteger guides) {
    if (!p || words<2 || !guides) return false;
    const float *end=p+8*words;
    p+=16;
    for (NSUInteger k=0;k<guides;++k) {
        if (end-p<8 || !(p[0]>=2 && p[0]<=4096) || p[0]!=truncf(p[0])) return false;
        NSUInteger n=(NSUInteger)p[0];
        if ((NSUInteger)(end-p)<stride(n)) return false;
        for (NSUInteger j=0;j<n;++j) {
            const float *open=p+8+20*j;
            if (memcmp(open,open+10,10*sizeof(float))!=0) return false;
        }
        p+=stride(n);
    }
    return p==end;
}

enum { ChildrenPerGroup = 32 };
typedef struct { NSUInteger strands,vertices,indices,groups; } GroomSize;
static GroomSize measure(const float *tape,simd_uint4 span) {
    const float *p=tape+8ul*span.x+16;
    GroomSize s={0};
    for (NSUInteger j=0;j<span.w;++j) {
        NSUInteger knots=(NSUInteger)p[0], hairs=(NSUInteger)p[1];
        s.strands+=hairs;
        s.groups+=(hairs+ChildrenPerGroup-1)/ChildrenPerGroup;
        s.vertices+=hairs*knots*4;
        s.indices+=hairs*(knots-1)*18;
        p+=stride(knots);
    }
    return s;
}

typedef struct { simd_uint4 span; uint32_t swatch, pad[3]; } GroomKeyItem;
typedef struct { uint32_t objIdx, swatch; bool isStatic; simd_uint4 span; GroomSize size; } GroomInst;

// Cap moving-groom tail capacity promoted into the single-entry static cache on
// a grow hit so a one-off huge moving groom does not stay pinned indefinitely.
static const NSUInteger kGroomMaxCachedTailBytes = 64u << 20;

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

static pthread_mutex_t g_groom_mu = PTHREAD_MUTEX_INITIALIZER;
static GroomCache g_groom_cache;
static uint64_t g_groom_token_seq = 0;
static uint64_t g_groom_static_builds = 0, g_groom_cache_hits = 0, g_groom_motion_builds = 0;

static void groom_cache_clear_locked(GroomDrop *drop) {
    if (drop) {
        drop->vertices = g_groom_cache.vertices;
        drop->indices = g_groom_cache.indices;
        drop->staticAccels = g_groom_cache.staticAccels;
        drop->liveMeshes = g_groom_cache.liveMeshes;
    }
    g_groom_cache = (GroomCache){0};
}

void bs_groom_forget(void) {
    GroomDrop drop = {0};
    pthread_mutex_lock(&g_groom_mu);
    groom_cache_clear_locked(&drop);
    pthread_mutex_unlock(&g_groom_mu);
    drop = (GroomDrop){0};
}

void bs_groom_stats(uint64_t *staticBuilds, uint64_t *cacheHits, uint64_t *motionBuilds) {
    pthread_mutex_lock(&g_groom_mu);
    if (staticBuilds) *staticBuilds = g_groom_static_builds;
    if (cacheHits) *cacheHits = g_groom_cache_hits;
    if (motionBuilds) *motionBuilds = g_groom_motion_builds;
    pthread_mutex_unlock(&g_groom_mu);
}

static inline bool groom_cache_disabled(void) {
    const char *v = getenv("BLOODSHOT_NO_BLAS_CACHE");
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

static inline bool groom_pigment(const BsObject *o, uint32_t *outSwatch) {
    bool pigment = o->finish.w==BS_DRAW_INSTANCE && o->cone.w==6 && o->lamp.x==0 &&
                   (o->cone.z==1 || o->cone.z==2);
    if (outSwatch) *outSwatch = pigment && (o->cone.x>0 || o->cone.y>0);
    return pigment;
}

static inline void groom_set_accel_index(BsTrace *frame, NSUInteger i, uint32_t idx) {
    if (frame->transforms) {
        MTLAccelerationStructureMotionInstanceDescriptor *links = frame->descriptors.contents;
        links[i].accelerationStructureIndex = idx;
    } else {
        MTLAccelerationStructureInstanceDescriptor *links = frame->descriptors.contents;
        links[i].accelerationStructureIndex = idx;
    }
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

static id<MTLComputePipelineState> groom_pipeline(id<MTLDevice> dev, char *err, size_t cap) {
    static id<MTLComputePipelineState> comb;
    if (!comb || comb.device != dev)
        comb = bs_metal_compile_pipeline(groom_source(), @"comb", err, cap);
    return comb;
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

// One record per 32 children. Keep child ordinals local to each guide:
// both the random streams and the topology must match separate dispatches.
typedef struct { uint32_t record, seed, child, first, base; } GroomRun;

static bool groom_comb_group(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> comb,
                             id<MTLBuffer> vb, const float *tape, const uint32_t *seeds,
                             id<MTLBuffer> vertices, id<MTLBuffer> indices,
                             const GroomInst *insts, NSUInteger ninst, bool wantStatic,
                             NSUInteger first, NSUInteger base, char *err, size_t cap) {
    const NSUInteger poses = wantStatic ? 1u : 2u;
    for (NSUInteger g = 0; g < ninst; ++g) {
        if (insts[g].isStatic != wantStatic) continue;
        const simd_uint4 span = insts[g].span;
        const GroomSize s = insts[g].size;
        id<MTLBuffer> runs = [cb.device newBufferWithLength:s.groups * sizeof(GroomRun)
                                                   options:MTLResourceStorageModeShared];
        if (!runs) { bs_err_set(err, cap, "Scene3D groom dispatch allocation failed"); return false; }
        GroomRun *out = runs.contents;
        GroomRun run = { .record = 2 }; // skip the 64-byte bounds
        for (NSUInteger k = 0; k < span.w; ++k) {
            const float *guide = tape + 8ul * ((NSUInteger)span.x + run.record);
            const unsigned n = (unsigned)guide[0], count = (unsigned)guide[1];
            run.seed = seeds[span.z + k];
            for (run.child = 0; run.child < count; run.child += ChildrenPerGroup) *out++ = run;
            run.first += 4 * n * count;
            run.base += 18 * (n - 1) * count;
            run.record += stride(n) / 8;
        }
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D comb fibres", err, cap);
        if (!ce) return false;
        [ce setComputePipelineState:comb];
        [ce setBuffer:vb offset:32ul * span.x atIndex:0];
        [ce setBuffer:runs offset:0 atIndex:1];
        const simd_uint2 layout = { (uint32_t)s.vertices, insts[g].swatch };
        [ce setBytes:&layout length:sizeof(layout) atIndex:2];
        [ce setBuffer:vertices offset:32 * first atIndex:3];
        [ce setBuffer:indices offset:4 * base atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake(s.groups, poses, 1)
           threadsPerThreadgroup:MTLSizeMake(ChildrenPerGroup, 1, 1)];
        [ce endEncoding];
        first += poses * s.vertices;
        base += s.indices;
    }
    return true;
}

static bool groom_build_group(id<MTLCommandBuffer> cb, id<MTLBuffer> vertices, id<MTLBuffer> indices,
                              const GroomInst *insts, NSUInteger ninst, bool wantStatic,
                              bool compact, NSUInteger first, NSUInteger base,
                              NSUInteger prefixBytes, NSMutableArray<BsAccel> *live,
                              NSMutableArray<BsAccel> *outAccels, bool *allReady,
                              uint64_t *builtCount, char *err, size_t cap) {
    const bool pair = !wantStatic;
    const NSUInteger poses = pair ? 2u : 1u;
    const bool logStats = getenv("BLOODSHOT_GROOM_STATS") != NULL;
    for (NSUInteger g = 0; g < ninst; ++g) {
        if (insts[g].isStatic != wantStatic) continue;
        const simd_uint4 span = insts[g].span;
        const GroomSize s = insts[g].size;
        BsAccel child = nil;
        if (compact) {
            bool ready = false;
            child = bs_trace_blas_static_compact(cb, vertices, first * 32, s.vertices,
                                                 indices, base, s.indices, &ready, err, cap);
            if (!ready && allReady) *allReady = false;
        } else {
            child = bs_trace_blas(cb, vertices, first * 32, s.vertices,
                                  indices, base, s.indices, pair, err, cap);
            if (allReady) *allReady = false;
        }
        if (!child) {
            if (err && cap && !err[0]) bs_err_set(err, cap, "Scene3D groom BLAS build failed");
            return false;
        }
        if (logStats)
            fprintf(stderr, "groom: %lu guides, %lu hairs, %lu segments, %lu triangles, %lu VB+IB bytes "
                    "(%lu prefix), %lu BLAS bytes (%s)\n", (unsigned long)span.w, s.strands,
                    s.indices / 18, s.indices / 3, vertices.length + indices.length,
                    (unsigned long)prefixBytes, child.size, pair ? "motion" : "static");
        [live addObject:child];
        if (outAccels) [outAccels addObject:child];
        if (builtCount) ++(*builtCount);
        first += poses * s.vertices;
        base += s.indices;
    }
    return true;
}

// Mark expanded guides in the private object copy (3/4 vs 1/2) so a sweep or a
// ribbon cannot be mistaken for a comb, and wire each instance's span & BLAS.
static void groom_apply_group(BsTrace *frame, BsObject *objects, const GroomInst *insts,
                              NSUInteger ninst, bool wantStatic,
                              NSUInteger first, NSUInteger base, uint32_t accelBase) {
    const bool pair = !wantStatic;
    const NSUInteger poses = pair ? 2u : 1u;
    uint32_t k = 0;
    for (NSUInteger g = 0; g < ninst; ++g) {
        if (insts[g].isStatic != wantStatic) continue;
        const uint32_t i = insts[g].objIdx;
        const GroomSize s = insts[g].size;
        if (groom_pigment(&objects[i], NULL)) objects[i].cone.z += 2;
        groom_set_accel_index(frame, i, accelBase + k++);
        objects[i].span = (simd_uint4){
            (uint32_t)first, (pair ? BsTwoPoses : 0u) | (uint32_t)s.vertices,
            (uint32_t)base, (uint32_t)s.indices,
        };
        first += poses * s.vertices;
        base += s.indices;
    }
}

static bool groom_prepare_hit_buffers(id<MTLCommandBuffer> cb, const GroomHit *hit,
                                      const BsTraceBank *bank, id<MTLBuffer> vb, id<MTLBuffer> ib,
                                      NSUInteger keepV, NSUInteger keepI,
                                      NSUInteger motionV, NSUInteger motionI,
                                      id<MTLBuffer> __strong *outV, id<MTLBuffer> __strong *outI,
                                      NSUInteger *outBaseV, NSUInteger *outBaseI, bool *outInPlace,
                                      char *err, size_t cap) {
    const NSUInteger inV = hit->keepV + hit->staticV + motionV;
    const NSUInteger inI = hit->keepI + hit->staticI + motionI;
    const bool inPlace = keepV <= hit->keepV && keepI <= hit->keepI &&
                         inV <= UINT32_MAX && inI <= UINT32_MAX &&
                         inV * 32 <= hit->vertices.length && inI * 4 <= hit->indices.length;
    if (inPlace) {
        // Refresh only the non-groom vertex prefix after in-place dynamic edits.
        if (hit->keepV > 0 && hit->prefixGen != bank->gen) {
            id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D groom prefix", err, cap);
            if (!blit) return false;
            [blit copyFromBuffer:vb sourceOffset:0 toBuffer:hit->vertices destinationOffset:0 size:32 * hit->keepV];
            [blit endEncoding];
            groom_cache_mark_prefix(hit->token, cb, bank->gen);
        }
        *outV = hit->vertices; *outI = hit->indices;
        *outBaseV = hit->keepV; *outBaseI = hit->keepI; *outInPlace = true;
        return true;
    }
    id<MTLBuffer> v = nil, ix = nil;
    if (!groom_alloc_buffers(cb.device, keepV + hit->staticV + motionV,
                             keepI + hit->staticI + motionI, &v, &ix, err, cap))
        return false;
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D groom grow", err, cap);
    if (!blit) return false;
    if (keepV) [blit copyFromBuffer:vb sourceOffset:0 toBuffer:v destinationOffset:0 size:32 * keepV];
    if (keepI) [blit copyFromBuffer:ib sourceOffset:0 toBuffer:ix destinationOffset:0 size:4 * keepI];
    if (hit->staticV)
        [blit copyFromBuffer:hit->vertices sourceOffset:32 * hit->keepV
                    toBuffer:v destinationOffset:32 * keepV size:32 * hit->staticV];
    if (hit->staticI)
        [blit copyFromBuffer:hit->indices sourceOffset:4 * hit->keepI
                    toBuffer:ix destinationOffset:4 * keepI size:4 * hit->staticI];
    [blit endEncoding];
    *outV = v; *outI = ix; *outBaseV = keepV; *outBaseI = keepI; *outInPlace = false;
    return true;
}

bool bs_groom_expand(id<MTLCommandBuffer> cb,BsTrace *frame,id<MTLBuffer> vb,id<MTLBuffer> ib,
                     NSArray<BsAccel> *meshes,char *err,size_t cap) {
    frame->groomIndices = nil;
    frame->groomStaticToken = 0;
    if (!frame->hasGroom) return true;
    BsObject *objects = frame->objects.contents;
    const bool hasBurnPrefix = frame->burnVertices != nil || frame->burnMeshes != nil;
    const bool canCache = !hasBurnPrefix && !groom_cache_disabled();
    id<MTLBuffer> prefix = frame->burnVertices ?: vb;
    // Only keep the part of the bank reachable through live triangles.
    // Pack [prefix][static grooms][moving grooms] so static grooms keep their
    // cached VB/IB slice and BLASes alongside deforming meshes or moving grooms.
    NSUInteger keepV = 0, keepI = 0, staticV = 0, staticI = 0, motionV = 0, motionI = 0;
    NSUInteger staticCount = 0, motionCount = 0;
    NSMutableData *instData = [NSMutableData data];
    NSMutableData *keyData = canCache ? [NSMutableData data] : nil;
    const float *tape = vb.contents;
    const uint32_t *seeds = ib.contents;
    for (NSUInteger i = 0; i < frame->count; ++i) {
        simd_uint4 span = objects[i].span;
        if (!(span.y & BsGroom)) {
            keepV = MAX(keepV, span.x + bs_span_vertices(span.y));
            keepI = MAX(keepI, (NSUInteger)span.z + span.w);
            continue;
        }
        const bool isStatic = bs_groom_is_static(tape + 8ul * span.x, span.y & BsCountMask, span.w);
        const GroomSize s = measure(tape, span);
        if (isStatic) { staticV += s.vertices; staticI += s.indices; ++staticCount; }
        else { motionV += 2u * s.vertices; motionI += s.indices; ++motionCount; }
        if (s.vertices >= BsGroom || staticV + motionV > UINT32_MAX || staticI + motionI > UINT32_MAX) {
            bs_err_set(err, cap, "Scene3D active groom exceeds index range");
            return false;
        }
        uint32_t swatch = 0;
        (void)groom_pigment(&objects[i], &swatch);
        GroomInst inst = { (uint32_t)i, swatch, isStatic, span, s };
        [instData appendBytes:&inst length:sizeof(inst)];
        if (canCache && isStatic) {
            GroomKeyItem item = { .span = span, .swatch = swatch };
            [keyData appendBytes:&item length:sizeof(item)];
        }
    }
    if (staticV + motionV == 0) return true;
    const GroomInst *insts = instData.bytes;
    const NSUInteger ninst = instData.length / sizeof(GroomInst);
    const BsTraceBank bank = bs_trace_bank();
    const bool wantCache = canCache && staticCount > 0;

    GroomHit hit = {0};
    if (wantCache && groom_cache_lookup(cb, bank.groomGen, vb, ib, meshes, keyData, &hit)) {
        id<MTLBuffer> vertices = nil, indices = nil;
        NSUInteger baseV = 0, baseI = 0;
        bool inPlace = false;
        if (!groom_prepare_hit_buffers(cb, &hit, &bank, vb, ib, keepV, keepI, motionV, motionI,
                                       &vertices, &indices, &baseV, &baseI, &inPlace, err, cap))
            return false;
        const uint32_t baseCount = (uint32_t)meshes.count;
        NSArray<BsAccel> *liveCopy = (motionCount == 0) ? hit.liveMeshes : nil;
        uint64_t motionBuilt = 0;
        uint32_t motAccelBase = 0;
        const NSUInteger motBaseV = baseV + staticV, motBaseI = baseI + staticI;
        if (!liveCopy) {
            NSMutableArray<BsAccel> *live = [meshes mutableCopy];
            [live addObjectsFromArray:hit.staticAccels];
            if (motionCount > 0) {
                id<MTLComputePipelineState> comb = groom_pipeline(cb.device, err, cap);
                if (!comb || !groom_comb_group(cb, comb, vb, tape, seeds, vertices, indices,
                                               insts, ninst, false, motBaseV, motBaseI, err, cap))
                    return false;
                motAccelBase = (uint32_t)live.count;
                if (!groom_build_group(cb, vertices, indices, insts, ninst, false, false,
                                       motBaseV, motBaseI, 32 * baseV + 4 * baseI,
                                       live, nil, NULL, &motionBuilt, err, cap))
                    return false;
            }
            liveCopy = [live copy];
        }
        groom_apply_group(frame, objects, insts, ninst, true, baseV, baseI, baseCount);
        if (motionCount > 0)
            groom_apply_group(frame, objects, insts, ninst, false, motBaseV, motBaseI, motAccelBase);
        uint64_t token = hit.token;
        if (!inPlace && (motionCount == 0 || motionV * 32 + motionI * 4 <= kGroomMaxCachedTailBytes)) {
            token = groom_cache_store(cb.device, cb, bank.groomGen, bank.gen, vb, ib,
                                      motionCount == 0 ? meshes : nil, keepV, keepI, staticV, staticI,
                                      keyData, vertices, indices, hit.staticAccels,
                                      motionCount == 0 ? liveCopy : nil);
        } else if (inPlace && motionCount == 0 && !hit.liveMeshes) {
            groom_cache_update_live(hit.token, meshes, liveCopy);
        }
        pthread_mutex_lock(&g_groom_mu);
        ++g_groom_cache_hits;
        g_groom_motion_builds += motionBuilt;
        pthread_mutex_unlock(&g_groom_mu);
        frame->burnMeshes = liveCopy;
        frame->burnVertices = vertices;
        frame->groomIndices = indices;
        if (motionCount == 0) frame->groomStaticToken = token;
        if (getenv("BLOODSHOT_GROOM_STATS"))
            fprintf(stderr, "groom: cache hit (%lu static instances, %lu VB+IB bytes)\n",
                    (unsigned long)staticCount, (unsigned long)(vertices.length + indices.length));
        return true;
    }

    id<MTLComputePipelineState> comb = groom_pipeline(cb.device, err, cap);
    if (!comb) return false;
    id<MTLBuffer> vertices = nil, indices = nil;
    if (!groom_alloc_buffers(cb.device, keepV + staticV + motionV, keepI + staticI + motionI,
                             &vertices, &indices, err, cap))
        return false;
    // When caching static grooms and at least one static BLAS fits the compaction
    // window, generate the prefix and static VB/IB on a standalone command buffer
    // ahead of the not-yet-enqueued caller cb so compaction never waits on cb.
    bool compactStatic = false;
    if (wantCache && cb.status == MTLCommandBufferStatusNotEnqueued && cb.commandQueue != nil) {
        NSUInteger qv = keepV, qi = keepI;
        for (NSUInteger g = 0; g < ninst; ++g) {
            if (!insts[g].isStatic) continue;
            const GroomSize s = insts[g].size;
            if (bs_trace_blas_wants_compact(cb.device, vertices, qv * 32, s.vertices, indices, qi, s.indices)) {
                compactStatic = true;
                break;
            }
            qv += s.vertices; qi += s.indices;
        }
    }
    id<MTLCommandBuffer> genCb = cb;
    if (compactStatic) {
        genCb = [cb.commandQueue commandBuffer];
        if (!genCb) { bs_err_set(err, cap, "Scene3D groom command buffer unavailable"); return false; }
    }
    if (keepV || keepI) {
        id<MTLBlitCommandEncoder> blit = bs_metal_blit(genCb, "Scene3D groom prefix", err, cap);
        if (!blit) return false;
        if (keepV) [blit copyFromBuffer:prefix sourceOffset:0 toBuffer:vertices destinationOffset:0 size:32 * keepV];
        if (keepI) [blit copyFromBuffer:ib sourceOffset:0 toBuffer:indices destinationOffset:0 size:4 * keepI];
        [blit endEncoding];
    }
    if (staticCount > 0 && !groom_comb_group(genCb, comb, vb, tape, seeds, vertices, indices,
                                             insts, ninst, true, keepV, keepI, err, cap))
        return false;
    if (compactStatic && !bs_metal_finish(genCb, "Scene3D groom comb", err, cap)) return false;

    NSMutableArray<BsAccel> *live = [(frame->burnMeshes ?: meshes) mutableCopy];
    const uint32_t staticAccelBase = (uint32_t)live.count;
    NSMutableArray<BsAccel> *staticAccels = wantCache ? [NSMutableArray arrayWithCapacity:staticCount] : nil;
    const NSUInteger prefixBytes = 32 * keepV + 4 * keepI;
    uint64_t staticBuilt = 0, motionBuilt = 0;
    bool allStaticReady = compactStatic;
    if (staticCount > 0 && !groom_build_group(cb, vertices, indices, insts, ninst, true, compactStatic,
                                              keepV, keepI, prefixBytes, live, staticAccels,
                                              &allStaticReady, &staticBuilt, err, cap))
        return false;
    NSArray<BsAccel> *staticOnlyLive = (wantCache && motionCount == 0) ? [live copy] : nil;
    const NSUInteger motBaseV = keepV + staticV, motBaseI = keepI + staticI;
    const uint32_t motAccelBase = (uint32_t)live.count;
    if (motionCount > 0) {
        if (!groom_comb_group(cb, comb, vb, tape, seeds, vertices, indices,
                              insts, ninst, false, motBaseV, motBaseI, err, cap) ||
            !groom_build_group(cb, vertices, indices, insts, ninst, false, false,
                               motBaseV, motBaseI, prefixBytes, live, nil, NULL, &motionBuilt, err, cap))
            return false;
    }
    if (staticCount > 0) groom_apply_group(frame, objects, insts, ninst, true, keepV, keepI, staticAccelBase);
    if (motionCount > 0) groom_apply_group(frame, objects, insts, ninst, false, motBaseV, motBaseI, motAccelBase);

    pthread_mutex_lock(&g_groom_mu);
    g_groom_static_builds += staticBuilt;
    g_groom_motion_builds += motionBuilt;
    pthread_mutex_unlock(&g_groom_mu);
    NSArray<BsAccel> *liveCopy = staticOnlyLive ?: [live copy];
    frame->burnMeshes = liveCopy;
    frame->burnVertices = vertices;
    frame->groomIndices = indices;
    if (wantCache) {
        const uint64_t token = groom_cache_store(
            cb.device, allStaticReady ? nil : cb, bank.groomGen, bank.gen,
            vb, ib, staticOnlyLive ? meshes : nil, keepV, keepI, staticV, staticI,
            keyData, vertices, indices, [staticAccels copy], staticOnlyLive);
        if (motionCount == 0) frame->groomStaticToken = token;
    }
    return true;
}

#pragma GCC visibility pop
