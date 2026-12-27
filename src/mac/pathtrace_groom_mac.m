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

typedef struct { NSUInteger strands,vertices,indices; } GroomSize;
static GroomSize measure(const float *tape,simd_uint4 span) {
    const float *p=tape+8ul*span.x+16;
    GroomSize s={0};
    for (NSUInteger j=0;j<span.w;++j) {
        NSUInteger knots=(NSUInteger)p[0], hairs=(NSUInteger)p[1];
        s.strands+=hairs;
        s.vertices+=hairs*knots*4;
        s.indices+=hairs*(knots-1)*18;
        p+=stride(knots);
    }
    return s;
}

typedef struct { simd_uint4 span; uint32_t swatch, pad[3]; } GroomKeyItem;
typedef struct { simd_uint4 outSpan; uint32_t accelIndex, pad[3]; } GroomOutItem;

typedef struct {
    uint64_t token, bankGen;
    bool ready;
    id<MTLDevice> dev;
    __weak id<MTLBuffer> srcVb, srcIb;
    __weak NSArray<BsAccel> *baseMeshes;
    __weak id<MTLCommandBuffer> buildCb;
    NSUInteger keepV, keepI;
    NSData *key, *outs;
    id<MTLBuffer> vertices, indices;
    NSArray<BsAccel> *liveMeshes;
} GroomCache;

static pthread_mutex_t g_groom_mu = PTHREAD_MUTEX_INITIALIZER;
static GroomCache g_groom_cache;
static uint64_t g_groom_token_seq = 0;
static uint64_t g_groom_static_builds = 0, g_groom_cache_hits = 0, g_groom_motion_builds = 0;

static void groom_cache_clear_locked(id<MTLBuffer> __strong *dropV, id<MTLBuffer> __strong *dropI,
                                     NSArray<BsAccel> * __strong *dropM) {
    if (dropV) *dropV = g_groom_cache.vertices;
    if (dropI) *dropI = g_groom_cache.indices;
    if (dropM) *dropM = g_groom_cache.liveMeshes;
    g_groom_cache = (GroomCache){0};
}

void bs_groom_forget(void) {
    id<MTLBuffer> dropV = nil, dropI = nil;
    NSArray<BsAccel> *dropM = nil;
    pthread_mutex_lock(&g_groom_mu);
    groom_cache_clear_locked(&dropV, &dropI, &dropM);
    pthread_mutex_unlock(&g_groom_mu);
    dropV = nil; dropI = nil; dropM = nil;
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

static bool groom_cache_lookup(id<MTLCommandBuffer> cb, uint64_t bankGen, id<MTLBuffer> vb,
                               id<MTLBuffer> ib, NSArray<BsAccel> *meshes, NSUInteger keepV,
                               NSUInteger keepI, NSData *key, uint64_t *outToken,
                               id<MTLBuffer> __strong *outV, id<MTLBuffer> __strong *outI,
                               NSArray<BsAccel> * __strong *outM, NSData * __strong *outItems) {
    id<MTLBuffer> dropV = nil, dropI = nil;
    NSArray<BsAccel> *dropM = nil;
    bool hit = false;
    pthread_mutex_lock(&g_groom_mu);
    if (g_groom_cache.token != 0 && g_groom_cache.dev == cb.device &&
        g_groom_cache.bankGen == bankGen && g_groom_cache.srcVb == vb &&
        g_groom_cache.srcIb == ib && g_groom_cache.baseMeshes == meshes &&
        g_groom_cache.keepV == keepV && g_groom_cache.keepI == keepI &&
        [g_groom_cache.key isEqualToData:key]) {
        bool usable = g_groom_cache.ready;
        if (!usable) {
            id<MTLCommandBuffer> owner = g_groom_cache.buildCb;
            if (!owner) {
                groom_cache_clear_locked(&dropV, &dropI, &dropM);
            } else if (owner == cb) {
                usable = true;
            } else {
                MTLCommandBufferStatus st = owner.status;
                if (st == MTLCommandBufferStatusCompleted && owner.error == nil) {
                    g_groom_cache.ready = true;
                    g_groom_cache.buildCb = nil;
                    usable = true;
                } else if (st == MTLCommandBufferStatusError || st == MTLCommandBufferStatusCompleted) {
                    groom_cache_clear_locked(&dropV, &dropI, &dropM);
                }
            }
        }
        if (usable) {
            *outToken = g_groom_cache.token;
            *outV = g_groom_cache.vertices;
            *outI = g_groom_cache.indices;
            *outM = g_groom_cache.liveMeshes;
            *outItems = g_groom_cache.outs;
            ++g_groom_cache_hits;
            hit = true;
        }
    }
    pthread_mutex_unlock(&g_groom_mu);
    dropV = nil; dropI = nil; dropM = nil;
    return hit;
}

static uint64_t groom_cache_store(id<MTLDevice> dev, id<MTLCommandBuffer> cb, uint64_t bankGen,
                                  id<MTLBuffer> vb, id<MTLBuffer> ib, NSArray<BsAccel> *meshes,
                                  NSUInteger keepV, NSUInteger keepI, NSData *key, NSData *outs,
                                  id<MTLBuffer> vertices, id<MTLBuffer> indices,
                                  NSArray<BsAccel> *liveMeshes) {
    id<MTLBuffer> dropV = nil, dropI = nil;
    NSArray<BsAccel> *dropM = nil;
    pthread_mutex_lock(&g_groom_mu);
    groom_cache_clear_locked(&dropV, &dropI, &dropM);
    const uint64_t token = ++g_groom_token_seq;
    g_groom_cache = (GroomCache){
        .token = token, .bankGen = bankGen, .ready = (cb == nil), .dev = dev,
        .srcVb = vb, .srcIb = ib, .baseMeshes = meshes, .buildCb = cb,
        .keepV = keepV, .keepI = keepI, .key = [key copy], .outs = [outs copy],
        .vertices = vertices, .indices = indices, .liveMeshes = liveMeshes,
    };
    pthread_mutex_unlock(&g_groom_mu);
    dropV = nil; dropI = nil; dropM = nil;
    if (cb) {
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            const bool ok = done.status == MTLCommandBufferStatusCompleted && done.error == nil;
            id<MTLBuffer> dv = nil, di = nil;
            NSArray<BsAccel> *dm = nil;
            pthread_mutex_lock(&g_groom_mu);
            if (g_groom_cache.token == token) {
                if (ok) { g_groom_cache.ready = true; g_groom_cache.buildCb = nil; }
                else { groom_cache_clear_locked(&dv, &di, &dm); }
            }
            pthread_mutex_unlock(&g_groom_mu);
            dv = nil; di = nil; dm = nil;
        }];
    }
    return token;
}

bool bs_groom_expand(id<MTLCommandBuffer> cb,BsTrace *frame,id<MTLBuffer> vb,id<MTLBuffer> ib,
                     NSArray<BsAccel> *meshes,char *err,size_t cap) {
    frame->groomIndices=nil;
    frame->groomStaticToken=0;
    if (!frame->hasGroom) return true;
    BsObject *objects=frame->objects.contents;
    const bool hasBurnPrefix = frame->burnVertices != nil || frame->burnMeshes != nil;
    id<MTLBuffer> prefix=frame->burnVertices ?: vb;
    // Only keep the part of the bank reachable through live triangles.
    // A long tail of guide tapes is read directly by comb, never copied.
    NSUInteger nv=0,ni=0,keepV=0,keepI=0;
    bool allStatic = !hasBurnPrefix && !groom_cache_disabled();
    NSMutableData *keyData = allStatic ? [NSMutableData data] : nil;
    const float *tape=vb.contents;
    const uint32_t *seeds=ib.contents;
    for (NSUInteger i=0;i<frame->count;++i) {
        simd_uint4 span=objects[i].span;
        if (!(span.y & BsGroom)) {
            NSUInteger words=bs_span_vertices(span.y);
            keepV=MAX(keepV,span.x+words);
            keepI=MAX(keepI,(NSUInteger)span.z+span.w);
            continue;
        }
        const bool isStatic = bs_groom_is_static(tape+8ul*span.x, span.y & BsCountMask, span.w);
        if (!isStatic) allStatic = false;
        GroomSize s=measure(tape,span);
        const NSUInteger poses = isStatic ? 1u : 2u;
        nv+=poses*s.vertices; ni+=s.indices;
        if (s.vertices>=BsGroom || nv>UINT32_MAX || ni>UINT32_MAX) {
            bs_err_set(err,cap,"Scene3D active groom exceeds index range"); return false;
        }
        if (allStatic) {
            uint32_t swatch = 0;
            (void)groom_pigment(&objects[i], &swatch);
            GroomKeyItem item = { .span = span, .swatch = swatch };
            [keyData appendBytes:&item length:sizeof(item)];
        }
    }
    if (!nv) return true;
    const uint64_t bankGen = bs_trace_bank().gen;
    if (allStatic) {
        uint64_t token = 0;
        id<MTLBuffer> hitV = nil, hitI = nil;
        NSArray<BsAccel> *hitM = nil;
        NSData *hitOuts = nil;
        if (groom_cache_lookup(cb, bankGen, vb, ib, meshes, keepV, keepI, keyData,
                               &token, &hitV, &hitI, &hitM, &hitOuts)) {
            const GroomOutItem *outs = hitOuts.bytes;
            NSUInteger g = 0;
            for (NSUInteger i=0;i<frame->count;++i) {
                if (!(objects[i].span.y & BsGroom)) continue;
                if (groom_pigment(&objects[i], NULL)) objects[i].cone.z += 2;
                groom_set_accel_index(frame, i, outs[g].accelIndex);
                objects[i].span = outs[g].outSpan;
                ++g;
            }
            frame->burnMeshes = hitM;
            frame->burnVertices = hitV;
            frame->groomIndices = hitI;
            frame->groomStaticToken = token;
            if (getenv("BLOODSHOT_GROOM_STATS"))
                fprintf(stderr,"groom: cache hit (%lu static instances, %lu VB+IB bytes)\n",
                        (unsigned long)g, (unsigned long)(hitV.length + hitI.length));
            return true;
        }
    }
    nv+=keepV; ni+=keepI;
    if (nv>UINT32_MAX || ni>UINT32_MAX || nv*32>cb.device.maxBufferLength || ni*4>cb.device.maxBufferLength) {
        bs_err_set(err,cap,"Scene3D active groom exceeds device buffers"); return false;
    }
    static id<MTLComputePipelineState> comb;
    if (!comb) comb=bs_metal_compile_pipeline(groom_source(),@"comb",err,cap);
    if (!comb) return false;
    id<MTLBuffer> vertices=[cb.device newBufferWithLength:nv*32 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> indices=[cb.device newBufferWithLength:ni*4 options:MTLResourceStorageModePrivate];
    if (!vertices || !indices) { bs_err_set(err,cap,"Scene3D groom allocation failed"); return false; }
    // When caching static grooms and at least one BLAS fits the compaction window,
    // generate the private VB/IB on a standalone command buffer ahead of the
    // not-yet-enqueued caller cb so compaction never waits on cb.
    bool compactStatic = false;
    if (allStatic && cb.status == MTLCommandBufferStatusNotEnqueued && cb.commandQueue != nil) {
        NSUInteger qv = keepV, qi = keepI;
        for (NSUInteger i=0;i<frame->count;++i) {
            simd_uint4 span=objects[i].span;
            if (!(span.y & BsGroom)) continue;
            GroomSize s=measure(tape,span);
            if (bs_trace_blas_wants_compact(cb.device, vertices, qv*32, s.vertices, indices, qi, s.indices)) {
                compactStatic = true;
                break;
            }
            qv += s.vertices;
            qi += s.indices;
        }
    }
    id<MTLCommandBuffer> genCb = cb;
    if (compactStatic) {
        genCb = [cb.commandQueue commandBuffer];
        if (!genCb) { bs_err_set(err,cap,"Scene3D groom command buffer unavailable"); return false; }
    }
    id<MTLBlitCommandEncoder> blit=bs_metal_blit(genCb,"Scene3D groom prefix",err,cap);
    if (!blit) return false;
    if (keepV) [blit copyFromBuffer:prefix sourceOffset:0 toBuffer:vertices destinationOffset:0 size:32*keepV];
    if (keepI) [blit copyFromBuffer:ib sourceOffset:0 toBuffer:indices destinationOffset:0 size:4*keepI];
    [blit endEncoding];

    NSUInteger first=keepV,base=keepI;
    for (NSUInteger i=0;i<frame->count;++i) {
        simd_uint4 span=objects[i].span;
        if (!(span.y & BsGroom)) continue;
        const bool isStatic = bs_groom_is_static(tape+8ul*span.x, span.y & BsCountMask, span.w);
        const NSUInteger poses = isStatic ? 1u : 2u;
        GroomSize s=measure(tape,span);
        id<MTLComputeCommandEncoder> ce=bs_metal_compute(genCb,"Scene3D comb fibres",err,cap);
        if (!ce) return false;
        [ce setComputePipelineState:comb];
        [ce setBuffer:vb offset:32ul*span.x atIndex:0];
        [ce setBuffer:vertices offset:32*first atIndex:3];
        [ce setBuffer:indices offset:4*base atIndex:4];
        // A pigmented groom can encode one stable swatch per child in U.
        uint32_t swatch = 0;
        (void)groom_pigment(&objects[i], &swatch);
        [ce setBytes:&swatch length:sizeof(swatch) atIndex:6];
        NSUInteger at=8ul*span.x+16;
        simd_uint4 run={0,0,0,(uint32_t)s.vertices};
        for (NSUInteger k=0;k<span.w;++k) {
            unsigned n=(unsigned)tape[at],count=(unsigned)tape[at+1];
            run.x=seeds[span.z+k];
            [ce setBuffer:vb offset:4*at atIndex:1];
            [ce setBuffer:vb offset:4*at+32 atIndex:2];
            [ce setBytes:&run length:sizeof(run) atIndex:5];
            [ce dispatchThreads:MTLSizeMake(count,poses,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            run.y+=4*n*count;
            run.z+=18*(n-1)*count;
            at+=stride(n);
        }
        [ce endEncoding];
        first+=poses*s.vertices;
        base+=s.indices;
    }
    if (compactStatic && !bs_metal_finish(genCb, "Scene3D groom comb", err, cap)) return false;

    NSMutableArray<BsAccel> *live=[(frame->burnMeshes ?: meshes) mutableCopy];
    NSMutableData *outData = allStatic ? [NSMutableData data] : nil;
    first=keepV; base=keepI;
    uint64_t staticBuilt = 0, motionBuilt = 0;
    bool allReady = compactStatic;
    for (NSUInteger i=0;i<frame->count;++i) {
        simd_uint4 span=objects[i].span;
        if (!(span.y & BsGroom)) continue;
        const bool isStatic = bs_groom_is_static(tape+8ul*span.x, span.y & BsCountMask, span.w);
        const bool pair = !isStatic;
        const NSUInteger poses = pair ? 2u : 1u;
        GroomSize s=measure(tape,span);
        BsAccel child = nil;
        if (compactStatic) {
            bool ready = false;
            child = bs_trace_blas_static_compact(cb,vertices,first*32,s.vertices,indices,base,s.indices,&ready,err,cap);
            if (!ready) allReady = false;
        } else {
            child = bs_trace_blas(cb,vertices,first*32,s.vertices,indices,base,s.indices,pair,err,cap);
            allReady = false;
        }
        if (!child) {
            if (err && cap && !err[0]) bs_err_set(err,cap,"Scene3D groom BLAS build failed");
            return false;
        }
        // Mark expanded guides in the private object copy (3/4 vs 1/2)
        // so a sweep or a ribbon cannot be mistaken for a comb.
        if (groom_pigment(&objects[i], NULL)) objects[i].cone.z+=2;
        if (pair) ++motionBuilt; else ++staticBuilt;
        if (getenv("BLOODSHOT_GROOM_STATS"))
            fprintf(stderr,"groom: %lu guides, %lu hairs, %lu segments, %lu triangles, %lu VB+IB bytes "
                    "(%lu prefix), %lu BLAS bytes (%s)\n",(unsigned long)span.w,s.strands,s.indices/18,
                    s.indices/3,vertices.length+indices.length,32*keepV+4*keepI,child.size,
                    pair ? "motion" : "static");
        const uint32_t accelIdx = (uint32_t)live.count;
        groom_set_accel_index(frame, i, accelIdx);
        [live addObject:child];
        const simd_uint4 outSpan = (simd_uint4){(uint32_t)first,
            (pair ? BsTwoPoses : 0u)|(uint32_t)s.vertices,(uint32_t)base,(uint32_t)s.indices};
        objects[i].span = outSpan;
        if (allStatic) {
            GroomOutItem item = { .outSpan = outSpan, .accelIndex = accelIdx };
            [outData appendBytes:&item length:sizeof(item)];
        }
        first+=poses*s.vertices;
        base+=s.indices;
    }
    pthread_mutex_lock(&g_groom_mu);
    g_groom_static_builds += staticBuilt;
    g_groom_motion_builds += motionBuilt;
    pthread_mutex_unlock(&g_groom_mu);
    NSArray<BsAccel> *liveCopy = [live copy];
    frame->burnMeshes=liveCopy;
    frame->burnVertices=vertices;
    frame->groomIndices=indices;
    if (allStatic) {
        frame->groomStaticToken = groom_cache_store(cb.device, allReady ? nil : cb, bankGen, vb, ib, meshes,
                                                    keepV, keepI, keyData, outData, vertices, indices, liveCopy);
    }
    return true;
}

#pragma GCC visibility pop
