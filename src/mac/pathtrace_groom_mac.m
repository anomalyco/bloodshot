// Packed groom tapes are inert in the immutable bank. Expand just the
// instanced poses before the TLAS, preserving the static and foliage prefix.
#import "pathtrace_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

bool bs_groom_expand(id<MTLCommandBuffer> cb,BsTrace *frame,id<MTLBuffer> vb,id<MTLBuffer> ib,
                     NSArray<BsAccel> *meshes,char *err,size_t cap) {
    frame->groomIndices=nil;
    if (!frame->deforming) return true;
    BsObject *objects=frame->objects.contents;
    id<MTLBuffer> prefix=frame->burnVertices ?: vb;
    // Only keep the part of the bank reachable through live triangles.
    // A long tail of guide tapes is read directly by comb, never copied.
    NSUInteger nv=0,ni=0,keepV=0,keepI=0;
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
        GroomSize s=measure(tape,span);
        nv+=2*s.vertices; ni+=s.indices;
        if (s.vertices>=BsGroom || nv>UINT32_MAX || ni>UINT32_MAX) {
            bs_err_set(err,cap,"Scene3D active groom exceeds index range"); return false;
        }
    }
    if (!nv) return true;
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
    id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D groom prefix",err,cap);
    if (!blit) return false;
    if (keepV) [blit copyFromBuffer:prefix sourceOffset:0 toBuffer:vertices destinationOffset:0 size:32*keepV];
    if (keepI) [blit copyFromBuffer:ib sourceOffset:0 toBuffer:indices destinationOffset:0 size:4*keepI];
    [blit endEncoding];

    NSMutableArray<BsAccel> *live=[(frame->burnMeshes ?: meshes) mutableCopy];
    MTLAccelerationStructureMotionInstanceDescriptor *links=frame->descriptors.contents;
    NSUInteger first=keepV,base=keepI;
    for (NSUInteger i=0;i<frame->count;++i) {
        simd_uint4 span=objects[i].span;
        if (!(span.y & BsGroom)) continue;
        GroomSize s=measure(tape,span);
        id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D comb fibres",err,cap);
        if (!ce) return false;
        [ce setComputePipelineState:comb];
        [ce setBuffer:vb offset:32ul*span.x atIndex:0];
        [ce setBuffer:vertices offset:32*first atIndex:3];
        [ce setBuffer:indices offset:4*base atIndex:4];
        // A pigmented groom can encode one stable swatch per child in U.
        // Mark expanded guides in the private object copy (3/4 vs 1/2)
        // so a sweep or a ribbon cannot be mistaken for a comb.
        BsObject *o=&objects[i];
        bool pigment=o->finish.w==BS_DRAW_INSTANCE && o->cone.w==6 && o->lamp.x==0 &&
                     (o->cone.z==1 || o->cone.z==2);
        uint32_t swatch=pigment && (o->cone.x>0 || o->cone.y>0);
        if (pigment) o->cone.z+=2;
        [ce setBytes:&swatch length:sizeof(swatch) atIndex:6];
        NSUInteger at=8ul*span.x+16;
        simd_uint4 run={0,0,0,(uint32_t)s.vertices};
        for (NSUInteger k=0;k<span.w;++k) {
            unsigned n=(unsigned)tape[at],count=(unsigned)tape[at+1];
            run.x=seeds[span.z+k];
            [ce setBuffer:vb offset:4*at atIndex:1];
            [ce setBuffer:vb offset:4*at+32 atIndex:2];
            [ce setBytes:&run length:sizeof(run) atIndex:5];
            [ce dispatchThreads:MTLSizeMake(count,2,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            run.y+=4*n*count;
            run.z+=18*(n-1)*count;
            at+=stride(n);
        }
        [ce endEncoding];
        BsAccel child=bs_trace_blas(cb,vertices,first*32,s.vertices,indices,base,s.indices,true);
        if (!child) { bs_err_set(err,cap,"Scene3D groom BLAS build failed"); return false; }
        if (getenv("BLOODSHOT_GROOM_STATS"))
            fprintf(stderr,"groom: %lu guides, %lu hairs, %lu segments, %lu triangles, %lu VB+IB bytes "
                    "(%lu prefix), %lu BLAS bytes\n",(unsigned long)span.w,s.strands,s.indices/18,
                    s.indices/3,vertices.length+indices.length,32*keepV+4*keepI,child.size);
        links[i].accelerationStructureIndex=(uint32_t)live.count;
        [live addObject:child];
        objects[i].span=(simd_uint4){(uint32_t)first,BsTwoPoses|(uint32_t)s.vertices,
                                    (uint32_t)base,(uint32_t)s.indices};
        first+=2*s.vertices;
        base+=s.indices;
    }
    frame->burnMeshes=[live copy];
    frame->burnVertices=vertices;
    frame->groomIndices=indices;
    return true;
}

#pragma GCC visibility pop
