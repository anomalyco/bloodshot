#import "metal_shared.h"
// Deformation belongs to the geometry seen by every ray, including
// silhouettes, smoke shadows, distant reflections and the off-camera lights.
#import "plume_internal.h"
#pragma GCC visibility push(hidden)

static NSString *blade_source(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_leaf_blade.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static bool foliage(const BsObject *o) { return o->finish.w==0 && o->closeX.w==4; }

bool bs_fire_leaves(id<MTLCommandBuffer> cb,BsTrace *frame,id<MTLBuffer> bank,
                    const BsFireBox *box,id<MTLTexture> before,id<MTLTexture> after,
                    id<MTLTexture> ash0,id<MTLTexture> ash1,char *err,size_t cap) {
    if (!frame->deforming) return true;
    const BsObject *objects=frame->objects.contents;
    NSUInteger bytes=bank.length;
    for (NSUInteger j=0;j<frame->count;++j) {
        const BsObject *o=objects+j;
        if (!foliage(o)) continue;
        if (o->span.y%5!=0 || o->span.w!=12ul*(o->span.y/5) || (o->span.y&BsTwoPoses)) {
            bs_err_set(err,cap,"Scene3D foliage needs consecutive Mesh3D.leaf blades");
            return false;
        }
        bytes+=64ul*o->span.y;
    }
    if (bytes==bank.length) return true;
    if (!frame->burnVertices) {
        if (bytes/32>UINT32_MAX) {
            bs_err_set(err,cap,"Scene3D foliage bank too large"); return false;
        }
        frame->burnVertices=[cb.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!frame->burnVertices) { bs_err_set(err,cap,"Scene3D foliage allocation failed"); return false; }
        id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D rest mesh",err,cap);
        if (!blit) return false;
        [blit copyFromBuffer:bank sourceOffset:0 toBuffer:frame->burnVertices destinationOffset:0 size:bank.length];
        [blit endEncoding];
    }
    static id<MTLComputePipelineState> shed;
    if (!shed) {
        NSString *source=[bs_fire_fluid() stringByAppendingString:blade_source()];
        shed=bs_metal_compile_pipeline(source,@"fire_blades",err,cap);
        if (!shed) return false;
    }
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D leaf release",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:shed];
    [ce setBytes:box length:sizeof(*box) atIndex:0];
    [ce setTexture:before atIndex:0]; [ce setTexture:after atIndex:1];
    [ce setTexture:ash0 atIndex:2]; [ce setTexture:ash1 atIndex:3];
    NSUInteger at=bank.length;
    for (NSUInteger j=0;j<frame->count;++j) {
        const BsObject *o=objects+j;
        if (!foliage(o)) continue;
        [ce setBytes:&o->x length:4*sizeof(simd_float4) atIndex:1];
        [ce setBuffer:bank offset:32ul*o->span.x atIndex:2];
        NSUInteger close=box->clock.z ? 32ul*o->span.y : 0;
        [ce setBuffer:frame->burnVertices offset:at+close atIndex:3];
        [ce dispatchThreads:MTLSizeMake(o->span.y/5,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        at+=64ul*o->span.y;
    }
    [ce endEncoding];
    return true;
}

// One new BLAS per eroding instance, not per leaf. Static siblings remain
// in the immutable asset bank; both shutter poses live only for this frame.
bool bs_fire_canopy(id<MTLCommandBuffer> cb,BsTrace *frame,id<MTLBuffer> ib,NSArray<BsAccel> *meshes,
                    NSUInteger first,char *err,size_t cap) {
    if (!frame->burnVertices) return true;
    NSMutableArray<BsAccel> *live=[meshes mutableCopy];
    MTLAccelerationStructureMotionInstanceDescriptor *links=frame->descriptors.contents;
    BsObject *objects=frame->objects.contents;
    for (NSUInteger i=0;i<frame->count;++i) {
        BsObject *o=objects+i;
        if (!foliage(o)) continue;
        BsAccel child=bs_trace_blas(cb,frame->burnVertices,first*32,o->span.y,ib,o->span.z,o->span.w,true,err,cap);
        if (!child) { if (err && cap && !err[0]) bs_err_set(err,cap,"Scene3D foliage BLAS build failed"); return false; }
        links[i].accelerationStructureIndex=(uint32_t)live.count;
        [live addObject:child];
        o->span.x=(uint32_t)first;
        first+=2ul*o->span.y;
        o->span.y|=BsTwoPoses;
    }
    frame->burnMeshes=[live copy];
    return true;
}

#pragma GCC visibility pop
