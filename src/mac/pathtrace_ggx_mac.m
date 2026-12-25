// Directional albedo for Turquin energy compensation.
#import "pathtrace_internal.h"
#import "pathtrace_cache.h"

#pragma GCC visibility push(hidden)

static const char k_ggx_msl[] = {
#embed "shaders/pathtrace_ggx.metal.inc"
};
// integrate_ggx uses sq(), pow5(), polar() and pi from pathtrace_msl_common.metal.inc.
static const char k_ggx_common_msl[] = {
#embed "shaders/pathtrace_msl_common.metal.inc"
};
static const uint64_t k_ggx_cache_version = 1ull;

enum {
    GgxSide = 48,
    GgxLayers = 16 * 5,
    GgxRowBytes = GgxSide * 4,
    GgxSliceBytes = GgxRowBytes * GgxSide,
    GgxTotalBytes = GgxSliceBytes * GgxLayers,
};
static_assert(GgxTotalBytes == 737280);

NSString *bs_trace_ggx(void) {
    static NSString *s;
    if (!s) s = bs_embed_msl(k_ggx_msl, sizeof(k_ggx_msl));
    return s;
}

static uint64_t ggx_source_hash(void) {
    const uint8_t sep = 0xffu;
    uint64_t h = bs_cache_fnv1a(bs_cache_fnv1a_init(), k_ggx_common_msl, sizeof(k_ggx_common_msl));
    h = bs_cache_fnv1a(h, &sep, 1);
    return bs_cache_mix_os(bs_cache_fnv1a(h, k_ggx_msl, sizeof(k_ggx_msl)));
}

static id<MTLTexture> alloc_ggx_lut(id<MTLDevice> dev) {
    MTLTextureDescriptor *d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                            width:GgxSide height:GgxSide mipmapped:NO];
    d.textureType=MTLTextureType2DArray;
    d.arrayLength=GgxLayers;
    d.storageMode=MTLStorageModePrivate;
    d.usage=MTLTextureUsageShaderWrite|MTLTextureUsageShaderRead;
    return [dev newTextureWithDescriptor:d];
}

// Tabulate once per device. The albedo integral and renderer share the
// exact same visible-normal warp and Smith term, including the axis floor.
id<MTLTexture> bs_ggx_lut(char *err,size_t cap) {
    id<MTLDevice> dev=bs_metal_device();
    const bool useCache=dev && bs_cache_available();
    const uint64_t srcHash=useCache ? ggx_source_hash() : 0ull;
    id<MTLBuffer> staging=useCache ? [dev newBufferWithLength:GgxTotalBytes options:MTLResourceStorageModeShared] : nil;
    if (useCache && staging && bs_cache_read("trace-ggx",BS_CACHE_MAGIC_GGX,k_ggx_cache_version,
                                             dev.registryID,srcHash,staging.contents,GgxTotalBytes)) {
        id<MTLTexture> lut=alloc_ggx_lut(dev);
        if (!lut) {
            bs_err_set(err,cap,"Scene3D GGX directional albedo allocation failed");
            return nil;
        }
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D GGX upload",err,cap);
        if (!blit) return nil;
        const MTLSize sliceSize=MTLSizeMake(GgxSide,GgxSide,1);
        for (NSUInteger slice=0;slice<GgxLayers;++slice)
            [blit copyFromBuffer:staging sourceOffset:slice*GgxSliceBytes sourceBytesPerRow:GgxRowBytes
             sourceBytesPerImage:GgxSliceBytes sourceSize:sliceSize toTexture:lut
                destinationSlice:slice destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        [blit endEncoding];
        return bs_metal_finish(cb,"Scene3D GGX upload",err,cap) ? lut : nil;
    }
    id<MTLComputePipelineState> pso=bs_metal_compile_pipeline(bs_trace_ggx_msl(),@"integrate_ggx",err,cap);
    if (!pso) return nil;
    id<MTLTexture> lut=alloc_ggx_lut(dev);
    if (!lut) {
        bs_err_set(err,cap,"Scene3D GGX directional albedo allocation failed");
        return nil;
    }
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D GGX integral",err,cap);
    if (!ce) return nil;
    [ce setComputePipelineState:pso];
    [ce setTexture:lut atIndex:0];
    [ce dispatchThreads:MTLSizeMake(GgxSide,GgxSide,GgxLayers) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [ce endEncoding];
    bool saveCache=false;
    if (useCache && staging) {
        // Optional cache readback; never consume an injected encoder fault or fail the render.
        id<MTLBlitCommandEncoder> blit=[cb blitCommandEncoder];
        if (blit) {
            const MTLSize sliceSize=MTLSizeMake(GgxSide,GgxSide,1);
            for (NSUInteger slice=0;slice<GgxLayers;++slice)
                [blit copyFromTexture:lut sourceSlice:slice sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                           sourceSize:sliceSize toBuffer:staging destinationOffset:slice*GgxSliceBytes
               destinationBytesPerRow:GgxRowBytes destinationBytesPerImage:GgxSliceBytes];
            [blit endEncoding];
            saveCache=true;
        }
    }
    if (!bs_metal_finish(cb,"Scene3D GGX integral",err,cap)) return nil;
    if (saveCache)
        bs_cache_write("trace-ggx",BS_CACHE_MAGIC_GGX,k_ggx_cache_version,
                       dev.registryID,srcHash,staging.contents,GgxTotalBytes);
    return lut;
}
#pragma GCC visibility pop
