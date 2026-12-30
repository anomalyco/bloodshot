// 3D volume upload and 8^3 brick-bound helpers for pathtrace_texture_mac.m.
// Included only by pathtrace_texture_mac.m so src/package.blood stays untouched.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#pragma once

void bs_maps_begin_volumes(void) { ++volFrame; }

static uint32_t reusable_volume_slot(void) {
    if (volCount<BS_VOL3D_MAX_COUNT) return volCount;
    uint32_t oldest=BS_VOL3D_MAX_COUNT;
    for (uint32_t j=0;j<volCount;++j) {
        if (volStamp[j]<volFrame && (oldest==BS_VOL3D_MAX_COUNT || volStamp[j]<volStamp[oldest])) oldest=j;
    }
    return oldest;
}

// Build in the upload command buffer, before publishing either resource.
// Cache and evict the two resources as a pair, including in the residency list.
static id<MTLBuffer> volume_bounds(id<MTLCommandBuffer> cb, id<MTLTexture> tex, char *err, size_t cap) {
    static id<MTLComputePipelineState> pipeline;
    if (!pipeline) {
        static const char code[] = {
#embed "shaders/pathtrace_volume_bounds.metal.inc"
        };
        pipeline=bs_metal_compile_pipeline(bs_embed_msl(code,sizeof(code)),@"volume_bounds",err,cap);
        if (!pipeline) return nil;
    }
    const NSUInteger nx=(tex.width+7)/8, ny=(tex.height+7)/8, nz=(tex.depth+7)/8;
    id<MTLBuffer> bounds=[bs_metal_device() newBufferWithLength:nx*ny*nz*sizeof(simd_half4)
                                                   options:MTLResourceStorageModePrivate];
    if (!bounds) { bs_err_set(err,cap,"Scene3D volume bounds allocation failed"); return nil; }
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D volume bounds",err,cap);
    if (!ce) return nil;
    [ce setComputePipelineState:pipeline];
    [ce setTexture:tex atIndex:0];
    [ce setBuffer:bounds offset:0 atIndex:0];
    [ce dispatchThreads:MTLSizeMake(nx,ny,nz) threadsPerThreadgroup:MTLSizeMake(8,4,1)];
    [ce endEncoding];
    return bounds;
}

bool bs_maps_upload_vol3d(uint32_t mapIndex, uint32_t *outSlot, uint8_t *outNonzero, char *err, size_t cap) {
    if (!outSlot || !mapIndex) return fail(err,cap,"invalid Scene3D 3D volume index");
    for (uint32_t j=0;j<volCount;++j) {
        if (volMapIndex[j]==mapIndex) {
            volStamp[j]=volFrame; *outSlot=j;
            if (outNonzero) *outNonzero=volNonzero[j];
            return true;
        }
    }
    const uint32_t *record=bs_map_record((float)mapIndex);
    if (!record) return fail(err,cap,"invalid Scene3D 3D volume map index");
    const uint32_t raw=record[0], h1=record[1];
    if ((raw&BS_MAP_VOL3D_BIT)==0u) return fail(err,cap,"Scene3D Medium3D volume is not a 3D volume record");
    const uint32_t slot=reusable_volume_slot();
    if (slot>=BS_VOL3D_MAX_COUNT) return fail(err,cap,"Scene3D exceeds 64 active 3D volumes in one frame");
    const size_t nx=raw&~(uint32_t)BS_MAP_FLAGS_MASK;
    const size_t ny=h1&BS_VOL3D_HEIGHT_MASK;
    const size_t nz=(h1>>BS_VOL3D_DEPTH_SHIFT)&BS_VOL3D_DEPTH_MASK;
    const bool vf16=(h1&BS_VOL3D_F16_BIT)!=0u;
    uint8_t nzMask=0u;
    if (vf16) {
        const size_t words=2u*nx*ny*nz;
        for (size_t k=0;k<words;++k) {
            const uint32_t word=record[2+k];
            const unsigned base=(unsigned)((k&1u)<<1);
            for (int lane=0;lane<2;++lane) {
                const uint32_t hb=(word>>(lane*16))&0xffffu;
                if ((hb&0x7c00u)==0x7c00u) return fail(err,cap,"invalid Scene3D Vol3D RGBA16F non-finite voxel");
                if ((hb&0x8000u) && (hb&0x7fffu)) return fail(err,cap,"invalid Scene3D Vol3D RGBA16F negative voxel");
                if (hb&0x7fffu) nzMask|=(uint8_t)(1u<<(base+(unsigned)lane));
            }
        }
    } else {
        const size_t words=nx*ny*nz;
        uint32_t any=0u;
        for (size_t k=0;k<words;++k) any|=record[2+k];
        if (any&0x000000ffu) nzMask|=1u;
        if (any&0x0000ff00u) nzMask|=2u;
        if (any&0x00ff0000u) nzMask|=4u;
        if (any&0xff000000u) nzMask|=8u;
    }
    const size_t bpr=(vf16 ? 8u : 4u)*nx;
    const size_t bpi=bpr*ny;
    const size_t bytes=bpi*nz;
    id<MTLDevice> dev=bs_metal_device();
    MTLTextureDescriptor *d=[MTLTextureDescriptor new];
    d.textureType=MTLTextureType3D;
    d.pixelFormat=vf16 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
    d.width=nx;
    d.height=ny;
    d.depth=nz;
    d.mipmapLevelCount=1;
    d.usage=MTLTextureUsageShaderRead;
    d.storageMode=MTLStorageModePrivate;
    id<MTLTexture> tex=[dev newTextureWithDescriptor:d];
    id<MTLBuffer> staging=tex ? [dev newBufferWithBytes:record+2 length:bytes options:MTLResourceStorageModeShared] : nil;
    if (!tex || !staging) return fail(err,cap,"Scene3D 3D volume texture allocation failed");
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D 3D volume upload",err,cap);
    if (!blit) return false;
    [blit copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:bpr
     sourceBytesPerImage:bpi sourceSize:MTLSizeMake(nx,ny,nz)
               toTexture:tex destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0,0,0)];
    [blit endEncoding];
    id<MTLBuffer> bounds=volume_bounds(cb,tex,err,cap);
    if (!bounds || !bs_metal_finish(cb,"Scene3D 3D volume upload",err,cap)) return false;
    if (slot==volCount) { ++volCount; volResident[slot]=residentCount; residentCount+=2; }
    volTextures[slot]=tex;
    volBounds[slot]=bounds;
    volMapIndex[slot]=mapIndex;
    volNonzero[slot]=nzMask;
    volStamp[slot]=volFrame;
    [layout setTexture:tex atIndex:FirstVolume+slot];
    [layout setBuffer:bounds offset:0 atIndex:FirstVolumeBounds+slot];
    residentRaw[volResident[slot]]=tex;
    residentRaw[volResident[slot]+1]=bounds;
    *outSlot=slot;
    if (outNonzero) *outNonzero=nzMask;
    return true;
}
