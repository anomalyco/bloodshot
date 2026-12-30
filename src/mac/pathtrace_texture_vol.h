// 3D volume upload and 8^3 brick-bound helpers for pathtrace_texture_mac.m.
// Included only by pathtrace_texture_mac.m so src/package.blood stays untouched.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#pragma once

static uint8_t map_scan_u8_nz(const uint32_t *src, size_t words) {
    uint32_t any = 0u;
    const size_t head = MIN(words, (size_t)4096u);
    for (size_t k = 0; k < head; ++k) any |= src[k];
    if ((any & 0xffu) && (any & 0xff00u) && (any & 0xff0000u) && (any & 0xff000000u)) return 0xfu;
    if (words > head) {
        const size_t rem = words - head;
        const size_t kMinParWords = (2u * 1024u * 1024u) / sizeof(uint32_t);
        if (rem < kMinParWords) {
            for (size_t k = head; k < words; ++k) any |= src[k];
        } else {
            const size_t chunks = MIN((size_t)32u, (rem + kMinParWords - 1u) / kMinParWords);
            uint32_t parts[32] = {};
            uint32_t *partPtr = parts;
            dispatch_apply(chunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
                const size_t k0 = head + (rem * c) / chunks;
                const size_t k1 = head + (rem * (c + 1u)) / chunks;
                uint32_t a = 0u;
                for (size_t k = k0; k < k1; ++k) a |= src[k];
                partPtr[c] = a;
            });
            for (size_t c = 0; c < chunks; ++c) any |= parts[c];
        }
    }
    return (uint8_t)(((any & 0x000000ffu) ? 1u : 0u) | ((any & 0x0000ff00u) ? 2u : 0u) |
                     ((any & 0x00ff0000u) ? 4u : 0u) | ((any & 0xff000000u) ? 8u : 0u));
}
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
        if (pipeline.threadExecutionWidth!=32u) {
            pipeline=nil;
            bs_err_set(err,cap,"Scene3D volume bounds requires 32-wide simdgroups");
            return nil;
        }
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
    [ce dispatchThreadgroups:MTLSizeMake((nx+3)/4,ny,nz) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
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
        const int rc=map_scan_f16(record+2,2u*nx*ny*nz,&nzMask);
        if (rc==1) return fail(err,cap,"invalid Scene3D Vol3D RGBA16F non-finite voxel");
        if (rc==2) return fail(err,cap,"invalid Scene3D Vol3D RGBA16F negative voxel");
    } else {
        nzMask=map_scan_u8_nz(record+2,nx*ny*nz);
    }
    const size_t bpp=vf16 ? 8u : 4u;
    const size_t bpr=bpp*nx;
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
    size_t srcOff=0;
    id<MTLBuffer> staging=tex ? map_staging_for(record+2,bytes,bpp,&srcOff) : nil;
    if (!tex || !staging) return fail(err,cap,"Scene3D 3D volume texture allocation failed");
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D 3D volume upload",err,cap);
    if (!blit) return false;
    [blit copyFromBuffer:staging sourceOffset:srcOff sourceBytesPerRow:bpr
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
