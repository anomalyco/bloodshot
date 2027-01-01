// Shared loop-crossfade scratch helpers for pathtrace_plume_mac.m.
// Included solely by pathtrace_plume_mac.m so src/package.blood stays untouched.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#pragma once

static bool blit_volume_slice(id<MTLCommandBuffer> cb,id<MTLTexture> src,NSUInteger srcZ,
                              id<MTLTexture> dst,char *err,size_t cap) {
    id<MTLBlitCommandEncoder> bl=bs_metal_blit(cb,"Scene3D plume loop copy",err,cap);
    if (!bl) return false;
    [bl copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,srcZ)
             sourceSize:MTLSizeMake(dst.width,dst.height,dst.depth)
              toTexture:dst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    [bl endEncoding];
    return true;
}

static bool dispatch_blend_fire(id<MTLCommandBuffer> cb,id<MTLTexture> a,id<MTLTexture> b,
                                id<MTLTexture> dst,float w,uint32_t zOff,char *err,size_t cap) {
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D plume loop blend",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:kernel[Blend]];
    [ce setBytes:&w length:sizeof(w) atIndex:0];
    [ce setBytes:&zOff length:sizeof(zOff) atIndex:1];
    [ce setTexture:a atIndex:0];
    [ce setTexture:b atIndex:1];
    [ce setTexture:dst atIndex:2];
    [ce dispatchThreads:MTLSizeMake(a.width,a.height,a.depth) threadsPerThreadgroup:MTLSizeMake(4,4,4)];
    [ce endEncoding];
    return true;
}

static bool refine_plume_half(id<MTLCommandBuffer> cb,BsTrace *frame,BsPlumeSlot *sl,BsFireBox *box,
                              State *a,State *b,int halfIdx,char *err,size_t cap) {
    if (sl->renderMode > 0) {
        return bs_aether_shade(cb, &(BsAetherShadeSpec){
            .frame = frame, .box = box, .au = &sl->aetherUni, .shape = sl->shape,
            .flowA = a->flow, .flowB = b->flow, .gasA = a->gas, .gasB = b->gas,
            .restA0 = a->restA, .restB0 = a->restB, .restA1 = b->restA, .restB1 = b->restB,
            .bodyA = a->skin, .bodyB = b->skin, .volume = sl->volume, .scatter = sl->scatter,
            .lights = sl->lights, .halfIdx = halfIdx, .doLight = false,
        }, err, cap);
    }
    return run(cb,sl,Refine,box,@[a->flow,b->flow,a->gas,b->gas,sl->volume,
                                  a->restA,a->restB,b->restA,b->restB],err,cap);
}

static bool capture_loop_branch(id<MTLCommandBuffer> cb,BsTrace *frame,BsPlumeSlot *sl,BsFireBox *box,
                                State *ab,State *bb,int halfIdx,float fracB,bool saveCoarse,
                                char *err,size_t cap) {
    MTLSize halfSz=MTLSizeMake(sl->volume.width,sl->volume.height,sl->volume.depth/2);
    if (!image(&g_loopA,halfSz,sl->volume.pixelFormat) || !image(&g_loopB,halfSz,sl->volume.pixelFormat)) {
        bs_err_set(err,cap,"Scene3D plume loop scratch allocation failed");
        return false;
    }
    if (!refine_plume_half(cb,frame,sl,box,ab,bb,halfIdx,err,cap) ||
        !blit_volume_slice(cb,sl->volume,(NSUInteger)halfIdx*halfSz.depth,g_loopB,err,cap))
        return false;
    if (!saveCoarse) return true;
    MTLSize csz=bs_plume_cell_count(box);
    if (!image(&g_loopCoarseA,csz,MTLPixelFormatRGBA16Float) ||
        !image(&g_loopSkinB,csz,MTLPixelFormatRGBA16Float) ||
        !image(&g_loopSkin,csz,MTLPixelFormatRGBA16Float)) {
        bs_err_set(err,cap,"Scene3D plume loop scratch allocation failed");
        return false;
    }
    if (!dispatch_blend_fire(cb,ab->skin,bb->skin,g_loopSkinB,fracB,0u,err,cap)) return false;
    if (sl->renderMode==0) {
        if (!image(&g_loopGasB,csz,MTLPixelFormatRGBA16Float) ||
            !image(&g_loopGas,csz,MTLPixelFormatRGBA16Float)) {
            bs_err_set(err,cap,"Scene3D plume loop scratch allocation failed");
            return false;
        }
        if (!dispatch_blend_fire(cb,ab->gas,bb->gas,g_loopGasB,fracB,0u,err,cap)) return false;
    }
    return true;
}

static bool blend_loop_coarse(id<MTLCommandBuffer> cb,id<MTLTexture> a0,id<MTLTexture> a1,float fracA,
                              id<MTLTexture> branchB,float weightB,id<MTLTexture> dst,
                              char *err,size_t cap) {
    return dispatch_blend_fire(cb,a0,a1,g_loopCoarseA,fracA,0u,err,cap) &&
           dispatch_blend_fire(cb,g_loopCoarseA,branchB,dst,weightB,0u,err,cap);
}
