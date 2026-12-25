#import "metal_shared.h"
// Layer bounds and single-level isolated ranges. The canvas lock serializes
// both live draws and shutter replays; each transition stays on the GPU.
#import "canvas_internal.h"

#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

bool bs_isolation_select(BsCanvas *cv, uint32_t group, id<MTLCommandBuffer> cb, char *err, size_t cap) {
    BsIsolation *s = &cv->isolation;
    if (s->active == group) return true;
    const uint32_t w = cv->width, h = cv->height;
    if (s->active) {
        // Resample the whole bounded child, including its transparent edges.
        if (!bs_layer_encode_buf(&cv->mattes, cb, s->surface, cv->deep ? cv->film : nil,
                                 cv->deep ? nil : cv->frame.buf, (uint32_t)(cv->frame.bpr / 4u),
                                 w, h, 0, 0, w, h, s->pose, false, nil, err, cap)) return false;
        s->active = 0;
    }
    if (!group) return true;
    if ((uint64_t)w * h > 3840u * 2160u) {
        bs_err_set(err, cap, "isolated canvas exceeds the 4K pixel limit");
        return false;
    }
    if (!bs_canvas_texture_ensure(cv, &s->surface, BS_CANVAS_GROUP)) {
        bs_err_set(err, cap, "failed allocating isolated layer canvas");
        return false;
    }
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = s->surface;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    if (!enc) {
        bs_err_set(err, cap, "failed clearing isolated layer canvas");
        return false;
    }
    [enc endEncoding];
    memcpy(s->pose, s->armed_pose, sizeof(s->pose));
    s->active = group;
    return true;
}

// The device-pixel box a layer's flush can touch: its ink (`fb_bounds`, logical points) and its
// ShaderStamps, padded and clipped to the frame. False when it is empty.
bool bs_canvas_layer_box(uint32_t width, uint32_t height, float scale, bool filtered, bool has_fb_bounds,
                         const float *fb, const float *rects, uint32_t rect_count, bool *sparse, long box[4]) {
    if (!bs_canvas_ink_box(width, height, scale, has_fb_bounds ? fb : NULL, rects, rect_count, box)) return false;
    *sparse = filtered && !rect_count && scale == 1 && (box[2] - box[0]) * (box[3] - box[1])
        < (long)width * height / 2;
    // A filter may read or spread ink anywhere. Include the transparent clear in stamp
    // blits as well as the plan, never stale pixels from the previous layer.
    if (filtered) {
        box[0] = box[1] = 0;
        box[2] = width; box[3] = height;
    }
    return true;
}

// Only a sparse native shutter draw can pass its measured source ink to LayerComp.
// Restrict the inverse map to axis-aligned, positive scales about an in-frame pivot.
bool bs_canvas_shutter_glow(const BsCanvas *cv, id<MTLTexture> src) {
    const float *p = cv->ly_params;
    return cv->deep && cv->blur_on && src == cv->batch_target &&
        !(cv->blur_flags & BS_BLUR_DITHER) && !cv->isolation.armed && !cv->particles.count &&
        !cv->puppet.count && !cv->mesh.count && !cv->sh_count && !cv->tails &&
        p[BS_LY_MATTE] == 0 && p[BS_LY_SIGMA] == 0 && p[BS_LY_BLEND] == 0 && p[BS_LY_AFFINE] == 0 &&
        p[BS_LY_TX] == 0 && p[BS_LY_TY] == 0 && p[BS_LY_ROT] == 0 &&
        p[BS_LY_SX] >= 0.5f && p[BS_LY_SX] <= 2 && p[BS_LY_SY] >= 0.5f && p[BS_LY_SY] <= 2 &&
        p[BS_LY_AX] >= 0 && p[BS_LY_AX] <= cv->width && p[BS_LY_AY] >= 0 && p[BS_LY_AY] <= cv->height;
}

// The effect chain reads the accumulated frame as linear light and
// writes only the FX scratch pair. Resolve once, in place, after the last reader.
// Coverage gates the mix, not the inputs to a spatial filter.
static NSString *bs_msl_canvas_layer_adjustment(void) {
    static const char k_msl[] = {
#embed "shaders/canvas_layer_adjustment.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

bool bs_canvas_adjustment(BsCanvas *cv, id<MTLCommandBuffer> cb, char *err, size_t cap) {
    if (!cv->deep) {
        bs_err_set(err, cap, "an adjustment needs the float canvas");
        return false;
    }
    const uint32_t route = cv->adjust_route;
    const BsMatte *mask = route ? bs_find_matte(&cv->mattes, route >> 2) : NULL;
    if (route && !mask && !(route & 2)) return true;  // Inverted absence covers the whole frame.
    id<MTLTexture> fx = bs_fx_encode(&cv->fx, cb, cv->film, nil, NULL, true, NULL, NULL, NULL, err, cap);
    if (!fx) return false;
    if (fx == cv->film) return true;  // All effects were identities.
    static id<MTLComputePipelineState> pipe;
    if (!pipe) pipe = bs_metal_compile_pipeline([bs_metal_msl_common() stringByAppendingString:bs_msl_canvas_layer_adjustment()],
                                                @"adjust_film", err, cap);
    if (!pipe) return false;
    struct {
        float clear[4];
        uint32_t roi[4];
        float strength;
        uint32_t route, pad[2];
    } p = {
        .strength = cv->adjust_strength, .route = mask ? route : 0
    };
    static_assert(sizeof(p) == 48, "Adjust ABI");
    memcpy(p.clear, cv->adjust_clear, sizeof(p.clear));
    if (mask) memcpy(p.roi, mask->rect, sizeof(p.roi));
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "adjustment", err, cap);
    if (!ce) return false;
    [ce setComputePipelineState:pipe];
    [ce setTexture:fx atIndex:0];
    [ce setTexture:cv->film atIndex:1];
    [ce setBytes:&p length:sizeof(p) atIndex:0];
    if (mask) [ce setBuffer:mask->buf offset:0 atIndex:1];
    else [ce setBytes:p.roi length:sizeof(p.roi) atIndex:1];
    return bs_metal_dispatch(ce, cv->width, cv->height);
}
