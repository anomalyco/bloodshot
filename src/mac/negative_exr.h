// Float sensor values in film order. The last word is a transport diagnostic
// (variance or flux), NOT opacity. A developed scene is an opaque background
// for the separate ink plane. Never bake display ink into a lighting plate.
#pragma once
#include "linear_exr.h"
#include "err_shared.h"
#include <math.h>
#include <stdlib.h>

static inline bool bs_save_negative(const uint8_t *path, uint64_t n, uint32_t w, uint32_t h,
                                    const void *src, size_t stride, bool wide, char *err, size_t cap) {
    char name[4096];
    if (!src || !w || !h || w > 8192 || h > 8192 || w*h > 8192*4320 ||
        stride < (wide ? 16u : 8u)*w || !path || !n || n >= sizeof(name) || memchr(path,0,n)) {
        bs_err_set(err,cap,"invalid linear negative or EXR path");
        return false;
    }
    memcpy(name,path,n);
    name[n]=0;
    BsLinearExrInfo info = {
        .width=w, .height=h, .compression=BS_LINEAR_EXR_ZIP, .pixel_type=BS_LINEAR_EXR_HALF,
        .has_alpha=true, .channel_count=4, .color_interop_id="lin_rec709_scene",
        .has_chromaticities=true, .chromaticities={.64f,.33f,.30f,.60f,.15f,.06f,.3127f,.3290f}
    };
    BsHalf *pixels=malloc((size_t)4*w*h*sizeof(BsHalf));
    if (!pixels) {
        bs_err_set(err,cap,"EXR negative allocation failed");
        return false;
    }
    if (wide) {
        for (uint32_t y=0;y<h;y++) {
            const float *in=(const float *)((const uint8_t *)src+(size_t)y*stride);
            BsHalf *out=pixels+(size_t)4*y*w;
            for (uint32_t x=0;x<w;x++) {
                const float r=in[4*x], g=in[4*x+1], b=in[4*x+2];
                // Check before narrowing so 65504.5f, Inf and NaN still fail.
                if (!(fabsf(r)<=65504.0f) || !(fabsf(g)<=65504.0f) || !(fabsf(b)<=65504.0f)) {
                    bs_err_set(err,cap,"non-finite or out-of-HALF negative");
                    free(pixels);
                    return false;
                }
                out[4*x]=bs_half_from_float(r);
                out[4*x+1]=bs_half_from_float(g);
                out[4*x+2]=bs_half_from_float(b);
                out[4*x+3]=BS_HALF_ONE;
            }
        }
    } else {
        for (uint32_t y=0;y<h;y++) {
            const BsHalf *in=(const BsHalf *)((const uint8_t *)src+(size_t)y*stride);
            BsHalf *out=pixels+(size_t)4*y*w;
            for (uint32_t x=0;x<w;x++) {
                const BsHalf r=in[4*x], g=in[4*x+1], b=in[4*x+2];
                // Any binary16 with exponent != 0x1f satisfies |v| <= 65504; copy
                // raw words to preserve -0.0 and subnormals bit-for-bit.
                if ((r&0x7c00u)==0x7c00u || (g&0x7c00u)==0x7c00u || (b&0x7c00u)==0x7c00u) {
                    bs_err_set(err,cap,"non-finite or out-of-HALF negative");
                    free(pixels);
                    return false;
                }
                out[4*x]=r;
                out[4*x+1]=g;
                out[4*x+2]=b;
                out[4*x+3]=BS_HALF_ONE;
            }
        }
    }
    bool ok=bs_linear_exr_write(name,&info,pixels,8*w,(size_t)8*w*h,err,cap);
    free(pixels);
    return ok;
}
