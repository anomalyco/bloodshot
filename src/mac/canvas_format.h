// The one place that names the 2D canvas's pixel formats. A pass asks for a texture by the job it
// does (`bs_canvas_texture_ensure` in canvas_internal.h), so a format can change without touching
// the passes. Every role reads back in a shader as linear, premultiplied light.

#ifndef BLOODSHOT_CANVAS_FORMAT_H
#define BLOODSHOT_CANVAS_FORMAT_H

#import <Metal/Metal.h>

typedef enum {
    BS_CANVAS_UI,        // what pkg/ui renders a layer into, and copies of it. Fixed by pkg/ui.
    BS_CANVAS_RASTER,    // a layer drawn by our own pipelines
    BS_CANVAS_GROUP,     // layers composited together; may exceed 1
    BS_CANVAS_FILTERED,  // a layer after its effects; may exceed 1
    BS_CANVAS_SUM,       // the weighted sum of shutter samples
} BsCanvasRole;

// How a finished frame leaves a float canvas: the pixel layout the reader or encoder takes.
typedef enum {
    BS_OUT_BGRA8,   // sRGB codes, for stills, previews and FFmpeg
    BS_OUT_420_8,   // 8-bit video-range Y'CbCr 4:2:0 in two planes, for H.264
    BS_OUT_420_10,  // the same at 10 bits, in the high bits of 16, for HEVC Main10
    BS_OUT_444_16,  // 16-bit video-range A Y' Cb Cr, for ProRes 4444
    BS_OUT_RGB48,   // 16-bit full-range Rec.709 RGB in R16Unorm, for FFmpeg
} BsOutput;

static inline MTLPixelFormat bs_canvas_format(BsCanvasRole role) {
    switch (role) {
    case BS_CANVAS_UI:
    case BS_CANVAS_RASTER: return MTLPixelFormatBGRA8Unorm_sRGB;
    case BS_CANVAS_GROUP: return MTLPixelFormatRGBA16Float;
    case BS_CANVAS_FILTERED:
    case BS_CANVAS_SUM: break;
    }
    return MTLPixelFormatRGBA32Float;
}

// How our passes may use a texture of `role`: all can be read, a raster is drawn into, the rest are
// written by compute.
static inline MTLTextureUsage bs_canvas_usage(BsCanvasRole role) {
    switch (role) {
    case BS_CANVAS_UI: return MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    case BS_CANVAS_RASTER: return MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView | MTLTextureUsageRenderTarget;
    case BS_CANVAS_GROUP: return MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    case BS_CANVAS_FILTERED:
    case BS_CANVAS_SUM: break;
    }
    return MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
}

#endif
