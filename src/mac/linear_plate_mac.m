// Linear Rec.709 plate interchange with Metal: one shared, aligned RGBA16Float
// buffer per plate, seen both as the codec's byte rows and as a zero-copy texture.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "linear_plate.h"
#import "metal_shared.h"

#import <CommonCrypto/CommonDigest.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static const BsLinearExrInfo rec709 = {
    .compression = BS_LINEAR_EXR_NONE,
    .pixel_type = BS_LINEAR_EXR_HALF,
    .channel_count = 4,
    .has_alpha = true,
    .layer = "",
    .color_interop_id = "lin_rec709_scene",
    .has_chromaticities = true,
    .chromaticities = {0.64f, 0.33f, 0.30f, 0.60f, 0.15f, 0.06f, 0.3127f, 0.3290f},
};

static bool plate_error(char *err, size_t cap, const char *message) {
    if (err && cap) bs_err_set(err, cap, message);
    return false;
}

bool bs_linear_plate_check(const BsLinearExrInfo *info, char *err, size_t cap) {
    if (!info) return plate_error(err, cap, "missing EXR plate info");
    if (info->color_interop_id[0] &&
        strncmp(info->color_interop_id, rec709.color_interop_id, sizeof(info->color_interop_id)))
        return plate_error(err, cap, "EXR plate colorInteropID must be lin_rec709_scene or absent");
    if (info->has_chromaticities) {
        // Allow rounding to four decimal places, including published variants of D65.
        for (size_t i = 0; i < 8; i++) {
            if (!(fabsf(info->chromaticities[i] - rec709.chromaticities[i]) <= 0.00005f))
                return plate_error(err, cap, "EXR plate chromaticities must match Rec.709 primaries and D65");
        }
    }
    if (err && cap) err[0] = '\0';
    return true;
}

// One layout for buffer-backed textures and texture-to-buffer blits. Dimensions
// have already passed the EXR bounds before allocating either kind of storage.
static id<MTLBuffer> plate_buffer(uint32_t width, uint32_t height, NSUInteger *stride, char *err, size_t cap) {
    id<MTLDevice> dev = bs_metal_device();
    NSUInteger align = [dev minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatRGBA16Float];
    if (!align) {
        plate_error(err, cap, "no Metal device with linear RGBA16Float support");
        return nil;
    }
    if (align < 256) align = 256;
    *stride = ((width * 8u + align - 1) / align) * align;
    id<MTLBuffer> buffer = [dev newBufferWithLength:*stride * height options:MTLResourceStorageModeShared];
    if (!buffer) plate_error(err, cap, "failed allocating shared RGBA16Float plate buffer");
    return buffer;
}

id<MTLTexture> bs_linear_plate_read_layer(const char *path, const char *layer, uint32_t width, uint32_t height,
                                          char *err, size_t cap) {
    BsLinearExrInfo info;
    if (!bs_linear_exr_probe_layer(path, layer, &info, err, cap) || !bs_linear_plate_check(&info, err, cap)) return nil;
    if (info.width != width || info.height != height) {
        if (err && cap)
            snprintf(err, cap, "EXR plate %s is %ux%u, expected %ux%u", info.layer[0] ? info.layer : "top level",
                     info.width, info.height, width, height);
        return nil;
    }

    NSUInteger stride;
    id<MTLBuffer> buffer = plate_buffer(width, height, &stride, err, cap);
    if (!buffer || !bs_linear_exr_read_layer_into(path, layer, &info, buffer.contents, stride, buffer.length, err, cap))
        return nil;
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                   width:width
                                                                                  height:height
                                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> texture = [buffer newTextureWithDescriptor:desc offset:0 bytesPerRow:stride];
    if (!texture) plate_error(err, cap, "failed creating shared RGBA16Float plate texture");
    return texture;
}

id<MTLTexture> bs_linear_plate_read(const char *path, uint32_t width, uint32_t height, char *err, size_t cap) {
    return bs_linear_plate_read_layer(path, NULL, width, height, err, cap);
}

bool bs_linear_plate_write(const char *path, id<MTLTexture> src, char *err, size_t cap) {
    if (!path || !*path) return plate_error(err, cap, "missing EXR plate output path");
    if (!src || src.device != bs_metal_device() || src.textureType != MTLTextureType2D ||
        src.pixelFormat != MTLPixelFormatRGBA16Float || src.sampleCount != 1 || src.framebufferOnly ||
        !(src.usage & MTLTextureUsageShaderRead) ||
        (src.storageMode != MTLStorageModeShared && src.storageMode != MTLStorageModePrivate))
        return plate_error(err, cap, "expected a shader-readable shared or private RGBA16Float 2D texture on the Bloodshot device");
    MTLTextureSwizzleChannels swizzle = src.swizzle;
    if (swizzle.red != MTLTextureSwizzleRed || swizzle.green != MTLTextureSwizzleGreen ||
        swizzle.blue != MTLTextureSwizzleBlue || swizzle.alpha != MTLTextureSwizzleAlpha)
        return plate_error(err, cap, "EXR plate requires unswizzled RGBA channels");
    // Mirror the codec's limits before narrowing dimensions or staging a GPU readback.
    if (!src.width || !src.height || src.width > 8192 || src.height > 8192 || src.width * src.height > 8192 * 4320)
        return plate_error(err, cap, "EXR plate exceeds the 8192-side / 8192x4320 pixel budget");

    BsLinearExrInfo info = rec709;
    info.width = (uint32_t)src.width;
    info.height = (uint32_t)src.height;
    id<MTLBuffer> buffer = src.storageMode == MTLStorageModeShared ? src.buffer : nil;
    NSUInteger stride, offset = 0;
    if (buffer) {
        // A ready linear texture already exposes the exact HALF words, including
        // any offset and row padding chosen by the owner of the buffer.
        offset = src.bufferOffset;
        stride = src.bufferBytesPerRow;
    } else {
        buffer = plate_buffer(info.width, info.height, &stride, err, cap);
        if (!buffer) return false;
        id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
        id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "EXR plate readback", err, cap);
        if (!blit) return false;
        [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(info.width, info.height, 1) toBuffer:buffer destinationOffset:0
        destinationBytesPerRow:stride destinationBytesPerImage:0];
        [blit endEncoding];
        if (!bs_metal_finish(cb, "EXR plate readback failed", err, err ? cap : 0)) return false;
    }
    if (!buffer.contents || offset >= buffer.length) return plate_error(err, cap, "invalid EXR plate buffer");
    return bs_linear_exr_write(path, &info, (const uint8_t *)buffer.contents + offset, stride,
                               buffer.length - offset, err, cap);
}

static void plate_hex(char *hex, const uint8_t digest[CC_SHA256_DIGEST_LENGTH]) {
    static const char alphabet[] = "0123456789abcdef";
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[2 * i] = alphabet[digest[i] >> 4];
        hex[2 * i + 1] = alphabet[digest[i] & 15];
    }
    hex[2 * CC_SHA256_DIGEST_LENGTH] = '\0';
}

bool bs_linear_plate_sha256(id<MTLTexture> src, char hex[65], char *err, size_t cap) {
    if (!hex) return plate_error(err, cap, "missing EXR plate digest destination");
    hex[0] = '\0';
    if (!src || src.device != bs_metal_device() || src.textureType != MTLTextureType2D ||
        src.pixelFormat != MTLPixelFormatRGBA16Float || src.sampleCount != 1 || src.framebufferOnly ||
        !src.width || !src.height)
        return plate_error(err, cap, "expected a readable RGBA16Float 2D texture on the Bloodshot device");
    // A texture made from a shared buffer is already the canonical bytes; every other
    // storage mode takes one blit into an equally padded shared buffer.
    id<MTLBuffer> buffer = src.storageMode == MTLStorageModeShared ? src.buffer : nil;
    NSUInteger stride, offset = 0;
    if (buffer) {
        offset = src.bufferOffset;
        stride = src.bufferBytesPerRow;
    } else {
        if (src.width > 8192 || src.height > 8192)
            return plate_error(err, cap, "EXR plate digest exceeds the 8192-side pixel budget");
        buffer = plate_buffer((uint32_t)src.width, (uint32_t)src.height, &stride, err, cap);
        if (!buffer) return false;
        id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
        id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "EXR plate digest readback", err, cap);
        if (!blit) return false;
        [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(src.width, src.height, 1) toBuffer:buffer destinationOffset:0
        destinationBytesPerRow:stride destinationBytesPerImage:0];
        [blit endEncoding];
        if (!bs_metal_finish(cb, "EXR plate digest readback failed", err, err ? cap : 0)) return false;
    }
    if (!buffer.contents || !stride) return plate_error(err, cap, "invalid EXR plate buffer for the digest");
    size_t row = (size_t)src.width * 8u;
    if (row > stride || offset > buffer.length || (size_t)src.height > (buffer.length - offset) / stride)
        return plate_error(err, cap, "EXR plate buffer is too small for the canonical rows");
    CC_SHA256_CTX ctx;
    bool ok = CC_SHA256_Init(&ctx) != 0;
    for (size_t y = 0; ok && y < (size_t)src.height; y++)
        ok = CC_SHA256_Update(&ctx, (const uint8_t *)buffer.contents + offset + y * stride, (CC_LONG)row) != 0;
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    if (!ok || !CC_SHA256_Final(digest, &ctx)) return plate_error(err, cap, "failed hashing the EXR plate pixels");
    plate_hex(hex, digest);
    if (err && cap) err[0] = '\0';
    return true;
}

#pragma GCC visibility pop
