// Private to shader_custom_mac.m, after BmCustomUni.
#pragma once

/// A linear plate may sample a 3D density grid and its lighting at texture
/// indices 0 and 1. Both prepasses run on the plate's command buffer.
/// Only storage is reused; a seek has exactly the same inputs as playback.
typedef struct {
    id<MTLComputePipelineState> density, light;
    id<MTLTexture> field, illumination;
} BsVolume;

static id<MTLTexture> volume_grid(id<MTLDevice> device, MTLPixelFormat format) {
    MTLTextureDescriptor *desc = [MTLTextureDescriptor new];
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = format;
    desc.width = 160;
    desc.height = 96;
    desc.depth = 128;
    desc.mipmapLevelCount = 8;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [device newTextureWithDescriptor:desc];
}

static bool volume_create(BsVolume *v, id<MTLDevice> device, NSString *source,
                          NSString *entry, char *err, size_t cap) {
    NSString *const names[2] = {
        [entry stringByAppendingString:@"_density"],
        [entry stringByAppendingString:@"_light"],
    };
    id<MTLComputePipelineState> pipes[2] = {nil, nil};
    char detail[BS_ERR_CAP] = {0};
    if (!bs_metal_compile_pipelines(source, "custom-volume", names, 2u, pipes, detail, sizeof(detail))) {
        if (strstr(detail, "missing Metal entry point")) {
            bs_err_set(err, cap, "volume: missing _density or _light kernel");
        } else {
            char msg[BS_ERR_CAP];
            snprintf(msg, sizeof(msg), "volume: cannot compile prepass: %s", detail);
            bs_err_set(err, cap, msg);
        }
        return false;
    }
    v->density = pipes[0];
    v->light = pipes[1];
    v->field = volume_grid(device, MTLPixelFormatRG16Float);
    v->illumination = volume_grid(device, MTLPixelFormatRGBA16Float);
    if (!v->field || !v->illumination) {
        bs_err_set(err, cap, "volume: cannot allocate field textures");
        return false;
    }
    return true;
}

static bool volume_pass(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> kernel,
                        const BmCustomUni *u, id<MTLTexture> input, id<MTLTexture> output,
                        char *err, size_t cap) {
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Volume grid", err, cap);
    if (!ce) return false;
    [ce setComputePipelineState:kernel];
    [ce setBytes:u length:sizeof(*u) atIndex:1];
    if (input) [ce setTexture:input atIndex:0];
    [ce setTexture:output atIndex:input ? 1 : 0];
    [ce dispatchThreads:MTLSizeMake(output.width, output.height, output.depth)
        threadsPerThreadgroup:MTLSizeMake(8, 4, 4)];
    [ce endEncoding];
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Volume pyramid", err, cap);
    if (!blit) return false;
    [blit generateMipmapsForTexture:output];
    [blit endEncoding];
    return true;
}
