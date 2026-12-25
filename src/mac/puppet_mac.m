// Rasterize one indexed, deformed layer on the current flush's command buffer.
// Shared vertex indices give both triangles exactly the same endpoints; Metal's
// edge ownership rule covers a common edge once. No per-pixel triangle search.
#import "puppet_internal.h"

#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

// Mirrors src/stage/puppet.blood. Indices address only this layer's slice.
enum { BS_PUPPET_VERTICES = 65536, BS_PUPPET_TRIANGLES = 131072 };

static NSString *const kPuppetMsl = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Varying { float4 position [[position]]; float2 uv; };\n"
"vertex Varying puppet_vertex(uint id [[vertex_id]], device const float4 *vertices [[buffer(0)]],\n"
"                             constant float2 &invSize [[buffer(1)]]) {\n"
"    const float4 v = vertices[id];\n"
"    const float2 xy = v.xy * invSize * float2(2, -2) + float2(-1, 1);\n"
"    return {float4(xy, 0, 1), v.zw * invSize};\n"
"}\n"
"fragment float4 puppet_fragment(Varying in [[stage_in]], texture2d<float> layer [[texture(0)]]) {\n"
"    constexpr sampler linear(coord::normalized, address::clamp_to_zero, filter::linear);\n"
"    return layer.sample(linear, in.uv, level(0.0f));\n"
"}\n";

// The canvas mutex protects both compilation and the retained per-size resources.
static id<MTLRenderPipelineState> puppet_pipeline(char *err, size_t cap) {
    static id<MTLRenderPipelineState> pipeline;
    if (pipeline) return pipeline;
    NSError *error = nil;
    id<MTLDevice> device = bs_metal_device();
    id<MTLLibrary> library = [device newLibraryWithSource:kPuppetMsl options:nil error:&error];
    if (!library) {
        bs_err_set_ns(err, cap, "compiling puppet shaders", error);
        return nil;
    }
    MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [library newFunctionWithName:@"puppet_vertex"];
    desc.fragmentFunction = [library newFunctionWithName:@"puppet_fragment"];
    if (!desc.vertexFunction || !desc.fragmentFunction) {
        bs_err_set(err, cap, "missing puppet vertex or fragment function");
        return nil;
    }
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipeline) bs_err_set_ns(err, cap, "creating puppet render pipeline", error);
    return pipeline;
}

bool bs_puppet_upload(BsPuppet *pass, const float *xyuv, uint64_t vertices,
                      const uint32_t *indices, uint64_t count, char *err, size_t cap) {
    if (pass->count || !xyuv || !indices || vertices < 3 || vertices > BS_PUPPET_VERTICES ||
        !count || count % 3 || count > BS_PUPPET_TRIANGLES * 3) {
        bs_err_set(err, cap, "invalid puppet geometry or duplicate layer warp");
        return false;
    }
    for (uint64_t i = 0; i < vertices * 4; ++i) {
        if (!isfinite(xyuv[i]) || fabsf(xyuv[i]) > 1048576.0f) {
            bs_err_set(err, cap, "puppet coordinates out of range");
            return false;
        }
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (indices[i] >= vertices) {
            bs_err_set(err, cap, "puppet index outside vertex slice");
            return false;
        }
    }
    const size_t vb = vertices * 4 * sizeof(float), ib = count * sizeof(uint32_t);
    if (!bs_shared_buf_ensure(&pass->vertices, vb) || !bs_shared_buf_ensure(&pass->indices, ib)) {
        bs_err_set(err, cap, "allocating puppet mesh buffers");
        return false;
    }
    memcpy(pass->vertices.contents, xyuv, vb);
    memcpy(pass->indices.contents, indices, ib);
    pass->count = (uint32_t)count;
    return true;
}

id<MTLTexture> bs_puppet_encode(BsPuppet *pass, id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                float scale, char *err, size_t cap) {
    if (!src.width || !src.height || !isfinite(scale) || scale <= 0 || scale > 16) {
        bs_err_set(err, cap, "invalid puppet target or scale");
        return nil;
    }
    id<MTLRenderPipelineState> pipeline = puppet_pipeline(err, cap);
    if (!pipeline) return nil;
    if (pass->output.width != src.width || pass->output.height != src.height) {
        pass->output = bs_metal_texture(MTLPixelFormatRGBA16Float, (uint32_t)src.width, (uint32_t)src.height,
                                        MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, 1);
        if (!pass->output) {
            bs_err_set(err, cap, "allocating puppet layer texture");
            return nil;
        }
    }
    MTLRenderPassDescriptor *desc = [MTLRenderPassDescriptor renderPassDescriptor];
    desc.colorAttachments[0].texture = pass->output;
    desc.colorAttachments[0].loadAction = MTLLoadActionClear;
    desc.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    desc.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:desc];
    if (!enc) {
        bs_err_set(err, cap, "creating puppet render encoder");
        return nil;
    }
    // Include ShaderStamp's buffer write when reading its aliased sRGB view.
    if (src.buffer) [enc useResource:src.buffer usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
    const float invSize[] = { scale / src.width, scale / src.height };
    [enc setRenderPipelineState:pipeline];
    [enc setVertexBuffer:pass->vertices offset:0 atIndex:0];
    [enc setVertexBytes:invSize length:sizeof(invSize) atIndex:1];
    [enc setFragmentTexture:src atIndex:0];
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:pass->count indexType:MTLIndexTypeUInt32
                   indexBuffer:pass->indices indexBufferOffset:0];
    [enc endEncoding];
    return pass->output;
}
