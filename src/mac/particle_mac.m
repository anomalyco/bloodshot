#import "metal_shared.h"
// Instanced, round-ended sprites drawn directly over the current offscreen UI flush, before
// ShaderStamp and LayerComp. The sRGB attachment blends linear premultiplied light. Camera,
// sprite diameter and streak length use logical points; only the edge filter is in pixels.
#import "particle_internal.h"
#import "canvas_format.h"
#import "particle_eval.h"
#import "particle_force.h"

#include <math.h>

#pragma GCC visibility push(hidden)

enum {
    BS_PARTICLE_STRIDE = 64,
    // Hoist per-instance force integration into a 1x compute pre-pass once multi-span physics
    // exceeds the extra private-buffer round-trip; smaller or fewer-span draws are tiler-bound.
    BS_PARTICLE_FORCE_PREPASS_MIN_COUNT = 8192,
    BS_PARTICLE_FORCE_PREPASS_MIN_SPANS = 8,
};

static NSString *bs_msl_particle(void) {
    static const char k_msl[] = {
#embed "shaders/particle.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// Only the canvas calls these functions, under g_cv_mu. A CPU-only scene never compiles
// a procedural vertex program. All paths share the same geometry and fragment.
static id<MTLLibrary> particle_library(uint32_t gpu, char *err, size_t cap) {
    static id<MTLLibrary> libraries[3];
    if (libraries[gpu]) return libraries[gpu];
    NSError *error = nil;
    NSString *src = gpu ? [bs_msl_particle() stringByAppendingString:kParticleEvalMsl] : bs_msl_particle();
    if (gpu == 2) src = [src stringByAppendingString:kParticleForceMsl];
    libraries[gpu] = [bs_metal_device() newLibraryWithSource:src options:nil error:&error];
    if (!libraries[gpu]) bs_err_set_ns(err, cap, "compiling particle Metal shaders", error);
    return libraries[gpu];
}

static id<MTLComputePipelineState> particle_forced_compute(char *err, size_t cap) {
    static id<MTLComputePipelineState> cso;
    if (cso) return cso;
    id<MTLLibrary> lib = particle_library(2u, err, cap);
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"particle_forced_eval"];
    if (!fn) {
        bs_err_set(err, cap, "missing particle_forced_eval compute function");
        return nil;
    }
    NSError *error = nil;
    cso = [bs_metal_device() newComputePipelineStateWithFunction:fn error:&error];
    if (!cso) bs_err_set_ns(err, cap, "creating particle compute pipeline", error);
    return cso;
}

static id<MTLRenderPipelineState> particle_pipeline(uint32_t additive, uint32_t gpu, char *err, size_t cap) {
    static id<MTLRenderPipelineState> pipelines[6];
    const uint32_t index = gpu * 2u + additive;
    if (pipelines[index]) return pipelines[index];
    id<MTLLibrary> lib = particle_library(gpu, err, cap);
    if (!lib) return nil;
    id<MTLDevice> device = bs_metal_device();
    NSError *error = nil;
    MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
    NSString *vertex = gpu == 2 ? @"particle_forced" : gpu ? @"particle_generated" : @"particle_quad";
    desc.vertexFunction = [lib newFunctionWithName:vertex];
    desc.fragmentFunction = [lib newFunctionWithName:@"particle_ink"];
    if (!desc.vertexFunction || !desc.fragmentFunction) {
        bs_err_set(err, cap, "missing particle vertex or fragment function");
        return nil;
    }
    MTLRenderPipelineColorAttachmentDescriptor *color = desc.colorAttachments[0];
    color.pixelFormat = bs_canvas_format(BS_CANVAS_RASTER);
    color.blendingEnabled = YES;
    color.sourceRGBBlendFactor = color.sourceAlphaBlendFactor = MTLBlendFactorOne;
    color.destinationRGBBlendFactor = color.destinationAlphaBlendFactor =
        additive ? MTLBlendFactorOne : MTLBlendFactorOneMinusSourceAlpha;
    pipelines[index] = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipelines[index]) bs_err_set_ns(err, cap, "creating particle pipeline", error);
    return pipelines[index];
}

bool bs_particles_upload(BsParticles *pass, const void *instances, uint64_t instance_count,
                         const float *camera, uint64_t camera_len, float streak_s,
                         uint32_t additive, uint64_t capacity, const BsParticleEmitter *emitter,
                         uint64_t emitter_count, char *err, size_t cap) {
    const bool gpu = emitter_count != 0;
    if ((gpu ? (!emitter || emitter_count != 1 || instance_count) : (!instances || !instance_count)) ||
        capacity > BS_PARTICLE_INSTANCES || pass->count >= BS_PARTICLE_DRAWS ||
        !camera || camera_len < 5 || additive > 1 || !isfinite(streak_s) || streak_s < 0 || streak_s > 60) {
        bs_err_set(err, cap, "invalid particle draw or budget");
        return false;
    }
    if (gpu && (emitter->spans > BS_PARTICLE_SPANS || (emitter->spans && emitter->sample_ns < emitter->elapsed))) {
        bs_err_set(err, cap, "invalid particle force interval count or source clock");
        return false;
    }
    if (gpu && (!emitter->count || !emitter->life || emitter->shorten > emitter->life ||
                emitter->burst > emitter->count || emitter->rate > 100000000 ||
                (emitter->count > emitter->burst && (!emitter->rate || emitter->remainder >= emitter->rate)))) {
        bs_err_set(err, cap, "invalid particle emitter window");
        return false;
    }
    for (int i = 0; i < 5; ++i) {
        if (!isfinite(camera[i]) || fabsf(camera[i]) > 1e12f || (i == 4 && camera[i] <= 0)) {
            bs_err_set(err, cap, "invalid particle camera");
            return false;
        }
    }
    const BsParticleDraw *prev = pass->count ? &pass->draws[pass->count - 1] : NULL;
    // GPU jobs consume the shared draw/candidate budget but occupy no instance slots.
    const uint64_t count = gpu ? emitter->count : instance_count;
    const uint32_t total = prev ? prev->total : 0;
    const uint32_t first = prev ? prev->first + (prev->emitter.count ? 0 : prev->count) : 0;
    if (count > BS_PARTICLE_INSTANCES - total || count > capacity || (!gpu && first > capacity - count)) {
        bs_err_set(err, cap, "particle instance slice exceeds budget");
        return false;
    }
    // The first slice reserves the frame's candidate count, so growing never loses earlier draws.
    if (!gpu && pass->instances.length < capacity * BS_PARTICLE_STRIDE) {
        if (first) {
            bs_err_set(err, cap, "particle capacity changed during a flush");
            return false;
        }
        NSUInteger slots = 256;
        while (slots < capacity) slots *= 2;
        if (!bs_shared_buf_ensure(&pass->instances, slots * BS_PARTICLE_STRIDE)) {
            bs_err_set(err, cap, "allocating particle instance buffer");
            return false;
        }
    }
    BsParticleDraw *draw = &pass->draws[pass->count++];
    if (gpu) {
        draw->emitter = *emitter;
    } else {
        draw->emitter.count = 0;
        memcpy((uint8_t *)pass->instances.contents + first * BS_PARTICLE_STRIDE, instances, count * BS_PARTICLE_STRIDE);
    }
    draw->total = total + (uint32_t)count;
    draw->first = first;
    draw->count = (uint32_t)count;
    draw->additive = additive;
    draw->streak_s = streak_s;
    memcpy(draw->camera, camera, sizeof(draw->camera));
    return true;
}

bool bs_particles_encode(BsParticles *pass, id<MTLCommandBuffer> cb, id<MTLTexture> target,
                         float scale, char *err, size_t cap) {
    if (target.pixelFormat != bs_canvas_format(BS_CANVAS_RASTER) || target.sampleCount != 1 ||
        !isfinite(scale) || scale <= 0 || scale > 16) {
        bs_err_set(err, cap, "unexpected particle render target or scale");
        return false;
    }
    uint32_t forced_off[BS_PARTICLE_DRAWS];
    uint64_t forced_total = 0;
    for (uint32_t i = 0; i < pass->count; ++i) {
        const BsParticleDraw *draw = &pass->draws[i];
        if (draw->emitter.count >= BS_PARTICLE_FORCE_PREPASS_MIN_COUNT &&
            draw->emitter.spans >= BS_PARTICLE_FORCE_PREPASS_MIN_SPANS) {
            forced_off[i] = (uint32_t)forced_total;
            forced_total += ((uint64_t)draw->count + 3uLL) & ~3uLL; // 256-byte aligned slice
        } else {
            forced_off[i] = UINT32_MAX;
        }
    }
    bool use_forced = false;
    if (forced_total > 0) {
        const NSUInteger need = (NSUInteger)(forced_total * BS_PARTICLE_STRIDE);
        if (!pass->forced || pass->forced.length < need) {
            NSUInteger slots = BS_PARTICLE_FORCE_PREPASS_MIN_COUNT;
            while (slots < forced_total) slots *= 2;
            id<MTLBuffer> buf = [bs_metal_device() newBufferWithLength:slots * BS_PARTICLE_STRIDE
                                                               options:MTLResourceStorageModePrivate];
            if (buf) pass->forced = buf;
        }
        char ign[BS_ERR_CAP];
        id<MTLComputePipelineState> cso = pass->forced && pass->forced.length >= need
            ? particle_forced_compute(ign, sizeof(ign)) : nil;
        if (cso) {
            id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "particle force", err, cap);
            if (!ce) return false;
            [ce setComputePipelineState:cso];
            for (uint32_t i = 0; i < pass->count; ++i) {
                if (forced_off[i] == UINT32_MAX) continue;
                const BsParticleDraw *draw = &pass->draws[i];
                const float *c = draw->camera;
                const float params[8] = { c[0], c[1], c[2] * scale, c[3] * scale,
                                          c[4] * scale, draw->streak_s, 2.0f / target.width, -2.0f / target.height };
                [ce setBuffer:pass->forced offset:(NSUInteger)forced_off[i] * BS_PARTICLE_STRIDE atIndex:0];
                [ce setBytes:params length:sizeof(params) atIndex:1];
                [ce setBytes:&draw->emitter length:sizeof(draw->emitter) atIndex:2];
                [ce dispatchThreads:MTLSizeMake(draw->count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [ce endEncoding];
            use_forced = true;
        }
    }
    MTLRenderPassDescriptor *desc = [MTLRenderPassDescriptor renderPassDescriptor];
    desc.colorAttachments[0].texture = target;
    desc.colorAttachments[0].loadAction = MTLLoadActionLoad;
    desc.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:desc];
    if (!enc) {
        bs_err_set(err, cap, "creating particle render encoder");
        return false;
    }
    id<MTLBuffer> bound_buf = nil;
    for (uint32_t i = 0; i < pass->count; ++i) {
        const BsParticleDraw *draw = &pass->draws[i];
        const bool gpu = draw->emitter.count != 0;
        const bool pre = use_forced && forced_off[i] != UINT32_MAX;
        const uint32_t path = pre ? 0 : (gpu ? (draw->emitter.spans ? 2 : 1) : 0);
        id<MTLRenderPipelineState> pipeline = particle_pipeline(draw->additive, path, err, cap);
        if (!pipeline) {
            [enc endEncoding];
            return false;
        }
        const float *c = draw->camera;
        const float params[8] = { c[0], c[1], c[2] * scale, c[3] * scale,
                                  c[4] * scale, draw->streak_s, 2.0f / target.width, -2.0f / target.height };
        [enc setRenderPipelineState:pipeline];
        if (path == 0) {
            id<MTLBuffer> buf = pre ? pass->forced : pass->instances;
            if (bound_buf != buf) {
                [enc setVertexBuffer:buf offset:0 atIndex:0];
                bound_buf = buf;
            }
        } else {
            const size_t bytes = path == 2 ? sizeof(draw->emitter) : offsetof(BsParticleEmitter, spans);
            [enc setVertexBytes:&draw->emitter length:bytes atIndex:2];
        }
        [enc setVertexBytes:params length:sizeof(params) atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4
               instanceCount:draw->count baseInstance:pre ? forced_off[i] : (gpu ? 0 : draw->first)];
    }
    [enc endEncoding];
    return true;
}
