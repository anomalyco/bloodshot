// The layer-effect registry and compute runner. No intermediate sRGB encodes or CPU readbacks.
#import "canvas_internal.h"

#include <math.h>
#include <pthread.h>

#pragma GCC visibility push(hidden)

// Stable tags on the wire; keep this the only list of effects.
#define BS_FX_REGISTRY(X) \
    X(1, gaussian_blur)         \
    X(2, invert)                \
    X(3, chroma_key)            \
    X(4, luma_key)              \
    X(5, grade)                 \
    X(6, fractal_noise)         \
    X(7, turbulent_displace)    \
    X(8, project)               \
    X(9, matte_cleanup)         \
    X(10, glow)                 \
    X(11, mask)                 \
    X(12, directional_blur)     \
    X(13, frame)                \
    X(14, drop_shadow)         \
    X(15, lut)                  \
    X(16, film_grain)           \
    X(17, light_wrap)           \
    X(18, surface)              \
    X(19, hsl_secondary)

typedef bool BsFxKernel(BsFx *, const float *);
#define DECLARE(tag, name) extern BsFxKernel bs_fx_##name;
BS_FX_REGISTRY(DECLARE)
#undef DECLARE
#define REGISTER(tag, name) [tag] = bs_fx_##name,
static BsFxKernel *const kKernels[] = { BS_FX_REGISTRY(REGISTER) };
#undef REGISTER

// Pure source-local filters (independent of backdrop, pose and surface bank).
// Keep masks, relighting, surface warps and compositing live at every tap.
static bool fx_is_source_local(BsFxKernel *kernel) {
    return kernel == bs_fx_gaussian_blur || kernel == bs_fx_matte_cleanup ||
           kernel == bs_fx_grade || kernel == bs_fx_lut ||
           kernel == bs_fx_chroma_key || kernel == bs_fx_luma_key ||
           kernel == bs_fx_invert || kernel == bs_fx_hsl_secondary ||
           kernel == bs_fx_film_grain || kernel == bs_fx_directional_blur;
}

uint32_t bs_fx_picture_prefix(const BsFxStack *stack) {
    uint32_t end = 0;
    for (uint32_t i = 0; i < stack->count; i++) {
        const float *p = stack->words[i];
        BsFxKernel *kernel = kKernels[(uint32_t)p[0]];
        if (!fx_is_source_local(kernel)) break;
        end = i + 1;
    }
    return end;
}

bool bs_fx_background_safe(const float *words, uint64_t len) {
    if (!len) return true;
    const bool weighted = len % (BS_FX_STRIDE + 1) == 0;
    const uint64_t count = len / (weighted ? BS_FX_STRIDE + 1 : BS_FX_STRIDE);
    if (!words || (!weighted && len % BS_FX_STRIDE) || count > BS_FX_MAX) return false;
    for (uint64_t i = 0; i < count; i++) {
        const float tag = words[i * BS_FX_STRIDE];
        if (!isfinite(tag) || tag < 1 || tag >= sizeof(kKernels) / sizeof(*kKernels) || tag != floorf(tag))
            return false;
        if (!fx_is_source_local(kKernels[(uint32_t)tag])) return false;
    }
    return true;
}

void bs_fx_filtered_reset(BsFiltered *pool, bool release) {
    pool->count = 0;
    pool->active = -1;
    pool->keep = pool->resume = 0;
    for (unsigned i = 0; i < BS_FILTERED_SLOTS; i++) {
        pool->slots[i].len = 0;
        pool->slots[i].valid = false;
        pool->slots[i].draw = nil;
        if (release) pool->slots[i].texture = nil;
    }
}

bool bs_fx_set(BsFxStack *stack, const float *words, uint64_t len, char *err, size_t cap) {
    if (!len) {
        stack->count = 0;
        stack->picture.active = -1;
        stack->picture.keep = stack->picture.resume = 0;
        stack->reads_backdrop = false;
        stack->sparse = false;
        stack->surfaces.armed = false;
        return true;
    }
    // A full grade uses every word. The optional weight suffix makes 17*N words
    // instead of 16*N; these lengths cannot collide for stacks of 1..16 effects.
    static_assert(BS_FX_MAX <= BS_FX_STRIDE);
    const bool weighted = len % (BS_FX_STRIDE + 1) == 0;
    const uint64_t count = len / (weighted ? BS_FX_STRIDE + 1 : BS_FX_STRIDE);
    if (!words || (!weighted && len % BS_FX_STRIDE) || count > BS_FX_MAX) {
        bs_err_set(err, cap, "invalid layer effect stack length");
        return false;
    }
    const uint64_t body = count * BS_FX_STRIDE;
    for (uint64_t i = 0; i < body; i++) {
        const float v = words[i];
        if (!isfinite(v)) {
            bs_err_set(err, cap, "non-finite layer effect parameter");
            return false;
        }
        if (i % BS_FX_STRIDE == 0 && (v < 1 || v >= sizeof(kKernels) / sizeof(*kKernels)
                                     || v != floorf(v) || !kKernels[(uint32_t)v])) {
            bs_err_set(err, cap, "unknown layer effect tag");
            return false;
        }
    }
    // Stage into locals so any rejection leaves the prior stack untouched.
    const bool prev_armed = stack->surfaces.armed;
    bool reads_backdrop = false;
    bool armed = false;
    float amount[BS_FX_MAX];
    bool ok = true;
    for (uint64_t i = 0; i < count; i++) {
        const float *p = words + i * BS_FX_STRIDE;
        const float w = weighted ? words[body + i] : 1;
        BsFxKernel *kernel = kKernels[(uint32_t)p[0]];
        const bool mixable = kernel == bs_fx_grade || kernel == bs_fx_glow || kernel == bs_fx_hsl_secondary;
        if (!(w >= 0 && w <= 1) || (w != 1 && !mixable)) {
            bs_err_set(err, cap, "invalid effect mix");
            ok = false;
            break;
        }
        if (kernel == bs_fx_lut) {
            if (p[1] < 0 || p[1] >= BS_FX_LUTS || p[1] != floorf(p[1]) ||
                p[2] < 0 || p[2] > 1 || (p[3] != 0 && p[3] != 1)) {
                bs_err_set(err, cap, "invalid LUT slot, strength or space");
                ok = false;
                break;
            }
            if (!stack->luts[(unsigned)p[1]].table) {
                bs_err_set(err, cap, "unbound LUT slot");
                ok = false;
                break;
            }
        }
        if (kernel == bs_fx_light_wrap) reads_backdrop = true;
        if (kernel == bs_fx_surface) {
            if (!bs_fx_bind_surface(&stack->surfaces, p, err, cap)) {
                ok = false;
                break;
            }
            armed = true;
        }
        amount[i] = w;
    }
    if (!ok) {
        stack->surfaces.armed = prev_armed;
        return false;
    }
    stack->picture.active = -1;
    stack->picture.keep = stack->picture.resume = 0;
    stack->reads_backdrop = reads_backdrop;
    stack->sparse = false;
    stack->surfaces.armed = armed;
    memcpy(stack->amount, amount, count * sizeof(*amount));
    memcpy(stack->words, words, body * sizeof(*words));
    stack->count = (uint32_t)count;
    return true;
}

// One lock for lazy kernel compilation across both callers. Each caller retains its own
// ping-pong pair: different command queues must not reuse each other's in-flight textures.
static pthread_mutex_t g_fx_mu = PTHREAD_MUTEX_INITIALIZER;

static bool fx_pose_bounds_safe(const float *pose) {
    if (!pose) return false;
    const float sigma = isfinite(pose[BS_LY_SIGMA]) ? pose[BS_LY_SIGMA] : 0.0f;
    if (sigma >= 0.3f) return false;
    // Non-identity affine layers derive their float inverse pivot from rx0..rx1 in ly_make_plan;
    // keep their LayerComp bounds full-canvas so subpixel rounding stays bit-identical.
    if (pose[BS_LY_AFFINE] != 0.0f) {
        return pose[BS_LY_TX] == 0.0f && pose[BS_LY_TY] == 0.0f &&
               pose[BS_LY_XX] == 1.0f && pose[BS_LY_XY] == 0.0f &&
               pose[BS_LY_YX] == 0.0f && pose[BS_LY_YY] == 1.0f;
    }
    return true;
}

id<MTLTexture> bs_fx_encode(BsFxStack *stack, id<MTLCommandBuffer> cb, id<MTLTexture> src,
                            id<MTLTexture> backdrop, const float *pose,
                            bool barrier, id<MTLBuffer> __strong *glow_ink,
                            long out_box[4], bool *out_bounded, char *err, size_t cap) {
    if (out_bounded) *out_bounded = false;
    BsFx fx = { .stack = stack, .cb = cb, .src = src, .backdrop = backdrop, .pose = pose,
                .barrier = barrier, .err = err, .cap = cap };
    pthread_mutex_lock(&g_fx_mu);
    BsFiltered *picture = &stack->picture;
    const bool allow_bounds = out_box && out_bounded && !picture->keep && fx_pose_bounds_safe(pose);
    for (uint32_t i = picture->resume; i < stack->count; i++) {
        fx.amount = stack->amount[i];
        if (fx.amount == 0) continue;
        const float *p = stack->words[i];
        BsFxKernel *kernel = kKernels[(uint32_t)p[0]];
        // Only surface sets proven bounds; light_wrap, grade and final gaussian_blur preserve/grow them.
        if (kernel != bs_fx_surface && kernel != bs_fx_gaussian_blur &&
            kernel != bs_fx_light_wrap && kernel != bs_fx_grade) {
            fx.has_bounds = false;
        }
        fx.can_crop_final = allow_bounds && (i + 1 == stack->count);
        fx.uses_ink = kernel == bs_fx_glow || kernel == bs_fx_drop_shadow;
        fx.shutter_glow = glow_ink && stack->count == 1 && kernel == bs_fx_glow;
        if (!kernel(&fx, p)) {
            fx.src = nil;
            break;
        }
        if (i + 1 == picture->keep && picture->active >= 0 && picture->active < BS_FILTERED_SLOTS) {
            BsFilteredSlot *rec = &picture->slots[picture->active];
            unsigned slot = fx.src == stack->scratch[0] ? 0 : 1;
            if (fx.src == stack->scratch[slot]) {
                stack->scratch[slot] = rec->texture;
                rec->texture = fx.src;
                rec->draw = cb;
            } else {
                picture->keep = 0;
            }
        }
    }
    if (fx.src && allow_bounds && fx.has_bounds && fx.bounds[2] > fx.bounds[0] && fx.bounds[3] > fx.bounds[1]) {
        memcpy(out_box, fx.bounds, sizeof(fx.bounds));
        *out_bounded = true;
    }
    // The allocation persists, but only this encode can certify its contents.
    // A glow + shadow shares the reduction privately and never bounds LayerComp.
    if (glow_ink) *glow_ink = fx.src && fx.shutter_glow && fx.bounded ? stack->ink : nil;
    pthread_mutex_unlock(&g_fx_mu);
    return fx.src;
}

id<MTLTexture> bs_fx_target(BsFx *fx) {
    const int next = fx->src == fx->stack->scratch[0] ? 1 : 0;
    id<MTLTexture> __strong *dst = &fx->stack->scratch[next];
    if (!*dst || (*dst).width != fx->src.width || (*dst).height != fx->src.height) {
        // Half precision loses dark codes to 1 - RGB and energy in wide impulse tails.
        if (!bs_metal_device().supports32BitFloatFiltering) {
            bs_err_set(fx->err, fx->cap, "layer effects require 32-bit float texture filtering");
            return nil;
        }
        *dst = bs_metal_texture(MTLPixelFormatRGBA32Float, (uint32_t)fx->src.width, (uint32_t)fx->src.height,
                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1);
        if (!*dst) {
            bs_err_set(fx->err, fx->cap, "failed allocating layer effect texture");
            return nil;
        }
    }
    return *dst;
}

bool bs_fx_pass(BsFx *fx, id<MTLComputePipelineState> __strong *pipeline, NSString *source,
                NSString *entry, const void *params, size_t bytes, NSUInteger w, NSUInteger h) {
    return bs_fx_dispatch(fx, pipeline, source, entry, params, bytes, w, h, fx->src, nil, nil);
}

bool bs_fx_dispatch(BsFx *fx, id<MTLComputePipelineState> __strong *pipeline, NSString *source,
                    NSString *entry, const void *params, size_t bytes, NSUInteger w, NSUInteger h,
                    id<MTLTexture> src, id<MTLTexture> dst, id<MTLTexture> mask) {
    const bool advance = !dst;
    id<MTLTexture> bounds = dst ?: fx->src;
    if (!src || !w || !h || w > bounds.width || h > bounds.height || bytes > 4096 || (bytes && !params)) {
        bs_err_set(fx->err, fx->cap, "invalid layer effect dispatch or constants");
        return false;
    }
    if (!*pipeline) *pipeline = bs_metal_compile_pipeline(source, entry, fx->err, fx->cap);
    if (!*pipeline) return false;
    if (advance) {
        dst = bs_fx_target(fx);
        if (!dst) return false;
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(fx->cb, entry.UTF8String, fx->err, fx->cap);
    if (!ce) return false;
    if (fx->barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    fx->barrier = false;
    [ce setComputePipelineState:*pipeline];
    [ce setTexture:src atIndex:0];
    [ce setTexture:dst atIndex:1];
    if (mask) [ce setTexture:mask atIndex:2];
    if (bytes) [ce setBytes:params length:bytes atIndex:0];
    if (fx->bounded) {
        [ce setBuffer:fx->stack->ink offset:0 atIndex:1];
    } else if (fx->uses_ink) {
        const uint32_t full[4] = {0};
        [ce setBytes:full length:sizeof(full) atIndex:1];
    }
    if (!bs_metal_dispatch(ce, w, h)) return false;
    if (advance) fx->src = dst;
    return true;
}
