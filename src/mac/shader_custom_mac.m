// Custom Metal shader runner: arbitrary MSL compute kernels authored in Blood
// (src/gpu/shader_registry.blood), compiled once and cached by source + entry, then run over one
// rect of a BGRA8 overlay or linear RGBA16F plate.
//
// A kernel sees one uniform, field for field `BmCustomUni` in `shader_custom_internal.h` (mirrored by
// `CUSTOM_MSL_PREAMBLE` in Blood), and has this signature (plus an optional read-only pre-pass
// snapshot at buffer(2), detected by pipeline reflection for race-free spatial displacement):
//
//   kernel void entry(device uchar4 *img [[buffer(0)]],
//                     constant BmCustomUni &u [[buffer(1)]],
//                     uint2 gid [[thread_position_in_grid]])
//
// `gid` is local to the rect: pixel (u.x0 + gid.x, u.y0 + gid.y), index gy * u.stride + gx.
// Bytes are BGRA: `uchar4(B, G, R, A)`. Use half4 for linear RGBA in both buffers.
// See canvas_internal.h for the internal API and
// shader_mac.m for the `bloodshot_*` wrappers.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror


#import "shader_custom_internal.h"
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static id<MTLBuffer> g_cu_img = nil, g_cu_src = nil;

static uint64_t cu_rect_handle(float v) {
    return isfinite(v) && v >= 1.0f && v <= (float)BS_CU_HANDLE_MAX && floorf(v) == v
        ? (uint64_t)v : 0u;
}

uint32_t bs_custom_compile_msl(const char *msl_src, size_t src_len, const char *entry_name,
                               char *err_buf, size_t err_cap) {
    return bs_cu_compile(@"", NULL, msl_src, src_len, entry_name, err_buf, err_cap);
}

BLOODSHOT_EXPORT uint64_t bloodshot_shader_compile_field_v2(
    const uint8_t *model, uint64_t model_len, const uint8_t *src, uint64_t len,
    const uint8_t *name, uint64_t n, const float *input, uint64_t count,
    const float *view_input, uint64_t view_count, uint32_t w, uint32_t h,
    const uint32_t *series, uint64_t size) {
    @autoreleasepool {
        if (!name || !n || n >= 256u || memchr(name,0,(size_t)n) || !model || !model_len || model_len > (16u<<20) ||
            !input || !count || count > (1u<<24) || view_count > (1u<<24)-count ||
            (view_count && !view_input) || !w || !h || w > 16384 || h > 16384 || (uint64_t)w*h > (1u<<25)) {
            return bs_cu_fail(NULL, 0, "field: invalid entry, payload or texture dimensions", false);
        }
        NSString *entry = [[NSString alloc] initWithBytes:name length:(NSUInteger)n encoding:NSUTF8StringEncoding];
        NSString *bake = [[NSString alloc] initWithBytes:model length:(NSUInteger)model_len encoding:NSUTF8StringEncoding];
        BsFieldLayout t;
        if (!entry.length || !bake.length || !bs_field_layout(&t,series,size)) {
            return bs_cu_fail(NULL, 0, "field: invalid entry, model or history", false);
        }
        char err[BS_ERR_CAP];
        const BsFieldSource field = {
            .data = input, .bytes = count*sizeof(*input), .width = w, .height = h,
            .model = bake, .timeline = t,
            .view_data = view_input, .view_bytes = view_count*sizeof(*view_input)
        };
        return bs_cu_compile(@"", &field, (const char *)src, len, entry.UTF8String, err, sizeof(err));
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_shader_compile_mapped(const uint8_t *src, uint64_t len,
                                                      const uint8_t *name, uint64_t n,
                                                      const uint8_t *path, uint64_t path_len) {
    @autoreleasepool {
        if (!path || !path_len || path_len > 4095u || memchr(path, 0, (size_t)path_len) ||
            !name || !n || n >= 256u || memchr(name, 0, (size_t)n)) {
            return bs_cu_fail(NULL, 0, "custom shader: invalid data map or entry name", false);
        }
        if (!src || !len) {
            return bs_cu_fail(NULL, 0, "custom shader: empty MSL source or entry point", false);
        }
        if (len > 16u * 1024u * 1024u) {
            return bs_cu_fail(NULL, 0, "custom shader: MSL source larger than 16 MiB", false);
        }
        NSString *map = [[NSString alloc] initWithBytes:path length:(NSUInteger)path_len encoding:NSUTF8StringEncoding];
        NSString *entry = [[NSString alloc] initWithBytes:name length:(NSUInteger)n encoding:NSUTF8StringEncoding];
        char err[BS_ERR_CAP];
        if (!map.length || !entry.length) {
            return bs_cu_fail(NULL, 0, "custom shader: invalid data map or entry name", false);
        }
        return bs_cu_compile(map, NULL, (const char *)src, (size_t)len, entry.UTF8String, err, sizeof(err));
    }
}

uint32_t bs_custom_compile_slice(const uint8_t *msl_ptr, uint64_t msl_len,
                                 const uint8_t *entry_ptr, uint64_t entry_len) {
    char err[BS_ERR_CAP];
    char entry[256];
    if (!entry_ptr || entry_len == 0u || entry_len >= sizeof(entry) || memchr(entry_ptr, 0, (size_t)entry_len)) {
        return bs_cu_fail(NULL, 0, "custom shader: empty or oversized entry point", false);
    }
    memcpy(entry, entry_ptr, (size_t)entry_len);
    entry[entry_len] = '\0';
    return bs_custom_compile_msl((const char *)msl_ptr, (size_t)msl_len, entry, err, sizeof(err));
}

// The whole device-pixel box the rect covers, clipped to the frame.
static bool cu_device_box(float rx, float ry, float rw, float rh, float scale, uint32_t width, uint32_t height, long box[4]) {
    if (!(rw > 0.0f && rh > 0.0f)) return false;
    return bs_device_box(rx, ry, rx + rw, ry + rh, 0.0f, scale, width, height, box);
}

static void cu_bind_view(id<MTLComputeCommandEncoder> ce, const BsCustomSlot *slot) {
    bs_field_bind(ce,&slot->planes);
    if (slot->view_data) [ce setBuffer:slot->view_data offset:0 atIndex:7];
}

// A scatter is private to this view. Clear and resolve inside one command buffer;
// the simulation cache can be shared across views, the deposits cannot.
static id<MTLComputeCommandEncoder> cu_begin(id<MTLCommandBuffer> cb, const BsCustomSlot *slot,
                                              const BmCustomUni *u, char *err_buf, size_t err_cap) {
    const BsVolume *v = &slot->volume;
    if (v->field &&
        (!volume_pass(cb, v->density, u, nil, v->field, err_buf, err_cap) ||
         !volume_pass(cb, v->light, u, v->field, v->illumination, err_buf, err_cap))) return nil;
    if (slot->scatter) {
        id<MTLBlitCommandEncoder> clear = bs_metal_blit(cb,"field scatter clear",err_buf,err_cap);
        if (!clear) return nil;
        [clear fillBuffer:slot->deposits range:NSMakeRange(0,slot->deposits.length) value:0];
        [clear endEncoding];
        id<MTLComputeCommandEncoder> emit = bs_metal_compute(cb,"field_scatter",err_buf,err_cap);
        if (!emit) return nil;
        [emit setComputePipelineState:slot->scatter];
        [emit setBytes:u length:sizeof(*u) atIndex:1];
        [emit setBuffer:slot->deposits offset:0 atIndex:5];
        cu_bind_view(emit,slot);
        id<MTLTexture> grid = slot->planes.detail ?: slot->planes.history ?: slot->planes.map;
        if (!bs_metal_dispatch(emit,grid.width,grid.height)) return nil;
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb,"CustomShader",err_buf,err_cap);
    if (!ce) return nil;
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:slot->pipe];
    [ce setBytes:u length:sizeof(*u) atIndex:1];
    if (slot->deposits) [ce setBuffer:slot->deposits offset:0 atIndex:5];
    cu_bind_view(ce,slot);
    if (v->field) {
        [ce setTexture:v->field atIndex:0];
        [ce setTexture:v->illumination atIndex:1];
    }
    return ce;
}

uint64_t bs_custom_dispatch_custom(
    uint8_t *bgra_ptr, uint64_t bgra_len, uint32_t width, uint32_t height, float scale,
    uint64_t handle, float rx, float ry, float rw, float rh, float time_s, float alpha,
    const float *params, uint64_t param_count) {
    if (width == 0u || height == 0u) return 1uLL;
    if (!(width <= 16384u && height <= 16384u))
        return bs_cu_fail(NULL, 0, "custom shader: frame dimensions exceed 16384", false);
    if (!(alpha >= 0.004f) || !(rw > 0.0f && rh > 0.0f)) return 1uLL;
    const uint64_t frame_bytes = (uint64_t)width * (uint64_t)height * 4uLL;
    if (!bgra_ptr || bgra_len < frame_bytes)
        return bs_cu_fail(NULL, 0, "custom shader: BGRA slice shorter than width * height * 4", false);
    if (!params && param_count > 0u)
        return bs_cu_fail(NULL, 0, "custom shader: NULL params pointer with non-zero count", false);
    long box[4];
    if (!cu_device_box(rx, ry, rw, rh, scale, width, height, box)) return 1uLL;
    if (handle == 0u || handle > BS_CU_HANDLE_MAX)
        return bs_cu_fail(NULL, 0, "custom shader: handle out of range", false);
    pthread_mutex_lock(&g_cu_mu);
    uint64_t ok = 0uLL;
    @autoreleasepool {
        char err[BS_ERR_CAP];
        err[0] = '\0';
        bool stale = false;
        BsCustomSlot *slot = bs_cu_slot_locked(handle, &stale);
        const bool wants_src = slot != NULL && slot->wants_src;
        id<MTLCommandQueue> queue = bs_metal_queue();
        if (!slot) {
            bs_err_set(err, sizeof(err), stale
                ? "custom shader: stale pipeline handle (evicted from cache)"
                : "custom shader: handle names no compiled pipeline");
        } else if (slot->hdr) {
            bs_err_set(err, sizeof(err), "custom shader: half4 requires the linear GPU canvas, not a BGRA slice");
        } else if (slot->wants_plate) {
            bs_err_set(err, sizeof(err), "custom shader: texture(1) requires a linear scene plate");
        } else if (!queue
                   || !bs_shared_buf_ensure(&g_cu_img, frame_bytes)
                   || (wants_src && !bs_shared_buf_ensure(&g_cu_src, frame_bytes))) {
            bs_err_set(err, sizeof(err), "custom shader: failed creating the queue or frame buffer");
        } else {
            const uint64_t row = (uint64_t)width * 4uLL;
            const uint64_t off = (uint64_t)box[1] * row;
            const uint64_t band = (uint64_t)(box[3] - box[1]) * row;
            uint8_t *gpu = (uint8_t *)[g_cu_img contents];
            memcpy(gpu + off, bgra_ptr + off, (size_t)band);
            if (wants_src) {
                memcpy([g_cu_src contents], bgra_ptr, (size_t)frame_bytes);
            }
            BmCustomUni u;
            memset(&u, 0, sizeof(u));
            u.w = width; u.h = height;
            u.x0 = (uint32_t)box[0]; u.y0 = (uint32_t)box[1];
            u.rw = (uint32_t)(box[2] - box[0]); u.rh = (uint32_t)(box[3] - box[1]);
            u.stride = width; u.scale = scale;
            u.time_s = time_s; u.alpha = alpha > 1.0f ? 1.0f : alpha;
            u.rx = rx;
            u.ry = ry;
            u.rw_pt = rw;
            u.rh_pt = rh;
            u.zoom = 1.0f;
            if (params) {
                const uint64_t n = param_count < 16u ? param_count : 16u;
                for (uint64_t i = 0; i < n; i++)
                    u.params[i] = params[i];
                for (uint64_t i = 16; i < param_count && i < 21; i++)
                    u.change[i-16] = params[i];
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> ce = cu_begin(cb, slot, &u, err, sizeof(err));
            if (ce) {
                [ce setBuffer:g_cu_img offset:0 atIndex:0];
                if (wants_src) [ce setBuffer:g_cu_src offset:0 atIndex:2];
                bs_metal_dispatch(ce, (NSUInteger)(box[2] - box[0]), (NSUInteger)(box[3] - box[1]));
                if (bs_metal_finish(cb, "CustomShader command buffer failed", err, sizeof(err))) {
                    memcpy(bgra_ptr + off, gpu + off, (size_t)band);
                    ok = 1uLL;
                }
            }
        }
        if (ok == 0uLL) bs_cu_err_set(err);
    }
    pthread_mutex_unlock(&g_cu_mu);
    return ok;
}

// A custom head is KIND 7 with a live alpha (slot 6) and its KIND 8 payload right behind it:
// the payload is what tells it apart from InkWater's KIND 7 pulse rects, which have alpha 0.
static bool cu_is_head(const float *s) {
    return s[0] > 6.5f && s[0] < 7.5f && isfinite(s[6]) && s[6] >= 0.004f;
}

static bool cu_is_payload(const float *s) {
    return s[0] > 7.5f && s[0] < 8.5f;
}

bool bs_custom_present(const float *rects, uint32_t count) {
    for (uint32_t r = 0; rects && r + 1u < count; r++) {
        const float *s = rects + (uint64_t)r * BS_SH_STRIDE;
        if (cu_is_head(s) && cu_is_payload(s + BS_SH_STRIDE)) return true;
    }
    return false;
}

BLOODSHOT_EXPORT uint64_t bloodshot_shader_is_linear(uint64_t handle) {
    pthread_mutex_lock(&g_cu_mu);
    const BsCustomSlot *s = bs_cu_slot_locked(handle, NULL);
    const bool hdr = s && s->hdr;
    pthread_mutex_unlock(&g_cu_mu);
    return hdr;
}

static bool cu_wants_denoise(const float *s) {
    return isfinite(s[9]) && s[9] >= 0.0f && s[9] <= 255.0f && (((uint32_t)s[9]) & 2u) != 0u;
}

// Partition the base flush into backdrop, post-Scene3D and ink, preserving order within each.
void bs_custom_split_linear(float *rects, uint32_t *count, BsLinearStamps *base, BsLinearStamps *post) {
    base->count = post->count = 0;
    base->denoise = post->denoise = false;
    if (!*count) return;
    uint32_t keep = 0;
    pthread_mutex_lock(&g_cu_mu);
    for (uint32_t r = 0; r < *count; ) {
        float *s = rects + r * BS_SH_STRIDE;
        const uint64_t h = cu_rect_handle(s[7]);
        const bool pair = r + 1 < *count && cu_is_head(s) && cu_is_payload(s + BS_SH_STRIDE);
        const BsCustomSlot *slot = pair && h ? bs_cu_slot_locked(h, NULL) : NULL;
        if (slot && slot->hdr) {
            BsLinearStamps *pass = slot->wants_primary ? post : base;
            memcpy(pass->rects + pass->count * BS_SH_STRIDE, s, sizeof(float) * 2 * BS_SH_STRIDE);
            pass->count += 2;
            if (cu_wants_denoise(s)) pass->denoise = true;
            r += 2;
        } else {
            if (keep != r) memcpy(rects + keep * BS_SH_STRIDE, s, sizeof(float) * BS_SH_STRIDE);
            keep++;
            r++;
        }
    }
    pthread_mutex_unlock(&g_cu_mu);
    *count = keep;
}

// Runs every KIND 7 head of rects on cb straight into img_buf, in rect order. The
// pipeline handle is slot 7 (pack_shader_pass resolved it from the Blood registry), the head's
// slots 10..15 carry params 0..5. KIND 8 carries params 6..15, then five view differentials.
bool bs_custom_encode_buf(const BsCustomEncodeSpec *spec) {
    if (!spec || !spec->rects || spec->count == 0u) return true;
    pthread_mutex_lock(&g_cu_mu);
    bool ok = true;
    for (uint32_t r = 0; ok && r < spec->count; ) {
        const float *s = spec->rects + (uint64_t)r * BS_SH_STRIDE;
        const bool paired = r + 1u < spec->count && cu_is_payload(spec->rects + (uint64_t)(r + 1u) * BS_SH_STRIDE);
        if (!cu_is_head(s) || !paired) { r += 1u; continue; }
        const uint32_t step = 2u;
        const float rx = s[1], ry = s[2], rw = s[3], rh = s[4];
        long box[4];
        if (!(rw > 0.0f && rh > 0.0f)
            || !bs_device_box(rx, ry, rx + rw, ry + rh, 0.0f, spec->scale, spec->width, spec->height, box)) {
            r += step;
            continue;
        }
        const uint64_t handle = cu_rect_handle(s[7]);
        bool stale = false;
        BsCustomSlot *slot = bs_cu_slot_locked(handle, &stale);
        const bool wants_src = slot != NULL && slot->wants_src;
        if (!slot) {
            if (stale) {
                bs_err_set(spec->err_buf, spec->err_cap, "CustomShader: stale pipeline handle (evicted from cache)");
                bs_cu_err_set(spec->err_buf);
            } else if (!(s[7] == 0.0f && bs_cu_err_get(spec->err_buf, spec->err_cap))) {
                bs_err_set(spec->err_buf, spec->err_cap, "CustomShader: stamp carries no compiled pipeline handle");
                bs_cu_err_set(spec->err_buf);
            }
            ok = false;
            break;
        }
        if (slot->wants_primary && !spec->primary) {
            bs_err_set(spec->err_buf, spec->err_cap, "custom shader: texture(10) requires Scene3D on the base pass");
            ok = false;
            break;
        }
        if (slot->wants_plate && !spec->plate) {
            bs_err_set(spec->err_buf, spec->err_cap, "custom shader: texture(1) requires a linear scene plate");
            ok = false;
            break;
        }
        if (slot->hdr != spec->linear) {
            bs_err_set(spec->err_buf, spec->err_cap, "CustomShader: half4 stamps belong on the base plate, not a BGRA layer");
            ok = false;
            break;
        }
        if (!spec->linear && cu_wants_denoise(s)) {
            bs_err_set(spec->err_buf, spec->err_cap, "CustomShader: denoise requires a linear half4 stamp on the base plate");
            ok = false;
            break;
        }
        if (wants_src) {
            const uint64_t bytes = (uint64_t)spec->stride_px * spec->height * (spec->linear ? 8u : 4u);
            if (!bs_shared_buf_ensure(&g_cu_src, bytes)) {
                bs_err_set(spec->err_buf, spec->err_cap, "CustomShader: failed allocating snapshot buffer");
                ok = false;
                break;
            }
            const NSUInteger img_len = [spec->img_buf length];
            const NSUInteger copy_bytes = img_len < (NSUInteger)bytes ? img_len : (NSUInteger)bytes;
            id<MTLBlitCommandEncoder> blit = bs_metal_blit(spec->cb, "CustomShader snapshot", spec->err_buf, spec->err_cap);
            if (!blit) { ok = false; break; }
            [blit copyFromBuffer:spec->img_buf sourceOffset:0 toBuffer:g_cu_src destinationOffset:0 size:copy_bytes];
            [blit endEncoding];
        }
        BmCustomUni u;
        memset(&u, 0, sizeof(u));
        u.w = spec->width; u.h = spec->height;
        u.x0 = (uint32_t)box[0]; u.y0 = (uint32_t)box[1];
        u.rw = (uint32_t)(box[2] - box[0]); u.rh = (uint32_t)(box[3] - box[1]);
        u.stride = spec->stride_px; u.scale = spec->scale;
        u.time_s = isfinite(s[5]) ? s[5] : 0.0f;
        const float alpha = isfinite(s[6]) ? s[6] : 1.0f;
        u.alpha = alpha > 1.0f ? 1.0f : alpha;
        u.rx = rx;
        u.ry = ry;
        u.rw_pt = rw;
        u.rh_pt = rh;
        u.zoom = isfinite(s[8]) && s[8] > 0.0f ? s[8] : 1.0f;
        for (uint32_t i = 0u; i < 6u; i++)
            u.params[i] = isfinite(s[10u + i]) ? s[10u + i] : 0.0f;
        const float *p = spec->rects + (uint64_t)(r + 1u) * BS_SH_STRIDE;
        for (uint32_t i = 6u; i < 16u; i++)
            u.params[i] = isfinite(p[1u + (i - 6u)]) ? p[1u + (i - 6u)] : 0.0f;
        for (uint32_t i = 0u; i < 5u; i++)
            u.change[i] = isfinite(p[11u + i]) ? p[11u + i] : 0.0f;
        id<MTLComputeCommandEncoder> ce = cu_begin(spec->cb, slot, &u, spec->err_buf, spec->err_cap);
        if (!ce) { ok = false; break; }
        [ce setBuffer:spec->img_buf offset:0 atIndex:0];
        if (slot->wants_plate) [ce setTexture:spec->plate atIndex:1];
        if (slot->wants_primary) [ce setTexture:spec->primary atIndex:BS_CU_PRIMARY];
        if (wants_src) [ce setBuffer:g_cu_src offset:0 atIndex:2];
        if (!bs_metal_dispatch(ce, (NSUInteger)(box[2] - box[0]), (NSUInteger)(box[3] - box[1]))) { ok = false; break; }
        r += step;
    }
    pthread_mutex_unlock(&g_cu_mu);
    return ok;
}

uint64_t bs_custom_last_error(uint8_t *out_ptr, uint64_t out_len) {
    return bs_cu_err_copy(out_ptr, out_len);
}

#pragma GCC visibility pop
