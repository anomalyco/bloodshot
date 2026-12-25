// macOS Metal host for ExrPlateSource / StreamPlate:
//   - Feeds scene-linear RGBA16Float plates straight into `CanvasSpec.deep` (via
//     `bs_exr_plate_bound_tex` and `blood_mac_set_external_texture` with UI_EXT_PREMULTIPLIED)
//     for `edit.json --engine metal` — zero double-gamma, zero 8-bit clipping on full-canvas layers.
//   - Feeds scene-linear RGBA16Float plates straight into `BsExposure.plate` (`hdr_mac.m` /
//     `cinema_mac.m` AgX + bloom + halation + transparent Stage overlay) for `.blood` films.
#import "canvas_internal.h"
#import "canvas_raster.h"
#import "media_shared.h"
#include "../exr_plate_core.h"

#pragma GCC visibility push(hidden)

static id<MTLTexture> g_bound_tex[UI_MAX_EXTERNAL];
static uint64_t g_bound_serial[UI_MAX_EXTERNAL];
static id<MTLTexture> g_expose_stage;

static id<MTLTexture> make_shared_rgba16f(uint32_t w, uint32_t h) {
    id<MTLDevice> dev = bs_metal_device();
    if (!dev || !w || !h) return nil;
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                    width:w height:h mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;
    return [dev newTextureWithDescriptor:desc];
}

void bs_exr_plate_clear_bound(void) {
    for (size_t i = 0; i < UI_MAX_EXTERNAL; i++) {
        g_bound_tex[i] = nil;
        g_bound_serial[i] = 0;
    }
}

id<MTLTexture> bs_exr_plate_bound_tex(uint32_t slot) {
    if (!slot || slot > UI_MAX_EXTERNAL) return nil;
    return g_bound_tex[slot - 1u];
}

bool bs_exr_plate_expose(id<MTLCommandBuffer> cb, BsExposure *e, uint64_t handle, uint64_t picture,
                         float gain, uint32_t w, uint32_t h, char *err, size_t cap) {
    if (!cb || !e || !w || !h) { bs_err_set(err, cap, "invalid EXR exposure target"); return false; }
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (!bs_shared_tex_ensure(&e->plate, MTLPixelFormatRGBA16Float, w, h, rw)) {
        bs_err_set(err, cap, "failed allocating RGBA16F EXR exposure plate");
        return false;
    }
    if (!g_expose_stage || g_expose_stage.width != w || g_expose_stage.height != h) {
        g_expose_stage = make_shared_rgba16f(w, h);
        if (!g_expose_stage) { bs_err_set(err, cap, "failed allocating EXR staging texture"); return false; }
    }
    pthread_mutex_lock(&g_ep_mu);
    uint32_t sw = 0, sh = 0;
    const BsHalf *src = bs_ep_fetch_locked(handle, picture, w, h, &sw, &sh, NULL, err, cap);
    if (!src) { pthread_mutex_unlock(&g_ep_mu); return false; }
    if (sw == w && sh == h && gain == 1.0f) {
        [g_expose_stage replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0
                            withBytes:src bytesPerRow:(NSUInteger)w * 8u];
    } else {
        BsHalf *tmp = malloc((size_t)w * (size_t)h * 8u);
        if (!tmp) {
            pthread_mutex_unlock(&g_ep_mu);
            bs_err_set(err, cap, "out of memory");
            return false;
        }
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                float v[4];
                bs_ep_sample_f32(src, sw, sh, x, y, w, h, gain, v);
                BsHalf *dst = tmp + ((size_t)y * w + x) * 4u;
                for (int c = 0; c < 4; c++) {
                    dst[c] = bs_half_from_float(v[c]);
                }
            }
        }
        [g_expose_stage replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0
                            withBytes:tmp bytesPerRow:(NSUInteger)w * 8u];
        free(tmp);
    }
    pthread_mutex_unlock(&g_ep_mu);
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "EXR exposure plate", err, cap);
    if (!blit) return false;
    [blit copyFromTexture:g_expose_stage sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                toTexture:e->plate.tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    return true;
}

BLOODSHOT_EXPORT uint64_t bloodshot_exr_plate_open_seq(
    uint32_t kind, int64_t frame_origin, uint64_t count,
    const uint8_t *spec, uint64_t spec_n, const uint8_t *layer, uint64_t layer_n) {
    char err[BS_ERR_CAP] = {0};
    uint64_t h = bs_ep_open_seq(kind, frame_origin, count, spec, spec_n, layer, layer_n, err, sizeof err);
    if (!h) bs_media_set_error(err);
    return h;
}

BLOODSHOT_EXPORT uint64_t bloodshot_exr_plate_open_stream(
    const uint8_t *session, uint64_t session_n, const uint8_t *blend, uint64_t blend_n,
    const uint8_t *scene, uint64_t scene_n, const uint8_t *camera, uint64_t camera_n,
    const uint8_t *layer, uint64_t layer_n, const uint8_t *passes, uint64_t passes_n,
    int64_t frame_origin, uint64_t count, const uint32_t *cfg, uint64_t cfg_n) {
    char err[BS_ERR_CAP] = {0};
    uint64_t h = bs_ep_open_stream(session, session_n, blend, blend_n, scene, scene_n,
                                 camera, camera_n, layer, layer_n, passes, passes_n,
                                 frame_origin, count, cfg, cfg_n, err, sizeof err);
    if (!h) bs_media_set_error(err);
    return h;
}

BLOODSHOT_EXPORT void bloodshot_exr_plate_close(uint64_t handle) {
    bs_ep_close(handle);
}

BLOODSHOT_EXPORT uint64_t bloodshot_exr_plate_prefetch(
    uint64_t handle, uint64_t first, uint64_t count, uint32_t width, uint32_t height) {
    char err[BS_ERR_CAP] = {0};
    if (!bs_ep_prefetch(handle, first, count, width, height, err, sizeof err)) {
        bs_media_set_error(err);
        return 0;
    }
    return 1;
}

BLOODSHOT_EXPORT uint64_t bloodshot_exr_plate_bind(
    uint64_t handle, uint64_t picture, uint64_t ui_host, uint64_t target_4x, uint64_t slot) {
    (void)target_4x;
    if (!ui_host || !slot || slot > UI_MAX_EXTERNAL) {
        bs_media_set_error("invalid EXR plate external slot or host");
        return 0;
    }
    @autoreleasepool {
        char err[BS_ERR_CAP] = {0};
        pthread_mutex_lock(&g_ep_mu);
        uint32_t w = 0, h = 0;
        uint64_t serial = 0;
        const BsHalf *src = bs_ep_fetch_locked(handle, picture, 0, 0, &w, &h, &serial, err, sizeof err);
        if (!src) {
            pthread_mutex_unlock(&g_ep_mu);
            bs_media_set_error(err);
            return 0;
        }
        id<MTLTexture> tex = make_shared_rgba16f(w, h);
        if (tex) {
            [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0
                     withBytes:src bytesPerRow:(NSUInteger)w * 8u];
        }
        pthread_mutex_unlock(&g_ep_mu);
        if (!tex) { bs_media_set_error("failed allocating RGBA16F EXR plate texture"); return 0; }
        pthread_mutex_lock(&bs_cv_mu);
        g_bound_tex[slot - 1u] = tex;
        g_bound_serial[slot - 1u] = serial;
        pthread_mutex_unlock(&bs_cv_mu);
        if (!blood_mac_set_external_texture(ui_host, slot, ExternalSource_MetalTexture,
                                            (uintptr_t)(__bridge void *)tex, UI_EXT_PREMULTIPLIED)) {
            bs_media_set_error("failed binding RGBA16F EXR plate to UI host");
            return 0;
        }
        return 1;
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_exr_plate(uint64_t handle, uint64_t picture, float exposure_stops) {
    if (!handle || !isfinite(exposure_stops) || exposure_stops < -32.0f || exposure_stops > 32.0f) {
        pthread_mutex_lock(&bs_cv_mu);
        bs_cv_fail("invalid EXR plate handle or exposure_stops");
        pthread_mutex_unlock(&bs_cv_mu);
        return 0;
    }
    pthread_mutex_lock(&bs_cv_mu);
    g_cv.exr_handle = handle;
    g_cv.exr_picture = picture;
    g_cv.exr_gain = exp2f(exposure_stops);
    pthread_mutex_unlock(&bs_cv_mu);
    return 1;
}

#pragma GCC visibility pop