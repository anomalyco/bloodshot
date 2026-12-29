// Linux and Windows host for ExrPlateSource / StreamPlate:
//   - Feeds scene-linear RGBA32F backdrops into `bs_expose` (`src/linux/negative.c`) for `.blood`
//     films (AgX + bloom + halation + transparent Stage overlay composited in display-linear light).
//   - Binds scene-linear associated RGBA16F plates as straight sRGB RGBA8 external images for
//     `edit.json` (no double-gamma, no dark alpha fringes).
#define _GNU_SOURCE
#include "../exr_plate_core.h"
#include "../gpu/color_transfer_abi.h"

#if defined(_WIN32)
#define bs_linux_error bs_media_error
// D3D12 keeps external image slots separate from the static image table.
extern uint64_t blood_ui_upload_external_pixels(uint64_t, uint64_t, const uint8_t *,
                                               uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
static uint64_t bs_host_image(uint64_t host, uint32_t image, const uint8_t *rgba,
                              uint64_t len, uint64_t w, uint64_t h) {
    return blood_ui_upload_external_pixels(host, image & 0x7fffffffu, rgba, len, w, h, w * 4, 0);
}
#else
extern uint64_t bs_linux_error(const char *);
extern uint64_t blood_linux_image(uint64_t, uint64_t, const uint8_t *, uint64_t, uint64_t, uint64_t);
#define bs_host_image blood_linux_image
#endif
extern uint64_t bloodshot_canvas_4x_image(uint64_t, uint32_t, const uint8_t *, uint64_t, uint32_t, uint32_t);
extern void bs_video_bind_invalidate_slot(bool, uint64_t, uint32_t);

#pragma GCC visibility push(hidden)
bool bs_exr_plate_backdrop(uint64_t handle, uint64_t picture, float gain,
                           uint32_t w, uint32_t h, float **out, char *err, size_t cap) {
    bs_ep_lock();
    uint32_t sw = 0, sh = 0;
    const BsHalf *src = bs_ep_fetch_locked(handle, picture, w, h, &sw, &sh, NULL, err, cap);
    if (!src) { bs_ep_unlock(); return false; }
    float *buf = *out ? *out : malloc((size_t)w * (size_t)h * 4u * sizeof(float));
    if (!buf) { bs_ep_unlock(); return bs_ep_fail(err, cap, "out of memory"); }
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            float v[4];
            bs_ep_sample_f32(src, sw, sh, x, y, w, h, gain, v);
            float *dst = buf + ((size_t)y * w + x) * 4u;
            dst[0] = v[0];
            dst[1] = v[1];
            dst[2] = v[2];
            dst[3] = v[3];
        }
    }
    bs_ep_unlock();
    *out = buf;
    return true;
}
#pragma GCC visibility pop

uint64_t bloodshot_exr_plate_open_seq(
    uint32_t kind, int64_t frame_origin, uint64_t count,
    const uint8_t *spec, uint64_t spec_n, const uint8_t *layer, uint64_t layer_n) {
    char err[256] = {0};
    uint64_t h = bs_ep_open_seq(kind, frame_origin, count, spec, spec_n, layer, layer_n, err, sizeof err);
    return h ? h : bs_linux_error(err);
}

uint64_t bloodshot_exr_plate_open_stream(
    const uint8_t *session, uint64_t session_n, const uint8_t *blend, uint64_t blend_n,
    const uint8_t *scene, uint64_t scene_n, const uint8_t *camera, uint64_t camera_n,
    const uint8_t *layer, uint64_t layer_n, const uint8_t *passes, uint64_t passes_n,
    int64_t frame_origin, uint64_t count, const uint32_t *cfg, uint64_t cfg_n) {
    char err[256] = {0};
    uint64_t h = bs_ep_open_stream(session, session_n, blend, blend_n, scene, scene_n,
                                 camera, camera_n, layer, layer_n, passes, passes_n,
                                 frame_origin, count, cfg, cfg_n, err, sizeof err);
    return h ? h : bs_linux_error(err);
}

void bloodshot_exr_plate_close(uint64_t handle) {
    bs_ep_close(handle);
}

uint64_t bloodshot_exr_plate_prefetch(
    uint64_t handle, uint64_t first, uint64_t count, uint32_t width, uint32_t height) {
    char err[256] = {0};
    return bs_ep_prefetch(handle, first, count, width, height, err, sizeof err) ? 1 : bs_linux_error(err);
}

static uint8_t ep_u8(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return (uint8_t)(v * 255.0f + 0.5f);
}

uint64_t bloodshot_exr_plate_bind(
    uint64_t handle, uint64_t picture, uint64_t host, uint64_t high, uint64_t slot) {
    if ((!host && !high) || !slot || slot > 64)
        return bs_linux_error("invalid EXR plate external slot or host");
    char err[256] = {0};
    bs_ep_lock();
    uint32_t w = 0, h = 0;
    const BsHalf *src = bs_ep_fetch_locked(handle, picture, 0, 0, &w, &h, NULL, err, sizeof err);
    if (!src) { bs_ep_unlock(); return bs_linux_error(err); }
    uint8_t *rgba = malloc((size_t)w * (size_t)h * 4u);
    if (!rgba) { bs_ep_unlock(); return bs_linux_error("out of memory"); }
    size_t n = (size_t)w * (size_t)h;
    for (size_t i = 0; i < n; i++) {
        float r = bs_float_from_half(src[4 * i + 0]);
        float g = bs_float_from_half(src[4 * i + 1]);
        float b = bs_float_from_half(src[4 * i + 2]);
        float a = bs_float_from_half(src[4 * i + 3]);
        if (!isfinite(r)) r = 0.0f;
        if (!isfinite(g)) g = 0.0f;
        if (!isfinite(b)) b = 0.0f;
        if (!isfinite(a) || a < 0.0f) a = 0.0f;
        if (a > 1.0f) a = 1.0f;
        if (a > 1e-6f && a < 1.0f) {
          r /= a;
          g /= a;
          b /= a;
        }
        else if (a <= 1e-6f) { r = g = b = 0.0f; }
        rgba[4 * i + 0] = ep_u8(bs_lin_to_srgb(r));
        rgba[4 * i + 1] = ep_u8(bs_lin_to_srgb(g));
        rgba[4 * i + 2] = ep_u8(bs_lin_to_srgb(b));
        rgba[4 * i + 3] = ep_u8(a);
    }
    bs_ep_unlock();
    bs_video_bind_invalidate_slot(high != 0, high ? high : host, (uint32_t)slot);
    uint64_t ok = high ? bloodshot_canvas_4x_image(high, 0x80000000u | (uint32_t)slot, rgba, n * 4u, w, h)
                       : bs_host_image(host, 0x80000000u | (uint32_t)slot, rgba, n * 4u, w, h);
    bs_video_bind_invalidate_slot(high != 0, high ? high : host, (uint32_t)slot);
    free(rgba);
    return ok;
}