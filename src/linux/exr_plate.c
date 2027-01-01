// Linux and Windows host for ExrPlateSource / StreamPlate:
//   - Feeds scene-linear RGBA32F backdrops into `bs_expose` (`src/linux/negative.c`) for `.blood`
//     films (AgX + bloom + halation + transparent Stage overlay composited in display-linear light).
//   - Binds scene-linear associated RGBA16F plates as straight sRGB RGBA8 external images for
//     `edit.json` (no double-gamma, no dark alpha fringes). Linux can also
//     sample the matching image-sequence decode directly on deep layers.
#define _GNU_SOURCE
#include "../exr_plate_core.h"
#include "../gpu/color_transfer_abi.h"
#include "rows.h"
#if defined(__linux__)
#include "sequence_layer.h"
#endif

enum { EP_PAR_PIXELS = 16384u };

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

typedef struct {
    const BsHalf *src;
    float *buf;
    uint32_t sw, sh, w, h;
    float gain;
} EpBackdropJob;

static void ep_backdrop_row(void *ctx, unsigned y) {
    const EpBackdropJob *j = ctx;
    float *dst = j->buf + (size_t)y * j->w * 4u;
    for (uint32_t x = 0; x < j->w; x++, dst += 4u)
        bs_ep_sample_f32(j->src, j->sw, j->sh, x, y, j->w, j->h, j->gain, dst);
}

#pragma GCC visibility push(hidden)
bool bs_exr_plate_backdrop(uint64_t handle, uint64_t picture, float gain,
                           uint32_t w, uint32_t h, float **out, char *err, size_t cap) {
    bs_ep_lock();
    uint32_t sw = 0, sh = 0;
    const BsHalf *src = bs_ep_fetch_locked(handle, picture, w, h, &sw, &sh, NULL, err, cap);
    if (!src) { bs_ep_unlock(); return false; }
    float *buf = *out ? *out : malloc((size_t)w * (size_t)h * 4u * sizeof(float));
    if (!buf) { bs_ep_unlock(); return bs_ep_fail(err, cap, "out of memory"); }
    EpBackdropJob job = {src, buf, sw, sh, w, h, gain};
    if ((uint64_t)w * h >= EP_PAR_PIXELS) bs_rows(h, ep_backdrop_row, &job);
    else for (uint32_t y = 0; y < h; y++) ep_backdrop_row(&job, y);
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

typedef struct {
    const BsHalf *src;
    uint8_t *rgba;
    uint32_t w;
} EpBindJob;

static void ep_bind_row(void *ctx, unsigned y) {
    const EpBindJob *j = ctx;
    const BsHalf *s = j->src + (size_t)y * j->w * 4u;
    uint8_t *d = j->rgba + (size_t)y * j->w * 4u;
    for (uint32_t x = 0; x < j->w; x++, s += 4u, d += 4u) {
        float r = bs_float_from_half(s[0]);
        float g = bs_float_from_half(s[1]);
        float b = bs_float_from_half(s[2]);
        float a = bs_float_from_half(s[3]);
        if (!isfinite(r)) r = 0.0f;
        if (!isfinite(g)) g = 0.0f;
        if (!isfinite(b)) b = 0.0f;
        if (!isfinite(a) || a < 0.0f) a = 0.0f;
        if (a > 1.0f) a = 1.0f;
        if (a > 1e-6f && a < 1.0f) {
            r /= a;
            g /= a;
            b /= a;
        } else if (a <= 1e-6f) {
            r = g = b = 0.0f;
        }
        d[0] = ep_u8(bs_lin_to_srgb(r));
        d[1] = ep_u8(bs_lin_to_srgb(g));
        d[2] = ep_u8(bs_lin_to_srgb(b));
        d[3] = ep_u8(a);
    }
}

#if defined(__linux__)
// Protected by the plate mutex. While resident, the ordinary decoder cache
// owns the allocation. On eviction or close, only live canvas pins keep it.
struct BsSequenceDecode {
    BsHalf *pixels;
    uint64_t handle, picture;
    BsEpStat stat;
    size_t bytes, pins;
    bool displaced;
};

// Two displaced 4096x2048 RGBA16F plates across all canvases. Oversize
// overlaps can still draw via the UI if transformed; exact layers fail closed.
static const size_t sequence_limit = 128u << 20;
static size_t sequence_bytes;

static void bs_sequence_displace(BsSequenceDecode *decode) {
    if (!decode->pins || decode->bytes > sequence_limit - sequence_bytes) {
        free(decode->pixels);
        decode->pixels = NULL;
        if (!decode->pins) free(decode);
        return;
    }
    decode->displaced = true;
    sequence_bytes += decode->bytes;
}

void bs_sequence_release(BsSequenceLayer *layer) {
    BsSequenceDecode *decode = layer->decode;
    if (!decode) return;
    *layer = (BsSequenceLayer){0};
    bs_ep_lock();
    --decode->pins;
    if (!decode->pins && (decode->displaced || !decode->pixels)) {
        if (decode->displaced) sequence_bytes -= decode->bytes;
        free(decode->pixels);
        free(decode);
    }
    bs_ep_unlock();
}

// Only search the selected canvas's live pins. Leave the decoder's resident
// picture alone: A-B-A-B then needs one displaced A and one resident B.
static const BsSequenceLayer *sequence_reuse_locked(const BsEpSlot *s, uint64_t handle,
                                                    uint64_t picture, uint64_t host) {
    if (!s || !s->is_image || picture >= s->count) return NULL;
    BsEpStat st = {0};
    bool checked = false;
    for (uint32_t i = 1; i <= 64; ++i) {
        const BsSequenceLayer *pin = bs_sequence_slot(i);
        if (!pin || pin->host != host || !pin->decode) continue;
        const BsSequenceDecode *d = pin->decode;
        if (!d->displaced || d->handle != handle || d->picture != picture) continue;
        if (!checked) {
            char path[BS_EP_PATH_MAX];
            if (!bs_ep_file_stat(s, picture, path, sizeof path, &st, NULL, 0)) return NULL;
            checked = true;
        }
        if (!memcmp(&d->stat, &st, sizeof st)) return pin;
    }
    return NULL;
}

typedef struct {
    const BsHalf *src;
    float *dst;
    uint32_t width;
} EpLinearJob;

static void ep_linear_row(void *ctx, unsigned y) {
    const EpLinearJob *job = ctx;
    const size_t start = (size_t)y * job->width * 4u;
    for (size_t i = start; i < start + job->width * 4u; ++i)
        job->dst[i] = bs_float_from_half(job->src[i]);
}

bool bs_sequence_linear(BsSequenceLayer layer, float *out) {
    bs_ep_lock();
    bool available = layer.decode->pixels != NULL;
    if (available) {
        EpLinearJob job = {layer.decode->pixels, out, layer.w};
        if ((uint64_t)layer.w * layer.h >= EP_PAR_PIXELS) bs_rows(layer.h, ep_linear_row, &job);
        else for (uint32_t y = 0; y < layer.h; ++y) ep_linear_row(&job, y);
    }
    bs_ep_unlock();
    return available;
}
#endif

uint64_t bloodshot_exr_plate_bind(
    uint64_t handle, uint64_t picture, uint64_t host, uint64_t high, uint64_t slot) {
    if ((!host && !high) || !slot || slot > 64)
        return bs_linux_error("invalid EXR plate external slot or host");
#if defined(__linux__)
    BsSequenceLayer *layer = high ? NULL : bs_sequence_slot((uint32_t)slot);
    if (layer) bs_sequence_release(layer);
#endif
    char err[256] = {0};
    bs_ep_lock();
    uint32_t w = 0, h = 0;
    const BsHalf *src = NULL;
#if defined(__linux__)
    BsEpSlot *s = bs_ep_get_locked(handle, NULL, 0);
    const BsSequenceLayer *reuse = layer ? sequence_reuse_locked(s, handle, picture, host) : NULL;
    if (reuse) {
        src = reuse->decode->pixels;
        w = reuse->w;
        h = reuse->h;
    }
#endif
    if (!src) src = bs_ep_fetch_locked(handle, picture, 0, 0, &w, &h, NULL, err, sizeof err);
    if (!src) { bs_ep_unlock(); return bs_linux_error(err); }
    uint8_t *rgba = malloc((size_t)w * (size_t)h * 4u);
    if (!rgba) { bs_ep_unlock(); return bs_linux_error("out of memory"); }
    size_t n = (size_t)w * (size_t)h;
#if defined(__linux__)
    if (reuse) {
        ++reuse->decode->pins;
        *layer = *reuse;
    } else if (layer && s && s->is_image && bs_sequence_size(w, h)) {
        if (!s->sequence) {
            s->sequence = calloc(1, sizeof *s->sequence);
            if (!s->sequence) {
                free(rgba);
                bs_ep_unlock();
                return bs_linux_error("cannot pin image sequence decode");
            }
            s->sequence->pixels = s->dec_px;
            s->sequence->handle = handle;
            s->sequence->picture = picture;
            s->sequence->stat = s->dec_stat;
            s->sequence->bytes = n * 8u;
        }
        ++s->sequence->pins;
        *layer = (BsSequenceLayer){host, s->sequence, w, h};
    }
#endif
    EpBindJob job = {src, rgba, w};
    if ((uint64_t)w * h >= EP_PAR_PIXELS) bs_rows(h, ep_bind_row, &job);
    else for (uint32_t y = 0; y < h; y++) ep_bind_row(&job, y);
    bs_ep_unlock();
    bs_video_bind_invalidate_slot(high != 0, high ? high : host, (uint32_t)slot);
    uint64_t ok = high ? bloodshot_canvas_4x_image(high, 0x80000000u | (uint32_t)slot, rgba, n * 4u, w, h)
                       : bs_host_image(host, 0x80000000u | (uint32_t)slot, rgba, n * 4u, w, h);
    bs_video_bind_invalidate_slot(high != 0, high ? high : host, (uint32_t)slot);
    free(rgba);
#if defined(__linux__)
    if (!ok && layer) bs_sequence_release(layer);
#endif
    return ok;
}
