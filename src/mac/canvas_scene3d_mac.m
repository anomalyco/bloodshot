// Scene3D uploads, viewer accumulation control, and standalone linear-radiance pathtrace probes
// for the post-pass GPU canvas.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "pathtrace_cache.h"
#import "pathtrace_frame_internal.h"
#import "pathtrace_oidn.h"
#import "../gpu/pathtrace_overrides.h"
#import <CommonCrypto/CommonDigest.h>

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

static void cv_sha_raw(CC_SHA256_CTX *ctx, const void *data, uint64_t len) {
    const uint8_t *p = (const uint8_t *)data;
    const uint64_t chunk_max = 1u << 30;
    while (len > 0u) {
        const CC_LONG step = (CC_LONG)(len > chunk_max ? chunk_max : len);
        CC_SHA256_Update(ctx, p, step);
        p += step;
        len -= step;
    }
}

static bool cv_sha_slice(CC_SHA256_CTX *ctx, const void *data, uint64_t count, size_t elem) {
    if (elem > 0u && count > UINT64_MAX / (uint64_t)elem) return false;
    const uint64_t bytes = count * (uint64_t)elem;
    if (bytes > 0u && !data) return false;
    CC_SHA256_Update(ctx, &count, (CC_LONG)sizeof(count));
    if (bytes > 0u) cv_sha_raw(ctx, data, bytes);
    return true;
}

static void cv_sha_env(CC_SHA256_CTX *ctx, const char *name) {
    const char *v = getenv(name);
    const uint8_t present = v != NULL ? 1u : 0u;
    CC_SHA256_Update(ctx, &present, 1u);
    if (v) {
        const uint64_t len = (uint64_t)strlen(v);
        CC_SHA256_Update(ctx, &len, (CC_LONG)sizeof(len));
        if (len > 0u) cv_sha_raw(ctx, v, len);
    }
}

static bool cv_env_nonempty(const char *name) {
    const char *v = getenv(name);
    return v != NULL && v[0] != '\0';
}

static bool cv_trace_has_stateful_draw(const BsTrace *frame) {
    if (frame->plumeCount > 0u || frame->plume || frame->burnVertices || frame->burnMeshes)
        return true;
    if (!frame->objects || frame->count == 0u ||
        (uint64_t)frame->objects.length < (uint64_t)frame->count * sizeof(BsObject))
        return true;
    const BsObject *objs = (const BsObject *)frame->objects.contents;
    if (!objs) return true;
    for (NSUInteger i = 0; i < frame->count; ++i) {
        const float kind = objs[i].finish.w;
        if (kind == BS_DRAW_PLUME || kind == BS_DRAW_BURST_JET) return true;
        if (kind == BS_DRAW_INSTANCE && objs[i].closeX.w >= 2.0f && objs[i].closeX.w <= 4.0f)
            return true;
    }
    return false;
}

static void cv_record_scene_input(BsScene3DInput *in, const BsTrace *frame, bool was_viewer,
                                  const float *ep, uint64_t np, const BsVertexPatch *pose) {
    *in = (BsScene3DInput){0};
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (!cv_sha_slice(&ctx, ep, np, sizeof(float))) return;
    const uint8_t has_pose = pose != NULL ? 1u : 0u;
    CC_SHA256_Update(&ctx, &has_pose, 1u);
    if (pose) {
        CC_SHA256_Update(&ctx, &pose->mesh, (CC_LONG)sizeof(pose->mesh));
        if (!cv_sha_slice(&ctx, pose->data, pose->length, sizeof(float))) return;
    }
    CC_SHA256_Final(in->scene, &ctx);
    const BsTraceBank bank = bs_trace_bank();
    in->bank_gen = bank.gen;
    in->groom_gen = bank.groomGen;
    in->maps_gen = bs_maps_gen();
    in->was_viewer = was_viewer || frame->viewerDraft || frame->viewerBatch ||
                     frame->viewerIds || frame->viewerStart != 0u;
    in->has_history = np >= BsCameraFloats &&
                      (ep[BS_CAM_HISTORY_COUNT] != 0.0f || ep[BS_CAM_HISTORY_EXTRA] != 0.0f);
    in->ready = true;
}

void bs_cv_scene3d_cache_invalidate(BsCanvas *cv) {
    if (cv) cv->trace_cache.valid = false;
}

bool bs_cv_scene3d_cache_key(const BsCanvas *cv, bool has_backdrop, bool mutates_plate,
                             uint32_t w, uint32_t h, uint8_t out_key[32]) {
    if (!cv || !out_key || !w || !h || has_backdrop || mutates_plate) return false;
    if (bs_cache_disabled() || bs_metal_fault_pending()) return false;
    if (cv_env_nonempty("BLOODSHOT_AOV_DIR") || cv_env_nonempty("BLOODSHOT_IMPACT_DIR"))
        return false;
    const BsScene3DInput *in = &cv->trace_input;
    const BsTrace *f = &cv->trace;
    if (!in->ready || in->was_viewer || in->has_history) return false;
    if (f->viewerDraft || f->viewerBatch || f->viewerIds || f->viewerStart != 0u) return false;
    if (f->primary || f->control != 0u || f->aovMask != 0u) return false;
    if (f->mergeCount != 0u || f->window || f->mergePatches || f->mergeRest ||
        f->camera[BS_CAM_HISTORY_COUNT] != 0.0f || f->camera[BS_CAM_HISTORY_EXTRA] != 0.0f)
        return false;
    if (cv_trace_has_stateful_draw(f)) return false;
    id<MTLDevice> dev = bs_metal_device();
    if (!dev) return false;
    const BsTraceBank bank = bs_trace_bank();
    const uint64_t maps_gen = bs_maps_gen();
    if (bank.gen == 0u || !bank.meshes || bank.gen != in->bank_gen ||
        bank.groomGen != in->groom_gen || maps_gen != in->maps_gen)
        return false;

    const BsTraceRegion reg = bs_trace_region();
    // postHalo only widens a cropped trace ROI; full-frame traces ignore it so
    // animating CinemaGrade bloom/halation/CA on a held shot still hits.
    const uint32_t eff_halo = (reg.w > 0u && reg.h > 0u) ? f->postHalo : 0u;
    const uint64_t dev_ptr = (uint64_t)(uintptr_t)(__bridge void *)dev;
    const uint64_t dev_reg = dev.registryID;
    const uint64_t fmt = (uint64_t)MTLPixelFormatRGBA16Float;
    const uint8_t flags[5] = {
        f->detail2x ? 1u : 0u,
        in->has_reveal ? 1u : 0u,
        in->has_spheres ? 1u : 0u,
        in->has_mat_ext ? 1u : 0u,
        in->has_mediums ? 1u : 0u,
    };
    const uint32_t dims[7] = { w, h, reg.x, reg.y, reg.w, reg.h, eff_halo };
    const uint64_t meta[6] = { dev_ptr, dev_reg, fmt, bank.gen, bank.groomGen, maps_gen };
    static const char k_tag[8] = "BSS3DC1";
    static const char *const k_envs[] = {
        "BLOODSHOT_FILTER_GLOSSY",
        "BLOODSHOT_LIGHT_TREE",
        "BLOODSHOT_DENOISE",
        "BLOODSHOT_DENOISE_AUX",
        "BLOODSHOT_DENOISE_F32",
        "BLOODSHOT_DENOISE_QUALITY",
        "BLOODSHOT_OIDN_LIB",
        "BLOODSHOT_NO_QUARTET",
        "BLOODSHOT_NO_BLAS_CACHE",
        "BLOODSHOT_NO_TLAS_CACHE",
        "BLOODSHOT_SYNC_STRIPS",
        "BLOODSHOT_TRACE_BAND_ROWS",
        "BLOODSHOT_AOV",
        "BLOODSHOT_IMPACT_CONTROL",
    };

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, k_tag, (CC_LONG)sizeof(k_tag));
    CC_SHA256_Update(&ctx, meta, (CC_LONG)sizeof(meta));
    CC_SHA256_Update(&ctx, dims, (CC_LONG)sizeof(dims));
    CC_SHA256_Update(&ctx, flags, (CC_LONG)sizeof(flags));
    CC_SHA256_Update(&ctx, in->scene, 32u);
    CC_SHA256_Update(&ctx, in->reveal, 32u);
    CC_SHA256_Update(&ctx, in->spheres, 32u);
    CC_SHA256_Update(&ctx, in->mat_ext, 32u);
    CC_SHA256_Update(&ctx, in->mediums, 32u);
    for (size_t i = 0; i < sizeof(k_envs) / sizeof(k_envs[0]); ++i)
        cv_sha_env(&ctx, k_envs[i]);
    CC_SHA256_Final(out_key, &ctx);
    return true;
}

bool bs_cv_scene3d_cache_hit(const BsCanvas *cv, const uint8_t key[32], uint32_t w, uint32_t h) {
    if (!cv || !key) return false;
    const BsScene3DCache *c = &cv->trace_cache;
    const BsSharedTex *hdr = &cv->exposure.plate;
    id<MTLDevice> dev = bs_metal_device();
    if (!c->valid || !dev || !hdr->tex || !hdr->buf || hdr->tex.device != dev) return false;
    return c->width == w && c->height == h &&
           hdr->tex.width == w && hdr->tex.height == h &&
           hdr->tex.pixelFormat == MTLPixelFormatRGBA16Float &&
           c->format == (uint64_t)MTLPixelFormatRGBA16Float &&
           c->bpr == (uint64_t)hdr->bpr &&
           c->device_ptr == (uint64_t)(uintptr_t)(__bridge void *)dev &&
           c->device_reg == dev.registryID &&
           memcmp(c->key, key, 32u) == 0;
}

void bs_cv_scene3d_cache_store(BsCanvas *cv, const uint8_t key[32], uint32_t w, uint32_t h) {
    if (!cv || !key) return;
    const BsSharedTex *hdr = &cv->exposure.plate;
    id<MTLDevice> dev = bs_metal_device();
    if (!dev || !hdr->tex || !hdr->buf || hdr->tex.device != dev ||
        hdr->tex.width != w || hdr->tex.height != h ||
        hdr->tex.pixelFormat != MTLPixelFormatRGBA16Float) {
        cv->trace_cache.valid = false;
        return;
    }
    cv->trace_cache = (BsScene3DCache){
        .valid = true,
        .width = w,
        .height = h,
        .format = (uint64_t)MTLPixelFormatRGBA16Float,
        .bpr = (uint64_t)hdr->bpr,
        .device_ptr = (uint64_t)(uintptr_t)(__bridge void *)dev,
        .device_reg = dev.registryID,
    };
    memcpy(cv->trace_cache.key, key, 32u);
}

static bool cv_trace_slices_ok(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                               const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
                               const float *p, uint64_t np, const BsVertexPatch *pose) {
    return (!nv || v) && (!ni || i) && (!ns || s) && (!nm || maps) && (!np || p) &&
           (!pose || !pose->length || pose->data);
}

// Only --view-worker can promise that consecutive exposures borrow the
// same immutable Scene.geometry. Consume this promise once, never infer it
// from an address. A sampled tail or any other bank generation invalidates it.
// canvas_begin clears the frame between the control call and scene upload.
// Hold the command here until the next scene is actually bound.
static bool viewerRequest;
static uint32_t viewerMode, viewerStart;
static uint64_t viewerBank;

// A prior sky-only or subset exposure leaves unreferenced meshes unmapped in
// exposure_slots; re-prepare whenever any referenced non-groom mesh lacks a BLAS.
static bool cv_slots_resident(const float *p, uint64_t np) {
    const BsTraceBank bank = bs_trace_bank();
    NSData *slots = bs_trace_bank_slots();
    const NSUInteger meshCount = bank.ranges.length / 16u;
    if (slots.length != meshCount * sizeof(uint32_t)) return false;
    const uint32_t *ranges = bank.ranges.bytes;
    const uint32_t *map = slots.bytes;
    for (uint64_t k = BsCameraFloats; k < np; k += BsInstanceFloats) {
        const float idf = p[k + BS_DRAW_MESH_SLOT];
        if (!(idf >= 0.f && idf < (float)meshCount && floorf(idf) == idf)) continue;
        const NSUInteger m = (NSUInteger)idf;
        if ((ranges[4u * m + 1u] & BsGroom) != 0u) continue;
        if (map[m] == UINT32_MAX) return false;
    }
    return true;
}

static bool cv_prepare_trace(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                             const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
                             const float *p, uint64_t np, const BsVertexPatch *pose) {
    bool fixed = viewerRequest && !pose && np >= BsCameraFloats &&
                 np <= UINT32_MAX && (np - BsCameraFloats) % BsInstanceFloats == 0 &&
                 !p[BS_CAM_HISTORY_COUNT] && !p[BS_CAM_HISTORY_EXTRA];
    viewerRequest = false;
    if (fixed && viewerBank && viewerBank == bs_trace_bank().gen && cv_slots_resident(p, np))
        return bs_trace_exposure(&g_cv.trace, p, np, bs_cv_err, sizeof(bs_cv_err));
    viewerBank = 0;
    bool ok = bs_trace_prepare(&g_cv.trace, v, nv, i, ni, s, ns, maps, nm, p, np, pose, bs_cv_err, sizeof(bs_cv_err));
    if (fixed && ok) viewerBank = bs_trace_bank().gen;
    return ok;
}

// Snapshot every borrowed slice before returning to Blood. No caller memory
// survives into the asynchronous UI flush.
static uint64_t cv_scene3d(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                           const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
                           const float *p, uint64_t np, const BsVertexPatch *pose) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        g_cv.trace_input = (BsScene3DInput){0};
        if (!cv_trace_slices_ok(v, nv, i, ni, s, ns, maps, nm, p, np, pose)) {
            bs_err_set(bs_cv_err, sizeof(bs_cv_err), "invalid Scene3D slice");
        } else {
            const float *ep = p;
            float *owned = NULL;
            const bool was_viewer = viewerRequest;
            memset(&g_cv.trace.reveal, 0, sizeof(g_cv.trace.reveal));
            bs_trace_spheres_clear(&g_cv.trace);
            bs_trace_mat_ext_clear(&g_cv.trace);
            bs_trace_mediums_clear(&g_cv.trace);
            // A viewer owns its sample interval and native-resolution ID buffer.
            g_cv.trace.detail2x = !viewerRequest && (g_cv.blur_flags & BS_CANVAS_TRACE_2X);
            if (viewerRequest) bs_trace_accum(&g_cv.trace, viewerMode, viewerStart);
            // Offline environment overrides must not change a viewer's
            // negotiated sample interval or turn adaptive tracing back on.
            if (g_cv.trace.viewerDraft || g_cv.trace.viewerBatch ||
                bs_trace_apply_env_overrides(p, np, &ep, &owned, bs_cv_err, sizeof(bs_cv_err)))
                ok = cv_prepare_trace(v, nv, i, ni, s, ns, maps, nm, ep, np, pose);
            if (ok) cv_record_scene_input(&g_cv.trace_input, &g_cv.trace, was_viewer, ep, np, pose);
            free(owned);
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_scene3d(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                                                   const uint32_t *s, uint64_t ns,
                                                   const uint32_t *maps, uint64_t nm, const float *p, uint64_t np) {
    return cv_scene3d(v, nv, i, ni, s, ns, maps, nm, p, np, NULL);
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_scene3d_sampled(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                                                           const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
                                                           const float *p, uint64_t np, uint32_t mesh,
                                                           const float *tail, uint64_t count) {
    const BsVertexPatch pose = {tail, count, mesh};
    return cv_scene3d(v, nv, i, ni, s, ns, maps, nm, p, np, &pose);
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_pass_reveal(const float *p, uint64_t n) {
    pthread_mutex_lock(&bs_cv_mu);
    bs_cv_err[0] = '\0';
    const bool ok = bs_trace_reveal_parse(p, n, &g_cv.trace, bs_cv_err, sizeof(bs_cv_err));
    BsScene3DInput *in = &g_cv.trace_input;
    memset(in->reveal, 0, sizeof(in->reveal));
    in->has_reveal = false;
    if (!ok) {
        in->ready = false;
    } else if (in->ready && n > 0u) {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        if (cv_sha_slice(&ctx, p, n, sizeof(float))) {
            CC_SHA256_Final(in->reveal, &ctx);
            in->has_reveal = true;
        } else {
            in->ready = false;
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_spheres(const float *spheres, uint64_t ns,
                                                   const uint32_t *ext, uint64_t ne,
                                                   const uint32_t *spans, uint64_t nsp,
                                                   const float *materials, uint64_t nm) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        bs_cv_err[0] = '\0';
        ok = bs_trace_spheres_parse(spheres, ns, ext, ne, spans, nsp, materials, nm, &g_cv.trace, bs_cv_err, sizeof(bs_cv_err));
        BsScene3DInput *in = &g_cv.trace_input;
        memset(in->spheres, 0, sizeof(in->spheres));
        in->has_spheres = false;
        if (!ok) {
            in->ready = false;
        } else if (in->ready && (ns || ne || nsp || nm)) {
            CC_SHA256_CTX ctx;
            CC_SHA256_Init(&ctx);
            if (cv_sha_slice(&ctx, spheres, ns, sizeof(float)) &&
                cv_sha_slice(&ctx, ext, ne, sizeof(uint32_t)) &&
                cv_sha_slice(&ctx, spans, nsp, sizeof(uint32_t)) &&
                cv_sha_slice(&ctx, materials, nm, sizeof(float))) {
                CC_SHA256_Final(in->spheres, &ctx);
                in->has_spheres = true;
            } else {
                in->ready = false;
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_mat_ext(const uint32_t *exts, uint64_t nexts,
                                                   const uint32_t *ext_of_draw, uint64_t ndraws) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        bs_cv_err[0] = '\0';
        ok = bs_trace_mat_ext_parse(exts, nexts, ext_of_draw, ndraws, &g_cv.trace, bs_cv_err, sizeof(bs_cv_err));
        BsScene3DInput *in = &g_cv.trace_input;
        memset(in->mat_ext, 0, sizeof(in->mat_ext));
        in->has_mat_ext = false;
        if (!ok) {
            in->ready = false;
        } else if (in->ready && (nexts || ndraws)) {
            CC_SHA256_CTX ctx;
            CC_SHA256_Init(&ctx);
            if (cv_sha_slice(&ctx, exts, nexts, sizeof(uint32_t)) &&
                cv_sha_slice(&ctx, ext_of_draw, ndraws, sizeof(uint32_t))) {
                CC_SHA256_Final(in->mat_ext, &ctx);
                in->has_mat_ext = true;
            } else {
                in->ready = false;
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_mediums(const uint32_t *mediums, uint64_t nmed) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        bs_cv_err[0] = '\0';
        ok = bs_trace_mediums_parse(mediums, nmed, &g_cv.trace, bs_cv_err, sizeof(bs_cv_err));
        BsScene3DInput *in = &g_cv.trace_input;
        memset(in->mediums, 0, sizeof(in->mediums));
        in->has_mediums = false;
        if (!ok) {
            in->ready = false;
        } else if (in->ready && nmed > 0u) {
            CC_SHA256_CTX ctx;
            CC_SHA256_Init(&ctx);
            if (cv_sha_slice(&ctx, mediums, nmed, sizeof(uint32_t))) {
                CC_SHA256_Final(in->mediums, &ctx);
                in->has_mediums = true;
            } else {
                in->ready = false;
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

// Inputs for a standalone linear-radiance pathtrace probe. Callers use designated initializers so
// unused optional extensions (reveal, spheres, material extensions, mediums, control) default to 0.
typedef struct {
    const float *v;
    uint64_t nv;
    const uint32_t *i;
    uint64_t ni;
    const uint32_t *s;
    uint64_t ns;
    const uint32_t *maps;
    uint64_t nm;
    const float *p;
    uint64_t np;
    const float *reveal;
    uint64_t nr;
    const float *spheres;
    uint64_t nsp_f;
    const uint32_t *sp_ext;
    uint64_t nsp_e;
    const uint32_t *sp_spans;
    uint64_t nsp_s;
    const float *sp_mats;
    uint64_t nsp_m;
    const uint32_t *mat_exts;
    uint64_t nme;
    const uint32_t *ext_of_draw;
    uint64_t neod;
    const uint32_t *mediums;
    uint64_t nmed;
    uint32_t w;
    uint32_t h;
    uint32_t control;
    float *out;
    uint64_t len;
} BsCanvasReadbackSpec;

// Standalone GPU probes bypass the display transform and read actual linear radiance.
static uint64_t cv_pathtrace_readback(const BsCanvasReadbackSpec *spec) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        BsTrace frame = {0};
        BsSharedTex plate = {0};
        bs_cv_err[0] = '\0';
        const uint32_t ctrl_mask = BsControlGeneric | BsControlWhite | BsControlWide;
        if (!spec->out || !spec->w || !spec->h || (uint64_t)spec->w * spec->h > spec->len / 4) {
            bs_cv_fail("invalid linear readback size");
        } else if (!cv_trace_slices_ok(spec->v, spec->nv, spec->i, spec->ni, spec->s, spec->ns,
                                       spec->maps, spec->nm, spec->p, spec->np, NULL)) {
            bs_cv_fail("invalid Scene3D slice");
        } else if (spec->control &&
                   ((spec->control & ~ctrl_mask) || spec->np < BsCameraFloats || !spec->p || spec->p[65])) {
            bs_cv_fail("reference controls require a spatial Scene3D packet");
        } else if (bs_trace_reveal_parse(spec->reveal, spec->nr, &frame, bs_cv_err, sizeof(bs_cv_err))) {
            const float *ep = spec->p;
            float *owned = NULL;
            // Linear probes bypass FilmCli and the canvas flags.
            const char *detail = getenv("BLOODSHOT_TRACE_DETAIL");
            uint32_t scale = 1;
            bool prep = (!detail || !*detail ||
                         bs_trace_parse_u32_env("BLOODSHOT_TRACE_DETAIL", detail, 1, 2, &scale,
                                                bs_cv_err, sizeof(bs_cv_err)));
            frame.detail2x = scale == 2;
            prep = prep && bs_trace_apply_env_overrides(spec->p, spec->np, &ep, &owned, bs_cv_err, sizeof(bs_cv_err)) &&
                        bs_trace_prepare(&frame, spec->v, spec->nv, spec->i, spec->ni, spec->s, spec->ns,
                                         spec->maps, spec->nm, ep, spec->np, NULL, bs_cv_err, sizeof(bs_cv_err)) &&
                        bs_trace_spheres_parse(spec->spheres, spec->nsp_f, spec->sp_ext, spec->nsp_e,
                                               spec->sp_spans, spec->nsp_s, spec->sp_mats, spec->nsp_m,
                                               &frame, bs_cv_err, sizeof(bs_cv_err)) &&
                        bs_trace_mediums_parse(spec->mediums, spec->nmed, &frame, bs_cv_err, sizeof(bs_cv_err)) &&
                        bs_trace_mat_ext_parse(spec->mat_exts, spec->nme, spec->ext_of_draw, spec->neod,
                                               &frame, bs_cv_err, sizeof(bs_cv_err));
            free(owned);
            if (prep) {
                frame.control = spec->control | BsControlLinear;
                id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
                if (!cb) bs_cv_fail("Scene3D probe command buffer unavailable");
                else {
                    bs_trace_oidn_set_dof(bs_trace_has_dof(&frame));
                    ok = bs_trace_render(cb, &frame, &plate, nil, spec->w, spec->h, bs_cv_err, sizeof(bs_cv_err));
                    bs_trace_oidn_set_dof(false);
                }
                if (ok) {
                    for (uint32_t y = 0; y < spec->h; ++y) {
                        const __fp16 *row = (const __fp16 *)((const uint8_t *)plate.buf.contents + y * plate.bpr);
                        for (uint32_t x = 0; x < spec->w * 4; ++x)
                            spec->out[(uint64_t)y * spec->w * 4 + x] = row[x];
                    }
                }
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_pathtrace_control(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                                                      const uint32_t *s, uint64_t ns,
                                                      const uint32_t *maps, uint64_t nm, const float *p, uint64_t np,
                                                      uint32_t w, uint32_t h, uint32_t control, float *out, uint64_t len) {
    // A control-only request has no geometry, camera or output. Keep the
    // viewer range separate from the renderer's fixed-size camera packet.
    if (control == BsControlViewer && !(nv || ni || ns || nm || np || len)) {
        if (w > BsViewerDraft || h > 1024) return 0;
        pthread_mutex_lock(&bs_cv_mu);
        viewerRequest = w != BsViewerClose;
        if (!viewerRequest) viewerBank = 0;
        viewerMode = w;
        viewerStart = h;
        if (!viewerRequest || w == BsViewerOff) {
            bs_trace_accum(&g_cv.trace, BsViewerOff, 0);
            bs_cv_scene3d_cache_invalidate(&g_cv);
        }
        pthread_mutex_unlock(&bs_cv_mu);
        return 1;
    }
    return cv_pathtrace_readback(&(BsCanvasReadbackSpec){
        .v = v, .nv = nv, .i = i, .ni = ni, .s = s, .ns = ns, .maps = maps, .nm = nm, .p = p, .np = np,
        .w = w, .h = h, .control = control, .out = out, .len = len,
    });
}

BLOODSHOT_EXPORT uint64_t bloodshot_pathtrace_linear(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                                                     const uint32_t *s, uint64_t ns,
                                                     const uint32_t *maps, uint64_t nm, const float *p, uint64_t np,
                                                     uint32_t w, uint32_t h, float *out, uint64_t len) {
    return cv_pathtrace_readback(&(BsCanvasReadbackSpec){
        .v = v, .nv = nv, .i = i, .ni = ni, .s = s, .ns = ns, .maps = maps, .nm = nm, .p = p, .np = np,
        .w = w, .h = h, .out = out, .len = len,
    });
}

BLOODSHOT_EXPORT uint64_t bloodshot_pathtrace_linear_reveal(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                                                            const uint32_t *s, uint64_t ns,
                                                            const uint32_t *maps, uint64_t nm, const float *p, uint64_t np,
                                                            const float *reveal, uint64_t nr,
                                                            uint32_t w, uint32_t h, float *out, uint64_t len) {
    return cv_pathtrace_readback(&(BsCanvasReadbackSpec){
        .v = v, .nv = nv, .i = i, .ni = ni, .s = s, .ns = ns, .maps = maps, .nm = nm, .p = p, .np = np,
        .reveal = reveal, .nr = nr,
        .w = w, .h = h, .out = out, .len = len,
    });
}

BLOODSHOT_EXPORT uint64_t bloodshot_pathtrace_linear_spheres(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                                                             const uint32_t *s, uint64_t ns,
                                                             const uint32_t *maps, uint64_t nm, const float *p, uint64_t np,
                                                             const float *spheres, uint64_t nsp_f,
                                                             const uint32_t *sp_ext, uint64_t nsp_e,
                                                             const uint32_t *sp_spans, uint64_t nsp_s,
                                                             const float *sp_mats, uint64_t nsp_m,
                                                             uint32_t w, uint32_t h, float *out, uint64_t len) {
    return cv_pathtrace_readback(&(BsCanvasReadbackSpec){
        .v = v, .nv = nv, .i = i, .ni = ni, .s = s, .ns = ns, .maps = maps, .nm = nm, .p = p, .np = np,
        .spheres = spheres, .nsp_f = nsp_f, .sp_ext = sp_ext, .nsp_e = nsp_e,
        .sp_spans = sp_spans, .nsp_s = nsp_s, .sp_mats = sp_mats, .nsp_m = nsp_m,
        .w = w, .h = h, .out = out, .len = len,
    });
}

BLOODSHOT_EXPORT uint64_t bloodshot_pathtrace_linear_mat_ext(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                                                             const uint32_t *s, uint64_t ns,
                                                             const uint32_t *maps, uint64_t nm, const float *p, uint64_t np,
                                                             const uint32_t *mat_exts, uint64_t nme,
                                                             const uint32_t *ext_of_draw, uint64_t neod,
                                                             uint32_t w, uint32_t h, float *out, uint64_t len) {
    return cv_pathtrace_readback(&(BsCanvasReadbackSpec){
        .v = v, .nv = nv, .i = i, .ni = ni, .s = s, .ns = ns, .maps = maps, .nm = nm, .p = p, .np = np,
        .mat_exts = mat_exts, .nme = nme, .ext_of_draw = ext_of_draw, .neod = neod,
        .w = w, .h = h, .out = out, .len = len,
    });
}

BLOODSHOT_EXPORT uint64_t bloodshot_pathtrace_linear_mediums(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                                                             const uint32_t *s, uint64_t ns,
                                                             const uint32_t *maps, uint64_t nm, const float *p, uint64_t np,
                                                             const uint32_t *mat_exts, uint64_t nme,
                                                             const uint32_t *ext_of_draw, uint64_t neod,
                                                             const uint32_t *mediums, uint64_t nmed,
                                                             uint32_t w, uint32_t h, float *out, uint64_t len) {
    return cv_pathtrace_readback(&(BsCanvasReadbackSpec){
        .v = v, .nv = nv, .i = i, .ni = ni, .s = s, .ns = ns, .maps = maps, .nm = nm, .p = p, .np = np,
        .mat_exts = mat_exts, .nme = nme, .ext_of_draw = ext_of_draw, .neod = neod,
        .mediums = mediums, .nmed = nmed,
        .w = w, .h = h, .out = out, .len = len,
    });
}

BLOODSHOT_EXPORT uint64_t bloodshot_pathtrace_chart(const float *p, uint64_t np, float *out, uint64_t n) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok;
    @autoreleasepool {
        ok = bs_trace_chart(p, np, out, n, bs_cv_err, sizeof(bs_cv_err));
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}
