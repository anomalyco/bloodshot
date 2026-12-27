// Scene3D uploads, viewer accumulation control, and standalone linear-radiance pathtrace probes
// for the post-pass GPU canvas.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"
#import "../gpu/pathtrace_overrides.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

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

static bool cv_prepare_trace(const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
                             const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
                             const float *p, uint64_t np, const BsVertexPatch *pose) {
    bool fixed = viewerRequest && !pose && np >= BsCameraFloats + BsInstanceFloats &&
                 np <= UINT32_MAX && (np - BsCameraFloats) % BsInstanceFloats == 0 &&
                 !p[BS_CAM_HISTORY_COUNT] && !p[BS_CAM_HISTORY_EXTRA];
    viewerRequest = false;
    if (fixed && viewerBank && viewerBank == bs_trace_bank().gen)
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
        if (!cv_trace_slices_ok(v, nv, i, ni, s, ns, maps, nm, p, np, pose)) {
            bs_err_set(bs_cv_err, sizeof(bs_cv_err), "invalid Scene3D slice");
        } else {
            const float *ep = p;
            float *owned = NULL;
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
                else ok = bs_trace_render(cb, &frame, &plate, nil, spec->w, spec->h, bs_cv_err, sizeof(bs_cv_err));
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
        if (!viewerRequest || w == BsViewerOff)
            bs_trace_accum(&g_cv.trace, BsViewerOff, 0);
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
