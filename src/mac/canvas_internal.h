// The GPU-pass encoders the post-pass canvas (canvas_mac.m) chains on one command buffer:
// ShaderStamp, LayerComp, MacroLens, CinemaGrade, the shutter and the encoder's IOSurface output.
//
// Each pass also keeps its standalone `bloodshot_*_slice` entry point over a tight BGRA8 frame,
// which the GPU unit tests drive.

#ifndef BLOODSHOT_CANVAS_INTERNAL_H
#define BLOODSHOT_CANVAS_INTERNAL_H

#import "metal_shared.h"
#import "canvas_format.h"
#import "hdr_internal.h"
#import "lens_cards_internal.h"
#import "pathtrace_internal.h"
#import "fx_internal.h"
#import "particle_internal.h"
#import "puppet_internal.h"
#import "cinema_internal.h"
#import <CoreVideo/CVPixelBuffer.h>
#include <math.h>
#include <pthread.h>

#pragma GCC visibility push(hidden)

enum {
    BS_SH_STRIDE = 16,
    BS_SH_MAX_RECTS = 256,
    BS_SH_INLINE_BYTES = 4096, // larger uploads use a shared buffer, only safe for synchronous draws
    BS_LP_COUNT = 16,
};

enum {
    BS_LY_TX = 0,
    BS_LY_TY = 1,
    BS_LY_SX = 2,
    BS_LY_SY = 3,
    BS_LY_ROT = 4,
    BS_LY_AX = 5,
    BS_LY_AY = 6,
    BS_LY_OPACITY = 7,
    BS_LY_SIGMA = 8,
    BS_LY_BLEND = 9,
    BS_LY_XX = 10,
    BS_LY_XY = 11,
    BS_LY_YX = 12,
    BS_LY_YY = 13,
    BS_LY_AFFINE = 14,
    BS_LY_MATTE = 15,
    BS_LY_COUNT = 16,
};

// Draw in UI order on a fresh, transparent target. Geometry is borrowed only until return.
struct QuadInst;
struct ImageInst;
struct TriInst;
enum { BS_UI_OVERLAY = 4 }; // ui.QUAD_OVERLAY, also used by triangles
bool bs_batch_raster(id<MTLCommandBuffer> cb, id<MTLTexture> target,
                     const struct QuadInst *quads, uint64_t nq, const struct TriInst *tris, uint64_t nt,
                     char *err, size_t cap);

// One oversized project mesh, serialized with the rest of the canvas.
typedef struct {
    id<MTLBuffer> buffer;
    id<MTLRenderPipelineState> pipeline;
    id<MTLCommandBuffer> draw;
    uint32_t count;
} BsLayerMesh;

bool bs_mesh_upload(BsLayerMesh *mesh, const struct TriInst *tris, uint64_t count, float scale, char *err, size_t cap);
bool bs_mesh_encode(BsLayerMesh *mesh, id<MTLCommandBuffer> cb, id<MTLTexture> target, char *err, size_t cap);
bool bs_mesh_complete(BsLayerMesh *mesh, char *err, size_t cap);

// `flags` of one shutter sub-frame (`bs_blur_encode_step`, `bloodshot_canvas_begin`).
enum {
    BS_BLUR_FIRST = 1u,   // starts the sum
    BS_BLUR_LAST = 2u,    // ends it: resolve to sRGB
    BS_BLUR_DITHER = 4u,  // motion-masked TPDF dither on resolve
    BS_CANVAS_DEEP = 8u,  // any frame, blurred or not: composite in floats (canvas_film_mac.m)
    BS_CANVAS_TRACE_2X = 16u, // only the Scene3D plate runs at twice the output dimensions
};

// ShaderStamp's kernel source (shader_stamps_mac.m), one constant string.
NSString *bs_shader_stamp_msl(void);

bool bs_shader_bounds_pt(
    const float *rects,
    uint32_t count,
    float *out_x0,
    float *out_y0,
    float *out_x1,
    float *out_y1
);

// Device-pixel ink before filters: logical framebuffer bounds plus ShaderStamps,
// padded for rasterization and clipped to the frame. False for an empty layer.
static inline bool bs_canvas_ink_box(uint32_t width, uint32_t height, float scale, const float *fb,
                                    const float *rects, uint32_t rect_count, long box[4]) {
    float x0 = 1.0e30f, y0 = 1.0e30f, x1 = -1.0e30f, y1 = -1.0e30f;
    if (fb) {
        x0 = fb[0]; y0 = fb[1];
        x1 = fb[2]; y1 = fb[3];
    }
    float sx0 = 0.0f, sy0 = 0.0f, sx1 = 0.0f, sy1 = 0.0f;
    if (rect_count > 0u && bs_shader_bounds_pt(rects, rect_count, &sx0, &sy0, &sx1, &sy1)) {
        x0 = fminf(x0, sx0); y0 = fminf(y0, sy0);
        x1 = fmaxf(x1, sx1); y1 = fmaxf(y1, sy1);
    }
    return bs_device_box(x0, y0, x1, y1, 4.0f, scale, width, height, box);
}

bool bs_shader_encode_buf(
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> img_buf,
    id<MTLTexture> plate,
    uint32_t stride_px,
    uint32_t width,
    uint32_t height,
    float scale,
    const float *rects,
    uint32_t count,
    char *err_buf,
    size_t err_cap
);

// InkWater (shader_ink_mac.m): true when `rects` holds a live KIND 6 head; encodes each one
// onto `cb`, laid under what `img_buf` holds. ShaderStamp calls it before its own kernel.
bool bs_ink_present(const float *rects, uint32_t count);
bool bs_ink_encode_buf(
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> img_buf,
    uint32_t stride_px,
    uint32_t width,
    uint32_t height,
    float scale,
    const float *rects,
    uint32_t count,
    char *err_buf,
    size_t err_cap
);

// A custom-shader stamp (KIND 7, src/gpu/shader.blood) packs as two rects: a head carrying the
// rect, time, alpha, the compiled pipeline handle, the camera zoom and flags (slot 9: bit 0 under,
// bit 1 OIDN denoise; slots 0..9,
// then params 0..5 in slots 10..15), and a payload rect (KIND 8 in slot 0, params 6..15 in slots
// 1..10). `bs_custom_present` is true when `rects` holds a live head; `bs_custom_encode_buf`
// runs each one on `cb` over `img_buf`. ShaderStamp calls both (shader_mac.m).
bool bs_custom_present(const float *rects, uint32_t count);
typedef struct {
    float rects[BS_SH_MAX_RECTS * BS_SH_STRIDE];
    uint32_t count;
    bool denoise;
} BsLinearStamps;
void bs_custom_split_linear(float *rects, uint32_t *count, BsLinearStamps *base, BsLinearStamps *post);
typedef struct {
    id<MTLCommandBuffer> cb;
    id<MTLBuffer> img_buf;
    bool linear;
    id<MTLTexture> plate;
    id<MTLTexture> primary;
    uint32_t stride_px;
    uint32_t width;
    uint32_t height;
    float scale;
    const float *rects;
    uint32_t count;
    char *err_buf;
    size_t err_cap;
} BsCustomEncodeSpec;
bool bs_custom_encode_buf(const BsCustomEncodeSpec *spec);

// Custom Metal shaders (shader_custom_mac.m): arbitrary MSL compute kernels, compiled once and
// cached by source + entry (1-based handle, 0 with the reason in `err_buf`), then run over one
// rect of a tight BGRA8 frame. The uniform layout each kernel sees is documented in that file and
// mirrored by `CUSTOM_MSL_PREAMBLE` in src/gpu/shader_registry.blood. The `bloodshot_*` C ABI
// wrappers live in shader_mac.m, beside the other ShaderStamp exports.
uint32_t bs_custom_compile_msl(
    const char *msl_src,
    size_t src_len,
    const char *entry_name,
    char *err_buf,
    size_t err_cap
);
uint32_t bs_custom_compile_slice(
    const uint8_t *msl_ptr,
    uint64_t msl_len,
    const uint8_t *entry_ptr,
    uint64_t entry_len
);
uint64_t bs_custom_dispatch_custom(
    uint8_t *bgra_ptr,
    uint64_t bgra_len,
    uint32_t width,
    uint32_t height,
    float scale,
    uint64_t handle,
    float rx,
    float ry,
    float rw,
    float rh,
    float time_s,
    float alpha,
    const float *params,
    uint64_t param_count
);
uint64_t bs_custom_last_error(uint8_t *out_ptr, uint64_t out_len);

// The canvas lock protects this pool. Only the current sample's prefix is readable;
// Metal retains the underlying buffers until their command buffers complete.
enum { BS_MATTE_MAX = 64, BS_MATTE_LIMIT = 256u << 20 };
typedef struct {
    id<MTLBuffer> buf;
    uint32_t tag;
    uint32_t rect[4];  // x, y, width, height in canvas pixels
} BsMatte;

typedef struct {
    BsMatte slots[BS_MATTE_MAX];
    unsigned count;
    NSUInteger bytes;
} BsMattePool;

// One active linear canvas, reused by disjoint ranges. The next arm is only
// consumed on a real flush; a culled last layer still leaves a resolve due.
typedef struct {
    id<MTLTexture> surface;
    uint32_t active, armed;
    float pose[BS_LY_COUNT], armed_pose[BS_LY_COUNT];
} BsIsolation;

// Where a finished frame goes: planes over the encoder's own memory, in the layout it takes.
typedef struct {
    id<MTLTexture> dst, chroma;    // chroma only for a two-plane layout
    id<MTLTexture> signal;         // interleaved R16Unorm RGB48LE target for BS_OUT_RGB48
    id<MTLBuffer> yuv_buf;         // tightly packed planar YUV420P for the FFmpeg pipe
    uint32_t yuv_w, yuv_h, yuv_frame;
    BsOutput output;
    bool straight_alpha;
} BsAvTarget;

// Per-frame staged Scene3D input digests (SHA-256) captured under bs_cv_mu before
// canvas_encode runs. Cleared by canvas_begin and each Scene3D upload.
typedef struct {
    bool ready, was_viewer, has_history;
    bool has_reveal, has_spheres, has_mat_ext, has_mediums;
    uint64_t bank_gen, groom_gen, maps_gen;
    uint8_t scene[32], reveal[32], spheres[32], mat_ext[32], mediums[32];
} BsScene3DInput;

// 1-entry hold-cache tag for BsCanvas.exposure.plate (no extra GPU allocation).
// Valid only while exposure.plate holds the exact completed output of the last
// eligible bs_trace_render call on this canvas.
typedef struct {
    bool valid;
    uint32_t width, height;
    uint64_t format, bpr, device_ptr, device_reg;
    uint8_t key[32];
} BsScene3DCache;

// A mixed shutter develops each side with the grade of its last tap.
typedef struct {
    bool seen, first, separated;
    float weight, params[BS_PRINT_SLOTS];
    uint32_t seed;
} BsShutterGrade;

typedef struct {
    // The frame, from canvas_begin and canvas_arm_base.
    BsAvTarget av;                 // av.dst nil: the frame stays on the canvas
    uint64_t av_handle;
    bool deep;                     // the picture so far is `film`, not `frame`
    bool deep_active;              // true only between canvas_begin(deep) and end_frame
    bool blur_on;
    float blur_weight;
    uint32_t blur_flags;           // BS_BLUR_*
    uint32_t width, height;
    float scale;
    uint32_t tails;                // BS_TAIL_*
    float lens_params[BS_LP_COUNT];
    float cinema_params[BS_PRINT_SLOTS];
    uint32_t cinema_seed;
    // The armed flush.
    uint32_t mode;                 // BS_CV_*
    bool is_final;                 // runs the tails on its own command buffer
    bool step_ok;                  // the last armed flush encoded
    bool tails_done;
    uint32_t sh_count;
    float sh_rects[BS_SH_MAX_RECTS * BS_SH_STRIDE];
    long ly_bx0, ly_by0, ly_bx1, ly_by1;
    MTLRegion ly_copy_reg;
    float ly_params[BS_LY_COUNT];
    float adjust_strength, adjust_clear[4];
    uint32_t adjust_route;
    BsFxStack fx;
    BsMattePool mattes;
    BsIsolation isolation;
    BsLayerMesh mesh;
    // Size-keyed textures, kept across frames.
    BsTrace trace;
    BsScene3DInput trace_input;
    BsScene3DCache trace_cache;
    BsCards cards;
    uint64_t exr_handle, exr_picture;
    float exr_gain;
    BsExposure exposure;           // optional scene-linear background and title integral
    BsExposure backdrop;           // camera misses behind Scene3D, independent of indirect light
    id<MTLTexture> primary;        // RG32F, only for post-Scene3D stamps
    bool linear, linear_receipt, av_linear_receipt, negative_ready, film_ready, film_graded;
    BsDualTex frame;               // the picture so far
    BsDualTex alt;                 // the next pass's output, swapped with `frame`
    BsDualTex layer;               // a layer with its own ShaderStamps
    id<MTLTexture> film;           // a deep canvas's picture so far: linear, premultiplied, 0..1
    id<MTLTexture> film_layer;     // the layer being laid on it, decoded
    id<MTLTexture> film_background; // its copy after the first paint, while a shutter reuses it
    id<MTLTexture> batch_target;   // cleared on every native draw, never shared with UI
    id<MTLTexture> blur_accum;
    BsShutterGrade hdr_grade, flat_grade;
    id<MTLTexture> flat_sum;       // allocated only when both kinds of tap occur
    id<MTLTexture> blur_minmax;
    BsParticles particles;
    BsPuppet puppet;
} BsCanvas;

// Makes `*tex` a private, canvas-sized texture for `role`, keeping one that already is. False, with
// `*tex` nil, if allocation fails. Contents are undefined after a new allocation.
static inline bool bs_canvas_texture_ensure(const BsCanvas *cv, id<MTLTexture> __strong *tex, BsCanvasRole role) {
    const MTLPixelFormat format = bs_canvas_format(role);
    id<MTLTexture> t = *tex;
    if (t && t.width == cv->width && t.height == cv->height && t.pixelFormat == format) return true;
    *tex = nil;  // free the old size first
    *tex = bs_metal_texture(format, cv->width, cv->height, bs_canvas_usage(role), 1u);
    return *tex != nil;
}

BsMatte *bs_find_matte(BsMattePool *pool, uint32_t tag);
bool bs_canvas_shutter_glow(const BsCanvas *cv, id<MTLTexture> src);
bool bs_canvas_adjustment(BsCanvas *cv, id<MTLCommandBuffer> cb, char *err, size_t cap);

// Closes the isolated group that is open, laying it on the picture, and opens `group` (0: none).
bool bs_isolation_select(BsCanvas *cv, uint32_t group, id<MTLCommandBuffer> cb, char *err, size_t cap);

// The float canvas (canvas_film_mac.m). `prepare` allocates it, `load` starts the picture from an
// 8-bit raster, `layer` decodes the armed layer's raster into `film_layer`, `tails` adds a shutter sample and, on the last
// one, writes the frame.
// `finished` is the last frame before it was rounded, nil if there is none.
bool bs_film_prepare(BsCanvas *cv, char *err, size_t cap);
bool bs_film_load(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src, char *err, size_t cap);
bool bs_film_layer(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src, char *err, size_t cap);
bool bs_film_tails(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> hud, char *err, size_t cap);
bool bs_film_mixed(BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src, bool barrier, char *err, size_t cap);
void bs_blur_end_phase(void);
id<MTLTexture> bs_film_finished(const BsCanvas *cv);
enum { BS_FILM_VIDEO_PREMUL = 1u, BS_FILM_VIDEO_LINEAR = 2u, BS_FILM_VIDEO_ALPHA = 4u, BS_FILM_VIDEO_BT709 = 8u };
bool bs_canvas_deep_active(void);
void bs_film_video_clear_bound(void);
void bs_film_video_set_bound(uint32_t slot, id<MTLTexture> tex);
id<MTLTexture> bs_film_video_bound_tex(uint32_t slot);
// When `ring` is non-NULL (caller holds the reader lock), reuses an exclusively owned, unbound
// matching slot or stores a fresh texture in `ring`, advancing `*ring_next` past the chosen slot.
id<MTLTexture> bs_film_video_linearize(CVPixelBufferRef pixels, uint32_t flags,
                                       id<MTLTexture> __strong *ring, uint32_t ring_len,
                                       uint32_t *ring_next, char *err, size_t cap);
bool bs_film_sample_plate(const BsCanvas *cv, id<MTLCommandBuffer> cb, id<MTLTexture> src,
                          id<MTLTexture> dst, const struct ImageInst *image, char *err, size_t cap);
void bs_exr_plate_clear_bound(void);
id<MTLTexture> bs_exr_plate_bound_tex(uint32_t slot);
bool bs_exr_plate_expose(id<MTLCommandBuffer> cb, BsExposure *e, uint64_t handle, uint64_t picture,
                         float gain, uint32_t w, uint32_t h, char *err, size_t cap);
bool bs_canvas_layer_box(uint32_t width, uint32_t height, float scale, bool filtered, bool has_fb_bounds,
                         const float *fb, const float *rects, uint32_t rect_count, bool *sparse, long box[4]);

static inline bool bs_clip_rect_u32(long *x0, long *y0, long *x1, long *y1, const uint32_t r[4]) {
    if ((long)r[0] > *x0) *x0 = (long)r[0];
    if ((long)r[1] > *y0) *y0 = (long)r[1];
    if ((long)(r[0] + r[2]) < *x1) *x1 = (long)(r[0] + r[2]);
    if ((long)(r[1] + r[3]) < *y1) *y1 = (long)(r[1] + r[3]);
    return *x1 > *x0 && *y1 > *y0;
}

bool bs_layer_valid_route(float route);

bool bs_layer_plan_bounds(
    uint32_t width,
    uint32_t height,
    long bx0,
    long by0,
    long bx1,
    long by1,
    const float *params,
    MTLRegion *out_copy_region
);

// Lays a layer on `linear_dst`, or on the 8-bit `frame_buf` when that is nil. A `linear_dst` with
// no `frame_buf` is the picture itself and keeps 0..1; an isolated group keeps light above 1.
bool bs_layer_encode_buf(
    BsMattePool *mattes,
    id<MTLCommandBuffer> cb,
    id<MTLTexture> layer_srgb,
    id<MTLTexture> linear_dst,
    id<MTLBuffer> frame_buf, uint32_t stride_px,
    uint32_t width, uint32_t height,
    long bx0, long by0, long bx1, long by1,
    const float *params,
    bool need_layer_barrier,
    id<MTLBuffer> glow_ink,
    char *err_buf,
    size_t err_cap
);

// Owned by the 4x canvas. Only the current shutter's first completed command
// can supply pixels; the backing storage can survive consecutive shutters.
typedef struct {
    id<MTLTexture> mid, resolved;
    id<MTLBuffer> dirty;
    id<MTLCommandBuffer> source;
    float params[BS_LP_COUNT];
} BsLensCache;

// Encodes `MacroLens` onto `cb`, writing sRGB BGRA8 texels into `dst_unorm` (or unquantized,
// unclamped linear RGBA when `dst_unorm` is RGBA16Float/RGBA32Float, for the float canvas).
bool bs_lens_encode_tex(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> src_srgb,
    id<MTLTexture> hud_srgb,
    id<MTLTexture> dst_unorm,
    uint32_t width,
    uint32_t height,
    const float *params,
    bool need_buf_barrier,
    BsLensCache *cache,
    uint32_t blur_flags,
    char *err_buf,
    size_t err_cap
);

// Encodes `CinemaGrade` onto `cb`, writing sRGB BGRA8 texels into `dst_unorm` (or unquantized
// linear premultiplied RGBA when `dst_unorm` is RGBA16Float/RGBA32Float, for the float canvas).
// Sets `*out_noop` to true without
// encoding when all grade strengths are zero.
// With non-nil ink, src is scene-linear and ink is premultiplied display-linear.
// With separated_star, src.a is the exposure of direct stellar hits.
bool bs_cinema_encode_tex(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> src_srgb,
    id<MTLTexture> ink,
    id<MTLTexture> dst_unorm,
    uint32_t width,
    uint32_t height,
    const float *params,
    uint32_t grain_seed,
    bool separated_star,
    bool *out_noop,
    char *err_buf,
    size_t err_cap
);

// Encodes one shutter sub-frame `src` (`BGRA8Unorm` or its sRGB alias) onto `cb`: added to the
// RGBA32F `accum_tex`, or on `BS_BLUR_LAST` resolved to sRGB into `resolve_dst_unorm`.
bool bs_blur_encode_step(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> src,
    id<MTLTexture> accum_tex,
    id<MTLTexture> minmax_tex,
    id<MTLTexture> resolve_dst_unorm,
    uint32_t width,
    uint32_t height,
    float weight,
    uint32_t flags,
    bool need_barrier,
    char *err_buf,
    size_t err_cap
);

// The dither phase of the open shutter sum: how many sub-frames are already in it while its resolve
// dithers (`BS_BLUR_DITHER`), else 0. A pass that dithers its own sub-frame offsets its pattern
// by it, so the sum averages that dither away (shutter_mac.m).
uint32_t bs_blur_dither_phase(void);

// Shared post-pass canvas state across canvas_mac.m and canvas_*_mac.m.
enum { BS_CV_IDLE = 0u, BS_CV_BASE, BS_CV_LAYER, BS_CV_ADJUST, BS_CV_HUD };
enum { BS_TAIL_LENS = 1u, BS_TAIL_CINEMA = 2u };
enum { BS_BATCH_PASSES = 8, BS_KEY_PARTS = 8, BS_COMP_MAX = 4 };

typedef struct BsReplay BsReplay;
extern pthread_mutex_t bs_cv_mu;
extern char bs_cv_err[BS_ERR_CAP];
extern BsCanvas bs_cv_canvases[BS_COMP_MAX + 1];
extern BsReplay *const bs_cv_replays;
extern uint32_t bs_cv_selected;

#define g_cv (bs_cv_canvases[bs_cv_selected])
#define g_replay (bs_cv_replays[bs_cv_selected])

// Border margin (px) needed around a cropped Scene3D plate for downstream spatial grade passes.
static inline uint32_t bs_cv_trace_post_halo(const BsCanvas *cv) {
    const float *cp = cv->cinema_params;
    // A full plate is needed for long diffraction rays and the emulsion tail.
    if (cp[BS_PRINT_DIFFRACTION] > 0 || cp[BS_PRINT_HALATION] > 0)
        return MAX(cv->width, cv->height);
    if (cp[BS_PRINT_CA] > 0) return 16u + (uint32_t)ceilf(fminf(cp[BS_PRINT_CA], BS_CINEMA_CA_DEVICE_MAX));
    const bool opt = cp[BS_CINEMA_OPTICAL_ENABLED] > 0.5f;
    const bool glow = opt
        ? (cp[BS_CINEMA_OPTICAL_VEILING] > 0.0f)
        : (cp[BS_CINEMA_BLOOM] > 0.0f || cp[BS_CINEMA_HALATION] > 0.0f ||
           cp[BS_CINEMA_VEIL] > 0.0f || cp[BS_CINEMA_COATING] > 0.0f ||
           cp[BS_CINEMA_STAR] > 0.0f || cp[BS_CINEMA_DIFFUSION] > 0.0f);
    const bool spatial = cp[BS_CINEMA_CA] > 0.0f || cp[BS_CINEMA_MTF_SOFT] > 0.0f ||
                         cp[BS_CINEMA_CORNER_SOFT] > 0.0f || cp[BS_CINEMA_DISTORT_K1] != 0.0f ||
                         cp[BS_CINEMA_GATE_WEAVE] > 0.0f;
    return (glow || spatial) ? 16u : 0u;
}

void bs_cv_fail(const char *msg);
// Decoded parameters for arming the GPU canvas base pass (canvas_mac.m).
typedef struct {
    uint64_t ui_host;
    uint32_t width, height;
    float scale;
    const float *rects_ptr;
    uint64_t rects_len;
    uint32_t rect_count, tails;
    bool is_final;
    const float *lens_ptr;
    uint64_t lens_len;
    const float *cinema_ptr;
    uint64_t cinema_len;
    uint32_t cinema_seed;
} BsCanvasBaseSpec;

void bs_cv_scene3d_cache_invalidate(BsCanvas *cv);
bool bs_cv_scene3d_cache_key(const BsCanvas *cv, bool has_backdrop, bool mutates_plate,
                             uint32_t w, uint32_t h, uint8_t out_key[32]);
bool bs_cv_scene3d_cache_hit(const BsCanvas *cv, const uint8_t key[32], uint32_t w, uint32_t h);
void bs_cv_scene3d_cache_store(BsCanvas *cv, const uint8_t key[32], uint32_t w, uint32_t h);
bool bs_cv_encode_flush(id<MTLCommandBuffer> cb, uint32_t mode, id<MTLTexture> src);
bool bs_cv_encode_tails(id<MTLCommandBuffer> cb, id<MTLTexture> base, id<MTLTexture> hud);
bool bs_cv_verify_linear_receipt(const BsDualTex *t, uint32_t w, uint32_t h);
bool bs_cv_completed_locked(void);
void bs_cv_end_frame_locked(bool ok);
void bs_canvas_post_pass(void *ctx, void *mtl_device, void *mtl_cmd_buf, void *mtl_target_tex,
                         uint32_t w_pt, uint32_t h_pt, float scale);

id<MTLCommandBuffer> bs_cv_take_batch_locked(void);
bool bs_cv_submit_locked(void);
bool bs_cv_try_empty_scene3d_base_locked(void);
bool bs_cv_try_deep_video_sync_locked(const struct QuadInst *quads, uint64_t nq, const struct ImageInst *image);
void bs_cv_discard_locked(void);
void bs_cv_reset_replay(bool release);
void bs_cv_replay_owner(uint64_t host, uint32_t width, uint32_t height, uint32_t tails);

// The native 4x renderer has its own handle table, independent of WindowShell.
bool bs_canvas_4x_bind_video(uint64_t handle, uint64_t slot, CVPixelBufferRef pixels, uint32_t flags);
bool bs_canvas_4x_bind_texture(uint64_t handle, uint64_t slot, id<MTLTexture> tex, uint32_t flags);

// Stages a fresh IOSurface-backed pixel buffer from `av_handle`'s pool as the next frame and
// yields its planes as writable textures, so the canvas renders into VideoToolbox memory. False,
// with the reason in `err_buf`, on failure.
bool bs_av_stage_target(uint64_t av_handle, BsAvTarget *target, char *err_buf, size_t err_cap);

// Instead of the final blit, convert linear-premultiplied sRGB into straight-alpha ProRes.
bool bs_av_encode_straight(id<MTLCommandBuffer> cb, id<MTLTexture> src_unorm, id<MTLTexture> dst_unorm,
                           bool need_buf_barrier, char *err_buf, size_t err_cap);

// Converts a finished BGRA8Unorm frame to tightly packed BT.709 limited-range planar YUV420P.
bool bs_av_encode_yuv420p(id<MTLCommandBuffer> cb, id<MTLTexture> src_unorm, id<MTLBuffer> dst_yuv,
                          uint32_t w, uint32_t h, uint32_t frame_ix, bool need_buf_barrier,
                          char *err_buf, size_t err_cap);
bool bs_yuv420_stage(uint64_t handle, BsAvTarget *target);
bool bs_yuv420_mark(uint64_t handle, bool ok);

// Seeds (verify=false, alpha 0) or checks (verify=true, alpha 255) the four corner pixels of a
// staged opaque 1-mip BGRA8 AVAssetWriter pixel buffer to catch a missed or partial linear resolve.
bool bs_av_linear_receipt(uint64_t av_handle, uint32_t w, uint32_t h, bool verify, char *err_buf, size_t err_cap);

// Marks `av_handle`'s staged pixel buffer captured (`ok`) or drops it.
void bs_av_mark_captured(uint64_t av_handle, bool ok);

#pragma GCC visibility pop

#endif
