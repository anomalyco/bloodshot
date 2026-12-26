// D3D12 has no in-submit hook: gpu.h pumps the flushed UI into this
// canvas. Its bind groups and embedded WGSL must change together.
#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include "../linux/effects.h"
#include "../gpu/cinema_abi.h"
#include "../linux/layer_map.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <webgpu/webgpu.h>

#include "../vendor/ui/win/ui_win.h"

static const char shader[] = {
#embed "shutter.wgsl.inc"
    ,
#embed "../linux/display.wgsl.inc"
    , 0};
typedef struct {
  WGPUDevice device;
  WGPUComputePipeline pipeline, warp;
  WGPUBuffer sum, output, params, canvas, filtered;
  uint32_t w, h;
} Resources;
static _Thread_local Resources gpu;
static _Thread_local struct {
  uint64_t host;
  uint32_t w, h;
  struct {
    float weight;
    uint32_t flags, stride, seed;
    float grade[16], layer[16], lens[16];
  } params;
  bool drawn, ready, high, grade, read_layer;
  float cinema[BS_CINEMA_SLOTS];
  WGPUTexture pending;
  float scale, rects[4096];
  uint32_t stamps;
  uint64_t count;
  float fx[EffectWords];
  char error[BS_ERROR_CAP];
} frame;

static uint64_t fail(const char *msg) {
  bs_err_set(frame.error, sizeof frame.error, msg);
  return 0;
}
#include "gpu.h"
uint64_t bloodshot_canvas_last_error(uint8_t *p, uint64_t n) {
  return bs_err_copy(frame.error, sizeof frame.error, p, n);
}
#include "../linux/canvas_wgpu_shared.h"
#include "../linux/geometry.h"
static void reset(void) {
  clear_pipelines();
  const WGPUBuffer bufs[] = {gpu.canvas, gpu.filtered, gpu.sum, gpu.output,
                             gpu.params};
  bs_canvas_release_wgpu(gpu.warp, gpu.pipeline, bufs,
                         sizeof bufs / sizeof bufs[0], gpu.device);
  if (frame.pending) {
    wgpuTextureRelease(frame.pending);
    frame.pending = NULL;
  }
  win_release_frame();
  gpu = (Resources){0};
}
static bool prepare(WGPUDevice d, uint32_t w, uint32_t h) {
  if (gpu.device == d && gpu.w == w && gpu.h == h)
    return true;
  if (!(frame.params.flags & 1))
    return false;
  reset();
  if (!bs_canvas_create_shutter_pipelines(d, shader, sizeof(shader) - 1,
                                          &gpu.pipeline, &gpu.warp))
    return false;
  gpu.filtered = buffer(d, 16, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
  gpu.canvas = buffer(d, 16ull * w * h, WGPUBufferUsage_Storage);
  gpu.sum = buffer(d, 16ull * w * h, WGPUBufferUsage_Storage);
  gpu.output = buffer(d, 4ull * frame.params.stride * h,
                      WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  gpu.params = buffer(d, sizeof frame.params,
                      WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  if (!gpu.pipeline || !gpu.warp || !gpu.sum || !gpu.canvas || !gpu.output ||
      !gpu.params || !gpu.filtered) {
    reset();
    return false;
  }
  wgpuDeviceAddRef(d);
  gpu.device = d;
  gpu.w = w;
  gpu.h = h;
  return true;
}
static void draw(void *ctx, void *device, void *encoder, void *target,
                 uint32_t w, uint32_t h) {
  (void)ctx;
  if (w != frame.w || h != frame.h ||
      wgpuTextureGetFormat(target) != WGPUTextureFormat_BGRA8UnormSrgb) {
    fail("unexpected headless surface size or format");
    return;
  }
  if (!prepare(device, w, h)) {
    fail("cannot initialize the GPU shutter");
    return;
  }
  // A single-sample frame with no post-passes, grade, or queued geometry
  // already holds its final BGRA8 pixels in `target` (matching linux/canvas.c).
  bool has_grade = bs_canvas_has_grade(frame.grade, frame.params.grade);
  if (!frame.stamps && !frame.count && !geometry.count && !frame.params.layer[8] &&
      !has_grade && frame.params.flags == 19u && frame.params.weight == 1.0f) {
    frame.ready = true;
    frame.drawn = true;
    return;
  }
  unsigned before = geometry.count;
  if (!render_source(encoder, target)) return;
  if (frame.stamps || frame.count || frame.params.layer[8]) {
    frame.read_layer = geometry.count != before;
    wgpuTextureAddRef(target);
    if (frame.pending) wgpuTextureRelease(frame.pending);
    frame.pending = target;
    return;
  }
  WGPUQueue q = wgpuDeviceGetQueue(device);
  wgpuQueueWriteBuffer(q, gpu.params, 0, &frame.params, sizeof frame.params);
  wgpuQueueRelease(q);
  const WGPUBuffer bufs[] = {
      gpu.sum, gpu.output, gpu.params, gpu.canvas, gpu.filtered,
  };
  if (!bs_canvas_dispatch_shutter(&(BsShutterDispatchSpec){
          .device = device, .encoder = encoder, .target = target, .w = w, .h = h,
          .flags = frame.params.flags, .shutter = gpu.pipeline, .warp = gpu.warp,
          .bufs = bufs, .nbufs = 5})) {
    fail("cannot bind Windows shutter");
    return;
  }
  if ((frame.params.flags & BS_CANVAS_RESOLVE_MASK) == BS_CANVAS_RESOLVE_MASK) {
    bs_canvas_copy_output(encoder, gpu.output, frame.params.stride, target, w, h);
    frame.ready = true;
  }
  frame.drawn = true;
}
static _Thread_local UiGpu *high;
#include "../linux/filter_upload.h"
static uint64_t pixels(uint8_t *out, uint64_t n) {
  return frame.high ? ui_gpu_read_pixels(high, out, n)
                    : blood_ui_read_pixels(frame.host, out, n);
}
extern uint64_t bloodshot_shader_last_error(uint8_t *, uint64_t);
extern uint64_t bloodshot_shader_apply_slice(uint8_t *, uint64_t, uint32_t,
                                                uint32_t, float, const float *,
                                                uint64_t, uint32_t);
static bool prefilter(void) {
  // win.ui is the original D3D12 flush. Only a submitted geometry pass
  // (sprites, mesh or puppet) makes the wgpu texture a newer source.
  uint8_t *ink = win.ui;
  size_t size = 4ull * frame.w * frame.h;
  if (frame.read_layer && !win_read(ink, size, frame.w, frame.h))
    return fail("cannot read back submitted Windows geometry");
  if (frame.stamps &&
      !bloodshot_shader_apply_slice(ink, size, frame.w, frame.h, frame.scale,
                                       frame.rects, 16 * frame.stamps, frame.stamps)) {
    size_t n = bloodshot_shader_last_error((uint8_t *)frame.error, sizeof frame.error - 1);
    frame.error[n] = 0;
    return n ? false : fail("stamp rendering failed");
  }
  // The warp samples the effect result. Defocus belongs to the warped
  // shape, so postpone just that blur when a puppet is still queued.
  float sigma = geometry.indices ? 0 : frame.params.layer[8];
  if (frame.count || sigma) {
    if (size > SIZE_MAX / 4u) return fail("Windows prefilter plane too large");
    uint64_t need = 4ull * size;
    if (win.linear_len < need) {
      uint8_t *next = realloc(win.linear, (size_t)need);
      if (!next) return fail("cannot allocate Windows prefilter plane");
      win.linear = next;
      win.linear_len = need;
    }
    if (!upload_filtered(win.queue, win.linear, ink, sigma, NULL)) return false;
  } else if (!win_upload(ink, frame.w, frame.h)) {
    return false;
  }
  frame.stamps = 0;
  frame.count = 0;
  if (sigma) frame.params.layer[8] = 0;
  return true;
}
void bloodshot_canvas_ui_done(void) {
  bool ok = win_pump();
  while (frame.pending) {
    WGPUTexture pending = frame.pending;
    frame.pending = NULL;
    ok = ok && prefilter() && win_submit();
    wgpuTextureRelease(pending);
  }
  if (!ok) {
    clear_jobs();
    frame.drawn = frame.ready = false;
  }
}
// UI normally uses the desktop's 1x/2x scale. For 4x stills render the same
// point-space draw buffers into a separate high density offscreen target.

static _Thread_local uint64_t generation;
uint64_t bloodshot_canvas_4x_open(uint32_t w, uint32_t h) {
  if (high || !w || !h || w > 2048 || h > 2048)
    return 0;
  high = ui_gpu_create(NULL, w, h, 4);
  if (!high)
    return 0;
  frame.ready = false;
  return ++generation;
}
void bloodshot_canvas_4x_close(uint64_t id) {
  if (high && id == generation) {
    ui_gpu_destroy(high);
    high = NULL;
  }
}
uint64_t bloodshot_canvas_4x_font(uint64_t id, uint32_t slot,
                                     const uint8_t *spec, uint64_t len,
                                     uint32_t weight) {
  return high && id == generation &&
         ui_gpu_register_face(high, slot, spec, len, weight);
}
uint64_t bloodshot_canvas_4x_image(uint64_t id, uint32_t slot,
                                      const uint8_t *rgba, uint64_t len,
                                      uint32_t w, uint32_t h) {
  if (slot & UI_IMAGE_EXTERNAL)
    return high && id == generation &&
           ui_gpu_upload_external_pixels(high, slot & ~UI_IMAGE_EXTERNAL, rgba, len, w, h, w * 4, 0);
  return high && id == generation &&
         ui_gpu_upload_image(high, slot, rgba, len, w, h);
}
uint64_t bloodshot_canvas_4x_png(uint64_t id, const uint8_t *path,
                                    uint64_t n) {
  if (!high || id != generation || !path || !n || n >= 4096 ||
      memchr(path, 0, n))
    return 0;
  char name[4096];
  memcpy(name, path, n);
  name[n] = 0;
  // The D3D12 target does not hold the wgpu post passes; save the resolved
  // texture only when a 4x post pass is ready. An unarmed target still saves
  // raw through the UI renderer.
  if (frame.high && frame.ready)
    return win_save_png(name);
  return ui_gpu_save_png(high, name) ? 1 : 0;
}
void bloodshot_canvas_4x_flush(uint64_t id, const QuadInst *quads,
                                  uint64_t nq, const void *tris, uint64_t nt,
                                  const void *icons, uint64_t ni,
                                  const TextRun *runs, uint64_t nr,
                                  const uint8_t *text, uint64_t len,
                                  const StrokeInst *strokes, uint64_t ns,
                                  const ImageInst *images, uint64_t nm,
                                  const ClipRect *clips, uint64_t nc) {
  if (!high || id != generation)
    return;
  if (!win.armed)
    frame.ready = false;
  (void)icons;
  if (ni) {
    fail("4x icon batches unsupported");
    return;
  }
  ui_gpu_render(high, quads, (uint32_t)nq, tris, (uint32_t)nt, runs,
                (uint32_t)nr, text, len, strokes, (uint32_t)ns, images,
                (uint32_t)nm, clips, (uint32_t)nc, 0, 0);
  bloodshot_canvas_ui_done();
}
static bool arm(void) {
  return win_arm();
}
uint64_t bloodshot_canvas_begin(uint64_t av, uint32_t blur, float weight,
                                   uint32_t flags) {
  clear_jobs();
  win_disarm();
  if (frame.pending) {
    wgpuTextureRelease(frame.pending);
    frame.pending = NULL;
  }
  frame.stamps = 0;
  frame.count = 0;
  frame.params.layer[8] = 0;
  if (av)
    return fail("video export goes through ffmpeg");
  frame.error[0] = 0;
  frame.drawn = frame.ready = false;
  frame.params.flags = blur ? (flags & 7u) : 3;
  frame.params.weight = blur ? weight : 1;
  return 1;
}
uint64_t bloodshot_canvas_arm_base(uint64_t host, uint32_t w, uint32_t h,
                                      float scale, const float *rects,
                                      uint64_t nr, uint32_t count,
                                      uint32_t tails, uint32_t final,
                                      const float *lens, uint64_t nl,
                                      const float *grade, uint64_t ng,
                                      uint32_t seed) {
  if (!(scale > 0.0f) || !isfinite(scale))
    return fail("invalid canvas scale");
  if (!bs_canvas_validate_stamps(rects, nr, count, frame.error,
                                 sizeof frame.error))
    return 0;
  if ((tails & 1) && (!lens || nl < 16))
    return fail("invalid lens or stamp list");
  if (!bs_canvas_validate_size("Windows", "canvas/sum", w, h, frame.error,
                               sizeof frame.error))
    return 0;
  float cinema[BS_CINEMA_SLOTS] = {0};
  cinema[BS_CINEMA_STAR] = BS_CINEMA_STAR_INHERIT;
  bool want_grade = false;
  if (tails & 2) {
    const char *gerr = bs_canvas_parse_grade(grade, ng, cinema, &want_grade);
    if (gerr) return fail(gerr);
  }
  const uint32_t prev_w = frame.w, prev_h = frame.h;
  frame.w = w;
  frame.h = h;
  frame.params.stride = (w + 63) & ~63u;
  if (!arm()) {
    frame.w = prev_w;
    frame.h = prev_h;
    return fail("canvas needs a headless wgpu target");
  }
  frame.scale = scale;
  frame.stamps = count;
  if (count)
    memcpy(frame.rects, rects, 16ull * count * sizeof(float));
  if (tails & 1) {
    frame.params.flags |= 32u;
    memcpy(frame.params.lens, lens, sizeof frame.params.lens);
  }
  frame.grade = want_grade;
  frame.params.flags |= final ? 16u : 0u;
  frame.host = host;
  frame.high = scale == 4.0f;
  frame.params.seed = seed;
  memset(frame.params.grade, 0, sizeof frame.params.grade);
  memcpy(frame.cinema, cinema, sizeof frame.cinema);
  if (!frame.grade)
    memcpy(frame.params.grade, frame.cinema, sizeof frame.params.grade);
  return 1;
}
uint64_t bloodshot_canvas_arm_layer(
    uint32_t has_fb_bounds, const float *fb_bounds_ptr, uint64_t fb_bounds_len,
    const float *rects_ptr, uint64_t rects_len, uint32_t rect_count,
    const float *layer_params_ptr, uint64_t layer_params_len,
    const float *effects_ptr, uint64_t effects_len, const void *mesh_ptr,
    uint64_t mesh_len, uint32_t isolation, const float *outer_ptr,
    uint64_t outer_len, uint32_t is_final) {
  (void)has_fb_bounds;
  (void)fb_bounds_ptr;
  (void)fb_bounds_len;
  (void)outer_ptr;
  (void)outer_len;
  if (!frame.drawn || !layer_params_ptr || layer_params_len < 16 ||
      isolation || layer_params_ptr[15] || !bs_layer_pose(layer_params_ptr))
    return fail("unsupported layer transform, isolation or matte");
  FxPlan plan;
  const char *error = bs_effects(effects_ptr, effects_len, &plan);
  if (error) return fail(error);
  if (plan.backdrop) return fail("light wrap requires a readable backdrop");
  if (!bs_canvas_set_stamps(rects_ptr, rects_len, rect_count, frame.rects,
                            &frame.stamps, frame.error, sizeof frame.error))
    return 0;
  if (mesh_len && !mesh_layer(mesh_ptr, mesh_len)) return 0;
  frame.drawn = false;
  frame.count = effects_len;
  if (effects_len)
    memcpy(frame.fx, effects_ptr, effects_len * sizeof(float));
  memcpy(frame.params.layer, layer_params_ptr, sizeof frame.params.layer);
  bs_layer_map(frame.params.layer, NULL);
  frame.params.flags = (frame.params.flags & 39u) | 8u | (is_final ? 16u : 0u);
  return arm();
}

uint64_t bloodshot_canvas_arm_hud(void) {
  if (!frame.drawn || !(frame.params.flags & 32u))
    return fail("missing scene for lens HUD");
  frame.drawn = false;
  frame.params.flags = (frame.params.flags & 39u) | 64u | 16u;
  return arm();
}
uint64_t bloodshot_canvas_finish(void) {
  // A direct flush_offscreen caller may finish without an explicit ui_done.
  // The normal capture path already consumed the one-shot arm.
  if (win.armed || frame.pending)
    bloodshot_canvas_ui_done();
  if (!frame.drawn) {
    if (!frame.error[0])
      fail("no headless draw");
    return 0;
  }
  return 1;
}
extern uint64_t bloodshot_cinema_post_slice(uint8_t *, uint64_t, uint32_t,
                                               uint32_t, const float *,
                                               uint64_t, uint32_t);
uint64_t bloodshot_canvas_read_bgra(uint8_t *out, uint64_t n, uint32_t w,
                                       uint32_t h) {
  if (!out || !w || !h || (uint64_t)w * h > n / 4u)
    return fail("GPU canvas output BGRA slice too small");
  bool ok = frame.ready && frame.w == w && frame.h == h &&
            win_read(out, n, w, h);
  return ok && (!frame.grade ||
                bloodshot_cinema_post_slice(out, n, w, h, frame.cinema, BS_CINEMA_SLOTS,
                                               frame.params.seed));
}

uint64_t bloodshot_canvas_read_preview(uint8_t *out, uint64_t n, uint32_t w,
                                          uint32_t h, uint32_t dw, uint32_t dh,
                                          uint32_t left, uint32_t top,
                                          uint32_t cw, uint32_t ch) {
  return bs_canvas_read_preview(&(BsCanvasPreviewSpec){
      .ready = frame.ready, .fw = frame.w, .fh = frame.h,
      .read_bgra = bloodshot_canvas_read_bgra, .out = out, .n = n,
      .w = w, .h = h, .dw = dw, .dh = dh, .left = left, .top = top, .cw = cw, .ch = ch});
}// Scene3D is a separate linear plate. Never substitute the last UI frame
// when the scene asks for geometry that this backend cannot yet expose.
uint64_t bloodshot_canvas_scene3d(const float *, uint64_t, const uint32_t *, uint64_t,
                                     const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                     const float *, uint64_t) {
  return fail("Scene3D is unavailable on the Windows canvas");
}
uint64_t bloodshot_canvas_scene3d_sampled(const float *, uint64_t, const uint32_t *, uint64_t,
                                             const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                             const float *, uint64_t, uint32_t, const float *, uint64_t) {
  return fail("sampled Scene3D geometry is unavailable on the Windows canvas");
}
uint64_t bloodshot_pathtrace_linear(const float *, uint64_t, const uint32_t *, uint64_t,
                                       const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                       const float *, uint64_t, uint32_t, uint32_t, float *, uint64_t) {
  return fail("no Windows linear path tracer");
}
uint64_t bloodshot_pathtrace_linear_reveal(const float *, uint64_t, const uint32_t *, uint64_t,
                                              const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                              const float *, uint64_t, const float *, uint64_t,
                                              uint32_t, uint32_t, float *, uint64_t) {
  return fail("no Windows linear path tracer");
}
uint64_t bloodshot_pathtrace_linear_spheres(const float *, uint64_t, const uint32_t *, uint64_t,
                                               const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                               const float *, uint64_t, const float *, uint64_t,
                                               const uint32_t *, uint64_t, const float *, uint64_t,
                                               uint32_t, uint32_t, float *, uint64_t) {
  return fail("no Windows linear path tracer");
}
uint64_t bloodshot_pathtrace_linear_mat_ext(const float *, uint64_t, const uint32_t *, uint64_t,
                                            const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                            const float *, uint64_t, const uint32_t *, uint64_t,
                                            const uint32_t *, uint64_t,
                                            uint32_t, uint32_t, float *, uint64_t) {
  return fail("no Windows linear path tracer");
}
uint64_t bloodshot_pathtrace_linear_mediums(const float *, uint64_t, const uint32_t *, uint64_t,
                                            const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                            const float *, uint64_t, const uint32_t *, uint64_t,
                                            const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                            uint32_t, uint32_t, float *, uint64_t) {
  return fail("no Windows linear path tracer");
}
uint64_t bloodshot_pathtrace_control(const float *, uint64_t, const uint32_t *, uint64_t,
                                        const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                        const float *, uint64_t, uint32_t, uint32_t, uint32_t, float *, uint64_t) {
  return fail("no Windows path tracing controls");
}
uint64_t bloodshot_pathtrace_chart(const float *, uint64_t, float *, uint64_t) {
  return fail("no Windows path tracing chart");
}

uint64_t bloodshot_canvas_negative(uint32_t w, uint32_t h, const uint8_t *path, uint64_t n) {
  (void)w;
  (void)h;
  (void)path;
  (void)n;
  return fail("linear negative capture is unavailable on the Windows canvas");
}


uint32_t bloodshot_viewer_mouse(uint32_t op, int32_t *out, size_t count) {
    (void)op;
    (void)out;
    (void)count;
    return 0;
}
