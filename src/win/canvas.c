// D3D12 has no in-submit hook: gpu.h pumps the flushed UI into this
// canvas. Its bind groups and embedded WGSL match src/linux/canvas.c.
#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include "../linux/negative.h"
#include "../mac/negative_exr.h"
#include "../gpu/pathtrace_overrides.h"
#include "../linux/custom.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <webgpu/webgpu.h>

#include "../vendor/ui/win/ui_win.h"
#include "../linux/routes.h"
#include "../linux/compute.h"
#include "../linux/effects.h"

static const char shader[] = {
#embed "../linux/shutter.wgsl.inc"
    ,
#embed "../linux/display.wgsl.inc"
    , 0};
enum { ChildMax = 4 };
static _Thread_local unsigned selected;
typedef struct {
  WGPUTexture image;
  uint32_t w, h;
  uint64_t version;
} Picture;
typedef struct {
  Picture pictures[ChildMax];
  WGPUDevice device;
  WGPUComputePipeline pipeline, warp;
  WGPUBuffer sum, output, params, canvas, plate, filtered, staging;
  uint32_t w, h;
  Routes routes;
} Resources;
static _Thread_local Resources devices[ChildMax+1];
#define gpu (devices[selected])
typedef struct {
  uint64_t host;
  uint32_t w, h;
  struct {
    float weight;
    uint32_t flags, stride, seed;
    float grade[16], layer[16], lens[16], stock[4], paper[4];
    uint32_t roi[4];
    float clear[4];
  } params;
  float outer[16];
  uint32_t group;
  WGPUTexture surface;
  bool drawn, ready, finished, high, grade, deep, read_layer;
  float cinema[BS_PRINT_SLOTS];
  Negative film;
  uint64_t exr_handle, exr_picture;
  float exr_gain;
  WGPUTexture pending;
  float scale, rects[4096];
  uint32_t stamps;
  uint64_t count;
  FxPlan plan;
  FxInputs inputs;
  Cubes cubes;
  Grids grids;
  float fx[EffectWords];
  char error[BS_ERROR_CAP];
  bool armed, aborted;
  uint8_t links[UI_MAX_EXTERNAL], *snapshot;
  uint64_t version;
} Frame;
static _Thread_local Frame stages[ChildMax+1];
#define frame (stages[selected])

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
static void drop_pictures(void) {
  for (unsigned i = 0; i < ChildMax; ++i) {
    Picture *pic = &gpu.pictures[i];
    if (pic->image) wgpuTextureRelease(pic->image);
    *pic = (Picture){0};
  }
}
static void reset(void) {
  // Only release the selected slot's shutter resources; win_target owns the
  // shared bridge texture and UI readback buffer across lazy prepare() calls
  // and precomp slot switches.
  drop_pictures();
  clear_pipelines();
  release_routes(&gpu.routes);
  const WGPUBuffer bufs[] = {gpu.staging, gpu.filtered, gpu.plate, gpu.canvas,
                             gpu.sum, gpu.output, gpu.params};
  bs_canvas_release_wgpu(gpu.warp, gpu.pipeline, bufs,
                         sizeof bufs / sizeof bufs[0], gpu.device);
  gpu = (Resources){0};
}
static bool prepare(WGPUDevice d, uint32_t w, uint32_t h) {
  if (gpu.device == d && gpu.w == w && gpu.h == h) {
    if (frame.film.active && wgpuBufferGetSize(gpu.plate) < 16ull * w * h) {
      WGPUBuffer larger = buffer(d, 16ull * w * h,
                                 WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
      if (!larger) return false;
      wgpuBufferRelease(gpu.plate);
      gpu.plate = larger;
    }
    return true;
  }
  if (!(frame.params.flags & BS_CANVAS_FIRST))
    return false;
  reset();
  if (!bs_canvas_create_shutter_pipelines(d, shader, sizeof(shader) - 1,
                                          &gpu.pipeline, &gpu.warp))
    return false;
  gpu.plate = buffer(d, frame.film.active ? 16ull * w * h : 16,
                     WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
  gpu.filtered = buffer(d, 16, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
  gpu.routes.empty = buffer(d, 16, WGPUBufferUsage_Storage);
  gpu.routes.isolated = buffer(d, 16, WGPUBufferUsage_Storage);
  gpu.canvas = buffer(d, 16ull * w * h, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  gpu.sum = buffer(d, 16ull * w * h, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  gpu.output = buffer(d, 4ull * frame.params.stride * h,
                      WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  gpu.params = buffer(d, sizeof frame.params,
                      WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  if (!gpu.plate || !gpu.pipeline || !gpu.warp || !gpu.sum || !gpu.canvas || !gpu.output ||
      !gpu.params || !gpu.routes.empty || !gpu.routes.isolated || !gpu.filtered) {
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
  frame.armed = false;
  if (frame.aborted) return;
  if (w != frame.w || h != frame.h ||
      wgpuTextureGetFormat(target) != WGPUTextureFormat_BGRA8UnormSrgb) {
    fail("unexpected headless surface size or format");
    return;
  }
  // A single-sample opaque/sRGB frame with no post-passes, grade, paper,
  // external links, or queued GPU geometry already holds its final BGRA8
  // pixels in `target`; skip compiling/running the identity shutter dispatch
  // and allocating shutter storage buffers.
  bool has_grade = bs_canvas_has_grade(frame.grade, frame.params.grade);
  bool has_paper = frame.params.paper[0] != 0.f || frame.params.paper[1] != 0.f ||
                   frame.params.paper[2] != 0.f || frame.params.paper[3] != 0.f;
  bool has_links = false;
  for (unsigned i = 0; i < UI_MAX_EXTERNAL; ++i) {
    if (frame.links[i]) { has_links = true; break; }
  }
  if (!frame.deep && !frame.stamps && !frame.count && !geometry.count && !frame.film.active &&
      !frame.params.layer[BS_LAYER_BLUR] && !frame.params.layer[BS_LAYER_ROUTE] &&
      !frame.group && !selected && !frame.surface && !has_links && !has_grade &&
      !has_paper && frame.params.flags == BS_CANVAS_SINGLE_FINAL &&
      frame.params.weight == 1.0f) {
    frame.ready = true;
    frame.drawn = true;
    return;
  }
  if (!prepare(device, w, h)) {
    if (!frame.error[0]) fail("cannot initialize Windows shutter");
    return;
  }
  unsigned before = geometry.count;
  if (!render_source(encoder, target)) return;
  if (frame.stamps || frame.count || frame.params.layer[BS_LAYER_BLUR]) {
    frame.read_layer = geometry.count != before;
    wgpuTextureAddRef(target);
    if (frame.pending) wgpuTextureRelease(frame.pending);
    frame.pending = target;
    return;
  }
  if ((frame.params.flags & InGroup) && !frame.surface) {
    wgpuTextureAddRef(target);
    frame.surface = target;
  }
  bool print = frame.film.active &&
               (frame.params.flags & BS_CANVAS_RESOLVE_MASK) == BS_CANVAS_RESOLVE_MASK;
  if (print) {
    const char *error = bs_develop_print(&frame.film, frame.cinema, frame.params.seed);
    if (error) { fail(error); return; }
  }
  WGPUQueue q = wgpuDeviceGetQueue(device);
  if (print)
    wgpuQueueWriteBuffer(q, gpu.plate, 0, frame.film.sample.px, 16ull * w * h);
  if (frame.deep) frame.params.flags |= BS_CANVAS_DEEP_OUT;
  wgpuQueueWriteBuffer(q, gpu.params, 0, &frame.params, sizeof frame.params);
  wgpuQueueRelease(q);
  const WGPUBuffer bufs[] = {
      gpu.sum, gpu.output, gpu.params, gpu.canvas, gpu.plate,
      frame.params.layer[BS_LAYER_ROUTE] ? gpu.routes.current : gpu.routes.empty,
      gpu.routes.isolated, gpu.filtered,
  };
  if (!bs_canvas_dispatch_shutter(&(BsShutterDispatchSpec){
          .device = device, .encoder = encoder, .target = target, .w = w, .h = h,
          .flags = frame.params.flags, .shutter = gpu.pipeline, .warp = gpu.warp,
          .bufs = bufs, .nbufs = 8})) {
    if (!frame.error[0]) fail("cannot bind Windows shutter");
    return;
  }
  if ((frame.params.flags & BS_CANVAS_RESOLVE_MASK) == BS_CANVAS_RESOLVE_MASK) {
    bs_canvas_copy_output(encoder, gpu.output, frame.params.stride, target, w, h);
    frame.ready = true;
  }
  frame.drawn = true;
}
#include "../linux/isolation.h"
static _Thread_local UiGpu *high;
static bool arm(void);
static uint64_t win_ui_pixels(uint8_t *out, uint64_t n) {
  return frame.high ? ui_gpu_read_pixels(high, out, n)
                    : blood_ui_read_pixels(frame.host, out, n);
}
static uint64_t pixels(uint8_t *out, uint64_t n) {
  // win.ui is the original D3D12 flush. Only a submitted geometry pass
  // (sprites, mesh, puppet, or precomp) makes the wgpu texture a newer source.
  if (frame.read_layer)
    return win_read(out, n, frame.w, frame.h) ? n : 0;
  if (!win.ui || win.owner != selected || win.ui_len < n || n > (uint64_t)SIZE_MAX)
    return 0;
  memcpy(out, win.ui, (size_t)n);
  return n;
}
#include "../linux/prefilter.h"
void bloodshot_canvas_ui_done(void) {
  bool ok = win_pump();
  while (frame.pending) {
    WGPUTexture texture = frame.pending;
    frame.pending = NULL;
    if (ok) {
      ok = prefilter(texture, win.queue) && dispatch(texture);
      if (ok && win.device) {
        wgpuDevicePoll(win.device, false, NULL);
        if (win.instance) wgpuInstanceProcessEvents(win.instance);
        ok = frame.error[0] == 0;
      }
    }
    wgpuTextureRelease(texture);
  }
  if (!ok) {
    clear_jobs();
    frame.drawn = frame.ready = false;
  }
}
#include "../linux/children.h"
// UI normally uses the desktop's 1x/2x scale. For 4x stills render the same
// point-space draw buffers into a separate high density offscreen target.

static _Thread_local uint64_t generation;
uint64_t bloodshot_canvas_4x_open(uint32_t w, uint32_t h) {
  if (high || !w || !h || w > 2048 || h > 2048)
    return 0;
  high = ui_gpu_create(NULL, w, h, 4);
  if (!high)
    return 0;
  frame.ready = frame.finished = false;
  return ++generation;
}
extern void bs_video_bind_invalidate_slot(bool, uint64_t, uint32_t);
extern void bs_video_bind_invalidate_high(uint64_t);
void bloodshot_canvas_4x_close(uint64_t id) {
  if (high && id == generation) {
    bs_video_bind_invalidate_high(id);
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
  if (slot & UI_IMAGE_EXTERNAL) {
    bs_video_bind_invalidate_slot(true, id, slot & ~UI_IMAGE_EXTERNAL);
    return high && id == generation && w <= UINT32_MAX / 4u &&
           ui_gpu_upload_external_pixels(high, slot & ~UI_IMAGE_EXTERNAL, rgba,
                                         len, w, h, w * 4u, 0);
  }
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
  // texture only when a 4x post pass has finished. For an unarmed target, read
  // back tight premultiplied BGRA8 and encode via win_png so translucent pixels
  // are unpremultiplied in linear light (ui_gpu_save_png only swizzles BGRA).
  if (frame.high && frame.finished)
    return win_save_png(name);
  uint64_t dims = ui_gpu_read_pixels(high, NULL, 0);
  uint32_t w = (uint32_t)(dims >> 32), h = (uint32_t)(dims & 0xFFFFFFFFu);
  if (!w || !h || (uint64_t)w * h > (uint64_t)SIZE_MAX / 4u)
    return 0;
  uint64_t total = 4ull * w * h;
  uint8_t *px = malloc((size_t)total);
  bool ok = px && ui_gpu_read_pixels(high, px, total) == total &&
            win_png(name, px, w, h);
  free(px);
  return ok ? 1 : 0;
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
  if (!frame.armed)
    frame.ready = frame.finished = false;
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
  memset(frame.params.layer, 0, sizeof frame.params.layer);
  clear_group();
  frame.armed = frame.aborted = frame.read_layer = false;
  memset(frame.links, 0, sizeof frame.links);
  gpu.routes.count = 0;
  if (av)
    return fail("video export goes through ffmpeg");
  frame.error[0] = 0;
  frame.drawn = frame.ready = false;
  frame.finished = frame.film.traced = false;
  frame.exr_handle = 0;
  const bool deep = (flags & BS_CANVAS_BEGIN_DEEP) != 0u;
  if (blur && !(flags & BS_CANVAS_FIRST) && deep != frame.deep)
    return fail("a shutter cannot change canvas between its samples");
  frame.deep = deep;
  frame.params.flags = blur ? (flags & BS_CANVAS_BLUR_MASK) : BS_CANVAS_SINGLE_TAP;
  frame.params.weight = blur ? weight : 1;
  return 1;
}
uint64_t bloodshot_canvas_try_batch(const void *quads, uint64_t nq,
                                    const void *tris, uint64_t nt,
                                    const void *images, uint64_t nm,
                                    uint64_t other, const uint64_t *picture,
                                    uint64_t nk) {
  // Metal's dual-source vibrancy shader writes a tint into a punched hole.
  // Windows UI clears it instead. Recover the backing color under the UI when
  // the first base operation replaces the entire canvas. Never consume the
  // batch: the normal UI draw still owns the ink. Decode binary16 lanes via
  // BsHalf so MSVC x86_64 builds do not emit __extendhfsf2 calls.
  if (!(frame.params.flags & (BS_CANVAS_LAYER | BS_CANVAS_HUD)) && nq && quads) {
    QuadInst q;
    memcpy(&q, quads, sizeof q);
    uint16_t radii[4], fill[4];
    static_assert(sizeof q.radii == sizeof radii && sizeof q.fill == sizeof fill);
    memcpy(radii, &q.radii, sizeof radii);
    memcpy(fill, &q.fill, sizeof fill);
    bool full = q.kind == 1 && !q.flags && q.rect[0] <= 0 && q.rect[1] <= 0 &&
                (q.rect[0] + q.rect[2]) * frame.scale >= frame.w &&
                (q.rect[1] + q.rect[3]) * frame.scale >= frame.h;
    for (int i = 0; i < 4; ++i)
      full = full && !(radii[i] & 0x7fffu) && !q.clip[i];
    if (full)
      for (int i = 0; i < 4; ++i)
        frame.params.paper[i] = bs_float_from_half(fill[i]);
  }
  if (nm && !draw_child(images, nm)) frame.aborted = true;
  (void)tris;
  (void)nt;
  (void)other;
  (void)picture;
  (void)nk;
  return 0;
}

uint64_t bloodshot_canvas_arm_base(uint64_t host, uint32_t w, uint32_t h,
                                   float scale, const float *rects,
                                   uint64_t nr, uint32_t count,
                                   uint32_t tails, uint32_t final,
                                   const float *lens, uint64_t nl,
                                   const float *grade, uint64_t ng,
                                   uint32_t seed) {
  if (frame.armed || frame.pending || frame.group)
    return fail("canvas already armed");
  if (!(scale > 0.0f) || !isfinite(scale))
    return fail("invalid canvas scale");
  const bool use_high = scale == 4.0f;
  if (use_high ? !high : !host)
    return fail(use_high ? "canvas needs a headless wgpu target"
                         : "invalid ui_host or size in canvas_arm_base");
  if (!bs_canvas_validate_size("Windows", "canvas/sum/plate", w, h, frame.error,
                               sizeof frame.error))
    return 0;
  if (!bs_canvas_validate_stamps(rects, nr, count, frame.error,
                                 sizeof frame.error))
    return 0;
  if ((tails & BS_CANVAS_TAIL_LENS) && (!lens || nl < 16))
    return fail("invalid lens or stamp list");
  float cinema[BS_PRINT_SLOTS] = {0};
  cinema[BS_CINEMA_STAR] = BS_CINEMA_STAR_INHERIT;
  cinema[BS_CINEMA_HAL_TINT_R] = BS_CINEMA_HAL_TINT_INHERIT;
  cinema[BS_CINEMA_HAL_TINT_G] = BS_CINEMA_HAL_TINT_INHERIT;
  cinema[BS_CINEMA_HAL_TINT_B] = BS_CINEMA_HAL_TINT_INHERIT;
  cinema[BS_CINEMA_SATURATION] = 1.f;
  bool want_grade = false;
  if (tails & BS_CANVAS_TAIL_GRADE) {
    const char *gerr = bs_canvas_parse_grade_print(grade, ng, cinema, &want_grade);
    if (gerr) return fail(gerr);
  }
  // Open the wgpu device before exposing a 3D plate so invalid backend
  // overrides fail immediately without falling back to a discarded CPU trace.
  if (!win_ensure())
    return frame.error[0] ? 0 : fail("canvas needs a headless wgpu target");
  uint32_t staged_count = count;
  float *staged_rects = NULL;
  if (count) {
    staged_rects = malloc(16ull * count * sizeof(float));
    if (!staged_rects) return fail("cannot allocate stamp scratch");
    memcpy(staged_rects, rects, 16ull * count * sizeof(float));
  }
  uint32_t flags = frame.params.flags |
                   ((tails & BS_CANVAS_TAIL_LENS) ? BS_CANVAS_LENS : 0u) |
                   (final ? BS_CANVAS_FINAL : 0u);
  float *backdrop = NULL;
  const char *error = bs_backplate(staged_rects, &staged_count, w, h, scale, &backdrop);
  if (!error && frame.exr_handle) {
    extern bool bs_exr_plate_backdrop(uint64_t, uint64_t, float, uint32_t,
                                      uint32_t, float **, char *, size_t);
    char ep_err[256] = {0};
    if (!bs_exr_plate_backdrop(frame.exr_handle, frame.exr_picture,
                               frame.exr_gain, w, h, &backdrop,
                               ep_err, sizeof ep_err)) {
      free(backdrop);
      free(staged_rects);
      return fail(ep_err[0] ? ep_err : "EXR plate load failed");
    }
  }
  if (error) {
    free(backdrop);
    free(staged_rects);
    return fail(error);
  }
  const bool prev_film_active = frame.film.active;
  const bool prev_film_stellar = frame.film.stellar;
  error = bs_expose(&frame.film, w, h, flags, frame.params.weight, backdrop);
  free(backdrop);
  if (error) {
    frame.film.active = prev_film_active;
    frame.film.stellar = prev_film_stellar;
    free(staged_rects);
    return fail(error);
  }
  const uint32_t prev_w = frame.w, prev_h = frame.h;
  const uint32_t prev_stride = frame.params.stride;
  frame.w = w;
  frame.h = h;
  frame.params.stride = (w + 63) & ~63u;
  if (!arm()) {
    frame.w = prev_w;
    frame.h = prev_h;
    frame.params.stride = prev_stride;
    frame.film.active = prev_film_active;
    frame.film.stellar = prev_film_stellar;
    free(staged_rects);
    return frame.error[0] ? 0 : fail("canvas needs a headless wgpu target");
  }
  if (tails & BS_CANVAS_TAIL_LENS)
    memcpy(frame.params.lens, lens, sizeof frame.params.lens);
  frame.grade = want_grade;
  frame.host = host;
  frame.high = use_high;
  frame.scale = scale;
  frame.stamps = staged_count;
  if (staged_count)
    memcpy(frame.rects, staged_rects, 16ull * staged_count * sizeof(float));
  free(staged_rects);
  frame.params.seed = seed;
  memset(frame.params.paper, 0, sizeof frame.params.paper);
  memset(frame.params.grade, 0, sizeof frame.params.grade);
  memcpy(frame.cinema, cinema, sizeof frame.cinema);
  memset(frame.params.stock, 0, sizeof frame.params.stock);
  if (frame.film.active) {
    flags |= BS_CANVAS_FILM;
    frame.params.stock[0] = frame.cinema[BS_CINEMA_STOCK];
    frame.params.stock[1] = frame.cinema[BS_CINEMA_GRAIN_SIZE];
    frame.params.stock[2] = frame.cinema[BS_CINEMA_GRAIN_CHROMA];
    frame.grade = false;
  }
  frame.params.flags = flags;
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
  if (!frame.drawn) return 0;
  if (!packet(layer_params_ptr, layer_params_len) ||
      (has_fb_bounds && (!fb_bounds_ptr || fb_bounds_len < 4)))
    return fail("invalid layer transform, bounds, matte or effects");
  unsigned flags = (frame.params.flags & TapFlags) | BS_CANVAS_LAYER;
  const int route = (int)layer_params_ptr[BS_LAYER_ROUTE];
  if (route >= 0 && !select_group(isolation, outer_ptr, outer_len, &flags)) return 0;
  if (!set_effects(effects_ptr, effects_len, route >= 0 ? layer_params_ptr : NULL)) return 0;
  if (mesh_len && !mesh_layer(mesh_ptr, mesh_len)) return 0;
  if (!bs_canvas_set_stamps(rects_ptr, rects_len, rect_count, frame.rects,
                            &frame.stamps, frame.error, sizeof frame.error))
    return 0;
  frame.drawn = false;
  float *p = frame.params.layer;
  memcpy(p, layer_params_ptr, sizeof frame.params.layer);
  uint32_t *roi = frame.params.roi;
  roi[0] = roi[1] = 0;
  roi[2] = frame.w;
  roi[3] = frame.h;
  bool crop = has_fb_bounds && route < 0 && !effects_len && !rect_count && !p[BS_LAYER_BLUR];
  inverse(p, frame.scale, frame.w, frame.h, crop ? fb_bounds_ptr : NULL, roi);
  if (!coverage(route, &p[BS_LAYER_OPACITY])) return 0;
  frame.params.flags = flags | (is_final && !frame.group ? BS_CANVAS_FINAL : 0u);
  return arm() ? 1 : (frame.error[0] ? 0 : fail("cannot arm Windows layer"));
}

uint64_t bloodshot_canvas_arm_hud(void) {
  if (!frame.drawn || !(frame.params.flags & BS_CANVAS_LENS))
    return fail("missing scene for lens HUD");
  if (!end_group(false)) return 0;
  frame.drawn = false;
  frame.params.flags = (frame.params.flags & TapFlags) | BS_CANVAS_HUD | BS_CANVAS_FINAL;
  return arm() ? 1 : (frame.error[0] ? 0 : fail("cannot arm Windows HUD"));
}
uint64_t bloodshot_canvas_finish(void) {
  // A direct flush_offscreen caller may finish without an explicit ui_done.
  // The normal capture path already consumed the one-shot arm.
  if (frame.armed || frame.pending)
    bloodshot_canvas_ui_done();
  if (frame.drawn && frame.group) {
    if (!end_group(true)) return 0;
    if (win.device) {
      wgpuDevicePoll(win.device, false, NULL);
      if (win.instance) wgpuInstanceProcessEvents(win.instance);
      if (frame.error[0]) return 0;
    }
  }
  if (!frame.drawn) {
    win_disarm();
    if (!frame.error[0])
      fail("no headless draw");
    return 0;
  }
  frame.finished = frame.ready;
  if (selected && frame.finished && !resolve_child()) {
    frame.finished = false;
    return 0;
  }
  return 1;
}
uint64_t bloodshot_canvas_negative(uint32_t w, uint32_t h, const uint8_t *path, uint64_t n) {
  if (!frame.finished || !frame.film.active || frame.w != w || frame.h != h)
    return fail("no completed scene-linear plate to export");
  return bs_save_negative(path, n, w, h, frame.film.sum.px, 16ull * w, true,
                          frame.error, sizeof frame.error);
}
extern uint64_t bloodshot_cinema_post_slice(uint8_t *, uint64_t, uint32_t,
                                            uint32_t, const float *,
                                            uint64_t, uint32_t);
uint64_t bloodshot_canvas_read_bgra(uint8_t *out, uint64_t n, uint32_t w,
                                    uint32_t h) {
  if (!out || !w || !h || (uint64_t)w * h > n / 4u)
    return fail("GPU canvas output BGRA slice too small");
  bool ok = frame.finished && frame.w == w && frame.h == h &&
            win_read(out, n, w, h);
  return ok && (!frame.grade ||
                bloodshot_cinema_post_slice(out, n, w, h, frame.cinema, BS_CINEMA_SLOTS,
                                            frame.params.seed));
}

uint64_t bloodshot_canvas_read_rgba16(uint8_t *out, uint64_t n, uint32_t w,
                                      uint32_t h) {
  return bs_canvas_read_rgba16(&(BsCanvasReadRgba16Spec){
      .ready = frame.finished, .deep = frame.deep, .film = frame.film.active,
      .grade = bs_canvas_has_grade(frame.grade, frame.params.grade),
      .fw = frame.w, .fh = frame.h, .w = w, .h = h, .seed = frame.params.seed,
      .instance = win.instance, .device = gpu.device, .sum = gpu.sum,
      .staging = &gpu.staging, .cinema = frame.cinema, .out = out, .n = n,
      .err = frame.error, .err_cap = sizeof frame.error});
}

uint64_t bloodshot_canvas_read_preview(uint8_t *out, uint64_t n, uint32_t w,
                                       uint32_t h, uint32_t dw, uint32_t dh,
                                       uint32_t left, uint32_t top,
                                       uint32_t cw, uint32_t ch) {
  return bs_canvas_read_preview(&(BsCanvasPreviewSpec){
      .ready = frame.finished, .fw = frame.w, .fh = frame.h,
      .read_bgra = bloodshot_canvas_read_bgra, .out = out, .n = n,
      .w = w, .h = h, .dw = dw, .dh = dh, .left = left, .top = top, .cw = cw, .ch = ch});
}
uint64_t bloodshot_canvas_exr_plate(uint64_t handle, uint64_t picture, float stops) {
  if (!handle || !isfinite(stops) || stops < -32.f || stops > 32.f)
    return fail("invalid EXR plate handle or exposure_stops");
  frame.exr_handle = handle;
  frame.exr_picture = picture;
  frame.exr_gain = exp2f(stops);
  return 1;
}
#include "canvas_scene3d.h"
