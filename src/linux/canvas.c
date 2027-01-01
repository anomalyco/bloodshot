#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include "negative.h"
#include "../mac/negative_exr.h"
#include "../gpu/pathtrace_overrides.h"
#include "../gpu/pathtrace_mat_ext_abi.h"
#include "custom.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <webgpu/webgpu.h>

#include "../vendor/ui/linux/ui_linux.h"
#include <math.h>
#include "routes.h"
#include "compute.h"
#include "effects.h"
#include "sequence_layer.h"

static const char shader[] = {
#embed "shutter.wgsl.inc"
    ,
#embed "display.wgsl.inc"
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
  bool drawn, ready, finished, high, grade, deep;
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
  BsSequenceLayer sequences[UI_MAX_EXTERNAL];
  uint64_t sequence_slots;
  uint32_t sequence_w, sequence_h;
  uint64_t version;
} Frame;
static _Thread_local Frame stages[ChildMax+1];
#define frame (stages[selected])

static uint64_t fail(const char *msg) {
  bs_err_set(frame.error, sizeof frame.error, msg);
  return 0;
}
uint64_t bloodshot_canvas_last_error(uint8_t *p, uint64_t n) {
  return bs_err_copy(frame.error, sizeof frame.error, p, n);
}
#include "canvas_wgpu_shared.h"
#include "geometry.h"
static void drop_pictures(void) {
  for (unsigned i = 0; i < ChildMax; ++i) {
    Picture *pic = &gpu.pictures[i];
    if (pic->image) wgpuTextureRelease(pic->image);
    *pic = (Picture){0};
  }
}
static void reset(void) {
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
  // and the 8 MB+ buffer-to-texture copy-back (matching export_scene_png).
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
    fail("cannot initialize Linux shutter");
    return;
  }
  if (!render_source(encoder, target)) return;
  if (frame.stamps || frame.count || frame.params.layer[BS_LAYER_BLUR]) {
    wgpuTextureAddRef(target);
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
    const char *error = bs_develop_print(&frame.film,frame.cinema,frame.params.seed);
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
    fail("cannot bind Linux shutter");
    return;
  }
  if ((frame.params.flags & BS_CANVAS_RESOLVE_MASK) == BS_CANVAS_RESOLVE_MASK) {
    bs_canvas_copy_output(encoder, gpu.output, frame.params.stride, target, w, h);
    frame.ready = true;
  }
  frame.drawn = true;
}
#include "isolation.h"
static _Thread_local UiGpu *high;
static bool arm(void);
#include "prefilter.h"
#include "children.h"
// UI normally uses the desktop's 1x/2x scale. For 4x stills render the same
// point-space draw buffers into a separate high density offscreen target.

static _Thread_local uint64_t generation;
uint64_t bloodshot_canvas_4x_open(uint32_t w, uint32_t h) {
  if (high || !w || !h || w > 2048 || h > 2048)
    return 0;
  high = ui_gpu_create(NULL, w, h, 4);
  return high ? ++generation : 0;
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
  if (slot & UI_IMAGE_EXTERNAL)
    bs_video_bind_invalidate_slot(true, id, slot & ~UI_IMAGE_EXTERNAL);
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
  return ui_gpu_save_png(high, name);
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
  (void)icons;
  if (ni) {
    fail("4x icon batches unsupported");
    return;
  }
  ui_gpu_render_scene(high, tris, nt, quads, nq, runs, nr, text, len, strokes,
                      ns, images, nm, clips, nc, 0);
  bloodshot_canvas_ui_done();
}
static bool arm(void) {
  frame.armed = frame.high ? ui_gpu_post_next(high, draw, NULL)
                           : blood_linux_post_next(frame.host, draw, NULL);
  return frame.armed;
}
uint64_t bloodshot_canvas_begin(uint64_t av, uint32_t blur, float weight,
                                   uint32_t flags) {
  clear_jobs();
  if (frame.pending) {
    wgpuTextureRelease(frame.pending);
    frame.pending = NULL;
  }
  frame.stamps = 0;
  frame.count = 0;
  memset(frame.params.layer, 0, sizeof frame.params.layer);
  clear_group();
  frame.armed = frame.aborted = false;
  memset(frame.links, 0, sizeof frame.links);
  bloodshot_canvas_release_sequences();
  gpu.routes.count = 0;
  if (av)
    return fail("use ffmpeg for Linux export");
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
#include "sequence_canvas.h"

// Only replace the source of a lone full-frame image. The UI still supplies
// the encoder; the existing filtered layer path samples associated floats.
static bool sequence_layer(const ImageInst *image, const QuadInst *quads, uint64_t nq,
                           uint64_t marker) {
  if (!frame.deep || !frame.armed || !(frame.params.flags & BS_CANVAS_LAYER) ||
      frame.scale != 1 || frame.count || frame.stamps || frame.params.layer[BS_LAYER_BLUR] ||
      geometry.count || !image || (nq && !quads)) return true;
  uint32_t slot = image->image ^ UI_IMAGE_EXTERNAL;
  if (!slot || slot > UI_MAX_EXTERNAL || marker != ((1ull << 32) | slot)) return true;
  BsSequenceLayer layer = frame.sequences[slot - 1];
  if (!layer.decode || layer.host != frame.host || layer.w != frame.w || layer.h != frame.h)
    return true;
  if (!sequence_full_image(image, frame.w, frame.h)) return true;
  for (uint64_t i = 0; i < nq; ++i) {
    const QuadInst *q = &quads[i];
    if (q->kind || q->flags || q->rect[2] || q->rect[3] || q->shadow[3] || q->second_ink[3])
      return true;
    for (unsigned j = 0; j < 4; ++j)
      if (q->fill[j]) return true;
  }
  // The base pass has already prepared the canvas and validated its size.
  float *linear = prefilter_buf(&prefilter_scratch.linear, &prefilter_scratch.linear_cap,
                                16ull * frame.w * frame.h);
  if (!linear) return fail("cannot allocate linear image sequence layer");
  if (!bs_sequence_linear(layer, linear))
    return fail("overlapping image sequences exceed the 128 MiB displaced decode limit");
  WGPUQueue queue = wgpuDeviceGetQueue(gpu.device);
  if (!queue) return fail("cannot acquire image sequence queue");
  bool ok = upload_filtered(queue, linear, NULL, 0, &frame.inputs);
  wgpuQueueRelease(queue);
  return ok;
}

uint64_t bloodshot_canvas_try_batch(const void *quads, uint64_t nq,
                                       const void *tris, uint64_t nt,
                                       const void *images, uint64_t nm,
                                       uint64_t other, const uint64_t *picture,
                                       uint64_t nk) {
  // Metal's dual-source vibrancy shader writes a tint into a punched
  // hole. Linux UI clears it instead. Recover the backing color under
  // the UI when the first base operation replaces the entire canvas.
  // Never consume the batch: the normal UI draw still owns the ink.
  if (!(frame.params.flags & (BS_CANVAS_LAYER | BS_CANVAS_HUD)) && nq && quads) {
    QuadInst q;
    memcpy(&q, quads, sizeof q);
    bool full = q.kind == 1 && !q.flags && q.rect[0] <= 0 && q.rect[1] <= 0 &&
                (q.rect[0]+q.rect[2])*frame.scale >= frame.w &&
                (q.rect[1]+q.rect[3])*frame.scale >= frame.h;
    for (int i = 0; i < 4; ++i)
      full = full && !q.radii[i] && !q.clip[i];
    if (full)
      for (int i = 0; i < 4; ++i)
        frame.params.paper[i] = q.fill[i];
  }
  if (nm && !draw_child(images, nm)) frame.aborted = true;
  (void)tris;
  if (nm == 1 && !nt && !other && nk == 3 && picture && !picture[0] && !picture[1] &&
      !sequence_layer(images, quads, nq, picture[2])) frame.aborted = true;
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
  if (!(scale > 0) || !isfinite(scale))
    return fail("invalid canvas scale");
  const bool use_high = scale == 4;
  if (use_high ? !high : !host)
    return fail(use_high ? "Linux needs a headless wgpu target"
                         : "invalid ui_host or size in canvas_arm_base");
  if (!bs_canvas_validate_size("Linux", "canvas/sum/plate", w, h, frame.error,
                               sizeof frame.error))
    return 0;
  if (!bs_canvas_validate_stamps(rects, nr, count, frame.error,
                                 sizeof frame.error))
    return 0;
  if ((tails & BS_CANVAS_TAIL_LENS) && (!lens || nl < 16))
    return fail("Linux lens or invalid stamp list");
  float cinema[BS_PRINT_SLOTS] = {0};
  cinema[BS_CINEMA_STAR] = BS_CINEMA_STAR_INHERIT;
  bool want_grade = false;
  if (tails & BS_CANVAS_TAIL_GRADE) {
    const char *gerr = bs_canvas_parse_grade_print(grade, ng, cinema, &want_grade);
    if (gerr) return fail(gerr);
  }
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
    extern bool bs_exr_plate_backdrop(uint64_t, uint64_t, float, uint32_t, uint32_t, float **, char *, size_t);
    char ep_err[256] = {0};
    if (!bs_exr_plate_backdrop(frame.exr_handle, frame.exr_picture, frame.exr_gain, w, h, &backdrop, ep_err, sizeof ep_err)) {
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
  const bool posted = use_high ? ui_gpu_post_next(high, draw, NULL)
                               : blood_linux_post_next(host, draw, NULL);
  if (!posted) {
    frame.film.active = prev_film_active;
    frame.film.stellar = prev_film_stellar;
    free(staged_rects);
    return fail("Linux needs a headless wgpu target");
  }
  if (tails & BS_CANVAS_TAIL_LENS)
    memcpy(frame.params.lens, lens, sizeof frame.params.lens);
  frame.grade = want_grade;
  frame.host = host;
  frame.high = use_high;
  frame.w = w;
  frame.h = h;
  frame.scale = scale;
  frame.stamps = staged_count;
  if (staged_count)
    memcpy(frame.rects, staged_rects, 16ull * staged_count * sizeof(float));
  free(staged_rects);
  frame.params.stride = (w + 63) & ~63u;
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
  frame.armed = true;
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
  const int route = layer_params_ptr[BS_LAYER_ROUTE];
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
  return arm() ? 1 : fail("cannot arm Linux layer");
}

uint64_t bloodshot_canvas_arm_hud(void) {
  if (!frame.drawn || !(frame.params.flags & BS_CANVAS_LENS))
    return fail("missing scene for lens HUD");
  if (!end_group(false)) return 0;
  frame.drawn = false;
  frame.params.flags = (frame.params.flags & TapFlags) | BS_CANVAS_HUD | BS_CANVAS_FINAL;
  return arm();
}
uint64_t bloodshot_canvas_finish(void) {
  if (frame.pending)
    bloodshot_canvas_ui_done();
  if (frame.drawn && !end_group(true)) return 0;
  if (!frame.drawn) {
    if (frame.high)
      ui_gpu_post_next(high, NULL, NULL);
    else
      blood_linux_post_next(frame.host, NULL, NULL);
    frame.armed = false;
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
  return bs_save_negative(path, n, w, h, frame.film.sum.px, 16ull*w, true, frame.error, sizeof frame.error);
}
extern uint64_t bloodshot_cinema_post_slice(uint8_t *, uint64_t, uint32_t,
                                               uint32_t, const float *,
                                               uint64_t, uint32_t);
uint64_t bloodshot_canvas_read_bgra(uint8_t *out, uint64_t n, uint32_t w,
                                       uint32_t h) {
  if (!out || !w || !h || (uint64_t)w * h > n / 4u)
    return fail("GPU canvas output BGRA slice too small");
  bool ok = frame.finished && frame.w == w && frame.h == h &&
            (frame.high
                 ? ui_gpu_read_pixels(high, out, n)
                 : blood_linux_read_pixels(frame.host, out, n)) == 4ull * w * h;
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
      .instance = NULL, .device = gpu.device, .sum = gpu.sum,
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
// Snapshot the pose and all borrowed geometry before returning to Blood.
static uint64_t stage_plate(Input in, const Patch *patch) {
  if (selected) return fail("a project precomp cannot stage Scene3D geometry");
  const float *ep = in.p;
  float *owned = NULL;
  char oerr[160] = {0};
  if (!bs_trace_apply_env_overrides(in.p, in.np, &ep, &owned, oerr, sizeof(oerr))) {
    frame.film.traced = false;
    return fail(oerr);
  }
  in.p = ep;
  const char *err = pt_prepare(&frame.film.scene, in, patch, 0);
  free(owned);
  frame.film.traced = !err;
  return err ? fail(err) : 1;
}
uint64_t bloodshot_canvas_exr_plate(uint64_t handle, uint64_t picture, float stops) {
  if (!handle || !isfinite(stops) || stops < -32.f || stops > 32.f)
    return fail("invalid EXR plate handle or exposure_stops");
  frame.exr_handle = handle;
  frame.exr_picture = picture;
  frame.exr_gain = exp2f(stops);
  return 1;
}
uint64_t bloodshot_canvas_scene3d(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np) {
  return stage_plate((Input){v,i,s,maps,p,nv,ni,ns,nm,np}, NULL);
}
uint64_t bloodshot_canvas_scene3d_sampled(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, uint32_t mesh, const float *tail, uint64_t nt) {
  return stage_plate((Input){v,i,s,maps,p,nv,ni,ns,nm,np}, &(Patch){tail,nt,mesh});
}
uint64_t bloodshot_pathtrace_control(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, uint32_t w, uint32_t h, uint32_t control,
    float *out, uint64_t len) {
  static _Thread_local Scene sensor;
  frame.error[0] = 0;
  if (!out || !w || !h || (uint64_t)w*h > len/4)
    return fail("invalid Scene3D linear readback size");
  const float *ep = p;
  float *owned = NULL;
  char oerr[160] = {0};
  if (!bs_trace_apply_env_overrides(p, np, &ep, &owned, oerr, sizeof(oerr))) return fail(oerr);
  Input in = {v, i, s, maps, ep, nv, ni, ns, nm, np};
  const char *e = pt_prepare(&sensor, in, NULL, control);
  free(owned);
  if (!e) e = pt_render(&sensor, w, h, NULL, out);
  return e ? fail(e) : 1;
}
uint64_t bloodshot_pathtrace_linear(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, uint32_t w, uint32_t h, float *out, uint64_t len) {
  return bloodshot_pathtrace_control(v,nv,i,ni,s,ns,maps,nm,p,np,w,h,0,out,len);
}
uint64_t bloodshot_pathtrace_linear_reveal(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, const float *reveal, uint64_t nr,
    uint32_t w, uint32_t h, float *out, uint64_t len) {
  const char *re = pt_reveal_pending(reveal, nr);
  if (re) return fail(re);
  uint64_t ok = bloodshot_pathtrace_control(v,nv,i,ni,s,ns,maps,nm,p,np,w,h,0,out,len);
  pt_reveal_clear_pending();
  return ok;
}
uint64_t bloodshot_pathtrace_linear_spheres(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, const float *spheres, uint64_t nsp_f,
    const uint32_t *sp_ext, uint64_t nsp_e,
    const uint32_t *sp_spans, uint64_t nsp_s, const float *sp_mats, uint64_t nsp_m,
    uint32_t w, uint32_t h, float *out, uint64_t len) {
  const char *se = pt_spheres_pending(spheres, nsp_f, sp_ext, nsp_e, sp_spans, nsp_s, sp_mats, nsp_m);
  if (se) return fail(se);
  uint64_t ok = bloodshot_pathtrace_control(v,nv,i,ni,s,ns,maps,nm,p,np,w,h,0,out,len);
  pt_spheres_clear_pending();
  return ok;
}
uint64_t bloodshot_pathtrace_linear_mat_ext(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, const uint32_t *exts, uint64_t nexts,
    const uint32_t *ext_of_draw, uint64_t ndraws,
    uint32_t w, uint32_t h, float *out, uint64_t len) {
  const char *me = pt_mat_ext_pending(exts, nexts, ext_of_draw, ndraws);
  if (me) return fail(me);
  uint64_t ok = bloodshot_pathtrace_control(v,nv,i,ni,s,ns,maps,nm,p,np,w,h,0,out,len);
  pt_mat_ext_clear_pending();
  return ok;
}
uint64_t bloodshot_pathtrace_linear_mediums(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, const uint32_t *exts, uint64_t nexts,
    const uint32_t *ext_of_draw, uint64_t ndraws,
    const uint32_t *mediums, uint64_t nmed,
    uint32_t w, uint32_t h, float *out, uint64_t len) {
  const char *mde = pt_mediums_pending(mediums, nmed);
  if (mde) return fail(mde);
  uint64_t ok = bloodshot_pathtrace_linear_mat_ext(v,nv,i,ni,s,ns,maps,nm,p,np,exts,nexts,ext_of_draw,ndraws,w,h,out,len);
  pt_mediums_clear_pending();
  return ok;
}
uint64_t bloodshot_pathtrace_chart(const float *c, uint64_t nc, float *out, uint64_t n) {
  frame.error[0] = 0;
  const char *e = pt_chart(c,nc,out,n);
  return e ? fail(e) : 1;
}

uint32_t bloodshot_viewer_mouse(uint32_t op, int32_t *out, size_t count) {
    (void)op;
    (void)out;
    (void)count;
    return 0;
}
