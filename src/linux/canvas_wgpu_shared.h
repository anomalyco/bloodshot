// Shared WebGPU canvas helpers for the Linux and Windows shutter backends.
// Included by src/linux/canvas.c and src/win/canvas.c before geometry.h.
#pragma once
#include "../gpu/cinema_abi.h"
#include "../gpu/color_transfer_abi.h"
#include "../mac/err_shared.h"
#include "compute.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <webgpu/webgpu.h>

// Per-axis and per-buffer ceilings for the wgpu shutter backends (Linux and
// Windows). Each RGBA32Float shutter storage buffer holds 16 bytes/pixel and
// must fit in WebGPU's default 128 MiB maxStorageBufferBindingSize (neither
// pkg/ui/linux nor src/win/gpu.h requests a higher storage-buffer limit).
enum {
  BS_CANVAS_WGPU_MAX_DIM = 4096u,
  BS_CANVAS_SHUTTER_BPP = 16u,
};
#define BS_CANVAS_SHUTTER_MAX_BYTES (128ull << 20)
#define BS_CANVAS_SHUTTER_MAX_PIXELS \
  (BS_CANVAS_SHUTTER_MAX_BYTES / BS_CANVAS_SHUTTER_BPP)

static inline bool bs_canvas_validate_size(const char *backend,
                                           const char *buffers, uint32_t w,
                                           uint32_t h, char *err,
                                           size_t err_cap) {
  if (!w || !h) {
    snprintf(err, err_cap,
             "%s shutter canvas size %ux%u is invalid (expected 1..%u per axis)",
             backend, (unsigned)w, (unsigned)h,
             (unsigned)BS_CANVAS_WGPU_MAX_DIM);
    return false;
  }
  const uint64_t pixels = (uint64_t)w * (uint64_t)h;
  const bool over_dim =
      w > BS_CANVAS_WGPU_MAX_DIM || h > BS_CANVAS_WGPU_MAX_DIM;
  const bool over_bytes = pixels > BS_CANVAS_SHUTTER_MAX_PIXELS;
  if (!over_dim && !over_bytes)
    return true;
  const unsigned long long max_bytes =
      (unsigned long long)BS_CANVAS_SHUTTER_MAX_BYTES;
  const unsigned long long max_mib = max_bytes >> 20;
  const unsigned long long max_px =
      (unsigned long long)BS_CANVAS_SHUTTER_MAX_PIXELS;
  const double need_mib =
      ((double)pixels * (double)BS_CANVAS_SHUTTER_BPP) / (1024.0 * 1024.0);
  if (pixels > UINT64_MAX / BS_CANVAS_SHUTTER_BPP) {
    snprintf(err, err_cap,
             "%s shutter canvas %ux%u (%llu px) exceeds storage and dimension "
             "limits: each RGBA32Float shutter buffer (%s, %u B/px) overflows "
             "64-bit byte size (%.1f MiB); max is %llu bytes (%llu MiB, "
             "%llu px, %u px per axis; e.g. 3840x2160) from WebGPU's default "
             "maxStorageBufferBindingSize",
             backend, (unsigned)w, (unsigned)h, (unsigned long long)pixels,
             buffers, (unsigned)BS_CANVAS_SHUTTER_BPP, need_mib, max_bytes,
             max_mib, max_px, (unsigned)BS_CANVAS_WGPU_MAX_DIM);
    return false;
  }
  const unsigned long long need_bytes =
      (unsigned long long)(pixels * BS_CANVAS_SHUTTER_BPP);
  const char *which = over_bytes && over_dim ? "storage and dimension limits"
                      : over_bytes           ? "storage limit"
                                             : "per-axis dimension limit";
  snprintf(err, err_cap,
           "%s shutter canvas %ux%u (%llu px) exceeds %s: each RGBA32Float "
           "shutter buffer (%s, %u B/px) needs %llu bytes (%.1f MiB); max is "
           "%llu bytes (%llu MiB, %llu px, %u px per axis; e.g. 3840x2160) "
           "from WebGPU's default maxStorageBufferBindingSize",
           backend, (unsigned)w, (unsigned)h, (unsigned long long)pixels, which,
           buffers, (unsigned)BS_CANVAS_SHUTTER_BPP, need_bytes, need_mib,
           max_bytes, max_mib, max_px, (unsigned)BS_CANVAS_WGPU_MAX_DIM);
  return false;
}

// Shutter/canvas pass flags packed into Params.flags (matches shutter.wgsl.inc
// and src/host/capture_post.blood).
typedef enum {
  BS_CANVAS_FIRST = 1u,
  BS_CANVAS_LAST = 2u,
  BS_CANVAS_DITHER = 4u,
  BS_CANVAS_LAYER = 8u,
  BS_CANVAS_FINAL = 16u,
  BS_CANVAS_LENS = 32u,
  BS_CANVAS_HUD = 64u,
  BS_CANVAS_FILM = 128u,
  BS_CANVAS_DEEP_OUT = 16384u,
  BS_CANVAS_SINGLE_TAP = BS_CANVAS_FIRST | BS_CANVAS_LAST,
  BS_CANVAS_BLUR_MASK = BS_CANVAS_FIRST | BS_CANVAS_LAST | BS_CANVAS_DITHER,
  BS_CANVAS_RESOLVE_MASK = BS_CANVAS_LAST | BS_CANVAS_FINAL,
  BS_CANVAS_SINGLE_FINAL = BS_CANVAS_SINGLE_TAP | BS_CANVAS_FINAL,
  BS_CANVAS_LENS_FINAL = BS_CANVAS_FINAL | BS_CANVAS_LENS,
} BsCanvasFlag;

// `flags` bit passed to bloodshot_canvas_begin (matches CANVAS_DEEP in
// src/host/capture/capture_post.blood; distinct from BS_CANVAS_LAYER in Params.flags).
enum { BS_CANVAS_BEGIN_DEEP = 8u };

// `tails` bitmask passed to bloodshot_canvas_arm_base.
typedef enum {
  BS_CANVAS_TAIL_LENS = 1u,
  BS_CANVAS_TAIL_GRADE = 2u,
} BsCanvasTail;

// Named indices inside the 16-float layer parameter packet (Params.layer).
typedef enum {
  BS_LAYER_OPACITY = 7,
  BS_LAYER_BLUR = 8,
  BS_LAYER_ROUTE = 15,
} BsLayerSlot;

static inline WGPUBuffer buffer(WGPUDevice d, uint64_t size,
                                WGPUBufferUsage usage) {
  WGPUBufferDescriptor b = WGPU_BUFFER_DESCRIPTOR_INIT;
  b.size = size;
  b.usage = usage;
  return wgpuDeviceCreateBuffer(d, &b);
}

static inline void bs_canvas_release_wgpu(WGPUComputePipeline warp,
                                          WGPUComputePipeline pipeline,
                                          const WGPUBuffer *bufs, size_t nbufs,
                                          WGPUDevice device) {
  if (warp)
    wgpuComputePipelineRelease(warp);
  if (pipeline)
    wgpuComputePipelineRelease(pipeline);
  for (size_t i = 0; i < nbufs; i++) {
    if (bufs[i])
      wgpuBufferRelease(bufs[i]);
  }
  if (device)
    wgpuDeviceRelease(device);
}

static inline bool bs_canvas_create_shutter_pipelines(
    WGPUDevice d, const char *wgsl, size_t wgsl_len,
    WGPUComputePipeline *shutter_out, WGPUComputePipeline *warp_out) {
  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = (WGPUStringView){wgsl, wgsl_len};
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  WGPUShaderModule m = wgpuDeviceCreateShaderModule(d, &md);
  if (!m)
    return false;
  WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  pd.compute.module = m;
  pd.compute.entryPoint = (WGPUStringView){"shutter", sizeof("shutter") - 1};
  *shutter_out = wgpuDeviceCreateComputePipeline(d, &pd);
  pd.compute.entryPoint =
      (WGPUStringView){"warp_scene", sizeof("warp_scene") - 1};
  *warp_out = wgpuDeviceCreateComputePipeline(d, &pd);
  wgpuShaderModuleRelease(m);
  return true;
}

typedef struct {
  WGPUDevice device;
  WGPUCommandEncoder encoder;
  WGPUTexture target;
  uint32_t w, h, flags;
  WGPUComputePipeline shutter, warp;
  const WGPUBuffer *bufs;
  unsigned nbufs;
} BsShutterDispatchSpec;

static inline bool bs_canvas_dispatch_shutter(const BsShutterDispatchSpec *s) {
  enum { MaxBuffers = 8 };
  if (s->nbufs > MaxBuffers)
    return false;
  bool hud = (s->flags & BS_CANVAS_HUD) != 0;
  bool lens = (s->flags & BS_CANVAS_LENS_FINAL) == BS_CANVAS_LENS_FINAL;
  for (unsigned step = hud; step <= (unsigned)lens; step++) {
    WGPUComputePipeline pipeline = step ? s->warp : s->shutter;
    WGPUTextureView view = wgpuTextureCreateView(s->target, NULL);
    WGPUBindGroupEntry entries[1 + MaxBuffers];
    for (unsigned i = 0; i <= s->nbufs; i++) {
      entries[i] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
      entries[i].binding = i;
    }
    entries[0].textureView = view;
    for (unsigned i = 0; i < s->nbufs; i++)
      entries[i + 1].buffer = s->bufs[i];
    WGPUBindGroupDescriptor bg = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bg.layout = wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
    bg.entries = entries;
    bg.entryCount = s->nbufs + 1;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(s->device, &bg);
    wgpuBindGroupLayoutRelease(bg.layout);
    wgpuTextureViewRelease(view);
    if (!group)
      return false;
    WGPUComputePassEncoder pass =
        wgpuCommandEncoderBeginComputePass(s->encoder, NULL);
    wgpuComputePassEncoderSetPipeline(pass, pipeline);
    wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass, (s->w + 7) / 8,
                                             (s->h + 7) / 8, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    wgpuBindGroupRelease(group);
  }
  return true;
}

static inline void bs_canvas_copy_output(WGPUCommandEncoder encoder,
                                         WGPUBuffer output, uint32_t stride,
                                         WGPUTexture target, uint32_t w,
                                         uint32_t h) {
  WGPUTexelCopyBufferInfo src = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  src.buffer = output;
  src.layout.bytesPerRow = stride * 4;
  WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  dst.texture = target;
  WGPUExtent3D extent = {w, h, 1};
  wgpuCommandEncoderCopyBufferToTexture(encoder, &src, &dst, &extent);
}

// `grade` holds the first 16 cinema slots (0..15) copied into the WGSL Params uniform.
static inline bool bs_canvas_has_grade(
    bool grade_flag, const float grade[16]) {
  return grade_flag || grade[BS_CINEMA_VIGNETTE] != 0.f ||
         grade[BS_CINEMA_GRAIN] != 0.f ||
         grade[BS_CINEMA_AMB_STRENGTH] != 0.f;
}

static inline const char *bs_canvas_parse_grade(
    const float *grade, uint64_t ng, float cinema[BS_CINEMA_SLOTS],
    bool *want_grade) {
  if (!grade || ng != (uint64_t)BS_CINEMA_SLOTS)
    return "invalid grade";
  for (uint64_t j = 0; j < (uint64_t)BS_CINEMA_SLOTS; j++) {
    if (!isfinite(grade[j]))
      return "non-finite grade";
  }
  memcpy(cinema, grade, (size_t)BS_CINEMA_SLOTS * sizeof(float));
  bool rgb_g = grade[BS_CINEMA_GRAIN] > 0 &&
               (cinema[BS_CINEMA_GRAIN_SIZE] > 0 ||
                cinema[BS_CINEMA_GRAIN_CHROMA] > 0);
  *want_grade = grade[BS_CINEMA_BLOOM] > 0 || grade[BS_CINEMA_HALATION] > 0 ||
                grade[BS_CINEMA_CA] > 0 ||
                grade[BS_CINEMA_TOOTH] > BS_CINEMA_TOOTH_MIN || rgb_g ||
                grade[BS_CINEMA_SATURATION] != 1.f;
  return NULL;
}

static inline const char *bs_canvas_parse_grade_print(
    const float *grade, uint64_t ng, float cinema[BS_PRINT_SLOTS],
    bool *want_grade) {
  if (!grade || (ng != (uint64_t)BS_CINEMA_SLOTS &&
                 ng != (uint64_t)BS_PRINT_SLOTS))
    return "invalid grade";
  const char *err = bs_canvas_parse_grade(grade, (uint64_t)BS_CINEMA_SLOTS,
                                          cinema, want_grade);
  if (err) return err;
  if (ng == (uint64_t)BS_PRINT_SLOTS) {
    for (uint64_t j = (uint64_t)BS_CINEMA_SLOTS;
         j < (uint64_t)BS_PRINT_SLOTS; j++) {
      if (!isfinite(grade[j]))
        return "non-finite grade";
      cinema[j] = grade[j];
    }
  }
  return NULL;
}

static inline bool bs_canvas_validate_stamps(const float *p, uint64_t n,
                                             uint32_t count, char *err,
                                             size_t err_cap) {
  if (count > 256 || n < 16ull * count || (!p && count)) {
    bs_err_set(err, err_cap, "invalid stamp list");
    return false;
  }
  for (uint32_t i = 0; i < 16u * count; i++) {
    if (!isfinite(p[i])) {
      bs_err_set(err, err_cap, "non-finite stamp parameter");
      return false;
    }
  }
  return true;
}

static inline bool bs_canvas_set_stamps(const float *p, uint64_t n,
                                        uint32_t count, float *dst,
                                        uint32_t *dst_count, char *err,
                                        size_t err_cap) {
  if (!bs_canvas_validate_stamps(p, n, count, err, err_cap))
    return false;
  *dst_count = count;
  if (count)
    memcpy(dst, p, 16ull * count * sizeof(float));
  return true;
}

typedef uint64_t (*BsCanvasReadBgraFn)(uint8_t *out, uint64_t n, uint32_t w,
                                       uint32_t h);

typedef struct {
  bool ready;
  uint32_t fw, fh;
  BsCanvasReadBgraFn read_bgra;
  uint8_t *out;
  uint64_t n;
  uint32_t w, h, dw, dh, left, top, cw, ch;
} BsCanvasPreviewSpec;

static inline uint64_t bs_canvas_read_preview(const BsCanvasPreviewSpec *s) {
  if (!s->out || !s->ready || s->fw != s->w || s->fh != s->h || !s->cw ||
      !s->ch || !s->dw || !s->dh || s->dw > 8192 || s->dh > 8192 ||
      s->left >= s->w || s->top >= s->h || s->cw > s->w - s->left ||
      s->ch > s->h - s->top || s->n < 4ull * s->dw * s->dh)
    return 0;
  if (s->cw == s->w && s->ch == s->h && s->dw == s->w && s->dh == s->h)
    return s->read_bgra(s->out, s->n, s->w, s->h);
  uint8_t *src = malloc(4ull * s->w * s->h);
  if (!src)
    return 0;
  bool ok = s->read_bgra(src, 4ull * s->w * s->h, s->w, s->h) != 0;
  if (ok) {
    for (unsigned y = 0; y < s->dh; y++) {
      for (unsigned x = 0; x < s->dw; x++) {
        unsigned sx = s->left + (2 * x + 1) * s->cw / (2 * s->dw);
        unsigned sy = s->top + (2 * y + 1) * s->ch / (2 * s->dh);
        memcpy(s->out + 4 * (y * s->dw + x), src + 4 * (sy * s->w + sx), 4);
      }
    }
  }
  free(src);
  return ok;
}

extern uint64_t bs_cinema_post_linear(float *rgba, uint64_t floats, uint32_t w,
                                      uint32_t h, const float *p, uint64_t np,
                                      uint32_t seed);
extern uint64_t bloodshot_cinema_last_error(uint8_t *out, uint64_t n);

static inline uint16_t bs_unit_to_u16(float v) {
  if (!(v > 0.0f))
    return 0u;
  if (v >= 1.0f)
    return 65535u;
  return (uint16_t)(v * 65535.0f + 0.5f);
}

static inline void bs_store_u16_le(uint8_t *dst, uint16_t v) {
  dst[0] = (uint8_t)(v & 0xFFu);
  dst[1] = (uint8_t)(v >> 8);
}

// Unpremultiplies in linear light (zero RGB when a16 == 0, matching
// src/mac/canvas_io_mac.m) and encodes with the shared IEC 61966-2-1 sRGB OETF.
static inline void bs_encode_rgba16_linear(uint8_t *dst, float r, float g,
                                           float b, float a) {
  const float alpha = !(a > 0.0f) ? 0.0f : (a >= 1.0f ? 1.0f : a);
  const uint16_t a16 = bs_unit_to_u16(alpha);
  uint16_t r16 = 0u, g16 = 0u, b16 = 0u;
  if (a16 > 0u) {
    const float sr = alpha < 1.0f ? r / alpha : r;
    const float sg = alpha < 1.0f ? g / alpha : g;
    const float sb = alpha < 1.0f ? b / alpha : b;
    r16 = bs_unit_to_u16(bs_lin_to_srgb(sr));
    g16 = bs_unit_to_u16(bs_lin_to_srgb(sg));
    b16 = bs_unit_to_u16(bs_lin_to_srgb(sb));
  }
  bs_store_u16_le(dst + 0, r16);
  bs_store_u16_le(dst + 2, g16);
  bs_store_u16_le(dst + 4, b16);
  bs_store_u16_le(dst + 6, a16);
}

typedef struct {
  bool ready, deep, film, grade;
  uint32_t fw, fh, w, h, seed;
  WGPUInstance instance;
  WGPUDevice device;
  WGPUBuffer sum;
  WGPUBuffer *staging;
  const float *cinema;
  uint8_t *out;
  uint64_t n;
  char *err;
  size_t err_cap;
} BsCanvasReadRgba16Spec;

static inline uint64_t bs_canvas_read_rgba16(const BsCanvasReadRgba16Spec *s) {
  if (!s->out || !s->w || !s->h || (uint64_t)s->w * s->h > s->n / 8u) {
    bs_err_set(s->err, s->err_cap, "GPU canvas output RGBA16 slice too small");
    return 0;
  }
  if (!s->ready || !s->deep || s->fw != s->w || s->fh != s->h || !s->device ||
      !s->sum || !s->staging) {
    bs_err_set(s->err, s->err_cap,
               "GPU canvas has no completed 16-bit float frame to read");
    return 0;
  }
  const uint64_t pixels = (uint64_t)s->w * (uint64_t)s->h;
  if (pixels > (uint64_t)(SIZE_MAX / 16u)) {
    bs_err_set(s->err, s->err_cap, "GPU canvas RGBA16 readback size overflow");
    return 0;
  }
  const size_t bytes = (size_t)(pixels * 16u);
  if (wgpuBufferGetSize(s->sum) < bytes) {
    bs_err_set(s->err, s->err_cap,
               "GPU canvas float frame buffer is unavailable");
    return 0;
  }
  if (!*s->staging || wgpuBufferGetSize(*s->staging) < bytes) {
    WGPUBuffer next = buffer(s->device, bytes,
                             WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    if (!next) {
      bs_err_set(s->err, s->err_cap,
                 "cannot allocate 16-bit float canvas readback");
      return 0;
    }
    if (*s->staging)
      wgpuBufferRelease(*s->staging);
    *s->staging = next;
  }
  float *rgba = malloc(bytes);
  if (!rgba) {
    bs_err_set(s->err, s->err_cap,
               "cannot allocate 16-bit float canvas readback");
    return 0;
  }
  WGPUQueue q = wgpuDeviceGetQueue(s->device);
  WGPUCommandEncoder enc =
      q ? wgpuDeviceCreateCommandEncoder(s->device, NULL) : NULL;
  if (!q || !enc) {
    if (enc)
      wgpuCommandEncoderRelease(enc);
    if (q)
      wgpuQueueRelease(q);
    free(rgba);
    bs_err_set(s->err, s->err_cap, "float canvas RGBA16 readback failed");
    return 0;
  }
  Compute loan = {.instance = s->instance, .device = s->device, .queue = q};
  bool ok = bs_read(&loan, enc, (Storage){s->sum, bytes},
                    (Storage){*s->staging, bytes}, rgba, bytes);
  wgpuCommandEncoderRelease(enc);
  wgpuQueueRelease(q);
  if (!ok) {
    free(rgba);
    bs_err_set(s->err, s->err_cap,
               loan.error[0] ? loan.error
                             : "float canvas RGBA16 readback failed");
    return 0;
  }
  if (s->film) {
    // finish_plate stores undithered opaque sRGB floats in sum[i].
    for (uint64_t i = 0; i < pixels; ++i) {
      const float *px = rgba + (size_t)i * 4u;
      uint8_t *dst = s->out + (size_t)i * 8u;
      bs_store_u16_le(dst + 0, bs_unit_to_u16(px[0]));
      bs_store_u16_le(dst + 2, bs_unit_to_u16(px[1]));
      bs_store_u16_le(dst + 4, bs_unit_to_u16(px[2]));
      bs_store_u16_le(dst + 6, 65535u);
    }
    free(rgba);
    return 1;
  }
  if (s->grade && !bs_cinema_post_linear(rgba, pixels * 4u, s->w, s->h,
                                         s->cinema, BS_CINEMA_SLOTS, s->seed)) {
    free(rgba);
    size_t n = s->err_cap > 1 ? (size_t)bloodshot_cinema_last_error(
                                    (uint8_t *)s->err, s->err_cap - 1)
                              : 0;
    if (n)
      s->err[n] = 0;
    else
      bs_err_set(s->err, s->err_cap, "CinemaGrade float post failed");
    return 0;
  }
  for (uint64_t i = 0; i < pixels; ++i) {
    const float *px = rgba + (size_t)i * 4u;
    bs_encode_rgba16_linear(s->out + (size_t)i * 8u, px[0], px[1], px[2],
                            px[3]);
  }
  free(rgba);
  return 1;
}

// Shared error-text sink for side-table staging helpers in src/linux/unsupported.c
// (included by both src/linux/canvas.c and src/win/canvas.c after `frame`).
#pragma GCC visibility push(hidden)
void bs_canvas_set_error(const char *msg);
void bs_canvas_set_error(const char *msg) {
  if (msg)
    bs_err_set(frame.error, sizeof frame.error, msg);
  else
    frame.error[0] = '\0';
}
#pragma GCC visibility pop
