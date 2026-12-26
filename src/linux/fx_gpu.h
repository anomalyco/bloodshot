// GPU-resident WGSL layer-effect engine. Called by canvas.c and the
// standalone C23 parity harness. Zero CPU readback:
// every pass streams through explicit bind group layouts on one encoder.
#pragma once
#include "effects.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <webgpu/webgpu.h>

enum {
  BS_FX_PIPE_LOAD = 0,
  BS_FX_PIPE_INVERT,
  BS_FX_PIPE_GRADE,
  BS_FX_PIPE_MASK,
  BS_FX_PIPE_GRAIN,
  BS_FX_PIPE_BLUR_H,
  BS_FX_PIPE_BLUR_V,
  BS_FX_PIPE_MATTE_CHOKE,
  BS_FX_PIPE_MATTE_FEATHER,
  BS_FX_PIPE_GLOW_EXTRACT,
  BS_FX_PIPE_GLOW_ACROSS,
  BS_FX_PIPE_GLOW_REDUCE,
  BS_FX_PIPE_GLOW_MERGE_MID,
  BS_FX_PIPE_GLOW_MERGE_FINAL,
  BS_FX_PIPE_WRAP_H,
  BS_FX_PIPE_WRAP_V,
  BS_FX_PIPE_AOV_RELIGHT,
  BS_FX_PIPE_AOV_DOF,
  BS_FX_PIPE_AOV_DISPLACE,
  BS_FX_PIPE_AOV_SHADOW,
  BS_FX_PIPE_COUNT
};

enum { BS_FX_LAYOUT_COUNT = 8 };

// One 256-byte uniform slot per compute pass: u0..u3 (four vec4u), f0..f7
// (eight vec4f) and four spare vec4f, staged in a ring and written once.
enum { BS_FX_MAX_PASSES = 512 };
typedef struct {
  uint32_t u[16];
  float f[48];
} BsFxUniform;
_Static_assert(sizeof(BsFxUniform) == 256, "uniform ring slot must be 256 bytes");

typedef struct {
  WGPUBuffer buf;
  uint64_t version;
  size_t size;
} BsFxAovGpu;

typedef struct {
  WGPUDevice device;
  WGPUBindGroupLayout layouts[BS_FX_LAYOUT_COUNT];
  WGPUComputePipeline pipes[BS_FX_PIPE_COUNT];
  WGPUShaderModule mod_main, mod_aov;
  WGPUBuffer scratch;  // 16 * w * h bytes (Storage | CopySrc | CopyDst)
  WGPUBuffer aux;      // 8 * w * h bytes (Storage | CopySrc | CopyDst), lazy for light_wrap
  WGPUBuffer params;   // 256 * BS_FX_MAX_PASSES bytes (Uniform | CopyDst)
  WGPUBuffer dummy;    // 16 bytes (Storage | CopyDst) for unused optional aov/backdrop bindings
  BsFxAovGpu aov[BS_AOV_SLOTS];
  bool init_attempted;
  bool ready;
} BsFxGpu;

typedef struct {
  WGPUDevice device;
  WGPUCommandEncoder encoder;
  WGPUTexture target;      // BGRA8UnormSrgb (may be NULL when adjust == true or source_in_filtered == true)
  WGPUBuffer *filtered;    // in/out: grown to 16*w*h with Storage|CopySrc|CopyDst if smaller
  WGPUBuffer backdrop;     // gpu.routes.isolated (InGroup) or gpu.canvas; may be NULL if backdrop_zero or unused
  uint32_t w, h;
  bool adjust;             // true => init filtered from backdrop (or clear if backdrop_zero)
  bool backdrop_zero;      // true when StartGroup is set
  bool source_in_filtered; // true for standalone test harness when filtered already holds linear RGBA32F
  const float *fx;
  uint64_t fx_len;
  const FxPlan *plan;
  float sigma;             // folded layer blur sigma (0..125)
  const FxInputs *inputs;  // forward[16] and aov
  uint64_t *out_dispatches; // optional, incremented by number of compute passes encoded
  uint64_t *out_aov_uploads;// optional, incremented by number of AOV GPU buffer uploads
  char *err;
  size_t err_cap;
} BsFxGpuSpec;

#pragma GCC visibility push(hidden)
void bs_fx_gpu_release(BsFxGpu *g);
// Returns false if BLOODSHOT_FX_GPU is "0", stamps != 0, has_puppet, or any
// active tag is not in {1, 2, 5, 9, 10, 11, 16, 17, 20, 21, 22, 23}.
// (Also returns true when fx_len == 0.)
bool bs_fx_gpu_can_run(const float *fx, uint64_t fx_len, const FxPlan *plan,
                       uint32_t stamps, bool has_puppet);
// Validates every active effect (same error strings as layer.c, incl.
// bs_consume_fault for non-neutral grade and invert), ensures pipelines and
// buffers, uploads dirty AOV slots, writes the 256-byte-aligned uniform ring
// in one wgpuQueueWriteBuffer, and records all compute passes inline onto
// spec->encoder with ZERO CPU readback. On success, *spec->filtered holds
// final premultiplied linear RGBA32F and returns true. On failure, writes
// spec->err and returns false.
bool bs_fx_gpu_encode(BsFxGpu *g, const BsFxGpuSpec *spec);
#pragma GCC visibility pop
