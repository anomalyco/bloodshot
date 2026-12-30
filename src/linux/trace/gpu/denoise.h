// GPU à trous denoiser for the wgpu path tracer. Included solely by dispatch.c
// so no new translation unit is needed in src/package.blood.
//
// Each completed strip is packed on-device from the 2 x 96 B/px Pixel buffer
// into split full-frame SoA planes (16 B/px max per binding, so even 4K UHD
// fits inside the 128 MiB BS_STORAGE_LIMIT). When AOVs and PassReveal3D are
// inactive, only a 16 B tile-status word and the final 16 B/px RGBA plate are
// read back to the host.
#pragma once

static const char pt_denoise_pack_wgsl[] =
  "struct PackParams { width: u32, rows: u32, origin: u32, count: u32, }\n"
  "struct Pixel {\n"
  "  total: vec4f, normalZ: vec4f, tintRough: vec4f,\n"
  "  id: u32, samples: u32, second: f32, third: f32,\n"
  "  worst: vec4f, next: vec4f,\n"
  "}\n"
  "struct PackStatus {\n"
  "  bad_global: atomic<u32>, bad_tile_y: atomic<u32>,\n"
  "  bad_samples: atomic<u32>, strips_done: atomic<u32>,\n"
  "}\n"
  "@group(0) @binding(0) var<uniform> pp: PackParams;\n"
  "@group(0) @binding(1) var<storage, read> src: array<Pixel>;\n"
  "@group(0) @binding(2) var<storage, read_write> diff_out: array<vec4f>;\n"
  "@group(0) @binding(3) var<storage, read_write> gloss_out: array<vec4f>;\n"
  "@group(0) @binding(4) var<storage, read_write> normal_z: array<vec4f>;\n"
  "@group(0) @binding(5) var<storage, read_write> tint_rough: array<vec4f>;\n"
  "@group(0) @binding(6) var<storage, read_write> id_sec: array<vec2u>;\n"
  "@group(0) @binding(7) var<storage, read_write> status: PackStatus;\n"
  "@compute @workgroup_size(8, 8)\n"
  "fn pack(@builtin(global_invocation_id) id: vec3u) {\n"
  "  if (id.x >= pp.width || id.y >= pp.rows) { return; }\n"
  "  if (id.x == 0u && id.y == 0u) { atomicAdd(&status.strips_done, 1u); }\n"
  "  let local_i = id.y * pp.width + id.x;\n"
  "  let strip = pp.width * pp.rows;\n"
  "  let dst_i = (pp.origin + id.y) * pp.width + id.x;\n"
  "  let p = src[local_i];\n"
  "  if (p.samples == 0u || p.samples > pp.count) {\n"
  "    let res = atomicCompareExchangeWeak(&status.bad_global, 0xffffffffu, dst_i);\n"
  "    if (res.exchanged) {\n"
  "      atomicStore(&status.bad_tile_y, pp.origin);\n"
  "      atomicStore(&status.bad_samples, p.samples);\n"
  "    }\n"
  "  }\n"
  "  diff_out[dst_i] = p.total;\n"
  "  gloss_out[dst_i] = src[strip + local_i].total;\n"
  "  normal_z[dst_i] = p.normalZ;\n"
  "  tint_rough[dst_i] = p.tintRough;\n"
  "  id_sec[dst_i] = vec2u(p.id, bitcast<u32>(p.second));\n"
  "}\n";

static const char pt_denoise_atrous_wgsl[] = {
#embed "denoise.wgsl.inc"
, 0};

typedef struct {
  uint32_t width, rows, origin, count;
} PtPackParams;
static_assert(sizeof(PtPackParams) == 16);

typedef struct {
  uint32_t width, height, pass_idx, flags;
  float budget, coverage_in, phi_n2, phi_z_step;
  float slope, pupil, inv_focus, pad0;
} PtDenoiseParams;
static_assert(sizeof(PtDenoiseParams) == 48);

typedef struct {
  WGPUComputePipeline pack, atrous;
  Storage diff[2], gloss[2], normal_z, tint_rough, id_sec;
  Storage status, status_read, pack_params, params;
  V4 *deferred;
  size_t deferred_cap;
} PtDenoise;

static void pt_denoise_clear(PtDenoise *dn) {
  if (dn->pack) wgpuComputePipelineRelease(dn->pack);
  if (dn->atrous) wgpuComputePipelineRelease(dn->atrous);
  bs_release(&dn->diff[0]);
  bs_release(&dn->diff[1]);
  bs_release(&dn->gloss[0]);
  bs_release(&dn->gloss[1]);
  bs_release(&dn->normal_z);
  bs_release(&dn->tint_rough);
  bs_release(&dn->id_sec);
  bs_release(&dn->status);
  bs_release(&dn->status_read);
  bs_release(&dn->pack_params);
  bs_release(&dn->params);
  free(dn->deferred);
  *dn = (PtDenoise){0};
}

static size_t pt_denoise_bytes(const PtDenoise *dn) {
  return dn->diff[0].size + dn->diff[1].size + dn->gloss[0].size + dn->gloss[1].size +
         dn->normal_z.size + dn->tint_rough.size + dn->id_sec.size +
         dn->status.size + dn->status_read.size + dn->pack_params.size + dn->params.size;
}

static bool pt_denoise_eligible(const Exposure *e, unsigned count,
                                const WGPULimits *limits, bool have_limits) {
  const float *c = e->world->c;
  unsigned passes = (unsigned)c[BS_CAM_DENOISE_PASSES];
  if (!passes || passes > 6u || !count || !e->glossy || e->budget || c[BS_CAM_HISTORY_COUNT])
    return false;
  if (!e->width || !e->height || e->width > 65535u * 8u || e->height > 65535u * 8u)
    return false;
  uint64_t cap = BS_STORAGE_LIMIT;
  if (have_limits) {
    if (limits->maxStorageBuffersPerShaderStage != WGPU_LIMIT_U32_UNDEFINED &&
        limits->maxStorageBuffersPerShaderStage < 7u)
      return false;
    if (limits->maxStorageBufferBindingSize != WGPU_LIMIT_U64_UNDEFINED &&
        limits->maxStorageBufferBindingSize < cap)
      cap = limits->maxStorageBufferBindingSize;
    if (limits->maxBufferSize != WGPU_LIMIT_U64_UNDEFINED &&
        limits->maxBufferSize < cap)
      cap = limits->maxBufferSize;
  }
  uint64_t px = (uint64_t)e->width * e->height;
  return px <= cap / sizeof(V4);
}

static const char *pt_denoise_prepare(Compute *g, PtDenoise *dn, const Exposure *e,
                                      unsigned passes, uint32_t ubo_align, bool defer_out) {
  if (!dn->pack) dn->pack = bs_wgsl(g, pt_denoise_pack_wgsl, "pack");
  if (!dn->atrous) dn->atrous = bs_wgsl(g, pt_denoise_atrous_wgsl, "atrous");
  if (!dn->pack || !dn->atrous) return "cannot initialize wgpu denoiser";

  size_t px = (size_t)e->width * e->height;
  size_t plane = px * sizeof(V4);
  size_t id_sec_bytes = px * 8u;
  size_t gloss_b = passes > 1u ? plane : 16u;
  size_t stride = pt_batch_stride(sizeof(PtDenoiseParams), ubo_align);
  if (!stride || (size_t)passes > SIZE_MAX / stride)
    return "cannot allocate wgpu denoiser uniforms";

  WGPUBufferUsage rw = WGPUBufferUsage_Storage;
  WGPUBufferUsage rw_src = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc;
  if (!bs_reserve(g, &dn->diff[0], plane, rw_src) ||
      !bs_reserve(g, &dn->diff[1], plane, rw_src) ||
      !bs_reserve(g, &dn->gloss[0], plane, rw) ||
      !bs_reserve(g, &dn->gloss[1], gloss_b, rw) ||
      !bs_reserve(g, &dn->normal_z, plane, rw) ||
      !bs_reserve(g, &dn->tint_rough, plane, rw) ||
      !bs_reserve(g, &dn->id_sec, id_sec_bytes, rw) ||
      !bs_reserve(g, &dn->status, 16u, rw_src | WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g, &dn->status_read, 16u, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g, &dn->pack_params, sizeof(PtPackParams), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g, &dn->params, (size_t)passes * stride, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst))
    return "cannot allocate wgpu denoiser buffers";

  if (defer_out && dn->deferred_cap < plane) {
    V4 *buf = malloc(plane);
    if (!buf) return "cannot allocate wgpu denoiser readback";
    free(dn->deferred);
    dn->deferred = buf;
    dn->deferred_cap = plane;
  }

  const uint32_t init[4] = { UINT32_MAX, 0u, 0u, 0u };
  bs_push(g);
  wgpuQueueWriteBuffer(g->queue, dn->status.handle, 0, init, sizeof init);
  if (!bs_pop(g)) return PT_WGPU_DISPATCH_FAILED;
  return NULL;
}

static bool pt_denoise_pack(Compute *g, WGPUCommandEncoder enc, PtDenoise *dn,
                            Storage result, unsigned width, unsigned rows,
                            unsigned origin, unsigned count) {
  PtPackParams pp = { width, rows, origin, count };
  wgpuQueueWriteBuffer(g->queue, dn->pack_params.handle, 0, &pp, sizeof pp);
  Binding args[8] = {
    { dn->pack_params, 0 },
    { result, 0 },
    { dn->diff[0], 0 },
    { dn->gloss[0], 0 },
    { dn->normal_z, 0 },
    { dn->tint_rough, 0 },
    { dn->id_sec, 0 },
    { dn->status, 0 },
  };
  return bs_dispatch(g, enc, dn->pack, args, 8u, (width + 7u) / 8u, (rows + 7u) / 8u, 1u);
}

static const char *pt_denoise_run(Compute *g, PtDenoise *dn, Storage staging,
                                  const Exposure *e, unsigned passes,
                                  uint32_t ubo_align, V4 *dst) {
  const float *c = e->world->c;
  size_t stride = pt_batch_stride(sizeof(PtDenoiseParams), ubo_align);
  uint8_t *ubos = calloc(passes, stride);
  if (!ubos) return "cannot allocate wgpu denoiser uniforms";

  bool no_hist = !c[BS_CAM_HISTORY_COUNT];
  bool wide = (e->control & Wide) != 0;
  float budget = c[BS_CAM_OPAQUE_SPP] && c[BS_CAM_OPAQUE_SPP] < c[BS_CAM_SPP]
                 ? c[BS_CAM_OPAQUE_SPP] : c[BS_CAM_SPP];
  float cov_in = sat(c[BS_CAM_IN_COVERAGE_FILTER]);
  float phi_n2 = sq(c[BS_CAM_PHI_N]);
  bool moving = c[BS_CAM_CLOSE_TAN_HALF_FOV] > 0.f;
  float slope = moving ? .5f * (c[BS_CAM_TAN_HALF_FOV] + c[BS_CAM_CLOSE_TAN_HALF_FOV])
                       : c[BS_CAM_TAN_HALF_FOV];
  float lr = moving ? .5f * (c[BS_CAM_LENS_RADIUS] + c[BS_CAM_CLOSE_LENS_RADIUS])
                    : c[BS_CAM_LENS_RADIUS];
  float inv_focus = moving ? .5f * (1.f / c[BS_CAM_FOCUS] + 1.f / c[BS_CAM_CLOSE_FOCUS])
                           : 1.f / c[BS_CAM_FOCUS];

  for (unsigned j = 0; j < passes; j++) {
    bool last = j + 1u == passes;
    bool last_cov = no_hist && last && c[BS_CAM_IN_COVERAGE_FILTER] > 0.f;
    float pupil = (last_cov && slope > 0.f && !wide) ? lr * (float)e->height / (2.f * slope) : 0.f;
    PtDenoiseParams dp = {
      .width = e->width,
      .height = e->height,
      .pass_idx = j,
      .flags = (last ? 1u : 0u) | (no_hist ? 2u : 0u) | (wide ? 4u : 0u),
      .budget = budget,
      .coverage_in = cov_in,
      .phi_n2 = phi_n2,
      .phi_z_step = c[BS_CAM_PHI_Z] * (float)(1u << j),
      .slope = slope,
      .pupil = pupil,
      .inv_focus = inv_focus,
      .pad0 = 0.f,
    };
    memcpy(ubos + (size_t)j * stride, &dp, sizeof dp);
  }

  bs_push(g);
  wgpuQueueWriteBuffer(g->queue, dn->params.handle, 0, ubos, (size_t)passes * stride);
  free(ubos);

  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->device, NULL);
  bool ok = enc != NULL;
  unsigned nx = (e->width + 7u) / 8u, ny = (e->height + 7u) / 8u;
  for (unsigned j = 0; ok && j < passes; j++) {
    unsigned src = j & 1u, out = src ^ 1u;
    size_t off = (size_t)j * stride;
    Binding args[8] = {
      { { dn->params.handle, off + sizeof(PtDenoiseParams) }, off },
      { dn->diff[src], 0 },
      { dn->gloss[src], 0 },
      { dn->diff[out], 0 },
      { dn->gloss[out], 0 },
      { dn->normal_z, 0 },
      { dn->tint_rough, 0 },
      { dn->id_sec, 0 },
    };
    ok = bs_dispatch(g, enc, dn->atrous, args, 8u, nx, ny, 1u);
  }
  size_t plane = (size_t)e->width * e->height * sizeof(V4);
  if (ok) {
    if (dst) ok = bs_read(g, enc, dn->diff[passes & 1u], staging, dst, plane);
    else {
      WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
      ok = cb != NULL;
      if (ok) { wgpuQueueSubmit(g->queue, 1, &cb); wgpuCommandBufferRelease(cb); }
    }
  }
  if (enc) wgpuCommandEncoderRelease(enc);
  if (!bs_pop(g) || !ok) return PT_WGPU_DISPATCH_FAILED;
  return NULL;
}
