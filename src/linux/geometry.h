// A layer owns its vertex data until the UI submits that layer. Never retain
// pointers from Blood slices. The device cache lasts across frame boundaries.
#include <math.h>
static const char geometry_shader[] = {
#embed "geometry.wgsl.inc"
    , 0};
typedef struct {
  void *vertices;
  WGPUTexture source;
  uint32_t count, kind;
  float uniform[8];
} Draw;
typedef struct {
  WGPURenderPipeline pipelines[5];
  Draw jobs[65];
  uint32_t count, particles;
  uint32_t *indices, index_count;
  WGPUTexture plate;
} Geometry;
enum { Filtered = 2048 }; // WGSL filtered layer source
#ifdef _WIN32
static _Thread_local Geometry geometry;
#else
static _Thread_local Geometry drawings[ChildMax+1];
#define geometry (drawings[selected])
#endif
static void clear_jobs(void) {
  for (unsigned i = 0; i < geometry.count; i++)
    free(geometry.jobs[i].vertices);
  geometry.count = geometry.particles = geometry.index_count = 0;
  free(geometry.indices);
  geometry.indices = NULL;
}
static void clear_pipelines(void) {
  for (unsigned i = 0; i < 5; i++) {
    if (geometry.pipelines[i])
      wgpuRenderPipelineRelease(geometry.pipelines[i]);
    geometry.pipelines[i] = NULL;
  }
  if (geometry.plate)
    wgpuTextureRelease(geometry.plate);
  geometry.plate = NULL;
}
uint64_t bloodshot_canvas_particles(const void *instances, uint64_t count,
                                       const float *camera, uint64_t camera_len,
                                       float streak, uint32_t additive,
                                       uint64_t capacity, const void *emitter,
                                       uint64_t packets) {
  (void)emitter;
  if (packets || capacity > 1048576 || count > capacity ||
      geometry.particles + count > 1048576 || geometry.count >= 64)
    return fail("particle budget exceeded or unsupported emitter packet");
  if (!count)
    return 1;
  if (!instances || !camera || camera_len < 5 || additive > 1 ||
      !isfinite(streak) || streak < 0 || streak > 60)
    return fail("invalid particle draw");
  for (int i = 0; i < 5; ++i)
    if (!isfinite(camera[i]) || fabsf(camera[i]) > 1e12f ||
        (i == 4 && camera[i] <= 0))
      return fail("invalid particle camera");
  Draw d = {.vertices = malloc(count * 64),
            .count = count,
            .kind = additive,
            .uniform = {camera[0], camera[1], camera[2] * frame.scale,
                        camera[3] * frame.scale, camera[4] * frame.scale,
                        streak, 2.f / frame.w, -2.f / frame.h}};
  if (!d.vertices)
    return fail("particle allocation failed");
  memcpy(d.vertices, instances, count * 64);
  geometry.jobs[geometry.count++] = d;
  geometry.particles += count;
  return 1;
}
uint64_t bloodshot_canvas_puppet(const float *v, uint64_t n,
                                    const uint32_t *indices, uint64_t count) {
  if (geometry.indices || !v || !indices || n < 3 || n > 65536 || !count ||
      count % 3 || count > 393216 || geometry.count >= 65)
    return fail("invalid puppet geometry");
  for (uint64_t i = 0; i < count; i++)
    if (indices[i] >= n)
      return fail("puppet index out of bounds");
  for (uint64_t i = 0; i < n * 4; i++)
    if (!(fabsf(v[i]) <= 1048576))
      return fail("invalid puppet vertex");
  Draw d = {
      .vertices = malloc(n * 16),
      .count = n,
      .kind = 2,
      .uniform = {0, 0, 0, 0, frame.scale, 0, 2.f / frame.w, -2.f / frame.h}};
  geometry.indices = malloc(count * 4);
  if (!d.vertices || !geometry.indices) {
    free(d.vertices);
    free(geometry.indices);
    geometry.indices = NULL;
    return fail("puppet allocation failed");
  }
  memcpy(geometry.indices, indices, count * 4);
  geometry.index_count = count;
  memcpy(d.vertices, v, n * 16);
  geometry.jobs[geometry.count++] = d;
  return 1;
}
static bool mesh_layer(const TriInst *src, uint64_t n) {
  if (!src || n <= 4096 || n > 32768 || frame.scale != 1 || geometry.count)
    return fail("oversized mesh requires a 1x layer of 4097..32768 triangles");
  for (unsigned i = 0; i < n; ++i) {
    if (src[i].meta[0] != UINT32_MAX || (src[i].meta[1] & UI_FLAG_OVERLAY))
      return fail("oversized mesh cannot include clipped or overlay triangles");
  }
  Draw job = {.kind=3, .count=n, .vertices=malloc(n*sizeof(*src)),
              .uniform={0,0,0,0,frame.w,frame.h}};
  if (!job.vertices) return fail("cannot allocate project triangle packet");
  memcpy(job.vertices, src, n*sizeof(*src));
  geometry.jobs[geometry.count++] = job;
  return true;
}
uint64_t bloodshot_canvas_mesh_complete(void) {
  return frame.drawn && !geometry.count && !frame.pending;
}
static WGPUStringView strview(const char *s) {
  return (WGPUStringView){s, strlen(s)};
}
static WGPURenderPipeline pipeline_for(unsigned kind) {
  if (geometry.pipelines[kind])
    return geometry.pipelines[kind];
  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = strview(geometry_shader);
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  WGPUShaderModule module = wgpuDeviceCreateShaderModule(gpu.device, &md);
  if (!module)
    return NULL;
  WGPUBlendComponent over = {.operation = WGPUBlendOperation_Add,
                             .srcFactor = WGPUBlendFactor_One,
                             .dstFactor =
                                 kind == 1 ? WGPUBlendFactor_One
                                           : WGPUBlendFactor_OneMinusSrcAlpha};
  WGPUBlendState blend = {.color = over, .alpha = over};
  WGPUColorTargetState output = WGPU_COLOR_TARGET_STATE_INIT;
  output.format = WGPUTextureFormat_BGRA8UnormSrgb;
  output.blend = kind == 2 ? NULL : &blend;
  WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
  fs.module = module;
  static const char *fs_name[] = {"sprite_color","sprite_color","warp_color","triangle_color","child_color"};
  static const char *vs_name[] = {"sprite","sprite","warp","triangle","child"};
  fs.entryPoint = strview(fs_name[kind]);
  fs.targetCount = 1;
  fs.targets = &output;
  WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  pd.vertex.module = module;
  pd.vertex.entryPoint = strview(vs_name[kind]);
  pd.fragment = &fs;
  pd.primitive.topology = (kind == 2 || kind == 3) ? WGPUPrimitiveTopology_TriangleList
                                    : WGPUPrimitiveTopology_TriangleStrip;
  geometry.pipelines[kind] = wgpuDeviceCreateRenderPipeline(gpu.device, &pd);
  wgpuShaderModuleRelease(module);
  return geometry.pipelines[kind];
}
static WGPUBuffer upload(const void *data, size_t n, WGPUBufferUsage usage) {
  WGPUBuffer b = buffer(gpu.device, n, usage | WGPUBufferUsage_CopyDst);
  if (b) {
    WGPUQueue q = wgpuDeviceGetQueue(gpu.device);
    wgpuQueueWriteBuffer(q, b, 0, data, n);
    wgpuQueueRelease(q);
  }
  return b;
}
static bool render_geometry(WGPUCommandEncoder enc, WGPUTexture target,
                            Draw d) {
  bool warp = d.kind == 2;
  WGPURenderPipeline pipe = pipeline_for(d.kind);
  if (!pipe)
    return false;
  WGPUTextureView plate = d.source ? wgpuTextureCreateView(d.source, NULL) : NULL;
  if (warp) {
    WGPUExtent3D size = {gpu.w, gpu.h, 1};
    if (!geometry.plate) {
      WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
      desc.size = size;
      desc.format = WGPUTextureFormat_BGRA8UnormSrgb;
      desc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
      geometry.plate = wgpuDeviceCreateTexture(gpu.device, &desc);
    }
    if (!geometry.plate)
      return false;
    WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT,
                             dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    src.texture = target;
    dst.texture = geometry.plate;
    wgpuCommandEncoderCopyTextureToTexture(enc, &src, &dst, &size);
    plate = wgpuTextureCreateView(geometry.plate, NULL);
  }
  WGPUBindGroupEntry e[4] = {WGPU_BIND_GROUP_ENTRY_INIT,
                             WGPU_BIND_GROUP_ENTRY_INIT,
                             WGPU_BIND_GROUP_ENTRY_INIT,
                             WGPU_BIND_GROUP_ENTRY_INIT};
  if (warp) d.uniform[0] = !!(frame.params.flags & Filtered);
  e[0].binding = 0;
  e[0].buffer = upload(d.uniform, sizeof d.uniform, WGPUBufferUsage_Uniform);
  e[1].binding = d.kind == 3 ? 4 : d.source ? 5 : 1;
  e[1].buffer =
      upload(d.vertices, d.count * (warp ? 16 : 64), WGPUBufferUsage_Storage);
  e[2].binding = 2;
  e[2].textureView = plate;
  e[3].binding = 3;
  e[3].buffer = gpu.filtered;
  WGPUBuffer ib = warp ? upload(geometry.indices, geometry.index_count * 4,
                                WGPUBufferUsage_Index)
                       : NULL;
  bool ok = false;
  if (!e[0].buffer || !e[1].buffer || (warp && (!plate || !ib)) || (d.source && !plate))
    goto done;
  WGPUBindGroupDescriptor bg = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bg.entries = e;
  bg.entryCount = warp ? 4 : d.source ? 3 : 2;
  bg.layout = wgpuRenderPipelineGetBindGroupLayout(pipe, 0);
  WGPUBindGroup group = wgpuDeviceCreateBindGroup(gpu.device, &bg);
  wgpuBindGroupLayoutRelease(bg.layout);
  if (!group)
    goto done;
  WGPURenderPassColorAttachment a = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
  a.view = wgpuTextureCreateView(target, NULL);
  a.loadOp = (warp || d.source) ? WGPULoadOp_Clear : WGPULoadOp_Load;
  a.storeOp = WGPUStoreOp_Store;
  a.clearValue = (WGPUColor){0};
  WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  rp.colorAttachmentCount = 1;
  rp.colorAttachments = &a;
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
  if (pass) {
    wgpuRenderPassEncoderSetPipeline(pass, pipe);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, NULL);
    if (warp) {
      wgpuRenderPassEncoderSetIndexBuffer(pass, ib, WGPUIndexFormat_Uint32, 0,
                                          geometry.index_count * 4);
      wgpuRenderPassEncoderDrawIndexed(pass, geometry.index_count, 1, 0, 0, 0);
    } else
      wgpuRenderPassEncoderDraw(pass, d.kind == 3 ? 3 : 4, d.count, 0, 0);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);
    ok = true;
  }
  wgpuTextureViewRelease(a.view);
  wgpuBindGroupRelease(group);
done:
  if (ib)
    wgpuBufferRelease(ib);
  if (plate)
    wgpuTextureViewRelease(plate);
  if (e[0].buffer)
    wgpuBufferRelease(e[0].buffer);
  if (e[1].buffer)
    wgpuBufferRelease(e[1].buffer);
  return ok;
}

// Submit only the draw jobs whose source is ready. If a puppet needs
// prefiltered ink, retain the warp packet until that ink is available.
static bool render_source(WGPUCommandEncoder encoder, WGPUTexture target) {
  // UI → sprites/mesh → stamps → FX → puppet → layer defocus →
  // transform/composite. Delay only stages requiring a submitted source.
  bool effects = frame.stamps || frame.count;
  unsigned done = 0;
  while (done < geometry.count) {
    Draw job = geometry.jobs[done];
    if (job.kind == 2 && effects) break;
    if (!render_geometry(encoder, target, job)) {
      clear_jobs();
      return fail("GPU geometry submission failed");
    }
    if (job.kind == 2) frame.params.flags &= ~Filtered;
    ++done;
  }
  if (done == geometry.count) clear_jobs();
  else if (done) {
    for (unsigned i = 0; i < done; ++i)
      free(geometry.jobs[i].vertices);
    geometry.count -= done;
    memmove(geometry.jobs, geometry.jobs+done, geometry.count*sizeof(Draw));
  }
  return true;
}
