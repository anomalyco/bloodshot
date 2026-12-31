// GPU Air3D single-scattering pass for the wgpu path tracer. Included solely by
// dispatch.c so no new translation unit is needed in src/package.blood.
//
// Reuses the path tracer's packed scene buffers and WGSL helpers (BVH, lights,
// panes, visibility, and air extinction). When the GPU denoiser is active and
// no media AOV is requested, shaft_composite adds directly into the denoised
// plate on-device before a single 16 B/px readback. Otherwise it writes the
// additive scattering plate for pt_shafts() to apply after default AOVs and
// any CPU filter pass.
#pragma once

static const char pt_shafts_wgsl[] = {
#embed "shafts.wgsl.inc"
, 0};

enum { PtShaftsCache = 4 };
typedef struct {
  uint64_t used;
  uint64_t key;
  WGPUComputePipeline shoot, composite;
} PtShaftsPipe;

typedef struct {
  uint64_t stamp;
  PtShaftsPipe cache[PtShaftsCache];
  Storage fog, out;
  V4 *deferred;
  size_t deferred_cap;
} PtShafts;

static void pt_shafts_clear(PtShafts *sh) {
  for (unsigned i = 0; i < PtShaftsCache; i++) {
    if (sh->cache[i].shoot) wgpuComputePipelineRelease(sh->cache[i].shoot);
    if (sh->cache[i].composite) wgpuComputePipelineRelease(sh->cache[i].composite);
  }
  bs_release(&sh->fog);
  bs_release(&sh->out);
  free(sh->deferred);
  *sh = (PtShafts){0};
}

static size_t pt_shafts_bytes(const PtShafts *sh) {
  return sh->fog.size + sh->out.size;
}

static unsigned pt_shafts_active_lamps(const World *w) {
  if (!w->c[BS_CAM_AIR_SIGMA_S]) return 0u;
  unsigned active = 0u;
  for (unsigned j = 0; j < w->light_count; j++)
    if (w->objects[w->lights[j]].m.lamp.x > 0.f) active++;
  return active;
}

static bool pt_shafts_eligible(const Exposure *e, const WGPULimits *limits,
                               bool have_limits, bool paged) {
  const World *w = e->world;
  const float *c = w->c;
  // Temporal sub-exposures run pt_raw per frame; pt_render calls pt_shafts once
  // after pt_temporal completes.
  if (e->budget || c[BS_CAM_HISTORY_COUNT]) return false;
  if (!e->width || !e->height || e->width > 65535u * 8u || e->height > 65535u * 8u)
    return false;
  if (w->mediums) return false;
  uint64_t cap = BS_STORAGE_LIMIT;
  if (have_limits) {
    uint32_t need_sb = paged ? 3u : 7u;
    if (limits->maxStorageBuffersPerShaderStage != WGPU_LIMIT_U32_UNDEFINED &&
        limits->maxStorageBuffersPerShaderStage < need_sb)
      return false;
    if (limits->maxStorageBufferBindingSize != WGPU_LIMIT_U64_UNDEFINED &&
        limits->maxStorageBufferBindingSize < cap)
      cap = limits->maxStorageBufferBindingSize;
    if (limits->maxBufferSize != WGPU_LIMIT_U64_UNDEFINED &&
        limits->maxBufferSize < cap)
      cap = limits->maxBufferSize;
  }
  uint64_t px = (uint64_t)e->width * e->height;
  uint64_t fog_px = (uint64_t)((e->width + 1u) / 2u) * ((e->height + 1u) / 2u);
  return px <= cap / sizeof(V4) && fog_px <= cap / sizeof(V4);
}

// Bound each hardware GPU submission so high-step / uneven-haze 4K marches stay
// well below the OS GPU watchdog (Linux DRM / Windows TDR). Software adapters
// have no watchdog and run in a single strip.
static unsigned pt_shafts_strip_rows(unsigned width, unsigned height, uint64_t cost_per_px,
                                     uint64_t budget, bool software) {
  if (!height || software) return height;
  uint64_t row_cost = (uint64_t)(width ? width : 1u) * (cost_per_px ? cost_per_px : 1u);
  uint64_t rows = budget / row_cost;
  if (rows >= 8u) rows &= ~7ull;
  if (!rows) rows = 1u;
  return rows < height ? (unsigned)rows : height;
}

static PtShaftsPipe *pt_shafts_compile(Compute *g, PtShafts *sh, uint64_t skey,
                                       bool fog_air_ext, const char *const *flags,
                                       unsigned flag_count, const char *header,
                                       const char *base_wgsl, size_t base_len,
                                       const char *sp_wgsl, size_t sp_len,
                                       const char *me_wgsl, size_t me_len) {
  PtShaftsPipe *p = sh->cache;
  for (unsigned i = 0; i < PtShaftsCache; i++) {
    PtShaftsPipe *k = sh->cache + i;
    if (k->key == skey && k->used) { p = k; break; }
    if (k->used < p->used) p = k;
  }
  if (p->key != skey) {
    if (p->shoot) wgpuComputePipelineRelease(p->shoot);
    if (p->composite) wgpuComputePipelineRelease(p->composite);
    *p = (PtShaftsPipe){ .key = skey };
  }
  p->used = ++sh->stamp;
  if (p->shoot && p->composite) return p;

  static const char prefix[] =
    "const hasFire=false;fn sampleVolume(p:vec3f)->vec4f {return vec4f(0); }\n"
    "const hasMedia=false;\n"
    "const hasMatte=false;\n"
    "const hasGroups=false;\n";
  const char *fa_hdr = fog_air_ext ? "const hasFogAirExt=true;\n" : "const hasFogAirExt=false;\n";
  static const char med_stub[] = {
#embed "medium_stub.wgsl.inc"
  , 0 };
  size_t plen = sizeof prefix - 1u, flen = strlen(fa_hdr), hlen = strlen(header), slen = sizeof med_stub - 1u;
  char *source = malloc(1024u + plen + flen + hlen + base_len + slen + sp_len + me_len + sizeof pt_shafts_wgsl);
  if (!source) return NULL;
  int n = 0;
  for (unsigned i = 0; i < flag_count; i++) {
    int written = snprintf(source + n, 1024 - n, "const has%s=%s;\n",
                           flags[i], (skey & (1ull << i)) ? "true" : "false");
    if (written < 0 || n + written >= 1024) { free(source); return NULL; }
    n += written;
  }
  size_t pos = (size_t)n;
  memcpy(source + pos, prefix, plen); pos += plen;
  memcpy(source + pos, fa_hdr, flen); pos += flen;
  memcpy(source + pos, header, hlen); pos += hlen;
  memcpy(source + pos, base_wgsl, base_len); pos += base_len;
  memcpy(source + pos, med_stub, slen); pos += slen;
  memcpy(source + pos, sp_wgsl, sp_len); pos += sp_len;
  memcpy(source + pos, me_wgsl, me_len); pos += me_len;
  memcpy(source + pos, pt_shafts_wgsl, sizeof pt_shafts_wgsl);

  // Parse the combined WGSL once for both entry points.
  WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
  wgsl.code = (WGPUStringView){ source, pos + sizeof pt_shafts_wgsl - 1u };
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &wgsl.chain;
  bs_push(g);
  WGPUShaderModule mod = wgpuDeviceCreateShaderModule(g->device, &md);
  free(source);
  if (!bs_pop(g) || !mod) {
    if (mod) wgpuShaderModuleRelease(mod);
    return NULL;
  }
  const char *names[2] = { "shaft_shoot", "shaft_composite" };
  WGPUComputePipeline *outs[2] = { &p->shoot, &p->composite };
  for (unsigned i = 0; i < 2u; i++) {
    if (*outs[i]) continue;
    WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pd.compute.module = mod;
    pd.compute.entryPoint = (WGPUStringView){ names[i], strlen(names[i]) };
    bs_push(g);
    WGPUComputePipeline pipe = wgpuDeviceCreateComputePipeline(g->device, &pd);
    if (!bs_pop(g) || !pipe) {
      if (pipe) wgpuComputePipelineRelease(pipe);
      wgpuShaderModuleRelease(mod);
      return NULL;
    }
    *outs[i] = pipe;
  }
  wgpuShaderModuleRelease(mod);
  return p;
}

static const char *pt_shafts_prepare(Compute *g, PtShafts *sh, const Exposure *e,
                                     bool in_place, uint64_t skey, bool fog_air_ext,
                                     const char *const *flags, unsigned flag_count,
                                     const char *header, const char *base_wgsl,
                                     size_t base_len, const char *sp_wgsl, size_t sp_len,
                                     const char *me_wgsl, size_t me_len,
                                     PtShaftsPipe **pipe_out) {
  PtShaftsPipe *pipe = pt_shafts_compile(g, sh, skey, fog_air_ext, flags, flag_count, header, base_wgsl, base_len, sp_wgsl, sp_len, me_wgsl, me_len);
  if (!pipe) return "cannot initialize wgpu air shafts";
  size_t fw = (e->width + 1u) / 2u, fh = (e->height + 1u) / 2u;
  size_t fog_bytes = fw * fh * sizeof(V4);
  if (!bs_reserve(g, &sh->fog, fog_bytes, WGPUBufferUsage_Storage))
    return "cannot allocate wgpu air shafts buffers";
  if (!in_place) {
    size_t plane = (size_t)e->width * e->height * sizeof(V4);
    if (!bs_reserve(g, &sh->out, plane, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc))
      return "cannot allocate wgpu air shafts buffers";
    if (sh->deferred_cap < plane) {
      V4 *buf = malloc(plane);
      if (!buf) return "cannot allocate wgpu air shafts readback";
      free(sh->deferred);
      sh->deferred = buf;
      sh->deferred_cap = plane;
    }
  }
  *pipe_out = pipe;
  return NULL;
}

static bool pt_shafts_flush(Compute *g, WGPUCommandEncoder *enc) {
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(*enc, NULL);
  wgpuCommandEncoderRelease(*enc);
  *enc = NULL;
  if (!cb) return false;
  wgpuQueueSubmit(g->queue, 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuDevicePoll(g->device, true, NULL);
  if (g->instance) wgpuInstanceProcessEvents(g->instance);
  bool ok = bs_pop(g);
  bs_push(g);
  if (!ok) return false;
  *enc = wgpuDeviceCreateCommandEncoder(g->device, NULL);
  return *enc != NULL;
}

static const char *pt_shafts_run(Compute *g, PtShafts *sh, const PtShaftsPipe *pipe,
                                 TraceBuffers *b, const Batch *base_packet,
                                 const Exposure *e, bool paged, unsigned active_lamps,
                                 Storage target, bool in_place, V4 *dst) {
  const float *c = e->world->c;
  unsigned fw = (e->width + 1u) / 2u, fh = (e->height + 1u) / 2u;
  unsigned steps = (unsigned)c[BS_CAM_AIR_STEPS];
  bool uneven = c[BS_CAM_AIR_VARIATION] != 0.f;
  bool integrated = pt_adapter_is_integrated(g->adapter);
  uint64_t shoot_cost = (uint64_t)active_lamps * (steps ? steps : 1u) * (uneven ? 4u : 1u);
  unsigned shoot_rows = pt_shafts_strip_rows(fw, fh, shoot_cost,
                                             integrated ? 1048576ull : 4194304ull, g->software);
  unsigned comp_rows = c[BS_CAM_AIR_BILATERAL] != 0.f
    ? pt_shafts_strip_rows(e->width, e->height, 1u, integrated ? 65536ull : 262144ull, g->software)
    : e->height;

  // Bindings 0 (cam), 1 (objects), 2..5 (BVH/atlas or paged textures), 8 (fog).
  // Neither tables (6) nor pixels (7) is referenced by the shafts entry points.
  unsigned mask = 0x13fu;
  Extras extra = {0};
  if (paged) {
    WGPUTextureView views[4] = { b->nodes.view, b->indices.view, b->vertices.view, b->atlas.view };
    for (unsigned j = 0; j < 4u; j++) {
      WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
      entry.binding = 2u + j;
      entry.textureView = views[j];
      mask &= ~(1u << entry.binding);
      extra.entries[extra.count++] = entry;
    }
  }
  Binding args[9] = {
    { { b->batch.handle, sizeof(Batch) }, 0 },
    { b->objects, 0 },
    { b->nodes.buffer, 0 },
    { b->indices.buffer, 0 },
    { b->vertices.buffer, 0 },
    { b->atlas.buffer, 0 },
    { { NULL, 0 }, 0 },
    { { NULL, 0 }, 0 },
    { sh->fog, 0 },
  };

  Batch pkt = *base_packet;
  bs_push(g);
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->device, NULL);
  bool ok = enc != NULL;
  unsigned shoot_nx = (fw + 7u) / 8u;
  for (unsigned y = 0; ok && y < fh; ) {
    unsigned rows = fh - y < shoot_rows ? fh - y : shoot_rows;
    pkt.origin = y;
    pkt.rows = rows;
    pkt.iteration = 0u;
    wgpuQueueWriteBuffer(g->queue, b->batch.handle, 0, &pkt, sizeof pkt);
    ok = bs_dispatch_inputs(g, enc, pipe->shoot, args, mask, &extra, shoot_nx, (rows + 7u) / 8u, 1u);
    // Drain before reusing uniform slot 0 and to cap per-submission GPU time.
    if (ok) ok = pt_shafts_flush(g, &enc);
    y += rows;
  }

  WGPUBindGroupEntry plate_entry = WGPU_BIND_GROUP_ENTRY_INIT;
  plate_entry.binding = 9u;
  plate_entry.buffer = target.handle;
  plate_entry.offset = 0;
  plate_entry.size = target.size;
  extra.entries[extra.count++] = plate_entry;

  size_t plane = (size_t)e->width * e->height * sizeof(V4);
  unsigned comp_nx = (e->width + 7u) / 8u;
  for (unsigned y = 0; ok && y < e->height; ) {
    unsigned rows = e->height - y < comp_rows ? e->height - y : comp_rows;
    pkt.origin = y;
    pkt.rows = rows;
    pkt.iteration = in_place ? 1u : 0u;
    wgpuQueueWriteBuffer(g->queue, b->batch.handle, 0, &pkt, sizeof pkt);
    ok = bs_dispatch_inputs(g, enc, pipe->composite, args, mask, &extra, comp_nx, (rows + 7u) / 8u, 1u);
    if (ok) {
      if (y + rows < e->height) ok = pt_shafts_flush(g, &enc);
      else ok = bs_read(g, enc, target, b->read, dst, plane);
    }
    y += rows;
  }
  if (enc) wgpuCommandEncoderRelease(enc);
  if (!bs_pop(g) || !ok) return PT_WGPU_DISPATCH_FAILED;
  return NULL;
}
