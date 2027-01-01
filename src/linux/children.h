// Project precomps resolve their own shutter, then hold that associated
// image for every parent tap. Each shell owns a different wgpu device:
// transfer the completed BGRA once, never the layer or temporal scratch.
uint64_t bloodshot_canvas_select(uint32_t slot) {
  if (slot > ChildMax || (slot && (selected || frame.pending || frame.armed || frame.group)))
    return 0;
  selected = slot;
  return 1;
}
void bloodshot_canvas_release_children(void) {
  selected = 0;
#if defined(__linux__)
  bloodshot_canvas_release_sequences();
#endif
  prefilter_release();
  drop_pictures();
  memset(frame.links, 0, sizeof frame.links);
  for (selected = ChildMax; selected; --selected) {
#if defined(__linux__)
    bloodshot_canvas_release_sequences();
#endif
    clear_group();
    clear_jobs();
    reset();
    if (frame.pending) wgpuTextureRelease(frame.pending);
    free(frame.film.sample.px);
    free(frame.snapshot);
    free(frame.cubes.data);
    bs_install_grids(&frame.grids,NULL,0);
    frame = (Frame){0};
  }
}
uint64_t bloodshot_canvas_bind_child(uint32_t child, uint64_t host, uint64_t slot) {
  if (selected || !child || child > ChildMax || !host || !slot || slot > UI_MAX_EXTERNAL ||
      !stages[child].finished || !stages[child].snapshot)
    return fail("missing completed precomp");
  frame.links[slot-1] = child;
  return 1;
}

// A precomp layer is a single image, like a movie layer. The UI clears the
// target and supplies the encoder. The ordinary UI image shader expects
// straight alpha and would premultiply *after* resampling, causing dark
// seams. Instead filter the transferred premultiplied texels in linear light.
static bool draw_child(const ImageInst *src, uint64_t count) {
  if (!src || selected) return true;
  for (uint64_t i = 0; i < count; ++i) {
    uint32_t slot = src[i].image ^ UI_IMAGE_EXTERNAL;
    if (!slot || slot > UI_MAX_EXTERNAL || !frame.links[slot-1]) continue;
    unsigned child = frame.links[slot-1];
    if (count != 1 || !(frame.params.flags & 8) || src[i].flags || geometry.count)
      return fail("precomp must own a single picture layer");
    Picture *pic = &gpu.pictures[child-1];
    Frame *from = &stages[child];
    if (!pic->image || pic->version != from->version) {
      WGPUExtent3D size = {from->w,from->h,1};
      if (pic->image && (pic->w != from->w || pic->h != from->h)) {
        wgpuTextureRelease(pic->image);
        *pic = (Picture){0};
      }
      if (!pic->image) {
        WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
        desc.size = size;
        desc.format = WGPUTextureFormat_BGRA8UnormSrgb;
        desc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
        pic->image = wgpuDeviceCreateTexture(gpu.device, &desc);
        if (!pic->image) return fail("cannot allocate precomp texture");
        pic->w = from->w;
        pic->h = from->h;
      }
      WGPUQueue queue = wgpuDeviceGetQueue(gpu.device);
      WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
      dst.texture = pic->image;
      WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
      layout.bytesPerRow = 4 * from->w;
      layout.rowsPerImage = from->h;
      wgpuQueueWriteTexture(queue, &dst, from->snapshot, 4ull * from->w * from->h, &layout, &size);
      wgpuQueueRelease(queue);
      pic->version = from->version;
    }
    Draw job = {.kind=4, .count=1, .vertices=malloc(sizeof *src), .source=pic->image,
                .uniform={0,0,0,0,frame.w/frame.scale,frame.h/frame.scale}};
    if (!job.vertices) return fail("cannot allocate precomp draw");
    memcpy(job.vertices, &src[i], sizeof *src);
    geometry.jobs[geometry.count++] = job;
  }
  return true;
}

uint64_t bloodshot_canvas_read_bgra(uint8_t *, uint64_t, uint32_t, uint32_t);
static bool resolve_child(void) {
  size_t n = 4ull * frame.w * frame.h;
  uint8_t *p = realloc(frame.snapshot, n);
  if (!p) return fail("cannot allocate precomp transfer");
  frame.snapshot = p;
  if (!bloodshot_canvas_read_bgra(p, n, frame.w, frame.h))
    return fail("cannot read completed precomp");
  ++frame.version;
  return true;
}
