// Included by canvas.c: between UI submissions, fold an isolated range in
// its own compute dispatch. The previous UI surface is only an output target
// (and supplies dimensions); the group pixels stay premultiplied float4.
static bool dispatch(WGPUTexture texture) {
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(gpu.device, NULL);
  frame.drawn = false;
  if (!enc) return fail("cannot start layer pass");
  draw(NULL, gpu.device, enc, texture, frame.w, frame.h);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
  wgpuCommandEncoderRelease(enc);
  if (cb && (frame.drawn || frame.pending)) {
    WGPUQueue q = wgpuDeviceGetQueue(gpu.device);
    wgpuQueueSubmit(q, 1, &cb);
    wgpuQueueRelease(q);
  }
  if (cb) wgpuCommandBufferRelease(cb);
  else {
    frame.drawn = frame.ready = false;
    return fail("could not finish layer commands");
  }
  return frame.drawn || frame.pending;
}
static void clear_group(void) {
  if (frame.surface) wgpuTextureRelease(frame.surface);
  frame.surface = NULL;
  frame.group = 0;
}
static bool end_group(bool final) {
  if (!frame.group) return true;
  memcpy(frame.params.layer, frame.outer, sizeof frame.outer);
  frame.params.flags = (frame.params.flags & TapFlags) | 8u | FoldGroup | (final ? 16u : 0u);
  bool ok = frame.surface && dispatch(frame.surface);
  clear_group();
  return ok;
}
static bool select_group(uint32_t id, const float *outer, uint64_t len, unsigned *flags) {
  if (id != frame.group) {
    if (!end_group(false)) return false;
    if (id) {
      if (frame.w * frame.h > 3840u * 2160u)
        return fail("isolated canvas exceeds 4K pixel limit");
      if (!packet(outer, len) || outer[15] || outer[8])
        return fail("invalid isolation transform");
      WGPUBuffer *out = &gpu.routes.isolated;
      if (wgpuBufferGetSize(*out) < frame.w * frame.h * 16ull) {
        WGPUBuffer b = buffer(gpu.device, frame.w * frame.h * 16ull, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        if (!b) return fail("cannot allocate isolated range");
        wgpuBufferRelease(*out);
        *out = b;
      }
      memcpy(frame.outer, outer, sizeof frame.outer);
      inverse(frame.outer, frame.scale, frame.w, frame.h, NULL, NULL);
      frame.group = id;
      *flags |= StartGroup;
    }
  }
  if (id) *flags |= InGroup;
  return true;
}

static bool coverage(int route, float *amount) {
  Routes *r = &gpu.routes;
  uint32_t *roi = frame.params.roi;
  r->current = r->empty;
  if (!route) return true;
  const unsigned tag = route < 0 ? -route : route >> 2;
  for (unsigned j = 0; j < r->count; j++) {
    Matte *m = &r->saved[j];
    if (tag != m->tag) continue;
    if (route < 0) return fail("duplicate matte producer");
    memcpy(roi, m->box, sizeof m->box);
    r->current = m->pixels ? m->pixels : r->empty;
    return true;
  }
  if (route > 0) {
    // Empty ROI: absent producer = zero. Inversion restores full coverage.
    if (!(route & 2)) *amount = 0;
    frame.params.layer[15] = 0;
    return true;
  }
  if (r->count == 64) return fail("matte producer limit reached");
  Matte *m = &r->saved[r->count];
  uint64_t bytes = 4ull*roi[2]*roi[3], cap = 256ull<<20;
  bytes = (bytes+16383)&~16383ull;
  if (!bytes) {
    forget_slot(r, r->count);
  } else if (!m->pixels || wgpuBufferGetSize(m->pixels) != bytes) {
    forget_slot(r, r->count);
    if (r->bytes + bytes > cap) {
      // Evict old slots. Never charge a previous tap's high water mark
      // (or a seek with different bounds) against the current packet.
      for (unsigned i = r->count+1; i < 64; ++i)
        forget_slot(r, i);
    }
    if (r->bytes + bytes > cap) return fail("matte coverage exceeds 256 MiB");
    m->pixels = buffer(gpu.device, bytes, WGPUBufferUsage_Storage);
    if (!m->pixels) return fail("matte coverage allocation failed");
    r->bytes += bytes;
  }
  m->tag = tag;
  memcpy(m->box, roi, sizeof m->box);
  r->current = m->pixels ? m->pixels : r->empty;
  ++r->count;
  return true;
}
