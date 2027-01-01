// Included by the Linux canvas after its UI callback and per-slot caches.
#pragma once

static void cancel_draw(void) {
  if (!frame.armed) return;
  if (frame.high)
    ui_gpu_post_next(high, NULL, NULL);
  else
    blood_linux_post_next(frame.host, NULL, NULL);
  frame.armed = false;
}

// A flat draw can bypass prepare(), and an armed pass can fail before draw().
// In both cases the latest frame and the cached device can have different
// owners. Leave unrelated slots and project-scoped CPU data intact.
static uint64_t release_target(uint64_t host, bool is_high) {
  unsigned saved = selected;
  uint64_t released = 0;
  for (selected = 0; selected <= ChildMax; ++selected) {
    if (frame.high == is_high && (is_high || frame.host == host)) {
      cancel_draw();
      clear_group();
      clear_jobs();
      if (frame.pending) wgpuTextureRelease(frame.pending);
      frame.pending = NULL;
      frame.drawn = frame.ready = frame.finished = false;
      frame.host = 0;
      frame.high = false;
    }
    if (gpu.device && gpu.high == is_high && (is_high || gpu.host == host)) {
      reset();
      ++released;
    }
  }
  selected = saved;
  return released;
}

uint64_t bloodshot_canvas_release_window(uint64_t host) {
  return host ? release_target(host, false) : 0;
}
