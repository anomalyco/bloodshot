// Included by the wgpu compositors. Keep effect output linear through
// texture sampling. The blend mode decides whether to clip before opacity.
#pragma once

extern uint64_t bloodshot_layer_last_error(uint8_t *, uint64_t);

static bool upload_filtered(WGPUQueue queue, void *linear, const uint8_t *source,
                            float sigma, const FxInputs *inputs) {
  if (!bs_filter_linear(linear, source, frame.w, frame.h, frame.fx,
                        frame.count, sigma, inputs)) {
    size_t n = bloodshot_layer_last_error((uint8_t *)frame.error,
                                             sizeof frame.error - 1);
    frame.error[n] = 0;
    return n ? false : fail("layer prefilter failed");
  }
  uint64_t bytes = 16ull * frame.w * frame.h;
  if (wgpuBufferGetSize(gpu.filtered) < bytes) {
    WGPUBuffer next = buffer(gpu.device, bytes,
                             WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc |
                             WGPUBufferUsage_CopyDst);
    if (!next) return fail("cannot allocate linear layer");
    wgpuBufferRelease(gpu.filtered);
    gpu.filtered = next;
  }
  wgpuQueueWriteBuffer(queue, gpu.filtered, 0, linear, bytes);
  frame.params.flags |= Filtered;
  if (sigma >= .3f) frame.params.flags |= 8192u; // blurred: use linear reconstruction
  return true;
}
