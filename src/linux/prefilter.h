// Included by canvas.c. The filter chain can read the UI foreground, a
// previously submitted floating-point backdrop or both. Always bring back
// the result in linear light; gate a spatial adjustment *after* filtering.
#include "filter_upload.h"
extern uint64_t bloodshot_shader_last_error(uint8_t *, uint64_t);

uint64_t bloodshot_canvas_luts(const float *words, uint64_t n) {
  if (frame.armed || frame.pending) return fail("cannot rebind LUTs during a draw");
  const char *error = bs_install_luts(&frame.cubes, words, n);
  return error ? fail(error) : 1;
}
uint64_t bloodshot_canvas_surfaces(const float *words, uint64_t n) {
  if (frame.armed || frame.pending) return fail("cannot rebind surfaces during a draw");
  const char *error = bs_install_grids(&frame.grids, words, n);
  return error ? fail(error) : 1;
}
static bool set_effects(const float *words, uint64_t n, const float *pose) {
  const char *e = bs_effects(words, n, &frame.plan);
  if (e) return fail(e);
  if (frame.plan.backdrop && !pose) return fail("light_wrap requires a painter layer");
  for (unsigned i=0;i<frame.plan.count;++i) {
    if (words[16*i]!=18) continue;
    e=bs_bind_patch(&frame.grids,words+16*i,NULL);
    if (e) return fail(e);
  }
  if (pose) memcpy(frame.inputs.forward, pose, sizeof frame.inputs.forward);
  if (n) memcpy(frame.fx, words, n*sizeof(float));
  frame.count = n;
  return true;
}
uint64_t bloodshot_canvas_arm_adjustment(
    float strength, int32_t route, const float *clear, uint64_t clear_len,
    const float *effects, uint64_t effects_len, uint32_t is_final) {
  if (!frame.drawn || !end_group(false)) return 0;
  if (!(strength > 0 && strength <= 1) || route < 0 || !route_valid(route) ||
      !clear || clear_len != 4 || !effects_len)
    return fail("invalid canvas adjustment");
  for (int i = 0; i < 4; ++i)
    if (!isfinite(clear[i])) return fail("nonfinite adjustment clear color");
  if (!set_effects(effects, effects_len, NULL)) return 0;
  frame.drawn = false;
  memcpy(frame.params.clear, clear, sizeof frame.params.clear);
  float *p = frame.params.layer;
  memset(p, 0, sizeof frame.params.layer);
  p[7] = strength;
  p[15] = route;
  if (!coverage(route, &p[7])) return 0;
  frame.params.flags = (frame.params.flags & TapFlags) | Adjustment | 8u | (is_final ? 16u : 0u);
#ifdef _WIN32
  return arm() ? 1 : (frame.error[0] ? 0 : fail("cannot arm Windows adjustment"));
#else
  return arm() ? 1 : fail("cannot arm Linux adjustment");
#endif
}
static bool read_backdrop(WGPUQueue q, void *result, size_t n) {
  if (frame.params.flags & StartGroup) {
    memset(result, 0, n);
    return true;
  }
  if (!gpu.staging)
    gpu.staging = buffer(gpu.device, n, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  if (!gpu.staging) return fail("cannot stage Linux adjustment");
  WGPUBuffer from = (frame.params.flags & InGroup) ? gpu.routes.isolated : gpu.canvas;
#ifdef _WIN32
  Compute loan = {.instance=win.instance, .device=gpu.device, .queue=q};
#else
  Compute loan = {.device=gpu.device, .queue=q};
#endif
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(gpu.device, NULL);
  if (!enc) return fail("cannot submit adjustment readback");
  bool ok = bs_read(&loan, enc, (Storage){from,n}, (Storage){gpu.staging,n}, result, n);
  wgpuCommandEncoderRelease(enc);
  return ok || fail(loan.error[0] ? loan.error : "adjustment readback failed");
}
#ifndef _WIN32
static uint64_t pixels(uint8_t *out, uint64_t n) {
  return frame.high ? ui_gpu_read_pixels(high, out, n)
                    : blood_linux_read_pixels(frame.host, out, n);
}
#endif
static bool read_ink(uint8_t *data, size_t size) {
  size_t got = pixels(data, size);
#ifdef _WIN32
  if (got != size) return frame.error[0] ? false : fail("cannot read back layer for Windows prefilter");
#else
  if (got != size) return fail("cannot read back layer for Linux prefilter");
#endif
  const float *plate = frame.film.active ? (const float *)frame.film.sample.px : NULL;
  if (!frame.stamps || bs_stamps(data, size, frame.w, frame.h, frame.scale,
                                 frame.rects, 16*frame.stamps, frame.stamps, plate))
    return true;
  size_t n = bloodshot_shader_last_error((uint8_t *)frame.error, sizeof frame.error-1);
  frame.error[n] = 0;
  return n ? false : fail("Linux stamp rendering failed");
}
static _Thread_local struct {
  void *ink, *linear, *back;
  size_t ink_cap, linear_cap, back_cap;
} prefilter_scratch;
static void *prefilter_buf(void **buf, size_t *cap, size_t need) {
  if (!need) return NULL;
  if (need <= *cap) return *buf;
  free(*buf);
  *buf = NULL;
  *cap = 0;
  void *next = malloc(need);
  if (!next) return NULL;
  *buf = next;
  *cap = need;
  return next;
}
static void prefilter_release(void) {
  free(prefilter_scratch.back);
  free(prefilter_scratch.linear);
  free(prefilter_scratch.ink);
  memset(&prefilter_scratch, 0, sizeof prefilter_scratch);
}
static bool prefilter(WGPUTexture texture, WGPUQueue q) {
  if (!frame.w || !frame.h || (size_t)frame.w > SIZE_MAX / 16u / frame.h)
    return fail("cannot allocate Linux prefilter planes");
  size_t size = (size_t)frame.w * frame.h * 4u;
  bool adjust = frame.params.flags & Adjustment;
  // If the puppet still needs a filtered source, its output is the input
  // to a separate defocus pass. Otherwise fold the blur into this stack.
  float sigma = geometry.indices ? 0 : frame.params.layer[8];
  bool filter = frame.count || sigma;
  if (adjust && !filter) return fail("adjustment layer requires an effect");
  bool need_back = frame.plan.backdrop && frame.count;
  uint8_t *ink = adjust ? NULL : prefilter_buf(&prefilter_scratch.ink, &prefilter_scratch.ink_cap, size);
  void *linear = filter ? prefilter_buf(&prefilter_scratch.linear, &prefilter_scratch.linear_cap, size*4) : NULL;
  void *back = need_back ? prefilter_buf(&prefilter_scratch.back, &prefilter_scratch.back_cap, size*4) : NULL;
  if ((!adjust && !ink) || (filter && !linear) || (need_back && !back))
    return fail("cannot allocate Linux prefilter planes");
  if (ink && !read_ink(ink, size)) return false;
  if ((adjust || back) && !read_backdrop(q, adjust ? linear : back, size*4)) return false;
  if (filter) {
    FxInputs inputs = frame.inputs;
    inputs.backdrop = back;
    inputs.cubes = &frame.cubes;
    inputs.grids = &frame.grids;
    if (!upload_filtered(q, linear, ink, sigma, &inputs)) return false;
  } else {
    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    dst.texture = texture;
    WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
    layout.bytesPerRow = frame.w*4;
    layout.rowsPerImage = frame.h;
    WGPUExtent3D extent = {frame.w, frame.h, 1};
    wgpuQueueWriteTexture(q, &dst, ink, size, &layout, &extent);
  }
  frame.stamps = frame.count = 0;
  if (sigma) frame.params.layer[8] = 0;
  return true;
}
#ifndef _WIN32
void bloodshot_canvas_ui_done(void) {
  while (frame.pending) {
    WGPUTexture texture = frame.pending;
    frame.pending = NULL;
    WGPUQueue q = wgpuDeviceGetQueue(gpu.device);
    bool ok = prefilter(texture, q);
    wgpuQueueRelease(q);
    if (ok) ok = dispatch(texture);
    wgpuTextureRelease(texture);
    if (!ok) break;
  }
}
#endif
