// Included by canvas.c. The filter chain can read the UI foreground, a
// previously submitted floating-point backdrop or both. Always bring back
// the result in linear light; gate a spatial adjustment *after* filtering.
#include "filter_upload.h"
extern uint64_t bloodshot_shader_last_error(uint8_t *, uint64_t);

static atomic_flag fx_stats_once = ATOMIC_FLAG_INIT;
static void fx_stat_add(_Atomic uint64_t *counter, uint64_t amount) {
  atomic_fetch_add_explicit(counter, amount, memory_order_relaxed);
}
static uint64_t fx_stat_get(const _Atomic uint64_t *counter) {
  return atomic_load_explicit(counter, memory_order_relaxed);
}
static void fx_stats_print(void) {
  fprintf(stderr,
          "fx_stats: gpu_layers=%llu cpu_layers=%llu read_ink=%llu read_backdrop=%llu dispatches=%llu aov_uploads=%llu\n",
          (unsigned long long)fx_stat_get(&fx_gpu_layers),
          (unsigned long long)fx_stat_get(&fx_cpu_layers),
          (unsigned long long)fx_stat_get(&fx_read_ink_calls),
          (unsigned long long)fx_stat_get(&fx_read_backdrop_calls),
          (unsigned long long)fx_stat_get(&fx_gpu_dispatches),
          (unsigned long long)fx_stat_get(&fx_aov_uploads));
}
static void fx_stats_arm(void) {
  const char *enabled = getenv("BLOODSHOT_FX_STATS");
  if (!enabled || !strcmp(enabled, "0") ||
      atomic_flag_test_and_set_explicit(&fx_stats_once, memory_order_relaxed)) return;
  (void)atexit(fx_stats_print);
}
uint64_t bloodshot_canvas_aov_map(uint32_t slot, uint32_t width, uint32_t height,
                                  uint32_t channels, const uint8_t *pixels, uint64_t len) {
  if (frame.armed || frame.pending) return fail("cannot rebind AOV maps during a draw");
  const char *error = bs_set_aov_map(&frame.aov, slot, width, height, channels, pixels, len);
  return error ? fail(error) : 1;
}
uint64_t bloodshot_canvas_fx_stats(uint32_t reset, uint64_t *out, uint64_t cap) {
  fx_stats_arm();
  if ((cap && !out) || (cap && cap < 6)) return 0;
  _Atomic uint64_t *counters[] = {
      &fx_gpu_layers, &fx_cpu_layers, &fx_read_ink_calls,
      &fx_read_backdrop_calls, &fx_gpu_dispatches, &fx_aov_uploads};
  if (cap >= 6)
    for (unsigned i = 0; i < 6; ++i) out[i] = fx_stat_get(counters[i]);
  if (reset)
    for (unsigned i = 0; i < 6; ++i)
      atomic_store_explicit(counters[i], 0, memory_order_relaxed);
  return 1;
}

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
    float tag = words[16*i];
    if (tag == 18) e = bs_bind_patch(&frame.grids, words + 16*i, NULL);
    else if (tag >= 20 && tag <= 23)
      e = bs_validate_aov_effect(&frame.aov, words + 16*i);
    else continue;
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
  return arm() ? 1 : fail("cannot arm Linux adjustment");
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
  Compute loan = {.device=gpu.device, .queue=q};
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(gpu.device, NULL);
  if (!enc) return fail("cannot submit adjustment readback");
  fx_stat_add(&fx_read_backdrop_calls, 1);
  bool ok = bs_read(&loan, enc, (Storage){from,n}, (Storage){gpu.staging,n}, result, n);
  wgpuCommandEncoderRelease(enc);
  return ok || fail(loan.error[0] ? loan.error : "adjustment readback failed");
}
static bool read_ink(uint8_t *data, size_t size) {
  fx_stat_add(&fx_read_ink_calls, 1);
  size_t got = frame.high ? ui_gpu_read_pixels(high, data, size)
                          : blood_linux_read_pixels(frame.host, data, size);
  if (got != size) return fail("cannot read back layer for Linux prefilter");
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
  if (filter) fx_stat_add(&fx_cpu_layers, 1);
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
    inputs.aov = &frame.aov;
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
