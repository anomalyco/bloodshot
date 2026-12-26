// C23 GPU-completion benchmark for the real bs_fx_gpu_encode path.
// No readback of image pixels: a 16-byte mapped marker proves each frame's
// final submission completed. AOV maps are uploaded once and cached thereafter.
#define _POSIX_C_SOURCE 200809L
#include "src/linux/compute.h"
#include "src/linux/fx_gpu.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern uint64_t bloodshot_layer_last_error(uint8_t *s, uint64_t n);

typedef struct { float fx[7 * 16]; FxPlan plan; unsigned effects; } Layer;
typedef struct {
  Compute *cg;
  BsFxGpu fg;
  Layer layers[2];
  unsigned layer_count, w, h, taps;
  uint8_t *bgra;
  float *back;
  uint16_t *nrm, *dep, *alp;
  BsAovMaps maps;
  FxInputs inputs;
  WGPUTexture target;
  WGPUBuffer filtered, backdrop, marker_src, marker_dst;
} Bench;
typedef struct {
  Compute *cg;
  atomic_bool done;
  bool ok;
  char error[256];
} Wait;

static const float blur[16] = {1, 9.5f, 0};
static const float invert[16] = {2};
static const float grade[16] = {
  5, 1.25f, 1.f, .85f, -.02f, .01f, .03f, 1.15f,
  .95f, 1.05f, 1.1f, 1.f, .92f, 1.2f, .18f, 1.35f
};
static const float glow[16] = {
  10, .25f, .15f, 1.f, .65f, .35f, .85f, 28.f,
  .45f, 2.4f, 1.2f, 0, 0, 0, 0, 0
};
static const float wrap[16] = {17, .8f, 12.f, 8.f, .25f, 0, 0};
static const float relight[16] = {
  20, 0, 0, .6f, .5f, .62f, 1.2f, .9f,
  .6f, 1.5f, .3f, .35f, .5f, .3f, 2.f / 255.f, 0
};
static const float shadow[16] = {
  23, 2, 0, -.6f, .5f, .55f, 18.f, .7f,
  .5f, .2f, .01f, 2.f / 255.f, 0, 16, 0, 0
};
static const float dof[16] = {
  21, 1, .75f, .06f, 10.f, 1.f, 1.2f, 24,
  .85f, 2.f / 255.f, 0, .5f, 0, 0, 0, 0
};
static const float displace[16] = {
  22, 1, 0, 10.f, -4.f, .08f, .5f, 20.f,
  8, 0, 2.f / 255.f, 0, 0, 0, 0, 0
};

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000. + (double)ts.tv_nsec * 1.e-6;
}
static void die(const char *message) {
  fprintf(stderr, "FX_GPU_BENCH_FAIL: %s\n", message);
  exit(2);
}
static void *alloc(size_t n) {
  void *p = malloc(n);
  if (!p) die("allocation failed");
  return p;
}
static WGPUBuffer buffer(WGPUDevice d, uint64_t size, WGPUBufferUsage usage) {
  WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.size = size;
  bd.usage = usage;
  WGPUBuffer b = wgpuDeviceCreateBuffer(d, &bd);
  if (!b) die("wgpuDeviceCreateBuffer failed");
  return b;
}
static void add_fx(Layer *l, const float *fx) {
  memcpy(l->fx + 16u * l->effects++, fx, 16u * sizeof(float));
}
static void build_mode(Bench *b, const char *mode) {
  memset(b->layers, 0, sizeof b->layers);
  if (!strcmp(mode, "wave1")) {
    b->layer_count = 2;
    // Five real Wave-1 tags. Tag 14 drop_shadow is Wave-2 CPU-only.
    add_fx(&b->layers[0], blur);
    add_fx(&b->layers[0], grade);
    add_fx(&b->layers[1], glow);
    add_fx(&b->layers[1], wrap);
    add_fx(&b->layers[1], invert);
  } else if (!strcmp(mode, "aov4")) {
    b->layer_count = 1;
    add_fx(&b->layers[0], relight);
    add_fx(&b->layers[0], shadow);
    add_fx(&b->layers[0], dof);
    add_fx(&b->layers[0], displace);
  } else {
    b->layer_count = 2;
    add_fx(&b->layers[0], dof);
    add_fx(&b->layers[0], grade);
    add_fx(&b->layers[1], relight);
    add_fx(&b->layers[1], shadow);
    add_fx(&b->layers[1], displace);
    add_fx(&b->layers[1], wrap);
    add_fx(&b->layers[1], glow);
  }
  for (unsigned i = 0; i < b->layer_count; i++) {
    Layer *l = &b->layers[i];
    uint64_t len = 16ull * l->effects;
    const char *error = bs_effects(l->fx, len, &l->plan);
    if (error) die(error);
    if (!bs_fx_gpu_can_run(l->fx, len, &l->plan, 0, false))
      die("mode contains an effect unsupported by the GPU path");
  }
}
static void fill_images(Bench *b, bool aov) {
  size_t n = (size_t)b->w * b->h;
  b->bgra = alloc(n * 4u);
  b->back = alloc(n * 4u * sizeof(float));
  for (size_t i = 0; i < n; i++) {
    unsigned x = (unsigned)(i % b->w), y = (unsigned)(i / b->w);
    b->bgra[4*i+0] = (uint8_t)(40u + (x * 173u + y * 17u) % 180u);
    b->bgra[4*i+1] = (uint8_t)(35u + (x * 29u + y * 137u) % 170u);
    b->bgra[4*i+2] = (uint8_t)(45u + (x * 71u + y * 43u) % 175u);
    b->bgra[4*i+3] = (uint8_t)(180u + (x + y) % 76u);
    b->back[4*i+0] = .08f + .5f * (float)x / (float)b->w;
    b->back[4*i+1] = .12f + .4f * (float)y / (float)b->h;
    b->back[4*i+2] = .25f;
    b->back[4*i+3] = 1.f;
  }
  if (!aov) return;
  const uint32_t aw = 1344, ah = 768;
  size_t an = (size_t)aw * ah;
  b->nrm = alloc(an * 4u * sizeof(uint16_t));
  b->dep = alloc(an * sizeof(uint16_t));
  b->alp = alloc(an * sizeof(uint16_t));
  for (size_t i = 0; i < an; i++) {
    unsigned x = (unsigned)(i % aw), y = (unsigned)(i / aw);
    float u = (float)x / (float)aw, v = (float)y / (float)ah;
    b->nrm[4*i+0] = (uint16_t)(32768 + (int)(u * 12000.f) - 6000);
    b->nrm[4*i+1] = (uint16_t)(32768 + (int)(v * 12000.f) - 6000);
    b->nrm[4*i+2] = 62000;
    b->nrm[4*i+3] = 65535;
    b->dep[i] = (uint16_t)(1u + (x * 37u + y * 19u) % 65534u);
    b->alp[i] = (uint16_t)(((x / 32u + y / 32u) & 1u) ? 65535u : 0u);
  }
  if (bs_set_aov_map(&b->maps, 0, aw, ah, 4, (const uint8_t *)b->nrm, an * 8u) ||
      bs_set_aov_map(&b->maps, 1, aw, ah, 1, (const uint8_t *)b->dep, an * 2u) ||
      bs_set_aov_map(&b->maps, 2, aw, ah, 1, (const uint8_t *)b->alp, an * 2u))
    die("cannot install synthetic AOV maps");
  b->inputs.aov = &b->maps;
}
static void setup(Bench *b, Compute *cg, const char *mode, uint32_t w, uint32_t h,
                  unsigned taps) {
  memset(b, 0, sizeof *b);
  b->cg = cg;
  b->w = w;
  b->h = h;
  b->taps = taps;
  build_mode(b, mode);
  fill_images(b, strcmp(mode, "wave1") != 0);
  size_t bytes = (size_t)w * h * 16u;
  b->filtered = buffer(cg->device, bytes,
    WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
  b->backdrop = buffer(cg->device, bytes,
    WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
  b->marker_src = buffer(cg->device, 16,
    WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
  b->marker_dst = buffer(cg->device, 16,
    WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  wgpuQueueWriteBuffer(cg->queue, b->backdrop, 0, b->back, bytes);
  const uint8_t zero[16] = {0};
  wgpuQueueWriteBuffer(cg->queue, b->marker_src, 0, zero, sizeof zero);
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){w, h, 1};
  td.format = WGPUTextureFormat_BGRA8UnormSrgb;
  td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
  b->target = wgpuDeviceCreateTexture(cg->device, &td);
  if (!b->target) die("wgpuDeviceCreateTexture failed");
  WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  dst.texture = b->target;
  WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  layout.bytesPerRow = w * 4u;
  layout.rowsPerImage = h;
  WGPUExtent3D extent = {w, h, 1};
  wgpuQueueWriteTexture(cg->queue, &dst, b->bgra, (size_t)w * h * 4u,
                        &layout, &extent);
}
static void mapped(WGPUMapAsyncStatus status, WGPUStringView msg, void *ctx, void *) {
  Wait *w = ctx;
  w->ok = status == WGPUMapAsyncStatus_Success;
  if (!w->ok)
    snprintf(w->error, sizeof w->error, "GPU completion map failed: %.*s",
             (int)msg.length, msg.data ? msg.data : "");
  atomic_store_explicit(&w->done, true, memory_order_release);
}
static void gpu_frame(Bench *b, uint64_t *dispatches, uint64_t *uploads) {
  *dispatches = 0;
  *uploads = 0;
  for (unsigned tap = 0; tap < b->taps; tap++) {
    for (unsigned i = 0; i < b->layer_count; i++) {
      // Submit once per layer (matching canvas.c): bs_fx_gpu_encode uploads its
      // uniform ring at offset 0 via wgpuQueueWriteBuffer before submit.
      WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(b->cg->device, NULL);
      if (!enc) die("wgpuDeviceCreateCommandEncoder failed");
      Layer *l = &b->layers[i];
      char error[512] = {0};
      BsFxGpuSpec spec = {
        .device = b->cg->device, .encoder = enc,
        .target = i ? NULL : b->target, .filtered = &b->filtered,
        .backdrop = b->backdrop, .w = b->w, .h = b->h,
        .source_in_filtered = i != 0, .fx = l->fx,
        .fx_len = 16ull * l->effects, .plan = &l->plan, .inputs = &b->inputs,
        .out_dispatches = dispatches, .out_aov_uploads = uploads,
        .err = error, .err_cap = sizeof error
      };
      if (!bs_fx_gpu_encode(&b->fg, &spec)) {
        wgpuCommandEncoderRelease(enc);
        die(error[0] ? error : "bs_fx_gpu_encode rejected a layer");
      }
      if (tap + 1u == b->taps && i + 1u == b->layer_count)
        wgpuCommandEncoderCopyBufferToBuffer(enc, b->marker_src, 0,
                                             b->marker_dst, 0, 16);
      WGPUCommandBuffer commands = wgpuCommandEncoderFinish(enc, NULL);
      wgpuCommandEncoderRelease(enc);
      if (!commands) die("wgpuCommandEncoderFinish failed");
      wgpuQueueSubmit(b->cg->queue, 1, &commands);
      wgpuCommandBufferRelease(commands);
    }
  }
  Wait wait = {.cg = b->cg, .ok = false};
  atomic_init(&wait.done, false);
  WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  cb.mode = b->cg->instance ? WGPUCallbackMode_AllowProcessEvents
                            : WGPUCallbackMode_AllowSpontaneous;
  cb.callback = mapped;
  cb.userdata1 = &wait;
  wgpuBufferMapAsync(b->marker_dst, WGPUMapMode_Read, 0, 16, cb);
  while (!atomic_load_explicit(&wait.done, memory_order_acquire)) {
    wgpuDevicePoll(b->cg->device, true, NULL);
    if (b->cg->instance) wgpuInstanceProcessEvents(b->cg->instance);
  }
  wgpuBufferUnmap(b->marker_dst);
  if (!wait.ok) die(wait.error[0] ? wait.error : "GPU completion failed");
}
static int compare_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double cpu_benchmark(Bench *b) {
  size_t n = (size_t)b->w * b->h * 4u;
  float *out = alloc(n * sizeof(float));
  double begin = now_ms();
  for (unsigned frame = 0; frame < 2; frame++) {
    for (unsigned tap = 0; tap < b->taps; tap++) {
      for (unsigned i = 0; i < b->layer_count; i++) {
        Layer *l = &b->layers[i];
        FxInputs in = b->inputs;
        in.backdrop = b->back;
        if (!bs_filter_linear(out, i ? NULL : b->bgra, b->w, b->h,
                              l->fx, 16ull * l->effects, 0, &in)) {
          uint8_t error[256] = {0};
          bloodshot_layer_last_error(error, sizeof error);
          free(out);
          die(error[0] ? (const char *)error : "CPU layer.c benchmark failed");
        }
      }
    }
  }
  double elapsed = (now_ms() - begin) / 2.;
  free(out);
  return elapsed;
}
static void json_text(const char *s) {
  putchar('"');
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\') printf("\\%c", c);
    else if (c < 32) printf("\\u%04x", c);
    else putchar(c);
  }
  putchar('"');
}
static void release_bench(Bench *b) {
  bs_fx_gpu_release(&b->fg);
  if (b->target) wgpuTextureRelease(b->target);
  if (b->marker_dst) wgpuBufferRelease(b->marker_dst);
  if (b->marker_src) wgpuBufferRelease(b->marker_src);
  if (b->backdrop) wgpuBufferRelease(b->backdrop);
  if (b->filtered) wgpuBufferRelease(b->filtered);
  bs_clear_aov_maps(&b->maps);
  free(b->alp); free(b->dep); free(b->nrm);
  free(b->back); free(b->bgra);
}
static void run_mode(Compute *cg, const char *mode, uint32_t w, uint32_t h,
                     unsigned taps, unsigned frames, unsigned warmup,
                     bool compare_cpu, bool json) {
  Bench b;
  setup(&b, cg, mode, w, h, taps);
  uint64_t disp = 0, uploads = 0, total_uploads = 0, total_disp = 0;
  for (unsigned i = 0; i < warmup; i++) {
    gpu_frame(&b, &disp, &uploads);
    total_uploads += uploads;
  }
  double *samples = alloc(frames * sizeof *samples);
  for (unsigned i = 0; i < frames; i++) {
    double begin = now_ms();
    gpu_frame(&b, &disp, &uploads);
    samples[i] = now_ms() - begin;
    total_uploads += uploads;
    total_disp += disp;
  }
  qsort(samples, frames, sizeof *samples, compare_double);
  double p50 = samples[(frames - 1u) * 50u / 100u];
  double p90 = samples[(frames - 1u) * 90u / 100u];
  double p99 = samples[(frames - 1u) * 99u / 100u];
  double cpu = compare_cpu ? cpu_benchmark(&b) : 0.;
  if (json) {
    printf("{\"mode\":\"%s\",\"adapter\":", mode);
    json_text(cg->adapter);
    printf(",\"software\":%d,\"w\":%u,\"h\":%u,\"taps\":%u,"
           "\"frames\":%u,\"p50_ms\":%.6f,\"p90_ms\":%.6f,"
           "\"p99_ms\":%.6f,\"min_ms\":%.6f,\"fps\":%.6f,"
           "\"dispatches_per_frame\":%.3f,\"aov_uploads_total\":%llu",
           cg->software ? 1 : 0, w, h, taps, frames, p50, p90, p99,
           samples[0], 1000. / p50, (double)total_disp / frames,
           (unsigned long long)total_uploads);
    if (compare_cpu) printf(",\"cpu_ms_per_frame\":%.6f,\"speedup\":%.6f", cpu, cpu / p50);
    puts("}");
  } else {
    printf("mode=%s adapter=\"%s\" software=%d w=%u h=%u taps=%u frames=%u "
           "p50_ms=%.6f p90_ms=%.6f p99_ms=%.6f min_ms=%.6f fps=%.6f "
           "dispatches_per_frame=%.3f aov_uploads_total=%llu",
           mode, cg->adapter, cg->software ? 1 : 0, w, h, taps, frames,
           p50, p90, p99, samples[0], 1000. / p50,
           (double)total_disp / frames, (unsigned long long)total_uploads);
    if (compare_cpu) printf(" cpu_ms_per_frame=%.6f speedup=%.6f", cpu, cpu / p50);
    putchar('\n');
  }
  free(samples);
  release_bench(&b);
}
static unsigned number(const char *s, bool zero_ok) {
  char *end = NULL;
  unsigned long n = strtoul(s, &end, 10);
  if (!end || *end || n > 10000u || (!zero_ok && !n)) die("invalid numeric option");
  return (unsigned)n;
}
int main(int argc, char **argv) {
  uint32_t w = 1920, h = 1080;
  unsigned frames = 60, warmup = 5, taps = 8;
  const char *mode = "all";
  bool compare_cpu = false, json = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--json")) json = true;
    else if (!strcmp(argv[i], "--compare-cpu")) compare_cpu = true;
    else if (!strcmp(argv[i], "--size") && i + 1 < argc) {
      char tail;
      if (sscanf(argv[++i], "%ux%u%c", &w, &h, &tail) != 2 || !w || !h ||
          (uint64_t)w * h > 8388608ull) die("invalid --size");
    } else if (!strcmp(argv[i], "--frames") && i + 1 < argc)
      frames = number(argv[++i], false);
    else if (!strcmp(argv[i], "--warmup") && i + 1 < argc)
      warmup = number(argv[++i], true);
    else if (!strcmp(argv[i], "--taps") && i + 1 < argc)
      taps = number(argv[++i], false);
    else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
    else die("unknown or incomplete option");
  }
  if (strcmp(mode, "wave1") && strcmp(mode, "aov4") &&
      strcmp(mode, "mixed") && strcmp(mode, "all")) die("invalid --mode");
  Compute *cg = bs_compute();
  if (!cg || !cg->device) {
    fprintf(stderr, "FX_GPU_BENCH_FAIL: bs_compute: %s\n", cg ? cg->error : "null");
    return 2;
  }
  if (!strcmp(mode, "all")) {
    run_mode(cg, "wave1", w, h, taps, frames, warmup, compare_cpu, json);
    run_mode(cg, "aov4", w, h, taps, frames, warmup, compare_cpu, json);
    run_mode(cg, "mixed", w, h, taps, frames, warmup, compare_cpu, json);
  } else run_mode(cg, mode, w, h, taps, frames, warmup, compare_cpu, json);
  return 0;
}
