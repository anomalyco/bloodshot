// 0-GPU (Lavapipe) C23 parity harness: bs_fx_gpu_encode (WGSL) vs bs_filter_linear (CPU).
// Covers all 8 Wave-1 tags (1,2,5,9,10,11,16,17) + all 4 2.5D AOV tags (20..23),
// BGRA8UnormSrgb load_ink, adjustment backdrop copy/clear, chained stack, fault injection,
// error rejects, deterministic replay, BLOODSHOT_FX_GPU=0, AOV cache reuse, alpha_deadzone_2_255
// alpha deadzone, and optional --real-aov <in_dir> <out_dir> visual PNG export.
#define _GNU_SOURCE
#include "src/linux/compute.h"
#include "src/linux/effects.h"
#include "src/linux/fx_gpu.h"
#include "src/linux/image.h"
#include <assert.h>
#include <math.h>
#include <png.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern uint64_t bloodshot_gpu_fail_next_encoders(uint32_t n);
extern uint64_t bloodshot_layer_last_error(uint8_t *s, uint64_t n);

static float srgb_to_lin(float t) {
  return t <= 0.04045f ? t / 12.92f : powf((t + 0.055f) / 1.055f, 2.4f);
}
static uint8_t lin_to_srgb8(float v) {
  float c = v < 0.f ? 0.f : v > 1.f ? 1.f : v;
  float e = c < 0.0031308f ? 12.92f * c : 1.055f * powf(c, 1.f / 2.4f) - 0.055f;
  if (e < 0.f) e = 0.f;
  if (e > 1.f) e = 1.f;
  return (uint8_t)(e * 255.f + 0.5f);
}
static uint8_t lin_to_u8(float v) {
  float c = v < 0.f ? 0.f : v > 1.f ? 1.f : v;
  return (uint8_t)(c * 255.f + 0.5f);
}

static void write_rgba8_png(const char *path, uint32_t w, uint32_t h, const uint8_t *rgba) {
  FILE *f = fopen(path, "wb");
  assert(f);
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  png_infop info = png_create_info_struct(png);
  assert(png && info && !setjmp(png_jmpbuf(png)));
  png_init_io(png, f);
  png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  png_bytep *rows = malloc((size_t)h * sizeof(png_bytep));
  assert(rows);
  for (uint32_t y = 0; y < h; y++)
    rows[y] = (png_bytep)(uintptr_t)(rgba + (size_t)y * w * 4u);
  png_write_image(png, rows);
  png_write_end(png, NULL);
  free(rows);
  png_destroy_write_struct(&png, &info);
  fclose(f);
}

static WGPUBuffer make_buf(WGPUDevice d, uint64_t size, WGPUBufferUsage usage) {
  WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.size = size;
  bd.usage = usage;
  return wgpuDeviceCreateBuffer(d, &bd);
}

typedef struct {
  double psnr_srgb, mae_srgb, max_lin;
  int max_u8;
  uint64_t dispatches, aov_uploads;
} Metrics;

static Metrics compare_planes(const float *cpu, const float *gpu, uint32_t w, uint32_t h) {
  size_t n = (size_t)w * h;
  double sse = 0.0, sae = 0.0, max_lin = 0.0;
  int max_u8 = 0;
  for (size_t i = 0; i < n; i++) {
    for (int c = 0; c < 4; c++) {
      float a = cpu[4 * i + c], b = gpu[4 * i + c];
      if (!isfinite(a) || !isfinite(b)) {
        fprintf(stderr, "NON-FINITE at px=%zu ch=%d cpu=%g gpu=%g\n", i, c, a, b);
        exit(10);
      }
      double dl = fabs((double)a - (double)b);
      if (dl > max_lin) max_lin = dl;
      int ua = c < 3 ? lin_to_srgb8(a) : lin_to_u8(a);
      int ub = c < 3 ? lin_to_srgb8(b) : lin_to_u8(b);
      int du = abs(ua - ub);
      if (du > max_u8) max_u8 = du;
      sae += du;
      sse += (double)du * (double)du;
    }
  }
  double mse = sse / (double)(n * 4u);
  double psnr = mse <= 0.0 ? 99.99 : 10.0 * log10((255.0 * 255.0) / mse);
  return (Metrics){psnr, sae / (double)(n * 4u), max_lin, max_u8, 0, 0};
}

static bool run_gpu_once(Compute *cg, BsFxGpu *fg, uint32_t w, uint32_t h,
                         const uint8_t *bgra, const float *lin_in, const float *back_in,
                         bool adjust, bool back_zero,
                         const float *fx, uint64_t fx_len, float sigma,
                         const FxInputs *inputs, float *out_lin,
                         uint64_t *out_disp, uint64_t *out_up, char *err, size_t err_cap) {
  size_t bytes = (size_t)w * h * 16u;
  WGPUBuffer filtered = make_buf(cg->device, lin_in ? bytes : 16u,
                                 WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
  WGPUBuffer staging = make_buf(cg->device, bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  WGPUBuffer back_buf = NULL;
  WGPUTexture tex = NULL;
  assert(filtered && staging);
  if (lin_in) wgpuQueueWriteBuffer(cg->queue, filtered, 0, lin_in, bytes);
  if (back_in) {
    back_buf = make_buf(cg->device, bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
    assert(back_buf);
    wgpuQueueWriteBuffer(cg->queue, back_buf, 0, back_in, bytes);
  }
  if (bgra) {
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.size = (WGPUExtent3D){w, h, 1};
    td.format = WGPUTextureFormat_BGRA8UnormSrgb;
    td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
    tex = wgpuDeviceCreateTexture(cg->device, &td);
    assert(tex);
    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    dst.texture = tex;
    WGPUTexelCopyBufferLayout lay = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
    lay.bytesPerRow = w * 4u;
    lay.rowsPerImage = h;
    WGPUExtent3D ext = {w, h, 1};
    wgpuQueueWriteBuffer(cg->queue, filtered, 0, (const uint8_t[16]){0}, 16);
    wgpuQueueWriteTexture(cg->queue, &dst, bgra, (size_t)w * h * 4u, &lay, &ext);
  }
  FxPlan plan = {0};
  if (fx_len) {
    const char *pe = bs_effects(fx, fx_len, &plan);
    if (pe) { snprintf(err, err_cap, "%s", pe); goto fail; }
  }
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(cg->device, NULL);
  assert(enc);
  BsFxGpuSpec spec = {
    .device = cg->device, .encoder = enc, .target = tex, .filtered = &filtered,
    .backdrop = back_buf, .w = w, .h = h, .adjust = adjust, .backdrop_zero = back_zero,
    .source_in_filtered = (lin_in != NULL),
    .fx = fx, .fx_len = fx_len, .plan = fx_len ? &plan : NULL, .sigma = sigma,
    .inputs = inputs, .out_dispatches = out_disp, .out_aov_uploads = out_up,
    .err = err, .err_cap = err_cap,
  };
  bool ok = bs_fx_gpu_encode(fg, &spec);
  if (!ok) {
    wgpuCommandEncoderRelease(enc);
    goto fail;
  }
  ok = bs_read(cg, enc, (Storage){filtered, bytes}, (Storage){staging, bytes}, out_lin, bytes);
  wgpuCommandEncoderRelease(enc);
  if (!ok) snprintf(err, err_cap, "readback failed: %s", cg->error);
  if (tex) wgpuTextureRelease(tex);
  if (back_buf) wgpuBufferRelease(back_buf);
  wgpuBufferRelease(staging);
  wgpuBufferRelease(filtered);
  return ok;
fail:
  if (tex) wgpuTextureRelease(tex);
  if (back_buf) wgpuBufferRelease(back_buf);
  wgpuBufferRelease(staging);
  wgpuBufferRelease(filtered);
  return false;
}

static int g_fails = 0, g_cases = 0;

static Metrics check_case(const char *name, Compute *cg, BsFxGpu *fg,
                          uint32_t w, uint32_t h, const uint8_t *bgra,
                          const float *back_in, bool adjust, bool back_zero,
                          const float *fx, uint64_t fx_len, float sigma,
                          const FxInputs *inputs, int max_u8_tol, double min_psnr,
                          bool check_replay) {
  g_cases++;
  size_t n = (size_t)w * h * 4u;
  float *cpu = calloc(n, sizeof(float));
  float *gpu = calloc(n, sizeof(float));
  float *gpu2 = check_replay ? calloc(n, sizeof(float)) : NULL;
  assert(cpu && gpu);
  FxInputs ci = inputs ? *inputs : (FxInputs){0};
  float *zero_back = NULL;
  if (back_zero) {
    zero_back = calloc(n, sizeof(float));
    ci.backdrop = zero_back;
  } else {
    ci.backdrop = back_in;
  }
  if (adjust) {
    if (!back_zero && back_in) memcpy(cpu, back_in, n * sizeof(float));
  }
  bool cok = bs_filter_linear(cpu, adjust ? NULL : bgra, w, h, fx, fx_len, sigma, &ci);
  if (!cok) {
    uint8_t ce[256] = {0};
    bloodshot_layer_last_error(ce, sizeof ce);
    fprintf(stderr, "FAIL [%s] CPU error: %s\n", name, (char *)ce);
    g_fails++;
    goto done;
  }
  char err[512] = {0};
  uint64_t disp = 0, up = 0;
  bool gok = run_gpu_once(cg, fg, w, h, adjust ? NULL : bgra, NULL, back_in,
                          adjust, back_zero, fx, fx_len, sigma, inputs, gpu,
                          &disp, &up, err, sizeof err);
  if (!gok) {
    fprintf(stderr, "FAIL [%s] GPU error: %s\n", name, err);
    g_fails++;
    goto done;
  }
  if (check_replay) {
    uint64_t d2 = 0, u2 = 0;
    assert(run_gpu_once(cg, fg, w, h, adjust ? NULL : bgra, NULL, back_in,
                        adjust, back_zero, fx, fx_len, sigma, inputs, gpu2,
                        &d2, &u2, err, sizeof err));
    if (memcmp(gpu, gpu2, n * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [%s] non-deterministic GPU replay!\n", name);
      g_fails++;
    }
  }
  Metrics m = compare_planes(cpu, gpu, w, h);
  m.dispatches = disp;
  m.aov_uploads = up;
  bool pass = m.max_u8 <= max_u8_tol && m.psnr_srgb >= min_psnr;
  if (!pass) g_fails++;
  printf("%s %-28s %3ux%-3u psnr=%6.2f dB mae=%.4f/255 max=%d/255 max_lin=%.2e disp=%llu up=%llu\n",
         pass ? "PASS" : "FAIL", name, w, h, m.psnr_srgb, m.mae_srgb, m.max_u8,
         m.max_lin, (unsigned long long)disp, (unsigned long long)up);
  free(zero_back); free(gpu2); free(gpu); free(cpu);
  return m;
done:
  free(zero_back); free(gpu2); free(gpu); free(cpu);
  return (Metrics){0};
}

static void fill_synth(uint32_t w, uint32_t h, uint8_t *bgra, float *back,
                       uint16_t *nrm, uint16_t *dep, uint16_t *alp) {
  for (uint32_t y = 0; y < h; y++) {
    for (uint32_t x = 0; x < w; x++) {
      size_t i = (size_t)y * w + x;
      float u = ((float)x + 0.5f) / (float)w;
      float v = ((float)y + 0.5f) / (float)h;
      float dx = (u - 0.5f) * 2.4f, dy = (0.5f - v) * 2.4f;
      float r2 = dx * dx + dy * dy;
      float a = r2 < 0.55f ? 1.0f : r2 < 0.75f ? (0.75f - r2) / 0.20f : 0.0f;
      // Inject low-level (<= 2/255) background alpha dust in outer region!
      uint8_t au8 = (uint8_t)(a * 255.f + 0.5f);
      if (r2 >= 0.85f && ((x + y) & 3u) == 0u) au8 = (x & 1u) ? 1u : 2u;
      float af = (float)au8 / 255.f;
      float sr = (0.25f + 0.65f * u) * af;
      float sg = (0.20f + 0.60f * (1.f - v)) * af;
      float sb = (0.30f + 0.50f * (0.5f + 0.5f * sinf(u * 19.f + v * 11.f))) * af;
      // Premultiplied linear -> sRGB8 BGRA (matches UI target convention).
      bgra[4*i+0] = lin_to_srgb8(sb);
      bgra[4*i+1] = lin_to_srgb8(sg);
      bgra[4*i+2] = lin_to_srgb8(sr);
      bgra[4*i+3] = au8;

      back[4*i+0] = 0.08f + 0.7f * (1.f - u);
      back[4*i+1] = 0.12f + 0.5f * v;
      back[4*i+2] = 0.25f + 0.6f * u;
      back[4*i+3] = (x < 4) ? 0.5f : 1.0f;

      // Hemisphere normal (+Y up, +Z toward camera) + rippled plane outside.
      float nx, ny, nz;
      if (r2 < 0.75f) {
        nx = dx; ny = dy; nz = sqrtf(fmaxf(0.01f, 1.f - dx*dx - dy*dy));
      } else {
        nx = 0.2f * sinf(u * 25.f); ny = 0.2f * cosf(v * 25.f); nz = 1.f;
      }
      float nl = sqrtf(nx*nx + ny*ny + nz*nz);
      nx /= nl; ny /= nl; nz /= nl;
      nrm[4*i+0] = (uint16_t)lrintf((nx * 0.5f + 0.5f) * 65535.f);
      nrm[4*i+1] = (uint16_t)lrintf((ny * 0.5f + 0.5f) * 65535.f);
      nrm[4*i+2] = (uint16_t)lrintf((nz * 0.5f + 0.5f) * 65535.f);
      nrm[4*i+3] = 65535u;

      // Depth: higher_is_nearer, u16==0 sentinel in a small corner patch.
      if (x < 6 && y < 6) {
        dep[i] = 0u;
      } else {
        float d = r2 < 0.75f ? 0.65f + 0.35f * nz : 0.10f + 0.35f * v;
        dep[i] = (uint16_t)(1u + (uint32_t)lrintf(fminf(1.f, fmaxf(0.f, d)) * 65534.f));
      }
      // 16-bit alpha with low-level (<= 2/255) background alpha dust (0..514 u16) outside.
      if (r2 >= 0.85f) alp[i] = (uint16_t)((x * 131u + y * 57u) % 515u);
      else alp[i] = (uint16_t)lrintf(a * 65535.f);
    }
  }
}

static void save_lin_over(const char *path, uint32_t w, uint32_t h,
                          const float *fg, const float *bg) {
  uint8_t *rgba = malloc((size_t)w * h * 4u);
  assert(rgba);
  for (size_t i = 0; i < (size_t)w * h; i++) {
    float a = fminf(1.f, fmaxf(0.f, fg[4*i+3]));
    float br = bg ? bg[4*i+0] : 0.02f, bgg = bg ? bg[4*i+1] : 0.02f, bb = bg ? bg[4*i+2] : 0.025f;
    rgba[4*i+0] = lin_to_srgb8(fg[4*i+0] + br * (1.f - a));
    rgba[4*i+1] = lin_to_srgb8(fg[4*i+1] + bgg * (1.f - a));
    rgba[4*i+2] = lin_to_srgb8(fg[4*i+2] + bb * (1.f - a));
    rgba[4*i+3] = 255u;
  }
  write_rgba8_png(path, w, h, rgba);
  free(rgba);
}

static float *png16_to_premult_lin(const BsPng16 *im) {
  size_t n = (size_t)im->width * im->height;
  float *out = malloc(n * 4u * sizeof(float));
  assert(out && im->channels == 4);
  for (size_t i = 0; i < n; i++) {
    float r = srgb_to_lin((float)im->pixels[4*i+0] / 65535.f);
    float g = srgb_to_lin((float)im->pixels[4*i+1] / 65535.f);
    float b = srgb_to_lin((float)im->pixels[4*i+2] / 65535.f);
    float a = (float)im->pixels[4*i+3] / 65535.f;
    out[4*i+0] = r * a; out[4*i+1] = g * a; out[4*i+2] = b * a; out[4*i+3] = a;
  }
  return out;
}

static int run_real_aov(Compute *cg, BsFxGpu *fg, const char *in_dir, const char *out_dir) {
  char p[1024], err[512];
  BsPng16 rgb = {0}, nrm = {0}, dep = {0}, fgi = {0}, alp = {0}, cp = {0};
  snprintf(p, sizeof p, "%s/rgb.png", in_dir);
  assert(bs_png_load_u16_file(p, 4, &rgb, err, sizeof err));
  snprintf(p, sizeof p, "%s/normals.png", in_dir);
  assert(bs_png_load_u16_file(p, 4, &nrm, err, sizeof err));
  snprintf(p, sizeof p, "%s/depth.png", in_dir);
  assert(bs_png_load_u16_file(p, 1, &dep, err, sizeof err));
  snprintf(p, sizeof p, "%s/foreground.png", in_dir);
  bool has_fg = bs_png_load_u16_file(p, 4, &fgi, err, sizeof err);
  snprintf(p, sizeof p, "%s/alpha.png", in_dir);
  bool has_alp = bs_png_load_u16_file(p, 1, &alp, err, sizeof err);
  snprintf(p, sizeof p, "%s/clean_plate.png", in_dir);
  bool has_cp = bs_png_load_u16_file(p, 4, &cp, err, sizeof err);

  uint32_t w = rgb.width, h = rgb.height;
  size_t n = (size_t)w * h * 4u;
  BsAovMaps maps = {0};
  assert(!bs_set_aov_map(&maps, 0, nrm.width, nrm.height, 4, (const uint8_t *)nrm.pixels, (uint64_t)nrm.width*nrm.height*8u));
  assert(!bs_set_aov_map(&maps, 1, dep.width, dep.height, 1, (const uint8_t *)dep.pixels, (uint64_t)dep.width*dep.height*2u));
  if (has_alp)
    assert(!bs_set_aov_map(&maps, 2, alp.width, alp.height, 1, (const uint8_t *)alp.pixels, (uint64_t)alp.width*alp.height*2u));
  FxInputs inp = {.aov = &maps};

  float *rgb_lin = png16_to_premult_lin(&rgb);
  float *cpu = malloc(n * sizeof(float)), *gpu = malloc(n * sizeof(float));
  assert(cpu && gpu);
  const float dz = 2.f / 255.f;
  struct { const char *name; float fx[16]; } jobs[] = {
    {"relight_warm_left", {20, 0, 2, -0.75f, 0.45f, 0.48f, 1.35f, 0.82f, 0.45f, 1.8f, 0.28f, 0.38f, 0.45f, 0.35f, dz, 0}},
    {"relight_cool_right",{20, 0, 2,  0.80f, 0.35f, 0.48f, 0.55f, 0.82f, 1.45f, 1.8f, 0.28f, 0.38f, 0.45f, 0.35f, dz, 0}},
    {"relight_point",     {20, 0, 2,  0.35f, 0.38f, 0.55f, 1.40f, 0.92f, 0.52f, 2.2f, 0.25f, 0.35f, 0.50f, 0.25f, dz, 2}},
    {"dof_near_focus",    {21, 1, 0.80f, 0.08f, 18.f, 0.6f, 1.2f, 24, 0.85f, dz, 0, 0.4f, 0, 0, 0, 0}},
    {"displace_right",    {22, 1, 0, 32.f, -4.f, 0.04f, 0.5f, 48.f, 8, 0.0f, dz, 0, 0, 0, 0, 0}},
    {"shadow_depth",      {23, 2, 0, -0.75f, 0.45f, 0.55f, 36.f, 0.65f, 0.5f, 0.14f, 0.015f, dz, 0, 16, 0, 0}},
  };
  snprintf(p, sizeof p, "%s/00_orig.png", out_dir);
  save_lin_over(p, w, h, rgb_lin, NULL);
  for (size_t j = 0; j < sizeof jobs / sizeof jobs[0]; j++) {
    memcpy(cpu, rgb_lin, n * sizeof(float));
    assert(bs_filter_linear(cpu, NULL, w, h, jobs[j].fx, 16, 0.f, &inp));
    uint64_t disp = 0, up = 0;
    assert(run_gpu_once(cg, fg, w, h, NULL, rgb_lin, NULL, false, false,
                        jobs[j].fx, 16, 0.f, &inp, gpu, &disp, &up, err, sizeof err));
    Metrics m = compare_planes(cpu, gpu, w, h);
    Metrics delta = compare_planes(rgb_lin, gpu, w, h);
    printf("REAL %-20s %ux%u psnr=%6.2f dB max=%d/255 delta_mae=%.2f/255 up=%llu\n",
           jobs[j].name, w, h, m.psnr_srgb, m.max_u8, delta.mae_srgb, (unsigned long long)up);
    if (m.max_u8 > 1 || m.psnr_srgb < 50.0) g_fails++;
    snprintf(p, sizeof p, "%s/%02zu_%s.png", out_dir, j + 1, jobs[j].name);
    save_lin_over(p, w, h, gpu, NULL);
  }
  if (has_fg && has_cp && fgi.width == w && cp.width == w) {
    float *fg_lin = png16_to_premult_lin(&fgi);
    float *cp_lin = png16_to_premult_lin(&cp);
    // Grounded contact shadow on foreground cutout + warm relight, composited over clean_plate.
    float stack_fx[32] = {
      20, 0, 2, -0.7f, 0.5f, 0.5f, 1.3f, 0.85f, 0.5f, 1.6f, 0.35f, 0.4f, 0.4f, 0.3f, dz, 0,
      23, 2, 0, -0.5f, 0.8f, 0.5f, 32.f, 0.65f, 0.6f, 0.15f, 0.015f, dz, 1, 16, 0, 0,
    };
    memcpy(cpu, fg_lin, n * sizeof(float));
    assert(bs_filter_linear(cpu, NULL, w, h, stack_fx, 32, 0.f, &inp));
    uint64_t disp = 0, up = 0;
    assert(run_gpu_once(cg, fg, w, h, NULL, fg_lin, NULL, false, false,
                        stack_fx, 32, 0.f, &inp, gpu, &disp, &up, err, sizeof err));
    Metrics m = compare_planes(cpu, gpu, w, h);
    printf("REAL %-20s %ux%u psnr=%6.2f dB max=%d/255 up=%llu\n",
           "fg_relight_gshadow", w, h, m.psnr_srgb, m.max_u8, (unsigned long long)up);
    if (m.max_u8 > 1 || m.psnr_srgb < 50.0) g_fails++;
    snprintf(p, sizeof p, "%s/07_fg_relight_gshadow.png", out_dir);
    save_lin_over(p, w, h, gpu, cp_lin);
    free(fg_lin); free(cp_lin);
  }
  bs_clear_aov_maps(&maps);
  free(rgb_lin); free(cpu); free(gpu);
  free(rgb.pixels); free(nrm.pixels); free(dep.pixels);
  free(fgi.pixels); free(alp.pixels); free(cp.pixels);
  return g_fails ? 1 : 0;
}

int main(int argc, char **argv) {
  Compute *cg = bs_compute();
  if (!cg || !cg->device) {
    fprintf(stderr, "bs_compute failed: %s\n", cg ? cg->error : "null");
    return 2;
  }
  printf("ADAPTER: %s (software=%d)\n", cg->adapter, cg->software ? 1 : 0);
  BsFxGpu fg = {0};

  if (argc == 4 && strcmp(argv[1], "--real-aov") == 0) {
    int rc = run_real_aov(cg, &fg, argv[2], argv[3]);
    bs_fx_gpu_release(&fg);
    return rc;
  }

  // Test BLOODSHOT_FX_GPU=0 switch + unsupported tag + stamps + puppet.
  float inv_fx[16] = {2};
  float lut_fx[16] = {15, 0, 1, 0};
  FxPlan pl = {0};
  assert(!bs_effects(inv_fx, 16, &pl));
  assert(bs_fx_gpu_can_run(inv_fx, 16, &pl, 0, false));
  assert(!bs_fx_gpu_can_run(inv_fx, 16, &pl, 1, false));
  assert(!bs_fx_gpu_can_run(inv_fx, 16, &pl, 0, true));
  assert(bs_fx_gpu_can_run(NULL, 0, NULL, 0, false));
  assert(!bs_effects(lut_fx, 16, &pl));
  assert(!bs_fx_gpu_can_run(lut_fx, 16, &pl, 0, false));
  setenv("BLOODSHOT_FX_GPU", "0", 1);
  assert(!bs_effects(inv_fx, 16, &pl));
  assert(!bs_fx_gpu_can_run(inv_fx, 16, &pl, 0, false));
  unsetenv("BLOODSHOT_FX_GPU");

  const uint32_t W = 137, H = 91; // odd dimensions catch padding/workgroup/glow-atlas bugs!
  size_t np = (size_t)W * H;
  uint8_t *bgra = malloc(np * 4u);
  float *back = malloc(np * 4u * sizeof(float));
  uint16_t *nrm = malloc(np * 4u * sizeof(uint16_t));
  uint16_t *dep = malloc(np * sizeof(uint16_t));
  uint16_t *alp = malloc(np * sizeof(uint16_t));
  fill_synth(W, H, bgra, back, nrm, dep, alp);

  BsAovMaps maps = {0};
  assert(!bs_set_aov_map(&maps, 0, W, H, 4, (const uint8_t *)nrm, np * 8u));
  assert(!bs_set_aov_map(&maps, 1, W, H, 1, (const uint8_t *)dep, np * 2u));
  assert(!bs_set_aov_map(&maps, 2, W, H, 1, (const uint8_t *)alp, np * 2u));
  // Pure low-level (<= 2/255) background alpha dust map (all values 0..514 <= 2/255).
  uint16_t *dust = malloc(np * sizeof(uint16_t));
  for (size_t i = 0; i < np; i++) dust[i] = (uint16_t)(i % 515u);
  assert(!bs_set_aov_map(&maps, 3, W, H, 1, (const uint8_t *)dust, np * 2u));

  FxInputs inp = {
    .forward = {5.f, -3.f, 1.08f, 0.95f, 12.f, 68.f, 45.f, 1.f, 0, 0, 0, 0, 0, 0, 0, 0},
    .aov = &maps,
  };
  const float dz = 2.f / 255.f;

  // Wave-1 8 tags + folded sigma + adjustment.
  float f_blur_c[16] = {1, 9.5f, 0};
  float f_blur_t[16] = {1, 6.0f, 1};
  float f_grade[17]  = {5, 1.25f, 1.0f, 0.85f, -0.02f, 0.01f, 0.03f, 1.15f, 0.95f, 1.05f, 1.1f, 1.0f, 0.92f, 1.2f, 0.18f, 1.35f, 0.65f};
  float f_grade_n[16]= {5, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0.18f, 1};
  float f_mat_e[16]  = {9, 2.4f, 3.5f, 0.6f};
  float f_mat_d[16]  = {9, -1.7f, 2.0f, 0.2f};
  float f_glow[17]   = {10, 0.25f, 0.15f, 1.0f, 0.65f, 0.35f, 0.85f, 28.f, 0.45f, 2.4f, 1.2f, 0,0,0,0,0, 0.75f};
  float f_mask_b[16] = {11, 1, 68.f, 45.f, 42.f, 28.f, 19.f, 8.f, 1.5f, 3.f, 5.f, 0, 0.9f};
  float f_mask_e[16] = {11, 0, 65.f, 46.f, 48.f, 22.f, -33.f, 0, -1.f, 2.f, 6.f, 1, 1.0f};
  float f_grain[16]  = {16, 0.85f, 0.05f, 0.03f, 1.35f, 0.4f, 0.2f, 0.3f, 0.7f, 1234, 56, 789, 12};
  float f_wrap[16]   = {17, 0.8f, 12.f, 8.f, 0.25f, 0, 0};
  float f_wrap_l[16] = {17, 0.9f, 10.f, 6.f, -0.3f, 1, 0};
  float f_wrap_m[16] = {17, 0.7f, 8.f, 5.f, 0.0f, 0, 1};

  check_case("00_folded_sigma_only", cg, &fg, W, H, bgra, NULL, false, false, NULL, 0, 2.5f, &inp, 1, 50.0, false);
  check_case("01_blur_clamp",        cg, &fg, W, H, bgra, NULL, false, false, f_blur_c, 16, 0, &inp, 1, 50.0, false);
  check_case("01_blur_transparent",  cg, &fg, W, H, bgra, NULL, false, false, f_blur_t, 16, 0, &inp, 1, 50.0, false);
  check_case("02_invert",            cg, &fg, W, H, bgra, NULL, false, false, inv_fx, 16, 0, &inp, 1, 50.0, false);
  check_case("05_grade_mix065",      cg, &fg, W, H, bgra, NULL, false, false, f_grade, 17, 0, &inp, 1, 50.0, false);
  check_case("05_grade_neutral",     cg, &fg, W, H, bgra, NULL, false, false, f_grade_n, 16, 0, &inp, 1, 50.0, false);
  check_case("05_adjust_backdrop",   cg, &fg, W, H, NULL, back, true, false, f_grade, 17, 0, &inp, 1, 50.0, false);
  check_case("05_adjust_startgroup", cg, &fg, W, H, NULL, back, true, true,  f_grade, 17, 0, &inp, 1, 50.0, false);
  check_case("09_matte_erode",       cg, &fg, W, H, bgra, NULL, false, false, f_mat_e, 16, 0, &inp, 1, 50.0, false);
  check_case("09_matte_dilate",      cg, &fg, W, H, bgra, NULL, false, false, f_mat_d, 16, 0, &inp, 1, 50.0, false);
  check_case("10_glow_odd_mix075",   cg, &fg, W, H, bgra, NULL, false, false, f_glow, 17, 0, &inp, 1, 50.0, true);
  check_case("11_mask_box_rot",      cg, &fg, W, H, bgra, NULL, false, false, f_mask_b, 16, 0, &inp, 1, 50.0, false);
  check_case("11_mask_ellipse_inv",  cg, &fg, W, H, bgra, NULL, false, false, f_mask_e, 16, 0, &inp, 1, 50.0, false);
  check_case("16_film_grain",        cg, &fg, W, H, bgra, NULL, false, false, f_grain, 16, 0, &inp, 1, 50.0, true);
  check_case("17_light_wrap",        cg, &fg, W, H, bgra, back, false, false, f_wrap, 16, 0, &inp, 1, 50.0, false);
  check_case("17_light_wrap_lighten",cg, &fg, W, H, bgra, back, false, false, f_wrap_l, 16, 0, &inp, 1, 50.0, false);
  check_case("17_light_wrap_matte",  cg, &fg, W, H, bgra, back, false, false, f_wrap_m, 16, 0, &inp, 1, 50.0, false);
  check_case("17_light_wrap_zero",   cg, &fg, W, H, bgra, back, false, true,  f_wrap, 16, 0, &inp, 1, 50.0, false);

  // 4 new 2.5D AOV tags (20..23) + cache-reuse check!
  float f_rel_d[16] = {20, 0, 0, 0.6f, 0.5f, 0.62f, 1.2f, 0.9f, 0.6f, 1.5f, 0.3f, 0.35f, 0.5f, 0.3f, dz, 0};
  float f_rel_p[16] = {20, 0, 2, 0.3f, 0.25f, 0.6f, 0.7f, 1.0f, 1.4f, 2.0f, 0.25f, 0.25f, 0.6f, 0.2f, dz, 3}; // flip_y|point
  float f_dof[16]   = {21, 1, 0.75f, 0.06f, 10.f, 1.0f, 1.2f, 24, 0.85f, dz, 0, 0.5f, 0,0,0,0};
  float f_dof_i[16] = {21, 1, 0.30f, 0.05f, 8.f, 1.2f, 0.8f, 16, 0.9f, dz, 5, 0.0f, 0,0,0,0}; // invert|transp
  float f_dsp1[16]  = {22, 1, 0, 10.f, -4.f, 0.08f, 0.5f, 20.f, 1, 0.0f, dz, 0, 0,0,0,0};
  float f_dsp8[16]  = {22, 1, 3, -12.f, 6.f, 0.05f, 0.45f, 24.f, 8, 0.7f, dz, 4, 0,0,0,0}; // mask+transp
  float f_sh0[16]   = {23, 2, 0, -0.6f, 0.5f, 0.55f, 18.f, 0.7f, 0.5f, 0.2f, 0.01f, dz, 0, 16, 0, 0};
  float f_sh1s[16]  = {23, 2, 0, 0.5f, 0.7f, 0.5f, 20.f, 0.65f, 0.6f, 0.2f, 0.01f, dz, 1, 16, 0, 0};
  float f_sh1r[16]  = {23, 0, 3, -0.4f, 0.8f, 0.6f, 18.f, 0.6f, 0.5f, 0.12f, 0.015f, dz, 1, 12, 0, 0};

  Metrics mr1 = check_case("20_relight_dir",      cg, &fg, W, H, bgra, NULL, false, false, f_rel_d, 16, 0, &inp, 1, 50.0, true);
  Metrics mr2 = check_case("20_relight_dir_cache",cg, &fg, W, H, bgra, NULL, false, false, f_rel_d, 16, 0, &inp, 1, 50.0, false);
  assert(mr1.aov_uploads == 1 && mr2.aov_uploads == 0);
  check_case("20_relight_point_fy",  cg, &fg, W, H, bgra, NULL, false, false, f_rel_p, 16, 0, &inp, 1, 50.0, false);
  check_case("21_depth_dof",         cg, &fg, W, H, bgra, NULL, false, false, f_dof,   16, 0, &inp, 1, 50.0, false);
  check_case("21_depth_dof_inv_tr",  cg, &fg, W, H, bgra, NULL, false, false, f_dof_i, 16, 0, &inp, 1, 50.0, false);
  check_case("22_displace_s1",       cg, &fg, W, H, bgra, NULL, false, false, f_dsp1,  16, 0, &inp, 1, 50.0, false);
  check_case("22_displace_s8_mask",  cg, &fg, W, H, bgra, NULL, false, false, f_dsp8,  16, 0, &inp, 1, 50.0, false);
  check_case("23_shadow_depth",      cg, &fg, W, H, bgra, NULL, false, false, f_sh0,   16, 0, &inp, 1, 50.0, false);
  check_case("23_shadow_ground_self",cg, &fg, W, H, bgra, NULL, false, false, f_sh1s,  16, 0, &inp, 1, 50.0, false);
  check_case("23_shadow_ground_recv",cg, &fg, W, H, NULL, back, true, false, f_sh1r,  16, 0, &inp, 1, 50.0, false);

  // Verify Low-level (<= 2/255; 0..514 u16) background alpha dust produces EXACT 0.0 shadow veil & 0.0 fg alpha!
  {
    float f_dust[16] = {23, 0, 4, 0.3f, 0.7f, 0.5f, 20.f, 0.9f, 0.5f, 0.12f, 0.015f, dz, 1, 16, 0, 0};
    float *back_op = malloc(np * 4u * sizeof(float));
    memcpy(back_op, back, np * 4u * sizeof(float));
    for (size_t i = 0; i < np; i++) back_op[4*i+3] = 1.0f;
    float *out = calloc(np * 4u, sizeof(float));
    char err[256] = {0};
    assert(run_gpu_once(cg, &fg, W, H, NULL, back_op, NULL, false, false, f_dust, 16, 0, &inp, out, NULL, NULL, err, sizeof err));
    assert(memcmp(out, back_op, np * 4u * sizeof(float)) == 0);
    free(back_op);
    // Also verify relight zeroes all 1/255 and 2/255 dust pixels in bgra!
    assert(run_gpu_once(cg, &fg, W, H, bgra, NULL, NULL, false, false, f_rel_d, 16, 0, &inp, out, NULL, NULL, err, sizeof err));
    size_t dust_checked = 0;
    for (size_t i = 0; i < np; i++) {
      if (bgra[4*i+3] > 0 && bgra[4*i+3] <= 2) {
        assert(out[4*i+0] == 0.f && out[4*i+1] == 0.f && out[4*i+2] == 0.f && out[4*i+3] == 0.f);
        dust_checked++;
      }
    }
    assert(dust_checked > 100);
    printf("PASS %-28s dust_px_zeroed=%zu shadow_veil=0.0 (bit-exact)\n", "alpha_deadzone_2_255", dust_checked);
    free(out);
  }

  // Chained 8-effect stack + folded sigma in ONE encoder!
  {
    float chain[8 * 16 + 8];
    memcpy(chain + 0*16, f_mat_e, 64);
    memcpy(chain + 1*16, f_rel_d, 64);
    memcpy(chain + 2*16, f_sh0,   64);
    memcpy(chain + 3*16, f_dof,   64);
    memcpy(chain + 4*16, f_glow,  64);
    memcpy(chain + 5*16, f_grade, 64);
    memcpy(chain + 6*16, f_mask_b,64);
    memcpy(chain + 7*16, f_grain, 64);
    float wts[8] = {1, 1, 1, 1, 0.5f, 0.8f, 1, 1};
    memcpy(chain + 8*16, wts, sizeof wts);
    check_case("99_chained_8fx_plus_sigma", cg, &fg, W, H, bgra, NULL, false, false, chain, 8*17, 1.2f, &inp, 1, 50.0, true);
  }

  // Fault-injection & invalid-param parity.
  {
    float *out = calloc(np * 4u, sizeof(float));
    char err[256] = {0};
    bloodshot_gpu_fail_next_encoders(1);
    // Neutral grade must NOT consume the fault!
    assert(run_gpu_once(cg, &fg, W, H, bgra, NULL, NULL, false, false, f_grade_n, 16, 0, &inp, out, NULL, NULL, err, sizeof err));
    // Next invert MUST consume the fault and fail!
    assert(!run_gpu_once(cg, &fg, W, H, bgra, NULL, NULL, false, false, inv_fx, 16, 0, &inp, out, NULL, NULL, err, sizeof err));
    assert(strstr(err, "fx_invert") != NULL);
    // Invalid film_grain param fails.
    float bad_g[16]; memcpy(bad_g, f_grain, 64); bad_g[4] = 0.2f;
    assert(!run_gpu_once(cg, &fg, W, H, bgra, NULL, NULL, false, false, bad_g, 16, 0, &inp, out, NULL, NULL, err, sizeof err));
    assert(strstr(err, "invalid film grain") != NULL);
    // Missing backdrop on light_wrap fails.
    assert(!run_gpu_once(cg, &fg, W, H, bgra, NULL, NULL, false, false, f_wrap, 16, 0, &inp, out, NULL, NULL, err, sizeof err));
    assert(strstr(err, "light_wrap") != NULL);
    // AOV slot re-install bumps version and triggers exactly 1 upload.
    assert(!bs_set_aov_map(&maps, 0, W, H, 4, (const uint8_t *)nrm, np * 8u));
    uint64_t up = 0;
    assert(run_gpu_once(cg, &fg, W, H, bgra, NULL, NULL, false, false, f_rel_d, 16, 0, &inp, out, NULL, &up, err, sizeof err));
    assert(up == 1);
    printf("PASS %-28s neutral-skip, invert-fault, grain-err, wrap-err, aov-reupload=1\n", "fault_and_validation");
    free(out);
  }

  bs_fx_gpu_release(&fg);
  bs_clear_aov_maps(&maps);
  free(dust); free(alp); free(dep); free(nrm); free(back); free(bgra);
  printf("SUMMARY: cases=%d fails=%d\n", g_cases, g_fails);
  return g_fails ? 1 : 0;
}
