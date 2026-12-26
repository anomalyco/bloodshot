// 0-GPU C23 unit tests for gamma-free PNG16 R16/RGBA16 (image.c) and trace/maps.c.
#define _GNU_SOURCE
#include "src/linux/image.h"
#include "src/linux/trace/maps.h"
#include <assert.h>
#include <math.h>
#include <png.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern uint64_t bloodshot_image_open_slice(const uint8_t *, uint64_t, uint64_t *, uint64_t);
extern uint64_t bloodshot_image_copy_slice(uint64_t, uint8_t *, uint64_t);
extern void bloodshot_image_close(uint64_t);
extern const char *pt_maps(Maps **slot, const uint32_t *p, uint32_t n);
extern const char *pt_bind(Maps *maps, const Material *m, bool current);

static void write_png16(const char *path, unsigned w, unsigned h, int ct,
                        const uint16_t *px, int tag_mode, bool adam7) {
  FILE *f = fopen(path, "wb");
  assert(f);
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  png_infop info = png_create_info_struct(png);
  assert(png && info && !setjmp(png_jmpbuf(png)));
  png_init_io(png, f);
  png_set_IHDR(png, info, w, h, 16, ct,
               adam7 ? PNG_INTERLACE_ADAM7 : PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  if (tag_mode == 1) png_set_sRGB(png, info, PNG_sRGB_INTENT_PERCEPTUAL);
  else if (tag_mode == 2) png_set_gAMA_fixed(png, info, 100000);
  else if (tag_mode == 3) png_set_gAMA_fixed(png, info, 45455);
  png_write_info(png, info);
  png_set_swap(png);
  unsigned ch = ct == PNG_COLOR_TYPE_GRAY ? 1 : ct == PNG_COLOR_TYPE_GA ? 2 :
                ct == PNG_COLOR_TYPE_RGB ? 3 : 4;
  png_bytep *rows = malloc(h * sizeof(png_bytep));
  assert(rows);
  for (unsigned y = 0; y < h; y++)
    rows[y] = (png_bytep)(uintptr_t)(px + (size_t)y * w * ch);
  png_write_image(png, rows);
  png_write_end(png, NULL);
  free(rows);
  png_destroy_write_struct(&png, &info);
  fclose(f);
}

static uint8_t *slurp(const char *path, size_t *out_n) {
  FILE *f = fopen(path, "rb");
  assert(f);
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  assert(sz > 0);
  fseek(f, 0, SEEK_SET);
  uint8_t *buf = malloc((size_t)sz);
  assert(buf && fread(buf, 1, (size_t)sz, f) == (size_t)sz);
  fclose(f);
  *out_n = (size_t)sz;
  return buf;
}

static void check_open8(const char *path, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  uint64_t meta[3] = {0};
  uint64_t id = bloodshot_image_open_slice((const uint8_t *)path, strlen(path), meta, 3);
  assert(id && meta[0] == 1 && meta[1] == 1 && meta[2] == 4);
  uint8_t px[4] = {0};
  assert(bloodshot_image_copy_slice(id, px, 4) == 4);
  bloodshot_image_close(id);
  if (px[0] != r || px[1] != g || px[2] != b || px[3] != a) {
    fprintf(stderr, "FAIL %s: got [%u,%u,%u,%u] want [%u,%u,%u,%u]\n",
            path, px[0], px[1], px[2], px[3], r, g, b, a);
    exit(2);
  }
}

static Maps *make_encoded_map(const char *path) {
  size_t n = 0;
  uint8_t *bytes = slurp(path, &n);
  uint32_t words = (uint32_t)((n + 3u) / 4u);
  uint32_t *rec = calloc(2u + words, sizeof(uint32_t));
  assert(rec);
  rec[0] = 0u;
  rec[1] = (uint32_t)n;
  memcpy(rec + 2, bytes, n);
  free(bytes);
  Maps *m = NULL;
  const char *e = pt_maps(&m, rec, 2u + words);
  free(rec);
  if (e) { fprintf(stderr, "pt_maps(%s): %s\n", path, e); exit(3); }
  return m;
}

static float ref_srgb_decode(float t) {
  return t <= 0.04045f ? t / 12.92f : powf((t + 0.055f) / 1.055f, 2.4f);
}

int main(int argc, char **argv) {
  assert(argc == 2);
  const char *dir = argv[1];
  char p[1024], err[256];

  // 1. Exact u16 -> u8 across all 65,536 values.
  for (uint32_t i = 0; i <= 65535u; i++) {
    uint8_t got = bs_png_u16_to_u8((uint16_t)i);
    uint8_t want = (uint8_t)llround((double)i * 255.0 / 65535.0);
    assert(got == want);
  }

  // 2. gray16(32768) under untagged / sRGB / gAMA=1.0 / gAMA=0.45455 -> 128 (never 186!).
  const uint16_t gh = 32768;
  const char *gnames[4] = {"g_raw.png", "g_srgb.png", "g_lin.png", "g_g22.png"};
  for (int i = 0; i < 4; i++) {
    snprintf(p, sizeof p, "%s/%s", dir, gnames[i]);
    write_png16(p, 1, 1, PNG_COLOR_TYPE_GRAY, &gh, i, false);
    check_open8(p, 128, 128, 128, 255);

    uint64_t meta[6] = {0};
    uint64_t id = bloodshot_image_open16_slice((const uint8_t *)p, strlen(p), 0, meta, 6);
    assert(id && meta[0] == 1 && meta[1] == 1 && meta[2] == 2 && meta[3] == 1 && meta[4] == 16);
    if (i == 1) assert((meta[5] & 1u) != 0);
    if (i == 2) assert((meta[5] & 6u) == 6u);
    uint16_t v = 0;
    assert(bloodshot_image_copy_slice(id, (uint8_t *)&v, 2) == 2 && v == 32768);
    bloodshot_image_close(id);

    Maps *m = make_encoded_map(p);
    Material mat; memset(&mat, 0, sizeof mat);
    mat.values[40] = 1.0f; // color
    mat.values[41] = 1.0f; // data
    mat.pbr.w = 2.0f;      // alpha_binding = 1 (data)
    assert(pt_bind(m, &mat, true) == NULL);
    float dv = m->images[0].role[0].pixels[0][0].x;
    float cv = m->images[0].role[1].pixels[0][0].x;
    float want_d = 32768.f / 65535.f;
    float want_c = (i == 2) ? want_d : ref_srgb_decode(want_d);
    assert(fabsf(dv - want_d) < 1e-6f && fabsf(cv - want_c) < 1e-5f);
    assert(pt_maps(&m, NULL, 0) == NULL);
    free(m);
  }

  // 3. rgba16 / rgb16 / ga16 + want_channels=1 fail-closed on RGB.
  const uint16_t rgba_v[4] = {32768, 16384, 49152, 32768};
  snprintf(p, sizeof p, "%s/rgba16.png", dir);
  write_png16(p, 1, 1, PNG_COLOR_TYPE_RGBA, rgba_v, 0, false);
  check_open8(p, 128, 64, 191, 128);
  uint64_t meta[6] = {0};
  assert(bloodshot_image_open16_slice((const uint8_t *)p, strlen(p), 1, meta, 6) == 0);
  uint64_t id = bloodshot_image_open16_slice((const uint8_t *)p, strlen(p), 0, meta, 6);
  assert(id && meta[3] == 4 && meta[2] == 8);
  uint16_t got4[4] = {0};
  assert(bloodshot_image_copy_slice(id, (uint8_t *)got4, 8) == 8);
  bloodshot_image_close(id);
  assert(memcmp(got4, rgba_v, 8) == 0);

  const uint16_t rgb_v[3] = {32768, 16384, 49152};
  snprintf(p, sizeof p, "%s/rgb16.png", dir);
  write_png16(p, 1, 1, PNG_COLOR_TYPE_RGB, rgb_v, 0, false);
  check_open8(p, 128, 64, 191, 255);
  assert(bloodshot_image_open16_slice((const uint8_t *)p, strlen(p), 1, meta, 6) == 0);

  const uint16_t ga_v[2] = {32768, 16384};
  snprintf(p, sizeof p, "%s/ga16.png", dir);
  write_png16(p, 1, 1, PNG_COLOR_TYPE_GA, ga_v, 0, false);
  check_open8(p, 128, 128, 128, 64);

  // 4. Full 0..65535 R16 and RGBA16 256x256 ramps + maps.c alpha_map FP32 round-trip.
  uint16_t *ramp1 = malloc(65536u * sizeof(uint16_t));
  uint16_t *ramp4 = malloc(65536u * 4u * sizeof(uint16_t));
  assert(ramp1 && ramp4);
  for (uint32_t i = 0; i < 65536u; i++) {
    ramp1[i] = (uint16_t)i;
    ramp4[4*i+0] = (uint16_t)i;
    ramp4[4*i+1] = (uint16_t)(65535u - i);
    ramp4[4*i+2] = (uint16_t)((i * 37u) & 65535u);
    ramp4[4*i+3] = (uint16_t)((i * 131u + 7u) & 65535u);
  }
  snprintf(p, sizeof p, "%s/ramp_r16.png", dir);
  write_png16(p, 256, 256, PNG_COLOR_TYPE_GRAY, ramp1, 0, false);
  BsPng16 im = {0};
  assert(bs_png_load_u16_file(p, 1, &im, err, sizeof err));
  assert(im.width == 256 && im.height == 256 && im.channels == 1);
  assert(memcmp(im.pixels, ramp1, 65536u * 2u) == 0);
  BsHalf *hf = malloc(65536u * sizeof(BsHalf));
  assert(hf && !bs_png16_to_f16_linear(&im, true, hf, 65536u)); // R16 + sRGB fails closed
  assert(bs_png16_to_f16_linear(&im, false, hf, 65536u));
  free(hf);
  free(im.pixels);

  Maps *rm = make_encoded_map(p);
  Material rmat; memset(&rmat, 0, sizeof rmat);
  rmat.pbr.w = 2.0f;
  assert(pt_bind(rm, &rmat, true) == NULL);
  const V *mpx = rm->images[0].role[0].pixels[0];
  for (uint32_t i = 0; i < 65536u; i++) assert(lrintf(mpx[i].x * 65535.f) == (long)i);
  assert(pt_maps(&rm, NULL, 0) == NULL);
  free(rm);

  snprintf(p, sizeof p, "%s/ramp_rgba16.png", dir);
  write_png16(p, 256, 256, PNG_COLOR_TYPE_RGBA, ramp4, 0, false);
  memset(&im, 0, sizeof im);
  assert(bs_png_load_u16_file(p, 4, &im, err, sizeof err));
  assert(im.channels == 4 && memcmp(im.pixels, ramp4, 65536u * 8u) == 0);
  free(im.pixels);
  free(ramp1);
  free(ramp4);

  // 5. Adam7 interlaced 9x7 RGBA16.
  uint16_t a7[9 * 7 * 4];
  for (unsigned k = 0; k < 63; k++) {
    a7[4*k+0] = (uint16_t)(k * 1009u + 1u);
    a7[4*k+1] = (uint16_t)(65535u - k * 701u);
    a7[4*k+2] = (uint16_t)(32768u + k * 13u);
    a7[4*k+3] = (uint16_t)(k * 503u);
  }
  snprintf(p, sizeof p, "%s/adam7.png", dir);
  write_png16(p, 9, 7, PNG_COLOR_TYPE_RGBA, a7, 0, true);
  memset(&im, 0, sizeof im);
  assert(bs_png_load_u16_file(p, 4, &im, err, sizeof err));
  assert(im.width == 9 && im.height == 7 && memcmp(im.pixels, a7, sizeof a7) == 0);
  free(im.pixels);

  printf("PNG16_AND_MAPS_PASS (u16->u8 65536/65536, gray16 4 tags, rgba/rgb/ga16, R16+RGBA16+maps 65536/65536, Adam7 9x7, FP16)\n");
  return 0;
}
