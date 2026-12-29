// Portable C23 SDR transfer and D65 color-primaries conversion to BT.709 for
// 8-bit BGRA frames decoded by src/linux/video.c (shared by Linux and Windows).
// Included only by src/linux/video.c; all helpers are internal to that TU.
#ifndef BLOODSHOT_LINUX_VIDEO_COLOR_H
#define BLOODSHOT_LINUX_VIDEO_COLOR_H

#include "../gpu/color_transfer_abi.h"
#include <libavutil/pixfmt.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Exact ITU-R BT.709 / H.273 OETF constants (matching src/linux/linear_camera.h).
#define BS_BT709_ALPHA 1.099296827f
#define BS_BT709_OFFSET 0.099296827f
#define BS_BT709_LIN_KNEE 0.0180539685f
#define BS_BT709_SIG_KNEE 0.081242858f

// Exact SMPTE 240M / H.273 OETF constants (alpha = 1.111572196, 4 * beta).
#define BS_SMPTE240M_ALPHA 1.111572196f
#define BS_SMPTE240M_OFFSET 0.111572196f
#define BS_SMPTE240M_SIG_KNEE 0.091286342f

enum { BS_BT709_ENC_STEPS = 4096 };

static bool bs_video_trc_is_bt709(enum AVColorTransferCharacteristic trc) {
  switch (trc) {
  case AVCOL_TRC_UNSPECIFIED:
  case AVCOL_TRC_BT709:
  case AVCOL_TRC_SMPTE170M:
  case AVCOL_TRC_BT2020_10:
  case AVCOL_TRC_BT2020_12:
  case AVCOL_TRC_IEC61966_2_4: // identical to BT.709 on [0, 1]
    return true;
  default:
    return false;
  }
}

static bool bs_video_trc_supported(enum AVColorTransferCharacteristic trc) {
  if (bs_video_trc_is_bt709(trc))
    return true;
  switch (trc) {
  case AVCOL_TRC_IEC61966_2_1:
  case AVCOL_TRC_GAMMA22:
  case AVCOL_TRC_GAMMA28:
  case AVCOL_TRC_SMPTE240M:
  case AVCOL_TRC_LINEAR:
    return true;
  default:
    return false;
  }
}

static float bs_video_trc_to_lin(enum AVColorTransferCharacteristic trc,
                                 float v) {
  if (!(v > 0.0f))
    return 0.0f;
  if (v >= 1.0f)
    return 1.0f;
  switch (trc) {
  case AVCOL_TRC_IEC61966_2_1:
    return bs_srgb_to_lin(v);
  case AVCOL_TRC_GAMMA22:
    return powf(v, 2.2f);
  case AVCOL_TRC_GAMMA28:
    return powf(v, 2.8f);
  case AVCOL_TRC_SMPTE240M:
    return v < BS_SMPTE240M_SIG_KNEE
               ? v * 0.25f
               : powf((v + BS_SMPTE240M_OFFSET) / BS_SMPTE240M_ALPHA,
                      1.0f / 0.45f);
  case AVCOL_TRC_LINEAR:
    return v;
  default:
    return v < BS_BT709_SIG_KNEE
               ? v / 4.5f
               : powf((v + BS_BT709_OFFSET) / BS_BT709_ALPHA, 1.0f / 0.45f);
  }
}

static float bs_video_lin_to_bt709(float l) {
  if (!(l > 0.0f))
    return 0.0f;
  if (l >= 1.0f)
    return 1.0f;
  return l < BS_BT709_LIN_KNEE
             ? l * 4.5f
             : BS_BT709_ALPHA * powf(l, 0.45f) - BS_BT709_OFFSET;
}

static uint8_t bs_video_encode_u8(float l) {
  float s = bs_video_lin_to_bt709(l) * 255.0f + 0.5f;
  if (s <= 0.0f)
    return 0u;
  if (s >= 255.0f)
    return 255u;
  return (uint8_t)s;
}

// Row-major linear-RGB -> linear-BT.709 matrices derived from CIE 1931 xy
// chromaticities and shared D65 whitepoint (0.3127, 0.3290); rows sum to 1.
static const float *bs_video_primaries_to_bt709(enum AVColorPrimaries prim) {
  // ITU-R BT.2020: R(0.708,0.292) G(0.170,0.797) B(0.131,0.046)
  static const float bt2020[9] = {
      1.66049100f,  -0.58764114f, -0.07284986f,
      -0.12455047f, 1.13289990f,  -0.00834942f,
      -0.01815076f, -0.10057890f, 1.11872966f,
  };
  // SMPTE EG 432-1 (Display P3): R(0.680,0.320) G(0.265,0.690) B(0.150,0.060)
  static const float smpte432[9] = {
      1.22494018f,  -0.22494018f, 0.0f,
      -0.04205695f, 1.04205695f,  0.0f,
      -0.01963755f, -0.07863605f, 1.09827360f,
  };
  // SMPTE 170M / 240M: R(0.630,0.340) G(0.310,0.595) B(0.155,0.070)
  static const float smpte170m[9] = {
      0.93954206f,  0.05018136f,  0.01027658f,
      0.01777222f,  0.96579286f,  0.01643491f,
      -0.00162160f, -0.00436975f, 1.00599135f,
  };
  // ITU-R BT.470BG (EBU 3213-E / PAL): R(0.640,0.330) G(0.290,0.600) B(0.150,0.060)
  static const float bt470bg[9] = {
      1.04404321f, -0.04404321f, 0.0f,
      0.0f,        1.0f,         0.0f,
      0.0f,        0.01179338f,  0.98820662f,
  };
  switch (prim) {
  case AVCOL_PRI_BT2020:
    return bt2020;
  case AVCOL_PRI_SMPTE432:
    return smpte432;
  case AVCOL_PRI_SMPTE170M:
  case AVCOL_PRI_SMPTE240M:
    return smpte170m;
  case AVCOL_PRI_BT470BG:
    return bt470bg;
  default:
    return NULL;
  }
}

static inline uint8_t bs_video_lut_encode(const uint8_t *enc, float l) {
  if (!(l > 0.0f))
    return 0u;
  if (l >= 1.0f)
    return 255u;
  return enc[(unsigned)(l * (float)BS_BT709_ENC_STEPS + 0.5f)];
}

static inline float bs_video_clamp01(float v) {
  if (!(v > 0.0f))
    return 0.0f;
  return v >= 1.0f ? 1.0f : v;
}

// Convert `count` 8-bit BGRA pixels in place from `(trc, prim)` to BT.709,
// matching FFmpeg's `colorspace` filter. Returns false for unsupported HDR/log
// transfers (such as PQ and HLG) so callers never mislabel them as BT.709.
static bool bs_video_bgra_to_bt709(uint8_t *pixels, size_t count,
                                   enum AVColorTransferCharacteristic trc,
                                   enum AVColorPrimaries prim, bool premul) {
  if (!bs_video_trc_supported(trc))
    return false;
  const bool same_trc = bs_video_trc_is_bt709(trc);
  const float *mat = bs_video_primaries_to_bt709(prim);
  if (same_trc && !mat)
    return true;

  if (!mat && !premul) {
    uint8_t lut[256];
    for (unsigned i = 0; i < 256u; i++)
      lut[i] = bs_video_encode_u8(bs_video_trc_to_lin(trc, (float)i / 255.0f));
    for (size_t i = 0; i < count; i++) {
      uint8_t *p = pixels + i * 4u;
      p[0] = lut[p[0]];
      p[1] = lut[p[1]];
      p[2] = lut[p[2]];
    }
    return true;
  }

  static _Thread_local bool enc_ready;
  static _Thread_local uint8_t enc[BS_BT709_ENC_STEPS + 1];
  if (!enc_ready) {
    for (unsigned i = 0; i <= BS_BT709_ENC_STEPS; i++)
      enc[i] = bs_video_encode_u8((float)i / (float)BS_BT709_ENC_STEPS);
    enc_ready = true;
  }

  float dec[256];
  for (unsigned i = 0; i < 256u; i++)
    dec[i] = bs_video_trc_to_lin(trc, (float)i / 255.0f);

  for (size_t i = 0; i < count; i++) {
    uint8_t *p = pixels + i * 4u;
    const uint8_t a = p[3];
    if (premul && a == 0u) {
      p[0] = p[1] = p[2] = 0u;
      continue;
    }
    float r = dec[p[2]];
    float g = dec[p[1]];
    float b = dec[p[0]];
    if (premul && a != 255u) {
      const float inv_a = 255.0f / (float)a;
      r *= inv_a;
      g *= inv_a;
      b *= inv_a;
    }
    if (mat) {
      const float nr = mat[0] * r + mat[1] * g + mat[2] * b;
      const float ng = mat[3] * r + mat[4] * g + mat[5] * b;
      const float nb = mat[6] * r + mat[7] * g + mat[8] * b;
      r = nr;
      g = ng;
      b = nb;
    }
    if (premul && a != 255u) {
      const float af = (float)a / 255.0f;
      r = bs_video_clamp01(r) * af;
      g = bs_video_clamp01(g) * af;
      b = bs_video_clamp01(b) * af;
    }
    p[2] = bs_video_lut_encode(enc, r);
    p[1] = bs_video_lut_encode(enc, g);
    p[0] = bs_video_lut_encode(enc, b);
  }
  return true;
}

#endif
