// Shared by the resident preview and export. A row may run on any worker:
// use the borrowed layer list in the job, never the calling thread’s Scene.
#pragma once

static inline uint64_t half_invalid_mask(const BsHalf v[4]) {
  uint64_t q;
  memcpy(&q, v, sizeof q);
  uint64_t nonfin = ((q & 0x7c007c007c007c00ull) + 0x0400040004000400ull) & 0x8000800080008000ull;
  uint16_t a = v[3];
  return nonfin | (uint64_t)((a > 0x3c00u) & (a != 0x8000u));
}

// Branchless bit-exact binary16 -> binary32 for finite inputs (validated above).
static inline float half_to_float_finite(BsHalf h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t mag = h & 0x7fffu;
  uint32_t norm = (mag << 13) + (112u << 23);
  float sub_f = (float)(int)mag * 0x1p-24f;
  uint32_t sub;
  memcpy(&sub, &sub_f, sizeof sub);
  uint32_t bits = sign | (mag < 0x0400u ? sub : norm);
  float out;
  memcpy(&out, &bits, sizeof out);
  return out;
}

// Branchless bit-exact binary64 -> binary16 (RNE) for finite inputs clamped to [-65504, 65504].
// For subnormals (|v| < 2^-14), adding 2^28 aligns the binary64 ULP to 2^-24 with single rounding.
static inline BsHalf half_from_double_clamped(double v) {
  uint64_t bits;
  memcpy(&bits, &v, sizeof bits);
  uint32_t sign = (uint32_t)((bits >> 48) & 0x8000u);
  uint64_t abs_bits = bits & 0x7fffffffffffffffull;
  uint32_t exp = (uint32_t)(abs_bits >> 52);
  uint64_t mant = abs_bits & 0xfffffffffffffull;
  uint32_t norm = ((exp - 1008u) << 10) | (uint32_t)(mant >> 42);
  uint64_t rem = mant & 0x3ffffffffffull;
  norm += (uint32_t)((rem > 0x20000000000ull) | ((rem == 0x20000000000ull) & (norm & 1u)));
  double av;
  memcpy(&av, &abs_bits, sizeof av);
  double rounded = av + 0x1p28;
  uint64_t rbits;
  memcpy(&rbits, &rounded, sizeof rbits);
  uint32_t sub = (uint32_t)(rbits & 0x7ffu);
  return (BsHalf)(sign | (exp > 1008u ? norm : sub));
}

typedef struct {
  const PendingLayer *layers;
  unsigned count, width;
  bool transparent;
  atomic_bool invalid;
  double gains[SIM_MAX];
  BsHalf *output;
} Stack;

static void compose_row(void *context, unsigned y) {
  Stack *job = context;
  if (atomic_load_explicit(&job->invalid, memory_order_relaxed)) return;
  const size_t first = (size_t)y * job->width;
  const double base_a = job->transparent ? 0.0 : 1.0;
  double acc[64][4];
  for (unsigned col = 0; col < job->width; col += 64) {
    unsigned n = job->width - col < 64 ? job->width - col : 64;
    for (unsigned i = 0; i < n; ++i) {
      acc[i][0] = 0.0;
      acc[i][1] = 0.0;
      acc[i][2] = 0.0;
      acc[i][3] = base_a;
    }
    const size_t base = first + col;
    for (uint32_t l = 0; l < job->count; l++) {
      const PendingLayer *pl = job->layers + l;
      const BsHalf *restrict plate = pl->plate + base * 4;
      uint64_t bad = 0;
      for (unsigned i = 0; i < n; ++i)
        bad |= half_invalid_mask(plate + i * 4);
      if (__builtin_expect(bad != 0, 0)) {
        atomic_store_explicit(&job->invalid, true, memory_order_relaxed);
        return;
      }
      const double gain = job->gains[l];
      const double opacity = (double)pl->opacity;
      if (pl->mode == 2) {
        if (gain == 1.0) {
          for (unsigned i = 0; i < n; ++i) {
            const BsHalf *s = plate + i * 4;
            double a = (double)half_to_float_finite(s[3]) * opacity;
            bool copy = (a == 1.0);
            for (int k = 0; k < 3; k++) {
              double channel = (double)half_to_float_finite(s[k]);
              acc[i][k] *= copy ? channel : (1.0 - a) + channel;
            }
          }
        } else {
          for (unsigned i = 0; i < n; ++i) {
            const BsHalf *s = plate + i * 4;
            double a = (double)half_to_float_finite(s[3]) * opacity;
            double inv = 1.0 - a;
            for (int k = 0; k < 3; k++) {
              acc[i][k] *= inv + (double)half_to_float_finite(s[k]) * gain;
            }
          }
        }
      } else if (pl->mode == 3) {
        for (unsigned i = 0; i < n; ++i) {
          double m = 1.0 + ((double)half_to_float_finite(plate[i * 4 + 3]) - 1.0) * opacity;
          for (int k = 0; k < 4; k++)
            acc[i][k] *= m;
        }
      } else if (pl->mode == 1) {
        for (unsigned i = 0; i < n; ++i) {
          const BsHalf *s = plate + i * 4;
          for (int k = 0; k < 3; k++)
            acc[i][k] += gain * (double)half_to_float_finite(s[k]);
        }
      } else {
        for (unsigned i = 0; i < n; ++i) {
          const BsHalf *s = plate + i * 4;
          double a = (double)half_to_float_finite(s[3]) * opacity;
          double inv = 1.0 - a;
          for (int k = 0; k < 3; k++)
            acc[i][k] = acc[i][k] * inv + gain * (double)half_to_float_finite(s[k]);
          acc[i][3] = acc[i][3] * inv + a;
        }
      }
    }
    BsHalf *restrict out = job->output + base * 4;
    for (unsigned i = 0; i < n; ++i) {
      for (int k = 0; k < 4; k++) {
        double v = acc[i][k];
        if (v > 65504.0) v = 65504.0;
        else if (v < -65504.0) v = -65504.0;
        out[i * 4 + k] = half_from_double_clamped(v);
      }
    }
  }
}
