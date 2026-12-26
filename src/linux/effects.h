// One effect packet may append N mix weights to its N*16 words. Keep
// this check at both the standalone and canvas boundaries, before copying.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <math.h>

enum { EffectLimit = 16, EffectWords = (16 + 1) * EffectLimit };
enum { BS_AOV_SLOTS = 16, BS_AOV_MAX_DIM = 8192 };
#define BS_AOV_MAX_SLOT_BYTES (128ull << 20)
#define BS_AOV_MAX_TOTAL_BYTES (256ull << 20)
typedef struct {
  uint16_t *data;
  uint32_t w, h, ch;
  size_t bytes, padded;
  uint64_t version;
} BsAovMap;
typedef struct {
  BsAovMap slot[BS_AOV_SLOTS];
  uint64_t total_bytes, next_version;
} BsAovMaps;
typedef struct {
  unsigned count;
  bool weighted, backdrop, aov;
} FxPlan;
static inline const char *bs_effects(const float *p, uint64_t n, FxPlan *out) {
  bool weighted = n % 17 == 0;
  if ((n && !p) || (!weighted && n % 16) || n/(16+weighted) > EffectLimit)
    return "invalid layer effect stack length";
  *out = (FxPlan){n/(16+weighted), weighted, false, false};
  for (unsigned i = 0; i < out->count; ++i) {
    float tag = p[16*i];
    if (!(tag >= 1 && tag <= 23 && tag == truncf(tag))) return "unknown layer effect tag";
    for (unsigned j = 1; j < 16; ++j)
      if (!isfinite(p[16*i+j])) return "non-finite layer effect parameter";
    if (weighted) {
      float v = p[16*out->count+i];
      if (!(v >= 0 && v <= 1) || (v != 1 && tag != 5 && tag != 10 && tag != 19))
        return "invalid effect mix";
    }
    if (tag == 17) out->backdrop = true;
    if (tag >= 20 && tag <= 23) out->aov = true;
  }
  return NULL;
}

typedef struct {
  float low[3], scale[3];
  unsigned side, offset;
  bool identity;
} Cube;
typedef struct {
  Cube slot[4];
  float *data;
} Cubes;

typedef struct {
  float *words;
  uint8_t *starts;
  uint32_t n;
} Grids;
typedef struct { float x,y,u,v,q; } GridPoint;
typedef struct {
  unsigned cols,rows;
  GridPoint points[17*17];
} FxPatch;
typedef struct {
  const Cubes *cubes;
  const Grids *grids;
  const void *backdrop;
  float forward[16];
  const BsAovMaps *aov;
} FxInputs;
#pragma GCC visibility push(hidden)
const char *bs_set_aov_map(BsAovMaps *dst, uint32_t slot, uint32_t w, uint32_t h,
                           uint32_t ch, const uint8_t *pixels, uint64_t len);
void bs_clear_aov_maps(BsAovMaps *dst);
const char *bs_validate_aov_effect(const BsAovMaps *aov, const float *p);
bool bs_consume_fault(void);
const char *bs_install_grids(Grids *dst,const float *words,uint64_t n);
const char *bs_bind_patch(const Grids *bank,const float *p,FxPatch *out);
const char *bs_install_luts(Cubes *dst, const float *words, uint64_t n);
bool bs_filter_linear(void *rgba, const uint8_t *source, unsigned w, unsigned h,
                      const float *fx, uint64_t len, float sigma, const FxInputs *inputs);
#pragma GCC visibility pop
