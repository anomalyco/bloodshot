// Optional linear HALF ZIP diagnostic AOV plates (BLOODSHOT_AOV_DIR / BLOODSHOT_AOV).
#pragma once
#include "transport.h"

enum {
  PtAovAlbedo        = 1u << 0,
  PtAovNormal        = 1u << 1,
  PtAovRoughness     = 1u << 2,
  PtAovDepth         = 1u << 3,
  PtAovDiffuse       = 1u << 4,
  PtAovSpecular      = 1u << 5,
  PtAovId            = 1u << 6,
  PtAovDefault       = (1u << 7) - 1u,
  PtAovVolume        = 1u << 7,
  PtAovSky           = 1u << 8,
  PtAovTransmittance = 1u << 9,
  PtAovMatte         = 1u << 10,
  PtAovGroup0        = 1u << 11,
  PtAovGroup1        = 1u << 12,
  PtAovGroup2        = 1u << 13,
  PtAovGroup3        = 1u << 14,
  PtAovGroup4        = 1u << 15,
  PtAovGroup5        = 1u << 16,
  PtAovGroup6        = 1u << 17,
  PtAovGroup7        = 1u << 18,
  PtAovLightGroups   = 0xffu << 11,
  PtAovGuides        = PtAovAlbedo | PtAovNormal | PtAovRoughness | PtAovDepth | PtAovId,
  PtAovLighting      = PtAovDiffuse | PtAovSpecular,
  PtAovMedia         = PtAovVolume | PtAovSky | PtAovTransmittance,
  PtAovSupported     = PtAovDefault | PtAovMedia | PtAovMatte | PtAovLightGroups,
};

typedef struct {
  unsigned mask;
  uint32_t w, h;
  char dir[4096];
} PtAov;

#pragma GCC visibility push(hidden)
const char *pt_aov_begin(PtAov *out, unsigned passes, uint32_t w, uint32_t h);
const char *pt_aov_write(const PtAov *aov, unsigned subset, const Exposure *e, uint32_t tick);
#pragma GCC visibility pop
