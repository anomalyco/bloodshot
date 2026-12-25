#pragma once
#include "world.h"

typedef struct {
  unsigned width,height,levels;
  V *pixels[15];
} Mips;
typedef struct {
  const uint32_t *record;
  Mips role[2];
  unsigned active,wanted,prior;
} Image;
struct Dome {
  int source;
  uint32_t width,height;
  V *pixels;
  double *cdf;
};
struct Maps {
  uint64_t version;
  uint32_t *bytes,n,used;
  Image *images;
  Dome dome;
};
