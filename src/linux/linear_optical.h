// Post-stack redistribution on signed associated HALF, not a display bloom.
#pragma once
#include "../mac/linear_exr.h"

typedef struct {
  float strength, radius, threshold, knee, tint[3];
} OpticalGlow;

typedef struct ScatterField ScatterField;

#pragma GCC visibility push(hidden)
bool bs_scatter_valid(OpticalGlow glow);
// The field belongs to one fixed-resolution linear renderer. Reuse across
// seeks and live retunes; only the active pyramid is populated on each call.
bool bs_scatter(ScatterField **field, OpticalGlow glow, unsigned w, unsigned h,
                BsHalf *frame);
void bs_scatter_free(ScatterField *field);
#pragma GCC visibility pop
