// Shared stage indices for the portable stamp planner and compute host.
#pragma once

enum Stage {
  Seed,
  Cover,
  Derive,
  Gather,
  Step,
  Detail,
  Index,
  Scatter,
  View,
  Density,
  Lighting,
  Stages,
};
