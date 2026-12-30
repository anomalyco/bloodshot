// Shared analytic SphereCloud3D storage layout for the Linux/Windows CPU
// tracer (spheres.c) and wgpu packer (gpu/packet_spheres.h).
#pragma once
#include "transport.h"

typedef struct {
  uint32_t first, count, mask;
} PtSphereCloud;

typedef struct PtSpheres {
  V4 *pos_r;          // world-space (cx, cy, cz, radius); radius <= 0 marks overflowed entry
  V4 *ext0;           // optional world-space (vel.xyz, stretch)
  V4 *ext1;           // optional world-space unit (axis.xyz, 0)
  uint32_t *tint;     // optional packed linear RGBA8 tint
  V4 *rot;            // optional normalized cloud-local Hamilton quat (qx, qy, qz, qw)
  PtSphereCloud *clouds;
  Material *mats;
  Tree tree;
  uint32_t total, cloud_count, union_mask;
  bool mixed_mask, has_ext, has_rot, any_vel;
  uint64_t version;
} PtSpheres;
