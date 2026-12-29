// Opt-in wgpu-native instance configuration for Linux headless compute.
// Expects <webgpu/wgpu.h> (or compatible test stubs) and <string.h>.
#pragma once

static inline bool bs_allow_noncompliant_adapter(const char *value) {
  if (!value || !value[0]) return false;
  if (!strcmp(value,"1")) return true;
  return (value[0]=='t' || value[0]=='T') &&
         (value[1]=='r' || value[1]=='R') &&
         (value[2]=='u' || value[2]=='U') &&
         (value[3]=='e' || value[3]=='E') &&
         value[4]=='\0';
}

static inline void bs_configure_compute_instance(WGPUInstanceDescriptor *desc,
                                                 WGPUInstanceExtras *extras,
                                                 const char *allow_noncompliant) {
  *desc=(WGPUInstanceDescriptor)WGPU_INSTANCE_DESCRIPTOR_INIT;
  *extras=(WGPUInstanceExtras){0};
  if (!bs_allow_noncompliant_adapter(allow_noncompliant)) return;
  extras->chain.sType=(WGPUSType)WGPUSType_InstanceExtras;
  extras->backends=WGPUInstanceBackend_Vulkan;
  extras->flags=WGPUInstanceFlag_Default|WGPUInstanceFlag_AllowUnderlyingNoncompliantAdapter;
  desc->nextInChain=&extras->chain;
}

// Cap requested 2D texture size at 16384: at 8192 uint4 texels per row (16 B
// each), 16384 rows equals the full 2 GiB Scene3D paged table budget.
enum { BS_COMPUTE_BASE_TEXTURE_2D=8192u, BS_COMPUTE_MAX_TEXTURE_2D=16384u };

static inline uint32_t bs_clamp_max_texture_2d(uint32_t adapter_max) {
  if (adapter_max==WGPU_LIMIT_U32_UNDEFINED || adapter_max<=BS_COMPUTE_BASE_TEXTURE_2D)
    return BS_COMPUTE_BASE_TEXTURE_2D;
  return adapter_max<BS_COMPUTE_MAX_TEXTURE_2D ? adapter_max : BS_COMPUTE_MAX_TEXTURE_2D;
}
