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

// Cap requested storage-buffer binding and buffer sizes at 2 GiB - 256 B,
// aligned down to 256 bytes: covers the 2 GiB Scene3D table budget while
// staying within INT32_MAX/UINT32_MAX byte offsets and keeping a multiple of
// 16-byte uint4 texels and 32-byte Node/Vertex records.
#define BS_COMPUTE_BASE_STORAGE_BYTES (128ull << 20)
#define BS_COMPUTE_BASE_BUFFER_BYTES  (256ull << 20)
#define BS_COMPUTE_MAX_STORAGE_BYTES  ((1ull << 31) - 256ull)

static inline uint64_t bs_clamp_max_storage_bytes(uint64_t adapter_binding,
                                                  uint64_t adapter_buffer) {
  if (adapter_binding==WGPU_LIMIT_U64_UNDEFINED ||
      adapter_buffer==WGPU_LIMIT_U64_UNDEFINED)
    return BS_COMPUTE_BASE_STORAGE_BYTES;
  uint64_t cap=adapter_binding<adapter_buffer ? adapter_binding : adapter_buffer;
  if (cap>BS_COMPUTE_MAX_STORAGE_BYTES) cap=BS_COMPUTE_MAX_STORAGE_BYTES;
  cap&=~255ull;
  return cap>BS_COMPUTE_BASE_STORAGE_BYTES ? cap : BS_COMPUTE_BASE_STORAGE_BYTES;
}
