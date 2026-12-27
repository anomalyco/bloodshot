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
