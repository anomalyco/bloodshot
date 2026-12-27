// Pure tile-sizing, uniform-stride, and error-formatting helpers for the wgpu
// path tracer. Header-only with no WebGPU dependency so tests stay hermetic.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define PT_WGPU_DISPATCH_FAILED \
  "wgpu path dispatch or readback failed (set BLOODSHOT_TRACE=cpu to use the CPU tracer)"

// Both src/linux/compute.c and src/win/gpu.h end Compute.adapter with
// ", type=<WGPUAdapterType>" (optionally followed by space-separated tags).
// Match the last occurrence so a driver description cannot spoof it.
// WGPUAdapterType_IntegratedGPU is 2; wgpu-native v29 leaves
// wgpuDeviceGetAdapterInfo unimplemented (it panics), so inspect the label.
static inline bool pt_adapter_is_integrated(const char *adapter) {
  if (!adapter) return false;
  const char *tag=", type=";
  const char *last=NULL;
  for (const char *p=strstr(adapter,tag);p;p=strstr(p+1,tag))
    last=p;
  if (!last) return false;
  const char *v=last+7;
  return v[0]=='2' && (v[1]=='\0' || v[1]==' ');
}

// Integrated GPUs share system memory and have far fewer compute units, so a
// 262k-pixel x 16-spp submission can trip the OS GPU watchdog (Linux DRM /
// Windows TDR) or trigger a soft-recovery wave kill. Cap integrated strips to
// 64k pixels (aligned to the 8x8 workgroup height when >= 8) and 4 spp per
// batch; Sobol accumulation is in exact sample order, so output is unchanged.
static inline void pt_tile_budget(unsigned width,unsigned layout_rows,bool integrated,
                                  unsigned *rows_out,unsigned *group_out) {
  if (!integrated) {
    *rows_out=layout_rows;
    *group_out=16u;
    return;
  }
  unsigned cap=width ? 65536u/width : layout_rows;
  if (cap>=8u) cap&=~7u;
  if (!cap) cap=1u;
  *rows_out=cap<layout_rows ? cap : layout_rows;
  *group_out=4u;
}

// Round a Batch uniform slot up to the device's minUniformBufferOffsetAlignment.
// Returns 0 on size_t overflow.
static inline size_t pt_batch_stride(size_t batch_size,uint32_t min_align) {
  if (min_align<=1u) return batch_size;
  size_t rem=batch_size%(size_t)min_align;
  if (!rem) return batch_size;
  size_t pad=(size_t)min_align-rem;
  return batch_size<=SIZE_MAX-pad ? batch_size+pad : 0;
}

static inline void pt_format_incomplete_tile(char *buf,size_t cap,unsigned tile_y,
                                             unsigned width,size_t index,
                                             uint32_t samples,unsigned expected_max) {
  unsigned px=width ? (unsigned)(index%width) : 0u;
  unsigned py=width ? tile_y+(unsigned)(index/width) : tile_y;
  snprintf(buf,cap,
           "incomplete wgpu path tile (tile y=%u, pixel (%u,%u), samples=%u, expected 1..%u; "
           "set BLOODSHOT_TRACE=cpu to use the CPU tracer)",
           tile_y,px,py,samples,expected_max);
}
