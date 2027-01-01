// Pure tile-sizing, adaptive batch-pacing, uniform-stride, and error-formatting
// helpers for the wgpu path tracer. Header-only with no WebGPU or OS dependency
// so tests stay hermetic.
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define PT_WGPU_DISPATCH_FAILED \
  "wgpu path dispatch or readback failed (set BLOODSHOT_TRACE=cpu to use the CPU tracer)"

// Keep each hardware GPU submission well under the ~2,000 ms Linux amdgpu /
// Windows TDR watchdog limit. Start with a small 1-spp probe strip (~16k px,
// 8-row aligned) and ramp up or shrink solely from elapsed submit time; sample
// indices stay in exact increasing Sobol order so output is bit-identical.
#define PT_BATCH_TARGET_MS 250.0
#define PT_BATCH_PROBE_PIXELS 16384u
#define PT_BATCH_ROW_ALIGN 8u

// Linux diagnostic: only an explicit, in-frame decimal X,Y selects a pixel.
typedef struct { unsigned x,y; } PtBatchPixel;
static inline bool pt_batch_pixel(const char *text,unsigned width,unsigned height,PtBatchPixel *pixel) {
  if (!text) return false;
  unsigned coord[2]={0};
  for (unsigned i=0;i<2;i++) {
    unsigned digits=0;
    while (*text>='0' && *text<='9') {
      unsigned digit=(unsigned)(*text++-'0');
      if (++digits>10 || coord[i]>(UINT32_MAX-digit)/10u) return false;
      coord[i]=coord[i]*10u+digit;
    }
    if (!digits || *text!=(i ? '\0' : ',')) return false;
    if (!i) text++;
  }
  if (coord[0]>=width || coord[1]>=height) return false;
  *pixel=(PtBatchPixel){coord[0],coord[1]};
  return true;
}

static inline bool pt_batch_contains(PtBatchPixel pixel,unsigned origin,unsigned rows) {
  return pixel.y>=origin && pixel.y-origin<rows;
}

// trace.wgsl.inc packs guide counts only until the final dispatch.
typedef struct { unsigned samples,second,guide; } PtBatchCounts;
static inline PtBatchCounts pt_batch_counts(uint32_t packed) {
  return (PtBatchCounts){packed&2047u,(packed>>11)&1023u,(packed>>21)&1023u};
}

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

typedef struct {
  unsigned min_rows;
  unsigned max_rows;
  unsigned max_spp;
  unsigned rows;
  unsigned spp;
  double target_ms;
  bool adaptive;
  bool grew_rows;
} PtBatchPacer;

static inline unsigned pt_align_rows(unsigned r,unsigned min_rows,unsigned max_rows) {
  if (!max_rows) return 0u;
  if (r>=max_rows) return max_rows;
  if (r<=min_rows) return min_rows;
  if (r>=PT_BATCH_ROW_ALIGN) r&=~(PT_BATCH_ROW_ALIGN-1u);
  return r<min_rows ? min_rows : r;
}

// Initialize a per-frame batch pacer from pt_tile_budget's upper bounds.
// Software adapters have no OS GPU watchdog and stay at full strip/batch size.
// Hardware adapters start at a 1-spp probe strip of at most PT_BATCH_PROBE_PIXELS
// (aligned to the 8-row workgroup height, never below min(8, max_rows)).
static inline void pt_pacer_init(PtBatchPacer *p,unsigned width,unsigned max_rows,
                                 unsigned max_spp,bool software) {
  unsigned cap_rows=max_rows ? max_rows : 1u;
  unsigned cap_spp=max_spp ? max_spp : 1u;
  if (software) {
    *p=(PtBatchPacer){
      .min_rows=cap_rows,.max_rows=cap_rows,.max_spp=cap_spp,
      .rows=cap_rows,.spp=cap_spp,.target_ms=PT_BATCH_TARGET_MS,
      .adaptive=false,.grew_rows=false,
    };
    return;
  }
  unsigned aligned_max=cap_rows>=PT_BATCH_ROW_ALIGN
                       ? (cap_rows&~(PT_BATCH_ROW_ALIGN-1u)) : cap_rows;
  unsigned min_rows=aligned_max<PT_BATCH_ROW_ALIGN ? aligned_max : PT_BATCH_ROW_ALIGN;
  unsigned probe=width ? PT_BATCH_PROBE_PIXELS/width : min_rows;
  *p=(PtBatchPacer){
    .min_rows=min_rows,.max_rows=aligned_max,.max_spp=cap_spp,
    .rows=pt_align_rows(probe,min_rows,aligned_max),.spp=1u,
    .target_ms=PT_BATCH_TARGET_MS,.adaptive=true,.grew_rows=false,
  };
}

static inline unsigned pt_pacer_begin_strip(PtBatchPacer *p,unsigned remaining_rows) {
  if (!remaining_rows) return 0u;
  p->grew_rows=false;
  return p->rows<remaining_rows ? p->rows : remaining_rows;
}

static inline unsigned pt_pacer_next_spp(const PtBatchPacer *p,unsigned remaining_spp) {
  if (!remaining_spp) return 0u;
  unsigned s=p->spp ? p->spp : 1u;
  return s<remaining_spp ? s : remaining_spp;
}

// Update the next batch's spp and the next strip's row count after a drained
// submit of ran_rows x ran_spp finished in dt_ms. Over-budget submits scale
// down immediately (spp first, then rows down to min_rows). Under-budget
// submits grow total work by at most 2x per step (spp first, then rows once
// per strip after spp reaches max_spp). NaN and negative times are ignored;
// +inf shrinks straight to the minimum; 0 ms takes one bounded 2x step.
static inline void pt_pacer_record(PtBatchPacer *p,unsigned ran_rows,unsigned ran_spp,
                                   double dt_ms) {
  if (!p->adaptive || !ran_rows || !ran_spp) return;
  if (isnan(dt_ms) || dt_ms<0.0) return;
  if (isinf(dt_ms)) {
    p->spp=1u;
    p->rows=p->min_rows;
    return;
  }
  double work=(double)ran_rows*(double)ran_spp;
  if (dt_ms>p->target_ms) {
    double allowed=work*(p->target_ms/dt_ms);
    double want_spp=allowed/(double)ran_rows;
    if (want_spp>=1.0) {
      unsigned ns=want_spp>=(double)p->max_spp ? p->max_spp : (unsigned)want_spp;
      if (!ns) ns=1u;
      if (ns<p->spp) p->spp=ns;
    } else {
      p->spp=1u;
      unsigned nr=allowed>=(double)p->max_rows ? p->max_rows : (unsigned)allowed;
      unsigned aligned=pt_align_rows(nr,p->min_rows,p->max_rows);
      if (aligned<p->rows) p->rows=aligned;
    }
    if ((double)p->rows*(double)p->spp>allowed) {
      double want_rows=allowed/(double)p->spp;
      unsigned nr=want_rows>=(double)p->max_rows ? p->max_rows : (unsigned)want_rows;
      unsigned aligned=pt_align_rows(nr,p->min_rows,p->max_rows);
      if (aligned<p->rows) p->rows=aligned;
    }
    return;
  }
  double max_work=(double)p->max_rows*(double)p->max_spp;
  double allowed=(dt_ms>0.0 && work<max_work*(dt_ms/p->target_ms))
                 ? work*(p->target_ms/dt_ms) : max_work;
  if (p->spp<p->max_spp) {
    if (ran_spp>=p->spp && dt_ms<=0.5*p->target_ms) {
      unsigned next_spp=p->spp<=p->max_spp/2u ? p->spp*2u : p->max_spp;
      if ((double)ran_rows*(double)next_spp<=allowed) p->spp=next_spp;
    }
    return;
  }
  if (!p->grew_rows && p->rows<p->max_rows && ran_rows>=p->rows && ran_spp>=p->spp) {
    unsigned raw=p->rows<=p->max_rows/2u ? p->rows*2u : p->max_rows;
    unsigned next_rows=pt_align_rows(raw,p->min_rows,p->max_rows);
    if (next_rows>p->rows && (double)next_rows*(double)p->spp<=allowed) {
      p->rows=next_rows;
      p->grew_rows=true;
    }
  }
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
