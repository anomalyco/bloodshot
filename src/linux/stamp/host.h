// Private custom compute ABI. The stamp owns a view over a completed recording.
#pragma once
#include "../compute.h"
#include "stage.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
  WGPUComputePipeline pipe;
  uint32_t linear,buffers,planes,writes,mask;
} Kernel;
typedef struct {
  unsigned w,h,x,y,rw,rh,stride;
  float scale,time,alpha,rx,ry,width,height,params[16],zoom,change[5];
} Uniform;
typedef struct { uint32_t w,h,offset,shape; } Plane;
typedef struct {
  Uniform u;
  uint32_t tick[4],extent[4];
  Plane plane[10];
  uint32_t pad[44];
} Work;
// Must match BmCustomUni and AbiWork in abi.hlsl.inc (padded to 512 B for 256 B offset alignment).
_Static_assert(sizeof(Uniform)==144 && offsetof(Uniform,scale)==28 &&
               offsetof(Uniform,params)==56 && offsetof(Uniform,zoom)==120 &&
               offsetof(Uniform,change)==124, "Uniform must match BmCustomUni");
_Static_assert(sizeof(Plane)==16 && offsetof(Plane,h)==4 &&
               offsetof(Plane,offset)==8 && offsetof(Plane,shape)==12, "Plane must match uint4");
_Static_assert(offsetof(Work,u)==0 && offsetof(Work,tick)==144 &&
               offsetof(Work,extent)==160 && offsetof(Work,plane)==176 &&
               sizeof(((Work *)0)->plane)==160 && offsetof(Work,pad)==336 &&
               sizeof(Work)==512 && sizeof(Work)%256==0, "Work must match AbiWork");
typedef struct { uint32_t w,h,count,steps; } Clock;
typedef struct {
  const uint8_t *src,*name,*model,*path;
  size_t ns,nn,nm,np;
  const float *input,*look;
  uint64_t n,k;
  unsigned w,h;
  Clock history,detail;
} Spec;
typedef struct {
  Storage data,index,atlas;
  Plane plane[10];
  unsigned live;
} Recording;
typedef struct {
  Spec spec;
  Kernel kernels[Stages];
  Recording *tape;
  Storage look;
} Program;
#pragma GCC visibility push(hidden)
bool stamp_error(const char *message);
bool stamp_compile(Compute *g,Program *p);
bool stamp_volume_prepare(Compute *g,Work *args);
bool stamp_volume(Compute *g,WGPUCommandEncoder enc,const Program *p,Binding *args,unsigned w,unsigned h);
bool stamp_record(Compute *g,Program *p);
void stamp_forget(Recording *tape);
const char *stamp_diagnostic(void);
#pragma GCC visibility pop
