// Linux uses one offscreen Vulkan device. Windows borrows the canvas queue.
// Validation errors, including shader translation failures, go back to the
// requesting author. Do not continue with an invalid wgpu object.
#include "compute.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compute_instance.h"

static_assert(BS_STORAGE_LIMIT==BS_COMPUTE_BASE_STORAGE_BYTES &&
              BS_STORAGE_MAX==BS_COMPUTE_MAX_STORAGE_BYTES);

typedef struct {
  Compute *gpu;
  WGPUAdapter adapter;
  atomic_bool done;
  bool ok,poll;
} Wait;

static size_t view_len(WGPUStringView msg) {
  return msg.data ? (msg.length==WGPU_STRLEN ? strlen(msg.data) : msg.length) : 0;
}
static void explain(Compute *g,WGPUStringView msg,const char *reason) {
  if (g->error[0]) return;
  size_t len=view_len(msg);
  if (len>=sizeof g->error) len=sizeof g->error-1;
  snprintf(g->error,sizeof g->error,"%s%.*s",reason,(int)len,msg.data ? msg.data : "");
}
static void finish(Wait *w,bool ok,WGPUStringView msg,const char *reason) {
  w->ok=ok;
  if (!ok) explain(w->gpu,msg,reason);
  atomic_store_explicit(&w->done,true,memory_order_release);
}
static bool is_lost(Compute *gpu);
static bool wait(Wait *w) {
  while (!atomic_load_explicit(&w->done,memory_order_acquire)) {
    if (w->poll) wgpuDevicePoll(w->gpu->device,true,NULL);
    if (w->gpu->instance) wgpuInstanceProcessEvents(w->gpu->instance);
  }
  return w->ok && !is_lost(w->gpu);
}
#ifndef _WIN32
#include <pthread.h>
enum { MaxReleaseHooks=8 };
typedef struct {
  Compute gpu;
  atomic_int lost; // 0 = live, 1 = recording message, 2 = latched
  char lost_msg[sizeof ((Compute *)0)->error];
  // wgpu-native v29 rejects the internal error-scope filter, so driver-level
  // internal errors only arrive through the uncaptured callback.
  atomic_int uncaptured; // 0 = none, 1 = recording message, 2 = latched
  char uncaptured_msg[sizeof ((Compute *)0)->error];
  void (*on_release[MaxReleaseHooks])(void);
  unsigned release_count;
} ComputeSlot;
static _Thread_local ComputeSlot tls_compute;
static pthread_once_t compute_once=PTHREAD_ONCE_INIT;
static pthread_key_t compute_key;
static bool compute_key_ok;
static bool is_lost(Compute *gpu) {
  if (gpu!=&tls_compute.gpu) return false;
  int st=atomic_load_explicit(&tls_compute.lost,memory_order_acquire);
  if (!st) return false;
  if (st==2 && tls_compute.lost_msg[0])
    memcpy(gpu->error,tls_compute.lost_msg,sizeof gpu->error);
  else if (!gpu->error[0])
    strcpy(gpu->error,"wgpu compute device lost");
  return true;
}
static bool take_uncaptured(Compute *gpu) {
  if (gpu!=&tls_compute.gpu) return false;
  int st=atomic_load_explicit(&tls_compute.uncaptured,memory_order_acquire);
  if (!st) return false;
  if (!gpu->error[0]) {
    if (st==2 && tls_compute.uncaptured_msg[0])
      memcpy(gpu->error,tls_compute.uncaptured_msg,sizeof gpu->error);
    else
      strcpy(gpu->error,"wgpu: uncaptured compute error");
  }
  if (st==2) atomic_store_explicit(&tls_compute.uncaptured,0,memory_order_release);
  return true;
}
static void adapter(WGPURequestAdapterStatus st,WGPUAdapter a,WGPUStringView msg,void *ctx,void *) {
  Wait *w=ctx;
  w->adapter=a;
  finish(w,st==WGPURequestAdapterStatus_Success && a,msg,"no Vulkan compute adapter: ");
}
static void device(WGPURequestDeviceStatus st,WGPUDevice d,WGPUStringView msg,void *ctx,void *) {
  Wait *w=ctx;
  bool ok=st==WGPURequestDeviceStatus_Success && d;
  if (ok) w->gpu->device=d;
  else if (d) wgpuDeviceRelease(d);
  finish(w,ok,msg,"cannot create Vulkan compute device: ");
}
static void device_lost(WGPUDevice const *,WGPUDeviceLostReason reason,WGPUStringView m,void *ctx,void *) {
  if (reason==WGPUDeviceLostReason_Destroyed ||
      reason==WGPUDeviceLostReason_CallbackCancelled ||
      reason==WGPUDeviceLostReason_FailedCreation)
    return;
  ComputeSlot *slot=ctx;
  if (!slot) return;
  int expected=0;
  if (!atomic_compare_exchange_strong_explicit(&slot->lost,&expected,1,memory_order_acq_rel,memory_order_acquire))
    return;
  const char *prefix="wgpu compute device lost";
  size_t len=m.data ? (m.length==WGPU_STRLEN ? strlen(m.data) : m.length) : 0;
  if (len) {
    size_t max_msg=sizeof slot->lost_msg-strlen(prefix)-3;
    if (len>max_msg) len=max_msg;
    snprintf(slot->lost_msg,sizeof slot->lost_msg,"%s: %.*s",prefix,(int)len,m.data);
  } else {
    snprintf(slot->lost_msg,sizeof slot->lost_msg,"%s (reason=%u)",prefix,(unsigned)reason);
  }
  fprintf(stderr,"%s\n",slot->lost_msg);
  atomic_store_explicit(&slot->lost,2,memory_order_release);
}
static void uncaptured(WGPUDevice const *,WGPUErrorType type,WGPUStringView m,void *ctx,void *) {
  if (type==WGPUErrorType_NoError) return;
  size_t len=view_len(m);
  fprintf(stderr,"wgpu compute: %.*s\n",(int)(len<4096 ? len : 4096),m.data ? m.data : "");
  ComputeSlot *slot=ctx;
  if (!slot) return;
  int expected=0;
  if (!atomic_compare_exchange_strong_explicit(&slot->uncaptured,&expected,1,memory_order_acq_rel,memory_order_acquire))
    return;
  if (len) {
    size_t max_msg=sizeof slot->uncaptured_msg-7;
    if (len>max_msg) len=max_msg;
    snprintf(slot->uncaptured_msg,sizeof slot->uncaptured_msg,"wgpu: %.*s",(int)len,m.data);
  } else {
    snprintf(slot->uncaptured_msg,sizeof slot->uncaptured_msg,"wgpu: uncaptured error (type=%u)",(unsigned)type);
  }
  atomic_store_explicit(&slot->uncaptured,2,memory_order_release);
}
// Drain in-flight work and release per-thread child handles (LIFO) before
// destroying the device and instance so Vulkan driver background threads
// (such as shader-cache writers) finish before process/DSO teardown.
static void compute_shutdown_slot(ComputeSlot *slot) {
  if (!slot) return;
  Compute *g=&slot->gpu;
  if (!g->device && !g->queue && !g->instance && !slot->release_count) return;
  bool lost=is_lost(g);
  if (g->device && !lost) {
    wgpuDevicePoll(g->device,true,NULL);
    if (g->instance) wgpuInstanceProcessEvents(g->instance);
  }
  unsigned n=slot->release_count;
  slot->release_count=0;
  while (n>0) {
    void (*fn)(void)=slot->on_release[--n];
    slot->on_release[n]=NULL;
    if (fn) fn();
  }
  lost=lost || is_lost(g);
  if (g->device && !lost) {
    wgpuDevicePoll(g->device,true,NULL);
    if (g->instance) wgpuInstanceProcessEvents(g->instance);
  }
  if (g->queue) { wgpuQueueRelease(g->queue); g->queue=NULL; }
  if (g->device) {
    WGPUDevice dev=g->device;
    g->device=NULL;
    if (!lost) wgpuDeviceDestroy(dev);
    wgpuDeviceRelease(dev);
  }
  if (g->instance) {
    WGPUInstance inst=g->instance;
    g->instance=NULL;
    wgpuInstanceProcessEvents(inst);
    wgpuInstanceRelease(inst);
  }
  if (compute_key_ok && pthread_getspecific(compute_key)==slot)
    pthread_setspecific(compute_key,NULL);
}
static void compute_tls_drop(void *ptr) { compute_shutdown_slot(ptr); }
static void compute_atexit(void) { compute_shutdown_slot(&tls_compute); }
static void compute_init_teardown(void) {
  compute_key_ok=pthread_key_create(&compute_key,compute_tls_drop)==0;
  atexit(compute_atexit);
}
void bs_compute_on_release(void (*fn)(void)) {
  if (!fn) return;
  for (unsigned i=0;i<tls_compute.release_count;i++)
    if (tls_compute.on_release[i]==fn) return;
  if (tls_compute.release_count<MaxReleaseHooks)
    tls_compute.on_release[tls_compute.release_count++]=fn;
}
Compute *bs_compute(void) {
  Compute *g=&tls_compute.gpu;
  if (is_lost(g)) {
    compute_shutdown_slot(&tls_compute);
    return g;
  }
  if (g->device) {
    g->error[0]=0;
    int latched=2;
    atomic_compare_exchange_strong_explicit(&tls_compute.uncaptured,&latched,0,memory_order_acq_rel,memory_order_acquire);
    return g;
  }
  if (g->error[0]) return g;
  WGPUInstanceDescriptor desc;
  WGPUInstanceExtras extras;
  bs_configure_compute_instance(&desc,&extras,getenv("WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER"));
  g->instance=wgpuCreateInstance(&desc);
  if (!g->instance) { strcpy(g->error,"cannot initialize wgpu"); return g; }
  WGPURequestAdapterOptions options=WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  options.backendType=WGPUBackendType_Vulkan;
  options.powerPreference=WGPUPowerPreference_HighPerformance;
  Wait w={.gpu=g};
  WGPURequestAdapterCallbackInfo acb=WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  acb.mode=WGPUCallbackMode_AllowSpontaneous;
  acb.callback=adapter; acb.userdata1=&w;
  wgpuInstanceRequestAdapter(g->instance,&options,acb);
  if (!wait(&w)) goto done;
  WGPUAdapterInfo info=WGPU_ADAPTER_INFO_INIT;
  if (wgpuAdapterGetInfo(w.adapter,&info)==WGPUStatus_Success) {
    g->software=info.adapterType==WGPUAdapterType_CPU;
    // Cap device/description slices so the trailing ", type=%u" is never cut off.
    size_t dev_len=view_len(info.device),desc_len=view_len(info.description);
    if (dev_len>112) dev_len=112;
    if (desc_len>104) desc_len=104;
    snprintf(g->adapter,sizeof g->adapter,"%s %.*s (%.*s), type=%u%s",
             info.backendType==WGPUBackendType_Vulkan ? "Vulkan" : "wgpu",
             (int)dev_len,info.device.data ? info.device.data : "",
             (int)desc_len,info.description.data ? info.description.data : "",
             info.adapterType,g->software ? " CPU" : "");
    wgpuAdapterInfoFreeMembers(info);
    if (getenv("BLOODSHOT_GPU_INFO")) fprintf(stderr,"compute: %s\n",g->adapter);
  } else g->software=true;
  WGPUDeviceDescriptor dd=WGPU_DEVICE_DESCRIPTOR_INIT;
  WGPULimits supported=WGPU_LIMITS_INIT,required=WGPU_LIMITS_INIT;
  if (wgpuAdapterGetLimits(w.adapter,&supported)==WGPUStatus_Success) {
    uint32_t want=bs_clamp_max_texture_2d(supported.maxTextureDimension2D);
    if (want>BS_COMPUTE_BASE_TEXTURE_2D) {
      required.maxTextureDimension2D=want;
      dd.requiredLimits=&required;
    }
    uint64_t want_storage=bs_clamp_max_storage_bytes(supported.maxStorageBufferBindingSize,
                                                     supported.maxBufferSize);
    if (want_storage>BS_COMPUTE_BASE_STORAGE_BYTES) {
      required.maxStorageBufferBindingSize=want_storage;
      // Only raise maxBufferSize above WebGPU's 256 MiB baseline; passing a
      // smaller value lowers the device limit in wgpu-native.
      if (want_storage>BS_COMPUTE_BASE_BUFFER_BYTES)
        required.maxBufferSize=want_storage;
      dd.requiredLimits=&required;
    }
  }
  dd.deviceLostCallbackInfo.mode=WGPUCallbackMode_AllowSpontaneous;
  dd.deviceLostCallbackInfo.callback=device_lost;
  dd.deviceLostCallbackInfo.userdata1=&tls_compute;
  dd.uncapturedErrorCallbackInfo.callback=uncaptured;
  dd.uncapturedErrorCallbackInfo.userdata1=&tls_compute;
  WGPURequestDeviceCallbackInfo dcb=WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  dcb.mode=WGPUCallbackMode_AllowSpontaneous;
  dcb.callback=device; dcb.userdata1=&w;
  w.done=false;
  wgpuAdapterRequestDevice(w.adapter,&dd,dcb);
  if (wait(&w)) {
    g->queue=wgpuDeviceGetQueue(g->device);
    if (!g->queue) {
      wgpuDeviceRelease(g->device);
      g->device=NULL;
      strcpy(g->error,"cannot create Vulkan compute queue");
    }
  }
done:
  if (is_lost(g)) {
    if (g->queue) { wgpuQueueRelease(g->queue); g->queue=NULL; }
    if (g->device) { wgpuDeviceRelease(g->device); g->device=NULL; }
  }
  if (w.adapter) wgpuAdapterRelease(w.adapter);
  if (!g->device && g->instance) { wgpuInstanceRelease(g->instance); g->instance=NULL; }
  if (g->device) {
    pthread_once(&compute_once,compute_init_teardown);
    if (compute_key_ok) pthread_setspecific(compute_key,&tls_compute);
  }
  return g;
}
#else
static bool is_lost(Compute *) { return false; }
static bool take_uncaptured(Compute *) { return false; }
void bs_compute_on_release(void (*)(void)) {}
#endif
uint32_t bs_compute_max_texture_2d(void) {
  Compute *g=bs_compute();
  if (!g || !g->device || is_lost(g)) return 8192u;
  WGPULimits limits=WGPU_LIMITS_INIT;
  if (wgpuDeviceGetLimits(g->device,&limits)==WGPUStatus_Success &&
      limits.maxTextureDimension2D!=WGPU_LIMIT_U32_UNDEFINED &&
      limits.maxTextureDimension2D>8192u)
    return limits.maxTextureDimension2D;
  return 8192u;
}
static uint64_t device_storage_limit(Compute *g) {
  if (!g || !g->device || is_lost(g)) return BS_STORAGE_LIMIT;
  WGPULimits limits=WGPU_LIMITS_INIT;
  if (wgpuDeviceGetLimits(g->device,&limits)==WGPUStatus_Success)
    return bs_clamp_max_storage_bytes(limits.maxStorageBufferBindingSize,limits.maxBufferSize);
  return BS_STORAGE_LIMIT;
}
uint64_t bs_compute_max_storage_bytes(void) {
  return device_storage_limit(bs_compute());
}
static void checked(WGPUPopErrorScopeStatus status,WGPUErrorType type,WGPUStringView m,void *ctx,void *) {
  finish(ctx,status==WGPUPopErrorScopeStatus_Success && type==WGPUErrorType_NoError,m,"wgpu: ");
}
void bs_push(Compute *gpu) {
  if (!gpu || !gpu->device || is_lost(gpu)) return;
  wgpuDevicePushErrorScope(gpu->device,WGPUErrorFilter_OutOfMemory);
  wgpuDevicePushErrorScope(gpu->device,WGPUErrorFilter_Validation);
}
bool bs_pop(Compute *gpu) {
  if (!gpu || !gpu->device || is_lost(gpu)) return false;
  bool ok=true;
  for (int j=0;j<2;j++) {
    Wait w={.gpu=gpu,.poll=!gpu->instance};
    WGPUPopErrorScopeCallbackInfo cb=WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    cb.mode=WGPUCallbackMode_AllowSpontaneous;
    cb.callback=checked; cb.userdata1=&w;
    wgpuDevicePopErrorScope(gpu->device,cb);
    if (!wait(&w)) ok=false;
  }
  bool lost=is_lost(gpu);
  bool uncap=take_uncaptured(gpu);
  return ok && !lost && !uncap;
}
WGPUComputePipeline bs_pipeline(Compute *gpu,const WGPUShaderModuleDescriptor *md,const char *entry) {
  if (!gpu || !gpu->device || is_lost(gpu)) return NULL;
  bs_push(gpu);
  WGPUShaderModule m=wgpuDeviceCreateShaderModule(gpu->device,md);
  if (!bs_pop(gpu) || !m) { if (m) wgpuShaderModuleRelease(m); return NULL; }
  WGPUComputePipelineDescriptor pd=WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  pd.compute.module=m;
  if (entry) pd.compute.entryPoint=(WGPUStringView){entry,strlen(entry)};
  bs_push(gpu);
  WGPUComputePipeline pipe=wgpuDeviceCreateComputePipeline(gpu->device,&pd);
  wgpuShaderModuleRelease(m);
  if (!bs_pop(gpu)) { if (pipe) wgpuComputePipelineRelease(pipe); return NULL; }
  return pipe;
}
WGPUComputePipeline bs_wgsl(Compute *gpu,const char *source,const char *entry) {
  WGPUShaderSourceWGSL wgsl=WGPU_SHADER_SOURCE_WGSL_INIT;
  wgsl.code=(WGPUStringView){source,strlen(source)};
  WGPUShaderModuleDescriptor md=WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain=&wgsl.chain;
  return bs_pipeline(gpu,&md,entry);
}
void bs_release(Storage *b) {
  if (b->handle) wgpuBufferRelease(b->handle);
  *b=(Storage){0};
}
bool bs_reserve(Compute *gpu,Storage *buf,size_t n,WGPUBufferUsage usage) {
  if (!gpu || !gpu->device || is_lost(gpu)) return false;
  uint64_t limit=n>BS_STORAGE_LIMIT ? device_storage_limit(gpu) : BS_STORAGE_LIMIT;
  if (!n || (uint64_t)n>limit || (n&3)) {
    snprintf(gpu->error,sizeof gpu->error,
             "wgpu storage buffer outside aligned %llu MiB limit",
             (unsigned long long)(limit>>20));
    return false;
  }
  if (buf->size>=n) return true;
  WGPUBufferDescriptor bd=WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.size=n; bd.usage=usage;
  bs_push(gpu);
  WGPUBuffer b=wgpuDeviceCreateBuffer(gpu->device,&bd);
  if (!bs_pop(gpu) || !b) { if (b) wgpuBufferRelease(b); return false; }
  bs_release(buf);
  *buf=(Storage){b,n};
  return true;
}
bool bs_upload(Compute *gpu,Storage *b,const void *data,size_t n) {
  if (!bs_reserve(gpu,b,n,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst) || !gpu->queue) return false;
  wgpuQueueWriteBuffer(gpu->queue,b->handle,0,data,n);
  return true;
}
bool bs_dispatch(Compute *gpu,WGPUCommandEncoder enc,WGPUComputePipeline pipe,
                 const Binding *args,unsigned count,unsigned nx,unsigned ny,unsigned nz) {
  // Up to eight storage buffers and one batch uniform.
  if (count>9) return false;
  return bs_dispatch_mask(gpu,enc,pipe,args,(1u<<count)-1u,nx,ny,nz);
}
bool bs_dispatch_mask(Compute *gpu,WGPUCommandEncoder enc,WGPUComputePipeline pipe,
                      const Binding *args,unsigned mask,unsigned nx,unsigned ny,unsigned nz) {
  return bs_dispatch_inputs(gpu,enc,pipe,args,mask,NULL,nx,ny,nz);
}
bool bs_dispatch_inputs(Compute *gpu,WGPUCommandEncoder enc,WGPUComputePipeline pipe,
                        const Binding *args,unsigned mask,const Extras *extra,unsigned nx,unsigned ny,unsigned nz) {
  if (!gpu || !gpu->device || is_lost(gpu) || !pipe || !enc || (mask&~511u) || (mask && !args) || !nx || !ny || !nz || nx>65535 || ny>65535 || nz>65535)
    return false;
  WGPUBindGroupEntry entries[15];
  unsigned count=0;
  for (unsigned j=0;mask;j++,mask>>=1) {
    if (!(mask&1)) continue;
    if (!args[j].storage.handle || args[j].offset>=args[j].storage.size) return false;
    WGPUBindGroupEntry *item=entries+count++;
    *item=(WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
    item->binding=j;
    item->buffer=args[j].storage.handle;
    item->offset=args[j].offset;
    item->size=args[j].storage.size-args[j].offset;
  }
  if (extra) {
    if (extra->count>6) return false;
    memcpy(entries+count,extra->entries,extra->count*sizeof *entries);
    count+=extra->count;
  }
  WGPUBindGroupDescriptor bg=WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bg.layout=wgpuComputePipelineGetBindGroupLayout(pipe,0);
  if (!bg.layout) return false;
  bg.entries=entries; bg.entryCount=count;
  WGPUBindGroup group=wgpuDeviceCreateBindGroup(gpu->device,&bg);
  wgpuBindGroupLayoutRelease(bg.layout);
  if (!group) return false;
  WGPUComputePassEncoder pass=wgpuCommandEncoderBeginComputePass(enc,NULL);
  if (pass) {
    wgpuComputePassEncoderSetPipeline(pass,pipe);
    wgpuComputePassEncoderSetBindGroup(pass,0,group,0,NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass,nx,ny,nz);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
  }
  wgpuBindGroupRelease(group);
  return pass!=NULL;
}
static void mapped(WGPUMapAsyncStatus status,WGPUStringView msg,void *ctx,void *) {
  finish(ctx,status==WGPUMapAsyncStatus_Success,msg,"wgpu readback failed: ");
}
bool bs_read_rect(Compute *g,WGPUCommandEncoder enc,Storage from,Storage staging,void *result,
                  size_t row_bytes,size_t x_off,size_t y_off,size_t copy_bytes,unsigned rows) {
  if (!g || !g->device || !g->queue || is_lost(g) || !enc || !result || !rows || (copy_bytes&3) || (x_off&3) || (row_bytes&3) ||
      copy_bytes>row_bytes || x_off>row_bytes-copy_bytes) return false;
  if (copy_bytes && (size_t)rows>SIZE_MAX/copy_bytes) return false;
  size_t total=(size_t)rows*copy_bytes;
  if (row_bytes && (y_off>SIZE_MAX-rows || y_off+rows>SIZE_MAX/row_bytes)) return false;
  if ((y_off+rows)*row_bytes>from.size || total>staging.size ||
      (total && (!from.handle || !staging.handle))) return false;
  if (copy_bytes==row_bytes) {
    wgpuCommandEncoderCopyBufferToBuffer(enc,from.handle,y_off*row_bytes,staging.handle,0,total);
  } else if (total) {
    for (unsigned r=0;r<rows;r++)
      wgpuCommandEncoderCopyBufferToBuffer(enc,from.handle,(y_off+r)*row_bytes+x_off,
                                           staging.handle,(size_t)r*copy_bytes,copy_bytes);
  }
  WGPUCommandBuffer cb=wgpuCommandEncoderFinish(enc,NULL);
  if (!cb) {
    if (!g->error[0]) strcpy(g->error,"wgpu readback failed: cannot finish command encoder");
    return false;
  }
  wgpuQueueSubmit(g->queue,1,&cb);
  wgpuCommandBufferRelease(cb);
  Wait w={.gpu=g,.poll=true};
  WGPUBufferMapCallbackInfo mc=WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  // Loaned UI devices have no exposed instance; DevicePoll delivers
  // spontaneous callbacks without touching the offscreen compute device.
  mc.mode=g->instance ? WGPUCallbackMode_AllowProcessEvents : WGPUCallbackMode_AllowSpontaneous;
  mc.callback=mapped; mc.userdata1=&w;
  wgpuBufferMapAsync(staging.handle,WGPUMapMode_Read,0,total,mc);
  if (!wait(&w)) {
    if (w.ok) wgpuBufferUnmap(staging.handle);
    return false;
  }
  const uint8_t *p=wgpuBufferGetConstMappedRange(staging.handle,0,total);
  if (p) {
    uint8_t *dst=result;
    if (copy_bytes==row_bytes) memcpy(dst+y_off*row_bytes,p,total);
    else for (unsigned r=0;r<rows;r++)
      memcpy(dst+(y_off+r)*row_bytes+x_off,p+(size_t)r*copy_bytes,copy_bytes);
  } else if (!g->error[0]) {
    strcpy(g->error,"wgpu readback failed: null mapped range");
  }
  wgpuBufferUnmap(staging.handle);
  return p!=NULL && !is_lost(g);
}
bool bs_read(Compute *g,WGPUCommandEncoder enc,Storage from,Storage staging,void *result,size_t n) {
  return bs_read_rect(g,enc,from,staging,result,n,0,0,n,1);
}
