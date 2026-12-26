// Linux uses one offscreen Vulkan device. Windows borrows the canvas queue.
// Validation errors, including shader translation failures, go back to the
// requesting author. Do not continue with an invalid wgpu object.
#include "compute.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  Compute *gpu;
  WGPUAdapter adapter;
  atomic_bool done;
  bool ok,poll;
} Wait;

static void explain(Compute *g,WGPUStringView msg,const char *reason) {
  if (!g->error[0])
    snprintf(g->error,sizeof g->error,"%s%.*s",reason,
             (int)(msg.length<sizeof g->error ? msg.length : sizeof g->error),msg.data ? msg.data : "");
}
static void finish(Wait *w,bool ok,WGPUStringView msg,const char *reason) {
  w->ok=ok;
  if (!ok) explain(w->gpu,msg,reason);
  atomic_store_explicit(&w->done,true,memory_order_release);
}
static bool wait(Wait *w) {
  while (!atomic_load_explicit(&w->done,memory_order_acquire)) {
    if (w->poll) wgpuDevicePoll(w->gpu->device,true,NULL);
    if (w->gpu->instance) wgpuInstanceProcessEvents(w->gpu->instance);
  }
  return w->ok;
}
#ifndef _WIN32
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
static void uncaptured(WGPUDevice const *,WGPUErrorType,WGPUStringView m,void *,void *) {
  fprintf(stderr,"wgpu compute: %.*s\n",(int)m.length,m.data ? m.data : "");
}
Compute *bs_compute(void) {
  static _Thread_local Compute g;
  if (g.device) { g.error[0]=0; return &g; }
  if (g.error[0]) return &g;
  WGPUInstanceDescriptor desc=WGPU_INSTANCE_DESCRIPTOR_INIT;
  g.instance=wgpuCreateInstance(&desc);
  if (!g.instance) { strcpy(g.error,"cannot initialize wgpu"); return &g; }
  const bool show_info=getenv("BLOODSHOT_GPU_INFO")!=NULL;
  const char *idx_env=getenv("BLOODSHOT_VK_ADAPTER_INDEX");
  const char *req_gpu_env=getenv("BLOODSHOT_REQUIRE_GPU");
  const bool req_gpu=req_gpu_env && req_gpu_env[0]=='1' && req_gpu_env[1]=='\0';
  Wait w={.gpu=&g};
  if (idx_env && idx_env[0]) {
    char *endp=NULL;
    long want=strtol(idx_env,&endp,10);
    if (!endp || *endp!='\0' || want<0 || want>1024) {
      snprintf(g.error,sizeof g.error,"invalid BLOODSHOT_VK_ADAPTER_INDEX='%s'",idx_env);
      goto done;
    }
    WGPUInstanceEnumerateAdapterOptions eopts={.nextInChain=NULL,.backends=WGPUInstanceBackend_Vulkan};
    size_t count=wgpuInstanceEnumerateAdapters(g.instance,&eopts,NULL);
    if (!count) { strcpy(g.error,"no Vulkan adapters enumerated"); goto done; }
    WGPUAdapter *list=calloc(count,sizeof *list);
    if (!list) { strcpy(g.error,"cannot allocate Vulkan adapter list"); goto done; }
    size_t got=wgpuInstanceEnumerateAdapters(g.instance,&eopts,list);
    if (show_info) {
      for (size_t i=0;i<got;i++) {
        WGPUAdapterInfo ai=WGPU_ADAPTER_INFO_INIT;
        if (wgpuAdapterGetInfo(list[i],&ai)==WGPUStatus_Success) {
          fprintf(stderr,"compute: adapter[%zu] %.*s (%.*s) type=%u%s\n",i,
                  (int)ai.device.length,ai.device.data ? ai.device.data : "",
                  (int)ai.description.length,ai.description.data ? ai.description.data : "",
                  ai.adapterType,ai.adapterType==WGPUAdapterType_CPU ? " CPU" : "");
          wgpuAdapterInfoFreeMembers(ai);
        }
      }
    }
    if ((size_t)want<got) {
      w.adapter=list[want];
      list[want]=NULL;
    } else {
      snprintf(g.error,sizeof g.error,"BLOODSHOT_VK_ADAPTER_INDEX=%ld out of range (found %zu Vulkan adapter(s))",want,got);
    }
    for (size_t i=0;i<got;i++) if (list[i]) wgpuAdapterRelease(list[i]);
    free(list);
    if (!w.adapter) goto done;
  } else {
    WGPURequestAdapterOptions options=WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.backendType=WGPUBackendType_Vulkan;
    options.powerPreference=WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo acb=WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    acb.mode=WGPUCallbackMode_AllowSpontaneous;
    acb.callback=adapter; acb.userdata1=&w;
    wgpuInstanceRequestAdapter(g.instance,&options,acb);
    if (!wait(&w)) goto done;
  }
  WGPUAdapterInfo info=WGPU_ADAPTER_INFO_INIT;
  if (wgpuAdapterGetInfo(w.adapter,&info)==WGPUStatus_Success) {
    g.software=info.adapterType==WGPUAdapterType_CPU;
    bool rq=wgpuAdapterHasFeature(w.adapter,(WGPUFeatureName)WGPUNativeFeature_RayQuery)!=0;
    snprintf(g.adapter,sizeof g.adapter,"%s %.*s (%.*s), type=%u%s, ray_query=%d",
             info.backendType==WGPUBackendType_Vulkan ? "Vulkan" : "wgpu",
             (int)info.device.length,info.device.data ? info.device.data : "",
             (int)info.description.length,info.description.data ? info.description.data : "",
             info.adapterType,g.software ? " CPU" : "",rq ? 1 : 0);
    wgpuAdapterInfoFreeMembers(info);
    if (show_info) fprintf(stderr,"compute: %s\n",g.adapter);
  } else g.software=true;
  if (req_gpu && g.software) {
    snprintf(g.error,sizeof g.error,"BLOODSHOT_REQUIRE_GPU=1 refused CPU/software Vulkan adapter: %s",g.adapter);
    goto done;
  }
  WGPUDeviceDescriptor dd=WGPU_DEVICE_DESCRIPTOR_INIT;
  dd.uncapturedErrorCallbackInfo.callback=uncaptured;
  WGPURequestDeviceCallbackInfo dcb=WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  dcb.mode=WGPUCallbackMode_AllowSpontaneous;
  dcb.callback=device; dcb.userdata1=&w;
  w.done=false;
  wgpuAdapterRequestDevice(w.adapter,&dd,dcb);
  if (wait(&w)) {
    g.queue=wgpuDeviceGetQueue(g.device);
    if (!g.queue) {
      wgpuDeviceRelease(g.device);
      g.device=NULL;
      strcpy(g.error,"cannot create Vulkan compute queue");
    }
  }
done:
  if (w.adapter) wgpuAdapterRelease(w.adapter);
  if (!g.device && g.instance) { wgpuInstanceRelease(g.instance); g.instance=NULL; }
  return &g;
}

#endif
static void checked(WGPUPopErrorScopeStatus status,WGPUErrorType type,WGPUStringView m,void *ctx,void *) {
  finish(ctx,status==WGPUPopErrorScopeStatus_Success && type==WGPUErrorType_NoError,m,"wgpu: ");
}
void bs_push(Compute *gpu) {
  wgpuDevicePushErrorScope(gpu->device,WGPUErrorFilter_OutOfMemory);
  wgpuDevicePushErrorScope(gpu->device,WGPUErrorFilter_Validation);
}
bool bs_pop(Compute *gpu) {
  bool ok=true;
  for (int j=0;j<2;j++) {
    Wait w={.gpu=gpu,.poll=!gpu->instance};
    WGPUPopErrorScopeCallbackInfo cb=WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    cb.mode=WGPUCallbackMode_AllowSpontaneous;
    cb.callback=checked; cb.userdata1=&w;
    wgpuDevicePopErrorScope(gpu->device,cb);
    if (!wait(&w)) ok=false;
  }
  return ok;
}
WGPUComputePipeline bs_pipeline(Compute *gpu,const WGPUShaderModuleDescriptor *md,const char *entry) {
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
  if (!n || n>BS_STORAGE_LIMIT || (n&3)) {
    strcpy(gpu->error,"wgpu storage buffer outside aligned 128 MiB limit");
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
  if (!bs_reserve(gpu,b,n,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst)) return false;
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
  if (!gpu || !pipe || !enc || (mask&~511u) || (mask && !args) || !nx || !ny || !nz || nx>65535 || ny>65535 || nz>65535)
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
  if (!g || !enc || !result || !rows || (copy_bytes&3) || (x_off&3) || (row_bytes&3) ||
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
  if (!cb) return false;
  wgpuQueueSubmit(g->queue,1,&cb);
  wgpuCommandBufferRelease(cb);
  Wait w={.gpu=g,.poll=true};
  WGPUBufferMapCallbackInfo mc=WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  // Loaned UI devices have no exposed instance; DevicePoll delivers
  // spontaneous callbacks without touching the offscreen compute device.
  mc.mode=g->instance ? WGPUCallbackMode_AllowProcessEvents : WGPUCallbackMode_AllowSpontaneous;
  mc.callback=mapped; mc.userdata1=&w;
  wgpuBufferMapAsync(staging.handle,WGPUMapMode_Read,0,total,mc);
  if (!wait(&w)) return false;
  const uint8_t *p=wgpuBufferGetConstMappedRange(staging.handle,0,total);
  if (p) {
    uint8_t *dst=result;
    if (copy_bytes==row_bytes) memcpy(dst+y_off*row_bytes,p,total);
    else for (unsigned r=0;r<rows;r++)
      memcpy(dst+(y_off+r)*row_bytes+x_off,p+(size_t)r*copy_bytes,copy_bytes);
  }
  wgpuBufferUnmap(staging.handle);
  return p!=NULL;
}
bool bs_read(Compute *g,WGPUCommandEncoder enc,Storage from,Storage staging,void *result,size_t n) {
  return bs_read_rect(g,enc,from,staging,result,n,0,0,n,1);
}
