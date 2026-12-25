// The Windows bridge from pkg/ui/win to wgpu-native v29.
//
// pkg/ui/win draws its headless frame through D3D12 and lends only a CPU
// readback (ui_gpu_read_pixels / blood_ui_read_pixels). The shared WGSL post
// passes (shutter resolve, warp, geometry, custom kernels) need a wgpu texture,
// so every UI flush crosses CPU memory once in and once out:
//
//   UI flush -> tight BGRA8 -> padded (256 B) rows -> offscreen sRGB texture
//   -> geometry + WGSL passes -> texture -> padded buffer -> tight BGRA8 rows
//
// win_arm remembers that a pass is owed; bloodshot_canvas_ui_done (called
// right after every flush) runs it, because D3D12 has no in-submit post hook.
// One wgpu device and queue live for the thread; textures and readback buffers
// follow the canvas size.
//
// bs_win_wgpu lends that device and queue to linux/custom.c, which compiles
// and dispatches stamp kernels on the same queue. Borrowed until reset.
#pragma once
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#include "../mac/err_shared.h"
#include "png_write.h"

static bool prepare(WGPUDevice device, uint32_t w, uint32_t h);
static void draw(void *ctx, void *device, void *encoder, void *target,
                 uint32_t w, uint32_t h);
static uint64_t pixels(uint8_t *out, uint64_t n);
uint64_t bloodshot_canvas_read_bgra(uint8_t *out, uint64_t n, uint32_t w,
                                       uint32_t h);

typedef struct {
  WGPUInstance instance;
  WGPUDevice device;
  WGPUQueue queue;
  WGPUTexture texture;
  WGPUBuffer read;
  uint64_t read_size;
  uint8_t *ui; // the flush that armed a pass, kept for canvas_ui_done
  uint64_t ui_len;
  uint8_t *pad, *linear;
  uint64_t pad_len, linear_len;
  uint32_t w, h;
  bool armed;
} WinBridge;
static _Thread_local WinBridge win;

static void win_message(char *dst, size_t cap, WGPUStringView s) {
  size_t n = s.length == WGPU_STRLEN ? (s.data ? strlen(s.data) : 0) : s.length;
  if (!s.data)
    n = 0;
  if (n >= cap)
    n = cap - 1;
  if (n)
    memcpy(dst, s.data, n);
  dst[n] = 0;
}
static void win_lost(WGPUDevice const *device, WGPUDeviceLostReason reason,
                     WGPUStringView message, void *a, void *b) {
  (void)device;
  (void)reason;
  (void)a;
  (void)b;
  bs_err_set(frame.error, sizeof frame.error, "Windows wgpu device lost");
  if (message.data && message.length != 0)
    win_message(frame.error, sizeof frame.error, message);
}
static void win_uncaptured(WGPUDevice const *device, WGPUErrorType type,
                           WGPUStringView message, void *a, void *b) {
  (void)device;
  (void)type;
  (void)a;
  (void)b;
  if (message.data && message.length != 0)
    win_message(frame.error, sizeof frame.error, message);
}
typedef struct {
  WGPUAdapter adapter;
  WGPUDevice device;
  char error[BS_ERROR_CAP];
  bool mapped;
  _Atomic int state; // 0 pending, 1 done (waiter owns), 2 abandoned (callback owns)
} WinRequest;
static void win_adapter_done(WGPURequestAdapterStatus status,
                             WGPUAdapter adapter, WGPUStringView message,
                             void *userdata, void *unused) {
  (void)unused;
  WinRequest *r = userdata;
  if (status == WGPURequestAdapterStatus_Success)
    r->adapter = adapter;
  else {
    win_message(r->error, sizeof r->error, message);
    if (adapter)
      wgpuAdapterRelease(adapter);
  }
  int expected = 0;
  if (!atomic_compare_exchange_strong(&r->state, &expected, 1)) {
    if (r->adapter)
      wgpuAdapterRelease(r->adapter);
    free(r);
  }
}
static void win_device_done(WGPURequestDeviceStatus status, WGPUDevice device,
                            WGPUStringView message, void *userdata,
                            void *unused) {
  (void)unused;
  WinRequest *r = userdata;
  if (status == WGPURequestDeviceStatus_Success)
    r->device = device;
  else {
    win_message(r->error, sizeof r->error, message);
    if (device)
      wgpuDeviceRelease(device);
  }
  int expected = 0;
  if (!atomic_compare_exchange_strong(&r->state, &expected, 1)) {
    if (r->device)
      wgpuDeviceRelease(r->device);
    free(r);
  }
}
// wgpu-native v29 leaves wgpuInstanceWaitAny unimplemented; AllowProcessEvents
// callbacks fire from wgpuInstanceProcessEvents. On timeout, transfer ownership
// of the heap-allocated request to the pending callback instead of dangling.
static bool win_wait(WinRequest *r, bool poll) {
  if (atomic_load(&r->state) == 0) {
    uint64_t start = GetTickCount64();
    for (;;) {
      uint64_t elapsed = GetTickCount64() - start;
      if (elapsed >= 30000) break;
      if (poll && win.device) wgpuDevicePoll(win.device, false, NULL);
      wgpuInstanceProcessEvents(win.instance);
      if (atomic_load(&r->state) != 0) break;
      if (elapsed >= 2) Sleep(1);
    }
  }
  int expected = 0;
  return !atomic_compare_exchange_strong(&r->state, &expected, 2);
}
static WGPUAdapter win_request_adapter(WGPUBackendType backend) {
  WinRequest *r = calloc(1, sizeof *r);
  if (!r)
    return NULL;
  WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  options.backendType = backend;
  options.powerPreference = WGPUPowerPreference_HighPerformance;
  WGPURequestAdapterCallbackInfo callback =
      WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_AllowProcessEvents;
  callback.callback = win_adapter_done;
  callback.userdata1 = r;
  wgpuInstanceRequestAdapter(win.instance, &options, callback);
  if (!win_wait(r, false))
    return NULL;
  WGPUAdapter adapter = r->adapter;
  free(r);
  return adapter;
}
static bool win_ensure(void) {
  if (win.device && win.queue)
    return true;
  if (!win.instance) {
    WGPUInstanceDescriptor descriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
    win.instance = wgpuCreateInstance(&descriptor);
    if (!win.instance) {
      bs_err_set(frame.error, sizeof frame.error,
                 "cannot create a wgpu-native instance");
      return false;
    }
  }
  WGPUAdapter adapter = win_request_adapter(WGPUBackendType_D3D12);
  if (!adapter)
    adapter = win_request_adapter(WGPUBackendType_Undefined);
  if (!adapter) {
    bs_err_set(frame.error, sizeof frame.error,
               "no D3D12 or fallback wgpu adapter");
    return false;
  }
  WinRequest *r = calloc(1, sizeof *r);
  if (!r) {
    wgpuAdapterRelease(adapter);
    bs_err_set(frame.error, sizeof frame.error,
               "cannot allocate a wgpu-native device request");
    return false;
  }
  WGPUDeviceDescriptor descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
  WGPUDeviceLostCallbackInfo lost = WGPU_DEVICE_LOST_CALLBACK_INFO_INIT;
  lost.mode = WGPUCallbackMode_AllowProcessEvents;
  lost.callback = win_lost;
  descriptor.deviceLostCallbackInfo = lost;
  WGPUUncapturedErrorCallbackInfo error =
      WGPU_UNCAPTURED_ERROR_CALLBACK_INFO_INIT;
  error.callback = win_uncaptured;
  descriptor.uncapturedErrorCallbackInfo = error;
  WGPURequestDeviceCallbackInfo callback =
      WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_AllowProcessEvents;
  callback.callback = win_device_done;
  callback.userdata1 = r;
  wgpuAdapterRequestDevice(adapter, &descriptor, callback);
  bool ok = win_wait(r, false);
  wgpuAdapterRelease(adapter);
  if (!ok) {
    bs_err_set(frame.error, sizeof frame.error,
               "timed out waiting for a wgpu-native device");
    return false;
  }
  WGPUDevice device = r->device;
  if (!device) {
    bs_err_set(frame.error, sizeof frame.error,
               r->error[0] ? r->error : "cannot create a wgpu-native device");
    free(r);
    return false;
  }
  free(r);
  WGPUQueue queue = wgpuDeviceGetQueue(device);
  if (!queue) {
    wgpuDeviceRelease(device);
    bs_err_set(frame.error, sizeof frame.error,
               "cannot obtain a wgpu-native device queue");
    return false;
  }
  win.device = device;
  win.queue = queue;
  return true;
}
// Borrowed by linux/custom.c for the project's rectangular stamp kernels.
bool bs_win_wgpu(WGPUDevice *device, WGPUQueue *queue) {
  if (!win_ensure())
    return false;
  if (device)
    *device = win.device;
  if (queue)
    *queue = win.queue;
  return true;
}
static void win_release_frame(void) {
  if (win.texture)
    wgpuTextureRelease(win.texture);
  if (win.read)
    wgpuBufferRelease(win.read);
  free(win.ui);
  free(win.pad);
  free(win.linear);
  win.texture = NULL;
  win.read = NULL;
  win.ui = win.pad = win.linear = NULL;
  win.read_size = win.ui_len = win.pad_len = win.linear_len = 0;
  win.w = win.h = 0;
  win.armed = false;
}
static bool win_target(uint32_t w, uint32_t h) {
  if (win.texture && win.w == w && win.h == h)
    return true;
  win_release_frame();
  WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
  descriptor.size = (WGPUExtent3D){w, h, 1};
  descriptor.format = WGPUTextureFormat_BGRA8UnormSrgb;
  descriptor.usage = WGPUTextureUsage_TextureBinding |
                     WGPUTextureUsage_CopyDst | WGPUTextureUsage_CopySrc |
                     WGPUTextureUsage_RenderAttachment;
  descriptor.dimension = WGPUTextureDimension_2D;
  descriptor.mipLevelCount = 1;
  descriptor.sampleCount = 1;
  win.texture = wgpuDeviceCreateTexture(win.device, &descriptor);
  if (!win.texture) {
    bs_err_set(frame.error, sizeof frame.error,
               "cannot create the Windows canvas texture");
    return false;
  }
  win.w = w;
  win.h = h;
  return true;
}
static uint32_t win_stride(uint32_t w) { return (4u * w + 255u) & ~255u; }
static bool win_upload(const uint8_t *px, uint32_t w, uint32_t h) {
  if (w > (UINT32_MAX - 255u) / 4u) return false;
  uint32_t stride = win_stride(w), tight = 4u * w;
  uint64_t bytes = (uint64_t)stride * h;
  if (bytes > (uint64_t)SIZE_MAX) return false;
  const uint8_t *src = px;
  if (stride != tight) {
    if (win.pad_len < bytes) {
      uint8_t *next = realloc(win.pad, (size_t)bytes);
      if (!next) {
        bs_err_set(frame.error, sizeof frame.error,
                   "cannot stage a Windows canvas upload");
        return false;
      }
      win.pad = next;
      win.pad_len = bytes;
    }
    for (uint32_t y = 0; y < h; y++)
      memcpy(win.pad + (size_t)y * stride, px + (size_t)y * tight, tight);
    src = win.pad;
  }
  WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  dst.texture = win.texture;
  WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  layout.bytesPerRow = stride;
  layout.rowsPerImage = h;
  WGPUExtent3D size = {w, h, 1};
  wgpuQueueWriteTexture(win.queue, &dst, src, (size_t)bytes, &layout, &size);
  return true;
}
static bool win_submit(void) {
  WGPUCommandEncoder encoder =
      wgpuDeviceCreateCommandEncoder(win.device, NULL);
  if (!encoder) {
    bs_err_set(frame.error, sizeof frame.error,
               "cannot create the Windows canvas encoder");
    return false;
  }
  draw(NULL, win.device, encoder, win.texture, frame.w, frame.h);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuCommandEncoderRelease(encoder);
  if (commands) {
    wgpuQueueSubmit(win.queue, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuDevicePoll(win.device, false, NULL);
  } else if (!frame.error[0]) {
    bs_err_set(frame.error, sizeof frame.error,
               "cannot finish the Windows canvas commands");
  }
  return frame.error[0] == 0;
}
static bool win_pump(void) {
  if (!win.armed)
    return true;
  win.armed = false;
  if (!win_ensure() || !prepare(win.device, frame.w, frame.h))
    return false;
  // Surface a shader or pipeline error the arm's first prepare recorded before
  // it is cleared.
  wgpuDevicePoll(win.device, false, NULL);
  if (frame.error[0])
    return false;
  uint64_t n = 4ull * frame.w * frame.h;
  if (!win_target(frame.w, frame.h)) return false;
  if (win.ui_len < n) {
    uint8_t *next = realloc(win.ui, n);
    if (!next) {
      bs_err_set(frame.error, sizeof frame.error, "cannot allocate Windows UI readback");
      return false;
    }
    win.ui = next;
    win.ui_len = n;
  }
  if (pixels(win.ui, n) != n) {
    bs_err_set(frame.error, sizeof frame.error, "cannot read back the Windows UI frame");
    return false;
  }
  if (!win_upload(win.ui, frame.w, frame.h))
    return false;
  return win_submit();
}
// A headless pass is owed to the next UI flush; run it from canvas_ui_done.
static bool win_arm(void) {
  win.armed = win_ensure() && prepare(win.device, frame.w, frame.h);
  return win.armed;
}
static void win_disarm(void) { win.armed = false; }
static void win_mapped(WGPUMapAsyncStatus status, WGPUStringView message,
                       void *userdata, void *unused) {
  (void)message;
  (void)unused;
  WinRequest *r = userdata;
  r->mapped = status == WGPUMapAsyncStatus_Success;
  int expected = 0;
  if (!atomic_compare_exchange_strong(&r->state, &expected, 1))
    free(r);
}
static bool win_read(uint8_t *out, uint64_t n, uint32_t w, uint32_t h) {
  if (!out || !w || !h || w > (UINT32_MAX - 255u) / 4u || !win.texture ||
      win.w != w || win.h != h || (uint64_t)w * h > n / 4u || !win_ensure())
    return false;
  uint32_t stride = win_stride(w);
  uint64_t size = (uint64_t)stride * h;
  if (size > (uint64_t)SIZE_MAX)
    return false;
  if (!win.read || win.read_size < size) {
    if (win.read)
      wgpuBufferRelease(win.read);
    WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
    descriptor.size = size;
    descriptor.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    win.read = wgpuDeviceCreateBuffer(win.device, &descriptor);
    win.read_size = win.read ? size : 0;
    if (!win.read) {
      bs_err_set(frame.error, sizeof frame.error,
                 "cannot create the Windows readback buffer");
      return false;
    }
  }
  WGPUCommandEncoder encoder =
      wgpuDeviceCreateCommandEncoder(win.device, NULL);
  if (!encoder)
    return false;
  WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  src.texture = win.texture;
  WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  dst.buffer = win.read;
  dst.layout.bytesPerRow = stride;
  dst.layout.rowsPerImage = h;
  WGPUExtent3D extent = {w, h, 1};
  wgpuCommandEncoderCopyTextureToBuffer(encoder, &src, &dst, &extent);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuCommandEncoderRelease(encoder);
  if (!commands)
    return false;
  wgpuQueueSubmit(win.queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  WinRequest *r = calloc(1, sizeof *r);
  if (!r)
    return false;
  WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_AllowProcessEvents;
  callback.callback = win_mapped;
  callback.userdata1 = r;
  wgpuBufferMapAsync(win.read, WGPUMapMode_Read, 0, size, callback);
  if (!win_wait(r, true)) {
    wgpuBufferRelease(win.read);
    win.read = NULL;
    win.read_size = 0;
    return false;
  }
  bool ok = r->mapped;
  free(r);
  if (!ok)
    return false;
  const uint8_t *map = wgpuBufferGetConstMappedRange(win.read, 0, (size_t)size);
  if (!map) {
    wgpuBufferUnmap(win.read);
    return false;
  }
  for (uint32_t y = 0; y < h; y++)
    memcpy(out + (size_t)y * 4u * w, map + (size_t)y * stride, (size_t)4u * w);
  wgpuBufferUnmap(win.read);
  return true;
}
static uint64_t win_save_png(const char *path) {
  uint64_t n = 4ull * frame.w * frame.h;
  uint8_t *px = malloc(n);
  bool ok = px && frame.w && frame.h &&
            bloodshot_canvas_read_bgra(px, n, frame.w, frame.h) &&
            win_png(path, px, frame.w, frame.h);
  free(px);
  return ok ? 1 : 0;
}
#endif