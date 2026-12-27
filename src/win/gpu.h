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
// bs_win_wgpu and bs_win_wgpu_borrow lend that device, queue, instance, and
// adapter metadata to win/custom.c, which compiles and dispatches stamp and
// compute kernels on the same queue. Borrowed until reset.
#pragma once
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#include "../mac/err_shared.h"
#include "png_write.h"

static void draw(void *ctx, void *device, void *encoder, void *target,
                 uint32_t w, uint32_t h);
static uint64_t win_ui_pixels(uint8_t *out, uint64_t n);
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
  uint8_t *pad;
  uint64_t pad_len;
  uint32_t w, h;
  unsigned owner;
  bool software, fxc, logged;
  char adapter[256];
} WinBridge;
static _Thread_local WinBridge win = {.owner = UINT_MAX};

static size_t win_view_len(WGPUStringView s, size_t limit) {
  if (!s.data) return 0;
  size_t n = s.length == WGPU_STRLEN ? strnlen(s.data, limit) : s.length;
  return n < limit ? n : limit;
}
static void win_message(char *dst, size_t cap, WGPUStringView s) {
  if (!cap) return;
  size_t n = win_view_len(s, cap - 1);
  if (n) memcpy(dst, s.data, n);
  dst[n] = 0;
}
static void win_lost(WGPUDevice const *device, WGPUDeviceLostReason reason,
                     WGPUStringView message, void *a, void *b) {
  (void)device; (void)a; (void)b;
  if (reason == WGPUDeviceLostReason_Destroyed ||
      reason == WGPUDeviceLostReason_CallbackCancelled)
    return;
  bs_err_set(frame.error, sizeof frame.error, "Windows wgpu device lost");
  if (message.data && message.length != 0)
    win_message(frame.error, sizeof frame.error, message);
}
static void win_uncaptured(WGPUDevice const *device, WGPUErrorType type,
                           WGPUStringView message, void *a, void *b) {
  (void)device; (void)type; (void)a; (void)b;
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
  if (status == WGPURequestAdapterStatus_Success) {
    r->adapter = adapter;
  } else {
    win_message(r->error, sizeof r->error, message);
    if (adapter) wgpuAdapterRelease(adapter);
  }
  int expected = 0;
  if (!atomic_compare_exchange_strong(&r->state, &expected, 1)) {
    if (r->adapter) wgpuAdapterRelease(r->adapter);
    free(r);
  }
}
static void win_device_done(WGPURequestDeviceStatus status, WGPUDevice device,
                            WGPUStringView message, void *userdata,
                            void *unused) {
  (void)unused;
  WinRequest *r = userdata;
  if (status == WGPURequestDeviceStatus_Success) {
    r->device = device;
  } else {
    win_message(r->error, sizeof r->error, message);
    if (device) wgpuDeviceRelease(device);
  }
  int expected = 0;
  if (!atomic_compare_exchange_strong(&r->state, &expected, 1)) {
    if (r->device) wgpuDeviceRelease(r->device);
    free(r);
  }
}
// wgpu-native v29 leaves wgpuInstanceWaitAny unimplemented; AllowProcessEvents
// callbacks fire from wgpuInstanceProcessEvents. On timeout, transfer ownership
// of the heap-allocated request to the pending callback instead of dangling.
static bool win_wait(WGPUInstance instance, WGPUDevice device, WinRequest *r, bool poll) {
  if (atomic_load(&r->state) == 0) {
    uint64_t start = GetTickCount64();
    for (uint32_t spins = 0;; spins++) {
      uint64_t elapsed = GetTickCount64() - start;
      if (elapsed >= 30000) break;
      if (poll && device) wgpuDevicePoll(device, false, NULL);
      if (instance) wgpuInstanceProcessEvents(instance);
      if (atomic_load(&r->state) != 0) break;
      if (elapsed >= 2 || spins >= 64) Sleep(1);
    }
  }
  int expected = 0;
  return !atomic_compare_exchange_strong(&r->state, &expected, 2);
}
typedef enum { WinBackend_Auto, WinBackend_Vulkan, WinBackend_D3D12 } WinBackendMode;
typedef struct {
  WGPUInstance instance;
  WGPUAdapter adapter;
  WGPUBackendType backend;
  bool software, dxc;
  int rank; // 3 discrete, 2 integrated, 1 unknown, 0 CPU/software
  char label[256];
} WinCandidate;
static const char *win_backend_name(WGPUBackendType backend) {
  if (backend == WGPUBackendType_Vulkan) return "Vulkan";
  if (backend == WGPUBackendType_D3D12) return "D3D12";
  return "wgpu";
}
static bool win_parse_backend(WinBackendMode *mode) {
  const char *env = getenv("BLOODSHOT_WGPU_BACKEND");
  if (!env || !env[0] || _stricmp(env, "auto") == 0) { *mode = WinBackend_Auto; return true; }
  if (_stricmp(env, "vulkan") == 0) { *mode = WinBackend_Vulkan; return true; }
  if (_stricmp(env, "d3d12") == 0) { *mode = WinBackend_D3D12; return true; }
  char msg[BS_ERROR_CAP];
  snprintf(msg, sizeof msg,
           "BLOODSHOT_WGPU_BACKEND must be auto, vulkan or d3d12 (got '%.64s')", env);
  bs_err_set(frame.error, sizeof frame.error, msg);
  return false;
}
static bool win_try_dxc_dir(const wchar_t *dir, size_t len, char *out, size_t cap) {
  if (!dir || !out || cap < 2) return false;
  if (len >= 2 && dir[0] == L'"' && dir[len - 1] == L'"') { dir++; len -= 2; }
  // Require an absolute drive or UNC path so a relative PATH entry or the
  // current working directory cannot redirect dxcompiler.dll loading.
  bool drive = len >= 3 &&
               ((dir[0] >= L'A' && dir[0] <= L'Z') || (dir[0] >= L'a' && dir[0] <= L'z')) &&
               dir[1] == L':' && (dir[2] == L'\\' || dir[2] == L'/');
  bool unc = len >= 3 && dir[0] == L'\\' && dir[1] == L'\\' &&
             dir[2] != L'\\' && dir[2] != L'/';
  if (!drive && !unc) return false;
  while (len > 0 && (dir[len - 1] == L'\\' || dir[len - 1] == L'/')) len--;
  if (len < 2) return false;
  static const wchar_t name[] = L"\\dxcompiler.dll";
  size_t name_len = sizeof name / sizeof name[0] - 1;
  if (len > BS_MEDIA_WIDE_MAX - 1 - name_len) return false;
  wchar_t full[BS_MEDIA_WIDE_MAX];
  memcpy(full, dir, len * sizeof(wchar_t));
  memcpy(full + len, name, (name_len + 1) * sizeof(wchar_t));
  DWORD attr = GetFileAttributesW(full);
  if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY)) return false;
  int dst_cap = cap > (size_t)INT_MAX ? INT_MAX : (int)cap;
  return WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, full, -1, out, dst_cap, NULL, NULL) > 1;
}
static bool win_find_dxc(char *out, size_t cap) {
  wchar_t buf[BS_MEDIA_WIDE_MAX];
  DWORD n = GetModuleFileNameW(NULL, buf, BS_MEDIA_WIDE_MAX);
  if (n > 0 && n < BS_MEDIA_WIDE_MAX) {
    size_t d = n;
    while (d > 0 && buf[d - 1] != L'\\' && buf[d - 1] != L'/') d--;
    if (d > 0 && win_try_dxc_dir(buf, d, out, cap)) return true;
  }
  n = GetSystemDirectoryW(buf, BS_MEDIA_WIDE_MAX);
  if (n > 0 && n < BS_MEDIA_WIDE_MAX && win_try_dxc_dir(buf, n, out, cap)) return true;
  DWORD need = GetEnvironmentVariableW(L"PATH", NULL, 0);
  if (need <= 1) return false;
  wchar_t *env = malloc((size_t)need * sizeof *env);
  if (!env) return false;
  DWORD got = GetEnvironmentVariableW(L"PATH", env, need);
  bool found = false;
  if (got > 0 && got < need) {
    for (const wchar_t *p = env, *end = env + got; p < end && !found;) {
      const wchar_t *semi = p;
      while (semi < end && *semi != L';') semi++;
      found = win_try_dxc_dir(p, (size_t)(semi - p), out, cap);
      p = semi < end ? semi + 1 : end;
    }
  }
  free(env);
  return found;
}
static void win_candidate_release(WinCandidate *c) {
  if (c->adapter) wgpuAdapterRelease(c->adapter);
  if (c->instance) wgpuInstanceRelease(c->instance);
  c->adapter = NULL;
  c->instance = NULL;
}
static WGPUInstance win_create_instance(WGPUInstanceBackend backends,
                                        WGPUDx12Compiler compiler, const char *dxc_path) {
  WGPUInstanceExtras extras = {0};
  extras.chain.sType = (WGPUSType)WGPUSType_InstanceExtras;
  extras.backends = backends;
  extras.flags = WGPUInstanceFlag_Default;
  extras.dxcMaxShaderModel = WGPUDxcMaxShaderModel_V6_0;
  // wgpu-native v29.0.1.1 panics when Dxc is paired with a NULL/WGPU_STRLEN
  // dxcPath because it selects the disabled static-dxc path; require a path.
  if (compiler == WGPUDx12Compiler_Dxc && dxc_path && dxc_path[0]) {
    extras.dx12ShaderCompiler = WGPUDx12Compiler_Dxc;
    extras.dxcPath = (WGPUStringView){dxc_path, strlen(dxc_path)};
  } else {
    extras.dx12ShaderCompiler =
        compiler == WGPUDx12Compiler_Dxc ? WGPUDx12Compiler_Fxc : compiler;
    extras.dxcPath = (WGPUStringView){NULL, WGPU_STRLEN};
  }
  WGPUInstanceDescriptor descriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
  descriptor.nextInChain = &extras.chain;
  return wgpuCreateInstance(&descriptor);
}
static WGPUAdapter win_request_adapter(WGPUInstance instance, WGPUBackendType backend,
                                       char *err, size_t err_cap) {
  WinRequest *r = calloc(1, sizeof *r);
  if (!r) {
    bs_err_set(err, err_cap, "cannot allocate a wgpu-native adapter request");
    return NULL;
  }
  WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  options.backendType = backend;
  options.powerPreference = WGPUPowerPreference_HighPerformance;
  WGPURequestAdapterCallbackInfo callback = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_AllowProcessEvents;
  callback.callback = win_adapter_done;
  callback.userdata1 = r;
  wgpuInstanceRequestAdapter(instance, &options, callback);
  const char *name = win_backend_name(backend);
  if (!win_wait(instance, NULL, r, false)) {
    snprintf(err, err_cap, "timed out waiting for a %s wgpu adapter", name);
    return NULL;
  }
  WGPUAdapter adapter = r->adapter;
  if (!adapter) {
    if (r->error[0]) snprintf(err, err_cap, "no %s wgpu adapter: %s", name, r->error);
    else snprintf(err, err_cap, "no %s wgpu adapter", name);
  }
  free(r);
  return adapter;
}
static void win_describe_adapter(WinCandidate *c, WGPUBackendType fallback) {
  WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
  if (wgpuAdapterGetInfo(c->adapter, &info) != WGPUStatus_Success) {
    c->software = true;
    c->rank = 0;
    snprintf(c->label, sizeof c->label, "%s unknown, type=0 CPU", win_backend_name(fallback));
    return;
  }
  c->software = info.adapterType == WGPUAdapterType_CPU;
  c->rank = info.adapterType == WGPUAdapterType_DiscreteGPU     ? 3
            : info.adapterType == WGPUAdapterType_IntegratedGPU ? 2
            : c->software                                       ? 0 : 1;
  int dev_len = (int)win_view_len(info.device, 128);
  int desc_len = (int)win_view_len(info.description, 128);
  const char *comp = info.backendType == WGPUBackendType_D3D12
                         ? (c->dxc ? ", compiler=dxc" : ", compiler=fxc") : "";
  snprintf(c->label, sizeof c->label, "%s %.*s (%.*s), type=%u%s%s",
           win_backend_name(info.backendType), dev_len, dev_len ? info.device.data : "",
           desc_len, desc_len ? info.description.data : "", (unsigned)info.adapterType,
           c->software ? " CPU" : "", comp);
  wgpuAdapterInfoFreeMembers(info);
}
static bool win_probe_backend(WinCandidate *out, WGPUInstanceBackend mask,
                              WGPUBackendType backend, WGPUDx12Compiler compiler,
                              const char *dxc_path, char *err, size_t err_cap) {
  *out = (WinCandidate){0};
  WGPUInstance instance = win_create_instance(mask, compiler, dxc_path);
  if (!instance) {
    bs_err_set(err, err_cap, "cannot create a wgpu-native instance");
    return false;
  }
  WGPUAdapter adapter = win_request_adapter(instance, backend, err, err_cap);
  if (!adapter) { wgpuInstanceRelease(instance); return false; }
  out->instance = instance;
  out->adapter = adapter;
  out->backend = backend;
  out->dxc = compiler == WGPUDx12Compiler_Dxc && dxc_path && dxc_path[0];
  win_describe_adapter(out, backend);
  return true;
}
static bool win_probe_d3d12(WinCandidate *out, char *err, size_t err_cap) {
  char dxc_path[BS_MEDIA_PATH_MAX];
  if (win_find_dxc(dxc_path, sizeof dxc_path) &&
      win_probe_backend(out, WGPUInstanceBackend_DX12, WGPUBackendType_D3D12,
                        WGPUDx12Compiler_Dxc, dxc_path, err, err_cap))
    return true;
  return win_probe_backend(out, WGPUInstanceBackend_DX12, WGPUBackendType_D3D12,
                           WGPUDx12Compiler_Fxc, NULL, err, err_cap);
}
static void win_log_adapter(void) {
  if (!win.logged && win.adapter[0] && getenv("BLOODSHOT_GPU_INFO")) {
    win.logged = true;
    fprintf(stderr, "compute: %s\n", win.adapter);
  }
}
static bool win_open_device(WinCandidate *c, char *err, size_t err_cap) {
  WinRequest *r = calloc(1, sizeof *r);
  if (!r) {
    bs_err_set(err, err_cap, "cannot allocate a wgpu-native device request");
    win_candidate_release(c);
    return false;
  }
  WGPUDeviceDescriptor descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
  descriptor.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowProcessEvents;
  descriptor.deviceLostCallbackInfo.callback = win_lost;
  descriptor.uncapturedErrorCallbackInfo.callback = win_uncaptured;
  WGPURequestDeviceCallbackInfo callback = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_AllowProcessEvents;
  callback.callback = win_device_done;
  callback.userdata1 = r;
  wgpuAdapterRequestDevice(c->adapter, &descriptor, callback);
  bool ok = win_wait(c->instance, NULL, r, false);
  wgpuAdapterRelease(c->adapter);
  c->adapter = NULL;
  if (!ok) {
    bs_err_set(err, err_cap, "timed out waiting for a wgpu-native device");
    win_candidate_release(c);
    return false;
  }
  WGPUDevice device = r->device;
  if (!device) {
    bs_err_set(err, err_cap, r->error[0] ? r->error : "cannot create a wgpu-native device");
    free(r);
    win_candidate_release(c);
    return false;
  }
  free(r);
  WGPUQueue queue = wgpuDeviceGetQueue(device);
  if (!queue) {
    wgpuDeviceRelease(device);
    bs_err_set(err, err_cap, "cannot obtain a wgpu-native device queue");
    win_candidate_release(c);
    return false;
  }
  win.instance = c->instance;
  c->instance = NULL;
  win.device = device;
  win.queue = queue;
  win.software = c->software;
  win.fxc = c->backend == WGPUBackendType_D3D12 && !c->dxc;
  memcpy(win.adapter, c->label, sizeof win.adapter);
  win.logged = false;
  win_log_adapter();
  return true;
}
static bool win_open_d3d12_fxc(char *err, size_t err_cap) {
  WinCandidate fxc = {0};
  return win_probe_backend(&fxc, WGPUInstanceBackend_DX12, WGPUBackendType_D3D12,
                           WGPUDx12Compiler_Fxc, NULL, err, err_cap) &&
         win_open_device(&fxc, err, err_cap);
}
static bool win_open_d3d12(WinCandidate *d3d, char *err, size_t err_cap) {
  bool was_dxc = d3d->dxc;
  if (win_open_device(d3d, err, err_cap)) return true;
  return was_dxc && win_open_d3d12_fxc(err, err_cap);
}
static bool win_ensure(void) {
  if (win.device && win.queue) { win_log_adapter(); return true; }
  WinBackendMode mode = WinBackend_Auto;
  if (!win_parse_backend(&mode)) return false;
  char err[BS_ERROR_CAP] = {0};
  WinCandidate vk = {0}, d3d = {0};
  const char *fallback_err = "no Vulkan or D3D12 wgpu adapter";
  bool ok = false;
  if (mode == WinBackend_Vulkan) {
    fallback_err = "no Vulkan wgpu adapter";
    if (win_probe_backend(&vk, WGPUInstanceBackend_Vulkan, WGPUBackendType_Vulkan,
                          WGPUDx12Compiler_Undefined, NULL, err, sizeof err))
      ok = win_open_device(&vk, err, sizeof err);
  } else if (mode == WinBackend_D3D12) {
    fallback_err = "no D3D12 wgpu adapter";
    if (win_probe_d3d12(&d3d, err, sizeof err))
      ok = win_open_d3d12(&d3d, err, sizeof err);
  } else {
    // Prefer Vulkan so large WGSL and SPIR-V compute shaders avoid FXC. Only
    // pick D3D12 ahead of Vulkan when DXC is available and D3D12 offers a
    // higher-tier GPU (hardware over software, or discrete over integrated).
    bool have_vk = win_probe_backend(&vk, WGPUInstanceBackend_Vulkan, WGPUBackendType_Vulkan,
                                     WGPUDx12Compiler_Undefined, NULL, err, sizeof err);
    bool have_d3d = false, probed_d3d = false;
    if (!have_vk || vk.rank < 3) {
      char d3d_err[BS_ERROR_CAP] = {0};
      have_d3d = win_probe_d3d12(&d3d, d3d_err, sizeof d3d_err);
      probed_d3d = true;
      if (!have_vk && !have_d3d && d3d_err[0]) bs_err_set(err, sizeof err, d3d_err);
    }
    if (have_d3d && !have_vk) {
      ok = win_open_d3d12(&d3d, err, sizeof err);
    } else if (have_d3d && d3d.dxc && d3d.rank > vk.rank) {
      // Try Vulkan before falling back from D3D12+DXC to D3D12+FXC.
      ok = win_open_device(&d3d, err, sizeof err) ||
           win_open_device(&vk, err, sizeof err) ||
           win_open_d3d12_fxc(err, sizeof err);
    } else if (have_vk) {
      ok = win_open_device(&vk, err, sizeof err);
      if (!ok && !probed_d3d) have_d3d = win_probe_d3d12(&d3d, err, sizeof err);
      if (!ok && have_d3d) ok = win_open_d3d12(&d3d, err, sizeof err);
    }
  }
  if (!ok) bs_err_set(frame.error, sizeof frame.error, err[0] ? err : fallback_err);
  win_candidate_release(&vk);
  win_candidate_release(&d3d);
  return ok;
}
// Borrowed by win/custom.c to populate Compute on the canvas queue.
bool bs_win_wgpu_borrow(WGPUInstance *instance, WGPUDevice *device, WGPUQueue *queue,
                        bool *software, char *adapter, size_t adapter_cap,
                        char *error, size_t error_cap) {
  if (!win_ensure()) {
    if (error && error_cap)
      bs_err_set(error, error_cap,
                 frame.error[0] ? frame.error : "cannot initialize the Windows wgpu device");
    return false;
  }
  if (instance) *instance = win.instance;
  if (device) *device = win.device;
  if (queue) *queue = win.queue;
  // FXC cannot compile Scene3D's large WGSL path-tracer shader. Report FXC as
  // software to Compute so BLOODSHOT_TRACE=auto falls back cleanly to CPU while
  // keeping win.device available for 2D canvas passes and stamps.
  if (software) *software = win.software || win.fxc;
  if (adapter && adapter_cap) bs_err_set(adapter, adapter_cap, win.adapter);
  return true;
}
// Borrowed by callers that only need the device and queue.
bool bs_win_wgpu(WGPUDevice *device, WGPUQueue *queue) {
  return bs_win_wgpu_borrow(NULL, device, queue, NULL, NULL, 0, NULL, 0);
}
static void win_release_frame(void) {
  if (win.texture)
    wgpuTextureRelease(win.texture);
  if (win.read)
    wgpuBufferRelease(win.read);
  free(win.ui);
  free(win.pad);
  win.texture = NULL;
  win.read = NULL;
  win.ui = win.pad = NULL;
  win.read_size = win.ui_len = win.pad_len = 0;
  win.w = win.h = 0;
  win.owner = UINT_MAX;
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
    if (win.instance) wgpuInstanceProcessEvents(win.instance);
  } else if (!frame.error[0]) {
    bs_err_set(frame.error, sizeof frame.error,
               "cannot finish the Windows canvas commands");
  }
  return frame.error[0] == 0;
}
static bool win_pump(void) {
  if (!frame.armed)
    return true;
  frame.armed = false;
  if (frame.aborted)
    return false;
  if (!win_ensure())
    return false;
  // Surface any earlier asynchronous wgpu error before starting this pass.
  wgpuDevicePoll(win.device, false, NULL);
  if (win.instance) wgpuInstanceProcessEvents(win.instance);
  if (frame.error[0])
    return false;
  if (!frame.w || !frame.h ||
      (uint64_t)frame.w * frame.h > (uint64_t)SIZE_MAX / 4u)
    return false;
  uint64_t n = 4ull * frame.w * frame.h;
  if (!win_target(frame.w, frame.h)) return false;
  if (win.ui_len < n) {
    uint8_t *next = realloc(win.ui, (size_t)n);
    if (!next) {
      bs_err_set(frame.error, sizeof frame.error, "cannot allocate Windows UI readback");
      return false;
    }
    win.ui = next;
    win.ui_len = n;
  }
  if (win_ui_pixels(win.ui, n) != n) {
    bs_err_set(frame.error, sizeof frame.error, "cannot read back the Windows UI frame");
    return false;
  }
  if (!win_upload(win.ui, frame.w, frame.h))
    return false;
  win.owner = selected;
  return win_submit();
}
// A headless pass is owed to the next UI flush; run it from canvas_ui_done.
// Shutter pipelines and buffers are prepared lazily inside draw() after the
// single-sample fast-path.
static bool win_arm(void) {
  frame.armed = win_ensure();
  return frame.armed;
}
static void win_disarm(void) { frame.armed = false; }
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
      win.owner != selected || win.w != w || win.h != h ||
      (uint64_t)w * h > n / 4u || !win_ensure())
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
  if (!win_wait(win.instance, win.device, r, true)) {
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
  if (!path || !frame.w || !frame.h ||
      (uint64_t)frame.w * frame.h > (uint64_t)SIZE_MAX / 4u)
    return 0;
  uint64_t n = 4ull * frame.w * frame.h;
  uint8_t *px = malloc((size_t)n);
  bool ok = px && bloodshot_canvas_read_bgra(px, n, frame.w, frame.h) &&
            win_png(path, px, frame.w, frame.h);
  free(px);
  return ok ? 1 : 0;
}
#endif
