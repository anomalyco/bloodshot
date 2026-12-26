// Vulkan <-> CUDA external memory / semaphore FD bridge seam (Linux).
//
// STATUS: COMPILE-CHECKED SEAM & 0-GPU STUB — RUNTIME GPU INTEROP IS UNVERIFIED.
// Extension availability on NVIDIA GB200 (driver 595.91.07, Vulkan 1.4.329:
// VK_KHR_external_memory_fd=1, VK_KHR_external_semaphore_fd=1) was measured,
// NOT live zero-copy import/signal/wait execution. Default builds keep
// BS_VK_CUDA_INTEROP=0 and BS_VK_CUDA_ALLOW_LIVE=0 (zero live GPU calls, zero
// hard link dependency on libcuda/libcudart/libvulkan).
//
// HEADLESS GB200 ICD REQUIREMENT (`nvidia_egl_icd.json`):
//   Stock `/etc/vulkan/icd.d/nvidia_icd.json` points to `libGLX_nvidia.so.0`,
//   which fails headless on GB200 (595.91.07) with `VkResult = -9`
//   (`vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance") == NULL`).
//   Callers MUST point `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` at an ICD JSON
//   whose `ICD.library_path` is `/usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.0`
//   (`file_format_version: "1.0.1"`, `api_version: "1.4.329"`, ICD v7).
//   Do NOT mutate `/etc/vulkan/icd.d/nvidia_icd.json`.
//
// wgpu-native BOUNDARY NOTE:
//   `libwgpu_native` v29.0.1.1's C header (`<webgpu/wgpu.h>`) does not expose
//   raw `VkDevice`, `VkDeviceMemory`, or `VkExportMemoryAllocateInfo` chaining.
//   To export opaque FDs at runtime, either allocate/own the shared buffers &
//   semaphores on a dedicated raw-Vulkan `VkDevice` (matching `deviceUUID`) or
//   add a thin `wgpu-hal` Vulkan export hook; do not assume `WGPUBuffer` is
//   directly exportable.
//
// DEVICE-UUID CONTRACT:
//   Never pair `BLOODSHOT_VK_ADAPTER_INDEX` with `CUDA_VISIBLE_DEVICES` ordinal by
//   index alone — enumeration orders can differ on multi-GPU hosts. Always match
//   the 16-byte `VkPhysicalDeviceIDProperties::deviceUUID` against
//   `cudaDeviceProp::uuid.bytes` (rejecting all-zero UUIDs and CPU/software
//   Vulkan adapters such as Lavapipe).
//
// OPAQUE FD OWNERSHIP & LIFETIME CONTRACT (POSIX / Linux):
//   1. `vkGetMemoryFdKHR` / `vkGetSemaphoreFdKHR` transfers ownership of the
//      newly minted POSIX FD to the caller; wrap it immediately via
//      `bs_owned_fd_adopt()`.
//   2. Per CUDA Runtime API (`cudaImportExternalMemory` /
//      `cudaImportExternalSemaphore` for `OpaqueFd` and `TimelineSemaphoreFd`),
//      ownership of the FD transfers to the CUDA driver ONLY when import
//      SUCCEEDS. After a successful import, the caller MUST NOT `close(fd)`
//      (double-close can close an unrelated FD opened concurrently).
//   3. If validation or import FAILS, the caller MUST `close(fd)` to avoid an
//      FD leak. `bs_vk_cuda_mem_import_fd()` and `bs_vk_cuda_sem_import_fd()`
//      always consume `BsOwnedFd *`: state becomes `BS_FD_TRANSFERRED_TO_CUDA`
//      whenever `import_*_fd` succeeded (including `BS_INTEROP_ERR_MAP_FAILED`,
//      where `destroy_ext_mem` releases CUDA's reference without double-closing
//      the FD), or `BS_FD_CLOSED` whenever validation or `import_*_fd` failed.
//   4. On Linux, `close()` is never retried after `EINTR` (the FD is already
//      released by the kernel).
//   5. Teardown order: wait for GPU idle (no `IN_FLIGHT` ownership) ->
//      `cudaFree(mapped_dev_ptr)` -> `cudaDestroyExternalMemory(ext_mem)` ->
//      Vulkan `vkDestroyBuffer` / `vkFreeMemory` (Vulkan retains ownership of
//      the underlying `VkDeviceMemory` and `VkSemaphore`).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef BS_VK_CUDA_INTEROP
#define BS_VK_CUDA_INTEROP 0
#endif

#ifndef BS_VK_CUDA_ALLOW_LIVE
#define BS_VK_CUDA_ALLOW_LIVE 0
#endif

#if defined(__linux__) && BS_VK_CUDA_INTEROP
#define BS_VK_CUDA_INTEROP_ENABLED 1
#else
#define BS_VK_CUDA_INTEROP_ENABLED 0
#endif

#define BS_VK_UUID_SIZE 16u
#define BS_VK_QUEUE_FAMILY_EXTERNAL (~1u)
#define BS_VK_EXT_MEMORY_FD_NAME "VK_KHR_external_memory_fd"
#define BS_VK_EXT_SEMAPHORE_FD_NAME "VK_KHR_external_semaphore_fd"
#define BS_VK_EXT_TIMELINE_SEMAPHORE_NAME "VK_KHR_timeline_semaphore"
#define BS_VK_EGL_ICD_LIBRARY_AARCH64 "/usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.0"
#define BS_VK_CUDA_RUNTIME_STATUS "UNVERIFIED"

// Standard Vulkan 1.1+ / KHR external-handle ABI constants (verified against
// <vulkan/vulkan.h> via _Static_assert when that header is installed).
enum {
  BS_VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT = 0x00000001u,
  BS_VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT = 0x00000001u,
  BS_VK_STYPE_PHYSICAL_DEVICE_ID_PROPERTIES = 1000071004u,
  BS_VK_STYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO = 1000072000u,
  BS_VK_STYPE_EXPORT_MEMORY_ALLOCATE_INFO = 1000072002u,
  BS_VK_STYPE_MEMORY_GET_FD_INFO_KHR = 1000074002u,
  BS_VK_STYPE_EXPORT_SEMAPHORE_CREATE_INFO = 1000077000u,
  BS_VK_STYPE_SEMAPHORE_GET_FD_INFO_KHR = 1000079001u,
  BS_VK_STYPE_MEMORY_DEDICATED_ALLOCATE_INFO = 1000127001u,
  BS_VK_CUDA_MIN_BUFFER_ALIGN = 256u,
};

#if defined(__has_include)
#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
_Static_assert(VK_UUID_SIZE == BS_VK_UUID_SIZE, "VK_UUID_SIZE mismatch");
_Static_assert(VK_QUEUE_FAMILY_EXTERNAL == BS_VK_QUEUE_FAMILY_EXTERNAL,
               "VK_QUEUE_FAMILY_EXTERNAL mismatch");
_Static_assert(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ==
                   BS_VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
               "opaque memory FD bit mismatch");
_Static_assert(VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT ==
                   BS_VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
               "opaque semaphore FD bit mismatch");
_Static_assert((uint32_t)VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES ==
                   BS_VK_STYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
               "VkPhysicalDeviceIDProperties sType mismatch");
_Static_assert((uint32_t)VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO ==
                   BS_VK_STYPE_EXPORT_MEMORY_ALLOCATE_INFO,
               "VkExportMemoryAllocateInfo sType mismatch");
_Static_assert((uint32_t)VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR ==
                   BS_VK_STYPE_MEMORY_GET_FD_INFO_KHR,
               "VkMemoryGetFdInfoKHR sType mismatch");
_Static_assert((uint32_t)VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO ==
                   BS_VK_STYPE_EXPORT_SEMAPHORE_CREATE_INFO,
               "VkExportSemaphoreCreateInfo sType mismatch");
_Static_assert((uint32_t)VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR ==
                   BS_VK_STYPE_SEMAPHORE_GET_FD_INFO_KHR,
               "VkSemaphoreGetFdInfoKHR sType mismatch");
#endif
#endif

typedef enum {
  BS_INTEROP_OK = 0,
  BS_INTEROP_ERR_DISABLED = 1,
  BS_INTEROP_ERR_UNVERIFIED_STUB = 2,
  BS_INTEROP_ERR_INVALID_ARG = 3,
  BS_INTEROP_ERR_SOFTWARE_ADAPTER = 4,
  BS_INTEROP_ERR_MISSING_EXT = 5,
  BS_INTEROP_ERR_ZERO_UUID = 6,
  BS_INTEROP_ERR_UUID_MISMATCH = 7,
  BS_INTEROP_ERR_BAD_FD = 8,
  BS_INTEROP_ERR_ALIGNMENT = 9,
  BS_INTEROP_ERR_IMPORT_FAILED = 10,
  BS_INTEROP_ERR_MAP_FAILED = 11,
  BS_INTEROP_ERR_BAD_OWNER = 12,
  BS_INTEROP_ERR_IN_FLIGHT = 13,
  BS_INTEROP_ERR_NON_MONOTONIC = 14,
  BS_INTEROP_ERR_SYNC_FAILED = 15,
} BsInteropStatus;

typedef enum {
  BS_FD_NONE = 0,
  BS_FD_CALLER = 1,
  BS_FD_TRANSFERRED_TO_CUDA = 2,
  BS_FD_CLOSED = 3,
} BsFdOwner;

typedef struct {
  int fd;
  BsFdOwner owner;
} BsOwnedFd;

typedef enum {
  BS_INTEROP_SEM_BINARY = 0,
  BS_INTEROP_SEM_TIMELINE = 1,
} BsInteropSemKind;

typedef enum {
  BS_OWNER_UNBOUND = 0,
  BS_OWNER_VULKAN = 1,
  BS_OWNER_IN_FLIGHT_TO_CUDA = 2,
  BS_OWNER_CUDA = 3,
  BS_OWNER_IN_FLIGHT_TO_VULKAN = 4,
} BsInteropOwner;

typedef struct {
  uint8_t device_uuid[BS_VK_UUID_SIZE];
  uint8_t driver_uuid[BS_VK_UUID_SIZE];
  uint32_t vk_queue_family;
  bool is_software;
  bool has_external_memory_fd;
  bool has_external_semaphore_fd;
  bool has_timeline_semaphore;
} BsVkDeviceCaps;

typedef struct {
  int cuda_ordinal;
  uint8_t device_uuid[BS_VK_UUID_SIZE];
} BsCudaDeviceInfo;

typedef struct {
  uint64_t allocation_size; // full VkDeviceMemory allocation size (> 0)
  uint64_t offset;          // buffer offset within allocation (aligned)
  uint64_t buffer_size;     // mapped byte length (offset + buffer_size <= allocation_size)
  uint64_t alignment;       // >= BS_VK_CUDA_MIN_BUFFER_ALIGN, power of two (0 => default 256)
  bool dedicated;           // true when allocated with VkMemoryDedicatedAllocateInfo
} BsInteropMemDesc;

// Injectable backend vtable: keeps the host free of hard libcudart/libvulkan
// link dependencies and allows deterministic 0-GPU FD-lifetime & state-machine
// unit tests. Return 0 on success, non-zero driver error code on failure.
// On `import_mem_fd` / `import_sem_fd` returning 0, the backend assumes
// ownership of `fd`; on non-zero return, the bridge closes `fd`.
typedef struct {
  void *ctx;
  int (*import_mem_fd)(void *ctx, int fd, const BsInteropMemDesc *desc,
                       void **ext_mem_out);
  int (*map_mem_buffer)(void *ctx, void *ext_mem, uint64_t offset,
                        uint64_t size, void **dev_ptr_out);
  int (*free_mapped_buffer)(void *ctx, void *dev_ptr);
  int (*destroy_ext_mem)(void *ctx, void *ext_mem);
  int (*import_sem_fd)(void *ctx, int fd, BsInteropSemKind kind,
                       void **ext_sem_out);
  int (*wait_sem_async)(void *ctx, void *ext_sem, BsInteropSemKind kind,
                        uint64_t value, void *cuda_stream);
  int (*signal_sem_async)(void *ctx, void *ext_sem, BsInteropSemKind kind,
                          uint64_t value, void *cuda_stream);
  int (*destroy_ext_sem)(void *ctx, void *ext_sem);
  int (*close_fd)(void *ctx, int fd); // optional; NULL uses POSIX close(2)
} BsVkCudaOps;

typedef struct {
  bool initialized;
  bool live_verified; // always false in this 0-GPU stub (UNVERIFIED)
  int cuda_ordinal;
  uint32_t vk_queue_family;
  uint8_t device_uuid[BS_VK_UUID_SIZE];
  bool has_timeline_semaphore;
  uint64_t history_epoch; // bumped on cut, seek, or invalid geometry
  uint64_t live_mem_count;
  uint64_t live_sem_count;
  BsVkCudaOps ops;
  int last_backend_rc;
} BsVkCudaSession;

typedef struct {
  BsVkCudaSession *session;
  void *cuda_ext_mem;
  void *cuda_dev_ptr;
  BsInteropMemDesc desc;
  BsInteropOwner owner;
  uint64_t last_epoch;
  uint64_t pending_value;
  BsFdOwner fd_state;
} BsInteropBuffer;

typedef struct {
  BsVkCudaSession *session;
  void *cuda_ext_sem;
  BsInteropSemKind kind;
  uint64_t last_signaled;
  uint64_t last_waited;
  BsFdOwner fd_state;
} BsInteropSemaphore;

#pragma GCC visibility push(hidden)
const char *bs_interop_status_str(BsInteropStatus st);
bool bs_vk_cuda_compiled_enabled(void);

// Format a minimal headless `nvidia_egl_icd.json` manifest into `buf`.
// Returns false if `buf` is too small or `library_path` is invalid/unsafe.
bool bs_vk_cuda_format_egl_icd_json(char *buf, size_t cap,
                                    const char *library_path,
                                    const char *api_version);

// UUID helpers (constant-time, fail-closed on NULL or all-zero UUIDs).
bool bs_vk_cuda_uuid_is_zero(const uint8_t uuid[BS_VK_UUID_SIZE]);
bool bs_vk_cuda_uuid_equal(const uint8_t a[BS_VK_UUID_SIZE],
                           const uint8_t b[BS_VK_UUID_SIZE]);
BsInteropStatus bs_vk_cuda_match_device(const BsVkDeviceCaps *vk,
                                        const BsCudaDeviceInfo *cuda_devs,
                                        size_t cuda_count,
                                        bool require_timeline,
                                        int *cuda_ordinal_out);

// Opaque POSIX FD ownership wrapper (zero-leak, zero-double-close).
BsOwnedFd bs_owned_fd_empty(void);
BsInteropStatus bs_owned_fd_adopt(BsOwnedFd *slot, int fd);
int bs_owned_fd_release_to_cuda(BsOwnedFd *slot);
void bs_owned_fd_close(BsOwnedFd *slot, const BsVkCudaOps *ops);

// Default stub ops: always refuses live GPU import with BS_INTEROP_ERR_UNVERIFIED_STUB
// (or BS_INTEROP_ERR_DISABLED when BS_VK_CUDA_INTEROP_ENABLED == 0).
// Does NOT call dlopen, Vulkan, or CUDA.
BsInteropStatus bs_vk_cuda_default_ops(BsVkCudaOps *out);

// Session lifecycle (validates caps + device UUID; zero live GPU calls).
BsInteropStatus bs_vk_cuda_session_init(BsVkCudaSession *s,
                                        const BsVkDeviceCaps *vk,
                                        const BsCudaDeviceInfo *cuda_devs,
                                        size_t cuda_count,
                                        bool require_timeline,
                                        const BsVkCudaOps *ops);
uint64_t bs_vk_cuda_reset_history(BsVkCudaSession *s);
BsInteropStatus bs_vk_cuda_session_shutdown(BsVkCudaSession *s);

// External memory & semaphore import/destroy. Always consumes `fd`.
BsInteropStatus bs_vk_cuda_mem_import_fd(BsVkCudaSession *s, BsOwnedFd *fd,
                                         const BsInteropMemDesc *desc,
                                         BsInteropBuffer *out);
BsInteropStatus bs_vk_cuda_mem_destroy(BsInteropBuffer *buf,
                                       bool force_after_idle);

BsInteropStatus bs_vk_cuda_sem_import_fd(BsVkCudaSession *s, BsOwnedFd *fd,
                                         BsInteropSemKind kind,
                                         uint64_t initial_value,
                                         BsInteropSemaphore *out);
BsInteropStatus bs_vk_cuda_sem_destroy(BsInteropSemaphore *sem);

// Explicit queue-ownership handoff state machine:
//   Vulkan releases (dstQueueFamilyIndex = BS_VK_QUEUE_FAMILY_EXTERNAL) and
//   signals `vk_to_cuda` -> CUDA waits (`acquire_cuda`) -> CUDA runs ->
//   CUDA signals `cuda_to_vk` (`release_cuda`) -> Vulkan waits and acquires
//   (srcQueueFamilyIndex = BS_VK_QUEUE_FAMILY_EXTERNAL, `acquire_vulkan`).
BsInteropStatus bs_vk_cuda_mark_vulkan_released(BsInteropBuffer *buf,
                                                const BsInteropSemaphore *vk_to_cuda,
                                                uint64_t signal_value);
BsInteropStatus bs_vk_cuda_acquire_cuda(BsInteropBuffer *buf,
                                        BsInteropSemaphore *vk_to_cuda,
                                        void *cuda_stream);
BsInteropStatus bs_vk_cuda_release_cuda(BsInteropBuffer *buf,
                                        BsInteropSemaphore *cuda_to_vk,
                                        uint64_t signal_value,
                                        void *cuda_stream);
BsInteropStatus bs_vk_cuda_mark_vulkan_acquired(BsInteropBuffer *buf);
#pragma GCC visibility pop
