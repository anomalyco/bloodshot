// Vulkan <-> CUDA external memory / semaphore FD bridge seam (Linux).
// STATUS: COMPILE-CHECKED SEAM & 0-GPU STUB — RUNTIME GPU INTEROP IS UNVERIFIED.
// See vk_cuda_interop.h for the headless GB200 `nvidia_egl_icd.json` requirement,
// `wgpu-native` HAL boundary note, UUID contract, and POSIX FD ownership rules.
#define _GNU_SOURCE
#include "vk_cuda_interop.h"
#include <stdio.h>
#include <string.h>
#ifdef __linux__
#include <unistd.h>
#endif

// Optional compile-time check against the real CUDA Runtime API header when
// explicitly built with `-DBS_VK_CUDA_INTEROP=1 -isystem /usr/local/cuda/include`.
// Never executes a CUDA call unless BS_VK_CUDA_ALLOW_LIVE=1 AND a caller binds
// real function pointers (kept strictly disabled in 0-GPU builds).
#if BS_VK_CUDA_INTEROP_ENABLED && defined(__has_include)
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#define BS_VK_CUDA_HAVE_CUDART_HEADER 1
_Static_assert(sizeof(cudaUUID_t) == BS_VK_UUID_SIZE, "cudaUUID_t must be 16 bytes");
_Static_assert(cudaExternalMemoryDedicated == 0x1, "cudaExternalMemoryDedicated mismatch");

typedef struct {
  cudaError_t (*import_mem)(cudaExternalMemory_t *,
                            const struct cudaExternalMemoryHandleDesc *);
  cudaError_t (*map_buf)(void **, cudaExternalMemory_t,
                         const struct cudaExternalMemoryBufferDesc *);
  cudaError_t (*free_ptr)(void *);
  cudaError_t (*destroy_mem)(cudaExternalMemory_t);
  cudaError_t (*import_sem)(cudaExternalSemaphore_t *,
                            const struct cudaExternalSemaphoreHandleDesc *);
  cudaError_t (*wait_sem)(const cudaExternalSemaphore_t *,
                          const struct cudaExternalSemaphoreWaitParams *,
                          unsigned int, cudaStream_t);
  cudaError_t (*signal_sem)(const cudaExternalSemaphore_t *,
                            const struct cudaExternalSemaphoreSignalParams *,
                            unsigned int, cudaStream_t);
  cudaError_t (*destroy_sem)(cudaExternalSemaphore_t);
} BsCudartFns;

// Compile-checked descriptor builders (referenced via typedef/static check so
// -Wall -Wextra -Werror verifies exact field names/types against CUDART 13.x).
static void bs_fill_cudart_mem_desc(struct cudaExternalMemoryHandleDesc *hd,
                                    struct cudaExternalMemoryBufferDesc *bd,
                                    int fd, const BsInteropMemDesc *desc) {
  memset(hd, 0, sizeof *hd);
  hd->type = cudaExternalMemoryHandleTypeOpaqueFd;
  hd->handle.fd = fd;
  hd->size = (unsigned long long)desc->allocation_size;
  hd->flags = desc->dedicated ? cudaExternalMemoryDedicated : 0u;
  memset(bd, 0, sizeof *bd);
  bd->offset = (unsigned long long)desc->offset;
  bd->size = (unsigned long long)desc->buffer_size;
  bd->flags = 0u;
}

static void bs_fill_cudart_sem_desc(struct cudaExternalSemaphoreHandleDesc *hd,
                                    int fd, BsInteropSemKind kind) {
  memset(hd, 0, sizeof *hd);
  hd->type = kind == BS_INTEROP_SEM_TIMELINE
                 ? cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd
                 : cudaExternalSemaphoreHandleTypeOpaqueFd;
  hd->handle.fd = fd;
  hd->flags = 0u;
}

static void bs_fill_cudart_sem_params(
    struct cudaExternalSemaphoreWaitParams *wp,
    struct cudaExternalSemaphoreSignalParams *sp, BsInteropSemKind kind,
    uint64_t value) {
  memset(wp, 0, sizeof *wp);
  memset(sp, 0, sizeof *sp);
  if (kind == BS_INTEROP_SEM_TIMELINE) {
    wp->params.fence.value = (unsigned long long)value;
    sp->params.fence.value = (unsigned long long)value;
  }
}

// Keep helpers referenced cleanly without emitting any live CUDA runtime call
// and without casting function pointers to object pointers (-Wpedantic-safe).
static inline size_t bs_cudart_abi_check(void) {
  (void)&bs_fill_cudart_mem_desc;
  (void)&bs_fill_cudart_sem_desc;
  (void)&bs_fill_cudart_sem_params;
  return sizeof(BsCudartFns);
}
#endif
#endif

const char *bs_interop_status_str(BsInteropStatus st) {
  switch (st) {
  case BS_INTEROP_OK: return "ok";
  case BS_INTEROP_ERR_DISABLED: return "vk_cuda_interop disabled at compile time";
  case BS_INTEROP_ERR_UNVERIFIED_STUB: return "vk_cuda_interop live runtime stub (UNVERIFIED)";
  case BS_INTEROP_ERR_INVALID_ARG: return "invalid argument";
  case BS_INTEROP_ERR_SOFTWARE_ADAPTER: return "refused software/CPU Vulkan adapter";
  case BS_INTEROP_ERR_MISSING_EXT: return "missing required Vulkan external FD extension";
  case BS_INTEROP_ERR_ZERO_UUID: return "refused all-zero device UUID";
  case BS_INTEROP_ERR_UUID_MISMATCH: return "no CUDA device matches Vulkan deviceUUID";
  case BS_INTEROP_ERR_BAD_FD: return "invalid or unowned opaque POSIX FD";
  case BS_INTEROP_ERR_ALIGNMENT: return "buffer offset/size/alignment invalid";
  case BS_INTEROP_ERR_IMPORT_FAILED: return "external handle import failed (FD closed)";
  case BS_INTEROP_ERR_MAP_FAILED: return "external memory buffer mapping failed";
  case BS_INTEROP_ERR_BAD_OWNER: return "invalid queue-ownership transition";
  case BS_INTEROP_ERR_IN_FLIGHT: return "resource still in flight during destroy/shutdown";
  case BS_INTEROP_ERR_NON_MONOTONIC: return "timeline semaphore value not strictly increasing";
  case BS_INTEROP_ERR_SYNC_FAILED: return "external semaphore wait/signal failed";
  }
  return "unknown interop status";
}

bool bs_vk_cuda_compiled_enabled(void) {
#ifdef BS_VK_CUDA_HAVE_CUDART_HEADER
  (void)bs_cudart_abi_check();
#endif
  return BS_VK_CUDA_INTEROP_ENABLED != 0;
}

static bool safe_json_token(const char *s) {
  if (!s || !s[0]) return false;
  for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
    if (*p < 0x20u || *p == '"' || *p == '\\' || *p == 0x7fu) return false;
  }
  return true;
}

bool bs_vk_cuda_format_egl_icd_json(char *buf, size_t cap,
                                    const char *library_path,
                                    const char *api_version) {
  if (!buf || !cap) return false;
  buf[0] = '\0';
  const char *lib = library_path ? library_path : BS_VK_EGL_ICD_LIBRARY_AARCH64;
  const char *ver = api_version ? api_version : "1.4.329";
  if (!safe_json_token(lib) || !safe_json_token(ver)) return false;
  int n = snprintf(
      buf, cap,
      "{\n"
      "    \"file_format_version\": \"1.0.1\",\n"
      "    \"ICD\": {\n"
      "        \"library_path\": \"%s\",\n"
      "        \"api_version\": \"%s\"\n"
      "    }\n"
      "}\n",
      lib, ver);
  if (n <= 0 || (size_t)n >= cap) {
    buf[0] = '\0';
    return false;
  }
  return true;
}

bool bs_vk_cuda_uuid_is_zero(const uint8_t uuid[BS_VK_UUID_SIZE]) {
  if (!uuid) return true;
  uint8_t acc = 0;
  for (size_t i = 0; i < BS_VK_UUID_SIZE; ++i) acc |= uuid[i];
  return acc == 0;
}

bool bs_vk_cuda_uuid_equal(const uint8_t a[BS_VK_UUID_SIZE],
                           const uint8_t b[BS_VK_UUID_SIZE]) {
  if (!a || !b) return false;
  if (bs_vk_cuda_uuid_is_zero(a) || bs_vk_cuda_uuid_is_zero(b)) return false;
  uint8_t diff = 0;
  for (size_t i = 0; i < BS_VK_UUID_SIZE; ++i) diff |= (uint8_t)(a[i] ^ b[i]);
  return diff == 0;
}

BsInteropStatus bs_vk_cuda_match_device(const BsVkDeviceCaps *vk,
                                        const BsCudaDeviceInfo *cuda_devs,
                                        size_t cuda_count,
                                        bool require_timeline,
                                        int *cuda_ordinal_out) {
  if (cuda_ordinal_out) *cuda_ordinal_out = -1;
  if (!vk || !cuda_ordinal_out || (cuda_count && !cuda_devs))
    return BS_INTEROP_ERR_INVALID_ARG;
  if (vk->is_software) return BS_INTEROP_ERR_SOFTWARE_ADAPTER;
  if (!vk->has_external_memory_fd || !vk->has_external_semaphore_fd ||
      (require_timeline && !vk->has_timeline_semaphore))
    return BS_INTEROP_ERR_MISSING_EXT;
  if (bs_vk_cuda_uuid_is_zero(vk->device_uuid))
    return BS_INTEROP_ERR_ZERO_UUID;
  int found = -1;
  for (size_t i = 0; i < cuda_count; ++i) {
    if (cuda_devs[i].cuda_ordinal < 0) continue;
    if (bs_vk_cuda_uuid_equal(vk->device_uuid, cuda_devs[i].device_uuid)) {
      // Fail closed on duplicate UUID entries (ambiguous multi-GPU mapping).
      if (found >= 0) return BS_INTEROP_ERR_UUID_MISMATCH;
      found = cuda_devs[i].cuda_ordinal;
    }
  }
  if (found < 0) return BS_INTEROP_ERR_UUID_MISMATCH;
  *cuda_ordinal_out = found;
  return BS_INTEROP_OK;
}

BsOwnedFd bs_owned_fd_empty(void) {
  return (BsOwnedFd){.fd = -1, .owner = BS_FD_NONE};
}

BsInteropStatus bs_owned_fd_adopt(BsOwnedFd *slot, int fd) {
  if (!slot || fd < 0) return BS_INTEROP_ERR_BAD_FD;
  if (slot->owner == BS_FD_CALLER && slot->fd >= 0)
    return BS_INTEROP_ERR_BAD_FD; // refuse silently overwriting an unclosed FD
  slot->fd = fd;
  slot->owner = BS_FD_CALLER;
  return BS_INTEROP_OK;
}

int bs_owned_fd_release_to_cuda(BsOwnedFd *slot) {
  if (!slot || slot->owner != BS_FD_CALLER || slot->fd < 0) return -1;
  int fd = slot->fd;
  slot->fd = -1;
  slot->owner = BS_FD_TRANSFERRED_TO_CUDA;
  return fd;
}

void bs_owned_fd_close(BsOwnedFd *slot, const BsVkCudaOps *ops) {
  if (!slot) return;
  if (slot->owner != BS_FD_CALLER || slot->fd < 0) {
    slot->fd = -1;
    return;
  }
  int fd = slot->fd;
  slot->fd = -1;
  slot->owner = BS_FD_CLOSED;
  if (ops && ops->close_fd) {
    (void)ops->close_fd(ops->ctx, fd);
  } else {
#ifdef __linux__
    // Never retry close(2) after EINTR on Linux: the descriptor is already gone.
    (void)close(fd);
#else
    (void)fd;
#endif
  }
}

BsInteropStatus bs_vk_cuda_default_ops(BsVkCudaOps *out) {
  if (!out) return BS_INTEROP_ERR_INVALID_ARG;
  memset(out, 0, sizeof *out);
#if !BS_VK_CUDA_INTEROP_ENABLED
  return BS_INTEROP_ERR_DISABLED;
#else
  // Live dlopen/CUDA binding intentionally withheld until a dedicated GPU GO
  // verifies opaque-FD import, semaphore sync, and wgpu-hal/raw-VkDevice export.
  return BS_INTEROP_ERR_UNVERIFIED_STUB;
#endif
}

static bool ops_complete(const BsVkCudaOps *ops) {
  return ops && ops->import_mem_fd && ops->map_mem_buffer &&
         ops->free_mapped_buffer && ops->destroy_ext_mem &&
         ops->import_sem_fd && ops->wait_sem_async && ops->signal_sem_async &&
         ops->destroy_ext_sem;
}

BsInteropStatus bs_vk_cuda_session_init(BsVkCudaSession *s,
                                        const BsVkDeviceCaps *vk,
                                        const BsCudaDeviceInfo *cuda_devs,
                                        size_t cuda_count,
                                        bool require_timeline,
                                        const BsVkCudaOps *ops) {
  if (!s) return BS_INTEROP_ERR_INVALID_ARG;
  memset(s, 0, sizeof *s);
  s->cuda_ordinal = -1;
  int ord = -1;
  BsInteropStatus st =
      bs_vk_cuda_match_device(vk, cuda_devs, cuda_count, require_timeline, &ord);
  if (st != BS_INTEROP_OK) return st;
  if (!ops) {
    BsVkCudaOps dummy;
    return bs_vk_cuda_default_ops(&dummy);
  }
  if (!ops_complete(ops)) return BS_INTEROP_ERR_INVALID_ARG;
  s->initialized = true;
  s->live_verified = false;
  s->cuda_ordinal = ord;
  s->vk_queue_family = vk->vk_queue_family;
  memcpy(s->device_uuid, vk->device_uuid, BS_VK_UUID_SIZE);
  s->has_timeline_semaphore = vk->has_timeline_semaphore;
  s->history_epoch = 1u;
  s->ops = *ops;
  return BS_INTEROP_OK;
}

uint64_t bs_vk_cuda_reset_history(BsVkCudaSession *s) {
  if (!s || !s->initialized) return 0;
  return ++s->history_epoch;
}

BsInteropStatus bs_vk_cuda_session_shutdown(BsVkCudaSession *s) {
  if (!s) return BS_INTEROP_ERR_INVALID_ARG;
  if (!s->initialized) return BS_INTEROP_OK;
  if (s->live_mem_count || s->live_sem_count) return BS_INTEROP_ERR_IN_FLIGHT;
  memset(s, 0, sizeof *s);
  s->cuda_ordinal = -1;
  return BS_INTEROP_OK;
}

static bool is_pow2_u64(uint64_t x) { return x && (x & (x - 1u)) == 0; }

static BsInteropStatus validate_mem_desc(const BsInteropMemDesc *d,
                                         BsInteropMemDesc *norm) {
  if (!d || !d->allocation_size || !d->buffer_size)
    return BS_INTEROP_ERR_INVALID_ARG;
  uint64_t align = d->alignment ? d->alignment : BS_VK_CUDA_MIN_BUFFER_ALIGN;
  if (align < BS_VK_CUDA_MIN_BUFFER_ALIGN || !is_pow2_u64(align))
    return BS_INTEROP_ERR_ALIGNMENT;
  if ((d->offset & (align - 1u)) != 0 || d->offset > d->allocation_size ||
      d->buffer_size > d->allocation_size - d->offset)
    return BS_INTEROP_ERR_ALIGNMENT;
  if (d->dedicated && d->offset != 0)
    return BS_INTEROP_ERR_ALIGNMENT;
  *norm = *d;
  norm->alignment = align;
  return BS_INTEROP_OK;
}

BsInteropStatus bs_vk_cuda_mem_import_fd(BsVkCudaSession *s, BsOwnedFd *fd,
                                         const BsInteropMemDesc *desc,
                                         BsInteropBuffer *out) {
  const BsVkCudaOps *ops = (s && s->initialized) ? &s->ops : NULL;
  if (out) memset(out, 0, sizeof *out);
  if (!fd || fd->owner != BS_FD_CALLER || fd->fd < 0)
    return BS_INTEROP_ERR_BAD_FD;
  if (!s || !s->initialized || !out) {
    bs_owned_fd_close(fd, ops);
    return BS_INTEROP_ERR_INVALID_ARG;
  }
  BsInteropMemDesc norm;
  BsInteropStatus st = validate_mem_desc(desc, &norm);
  if (st != BS_INTEROP_OK) {
    bs_owned_fd_close(fd, ops);
    return st;
  }
  void *ext_mem = NULL;
  int rc = s->ops.import_mem_fd(s->ops.ctx, fd->fd, &norm, &ext_mem);
  s->last_backend_rc = rc;
  if (rc != 0 || !ext_mem) {
    // Import failed: CUDA did NOT take FD ownership, so we must close it.
    bs_owned_fd_close(fd, ops);
    return BS_INTEROP_ERR_IMPORT_FAILED;
  }
  // Import succeeded: CUDA now owns the FD. Never call close(fd) on it!
  (void)bs_owned_fd_release_to_cuda(fd);

  void *dev_ptr = NULL;
  rc = s->ops.map_mem_buffer(s->ops.ctx, ext_mem, norm.offset, norm.buffer_size,
                             &dev_ptr);
  s->last_backend_rc = rc;
  if (rc != 0 || !dev_ptr) {
    (void)s->ops.destroy_ext_mem(s->ops.ctx, ext_mem);
    return BS_INTEROP_ERR_MAP_FAILED;
  }
  *out = (BsInteropBuffer){
      .session = s,
      .cuda_ext_mem = ext_mem,
      .cuda_dev_ptr = dev_ptr,
      .desc = norm,
      .owner = BS_OWNER_VULKAN,
      .last_epoch = s->history_epoch,
      .pending_value = 0,
      .fd_state = BS_FD_TRANSFERRED_TO_CUDA,
  };
  s->live_mem_count++;
  return BS_INTEROP_OK;
}

BsInteropStatus bs_vk_cuda_mem_destroy(BsInteropBuffer *buf,
                                       bool force_after_idle) {
  if (!buf) return BS_INTEROP_ERR_INVALID_ARG;
  if (!buf->session) return BS_INTEROP_OK;
  if (!force_after_idle && (buf->owner == BS_OWNER_IN_FLIGHT_TO_CUDA ||
                            buf->owner == BS_OWNER_IN_FLIGHT_TO_VULKAN))
    return BS_INTEROP_ERR_IN_FLIGHT;
  BsVkCudaSession *s = buf->session;
  // Required CUDA teardown order: free mapped pointer BEFORE destroying extMem.
  if (buf->cuda_dev_ptr) {
    (void)s->ops.free_mapped_buffer(s->ops.ctx, buf->cuda_dev_ptr);
    buf->cuda_dev_ptr = NULL;
  }
  if (buf->cuda_ext_mem) {
    (void)s->ops.destroy_ext_mem(s->ops.ctx, buf->cuda_ext_mem);
    buf->cuda_ext_mem = NULL;
  }
  if (s->live_mem_count) s->live_mem_count--;
  memset(buf, 0, sizeof *buf);
  return BS_INTEROP_OK;
}

BsInteropStatus bs_vk_cuda_sem_import_fd(BsVkCudaSession *s, BsOwnedFd *fd,
                                         BsInteropSemKind kind,
                                         uint64_t initial_value,
                                         BsInteropSemaphore *out) {
  const BsVkCudaOps *ops = (s && s->initialized) ? &s->ops : NULL;
  if (out) memset(out, 0, sizeof *out);
  if (!fd || fd->owner != BS_FD_CALLER || fd->fd < 0)
    return BS_INTEROP_ERR_BAD_FD;
  if (!s || !s->initialized || !out ||
      (kind != BS_INTEROP_SEM_BINARY && kind != BS_INTEROP_SEM_TIMELINE)) {
    bs_owned_fd_close(fd, ops);
    return BS_INTEROP_ERR_INVALID_ARG;
  }
  if (kind == BS_INTEROP_SEM_TIMELINE && !s->has_timeline_semaphore) {
    bs_owned_fd_close(fd, ops);
    return BS_INTEROP_ERR_MISSING_EXT;
  }
  void *ext_sem = NULL;
  int rc = s->ops.import_sem_fd(s->ops.ctx, fd->fd, kind, &ext_sem);
  s->last_backend_rc = rc;
  if (rc != 0 || !ext_sem) {
    bs_owned_fd_close(fd, ops);
    return BS_INTEROP_ERR_IMPORT_FAILED;
  }
  (void)bs_owned_fd_release_to_cuda(fd);
  *out = (BsInteropSemaphore){
      .session = s,
      .cuda_ext_sem = ext_sem,
      .kind = kind,
      .last_signaled = kind == BS_INTEROP_SEM_TIMELINE ? initial_value : 0u,
      .last_waited = kind == BS_INTEROP_SEM_TIMELINE ? initial_value : 0u,
      .fd_state = BS_FD_TRANSFERRED_TO_CUDA,
  };
  s->live_sem_count++;
  return BS_INTEROP_OK;
}

BsInteropStatus bs_vk_cuda_sem_destroy(BsInteropSemaphore *sem) {
  if (!sem) return BS_INTEROP_ERR_INVALID_ARG;
  if (!sem->session) return BS_INTEROP_OK;
  BsVkCudaSession *s = sem->session;
  if (sem->cuda_ext_sem) {
    (void)s->ops.destroy_ext_sem(s->ops.ctx, sem->cuda_ext_sem);
    sem->cuda_ext_sem = NULL;
  }
  if (s->live_sem_count) s->live_sem_count--;
  memset(sem, 0, sizeof *sem);
  return BS_INTEROP_OK;
}

BsInteropStatus bs_vk_cuda_mark_vulkan_released(
    BsInteropBuffer *buf, const BsInteropSemaphore *vk_to_cuda,
    uint64_t signal_value) {
  if (!buf || !buf->session || !vk_to_cuda || vk_to_cuda->session != buf->session)
    return BS_INTEROP_ERR_INVALID_ARG;
  if (buf->owner != BS_OWNER_VULKAN) return BS_INTEROP_ERR_BAD_OWNER;
  if (vk_to_cuda->kind == BS_INTEROP_SEM_TIMELINE &&
      signal_value <= vk_to_cuda->last_waited)
    return BS_INTEROP_ERR_NON_MONOTONIC;
  buf->pending_value =
      vk_to_cuda->kind == BS_INTEROP_SEM_TIMELINE ? signal_value : 0u;
  buf->owner = BS_OWNER_IN_FLIGHT_TO_CUDA;
  return BS_INTEROP_OK;
}

BsInteropStatus bs_vk_cuda_acquire_cuda(BsInteropBuffer *buf,
                                        BsInteropSemaphore *vk_to_cuda,
                                        void *cuda_stream) {
  if (!buf || !buf->session || !vk_to_cuda || vk_to_cuda->session != buf->session)
    return BS_INTEROP_ERR_INVALID_ARG;
  if (buf->owner != BS_OWNER_IN_FLIGHT_TO_CUDA) return BS_INTEROP_ERR_BAD_OWNER;
  BsVkCudaSession *s = buf->session;
  int rc = s->ops.wait_sem_async(s->ops.ctx, vk_to_cuda->cuda_ext_sem,
                                 vk_to_cuda->kind, buf->pending_value,
                                 cuda_stream);
  s->last_backend_rc = rc;
  if (rc != 0) return BS_INTEROP_ERR_SYNC_FAILED;
  if (vk_to_cuda->kind == BS_INTEROP_SEM_TIMELINE)
    vk_to_cuda->last_waited = buf->pending_value;
  buf->owner = BS_OWNER_CUDA;
  buf->last_epoch = s->history_epoch;
  return BS_INTEROP_OK;
}

BsInteropStatus bs_vk_cuda_release_cuda(BsInteropBuffer *buf,
                                        BsInteropSemaphore *cuda_to_vk,
                                        uint64_t signal_value,
                                        void *cuda_stream) {
  if (!buf || !buf->session || !cuda_to_vk || cuda_to_vk->session != buf->session)
    return BS_INTEROP_ERR_INVALID_ARG;
  if (buf->owner != BS_OWNER_CUDA) return BS_INTEROP_ERR_BAD_OWNER;
  if (cuda_to_vk->kind == BS_INTEROP_SEM_TIMELINE &&
      signal_value <= cuda_to_vk->last_signaled)
    return BS_INTEROP_ERR_NON_MONOTONIC;
  BsVkCudaSession *s = buf->session;
  uint64_t val = cuda_to_vk->kind == BS_INTEROP_SEM_TIMELINE ? signal_value : 0u;
  int rc = s->ops.signal_sem_async(s->ops.ctx, cuda_to_vk->cuda_ext_sem,
                                   cuda_to_vk->kind, val, cuda_stream);
  s->last_backend_rc = rc;
  if (rc != 0) return BS_INTEROP_ERR_SYNC_FAILED;
  if (cuda_to_vk->kind == BS_INTEROP_SEM_TIMELINE)
    cuda_to_vk->last_signaled = val;
  buf->pending_value = val;
  buf->owner = BS_OWNER_IN_FLIGHT_TO_VULKAN;
  return BS_INTEROP_OK;
}

BsInteropStatus bs_vk_cuda_mark_vulkan_acquired(BsInteropBuffer *buf) {
  if (!buf || !buf->session) return BS_INTEROP_ERR_INVALID_ARG;
  if (buf->owner != BS_OWNER_IN_FLIGHT_TO_VULKAN) return BS_INTEROP_ERR_BAD_OWNER;
  buf->owner = BS_OWNER_VULKAN;
  return BS_INTEROP_OK;
}
