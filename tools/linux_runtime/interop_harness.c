// 0-GPU C23 unit tests for src/linux/vk_cuda_interop.c and BsAovMaps in fx_banks.c.
#define _GNU_SOURCE
#include "src/linux/vk_cuda_interop.h"
#include "src/linux/effects.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  int fail_import_mem, fail_map, fail_import_sem;
  int bridge_closes, cuda_closes, seq, free_seq, destroy_mem_seq, destroy_sem_count;
  int cuda_owned_fds[16], n_cuda_fds;
  uint64_t last_wait_val, last_sig_val;
} Mock;

static int m_close(void *ctx, int fd) { Mock *m = ctx; m->bridge_closes++; return close(fd); }
static int m_import_mem(void *ctx, int fd, const BsInteropMemDesc *d, void **out) {
  Mock *m = ctx; (void)d;
  if (m->fail_import_mem) return 999;
  assert(m->n_cuda_fds < 16);
  m->cuda_owned_fds[m->n_cuda_fds++] = fd;
  *out = (void *)(uintptr_t)(0x1000 + m->n_cuda_fds);
  return 0;
}
static int m_map(void *ctx, void *em, uint64_t off, uint64_t sz, void **out) {
  Mock *m = ctx; (void)em; (void)off; (void)sz;
  if (m->fail_map) return 888;
  *out = (void *)(uintptr_t)0x2000;
  return 0;
}
static int m_free(void *ctx, void *p) { Mock *m = ctx; (void)p; m->free_seq = ++m->seq; return 0; }
static int m_destroy_mem(void *ctx, void *em) {
  Mock *m = ctx; (void)em;
  m->destroy_mem_seq = ++m->seq;
  if (m->n_cuda_fds > 0) {
    assert(close(m->cuda_owned_fds[--m->n_cuda_fds]) == 0);
    m->cuda_closes++;
  }
  return 0;
}
static int m_import_sem(void *ctx, int fd, BsInteropSemKind k, void **out) {
  Mock *m = ctx; (void)k;
  if (m->fail_import_sem) return 777;
  assert(m->n_cuda_fds < 16);
  m->cuda_owned_fds[m->n_cuda_fds++] = fd;
  *out = (void *)(uintptr_t)(0x3000 + m->n_cuda_fds);
  return 0;
}
static int m_wait(void *ctx, void *es, BsInteropSemKind k, uint64_t v, void *st) {
  Mock *m = ctx; (void)es; (void)k; (void)st; m->last_wait_val = v; return 0;
}
static int m_sig(void *ctx, void *es, BsInteropSemKind k, uint64_t v, void *st) {
  Mock *m = ctx; (void)es; (void)k; (void)st; m->last_sig_val = v; return 0;
}
static int m_destroy_sem(void *ctx, void *es) {
  Mock *m = ctx; (void)es; m->destroy_sem_count++;
  if (m->n_cuda_fds > 0) {
    assert(close(m->cuda_owned_fds[--m->n_cuda_fds]) == 0);
    m->cuda_closes++;
  }
  return 0;
}
static int make_fd(void) { int p[2]; assert(pipe2(p, O_CLOEXEC) == 0); close(p[1]); return p[0]; }
static bool fd_is_open(int fd) { errno = 0; return fcntl(fd, F_GETFD) != -1; }

static void test_aov_store(void) {
  BsAovMaps maps = {0};
  uint16_t odd3[3] = {100, 32768, 65535};
  assert(bs_set_aov_map(&maps, 0, 3, 1, 1, (const uint8_t *)odd3, 6) == NULL);
  assert(maps.slot[0].w == 3 && maps.slot[0].h == 1 && maps.slot[0].ch == 1);
  assert(maps.slot[0].bytes == 6 && maps.slot[0].padded == 8 && maps.slot[0].version == 1);
  assert(maps.slot[0].data[3] == 0); // zero-padded trailing u16
  assert(maps.total_bytes == 6);

  // Invalid replace leaves slot 0 intact (transactional).
  assert(bs_set_aov_map(&maps, 0, 3, 1, 3, (const uint8_t *)odd3, 18) != NULL);
  assert(bs_set_aov_map(&maps, 16, 1, 1, 1, (const uint8_t *)odd3, 2) != NULL);
  assert(bs_set_aov_map(&maps, 0, 3, 1, 1, (const uint8_t *)odd3, 4) != NULL);
  assert(bs_set_aov_map(&maps, 0, 8193, 1, 1, (const uint8_t *)odd3, 16386) != NULL);
  assert(maps.slot[0].version == 1 && maps.slot[0].data[1] == 32768);

  // Valid RGBA16 normal slot + validation.
  uint16_t nrm[4] = {32768, 32768, 65535, 65535};
  assert(bs_set_aov_map(&maps, 1, 1, 1, 4, (const uint8_t *)nrm, 8) == NULL);
  assert(maps.slot[1].version == 2 && maps.total_bytes == 14);

  float relight[16] = {20, 1, 1, 0.5f, 0.6f, 0.62f, 1, 1, 1, 1.2f, 0.35f, 0.45f, 0.35f, 0.2f, 2.f/255.f, 0};
  assert(bs_validate_aov_effect(&maps, relight) == NULL);
  relight[1] = 0; // ch==1 rejected for normal_slot
  assert(bs_validate_aov_effect(&maps, relight) != NULL);
  relight[1] = 1; relight[14] = 0.5f; // deadzone > 0.25 rejected
  assert(bs_validate_aov_effect(&maps, relight) != NULL);
  relight[14] = 2.f/255.f; relight[15] = 2; relight[5] = 0.0f; // point light z < 0.02 rejected
  assert(bs_validate_aov_effect(&maps, relight) != NULL);

  float dof[16] = {21, 0, 0.5f, 0.08f, 12.f, 1.f, 1.f, 24, 0.85f, 2.f/255.f, 0, 0, 0, 0, 0, 0};
  assert(bs_validate_aov_effect(&maps, dof) == NULL);
  dof[12] = 1.f; // reserved word must be 0
  assert(bs_validate_aov_effect(&maps, dof) != NULL);

  float disp[16] = {22, 0, 0, 10.f, -5.f, 0.1f, 0.5f, 64.f, 8, 0.5f, 2.f/255.f, 0, 0, 0, 0, 0};
  assert(bs_validate_aov_effect(&maps, disp) == NULL);
  disp[2] = 5; // unbound mask slot
  assert(bs_validate_aov_effect(&maps, disp) != NULL);

  float sh[16] = {23, 0, 0, 0.4f, 0.6f, 0.6f, 28.f, 0.55f, 0.5f, 0.12f, 0.015f, 2.f/255.f, 0, 16, 0, 0};
  assert(bs_validate_aov_effect(&maps, sh) != NULL); // mode 0 requires depth_slot_plus1 >= 1
  sh[12] = 1; // mode 1 allows depth_slot_plus1 == 0 and alpha_slot_plus1 == 0
  assert(bs_validate_aov_effect(&maps, sh) == NULL);
  sh[15] = 0.1f; // reserved word
  assert(bs_validate_aov_effect(&maps, sh) != NULL);

  // bs_effects accepts 20..23, rejects 24, keeps mix rule.
  FxPlan plan = {0};
  dof[12] = 0;
  assert(bs_effects(dof, 16, &plan) == NULL && plan.count == 1 && plan.aov && !plan.backdrop);
  float bad_tag[16] = {24};
  assert(bs_effects(bad_tag, 16, &plan) != NULL);
  float bad_mix[17] = {0};
  memcpy(bad_mix, dof, 16 * sizeof(float));
  bad_mix[16] = 0.5f;
  assert(bs_effects(bad_mix, 17, &plan) != NULL);

  // Clear slot 0 and verify total_bytes.
  assert(bs_set_aov_map(&maps, 0, 0, 0, 0, NULL, 0) == NULL);
  assert(maps.slot[0].data == NULL && maps.slot[0].version == 0 && maps.total_bytes == 8);
  bs_clear_aov_maps(&maps);
  assert(maps.total_bytes == 0 && maps.slot[1].data == NULL);
}

int main(void) {
  BsVkCudaOps def = {0};
  BsInteropStatus dst = bs_vk_cuda_default_ops(&def);
  assert(dst == (bs_vk_cuda_compiled_enabled() ? BS_INTEROP_ERR_UNVERIFIED_STUB : BS_INTEROP_ERR_DISABLED));

  char json[256];
  assert(bs_vk_cuda_format_egl_icd_json(json, sizeof json, NULL, NULL));
  assert(strstr(json, "libEGL_nvidia.so.0") && strstr(json, "1.4.329"));
  assert(!bs_vk_cuda_format_egl_icd_json(json, 16, NULL, NULL));
  assert(!bs_vk_cuda_format_egl_icd_json(json, sizeof json, "bad\"path", "1.4"));

  uint8_t u0[16] = {0};
  uint8_t ua[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
  uint8_t ub[16] = {16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1};
  assert(bs_vk_cuda_uuid_is_zero(u0) && !bs_vk_cuda_uuid_equal(u0, u0));
  assert(bs_vk_cuda_uuid_equal(ua, ua) && !bs_vk_cuda_uuid_equal(ua, ub));

  BsVkDeviceCaps vk = {
    .vk_queue_family = 0, .is_software = false,
    .has_external_memory_fd = true, .has_external_semaphore_fd = true,
    .has_timeline_semaphore = true,
  };
  memcpy(vk.device_uuid, ua, 16);
  BsCudaDeviceInfo cdevs[2] = {{.cuda_ordinal = 0}, {.cuda_ordinal = 3}};
  memcpy(cdevs[0].device_uuid, ub, 16);
  memcpy(cdevs[1].device_uuid, ua, 16);
  int ord = -1;
  assert(bs_vk_cuda_match_device(&vk, cdevs, 2, true, &ord) == BS_INTEROP_OK && ord == 3);
  BsVkDeviceCaps bad = vk; bad.is_software = true;
  assert(bs_vk_cuda_match_device(&bad, cdevs, 2, false, &ord) == BS_INTEROP_ERR_SOFTWARE_ADAPTER);
  bad = vk; bad.has_external_memory_fd = false;
  assert(bs_vk_cuda_match_device(&bad, cdevs, 2, false, &ord) == BS_INTEROP_ERR_MISSING_EXT);
  bad = vk; bad.has_timeline_semaphore = false;
  assert(bs_vk_cuda_match_device(&bad, cdevs, 2, true, &ord) == BS_INTEROP_ERR_MISSING_EXT);
  bad = vk; memset(bad.device_uuid, 0, 16);
  assert(bs_vk_cuda_match_device(&bad, cdevs, 2, false, &ord) == BS_INTEROP_ERR_ZERO_UUID);
  BsCudaDeviceInfo dup[2] = {cdevs[1], cdevs[1]}; dup[1].cuda_ordinal = 2;
  assert(bs_vk_cuda_match_device(&vk, dup, 2, false, &ord) == BS_INTEROP_ERR_UUID_MISMATCH);

  Mock mock = {0};
  BsVkCudaOps ops = {
    .ctx = &mock, .import_mem_fd = m_import_mem, .map_mem_buffer = m_map,
    .free_mapped_buffer = m_free, .destroy_ext_mem = m_destroy_mem,
    .import_sem_fd = m_import_sem, .wait_sem_async = m_wait,
    .signal_sem_async = m_sig, .destroy_ext_sem = m_destroy_sem,
    .close_fd = m_close,
  };
  BsVkCudaSession s;
  assert(bs_vk_cuda_session_init(&s, &vk, cdevs, 2, true, NULL) == dst);
  assert(bs_vk_cuda_session_init(&s, &vk, cdevs, 2, true, &ops) == BS_INTEROP_OK);
  assert(!s.live_verified && s.cuda_ordinal == 3 && s.history_epoch == 1);

  int raw = make_fd();
  BsOwnedFd fd = bs_owned_fd_empty();
  assert(bs_owned_fd_adopt(&fd, raw) == BS_INTEROP_OK);
  assert(bs_owned_fd_adopt(&fd, raw) == BS_INTEROP_ERR_BAD_FD);
  BsInteropMemDesc md_bad = {.allocation_size = 4096, .offset = 128, .buffer_size = 1024};
  BsInteropBuffer buf = {0};
  assert(bs_vk_cuda_mem_import_fd(&s, &fd, &md_bad, &buf) == BS_INTEROP_ERR_ALIGNMENT);
  assert(fd.owner == BS_FD_CLOSED && fd.fd == -1 && !fd_is_open(raw) && mock.bridge_closes == 1);

  raw = make_fd(); fd = bs_owned_fd_empty(); assert(bs_owned_fd_adopt(&fd, raw) == BS_INTEROP_OK);
  BsInteropMemDesc md_ded = {.allocation_size = 4096, .offset = 256, .buffer_size = 1024, .dedicated = true};
  assert(bs_vk_cuda_mem_import_fd(&s, &fd, &md_ded, &buf) == BS_INTEROP_ERR_ALIGNMENT);
  assert(fd.owner == BS_FD_CLOSED && !fd_is_open(raw) && mock.bridge_closes == 2);

  BsInteropMemDesc md_ok = {.allocation_size = 65536, .offset = 0, .buffer_size = 65536, .dedicated = true};
  mock.fail_import_mem = 1;
  raw = make_fd(); fd = bs_owned_fd_empty(); assert(bs_owned_fd_adopt(&fd, raw) == BS_INTEROP_OK);
  assert(bs_vk_cuda_mem_import_fd(&s, &fd, &md_ok, &buf) == BS_INTEROP_ERR_IMPORT_FAILED);
  assert(fd.owner == BS_FD_CLOSED && !fd_is_open(raw) && mock.bridge_closes == 3);
  mock.fail_import_mem = 0;

  mock.fail_map = 1;
  raw = make_fd(); fd = bs_owned_fd_empty(); assert(bs_owned_fd_adopt(&fd, raw) == BS_INTEROP_OK);
  assert(bs_vk_cuda_mem_import_fd(&s, &fd, &md_ok, &buf) == BS_INTEROP_ERR_MAP_FAILED);
  assert(fd.owner == BS_FD_TRANSFERRED_TO_CUDA && mock.bridge_closes == 3 && mock.cuda_closes == 1 && !fd_is_open(raw));
  bs_owned_fd_close(&fd, &ops);
  assert(mock.bridge_closes == 3);
  mock.fail_map = 0;

  raw = make_fd(); fd = bs_owned_fd_empty(); assert(bs_owned_fd_adopt(&fd, raw) == BS_INTEROP_OK);
  assert(bs_vk_cuda_mem_import_fd(&s, &fd, &md_ok, &buf) == BS_INTEROP_OK);
  assert(fd.owner == BS_FD_TRANSFERRED_TO_CUDA && fd_is_open(raw) && mock.bridge_closes == 3);
  bs_owned_fd_close(&fd, &ops);
  assert(fd_is_open(raw) && mock.bridge_closes == 3);

  BsInteropSemaphore vk_to_cuda = {0}, cuda_to_vk = {0};
  int sf1 = make_fd(), sf2 = make_fd();
  BsOwnedFd sfd1 = bs_owned_fd_empty(), sfd2 = bs_owned_fd_empty();
  assert(bs_owned_fd_adopt(&sfd1, sf1) == BS_INTEROP_OK);
  assert(bs_owned_fd_adopt(&sfd2, sf2) == BS_INTEROP_OK);
  assert(bs_vk_cuda_sem_import_fd(&s, &sfd1, BS_INTEROP_SEM_TIMELINE, 0, &vk_to_cuda) == BS_INTEROP_OK);
  assert(bs_vk_cuda_sem_import_fd(&s, &sfd2, BS_INTEROP_SEM_TIMELINE, 0, &cuda_to_vk) == BS_INTEROP_OK);

  assert(bs_vk_cuda_acquire_cuda(&buf, &vk_to_cuda, NULL) == BS_INTEROP_ERR_BAD_OWNER);
  assert(bs_vk_cuda_mark_vulkan_released(&buf, &vk_to_cuda, 0) == BS_INTEROP_ERR_NON_MONOTONIC);
  assert(bs_vk_cuda_mark_vulkan_released(&buf, &vk_to_cuda, 1) == BS_INTEROP_OK);
  assert(bs_vk_cuda_mem_destroy(&buf, false) == BS_INTEROP_ERR_IN_FLIGHT);
  assert(bs_vk_cuda_reset_history(&s) == 2);
  assert(bs_vk_cuda_acquire_cuda(&buf, &vk_to_cuda, NULL) == BS_INTEROP_OK && mock.last_wait_val == 1 && buf.last_epoch == 2);
  assert(bs_vk_cuda_release_cuda(&buf, &cuda_to_vk, 0, NULL) == BS_INTEROP_ERR_NON_MONOTONIC);
  assert(bs_vk_cuda_release_cuda(&buf, &cuda_to_vk, 1, NULL) == BS_INTEROP_OK && mock.last_sig_val == 1);
  assert(bs_vk_cuda_mark_vulkan_acquired(&buf) == BS_INTEROP_OK && buf.owner == BS_OWNER_VULKAN);

  assert(bs_vk_cuda_session_shutdown(&s) == BS_INTEROP_ERR_IN_FLIGHT);
  mock.free_seq = mock.destroy_mem_seq = 0;
  assert(bs_vk_cuda_mem_destroy(&buf, false) == BS_INTEROP_OK);
  assert(mock.free_seq > 0 && mock.free_seq < mock.destroy_mem_seq);
  assert(bs_vk_cuda_sem_destroy(&vk_to_cuda) == BS_INTEROP_OK);
  assert(bs_vk_cuda_sem_destroy(&cuda_to_vk) == BS_INTEROP_OK);
  assert(mock.n_cuda_fds == 0 && mock.cuda_closes == 4 && mock.bridge_closes == 3);
  assert(bs_vk_cuda_session_shutdown(&s) == BS_INTEROP_OK);

  test_aov_store();
  printf("INTEROP_AND_AOV_STORE_PASS (enabled=%d, bridge_closes=%d, cuda_closes=%d, status=%s)\n",
         bs_vk_cuda_compiled_enabled() ? 1 : 0, mock.bridge_closes, mock.cuda_closes,
         BS_VK_CUDA_RUNTIME_STATUS);
  return 0;
}
