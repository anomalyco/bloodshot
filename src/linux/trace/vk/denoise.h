// GPU à trous denoiser for the Vulkan ray-query path tracer. Included solely
// by vk/dispatch.c so no new translation unit is needed in src/package.blood.
//
// Because v->pixels already holds the full-frame 2 x 96 B/px diffuse and glossy
// Pixel planes on-device, pass 0 reads lobes and guide fields straight from
// v->pixels (and validates sample counts/finiteness into a 16 B status buffer),
// while later passes ping-pong between 16 B/px vec4 planes. When
// BLOODSHOT_AOV_DIR is unset, only the final 16 B/px RGBA plate and 16 B
// status word cross back to the host (-91.7% at 1080p vs 192 B/px).
#pragma once

static const uint32_t vk_denoise_code[] = {
#include "denoise.spv.inc"
};

enum { VkDenoiseBindings = 6, VkDenoiseStatusBytes = 16 };

typedef struct {
  uint32_t width, height, pass_idx, flags;
  float budget, coverage_in, phi_n2, phi_z_step;
  float slope, pupil, inv_focus;
  uint32_t samples;
} VkDenoiseParams;
static_assert(sizeof(VkDenoiseParams) == 48);

typedef struct {
  VkDescriptorSetLayout bindings;
  VkDescriptorPool descriptors;
  VkDescriptorSet sets[2];
  VkPipelineLayout layout;
  VkShaderModule shader;
  VkPipeline pipeline;
  Buffer diff[2], gloss[2], status, out_read;
} VkDenoise;

static void vk_denoise_free_buffers(Vulkan *v, VkDenoise *dn) {
  if (!v->device || !v->queue) return;
  bs_vk_free(v, &dn->diff[0]);
  bs_vk_free(v, &dn->diff[1]);
  bs_vk_free(v, &dn->gloss[0]);
  bs_vk_free(v, &dn->gloss[1]);
  bs_vk_free(v, &dn->status);
  bs_vk_free(v, &dn->out_read);
}

static void vk_denoise_free(Vulkan *v, VkDenoise *dn) {
  if (v->device && v->queue) {
    v->fn.DeviceWaitIdle(v->device);
    if (dn->pipeline) v->fn.DestroyPipeline(v->device, dn->pipeline, NULL);
    if (dn->shader) v->fn.DestroyShaderModule(v->device, dn->shader, NULL);
    if (dn->layout) v->fn.DestroyPipelineLayout(v->device, dn->layout, NULL);
    if (dn->descriptors) v->fn.DestroyDescriptorPool(v->device, dn->descriptors, NULL);
    if (dn->bindings) v->fn.DestroyDescriptorSetLayout(v->device, dn->bindings, NULL);
    vk_denoise_free_buffers(v, dn);
  }
  *dn = (VkDenoise){0};
}

static bool vk_denoise_eligible(const Vulkan *v, const Exposure *e, unsigned samples) {
  const float *c = e->world->c;
  if (!(c[BS_CAM_DENOISE_PASSES] > 0.f)) return false;
  unsigned passes = (unsigned)c[BS_CAM_DENOISE_PASSES];
  if (!passes || passes > 6u || !samples || !e->glossy || e->budget ||
      c[BS_CAM_HISTORY_COUNT] || e->cropped)
    return false;
  if (!e->width || !e->height) return false;
  const VkPhysicalDeviceLimits *lim = &v->properties.limits;
  if (lim->maxPerStageDescriptorStorageBuffers < VkDenoiseBindings ||
      lim->maxPushConstantsSize < sizeof(VkDenoiseParams))
    return false;
  uint32_t gx = (e->width + 7u) / 8u, gy = (e->height + 7u) / 8u;
  if (gx > lim->maxComputeWorkGroupCount[0] || gy > lim->maxComputeWorkGroupCount[1])
    return false;
  size_t limit = lim->maxStorageBufferRange;
  if (v->maxAllocation < limit) limit = (size_t)v->maxAllocation;
  uint64_t px = (uint64_t)e->width * e->height;
  return px <= limit / sizeof(V4);
}

static const char *vk_denoise_init_pipeline(Vulkan *v, VkDenoise *dn) {
  if (dn->pipeline) return NULL;
  VkDescriptorSetLayoutBinding b[VkDenoiseBindings];
  for (unsigned i = 0; i < VkDenoiseBindings; i++) {
    b[i] = (VkDescriptorSetLayoutBinding){
      .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
  }
  VkDescriptorSetLayoutCreateInfo sl = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    .bindingCount = VkDenoiseBindings, .pBindings = b,
  };
  BS_VK(v->fn.CreateDescriptorSetLayout(v->device, &sl, NULL, &dn->bindings));
  VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u * VkDenoiseBindings };
  VkDescriptorPoolCreateInfo pi = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &size,
  };
  BS_VK(v->fn.CreateDescriptorPool(v->device, &pi, NULL, &dn->descriptors));
  VkDescriptorSetLayout layouts[2] = { dn->bindings, dn->bindings };
  VkDescriptorSetAllocateInfo ai = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    .descriptorPool = dn->descriptors, .descriptorSetCount = 2, .pSetLayouts = layouts,
  };
  BS_VK(v->fn.AllocateDescriptorSets(v->device, &ai, dn->sets));
  VkPushConstantRange range = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkDenoiseParams) };
  VkPipelineLayoutCreateInfo li = {
    .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    .setLayoutCount = 1, .pSetLayouts = &dn->bindings,
    .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
  };
  BS_VK(v->fn.CreatePipelineLayout(v->device, &li, NULL, &dn->layout));
  VkShaderModuleCreateInfo mi = {
    .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    .codeSize = sizeof vk_denoise_code, .pCode = vk_denoise_code,
  };
  BS_VK(v->fn.CreateShaderModule(v->device, &mi, NULL, &dn->shader));
  VkComputePipelineCreateInfo ci = {
    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    .stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = dn->shader, .pName = "main",
    },
    .layout = dn->layout,
  };
  BS_VK(v->fn.CreateComputePipelines(v->device, v->cache, 1, &ci, NULL, &dn->pipeline));
  return NULL;
}

static const char *vk_denoise_prepare(Vulkan *v, VkDenoise *dn, size_t n,
                                      unsigned passes, bool defer_out) {
  BS_CHECK(vk_denoise_init_pipeline(v, dn));
  size_t plane = n * sizeof(V4);
  // Pass 0 reads directly from v->pixels and writes slot 1, so single-pass
  // and two-pass runs skip allocating unused ping-pong planes.
  size_t d0 = passes >= 2u ? plane : 16u;
  size_t g1 = passes >= 2u ? plane : 16u;
  size_t g0 = passes >= 3u ? plane : 16u;
  uint32_t rw_src = BS_STORAGE | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  BS_CHECK(bs_vk_buffer(v, &dn->diff[0], d0, rw_src, false));
  BS_CHECK(bs_vk_buffer(v, &dn->diff[1], plane, rw_src, false));
  BS_CHECK(bs_vk_buffer(v, &dn->gloss[0], g0, BS_STORAGE, false));
  BS_CHECK(bs_vk_buffer(v, &dn->gloss[1], g1, BS_STORAGE, false));
  BS_CHECK(bs_vk_buffer(v, &dn->status, VkDenoiseStatusBytes, BS_STORAGE, true));
  if (defer_out)
    BS_CHECK(bs_vk_buffer(v, &dn->out_read, plane, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
  const uint32_t init[4] = { UINT32_MAX, 0u, 0u, 0u };
  memcpy(dn->status.host, init, sizeof init);
  return NULL;
}

static void vk_denoise_bind(Vulkan *v, VkDenoise *dn) {
  VkDescriptorBufferInfo info[2 * VkDenoiseBindings];
  VkWriteDescriptorSet writes[2 * VkDenoiseBindings];
  for (unsigned s = 0; s < 2u; s++) {
    unsigned o = s ^ 1u;
    const Buffer *order[VkDenoiseBindings] = {
      &v->pixels, &dn->diff[s], &dn->gloss[s], &dn->diff[o], &dn->gloss[o], &dn->status,
    };
    for (unsigned i = 0; i < VkDenoiseBindings; i++) {
      unsigned k = s * VkDenoiseBindings + i;
      info[k] = (VkDescriptorBufferInfo){ order[i]->handle, 0, order[i]->size };
      writes[k] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dn->sets[s], .dstBinding = i, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = info + k,
      };
    }
  }
  v->fn.UpdateDescriptorSets(v->device, 2u * VkDenoiseBindings, writes, 0, NULL);
}

static void vk_denoise_record(Vulkan *v, VkDenoise *dn, const Exposure *e,
                              unsigned passes, unsigned samples,
                              bool need_host_raw, size_t raw_bytes) {
  const float *c = e->world->c;
  bool no_hist = !c[BS_CAM_HISTORY_COUNT];
  bool wide = (e->control & Wide) != 0;
  float budget = c[BS_CAM_OPAQUE_SPP] && c[BS_CAM_OPAQUE_SPP] < c[BS_CAM_SPP]
                 ? c[BS_CAM_OPAQUE_SPP] : c[BS_CAM_SPP];
  float cov_in = sat(c[BS_CAM_IN_COVERAGE_FILTER]);
  float phi_n2 = sq(c[BS_CAM_PHI_N]);
  bool moving = c[BS_CAM_CLOSE_TAN_HALF_FOV] > 0.f;
  float slope = moving ? .5f * (c[BS_CAM_TAN_HALF_FOV] + c[BS_CAM_CLOSE_TAN_HALF_FOV])
                       : c[BS_CAM_TAN_HALF_FOV];
  float lr = moving ? .5f * (c[BS_CAM_LENS_RADIUS] + c[BS_CAM_CLOSE_LENS_RADIUS])
                    : c[BS_CAM_LENS_RADIUS];
  float inv_focus = moving ? .5f * (1.f / c[BS_CAM_FOCUS] + 1.f / c[BS_CAM_CLOSE_FOCUS])
                           : 1.f / c[BS_CAM_FOCUS];
  uint32_t gx = (e->width + 7u) / 8u, gy = (e->height + 7u) / 8u;

  v->fn.CmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dn->pipeline);
  for (unsigned j = 0; j < passes; j++) {
    bs_vk_barrier(v, BS_COMPUTE, VK_ACCESS_SHADER_WRITE_BIT, BS_COMPUTE,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    bool last = j + 1u == passes;
    bool last_cov = no_hist && last && c[BS_CAM_IN_COVERAGE_FILTER] > 0.f;
    float pupil = (last_cov && slope > 0.f && !wide) ? lr * (float)e->height / (2.f * slope) : 0.f;
    VkDenoiseParams dp = {
      .width = e->width, .height = e->height, .pass_idx = j,
      .flags = (last ? 1u : 0u) | (no_hist ? 2u : 0u) | (wide ? 4u : 0u),
      .budget = budget, .coverage_in = cov_in, .phi_n2 = phi_n2,
      .phi_z_step = c[BS_CAM_PHI_Z] * (float)(1u << j),
      .slope = slope, .pupil = pupil, .inv_focus = inv_focus,
      .samples = samples,
    };
    v->fn.CmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dn->layout,
                                0, 1, &dn->sets[j & 1u], 0, NULL);
    v->fn.CmdPushConstants(v->cmd, dn->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof dp, &dp);
    v->fn.CmdDispatch(v->cmd, gx, gy, 1u);
  }

  bs_vk_barrier(v, BS_COMPUTE, VK_ACCESS_SHADER_WRITE_BIT,
                BS_TRANSFER | VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT);
  if (need_host_raw) {
    VkBufferCopy raw = { 0, 0, raw_bytes };
    v->fn.CmdCopyBuffer(v->cmd, v->pixels.handle, v->read.handle, 1, &raw);
  }
}

static void vk_denoise_copy(Vulkan *v, VkDenoise *dn, unsigned passes, bool need_host_raw, size_t plane) {
  VkBuffer dst = need_host_raw ? dn->out_read.handle : v->read.handle;
  VkBufferCopy out = { 0, 0, plane };
  v->fn.CmdCopyBuffer(v->cmd, dn->diff[passes & 1u].handle, dst, 1, &out);
  bs_vk_barrier(v, BS_TRANSFER, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}
