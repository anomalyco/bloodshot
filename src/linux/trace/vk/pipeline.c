#include "internal.h"
#include <stdio.h>
#include <time.h>

static const uint32_t code[]={
#include "path.spv.inc"
};

enum { Buffers=8, Rays=8, Textures=9, Bindings=10 };

static const char *initialize(Vulkan *v) {
  VkDescriptorSetLayoutBinding bindings[Bindings]={0};
  for (unsigned i=0;i<Bindings;i++) {
    bindings[i]=(VkDescriptorSetLayoutBinding){.binding=i,.descriptorCount=1,
      .descriptorType=i==Rays ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR :
                      i==Textures ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
  }
  VkDescriptorSetLayoutCreateInfo set={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                      .bindingCount=Bindings,.pBindings=bindings};
  VkDescriptorSetLayout bindingsLayout=NULL;
  BS_VK(v->fn.CreateDescriptorSetLayout(v->device,&set,NULL,&bindingsLayout));
  v->bindings=bindingsLayout;
  VkDescriptorPoolSize sizes[]={{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2*Buffers},
    {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,2},{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,2}};
  VkDescriptorPoolCreateInfo pool={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                  .maxSets=2,.poolSizeCount=3,.pPoolSizes=sizes};
  VkDescriptorPool poolHandle=NULL;
  BS_VK(v->fn.CreateDescriptorPool(v->device,&pool,NULL,&poolHandle));
  v->descriptors=poolHandle;
  VkDescriptorSetAllocateInfo desc={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    .descriptorPool=v->descriptors,.descriptorSetCount=1,.pSetLayouts=&v->bindings};
  BS_VK(v->fn.AllocateDescriptorSets(v->device,&desc,&v->set));
  VkPushConstantRange range={VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Tile)};
  VkPipelineLayoutCreateInfo layout={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    .setLayoutCount=1,.pSetLayouts=&v->bindings,.pushConstantRangeCount=1,.pPushConstantRanges=&range};
  VkPipelineLayout layoutHandle=NULL;
  BS_VK(v->fn.CreatePipelineLayout(v->device,&layout,NULL,&layoutHandle));
  v->layout=layoutHandle;
  VkShaderModuleCreateInfo module={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize=sizeof code,.pCode=code};
  VkShaderModule shader=NULL;
  BS_VK(v->fn.CreateShaderModule(v->device,&module,NULL,&shader));
  v->shader=shader;
  return bs_vk_cache(v,bs_vk_hash(code,sizeof code));
}

static void bind_scene(Vulkan *v,VkDescriptorSet set,const Buffer *aux) {
  const Buffer *order[Buffers]={&v->camera,&v->draws,&v->geo.indices,&v->geo.vertices,
                               &v->atlas.metadata,&v->tables,&v->pixels,aux};
  VkDescriptorBufferInfo info[Buffers];
  VkWriteDescriptorSet writes[Bindings];
  for (unsigned i=0;i<Bindings;i++) {
    writes[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet=set,.dstBinding=i,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    if (i<Buffers) {
      info[i]=(VkDescriptorBufferInfo){order[i]->handle,0,order[i]->size};
      writes[i].pBufferInfo=info+i;
    }
  }
  VkWriteDescriptorSetAccelerationStructureKHR accel={
    .sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
    .accelerationStructureCount=1,.pAccelerationStructures=&v->geo.top.handle};
  writes[Rays].descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
  writes[Rays].pNext=&accel;
  VkDescriptorImageInfo image={v->atlas.sampler,v->atlas.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  writes[Textures].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[Textures].pImageInfo=&image;
  v->fn.UpdateDescriptorSets(v->device,Bindings,writes,0,NULL);
}

void bs_vk_bind(Vulkan *v) { bind_scene(v,v->set,&v->aux); }

static const char *specialize(Vulkan *v,VkShaderModule shader,unsigned bits,VkPipeline *p) {
  VkSpecializationMapEntry fields[Specializations];
  uint32_t values[Specializations];
  for (unsigned i=0;i<Specializations;i++) {
    fields[i]=(VkSpecializationMapEntry){i,4*i,4};
    values[i]=(bits>>i)&1u;
  }
  VkSpecializationInfo spec={Specializations,fields,sizeof values,values};
  VkComputePipelineCreateInfo compute={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,
            .module=shader,.pName="main",.pSpecializationInfo=&spec},.layout=v->layout};
  BS_VK(v->fn.CreateComputePipelines(v->device,v->cache,1,&compute,NULL,p));
  return NULL;
}

const char *bs_vk_shafts(Vulkan *v,unsigned bits,const Buffer *plate) {
  static const uint32_t shafts[]={
#include "shafts.spv.inc"
  };
  if (!v->shaftSet) {
    VkDescriptorSetAllocateInfo desc={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool=v->descriptors,.descriptorSetCount=1,.pSetLayouts=&v->bindings};
    VkDescriptorSet set=NULL;
    BS_VK(v->fn.AllocateDescriptorSets(v->device,&desc,&set));
    v->shaftSet=set;
  }
  if (!v->shafts.handle || v->shafts.bits!=bits) {
    VkShaderModuleCreateInfo module={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize=sizeof shafts,.pCode=shafts};
    VkShaderModule shader=NULL;
    BS_VK(v->fn.CreateShaderModule(v->device,&module,NULL,&shader));
    VkPipeline p=NULL;
    const char *error=specialize(v,shader,bits,&p);
    v->fn.DestroyShaderModule(v->device,shader,NULL);
    if (error) return error;
    if (v->shafts.handle) v->fn.DestroyPipeline(v->device,v->shafts.handle,NULL);
    v->shafts=(Pipeline){.bits=bits,.handle=p};
    bs_vk_save(v,bs_vk_hash(code,sizeof code));
  }
  bind_scene(v,v->shaftSet,plate);
  return NULL;
}

const char *bs_vk_pipeline(Vulkan *v,unsigned bits,VkPipeline *p) {
  if (!v->shader) BS_CHECK(initialize(v));
  Pipeline *slot=v->pipelines;
  for (unsigned j=0;j<Variants;j++) {
    Pipeline *pso=v->pipelines+j;
    if (pso->handle && pso->bits==bits) {
      pso->tick=++v->tick;
      *p=pso->handle;
      return NULL;
    }
    if (pso->tick<slot->tick) slot=pso;
  }
#ifdef TIME_UTC
  struct timespec before={0},after={0};
  bool info=getenv("BLOODSHOT_GPU_INFO")!=NULL;
  if (info) timespec_get(&before,TIME_UTC);
#endif
  BS_CHECK(specialize(v,v->shader,bits,p));
#ifdef TIME_UTC
  if (info) {
    timespec_get(&after,TIME_UTC);
    double ms=(after.tv_sec-before.tv_sec)*1000.+(after.tv_nsec-before.tv_nsec)*1.e-6;
    fprintf(stderr,"trace: vulkan pipeline creation %.3f ms\n",ms);
  }
#endif
  if (slot->handle) v->fn.DestroyPipeline(v->device,slot->handle,NULL);
  *slot=(Pipeline){bits,++v->tick,*p};
  bs_vk_save(v,bs_vk_hash(code,sizeof code));
  return NULL;
}

void bs_vk_free_pipeline(Vulkan *v) {
  if (v->shafts.handle) v->fn.DestroyPipeline(v->device,v->shafts.handle,NULL);
  bs_vk_free(v,&v->shaftRead);
  for (unsigned i=0;i<Variants;i++)
    if (v->pipelines[i].handle) v->fn.DestroyPipeline(v->device,v->pipelines[i].handle,NULL);
  if (v->cache) v->fn.DestroyPipelineCache(v->device,v->cache,NULL);
  if (v->shader) v->fn.DestroyShaderModule(v->device,v->shader,NULL);
  if (v->layout) v->fn.DestroyPipelineLayout(v->device,v->layout,NULL);
  if (v->descriptors) v->fn.DestroyDescriptorPool(v->device,v->descriptors,NULL);
  if (v->bindings) v->fn.DestroyDescriptorSetLayout(v->device,v->bindings,NULL);
}
