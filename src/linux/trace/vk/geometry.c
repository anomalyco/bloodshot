// Local triangle indices and positions stay in mesh space. Changing a pose
// or a visibility set only changes the instance record in the next TLAS.
#include "internal.h"

static void destroy(Vulkan *v,Accel *a) {
  if (a->handle) v->fn.DestroyAccelerationStructureKHR(v->device,a->handle,NULL);
  bs_vk_free(v,&a->storage);
  *a=(Accel){0};
}

void bs_vk_free_geometry(Vulkan *v) {
  Geometry *g=&v->geo;
  destroy(v,&g->top);
  for (unsigned i=0;i<g->count;i++) destroy(v,&g->meshes[i].tree);
  free(g->meshes);
  bs_vk_free(v,&g->vertices);
  bs_vk_free(v,&g->indices);
  bs_vk_free(v,&g->vertexCopy);
  bs_vk_free(v,&g->indexCopy);
  bs_vk_free(v,&g->scratch);
  bs_vk_free(v,&g->instances);
  *g=(Geometry){0};
}

static const char *upload(Vulkan *v,Buffer *src,Buffer *dst,const void *p,size_t first,size_t end) {
  BS_CHECK(bs_vk_buffer(v,src,end,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true));
  BS_CHECK(bs_vk_buffer(v,dst,end,BS_INPUT|BS_ADDRESS|BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false));
  memcpy((char *)src->host+first,(const char *)p+first,end-first);
  VkBufferCopy copy={first,first,end-first};
  v->fn.CmdCopyBuffer(v->cmd,src->handle,dst->handle,1,&copy);
  return NULL;
}

static const char *bank(Vulkan *v,const Bank *b,uint64_t owner) {
  Geometry *g=&v->geo;
  unsigned n=b->ns/4;
  if (g->owner!=owner) bs_vk_free_geometry(v);
  if (g->count!=n) {
    Bottom *meshes=n ? calloc(n,sizeof *meshes) : NULL;
    if (n && !meshes) return "Vulkan mesh table allocation failed";
    for (unsigned i=n;i<g->count;i++) destroy(v,&g->meshes[i].tree);
    if (g->count && n) memcpy(meshes,g->meshes,(g->count<n ? g->count : n)*sizeof *meshes);
    free(g->meshes);
    g->meshes=meshes;
    g->count=n;
  }
  g->owner=owner;
  if (g->version==b->version) return NULL;
  if (!n) {
    BS_CHECK(bs_vk_buffer(v,&g->indices,16,BS_INPUT|BS_ADDRESS|BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false));
    BS_CHECK(bs_vk_buffer(v,&g->vertices,32,BS_INPUT|BS_ADDRESS|BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false));
    g->version=b->version;
    return NULL;
  }
  // A sampled suffix can change independently. On arbitrary edits compare
  // against our staging copies before replacing them, so a changed mesh
  // never evicts a different mesh whose geometry is still byte-identical.
  bool all=g->version<b->prefix;
  for (unsigned i=all ? 0 : n-1;i<n;i++) {
    Bottom *m=g->meshes+i;
    Span s=b->meshes[i].span;
    if (m->tree.handle && (!all || memcmp(&s,&m->span,sizeof s) ||
        memcmp((float *)g->vertexCopy.host+8ull*s.start,b->vertices+8ull*s.start,32ull*(s.count&CountMask)) ||
        memcmp((uint32_t *)g->indexCopy.host+s.index,b->indices+s.index,4ull*s.length)))
      destroy(v,&m->tree);
    m->span=s;
  }
  if (all) BS_CHECK(upload(v,&g->indexCopy,&g->indices,b->indices,0,4ull*b->ni));
  size_t first=all ? 0 : 32ull*g->meshes[n-1].span.start;
  BS_CHECK(upload(v,&g->vertexCopy,&g->vertices,b->vertices,first,4ull*b->packed_nv));
  bs_vk_barrier(v,BS_TRANSFER,VK_ACCESS_TRANSFER_WRITE_BIT,BS_BUILD|BS_COMPUTE,VK_ACCESS_SHADER_READ_BIT);
  g->version=b->version;
  return NULL;
}

typedef struct {
  VkAccelerationStructureGeometryKHR shape;
  VkAccelerationStructureBuildGeometryInfoKHR info;
  VkAccelerationStructureBuildRangeInfoKHR range;
} Build;

static const char *plan(Vulkan *v,Accel *a,Build *b,Span *span,unsigned count,size_t *scratch) {
  Geometry *g=&v->geo;
  VkAccelerationStructureGeometryKHR *shape=&b->shape;
  shape->sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  if (span) {
    if (count>v->limits.maxPrimitiveCount) return "Vulkan mesh exceeds device primitive count";
    shape->geometryType=VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    shape->flags=VK_GEOMETRY_OPAQUE_BIT_KHR;
    shape->geometry.triangles=(VkAccelerationStructureGeometryTrianglesDataKHR){
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
      .vertexFormat=VK_FORMAT_R32G32B32_SFLOAT,
      .vertexData.deviceAddress=g->vertices.address+32ull*span->start,
      .vertexStride=32,.maxVertex=(span->count&CountMask)-1,
      .indexType=VK_INDEX_TYPE_UINT32,.indexData.deviceAddress=g->indices.address+4ull*span->index};
  } else {
    shape->geometryType=VK_GEOMETRY_TYPE_INSTANCES_KHR;
    shape->geometry.instances=(VkAccelerationStructureGeometryInstancesDataKHR){
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
      .data.deviceAddress=g->instances.address};
  }
  b->info=(VkAccelerationStructureBuildGeometryInfoKHR){
    .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
    .type=span ? VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    .flags=VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
    .mode=VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,.geometryCount=1,.pGeometries=shape};
  b->range.primitiveCount=count;
  VkAccelerationStructureBuildSizesInfoKHR sizes={
    .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  v->fn.GetAccelerationStructureBuildSizesKHR(v->device,VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                             &b->info,&count,&sizes);
  if (sizes.buildScratchSize>*scratch) *scratch=sizes.buildScratchSize;
  if (a->storage.size<sizes.accelerationStructureSize) {
    destroy(v,a);
    BS_CHECK(bs_vk_buffer(v,&a->storage,sizes.accelerationStructureSize,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR|BS_ADDRESS,false));
    VkAccelerationStructureCreateInfoKHR create={
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,.type=b->info.type,
      .buffer=a->storage.handle,.size=a->storage.size};
    VkAccelerationStructureKHR handle=NULL;
    BS_VK(v->fn.CreateAccelerationStructureKHR(v->device,&create,NULL,&handle));
    a->handle=handle;
    VkAccelerationStructureDeviceAddressInfoKHR addr={
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,.accelerationStructure=handle};
    a->address=v->fn.GetAccelerationStructureDeviceAddressKHR(v->device,&addr);
    if (!a->address) return "Vulkan missing acceleration structure address";
  }
  b->info.dstAccelerationStructure=a->handle;
  return NULL;
}

static const char *record(Vulkan *v,const World *w,Build *builds,unsigned *built) {
  Geometry *g=&v->geo;
  BS_CHECK(bs_vk_buffer(v,&g->instances,(w->count ? w->count : 1u)*sizeof(VkAccelerationStructureInstanceKHR),
                        BS_INPUT|BS_ADDRESS,true));
  VkAccelerationStructureInstanceKHR *instances=g->instances.host;
  size_t scratch=0;
  unsigned count=0;
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=w->objects+i;
    if (!o->mask) continue;
    Bottom *m=&g->meshes[o->mesh];
    if (!m->tree.handle) {
      BS_CHECK(plan(v,&m->tree,builds+*built,&m->span,m->span.length/3,&scratch));
      (*built)++;
    }
    VkAccelerationStructureInstanceKHR instance={
      .instanceCustomIndex=i,.mask=o->mask,.accelerationStructureReference=m->tree.address,
      .flags=pt_alpha_binding(&o->m)!=0.f ? VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR : 0};
    for (unsigned k=0;k<3;k++) {
      float *row=instance.transform.matrix[k];
      row[0]=o->open.b.x[k]; row[1]=o->open.b.y[k]; row[2]=o->open.b.z[k]; row[3]=o->open.o[k];
    }
    instances[count++]=instance;
  }
  BS_CHECK(plan(v,&g->top,builds+*built,NULL,count,&scratch));
  // Reuse one aligned scratch range. Each barrier protects both scratch
  // reuse and the read of completed bottom levels by the top-level build.
  size_t align=v->limits.minAccelerationStructureScratchOffsetAlignment;
  BS_CHECK(bs_vk_buffer(v,&g->scratch,scratch+align,BS_STORAGE|BS_ADDRESS,false));
  unsigned triangles=0;
  for (unsigned i=0;i<=*built;i++) {
    // Break long cold builds between meshes. The scratch dependency also
    // applies across submissions to this queue.
    if (i && (i%32==0 || triangles>=262144)) {
      BS_CHECK(bs_vk_submit(v));
      BS_CHECK(bs_vk_begin(v));
      triangles=0;
    }
    Build *b=builds+i;
    const VkAccelerationStructureBuildRangeInfoKHR *range=&b->range;
    triangles+=range->primitiveCount;
    b->info.scratchData.deviceAddress=(g->scratch.address+align-1)&~(align-1);
    v->fn.CmdBuildAccelerationStructuresKHR(v->cmd,1,&b->info,&range);
    if (i<*built) bs_vk_barrier(v,BS_BUILD,BS_AS_READ|BS_AS_WRITE,BS_BUILD,BS_AS_READ|BS_AS_WRITE);
  }
  bs_vk_barrier(v,BS_BUILD,BS_AS_WRITE,BS_COMPUTE,BS_AS_READ);
  return NULL;
}

const char *bs_vk_geometry(Vulkan *v,const World *w,uint64_t owner,unsigned *built) {
  BS_CHECK(bank(v,w->bank,owner));
  unsigned max=w->count<v->geo.count ? w->count : v->geo.count;
  Build *builds=calloc(max+1ull,sizeof *builds);
  if (!builds) return "Vulkan AS plan allocation failed";
  const char *error=record(v,w,builds,built);
  free(builds);
  return error;
}
