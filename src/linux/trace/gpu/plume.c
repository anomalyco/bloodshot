// The fixed-clock fluid solve and checkpoints are shared by both paths.
// Stage shutter endpoints and late-time scatter together, clamp each
// field to *its own* edge centres in the shader. Only this transfer is
// binary16; radiometry, importance CDFs and optical depths remain float.
#include "packet.h"
#include "../fire/domain.h"
#include "../../../mac/linear_exr.h"

size_t pt_clusters(const World *w,Batch *batch) {
  batch->clusters=w->fire ? w->fire->lamps : 0;
  return 2ull*batch->clusters;
}
static void clear(Volume *v) {
  if (v->sampler) wgpuSamplerRelease(v->sampler);
  if (v->view) wgpuTextureViewRelease(v->view);
  if (v->texture) wgpuTextureRelease(v->texture);
  *v=(Volume){0};
}
static bool open_volume(Compute *g,Volume *v,Size3 n) {
  unsigned w=2*n.x,h=2*n.y,d=5*n.z;
  if (v->view && v->width==w && v->height==h && v->depth==d) return true;
  clear(v);
  WGPUTextureDescriptor desc=WGPU_TEXTURE_DESCRIPTOR_INIT;
  desc.dimension=WGPUTextureDimension_3D;
  desc.size=(WGPUExtent3D){w,h,d};
  desc.format=WGPUTextureFormat_RGBA16Float;
  desc.usage=WGPUTextureUsage_TextureBinding|WGPUTextureUsage_CopyDst;
  WGPUSamplerDescriptor sampler=WGPU_SAMPLER_DESCRIPTOR_INIT;
  sampler.minFilter=sampler.magFilter=WGPUFilterMode_Linear;
  bs_push(g);
  v->sampler=wgpuDeviceCreateSampler(g->device,&sampler);
  v->texture=wgpuDeviceCreateTexture(g->device,&desc);
  if (v->texture) v->view=wgpuTextureCreateView(v->texture,NULL);
  if (!bs_pop(g) || !v->view || !v->sampler) { clear(v); return false; }
  v->width=w;
  v->height=h;
  v->depth=d;
  return true;
}
typedef struct { BsHalf v[4]; } Half4;
static_assert(sizeof(Half4)==8,"Half4 must match RGBA16Float");
static void field(Compute *g,Volume *v,const V4 *src,Size3 n,unsigned z,Half4 *stage) {
  WGPUTexelCopyTextureInfo target=WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  target.texture=v->texture;
  WGPUTexelCopyBufferLayout layout=WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  layout.bytesPerRow=sizeof(Half4)*n.x;
  layout.rowsPerImage=n.y;
  size_t pending=0;
  for (unsigned i=0;i<n.z;i+=8) {
    unsigned d=n.z-i<8 ? n.z-i : 8;
    size_t count=d*n.x*n.y;
    for (size_t j=0;j<count;j++)
      stage[j]=(Half4){{bs_half_from_float(src[j].x),bs_half_from_float(src[j].y),
                        bs_half_from_float(src[j].z),bs_half_from_float(src[j].w)}};
    WGPUExtent3D size={n.x,n.y,d};
    target.origin.z=z+i;
    wgpuQueueWriteTexture(g->queue,&target,stage,count*sizeof(Half4),&layout,&size);
    src+=count;
    pending+=count*sizeof(Half4);
    if (pending>=64<<20) {
      wgpuQueueSubmit(g->queue,0,NULL);
      wgpuDevicePoll(g->device,true,NULL);
      pending=0;
    }
  }
}
const char *pt_volume(Compute *g,TraceBuffers *b,const World *w,Batch *packet,Extras *extra) {
  Volume *v=&b->volume;
  const Fire *fire=w->fire;
  if (!fire) { clear(v); return NULL; }
  Size3 n=fire->box.n,hires={2*n.x,2*n.y,2*n.z};
  packet->domain=v4(vec3(n),0);
  if (!open_volume(g,v,n)) return "cannot allocate Scene3D volume";
  Half4 *stage=malloc(8ull*hires.x*hires.y*sizeof(Half4));
  V4 *lamps=malloc(2ull*fire->lamps*sizeof(V4));
  if (!stage || !lamps) {
    free(stage);
    free(lamps);
    return "cannot stage Scene3D volume";
  }
  for (unsigned j=0;j<fire->lamps;j++) {
    Coal c=fire->lights[j];
    lamps[2*j]=v4(c.center,c.radius2);
    lamps[2*j+1]=v4(c.power,c.cdf);
  }
  bs_push(g);
  wgpuQueueWriteBuffer(g->queue,b->aux.handle,packet->coal*sizeof(V4),lamps,2ull*fire->lamps*sizeof(V4));
  field(g,v,fire->heat[0],hires,0,stage);
  field(g,v,fire->heat[1],hires,2*n.z,stage);
  field(g,v,fire->scatter,n,4*n.z,stage);
  free(stage); free(lamps);
  if (!bs_pop(g)) return "cannot upload Scene3D volume";
  WGPUBindGroupEntry t=WGPU_BIND_GROUP_ENTRY_INIT,s=WGPU_BIND_GROUP_ENTRY_INIT;
  t.binding=9; t.textureView=v->view;
  s.binding=10; s.sampler=v->sampler;
  extra->entries[extra->count++]=t;
  extra->entries[extra->count++]=s;
  return NULL;
}
