// Linear volume stamps share storage, never field contents. On every tap
// run the two authored kernels and both mip chains on the view encoder.
// Texture slots and grid sizes match shader_volume.h on Metal.
#include "host.h"

enum { Width=160, Height=96, Depth=128, Levels=8 };
static const WGPUExtent3D size={Width,Height,Depth};
static const char reduce_source[]={
#embed "volume.wgsl.inc"
,0};
typedef struct {
  WGPUTexture texture;
  WGPUTextureView view,level[Levels];
} Grid;
typedef struct {
  Grid grid[2];
  WGPUSampler linear;
  WGPUComputePipeline reduce;
  Storage scratch;
} Volume;
static _Thread_local Volume active;

static void release(Volume *v) {
  for (int j=0;j<2;j++) {
    Grid *p=v->grid+j;
    for (int k=0;k<Levels;k++)
      if (p->level[k]) wgpuTextureViewRelease(p->level[k]);
    if (p->view) wgpuTextureViewRelease(p->view);
    if (p->texture) wgpuTextureRelease(p->texture);
  }
  bs_release(&v->scratch);
  if (v->linear) wgpuSamplerRelease(v->linear);
  if (v->reduce) wgpuComputePipelineRelease(v->reduce);
  *v=(Volume){0};
}
#ifndef _WIN32
static void volume_release_tls(void) { release(&active); }
#endif
static bool open_grid(Compute *g,Grid *out) {
  WGPUTextureDescriptor t=WGPU_TEXTURE_DESCRIPTOR_INIT;
  t.size=size; t.dimension=WGPUTextureDimension_3D;
  t.format=WGPUTextureFormat_RGBA16Float;
  t.mipLevelCount=Levels;
  t.usage=WGPUTextureUsage_TextureBinding|WGPUTextureUsage_CopyDst|WGPUTextureUsage_StorageBinding;
  out->texture=wgpuDeviceCreateTexture(g->device,&t);
  if (!out->texture || !(out->view=wgpuTextureCreateView(out->texture,NULL))) return false;
  for (int i=0;i<Levels;i++) {
    WGPUTextureViewDescriptor desc=WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    desc.baseMipLevel=i;
    desc.mipLevelCount=1;
    desc.dimension=WGPUTextureViewDimension_3D;
    if (!(out->level[i]=wgpuTextureCreateView(out->texture,&desc))) return false;
  }
  return true;
}
bool stamp_volume_prepare(Compute *g,Work *args) {
  for (int j=0;j<2;j++)
    args->plane[j]=(Plane){Width,Height,0,(Depth<<8)|Levels};
  Volume *v=&active;
  if (v->reduce) return true;
  if (!bs_reserve(g,&v->scratch,8ull*Width*Height*Depth,
                  WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_CopyDst))
    return stamp_error(g->error);
  WGPUSamplerDescriptor linear=WGPU_SAMPLER_DESCRIPTOR_INIT;
  linear.minFilter=linear.magFilter=WGPUFilterMode_Linear;
  bs_push(g);
  v->linear=wgpuDeviceCreateSampler(g->device,&linear);
  bool ok=v->linear && open_grid(g,v->grid) && open_grid(g,v->grid+1);
  if (!bs_pop(g) || !ok || !(v->reduce=bs_wgsl(g,reduce_source,"mip"))) {
    release(v);
    return stamp_error(g->error);
  }
#ifndef _WIN32
  bs_compute_on_release(volume_release_tls);
#endif
  return true;
}
static WGPUBindGroupEntry bind(unsigned slot,WGPUTextureView view) {
  WGPUBindGroupEntry e=WGPU_BIND_GROUP_ENTRY_INIT;
  e.binding=slot; e.textureView=view;
  return e;
}
static bool pyramid(Compute *g,WGPUCommandEncoder enc,Grid *p) {
  WGPUTexelCopyTextureInfo dst=WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  dst.texture=p->texture;
  WGPUTexelCopyBufferInfo src=WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  src.buffer=active.scratch.handle;
  src.layout.bytesPerRow=Width*8; src.layout.rowsPerImage=Height;
  wgpuCommandEncoderCopyBufferToTexture(enc,&src,&dst,&size);
  unsigned w=Width,h=Height,d=Depth;
  for (unsigned i=1;i<Levels;i++) {
    w=w>1 ? w/2 : 1;
    h=h>1 ? h/2 : 1;
    d=d>1 ? d/2 : 1;
    Extras inputs={.entries={bind(0,p->level[i-1]),bind(1,p->level[i])},.count=2};
    if (!bs_dispatch_inputs(g,enc,active.reduce,NULL,0,&inputs,(w+7)/8,(h+3)/4,(d+3)/4))
      return false;
  }
  return true;
}
// Keep the reflected mask: e.g. a density pass may depend on constants
// alone and a view may only use one of its two declared inputs.
static bool dispatch(Compute *g,WGPUCommandEncoder enc,Kernel k,Binding *args,
                     unsigned x,unsigned y,unsigned z) {
  Extras ex={0};
  for (unsigned i=0;i<2;i++) if (k.mask&(1u<<(9+i)))
    ex.entries[ex.count++]=bind(9+i,active.grid[i].view);
  if (k.mask&(1u<<11)) {
    WGPUBindGroupEntry e=WGPU_BIND_GROUP_ENTRY_INIT;
    e.binding=11; e.sampler=active.linear;
    ex.entries[ex.count++]=e;
  }
  return bs_dispatch_inputs(g,enc,k.pipe,args,k.mask&511,&ex,x,y,z);
}
bool stamp_volume(Compute *g,WGPUCommandEncoder enc,const Program *p,Binding *args,unsigned w,unsigned h) {
  args[7]=(Binding){active.scratch,0};
  for (int i=0;i<2;i++) {
    Kernel pass=p->kernels[Density+i];
    wgpuCommandEncoderClearBuffer(enc,active.scratch.handle,0,active.scratch.size);
    if (!dispatch(g,enc,pass,args,Width/8,Height/4,Depth/4) || !pyramid(g,enc,active.grid+i)) return false;
  }
  return dispatch(g,enc,p->kernels[View],args,(w+7)/8,(h+7)/8,1);
}
