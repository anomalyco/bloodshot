// No adapter or shader entry depends on film identity. The packet selects
// work; explicit requests always return failures rather than CPU stand-ins.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "packet.h"
#include "tile_policy.h"
#include "denoise.h"
#include "shafts.h"
#include <stdatomic.h>
#include <stdio.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "../../../win/compat.h"
#else
#include <pthread.h>
#include <time.h>
#endif

static const char tables[]={
#embed "tables.wgsl.inc"
,0};
static const char pages[]={
#embed "pages.wgsl.inc"
,0};
static const char hearth[]={
#embed "plume.wgsl.inc"
,0};
static const char kernels[]={
#embed "film.wgsl.inc"
,
#embed "hit.wgsl.inc"
,
#embed "detail.wgsl.inc"
,
#embed "texture.wgsl.inc"
,
#embed "air.wgsl.inc"
,
#embed "coat.wgsl.inc"
,
#embed "fiber.wgsl.inc"
,
#embed "fuzz.wgsl.inc"
,
#embed "closure.wgsl.inc"
,
#embed "corona.wgsl.inc"
,
#embed "stellar.wgsl.inc"
,
#embed "aperture.wgsl.inc"
,
#embed "light_tree.wgsl.inc"
,
#embed "light.wgsl.inc"
,
#embed "thermal.wgsl.inc"
,
#embed "pane.wgsl.inc"
,
#embed "reuse.wgsl.inc"
,
#embed "probes.wgsl.inc"
,
#embed "path.wgsl.inc"
,0};

enum { MapsOn=1, GlossOn=2, GlassOn=4, DetailOn=8, CoatOn=16, AirOn=32, DiOn=64, GridOn=128,
       PaneOn=256, StarOn=512, PaintOn=1024, LocalOn=2048, SkinOn=4096, FiberOn=8192, FuzzOn=16384, PomOn=32768,
       TriOn=65536, SpecAaOn=131072, Paged=262144, FireOn=524288, MediaOn=1048576, Cache=12 };
typedef struct {
  uint64_t used;
  unsigned key;
  WGPUComputePipeline path,seed,bake;
} Kernels;
typedef struct {
  WGPUDevice device;
  uint64_t stamp;
  Kernels cache[Cache];
  Storage tables;
  PtDenoise denoise;
  PtShafts shafts;
} SharedCache;
static pthread_once_t cache_once=PTHREAD_ONCE_INIT;
static pthread_key_t cache_key;
static bool cache_key_ok;
static void cache_clear(SharedCache *sc) {
  for (unsigned i=0;i<Cache;i++) {
    if (sc->cache[i].path) wgpuComputePipelineRelease(sc->cache[i].path);
    if (sc->cache[i].seed) wgpuComputePipelineRelease(sc->cache[i].seed);
    if (sc->cache[i].bake) wgpuComputePipelineRelease(sc->cache[i].bake);
    sc->cache[i]=(Kernels){0};
  }
  bs_release(&sc->tables);
  pt_denoise_clear(&sc->denoise);
  pt_shafts_clear(&sc->shafts);
  sc->device=NULL;
  sc->stamp=0;
}
static void cache_drop(void *ptr) {
  SharedCache *sc=ptr;
  if (!sc) return;
  cache_clear(sc);
  free(sc);
}
static void cache_init_key(void) { cache_key_ok=pthread_key_create(&cache_key,cache_drop)==0; }
// Mirrors bs_compute()'s per-thread device lifetime while releasing cached
// pipelines and LUT storage on thread exit or when the device handle changes.
static SharedCache *cache_get(WGPUDevice device) {
  pthread_once(&cache_once,cache_init_key);
  if (!cache_key_ok) return NULL;
  SharedCache *sc=pthread_getspecific(cache_key);
  if (!sc) {
    sc=calloc(1,sizeof *sc);
    if (!sc) return NULL;
    if (pthread_setspecific(cache_key,sc)!=0) { free(sc); return NULL; }
  }
  if (sc->device!=device) { cache_clear(sc); sc->device=device; }
  return sc;
}
#ifndef _WIN32
typedef struct BufNode {
  Scene *scene;
  TraceBuffers *buf;
  struct BufNode *next;
} BufNode;
static _Thread_local BufNode *tls_bufs;
static void table_clear(Table *t) {
  bs_release(&t->buffer);
  if (t->view) wgpuTextureViewRelease(t->view);
  if (t->texture) wgpuTextureRelease(t->texture);
  *t=(Table){0};
}
static void trace_buffers_clear(TraceBuffers *b) {
  if (!b) return;
  if (b->volume.sampler) wgpuSamplerRelease(b->volume.sampler);
  if (b->volume.view) wgpuTextureViewRelease(b->volume.view);
  if (b->volume.texture) wgpuTextureRelease(b->volume.texture);
  bs_release(&b->batch); bs_release(&b->objects);
  bs_release(&b->result); bs_release(&b->read); bs_release(&b->aux);
  table_clear(&b->nodes); table_clear(&b->indices);
  table_clear(&b->vertices); table_clear(&b->atlas);
  free(b->roots);
  *b=(TraceBuffers){0};
}
static void dispatch_release_tls(void) {
  while (tls_bufs) {
    BufNode *n=tls_bufs;
    tls_bufs=n->next;
    trace_buffers_clear(n->buf);
    if (n->scene && n->scene->device==n->buf) n->scene->device=NULL;
    free(n->buf);
    free(n);
  }
  if (cache_key_ok) {
    SharedCache *sc=pthread_getspecific(cache_key);
    if (sc) {
      pthread_setspecific(cache_key,NULL);
      cache_drop(sc);
    }
  }
}
#endif

static unsigned capability(const Exposure *e) {
  const World *w=e->world;
  const float *c=w->c;
  unsigned key=0;
  if (c[BS_CAM_DI_CANDIDATES]) key|=DiOn;
  if (c[BS_CAM_PROBE_ITERS]) key|=GridOn;
  if (w->mists || w->contact_range || w->fog0.x>0.f) key|=LocalOn;
  if (c[BS_CAM_AIR_SIGMA_S] || c[BS_CAM_AIR_SIGMA_A]) key|=AirOn;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=&w->objects[j];
    const Material *m=&o->m;
    const BsMatExt *me=o->ext;
    bool painted=((o->canopy ? o->canopy : &w->bank->meshes[o->mesh])->span.count&PaintBit)!=0u;
    if (painted) key|=PaintOn;
    if (m->finish.w==BS_DRAW_FOG) continue;
    if (m->finish.w==BS_DRAW_PLUME) { key|=FireOn; continue; }
    if (m->finish.w==BS_DRAW_STAR) key|=StarOn;
    if (m->finish.w==BS_DRAW_OPTICAL_SHELL) key|=PaneOn;
    if (m->finish.w==BS_DRAW_INSTANCE && ((uint32_t)m->origin.w&BS_DRAW_TRANSPARENT_SHADOWS_BIT)) key|=PaneOn;
    if (m->finish.w==BS_DRAW_PANE) {
      key|=PaneOn;
      if (m->maps.z) key|=MapsOn;
      continue;
    }
    if ((m->finish.w==BS_DRAW_SPOT || m->finish.w==BS_DRAW_POINT_LIGHT) && m->lamp.y) key|=MapsOn;
    if (m->finish.w>0) continue;
    if (m->finish.y || m->detail.w || m->x.w || m->z.w || (!m->finish.w && m->lamp.x)) key|=DetailOn;
    if (!m->finish.w && m->finish.x) key|=GlossOn|CoatOn;
    if (m->close_z.w>0 || peak(m->media.xyz)>0) key|=SkinOn;
    if (!m->finish.w && m->cone.w==6) key|=FiberOn;
    if (!m->finish.w && m->fuzz.w>0) key|=FuzzOn;
    if (!m->finish.w && m->aux_maps.z>0 && m->aux_maps.w>0) key|=PomOn;
    if (!m->finish.w && ((m->film.w!=1.f && m->surface.z>0.f) || m->emit.w ||
                         m->pbr.x!=0.f || m->pbr.z!=0.f || painted || (me && me->present_bits))) key|=GlossOn;
    if (!m->finish.w && me) {
      if ((me->weather_flags&BS_WEATHER_TRIPLANAR) && me->triplanar_scale>0.f) key|=TriOn;
      if (me->specular_aa>0.f) key|=SpecAaOn;
    }
    if (m->medium.w>1) key|=GlassOn;
    if (m->maps.x || m->maps.y || m->maps.z || m->pbr.x || m->pbr.y || m->pbr.z ||
        m->y.w || m->scatter.w ||
        (m->finish.w==BS_DRAW_INSTANCE && (m->aux_maps.x || m->aux_maps.y || m->aux_maps.z)) ||
        (m->finish.w==BS_DRAW_REGOLITH && m->lamp.y)) key|=MapsOn;
  }
  if (!(key&MapsOn)) key&=~(TriOn|SpecAaOn);
  if (e->control&Generic) key|=Paged-1;
  if (e->media) key|=MediaOn;
  return key;
}
// A bounded LRU of entry points. A generic spatial PSO may include grid
// and DI code but must never issue or compile these passes on an empty grid.
static const char *const wgsl_flags[]={"Maps","Gloss","Glass","Detail","Coat","Air","DI","Grid","Pane","Star","Paint","Local",
    "Skin","Fiber","Fuzz","Pom","Triplanar","SpecAa"};
static Kernels *compile(Compute *g,SharedCache *sc,unsigned key,bool seed,bool bake) {
  Kernels *p=sc->cache;
  for (unsigned i=0;i<Cache;i++) {
    Kernels *k=sc->cache+i;
    if (k->key==key && k->used) { p=k; break; }
    if (k->used<p->used) p=k;
  }
  if (p->key!=key) {
    if (p->path) wgpuComputePipelineRelease(p->path);
    if (p->seed) wgpuComputePipelineRelease(p->seed);
    if (p->bake) wgpuComputePipelineRelease(p->bake);
    *p=(Kernels){.key=key};
  }
  p->used=++sc->stamp;
  if (!p->path || (seed && !p->seed) || (bake && !p->bake)) {
    const char *thermal=key&FireOn ? hearth : "const hasFire=false;fn sampleVolume(p:vec3f)->vec4f {return vec4f(0); }\n";
    const char *media_hdr=key&MediaOn ? "const hasMedia=true;\n" : "const hasMedia=false;\n";
    const char *header=key&Paged ? pages : tables;
    size_t tlen=strlen(thermal),mlen=strlen(media_hdr),hlen=strlen(header);
    char *source=malloc(512+tlen+mlen+hlen+sizeof kernels);
    if (!source) return NULL;
    int n=0;
    for (unsigned i=0;i<sizeof wgsl_flags/sizeof wgsl_flags[0];i++) {
      int written=snprintf(source+n,512-n,"const has%s=%s;\n",wgsl_flags[i],key&(1u<<i) ? "true" : "false");
      if (written<0 || n+written>=512) { free(source); return NULL; }
      n+=written;
    }
    size_t pos=(size_t)n;
    memcpy(source+pos,thermal,tlen);
    pos+=tlen;
    memcpy(source+pos,media_hdr,mlen);
    pos+=mlen;
    memcpy(source+pos,header,hlen);
    memcpy(source+pos+hlen,kernels,sizeof kernels);
    bool ok=(p->path || (p->path=bs_wgsl(g,source,"trace"))!=NULL) &&
            (!seed || p->seed || (p->seed=bs_wgsl(g,source,"seed"))!=NULL) &&
            (!bake || p->bake || (p->bake=bs_wgsl(g,source,"bake"))!=NULL);
    free(source);
    if (!ok) return NULL;
  }
  if (!sc->tables.size) {
    size_t bytes;
    const void *lut=pt_energy(&bytes);
    unsigned char *tables=malloc(sizeof pt_sobol+bytes);
    if (!tables) return NULL;
    memcpy(tables,pt_sobol,sizeof pt_sobol);
    memcpy(tables+sizeof pt_sobol,lut,bytes);
    bool ok=bs_upload(g,&sc->tables,tables,sizeof pt_sobol+bytes);
    free(tables);
    if (!ok) return NULL;
  }
  return p;
}
// Monotonic wall clock used solely to size the next GPU submission under the
// OS watchdog. Never feeds sample indices, RNG, or pixel values.
static double now_ms(void) {
#ifdef _WIN32
  LARGE_INTEGER freq,counter;
  if (!QueryPerformanceFrequency(&freq) || freq.QuadPart<=0 || !QueryPerformanceCounter(&counter))
    return NAN;
  return ((double)counter.QuadPart/(double)freq.QuadPart)*1000.0;
#else
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC,&ts)!=0) return NAN;
  return (double)ts.tv_sec*1000.0+(double)ts.tv_nsec*1e-6;
#endif
}
// Submit and drain between sample batches so a high-spp tile never holds a
// single command buffer past the OS GPU watchdog (Windows TDR / Linux DRM).
static bool flush_batch(Compute *g,WGPUCommandEncoder *enc) {
  WGPUCommandBuffer cb=wgpuCommandEncoderFinish(*enc,NULL);
  wgpuCommandEncoderRelease(*enc);
  *enc=NULL;
  if (!cb) return false;
  wgpuQueueSubmit(g->queue,1,&cb);
  wgpuCommandBufferRelease(cb);
  wgpuDevicePoll(g->device,true,NULL);
  if (g->instance) wgpuInstanceProcessEvents(g->instance);
  // Stop on the first failed or lost batch while keeping the tile's scope balanced.
  bool ok=bs_pop(g);
  bs_push(g);
  if (!ok) return false;
  *enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
  return *enc!=NULL;
}
static const char *report_incomplete_tile(Compute *g,unsigned tile_y,unsigned width,
                                          size_t local_idx,uint32_t samples,unsigned count) {
  // Drain pending callbacks so device loss or a late driver error is not
  // masked as an incomplete tile.
  wgpuDevicePoll(g->device,true,NULL);
  if (g->instance) wgpuInstanceProcessEvents(g->instance);
  bs_push(g);
  if (!bs_pop(g) || g->error[0]) return PT_WGPU_DISPATCH_FAILED;
  static _Thread_local char tile_err[256];
  pt_format_incomplete_tile(tile_err,sizeof tile_err,tile_y,width,local_idx,samples,count);
  return tile_err;
}
static const char *trace(Compute *g,TraceBuffers *b,unsigned key,Exposure *e,
                         const Layout *layout,bool reveal_active) {
  const float *c=e->world->c;
  unsigned passes=(unsigned)c[BS_CAM_PROBE_ITERS];
  SharedCache *sc=cache_get(g->device);
  Kernels *psos=sc ? compile(g,sc,key,c[BS_CAM_DI_CANDIDATES] && (e->world->light_count || e->world->dome),passes>0) : NULL;
  if (!psos) return "cannot initialize wgpu tracer";
  Batch packet={.width=e->width,.height=e->height,.mode=e->control,.panes=e->world->panes};
  bs_push(g);
  const char *err=pt_pack(g,b,e->world,layout,&packet);
  if (!bs_pop(g)) {
    b->bank_version=b->maps_version=0;
    return "cannot upload wgpu trace tables";
  }
  if (err) return err;
  unsigned count=(unsigned)e->world->c[BS_CAM_SPP];
  const World *w=e->world;
  if (c[BS_CAM_HISTORY_COUNT] || w->stellar) count=hi(count,c[BS_CAM_EDGE_BUDGET]);
  if (w->orbit) count=hi(count,64);
  packet.orbit=w->orbit ? (uint32_t)(w->orbit-w->objects) : UINT32_MAX;
  packet.draws=w->count;
  packet.stellar=w->stellar;
  packet.count=count;
  // Bound the command workload as well as storage. A chunk resumes the
  // exact previous sums in increasing Sobol order, independent of tiling.
  unsigned max_rows=0,max_group=0;
  pt_tile_budget(e->width,layout->rows,pt_adapter_is_integrated(g->adapter),&max_rows,&max_group);
  PtBatchPacer pacer;
  pt_pacer_init(&pacer,e->width,max_rows,count && count<max_group ? count : max_group,g->software);
  // Reserve a full interior tile including both halos before writing the
  // probe lattice: a later reallocation would discard the first tile's bake.
  packet.rows=max_rows;
  packet.origin=lo(6,e->height-max_rows);
  size_t full=pt_tile(e,&packet);
  if (!bs_reserve(g,&b->aux,full,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst))
    return "cannot allocate wgpu path fields";
  Extras extra={0};
  err=pt_volume(g,b,w,&packet,&extra);
  if (err) return err;
  // Keep Pixel at 96 bytes: store the optional glossy lobe plane right after
  // the diffuse strip, and the optional eye-media AOV plane right after that.
  bool split=c[BS_CAM_DENOISE_PASSES]!=0;
  bool media=e->media!=NULL;
  size_t media_plane=split ? 2 : 1;
  size_t planes=media_plane+(media ? 1 : 0);
  WGPULimits limits=WGPU_LIMITS_INIT;
  bool have_limits=wgpuDeviceGetLimits(g->device,&limits)==WGPUStatus_Success;
  uint32_t ubo_align=have_limits ? limits.minUniformBufferOffsetAlignment : 0u;
  unsigned denoise_passes=(unsigned)c[BS_CAM_DENOISE_PASSES];
  bool gpu_denoise=split && pt_denoise_eligible(e,count,&limits,have_limits);
  unsigned shaft_lamps=pt_shafts_active_lamps(w);
  bool gpu_shafts=shaft_lamps>0u && pt_shafts_eligible(e,&limits,have_limits,layout->paged);
  bool shafts_in_place=gpu_shafts && gpu_denoise && !media;
  const char *aov_dir=getenv("BLOODSHOT_AOV_DIR");
  bool has_aov=aov_dir && aov_dir[0]!='\0';
  // Keep raw strip readback only when AOVs, PassReveal3D, media, or CPU
  // filtering actually consume host-side guides or pre-denoise lobes.
  bool need_host_raw=!gpu_denoise || has_aov || reveal_active || media;
  bool defer_out=gpu_denoise && has_aov;
  size_t n=(size_t)max_rows*e->width*planes*sizeof(Pixel);
  size_t frame_bytes=(size_t)e->width*e->height*sizeof(V4);
  size_t read_bytes=need_host_raw ? ((gpu_denoise || gpu_shafts) && frame_bytes>n ? frame_bytes : n) : frame_bytes;
  if (!bs_reserve(g,&b->result,n,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g,&b->read,read_bytes,WGPUBufferUsage_MapRead|WGPUBufferUsage_CopyDst))
    return "cannot allocate wgpu path pixels";
  if (gpu_denoise) {
    err=pt_denoise_prepare(g,&sc->denoise,e,denoise_passes,ubo_align,defer_out);
    if (err) return err;
  }
  PtShaftsPipe *shaft_pipe=NULL;
  if (gpu_shafts) {
    unsigned skey=(key&(MapsOn|GlassOn|PaneOn|LocalOn|Paged))|AirOn;
    err=pt_shafts_prepare(g,&sc->shafts,e,shafts_in_place,skey,wgsl_flags,
                          sizeof wgsl_flags/sizeof wgsl_flags[0],
                          layout->paged ? pages : tables,kernels,sizeof kernels-1u,&shaft_pipe);
    if (err) return err;
  }
  size_t batch_stride=pt_batch_stride(sizeof(Batch),ubo_align);
  // Slot 0 holds the DI seed packet and each sequentially drained path batch;
  // slots 1..passes hold the probe-bake iterations recorded in one submission.
  size_t slots=1u+(size_t)passes;
  if (!batch_stride || slots>SIZE_MAX/batch_stride) return "cannot allocate wgpu batch uniforms";
  size_t batch_bytes=slots*batch_stride;
  Pixel *out=need_host_raw ? malloc(n) : NULL;
  if (!bs_reserve(g,&b->batch,batch_bytes,WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst)) {
    free(out); return "cannot allocate wgpu batch uniforms";
  }
  uint8_t *batch=passes ? calloc(passes,batch_stride) : NULL;
  if ((need_host_raw && !out) || (passes && !batch)) {
    free(out);
    free(batch);
    return "cannot allocate wgpu readback";
  }
  unsigned mask=0x1ff;
  if (layout->paged) {
    WGPUTextureView views[]={b->nodes.view,b->indices.view,b->vertices.view,b->atlas.view};
    for (unsigned j=0;j<4;j++) {
      WGPUBindGroupEntry entry=WGPU_BIND_GROUP_ENTRY_INIT;
      entry.binding=2+j;
      entry.textureView=views[j];
      mask&=~(1u<<entry.binding);
      extra.entries[extra.count++]=entry;
    }
  }
  unsigned strips=0,batches=0;
  unsigned seen_min_rows=0,seen_max_rows=0,seen_min_spp=0,seen_max_spp=0;
  double peak_ms=0.0;
  size_t readback_bytes=0;
  uint32_t dn_status[4]={UINT32_MAX,0u,0u,0u};
  for (unsigned y=0;y<e->height;) {
    packet.rows=pt_pacer_begin_strip(&pacer,e->height-y);
    packet.origin=y;
    if (pt_tile(e,&packet)>full) { err="invalid wgpu reservoir halo"; break; }
    size_t size=(size_t)e->width*packet.rows;
    size_t offset=(size_t)y*e->width;
    bs_push(g);
    if (e->backdrop) {
      wgpuQueueWriteBuffer(g->queue,b->aux.handle,(size_t)packet.backdrop*sizeof(V4),e->backdrop+4ull*offset,
                           size*sizeof(V4));
    }
    if (!y && passes) {
      for (unsigned j=0;j<passes;j++) {
        packet.iteration=j;
        memcpy(batch+(size_t)j*batch_stride,&packet,sizeof(Batch));
      }
      wgpuQueueWriteBuffer(g->queue,b->batch.handle,batch_stride,batch,(size_t)passes*batch_stride);
    }
    if (packet.di_fields) {
      packet.first=0;
      packet.end=pt_pacer_next_spp(&pacer,count);
      wgpuQueueWriteBuffer(g->queue,b->batch.handle,0,&packet,sizeof(Batch));
    }
    if (e->budget) {
      memset(out,0,size*sizeof(Pixel));
      for (size_t i=0;i<size;i++)
        out[i].samples=e->budget[offset+i];
      wgpuQueueWriteBuffer(g->queue,b->result.handle,0,out,size*sizeof(Pixel));
    }
    WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
    Binding args[]={{b->batch,0},{b->objects,0},{b->nodes.buffer,0},{b->indices.buffer,0},
                    {b->vertices.buffer,0},{b->atlas.buffer,0},{sc->tables,0},{b->result,0},{b->aux,0}};
    bool ok=enc!=NULL;
    // Zero the primary plane so a silently dropped or killed dispatch on a
    // later strip reads back samples==0 instead of recycling the prior strip.
    if (ok && !e->budget)
      wgpuCommandEncoderClearBuffer(enc,b->result.handle,0,size*sizeof(Pixel));
    // Each compute pass ends before the next reads its immutable result.
    // Prepasses don't bind the path output (binding 7).
    unsigned input_mask=mask&~(1u<<7);
    if (!y) for (unsigned j=0;ok && j<passes;j++) {
      args[0].offset=(1u+(size_t)j)*batch_stride;
      args[0].storage.size=args[0].offset+sizeof(Batch);
      ok=bs_dispatch_inputs(g,enc,psos->bake,args,input_mask,&extra,((unsigned)c[BS_CAM_PROBE_W]+3)/4,
                          ((unsigned)c[BS_CAM_PROBE_H]+3)/4,((unsigned)c[BS_CAM_PROBE_D]+3)/4);
    }
    if (ok && packet.di_fields) {
      args[0].offset=0;
      args[0].storage.size=sizeof(Batch);
      ok=bs_dispatch_inputs(g,enc,psos->seed,args,input_mask,&extra,(e->width+7)/8,(packet.di_rows+7)/8,1);
    }
    if (ok && count && ((!y && passes) || packet.di_fields)) ok=flush_batch(g,&enc);
    for (unsigned first=0;ok && first<count;) {
      unsigned step=pt_pacer_next_spp(&pacer,count-first);
      packet.first=first;
      packet.end=first+step;
      // Each path batch runs in its own drained submission, so slot 0 is idle.
      wgpuQueueWriteBuffer(g->queue,b->batch.handle,0,&packet,sizeof(Batch));
      args[0].offset=0;
      args[0].storage.size=sizeof(Batch);
      ok=bs_dispatch_inputs(g,enc,psos->path,args,mask,&extra,(e->width+7)/8,(packet.rows+7)/8,1);
      if (!ok) break;
      double t0=pacer.adaptive ? now_ms() : 0.0;
      if (packet.end<count) ok=flush_batch(g,&enc);
      else if (gpu_denoise) {
        ok=pt_denoise_pack(g,enc,&sc->denoise,b->result,e->width,packet.rows,y,count);
        if (ok) {
          if (need_host_raw) {
            size_t rb=size*planes*sizeof(Pixel);
            ok=bs_read(g,enc,b->result,b->read,out,rb);
            readback_bytes+=rb;
          } else if (y+packet.rows>=e->height) {
            ok=bs_read(g,enc,sc->denoise.status,sc->denoise.status_read,dn_status,sizeof dn_status);
            readback_bytes+=sizeof dn_status;
          } else ok=flush_batch(g,&enc);
        }
      } else {
        size_t rb=size*planes*sizeof(Pixel);
        ok=bs_read(g,enc,b->result,b->read,out,rb);
        readback_bytes+=rb;
      }
      if (ok && pacer.adaptive) {
        double dt=now_ms()-t0;
        if (isfinite(dt) && dt>peak_ms) peak_ms=dt;
        pt_pacer_record(&pacer,packet.rows,step,dt);
      }
      if (!seen_min_spp || step<seen_min_spp) seen_min_spp=step;
      if (step>seen_max_spp) seen_max_spp=step;
      batches++;
      first=packet.end;
    }
    if (ok && !count) {
      size_t rb=size*planes*sizeof(Pixel);
      ok=bs_read(g,enc,b->result,b->read,out,rb);
      readback_bytes+=rb;
    }
    if (enc) wgpuCommandEncoderRelease(enc);
    if (!bs_pop(g) || !ok) { err=PT_WGPU_DISPATCH_FAILED; break; }
    if (need_host_raw) for (size_t j=0;j<size;j++) {
      const Pixel *p=out+j;
      if (!p->samples || p->samples>count) {
        err=report_incomplete_tile(g,y,e->width,j,p->samples,count);
        break;
      }
      if (split) {
        if (e->glossy) { e->output[offset+j]=p->total; e->glossy[offset+j]=out[size+j].total; }
        else e->output[offset+j]=p->total+out[size+j].total;
      } else e->output[offset+j]=p->total;
      if (media) {
        const Pixel *mp=out+media_plane*size+j;
        e->media[offset+j]=(PtMedia){mp->total.xyz,mp->normal_z.xyz,mp->tint_rough.xyz};
      }
      if (e->budget) {
        Guide *guide=e->guide+offset+j;
        if (guide->id!=p->id) { guide->id=UINT32_MAX-1; guide->tint=rgb(1); }
      } else if (e->guide) e->guide[offset+j]=(Guide){.normal=p->normal_z.xyz,.tint=p->tint_rough.xyz,
                   .local=rgb(0),.z=p->normal_z.w,.rough=p->tint_rough.w,.id=p->id,.second=p->second};
    }
    if (err) break;
    if (!seen_min_rows || packet.rows<seen_min_rows) seen_min_rows=packet.rows;
    if (packet.rows>seen_max_rows) seen_max_rows=packet.rows;
    strips++;
    y+=packet.rows;
  }
  if (!err && gpu_denoise) {
    if (!need_host_raw) {
      if (dn_status[0]!=UINT32_MAX) {
        size_t base=(size_t)dn_status[1]*e->width;
        size_t local=(size_t)dn_status[0]>=base ? (size_t)dn_status[0]-base : 0u;
        err=report_incomplete_tile(g,dn_status[1],e->width,local,dn_status[2],count);
      } else if (dn_status[3]!=strips) {
        err=PT_WGPU_DISPATCH_FAILED;
      }
    }
    if (!err) {
      V4 *dst=defer_out ? sc->denoise.deferred : e->output;
      err=pt_denoise_run(g,&sc->denoise,b->read,e,denoise_passes,ubo_align,shafts_in_place ? NULL : dst);
      if (!err && !shafts_in_place) {
        readback_bytes+=frame_bytes;
        if (defer_out) e->denoised_out=dst;
        else e->denoised=true;
      }
    }
  }
  if (!err && gpu_shafts) {
    Storage target=shafts_in_place ? sc->denoise.diff[denoise_passes&1u] : sc->shafts.out;
    V4 *sdst=shafts_in_place ? (defer_out ? sc->denoise.deferred : e->output) : sc->shafts.deferred;
    err=pt_shafts_run(g,&sc->shafts,shaft_pipe,b,&packet,e,layout->paged,shaft_lamps,target,shafts_in_place,sdst);
    if (!err) {
      readback_bytes+=frame_bytes;
      if (shafts_in_place) {
        if (defer_out) e->denoised_out=sdst;
        else e->denoised=true;
        e->shafts_done=true;
      } else e->shafts_out=sdst;
    }
  }
  if (!err && split && e->glossy && !e->denoised) e->has_glossy=true;
  if (!err && getenv("BLOODSHOT_GPU_INFO")) {
    size_t table=b->nodes.capacity+b->indices.capacity+b->vertices.capacity+b->atlas.capacity;
    size_t allocated=sc->tables.size+b->batch.size+b->objects.size+b->result.size+b->read.size+b->aux.size+
                     pt_denoise_bytes(&sc->denoise)+pt_shafts_bytes(&sc->shafts);
    const Volume *v=&b->volume;
    size_t volume=8ull*v->width*v->height*v->depth;
    const char *dn_mode=gpu_denoise ? "gpu" : (split ? "cpu" : "off");
    const char *sh_mode=gpu_shafts ? "gpu" : (shaft_lamps ? "cpu" : "off");
    fprintf(stderr,"trace: wgpu %ux%u, %u spp, %u strips, %u batches (rows %u..%u, spp %u..%u, peak %.1f ms), "
            "variant=%u, DI=%u grids=%u, denoise=%s, readback=%zu B, shafts=%s, buffers=%zu B, pages=%zu B, volume=%zu B, "
            "geometry write=%zu B, atlas write=%zu B\n",
            e->width,e->height,count,strips,batches,seen_min_rows,seen_max_rows,seen_min_spp,seen_max_spp,peak_ms,
            key,packet.di_fields,passes,dn_mode,readback_bytes,sh_mode,allocated+(layout->paged ? 0 : table),
            layout->paged ? table : 0,volume,
            b->vertices.written+b->nodes.written+b->indices.written,b->atlas.written);
  }
  free(out); free(batch);
  return err;
}
static atomic_flag fallback_noted=ATOMIC_FLAG_INIT;
static void note_cpu_fallback(const char *reason,const char *detail) {
  if (getenv("BLOODSHOT_GPU_INFO")) {
    if (detail && detail[0]) fprintf(stderr,"trace: CPU (%s: %s)\n",reason,detail);
    else fprintf(stderr,"trace: CPU (%s)\n",reason);
    return;
  }
  if (atomic_flag_test_and_set_explicit(&fallback_noted,memory_order_relaxed)) return;
  if (detail && detail[0])
    fprintf(stderr,"trace: falling back to CPU (%s: %s); set BLOODSHOT_TRACE=cpu to silence or BLOODSHOT_GPU_INFO=1 for details\n",
            reason,detail);
  else
    fprintf(stderr,"trace: falling back to CPU (%s); set BLOODSHOT_TRACE=cpu to silence or BLOODSHOT_GPU_INFO=1 for details\n",
            reason);
}
const char *pt_gpu(Scene *s,Exposure *e,bool *active) {
  const char *mode=getenv("BLOODSHOT_TRACE");
  *active=false;
  e->denoised=false;
  e->denoised_out=NULL;
  e->shafts_done=false;
  e->shafts_out=NULL;
  if (mode && !strcmp(mode,"cpu")) return NULL;
  bool force=mode && !strcmp(mode,"wgpu");
  bool vulkan=mode && !strcmp(mode,"vulkan");
  if (mode && !force && !vulkan && strcmp(mode,"auto")) return "BLOODSHOT_TRACE must be auto, vulkan, cpu or wgpu";
  if (!force) {
    const char *failure=pt_vulkan(s,e,vulkan);
    if (!failure) { *active=true; return NULL; }
    if (getenv("BLOODSHOT_GPU_INFO")) fprintf(stderr,"trace: vulkan unavailable: %s\n",failure);
    if (vulkan) return failure;
  }
  Layout layout;
  const char *err=pt_layout(e,&layout);
  if (err) {
    if (force) {
      if (getenv("BLOODSHOT_GPU_INFO")) fprintf(stderr,"trace: failed (%s)\n",err);
      return err;
    }
    note_cpu_fallback(err,NULL);
    return NULL;
  }
  Compute *g=bs_compute();
  if (!g->device || g->software) {
    if (!force) {
      if (!g->device) note_cpu_fallback("no hardware GPU adapter",g->error);
      else note_cpu_fallback("software adapter",g->adapter);
      return NULL;
    }
    if (!g->device) return g->error;
  }
#ifndef _WIN32
  bs_compute_on_release(dispatch_release_tls);
#endif
  unsigned key=capability(e);
  if (!s->device) {
    s->device=calloc(1,sizeof(TraceBuffers));
#ifndef _WIN32
    if (s->device) {
      BufNode *node=malloc(sizeof *node);
      if (node) { *node=(BufNode){.scene=s,.buf=s->device,.next=tls_bufs}; tls_bufs=node; }
    }
#endif
  }
  if (layout.paged) key|=Paged;
  err=s->device ? trace(g,s->device,key,e,&layout,s->reveal.mode!=0u) : "cannot allocate wgpu path state";
  if (err && !force) {
    e->denoised=false; e->denoised_out=NULL;
    e->shafts_done=false; e->shafts_out=NULL;
    note_cpu_fallback(err,g->error);
    return NULL;
  }
  *active=!err;
  if (err && g->error[0]) {
    fprintf(stderr,"%s: %s\n",err,g->error);
    return g->error;
  }
  return err;
}
