// No adapter or shader entry depends on film identity. The packet selects
// work; explicit requests always return failures rather than CPU stand-ins.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "packet.h"
#include "tile_policy.h"
#include "denoise.h"
#include "shafts.h"
#include <inttypes.h>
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
static const char medium_wgsl[]={
#embed "medium.wgsl.inc"
,0};
static const char medium_stub[]={
#embed "medium_stub.wgsl.inc"
,0};
static const char spheres_wgsl[]={
#embed "spheres.wgsl.inc"
,0};
static const char spheres_stub[]={
#embed "spheres_stub.wgsl.inc"
,0};
static const char mat_ext_wgsl[]={
#embed "mat_ext.wgsl.inc"
,0};
static const char mat_ext_stub[]={
#embed "mat_ext_stub.wgsl.inc"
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
,
#embed "trace.wgsl.inc"
,0};

#include "dispatch_cache.h"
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
// Inspect only validated strips already on the host. Walk lobes together so
// the first reported pixel is in frame order even for split exposures.
static bool report_nonfinite_strip(const Pixel *out,size_t size,unsigned width,unsigned y,bool split) {
  for (size_t j=0;j<size;j++) {
    for (unsigned plane=0;plane<(split ? 2u : 1u);plane++) {
      V4 v=out[plane*size+j].total;
      if (finite3(v.xyz) && isfinite(v.w)) continue;
      fprintf(stderr,"trace: non-finite wgpu raw %s x=%zu y=%zu r=%g g=%g b=%g w=%g samples=%u\n",
              plane ? "glossy" : (split ? "diffuse" : "total"),j%width,y+j/width,
              v.x,v.y,v.z,v.w,out[j].samples);
      return true;
    }
  }
  return false;
}
#ifdef __linux__
// flush_batch has drained the dispatch and supplied a fresh encoder. Read
// just one Pixel into its normal strip slot; the final read replaces it.
static bool report_batch_pixel(Compute *g,TraceBuffers *b,WGPUCommandEncoder *enc,
                               const Batch *batch,PtBatchPixel pos,Pixel *out) {
  size_t row=pos.y-batch->origin;
  bool final=batch->end==batch->count;
  if (!final) {
    if (!bs_read_rect(g,*enc,b->result,b->read,out,(size_t)batch->width*sizeof(Pixel),
                      (size_t)pos.x*sizeof(Pixel),row,sizeof(Pixel),1)) return false;
    wgpuCommandEncoderRelease(*enc);
    *enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
    if (!*enc) return false;
  }
  const Pixel *p=out+row*batch->width+pos.x;
  V4 v=p->total;
  char counts[96];
  if (final) snprintf(counts,sizeof counts,"normalized samples=%u",p->samples);
  else {
    PtBatchCounts c=pt_batch_counts(p->samples);
    snprintf(counts,sizeof counts,"sum samples=%u second=%u guide=%u",c.samples,c.second,c.guide);
  }
  fprintf(stderr,"trace: wgpu batch pixel x=%u y=%u batch=[%u,%u) budget=%u %s r=%.9g g=%.9g b=%.9g w=%.9g\n",
          pos.x,pos.y,batch->first,batch->end,batch->count,counts,v.x,v.y,v.z,v.w);
  return true;
}
#endif
static const char *trace(Compute *g,TraceBuffers *b,uint64_t key,Exposure *e,
                         const Layout *layout,bool reveal_active) {
  const float *c=e->world->c;
  unsigned passes=(unsigned)c[BS_CAM_PROBE_ITERS];
  SharedCache *sc=cache_get(g->device);
  Kernels *psos=sc ? compile(g,sc,key,c[BS_CAM_DI_CANDIDATES] && (e->world->light_count || e->world->dome),passes>0) : NULL;
  if (!psos) return "cannot initialize wgpu tracer";
  // Bit 16 asks trace.wgsl.inc to average primary guides across samples, matching
  // integrate.c's (e->guide && !e->budget) even at denoise_passes == 0 (PassReveal3D/AOVs).
  uint32_t mode_bits=e->control|((e->guide && !e->budget) ? 0x10000u : 0u);
  Batch packet={.width=e->width,.height=e->height,.mode=mode_bits,.panes=e->world->panes};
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
  // the diffuse strip, and the optional eye-media/matte AOV plane right after
  // that (matte coverage lives in the unused worst.xyz of the same plane).
  bool split=c[BS_CAM_DENOISE_PASSES]!=0;
  bool media=e->media!=NULL;
  bool matte=e->matte!=NULL;
  bool groups=e->groups!=NULL;
  bool aov_plane=media || matte;
  size_t media_plane=split ? 2 : 1;
  size_t group_plane=media_plane+(aov_plane ? 1 : 0);
  size_t planes=group_plane+(groups ? 2 : 0);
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
  bool need_host_raw=!gpu_denoise || has_aov || reveal_active || aov_plane || groups;
  bool info=getenv("BLOODSHOT_GPU_INFO")!=NULL;
#ifdef __linux__
  PtBatchPixel pos;
  bool watch=info && !split && pt_batch_pixel(getenv("BLOODSHOT_WGPU_BATCH_PIXEL"),e->width,e->height,&pos);
#endif
  bool inspect_raw=info && need_host_raw;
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
    bool s_fa=(key&FogAirExtOn)!=0ull,s_sp=(key&SpheresOn)!=0ull;
    bool s_me=(key&MatExtOn)!=0ull && pt_has_sheer_cover(w);
    uint64_t skey=(key&(MapsOn|GlassOn|PaneOn|LocalOn|AlphaOn|DispersionOn|PrioOn|Paged|FogAirExtOn|SpheresOn))|
                  ((key&AlphaOn) ? (key&PaintOn) : 0ull)|(s_me ? MatExtOn : 0ull)|AirOn;
    err=pt_shafts_prepare(g,&sc->shafts,e,shafts_in_place,skey,s_fa,wgsl_flags,
                          sizeof wgsl_flags/sizeof wgsl_flags[0],
                          layout->paged ? pages : tables,kernels,sizeof kernels-1u,
                          s_sp ? spheres_wgsl : spheres_stub,
                          (s_sp ? sizeof spheres_wgsl : sizeof spheres_stub)-1u,
                          s_me ? mat_ext_wgsl : mat_ext_stub,
                          (s_me ? sizeof mat_ext_wgsl : sizeof mat_ext_stub)-1u,&shaft_pipe);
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
#ifdef __linux__
      // Keep the extra submission outside the pacer's measured interval.
      if (watch && ok && pt_batch_contains(pos,y,packet.rows)) {
        ok=report_batch_pixel(g,b,&enc,&packet,pos,out);
        if (ok && packet.end<count) readback_bytes+=sizeof(Pixel);
      }
#endif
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
      if (aov_plane) {
        const Pixel *mp=out+media_plane*size+j;
        if (media) e->media[offset+j]=(PtMedia){mp->total.xyz,mp->normal_z.xyz,mp->tint_rough.xyz};
        if (matte) e->matte[offset+j]=mp->worst.xyz;
      }
      if (groups) {
        const Pixel *g0=out+group_plane*size+j,*g1=out+(group_plane+1u)*size+j;
        e->groups[offset+j]=(PtLightGroups){{
          g0->total.xyz,g0->normal_z.xyz,g0->tint_rough.xyz,g0->worst.xyz,
          g1->total.xyz,g1->normal_z.xyz,g1->tint_rough.xyz,g1->worst.xyz,
        }};
      }
      if (e->budget) {
        Guide *guide=e->guide+offset+j;
        if (guide->id!=p->id) { guide->id=UINT32_MAX-1; guide->tint=rgb(1); }
      } else if (e->guide) e->guide[offset+j]=(Guide){.normal=p->normal_z.xyz,.tint=p->tint_rough.xyz,
                   .local=rgb(0),.z=p->normal_z.w,.rough=p->tint_rough.w,.id=p->id,.second=p->second};
    }
    if (err) break;
    if (inspect_raw && report_nonfinite_strip(out,size,e->width,y,split)) inspect_raw=false;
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
  if (!err && matte) e->has_matte=true;
  if (!err && groups) e->has_groups=true;
  if (!err && info) {
    size_t table=b->nodes.capacity+b->indices.capacity+b->vertices.capacity+b->atlas.capacity;
    size_t allocated=sc->tables.size+b->batch.size+b->objects.size+b->result.size+b->read.size+b->aux.size+
                     pt_denoise_bytes(&sc->denoise)+pt_shafts_bytes(&sc->shafts);
    const Volume *v=&b->volume;
    size_t volume=8ull*v->width*v->height*v->depth;
    const char *dn_mode=gpu_denoise ? "gpu" : (split ? "cpu" : "off");
    const char *sh_mode=gpu_shafts ? "gpu" : (shaft_lamps ? "cpu" : "off");
    fprintf(stderr,"trace: wgpu %ux%u, %u spp, %u strips, %u batches (rows %u..%u, spp %u..%u, peak %.1f ms), "
            "variant=%" PRIu64 ", DI=%u grids=%u, denoise=%s, readback=%zu B, shafts=%s, buffers=%zu B, pages=%zu B, volume=%zu B, "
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
  uint64_t key=capability(e);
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
