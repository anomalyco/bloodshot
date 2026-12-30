// Per-thread wgpu pipeline cache, capability specialization, and TLS buffer
// teardown. Included solely by dispatch.c after kernels[] so no new translation
// unit is needed in src/package.blood and kernels[] stays in dispatch.c.
#pragma once
#include "../medium.h"

enum : uint32_t { MapsOn=1u, GlossOn=2u, GlassOn=4u, DetailOn=8u, CoatOn=16u, AirOn=32u, DiOn=64u, GridOn=128u,
       PaneOn=256u, StarOn=512u, PaintOn=1024u, LocalOn=2048u, SkinOn=4096u, FiberOn=8192u, FuzzOn=16384u, PomOn=32768u,
       TriOn=65536u, SpecAaOn=131072u, AlphaOn=262144u, DispersionOn=524288u,
       HoldoutOn=1048576u, EnvLinearOn=2097152u, PrioOn=4194304u,
       Paged=8388608u, FireOn=16777216u, MediaOn=33554432u, MediumOn=67108864u,
       MedAnalyticOn=134217728u, MedTlasOn=268435456u, MedLitOn=536870912u,
       MatteOn=1073741824u, FogAirExtOn=1u<<31, Cache=12u };
static_assert(sizeof(unsigned)==sizeof(uint32_t),"variant key assumes 32-bit unsigned");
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
      if (me->dielectric_priority>0u) {
        key|=PrioOn;
        if (m->medium.w==1.f && m->media.w==0.f) key|=GlassOn;
      }
    }
    if (m->medium.w>1) key|=GlassOn;
    if (m->maps.x || m->maps.y || m->maps.z || m->pbr.x || m->pbr.y || m->pbr.z ||
        m->y.w || m->scatter.w ||
        (m->finish.w==BS_DRAW_INSTANCE && (m->aux_maps.x || m->aux_maps.y || m->aux_maps.z)) ||
        (m->finish.w==BS_DRAW_REGOLITH && m->lamp.y)) key|=MapsOn;
  }
  if (w->alpha) key|=AlphaOn|MapsOn;
  if (w->dispersion) key|=DispersionOn;
  if (w->holdout) key|=HoldoutOn;
  if (w->dome && c[BS_CAM_HDRI_SOURCE]>0.f && c[BS_CAM_HDRI_SOURCE]!=floorf(c[BS_CAM_HDRI_SOURCE])) key|=EnvLinearOn;
  if (!(key&MapsOn)) key&=~(TriOn|SpecAaOn);
  // Keep DispersionOn exact even for Generic: it disables autoClearShadow().
  if (e->control&Generic) key|=(Paged-1u)&~(unsigned)DispersionOn;
  if (e->media) key|=MediaOn;
  if (e->matte) key|=MatteOn;
  if (pt_has_fog_air_ext(w)) key|=FogAirExtOn;
  if (w->mediums) {
    key|=MediumOn;
    if (w->med_analytic) key|=MedAnalyticOn;
    if (w->med_tlas_nulls) key|=MedTlasOn;
    if (c[BS_CAM_PROBE_ITERS]==0.f) {
      uint32_t mc=0u;
      const BsMedium3D *recs=pt_mediums_recs(w->mediums,&mc);
      for (uint32_t i=0u;i<mc;i++) if (recs[i].flags&BS_MEDIUM_LIT) { key|=MedLitOn; break; }
    }
  }
  return key;
}
// A bounded LRU of entry points. A generic spatial PSO may include grid
// and DI code but must never issue or compile these passes on an empty grid.
static const char *const wgsl_flags[]={"Maps","Gloss","Glass","Detail","Coat","Air","DI","Grid","Pane","Star","Paint","Local",
    "Skin","Fiber","Fuzz","Pom","Triplanar","SpecAa","Alpha","Dispersion","Holdout","EnvLinear","Prio"};
static_assert((1u<<(sizeof wgsl_flags/sizeof wgsl_flags[0]))==Paged,"wgsl_flags must match Paged");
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
    const char *matte_hdr=key&MatteOn ? "const hasMatte=true;\n" : "const hasMatte=false;\n";
    const char *fa_hdr=key&FogAirExtOn ? "const hasFogAirExt=true;\n" : "const hasFogAirExt=false;\n";
    const char *header=key&Paged ? pages : tables;
    const char *med=key&MediumOn ? medium_wgsl : medium_stub;
    size_t medlen=(key&MediumOn ? sizeof medium_wgsl : sizeof medium_stub);
    char med_cfg[128]="";
    size_t mclen=0;
    if (key&MediumOn) {
      int mc=snprintf(med_cfg,sizeof med_cfg,
                      "const hasMedAnalytic=%s;const hasMedTlas=%s;const hasMedLit=%s;\n",
                      key&MedAnalyticOn ? "true" : "false",
                      key&MedTlasOn ? "true" : "false",
                      key&MedLitOn ? "true" : "false");
      if (mc<0 || (size_t)mc>=sizeof med_cfg) return NULL;
      mclen=(size_t)mc;
    }
    size_t tlen=strlen(thermal),mlen=strlen(media_hdr),mtlen=strlen(matte_hdr),flen=strlen(fa_hdr),hlen=strlen(header);
    char *source=malloc(1024+tlen+mlen+mtlen+flen+mclen+hlen+(sizeof kernels-1u)+medlen);
    if (!source) return NULL;
    int n=0;
    for (unsigned i=0;i<sizeof wgsl_flags/sizeof wgsl_flags[0];i++) {
      int written=snprintf(source+n,1024-n,"const has%s=%s;\n",wgsl_flags[i],key&(1u<<i) ? "true" : "false");
      if (written<0 || n+written>=1024) { free(source); return NULL; }
      n+=written;
    }
    size_t pos=(size_t)n;
    memcpy(source+pos,thermal,tlen);
    pos+=tlen;
    memcpy(source+pos,media_hdr,mlen);
    pos+=mlen;
    memcpy(source+pos,matte_hdr,mtlen);
    pos+=mtlen;
    memcpy(source+pos,fa_hdr,flen);
    pos+=flen;
    if (mclen) { memcpy(source+pos,med_cfg,mclen); pos+=mclen; }
    memcpy(source+pos,header,hlen);
    pos+=hlen;
    memcpy(source+pos,kernels,sizeof kernels-1u);
    memcpy(source+pos+(sizeof kernels-1u),med,medlen);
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
