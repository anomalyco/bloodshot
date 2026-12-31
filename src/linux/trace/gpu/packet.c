// Depth-first nodes with escape links: a miss skips the entire subtree.
// A leaf references a count plus either IDs or triples of absolute vertex
// indices and the local triangle ID (the stable equal-t tie breaker).
#include "packet.h"
#include "../fuzz.h"
#include "../../../gpu/light_tree.h"
#include "../reservoir.h"
#include "../probes.h"
#include <stdio.h>
#ifdef _WIN32
#include "../../../win/compat.h"
#else
#include <pthread.h>
#endif

// Reserve data[0..FuzzWords) for the 32x32x3 LTC sheen LUT so fuzz.wgsl.inc
// reads the bound table via indexAt() instead of a 12 KiB WGSL const array.
enum { FuzzWords=sizeof k_fuzz_ltc/sizeof k_fuzz_ltc[0] };
static_assert(FuzzWords==3072 && sizeof k_fuzz_ltc==FuzzWords*4 && FuzzWords%4==0);
static_assert(BS_STORAGE_LIMIT/sizeof(DrawPacket)<(1u<<24));

typedef struct {
  Node *nodes;
  uint32_t *words;
  size_t base,offset,nn,nw;
  V eye;
} Stream;
static void emit(Stream *s,const Tree *tree,unsigned i,const Bank *bank,const Span *span) {
  Node n=tree->nodes[i],*dst=s->nodes+s->nn++;
  *dst=n;
  if (n.count) {
    dst->start=s->offset+s->nw;
    s->words[s->nw++]=n.count;
    for (size_t k=n.start;k<n.start+n.count;k++) {
      unsigned id=tree->order[k];
      if (span) {
        const uint32_t *ix=bank->indices+span->index+3*id;
        for (int j=0;j<3;j++)
          s->words[s->nw++]=span->start+ix[j];
      }
      s->words[s->nw++]=id;
    }
  } else {
    dst->start=UINT32_MAX;
    // Bias the stackless order towards the primary rays. Camera-
    // independent BLASes stay resident. Change neither the candidate
    // sets nor the equal-distance tie keys in either hierarchy.
    unsigned r=0;
    if (!span) {
      Box a=node_box(tree->nodes[n.start]),b=node_box(tree->nodes[n.start+1]);
      V da=vmax(rgb(0),vmax(a.min-s->eye,s->eye-a.max));
      V db=vmax(rgb(0),vmax(b.min-s->eye,s->eye-b.max));
      r=dot(db,db)<dot(da,da);
    }
    emit(s,tree,n.start+r,bank,span);
    emit(s,tree,n.start+1-r,bank,span);
  }
  dst->count=s->base+s->nn;
}
static void append(Stream *s,const Tree *tree,const Bank *bank,const Span *span) {
  size_t first=s->nn;
  emit(s,tree,0,bank,span);
  for (size_t j=first;j<s->nn;j++)
    if (s->nodes[j].count==s->base+s->nn) s->nodes[j].count=UINT32_MAX;
}
static size_t sat_add_sz(size_t a,uint64_t b) {
  return b>(uint64_t)(SIZE_MAX-a) ? SIZE_MAX : a+(size_t)b;
}
#include "packet_medium.h"
#include "packet_spheres.h"
// Each binary SAH has (nodes + 1) / 2 leaves, each with one length word.
static void size_mesh(Layout *p,const Mesh *m) {
  p->nodes=sat_add_sz(p->nodes,m->tree.used);
  p->words=sat_add_sz(p->words,((uint64_t)m->tree.used+1ull)/2+4ull*(m->span.length/3));
}
static size_t aligned(size_t n) { return n>SIZE_MAX-3 ? SIZE_MAX : (n+3)&~(size_t)3; }
static _Thread_local char layout_err[256];
static uint64_t page_rows(uint64_t texels) {
  return texels ? (texels-1u)/(uint64_t)PageWidth+1u : 0u;
}
static uint64_t texels_mib_ceil(uint64_t texels) {
  // 1 MiB = 65536 uint4 (16-byte) texels.
  return texels ? (texels-1u)/65536u+1u : 0u;
}
static uint32_t table_max_rows(void) {
  uint32_t rows=bs_compute_max_texture_2d();
  if (rows<(uint32_t)MaxPages) rows=(uint32_t)MaxPages;
  // Keep every table within the 2 GiB total budget (16384 rows of 8192 uint4)
  // and well inside u32 WGSL texel/word addressing in pages.wgsl.inc.
  if (rows>2u*(uint32_t)MaxPages) rows=2u*(uint32_t)MaxPages;
  return rows;
}
static uint64_t table_storage_limit(void) {
  uint64_t bytes=bs_compute_max_storage_bytes();
  if (bytes>BS_STORAGE_MAX) bytes=BS_STORAGE_MAX;
  bytes&=~255ull;
  return bytes>BS_STORAGE_LIMIT ? bytes : BS_STORAGE_LIMIT;
}
static const char *table_overflow(const char *name,uint64_t texels,uint32_t max_rows) {
  uint64_t limit_texels=(uint64_t)PageWidth*max_rows;
  snprintf(layout_err,sizeof layout_err,
           "Scene3D %s table exceeds wgpu limit: needs %llu rows of %u uint4 texels "
           "(%llu texels, %llu MiB); limit is %u rows (%llu texels, %llu MiB)",
           name,(unsigned long long)page_rows(texels),(unsigned)PageWidth,
           (unsigned long long)texels,(unsigned long long)texels_mib_ceil(texels),
           (unsigned)max_rows,(unsigned long long)limit_texels,
           (unsigned long long)(limit_texels/65536u));
  return layout_err;
}
static const char *budget_overflow(uint64_t n,uint64_t i,uint64_t v,uint64_t t,uint64_t budget) {
  uint64_t total=n+i+v+t;
  snprintf(layout_err,sizeof layout_err,
           "Scene3D tables exceed a 2 GiB wgpu budget: need %llu uint4 texels (%llu MiB: "
           "nodes %llu, indices %llu, vertices %llu, atlas %llu MiB); limit is %llu MiB",
           (unsigned long long)total,(unsigned long long)texels_mib_ceil(total),
           (unsigned long long)texels_mib_ceil(n),(unsigned long long)texels_mib_ceil(i),
           (unsigned long long)texels_mib_ceil(v),(unsigned long long)texels_mib_ceil(t),
           (unsigned long long)(budget/65536u));
  return layout_err;
}
static size_t tile_bytes(const Exposure *e,unsigned rows) {
  Batch t={.origin=lo(6,e->height-rows),.rows=rows};
  return pt_tile(e,&t);
}
// Layout and descriptor order must be a function of this exposure alone,
// not of which mips happened to be decoded by previous seeks or edits.
static const Mips *bound_role(const Maps *m,unsigned j) {
  static const Mips empty={0};
  const Image *image=m->images+j/2;
  return image->active&(1u<<(j%2)) ? &image->role[j%2] : &empty;
}
static bool mat_ext_unsupported(const BsMatExt *ext,bool visible,bool has_med) {
  // pt_mediums_attach clears mask on optically inactive ior==1 null-medium boxes;
  // active Medium3D runs on wgpu when w->mediums is attached. Guard any
  // still-visible medium_id without an attached Medium3D table defensively.
  return ext && (ext->present_bits ||
                 (ext->weather_flags&~(uint32_t)BS_WEATHER_TRIPLANAR) ||
                 (!has_med && visible && ext->medium_id) ||
                 ext->weave_warp || ext->weft_finish || ext->weft_anisotropy!=0.f ||
                 ext->sheer || ext->fiber_tt || ext->fiber_tint);
}
static bool mat_ext_wgpu(const Object *o) {
  const BsMatExt *ext=o->m.finish.w==0.f ? o->ext : NULL;
  return ext && (((ext->weather_flags&BS_WEATHER_TRIPLANAR) && ext->triplanar_scale>0.f) ||
                 ext->specular_aa>0.f);
}
const char *pt_layout(const Exposure *e,Layout *p) {
  const World *w=e->world;
  const Bank *bank=w->bank;
  uint64_t total_draws=(uint64_t)w->count+w->sphere_clouds;
  bool has_ext=false,has_fa=pt_has_fog_air_ext(w);
  for (uint64_t j=0;j<total_draws;j++) {
    if (mat_ext_unsupported(w->objects[j].ext,w->objects[j].mask!=0u,w->mediums!=NULL))
      return "Scene3D MatExt is unsupported on wgpu";
    if (j<w->count && mat_ext_wgpu(w->objects+j)) has_ext=true;
  }
  if (e->width>65535*8) return "Scene3D width exceeds wgpu dispatch limit";
  if (total_draws>BS_STORAGE_LIMIT/sizeof(DrawPacket)) return "Scene3D draws exceed a 128 MiB wgpu binding";
  *p=(Layout){.words=FuzzWords,.vertices=bank->packed_nv/8,.mat_ext=has_ext,.fog_air_ext=has_fa};
  // Align the final BLAS as well as the end of the bank. If a pose
  // replaces it, its first leaf never shares a texel with the prefix.
  size_t last=bank->ns/4-1;
  for (size_t j=0;j<last;j++)
    size_mesh(p,bank->meshes+j);
  p->words=aligned(p->words);
  size_mesh(p,bank->meshes+last);
  p->words=aligned(p->words);
  for (unsigned j=0;j<w->count;j++) {
    const Mesh *m=w->objects[j].canopy;
    if (!m) continue;
    size_mesh(p,m);
    p->vertices=sat_add_sz(p->vertices,2ull*(m->span.count&CountMask));
  }
  const char *sp_err=pt_spheres_size(w,&p->sphere_nodes,&p->sphere_words);
  if (sp_err) return sp_err;
  p->nodes=sat_add_sz(sat_add_sz(p->nodes,w->tree.used),p->sphere_nodes);
  uint64_t tlas_words=w->tree.used ? (uint64_t)w->count+((uint64_t)w->tree.used+1ull)/2 : 0ull;
  const char *med_err=pt_medium_words(w,&p->medium_words,&p->vol_words);
  if (med_err) return med_err;
  uint64_t fa_words=has_fa ? (uint64_t)FogAirExtWords : 0ull;
  uint64_t ext_words=(has_ext || p->medium_words || has_fa) ? 2ull*w->count : 0ull;
  if (w->light_tree) {
    const BsLightTreeHeader *hdr=(const BsLightTreeHeader *)w->light_tree;
    size_t lt_bytes=bs_light_tree_buffer_size(hdr->finite_count,hdr->light_count,hdr->distant_count,NULL,NULL);
    p->light_tree_words=lt_bytes/4u;
  }
  size_t prefix=aligned(sat_add_sz(sat_add_sz(sat_add_sz(sat_add_sz(sat_add_sz(sat_add_sz(p->words,tlas_words),p->sphere_words),fa_words),ext_words),p->medium_words),p->light_tree_words));
  p->words=sat_add_sz(prefix,p->vol_words);
  const Maps *m=w->maps;
  p->sky=sat_add_sz(0,2ull*m->used);
  for (unsigned j=0;j<2*m->used;j++) {
    const Mips *img=bound_role(m,j);
    unsigned x=img->width,y=img->height;
    for (unsigned k=0;k<img->levels;k++) {
      p->sky=sat_add_sz(p->sky,(uint64_t)x*y);
      x=(x+1)/2; y=(y+1)/2;
    }
  }
  p->texels=sat_add_sz(p->sky,1u);
  if (w->dome) p->texels=sat_add_sz(p->texels,(uint64_t)w->dome->width*w->dome->height);
  // When any immutable table or geometry stream would exceed a storage
  // binding, address all four as unfiltered, byte-preserving texture pages.
  // Keep row width fixed at PageWidth (8192) so pages.wgsl.inc indexing
  // (i & 8191u, i >> 13u) is unchanged; only query the device limit when a
  // table exceeds the portable 8192-row baseline.
  uint64_t n=(uint64_t)p->nodes>UINT64_MAX/2 ? UINT64_MAX : (uint64_t)p->nodes*2u;
  uint64_t i=p->words ? ((uint64_t)p->words-1u)/4u+1u : 0u;
  uint64_t v=(uint64_t)p->vertices>UINT64_MAX/2 ? UINT64_MAX : (uint64_t)p->vertices*2u;
  uint64_t t=(uint64_t)p->texels;
  const struct { const char *name; uint64_t texels; } tables[4]={
    {"nodes",n},{"indices",i},{"vertices",v},{"atlas",t},
  };
  uint64_t base_limit=(uint64_t)PageWidth*(uint64_t)MaxPages;
  uint64_t budget=2ull*base_limit;
  uint64_t storage_limit=BS_STORAGE_LIMIT/16;
  if (n>storage_limit || i>storage_limit || v>storage_limit || t>storage_limit)
    storage_limit=table_storage_limit()/16;
  p->paged=n>storage_limit || i>storage_limit || v>storage_limit || t>storage_limit;
  if (p->paged) {
    uint32_t max_rows=(uint32_t)MaxPages;
    for (unsigned k=0;k<4;k++) {
      if (tables[k].texels>base_limit) { max_rows=table_max_rows(); break; }
    }
    uint64_t limit=(uint64_t)PageWidth*max_rows;
    for (unsigned k=0;k<4;k++)
      if (tables[k].texels>limit)
        return table_overflow(tables[k].name,tables[k].texels,max_rows);
  }
  if (n+i+v+t>budget) return budget_overflow(n,i,v,t,budget);
  // A wide strip can spend more space on halos than on the image. Find
  // an admissible number of rows before committing to a device exposure.
  p->rows=262144/e->width;
  if (!p->rows) p->rows=1;
  if (p->rows>e->height) p->rows=e->height;
  size_t planes=(w->c[BS_CAM_DENOISE_PASSES]!=0 ? 2u : 1u)+((e->media || e->matte) ? 1u : 0u)+(e->groups ? 2u : 0u);
  while (tile_bytes(e,p->rows)>BS_STORAGE_LIMIT ||
         (uint64_t)p->rows*e->width*planes*sizeof(Pixel)>BS_STORAGE_LIMIT) {
    p->rows/=2;
    if (!p->rows) return "Scene3D fields exceed a 128 MiB wgpu binding";
  }
  return NULL;
}
// For a small final mesh (<= 512 triangles), leave enough room for a sampled
// pose's SAH to split differently on every tap without reallocating. Larger
// final meshes grow via the capacity check in hierarchy().
static size_t with_slack(size_t size,size_t extra,size_t limit) {
  if (size>=limit) return size;
  return extra<=limit-size ? size+extra : limit;
}
static const char *hierarchy(Compute *g,TraceBuffers *b,const World *w,const Layout *p,
                             DrawPacket *draws,Batch *batch) {
  const Bank *bank=w->bank;
  size_t meshes=bank->ns/4;
  size_t nodes=(p->nodes ? p->nodes : 1)*sizeof(Node),words=p->words*4,vertices=p->vertices*32;
  // Three residency states: exact bank, identical prefix (including
  // indices and mesh ranges) with new pose, or full replacement. The
  // prefix stamp is the version at its last change. The device may have
  // missed host versions due to validation failures or CPU exposures.
  uint64_t prev_bank=b->bank_version;
  bool replace=b->bank_version<bank->prefix || p->paged!=(b->nodes.view!=NULL) ||
               nodes>b->nodes.capacity || words>b->indices.capacity || vertices>b->vertices.capacity;
  size_t first=replace ? 0 : b->bank_version==bank->version ? meshes : meshes-1;
  Stream s={.eye=load3(w->c)};
  if (replace) {
    b->bank_version=0;
    uint32_t *roots=realloc(b->roots,meshes*4);
    if (!roots) return "cannot allocate mesh roots";
    b->roots=roots;
    const Mesh *last=bank->meshes+meshes-1;
    size_t n=last->span.length/3;
    if (n && n<=512 && meshes>1) {
      size_t extra=2*n-1-last->tree.used;
      size_t limit=p->paged ? (size_t)PageWidth*table_max_rows()*16 : (size_t)table_storage_limit();
      nodes=with_slack(nodes,extra*sizeof(Node),limit);
      words=with_slack(words,aligned(extra/2)*4,limit);
    }
    if (!pt_reserve(g,&b->nodes,p->paged,nodes) || !pt_reserve(g,&b->indices,p->paged,words) ||
        !pt_reserve(g,&b->vertices,p->paged,vertices)) return "cannot reserve Scene3D geometry";
  } else if (first==meshes) {
    s.base=b->node_count;
    s.offset=b->index_count;
  } else {
    s.base=b->roots[first];
    s.offset=b->pose_word;
  }
  size_t need_nodes=p->nodes-s.base,need_words=(p->words-p->vol_words)-s.offset;
  s.nodes=need_nodes ? malloc(need_nodes*sizeof(Node)) : NULL;
  s.words=need_words ? calloc(need_words,4) : NULL;
  if ((need_nodes && !s.nodes) || (need_words && !s.words)) {
    free(s.nodes);
    free(s.words);
    return "cannot pack Scene3D hierarchy";
  }
  if (replace) {
    memcpy(s.words,k_fuzz_ltc,sizeof k_fuzz_ltc);
    s.nw=FuzzWords;
  }
  if (first<meshes) {
    size_t cut=replace ? 0 : 8ull*bank->meshes[first].span.start;
    pt_write(g,&b->vertices,cut*4,bank->vertices+cut,(bank->packed_nv-cut)*4);
    for (size_t j=first;j<meshes;j++) {
      const Mesh *mesh=bank->meshes+j;
      if (j+1==meshes) {
        s.nw=aligned(s.nw);
        b->pose_word=s.offset+s.nw;
      }
      b->roots[j]=s.base+s.nn;
      if (mesh->tree.used) append(&s,&mesh->tree,bank,&mesh->span);
    }
    b->node_count=s.base+s.nn;
    s.nw=aligned(s.nw);
    b->index_count=s.offset+s.nw;
  }
  size_t next=bank->packed_nv/8;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const Mesh *mesh=o->canopy;
    if (!mesh) { draws[j].mesh=b->roots[o->mesh]; continue; }
    // Instances can share a rest mesh but not a pose: move both endpoints
    // together and use absolute indices just like any other swept BLAS.
    draws[j].mesh=s.base+s.nn;
    Span span=mesh->span;
    size_t count=2ull*(span.count&CountMask);
    span.start=next;
    append(&s,&mesh->tree,bank,&span);
    pt_write(g,&b->vertices,next*32,mesh->posed,count*32);
    next+=count;
  }
  if (w->tree.used) {
    batch->top=s.base+s.nn;
    append(&s,&w->tree,bank,NULL);
  } else {
    batch->top=UINT32_MAX;
  }
  if (p->sphere_words) pt_spheres_pack(w,&s,draws);
  batch->ext_base=0;
  if (p->fog_air_ext) {
    // Store (fog3, fog4.xy, air0, air1.xy) immediately before batch->ext_base
    // so Batch stays 512 B and texture/medium offsets at ext_base are unchanged.
    const float fa[FogAirExtWords]={w->fog3.x,w->fog3.y,w->fog3.z,w->fog3.w,w->fog4.x,w->fog4.y,
                                    w->air0.x,w->air0.y,w->air0.z,w->air0.w,w->air1.x,w->air1.y};
    memcpy(s.words+s.nw,fa,sizeof fa);
    s.nw+=FogAirExtWords;
  }
  if (p->mat_ext || p->medium_words || p->fog_air_ext) {
    batch->ext_base=(uint32_t)(s.offset+s.nw);
    for (unsigned j=0;j<w->count;j++) {
      const Object *o=w->objects+j;
      const BsMatExt *ext=(p->mat_ext && o->m.finish.w==0.f) ? o->ext : NULL;
      float tri=(ext && (ext->weather_flags&BS_WEATHER_TRIPLANAR)) ? ext->triplanar_scale : 0.f;
      float aa=ext ? ext->specular_aa : 0.f;
      memcpy(s.words+s.nw++,&tri,sizeof tri);
      memcpy(s.words+s.nw++,&aa,sizeof aa);
    }
    if (p->medium_words) {
      // Anchor Vol3D payloads at the 16-byte-aligned tail of b->indices so
      // TLAS, pose-slack, and light-tree shifts do not move resident volumes.
      size_t vol_base=(b->indices.capacity/16u)*4u-p->vol_words;
      s.nw+=pt_medium_pack(g,b,w,s.words+s.nw,s.offset+s.nw,vol_base,
                           replace,p->paged,prev_bank,bank->version);
    }
  }
  batch->light_tree=0;
  if (p->light_tree_words) {
    batch->light_tree=(uint32_t)(s.offset+s.nw);
    memcpy(s.words+s.nw,w->light_tree,p->light_tree_words*4);
    s.nw+=p->light_tree_words;
  }
  size_t write_words=aligned(s.nw);
  if (!p->medium_words)
    pt_vol_note_prefix(b,replace,p->paged,prev_bank,bank->version,s.offset+write_words);
  if (s.nn) pt_write(g,&b->nodes,s.base*sizeof(Node),s.nodes,s.nn*sizeof(Node));
  free(s.nodes);
  if (s.nw) pt_write(g,&b->indices,s.offset*4,s.words,write_words*4);
  free(s.words);
  b->bank_version=bank->version;
  return NULL;
}
enum { AtlasSlots=4 };
typedef struct {
  uint64_t stamp;
  size_t first;
  uint32_t width,height,levels;
} AtlasEntry;
typedef struct {
  const TraceBuffers *owner;
  const void *backing;
  uint64_t maps_version,used_tick;
  AtlasEntry *roles;
  unsigned role_count;
  AtlasEntry sky;
  size_t sentinel;
  bool paged,valid;
} AtlasSnap;
typedef struct {
  uint64_t tick;
  AtlasSnap slots[AtlasSlots];
} AtlasCache;
static pthread_once_t atlas_once=PTHREAD_ONCE_INIT;
static pthread_key_t atlas_key;
static bool atlas_key_ok;
static void atlas_cache_drop(void *ptr) {
  AtlasCache *c=ptr;
  if (!c) return;
  for (unsigned i=0;i<AtlasSlots;i++) free(c->slots[i].roles);
  free(c);
}
static void atlas_init_key(void) {
  atlas_key_ok=pthread_key_create(&atlas_key,atlas_cache_drop)==0;
}
// Per-thread LRU keyed by TraceBuffers (kept out of packet.h) and validated
// against non-zero b->maps_version so dispatch.c's error reset or a fresh
// zeroed TraceBuffers always forces a full upload.
static AtlasSnap *atlas_snap_get(const TraceBuffers *b) {
  pthread_once(&atlas_once,atlas_init_key);
  if (!atlas_key_ok) return NULL;
  AtlasCache *c=pthread_getspecific(atlas_key);
  if (!c) {
    c=calloc(1,sizeof *c);
    if (!c) return NULL;
    if (pthread_setspecific(atlas_key,c)!=0) { free(c); return NULL; }
  }
  AtlasSnap *pick=c->slots;
  for (unsigned i=0;i<AtlasSlots;i++) {
    AtlasSnap *s=c->slots+i;
    if (s->owner==b) { pick=s; break; }
    if (s->used_tick<pick->used_tick) pick=s;
  }
  if (pick->owner!=b) { pick->valid=false; pick->owner=b; }
  pick->used_tick=++c->tick;
  return pick;
}
static bool atlas_same(const AtlasEntry *a,const AtlasEntry *b) {
  return a->stamp && a->stamp==b->stamp && a->first==b->first &&
         a->width==b->width && a->height==b->height && a->levels==b->levels;
}
typedef struct {
  Compute *g;
  Table *table;
  V4 *buf;
  size_t window,start,filled;
} AtlasStage;
static void stage_flush(AtlasStage *s) {
  if (!s->filled) return;
  pt_write(s->g,s->table,s->start*sizeof(V4),s->buf,s->filled*sizeof(V4));
  s->start+=s->filled;
  s->filled=0;
}
static void stage_seek(AtlasStage *s,size_t pos) {
  if (s->filled && s->start+s->filled==pos) return;
  stage_flush(s);
  s->start=pos;
}
static const char *atlas(Compute *g,TraceBuffers *b,const World *w,const Layout *plan) {
  const Dome *sky=w->dome;
  const Maps *m=w->maps;
  uint64_t sky_stamp=sky ? sky->stamp : 0;
  Table *table=&b->atlas;
  const void *backing=plan->paged ? (const void *)table->view : (const void *)table->buffer.handle;
  AtlasSnap *snap=atlas_snap_get(b);
  bool snap_ok=snap && snap->valid && b->maps_version!=0 &&
               snap->maps_version==b->maps_version && snap->paged==plan->paged &&
               backing!=NULL && snap->backing==backing;
  if (b->maps_version==m->version && b->sky==(sky ? sky->source : 0) &&
      plan->paged==(table->view!=NULL) &&
      (!snap || (snap_ok && snap->sky.stamp==sky_stamp))) return NULL;
  size_t need=plan->texels*sizeof(V4);
  // Check reuse before pt_reserve so a freed-and-reallocated handle at the
  // same address can never pass as the previous GPU allocation.
  bool kept=table->capacity>=need && plan->paged==(table->view!=NULL);
  bool incremental=snap_ok && kept;
  b->maps_version=0;
  if (snap) snap->valid=false;
  if (!pt_reserve(g,table,plan->paged,need)) return "cannot reserve Scene3D atlas";
  unsigned roles=2*m->used;
  AtlasEntry *next=roles ? malloc((size_t)roles*sizeof(AtlasEntry)) : NULL;
  if (roles && !next) return "cannot stage Scene3D textures";
  size_t first=roles;
  for (unsigned j=0;j<roles;j++) {
    const Mips *p=bound_role(m,j);
    next[j]=(AtlasEntry){p->stamp,first,p->width,p->height,p->levels};
    unsigned x=p->width,y=p->height;
    for (unsigned k=0;k<p->levels;k++) {
      first+=(size_t)x*y;
      x=(x+1)/2; y=(y+1)/2;
    }
  }
  AtlasEntry next_sky={sky_stamp,first,sky ? sky->width : 0,sky ? sky->height : 0,sky ? 1u : 0u};
  size_t sky_texels=sky ? (size_t)sky->width*sky->height : 0;
  size_t sentinel=first+sky_texels;
  bool hdr_dirty=!incremental || snap->role_count!=roles;
  if (!hdr_dirty) {
    for (unsigned j=0;j<roles;j++) {
      const AtlasEntry *a=&snap->roles[j],*c=&next[j];
      if (a->width!=c->width || a->height!=c->height ||
          a->first!=c->first || a->levels!=c->levels) {
        hdr_dirty=true;
        break;
      }
    }
  }
  bool sky_dirty=sky_texels && (!incremental || !atlas_same(&snap->sky,&next_sky));
  bool sent_dirty=!incremental || snap->sentinel!=sentinel;
  size_t run=hdr_dirty ? roles : 0,max_span=run;
  for (unsigned j=0;j<roles;j++) {
    size_t len=(j+1<roles ? next[j+1].first : next_sky.first)-next[j].first;
    if (!len) continue;
    bool dirty=!incremental || j>=snap->role_count || !atlas_same(&snap->roles[j],&next[j]);
    run=dirty ? run+len : 0;
    if (run>max_span) max_span=run;
  }
  if (sky_texels) {
    run=sky_dirty ? run+sky_texels : 0;
    if (run>max_span) max_span=run;
  }
  if (sent_dirty) {
    run+=1;
    if (run>max_span) max_span=run;
  }
  if (max_span) {
    // A single longitude-latitude image can already be hundreds of MiB;
    // consume each dirty mip directly within a bounded transfer window,
    // sized down to the largest contiguous dirty span for small updates.
    size_t window=1u<<20;
    if (max_span<window) window=max_span;
    V4 *buf=malloc(window*sizeof(V4));
    if (!buf) { free(next); return "cannot stage Scene3D textures"; }
    AtlasStage st={g,table,buf,window,0,0};
    if (hdr_dirty && roles) {
      stage_seek(&st,0);
      for (unsigned j=0;j<roles;j++) {
        // The first texel can be beyond 2^24. Descriptors are raw uint4;
        // converting this offset to float rounds into a neighbouring image.
        uint32_t header[4]={next[j].width,next[j].height,(uint32_t)next[j].first,next[j].levels};
        memcpy(st.buf+st.filled++,header,sizeof header);
        if (st.filled==st.window) stage_flush(&st);
      }
    }
    for (unsigned j=0;j<=roles;j++) {
      const Mips *p=NULL;
      if (j<roles) {
        if (!next[j].levels || (incremental && j<snap->role_count && atlas_same(&snap->roles[j],&next[j])))
          continue;
        p=bound_role(m,j);
        stage_seek(&st,next[j].first);
      } else {
        if (!sky_dirty) continue;
        stage_seek(&st,next_sky.first);
      }
      unsigned x=p ? p->width : sky->width;
      unsigned y=p ? p->height : sky->height;
      unsigned levels=p ? p->levels : 1u;
      for (unsigned k=0;k<levels;k++) {
        const V *in=p ? p->pixels[k] : sky->pixels;
        size_t count=(size_t)x*y,i=0;
        while (i<count) {
          size_t n=st.window-st.filled;
          if (n>count-i) n=count-i;
          if (p) {
            for (size_t q=0;q<n;q++)
              st.buf[st.filled+q]=(V4){in[i+q].x,in[i+q].y,in[i+q].z,0};
          } else {
            for (size_t q=0;q<n;q++)
              st.buf[st.filled+q]=(V4){in[i+q].x,in[i+q].y,in[i+q].z,sky->cdf[i+q]};
          }
          st.filled+=n; i+=n;
          if (st.filled==st.window) stage_flush(&st);
        }
        x=(x+1)/2; y=(y+1)/2;
      }
    }
    if (sent_dirty) {
      stage_seek(&st,sentinel);
      st.buf[st.filled++]=(V4){0,0,0,1};
    }
    stage_flush(&st);
    free(buf);
  }
  if (snap) {
    free(snap->roles);
    snap->roles=next;
    snap->role_count=roles;
    snap->sky=next_sky;
    snap->sentinel=sentinel;
    snap->backing=plan->paged ? (const void *)table->view : (const void *)table->buffer.handle;
    snap->maps_version=m->version;
    snap->paged=plan->paged;
    snap->valid=true;
  } else {
    free(next);
  }
  b->maps_version=m->version;
  b->sky=sky ? sky->source : 0;
  return NULL;
}
const char *pt_pack(Compute *gpu,TraceBuffers *b,const World *w,const Layout *plan,Batch *batch) {
  b->nodes.written=b->indices.written=b->vertices.written=b->atlas.written=0;
  const char *err=atlas(gpu,b,w,plan);
  if (err) return err;
  memcpy(batch->camera,w->c,sizeof batch->camera);
  batch->map_pitch=w->map_pitch;
  batch->pilots=w->pilots;
  batch->mists=w->mists;
  batch->contact_range=w->contact_range;
  batch->contact_loss=w->contact_loss;
  batch->fog_sun_inscatter=w->fog_sun_inscatter;
  batch->fog_anisotropy=w->fog_anisotropy;
  batch->ext_base=0;
  batch->light_tree=0;
  batch->fog0=w->fog0;
  batch->fog1=w->fog1;
  batch->lights=w->light_count;
  batch->sky=plan->sky; batch->env_p=w->env_p;
  batch->sw=w->dome ? w->dome->width : 1;
  batch->sh=w->dome ? w->dome->height : 1;
  size_t total_draws=(size_t)w->count+w->sphere_clouds,bytes=total_draws*sizeof(DrawPacket);
  DrawPacket *packet=malloc(bytes);
  if (!packet) return "cannot stage Scene3D draw packets";
  err=hierarchy(gpu,b,w,plan,packet,batch);
  if (err) { free(packet); return err; }
  for (size_t j=0;j<total_draws;j++) {
    const Object *o=w->objects+j;
    DrawPacket *p=packet+j;
    bool is_sp=j>=w->count;
    p->m=o->m;
    p->nx.xyz=o->dual.x; p->nx.w=o->area;
    p->ny.xyz=o->dual.y; p->ny.w=o->pmf;
    p->nz.xyz=o->dual.z; p->nz.w=o->cdf;
    uint32_t prio=(o->ext && o->m.finish.w==0.f) ? (o->ext->dielectric_priority&0xffu) : 0u;
    uint32_t matte=(o->ext && o->m.finish.w==0.f) ? (o->ext->matte_group&3u) : 0u;
    p->mask=(o->mask&0xffu)|(matte<<16u)|(prio<<24u);
    p->span=is_sp ? 0u : (o->canopy ? o->canopy->span.count : w->bank->meshes[o->mesh].span.count);
    p->light=(!is_sp && (j<w->light_count || j>=w->count-w->mists)) ? w->lights[j] : 0;
  }
  bool ok=bs_upload(gpu,&b->objects,packet,bytes);
  free(packet);
  return ok ? NULL : "cannot upload Scene3D draws";
}

// Read-only within the path kernel. Keep the whole (ping-ponged) probe
// lattice across strips, but only the usable rows of reservoir/backdrop.
// Explicit halo means an edge pixel has the same neighbours at any tiling.
size_t pt_tile(const Exposure *e,Batch *t) {
  const World *w=e->world;
  const float *c=w->c;
  unsigned width=e->width,height=e->height;
  t->cells=c[BS_CAM_PROBE_ITERS] ? c[BS_CAM_PROBE_W]*c[BS_CAM_PROBE_H]*c[BS_CAM_PROBE_D] : 0;
  size_t words=t->cells*2ull*sizeof(Probe)/sizeof(V4);
  t->coal=words;
  words+=pt_clusters(w,t);
  t->di_base=words;
  if (c[BS_CAM_DI_CANDIDATES] && (w->light_count || w->dome)) {
    unsigned last=t->origin+t->rows+6;
    if (last>height) last=height;
    t->di_origin=t->origin>6 ? t->origin-6 : 0;
    t->di_rows=last-t->di_origin;
    t->di_fields=pt_fields(e);
    words+=(size_t)t->di_rows*width*t->di_fields*sizeof(Reservoir)/sizeof(V4);
  }
  t->backdrop=UINT32_MAX;
  if (e->backdrop) {
    t->backdrop=words;
    words+=(size_t)t->rows*width;
  }
  return (words ? words : 1)*sizeof(V4);
}
