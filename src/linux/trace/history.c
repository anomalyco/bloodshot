// Cache raw measurements only, never a recursive blend. The memory ceiling
// changes the number of re-traces, NOT the set or order of contributors.
#include "history.h"
#include "../../mac/temporal_packet.h"

static_assert((int)CameraWords==BsHistoryCameraWords && (int)DrawWords==BsHistoryDrawWords);
#include "maps.h"
#include <stdio.h>

enum { Slots=PriorLimit+1, Capacity=16*Slots, CacheBytes=512<<20 };
typedef struct History {
  Slot slots[Capacity];
  uint64_t used[Capacity],clock;
  unsigned width,height,stride,limit,span,mode;
  uint64_t vertices,images,mat_ext;
  uint32_t *budget;
  float *mass;
  size_t scratch_cap;
} History;
static void discard(Slot *s) {
  free(s->key);
  free(s->raw);
  free(s->guide);
  free(s->echo);
  *s=(Slot){0};
}
static bool equal(const History *h,const Slot *slot,const float *packet) {
  return slot->key && !memcmp(slot->key,packet,BS_CAM_HISTORY_EXTRA*sizeof(float)) &&
         !memcmp(slot->key+(BS_CAM_HISTORY_EXTRA+1),packet+(BS_CAM_HISTORY_EXTRA+1),
                 sizeof(float)*(h->stride-(BS_CAM_HISTORY_EXTRA+1)));
}
// One set per frame in the reconstruction window. Keep other phases of
// this tick resident when space permits. A hash of a transform or a tap
// number is not an identity: only the complete raw packet is a hit.
// Each age has its own set, so reading the past can't evict the current
// plate while pt_project_row is still using it.
static Slot *lookup(History *h,const float *p,unsigned age,Slot *fallback,bool *hit) {
  *hit=false;
  if (age>=h->span) return fallback;
  unsigned frame=(unsigned)p[BS_CAM_SAMPLE_TICK],start=frame%h->span;
  unsigned choice=start;
  uint64_t oldest=UINT64_MAX;
  for (unsigned j=start;j<h->limit;j+=h->span) {
    Slot *s=&h->slots[j];
    if (equal(h,s,p)) {
      choice=j;
      *hit=true;
      break;
    }
    // Retire the old tick before allocating another slot for this one.
    // Keep looking in case a reverse seek has already cached this packet.
    uint64_t rank=!s->key ? 1 : s->key[BS_CAM_SAMPLE_TICK]!=p[BS_CAM_SAMPLE_TICK] ? 0 : h->used[j];
    if (rank<oldest) { oldest=rank; choice=j; }
  }
  h->used[choice]=++h->clock;
  return &h->slots[choice];
}
static const char *record(Scene *s,History *h,Exposure e,V4 *tmp,Slot *slot,bool *has_matte,bool *has_groups) {
  size_t n=(size_t)e.width*e.height;
  if (!slot->key) {
    slot->key=malloc(4ull*s->stride);
    slot->raw=malloc(n*sizeof(V4));
    slot->guide=malloc(n*sizeof(Guide));
    slot->echo=malloc(n*sizeof(Echo));
    if (!slot->key || !slot->raw || !slot->guide || !slot->echo) {
      discard(slot); return "cannot allocate Scene3D temporal slot";
    }
  }
  const float *p=e.world->c;
  slot->lens=pt_lens(p,.5f);
  e.lens=pt_lens(p,0);
  e.output=slot->raw; e.guide=slot->guide;
  Merge pin={.e=&e,.current=slot};
  bs_rows(e.height,pt_guide_row,&pin);
  if (!h->budget || h->scratch_cap<n) {
    uint32_t *nb=malloc(n*sizeof(uint32_t));
    if (!nb) { discard(slot); return "cannot allocate temporal budgets"; }
    free(h->budget); h->budget=nb;
    if (h->scratch_cap<n) {
      free(h->mass);
      h->mass=NULL;
      h->scratch_cap=n;
    }
  }
  uint32_t *budget=h->budget;
  for (unsigned y=0;y<e.height;y++)
    for (unsigned x=0;x<e.width;x++)
    budget[y*e.width+x]=pt_pixel_budget(&e,x,y);
  e.budget=budget;
  const char *err=pt_raw(s,&e);
  if (err) { discard(slot); return err; }
  if (has_matte) *has_matte=e.has_matte;
  if (has_groups) *has_groups=e.has_groups;
  // A tight spatial prefilter of this exposure only. Filtering the blend
  // instead can leak stale illumination into a newly uncovered pixel.
  pt_filter(&e,tmp);
  for (size_t j=0;j<n;j++) {
    V4 v=slot->raw[j];
    if (!finite3(v.xyz) || !isfinite(v.w)) { discard(slot); return "non-finite Scene3D history"; }
  }
  memcpy(slot->key,p,4ull*s->stride);
  return NULL;
}
const char *pt_temporal(Scene *s,Exposure *e,V4 *tmp) {
  if (!s->history) s->history=calloc(1,sizeof(History));
  History *h=s->history;
  if (!h) return "cannot allocate Scene3D timeline";
  const float *p=e->world->c;
  unsigned frame=p[BS_CAM_SAMPLE_TICK],count=p[BS_CAM_HISTORY_EXTRA];
  size_t n=(size_t)e->width*e->height;
  size_t bytes=4ull*s->stride+n*(sizeof(V4)+sizeof(Guide)+sizeof(Echo));
  const char *select=getenv("BLOODSHOT_TRACE");
  unsigned mode=!select || !strcmp(select,"auto") ? 0 : !strcmp(select,"cpu") ? 1 :
                !strcmp(select,"wgpu") ? 2 : 3;
  uint64_t me_ver=pt_mat_ext_version(s->mat_ext)^(pt_spheres_version(s->spheres)*0x9e3779b97f4a7c15ull)^(pt_mediums_version(s->mediums)*0xbf58476d1ce4e5b9ull);
  if (s->spheres) count=0;
  if (h->vertices!=s->bank.version || h->images!=s->maps->version || h->mat_ext!=me_ver || h->stride!=s->stride ||
      h->width!=e->width || h->height!=e->height || h->mode!=mode) {
    for (unsigned i=0;i<h->limit;i++)
      discard(&h->slots[i]);
    if (h->width!=e->width || h->height!=e->height) {
      free(h->budget);
      free(h->mass);
      h->budget=NULL;
      h->mass=NULL;
      h->scratch_cap=0;
    }
    h->mode=mode;
    h->stride=s->stride;
    h->width=e->width;
    h->height=e->height;
    h->vertices=s->bank.version; h->images=s->maps->version; h->mat_ext=me_ver;
    h->limit=lo(Capacity,CacheBytes/bytes);
    h->span=lo(Slots,h->limit);
    h->clock=1;
  }
  Slot now={0},prior={0};
  bool hit;
  Slot *source=lookup(h,p,0,&now,&hit);
  Merge m={.e=e,.current=source};
  const char *err=NULL;
  unsigned hits=0,reads=0;
  if (hit && !e->media && !e->matte && !e->groups) hits++;
  else if ((err=record(s,h,*e,tmp,source,&e->has_matte,&e->has_groups))) goto done;
  reads++;
  memcpy(e->output,source->raw,n*sizeof(V4));
  if (e->guide) memcpy(e->guide,source->guide,n*sizeof(Guide));
  if (!count) goto done;
  if (!h->mass || h->scratch_cap<n) {
    float *nm=malloc(n*sizeof(float));
    if (!nm) { err="cannot allocate Scene3D sample weights"; goto done; }
    free(h->mass); h->mass=nm;
    if (h->scratch_cap<n) {
      free(h->budget);
      h->budget=NULL;
      h->scratch_cap=n;
    }
  }
  m.mass=h->mass;
  for (size_t i=0;i<n;i++)
    m.mass[i]=1;
  for (unsigned age=1;age<=count;age++) {
    const float *past=p+age*h->stride;
    if (!bs_history_compatible(p,past,e->world->count,!!e->world->fire)) break;
    World w;
    err=pt_world(&w,s,past);
    if (err) { pt_release(&w); goto done; }
    Exposure old=*e; old.world=&w; old.media=NULL; old.matte=NULL; old.groups=NULL;
    m.past=&w;
    m.prior=lookup(h,past,age,&prior,&hit);
    if (hit) hits++;
    else err=record(s,h,old,tmp,m.prior,NULL,NULL);
    if (!err) bs_rows(e->height,pt_project_row,&m);
    pt_release(&w);
    if (err) goto done;
    reads++;
  }
  for (size_t i=0;i<n;i++) if (m.mass[i]>1) {
    e->output[i]/=m.mass[i];
    e->output[i].w/=m.mass[i];
  }
done:
  discard(&now); discard(&prior);
  if (!err && getenv("BLOODSHOT_GPU_INFO"))
    fprintf(stderr,"trace: temporal f%u %u prior, %u/%u hits, %zu B/slot, %u resident limit\n",
            frame,count,hits,reads,bytes,h->limit);
  return err;
}
