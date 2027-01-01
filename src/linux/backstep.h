// One optional reverse ring per player, keyed by generation-checked handle
// and exact presentation ordinal. Forward readers never evict it. Only
// retain converted frames: no AVFrame reference can stall a decoder pool,
// and the layout and padding costs are known even for an alpha movie.
enum { BackMax=32, BackBytes=256*1024*1024 };
typedef struct {
  uint8_t *pixels;
  uint64_t gen;
  unsigned plus_one;
  bool associated;
} Picture;
typedef struct {
  uint64_t owner;
  unsigned count, forward;
  size_t size;
  bool reverse;
  Picture slots[BackMax];
} Backstep;
static _Thread_local Backstep ring;
static _Thread_local bool allow_back;
static void back_reset(void) {
  for (unsigned i=0;i<ring.count;++i)
    av_free(ring.slots[i].pixels);
  ring=(Backstep){0};
}
void bloodshot_video_preview_cache(uint32_t enabled) {
  cancel_cursor();
  back_reset();
  allow_back=enabled!=0;
}
static Picture *storage(unsigned frame) {
  Picture *p=ring.slots+frame%ring.count;
  if (!p->pixels) p->pixels=av_malloc(ring.size);
  p->plus_one=0;
  p->gen=0;
  return p->pixels ? p : NULL;
}
static bool associated(const Movie *m) {
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(60, 11, 100)
  return m->decoder->codec_id==AV_CODEC_ID_PRORES &&
         m->frame->alpha_mode==AVALPHA_MODE_PREMULTIPLIED;
#else
  // AVFrame.alpha_mode was added in libavutil 60.11.100 (FFmpeg 8.1).
  (void)m;
  return false;
#endif
}
static const Picture *back_step(Movie *m,unsigned i) {
  if (!allow_back || m->seen<0 || !m->inter) return NULL;
  unsigned prev=m->seen;
  if ((i>prev ? i-prev : prev-i)>4) {
    if (ring.owner==m->id) back_reset();
    m->reversing=false;
    return NULL;
  }
  if (ring.owner!=m->id) {
    if (i>=prev) return NULL;
    size_t size=m->w*m->h*4+AV_INPUT_BUFFER_PADDING_SIZE;
    unsigned count=BackBytes/((size+4095)&~(size_t)4095);
    if (count<2) return NULL;
    back_reset();
    ring=(Backstep){.owner=m->id,.count=count<BackMax ? count : BackMax,.size=size};
  }
  if (i>prev) {
    // Only retire on sustained *new* forward motion. Traversing a cached
    // range in the opposite direction is normal in pointer scrubs.
    m->reversing=false;
    if (ring.slots[i%ring.count].plus_one!=i+1 && ++ring.forward>=6) {back_reset(); return NULL;}
  } else if (i<prev) {
    // Don't pay for a whole GOP's conversion on an isolated step back.
    ring.reverse=m->reversing;
    m->reversing=true;
    ring.forward=0;
  }
  if (prev!=i && m->last==(int64_t)prev) {
    Picture *p=storage(prev);
    if (p) {
      memcpy(p->pixels,m->pixels,m->w*m->h*4);
      p->gen=m->frame_gen;
      p->plus_one=prev+1;
      p->associated=associated(m);
    }
  }
  const Picture *p=ring.slots+i%ring.count;
  return p->plus_one==i+1 ? p : NULL;
}
static bool convert(Movie *m,uint8_t *pixels);
static void prefetch(Movie *m,unsigned target) {
  if (ring.owner!=m->id || !ring.reverse || !m->reversing) return;
  int64_t pts=m->frame->best_effort_timestamp;
  // Each frame already crossed the decoder on the way to our target.
  // Keep only exact matches; never infer a picture from a nominal fps.
  unsigned lo=target>ring.count-2 ? target-(ring.count-2) : 0,hi=target;
  if (pts<m->index[lo].pts || m->frame->width!=(int)m->w || m->frame->height!=(int)m->h) return;
  while (lo<hi) {
    unsigned j=(lo+hi)/2;
    if (m->index[j].pts<pts) lo=j+1;
    else hi=j;
  }
  if (lo==target || m->index[lo].pts!=pts || ring.slots[lo%ring.count].plus_one==lo+1) return;
  Picture *p=storage(lo);
  if (p && convert(m,p->pixels)) {
    p->gen=++m->next_gen;
    p->plus_one=lo+1;
    p->associated=associated(m);
  }
}
