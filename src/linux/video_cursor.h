// One optional cut per calling thread. No queue: a replacement hint can
// retry on the next frame if its predecessor is still unwinding. Only close
// waits. The worker has no Movie owner pointer; the only borrowed allocation
// is the validated stamp array, protected by close_cursor().
#ifdef _WIN32
#include <process.h>
#endif
typedef struct {
  uint64_t reader, timeline;
  unsigned ordinal;
  CursorSource source;
  Movie decoder;
  bool ready;
#ifdef _WIN32
  HANDLE thread;
#else
  pthread_t thread;
#endif
} CursorJob;
static _Thread_local CursorJob *pending_cursor;

static void prepare_cursor(CursorJob *job) {
  Movie *c = &job->decoder;
  CursorSource *source = &job->source;
  if (cursor_stopped(source)) {
    movie_close_fd(source->fd);
    avcodec_parameters_free(&source->parameters);
    return;
  }
  // open_decoder consumes the descriptor on every path. Restore normal
  // callbacks before either close or adoption: no AVIO pointer may escape
  // into the foreground referencing the job or its cancellation flag.
  bool ok = open_decoder(c, source->path, source);
  avcodec_parameters_free(&source->parameters);
  ok = ok && decode(c, job->ordinal, source);
  if (c->input) c->input->interrupt_callback = (AVIOInterruptCB){0};
  if (c->io) {
    c->io->opaque = (void *)(intptr_t)source->fd;
    c->io->read_packet = movie_read;
    c->io->seek = movie_seek;
  }
  job->ready = ok && !cursor_stopped(source) && !c->io->error &&
               !(c->frame->flags & AV_FRAME_FLAG_CORRUPT) && !c->frame->decode_error_flags;
  if (!job->ready) {
    close_decoder(c);
    *c = (Movie){0};
  }
}

#ifdef _WIN32
static unsigned __stdcall cursor_worker(void *opaque) {
  prepare_cursor(opaque);
  return 0;
}
static bool cursor_start(CursorJob *job) {
  job->thread = (HANDLE)_beginthreadex(NULL, 0, cursor_worker, job, 0, NULL);
  return job->thread != NULL;
}
static bool cursor_join(CursorJob *job, bool wait) {
  if (WaitForSingleObject(job->thread, wait ? INFINITE : 0) != WAIT_OBJECT_0)
    return false;
  CloseHandle(job->thread);
  return true;
}
#else
static void *cursor_worker(void *opaque) {
  prepare_cursor(opaque);
  return NULL;
}
static bool cursor_start(CursorJob *job) {
  return pthread_create(&job->thread, NULL, cursor_worker, job) == 0;
}
static bool cursor_join(CursorJob *job, bool wait) {
  return (wait ? pthread_join(job->thread, NULL) : pthread_tryjoin_np(job->thread, NULL)) == 0;
}
#endif

// Only the key and cancellation flag are shared while the worker runs.
// Join publishes all decoder fields, including ready, to this thread.
static void discard_cursor(bool wait) {
  CursorJob *job = pending_cursor;
  if (!job) return;
  atomic_store_explicit(&job->source.cancel, true, memory_order_relaxed);
  if (!cursor_join(job, wait)) return;
  if (job->ready) close_decoder(&job->decoder);
  free(job);
  pending_cursor = NULL;
}
static bool close_cursor(uint64_t reader) {
  if (!pending_cursor || pending_cursor->reader != reader) return true;
  discard_cursor(true);
  return !pending_cursor;
}
static inline void cancel_cursor(void) {
  discard_cursor(false);
}
static bool cursor_matches(const Movie *m, unsigned i, uint64_t timeline) {
  const CursorJob *job = pending_cursor;
  return job && m && job->reader == m->reader_id && job->ordinal == i &&
         job->timeline == timeline && !cursor_stopped(&job->source);
}

// Zero-based source ordinal, exact upcoming timeline frame. True means a
// matching hint is outstanding, not that it will finish before the cut.
static inline bool hint_cursor(const Movie *m, unsigned i, uint64_t timeline) {
  if (cursor_matches(m, i, timeline)) return true;
  cancel_cursor();
  if (pending_cursor || !m || !m->reader_id || !m->io || !m->inter ||
      i >= m->count || m->w * m->h > CursorPixels ||
      m->decoder->codec_id != AV_CODEC_ID_H264 || !cursor_tables_fit(m->input))
    return false;
  // Fragmented and trimmed streams may need a full demuxer scan.
  const AVStream *s = m->input->streams[m->stream];
  if (s->nb_frames != (int64_t)m->count ||
      avformat_index_get_entries_count(s) != (int)m->count)
    return false;
  CursorJob *job = calloc(1, sizeof(*job));
  if (!job) return false;
  job->reader = m->reader_id;
  job->timeline = timeline;
  job->ordinal = i;
  job->decoder.index = m->index;
  job->decoder.count = m->count;
  CursorSource *source = &job->source;
  source->stream = m->stream;
  source->w = m->w;
  source->h = m->h;
  source->orientation = m->orientation;
  source->threads = m->decoder->thread_count;
  source->count = m->count;
  source->time_base = s->time_base;
  source->file = m->file;
  memcpy(source->path, m->path, strlen(m->path) + 1);
  source->bytes_left = CursorBytes;
  atomic_init(&source->cancel, false);
  source->parameters = cursor_parameters(s->codecpar);
  source->fd = source->parameters ? movie_reopen(m->io) : -1;
  if (source->fd < 0 || !cursor_start(job)) {
    if (source->fd >= 0) movie_close_fd(source->fd);
    avcodec_parameters_free(&source->parameters);
    free(job);
    return false;
  }
  pending_cursor = job;
  return true;
}

// At the intended cut only, after a backstep miss and before decode().
// A late, changed or failed target falls through to normal decoding.
static inline bool adopt_cursor(Movie *m, unsigned i, uint64_t timeline) {
  if (!cursor_matches(m, i, timeline)) {
    cancel_cursor();
    return false;
  }
  CursorJob *job = pending_cursor;
  if (!cursor_join(job, false)) {
    atomic_store_explicit(&job->source.cancel, true, memory_order_relaxed);
    return false;
  }
  pending_cursor = NULL;
  Movie *c = &job->decoder;
  MovieFile now;
  if (!job->ready || c->last != i || c->io->error < 0 ||
      !movie_stat(job->source.fd, &now) || !movie_matches(&m->file, &now)) {
    if (job->ready) close_decoder(c);
    free(job);
    return false;
  }
  close_decoder(m);
  m->input = c->input;
  m->io = c->io;
  m->decoder = c->decoder;
  m->packet = c->packet;
  m->frame = c->frame;
  m->convert = c->convert;
  m->pixels = c->pixels;
  m->drain = c->drain;
  m->bad_trc = c->bad_trc;
  m->last = c->last;
  m->frame_gen = ++m->next_gen;
  free(job);
  return true;
}
