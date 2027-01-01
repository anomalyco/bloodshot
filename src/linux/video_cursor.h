// Private, synchronous, zero-based ordinal API for video.c. The owner must
// stay live. Its one speculative decoder borrows only the immutable stamps;
// it never enters the slot table, reverse ring or upload cache.
static inline bool prepare_cursor(Movie *m, unsigned i) {
  if (!m->id || !m->io || !m->inter || i >= m->count ||
      m->decoder->codec_id != AV_CODEC_ID_H264)
    return false;
  // Restrict reuse to complete, one-sample-per-visible-picture MOV indexes.
  // Fragmented and trimmed streams can require the foreground packet scan
  // to finish populating the demuxer's own seek table.
  const AVStream *s = m->input->streams[m->stream];
  if (s->nb_frames != (int64_t)m->count ||
      avformat_index_get_entries_count(s) != (int)m->count)
    return false;
  discard_cursor(m);
  Movie *c = calloc(1, sizeof(*c));
  if (!c) return false;
  m->warm = c;
  c->index = m->index;
  c->count = m->count;
  if (!open_decoder(c, m->path, m) || !decode(c, i, true) ||
      (c->frame->flags & AV_FRAME_FLAG_CORRUPT) || c->frame->decode_error_flags) {
    discard_cursor(m);
    return false;
  }
  return true;
}

// Call on a backstep miss immediately before decode(). On a miss the
// existing decoder remains usable. On a hit decode() sees last == i and
// subsequent frames continue with the warmed packet queue and drain state.
static inline bool adopt_cursor(Movie *m, unsigned i) {
  Movie *c = m->warm;
  if (!c || c->last != i) return false;
  MovieFile now;
  if (c->io->error < 0 || !movie_stat((int)(intptr_t)c->io->opaque, &now) ||
      !movie_matches(&m->file, &now)) {
    discard_cursor(m);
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
  // Preserve the reader, display history and generation sequence. Neither
  // the last RGBA upload nor a reverse-ring picture can alias these pixels.
  m->frame_gen = ++m->next_gen;
  m->warm = NULL;
  free(c);
  return true;
}
