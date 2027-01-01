// Private AVIO for video.c. A second open file description has its own
// offset; dup / DuplicateHandle would let speculative seeks move playback.
// Reopen the pinned object even if its original pathname has been replaced.
typedef struct {
  uint64_t size, device, inode;
  int64_t seconds, nanos;
} MovieFile;

#ifdef _WIN32
static int movie_open_fd(const char *path) { return bs_media_open_read(path); }
static void movie_close_fd(int fd) { bs_media_close(fd); }

static int movie_reopen(const AVIOContext *io) {
  HANDLE original = (HANDLE)_get_osfhandle((int)(intptr_t)io->opaque);
  HANDLE h = ReOpenFile(original, GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        FILE_FLAG_SEQUENTIAL_SCAN);
  if (h == INVALID_HANDLE_VALUE) return -1;
  int fd = _open_osfhandle((intptr_t)h, _O_RDONLY | _O_BINARY);
  if (fd < 0) CloseHandle(h);
  return fd;
}

static bool movie_stat(int fd, MovieFile *file) {
  BY_HANDLE_FILE_INFORMATION info;
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (!GetFileInformationByHandle(h, &info)) return false;
  file->device = info.dwVolumeSerialNumber;
  file->inode = ((uint64_t)info.nFileIndexHigh << 32) | info.nFileIndexLow;
  file->size = ((uint64_t)info.nFileSizeHigh << 32) | info.nFileSizeLow;
  uint64_t ticks = ((uint64_t)info.ftLastWriteTime.dwHighDateTime << 32) |
                   info.ftLastWriteTime.dwLowDateTime;
  file->seconds = ticks / 10000000;
  file->nanos = (ticks % 10000000) * 100;
  return file->size && file->size <= INT64_MAX;
}
#else
static int movie_open_fd(const char *path) {
  return open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY);
}
static void movie_close_fd(int fd) { close(fd); }

static int movie_reopen(const AVIOContext *io) {
  char name[48];
  snprintf(name, sizeof(name), "/proc/self/fd/%d", (int)(intptr_t)io->opaque);
  return movie_open_fd(name);
}

static bool movie_stat(int fd, MovieFile *file) {
  struct stat st;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) return false;
  *file = (MovieFile){st.st_size, st.st_dev, st.st_ino,
                      st.st_mtim.tv_sec, st.st_mtim.tv_nsec};
  return true;
}
#endif

static bool movie_matches(const MovieFile *original, const MovieFile *now) {
  return original->device == now->device && original->inode == now->inode &&
         original->size == now->size && original->seconds == now->seconds &&
         original->nanos == now->nanos;
}

static int movie_read(void *opaque, uint8_t *dst, int size) {
  int fd = (int)(intptr_t)opaque;
#ifdef _WIN32
  int n = _read(fd, dst, size);
#else
  ssize_t n;
  do {
    n = read(fd, dst, (size_t)size);
  } while (n < 0 && errno == EINTR);
#endif
  return n > 0 ? (int)n : n == 0 ? AVERROR_EOF : AVERROR(errno);
}

static int64_t movie_seek(void *opaque, int64_t offset, int whence) {
  int fd = (int)(intptr_t)opaque;
  whence &= ~AVSEEK_FORCE;
#ifdef _WIN32
  int64_t result = whence == AVSEEK_SIZE ? _filelengthi64(fd) : _lseeki64(fd, offset, whence);
#else
  struct stat st;
  int64_t result = whence == AVSEEK_SIZE ? (fstat(fd, &st) ? -1 : st.st_size)
                                         : lseek(fd, offset, whence);
#endif
  return result < 0 ? AVERROR(errno) : result;
}

// Bound the MOV sample tables before a second demuxer is allowed to open.
// The byte allowance includes MOV headers and seek reads.
enum {
  CursorStreams = 16,
  CursorSamples = 1 << 18,
  CursorParameterBytes = 1 << 16,
  CursorBytes = 64 * 1024 * 1024,
  CursorPackets = 256,
  CursorPixels = 4096 * 2304,
  CursorWork = 512 * 1024 * 1024
};
typedef struct {
  int fd, stream;
  unsigned w, h, orientation, threads;
  uint64_t count;
  AVRational time_base;
  AVCodecParameters *parameters;
  MovieFile file;
  char path[BS_VIDEO_PATH_MAX];
  atomic_bool cancel;
  unsigned bytes_left;
} CursorSource;

static bool cursor_stopped(const CursorSource *source) {
  return source && atomic_load_explicit(&source->cancel, memory_order_relaxed);
}

static int cursor_interrupt(void *opaque) {
  return cursor_stopped(opaque);
}

// nb_frames includes raw samples removed by edit lists; the seek index
// can instead be larger after edits. Unknown counts are ineligible.
static bool cursor_tables_fit(const AVFormatContext *input) {
  if (!input->nb_streams || input->nb_streams > CursorStreams) return false;
  int64_t left = CursorSamples;
  for (unsigned i = 0; i < input->nb_streams; ++i) {
    const AVStream *stream = input->streams[i];
    int entries = avformat_index_get_entries_count(stream);
    if (stream->nb_frames <= 0 || entries <= 0) return false;
    left -= stream->nb_frames > entries ? stream->nb_frames : entries;
    if (left < 0) return false;
  }
  return true;
}

// Only avc1 with out-of-band decoder configuration. Bound the foreground
// copy as well as the worker: side data can contain large opaque blobs.
static AVCodecParameters *cursor_parameters(const AVCodecParameters *p) {
  if (p->codec_id != AV_CODEC_ID_H264 || p->codec_tag != MKTAG('a','v','c','1') ||
      p->extradata_size < 7 ||
      p->extradata_size > CursorParameterBytes || !p->extradata || p->extradata[0] != 1 ||
      p->nb_coded_side_data < 0 || p->nb_coded_side_data > 32)
    return NULL;
  size_t left = CursorParameterBytes - p->extradata_size;
  for (int i = 0; i < p->nb_coded_side_data; ++i) {
    if (p->coded_side_data[i].size > left) return NULL;
    left -= p->coded_side_data[i].size;
  }
  AVCodecParameters *copy = avcodec_parameters_alloc();
  if (copy && avcodec_parameters_copy(copy, p) < 0) avcodec_parameters_free(&copy);
  return copy;
}

static int cursor_read(void *opaque, uint8_t *dst, int size) {
  CursorSource *source = opaque;
  if (cursor_stopped(source) || (unsigned)size > source->bytes_left)
    return AVERROR_EXIT;
  int n = movie_read((void *)(intptr_t)source->fd, dst, size);
  if (n > 0) source->bytes_left -= (unsigned)n;
  return n;
}

static int64_t cursor_seek(void *opaque, int64_t offset, int whence) {
  CursorSource *source = opaque;
  if (cursor_stopped(source)) return AVERROR_EXIT;
  return movie_seek((void *)(intptr_t)source->fd, offset, whence);
}
