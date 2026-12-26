// Windows handle table, error mapping, and pinned-directory filesystem helpers
// for src/win/project_os.c. Mirrors src/project_posix.h contracts and BS_PERR_*
// codes. Every helper is static inline; include only from src/win/project_os.c.
#ifndef BLOODSHOT_WIN_PROJECT_FS_H
#define BLOODSHOT_WIN_PROJECT_FS_H

#if !defined(_WIN32)
#error "src/win/project_fs.h is Windows-only"
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include "media_shared.h"
#include <limits.h>

#ifndef IO_REPARSE_TAG_AF_UNIX
#define IO_REPARSE_TAG_AF_UNIX (0x80000023L)
#endif

// Portable negative error codes shared with src/project/doc/os_bridge.blood.
enum {
  BS_PERR_NOENT = -1001,
  BS_PERR_EXIST = -1002,
  BS_PERR_LOOP = -1003,
  BS_PERR_NOTDIR = -1004,
  BS_PERR_ISDIR = -1005,
  BS_PERR_ACCES = -1006,
  BS_PERR_NOTEMPTY = -1007,
  BS_PERR_NOSYS = -1008,
  BS_PERR_INVAL = -1009,
  BS_PERR_CONNREFUSED = -1010,
  BS_PERR_PIPE = -1011,
  BS_PERR_AGAIN = -1012,
};

enum {
  BS_PROJ_SLOT_BITS = 12,
  BS_PROJ_MAX_SLOTS = 1 << BS_PROJ_SLOT_BITS,
  BS_PROJ_SLOT_MASK = BS_PROJ_MAX_SLOTS - 1,
  BS_PROJ_GEN_MASK = 0x3FFFF,
  BS_PROJ_PATH_CAP = 32768,
};

static inline int32_t bs_proj_winerr(DWORD e) {
  switch (e) {
    case ERROR_FILE_NOT_FOUND: case ERROR_PATH_NOT_FOUND: case ERROR_INVALID_DRIVE:
    case ERROR_BAD_NETPATH: case ERROR_BAD_NET_NAME: case ERROR_MOD_NOT_FOUND:
      return BS_PERR_NOENT;
    case ERROR_FILE_EXISTS: case ERROR_ALREADY_EXISTS:
      return BS_PERR_EXIST;
    case ERROR_CANT_RESOLVE_FILENAME: case ERROR_REPARSE_TAG_INVALID:
      return BS_PERR_LOOP;
    case ERROR_DIRECTORY: case ERROR_DIRECTORY_NOT_SUPPORTED:
      return BS_PERR_NOTDIR;
    case ERROR_ACCESS_DENIED: case ERROR_SHARING_VIOLATION: case ERROR_LOCK_VIOLATION:
    case ERROR_PRIVILEGE_NOT_HELD: case ERROR_WRITE_PROTECT:
      return BS_PERR_ACCES;
    case ERROR_DIR_NOT_EMPTY:
      return BS_PERR_NOTEMPTY;
    case ERROR_NOT_SUPPORTED: case ERROR_CALL_NOT_IMPLEMENTED: case ERROR_INVALID_FUNCTION:
      return BS_PERR_NOSYS;
    case ERROR_INVALID_PARAMETER: case ERROR_INVALID_NAME: case ERROR_BAD_PATHNAME:
    case ERROR_FILENAME_EXCED_RANGE: case ERROR_NO_UNICODE_TRANSLATION:
    case ERROR_NEGATIVE_SEEK: case ERROR_BAD_EXE_FORMAT: case ERROR_INVALID_HANDLE:
      return BS_PERR_INVAL;
    case ERROR_CONNECTION_REFUSED:
      return BS_PERR_CONNREFUSED;
    case ERROR_BROKEN_PIPE: case ERROR_NO_DATA: case ERROR_PIPE_NOT_CONNECTED:
      return BS_PERR_PIPE;
    case ERROR_PIPE_BUSY: case ERROR_RETRY:
      return BS_PERR_AGAIN;
    case ERROR_NOT_SAME_DEVICE:
      return (int32_t)(-2000 - EXDEV);
    default:
      return e <= 0x3FFFFFFFu ? (int32_t)(-2000 - (int32_t)e) : -2000;
  }
}

static inline uint64_t bs_proj_now_ms(void) { return (uint64_t)GetTickCount64(); }

static inline uint64_t bs_proj_deadline(uint64_t timeout_ms) {
  uint64_t now = bs_proj_now_ms();
  return now > UINT64_MAX - timeout_ms ? UINT64_MAX : now + timeout_ms;
}

static inline DWORD bs_proj_wait_left(int32_t timeout_ms, uint64_t deadline) {
  if (timeout_ms < 0) return INFINITE;
  uint64_t now = bs_proj_now_ms();
  if (now >= deadline) return 0u;
  uint64_t left = deadline - now;
  return left > 0x7FFFFFFFu ? 0x7FFFFFFFu : (DWORD)left;
}

static inline void bs_proj_close_handle(HANDLE h) {
  if (h && h != INVALID_HANDLE_VALUE) (void)CloseHandle(h);
}

static inline void bs_proj_close_all(const HANDLE *hs, size_t n) {
  for (size_t i = 0; i < n; i++) bs_proj_close_handle(hs[i]);
}

static inline void bs_proj_free_all(void *const *ptrs, size_t n) {
  for (size_t i = 0; i < n; i++) free(ptrs[i]);
}

// Thread-safe, generation-tagged, refcounted opaque handle table.
// Never truncates a 64-bit HANDLE or SOCKET into int32_t.
typedef enum {
  BS_OBJ_DIR = 1,
  BS_OBJ_FILE = 2,
  BS_OBJ_PIPE = 3,
  BS_OBJ_SOCK = 4,
  BS_OBJ_PROC = 5,
} BsProjKind;

typedef struct {
  volatile LONG refs;
  volatile LONG closed;
  int32_t id;
  BsProjKind kind;
  HANDLE rh;    // dir, readable file, or pipe read end
  HANDLE wh;    // writable file, or pipe write end (may equal rh for duplex)
  SOCKET sock;      // AF_UNIX socket (INVALID_SOCKET otherwise)
  HANDLE close_ev;  // manual-reset wakeup signaled by fd_close (BS_OBJ_SOCK)
  HANDLE proc;      // child process handle (BS_OBJ_PROC)
  HANDLE job;   // optional kill-on-close job object (BS_OBJ_PROC)
  SRWLOCK dir_lock;
} BsProjObj;

typedef struct {
  SRWLOCK lock;
  BsProjObj *slots[BS_PROJ_MAX_SLOTS];
  uint32_t gen[BS_PROJ_MAX_SLOTS];
  uint32_t cursor;
} BsProjTable;

static inline BsProjTable *bs_proj_table(void) {
  static BsProjTable tbl = {SRWLOCK_INIT, {0}, {0}, 0};
  return &tbl;
}

static inline BsProjObj *bs_proj_obj_new(BsProjKind kind) {
  BsProjObj *o = (BsProjObj *)calloc(1, sizeof *o);
  if (!o) return NULL;
  o->refs = 1;
  o->kind = kind;
  o->sock = INVALID_SOCKET;
  InitializeSRWLock(&o->dir_lock);
  return o;
}

static inline void bs_proj_release(BsProjObj *o) {
  if (!o || InterlockedDecrement(&o->refs) != 0) return;
  bs_proj_close_handle(o->rh);
  if (o->wh != o->rh) bs_proj_close_handle(o->wh);
  if (o->sock != INVALID_SOCKET) (void)closesocket(o->sock);
  bs_proj_close_handle(o->close_ev);
  bs_proj_close_handle(o->proc);
  bs_proj_close_handle(o->job);
  free(o);
}

// Inserts o (taking ownership of its initial ref on success). Returns id >= 4096 or < 0.
static inline int32_t bs_proj_insert(BsProjObj *o) {
  if (!o) return BS_PERR_INVAL;
  BsProjTable *t = bs_proj_table();
  AcquireSRWLockExclusive(&t->lock);
  for (uint32_t step = 0; step < BS_PROJ_MAX_SLOTS; step++) {
    uint32_t idx = (t->cursor + step) & (uint32_t)BS_PROJ_SLOT_MASK;
    if (t->slots[idx]) continue;
    uint32_t g = (t->gen[idx] + 1u) & (uint32_t)BS_PROJ_GEN_MASK;
    if (g == 0u) g = 1u;
    t->gen[idx] = g;
    o->id = (int32_t)((g << BS_PROJ_SLOT_BITS) | idx);
    t->slots[idx] = o;
    t->cursor = (idx + 1u) & (uint32_t)BS_PROJ_SLOT_MASK;
    int32_t id = o->id;
    ReleaseSRWLockExclusive(&t->lock);
    return id;
  }
  ReleaseSRWLockExclusive(&t->lock);
  return bs_proj_winerr(ERROR_TOO_MANY_OPEN_FILES);
}

static inline BsProjObj *bs_proj_acquire(int32_t id) {
  if (id <= 0) return NULL;
  BsProjTable *t = bs_proj_table();
  AcquireSRWLockShared(&t->lock);
  BsProjObj *o = t->slots[(uint32_t)id & (uint32_t)BS_PROJ_SLOT_MASK];
  if (o && o->id == id) InterlockedIncrement(&o->refs);
  else o = NULL;
  ReleaseSRWLockShared(&t->lock);
  return o;
}

// Removes and returns the table's ref for id, keeping BS_OBJ_PROC distinct from fds.
static inline BsProjObj *bs_proj_take(int32_t id, bool want_proc) {
  if (id <= 0) return NULL;
  uint32_t idx = (uint32_t)id & (uint32_t)BS_PROJ_SLOT_MASK;
  BsProjTable *t = bs_proj_table();
  AcquireSRWLockExclusive(&t->lock);
  BsProjObj *o = t->slots[idx];
  if (o && o->id == id && ((o->kind == BS_OBJ_PROC) == want_proc)) {
    t->slots[idx] = NULL;
    InterlockedExchange(&o->closed, 1);
  } else {
    o = NULL;
  }
  ReleaseSRWLockExclusive(&t->lock);
  return o;
}

static inline bool bs_proj_is_closed(BsProjObj *o) {
  return InterlockedCompareExchange(&o->closed, 0, 0) != 0;
}

static inline int32_t bs_proj_fd_close(int32_t fd) {
  if (fd < 0) return 0;
  BsProjObj *o = bs_proj_take(fd, false);
  if (!o) return BS_PERR_INVAL;
  if (InterlockedCompareExchange(&o->refs, 0, 0) > 1) {
    if (o->kind == BS_OBJ_PIPE) {
      if (o->rh && o->rh != INVALID_HANDLE_VALUE) (void)CancelIoEx(o->rh, NULL);
      if (o->wh && o->wh != INVALID_HANDLE_VALUE && o->wh != o->rh) (void)CancelIoEx(o->wh, NULL);
    } else if (o->kind == BS_OBJ_SOCK) {
      if (o->close_ev) (void)SetEvent(o->close_ev);
      if (o->sock != INVALID_SOCKET) (void)shutdown(o->sock, SD_BOTH);
    }
  }
  bs_proj_release(o);
  return 0;
}

// UTF-8 <-> UTF-16 and pinned-directory path resolution.
static inline wchar_t *bs_proj_utf8_to_wide_n(const uint8_t *p, uint64_t n, int32_t *err_out) {
  if (n > (1uLL << 20) || (n > 0 && (!p || memchr(p, 0, (size_t)n) != NULL))) {
    *err_out = BS_PERR_INVAL;
    return NULL;
  }
  if (n == 0) {
    wchar_t *empty = (wchar_t *)calloc(1, sizeof(wchar_t));
    if (!empty) *err_out = bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY);
    return empty;
  }
  int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, NULL, 0);
  if (need <= 0) { *err_out = BS_PERR_INVAL; return NULL; }
  wchar_t *w = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
  if (!w) { *err_out = bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); return NULL; }
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, w, need) != need) {
    free(w);
    *err_out = BS_PERR_INVAL;
    return NULL;
  }
  w[need] = L'\0';
  return w;
}

// Resolves an unpinned UTF-8 path, adding \\?\ (or \\?\UNC\) at >= 240 code units
// to stay below CreateDirectoryW's 248-character unprefixed limit.
static inline wchar_t *bs_proj_abs_wide(const uint8_t *p, uint64_t n, int32_t *err_out) {
  if (n == 0) { *err_out = BS_PERR_NOENT; return NULL; }
  wchar_t *raw = bs_proj_utf8_to_wide_n(p, n, err_out);
  if (!raw || !wcsncmp(raw, L"\\\\?\\", 4) || !wcsncmp(raw, L"\\\\.\\", 4)) return raw;
  DWORD need = GetFullPathNameW(raw, 0, NULL, NULL);
  if (!need || need >= BS_PROJ_PATH_CAP) {
    DWORD e = need ? ERROR_FILENAME_EXCED_RANGE : GetLastError();
    free(raw);
    *err_out = bs_proj_winerr(e ? e : ERROR_FILENAME_EXCED_RANGE);
    return NULL;
  }
  wchar_t *full = (wchar_t *)malloc(((size_t)need + 10u) * sizeof(wchar_t));
  if (!full) { free(raw); *err_out = bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); return NULL; }
  DWORD got = GetFullPathNameW(raw, need, full, NULL);
  free(raw);
  if (!got || got >= need) {
    DWORD e = got ? ERROR_FILENAME_EXCED_RANGE : GetLastError();
    free(full);
    *err_out = bs_proj_winerr(e ? e : ERROR_INVALID_NAME);
    return NULL;
  }
  if (got >= 240u && wcsncmp(full, L"\\\\?\\", 4) && wcsncmp(full, L"\\\\.\\", 4)) {
    if (full[0] == L'\\' && full[1] == L'\\') {
      memmove(full + 8, full + 2, ((size_t)got - 1u) * sizeof(wchar_t));
      memcpy(full, L"\\\\?\\UNC\\", 8 * sizeof(wchar_t));
    } else if (full[1] == L':') {
      memmove(full + 4, full, ((size_t)got + 1u) * sizeof(wchar_t));
      memcpy(full, L"\\\\?\\", 4 * sizeof(wchar_t));
    }
  }
  return full;
}

static inline wchar_t *bs_proj_handle_path(HANDLE h, int32_t *err_out) {
  DWORD need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
  if (!need || need >= BS_PROJ_PATH_CAP) {
    DWORD e = need ? ERROR_FILENAME_EXCED_RANGE : GetLastError();
    *err_out = bs_proj_winerr(e ? e : ERROR_FILENAME_EXCED_RANGE);
    return NULL;
  }
  wchar_t *buf = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
  if (!buf) { *err_out = bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); return NULL; }
  DWORD got = GetFinalPathNameByHandleW(h, buf, need + 1u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
  if (!got || got > need) {
    DWORD e = got ? ERROR_FILENAME_EXCED_RANGE : GetLastError();
    free(buf);
    *err_out = bs_proj_winerr(e ? e : ERROR_INVALID_NAME);
    return NULL;
  }
  buf[got] = L'\0';
  return buf;
}

static inline bool bs_proj_is_sep(wchar_t c) { return c == L'/' || c == L'\\'; }

static inline wchar_t *bs_proj_append_comp(wchar_t *base, size_t *len_io, size_t *cap_io,
                                           const wchar_t *comp, size_t clen) {
  size_t len = *len_io;
  bool sep = len > 0 && base[len - 1u] != L'\\';
  size_t need = len + (sep ? 1u : 0u) + clen + 1u;
  if (need > BS_PROJ_PATH_CAP) return NULL;
  if (need > *cap_io) {
    size_t ncap = *cap_io * 2u < need ? need : *cap_io * 2u;
    wchar_t *nb = (wchar_t *)realloc(base, ncap * sizeof(wchar_t));
    if (!nb) return NULL;
    base = nb;
    *cap_io = ncap;
  }
  if (sep) base[len++] = L'\\';
  memcpy(base + len, comp, clen * sizeof(wchar_t));
  base[len + clen] = L'\0';
  *len_io = len + clen;
  return base;
}

typedef struct {
  wchar_t *path;
  BsProjObj *dir;
  HANDLE hold;
} BsProjResolved;

static inline void bs_proj_resolved_free(BsProjResolved *r) {
  free(r->path);
  bs_proj_close_handle(r->hold);
  bs_proj_release(r->dir);
  r->path = NULL;
  r->hold = NULL;
  r->dir = NULL;
}

// Resolves (dir_fd, name[0..n)). When dir_fd >= 0, rejects absolute paths, ':',
// and '..', and walks every intermediate segment with FILE_FLAG_OPEN_REPARSE_POINT
// (refusing symlinks/junctions with BS_PERR_LOOP and non-dirs with BS_PERR_NOTDIR).
static inline int32_t bs_proj_resolve(int32_t dir_fd, const uint8_t *name, uint64_t n,
                                      bool allow_self, bool allow_trailing, BsProjResolved *out) {
  *out = (BsProjResolved){0};
  if (n == 0) return BS_PERR_NOENT;
  int32_t err = BS_PERR_INVAL;
  if (dir_fd < 0) {
    out->path = bs_proj_abs_wide(name, n, &err);
    return out->path ? 0 : err;
  }
  BsProjObj *dir = bs_proj_acquire(dir_fd);
  if (!dir) return BS_PERR_INVAL;
  if (dir->kind != BS_OBJ_DIR) {
    int32_t rc = dir->kind == BS_OBJ_PROC ? BS_PERR_INVAL : BS_PERR_NOTDIR;
    bs_proj_release(dir);
    return rc;
  }
  wchar_t *rel = bs_proj_utf8_to_wide_n(name, n, &err);
  wchar_t *cur = NULL;
  HANDLE hold = NULL;
  if (!rel) goto fail;
  size_t rlen = wcslen(rel);
  if (rlen == 0 || bs_proj_is_sep(rel[0]) || wcschr(rel, L':') != NULL) {
    err = BS_PERR_INVAL;
    goto fail;
  }
  if (bs_proj_is_sep(rel[rlen - 1u]) && !allow_trailing) { err = BS_PERR_ISDIR; goto fail; }
  size_t segs = 0;
  for (size_t i = 0; i < rlen;) {
    while (i < rlen && bs_proj_is_sep(rel[i])) i++;
    size_t s = i;
    while (i < rlen && !bs_proj_is_sep(rel[i])) i++;
    size_t sl = i - s;
    if (sl == 2u && rel[s] == L'.' && rel[s + 1u] == L'.') { err = BS_PERR_INVAL; goto fail; }
    if (sl > 0 && !(sl == 1u && rel[s] == L'.')) segs++;
  }
  if (segs == 0 && !allow_self) { err = BS_PERR_INVAL; goto fail; }
  cur = bs_proj_handle_path(dir->rh, &err);
  if (!cur) goto fail;
  size_t clen = wcslen(cur), ccap = clen + 1u, seen = 0;
  for (size_t i = 0; i < rlen && seen < segs;) {
    while (i < rlen && bs_proj_is_sep(rel[i])) i++;
    size_t s = i;
    while (i < rlen && !bs_proj_is_sep(rel[i])) i++;
    size_t sl = i - s;
    if (sl == 0 || (sl == 1u && rel[s] == L'.')) continue;
    wchar_t *next = bs_proj_append_comp(cur, &clen, &ccap, rel + s, sl);
    if (!next) { err = BS_PERR_INVAL; goto fail; }
    cur = next;
    if (++seen == segs) break;
    HANDLE step = CreateFileW(cur, FILE_READ_ATTRIBUTES | FILE_TRAVERSE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                              OPEN_EXISTING,
                              FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (step == INVALID_HANDLE_VALUE) { err = bs_proj_winerr(GetLastError()); goto fail; }
    FILE_ATTRIBUTE_TAG_INFO tag;
    if (!GetFileInformationByHandleEx(step, FileAttributeTagInfo, &tag, sizeof tag)) {
      err = bs_proj_winerr(GetLastError());
      CloseHandle(step);
      goto fail;
    }
    if (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
      CloseHandle(step); err = BS_PERR_LOOP; goto fail;
    }
    if (!(tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
      CloseHandle(step); err = BS_PERR_NOTDIR; goto fail;
    }
    bs_proj_close_handle(hold);
    hold = step;
  }
  free(rel);
  *out = (BsProjResolved){cur, dir, hold};
  return 0;
fail:
  bs_proj_close_handle(hold);
  free(cur);
  free(rel);
  bs_proj_release(dir);
  return err;
}

static inline int32_t bs_proj_fill_stat_handle(HANDLE h, int64_t *out) {
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(h, &info)) return bs_proj_winerr(GetLastError());
  BsMediaStat st;
  bs_media_stat_from_info(h, &info, &st);
  DWORD a = info.dwFileAttributes;
  int64_t kind = 0, mode = 0;
  if (a & FILE_ATTRIBUTE_REPARSE_POINT) {
    FILE_ATTRIBUTE_TAG_INFO tag;
    bool is_sock = GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof tag) &&
                   tag.ReparseTag == (DWORD)IO_REPARSE_TAG_AF_UNIX;
    kind = is_sock ? 0 : 3;
    mode = is_sock ? 0140600 : 0120777;
  } else if (a & FILE_ATTRIBUTE_DIRECTORY) {
    kind = 2;
    mode = 0040000 | ((a & FILE_ATTRIBUTE_READONLY) ? 0555 : 0755);
  } else if (GetFileType(h) == FILE_TYPE_DISK) {
    kind = 1;
    mode = 0100000 | ((a & FILE_ATTRIBUTE_READONLY) ? 0444 : 0644);
  }
  out[0] = kind;
  out[1] = (int64_t)info.dwVolumeSerialNumber;
  out[2] = (int64_t)(((uint64_t)info.nFileIndexHigh << 32) | info.nFileIndexLow);
  out[3] = (int64_t)st.size;
  out[4] = st.mtime_sec * 1000000000LL + st.mtime_nsec;
  out[5] = st.ctime_sec * 1000000000LL + st.ctime_nsec;
  out[6] = (int64_t)info.nNumberOfLinks;
  out[7] = mode;
  return 0;
}

static inline int32_t bs_proj_denied_kind(const wchar_t *w, bool want_dir) {
  DWORD a = GetFileAttributesW(w);
  if (a == INVALID_FILE_ATTRIBUTES) return BS_PERR_ACCES;
  if (a & FILE_ATTRIBUTE_REPARSE_POINT) return BS_PERR_LOOP;
  if (want_dir && !(a & FILE_ATTRIBUTE_DIRECTORY)) return BS_PERR_NOTDIR;
  if (!want_dir && (a & FILE_ATTRIBUTE_DIRECTORY)) return BS_PERR_ISDIR;
  return BS_PERR_ACCES;
}

static inline int64_t bs_proj_nlink(const uint8_t *path, uint64_t n) {
  int32_t err = BS_PERR_INVAL;
  wchar_t *w = bs_proj_abs_wide(path, n, &err);
  if (!w) return err;
  HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                         OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                         NULL);
  DWORD e = GetLastError();
  free(w);
  if (h == INVALID_HANDLE_VALUE) return bs_proj_winerr(e);
  BY_HANDLE_FILE_INFORMATION info;
  BOOL ok = GetFileInformationByHandle(h, &info);
  e = GetLastError();
  CloseHandle(h);
  return ok ? (int64_t)info.nNumberOfLinks : (int64_t)bs_proj_winerr(e);
}

static inline int64_t bs_proj_dir_open(int32_t parent_fd, const uint8_t *path, uint64_t n) {
  BsProjResolved r;
  int32_t rc = bs_proj_resolve(parent_fd, path, n, true, true, &r);
  if (rc != 0) return rc;
  HANDLE h = CreateFileW(r.path,
                         FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | READ_CONTROL | SYNCHRONIZE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                         OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                         NULL);
  if (h == INVALID_HANDLE_VALUE) {
    DWORD e = GetLastError();
    rc = e == ERROR_ACCESS_DENIED ? bs_proj_denied_kind(r.path, true) : bs_proj_winerr(e);
  }
  bs_proj_resolved_free(&r);
  if (h == INVALID_HANDLE_VALUE) return rc;
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(h, &info)) {
    rc = bs_proj_winerr(GetLastError()); CloseHandle(h); return rc;
  }
  if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { CloseHandle(h); return BS_PERR_LOOP; }
  if (!(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || GetFileType(h) != FILE_TYPE_DISK) {
    CloseHandle(h); return BS_PERR_NOTDIR;
  }
  BsProjObj *o = bs_proj_obj_new(BS_OBJ_DIR);
  if (!o) { CloseHandle(h); return bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); }
  o->rh = h;
  int32_t id = bs_proj_insert(o);
  if (id < 0) bs_proj_release(o);
  return id;
}

static inline int32_t bs_proj_dir_stat(int32_t dir_fd, const uint8_t *name, uint64_t n,
                                       int64_t *out, uint64_t out_n) {
  if (!out || out_n < 8u) return BS_PERR_INVAL;
  if (n == 0) {
    if (dir_fd < 0) return BS_PERR_INVAL;
    BsProjObj *o = bs_proj_acquire(dir_fd);
    if (!o) return BS_PERR_INVAL;
    HANDLE h = (o->kind == BS_OBJ_DIR || o->kind == BS_OBJ_FILE) ? (o->rh ? o->rh : o->wh) : NULL;
    int32_t rc = h ? bs_proj_fill_stat_handle(h, out) : BS_PERR_INVAL;
    bs_proj_release(o);
    return rc;
  }
  BsProjResolved r;
  int32_t rc = bs_proj_resolve(dir_fd, name, n, true, true, &r);
  if (rc != 0) return rc;
  HANDLE h = CreateFileW(r.path, FILE_READ_ATTRIBUTES,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                         OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                         NULL);
  DWORD e = GetLastError();
  bs_proj_resolved_free(&r);
  if (h == INVALID_HANDLE_VALUE) return bs_proj_winerr(e);
  rc = bs_proj_fill_stat_handle(h, out);
  CloseHandle(h);
  return rc;
}

static inline int32_t bs_proj_dir_mkdir(int32_t dir_fd, const uint8_t *name, uint64_t n,
                                        uint32_t mode) {
  BsProjResolved r;
  int32_t rc = bs_proj_resolve(dir_fd, name, n, false, true, &r);
  if (rc != 0) return rc;
  bool ok = (mode & 077u) == 0u ? bs_media_dir_create_private_wide(r.path)
                                : (CreateDirectoryW(r.path, NULL) != 0);
  DWORD e = GetLastError();
  bs_proj_resolved_free(&r);
  return ok ? 0 : bs_proj_winerr(e);
}

static inline int32_t bs_proj_dir_unlink(int32_t dir_fd, const uint8_t *name, uint64_t n,
                                         uint32_t is_dir) {
  BsProjResolved r;
  int32_t rc = bs_proj_resolve(dir_fd, name, n, false, is_dir != 0, &r);
  if (rc != 0) return rc;
  HANDLE h = CreateFileW(r.path, DELETE | FILE_READ_ATTRIBUTES,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                         OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                         NULL);
  DWORD e = GetLastError();
  bs_proj_resolved_free(&r);
  if (h == INVALID_HANDLE_VALUE) return bs_proj_winerr(e);
  FILE_ATTRIBUTE_TAG_INFO tag;
  if (!GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof tag)) {
    rc = bs_proj_winerr(GetLastError()); CloseHandle(h); return rc;
  }
  bool is_reparse = (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
  bool is_real_dir = !is_reparse && (tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
  if (is_dir && !is_real_dir) { CloseHandle(h); return BS_PERR_NOTDIR; }
  if (!is_dir && is_real_dir) { CloseHandle(h); return BS_PERR_ISDIR; }
  BOOL ok = FALSE;
#ifdef FILE_DISPOSITION_FLAG_POSIX_SEMANTICS
  FILE_DISPOSITION_INFO_EX dex = {FILE_DISPOSITION_FLAG_DELETE |
                                  FILE_DISPOSITION_FLAG_POSIX_SEMANTICS};
#ifdef FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE
  dex.Flags |= FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE;
#endif
  ok = SetFileInformationByHandle(h, FileDispositionInfoEx, &dex, sizeof dex);
  e = GetLastError();
  if (!ok && (e == ERROR_INVALID_PARAMETER || e == ERROR_INVALID_FUNCTION ||
              e == ERROR_NOT_SUPPORTED))
#endif
  {
    FILE_DISPOSITION_INFO di = {TRUE};
    ok = SetFileInformationByHandle(h, FileDispositionInfo, &di, sizeof di);
    e = GetLastError();
  }
  CloseHandle(h);
  return ok ? 0 : bs_proj_winerr(e);
}

static inline int32_t bs_proj_dir_rename_excl(int32_t src_fd, const uint8_t *src, uint64_t src_n,
                                              int32_t dst_fd, const uint8_t *dst, uint64_t dst_n) {
  BsProjResolved sr = {0}, dr = {0};
  int32_t rc = bs_proj_resolve(src_fd, src, src_n, false, true, &sr);
  if (rc == 0) rc = bs_proj_resolve(dst_fd, dst, dst_n, false, true, &dr);
  if (rc == 0) {
    // Reject missing src and src == dst / existing hardlinks (RENAME_NOREPLACE);
    // MoveFileExW without MOVEFILE_REPLACE_EXISTING guards concurrent races atomically.
    if (GetFileAttributesW(sr.path) == INVALID_FILE_ATTRIBUTES) rc = bs_proj_winerr(GetLastError());
    else if (GetFileAttributesW(dr.path) != INVALID_FILE_ATTRIBUTES) rc = BS_PERR_EXIST;
    else if (!MoveFileExW(sr.path, dr.path, 0)) rc = bs_proj_winerr(GetLastError());
  }
  bs_proj_resolved_free(&sr);
  bs_proj_resolved_free(&dr);
  return rc;
}

static inline int64_t bs_proj_dir_list(int32_t dir_fd, uint8_t *out, uint64_t cap) {
  if (dir_fd < 0) return BS_PERR_INVAL;
  BsProjObj *o = bs_proj_acquire(dir_fd);
  if (!o) return BS_PERR_INVAL;
  if (o->kind != BS_OBJ_DIR) {
    int32_t rc = o->kind == BS_OBJ_PROC ? BS_PERR_INVAL : BS_PERR_NOTDIR;
    bs_proj_release(o);
    return rc;
  }
  const DWORD buf_sz = 65536u;
  uint8_t *buf = (uint8_t *)malloc(buf_sz);
  if (!buf) { bs_proj_release(o); return bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); }
  AcquireSRWLockExclusive(&o->dir_lock);
  FILE_INFO_BY_HANDLE_CLASS cls = FileFullDirectoryRestartInfo;
  uint64_t total = 0;
  int64_t result = 0;
  for (;;) {
    if (!GetFileInformationByHandleEx(o->rh, cls, buf, buf_sz)) {
      DWORD e = GetLastError();
      bool end = e == ERROR_NO_MORE_FILES ||
                 (cls == FileFullDirectoryRestartInfo && e == ERROR_FILE_NOT_FOUND);
      result = end ? (int64_t)total : (int64_t)bs_proj_winerr(e);
      break;
    }
    cls = FileFullDirectoryInfo;
    for (const uint8_t *cur = buf;;) {
      const FILE_FULL_DIR_INFO *ent = (const FILE_FULL_DIR_INFO *)cur;
      int wlen = (int)(ent->FileNameLength / sizeof(WCHAR));
      bool dot = (wlen == 1 && ent->FileName[0] == L'.') ||
                 (wlen == 2 && ent->FileName[0] == L'.' && ent->FileName[1] == L'.');
      if (!dot && wlen > 0) {
        int u8 = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, ent->FileName, wlen,
                                     NULL, 0, NULL, NULL);
        if (u8 <= 0) { result = bs_proj_winerr(GetLastError()); goto done; }
        uint64_t len = (uint64_t)u8 + 1u;
        if (out && total <= cap && len <= cap - total) {
          (void)WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, ent->FileName, wlen,
                                    (char *)(out + total), u8, NULL, NULL);
          out[total + (uint64_t)u8] = 0;
        }
        total += len;
      }
      if (ent->NextEntryOffset == 0) break;
      cur += ent->NextEntryOffset;
    }
  }
done:
  ReleaseSRWLockExclusive(&o->dir_lock);
  free(buf);
  bs_proj_release(o);
  return result;
}

static inline int64_t bs_proj_dir_open_file(int32_t dir_fd, const uint8_t *name, uint64_t n,
                                            uint32_t create_excl) {
  BsProjResolved r;
  int32_t rc = bs_proj_resolve(dir_fd, name, n, false, false, &r);
  if (rc != 0) return rc;
  const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
  HANDLE h = INVALID_HANDLE_VALUE;
  if (create_excl) {
    PACL dacl = NULL;
    SECURITY_DESCRIPTOR sd;
    SECURITY_ATTRIBUTES sa;
    if (!bs_media_build_private_dacl(&dacl, false) ||
        !bs_media_private_sa_init(&sd, &sa, dacl, FALSE)) {
      rc = bs_proj_winerr(GetLastError());
    } else {
      h = CreateFileW(r.path, GENERIC_WRITE | FILE_READ_ATTRIBUTES, share, &sa, CREATE_NEW,
                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
      if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        DWORD a = e == ERROR_ACCESS_DENIED ? GetFileAttributesW(r.path) : INVALID_FILE_ATTRIBUTES;
        rc = (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY))
                 ? BS_PERR_EXIST : bs_proj_winerr(e);
      }
    }
    if (dacl) LocalFree(dacl);
  } else {
    h = CreateFileW(r.path, GENERIC_READ, share, NULL, OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT |
                        FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (h == INVALID_HANDLE_VALUE) {
      DWORD e = GetLastError();
      rc = e == ERROR_ACCESS_DENIED ? bs_proj_denied_kind(r.path, false) : bs_proj_winerr(e);
    }
  }
  bs_proj_resolved_free(&r);
  if (h == INVALID_HANDLE_VALUE) return rc;
  if (!create_excl) {
    BY_HANDLE_FILE_INFORMATION info;
    if (!GetFileInformationByHandle(h, &info)) rc = bs_proj_winerr(GetLastError());
    else if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) rc = BS_PERR_LOOP;
    else if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) rc = BS_PERR_ISDIR;
    else if (GetFileType(h) != FILE_TYPE_DISK) rc = BS_PERR_INVAL;
    if (rc != 0) { CloseHandle(h); return rc; }
  }
  BsProjObj *o = bs_proj_obj_new(BS_OBJ_FILE);
  if (!o) { CloseHandle(h); return bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); }
  if (create_excl) o->wh = h; else o->rh = h;
  int32_t id = bs_proj_insert(o);
  if (id < 0) bs_proj_release(o);
  return id;
}

#endif // BLOODSHOT_WIN_PROJECT_FS_H
