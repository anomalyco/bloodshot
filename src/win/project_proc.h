// Windows overlapped named-pipe and subprocess helpers (proc_spawn, proc_wait,
// pipe_run) for src/win/project_os.c. Every helper is static inline.
#ifndef BLOODSHOT_WIN_PROJECT_PROC_H
#define BLOODSHOT_WIN_PROJECT_PROC_H

#if !defined(_WIN32)
#error "src/win/project_proc.h is Windows-only"
#endif

#include "project_fs.h"
#include "exec_path.h"

// Creates a connected, private, local-only named pipe pair. Parent end is always
// overlapped and non-inheritable; child end is inheritable and optionally overlapped
// (stdio stays synchronous for Win32/UCRT tools; take/plate IPC handles are overlapped).
static inline int32_t bs_proj_make_pipe(DWORD server_access, DWORD client_access,
                                        bool client_overlapped, DWORD buf_bytes,
                                        HANDLE *parent_out, HANDLE *child_out) {
  *parent_out = *child_out = NULL;
  PACL dacl = NULL;
  SECURITY_DESCRIPTOR sd;
  SECURITY_ATTRIBUTES srv_sa;
  if (!bs_media_build_private_dacl(&dacl, false) ||
      !bs_media_private_sa_init(&sd, &srv_sa, dacl, FALSE)) {
    DWORD e = GetLastError();
    if (dacl) LocalFree(dacl);
    return bs_proj_winerr(e);
  }
  static volatile LONG64 seq = 0;
  DWORD pid = GetCurrentProcessId(), tid = GetCurrentThreadId(), last_err = ERROR_PIPE_BUSY;
  for (unsigned attempt = 0; attempt < 16u; attempt++) {
    wchar_t name[128];
    swprintf(name, sizeof name / sizeof name[0], L"\\\\.\\pipe\\bloodshot-%lu-%lu-%llx-%08x%08x",
             (unsigned long)pid, (unsigned long)tid,
             (unsigned long long)InterlockedIncrement64(&seq),
             (unsigned)bs_media_random32(), (unsigned)bs_media_random32());
    HANDLE srv = CreateNamedPipeW(
        name, server_access | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
        1u, buf_bytes, buf_bytes, 0u, &srv_sa);
    if (srv == INVALID_HANDLE_VALUE) {
      last_err = GetLastError();
      if (last_err == ERROR_ACCESS_DENIED || last_err == ERROR_PIPE_BUSY) continue;
      break;
    }
    (void)SetHandleInformation(srv, HANDLE_FLAG_INHERIT, 0);
    SECURITY_ATTRIBUTES cli_sa = {sizeof cli_sa, NULL, TRUE};
    DWORD cflags = client_overlapped ? FILE_FLAG_OVERLAPPED : FILE_ATTRIBUTE_NORMAL;
    HANDLE cli = CreateFileW(name, client_access, 0, &cli_sa, OPEN_EXISTING, cflags, NULL);
    if (cli == INVALID_HANDLE_VALUE) {
      last_err = GetLastError();
      CloseHandle(srv);
      if (last_err == ERROR_PIPE_BUSY) continue;
      break;
    }
    (void)SetHandleInformation(cli, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    LocalFree(dacl);
    *parent_out = srv;
    *child_out = cli;
    return 0;
  }
  LocalFree(dacl);
  return bs_proj_winerr(last_err);
}

static inline bool bs_proj_pipe_eof(DWORD e) {
  return e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED || e == ERROR_HANDLE_EOF ||
         e == ERROR_NO_DATA;
}

// Single timed overlapped read on o->rh. Re-checks o->closed after ERROR_IO_PENDING
// because CancelIoEx is not sticky when fd_close races with ReadFile.
static inline int64_t bs_proj_pipe_read_once(BsProjObj *o, uint8_t *out, DWORD want,
                                             int32_t timeout_ms, uint64_t deadline) {
  if (bs_proj_is_closed(o)) return BS_PERR_INVAL;
  HANDLE h = o->rh;
  if (timeout_ms == 0) {
    DWORD avail = 0;
    if (!PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) {
      DWORD e = GetLastError();
      return bs_proj_pipe_eof(e) ? 0 : bs_proj_winerr(e);
    }
    if (avail == 0) return -1;
  } else if (timeout_ms > 0 && bs_proj_now_ms() >= deadline) {
    return -1;
  }
  HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
  if (!ev) return bs_proj_winerr(GetLastError());
  OVERLAPPED ov = {.hEvent = ev};
  DWORD got = 0;
  int64_t res = 0;
  if (ReadFile(h, out, want, &got, &ov)) {
    res = (int64_t)got;
  } else {
    DWORD e = GetLastError();
    if (e != ERROR_IO_PENDING) {
      res = bs_proj_pipe_eof(e) ? 0 : bs_proj_winerr(e);
    } else {
      DWORD wr = WAIT_OBJECT_0, we = ERROR_SUCCESS;
      bool closed = bs_proj_is_closed(o);
      if (!closed) {
        wr = WaitForSingleObject(ev, bs_proj_wait_left(timeout_ms, deadline));
        we = GetLastError();
      }
      if (closed || wr != WAIT_OBJECT_0) (void)CancelIoEx(h, &ov);
      if (GetOverlappedResult(h, &ov, &got, TRUE)) {
        res = (int64_t)got;
      } else {
        DWORD ce = GetLastError();
        if (bs_proj_is_closed(o) && ce == ERROR_OPERATION_ABORTED) res = BS_PERR_INVAL;
        else if (bs_proj_pipe_eof(ce)) res = 0;
        else if (wr == WAIT_TIMEOUT && ce == ERROR_OPERATION_ABORTED) res = -1;
        else res = bs_proj_winerr(wr == WAIT_FAILED ? we : ce);
      }
    }
  }
  CloseHandle(ev);
  return res;
}

static inline int64_t bs_proj_pipe_write_all(BsProjObj *o, const uint8_t *data, uint64_t len,
                                             int32_t timeout_ms, uint64_t deadline) {
  if (bs_proj_is_closed(o)) return BS_PERR_INVAL;
  HANDLE h = o->wh;
  HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
  if (!ev) return bs_proj_winerr(GetLastError());
  uint64_t off = 0;
  int64_t res = 0;
  while (off < len) {
    if (bs_proj_is_closed(o)) { res = BS_PERR_INVAL; break; }
    DWORD wms = bs_proj_wait_left(timeout_ms, deadline);
    if (timeout_ms > 0 && wms == 0u) { res = -1; break; }
    DWORD want = (len - off) > (1u << 20) ? (1u << 20) : (DWORD)(len - off);
    OVERLAPPED ov = {.hEvent = ev};
    (void)ResetEvent(ev);
    DWORD sent = 0;
    if (!WriteFile(h, data + off, want, &sent, &ov)) {
      DWORD e = GetLastError();
      if (e != ERROR_IO_PENDING) { res = bs_proj_winerr(e); break; }
      DWORD wr = WAIT_OBJECT_0, we = ERROR_SUCCESS;
      bool closed = bs_proj_is_closed(o);
      if (!closed) { wr = WaitForSingleObject(ev, wms); we = GetLastError(); }
      if (closed || wr != WAIT_OBJECT_0) (void)CancelIoEx(h, &ov);
      if (!GetOverlappedResult(h, &ov, &sent, TRUE)) {
        DWORD ce = GetLastError();
        if (bs_proj_is_closed(o) && ce == ERROR_OPERATION_ABORTED) res = BS_PERR_INVAL;
        else if (wr == WAIT_TIMEOUT && ce == ERROR_OPERATION_ABORTED) res = -1;
        else res = bs_proj_winerr(wr == WAIT_FAILED ? we : ce);
        break;
      }
    }
    if (sent == 0) { res = BS_PERR_PIPE; break; }
    off += (uint64_t)sent;
  }
  CloseHandle(ev);
  return res < 0 ? res : (int64_t)off;
}

static inline char **bs_proj_split_nul(const uint8_t *buf, uint64_t n, char **backing,
                                       size_t *count_out) {
  *backing = NULL;
  *count_out = 0;
  if (n == 0) return (char **)calloc(1, sizeof(char *));
  if (!buf || n > (4uLL << 20)) return NULL;
  char *copy = (char *)malloc((size_t)n + 1u);
  if (!copy) return NULL;
  memcpy(copy, buf, (size_t)n);
  copy[n] = '\0';
  size_t cnt = copy[n - 1u] != '\0' ? 1u : 0u;
  for (size_t i = 0; i < (size_t)n; i++)
    if (copy[i] == '\0') cnt++;
  char **arr = (char **)calloc(cnt + 1u, sizeof(char *));
  if (!arr) { free(copy); return NULL; }
  size_t idx = 0, start = 0;
  for (size_t i = 0; i < (size_t)n; i++)
    if (copy[i] == '\0') { arr[idx++] = copy + start; start = i + 1u; }
  if (start < (size_t)n) arr[idx++] = copy + start;
  arr[idx] = NULL;
  *backing = copy;
  *count_out = idx;
  return arr;
}

static inline bool bs_proj_wbuf_push(wchar_t **buf, size_t *len, size_t *cap, wchar_t ch) {
  if (*len + 2u > *cap) {
    size_t ncap = *cap ? *cap * 2u : 256u;
    if (ncap > 65536u && *len + 2u <= 65536u) ncap = 65536u;
    if (*len + 2u > ncap) return false;
    wchar_t *nb = (wchar_t *)realloc(*buf, ncap * sizeof(wchar_t));
    if (!nb) return false;
    *buf = nb;
    *cap = ncap;
  }
  (*buf)[(*len)++] = ch;
  (*buf)[*len] = L'\0';
  return true;
}

static inline bool bs_proj_arg_needs_quote(const wchar_t *s) {
  if (!s[0]) return true;
  for (const wchar_t *p = s; *p; p++)
    if (*p == L' ' || *p == L'\t' || *p == L'\n' || *p == L'\v' || *p == L'"') return true;
  return false;
}

// Formats argv into a mutable Win32 command line using CommandLineToArgvW / UCRT quoting.
static inline wchar_t *bs_proj_build_cmdline(char *const *argv, size_t argc, int32_t *err_out) {
  if (!argv || argc == 0 || !argv[0] || !argv[0][0]) { *err_out = BS_PERR_INVAL; return NULL; }
  wchar_t *out = NULL;
  size_t len = 0, cap = 0;
  for (size_t i = 0; i < argc; i++) {
    int32_t err = BS_PERR_INVAL;
    wchar_t *w = bs_proj_utf8_to_wide_n((const uint8_t *)argv[i], strlen(argv[i]), &err);
    if (!w) { free(out); *err_out = err; return NULL; }
    bool ok = true;
    if (i == 0) {
      for (wchar_t *p = w; *p; p++) if (*p == L'/') *p = L'\\';
    } else {
      ok = bs_proj_wbuf_push(&out, &len, &cap, L' ');
    }
    if (ok && !bs_proj_arg_needs_quote(w)) {
      for (const wchar_t *p = w; *p && ok; p++) ok = bs_proj_wbuf_push(&out, &len, &cap, *p);
    } else if (ok) {
      ok = bs_proj_wbuf_push(&out, &len, &cap, L'"');
      for (const wchar_t *p = w; ok;) {
        size_t bs = 0;
        while (*p == L'\\') { p++; bs++; }
        size_t emit = *p == L'\0' ? bs * 2u : (*p == L'"' ? bs * 2u + 1u : bs);
        for (size_t k = 0; k < emit && ok; k++) ok = bs_proj_wbuf_push(&out, &len, &cap, L'\\');
        if (*p == L'\0') break;
        if (ok) ok = bs_proj_wbuf_push(&out, &len, &cap, *p++);
      }
      if (ok) ok = bs_proj_wbuf_push(&out, &len, &cap, L'"');
    }
    free(w);
    if (!ok || len >= 32767u) { free(out); *err_out = BS_PERR_INVAL; return NULL; }
  }
  return out;
}

typedef struct { wchar_t **items; size_t count, cap; } BsProjEnv;

static inline void bs_proj_env_free(BsProjEnv *ev) {
  for (size_t i = 0; i < ev->count; i++) free(ev->items[i]);
  free(ev->items);
  *ev = (BsProjEnv){0};
}

static inline size_t bs_proj_env_keylen(const wchar_t *kv) {
  // Hidden per-drive entries start with '=' (e.g. "=C:=C:\dir").
  const wchar_t *eq = wcschr(kv[0] == L'=' ? kv + 1 : kv, L'=');
  return eq ? (size_t)(eq - kv) : 0u;
}

static inline bool bs_proj_env_same(const wchar_t *kv, const wchar_t *key, size_t klen) {
  return bs_proj_env_keylen(kv) == klen && _wcsnicmp(kv, key, klen) == 0;
}

static inline void bs_proj_env_unset(BsProjEnv *ev, const wchar_t *key) {
  size_t klen = wcslen(key);
  for (size_t i = 0; i < ev->count; i++) {
    if (bs_proj_env_same(ev->items[i], key, klen)) {
      free(ev->items[i]);
      ev->items[i] = ev->items[--ev->count];
      return;
    }
  }
}

static inline bool bs_proj_env_set_kv(BsProjEnv *ev, const wchar_t *kv) {
  size_t klen = bs_proj_env_keylen(kv);
  if (klen == 0) return true;
  wchar_t *dup = _wcsdup(kv);
  if (!dup) return false;
  for (size_t i = 0; i < ev->count; i++) {
    if (bs_proj_env_same(ev->items[i], kv, klen)) { free(ev->items[i]); ev->items[i] = dup; return true; }
  }
  if (ev->count == ev->cap) {
    size_t ncap = ev->cap ? ev->cap * 2u : 64u;
    wchar_t **ni = (wchar_t **)realloc(ev->items, ncap * sizeof(wchar_t *));
    if (!ni) { free(dup); return false; }
    ev->items = ni;
    ev->cap = ncap;
  }
  ev->items[ev->count++] = dup;
  return true;
}

static inline bool bs_proj_env_has(const BsProjEnv *ev, const wchar_t *key) {
  size_t klen = wcslen(key);
  for (size_t i = 0; i < ev->count; i++)
    if (bs_proj_env_same(ev->items[i], key, klen) && ev->items[i][klen + 1u] != L'\0') return true;
  return false;
}

static inline bool bs_proj_env_set_pair(BsProjEnv *ev, const wchar_t *key, const wchar_t *val) {
  size_t kl = wcslen(key), vl = wcslen(val);
  wchar_t *kv = (wchar_t *)malloc((kl + vl + 2u) * sizeof(wchar_t));
  if (!kv) return false;
  memcpy(kv, key, kl * sizeof(wchar_t));
  kv[kl] = L'=';
  memcpy(kv + kl + 1u, val, (vl + 1u) * sizeof(wchar_t));
  bool ok = bs_proj_env_set_kv(ev, kv);
  free(kv);
  return ok;
}

static inline bool bs_proj_env_set_handle(BsProjEnv *ev, const wchar_t *key, HANDLE h) {
  wchar_t num[32];
  swprintf(num, sizeof num / sizeof num[0], L"%llu", (unsigned long long)(uintptr_t)h);
  return bs_proj_env_set_pair(ev, key, num);
}

static inline int bs_proj_env_cmp(const void *a, const void *b) {
  const wchar_t *sa = *(const wchar_t *const *)a, *sb = *(const wchar_t *const *)b;
  size_t ka = bs_proj_env_keylen(sa), kb = bs_proj_env_keylen(sb);
  int r = _wcsnicmp(sa, sb, ka < kb ? ka : kb);
  return r != 0 ? r : (ka < kb ? -1 : (ka > kb ? 1 : 0));
}

// Inherits parent env, strips unrequested IPC handle vars, applies envv overrides,
// preserves SystemRoot/WINDIR, and exports requested IPC pipe handles.
static inline wchar_t *bs_proj_build_env(char *const *envv, size_t envc, HANDLE plate_h,
                                         HANDLE take_req_h, HANDLE take_pix_h, int32_t *err_out) {
  BsProjEnv ev = {0};
  int32_t err = bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY);
  LPWCH base = GetEnvironmentStringsW();
  if (base) {
    bool ok = true;
    for (const wchar_t *p = base; *p && ok; p += wcslen(p) + 1u) ok = bs_proj_env_set_kv(&ev, p);
    FreeEnvironmentStringsW(base);
    if (!ok) goto fail;
  }
  bs_proj_env_unset(&ev, L"BLOODSHOT_PLATE_FD");
  bs_proj_env_unset(&ev, L"BLOODSHOT_TAKE_REQUEST");
  bs_proj_env_unset(&ev, L"BLOODSHOT_TAKE_PIXELS");
  for (size_t i = 0; i < envc; i++) {
    const char *eq = strchr(envv[i], '=');
    if (!eq || eq == envv[i]) continue;
    int32_t werr = BS_PERR_INVAL;
    wchar_t *w = bs_proj_utf8_to_wide_n((const uint8_t *)envv[i], strlen(envv[i]), &werr);
    if (!w) { err = werr; goto fail; }
    bool ok = bs_proj_env_set_kv(&ev, w);
    free(w);
    if (!ok) goto fail;
  }
  if (!bs_proj_env_has(&ev, L"SystemRoot") || !bs_proj_env_has(&ev, L"WINDIR")) {
    wchar_t win[MAX_PATH];
    UINT wn = GetWindowsDirectoryW(win, MAX_PATH);
    if (wn > 0 && wn < MAX_PATH) {
      if ((!bs_proj_env_has(&ev, L"SystemRoot") && !bs_proj_env_set_pair(&ev, L"SystemRoot", win)) ||
          (!bs_proj_env_has(&ev, L"WINDIR") && !bs_proj_env_set_pair(&ev, L"WINDIR", win)))
        goto fail;
    }
  }
  if ((plate_h && !bs_proj_env_set_handle(&ev, L"BLOODSHOT_PLATE_FD", plate_h)) ||
      (take_req_h && !bs_proj_env_set_handle(&ev, L"BLOODSHOT_TAKE_REQUEST", take_req_h)) ||
      (take_pix_h && !bs_proj_env_set_handle(&ev, L"BLOODSHOT_TAKE_PIXELS", take_pix_h)))
    goto fail;
  if (ev.count > 1) qsort(ev.items, ev.count, sizeof(wchar_t *), bs_proj_env_cmp);
  size_t total = 1u;
  for (size_t i = 0; i < ev.count; i++) total += wcslen(ev.items[i]) + 1u;
  wchar_t *block = (wchar_t *)calloc(total < 2u ? 2u : total, sizeof(wchar_t));
  if (!block) goto fail;
  size_t pos = 0;
  for (size_t i = 0; i < ev.count; i++) {
    size_t l = wcslen(ev.items[i]) + 1u;
    memcpy(block + pos, ev.items[i], l * sizeof(wchar_t));
    pos += l;
  }
  bs_proj_env_free(&ev);
  return block;
fail:
  bs_proj_env_free(&ev);
  *err_out = err;
  return NULL;
}

static inline wchar_t *bs_proj_cwd_wide(const uint8_t *p, uint64_t n, int32_t *err_out) {
  if (n == 0) return NULL;
  wchar_t *w = bs_proj_utf8_to_wide_n(p, n, err_out);
  if (!w) return NULL;
  for (wchar_t *q = w; *q; q++) if (*q == L'/') *q = L'\\';
  if (!wcsncmp(w, L"\\\\?\\UNC\\", 8)) {
    size_t rem = wcslen(w + 8);
    if (rem + 2u < MAX_PATH) memmove(w + 2, w + 8, (rem + 1u) * sizeof(wchar_t));
  } else if (!wcsncmp(w, L"\\\\?\\", 4)) {
    size_t rem = wcslen(w + 4);
    if (rem < MAX_PATH) memmove(w, w + 4, (rem + 1u) * sizeof(wchar_t));
  }
  return w;
}

static inline HANDLE bs_proj_open_nul(DWORD access) {
  SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
  HANDLE h = CreateFileW(L"NUL", access, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, NULL);
  return h == INVALID_HANDLE_VALUE ? NULL : h;
}

static inline HANDLE bs_proj_open_stderr(const uint8_t *p, uint64_t n, int32_t *err_out) {
  if (n == 0) {
    HANDLE h = bs_proj_open_nul(GENERIC_WRITE);
    if (!h) *err_out = bs_proj_winerr(GetLastError());
    return h;
  }
  wchar_t *w = bs_proj_abs_wide(p, n, err_out);
  if (!w) return NULL;
  PACL dacl = NULL;
  SECURITY_DESCRIPTOR sd;
  SECURITY_ATTRIBUTES sa;
  HANDLE h = INVALID_HANDLE_VALUE;
  if (bs_media_build_private_dacl(&dacl, false) && bs_media_private_sa_init(&sd, &sa, dacl, TRUE))
    h = CreateFileW(w, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
  DWORD e = GetLastError();
  if (dacl) LocalFree(dacl);
  free(w);
  if (h == INVALID_HANDLE_VALUE) { *err_out = bs_proj_winerr(e); return NULL; }
  return h;
}

static inline size_t bs_proj_dedup_handles(HANDLE *dst, const HANDLE *src, size_t n) {
  size_t out = 0;
  for (size_t i = 0; i < n; i++) {
    HANDLE h = src[i];
    if (!h || h == INVALID_HANDLE_VALUE) continue;
    bool dup = false;
    for (size_t j = 0; j < out; j++) if (dst[j] == h) dup = true;
    if (!dup) dst[out++] = h;
  }
  return out;
}

static inline HANDLE bs_proj_make_job(void) {
  HANDLE job = CreateJobObjectW(NULL, NULL);
  if (!job) return NULL;
  (void)SetHandleInformation(job, HANDLE_FLAG_INHERIT, 0);
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = {0};
  info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof info)) {
    CloseHandle(job);
    return NULL;
  }
  return job;
}

static inline wchar_t *bs_proj_resolve_app(const char *arg0, int32_t *err_out) {
  if (!arg0 || !arg0[0]) { *err_out = BS_PERR_INVAL; return NULL; }
  wchar_t *raw = bs_proj_utf8_to_wide_n((const uint8_t *)arg0, strlen(arg0), err_out);
  if (!raw) return NULL;
  wchar_t *app = (wchar_t *)malloc(BS_WIN_EXEC_PATH_CAP * sizeof(wchar_t));
  if (!app) { free(raw); *err_out = bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); return NULL; }
  bool ok = bs_win_resolve_exe(raw, app, BS_WIN_EXEC_PATH_CAP);
  free(raw);
  if (!ok) { free(app); *err_out = BS_PERR_NOENT; return NULL; }
  return app;
}

// Spawns a suspended child inside a kill-on-close Job Object (with graceful fallback),
// inheriting ONLY the deduplicated handle list via PROC_THREAD_ATTRIBUTE_HANDLE_LIST.
static inline int32_t bs_proj_launch_suspended(const wchar_t *app, wchar_t *cmdline,
                                               const wchar_t *cwd,
                                               wchar_t *env_block, HANDLE h_in, HANDLE h_out,
                                               HANDLE h_err, const HANDLE *extra, size_t extra_n,
                                               HANDLE *proc_out, HANDLE *thread_out,
                                               HANDLE *job_out) {
  *proc_out = *thread_out = *job_out = NULL;
  HANDLE raw[8] = {h_in, h_out, h_err}, inherit[8];
  size_t rn = 3u;
  for (size_t i = 0; i < extra_n && rn < 8u; i++) raw[rn++] = extra[i];
  size_t in_n = bs_proj_dedup_handles(inherit, raw, rn);

  SIZE_T attr_sz = 0;
  (void)InitializeProcThreadAttributeList(NULL, 1u, 0u, &attr_sz);
  LPPROC_THREAD_ATTRIBUTE_LIST attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_sz);
  if (!attrs) return bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY);
  if (!InitializeProcThreadAttributeList(attrs, 1u, 0u, &attr_sz)) {
    DWORD e = GetLastError(); free(attrs); return bs_proj_winerr(e);
  }
  if (in_n > 0 && !UpdateProcThreadAttribute(attrs, 0u, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit,
                                             in_n * sizeof(HANDLE), NULL, NULL)) {
    DWORD e = GetLastError();
    DeleteProcThreadAttributeList(attrs);
    free(attrs);
    return bs_proj_winerr(e);
  }
  STARTUPINFOEXW siex = {0};
  siex.StartupInfo.cb = sizeof siex;
  siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  siex.StartupInfo.hStdInput = h_in;
  siex.StartupInfo.hStdOutput = h_out;
  siex.StartupInfo.hStdError = h_err;
  siex.lpAttributeList = attrs;
  DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT |
                (env_block ? CREATE_UNICODE_ENVIRONMENT : 0u);
  PROCESS_INFORMATION pi = {0};
  BOOL ok = CreateProcessW(app, cmdline, NULL, NULL, in_n > 0 ? TRUE : FALSE, flags, env_block,
                           cwd, &siex.StartupInfo, &pi);
  DWORD e = GetLastError();
  DeleteProcThreadAttributeList(attrs);
  free(attrs);
  if (!ok) return bs_proj_winerr(e);

  HANDLE job = bs_proj_make_job();
  if (job && !AssignProcessToJobObject(job, pi.hProcess)) { CloseHandle(job); job = NULL; }
  *proc_out = pi.hProcess;
  *thread_out = pi.hThread;
  *job_out = job;
  return 0;
}

static inline int32_t bs_proj_decode_exit(DWORD code) {
  if (code <= 255u) return (int32_t)code;
  if (code >= 0xC0000000u) {
    switch (code) {
      case 0xC000013Au: return -(100 + 2);
      case 0xC000001Du: return -(100 + 4);
      case 0xC000008Eu: case 0xC0000094u: return -(100 + 8);
      case 0xC0000005u: case 0xC00000FDu: return -(100 + 11);
      default: return -(100 + 6);
    }
  }
  int32_t low = (int32_t)(code & 0xFFu);
  return low ? low : 1;
}

static inline int32_t bs_proj_kill_raw(HANDLE proc, HANDLE job) {
  if (WaitForSingleObject(proc, 0u) == WAIT_OBJECT_0) {
    DWORD code = 0;
    return GetExitCodeProcess(proc, &code) ? bs_proj_decode_exit(code) : -2;
  }
  if (!job || !TerminateJobObject(job, 137u)) (void)TerminateProcess(proc, 137u);
  return WaitForSingleObject(proc, INFINITE) == WAIT_OBJECT_0 ? -(100 + 9) : -2;
}

static inline int32_t bs_proj_wait_raw(HANDLE proc, HANDLE job, int32_t timeout_ms,
                                       uint32_t kill_mode) {
  if (kill_mode == 2u) return bs_proj_kill_raw(proc, job);
  DWORD wr = WaitForSingleObject(proc, timeout_ms < 0 ? INFINITE : (DWORD)timeout_ms);
  if (wr == WAIT_OBJECT_0) {
    DWORD code = 0;
    return GetExitCodeProcess(proc, &code) ? bs_proj_decode_exit(code) : -2;
  }
  if (wr == WAIT_TIMEOUT) return kill_mode == 1u ? bs_proj_kill_raw(proc, job) : -1;
  return -2;
}

static inline int32_t bs_proj_proc_wait(int64_t pid_in, int32_t timeout_ms, uint32_t kill_mode) {
  if (pid_in <= 0 || pid_in > INT32_MAX) return -2;
  int32_t id = (int32_t)pid_in;
  BsProjObj *o = bs_proj_acquire(id);
  if (!o || o->kind != BS_OBJ_PROC) { bs_proj_release(o); return -2; }
  int32_t rc = bs_proj_wait_raw(o->proc, o->job, timeout_ms, kill_mode);
  if (rc != -1) {
    BsProjObj *owned = bs_proj_take(id, true);
    if (!owned) rc = -2;
    else bs_proj_release(owned);
  }
  bs_proj_release(o);
  return rc;
}

static inline int32_t bs_proj_wrap_pipe(HANDLE rh, HANDLE wh) {
  BsProjObj *o = bs_proj_obj_new(BS_OBJ_PIPE);
  if (!o) return bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY);
  o->rh = rh;
  o->wh = wh;
  int32_t id = bs_proj_insert(o);
  if (id < 0) { o->rh = o->wh = NULL; bs_proj_release(o); }
  return id;
}

static inline int64_t bs_proj_proc_spawn(const uint8_t *argv_b, uint64_t argv_n,
                                         const uint8_t *cwd_b, uint64_t cwd_n,
                                         const uint8_t *env_b, uint64_t env_n,
                                         const uint8_t *err_b, uint64_t err_n,
                                         uint32_t sock_flags, int32_t *out_fds, uint64_t out_n) {
  if (!out_fds || out_n < 4u) return BS_PERR_INVAL;
  out_fds[0] = out_fds[1] = out_fds[2] = out_fds[3] = -1;
  char *ab = NULL, *eb = NULL;
  size_t ac = 0, ec = 0;
  char **argv = bs_proj_split_nul(argv_b, argv_n, &ab, &ac);
  char **envv = bs_proj_split_nul(env_b, env_n, &eb, &ec);
  wchar_t *app = NULL, *cmd = NULL, *cwd = NULL, *env_blk = NULL;
  HANDLE in_p = NULL, in_c = NULL, out_p = NULL, out_c = NULL, err_c = NULL;
  HANDLE bk_p = NULL, bk_c = NULL, tqr_p = NULL, tqr_c = NULL, tpx_p = NULL, tpx_c = NULL;
  HANDLE proc = NULL, thread = NULL, job = NULL;
  int32_t fds[4] = {-1, -1, -1, -1}, pid_id = -1, rc = BS_PERR_INVAL;
  if (!argv || ac == 0 || !envv) goto fail;
  if (!(app = bs_proj_resolve_app(argv[0], &rc))) goto fail;
  if (!(cmd = bs_proj_build_cmdline(argv, ac, &rc))) goto fail;
  if (cwd_n > 0 && !(cwd = bs_proj_cwd_wide(cwd_b, cwd_n, &rc))) goto fail;
  if ((rc = bs_proj_make_pipe(PIPE_ACCESS_OUTBOUND, GENERIC_READ, false, 65536u, &in_p, &in_c)))
    goto fail;
  if ((rc = bs_proj_make_pipe(PIPE_ACCESS_INBOUND, GENERIC_WRITE, false, 65536u, &out_p, &out_c)))
    goto fail;
  if ((sock_flags & 1u) && (rc = bs_proj_make_pipe(PIPE_ACCESS_DUPLEX, GENERIC_READ | GENERIC_WRITE,
                                                   true, 65536u, &bk_p, &bk_c)))
    goto fail;
  if (sock_flags & 2u) {
    if ((rc = bs_proj_make_pipe(PIPE_ACCESS_INBOUND, GENERIC_WRITE, true, 65536u, &tqr_p, &tqr_c)))
      goto fail;
    if ((rc = bs_proj_make_pipe(PIPE_ACCESS_OUTBOUND, GENERIC_READ, true, 262144u, &tpx_p, &tpx_c)))
      goto fail;
  }
  if (!(err_c = bs_proj_open_stderr(err_b, err_n, &rc))) goto fail;
  if (!(env_blk = bs_proj_build_env(envv, ec, bk_c, tqr_c, tpx_c, &rc))) goto fail;

  HANDLE extra[3] = {bk_c, tqr_c, tpx_c};
  if ((rc = bs_proj_launch_suspended(app, cmd, cwd, env_blk, in_c, out_c, err_c, extra, 3u,
                                     &proc, &thread, &job)))
    goto fail;

  // Register parent-side handles and process before resuming the child thread.
  if ((fds[0] = bs_proj_wrap_pipe(NULL, in_p)) < 0) { rc = fds[0]; goto fail; }
  in_p = NULL;
  if ((fds[1] = bs_proj_wrap_pipe(out_p, NULL)) < 0) { rc = fds[1]; goto fail; }
  out_p = NULL;
  if (bk_p) {
    if ((fds[2] = bs_proj_wrap_pipe(bk_p, bk_p)) < 0) { rc = fds[2]; goto fail; }
    bk_p = NULL;
  }
  if (tqr_p) {
    if ((fds[3] = bs_proj_wrap_pipe(tqr_p, tpx_p)) < 0) { rc = fds[3]; goto fail; }
    tqr_p = tpx_p = NULL;
  }
  BsProjObj *po = bs_proj_obj_new(BS_OBJ_PROC);
  if (!po) { rc = bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); goto fail; }
  po->proc = proc;
  po->job = job;
  if ((pid_id = bs_proj_insert(po)) < 0) {
    po->proc = po->job = NULL; bs_proj_release(po); rc = pid_id; goto fail;
  }
  proc = job = NULL;
  if (ResumeThread(thread) == (DWORD)-1) {
    rc = bs_proj_winerr(GetLastError());
    (void)bs_proj_proc_wait(pid_id, 0, 2u);
    goto fail;
  }
  bs_proj_close_all((HANDLE[]){thread, in_c, out_c, err_c, bk_c, tqr_c, tpx_c}, 7);
  bs_proj_free_all((void *[]){app, cmd, cwd, env_blk, argv, ab, envv, eb}, 8);
  for (int i = 0; i < 4; i++) out_fds[i] = fds[i];
  return (int64_t)pid_id;
fail:
  if (proc) (void)bs_proj_kill_raw(proc, job);
  for (int i = 0; i < 4; i++) if (fds[i] >= 0) (void)bs_proj_fd_close(fds[i]);
  bs_proj_close_all((HANDLE[]){thread, proc, job, in_p, in_c, out_p, out_c, err_c,
                               bk_p, bk_c, tqr_p, tqr_c, tpx_p, tpx_c}, 14);
  bs_proj_free_all((void *[]){app, cmd, cwd, env_blk, argv, ab, envv, eb}, 8);
  return rc;
}

static inline int32_t bs_proj_pipe_run(const uint8_t *a1_b, uint64_t a1_n,
                                       const uint8_t *a2_b, uint64_t a2_n,
                                       const uint8_t *cwd2_b, uint64_t cwd2_n,
                                       const uint8_t *e1_b, uint64_t e1_n,
                                       const uint8_t *e2_b, uint64_t e2_n,
                                       int32_t t1_ms, int32_t t2_ms,
                                       int32_t *out_codes, uint64_t out_n) {
  if (!out_codes || out_n < 2u) return BS_PERR_INVAL;
  out_codes[0] = out_codes[1] = -2;
  char *b1 = NULL, *b2 = NULL;
  size_t c1 = 0, c2 = 0;
  char **v1 = bs_proj_split_nul(a1_b, a1_n, &b1, &c1);
  char **v2 = bs_proj_split_nul(a2_b, a2_n, &b2, &c2);
  wchar_t *app1 = NULL, *app2 = NULL, *cmd1 = NULL, *cmd2 = NULL, *cwd2 = NULL, *env_blk = NULL;
  HANDLE pr = NULL, pw = NULL, dn = NULL, ef1 = NULL, ef2 = NULL;
  HANDLE p1 = NULL, th1 = NULL, j1 = NULL, p2 = NULL, th2 = NULL, j2 = NULL;
  int32_t rc = BS_PERR_INVAL;
  if (!v1 || c1 == 0 || !v2 || c2 == 0) goto fail;
  if (!(app1 = bs_proj_resolve_app(v1[0], &rc))) goto fail;
  if (!(app2 = bs_proj_resolve_app(v2[0], &rc))) goto fail;
  if (!(cmd1 = bs_proj_build_cmdline(v1, c1, &rc))) goto fail;
  if (!(cmd2 = bs_proj_build_cmdline(v2, c2, &rc))) goto fail;
  if (cwd2_n > 0 && !(cwd2 = bs_proj_cwd_wide(cwd2_b, cwd2_n, &rc))) goto fail;
  if (!(env_blk = bs_proj_build_env(NULL, 0, NULL, NULL, NULL, &rc))) goto fail;
  SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
  if (!CreatePipe(&pr, &pw, &sa, 262144u)) { rc = bs_proj_winerr(GetLastError()); goto fail; }
  if (!(dn = bs_proj_open_nul(GENERIC_READ | GENERIC_WRITE))) {
    rc = bs_proj_winerr(GetLastError()); goto fail;
  }
  if (!(ef1 = e1_n > 0 ? bs_proj_open_stderr(e1_b, e1_n, &rc) : dn)) goto fail;
  if (!(ef2 = e2_n > 0 ? bs_proj_open_stderr(e2_b, e2_n, &rc) : dn)) goto fail;
  if ((rc = bs_proj_launch_suspended(app2, cmd2, cwd2, env_blk, pr, dn, ef2, NULL, 0, &p2, &th2, &j2)))
    goto fail;
  if ((rc = bs_proj_launch_suspended(app1, cmd1, NULL, env_blk, dn, pw, ef1, NULL, 0, &p1, &th1, &j1)))
    goto fail;
  if (ResumeThread(th2) == (DWORD)-1 || ResumeThread(th1) == (DWORD)-1) {
    rc = bs_proj_winerr(GetLastError()); goto fail;
  }
  bs_proj_close_all((HANDLE[]){th1, th2, pr, pw, ef1 != dn ? ef1 : NULL,
                               ef2 != dn ? ef2 : NULL, dn}, 7);
  bs_proj_free_all((void *[]){app1, app2, cmd1, cmd2, cwd2, env_blk, v1, b1, v2, b2}, 10);

  int32_t status = 0, r1 = bs_proj_wait_raw(p1, j1, t1_ms, 0u);
  if (r1 == -1) {
    out_codes[0] = bs_proj_kill_raw(p1, j1);
    out_codes[1] = bs_proj_kill_raw(p2, j2);
    status = -1;
  } else {
    out_codes[0] = r1;
    int32_t r2 = bs_proj_wait_raw(p2, j2, t2_ms, 0u);
    out_codes[1] = r2 == -1 ? bs_proj_kill_raw(p2, j2) : r2;
    if (r2 == -1) status = -2;
  }
  bs_proj_close_all((HANDLE[]){p1, j1, p2, j2}, 4);
  return status;
fail:
  if (p1) (void)bs_proj_kill_raw(p1, j1);
  if (p2) (void)bs_proj_kill_raw(p2, j2);
  bs_proj_close_all((HANDLE[]){th1, th2, p1, j1, p2, j2, pr, pw,
                               ef1 != dn ? ef1 : NULL, ef2 != dn ? ef2 : NULL, dn}, 11);
  bs_proj_free_all((void *[]){app1, app2, cmd1, cmd2, cwd2, env_blk, v1, b1, v2, b2}, 10);
  return rc;
}

#endif // BLOODSHOT_WIN_PROJECT_PROC_H
