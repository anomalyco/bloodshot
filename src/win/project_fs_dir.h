// Directory and file handle operations for src/win/project_fs.h.
#pragma once

#if !defined(_WIN32)
#error "src/win/project_fs_dir.h is Windows-only"
#endif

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
