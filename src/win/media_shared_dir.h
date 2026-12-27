// Private output-directory ACL and temporary-name helpers for src/win/media_shared.h.
#pragma once

#if !defined(_WIN32)
#error "src/win/media_shared_dir.h is Windows-only"
#endif

// ── output directory ────────────────────────────────────────────────────────────────────
static inline bool bs_media_well_known_write(PSID sid) {
  static const WELL_KNOWN_SID_TYPE kinds[] = {WinWorldSid, WinAuthenticatedUserSid,
                                             WinBuiltinUsersSid};
  for (size_t i = 0; i < sizeof kinds / sizeof *kinds; i++) {
    BYTE known[SECURITY_MAX_SID_SIZE];
    DWORD len = sizeof known;
    if (CreateWellKnownSid(kinds[i], NULL, known, &len) && EqualSid(sid, known)) return true;
  }
  return false;
}

// Builds an explicit DACL granting FILE_ALL_ACCESS only to the current user,
// SYSTEM, and BUILTIN\Administrators. Caller frees *dacl_out with LocalFree.
static inline bool bs_media_build_private_dacl(PACL *dacl_out, bool inherit_children) {
  if (!dacl_out) { SetLastError(ERROR_INVALID_PARAMETER); return false; }
  *dacl_out = NULL;
  HANDLE tok = NULL;
  if (!OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &tok) &&
      (GetLastError() != ERROR_NO_TOKEN ||
       !OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)))
    return false;
  alignas(TOKEN_USER) BYTE stack_buf[sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE];
  TOKEN_USER *tu = (TOKEN_USER *)stack_buf;
  void *heap_buf = NULL;
  DWORD need = 0;
  if (!GetTokenInformation(tok, TokenUser, tu, (DWORD)sizeof stack_buf, &need)) {
    DWORD err = GetLastError();
    if (err == ERROR_INSUFFICIENT_BUFFER && need) {
      heap_buf = malloc(need);
      tu = (TOKEN_USER *)heap_buf;
      err = !heap_buf ? ERROR_NOT_ENOUGH_MEMORY
            : GetTokenInformation(tok, TokenUser, tu, need, &need) ? ERROR_SUCCESS : GetLastError();
    }
    if (err != ERROR_SUCCESS) { free(heap_buf); CloseHandle(tok); SetLastError(err); return false; }
  }
  CloseHandle(tok);
  alignas(DWORD) BYTE sys_sid[SECURITY_MAX_SID_SIZE], adm_sid[SECURITY_MAX_SID_SIZE];
  DWORD sys_len = sizeof sys_sid, adm_len = sizeof adm_sid;
  if (!tu->User.Sid || !IsValidSid(tu->User.Sid) ||
      !CreateWellKnownSid(WinLocalSystemSid, NULL, sys_sid, &sys_len) ||
      !CreateWellKnownSid(WinBuiltinAdministratorsSid, NULL, adm_sid, &adm_len)) {
    DWORD err = GetLastError();
    free(heap_buf);
    SetLastError(err ? err : ERROR_INVALID_SID);
    return false;
  }
  PSID sids[3] = {tu->User.Sid, (PSID)sys_sid, (PSID)adm_sid};
  EXPLICIT_ACCESS_W ea[3] = {0};
  DWORD inh = inherit_children ? (CONTAINER_INHERIT_ACE | OBJECT_INHERIT_ACE) : NO_INHERITANCE;
  ULONG count = 0;
  for (size_t i = 0; i < 3; i++) {
    bool dup = false;
    for (ULONG j = 0; j < count; j++)
      if (EqualSid(sids[i], (PSID)ea[j].Trustee.ptstrName)) dup = true;
    if (dup) continue;
    ea[count].grfAccessPermissions = FILE_ALL_ACCESS;
    ea[count].grfAccessMode = GRANT_ACCESS;
    ea[count].grfInheritance = inh;
    ea[count].Trustee.TrusteeForm = TRUSTEE_IS_SID;
    ea[count].Trustee.TrusteeType = i == 0 ? TRUSTEE_IS_USER : TRUSTEE_IS_WELL_KNOWN_GROUP;
    ea[count++].Trustee.ptstrName = (LPWSTR)sids[i];
  }
  PACL dacl = NULL;
  DWORD rc = SetEntriesInAclW(count, ea, NULL, &dacl);
  free(heap_buf);
  if (rc != ERROR_SUCCESS || !dacl) { SetLastError(rc ? rc : ERROR_ACCESS_DENIED); return false; }
  *dacl_out = dacl;
  return true;
}

// Initializes SECURITY_ATTRIBUTES with SE_DACL_PROTECTED so new objects never
// briefly inherit broad ACEs such as Authenticated Users:(M).
static inline bool bs_media_private_sa_init(SECURITY_DESCRIPTOR *sd, SECURITY_ATTRIBUTES *sa,
                                            PACL dacl, BOOL inherit_handle) {
  if (!sd || !sa || !dacl) { SetLastError(ERROR_INVALID_PARAMETER); return false; }
  if (!InitializeSecurityDescriptor(sd, SECURITY_DESCRIPTOR_REVISION) ||
      !SetSecurityDescriptorDacl(sd, TRUE, dacl, FALSE) ||
      !SetSecurityDescriptorControl(sd, SE_DACL_PROTECTED, SE_DACL_PROTECTED))
    return false;
  *sa = (SECURITY_ATTRIBUTES){sizeof *sa, sd, inherit_handle};
  return true;
}

// Creates a private directory (0700 equivalent) with an explicit current-user +
// SYSTEM + Administrators DACL and PROTECTED_DACL_SECURITY_INFORMATION, blocking
// default NTFS/ReFS secondary-volume Authenticated Users:(M) inheritance.
static inline bool bs_media_dir_create_private_wide(const wchar_t *wide) {
  if (!wide || !*wide) { SetLastError(ERROR_INVALID_PARAMETER); return false; }
  PACL dacl = NULL;
  SECURITY_DESCRIPTOR sd;
  SECURITY_ATTRIBUTES sa;
  if (!bs_media_build_private_dacl(&dacl, true)) return false;
  if (!bs_media_private_sa_init(&sd, &sa, dacl, FALSE) || !CreateDirectoryW(wide, &sa)) {
    DWORD err = GetLastError();
    LocalFree(dacl);
    SetLastError(err);
    return false;
  }
  HANDLE h = CreateFileW(wide, WRITE_DAC | READ_CONTROL | FILE_READ_ATTRIBUTES,
                         FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                         FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  DWORD err = h == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
  if (h != INVALID_HANDLE_VALUE) {
    BY_HANDLE_FILE_INFORMATION info;
    if (!GetFileInformationByHandle(h, &info) ||
        !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
      err = ERROR_ACCESS_DENIED;
    } else {
      err = SetSecurityInfo(h, SE_FILE_OBJECT,
                            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                            NULL, NULL, dacl, NULL);
    }
    CloseHandle(h);
  }
  LocalFree(dacl);
  if (err != ERROR_SUCCESS) { RemoveDirectoryW(wide); SetLastError(err); return false; }
  return true;
}

static inline bool bs_media_dir_create_private(const char *path) {
  wchar_t wide[BS_MEDIA_WIDE_MAX], full[BS_MEDIA_WIDE_MAX];
  if (!bs_media_utf8_to_wide(path, wide, BS_MEDIA_WIDE_MAX)) {
    SetLastError(ERROR_INVALID_PARAMETER);
    return false;
  }
  // CreateDirectoryW caps unprefixed paths at 248 UTF-16 code units (including resolved cwd).
  if (wcsncmp(wide, L"\\\\?\\", 4) && wcsncmp(wide, L"\\\\.\\", 4)) {
    DWORD n = GetFullPathNameW(wide, BS_MEDIA_WIDE_MAX, full, NULL);
    if (!n || n >= BS_MEDIA_WIDE_MAX - 8) {
      if (n) SetLastError(ERROR_FILENAME_EXCED_RANGE);
      return false;
    }
    if (n >= 240 && (!wcsncmp(full, L"\\\\?\\", 4) || !wcsncmp(full, L"\\\\.\\", 4))) {
      memcpy(wide, full, ((size_t)n + 1) * sizeof(wchar_t));
    } else if (n >= 240 && full[0] == L'\\' && full[1] == L'\\') {
      memcpy(wide, L"\\\\?\\UNC\\", 8 * sizeof(wchar_t));
      memcpy(wide + 8, full + 2, ((size_t)n - 1) * sizeof(wchar_t));
    } else if (n >= 240 && full[1] == L':') {
      memcpy(wide, L"\\\\?\\", 4 * sizeof(wchar_t));
      memcpy(wide + 4, full, ((size_t)n + 1) * sizeof(wchar_t));
    } else if (n >= 240) { SetLastError(ERROR_INVALID_NAME); return false; }
  }
  return bs_media_dir_create_private_wide(wide);
}

// A directory is private when no broad principal holds a write right on it: the Windows
// equivalent of st_mode & 077 == 0 under the caller's uid.
static inline bool bs_media_dir_private(const BsMediaDir *dir) {
  if (!dir || !dir->handle || dir->handle == INVALID_HANDLE_VALUE) return false;
  PSECURITY_DESCRIPTOR sd = NULL;
  PACL dacl = NULL;
  if (GetSecurityInfo(dir->handle, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, NULL, NULL, &dacl,
                      NULL, &sd) != ERROR_SUCCESS)
    return false;
  bool ok = dacl != NULL;
  const DWORD write_mask = FILE_WRITE_DATA | FILE_APPEND_DATA | FILE_WRITE_EA |
                           FILE_WRITE_ATTRIBUTES | DELETE | WRITE_DAC | WRITE_OWNER |
                           GENERIC_WRITE | GENERIC_ALL;
  for (WORD i = 0; ok && dacl && i < dacl->AceCount; i++) {
    LPVOID raw = NULL;
    if (!GetAce(dacl, i, &raw)) {
      ok = false;
      break;
    }
    ACE_HEADER *head = (ACE_HEADER *)raw;
    if (head->AceType != ACCESS_ALLOWED_ACE_TYPE) continue;
    ACCESS_ALLOWED_ACE *ace = (ACCESS_ALLOWED_ACE *)raw;
    if (!(ace->Mask & write_mask) || !bs_media_well_known_write((PSID)&ace->SidStart)) continue;
    ok = false;
  }
  if (sd) LocalFree(sd);
  return ok;
}

static inline bool bs_media_dir_open(const char *path, BsMediaDir *dir) {
  if (!dir || !path || !*path) return false;
  memset(dir, 0, sizeof *dir);
  wchar_t wide[BS_MEDIA_WIDE_MAX];
  if (!bs_media_utf8_to_wide(path, wide, BS_MEDIA_WIDE_MAX)) return false;
  if (!bs_media_wide_is_absolute(wide)) {
    wchar_t full[BS_MEDIA_WIDE_MAX];
    DWORD n = GetFullPathNameW(wide, BS_MEDIA_WIDE_MAX, full, NULL);
    if (!n || n >= BS_MEDIA_WIDE_MAX) return false;
    memcpy(wide, full, ((size_t)n + 1) * sizeof(wchar_t));
  }
  if (!bs_media_extend_wide(wide, BS_MEDIA_WIDE_MAX)) return false;
  HANDLE h = CreateFileW(wide, FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | READ_CONTROL,
                         FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                         FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  if (h == INVALID_HANDLE_VALUE) return false;
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(h, &info) || !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
      !bs_media_utf8_from_wide(wide, dir->path, sizeof dir->path)) {
    CloseHandle(h);
    SetLastError(ERROR_DIRECTORY);
    return false;
  }
  dir->handle = h;
  return true;
}

static inline void bs_media_dir_close(BsMediaDir *dir) {
  if (!dir) return;
  if (dir->handle && dir->handle != INVALID_HANDLE_VALUE) CloseHandle(dir->handle);
  memset(dir, 0, sizeof *dir);
}

static inline bool bs_media_dir_join(const BsMediaDir *dir, const char *name, char *out,
                                     size_t cap) {
  return dir && bs_media_join_path(dir->path, name, out, cap);
}

// Creates name inside the pinned directory, failing if it already exists, and returns a CRT fd.
static inline int bs_media_dir_create_exclusive(const BsMediaDir *dir, const char *name) {
  char full[BS_MEDIA_PATH_MAX];
  wchar_t wide[BS_MEDIA_WIDE_MAX];
  if (!bs_media_dir_join(dir, name, full, sizeof full) || !bs_media_path_wide(full, wide))
    return -1;
  HANDLE h = CreateFileW(wide, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
  if (h == INVALID_HANDLE_VALUE) return -1;
  int fd = _open_osfhandle((intptr_t)h, _O_RDWR | _O_BINARY);
  if (fd < 0) CloseHandle(h);
  return fd;
}

// Publishes temp as name without ever replacing an existing destination.
static inline bool bs_media_dir_publish_exclusive(const BsMediaDir *dir, const char *temp,
                                                  const char *name) {
  char from[BS_MEDIA_PATH_MAX], to[BS_MEDIA_PATH_MAX];
  wchar_t from_wide[BS_MEDIA_WIDE_MAX], to_wide[BS_MEDIA_WIDE_MAX];
  if (!bs_media_dir_join(dir, temp, from, sizeof from) ||
      !bs_media_dir_join(dir, name, to, sizeof to) ||
      !bs_media_path_wide(from, from_wide) || !bs_media_path_wide(to, to_wide))
    return false;
  return MoveFileExW(from_wide, to_wide, 0) != 0;
}

static inline void bs_media_dir_unlink(const BsMediaDir *dir, const char *name) {
  char full[BS_MEDIA_PATH_MAX];
  wchar_t wide[BS_MEDIA_WIDE_MAX];
  if (bs_media_dir_join(dir, name, full, sizeof full) && bs_media_path_wide(full, wide))
    DeleteFileW(wide);
}

// ── temporary names ─────────────────────────────────────────────────────────────────────
static inline uint32_t bs_media_random32(void) {
  static volatile LONG64 counter = 0;
  LARGE_INTEGER qpc;
  FILETIME ft;
  QueryPerformanceCounter(&qpc);
  GetSystemTimeAsFileTime(&ft);
  uint64_t v = (uint64_t)InterlockedIncrement64(&counter) * 0x9E3779B97F4A7C15ull;
  v ^= (uint64_t)qpc.QuadPart;
  v ^= ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
  v ^= (uint64_t)GetCurrentProcessId() << 32;
  v ^= (uint64_t)GetCurrentThreadId();
  v ^= v >> 29;
  v *= 0xBF58476D1CE4E5B9ull;
  v ^= v >> 32;
  return (uint32_t)v;
}

// The same shape the macOS and Linux writers use, for a hidden sibling of the destination.
static inline void bs_media_temp_name(char *out, size_t cap) {
  snprintf(out, cap, ".bm-exr-%08x%08x.tmp", (unsigned)bs_media_random32(),
           (unsigned)bs_media_random32());
}
