// Windows media platform layer for bloodshot (src/win/media_shared.h).
//
// The Windows host compiles the Linux reference media sources (src/linux/linear.c,
// linear_seq.c, video.c, exr.c, exr_decode.c) directly with clang-cl against the MSVC C23
// runtime, libav* and zlib. Those sources assume a POSIX host: byte paths, pread/pwrite,
// st_dev/st_ino identity, a 0700 output directory and an atomic rename-without-replace.
// This header supplies the missing pieces once:
//
//   - Paths. Every path crossing the C ABI is UTF-8. It is converted to UTF-16 and opened
//     through the wide Win32 API, so non-ASCII project, plate and frame names work. An
//     absolute path longer than MAX_PATH gets the \\?\ (or \\?\UNC\) prefix; the shared 4096
//     byte budget stays the same as PATH_MAX on Linux.
//   - Positional IO. pread/pwrite become ReadFile/WriteFile with an OVERLAPPED offset on a
//     synchronous handle, so the EXR decoder's lane readers never share a file position.
//     Handles are opened with FILE_FLAG_SEQUENTIAL_SCAN, like posix_fadvise(WILLNEED).
//   - Identity. lstat()'s st_dev/st_ino/st_size/st_mtim/st_ctim become the NTFS volume
//     serial, the file index and the last-write/change times, read from one handle. The
//     sequence cache's dirty-reload check therefore survives an in-place rewrite and a
//     write-atomic rename.
//   - Output directories. A directory is pinned with an open handle (shared read/write but
//     not delete, so it cannot be renamed away), refuses a reparse point (the Windows shape
//     of O_NOFOLLOW), and must not grant write access to Everyone, Authenticated Users or
//     BUILTIN\Users (the Windows shape of the Linux 0700 check).
//   - Output files. The temporary is created with CREATE_NEW inside that directory, flushed,
//     and published with MoveFileExW without MOVEFILE_REPLACE_EXISTING, which never replaces
//     an existing destination. A failed publish deletes the temporary.
//   - Last error. The image, video, EXR and linear modules share a thread-local slot.
//
// HALF samples never use _Float16 conversion here: clang-cl on the MSVC target lowers
// (_Float16)float to __truncsfhf2, which the MSVC runtime does not provide. linear_exr.h's
// bit-exact converters are used for every HALF word on every platform.
//
// Requires kernel32 and advapi32. Every helper is static inline.
#ifndef BLOODSHOT_WIN_MEDIA_SHARED_H
#define BLOODSHOT_WIN_MEDIA_SHARED_H

#if !defined(_WIN32)
#error "src/win/media_shared.h is the Windows media platform layer"
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>

#include <aclapi.h>
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <wchar.h>
#include "../mac/err_shared.h"

// The longest UTF-8 path the media ABI accepts, the same budget as PATH_MAX on Linux.
enum { BS_MEDIA_PATH_MAX = 4096 };
// Enough UTF-16 for the widest UTF-8 path plus the extended-length prefix and terminator.
enum { BS_MEDIA_WIDE_MAX = BS_MEDIA_PATH_MAX + 16 };
// A file's identity and timestamps, lstat()'s stat without the POSIX-only fields.
typedef struct {
  uint64_t size;
  bool regular;
  int64_t mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
} BsMediaStat;
// What the sequence cache compares to decide a frame is still the same picture.
typedef struct {
  uint64_t device, inode, size, usn;
  int64_t mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
} BsMediaFileId;
// A pinned output directory and the UTF-8 path frames are created under.
typedef struct {
  HANDLE handle;
  char path[BS_MEDIA_PATH_MAX];
} BsMediaDir;

// ── last error ────────────────────────────────────────────────────────────────────────────
enum { BS_MEDIA_ERROR_MAX = BS_ERROR_CAP };
typedef struct {
  char text[BS_MEDIA_ERROR_MAX];
} BsMediaErrorSlot;
// One merged thread-local slot across every translation unit that includes this header.
extern _Thread_local BsMediaErrorSlot bs_media_error_slot;

// The C ABI reader (host.blood's HostErr.Media). src/win/image.c owns the slot and reader.
uint64_t bloodshot_media_last_error(uint8_t *out, uint64_t cap);

// Records msg as the media module's last error and returns 0, the failure value the C ABI
// uses. Calling it with NULL clears the slot.
static inline uint64_t bs_media_error(const char *msg) {
  if (!msg) {
    bs_media_error_slot.text[0] = '\0';
    return 0;
  }
  snprintf(bs_media_error_slot.text, sizeof bs_media_error_slot.text, "%s", msg);
  return 0;
}

// Copies the last error (clearing it) into out. A report with no message names the fallback,
// matching the Linux and image modules.
static inline uint64_t bs_media_last_error(uint8_t *out, uint64_t cap) {
  if (!bs_media_error_slot.text[0])
    snprintf(bs_media_error_slot.text, sizeof bs_media_error_slot.text,
             "unsupported Windows media operation");
  size_t n = strnlen(bs_media_error_slot.text, sizeof bs_media_error_slot.text - 1);
  if (n > (size_t)cap) n = (size_t)cap;
  if (out && n) memcpy(out, bs_media_error_slot.text, n);
  bs_media_error_slot.text[0] = '\0';
  return (uint64_t)n;
}

// ── text and paths ────────────────────────────────────────────────────────────────────────
static inline bool bs_media_utf8_to_wide(const char *utf8, wchar_t *out, size_t cap) {
  if (!utf8 || !*utf8 || cap == 0) return false;
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, out, (int)cap);
  return n > 0;
}

static inline bool bs_media_utf8_from_wide(const wchar_t *wide, char *out, size_t cap) {
  if (!wide || !out || cap == 0) return false;
  int n = WideCharToMultiByte(CP_UTF8, 0, wide, -1, out, (int)cap, NULL, NULL);
  return n > 0;
}

static inline bool bs_media_wide_is_absolute(const wchar_t *p) {
  if (!p || !*p) return false;
  if (p[0] == L'\\' || p[0] == L'/') return true;
  return p[1] == L':' && (p[2] == L'\\' || p[2] == L'/');
}

// Adds \\?\ (or \\?\UNC\) to an already absolute path of MAX_PATH or more. The extended form
// never normalizes '.' or '..', so only resolved absolute paths are extended.
static inline bool bs_media_extend_wide(wchar_t *path, size_t cap) {
  size_t len = wcslen(path);
  if (len < 260 || len + 8 >= cap) return len < cap;
  if (!wcsncmp(path, L"\\\\?\\", 4) || !wcsncmp(path, L"\\\\.\\", 4)) return true;
  for (size_t i = 0; i < len; i++)
    if (path[i] == L'/') path[i] = L'\\';
  wchar_t out[BS_MEDIA_WIDE_MAX];
  if (path[0] == L'\\' && path[1] == L'\\') {
    if (len + 8 >= BS_MEDIA_WIDE_MAX) return false;
    memcpy(out, L"\\\\?\\UNC\\", 8 * sizeof(wchar_t));
    memcpy(out + 8, path + 2, (len - 1) * sizeof(wchar_t));
  } else if (path[1] == L':') {
    memcpy(out, L"\\\\?\\", 4 * sizeof(wchar_t));
    memcpy(out + 4, path, (len + 1) * sizeof(wchar_t));
  } else {
    return false;
  }
  memcpy(path, out, (wcslen(out) + 1) * sizeof(wchar_t));
  return true;
}

static inline bool bs_media_path_wide(const char *utf8, wchar_t out[BS_MEDIA_WIDE_MAX]) {
  if (!bs_media_utf8_to_wide(utf8, out, BS_MEDIA_WIDE_MAX)) return false;
  // A long relative path must be resolved before the extended-length prefix, which accepts
  // only rooted, backslash-separated paths.
  if (wcslen(out) >= 260 && !bs_media_wide_is_absolute(out)) {
    wchar_t full[BS_MEDIA_WIDE_MAX];
    DWORD n = GetFullPathNameW(out, BS_MEDIA_WIDE_MAX, full, NULL);
    if (!n || n >= BS_MEDIA_WIDE_MAX) return false;
    memcpy(out, full, ((size_t)n + 1) * sizeof(wchar_t));
  }
  return bs_media_extend_wide(out, BS_MEDIA_WIDE_MAX);
}

// The C ABI only accepts a rooted path: /x, \x, C:\x, C:/x, or a UNC share. The _n form
// validates a slice that is not NUL-terminated, such as one line of a sequence list.
static inline bool bs_media_path_is_absolute_n(const char *p, size_t n) {
  if (!p || !n) return false;
  if (p[0] == '/' || p[0] == '\\') return true;
  return n >= 3 && ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) &&
         p[1] == ':' && (p[2] == '\\' || p[2] == '/');
}

static inline bool bs_media_path_is_absolute(const char *p) {
  return bs_media_path_is_absolute_n(p, p ? strlen(p) : 0);
}

// Appends name to dir with the separator dir already uses (both are accepted by Win32).
static inline bool bs_media_join(const char *dir, size_t dir_len, const char *name, char *out,
                                 size_t cap) {
  if (!dir || !name || !out || !cap) return false;
  size_t n = dir_len;
  if (n + 2 > cap) return false;
  memcpy(out, dir, n);
  if (n && out[n - 1] != '\\' && out[n - 1] != '/') out[n++] = memchr(dir, '\\', dir_len) ? '\\' : '/';
  size_t m = strlen(name);
  if (n + m + 1 > cap) return false;
  memcpy(out + n, name, m + 1);
  return true;
}

static inline bool bs_media_join_path(const char *dir, const char *name, char *out, size_t cap) {
  return dir && bs_media_join(dir, strlen(dir), name, out, cap);
}

// Splits path into its parent directory (which may be ".") and the final name.
static inline bool bs_media_split(const char *path, char *dir, size_t dir_cap, char *name,
                                  size_t name_cap) {
  if (!path || !*path) return false;
  const char *slash = NULL;
  for (const char *q = path; *q; q++)
    if (*q == '\\' || *q == '/') slash = q;
  if (!slash) {
    if (dir_cap < 2 || name_cap <= strlen(path)) return false;
    dir[0] = '.';
    dir[1] = '\0';
    memcpy(name, path, strlen(path) + 1);
    return true;
  }
  size_t n = (size_t)(slash - path);
  if (n == 0) n = 1;                                  // "/name" or "\\name": the root
  else if (n == 2 && path[1] == ':') n = 3;           // "C:\name": keep the drive root
  const char *leaf = slash + 1;
  size_t m = strlen(leaf);
  if (n + 1 > dir_cap || m + 1 > name_cap || !m || !strcmp(leaf, ".") || !strcmp(leaf, ".."))
    return false;
  memcpy(dir, path, n);
  dir[n] = '\0';
  memcpy(name, leaf, m + 1);
  return true;
}

// ── Win32 error text ─────────────────────────────────────────────────────────────────────
static inline const char *bs_media_win32_error(char *out, size_t cap) {
  DWORD code = GetLastError();
  wchar_t wide[512];
  DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, code,
                           0, wide, (DWORD)(sizeof wide / sizeof wide[0]), NULL);
  while (n && (wide[n - 1] == L'\r' || wide[n - 1] == L'\n' || wide[n - 1] == L' ')) wide[--n] = 0;
  if (code == ERROR_SUCCESS) {
    strerror_s(out, cap, errno);
    if (out[0]) return out;
    snprintf(out, cap, "unknown Windows error");
    return out;
  }
  if (!n || !bs_media_utf8_from_wide(wide, out, cap))
    snprintf(out, cap, "Windows error %lu", (unsigned long)code);
  return out;
}

// ── stat and identity ────────────────────────────────────────────────────────────────────
static inline void bs_media_filetime(FILETIME ft, int64_t *sec, int64_t *nsec) {
  uint64_t t = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
  const uint64_t epoch = 116444736000000000ull; // 1970-01-01 in 100 ns units
  if (t < epoch) t = 0;
  else t -= epoch;
  *sec = (int64_t)(t / 10000000ull);
  *nsec = (int64_t)((t % 10000000ull) * 100ull);
}

static inline void bs_media_stat_from_info(HANDLE handle, const BY_HANDLE_FILE_INFORMATION *info,
                                           BsMediaStat *st) {
  st->size = ((uint64_t)info->nFileSizeHigh << 32) | info->nFileSizeLow;
  st->regular = (info->dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0;
  bs_media_filetime(info->ftLastWriteTime, &st->mtime_sec, &st->mtime_nsec);
  // Creation time is immutable across edits. NTFS ChangeTime tracks writes
  // even when a publisher restores both creation time and last-write time.
  FILE_BASIC_INFO basic;
  FILETIME changed = info->ftCreationTime;
  if (GetFileInformationByHandleEx(handle, FileBasicInfo, &basic, sizeof basic))
    memcpy(&changed, &basic.ChangeTime, sizeof changed);
  bs_media_filetime(changed, &st->ctime_sec, &st->ctime_nsec);
}

static inline bool bs_media_fstat(int fd, BsMediaStat *st) {
  if (!st) return false;
  intptr_t raw = _get_osfhandle(fd);
  if (raw == -1) return false;
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle((HANDLE)raw, &info)) return false;
  bs_media_stat_from_info((HANDLE)raw, &info, st);
  return true;
}

// Stats a path, following a reparse point (stat(2) semantics).
static inline bool bs_media_path_stat(const char *path, BsMediaStat *st) {
  wchar_t wide[BS_MEDIA_WIDE_MAX];
  if (!st || !bs_media_path_wide(path, wide)) return false;
  HANDLE h = CreateFileW(wide, FILE_READ_ATTRIBUTES,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                         OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
  if (h == INVALID_HANDLE_VALUE) return false;
  BY_HANDLE_FILE_INFORMATION info;
  bool ok = GetFileInformationByHandle(h, &info) != 0;
  if (ok) bs_media_stat_from_info(h, &info, st);
  CloseHandle(h);
  return ok;
}

static inline bool bs_media_regular_file(const char *path, uint64_t *size) {
  BsMediaStat st;
  if (!bs_media_path_stat(path, &st) || !st.regular) return false;
  if (size) *size = st.size;
  return true;
}

// lstat(2) semantics for the resident cache: the object must be a regular file and a link is
// never followed, so a swapped target is a new identity, not the same picture.
static inline bool bs_media_identity(const char *path, BsMediaFileId *id) {
  wchar_t wide[BS_MEDIA_WIDE_MAX];
  if (!id || !bs_media_path_wide(path, wide)) return false;
  HANDLE h = CreateFileW(wide, FILE_READ_ATTRIBUTES,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                         OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                         NULL);
  if (h == INVALID_HANDLE_VALUE) return false;
  BY_HANDLE_FILE_INFORMATION info;
  bool ok = GetFileInformationByHandle(h, &info) != 0;
  BsMediaStat st;
  if (ok) bs_media_stat_from_info(h, &info, &st);
  // NTFS can coalesce ChangeTime across successive writes in one clock
  // tick. Prefer a journal sequence number when the volume exposes one.
  union {
    USN_RECORD_V2 record;
    uint8_t bytes[4096];
  } journal;
  DWORD length = 0;
  id->usn = 0;
  if (ok && DeviceIoControl(h, FSCTL_READ_FILE_USN_DATA, NULL, 0, &journal,
                            sizeof journal, &length, NULL) &&
      length >= sizeof(USN_RECORD_V2) && journal.record.MajorVersion == 2)
    id->usn = (uint64_t)journal.record.Usn;
  CloseHandle(h);
  if (!ok || (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
    SetLastError(ERROR_CANT_ACCESS_FILE);
    return false;
  }
  id->device = info.dwVolumeSerialNumber;
  id->inode = ((uint64_t)info.nFileIndexHigh << 32) | info.nFileIndexLow;
  id->size = st.size;
  id->mtime_sec = st.mtime_sec;
  id->mtime_nsec = st.mtime_nsec;
  id->ctime_sec = st.ctime_sec;
  id->ctime_nsec = st.ctime_nsec;
  return true;
}

static inline bool bs_media_same_identity(const BsMediaFileId *a, const BsMediaFileId *b) {
  return a && b && !memcmp(a, b, sizeof *a);
}

// ── file IO ──────────────────────────────────────────────────────────────────────────────
static inline bool bs_media_close(int fd);

static inline int bs_media_open_wide(const wchar_t *wide, DWORD access, DWORD share, DWORD flags,
                                     int oflags) {
  HANDLE h = CreateFileW(wide, access, share, NULL, OPEN_EXISTING, flags, NULL);
  if (h == INVALID_HANDLE_VALUE) {
    DWORD code = GetLastError();
    _set_errno(code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND ? ENOENT
               : code == ERROR_ACCESS_DENIED ? EACCES
                                             : EIO);
    return -1;
  }
  int fd = _open_osfhandle((intptr_t)h, oflags | _O_BINARY);
  if (fd < 0) CloseHandle(h);
  return fd;
}

// Opens a regular file for reading. nofollow refuses a symlink or junction like O_NOFOLLOW.
static inline int bs_media_open_read_flags(const char *path, bool nofollow) {
  wchar_t wide[BS_MEDIA_WIDE_MAX];
  if (!bs_media_path_wide(path, wide)) return -1;
  DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN;
  if (nofollow) flags |= FILE_FLAG_OPEN_REPARSE_POINT;
  int fd = bs_media_open_wide(wide, GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, flags,
                              _O_RDONLY);
  if (fd < 0) return -1;
  BsMediaStat st;
  if (!bs_media_fstat(fd, &st) || !st.regular) {
    bs_media_close(fd);
    return -1;
  }
  if (nofollow) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    FILE_ATTRIBUTE_TAG_INFO tag;
    if (h == INVALID_HANDLE_VALUE ||
        !GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof tag) ||
        (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
      bs_media_close(fd);
      SetLastError(ERROR_CANT_ACCESS_FILE);
      return -1;
    }
  }
  return fd;
}

static inline int bs_media_open_read(const char *path) {
  return bs_media_open_read_flags(path, false);
}

static inline int bs_media_open_read_nofollow(const char *path) {
  return bs_media_open_read_flags(path, true);
}

static inline bool bs_media_close(int fd) { return fd >= 0 && _close(fd) == 0; }
static inline bool bs_media_fsync(int fd) { return fd >= 0 && _commit(fd) == 0; }

static inline bool bs_media_pread(int fd, void *dst, size_t n, uint64_t offset) {
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (h == INVALID_HANDLE_VALUE || !dst) return false;
  uint8_t *p = dst;
  while (n) {
    OVERLAPPED ov;
    memset(&ov, 0, sizeof ov);
    ov.Offset = (DWORD)(offset & 0xFFFFFFFFull);
    ov.OffsetHigh = (DWORD)(offset >> 32);
    DWORD want = n > 0x40000000u ? 0x40000000u : (DWORD)n;
    DWORD got = 0;
    if (!ReadFile(h, p, want, &got, &ov) || got == 0) return false;
    p += got;
    offset += got;
    n -= got;
  }
  return true;
}

static inline bool bs_media_pwrite(int fd, const void *src, size_t n, uint64_t offset) {
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (h == INVALID_HANDLE_VALUE || !src) return false;
  const uint8_t *p = src;
  while (n) {
    OVERLAPPED ov;
    memset(&ov, 0, sizeof ov);
    ov.Offset = (DWORD)(offset & 0xFFFFFFFFull);
    ov.OffsetHigh = (DWORD)(offset >> 32);
    DWORD want = n > 0x40000000u ? 0x40000000u : (DWORD)n;
    DWORD sent = 0;
    if (!WriteFile(h, p, want, &sent, &ov) || sent == 0) return false;
    p += sent;
    offset += sent;
    n -= sent;
  }
  return true;
}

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

#endif // BLOODSHOT_WIN_MEDIA_SHARED_H
