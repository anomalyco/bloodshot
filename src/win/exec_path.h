// Windows executable resolution without searching the current working directory
// or relative PATH entries. Mirrors win_find_dxc in src/win/gpu.h.
#ifndef BLOODSHOT_WIN_EXEC_PATH_H
#define BLOODSHOT_WIN_EXEC_PATH_H

#if !defined(_WIN32)
#error "src/win/exec_path.h is Windows-only"
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>

enum { BS_WIN_EXEC_PATH_CAP = 32768u };

static inline bool bs_win_is_fully_qualified(const wchar_t *path, size_t len) {
  if (!path || len < 3u) return false;
  bool drive = ((path[0] >= L'A' && path[0] <= L'Z') || (path[0] >= L'a' && path[0] <= L'z')) &&
               path[1] == L':' && (path[2] == L'\\' || path[2] == L'/');
  bool unc = path[0] == L'\\' && path[1] == L'\\' && path[2] != L'\\' && path[2] != L'/';
  return drive || unc;
}

static inline bool bs_win_is_file(const wchar_t *path) {
  DWORD attr = GetFileAttributesW(path);
  return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0u;
}

static inline bool bs_win_try_dir_file(const wchar_t *dir, size_t dir_len, const wchar_t *name,
                                        size_t name_len, const wchar_t *ext, size_t ext_len,
                                        wchar_t *out, size_t cap) {
  if (!dir || !name || !out || name_len == 0u || cap < 2u) return false;
  if (dir_len >= 2u && dir[0] == L'"' && dir[dir_len - 1u] == L'"') {
    dir++;
    dir_len -= 2u;
  }
  if (!bs_win_is_fully_qualified(dir, dir_len)) return false;
  if (wmemchr(dir, L'"', dir_len) != NULL) return false;
  while (dir_len > 0u && (dir[dir_len - 1u] == L'\\' || dir[dir_len - 1u] == L'/')) dir_len--;
  if (dir_len < 2u) return false;
  if (dir_len >= cap || name_len >= cap - dir_len - 1u ||
      ext_len >= cap - dir_len - 1u - name_len) {
    return false;
  }
  for (size_t i = 0u; i < dir_len; i++) out[i] = dir[i] == L'/' ? L'\\' : dir[i];
  out[dir_len] = L'\\';
  memcpy(out + dir_len + 1u, name, name_len * sizeof(wchar_t));
  if (ext_len > 0u) memcpy(out + dir_len + 1u + name_len, ext, ext_len * sizeof(wchar_t));
  out[dir_len + 1u + name_len + ext_len] = L'\0';
  return bs_win_is_file(out);
}

// Resolves a bare executable name (no path separator or drive colon) across
// System32 and fully-qualified PATH entries. Never searches cwd or relative
// PATH entries. Appends ".exe" when name contains no period.
static inline bool bs_win_find_exe(const wchar_t *name, wchar_t *out, size_t cap) {
  if (!out || cap < 2u) return false;
  out[0] = L'\0';
  if (!name || !name[0]) return false;
  size_t name_len = 0u;
  bool has_dot = false;
  for (const wchar_t *p = name; *p; p++, name_len++) {
    if (*p == L'\\' || *p == L'/' || *p == L':' || *p == L'"') return false;
    if (*p == L'.') has_dot = true;
  }
  if (wcscmp(name, L".") == 0 || wcscmp(name, L"..") == 0) return false;
  const wchar_t *ext = has_dot ? L"" : L".exe";
  size_t ext_len = has_dot ? 0u : 4u;

  wchar_t *sys = (wchar_t *)malloc(BS_WIN_EXEC_PATH_CAP * sizeof(wchar_t));
  if (sys) {
    UINT sn = GetSystemDirectoryW(sys, BS_WIN_EXEC_PATH_CAP);
    bool in_sys = sn > 0u && sn < BS_WIN_EXEC_PATH_CAP &&
                  bs_win_try_dir_file(sys, (size_t)sn, name, name_len, ext, ext_len, out, cap);
    free(sys);
    if (in_sys) return true;
  }

  DWORD need = GetEnvironmentVariableW(L"PATH", NULL, 0u);
  if (need <= 1u) { out[0] = L'\0'; return false; }
  wchar_t *env = (wchar_t *)malloc((size_t)need * sizeof(wchar_t));
  if (!env) { out[0] = L'\0'; return false; }
  DWORD got = GetEnvironmentVariableW(L"PATH", env, need);
  bool found = false;
  if (got > 0u && got < need) {
    for (const wchar_t *p = env, *end = env + got; p < end && !found;) {
      bool in_quote = false;
      const wchar_t *semi = p;
      while (semi < end && (in_quote || *semi != L';')) {
        if (*semi == L'"') in_quote = !in_quote;
        semi++;
      }
      found = bs_win_try_dir_file(p, (size_t)(semi - p), name, name_len, ext, ext_len, out, cap);
      p = semi < end ? semi + 1 : end;
    }
  }
  free(env);
  if (!found) out[0] = L'\0';
  return found;
}

static inline bool bs_win_check_exe_inplace(wchar_t *out, size_t len, size_t cap) {
  if (len == 0u || len >= cap) return false;
  if (bs_win_is_file(out)) return true;
  size_t base = len;
  while (base > 0u && out[base - 1u] != L'\\') base--;
  if (base == len || wmemchr(out + base, L'.', len - base) != NULL) return false;
  if (4u >= cap - len) return false;
  memcpy(out + len, L".exe", 5u * sizeof(wchar_t));
  return bs_win_is_file(out);
}

// Resolves argv[0] to an absolute lpApplicationName for CreateProcessW.
// Bare names go through bs_win_find_exe (never cwd). Fully-qualified paths are
// used directly, and explicit relative paths containing a separator (such as
// "target\\film.exe") are converted with GetFullPathNameW; drive-relative
// ("C:foo") and root-relative ("\\foo") paths are rejected.
static inline bool bs_win_resolve_exe(const wchar_t *prog, wchar_t *out, size_t cap) {
  if (!out || cap < 2u) return false;
  out[0] = L'\0';
  if (!prog || !prog[0]) return false;
  size_t len = 0u;
  bool has_sep = false, has_colon = false;
  for (const wchar_t *p = prog; *p; p++, len++) {
    if (*p == L'"') return false;
    if (*p == L'\\' || *p == L'/') has_sep = true;
    if (*p == L':') has_colon = true;
  }
  if (!has_sep && !has_colon) return bs_win_find_exe(prog, out, cap);
  if (bs_win_is_fully_qualified(prog, len)) {
    if (len >= cap) return false;
    for (size_t i = 0u; i < len; i++) out[i] = prog[i] == L'/' ? L'\\' : prog[i];
    out[len] = L'\0';
    if (bs_win_check_exe_inplace(out, len, cap)) return true;
    out[0] = L'\0';
    return false;
  }
  if (has_colon || prog[0] == L'\\' || prog[0] == L'/') return false;
  DWORD dcap = cap > BS_WIN_EXEC_PATH_CAP ? (DWORD)BS_WIN_EXEC_PATH_CAP : (DWORD)cap;
  DWORD n = GetFullPathNameW(prog, dcap, out, NULL);
  if (n > 0u && n < dcap && bs_win_check_exe_inplace(out, (size_t)n, cap)) return true;
  out[0] = L'\0';
  return false;
}

#endif // BLOODSHOT_WIN_EXEC_PATH_H
