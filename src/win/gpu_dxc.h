// Absolute-path dxcompiler.dll discovery for the Windows D3D12 wgpu backend.
// Included only by src/win/gpu.h after <windows.h> and BS_MEDIA_WIDE_MAX.
#pragma once

static bool win_try_dxc_dir(const wchar_t *dir, size_t len, char *out, size_t cap) {
  if (!dir || !out || cap < 2) return false;
  if (len >= 2 && dir[0] == L'"' && dir[len - 1] == L'"') { dir++; len -= 2; }
  // Require an absolute drive or UNC path so a relative PATH entry or the
  // current working directory cannot redirect dxcompiler.dll loading.
  bool drive = len >= 3 &&
               ((dir[0] >= L'A' && dir[0] <= L'Z') || (dir[0] >= L'a' && dir[0] <= L'z')) &&
               dir[1] == L':' && (dir[2] == L'\\' || dir[2] == L'/');
  bool unc = len >= 3 && dir[0] == L'\\' && dir[1] == L'\\' &&
             dir[2] != L'\\' && dir[2] != L'/';
  if (!drive && !unc) return false;
  while (len > 0 && (dir[len - 1] == L'\\' || dir[len - 1] == L'/')) len--;
  if (len < 2) return false;
  static const wchar_t name[] = L"\\dxcompiler.dll";
  size_t name_len = sizeof name / sizeof name[0] - 1;
  if (len > BS_MEDIA_WIDE_MAX - 1 - name_len) return false;
  wchar_t full[BS_MEDIA_WIDE_MAX];
  memcpy(full, dir, len * sizeof(wchar_t));
  memcpy(full + len, name, (name_len + 1) * sizeof(wchar_t));
  DWORD attr = GetFileAttributesW(full);
  if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY)) return false;
  int dst_cap = cap > (size_t)INT_MAX ? INT_MAX : (int)cap;
  return WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, full, -1, out, dst_cap, NULL, NULL) > 1;
}
static bool win_find_dxc(char *out, size_t cap) {
  wchar_t buf[BS_MEDIA_WIDE_MAX];
  DWORD n = GetModuleFileNameW(NULL, buf, BS_MEDIA_WIDE_MAX);
  if (n > 0 && n < BS_MEDIA_WIDE_MAX) {
    size_t d = n;
    while (d > 0 && buf[d - 1] != L'\\' && buf[d - 1] != L'/') d--;
    if (d > 0 && win_try_dxc_dir(buf, d, out, cap)) return true;
  }
  n = GetSystemDirectoryW(buf, BS_MEDIA_WIDE_MAX);
  if (n > 0 && n < BS_MEDIA_WIDE_MAX && win_try_dxc_dir(buf, n, out, cap)) return true;
  DWORD need = GetEnvironmentVariableW(L"PATH", NULL, 0);
  if (need <= 1) return false;
  wchar_t *env = malloc((size_t)need * sizeof *env);
  if (!env) return false;
  DWORD got = GetEnvironmentVariableW(L"PATH", env, need);
  bool found = false;
  if (got > 0 && got < need) {
    for (const wchar_t *p = env, *end = env + got; p < end && !found;) {
      const wchar_t *semi = p;
      while (semi < end && *semi != L';') semi++;
      found = win_try_dxc_dir(p, (size_t)(semi - p), out, cap);
      p = semi < end ? semi + 1 : end;
    }
  }
  free(env);
  return found;
}
