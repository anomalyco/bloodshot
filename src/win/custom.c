// The canvas lends the device. The dispatcher, texture layout, bake and
// shader compiler are shared with Linux. Only the OS boundary lives here.
#include "stamp.h"
#include <fcntl.h>
#include <io.h>
#include <stdlib.h>
#include <wchar.h>
#include <windows.h>
#include "exec_path.h"

extern bool bs_win_wgpu_borrow(WGPUInstance *instance, WGPUDevice *device,
                               WGPUQueue *queue, bool *software, char *adapter,
                               size_t adapter_cap, char *error,
                               size_t error_cap);

Compute *bs_compute(void) {
  static _Thread_local Compute g;
  if (g.device && g.queue) {
    g.error[0] = 0;
    return &g;
  }
  g = (Compute){.software = true};
  char reason[1024] = {0};
  if (!bs_win_wgpu_borrow(&g.instance, &g.device, &g.queue, &g.software,
                          g.adapter, sizeof g.adapter, reason, sizeof reason) ||
      !g.device || !g.queue) {
    g = (Compute){.software = true};
    snprintf(g.error, sizeof g.error, "%s",
             reason[0] ? reason : "cannot borrow the Windows canvas device");
  }
  return &g;
}

// The UCRT tmpfile() can require access to the root of the current drive.
// The inherited streams carry packed binary SPIR-V, including NUL and 0x1a.
static bool temp_path(WCHAR *path) {
  WCHAR dir[MAX_PATH];
  DWORD n = GetTempPathW(MAX_PATH, dir);
  return n && n <= MAX_PATH - 14 && GetTempFileNameW(dir, L"bms", 0, path);
}
FILE *bs_win_scratch(void) {
  WCHAR path[MAX_PATH];
  if (!temp_path(path)) return NULL;
  SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
  HANDLE h = CreateFileW(path, GENERIC_READ | GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, TRUNCATE_EXISTING,
                         FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
  if (h == INVALID_HANDLE_VALUE) {
    DeleteFileW(path);
    return NULL;
  }
  int fd = _open_osfhandle((intptr_t)h, _O_BINARY | _O_RDWR);
  if (fd == -1) {
    CloseHandle(h);
    return NULL;
  }
  FILE *file = _fdopen(fd, "w+b");
  if (!file) _close(fd);
  return file;
}

static HANDLE stream_handle(FILE *file) {
  if (!file) return INVALID_HANDLE_VALUE;
  int fd = _fileno(file);
  if (fd < 0) return INVALID_HANDLE_VALUE;
  intptr_t raw = _get_osfhandle(fd);
  return raw == -1 ? INVALID_HANDLE_VALUE : (HANDLE)raw;
}

bool bs_win_glslc(const char *name, FILE *in, FILE *out, FILE *err) {
  HANDLE h_in = stream_handle(in);
  HANDLE h_out = stream_handle(out);
  HANDLE h_err = stream_handle(err);
  if (h_in == INVALID_HANDLE_VALUE || h_out == INVALID_HANDLE_VALUE ||
      h_err == INVALID_HANDLE_VALUE)
    return stamp_error("stamp: invalid compiler stream handle");
  if (fflush(in) != 0)
    return stamp_error("stamp: compiler input");
  STARTUPINFOW si = {0};
  si.cb = sizeof si;
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = h_in;
  si.hStdOutput = h_out;
  si.hStdError = h_err;
  wchar_t *exe = (wchar_t *)malloc(BS_WIN_EXEC_PATH_CAP * sizeof *exe);
  if (!exe) return stamp_error("stamp: cannot start glslc for the Windows shader compiler");
  WCHAR cmd[] = L"glslc -x hlsl -fshader-stage=compute -fentry-point=main -O -o - -";
  PROCESS_INFORMATION pi = {0};
  bool started = bs_win_find_exe(L"glslc.exe", exe, BS_WIN_EXEC_PATH_CAP) &&
                 CreateProcessW(exe, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
  free(exe);
  if (!started)
    return stamp_error("stamp: cannot start glslc for the Windows shader compiler");
  DWORD status = 1;
  DWORD wait = WaitForSingleObject(pi.hProcess, 15000);
  bool timed_out = wait == WAIT_TIMEOUT;
  if (timed_out) {
    TerminateProcess(pi.hProcess, 1);
    WaitForSingleObject(pi.hProcess, 1000);
  }
  bool finished = wait == WAIT_OBJECT_0 && GetExitCodeProcess(pi.hProcess, &status);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  if (finished && status == 0) {
    rewind(out);
    return true;
  }
  if (timed_out) return stamp_error("stamp: shader compiler timed out after 15s");
  rewind(err);
  char detail[1601];
  size_t read = fread(detail, 1, sizeof detail - 1, err);
  detail[read] = 0;
  char msg[2048];
  if (!read) {
    if (finished)
      snprintf(msg, sizeof msg, "stamp: glslc exited with status %lu",
               (unsigned long)status);
    else
      snprintf(msg, sizeof msg, "stamp: glslc failed to report an exit status");
    return stamp_error(msg);
  }
  if (name && *name)
    snprintf(msg, sizeof msg, "shader compile error: %s: %s", name, detail);
  else
    snprintf(msg, sizeof msg, "shader compile error: %s", detail);
  return stamp_error(msg);
}
