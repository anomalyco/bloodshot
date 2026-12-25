// The canvas lends the device. The dispatcher, texture layout, bake and
// shader compiler are shared with Linux. Only the OS boundary lives here.
#include "stamp.h"
#include <fcntl.h>
#include <io.h>
#include <wchar.h>
#include <windows.h>

extern bool bs_win_wgpu(WGPUDevice *device, WGPUQueue *queue);

Compute *bs_compute(void) {
  static _Thread_local Compute g;
  g.error[0] = 0;
  if (!g.device && (!bs_win_wgpu(&g.device, &g.queue) || !g.device || !g.queue)) {
    g.device = NULL;
    snprintf(g.error, sizeof g.error, "custom shader: cannot borrow the Windows canvas device");
  }
  return &g;
}

// The UCRT tmpfile() can require access to the root of the current drive.
// The inherited streams carry packed binary SPIR-V, including NUL and 0x1a.
static bool temp_path(WCHAR *path) {
  WCHAR dir[MAX_PATH];
  DWORD n = GetTempPathW(MAX_PATH, dir);
  return n && n < MAX_PATH && GetTempFileNameW(dir, L"bms", 0, path);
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

bool bs_win_glslc(const char *name, FILE *in, FILE *out, FILE *err) {
  STARTUPINFOW si = {0};
  si.cb = sizeof si;
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = (HANDLE)_get_osfhandle(_fileno(in));
  si.hStdOutput = (HANDLE)_get_osfhandle(_fileno(out));
  si.hStdError = (HANDLE)_get_osfhandle(_fileno(err));
  WCHAR cmd[] = L"glslc -x hlsl -fshader-stage=compute -fentry-point=main -O -o - -";
  PROCESS_INFORMATION pi;
  if (!CreateProcessW(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi))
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
  if (!read) return stamp_error("stamp: Windows shader compiler needs glslc");
  char msg[2048];
  snprintf(msg, sizeof msg, "shader compile error: %s: %s", name, detail);
  return stamp_error(msg);
}
