// Bounded, binary PGM stream for track_points. One decoder per CLI thread.
// Use an overlapped inbound named pipe with a synchronous inherited write
// handle so bloodshot_track_read blocks with an exact 120 s timeout instead
// of polling PeekNamedPipe + Sleep(1).
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

static volatile LONG64 pipe_serial;
static _Thread_local HANDLE reader, wake, process;

static BOOL create_overlapped_pipe(HANDLE *out_read, HANDLE *out_write,
                                   SECURITY_ATTRIBUTES *write_sa, DWORD size) {
    wchar_t name[128];
    LONG64 seq = InterlockedIncrement64(&pipe_serial);
    if (swprintf(name, 128, L"\\\\.\\pipe\\bloodshot-track-%lu-%lu-%lld",
                 (unsigned long)GetCurrentProcessId(),
                 (unsigned long)GetCurrentThreadId(), (long long)seq) < 0) return FALSE;
    HANDLE rd = CreateNamedPipeW(
        name, PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
        1, size, size, 0, NULL);
    if (rd == INVALID_HANDLE_VALUE) return FALSE;
    HANDLE wr = CreateFileW(name, GENERIC_WRITE, 0, write_sa, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    if (wr == INVALID_HANDLE_VALUE) {
        CloseHandle(rd);
        return FALSE;
    }
    HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!ev) {
        CloseHandle(wr);
        CloseHandle(rd);
        return FALSE;
    }
    wake = ev;
    *out_read = rd;
    *out_write = wr;
    return TRUE;
}

uint64_t bloodshot_track_close(uint64_t complete) {
    if (reader) CloseHandle(reader);
    if (wake) CloseHandle(wake);
    reader = NULL;
    wake = NULL;
    if (!process) return 1;
    DWORD code = 1;
    if (!complete || WaitForSingleObject(process, 5000) != WAIT_OBJECT_0) {
        TerminateProcess(process, 1);
        WaitForSingleObject(process, 5000);
    } else {
        GetExitCodeProcess(process, &code);
    }
    CloseHandle(process);
    process = NULL;
    return code == 0;
}

// Double any trailing backslashes before the closing quote so Windows CRT argv
// parsing preserves them literally instead of escaping the quote delimiter.
static BOOL escape_trailing_backslashes(wchar_t *name, size_t len, size_t cap) {
    size_t trailing = 0;
    while (trailing < len && name[len - 1 - trailing] == L'\\') trailing++;
    if (len + trailing >= cap) return FALSE;
    for (size_t i = 0; i < trailing; i++) name[len + i] = L'\\';
    name[len + trailing] = 0;
    return TRUE;
}

uint64_t bloodshot_track_open(const uint8_t *path, uint64_t len, uint64_t first, uint64_t end) {
    enum { BUF_CAP = 32768 };
    if (!path || !len || len >= BUF_CAP || reader || first >= end) return 0;
    wchar_t *buf = malloc(3u * (size_t)BUF_CAP * sizeof(wchar_t));
    if (!buf) return 0;
    wchar_t *name = buf;
    wchar_t *cmd = buf + BUF_CAP;
    wchar_t *exe = buf + 2u * BUF_CAP;
    uint64_t ret = 0;
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)len,
                                name, BUF_CAP - 1);
    if (n <= 0 || wmemchr(name, 0, (size_t)n) || wmemchr(name, L'"', (size_t)n)) goto done;
    if (!escape_trailing_backslashes(name, (size_t)n, BUF_CAP)) goto done;
    DWORD size = SearchPathW(NULL, L"ffmpeg.exe", NULL, BUF_CAP, exe, NULL);
    if (!size || size >= BUF_CAP) goto done;
    if (swprintf(cmd, BUF_CAP,
                 L"ffmpeg.exe -nostdin -v error -xerror -protocol_whitelist file -noautorotate -i \"%ls\" "
                 L"-map 0:v:0 -an -sn -dn -vf trim=start_frame=%llu:end_frame=%llu,format=gray "
                 L"-frames:v %llu -fps_mode passthrough -c:v pgm -f image2pipe pipe:1",
                 name, first, end, end - first) < 0) goto done;
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE writer;
    if (!create_overlapped_pipe(&reader, &writer, &sa, 65536)) goto done;
    HANDLE sink = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &sa, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW startup = {.cb = sizeof startup, .dwFlags = STARTF_USESTDHANDLES,
                            .hStdInput = sink, .hStdOutput = writer, .hStdError = sink};
    PROCESS_INFORMATION info = {0};
    BOOL ok = sink != INVALID_HANDLE_VALUE &&
              CreateProcessW(exe, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &startup, &info);
    CloseHandle(writer);
    if (sink != INVALID_HANDLE_VALUE) CloseHandle(sink);
    if (!ok) {
        bloodshot_track_close(0);
        goto done;
    }
    CloseHandle(info.hThread);
    process = info.hProcess;
    ret = 1;
done:
    free(buf);
    return ret;
}

// Unit fixtures use the same pipe, including EOF and short reads.
uint64_t bloodshot_track_fixture(const uint8_t *bytes, uint64_t len) {
    HANDLE writer;
    DWORD sent = 0;
    if (reader || len > 4096 || (len && !bytes) ||
        !create_overlapped_pipe(&reader, &writer, NULL, 4096)) return 0;
    BOOL ok = !len || WriteFile(writer, bytes, (DWORD)len, &sent, NULL);
    CloseHandle(writer);
    if (!ok || sent != len) {
        bloodshot_track_close(0);
        return 0;
    }
    return 1;
}

int64_t bloodshot_track_read(uint8_t *dst, uint64_t len) {
    if (!reader || !wake || !dst || !len || len > MAXDWORD) return -1;
    if (!ResetEvent(wake)) return -1;
    OVERLAPPED ov = {.hEvent = wake};
    DWORD got = 0;
    if (ReadFile(reader, dst, (DWORD)len, NULL, &ov)) {
        if (GetOverlappedResult(reader, &ov, &got, TRUE)) return (int64_t)got;
        return GetLastError() == ERROR_BROKEN_PIPE ? 0 : -1;
    }
    DWORD err = GetLastError();
    if (err == ERROR_BROKEN_PIPE) return 0;
    if (err != ERROR_IO_PENDING) return -1;
    DWORD waited = WaitForSingleObject(wake, 120000);
    if (waited == WAIT_OBJECT_0) {
        if (GetOverlappedResult(reader, &ov, &got, TRUE)) return (int64_t)got;
        return GetLastError() == ERROR_BROKEN_PIPE ? 0 : -1;
    }
    CancelIoEx(reader, &ov);
    if (GetOverlappedResult(reader, &ov, &got, TRUE)) return (int64_t)got;
    err = GetLastError();
    if (err == ERROR_BROKEN_PIPE) return 0;
    return waited == WAIT_TIMEOUT && err == ERROR_OPERATION_ABORTED ? -2 : -1;
}
