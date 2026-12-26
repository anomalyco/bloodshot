// The stream-plate socket. A renderer asks the caller process that owns the BKU1 plate bridge
// for one picture at a time over an inherited AF_UNIX socketpair; the bridge resolves the
// persistent ba-frames EXR plate and hands over its absolute path (never deleting it).
//
// One request, exactly one reply line, ASCII:
//   send  "<index> <picture> <generation>\n"
//     index       0..15, the sequence as the project host numbered it
//     picture     zero based; the project host adds the binding's frame_origin
//     generation  the cached plate's positive generation, or 0 when it is not resident
//   reply "H\n"                                 the cached generation is still current
//         "P <generation> <absolute path>\n"    the plate; generation > 0, spaces allowed
//         "E <message>\n"                       the project host could not produce the plate
//
// The descriptor comes from BLOODSHOT_PLATE_FD. Every wait is bounded, the socket never raises
// SIGPIPE (SO_NOSIGPIPE on Apple, MSG_NOSIGNAL elsewhere), and a malformed, truncated or
// late reply fails with a diagnostic instead of touching the caller's pixels.
#ifndef BLOODSHOT_PLATE_IPC_H
#define BLOODSHOT_PLATE_IPC_H

#include "posix_ipc.h"
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef BS_PLATE_TIMEOUT_MS
#define BS_PLATE_TIMEOUT_MS (100 * 1000)
#endif

enum {
    BS_PLATE_MAX_INDEX = 15,                   // the project host's sequences
#if defined(_WIN32)
    BS_PLATE_PATH_CAP = 4096,                  // matches BS_MEDIA_PATH_MAX
#else
    BS_PLATE_PATH_CAP = PATH_MAX,              // path[NUL] as the cache holds it
#endif
    BS_PLATE_MESSAGE_CAP = 241,                // an "E" line keeps this much
    BS_PLATE_LINE_CAP = BS_PLATE_PATH_CAP + 64, // "P " + generation + space + path
};

typedef enum {
    BS_PLATE_UNKNOWN = 0, // no reply yet; a cleared answer is never a hit
    BS_PLATE_HIT,         // the reply was "H": keep the cached plate
    BS_PLATE_READY,       // the reply was "P": decode path at generation
} BsPlateKind;

typedef struct {
    BsPlateKind kind;
    uint64_t generation; // always positive on success
    char path[BS_PLATE_PATH_CAP];
    char message[BS_PLATE_MESSAGE_CAP];
} BsPlateAnswer;

static inline bool bs_plate_error(char *err, size_t cap, const char *fmt, ...) {
    if (err && cap) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(err, cap, fmt, args);
        va_end(args);
    }
    return false;
}

#if !defined(_WIN32)
static inline bool bs_plate_fail_shutdown(int fd, char *err, size_t cap, const char *msg) {
    (void)bs_plate_error(err, cap, "%s", msg);
    return bs_posix_ipc_shutdown(fd);
}

static inline bool bs_plate_write(int fd, const char *text, size_t len, uint64_t deadline, char *err,
                                 size_t cap) {
    size_t sent = 0;
    while (sent < len) {
        int ready = bs_posix_ipc_wait(fd, POLLOUT, deadline);
        if (ready < 0)
            return bs_plate_error(err, cap, "stream plate socket write wait failed: %s", strerror(errno));
        if (!ready)
            return bs_plate_error(err, cap, "stream plate request timed out after %d s",
                                 (int)((BS_PLATE_TIMEOUT_MS) / 1000));
        ssize_t wrote = send(fd, text + sent, len - sent, BS_POSIX_IPC_SEND_FLAGS);
        if (wrote > 0) {
            sent += (size_t)wrote;
            continue;
        }
        if (wrote < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        return bs_plate_error(err, cap, "stream plate socket write failed: %s",
                             wrote == 0 ? "the helper closed the connection" : strerror(errno));
    }
    return true;
}

// One reply line without its terminator; CRLF is accepted, NUL bytes and overlong lines are not.
static inline bool bs_plate_read_line(int fd, char *line, size_t cap, uint64_t deadline, char *err,
                                     size_t err_cap) {
    size_t used = 0;
    for (;;) {
        int ready = bs_posix_ipc_wait(fd, POLLIN, deadline);
        if (ready < 0)
            return bs_plate_error(err, err_cap, "stream plate socket read wait failed: %s", strerror(errno));
        if (!ready)
            return bs_plate_error(err, err_cap, "stream plate reply timed out after %d s",
                                 (int)((BS_PLATE_TIMEOUT_MS) / 1000));
        char byte = 0;
        ssize_t got = recv(fd, &byte, 1, 0);
        if (got == 1) {
            if (byte == '\n') {
                if (used && line[used - 1] == '\r') used--;
                line[used] = '\0';
                return true;
            }
            if (byte == '\0')
                return bs_plate_error(err, err_cap, "stream plate reply holds a NUL byte");
            if (used + 1 >= cap)
                return bs_plate_error(err, err_cap, "stream plate reply line is longer than %zu bytes", cap - 1);
            line[used++] = byte;
            continue;
        }
        if (got == 0)
            return bs_plate_error(err, err_cap, "stream plate helper closed the connection");
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        return bs_plate_error(err, err_cap, "stream plate socket read failed: %s", strerror(errno));
    }
}

// BLOODSHOT_PLATE_FD holds a decimal descriptor number >= 3 naming an open socket.
static inline bool bs_plate_fd(int *fd, char *err, size_t cap) {
    uint64_t value = 0;
    switch (bs_posix_ipc_open_fd("BLOODSHOT_PLATE_FD", fd, &value)) {
        case BS_IPC_FD_OK:
            return true;
        case BS_IPC_FD_UNSET:
            return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD is not set");
        case BS_IPC_FD_INVALID:
            return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD is not a descriptor number");
        case BS_IPC_FD_RESERVED:
            return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD %llu must be >= 3",
                                 (unsigned long long)value);
        case BS_IPC_FD_NOT_SOCKET:
            return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD %llu does not name an open socket",
                                 (unsigned long long)value);
    }
    return false;
}

static inline bool bs_plate_no_sigpipe(int fd, char *err, size_t cap) {
    if (!bs_posix_ipc_no_sigpipe(fd))
        return bs_plate_error(err, cap, "cannot suppress SIGPIPE on the stream plate socket: %s",
                             strerror(errno));
    return true;
}
#endif

// A positive decimal generation followed by whatever the caller checks next.
static inline bool bs_plate_generation(const char *text, const char **end, uint64_t *out) {
    const char *at = text;
    if (*at < '0' || *at > '9') return false;
    uint64_t value = 0;
    for (; *at >= '0' && *at <= '9'; at++) {
        uint64_t digit = (uint64_t)(*at - '0');
        if (value > (UINT64_MAX - digit) / 10u) return false;
        value = value * 10u + digit;
    }
    if (!value) return false;
    *out = value;
    *end = at;
    return true;
}

#if defined(_WIN32)
static inline bool bs_plate_win_is_sep(char c) { return c == '/' || c == '\\'; }
static inline bool bs_plate_win_is_alpha(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

// Validates an absolute Windows file path slice: permits X:\, \, \\server\share\...,
// \\?\X:\..., and \\?\UNC\server\share\...; rejects \\.\, \??\, other \\?\ namespaces,
// non-drive ':' (ADS), control bytes, '..', and bare drive/UNC-share roots.
static inline bool bs_plate_win_path_ok_n(const char *p, size_t len, size_t cap) {
    if (!p || !len || len >= cap) return false;
    if (len >= 3 && bs_plate_win_is_sep(p[0]) && p[1] == '?' && p[2] == '?' &&
        (len == 3 || bs_plate_win_is_sep(p[3])))
        return false;
    size_t root = 0, colon = SIZE_MAX;
    bool unc = false;
    if (len >= 3 && bs_plate_win_is_sep(p[0]) && bs_plate_win_is_sep(p[1]) &&
        (p[2] == '.' || p[2] == '?') && (len == 3 || bs_plate_win_is_sep(p[3]))) {
        if (p[2] == '.') return false;
        if (len >= 7 && bs_plate_win_is_alpha(p[4]) && p[5] == ':' && bs_plate_win_is_sep(p[6])) {
            root = 7;
            colon = 5;
        } else if (len >= 8 && (p[4] == 'U' || p[4] == 'u') && (p[5] == 'N' || p[5] == 'n') &&
                   (p[6] == 'C' || p[6] == 'c') && bs_plate_win_is_sep(p[7])) {
            root = 8;
            unc = true;
        } else {
            return false;
        }
    } else if (len >= 2 && bs_plate_win_is_sep(p[0]) && bs_plate_win_is_sep(p[1])) {
        root = 2;
        unc = true;
    } else if (len >= 3 && bs_plate_win_is_alpha(p[0]) && p[1] == ':' && bs_plate_win_is_sep(p[2])) {
        root = 3;
        colon = 1;
    } else if (bs_plate_win_is_sep(p[0])) {
        root = 1;
    } else {
        return false;
    }
    if (unc && (len <= root || bs_plate_win_is_sep(p[root]))) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char byte = (unsigned char)p[i];
        if (byte < 0x20 || byte == 0x7f || (byte == ':' && i != colon)) return false;
    }
    size_t comps = 0;
    for (size_t i = root; i < len; ) {
        while (i < len && bs_plate_win_is_sep(p[i])) i++;
        size_t st = i;
        while (i < len && !bs_plate_win_is_sep(p[i])) i++;
        size_t clen = i - st;
        if (!clen) break;
        if (clen == 2 && p[st] == '.' && p[st + 1] == '.') return false;
        if (unc && comps < 2 && clen == 1 && (p[st] == '.' || (comps == 0 && p[st] == '?')))
            return false;
        comps++;
    }
    return comps >= (unc ? 3u : 1u);
}
#endif

// An absolute path of printable bytes: the project host's staging directory may hold spaces.
static inline bool bs_plate_path_ok(const char *path) {
    size_t len = strlen(path);
#if defined(_WIN32)
    return bs_plate_win_path_ok_n(path, len, BS_PLATE_PATH_CAP);
#else
    if (!len || len >= BS_PLATE_PATH_CAP || path[0] != '/') return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char byte = (unsigned char)path[i];
        if (byte < 0x20 || byte == 0x7f) return false;
    }
    return true;
#endif
}

#if !defined(_WIN32)
// Ask for one picture: false with err set when BLOODSHOT_PLATE_FD is unusable, the request cannot
// be written, the reply is malformed or late, or the project host answered "E". A "P" reply lands in
// answer.path and answer.generation; a "H" reply echoes the generation that was sent.
// I/O errors, timeouts and malformed replies shut down the socket to prevent desync; a framed
// "E" refusal leaves the socket open so subsequent seeks can retry.
static inline bool bs_plate_fetch(unsigned index, uint64_t picture, uint64_t generation,
                                 BsPlateAnswer *answer, char *err, size_t cap) {
    if (!answer) return bs_plate_error(err, cap, "missing stream plate answer");
    memset(answer, 0, sizeof *answer);
    if (err && cap) err[0] = '\0';
    if (index > BS_PLATE_MAX_INDEX)
        return bs_plate_error(err, cap, "stream sequence index %u is outside 0..%d", index, BS_PLATE_MAX_INDEX);
    struct timespec start;
    bool trace = generation && getenv("BLOODSHOT_PLATE_TRACE") && clock_gettime(CLOCK_MONOTONIC, &start) == 0;
    int fd = -1;
    if (!bs_plate_fd(&fd, err, cap)) return false;
    if (!bs_plate_no_sigpipe(fd, err, cap)) return bs_posix_ipc_shutdown(fd);
    uint64_t deadline = bs_posix_ipc_deadline((uint64_t)(BS_PLATE_TIMEOUT_MS));
    char request[80];
    int length = snprintf(request, sizeof request, "%u %llu %llu\n", index, (unsigned long long)picture,
                          (unsigned long long)generation);
    if (length <= 0 || (size_t)length >= sizeof request)
        return bs_plate_error(err, cap, "cannot format the stream plate request");
    char line[BS_PLATE_LINE_CAP];
    if (!bs_plate_write(fd, request, (size_t)length, deadline, err, cap) ||
        !bs_plate_read_line(fd, line, sizeof line, deadline, err, cap)) {
        // A late reply must never be consumed by a subsequent seek.
        return bs_posix_ipc_shutdown(fd);
    }
    if (line[0] == 'H' && line[1] == '\0') {
        if (!generation)
            return bs_plate_fail_shutdown(fd, err, cap, "stream plate helper claimed a hit for an unresident picture");
        if (trace) {
            struct timespec end;
            if (clock_gettime(CLOCK_MONOTONIC, &end) == 0)
                fprintf(stderr, "plate-hit %u %lld\n", index,
                        (long long)(end.tv_sec - start.tv_sec) * 1000000000LL + end.tv_nsec - start.tv_nsec);
        }
        answer->kind = BS_PLATE_HIT;
        answer->generation = generation;
        return true;
    }
    if (line[0] == 'P' && line[1] == ' ') {
        const char *end = NULL;
        if (!bs_plate_generation(line + 2, &end, &answer->generation) || !end || *end != ' ')
            return bs_plate_fail_shutdown(fd, err, cap, "malformed stream plate reply: expected \"P <generation> <path>\"");
        const char *path = end + 1;
        if (!bs_plate_path_ok(path))
            return bs_plate_fail_shutdown(fd, err, cap, "stream plate path is not an absolute printable path");
        memcpy(answer->path, path, strlen(path) + 1);
        answer->kind = BS_PLATE_READY;
        return true;
    }
    if (line[0] == 'E' && (line[1] == '\0' || line[1] == ' ')) {
        const char *text = line[1] ? line + 2 : "";
        snprintf(answer->message, sizeof answer->message, "%.*s", BS_PLATE_MESSAGE_CAP - 1,
                 *text ? text : "the stream plate helper refused the picture");
        return bs_plate_error(err, cap, "%s", answer->message);
    }
    return bs_plate_fail_shutdown(fd, err, cap, "malformed stream plate reply");
}
#else
// On Windows, BLOODSHOT_PLATE_FD holds the decimal uintptr_t value of an inherited
// overlapped duplex byte-mode named pipe HANDLE (PIPE_ACCESS_DUPLEX, FILE_FLAG_OVERLAPPED).
// Poisoning closes the pipe once on I/O error, timeout, or malformed reply so the peer
// observes EOF and no later request reads stale bytes or touches a recycled HANDLE.
typedef struct {
    SRWLOCK lock;
    volatile LONG poisoned;
} BsPlateWinState;

static inline BsPlateWinState *bs_plate_win_state(void) {
    static BsPlateWinState state = {SRWLOCK_INIT, 0};
    return &state;
}

static inline bool bs_plate_win_shutdown(HANDLE pipe) {
    BsPlateWinState *st = bs_plate_win_state();
    if (InterlockedExchange(&st->poisoned, 1) == 0 && pipe && pipe != INVALID_HANDLE_VALUE) {
        (void)CancelIoEx(pipe, NULL);
        (void)CloseHandle(pipe);
    }
    return false;
}

static inline bool bs_plate_win_fail_shutdown(HANDLE pipe, char *err, size_t cap, const char *msg) {
    (void)bs_plate_error(err, cap, "%s", msg);
    return bs_plate_win_shutdown(pipe);
}

static inline bool bs_plate_win_handle(HANDLE *out, char *err, size_t cap) {
    char text[32];
    DWORD len = GetEnvironmentVariableA("BLOODSHOT_PLATE_FD", text, (DWORD)sizeof text);
    if (len == 0)
        return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD is not set");
    if (len >= sizeof text)
        return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD is not a handle number");
    uintptr_t value = 0;
    for (DWORD i = 0; i < len; i++) {
        if (text[i] < '0' || text[i] > '9')
            return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD is not a handle number");
        uintptr_t digit = (uintptr_t)(text[i] - '0');
        if (value > (UINTPTR_MAX - digit) / 10u)
            return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD is not a handle number");
        value = value * 10u + digit;
    }
    if (!value || value == UINTPTR_MAX)
        return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD is not a handle number");
    HANDLE pipe = (HANDLE)value;
    if (pipe == GetStdHandle(STD_INPUT_HANDLE) ||
        pipe == GetStdHandle(STD_OUTPUT_HANDLE) ||
        pipe == GetStdHandle(STD_ERROR_HANDLE))
        return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD %llu must not name a standard handle",
                              (unsigned long long)value);
    if (GetFileType(pipe) != FILE_TYPE_PIPE)
        return bs_plate_error(err, cap, "BLOODSHOT_PLATE_FD %llu does not name an open pipe",
                              (unsigned long long)value);
    *out = pipe;
    return true;
}

static inline bool bs_plate_win_io_err(DWORD code, bool is_write, char *err, size_t cap) {
    if (code == ERROR_BROKEN_PIPE || code == ERROR_HANDLE_EOF || code == ERROR_NO_DATA)
        return bs_plate_error(err, cap, "stream plate helper closed the connection");
    return bs_plate_error(err, cap, "stream plate pipe %s failed: Windows error %lu",
                          is_write ? "write" : "read", (unsigned long)code);
}

static inline bool bs_plate_win_step(HANDLE pipe, HANDLE ev, void *buf, DWORD want, bool is_write,
                                     uint64_t deadline, DWORD *got_out, char *err, size_t cap) {
    *got_out = 0;
    uint64_t now = (uint64_t)GetTickCount64();
    if (now >= deadline)
        return bs_plate_error(err, cap, "stream plate %s timed out after %d s",
                              is_write ? "request" : "reply",
                              (int)((BS_PLATE_TIMEOUT_MS) / 1000));
    OVERLAPPED ov = {0};
    ov.hEvent = ev;
    (void)ResetEvent(ev);
    DWORD got = 0;
    BOOL done = is_write ? WriteFile(pipe, buf, want, &got, &ov)
                         : ReadFile(pipe, buf, want, &got, &ov);
    if (!done) {
        DWORD code = GetLastError();
        if (code != ERROR_IO_PENDING)
            return bs_plate_win_io_err(code, is_write, err, cap);
        DWORD wr = WAIT_TIMEOUT, wait_err = 0;
        for (;;) {
            now = (uint64_t)GetTickCount64();
            if (now >= deadline) { wr = WAIT_TIMEOUT; break; }
            uint64_t left = deadline - now;
            DWORD wait_ms = left > 0x7FFFFFFFu ? 0x7FFFFFFFu : (DWORD)left;
            wr = WaitForSingleObject(ev, wait_ms);
            if (wr == WAIT_TIMEOUT && (uint64_t)GetTickCount64() < deadline) continue;
            if (wr != WAIT_OBJECT_0 && wr != WAIT_TIMEOUT) wait_err = GetLastError();
            break;
        }
        if (wr == WAIT_OBJECT_0) {
            if (!GetOverlappedResult(pipe, &ov, &got, TRUE))
                return bs_plate_win_io_err(GetLastError(), is_write, err, cap);
        } else {
            (void)CancelIoEx(pipe, &ov);
            // Wait for cancellation before ov and buf leave scope.
            if (!GetOverlappedResult(pipe, &ov, &got, TRUE)) {
                code = GetLastError();
                if (code != ERROR_OPERATION_ABORTED)
                    return bs_plate_win_io_err(code, is_write, err, cap);
                if (wr == WAIT_TIMEOUT)
                    return bs_plate_error(err, cap, "stream plate %s timed out after %d s",
                                          is_write ? "request" : "reply",
                                          (int)((BS_PLATE_TIMEOUT_MS) / 1000));
                return bs_plate_error(err, cap, "stream plate pipe %s wait failed: Windows error %lu",
                                      is_write ? "write" : "read", (unsigned long)wait_err);
            }
        }
    }
    if (got == 0)
        return bs_plate_error(err, cap, "stream plate helper closed the connection");
    *got_out = got;
    return true;
}

static inline bool bs_plate_win_write(HANDLE pipe, HANDLE ev, const char *text, size_t len,
                                      uint64_t deadline, char *err, size_t cap) {
    size_t sent = 0;
    while (sent < len) {
        size_t rem = len - sent;
        DWORD want = rem > (1u << 20) ? (1u << 20) : (DWORD)rem;
        DWORD wrote = 0;
        if (!bs_plate_win_step(pipe, ev, (void *)(text + sent), want, true, deadline, &wrote, err, cap))
            return false;
        sent += (size_t)wrote;
    }
    return true;
}

// One reply line without its terminator; CRLF is accepted, NUL bytes and overlong lines are not.
static inline bool bs_plate_win_read_line(HANDLE pipe, HANDLE ev, char *line, size_t cap,
                                          uint64_t deadline, char *err, size_t err_cap) {
    size_t used = 0;
    for (;;) {
        char byte = 0;
        DWORD got = 0;
        if (!bs_plate_win_step(pipe, ev, &byte, 1u, false, deadline, &got, err, err_cap))
            return false;
        if (byte == '\n') {
            if (used && line[used - 1] == '\r') used--;
            line[used] = '\0';
            return true;
        }
        if (byte == '\0')
            return bs_plate_error(err, err_cap, "stream plate reply holds a NUL byte");
        if (used + 1 >= cap)
            return bs_plate_error(err, err_cap, "stream plate reply line is longer than %zu bytes", cap - 1);
        line[used++] = byte;
    }
}

static inline bool bs_plate_win_fetch_locked(unsigned index, uint64_t picture, uint64_t generation,
                                             BsPlateAnswer *answer, char *err, size_t cap) {
    if (InterlockedCompareExchange(&bs_plate_win_state()->poisoned, 0, 0) != 0)
        return bs_plate_error(err, cap, "stream plate pipe was closed after an earlier error");
    LARGE_INTEGER start = {0}, freq = {0};
    bool trace = generation && GetEnvironmentVariableW(L"BLOODSHOT_PLATE_TRACE", NULL, 0) > 0 &&
                 QueryPerformanceFrequency(&freq) && freq.QuadPart > 0 &&
                 QueryPerformanceCounter(&start);
    HANDLE pipe = NULL;
    if (!bs_plate_win_handle(&pipe, err, cap)) return false;
    uint64_t now = (uint64_t)GetTickCount64();
    uint64_t span = (uint64_t)(BS_PLATE_TIMEOUT_MS);
    uint64_t deadline = now > UINT64_MAX - span ? UINT64_MAX : now + span;
    char request[80];
    int length = snprintf(request, sizeof request, "%u %llu %llu\n", index,
                          (unsigned long long)picture, (unsigned long long)generation);
    if (length <= 0 || (size_t)length >= sizeof request)
        return bs_plate_error(err, cap, "cannot format the stream plate request");
    HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!ev)
        return bs_plate_error(err, cap, "cannot create stream plate wait event: Windows error %lu",
                              (unsigned long)GetLastError());
    char line[BS_PLATE_LINE_CAP];
    bool io_ok = bs_plate_win_write(pipe, ev, request, (size_t)length, deadline, err, cap) &&
                 bs_plate_win_read_line(pipe, ev, line, sizeof line, deadline, err, cap);
    CloseHandle(ev);
    if (!io_ok)
        return bs_plate_win_shutdown(pipe);
    if (line[0] == 'H' && line[1] == '\0') {
        if (!generation)
            return bs_plate_win_fail_shutdown(pipe, err, cap,
                                              "stream plate helper claimed a hit for an unresident picture");
        if (trace) {
            LARGE_INTEGER end = {0};
            if (QueryPerformanceCounter(&end)) {
                double ns = (double)(end.QuadPart - start.QuadPart) * 1e9 / (double)freq.QuadPart;
                fprintf(stderr, "plate-hit %u %lld\n", index, (long long)ns);
            }
        }
        answer->kind = BS_PLATE_HIT;
        answer->generation = generation;
        return true;
    }
    if (line[0] == 'P' && line[1] == ' ') {
        const char *end = NULL;
        if (!bs_plate_generation(line + 2, &end, &answer->generation) || !end || *end != ' ')
            return bs_plate_win_fail_shutdown(pipe, err, cap,
                                              "malformed stream plate reply: expected \"P <generation> <path>\"");
        const char *path = end + 1;
        if (!bs_plate_path_ok(path))
            return bs_plate_win_fail_shutdown(pipe, err, cap,
                                              "stream plate path is not an absolute printable path");
        memcpy(answer->path, path, strlen(path) + 1);
        answer->kind = BS_PLATE_READY;
        return true;
    }
    if (line[0] == 'E' && (line[1] == '\0' || line[1] == ' ')) {
        const char *text = line[1] ? line + 2 : "";
        snprintf(answer->message, sizeof answer->message, "%.*s", BS_PLATE_MESSAGE_CAP - 1,
                 *text ? text : "the stream plate helper refused the picture");
        return bs_plate_error(err, cap, "%s", answer->message);
    }
    return bs_plate_win_fail_shutdown(pipe, err, cap, "malformed stream plate reply");
}

static inline bool bs_plate_fetch(unsigned index, uint64_t picture, uint64_t generation,
                                  BsPlateAnswer *answer, char *err, size_t cap) {
    if (!answer) return bs_plate_error(err, cap, "missing stream plate answer");
    memset(answer, 0, sizeof *answer);
    if (err && cap) err[0] = '\0';
    if (index > BS_PLATE_MAX_INDEX)
        return bs_plate_error(err, cap, "stream sequence index %u is outside 0..%d", index, BS_PLATE_MAX_INDEX);
    BsPlateWinState *st = bs_plate_win_state();
    AcquireSRWLockExclusive(&st->lock);
    bool ok = bs_plate_win_fetch_locked(index, picture, generation, answer, err, cap);
    ReleaseSRWLockExclusive(&st->lock);
    return ok;
}
#endif

#endif
