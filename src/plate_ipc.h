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
    BS_PLATE_PATH_CAP = PATH_MAX,              // path[NUL] as the cache holds it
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

// An absolute path of printable bytes: the project host's staging directory may hold spaces.
static inline bool bs_plate_path_ok(const char *path) {
    size_t len = strlen(path);
    if (!len || len >= BS_PLATE_PATH_CAP || path[0] != '/') return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char byte = (unsigned char)path[i];
        if (byte < 0x20 || byte == 0x7f) return false;
    }
    return true;
}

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

#endif
