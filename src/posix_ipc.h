// Shared POSIX socketpair IPC helpers for inherited descriptor protocols
// (src/take_ipc.h and src/plate_ipc.h). Every wait is monotonic-clock and
// poll-bounded, rejects reserved stdio descriptors (fd < 3) and POLLNVAL,
// suppresses SIGPIPE (SO_NOSIGPIPE on Apple, MSG_NOSIGNAL elsewhere), and
// shuts down each socket half separately because XNU aborts SHUT_RDWR before
// closing writes when the peer has already half-closed its write side.
#ifndef BLOODSHOT_POSIX_IPC_H
#define BLOODSHOT_POSIX_IPC_H

#if !defined(_WIN32)
#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef MSG_NOSIGNAL
#define BS_POSIX_IPC_SEND_FLAGS MSG_NOSIGNAL
#else
#define BS_POSIX_IPC_SEND_FLAGS 0
#endif

typedef enum {
    BS_IPC_FD_OK = 0,
    BS_IPC_FD_UNSET,
    BS_IPC_FD_INVALID,
    BS_IPC_FD_RESERVED,
    BS_IPC_FD_NOT_SOCKET,
} BsPosixIpcFdStatus;

static inline uint64_t bs_posix_ipc_now_ms(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;
    return (uint64_t)now.tv_sec * 1000u + (uint64_t)now.tv_nsec / 1000000u;
}

static inline uint64_t bs_posix_ipc_deadline(uint64_t timeout_ms) {
    uint64_t now = bs_posix_ipc_now_ms();
    return now > UINT64_MAX - timeout_ms ? UINT64_MAX : now + timeout_ms;
}

// 1 when ready, 0 once the deadline has passed, -1 on a failure other than EINTR
// (including POLLNVAL, which sets errno = EBADF so diagnostics stay meaningful).
static inline int bs_posix_ipc_wait(int fd, short events, uint64_t deadline) {
    for (;;) {
        uint64_t now = bs_posix_ipc_now_ms();
        if (now >= deadline) return 0;
        uint64_t left = deadline - now;
        struct pollfd waiting = {.fd = fd, .events = events, .revents = 0};
        int ready = poll(&waiting, 1, left > (uint64_t)INT_MAX ? INT_MAX : (int)left);
        if (ready > 0) {
            if (waiting.revents & POLLNVAL) {
                errno = EBADF;
                return -1;
            }
            return 1;
        }
        if (ready == 0) return 0;
        if (errno != EINTR) return -1;
    }
}

// Shut down each half separately so a peer that already half-closed its write
// side still receives EOF on XNU, and a subsequent call cannot consume late bytes.
static inline bool bs_posix_ipc_shutdown(int fd) {
    if (fd >= 3) {
        shutdown(fd, SHUT_WR);
        shutdown(fd, SHUT_RD);
    }
    return false;
}

// Parse an inherited decimal socket descriptor >= 3 from env_name.
static inline BsPosixIpcFdStatus bs_posix_ipc_open_fd(const char *env_name, int *fd,
                                                      uint64_t *parsed) {
    if (parsed) *parsed = 0;
    if (!env_name || !fd) return BS_IPC_FD_INVALID;
    const char *text = getenv(env_name);
    if (!text || !*text) return BS_IPC_FD_UNSET;
    uint64_t value = 0;
    for (const char *at = text; *at; ++at) {
        if (*at < '0' || *at > '9') return BS_IPC_FD_INVALID;
        value = value * 10u + (uint64_t)(*at - '0');
        if (value > (uint64_t)INT_MAX) return BS_IPC_FD_INVALID;
    }
    if (parsed) *parsed = value;
    if (value < 3) return BS_IPC_FD_RESERVED;
    struct stat st;
    if (fstat((int)value, &st) != 0 || !S_ISSOCK(st.st_mode)) return BS_IPC_FD_NOT_SOCKET;
    *fd = (int)value;
    return BS_IPC_FD_OK;
}

static inline bool bs_posix_ipc_no_sigpipe(int fd) {
#if defined(SO_NOSIGPIPE)
    int on = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, (socklen_t)sizeof on) != 0) return false;
#else
    (void)fd;
#endif
    return true;
}
#endif

#endif
