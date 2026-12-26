// Shared POSIX helpers for the native `bloodshot project` CLI bridge
// (src/mac/project_os_mac.m and src/linux/project_os.c). No BLOODSHOT_EXPORT
// appears in this header; each translation unit exports its own entry points.
#ifndef BLOODSHOT_PROJECT_POSIX_H
#define BLOODSHOT_PROJECT_POSIX_H

#if !defined(_WIN32)
#include "posix_ipc.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__) && defined(O_NOFOLLOW_ANY)
#define BS_PROJ_NOFOLLOW O_NOFOLLOW_ANY
#elif defined(O_NOFOLLOW)
#define BS_PROJ_NOFOLLOW O_NOFOLLOW
#else
#define BS_PROJ_NOFOLLOW 0
#endif

// Portable negative error codes shared with src/project/os_bridge.blood.
enum {
    BS_PERR_NOENT = -1001,
    BS_PERR_EXIST = -1002,
    BS_PERR_LOOP = -1003,
    BS_PERR_NOTDIR = -1004,
    BS_PERR_ISDIR = -1005,
    BS_PERR_ACCES = -1006,
    BS_PERR_NOTEMPTY = -1007,
    BS_PERR_NOSYS = -1008,
    BS_PERR_INVAL = -1009,
    BS_PERR_CONNREFUSED = -1010,
    BS_PERR_PIPE = -1011,
    BS_PERR_AGAIN = -1012,
};

static inline int32_t bs_proj_errno(int e) {
    switch (e) {
        case ENOENT: return BS_PERR_NOENT;
        case EEXIST: return BS_PERR_EXIST;
        case ELOOP: return BS_PERR_LOOP;
        case ENOTDIR: return BS_PERR_NOTDIR;
        case EISDIR: return BS_PERR_ISDIR;
        case EACCES:
        case EPERM: return BS_PERR_ACCES;
        case ENOTEMPTY: return BS_PERR_NOTEMPTY;
        case ENOSYS: return BS_PERR_NOSYS;
        case EINVAL: return BS_PERR_INVAL;
        case ECONNREFUSED: return BS_PERR_CONNREFUSED;
        case EPIPE:
        case ECONNRESET: return BS_PERR_PIPE;
        case EAGAIN: return BS_PERR_AGAIN;
        default: return (int32_t)(-2000 - (e > 0 ? e : 0));
    }
}

static inline int32_t bs_proj_close_errno(int fd) {
    int e = errno;
    close(fd);
    return bs_proj_errno(e);
}

static inline int bs_proj_free_errno(void *p) {
    int e = errno;
    free(p);
    return e;
}

static inline void bs_proj_close_all(const int *fds, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (fds[i] >= 0) close(fds[i]);
}

static inline void bs_proj_free_all(void *const *ptrs, size_t n) {
    for (size_t i = 0; i < n; i++)
        free(ptrs[i]);
}

static inline char *bs_proj_cstr(const uint8_t *p, uint64_t n) {
    if (n > (1uLL << 20)) return NULL;
    if (n > 0 && (!p || memchr(p, 0, (size_t)n) != NULL)) return NULL;
    char *s = (char *)malloc((size_t)n + 1u);
    if (!s) return NULL;
    if (n > 0) memcpy(s, p, (size_t)n);
    s[n] = '\0';
    return s;
}

static inline void bs_proj_fill_stat(const struct stat *st, int64_t *out) {
    int64_t kind = 0;
    if (S_ISREG(st->st_mode)) kind = 1;
    else if (S_ISDIR(st->st_mode)) kind = 2;
    else if (S_ISLNK(st->st_mode)) kind = 3;
    out[0] = kind;
    out[1] = (int64_t)st->st_dev;
    out[2] = (int64_t)st->st_ino;
    out[3] = (int64_t)st->st_size;
#if defined(__APPLE__)
    out[4] = (int64_t)st->st_mtimespec.tv_sec * 1000000000LL + (int64_t)st->st_mtimespec.tv_nsec;
    out[5] = (int64_t)st->st_ctimespec.tv_sec * 1000000000LL + (int64_t)st->st_ctimespec.tv_nsec;
#else
    out[4] = (int64_t)st->st_mtim.tv_sec * 1000000000LL + (int64_t)st->st_mtim.tv_nsec;
    out[5] = (int64_t)st->st_ctim.tv_sec * 1000000000LL + (int64_t)st->st_ctim.tv_nsec;
#endif
    out[6] = (int64_t)st->st_nlink;
    out[7] = (int64_t)st->st_mode;
}

static inline void bs_proj_nosigpipe(int fd) {
#if defined(__APPLE__) && defined(F_SETNOSIGPIPE)
    (void)fcntl(fd, F_SETNOSIGPIPE, 1);
#else
    (void)fd;
    (void)signal(SIGPIPE, SIG_IGN);
#endif
}

static inline int64_t bs_proj_nlink(const uint8_t *path, uint64_t n) {
    char *s = bs_proj_cstr(path, n);
    if (!s) return BS_PERR_INVAL;
    struct stat st;
    int rc = lstat(s, &st);
    int e = bs_proj_free_errno(s);
    return rc == 0 ? (int64_t)st.st_nlink : (int64_t)bs_proj_errno(e);
}

static inline int64_t bs_proj_dir_open(int32_t parent_fd, const uint8_t *path, uint64_t n) {
    char *s = bs_proj_cstr(path, n);
    if (!s) return BS_PERR_INVAL;
    int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | BS_PROJ_NOFOLLOW;
    int fd = parent_fd < 0 ? open(s, flags) : openat(parent_fd, s, flags);
    int e = bs_proj_free_errno(s);
    return fd >= 0 ? (int64_t)fd : (int64_t)bs_proj_errno(e);
}

static inline int32_t bs_proj_fd_close(int32_t fd) {
    if (fd < 0) return 0;
    return close(fd) == 0 ? 0 : bs_proj_errno(errno);
}

static inline int32_t bs_proj_dir_stat(int32_t dir_fd, const uint8_t *name, uint64_t n,
                                       int64_t *out, uint64_t out_n) {
    if (!out || out_n < 8u) return BS_PERR_INVAL;
    struct stat st;
    int rc;
    if (n == 0) {
        if (dir_fd < 0) return BS_PERR_INVAL;
        rc = fstat(dir_fd, &st);
    } else {
        char *s = bs_proj_cstr(name, n);
        if (!s) return BS_PERR_INVAL;
        rc = dir_fd < 0 ? lstat(s, &st) : fstatat(dir_fd, s, &st, AT_SYMLINK_NOFOLLOW);
        errno = bs_proj_free_errno(s);
    }
    if (rc != 0) return bs_proj_errno(errno);
    bs_proj_fill_stat(&st, out);
    return 0;
}

static inline int32_t bs_proj_dir_mkdir(int32_t dir_fd, const uint8_t *name, uint64_t n, uint32_t mode) {
    char *s = bs_proj_cstr(name, n);
    if (!s) return BS_PERR_INVAL;
    int rc = dir_fd < 0 ? mkdir(s, (mode_t)mode) : mkdirat(dir_fd, s, (mode_t)mode);
    int e = bs_proj_free_errno(s);
    return rc == 0 ? 0 : bs_proj_errno(e);
}

static inline int32_t bs_proj_dir_unlink(int32_t dir_fd, const uint8_t *name, uint64_t n, uint32_t is_dir) {
    char *s = bs_proj_cstr(name, n);
    if (!s) return BS_PERR_INVAL;
    int rc = dir_fd < 0 ? (is_dir ? rmdir(s) : unlink(s))
                        : unlinkat(dir_fd, s, is_dir ? AT_REMOVEDIR : 0);
    int e = bs_proj_free_errno(s);
    return rc == 0 ? 0 : bs_proj_errno(e);
}

static inline int32_t bs_proj_dir_rename_excl(int32_t src_fd, const uint8_t *src, uint64_t src_n,
                                              int32_t dst_fd, const uint8_t *dst, uint64_t dst_n) {
    char *a = bs_proj_cstr(src, src_n);
    char *b = bs_proj_cstr(dst, dst_n);
    if (!a || !b) { bs_proj_free_all((void *[]){a, b}, 2); return BS_PERR_INVAL; }
    int sfd = src_fd < 0 ? AT_FDCWD : src_fd;
    int dfd = dst_fd < 0 ? AT_FDCWD : dst_fd;
#if defined(__APPLE__)
    int rc = renameatx_np(sfd, a, dfd, b, RENAME_EXCL);
#else
    int rc = renameat2(sfd, a, dfd, b, RENAME_NOREPLACE);
#endif
    int e = errno;
    bs_proj_free_all((void *[]){a, b}, 2);
    return rc == 0 ? 0 : bs_proj_errno(e);
}

static inline int64_t bs_proj_dir_list(int32_t dir_fd, uint8_t *out, uint64_t cap) {
    if (dir_fd < 0) return BS_PERR_INVAL;
    int dup_fd = fcntl(dir_fd, F_DUPFD_CLOEXEC, 0);
    if (dup_fd < 0) return bs_proj_errno(errno);
    DIR *d = fdopendir(dup_fd);
    if (!d) return bs_proj_close_errno(dup_fd);
    rewinddir(d);
    uint64_t total = 0;
    for (;;) {
        errno = 0;
        struct dirent *ent = readdir(d);
        if (!ent) {
            int e = errno;
            closedir(d);
            return e != 0 ? (int64_t)bs_proj_errno(e) : (int64_t)total;
        }
        const char *nm = ent->d_name;
        if (nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))) continue;
        size_t len = strlen(nm) + 1u;
        if (out && total + len <= cap) memcpy(out + total, nm, len);
        total += (uint64_t)len;
    }
}

static inline int64_t bs_proj_dir_open_file(int32_t dir_fd, const uint8_t *name, uint64_t n, uint32_t create_excl) {
    char *s = bs_proj_cstr(name, n);
    if (!s) return BS_PERR_INVAL;
    int flags = create_excl
        ? (O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | BS_PROJ_NOFOLLOW)
        : (O_RDONLY | O_NONBLOCK | O_CLOEXEC | BS_PROJ_NOFOLLOW);
    int fd = dir_fd < 0 ? open(s, flags, 0600) : openat(dir_fd, s, flags, 0600);
    int e = bs_proj_free_errno(s);
    return fd >= 0 ? (int64_t)fd : (int64_t)bs_proj_errno(e);
}

static inline int32_t bs_proj_wait_io(int fd, short events, int32_t timeout_ms, uint64_t deadline) {
    if (timeout_ms < 0) return 0;
    int w = bs_posix_ipc_wait(fd, events, deadline);
    return w > 0 ? 0 : (w == 0 ? -1 : bs_proj_errno(errno));
}

static inline bool bs_proj_retry_io(int32_t timeout_ms) {
    return errno == EINTR || (timeout_ms >= 0 && (errno == EAGAIN || errno == EWOULDBLOCK));
}

static inline int64_t bs_proj_fd_read(int32_t fd, int32_t timeout_ms, uint8_t *out, uint64_t cap) {
    if (fd < 0) return BS_PERR_INVAL;
    if (cap == 0) return 0;
    if (!out) return BS_PERR_INVAL;
    uint64_t deadline = timeout_ms >= 0 ? bs_posix_ipc_deadline((uint64_t)timeout_ms) : 0;
    for (;;) {
        int32_t w = bs_proj_wait_io(fd, POLLIN, timeout_ms, deadline);
        if (w != 0) return w;
        ssize_t r = read(fd, out, (size_t)cap);
        if (r >= 0) return (int64_t)r;
        if (bs_proj_retry_io(timeout_ms)) continue;
        return bs_proj_errno(errno);
    }
}

static inline int64_t bs_proj_fd_write(int32_t fd, int32_t timeout_ms, const uint8_t *data, uint64_t len) {
    if (fd < 0) return BS_PERR_INVAL;
    if (len == 0) return 0;
    if (!data) return BS_PERR_INVAL;
    bs_proj_nosigpipe(fd);
    uint64_t deadline = timeout_ms >= 0 ? bs_posix_ipc_deadline((uint64_t)timeout_ms) : 0;
    uint64_t off = 0;
    while (off < len) {
        int32_t w = bs_proj_wait_io(fd, POLLOUT, timeout_ms, deadline);
        if (w != 0) return w;
        ssize_t n = write(fd, data + off, (size_t)(len - off));
        if (n > 0) { off += (uint64_t)n; continue; }
        if (n < 0 && bs_proj_retry_io(timeout_ms)) continue;
        return bs_proj_errno(n < 0 ? errno : EIO);
    }
    return (int64_t)off;
}

static inline int64_t bs_proj_fd_readline(int32_t fd, int32_t timeout_ms, uint8_t *out, uint64_t cap) {
    if (fd < 0 || !out || cap == 0) return BS_PERR_INVAL;
    uint64_t deadline = timeout_ms >= 0 ? bs_posix_ipc_deadline((uint64_t)timeout_ms) : 0;
    uint64_t pos = 0;
    for (;;) {
        int32_t w = bs_proj_wait_io(fd, POLLIN, timeout_ms, deadline);
        if (w != 0) return w;
        uint8_t ch = 0;
        ssize_t r = read(fd, &ch, 1);
        if (r == 0) return (int64_t)pos;
        if (r < 0) {
            if (bs_proj_retry_io(timeout_ms)) continue;
            return bs_proj_errno(errno);
        }
        if (pos >= cap) return -2;
        out[pos++] = ch;
        if (ch == '\n') return (int64_t)pos;
    }
}

static inline int32_t bs_proj_fd_poll(const int32_t *fds, uint64_t n, int32_t timeout_ms,
                                      int32_t *revents, uint64_t rn) {
    if (n > 16u || rn < n) return BS_PERR_INVAL;
    struct pollfd pfd[16];
    for (uint64_t i = 0; i < n; i++) {
        pfd[i] = (struct pollfd){.fd = fds ? fds[i] : -1, .events = POLLIN, .revents = 0};
        if (revents) revents[i] = 0;
    }
    uint64_t deadline = timeout_ms >= 0 ? bs_posix_ipc_deadline((uint64_t)timeout_ms) : 0;
    for (;;) {
        int wait_ms = -1;
        if (timeout_ms >= 0) {
            uint64_t now = bs_posix_ipc_now_ms();
            if (now >= deadline) return 0;
            uint64_t left = deadline - now;
            wait_ms = left > (uint64_t)INT_MAX ? INT_MAX : (int)left;
        }
        int rc = poll(pfd, (nfds_t)n, wait_ms);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return bs_proj_errno(errno);
        }
        for (uint64_t i = 0; i < n; i++) {
            int32_t m = 0;
            if (pfd[i].revents & POLLIN) m |= 1;
            if (pfd[i].revents & POLLHUP) m |= 2;
            if (pfd[i].revents & (POLLERR | POLLNVAL)) m |= 4;
            revents[i] = m;
        }
        return rc;
    }
}

static inline int64_t bs_proj_fd_send_file(int32_t dst_fd, const uint8_t *path, uint64_t n, int32_t timeout_ms) {
    char *s = bs_proj_cstr(path, n);
    if (!s) return BS_PERR_INVAL;
    int src = open(s, O_RDONLY | O_CLOEXEC);
    int e = bs_proj_free_errno(s);
    if (src < 0) return bs_proj_errno(e);
    uint8_t buf[65536];
    int64_t total = 0;
    for (;;) {
        ssize_t r = read(src, buf, sizeof buf);
        if (r == 0) break;
        if (r < 0) {
            if (errno == EINTR) continue;
            return bs_proj_close_errno(src);
        }
        int64_t w = bs_proj_fd_write(dst_fd, timeout_ms, buf, (uint64_t)r);
        if (w < 0) { close(src); return w; }
        total += w;
    }
    close(src);
    return total;
}

static inline int64_t bs_proj_unix_connect(const uint8_t *path, uint64_t n, int32_t timeout_ms) {
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    if (!path || n == 0 || n >= sizeof(addr.sun_path) || memchr(path, 0, (size_t)n) != NULL)
        return BS_PERR_INVAL;
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, (size_t)n);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return bs_proj_errno(errno);
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    (void)bs_posix_ipc_no_sigpipe(fd);
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + (size_t)n + 1u);
    if (connect(fd, (const struct sockaddr *)&addr, alen) != 0) {
        if (errno != EINPROGRESS && errno != EAGAIN) return bs_proj_close_errno(fd);
        uint64_t deadline = bs_posix_ipc_deadline(timeout_ms > 0 ? (uint64_t)timeout_ms : 0u);
        int w = bs_posix_ipc_wait(fd, POLLOUT, deadline);
        if (w == 0) { close(fd); return -1; }
        if (w < 0) return bs_proj_close_errno(fd);
        int so_err = 0;
        socklen_t slen = sizeof so_err;
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
            if (so_err) errno = so_err;
            return bs_proj_close_errno(fd);
        }
    }
    return (int64_t)fd;
}

static inline char **bs_proj_split_nul(const uint8_t *buf, uint64_t n, char **backing, size_t *count_out) {
    *backing = NULL;
    *count_out = 0;
    if (n == 0) return (char **)calloc(1, sizeof(char *));
    if (!buf || n > (4uLL << 20)) return NULL;
    char *copy = (char *)malloc((size_t)n + 1u);
    if (!copy) return NULL;
    memcpy(copy, buf, (size_t)n);
    copy[n] = '\0';
    size_t cnt = 0;
    for (size_t i = 0; i < (size_t)n; i++)
        if (copy[i] == '\0') cnt++;
    if (copy[n - 1u] != '\0') cnt++;
    char **arr = (char **)calloc(cnt + 1u, sizeof(char *));
    if (!arr) { free(copy); return NULL; }
    size_t idx = 0, start = 0;
    for (size_t i = 0; i < (size_t)n; i++)
        if (copy[i] == '\0') { arr[idx++] = copy + start; start = i + 1u; }
    if (start < (size_t)n) arr[idx++] = copy + start;
    arr[idx] = NULL;
    *backing = copy;
    *count_out = idx;
    return arr;
}

static inline void bs_proj_close_above(int keep0, int keep1, int keep2) {
    long maxfd = sysconf(_SC_OPEN_MAX);
    if (maxfd < 0 || maxfd > 4096) maxfd = 4096;
    for (int fd = 3; fd < (int)maxfd; fd++)
        if (fd != keep0 && fd != keep1 && fd != keep2) (void)close(fd);
}

static inline void bs_proj_write_errno(int fd, int err) {
    const uint8_t *p = (const uint8_t *)&err;
    size_t left = sizeof err;
    while (left > 0) {
        ssize_t wr = write(fd, p, left);
        if (wr > 0) { p += (size_t)wr; left -= (size_t)wr; continue; }
        if (wr < 0 && errno == EINTR) continue;
        break;
    }
}

static inline void bs_proj_export_fd(int fd, const char *name) {
    if (fd < 0) return;
    char num[32];
    (void)fcntl(fd, F_SETFD, 0);
    snprintf(num, sizeof num, "%d", fd);
    (void)setenv(name, num, 1);
}

static inline int32_t bs_proj_decode_status(int st) {
    if (WIFEXITED(st)) return (int32_t)WEXITSTATUS(st);
    if (WIFSIGNALED(st)) return (int32_t)(-(100 + WTERMSIG(st)));
    return -2;
}

static inline int32_t bs_proj_kill_wait(pid_t pid) {
    int st = 0;
    (void)kill(pid, SIGKILL);
    while (waitpid(pid, &st, 0) < 0)
        if (errno != EINTR) return -2;
    return bs_proj_decode_status(st);
}

static inline int32_t bs_proj_proc_wait(int64_t pid_in, int32_t timeout_ms, uint32_t kill_mode) {
    pid_t pid = (pid_t)pid_in;
    if (pid <= 0) return -2;
    if (kill_mode == 2u) return bs_proj_kill_wait(pid);
    int st = 0;
    uint64_t deadline = timeout_ms > 0 ? bs_posix_ipc_deadline((uint64_t)timeout_ms) : 0;
    for (;;) {
        pid_t r = waitpid(pid, &st, timeout_ms < 0 ? 0 : WNOHANG);
        if (r == pid) return bs_proj_decode_status(st);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -2;
        }
        if (timeout_ms == 0 || bs_posix_ipc_now_ms() >= deadline)
            return kill_mode == 1u ? bs_proj_kill_wait(pid) : -1;
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 5000000L};
        (void)nanosleep(&ts, NULL);
    }
}

static inline int64_t bs_proj_proc_spawn(const uint8_t *argv_b, uint64_t argv_n,
                                         const uint8_t *cwd_b, uint64_t cwd_n,
                                         const uint8_t *env_b, uint64_t env_n,
                                         const uint8_t *err_b, uint64_t err_n,
                                         uint32_t sock_flags, int32_t *out_fds, uint64_t out_n) {
    if (!out_fds || out_n < 4u) return BS_PERR_INVAL;
    out_fds[0] = out_fds[1] = out_fds[2] = out_fds[3] = -1;
    char *ab = NULL, *eb = NULL;
    size_t ac = 0, ec = 0;
    char **argv = bs_proj_split_nul(argv_b, argv_n, &ab, &ac);
    char **envv = bs_proj_split_nul(env_b, env_n, &eb, &ec);
    char *cwd = cwd_n > 0 ? bs_proj_cstr(cwd_b, cwd_n) : NULL;
    char *errp = err_n > 0 ? bs_proj_cstr(err_b, err_n) : NULL;
    void *owned[6] = {argv, ab, envv, eb, cwd, errp};
    int in_p[2] = {-1, -1}, out_p[2] = {-1, -1}, bk[2] = {-1, -1}, tk[2] = {-1, -1};
    int exec_p[2] = {-1, -1};
    int err_fd = -1, rc_err = EINVAL;
    if (!argv || ac == 0 || !envv || (cwd_n > 0 && !cwd) || (err_n > 0 && !errp)) goto fail;
    if (pipe(in_p) != 0 || pipe(out_p) != 0 || pipe(exec_p) != 0) { rc_err = errno; goto fail; }
    if (fcntl(exec_p[0], F_SETFD, FD_CLOEXEC) != 0 || fcntl(exec_p[1], F_SETFD, FD_CLOEXEC) != 0) {
        rc_err = errno;
        goto fail;
    }
    if ((sock_flags & 1u) && socketpair(AF_UNIX, SOCK_STREAM, 0, bk) != 0) { rc_err = errno; goto fail; }
    if ((sock_flags & 2u) && socketpair(AF_UNIX, SOCK_STREAM, 0, tk) != 0) { rc_err = errno; goto fail; }
    err_fd = open(errp ? errp : "/dev/null", O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (err_fd < 0) { rc_err = errno; goto fail; }
    pid_t pid = fork();
    if (pid < 0) { rc_err = errno; goto fail; }
    if (pid == 0) {
        (void)signal(SIGPIPE, SIG_DFL);
        if (dup2(in_p[0], STDIN_FILENO) < 0 || dup2(out_p[1], STDOUT_FILENO) < 0 ||
            dup2(err_fd, STDERR_FILENO) < 0) {
            bs_proj_write_errno(exec_p[1], errno);
            _exit(126);
        }
        if (cwd && chdir(cwd) != 0) {
            bs_proj_write_errno(exec_p[1], errno);
            _exit(126);
        }
        for (size_t i = 0; i < ec; i++) {
            char *eq = strchr(envv[i], '=');
            if (eq) { *eq = '\0'; (void)setenv(envv[i], eq + 1, 1); }
        }
        bs_proj_export_fd(bk[1], "BLOODSHOT_PLATE_FD");
        bs_proj_export_fd(tk[1], "BLOODSHOT_TAKE_FD");
        bs_proj_close_above(bk[1], tk[1], exec_p[1]);
        execvp(argv[0], argv);
        bs_proj_write_errno(exec_p[1], errno);
        _exit(127);
    }
    bs_proj_close_all((int[]){in_p[0], out_p[1], err_fd, bk[1], tk[1], exec_p[1]}, 6);
    in_p[0] = out_p[1] = err_fd = bk[1] = tk[1] = exec_p[1] = -1;
    // Wait on the close-on-exec pipe so execvp/chdir failures return the real errno.
    int child_err = 0;
    size_t got = 0;
    while (got < sizeof child_err) {
        ssize_t rd = read(exec_p[0], (uint8_t *)&child_err + got, sizeof child_err - got);
        if (rd > 0) { got += (size_t)rd; continue; }
        if (rd < 0 && errno == EINTR) continue;
        break;
    }
    (void)close(exec_p[0]);
    exec_p[0] = -1;
    if (got > 0) {
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        rc_err = (got == sizeof child_err && child_err > 0) ? child_err : EIO;
        goto fail;
    }
    (void)fcntl(in_p[1], F_SETFD, FD_CLOEXEC);
    (void)fcntl(out_p[0], F_SETFD, FD_CLOEXEC);
    bs_proj_nosigpipe(in_p[1]);
    if (bk[0] >= 0) { (void)fcntl(bk[0], F_SETFD, FD_CLOEXEC); bs_proj_nosigpipe(bk[0]); }
    if (tk[0] >= 0) { (void)fcntl(tk[0], F_SETFD, FD_CLOEXEC); bs_proj_nosigpipe(tk[0]); }
    out_fds[0] = in_p[1];
    out_fds[1] = out_p[0];
    out_fds[2] = bk[0];
    out_fds[3] = tk[0];
    bs_proj_free_all(owned, 6);
    return (int64_t)pid;
fail:
    bs_proj_close_all((int[]){in_p[0], in_p[1], out_p[0], out_p[1], bk[0], bk[1], tk[0], tk[1],
                              exec_p[0], exec_p[1], err_fd}, 11);
    bs_proj_free_all(owned, 6);
    return bs_proj_errno(rc_err ? rc_err : EINVAL);
}

static inline void bs_proj_exec_child(int in_fd, int out_fd, int err_fd, const char *cwd, char *const *argv) {
    (void)signal(SIGPIPE, SIG_DFL);
    if (dup2(in_fd, STDIN_FILENO) < 0 || dup2(out_fd, STDOUT_FILENO) < 0 ||
        dup2(err_fd, STDERR_FILENO) < 0) _exit(126);
    if (cwd && chdir(cwd) != 0) _exit(126);
    bs_proj_close_above(-1, -1, -1);
    execvp(argv[0], argv);
    _exit(127);
}

static inline int32_t bs_proj_pipe_run(const uint8_t *a1_b, uint64_t a1_n,
                                       const uint8_t *a2_b, uint64_t a2_n,
                                       const uint8_t *cwd2_b, uint64_t cwd2_n,
                                       const uint8_t *e1_b, uint64_t e1_n,
                                       const uint8_t *e2_b, uint64_t e2_n,
                                       int32_t t1_ms, int32_t t2_ms,
                                       int32_t *out_codes, uint64_t out_n) {
    if (!out_codes || out_n < 2u) return BS_PERR_INVAL;
    out_codes[0] = out_codes[1] = -2;
    char *b1 = NULL, *b2 = NULL;
    size_t c1 = 0, c2 = 0;
    char **v1 = bs_proj_split_nul(a1_b, a1_n, &b1, &c1);
    char **v2 = bs_proj_split_nul(a2_b, a2_n, &b2, &c2);
    char *cwd2 = cwd2_n > 0 ? bs_proj_cstr(cwd2_b, cwd2_n) : NULL;
    char *e1 = e1_n > 0 ? bs_proj_cstr(e1_b, e1_n) : NULL;
    char *e2 = e2_n > 0 ? bs_proj_cstr(e2_b, e2_n) : NULL;
    void *owned[7] = {v1, b1, v2, b2, cwd2, e1, e2};
    int p[2] = {-1, -1}, ef1 = -1, ef2 = -1, dn = -1, rc_err = EINVAL;
    if (!v1 || c1 == 0 || !v2 || c2 == 0 || (cwd2_n && !cwd2) || (e1_n && !e1) || (e2_n && !e2)) goto fail;
    if (pipe(p) != 0) { rc_err = errno; goto fail; }
    dn = open("/dev/null", O_RDWR);
    ef1 = open(e1 ? e1 : "/dev/null", O_WRONLY | O_CREAT | O_TRUNC, 0600);
    ef2 = open(e2 ? e2 : "/dev/null", O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (dn < 0 || ef1 < 0 || ef2 < 0) { rc_err = errno; goto fail; }
    pid_t p2 = fork();
    if (p2 < 0) { rc_err = errno; goto fail; }
    if (p2 == 0) bs_proj_exec_child(p[0], dn, ef2, cwd2, v2);
    pid_t p1 = fork();
    if (p1 < 0) {
        rc_err = errno;
        (void)bs_proj_proc_wait(p2, 0, 2u);
        goto fail;
    }
    if (p1 == 0) bs_proj_exec_child(dn, p[1], ef1, NULL, v1);
    bs_proj_close_all((int[]){p[0], p[1], dn, ef1, ef2}, 5);
    bs_proj_free_all(owned, 7);
    int32_t r1 = bs_proj_proc_wait(p1, t1_ms, 0u);
    if (r1 == -1) {
        out_codes[0] = bs_proj_proc_wait(p1, 0, 2u);
        out_codes[1] = bs_proj_proc_wait(p2, 0, 2u);
        return -1;
    }
    out_codes[0] = r1;
    int32_t r2 = bs_proj_proc_wait(p2, t2_ms, 0u);
    if (r2 == -1) {
        out_codes[1] = bs_proj_proc_wait(p2, 0, 2u);
        return -2;
    }
    out_codes[1] = r2;
    return 0;
fail:
    bs_proj_close_all((int[]){p[0], p[1], dn, ef1, ef2}, 5);
    bs_proj_free_all(owned, 7);
    return bs_proj_errno(rc_err ? rc_err : EINVAL);
}

#endif
#endif
