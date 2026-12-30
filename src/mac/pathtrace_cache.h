// Optional versioned, checksummed binary disk cache for immutable pathtrace tables
// and Metal binary archives. Shared across worktrees via $BLOODSHOT_METAL_CACHE,
// $XDG_CACHE_HOME/bloodshot/metal, or $HOME/.cache/bloodshot/metal (falling back to
// target/.metal-cache only when HOME is unset and target/ already exists). Stays
// silent and inert when unwritable or when BLOODSHOT_NO_CACHE is set and non-zero.
#pragma once

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#pragma GCC visibility push(hidden)

#define BS_CACHE_MAGIC_NOISE 0x424d544e4f495345ull // "BMTNOISE"
#define BS_CACHE_MAGIC_GGX   0x424d544747584c55ull // "BMTGGXLU"

typedef struct {
    uint64_t magic;
    uint64_t version;
    uint64_t device_id;
    uint64_t source_hash;
    uint64_t payload_bytes;
    uint64_t payload_fnv1a;
} BsCacheHeader;
static_assert(sizeof(BsCacheHeader) == 48);

static inline uint64_t bs_cache_fnv1a(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i)
        h = (h ^ (uint64_t)p[i]) * 1099511628211ull;
    return h;
}

static inline uint64_t bs_cache_fnv1a_init(void) {
    return 14695981039346656037ull;
}

static inline uint64_t bs_cache_mix_os(uint64_t h) {
    char ver[64] = {0};
    size_t len = sizeof(ver) - 1;
    if (sysctlbyname("kern.osversion", ver, &len, NULL, 0) == 0 && len > 0)
        h = bs_cache_fnv1a(h, ver, len);
    return h;
}

static inline bool bs_cache_disabled(void) {
    const char *v = getenv("BLOODSHOT_NO_CACHE");
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

static inline bool bs_cache_dir_safe(const char *dir) {
    struct stat st;
    return dir && lstat(dir, &st) == 0 && S_ISDIR(st.st_mode) &&
           st.st_uid == geteuid() && (st.st_mode & 0022) == 0;
}

static inline bool bs_cache_file_safe(const char *path) {
    struct stat st;
    return path && lstat(path, &st) == 0 && S_ISREG(st.st_mode) &&
           st.st_size > 0 && st.st_uid == geteuid() && (st.st_mode & 0022) == 0;
}

static inline bool bs_cache_mkdir_p(const char *dir) {
    struct stat st;
    if (lstat(dir, &st) == 0) {
        return S_ISDIR(st.st_mode) && st.st_uid == geteuid() && (st.st_mode & 0022) == 0;
    }
    char buf[PATH_MAX];
    size_t len = strlen(dir);
    if (len == 0 || len >= sizeof(buf)) return false;
    memcpy(buf, dir, len + 1);
    for (char *p = buf + 1; *p != '\0'; ++p) {
        if (*p == '/' && p[-1] != '/') {
            *p = '\0';
            if (mkdir(buf, 0700) != 0 && errno != EEXIST) return false;
            *p = '/';
        }
    }
    if (mkdir(buf, 0700) != 0 && errno != EEXIST) return false;
    return bs_cache_dir_safe(buf);
}

static inline bool bs_cache_dir(char *out, size_t cap) {
    if (!out || cap == 0 || bs_cache_disabled()) return false;
    const char *explicit_dir = getenv("BLOODSHOT_METAL_CACHE");
    const char *xdg = getenv("XDG_CACHE_HOME");
    const char *home = getenv("HOME");
    int n = 0;
    if (explicit_dir && explicit_dir[0] != '\0') {
        n = snprintf(out, cap, "%s", explicit_dir);
    } else if (xdg && xdg[0] != '\0') {
        n = snprintf(out, cap, "%s/bloodshot/metal", xdg);
    } else if (home && home[0] != '\0') {
        n = snprintf(out, cap, "%s/.cache/bloodshot/metal", home);
    } else {
        struct stat st;
        if (stat("target", &st) != 0 || !S_ISDIR(st.st_mode)) return false;
        n = snprintf(out, cap, "target/.metal-cache");
    }
    if (n <= 0 || (size_t)n >= cap) return false;
    size_t len = (size_t)n;
    while (len > 1 && out[len - 1] == '/') out[--len] = '\0';
    return bs_cache_mkdir_p(out);
}

static inline bool bs_cache_available(void) {
    char dir[PATH_MAX];
    return bs_cache_dir(dir, sizeof(dir));
}

static inline bool bs_cache_read_all(int fd, void *dst, size_t len) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, p + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += (size_t)n;
    }
    return true;
}

static inline bool bs_cache_write_all(int fd, const void *src, size_t len) {
    const uint8_t *p = (const uint8_t *)src;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, p + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static inline bool bs_cache_path(char *out, size_t cap, const char *dir, const char *kind,
                                 uint64_t device_id, uint64_t source_hash) {
    int n = snprintf(out, cap, "%s/%s-%llx-%llx.bin",
                     dir, kind, (unsigned long long)device_id, (unsigned long long)source_hash);
    return n > 0 && (size_t)n < cap;
}

static inline bool bs_cache_read(const char *kind, uint64_t magic, uint64_t version,
                                 uint64_t device_id, uint64_t source_hash,
                                 void *dst, size_t payload_bytes) {
    char dir[PATH_MAX], path[PATH_MAX];
    if (!dst || !bs_cache_dir(dir, sizeof(dir))) return false;
    if (!bs_cache_path(path, sizeof(path), dir, kind, device_id, source_hash)) return false;
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st;
    bool ok = false;
    BsCacheHeader hdr;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
        st.st_uid == geteuid() && (st.st_mode & 0022) == 0 &&
        (uint64_t)st.st_size == sizeof(BsCacheHeader) + (uint64_t)payload_bytes &&
        bs_cache_read_all(fd, &hdr, sizeof(hdr)) &&
        hdr.magic == magic && hdr.version == version &&
        hdr.device_id == device_id && hdr.source_hash == source_hash &&
        hdr.payload_bytes == (uint64_t)payload_bytes &&
        bs_cache_read_all(fd, dst, payload_bytes) &&
        bs_cache_fnv1a(bs_cache_fnv1a_init(), dst, payload_bytes) == hdr.payload_fnv1a) {
        ok = true;
    }
    close(fd);
    return ok;
}

static inline void bs_cache_write(const char *kind, uint64_t magic, uint64_t version,
                                  uint64_t device_id, uint64_t source_hash,
                                  const void *src, size_t payload_bytes) {
    char dir[PATH_MAX], path[PATH_MAX], tmp[PATH_MAX];
    if (!src || !bs_cache_dir(dir, sizeof(dir))) return;
    if (!bs_cache_path(path, sizeof(path), dir, kind, device_id, source_hash)) return;
    static uint64_t seq = 0;
    int tn = snprintf(tmp, sizeof(tmp), "%s/.%s-%llx-%llx.tmp.%ld.%llu.%u",
                      dir, kind, (unsigned long long)device_id, (unsigned long long)source_hash,
                      (long)getpid(), (unsigned long long)++seq, (unsigned)arc4random());
    if (tn <= 0 || (size_t)tn >= sizeof(tmp)) return;
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return;
    BsCacheHeader hdr = {
        .magic = magic,
        .version = version,
        .device_id = device_id,
        .source_hash = source_hash,
        .payload_bytes = (uint64_t)payload_bytes,
        .payload_fnv1a = bs_cache_fnv1a(bs_cache_fnv1a_init(), src, payload_bytes),
    };
    bool ok = bs_cache_write_all(fd, &hdr, sizeof(hdr)) &&
              bs_cache_write_all(fd, src, payload_bytes);
    if (close(fd) != 0) ok = false;
    if (!ok || rename(tmp, path) != 0) unlink(tmp);
}

#pragma GCC visibility pop
