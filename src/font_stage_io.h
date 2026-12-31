// Bounded font-file reader and private per-process standalone font stager for
// `path#PostScriptName` collection extraction (macOS, Linux, Windows).
// Only `static` helpers live here; each platform's text TU exports the two
// `bloodshot_font_*` entry points.
#pragma once

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BS_FONT_STAGE_MAX_BYTES 268435456uLL // 256 MiB (matches TTC_MAX_EXTRACT_BYTES)
#define BS_FONT_STAGE_PATH_CAP  4096u
#define BS_FONT_STAGE_NAME_LEN  68uLL        // 64 lowercase hex + ".ttf" or ".otf"

static bool bs_font_stage_valid_name(const uint8_t *name, uint64_t len) {
    if (!name || len != BS_FONT_STAGE_NAME_LEN) return false;
    for (uint64_t i = 0u; i < 64u; i++) {
        uint8_t c = name[i];
        bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) return false;
    }
    return memcmp(name + 64u, ".ttf", 4u) == 0 || memcmp(name + 64u, ".otf", 4u) == 0;
}

#ifdef _WIN32

#include <stdlib.h>
#include <wchar.h>

static SRWLOCK  bs_fs_lock = SRWLOCK_INIT;
static WCHAR    bs_fs_dir[MAX_PATH + 96];
static bool     bs_fs_atexit_registered = false;
static uint64_t bs_fs_seq = 0u;

static bool bs_font_stage_is_owned_wname(const WCHAR *wname) {
    if (!wname) return false;
    if (wcsncmp(wname, L".tmp.", 5u) == 0 && wname[5] != L'\0') {
        for (size_t i = 5u; wname[i] != L'\0'; i++) {
            if (wname[i] < L'0' || wname[i] > L'9') return false;
        }
        return true;
    }
    uint8_t ascii[68];
    for (size_t i = 0u; i < 68u; i++) {
        if (wname[i] == L'\0' || wname[i] > 0x7fu) return false;
        ascii[i] = (uint8_t)wname[i];
    }
    if (wname[68] != L'\0') return false;
    return bs_font_stage_valid_name(ascii, BS_FONT_STAGE_NAME_LEN);
}

static void bs_font_stage_cleanup(void) {
    if (bs_fs_dir[0] == L'\0') return;
    WCHAR pat[MAX_PATH + 112];
    int pn = swprintf(pat, sizeof(pat) / sizeof(pat[0]), L"%ls\\*", bs_fs_dir);
    if (pn <= 0 || (size_t)pn >= sizeof(pat) / sizeof(pat[0])) return;
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pat, &fd);
    if (hf != INVALID_HANDLE_VALUE) {
        do {
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
            if ((fd.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0u) continue;
            if (!bs_font_stage_is_owned_wname(fd.cFileName)) continue;
            WCHAR item[MAX_PATH + 192];
            int in = swprintf(item, sizeof(item) / sizeof(item[0]), L"%ls\\%ls", bs_fs_dir, fd.cFileName);
            if (in > 0 && (size_t)in < sizeof(item) / sizeof(item[0])) {
                (void)DeleteFileW(item);
            }
        } while (FindNextFileW(hf, &fd));
        (void)FindClose(hf);
    }
    (void)RemoveDirectoryW(bs_fs_dir);
}

static uint64_t bs_font_file_read_impl(const uint8_t *path, uint64_t path_len,
                                       uint8_t *out, uint64_t cap) {
    if (!path || path_len == 0u || path_len >= BS_FONT_STAGE_PATH_CAP) return 0u;
    if (memchr(path, 0, (size_t)path_len) != NULL) return 0u;
    WCHAR wpath[BS_FONT_STAGE_PATH_CAP];
    int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                 (const char *)path, (int)path_len,
                                 wpath, (int)(BS_FONT_STAGE_PATH_CAP - 1u));
    if (wn <= 0) return 0u;
    wpath[wn] = L'\0';
    HANDLE h = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return 0u;
    LARGE_INTEGER sz;
    if (GetFileType(h) != FILE_TYPE_DISK || !GetFileSizeEx(h, &sz) ||
        sz.QuadPart <= 0 || (uint64_t)sz.QuadPart > BS_FONT_STAGE_MAX_BYTES) {
        CloseHandle(h);
        return 0u;
    }
    uint64_t total = (uint64_t)sz.QuadPart;
    if (!out || cap < total) {
        CloseHandle(h);
        return total;
    }
    uint64_t got = 0u;
    while (got < total) {
        DWORD want = (DWORD)(total - got);
        DWORD nread = 0u;
        if (!ReadFile(h, out + got, want, &nread, NULL) || nread == 0u) {
            CloseHandle(h);
            return 0u;
        }
        got += (uint64_t)nread;
    }
    CloseHandle(h);
    return total;
}

static uint64_t bs_font_stage_write_impl(const uint8_t *name, uint64_t name_len,
                                         const uint8_t *data, uint64_t data_len,
                                         uint8_t *out_path, uint64_t out_cap) {
    if (!bs_font_stage_valid_name(name, name_len)) return 0u;
    if (!data || data_len == 0u || data_len > BS_FONT_STAGE_MAX_BYTES) return 0u;
    if (!out_path || out_cap == 0u) return 0u;

    WCHAR wname[69];
    for (size_t i = 0u; i < 68u; i++) wname[i] = (WCHAR)name[i];
    wname[68] = L'\0';

    AcquireSRWLockExclusive(&bs_fs_lock);
    if (bs_fs_dir[0] == L'\0') {
        WCHAR base[MAX_PATH + 1];
        DWORD blen = GetTempPathW(MAX_PATH + 1u, base);
        if (blen == 0u || blen > MAX_PATH) {
            ReleaseSRWLockExclusive(&bs_fs_lock);
            return 0u;
        }
        unsigned long pid = (unsigned long)GetCurrentProcessId();
        unsigned long long tick = (unsigned long long)GetTickCount64();
        bool created = false;
        for (unsigned attempt = 0u; attempt < 16u; attempt++) {
            int n = swprintf(bs_fs_dir, sizeof(bs_fs_dir) / sizeof(bs_fs_dir[0]),
                             L"%lsbloodshot-fonts-%lu-%llu-%u", base, pid, tick, attempt);
            if (n > 0 && (size_t)n < sizeof(bs_fs_dir) / sizeof(bs_fs_dir[0]) &&
                CreateDirectoryW(bs_fs_dir, NULL)) {
                created = true;
                break;
            }
        }
        if (!created) {
            bs_fs_dir[0] = L'\0';
            ReleaseSRWLockExclusive(&bs_fs_lock);
            return 0u;
        }
        if (!bs_fs_atexit_registered && atexit(bs_font_stage_cleanup) == 0) {
            bs_fs_atexit_registered = true;
        }
    }

    WCHAR wdst[MAX_PATH + 192];
    int dn = swprintf(wdst, sizeof(wdst) / sizeof(wdst[0]), L"%ls\\%ls", bs_fs_dir, wname);
    if (dn <= 0 || (size_t)dn >= sizeof(wdst) / sizeof(wdst[0])) {
        ReleaseSRWLockExclusive(&bs_fs_lock);
        return 0u;
    }

    char utf8[BS_FONT_STAGE_PATH_CAP];
    int un = WideCharToMultiByte(CP_UTF8, 0, wdst, dn, utf8, (int)sizeof(utf8), NULL, NULL);
    if (un <= 0 || (uint64_t)un > out_cap) {
        ReleaseSRWLockExclusive(&bs_fs_lock);
        return 0u;
    }

    WIN32_FILE_ATTRIBUTE_DATA info;
    if (GetFileAttributesExW(wdst, GetFileExInfoStandard, &info)) {
        uint64_t fsz = ((uint64_t)info.nFileSizeHigh << 32) | (uint64_t)info.nFileSizeLow;
        bool bad = (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0u;
        ReleaseSRWLockExclusive(&bs_fs_lock);
        if (bad || fsz != data_len) return 0u;
        memcpy(out_path, utf8, (size_t)un);
        return (uint64_t)un;
    }
    if (GetLastError() != ERROR_FILE_NOT_FOUND) {
        ReleaseSRWLockExclusive(&bs_fs_lock);
        return 0u;
    }

    WCHAR wtmp[MAX_PATH + 192];
    int tn = swprintf(wtmp, sizeof(wtmp) / sizeof(wtmp[0]),
                      L"%ls\\.tmp.%llu", bs_fs_dir, (unsigned long long)(++bs_fs_seq));
    if (tn <= 0 || (size_t)tn >= sizeof(wtmp) / sizeof(wtmp[0])) {
        ReleaseSRWLockExclusive(&bs_fs_lock);
        return 0u;
    }
    HANDLE h = CreateFileW(wtmp, GENERIC_WRITE, 0, NULL, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        ReleaseSRWLockExclusive(&bs_fs_lock);
        return 0u;
    }
    uint64_t sent = 0u;
    bool ok = true;
    while (sent < data_len) {
        DWORD want = (DWORD)(data_len - sent);
        DWORD wrote = 0u;
        if (!WriteFile(h, data + sent, want, &wrote, NULL) || wrote == 0u) {
            ok = false;
            break;
        }
        sent += (uint64_t)wrote;
    }
    if (!CloseHandle(h)) ok = false;
    if (ok && !MoveFileExW(wtmp, wdst, 0)) ok = false;
    if (!ok) DeleteFileW(wtmp);
    ReleaseSRWLockExclusive(&bs_fs_lock);
    if (!ok) return 0u;
    memcpy(out_path, utf8, (size_t)un);
    return (uint64_t)un;
}

#else

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

static pthread_once_t  bs_fs_atfork_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t bs_fs_mu = PTHREAD_MUTEX_INITIALIZER;
static char            bs_fs_dir[BS_FONT_STAGE_PATH_CAP];
static pid_t           bs_fs_pid = 0;
static bool            bs_fs_atexit_registered = false;
static uint64_t        bs_fs_seq = 0u;

static void bs_font_stage_atfork_prepare(void) {
    (void)pthread_mutex_lock(&bs_fs_mu);
}

static void bs_font_stage_atfork_parent(void) {
    (void)pthread_mutex_unlock(&bs_fs_mu);
}

static void bs_font_stage_atfork_child(void) {
    bs_fs_dir[0] = '\0';
    bs_fs_pid = 0;
    bs_fs_seq = 0u;
    (void)pthread_mutex_unlock(&bs_fs_mu);
}

static void bs_font_stage_register_atfork(void) {
    (void)pthread_atfork(bs_font_stage_atfork_prepare,
                         bs_font_stage_atfork_parent,
                         bs_font_stage_atfork_child);
}

static void bs_font_stage_cleanup(void) {
    if (bs_fs_dir[0] == '\0' || getpid() != bs_fs_pid) return;
    int dfd = open(bs_fs_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) return;
    DIR *d = fdopendir(dfd);
    if (!d) {
        close(dfd);
        return;
    }
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        (void)unlinkat(dfd, ent->d_name, 0);
    }
    closedir(d);
    (void)rmdir(bs_fs_dir);
}

static uint64_t bs_font_file_read_impl(const uint8_t *path, uint64_t path_len,
                                       uint8_t *out, uint64_t cap) {
    if (!path || path_len == 0u || path_len >= BS_FONT_STAGE_PATH_CAP) return 0u;
    if (memchr(path, 0, (size_t)path_len) != NULL) return 0u;
    char cpath[BS_FONT_STAGE_PATH_CAP];
    memcpy(cpath, path, (size_t)path_len);
    cpath[path_len] = '\0';

    int fd = open(cpath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0u;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || (uint64_t)st.st_size > BS_FONT_STAGE_MAX_BYTES) {
        close(fd);
        return 0u;
    }
    uint64_t total = (uint64_t)st.st_size;
    if (!out || cap < total) {
        close(fd);
        return total;
    }
    uint64_t got = 0u;
    while (got < total) {
        ssize_t r = read(fd, out + got, (size_t)(total - got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            close(fd);
            return 0u;
        }
        got += (uint64_t)r;
    }
    close(fd);
    return total;
}

static uint64_t bs_font_stage_write_impl(const uint8_t *name, uint64_t name_len,
                                         const uint8_t *data, uint64_t data_len,
                                         uint8_t *out_path, uint64_t out_cap) {
    if (!bs_font_stage_valid_name(name, name_len)) return 0u;
    if (!data || data_len == 0u || data_len > BS_FONT_STAGE_MAX_BYTES) return 0u;
    if (!out_path || out_cap == 0u) return 0u;

    (void)pthread_once(&bs_fs_atfork_once, bs_font_stage_register_atfork);
    pthread_mutex_lock(&bs_fs_mu);
    if (bs_fs_dir[0] == '\0' || bs_fs_pid != getpid()) {
        const char *base = getenv("TMPDIR");
        if (!base || base[0] != '/') base = "/tmp";
        size_t blen = strlen(base);
        while (blen > 1u && base[blen - 1u] == '/') blen--;
        char tmpl[BS_FONT_STAGE_PATH_CAP];
        const char *sep = (blen == 1u && base[0] == '/') ? "" : "/";
        int n = snprintf(tmpl, sizeof(tmpl), "%.*s%sbloodshot-fonts-XXXXXX",
                         (int)(blen < 3000u ? blen : 3000u), base, sep);
        if (blen >= 3000u || n <= 0 || (size_t)n >= sizeof(tmpl) || !mkdtemp(tmpl)) {
            pthread_mutex_unlock(&bs_fs_mu);
            return 0u;
        }
        memcpy(bs_fs_dir, tmpl, (size_t)n + 1u);
        if (!bs_fs_atexit_registered && atexit(bs_font_stage_cleanup) == 0) {
            bs_fs_atexit_registered = true;
        }
        bs_fs_pid = getpid();
    }

    char dst[BS_FONT_STAGE_PATH_CAP];
    int dn = snprintf(dst, sizeof(dst), "%s/%.*s", bs_fs_dir, (int)name_len, (const char *)name);
    if (dn <= 0 || (size_t)dn >= sizeof(dst) || (uint64_t)dn > out_cap) {
        pthread_mutex_unlock(&bs_fs_mu);
        return 0u;
    }

    struct stat st;
    if (lstat(dst, &st) == 0) {
        bool ok = S_ISREG(st.st_mode) && st.st_uid == geteuid() && (uint64_t)st.st_size == data_len;
        pthread_mutex_unlock(&bs_fs_mu);
        if (!ok) return 0u;
        memcpy(out_path, dst, (size_t)dn);
        return (uint64_t)dn;
    }
    if (errno != ENOENT) {
        pthread_mutex_unlock(&bs_fs_mu);
        return 0u;
    }

    char tmp[BS_FONT_STAGE_PATH_CAP];
    int tn = snprintf(tmp, sizeof(tmp), "%s/.tmp.%llu",
                      bs_fs_dir, (unsigned long long)(++bs_fs_seq));
    if (tn <= 0 || (size_t)tn >= sizeof(tmp)) {
        pthread_mutex_unlock(&bs_fs_mu);
        return 0u;
    }
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        pthread_mutex_unlock(&bs_fs_mu);
        return 0u;
    }
    uint64_t sent = 0u;
    bool ok = true;
    while (sent < data_len) {
        ssize_t w = write(fd, data + sent, (size_t)(data_len - sent));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            ok = false;
            break;
        }
        sent += (uint64_t)w;
    }
    if (close(fd) != 0) ok = false;
    if (ok && rename(tmp, dst) != 0) ok = false;
    if (!ok) (void)unlink(tmp);
    pthread_mutex_unlock(&bs_fs_mu);
    if (!ok) return 0u;
    memcpy(out_path, dst, (size_t)dn);
    return (uint64_t)dn;
}

#endif
