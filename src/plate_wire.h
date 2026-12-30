// Pure-binary plate.bin-rpc/1 (BKU1) protocol types and direct-socket client (C23, POSIX).
// Wire encode/decode helpers live in src/plate_wire_codec.h (included below).
//
// Matches the external stream-plate daemon's binary RPC framing:
//   - All integers are packed little-endian with no implicit padding.
//   - One request per AF_UNIX stream; client writes "BKU1" once, then one envelope:
//       op:u8  flags:u8  reserved:u16=0  id:u32  body_bytes:u32  body
//     When flags == 1 (direct <session>.sock auth), token:str is prepended inside body.
//   - Replies carry NO "BKU1" magic: zero or more 0x81 Heartbeat frames (empty body),
//     followed by one terminal reply frame (0x8f/0x90/0x9a) or 0x80 Error.
//     Reply flags and reserved must be 0, and id must match the request id.
//   - Primitives: bool = u8(0/1), str = u32 len + UTF-8, [T] = u32 count + packed T,
//     T? = bool + T (when true). Trailing bytes are rejected.
//   - Zero JSON on the wire.
#ifndef BLOODSHOT_PLATE_WIRE_H
#define BLOODSHOT_PLATE_WIRE_H

#include "posix_ipc.h"
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <afunix.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/un.h>
#endif

enum {
    BS_PW_ENVELOPE_BYTES = 12,
    BS_PW_FLAG_TOKEN = 1,
    BS_PW_MAX_META_BYTES = 4u * 1024u * 1024u,
    BS_PW_MAX_ARRAY_LEN = 65536u,
    BS_PW_MAX_ITEMS = 262144u,

    BS_PW_OP_SESSION_INFO = 0x0f,
    BS_PW_OP_RENDER_FRAME = 0x10,
    // 0x11..=0x19 and 0x1c..=0x1e are reserved by the external daemon's binary bridge.
    BS_PW_OP_RENDER_SEQUENCE = 0x1a,

    BS_PW_REP_ERROR = 0x80,
    BS_PW_REP_HEARTBEAT = 0x81,
    BS_PW_REP_SESSION_INFO = 0x8f,
    BS_PW_REP_RENDER_FRAME = 0x90,
    BS_PW_REP_RENDER_SEQUENCE = 0x9a,
};

typedef enum : uint8_t {
    BS_PW_ENGINE_CYCLES = 0,
    BS_PW_ENGINE_EEVEE = 1,
    BS_PW_ENGINE_AUTO = 2,
} BsPwEngine;

typedef enum : uint8_t {
    BS_PW_DEVICE_AUTO = 0,
    BS_PW_DEVICE_CPU = 1,
    BS_PW_DEVICE_GPU = 2,
    BS_PW_DEVICE_OPTIX = 3,
    BS_PW_DEVICE_METAL = 4,
} BsPwDevice;

typedef enum : uint8_t {
    BS_PW_FORMAT_PNG = 0,
    BS_PW_FORMAT_OPEN_EXR = 1,
    BS_PW_FORMAT_OPEN_EXR_MULTILAYER = 2,
} BsPwFormat;

_Static_assert(sizeof(BsPwEngine) == 1 && sizeof(BsPwDevice) == 1 && sizeof(BsPwFormat) == 1,
               "BKU1 wire enums must be 1 byte");

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
    size_t items;
} BsPwBuf;

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t pos;
    size_t items_left;
} BsPwCur;

typedef struct {
    uint8_t op;
    uint8_t flags;
    uint32_t id;
    uint32_t body_bytes;
} BsPwEnvelope;

typedef struct {
    const char *session;
    bool want_digest;
    const char *camera; // NULL for None
} BsPwSessionInfoReq;

typedef struct {
    char *session_id;
    uint32_t pid;
    uint64_t producer_generation;
    char *scene;
    char *filepath;
    bool dirty;
    char *sequence_digest; // NULL when absent
    char *producer;        // NULL when absent (optional trailing opt_str)
} BsPwSessionInfoRep;

typedef struct {
    const char *session;
    int32_t frame;
    uint32_t width;
    uint32_t height;
    uint32_t percentage;
    uint32_t samples;
    BsPwEngine engine;
    BsPwDevice device;
    BsPwFormat file_format;
    bool film_transparent;
    const char *camera; // NULL for None
    const char *scene;  // NULL for None
    const char *const *passes;
    size_t pass_count;
    const char *path;   // NULL for None
    bool use_cache;
} BsPwRenderFrameReq;

typedef struct {
    char *path;
    int32_t frame;
    uint32_t width;
    uint32_t height;
    BsPwFormat file_format;
    uint64_t bytes;
    uint64_t producer_generation;
    bool cached;
} BsPwRenderFrameRep;

typedef struct {
    const char *session;
    bool has_start;
    int32_t start;
    bool has_end;
    int32_t end;
    bool has_step;
    int32_t step;
    const int32_t *frames;
    size_t frame_count;
    uint32_t width;
    uint32_t height;
    uint32_t percentage;
    uint32_t samples;
    BsPwEngine engine;
    BsPwDevice device;
    BsPwFormat file_format;
    bool film_transparent;
    const char *camera;     // NULL for None
    const char *scene;      // NULL for None
    const char *const *passes;
    size_t pass_count;
    const char *output_dir; // NULL for None
    bool use_cache;
} BsPwRenderSeqReq;

typedef struct {
    int32_t frame;
    char *path;
    bool cached;
} BsPwSeqFrame;

typedef struct {
    char *sequence_digest;
    uint64_t producer_generation;
    uint32_t cached_count;
    uint32_t rendered_count;
    BsPwSeqFrame *frames;
    size_t frame_count;
} BsPwRenderSeqRep;

typedef struct {
    char *code;
    char *message;
    char *fix_hint;
} BsPwErrorRep;

static inline bool bs_pw_fail(char *err, size_t cap, const char *fmt, ...) {
    if (err && cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt, ap);
        va_end(ap);
    }
    return false;
}

static inline void bs_pw_buf_free(BsPwBuf *b) {
    if (!b) return;
    free(b->data);
    *b = (BsPwBuf){0};
}

static inline void bs_pw_session_info_free(BsPwSessionInfoRep *r) {
    if (!r) return;
    free(r->session_id);
    free(r->scene);
    free(r->filepath);
    free(r->sequence_digest);
    free(r->producer);
    *r = (BsPwSessionInfoRep){0};
}

static inline void bs_pw_render_frame_free(BsPwRenderFrameRep *r) {
    if (!r) return;
    free(r->path);
    *r = (BsPwRenderFrameRep){0};
}

static inline void bs_pw_render_seq_free(BsPwRenderSeqRep *r) {
    if (!r) return;
    free(r->sequence_digest);
    for (size_t i = 0; i < r->frame_count; i++)
        free(r->frames[i].path);
    free(r->frames);
    *r = (BsPwRenderSeqRep){0};
}

static inline void bs_pw_error_free(BsPwErrorRep *r) {
    if (!r) return;
    free(r->code);
    free(r->message);
    free(r->fix_hint);
    *r = (BsPwErrorRep){0};
}

#include "plate_wire_codec.h"

#if !defined(_WIN32)
static inline bool bs_pw_send_all(int fd, const uint8_t *buf, size_t len, uint64_t deadline,
                                    char *err, size_t cap) {
    size_t sent = 0;
    while (sent < len) {
        int ready = bs_posix_ipc_wait(fd, POLLOUT, deadline);
        if (ready <= 0)
            return bs_pw_fail(err, cap, ready == 0 ? "BKU1 write timed out" : "BKU1 write wait failed: %s",
                                strerror(errno));
        ssize_t n = send(fd, buf + sent, len - sent, BS_POSIX_IPC_SEND_FLAGS);
        if (n > 0) { sent += (size_t)n; continue; }
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        return bs_pw_fail(err, cap, "BKU1 write failed: %s", n == 0 ? "peer closed" : strerror(errno));
    }
    return true;
}

static inline bool bs_pw_recv_exact(int fd, uint8_t *buf, size_t len, uint64_t deadline,
                                      char *err, size_t cap) {
    size_t got = 0;
    while (got < len) {
        int ready = bs_posix_ipc_wait(fd, POLLIN, deadline);
        if (ready <= 0)
            return bs_pw_fail(err, cap, ready == 0 ? "BKU1 read timed out" : "BKU1 read wait failed: %s",
                                strerror(errno));
        ssize_t n = recv(fd, buf + got, len - got, 0);
        if (n > 0) { got += (size_t)n; continue; }
        if (n == 0)
            return bs_pw_fail(err, cap, got == 0 ? "BKU1 peer closed without answering"
                                                   : "BKU1 peer closed mid-frame");
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        return bs_pw_fail(err, cap, "BKU1 read failed: %s", strerror(errno));
    }
    return true;
}

// Send one encoded BKU1 request on a fresh AF_UNIX stream, skip 0x81 heartbeats, and return
// the terminal reply body (caller frees *body_out) when its opcode equals expect_op.
static inline bool bs_pw_roundtrip(const char *socket_path, const BsPwBuf *req, uint32_t id,
                                     uint8_t expect_op, uint64_t timeout_ms, uint8_t **body_out,
                                     size_t *len_out, char *err, size_t cap) {
    *body_out = NULL;
    *len_out = 0;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    if (!socket_path || socket_path[0] != '/' || strlen(socket_path) >= sizeof addr.sun_path)
        return bs_pw_fail(err, cap, "invalid BKU1 socket path");
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, socket_path, strlen(socket_path) + 1);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return bs_pw_fail(err, cap, "cannot create BKU1 socket: %s", strerror(errno));
    uint64_t deadline = bs_posix_ipc_deadline(timeout_ms);
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0 || !bs_posix_ipc_no_sigpipe(fd)) {
        int code = errno;
        close(fd);
        return bs_pw_fail(err, cap, "cannot configure BKU1 socket: %s", strerror(code));
    }
    if (connect(fd, (const struct sockaddr *)&addr, (socklen_t)sizeof addr) != 0) {
        if (errno != EINPROGRESS && errno != EAGAIN) {
            int code = errno;
            close(fd);
            return bs_pw_fail(err, cap, "cannot connect to BKU1 socket %s: %s", socket_path, strerror(code));
        }
        int ready = bs_posix_ipc_wait(fd, POLLOUT, deadline);
        int so_err = 0;
        socklen_t so_len = (socklen_t)sizeof so_err;
        if (ready <= 0 || getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) != 0 || so_err != 0) {
            int code = so_err ? so_err : errno;
            close(fd);
            return bs_pw_fail(err, cap, ready == 0 ? "BKU1 connect timed out"
                                                     : "cannot connect to BKU1 socket: %s",
                                strerror(code));
        }
    }
    if (!bs_pw_send_all(fd, req->data, req->len, deadline, err, cap)) {
        close(fd);
        return false;
    }
    for (;;) {
        uint8_t raw[BS_PW_ENVELOPE_BYTES];
        BsPwEnvelope env = {0};
        if (!bs_pw_recv_exact(fd, raw, sizeof raw, deadline, err, cap) ||
            !bs_pw_decode_envelope(raw, &env, err, cap)) {
            close(fd);
            return false;
        }
        if (env.flags != 0 || env.id != id) {
            close(fd);
            return bs_pw_fail(err, cap, "BKU1 reply has unexpected flags %u or id %u (expected %u)",
                                env.flags, env.id, id);
        }
        if (env.op == BS_PW_REP_HEARTBEAT) {
            if (env.body_bytes != 0) {
                close(fd);
                return bs_pw_fail(err, cap, "BKU1 heartbeat must have an empty body");
            }
            continue;
        }
        uint8_t *body = env.body_bytes ? malloc(env.body_bytes) : NULL;
        if (env.body_bytes && !body) {
            close(fd);
            return bs_pw_fail(err, cap, "out of memory reading BKU1 reply");
        }
        if (env.body_bytes && !bs_pw_recv_exact(fd, body, env.body_bytes, deadline, err, cap)) {
            free(body);
            close(fd);
            return false;
        }
        close(fd);
        if (env.op == BS_PW_REP_ERROR) {
            BsPwErrorRep rep = {0};
            if (bs_pw_decode_error(body, env.body_bytes, &rep, err, cap)) {
                bs_pw_fail(err, cap, "%s: %s", rep.code, rep.message);
                bs_pw_error_free(&rep);
            }
            free(body);
            return false;
        }
        if (env.op != expect_op) {
            free(body);
            return bs_pw_fail(err, cap, "unexpected BKU1 reply opcode 0x%02x (expected 0x%02x)",
                                env.op, expect_op);
        }
        *body_out = body;
        *len_out = env.body_bytes;
        return true;
    }
}
#else
static inline BOOL CALLBACK bs_pw_wsa_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    WSADATA data;
    return WSAStartup(MAKEWORD(2, 2), &data) == 0 ? TRUE : FALSE;
}

static inline bool bs_pw_wsa_ready(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    return InitOnceExecuteOnce(&once, bs_pw_wsa_init, NULL, NULL) != 0;
}

static inline uint64_t bs_pw_deadline(uint64_t timeout_ms) {
    uint64_t now = (uint64_t)GetTickCount64();
    return now > UINT64_MAX - timeout_ms ? UINT64_MAX : now + timeout_ms;
}

static inline bool bs_pw_is_sep(char c) { return c == '/' || c == '\\'; }
static inline bool bs_pw_is_alpha(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

// Strips only \\?\<A-Za-z>:\ (to <A-Za-z>:\) and \\?\UNC\ (to \\), rejects all other
// \\?\, \\.\, and \??\ prefixes, normalizes '/' to '\', and validates the AF_UNIX sun_path.
static inline bool bs_pw_sock_path_norm(const char *p, char *out, size_t cap) {
    if (!p || !out || !cap) return false;
    size_t len = strlen(p);
    if (!len) return false;
    if (len >= 3 && bs_pw_is_sep(p[0]) && p[1] == '?' && p[2] == '?' &&
        (len == 3 || bs_pw_is_sep(p[3])))
        return false;
    const char *src = p;
    size_t src_len = len, prefix = 0;
    if (len >= 3 && bs_pw_is_sep(p[0]) && bs_pw_is_sep(p[1]) &&
        (p[2] == '.' || p[2] == '?') && (len == 3 || bs_pw_is_sep(p[3]))) {
        if (p[2] == '.') return false;
        if (len >= 7 && bs_pw_is_alpha(p[4]) && p[5] == ':' && bs_pw_is_sep(p[6])) {
            src = p + 4;
            src_len = len - 4;
        } else if (len >= 8 && (p[4] == 'U' || p[4] == 'u') && (p[5] == 'N' || p[5] == 'n') &&
                   (p[6] == 'C' || p[6] == 'c') && bs_pw_is_sep(p[7])) {
            src = p + 8;
            src_len = len - 8;
            prefix = 2;
        } else {
            return false;
        }
    }
    if (src_len > cap - 1 || prefix > cap - 1 - src_len) return false;
    size_t slen = prefix + src_len;
    if (!slen || slen >= cap) return false;
    if (prefix == 2) { out[0] = '\\'; out[1] = '\\'; }
    for (size_t i = 0; i < src_len; i++)
        out[prefix + i] = src[i] == '/' ? '\\' : src[i];
    out[slen] = '\0';
    if (slen >= 3 && out[0] == '\\' && out[1] == '\\' && (out[2] == '.' || out[2] == '?') &&
        (slen == 3 || out[3] == '\\'))
        return false;
    if (slen >= 3 && out[0] == '\\' && out[1] == '?' && out[2] == '?' &&
        (slen == 3 || out[3] == '\\'))
        return false;
    bool drive = slen >= 3 && bs_pw_is_alpha(out[0]) && out[1] == ':' && out[2] == '\\';
    bool unc = slen >= 2 && out[0] == '\\' && out[1] == '\\';
    if (!drive && out[0] != '\\') return false;
    if (unc && (slen < 3 || out[2] == '\\')) return false;
    size_t colon = drive ? 1u : SIZE_MAX;
    for (size_t i = 0; i < slen; i++) {
        unsigned char c = (unsigned char)out[i];
        if (c < 0x20 || c == 0x7f || (c == ':' && i != colon)) return false;
    }
    size_t comps = 0;
    for (size_t i = drive ? 3u : (unc ? 2u : 1u); i < slen; ) {
        while (i < slen && out[i] == '\\') i++;
        size_t st = i;
        while (i < slen && out[i] != '\\') i++;
        size_t clen = i - st;
        if (!clen) break;
        if (clen == 2 && out[st] == '.' && out[st + 1] == '.') return false;
        if (unc && comps < 2 && clen == 1 && out[st] == '.') return false;
        comps++;
    }
    if (comps < (unc ? 3u : 1u)) return false;
    return bs_pw_utf8_ok((const uint8_t *)out, slen);
}

// 1 when ready (or exceptfds fired on failed connect), 0 on timeout, -1 on Winsock error.
// Winsock fd_set stores an array of SOCKET values, so a 1-socket select has no fd-number cap
// and reliably wakes on failed non-blocking AF_UNIX connects across Windows 10/11 builds.
static inline int bs_pw_wait(SOCKET s, bool for_write, bool for_connect, uint64_t deadline,
                             bool *ex_only, int *wsa_err) {
    if (ex_only) *ex_only = false;
    for (;;) {
        uint64_t now = (uint64_t)GetTickCount64();
        if (now >= deadline) return 0;
        uint64_t left = deadline - now;
        if (left > 0x7FFFFFFFu) left = 0x7FFFFFFFu;
        struct timeval tv;
        tv.tv_sec = (long)(left / 1000u);
        tv.tv_usec = (long)((left % 1000u) * 1000u);
        fd_set io, ex;
        FD_ZERO(&io);
        FD_SET(s, &io);
        if (for_connect) {
            FD_ZERO(&ex);
            FD_SET(s, &ex);
        }
        int rc = select(0, for_write ? NULL : &io, for_write ? &io : NULL,
                        for_connect ? &ex : NULL, &tv);
        if (rc > 0) {
            if (ex_only && for_connect)
                *ex_only = FD_ISSET(s, &ex) && !FD_ISSET(s, &io);
            return 1;
        }
        if (rc == 0) {
            if ((uint64_t)GetTickCount64() >= deadline) return 0;
            continue;
        }
        int code = WSAGetLastError();
        if (code == WSAEINTR) continue;
        if (wsa_err) *wsa_err = code;
        return -1;
    }
}

static inline bool bs_pw_send_all(SOCKET s, const uint8_t *buf, size_t len, uint64_t deadline,
                                  char *err, size_t cap) {
    size_t sent = 0;
    while (sent < len) {
        int code = 0;
        int ready = bs_pw_wait(s, true, false, deadline, NULL, &code);
        if (ready <= 0)
            return bs_pw_fail(err, cap, ready == 0 ? "BKU1 write timed out"
                                                   : "BKU1 write wait failed: Winsock error %d", code);
        size_t rem = len - sent;
        int chunk = rem > (1u << 20) ? (1 << 20) : (int)rem;
        int n = send(s, (const char *)(buf + sent), chunk, 0);
        if (n > 0) { sent += (size_t)n; continue; }
        if (n == 0) return bs_pw_fail(err, cap, "BKU1 write failed: peer closed");
        code = WSAGetLastError();
        if (code == WSAEINTR || code == WSAEWOULDBLOCK) continue;
        return bs_pw_fail(err, cap, "BKU1 write failed: Winsock error %d", code);
    }
    return true;
}

static inline bool bs_pw_recv_exact(SOCKET s, uint8_t *buf, size_t len, uint64_t deadline,
                                    char *err, size_t cap) {
    size_t got = 0;
    while (got < len) {
        int code = 0;
        int ready = bs_pw_wait(s, false, false, deadline, NULL, &code);
        if (ready <= 0)
            return bs_pw_fail(err, cap, ready == 0 ? "BKU1 read timed out"
                                                   : "BKU1 read wait failed: Winsock error %d", code);
        size_t rem = len - got;
        int chunk = rem > (1u << 20) ? (1 << 20) : (int)rem;
        int n = recv(s, (char *)(buf + got), chunk, 0);
        if (n > 0) { got += (size_t)n; continue; }
        if (n == 0)
            return bs_pw_fail(err, cap, got == 0 ? "BKU1 peer closed without answering"
                                                 : "BKU1 peer closed mid-frame");
        code = WSAGetLastError();
        if (code == WSAEINTR || code == WSAEWOULDBLOCK) continue;
        return bs_pw_fail(err, cap, "BKU1 read failed: Winsock error %d", code);
    }
    return true;
}

// Send one encoded BKU1 request on a fresh AF_UNIX stream, skip 0x81 heartbeats, and return
// the terminal reply body (caller frees *body_out) when its opcode equals expect_op.
static inline bool bs_pw_roundtrip(const char *socket_path, const BsPwBuf *req, uint32_t id,
                                   uint8_t expect_op, uint64_t timeout_ms, uint8_t **body_out,
                                   size_t *len_out, char *err, size_t cap) {
    *body_out = NULL;
    *len_out = 0;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    if (!req || (req->len && !req->data) ||
        !bs_pw_sock_path_norm(socket_path, addr.sun_path, sizeof addr.sun_path))
        return bs_pw_fail(err, cap, "invalid BKU1 socket path");
    if (!bs_pw_wsa_ready())
        return bs_pw_fail(err, cap, "cannot initialize Winsock for BKU1 socket");
    addr.sun_family = AF_UNIX;
    SOCKET s = WSASocketW(AF_UNIX, SOCK_STREAM, 0, NULL, 0,
                          WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
    if (s == INVALID_SOCKET)
        return bs_pw_fail(err, cap, "cannot create BKU1 socket: Winsock error %d", WSAGetLastError());
    uint64_t deadline = bs_pw_deadline(timeout_ms);
    u_long nb = 1;
    if (ioctlsocket(s, (long)FIONBIO, &nb) != 0) {
        int code = WSAGetLastError();
        closesocket(s);
        return bs_pw_fail(err, cap, "cannot configure BKU1 socket: Winsock error %d", code);
    }
    if (connect(s, (const struct sockaddr *)&addr, (int)sizeof addr) == SOCKET_ERROR) {
        int code = WSAGetLastError();
        if (code != WSAEWOULDBLOCK && code != WSAEINPROGRESS) {
            closesocket(s);
            return bs_pw_fail(err, cap, "cannot connect to BKU1 socket %s: Winsock error %d",
                              socket_path, code);
        }
        int wait_err = 0;
        bool ex_only = false;
        int ready = bs_pw_wait(s, true, true, deadline, &ex_only, &wait_err);
        int so_err = 0;
        int so_len = (int)sizeof so_err;
        bool opt_ok = ready > 0 &&
                      getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&so_err, &so_len) == 0;
        if (ready <= 0 || !opt_ok || so_err != 0 || ex_only) {
            int why = so_err ? so_err
                             : (ex_only ? WSAECONNREFUSED
                                        : (wait_err ? wait_err : WSAGetLastError()));
            if (!why) why = WSAECONNREFUSED;
            closesocket(s);
            return bs_pw_fail(err, cap, ready == 0 ? "BKU1 connect timed out"
                                                   : "cannot connect to BKU1 socket: Winsock error %d",
                              why);
        }
    }
    if (!bs_pw_send_all(s, req->data, req->len, deadline, err, cap)) {
        closesocket(s);
        return false;
    }
    for (;;) {
        uint8_t raw[BS_PW_ENVELOPE_BYTES];
        BsPwEnvelope env = {0};
        if (!bs_pw_recv_exact(s, raw, sizeof raw, deadline, err, cap) ||
            !bs_pw_decode_envelope(raw, &env, err, cap)) {
            closesocket(s);
            return false;
        }
        if (env.flags != 0 || env.id != id) {
            closesocket(s);
            return bs_pw_fail(err, cap, "BKU1 reply has unexpected flags %u or id %u (expected %u)",
                              env.flags, env.id, id);
        }
        if (env.op == BS_PW_REP_HEARTBEAT) {
            if (env.body_bytes != 0) {
                closesocket(s);
                return bs_pw_fail(err, cap, "BKU1 heartbeat must have an empty body");
            }
            continue;
        }
        uint8_t *body = env.body_bytes ? malloc(env.body_bytes) : NULL;
        if (env.body_bytes && !body) {
            closesocket(s);
            return bs_pw_fail(err, cap, "out of memory reading BKU1 reply");
        }
        if (env.body_bytes && !bs_pw_recv_exact(s, body, env.body_bytes, deadline, err, cap)) {
            free(body);
            closesocket(s);
            return false;
        }
        closesocket(s);
        if (env.op == BS_PW_REP_ERROR) {
            BsPwErrorRep rep = {0};
            if (bs_pw_decode_error(body, env.body_bytes, &rep, err, cap)) {
                bs_pw_fail(err, cap, "%s: %s", rep.code, rep.message);
                bs_pw_error_free(&rep);
            }
            free(body);
            return false;
        }
        if (env.op != expect_op) {
            free(body);
            return bs_pw_fail(err, cap, "unexpected BKU1 reply opcode 0x%02x (expected 0x%02x)",
                              env.op, expect_op);
        }
        *body_out = body;
        *len_out = env.body_bytes;
        return true;
    }
}
#endif

#endif
