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
#if !defined(_WIN32)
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
#endif

#endif
