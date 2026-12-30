// The renderer's side of its two pipes, src/take_ipc.h and src/plate_ipc.h, against a helper that
// answers well, badly, late or not at all. Each case runs the renderer's side in a child process, so
// a signal or a hang there is one failed case. tools/pipes.blood builds and runs this.
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

// When set, the renderer's sends and reads are interrupted and cut short.
static bool choppy;
static int sends, reads;
static ssize_t wrap_send(int fd, const void *buf, size_t len, int flags) {
    if (!choppy) return (send)(fd, buf, len, flags);
    int step = sends++;
    if (step == 0 || step == 2) { errno = step ? EAGAIN : EINTR; return -1; }
    size_t most = step == 1 ? 2 : 3;
    return (send)(fd, buf, len < most ? len : most, flags);
}
static ssize_t wrap_recv(int fd, void *buf, size_t len, int flags) {
    if (!choppy) return (recv)(fd, buf, len, flags);
    int step = reads++;
    if (step == 0 || step == 2) { errno = step ? EAGAIN : EINTR; return -1; }
    return (recv)(fd, buf, len > 5 ? 5 : len, flags);
}
#define send wrap_send
#define recv wrap_recv
#define BS_PLATE_TIMEOUT_MS 150
#define BS_TAKE_TIMEOUT_MS 150
#include "../src/plate_ipc.h"
#include "../src/plate_wire.h"
#include "../src/take_ipc.h"
#undef send
#undef recv

#define CHECK(ok) do { if (!(ok)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #ok); return 1; } } while (0)

// ── The helper's side ──────────────────────────────────────────────────────────────────────────

static bool heard(int fd, const void *want, size_t size) {
    char got[64];
    size_t n = 0;
    while (n < size) {
        ssize_t r = recv(fd, got + n, size - n, 0);
        if (r <= 0) return false;
        n += (size_t)r;
    }
    return !memcmp(got, want, size);
}

// The renderer must hang up after a failure, so that a late answer is never read as the next one.
static bool hung_up(int fd) {
    char byte;
    return recv(fd, &byte, 1, 0) == 0;
}

static bool say(int fd, const void *bytes, size_t size) { return send(fd, bytes, size, 0) == (ssize_t)size; }

static uint8_t picture[64];
static const uint32_t ask_picture[] = {4, 11}, ask_rows[] = {0, 1}, ask_again[] = {1, 2};

static int serve_nothing(int fd) { (void)fd; return 0; }
static int serve_untouched(int fd) { CHECK(hung_up(fd)); return 0; }

static int serve_picture(int fd) {
    CHECK(heard(fd, ask_picture, sizeof ask_picture));
    for (size_t i = 0; i < sizeof picture; i += 8) {
        CHECK(say(fd, picture + i, 8));
        poll(NULL, 0, 2);
    }
    return 0;
}
static int serve_rows(int fd) {
    CHECK(heard(fd, ask_rows, sizeof ask_rows));
    CHECK(say(fd, picture, 24));
    return 0;
}
static int serve_half_picture(int fd) {
    CHECK(heard(fd, ask_again, sizeof ask_again));
    CHECK(say(fd, "short", 5));
    shutdown(fd, SHUT_WR);
    CHECK(hung_up(fd));
    return 0;
}
static int serve_no_picture(int fd) {
    CHECK(heard(fd, ask_again, sizeof ask_again));
    CHECK(hung_up(fd));
    return 0;
}
static int serve_plate(int fd) {
    CHECK(heard(fd, "3 17 0\n", 7));
    CHECK(say(fd, "P 42 /tmp/stream plate/shot 001.exr\r\n", 37));
    return 0;
}
static int serve_hit(int fd) {
    CHECK(heard(fd, "15 99 7\n", 8));
    CHECK(say(fd, "H\n", 2));
    return 0;
}
static int serve_half_plate(int fd) {
    CHECK(heard(fd, "0 1 0\n", 6));
    CHECK(say(fd, "P 1 /par", 8));
    shutdown(fd, SHUT_WR);
    CHECK(hung_up(fd));
    return 0;
}
static int serve_no_plate(int fd) {
    CHECK(heard(fd, "0 1 0\n", 6));
    CHECK(hung_up(fd));
    return 0;
}

// ── The renderer's side ────────────────────────────────────────────────────────────────────────

static int take_picture(void) {
    uint8_t got[64] = {0};
    CHECK(bs_take_picture(4, 11, got, 64, 64, 1));
    CHECK(!memcmp(got, picture, 64));
    return 0;
}
static int take_rows(void) {
    uint8_t got[36];
    memset(got, 0xaa, sizeof got);
    CHECK(bs_take_picture(0, 1, got, 12, 8, 3));
    for (size_t y = 0; y < 3; ++y) {
        CHECK(!memcmp(got + y * 12, picture + y * 8, 8));
        CHECK(!memcmp(got + y * 12 + 8, "\xaa\xaa\xaa\xaa", 4));
    }
    return 0;
}
static int take_refused(void) {
    uint8_t got[16] = {0};
    CHECK(!bs_take_picture(1, 2, got, 16, 16, 1));
    CHECK(!bs_take_picture(1, 3, got, 16, 16, 1));
    return 0;
}
static int take_bad_sizes(void) {
    uint8_t dst[16] = {0};
    CHECK(!bs_take_picture(0, 0, dst, SIZE_MAX, SIZE_MAX, 2));
    CHECK(!bs_take_picture(0, 0, dst, SIZE_MAX / 2 + 1, 4, 2));
    CHECK(!bs_take_picture(0, 0, dst, 4, 8, 1));
    CHECK(!bs_take_picture(0, 0, dst, 8, 0, 2));
    CHECK(!bs_take_picture(0, 0, dst, 8, 8, 0));
    CHECK(!bs_take_picture(0, 0, dst, 0, 0, 0));
    CHECK(!bs_take_picture(0, 0, NULL, 4, 4, 1));
    return 0;
}
// Fills the pipe, so the renderer's own request cannot be sent.
static int fill(const char *name) {
    int fd = atoi(getenv(name)), flags = fcntl(fd, F_GETFL, 0);
    CHECK(flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0);
    char junk[1024] = {0};
    while (send(fd, junk, sizeof junk, 0) > 0) {}
    while (send(fd, junk, 1, 0) > 0) {}
    CHECK(errno == EAGAIN || errno == EWOULDBLOCK);
    CHECK(fcntl(fd, F_SETFL, flags) == 0);
    return 0;
}
static int take_blocked(void) { return fill("BLOODSHOT_TAKE_FD") || take_refused(); }

static int take_names(void) {
    uint32_t slot = 99;
    uint64_t meta[13] = {0};
    CHECK(bs_take_info("motion-take:3:640:360:60:120", &slot, meta));
    CHECK(slot == 3 && meta[0] == 640 && meta[1] == 360 && meta[2] == 60 && meta[5] == 120 && meta[6] == 0x42475241);
    CHECK(!bs_take_info(NULL, &slot, meta));
    CHECK(!bs_take_info("motion-take:0:64:64:24:10", NULL, meta));
    CHECK(!bs_take_info("motion-take:0:64:64:24:10", &slot, NULL));
    const char *bad[] = {
        "", "other:0:64:64:24:10", "motion-take:0:64:64:24", "motion-take:0:64:64:24:10:extra",
        "motion-take:32:64:64:24:10", "motion-take:0:14:64:24:10", "motion-take:0:64:7682:24:10",
        "motion-take:0:63:64:24:10", "motion-take:0:64:63:24:10", "motion-take:0:64:64:0:10", "motion-take:0:64:64:241:10",
        "motion-take:0:64:64:24:0", "motion-take:0:64:64:24:1048577", "motion-take:000000000:64:64:24:10",
        "motion-take:-1:64:64:24:10", "motion-take:0:64:64:24:10x",
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) CHECK(!bs_take_info(bad[i], &slot, meta));
    return 0;
}

static BsPlateAnswer plate;
static char why[512];
static bool fetch(unsigned index, uint64_t shot, uint64_t generation) {
    return bs_plate_fetch(index, shot, generation, &plate, why, sizeof why);
}
static int stream_plate(void) {
    CHECK(fetch(3, 17, 0));
    CHECK(plate.kind == BS_PLATE_READY && plate.generation == 42 && !strcmp(plate.path, "/tmp/stream plate/shot 001.exr"));
    return 0;
}
static int stream_hit(void) {
    CHECK(fetch(15, 99, 7));
    CHECK(plate.kind == BS_PLATE_HIT && plate.generation == 7);
    return 0;
}
static int stream_refused(void) {
    CHECK(!fetch(0, 1, 0));
    CHECK(!fetch(0, 2, 0));
    return 0;
}
static int stream_blocked(void) {
    CHECK(!fill("BLOODSHOT_PLATE_FD"));
    CHECK(!fetch(0, 0, 0) && strstr(why, "timed out"));
    CHECK(!fetch(0, 1, 0));
    return 0;
}

// ── Descriptors that are not the pipe ──────────────────────────────────────────────────────────

static int descriptors(void) {
    uint8_t dst[8] = {0};
    CHECK(!bs_plate_fetch(0, 0, 0, NULL, why, sizeof why) && why[0]);
    CHECK(!fetch(BS_PLATE_MAX_INDEX + 1, 0, 0) && strstr(why, "outside") && plate.kind == BS_PLATE_UNKNOWN);
    unsetenv("BLOODSHOT_TAKE_FD");
    unsetenv("BLOODSHOT_PLATE_FD");
    CHECK(!bs_take_picture(0, 0, dst, 8, 8, 1));
    CHECK(!fetch(0, 0, 0) && strstr(why, "not set"));

    FILE *file = tmpfile();
    CHECK(file && fputs("keep", file) >= 0 && !fflush(file));
    rewind(file);
    char number[16];
    snprintf(number, sizeof number, "%d", fileno(file));
    const struct { const char *fd, *says; } bad[] = {
        {"", "not set"}, {"abc", "not a desc"}, {"-1", "not a desc"}, {" 4", "not a desc"}, {"4x", "not a desc"},
        {"99999999999999", "not a desc"}, {"0", ">= 3"}, {"1", ">= 3"}, {"2", ">= 3"}, {"99999", "socket"}, {number, "socket"},
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
        setenv("BLOODSHOT_TAKE_FD", bad[i].fd, 1);
        setenv("BLOODSHOT_PLATE_FD", bad[i].fd, 1);
        CHECK(!bs_take_picture(0, 0, dst, 8, 8, 1));
        CHECK(!fetch(0, 0, 0) && strstr(why, bad[i].says));
    }
    char kept[8] = {0};
    CHECK(fread(kept, 1, sizeof kept, file) == 4 && !strcmp(kept, "keep"));
    fclose(file);

    int pair[2];
    CHECK(!socketpair(AF_UNIX, SOCK_STREAM, 0, pair));
    close(pair[0]);
    close(pair[1]);
    errno = 0;
    CHECK(bs_posix_ipc_wait(pair[0], POLLIN, bs_posix_ipc_deadline(500)) == -1 && errno == EBADF);
    CHECK(bs_posix_ipc_deadline(UINT64_MAX) == UINT64_MAX);
    return 0;
}

// ── Cases ──────────────────────────────────────────────────────────────────────────────────────

static int failures;

// Runs `renderer` in a child with one end of a pipe, and `helper` here with the other. Without a
// helper, the other end is closed from the start.
// When keep_remote is true, the parent keeps its copy of pair[1] open until helper finishes so
// an observed EOF proves the renderer called shutdown() rather than merely exiting.
static void run_opts(const char *name, int (*renderer)(void), int (*helper)(int), bool keep_remote) {
    int pair[2], status = 0;
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) { perror("socketpair"); exit(1); }
    fflush(NULL);
    if (!helper) close(pair[0]);
    pid_t child = fork();
    if (child < 0) { perror("fork"); exit(1); }
    if (!child) {
        if (helper) close(pair[0]);
        char number[16];
        snprintf(number, sizeof number, "%d", pair[1]);
        setenv("BLOODSHOT_TAKE_FD", number, 1);
        setenv("BLOODSHOT_PLATE_FD", number, 1);
        signal(SIGPIPE, SIG_DFL);
        alarm(5);
        _exit(renderer());
    }
    if (!keep_remote) close(pair[1]);
    struct timeval most = {.tv_sec = 5};
    if (helper) setsockopt(pair[0], SOL_SOCKET, SO_RCVTIMEO, &most, sizeof most);
    int bad = helper ? helper(pair[0]) : 0;
    if (keep_remote) close(pair[1]);
    waitpid(child, &status, 0);
    if (helper) close(pair[0]);
    if (WIFSIGNALED(status)) fprintf(stderr, "stopped by signal %d\n", WTERMSIG(status));
    if (!bad && !status) return;
    fprintf(stderr, "FAILED: %s\n", name);
    failures++;
}

static void run(const char *name, int (*renderer)(void), int (*helper)(int)) { run_opts(name, renderer, helper, false); }

static const char *reply;
static size_t reply_size;
static const char *reason;
static int serve_reply(int fd) {
    CHECK(heard(fd, "0 1 0\n", 6));
    send(fd, reply, reply_size, 0); // the renderer may hang up before the end
    shutdown(fd, SHUT_WR);
    return 0;
}
static int stream_bad_reply(void) {
    CHECK(!fetch(0, 1, 0));
    if (strstr(why, reason)) return 0;
    fprintf(stderr, "expected \"%s\", got \"%s\"\n", reason, why);
    return 1;
}

// Writes data while polling for peer EOF/data so XNU SHUT_RD cannot stall a large send.
static bool send_until_eof(int fd, const char *data, size_t size) {
    size_t off = 0;
    char byte;
    while (off < size) {
        struct pollfd pfd = {.fd = fd, .events = POLLIN | POLLOUT};
        int r = poll(&pfd, 1, 5000);
        if (r <= 0) return false;
        if (pfd.revents & POLLIN) return recv(fd, &byte, 1, 0) == 0;
        if (pfd.revents & (POLLOUT | POLLHUP | POLLERR)) {
            ssize_t n = send(fd, data + off, size - off, 0);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
                if (errno == EPIPE || errno == ECONNRESET) break;
                return false;
            }
            if (n == 0) break;
            off += (size_t)n;
        }
    }
    return recv(fd, &byte, 1, 0) == 0;
}

static int serve_malformed_shutdown(int fd) {
    static const char stale[] = "P 9 /stale.exr\n";
    static char buf[8232];
    CHECK(reply_size + sizeof stale - 1 <= sizeof buf);
    memcpy(buf, reply, reply_size);
    memcpy(buf + reply_size, stale, sizeof stale - 1);
    CHECK(heard(fd, "0 1 0\n", 6));
    CHECK(send_until_eof(fd, buf, reply_size + sizeof stale - 1));
    return 0;
}

static int stream_malformed_shutdown(void) {
    CHECK(!fetch(0, 1, 0));
    bool ok = reason[0] == '^' ? (strncmp(why, reason + 1, strlen(reason + 1)) == 0 && strstr(why, " bytes") != NULL)
                               : (strcmp(why, reason) == 0);
    if (!ok) {
        fprintf(stderr, "expected \"%s\", got \"%s\"\n", reason, why);
        return 1;
    }
    CHECK(!fetch(0, 2, 0));
    return 0;
}

static int serve_recoverable_errors(int fd) {
    CHECK(heard(fd, "0 1 0\n", 6));
    CHECK(say(fd, "E session busy; retry this seek\n", 32));
    CHECK(heard(fd, "0 1 0\n", 6));
    CHECK(say(fd, "E\n", 2));
    CHECK(heard(fd, "0 1 0\n", 6));
    CHECK(say(fd, "E \n", 3));
    CHECK(heard(fd, "0 1 0\n", 6));
    CHECK(say(fd, "P 7 /tmp/recovered.exr\n", 23));
    CHECK(heard(fd, "0 1 7\n", 6));
    CHECK(say(fd, "H\n", 2));
    return 0;
}

static int stream_recoverable_errors(void) {
    CHECK(!fetch(0, 1, 0) && !strcmp(why, "session busy; retry this seek") && !strcmp(plate.message, "session busy; retry this seek"));
    CHECK(!fetch(0, 1, 0) && !strcmp(why, "the stream plate helper refused the picture") && !strcmp(plate.message, "the stream plate helper refused the picture"));
    CHECK(!fetch(0, 1, 0) && !strcmp(why, "the stream plate helper refused the picture") && !strcmp(plate.message, "the stream plate helper refused the picture"));
    CHECK(fetch(0, 1, 0) && plate.kind == BS_PLATE_READY && plate.generation == 7 && !strcmp(plate.path, "/tmp/recovered.exr"));
    CHECK(fetch(0, 1, 7) && plate.kind == BS_PLATE_HIT && plate.generation == 7);
    return 0;
}

// ── BKU1 binary RPC codec and direct-socket client (src/plate_wire.h) ──────────────────────────

static int plate_wire_codec(void) {
    // Golden wire bytes matching the plate.bin-rpc/1 wire codec.
    static const uint8_t want_si[] = {
        0x42, 0x4b, 0x55, 0x31, 0x0f, 0x01, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x1a, 0x00, 0x00, 0x00,
        0x03, 0x00, 0x00, 0x00, 0x74, 0x6f, 0x6b, 0x05, 0x00, 0x00, 0x00, 0x73, 0x68, 0x6f, 0x74, 0x41,
        0x01, 0x01, 0x04, 0x00, 0x00, 0x00, 0x43, 0x61, 0x6d, 0x41,
    };
    static const uint8_t want_rf[] = {
        0x42, 0x4b, 0x55, 0x31, 0x10, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x4f, 0x00, 0x00, 0x00,
        0x05, 0x00, 0x00, 0x00, 0x73, 0x68, 0x6f, 0x74, 0x41, 0xfd, 0xff, 0xff, 0xff, 0xa0, 0x00, 0x00,
        0x00, 0x5a, 0x00, 0x00, 0x00, 0x64, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x03, 0x02,
        0x01, 0x01, 0x04, 0x00, 0x00, 0x00, 0x43, 0x61, 0x6d, 0x41, 0x01, 0x05, 0x00, 0x00, 0x00, 0x53,
        0x63, 0x65, 0x6e, 0x65, 0x02, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x43, 0x6f, 0x6d, 0x62,
        0x69, 0x6e, 0x65, 0x64, 0x05, 0x00, 0x00, 0x00, 0x44, 0x65, 0x70, 0x74, 0x68, 0x00, 0x01,
    };
    static const uint8_t want_rs[] = {
        0x42, 0x4b, 0x55, 0x31, 0x1a, 0x01, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x4e, 0x00, 0x00, 0x00,
        0x03, 0x00, 0x00, 0x00, 0x74, 0x6f, 0x6b, 0x05, 0x00, 0x00, 0x00, 0x73, 0x68, 0x6f, 0x74, 0x41,
        0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x90, 0x00, 0x00, 0x00, 0x64, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01,
        0x04, 0x01, 0x00, 0x00, 0x01, 0x05, 0x00, 0x00, 0x00, 0x53, 0x63, 0x65, 0x6e, 0x65, 0x01, 0x00,
        0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x62, 0x65, 0x61, 0x75, 0x74, 0x79, 0x00, 0x01,
    };
    char err[256] = {0};
    BsPwBuf b = {0};
    BsPwSessionInfoReq si = {.session = "shotA", .want_digest = true, .camera = "CamA"};
    CHECK(bs_pw_encode_session_info(&b, 7, "tok", &si, err, sizeof err));
    CHECK(b.len == sizeof want_si && !memcmp(b.data, want_si, sizeof want_si));
    bs_pw_buf_free(&b);

    const char *passes[] = {"Combined", "Depth"};
    BsPwRenderFrameReq rf = {
        .session = "shotA", .frame = -3, .width = 160, .height = 90,
        .percentage = 100, .samples = 8, .engine = BS_PW_ENGINE_CYCLES,
        .device = BS_PW_DEVICE_OPTIX, .file_format = BS_PW_FORMAT_OPEN_EXR_MULTILAYER,
        .film_transparent = true, .camera = "CamA", .scene = "Scene",
        .passes = passes, .pass_count = 2, .path = NULL, .use_cache = true,
    };
    CHECK(bs_pw_encode_render_frame(&b, 8, NULL, &rf, err, sizeof err));
    CHECK(b.len == sizeof want_rf && !memcmp(b.data, want_rf, sizeof want_rf));
    bs_pw_buf_free(&b);

    const int32_t frames[] = {1, 5};
    const char *bpass[] = {"beauty"};
    BsPwRenderSeqReq rs = {
        .session = "shotA", .has_start = false, .has_end = false, .has_step = false,
        .frames = frames, .frame_count = 2, .width = 256, .height = 144,
        .percentage = 100, .samples = 4, .engine = BS_PW_ENGINE_EEVEE,
        .device = BS_PW_DEVICE_METAL, .file_format = BS_PW_FORMAT_OPEN_EXR,
        .film_transparent = false, .camera = NULL, .scene = "Scene",
        .passes = bpass, .pass_count = 1, .output_dir = NULL, .use_cache = true,
    };
    CHECK(bs_pw_encode_render_seq(&b, 9, "tok", &rs, err, sizeof err));
    CHECK(b.len == sizeof want_rs && !memcmp(b.data, want_rs, sizeof want_rs));
    bs_pw_buf_free(&b);

    // Neutral engine tag (AUTO = 2) encodes in place without changing framing; 3 is rejected.
    rf.engine = BS_PW_ENGINE_AUTO;
    CHECK(bs_pw_encode_render_frame(&b, 8, NULL, &rf, err, sizeof err));
    CHECK(b.len == sizeof want_rf && b.data[45] == 0x02);
    bs_pw_buf_free(&b);
    rf.engine = (BsPwEngine)3;
    CHECK(!bs_pw_encode_render_frame(&b, 10, NULL, &rf, err, sizeof err));
    rf.engine = BS_PW_ENGINE_CYCLES;

    // SessionInfo accepts an optional trailing opt_str producer, and rejects bad tags/trailing/ctrl bytes.
    uint8_t si_body[128] = {0};
    size_t sn = 0;
    const uint8_t si_head[] = {
        4, 0, 0, 0, 'm', 'a', 'i', 'n',
        7, 0, 0, 0,
        9, 0, 0, 0, 0, 0, 0, 0,
        5, 0, 0, 0, 'S', 'c', 'e', 'n', 'e',
        10, 0, 0, 0, 'y', 'a', 'r', 'd', '.', 's', 'c', 'e', 'n', 'e',
        0, 0,
    };
    memcpy(si_body, si_head, sizeof si_head);
    sn = sizeof si_head;
    BsPwSessionInfoRep sirep = {0};
    CHECK(bs_pw_decode_session_info(si_body, sn, &sirep, err, sizeof err));
    CHECK(sirep.producer == NULL);
    bs_pw_session_info_free(&sirep);
    si_body[sn] = 1; si_body[sn + 1] = 8; si_body[sn + 2] = 0; si_body[sn + 3] = 0; si_body[sn + 4] = 0;
    memcpy(si_body + sn + 5, "yard/1.2", 8);
    CHECK(bs_pw_decode_session_info(si_body, sn + 13, &sirep, err, sizeof err));
    CHECK(sirep.producer && !strcmp(sirep.producer, "yard/1.2"));
    bs_pw_session_info_free(&sirep);
    si_body[sn + 13] = 0;
    CHECK(!bs_pw_decode_session_info(si_body, sn + 14, &sirep, err, sizeof err));
    si_body[sn + 5] = '\n';
    CHECK(!bs_pw_decode_session_info(si_body, sn + 13, &sirep, err, sizeof err));
    si_body[sn] = 2;
    CHECK(!bs_pw_decode_session_info(si_body, sn + 1, &sirep, err, sizeof err));

    // Reject out-of-range enum tag, non-zero reserved envelope bytes, and oversized body.
    rf.device = 99;
    CHECK(!bs_pw_encode_render_frame(&b, 10, NULL, &rf, err, sizeof err));
    uint8_t bad_env[12] = {0x8f, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0};
    BsPwEnvelope env = {0};
    CHECK(!bs_pw_decode_envelope(bad_env, &env, err, sizeof err));
    uint8_t big_env[12] = {0x8f, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0x40, 0};
    CHECK(!bs_pw_decode_envelope(big_env, &env, err, sizeof err));
    return 0;
}

static bool recv_exact(int fd, uint8_t *buf, size_t len) {
    size_t n = 0;
    while (n < len) {
        ssize_t r = recv(fd, buf + n, len - n, 0);
        if (r <= 0) return false;
        n += (size_t)r;
    }
    return true;
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static size_t put_pstr(uint8_t *p, const char *s) {
    size_t n = strlen(s);
    put_u32_le(p, (uint32_t)n);
    memcpy(p + 4, s, n);
    return 4 + n;
}

static void put_env(uint8_t *p, uint8_t op, uint32_t rid, uint32_t blen) {
    p[0] = op; p[1] = 0; p[2] = 0; p[3] = 0;
    put_u32_le(p + 4, rid);
    put_u32_le(p + 8, blen);
}

static int plate_wire_roundtrip_case(void) {
    // bs_pw_roundtrip requires an absolute path shorter than sockaddr_un.sun_path (104 B on macOS).
    char dir[] = "/tmp/plate-wire-XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    char sock_path[64];
    snprintf(sock_path, sizeof sock_path, "%s/s.sock", dir);

    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK(srv >= 0);
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", sock_path);
    CHECK(bind(srv, (struct sockaddr *)&addr, sizeof addr) == 0);
    CHECK(listen(srv, 2) == 0);
    struct timeval most = {.tv_sec = 5};
    setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &most, sizeof most);

    fflush(NULL);
    pid_t child = fork();
    CHECK(child >= 0);
    if (!child) {
        close(srv);
        alarm(5);
        char err[256] = {0};
        BsPwSessionInfoReq si = {.session = "shotA", .want_digest = false, .camera = NULL};
        for (int i = 0; i < 2; ++i) {
            BsPwBuf req = {0};
            if (!bs_pw_encode_session_info(&req, 42, "secret", &si, err, sizeof err)) _exit(1);
            uint8_t *body = NULL;
            size_t len = 0;
            bool ok = bs_pw_roundtrip(sock_path, &req, 42, BS_PW_REP_SESSION_INFO, 2000,
                                        &body, &len, err, sizeof err);
            bs_pw_buf_free(&req);
            if (i == 0) {
                if (!ok) { fprintf(stderr, "bku1 call 0: %s\n", err); _exit(2); }
                BsPwSessionInfoRep rep = {0};
                if (!bs_pw_decode_session_info(body, len, &rep, err, sizeof err)) { free(body); _exit(3); }
                free(body);
                bool match = !strcmp(rep.session_id, "shotA") && rep.pid == 77 &&
                             rep.producer_generation == 555 && !strcmp(rep.scene, "Scene") &&
                             !strcmp(rep.filepath, "/tmp/a.blend") && !rep.dirty &&
                             rep.sequence_digest && !strcmp(rep.sequence_digest, "dig");
                bs_pw_session_info_free(&rep);
                if (!match) _exit(4);
            } else {
                if (ok || !strstr(err, "AUTH_ERROR: nope")) {
                    fprintf(stderr, "bku1 call 1: ok=%d err=%s\n", ok, err);
                    free(body);
                    _exit(5);
                }
            }
        }
        _exit(0);
    }

    int bad = 0;
    for (int i = 0; i < 2; ++i) {
        struct pollfd pfd = {.fd = srv, .events = POLLIN};
        if (poll(&pfd, 1, 5000) <= 0) { fprintf(stderr, "bku1 accept %d timed out\n", i); bad = 1; break; }
        int conn = accept(srv, NULL, NULL);
        if (conn < 0) { bad = 1; break; }
        setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &most, sizeof most);
        uint8_t hdr[16] = {0}, req_body[256] = {0};
        if (!recv_exact(conn, hdr, sizeof hdr) || memcmp(hdr, "BKU1", 4) != 0) { close(conn); bad = 1; break; }
        uint8_t op = hdr[4], flags = hdr[5];
        uint16_t rsv = (uint16_t)(hdr[6] | (hdr[7] << 8));
        uint32_t rid = (uint32_t)hdr[8] | ((uint32_t)hdr[9] << 8) | ((uint32_t)hdr[10] << 16) | ((uint32_t)hdr[11] << 24);
        uint32_t blen = (uint32_t)hdr[12] | ((uint32_t)hdr[13] << 8) | ((uint32_t)hdr[14] << 16) | ((uint32_t)hdr[15] << 24);
        if (op != 0x0f || flags != 1 || rsv != 0 || rid != 42 || blen > sizeof req_body ||
            !recv_exact(conn, req_body, blen)) { close(conn); bad = 1; break; }
        if (i == 0) {
            uint8_t hb[12];
            put_env(hb, 0x81, rid, 0);
            uint8_t frame[12 + 128];
            size_t n = 0;
            uint8_t *p = frame + 12;
            n += put_pstr(p + n, "shotA");
            put_u32_le(p + n, 77); n += 4;
            put_u32_le(p + n, 555); put_u32_le(p + n + 4, 0); n += 8;
            n += put_pstr(p + n, "Scene");
            n += put_pstr(p + n, "/tmp/a.blend");
            p[n++] = 0; p[n++] = 1;
            n += put_pstr(p + n, "dig");
            put_env(frame, 0x8f, rid, (uint32_t)n);
            if (!say(conn, hb, sizeof hb) || !say(conn, frame, 12 + n)) bad = 1;
        } else {
            uint8_t frame[12 + 64];
            size_t n = 0;
            uint8_t *p = frame + 12;
            n += put_pstr(p + n, "AUTH_ERROR");
            n += put_pstr(p + n, "nope");
            n += put_pstr(p + n, "");
            put_env(frame, 0x80, rid, (uint32_t)n);
            if (!say(conn, frame, 12 + n)) bad = 1;
        }
        close(conn);
        if (bad) break;
    }
    int status = 0;
    waitpid(child, &status, 0);
    close(srv);
    unlink(sock_path);
    rmdir(dir);
    if (bad || status != 0) fprintf(stderr, "bku1 bad=%d status=%d\n", bad, status);
    CHECK(!bad && status == 0);
    return 0;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    for (size_t i = 0; i < sizeof picture; ++i) picture[i] = (uint8_t)(i + 1);
    for (int i = 0; i < 2; ++i) {
        choppy = i;
        run("a picture that arrives in pieces", take_picture, serve_picture);
        run("a picture with padded rows", take_rows, serve_rows);
        run("a plate, its path with spaces", stream_plate, serve_plate);
        run("a plate that is still current", stream_hit, serve_hit);
    }
    choppy = false;
    run("names of takes", take_names, serve_nothing);
    run("sizes that ask for nothing or too much", take_bad_sizes, serve_untouched);
    run("descriptors that are not the pipe", descriptors, serve_nothing);
    run("half a picture", take_refused, serve_half_picture);
    run("no picture in time", take_refused, serve_no_picture);
    run("no room to ask for a picture", take_blocked, serve_nothing);
    run("a picture helper that is gone", take_refused, NULL);
    run("half a plate", stream_refused, serve_half_plate);
    run("no plate in time", stream_refused, serve_no_plate);
    run("no room to ask for a plate", stream_blocked, serve_nothing);
    run("a plate helper that is gone", stream_refused, NULL);
    static char huge[8201] = "P 1 /";
    memset(huge + 5, 'a', sizeof huge - 7);
    huge[sizeof huge - 2] = '\n';
#define REPLY(text, says) {text, sizeof text - 1, says}
    run("recoverable E refusals keep the socket open", stream_recoverable_errors, serve_recoverable_errors);
    reply = "truncated";
    reply_size = 9;
    reason = "closed";
    run("unterminated plate reply", stream_bad_reply, serve_reply);
    const char *bad_reply = "malformed stream plate reply";
    const char *bad_gen = "malformed stream plate reply: expected \"P <generation> <path>\"";
    const char *bad_path = "stream plate path is not an absolute printable path";
    const struct { const char *text; size_t size; const char *says; } malformed[] = {
        REPLY("H\n", "stream plate helper claimed a hit for an unresident picture"),
        REPLY("H extra\n", bad_reply),
        REPLY("\n", bad_reply),
        REPLY("X\n", bad_reply),
        REPLY("Efoo\n", bad_reply),
        REPLY("P\n", bad_reply),
        REPLY("P \n", bad_gen),
        REPLY("P 0 /abs.exr\n", bad_gen),
        REPLY("P 18446744073709551616 /abs.exr\n", bad_gen),
        REPLY("P 1\n", bad_gen),
        REPLY("P 1 \n", bad_path),
        REPLY("P 1x /abs.exr\n", bad_gen),
        REPLY("P 1 relative.exr\n", bad_path),
        REPLY("P 1 /bad\apath.exr\n", bad_path),
        REPLY("P 1 /bad\x7fpath.exr\n", bad_path),
        REPLY("P 1 /nul\0path.exr\n", "stream plate reply holds a NUL byte"),
        {huge, sizeof huge - 1, "^stream plate reply line is longer than "},
    };
    for (size_t i = 0; i < sizeof malformed / sizeof *malformed; ++i) {
        reply = malformed[i].text;
        reply_size = malformed[i].size;
        reason = malformed[i].says;
        run_opts("malformed stream-plate reply shuts down socket", stream_malformed_shutdown, serve_malformed_shutdown, true);
    }
    if (plate_wire_codec()) { fprintf(stderr, "FAILED: bku1 codec\n"); failures++; }
    if (plate_wire_roundtrip_case()) { fprintf(stderr, "FAILED: bku1 roundtrip\n"); failures++; }
    return failures ? 1 : 0;
}
