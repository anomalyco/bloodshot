// Shared C23 EXR / stream-plate source bank for both:
//   1. `edit.json` `--engine metal` / `vulkan` (`exr_sequence` and `type: "stream_plate"` over BLOODSHOT_PLATE_FD),
//   2. `.blood` film programs (`ExrPlateSource` / `StreamPlate`, including direct pure-binary BKU1).
//
// Opening a source is 100% lazy (no disk or socket I/O), so `bloodshot verify` runs purely on
// CPU in milliseconds without touching the stream-plate daemon. Persistent EXR plates are never deleted.
#ifndef BLOODSHOT_EXR_PLATE_CORE_H
#define BLOODSHOT_EXR_PLATE_CORE_H

#include "plate_wire.h"
#include "plate_ipc.h"
#include "mac/linear_exr.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include "win/media_shared.h"
#else
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

enum {
    BS_EP_STILL = 0,
    BS_EP_PATTERN = 1,
    BS_EP_LIST = 2,
    BS_EP_STREAM_FD = 3,
    BS_EP_STREAM_DIRECT = 4,
    BS_EP_IMAGE_PATTERN = 5,
    BS_EP_IMAGE_LIST = 6,
    BS_EP_LAYER_CAP = 129,
#if defined(_WIN32)
    BS_EP_PATH_MAX = BS_MEDIA_PATH_MAX,
#else
    BS_EP_PATH_MAX = PATH_MAX,
#endif
};

#if defined(_WIN32)
typedef BsMediaFileId BsEpStat;
#else
typedef struct {
    int64_t dev, ino, size, mtime_s, mtime_ns, ctime_s, ctime_ns;
} BsEpStat;
#endif

typedef struct {
    bool alive;
    bool is_image;
    uint64_t handle_gen;
    uint32_t kind;
    int64_t origin;
    uint64_t count;
    char layer[BS_EP_LAYER_CAP];
    // STILL / PATTERN / LIST
    char *head;
    char *tail;
    uint32_t hash_width;
    bool unsigned_conv;
    char **list_paths;
    size_t list_count;
    // STREAM_FD
    uint32_t stream_index;
    // STREAM_DIRECT (pure-binary BKU1)
    char *session;
    char *blend;
    char *scene;
    char *camera;
    char **passes;
    size_t pass_count;
    uint32_t req_w, req_h, samples;
    uint8_t engine, device, file_format;
    bool film_transparent;
    bool has_fence;
    uint32_t fence_pid;
    uint64_t fence_gen;
    char *cam_digest;
    char **stream_paths; // indexed by picture [0..count)
    uint64_t rendered_total;
    uint64_t cached_total;
    // Decoded single-frame cache (associated scene-linear RGBA16F)
    bool has_decoded;
    uint64_t dec_pic;
    uint64_t dec_gen;
    uint64_t dec_serial;
    BsEpStat dec_stat;
    uint32_t dec_w, dec_h;
    BsHalf *dec_px;
#if defined(__linux__)
    struct BsSequenceDecode *sequence;
#endif
    uint64_t version; // bumped whenever STREAM_DIRECT / STREAM_FD content changes
} BsEpSlot;

#if defined(_WIN32)
static SRWLOCK g_ep_mu = SRWLOCK_INIT;
static inline void bs_ep_lock(void) { AcquireSRWLockExclusive(&g_ep_mu); }
static inline void bs_ep_unlock(void) { ReleaseSRWLockExclusive(&g_ep_mu); }
#else
static pthread_mutex_t g_ep_mu = PTHREAD_MUTEX_INITIALIZER;
static inline void bs_ep_lock(void) { pthread_mutex_lock(&g_ep_mu); }
static inline void bs_ep_unlock(void) { pthread_mutex_unlock(&g_ep_mu); }
#endif
static BsEpSlot *g_ep_slots = NULL;
static size_t g_ep_cap = 0;
static uint64_t g_ep_next_gen = 1;
static uint64_t g_ep_next_serial = 1;
static bool g_ep_batch_mode = false;

__attribute__((format(printf, 3, 4)))
static inline bool bs_ep_fail(char *err, size_t cap, const char *fmt, ...) {
    if (err && cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt, ap);
        va_end(ap);
    }
    return false;
}

static inline char *bs_ep_dup_n(const uint8_t *p, uint64_t n) {
    if (n && (!p || memchr(p, 0, (size_t)n))) return NULL;
    char *s = malloc((size_t)n + 1);
    if (!s) return NULL;
    if (n) memcpy(s, p, (size_t)n);
    s[n] = '\0';
    return s;
}

#if defined(_WIN32)
static inline bool bs_ep_is_sep(char c) { return c == '/' || c == '\\'; }

static inline bool bs_ep_has_dotdot_n(const char *p, size_t n) {
    for (size_t i = 0; i < n; ) {
        while (i < n && bs_ep_is_sep(p[i])) i++;
        size_t st = i;
        while (i < n && !bs_ep_is_sep(p[i])) i++;
        if (i - st == 2 && p[st] == '.' && p[st + 1] == '.') return true;
    }
    return false;
}

static inline bool bs_ep_path_ok_n(const char *p, size_t n) {
    return bs_plate_win_path_ok_n(p, n, BS_EP_PATH_MAX) && bs_pw_utf8_ok((const uint8_t *)p, n);
}

static inline bool bs_ep_path_ok(const char *p) {
    return p && bs_ep_path_ok_n(p, strlen(p));
}

static inline bool bs_ep_stat_of(const char *path, BsEpStat *out) {
    memset(out, 0, sizeof *out);
    return bs_ep_path_ok(path) && bs_media_identity(path, out);
}
#else
static inline bool bs_ep_stat_of(const char *path, BsEpStat *out) {
    struct stat st;
    if (lstat(path, &st) != 0 || !S_ISREG(st.st_mode)) return false;
#if defined(__APPLE__)
    *out = (BsEpStat){(int64_t)st.st_dev, (int64_t)st.st_ino, (int64_t)st.st_size,
                      (int64_t)st.st_mtimespec.tv_sec, (int64_t)st.st_mtimespec.tv_nsec,
                      (int64_t)st.st_ctimespec.tv_sec, (int64_t)st.st_ctimespec.tv_nsec};
#else
    *out = (BsEpStat){(int64_t)st.st_dev, (int64_t)st.st_ino, (int64_t)st.st_size,
                      (int64_t)st.st_mtim.tv_sec, (int64_t)st.st_mtim.tv_nsec,
                      (int64_t)st.st_ctim.tv_sec, (int64_t)st.st_ctim.tv_nsec};
#endif
    return true;
}
#endif

static inline bool bs_ep_color_ok(const BsLinearExrInfo *info, char *err, size_t cap) {
    static const float rec709[8] = {.64f, .33f, .30f, .60f, .15f, .06f, .3127f, .3290f};
    if (info->color_interop_id[0] && strcmp(info->color_interop_id, "lin_rec709_scene") != 0)
        return bs_ep_fail(err, cap, "EXR plate colorInteropID must be lin_rec709_scene or absent");
    if (info->has_chromaticities) {
        for (int i = 0; i < 8; i++)
            if (!(fabsf(info->chromaticities[i] - rec709[i]) <= 0.00005f))
                return bs_ep_fail(err, cap, "EXR plate chromaticities must match Rec.709/D65");
    }
    return true;
}

static inline void bs_ep_clear_stream_paths(BsEpSlot *s) {
    if (!s->stream_paths) return;
    for (uint64_t i = 0; i < s->count; i++) {
        free(s->stream_paths[i]);
        s->stream_paths[i] = NULL;
    }
}

#if defined(__linux__)
static void bs_sequence_displace(struct BsSequenceDecode *decode);
#endif

static inline void bs_ep_drop_decode(BsEpSlot *s) {
#if defined(__linux__)
    if (s->sequence) {
        bs_sequence_displace(s->sequence);
        s->sequence = NULL;
        return;
    }
#endif
    free(s->dec_px);
}

static inline void bs_ep_free_slot(BsEpSlot *s) {
    free(s->head);
    free(s->tail);
    for (size_t i = 0; i < s->list_count; i++)
        free(s->list_paths[i]);
    free(s->list_paths);
    free(s->session);
    free(s->blend);
    free(s->scene);
    free(s->camera);
    for (size_t i = 0; i < s->pass_count; i++)
        free(s->passes[i]);
    free(s->passes);
    free(s->cam_digest);
    bs_ep_clear_stream_paths(s);
    free(s->stream_paths);
    bs_ep_drop_decode(s);
    *s = (BsEpSlot){0};
}

static inline uint64_t bs_ep_alloc_locked(BsEpSlot **out, char *err, size_t cap) {
    size_t idx = g_ep_cap;
    for (size_t i = 0; i < g_ep_cap; i++) {
        if (!g_ep_slots[i].alive) { idx = i; break; }
    }
    if (idx == g_ep_cap) {
        if (g_ep_cap >= 65535u) { bs_ep_fail(err, cap, "EXR plate table full"); return 0; }
        size_t next = g_ep_cap ? g_ep_cap * 2 : 16;
        if (next > 65535u) next = 65535u;
        BsEpSlot *grown = realloc(g_ep_slots, next * sizeof(BsEpSlot));
        if (!grown) { bs_ep_fail(err, cap, "out of memory allocating EXR plate slot"); return 0; }
        memset(grown + g_ep_cap, 0, (next - g_ep_cap) * sizeof(BsEpSlot));
        g_ep_slots = grown;
        g_ep_cap = next;
    }
    uint64_t gen = g_ep_next_gen++;
    if (gen == 0 || gen > (UINT64_MAX >> 16)) { g_ep_next_gen = 2; gen = 1; }
    BsEpSlot *s = &g_ep_slots[idx];
    *s = (BsEpSlot){.alive = true, .handle_gen = gen, .version = 1};
    *out = s;
    return (gen << 16) | (uint64_t)(idx + 1u);
}

static inline BsEpSlot *bs_ep_get_locked(uint64_t handle, char *err, size_t cap) {
    uint64_t low = handle & 0xFFFFu;
    uint64_t gen = handle >> 16;
    if (!low || !gen || low > g_ep_cap) { bs_ep_fail(err, cap, "invalid EXR plate handle"); return NULL; }
    BsEpSlot *s = &g_ep_slots[low - 1u];
    if (!s->alive || s->handle_gen != gen) { bs_ep_fail(err, cap, "closed EXR plate handle"); return NULL; }
    return s;
}

static inline char *bs_ep_unescape_pct(const char *p, size_t n) {
    char *s = malloc(n + 1);
    if (!s) return NULL;
    size_t out = 0;
    for (size_t i = 0; i < n; i++) {
        if (p[i] == '%' && i + 1 < n && p[i + 1] == '%') { s[out++] = '%'; i++; }
        else s[out++] = p[i];
    }
    s[out] = '\0';
    return s;
}

// Host-provided PNG/JPEG decoder returning associated linear-sRGB RGBA16F (caller frees *out_px).
bool bs_image_decode_linear_rgba16f(const char *path, BsHalf **out_px,
                                    uint32_t *out_w, uint32_t *out_h,
                                    char *err, size_t cap);

static inline bool bs_ep_parse_pattern(BsEpSlot *s, const char *pat, char *err, size_t cap) {
    size_t n = strlen(pat);
    if (strchr(pat, '%')) {
        size_t at = SIZE_MAX;
        for (size_t i = 0; i < n; i++) {
            if (pat[i] != '%') continue;
            if (i + 1 < n && pat[i + 1] == '%') { i++; continue; }
            if (at != SIZE_MAX) return bs_ep_fail(err, cap, "EXR pattern has multiple %% conversions");
            at = i;
        }
        if (at == SIZE_MAX) return bs_ep_fail(err, cap, "EXR pattern has no frame number");
        size_t i = at + 1;
        while (i < n && strchr("-+ 0#", pat[i])) i++;
        while (i < n && pat[i] >= '0' && pat[i] <= '9') i++;
        if (i < n && pat[i] == '.') { i++; while (i < n && pat[i] >= '0' && pat[i] <= '9') i++; }
        size_t spec = i;
        if (i < n && strchr("hljztL", pat[i])) {
            char lc = pat[i++];
            if (i < n && pat[i] == lc && (lc == 'h' || lc == 'l')) i++;
        }
        if (i >= n || !strchr("diuoxX", pat[i]))
            return bs_ep_fail(err, cap, "EXR pattern conversion must be an integer");
        char conv = pat[i];
        // Keep '-' outside zero-padding for %0Nd (e.g. %04d at -3 -> -0003), matching '#' and EXR rules.
        if (conv == 'd' && spec == i && i >= at + 3 && pat[at + 1] == '0' &&
            pat[at + 2] >= '1' && pat[at + 2] <= '9') {
            uint32_t w = 0;
            bool digits_only = true;
            for (size_t k = at + 2; k < i; k++) {
                if (pat[k] < '0' || pat[k] > '9') { digits_only = false; break; }
                w = w * 10u + (uint32_t)(pat[k] - '0');
                if (w > 12u) { digits_only = false; break; }
            }
            if (digits_only && w >= 1u && w <= 12u) {
                s->head = bs_ep_unescape_pct(pat, at);
                s->tail = bs_ep_unescape_pct(pat + i + 1, n - (i + 1));
                if (!s->head || !s->tail) return bs_ep_fail(err, cap, "out of memory");
                s->hash_width = w;
                return true;
            }
        }
        s->unsigned_conv = !strchr("di", conv);
        s->head = malloc(spec + 3 + (n - i) + 1);
        if (!s->head) return bs_ep_fail(err, cap, "out of memory");
        memcpy(s->head, pat, spec);
        s->head[spec] = 'l';
        s->head[spec + 1] = 'l';
        s->head[spec + 2] = conv;
        memcpy(s->head + spec + 3, pat + i + 1, n - i);
        return true;
    }
    size_t at = SIZE_MAX, run = 0;
    for (size_t i = 0; i < n; i++) {
        if (pat[i] != '#') continue;
        size_t end = i;
        while (end < n && pat[end] == '#') end++;
        if (run) return bs_ep_fail(err, cap, "EXR pattern has multiple # runs");
        at = i;
        run = end - i;
        i = end - 1;
    }
    if (!run || run > 12) return bs_ep_fail(err, cap, "EXR pattern # run must be 1..12 digits");
    s->head = bs_ep_dup_n((const uint8_t *)pat, at);
    s->tail = bs_ep_dup_n((const uint8_t *)(pat + at + run), n - (at + run));
    if (!s->head || !s->tail) return bs_ep_fail(err, cap, "out of memory");
    s->hash_width = (uint32_t)run;
    return true;
}

static inline uint64_t bs_ep_open_seq(uint32_t kind, int64_t origin, uint64_t count,
                                      const uint8_t *spec, uint64_t spec_n,
                                      const uint8_t *layer, uint64_t layer_n,
                                      char *err, size_t cap) {
    const bool is_image = (kind == BS_EP_IMAGE_PATTERN || kind == BS_EP_IMAGE_LIST);
    if ((!is_image && kind > BS_EP_STREAM_FD) || (is_image && layer_n != 0) ||
        !spec || !spec_n || spec_n > 4u * 1024u * 1024u ||
        layer_n >= BS_EP_LAYER_CAP || (layer_n && (!layer || memchr(layer, 0, (size_t)layer_n)))) {
        bs_ep_fail(err, cap, "invalid EXR plate sequence arguments");
        return 0;
    }
    if (is_image) kind = (kind == BS_EP_IMAGE_PATTERN) ? BS_EP_PATTERN : BS_EP_LIST;
    char *text = bs_ep_dup_n(spec, spec_n);
    if (!text) { bs_ep_fail(err, cap, "invalid EXR plate spec"); return 0; }
    bs_ep_lock();
    BsEpSlot *s = NULL;
    uint64_t h = bs_ep_alloc_locked(&s, err, cap);
    if (!h) {
        bs_ep_unlock();
        free(text);
        return 0;
    }
    s->kind = kind;
    s->is_image = is_image;
    s->origin = origin;
    s->count = kind == BS_EP_STILL ? 1 : count;
    if (layer_n) memcpy(s->layer, layer, (size_t)layer_n);
    bool ok = false;
    if (kind == BS_EP_STILL) {
#if defined(_WIN32)
        ok = bs_ep_path_ok(text);
#else
        ok = text[0] == '/';
#endif
        if (ok) { s->head = text; text = NULL; }
        else bs_ep_fail(err, cap, "EXR still path must be absolute");
    } else if (kind == BS_EP_PATTERN) {
#if defined(_WIN32)
        if (!count) ok = bs_ep_fail(err, cap, "EXR pattern count must be positive");
        else if (!bs_ep_path_ok(text)) ok = bs_ep_fail(err, cap, "EXR pattern path must be absolute");
        else ok = bs_ep_parse_pattern(s, text, err, cap);
#else
        ok = count > 0 && text[0] == '/' && bs_ep_parse_pattern(s, text, err, cap);
#endif
        if (ok && s->unsigned_conv && origin < 0)
            ok = bs_ep_fail(err, cap, "unsigned EXR pattern requires non-negative frame_origin");
    } else if (kind == BS_EP_LIST) {
        ok = true;
        for (size_t i = 0; i < (size_t)spec_n && ok; ) {
            size_t st = i;
            while (i < (size_t)spec_n && text[i] != '\n') i++;
            size_t plen = i - st;
            if (plen && text[st + plen - 1] == '\r') plen--;
            if (i < (size_t)spec_n && text[i] == '\n') i++;
            if (!plen) {
                if (i == (size_t)spec_n && s->list_count) break;
                ok = bs_ep_fail(err, cap, "empty EXR list path");
                break;
            }
#if defined(_WIN32)
            if (!bs_ep_path_ok_n(text + st, plen)) { ok = bs_ep_fail(err, cap, "EXR list path must be absolute"); break; }
#else
            if (text[st] != '/') { ok = bs_ep_fail(err, cap, "EXR list path must be absolute"); break; }
#endif
            char **grown = realloc(s->list_paths, (s->list_count + 1) * sizeof(char *));
            char *cp = bs_ep_dup_n((const uint8_t *)(text + st), plen);
            if (!grown || !cp) {
                free(cp);
                if (grown) s->list_paths = grown;
                ok = bs_ep_fail(err, cap, "out of memory");
                break;
            }
            s->list_paths = grown;
            s->list_paths[s->list_count++] = cp;
        }
        if (ok && !s->list_count) ok = bs_ep_fail(err, cap, "empty EXR list");
        if (ok) s->count = s->list_count;
    } else if (kind == BS_EP_STREAM_FD) {
        uint32_t idx = 0;
        ok = count > 0 && spec_n <= 2;
        for (uint64_t i = 0; ok && i < spec_n; i++) {
            if (text[i] < '0' || text[i] > '9') ok = false;
            else idx = idx * 10u + (uint32_t)(text[i] - '0');
        }
        if (!ok || idx > BS_PLATE_MAX_INDEX)
            ok = bs_ep_fail(err, cap, "expected decimal stream sequence index 0..15");
        else s->stream_index = idx;
    }
    if (!ok) { bs_ep_free_slot(s); h = 0; }
    bs_ep_unlock();
    free(text);
    return h;
}

static inline uint64_t bs_ep_open_stream(
    const uint8_t *session, uint64_t session_n, const uint8_t *blend, uint64_t blend_n,
    const uint8_t *scene, uint64_t scene_n, const uint8_t *camera, uint64_t camera_n,
    const uint8_t *layer, uint64_t layer_n, const uint8_t *passes, uint64_t passes_n,
    int64_t origin, uint64_t count, const uint32_t *cfg, uint64_t cfg_n,
    char *err, size_t cap) {
    if (!session || !session_n || session_n > 64 || !count || count > BS_PW_MAX_ARRAY_LEN ||
        origin < -1048574 || origin + (int64_t)(count - 1) > 1048574 ||
        layer_n >= BS_EP_LAYER_CAP || !cfg || cfg_n < 7 ||
        !bs_pw_enums_ok((uint8_t)cfg[3], (uint8_t)cfg[4], (uint8_t)cfg[5]) || cfg[5] == 0) {
        bs_ep_fail(err, cap, "invalid StreamPlateSpec arguments");
        return 0;
    }
    for (uint64_t i = 0; i < session_n; i++) {
        uint8_t c = session[i];
        bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (i == 0 ? !alnum : (!alnum && c != '.' && c != '_' && c != '-')) {
            bs_ep_fail(err, cap, "invalid stream-plate session name");
            return 0;
        }
    }
    bs_ep_lock();
    BsEpSlot *s = NULL;
    uint64_t h = bs_ep_alloc_locked(&s, err, cap);
    if (!h) { bs_ep_unlock(); return 0; }
    s->kind = BS_EP_STREAM_DIRECT;
    s->origin = origin;
    s->count = count;
    s->session = bs_ep_dup_n(session, session_n);
    s->blend = blend_n ? bs_ep_dup_n(blend, blend_n) : NULL;
    s->scene = scene_n ? bs_ep_dup_n(scene, scene_n) : bs_ep_dup_n((const uint8_t *)"Scene", 5);
    s->camera = camera_n ? bs_ep_dup_n(camera, camera_n) : NULL;
    if (layer_n) memcpy(s->layer, layer, (size_t)layer_n);
    s->req_w = cfg[0];
    s->req_h = cfg[1];
    s->samples = cfg[2];
    s->engine = (uint8_t)cfg[3];
    s->device = (uint8_t)cfg[4];
    s->file_format = (uint8_t)cfg[5];
    s->film_transparent = cfg[6] != 0;
    bool ok = s->session && s->scene && (!blend_n || s->blend) && (!camera_n || s->camera);
    if (ok && passes_n) {
        char *pt = bs_ep_dup_n(passes, passes_n);
        if (!pt) ok = false;
        else {
            for (size_t i = 0; i < (size_t)passes_n && ok; ) {
                size_t st = i;
                while (i < (size_t)passes_n && pt[i] != ',' && pt[i] != '\n') i++;
                size_t len = i - st;
                if (i < (size_t)passes_n) i++;
                if (!len) continue;
                char **g = realloc(s->passes, (s->pass_count + 1) * sizeof(char *));
                char *cp = bs_ep_dup_n((const uint8_t *)(pt + st), len);
                if (!g || !cp) {
                    free(cp);
                    if (g) s->passes = g;
                    ok = false;
                    break;
                }
                s->passes = g; s->passes[s->pass_count++] = cp;
            }
            free(pt);
        }
    }
    if (!ok) {
        bs_ep_free_slot(s);
        bs_ep_fail(err, cap, "cannot allocate StreamPlateSpec");
        h = 0;
    }
    bs_ep_unlock();
    return h;
}

static inline void bs_ep_close(uint64_t handle) {
    bs_ep_lock();
    BsEpSlot *s = bs_ep_get_locked(handle, NULL, 0);
    if (s) bs_ep_free_slot(s);
    bs_ep_unlock();
}

#include "exr_plate_stream.h"

static inline bool bs_ep_prefetch(uint64_t handle, uint64_t first, uint64_t count,
                                  uint32_t hint_w, uint32_t hint_h, char *err, size_t cap) {
    bs_ep_lock();
    if (handle == 0) {
        g_ep_batch_mode = count != 0;
        bs_ep_unlock();
        return true;
    }
    BsEpSlot *s = bs_ep_get_locked(handle, err, cap);
    bool ok = s != NULL;
    if (ok && s->kind == BS_EP_STREAM_DIRECT)
        ok = bs_ep_stream_materialize_locked(s, first, count ? count : s->count - first, hint_w, hint_h, err, cap);
    bs_ep_unlock();
    return ok;
}

// Caller has validated picture against the source count. Resolve file-backed
// pictures identically for the resident decode and any outstanding layer pins.
static inline bool bs_ep_file_stat(const BsEpSlot *s, uint64_t picture, char *path,
                                   size_t size, BsEpStat *st, char *err, size_t cap) {
    int len = -1;
    if (s->kind == BS_EP_STILL) len = snprintf(path, size, "%s", s->head);
    else if (s->kind == BS_EP_LIST) len = snprintf(path, size, "%s", s->list_paths[picture]);
    else {
        int64_t v = s->origin + (int64_t)picture;
        if (s->hash_width) {
            uint64_t mag = v < 0 ? (uint64_t)(-(v + 1)) + 1u : (uint64_t)v;
            len = snprintf(path, size, "%s%s%0*llu%s", s->head, v < 0 ? "-" : "",
                           (int)s->hash_width, (unsigned long long)mag, s->tail);
        } else if (s->unsigned_conv) len = snprintf(path, size, s->head, (unsigned long long)v);
        else len = snprintf(path, size, s->head, (long long)v);
    }
    if (len <= 0 || (size_t)len >= size) return bs_ep_fail(err, cap, "EXR plate path too long");
    if (!bs_ep_stat_of(path, st)) return bs_ep_fail(err, cap, "EXR plate %s missing or not a regular file", path);
    return true;
}

// Caller holds g_ep_mu. Returns decoded associated scene-linear RGBA16F pointer owned by slot.
static inline const BsHalf *bs_ep_fetch_locked(uint64_t handle, uint64_t picture,
                                               uint32_t hint_w, uint32_t hint_h,
                                               uint32_t *out_w, uint32_t *out_h,
                                               uint64_t *out_serial, char *err, size_t cap) {
    BsEpSlot *s = bs_ep_get_locked(handle, err, cap);
    if (!s) return NULL;
    if (picture >= s->count) {
        bs_ep_fail(err, cap, "EXR plate picture %llu outside [0, %llu)",
                   (unsigned long long)picture, (unsigned long long)s->count);
        return NULL;
    }
    char path[BS_EP_PATH_MAX] = {0};
    BsEpStat st = {0};
    uint64_t gen = s->version;
    if (s->kind == BS_EP_STREAM_FD) {
        uint64_t cached_gen = (s->has_decoded && s->dec_pic == picture) ? s->dec_gen : 0;
        BsPlateAnswer ans = {0};
        if (!bs_plate_fetch(s->stream_index, picture, cached_gen, &ans, err, cap)) return NULL;
        if (ans.kind == BS_PLATE_HIT && s->has_decoded && s->dec_pic == picture) {
            *out_w = s->dec_w;
            *out_h = s->dec_h;
            if (out_serial) *out_serial = s->dec_serial;
            return s->dec_px;
        }
        gen = ans.generation;
        snprintf(path, sizeof path, "%s", ans.path);
        if (!bs_ep_stat_of(path, &st)) { bs_ep_fail(err, cap, "missing stream EXR plate %s", path); return NULL; }
    } else if (s->kind == BS_EP_STREAM_DIRECT) {
        uint64_t first = g_ep_batch_mode ? 0 : picture;
        uint64_t n = g_ep_batch_mode ? s->count : 1;
        if (!bs_ep_stream_materialize_locked(s, first, n, hint_w, hint_h, err, cap)) return NULL;
        gen = s->version;
        snprintf(path, sizeof path, "%s", s->stream_paths[picture]);
        if (!bs_ep_stat_of(path, &st)) { bs_ep_fail(err, cap, "missing stream EXR plate %s", path); return NULL; }
        if (s->has_decoded && s->dec_pic == picture && s->dec_gen == gen &&
            memcmp(&s->dec_stat, &st, sizeof st) == 0) {
            *out_w = s->dec_w;
            *out_h = s->dec_h;
            if (out_serial) *out_serial = s->dec_serial;
            return s->dec_px;
        }
    } else {
        if (!bs_ep_file_stat(s, picture, path, sizeof path, &st, err, cap)) return NULL;
        if (s->has_decoded && s->dec_pic == picture && memcmp(&s->dec_stat, &st, sizeof st) == 0) {
            *out_w = s->dec_w;
            *out_h = s->dec_h;
            if (out_serial) *out_serial = s->dec_serial;
            return s->dec_px;
        }
    }
    uint32_t dec_w = 0, dec_h = 0;
    BsHalf *px = NULL;
    if (s->is_image) {
        if (!bs_image_decode_linear_rgba16f(path, &px, &dec_w, &dec_h, err, cap))
            return NULL;
    } else {
        BsLinearExrInfo info = {0};
        if (!bs_linear_exr_probe_layer(path, s->layer, &info, err, cap) || !bs_ep_color_ok(&info, err, cap))
            return NULL;
        size_t bytes = (size_t)info.width * (size_t)info.height * 8u;
        px = malloc(bytes);
        if (!px) { bs_ep_fail(err, cap, "cannot allocate EXR plate"); return NULL; }
        if (!bs_linear_exr_read_layer_into(path, s->layer, &info, px, (size_t)info.width * 8u, bytes, err, cap)) {
            free(px);
            return NULL;
        }
        dec_w = info.width;
        dec_h = info.height;
    }
    bs_ep_drop_decode(s);
    s->dec_px = px;
    s->dec_w = dec_w;
    s->dec_h = dec_h;
    s->dec_pic = picture;
    s->dec_gen = gen;
    s->dec_stat = st;
    s->dec_serial = g_ep_next_serial++;
    s->has_decoded = true;
    *out_w = s->dec_w; *out_h = s->dec_h;
    if (out_serial) *out_serial = s->dec_serial;
    return s->dec_px;
}

static inline void bs_ep_sample_f32(const BsHalf *src, uint32_t sw, uint32_t sh,
                                    uint32_t x, uint32_t y, uint32_t dw, uint32_t dh,
                                    float gain, float out[4]) {
    if (sw == dw && sh == dh) {
        const BsHalf *p = src + ((size_t)y * sw + x) * 4u;
        for (int c = 0; c < 4; c++) {
            float v = bs_float_from_half(p[c]);
            out[c] = isfinite(v) ? (c < 3 ? v * gain : v) : 0.0f;
        }
        return;
    }
    float fx = ((float)x + 0.5f) * (float)sw / (float)dw - 0.5f;
    float fy = ((float)y + 0.5f) * (float)sh / (float)dh - 0.5f;
    int ix = (int)floorf(fx), iy = (int)floorf(fy);
    float tx = fx - (float)ix, ty = fy - (float)iy;
    uint32_t x0 = ix < 0 ? 0 : ((uint32_t)ix >= sw ? sw - 1 : (uint32_t)ix);
    uint32_t x1 = ix + 1 < 0 ? 0 : ((uint32_t)(ix + 1) >= sw ? sw - 1 : (uint32_t)(ix + 1));
    uint32_t y0 = iy < 0 ? 0 : ((uint32_t)iy >= sh ? sh - 1 : (uint32_t)iy);
    uint32_t y1 = iy + 1 < 0 ? 0 : ((uint32_t)(iy + 1) >= sh ? sh - 1 : (uint32_t)(iy + 1));
    const BsHalf *a = src + ((size_t)y0 * sw + x0) * 4u;
    const BsHalf *b = src + ((size_t)y0 * sw + x1) * 4u;
    const BsHalf *c0 = src + ((size_t)y1 * sw + x0) * 4u;
    const BsHalf *d = src + ((size_t)y1 * sw + x1) * 4u;
    for (int c = 0; c < 4; c++) {
        float top = bs_float_from_half(a[c]) * (1.0f - tx) + bs_float_from_half(b[c]) * tx;
        float bot = bs_float_from_half(c0[c]) * (1.0f - tx) + bs_float_from_half(d[c]) * tx;
        float v = top * (1.0f - ty) + bot * ty;
        out[c] = isfinite(v) ? (c < 3 ? v * gain : v) : 0.0f;
    }
}

#endif
