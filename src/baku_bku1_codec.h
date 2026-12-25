// Pure-binary baku.bin-rpc/1 (BKU1) wire encode/decode helpers (C23).
// Included by src/baku_bku1.h; also safe to include directly.
#ifndef BLOODSHOT_BAKU_BKU1_H
#include "baku_bku1.h"
#elif !defined(BLOODSHOT_BAKU_BKU1_CODEC_H)
#define BLOODSHOT_BAKU_BKU1_CODEC_H

static inline bool bs_bku1_utf8_ok(const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint8_t c = s[i];
        if (c < 0x80) { i += 1; continue; }
        if (c >= 0xC2 && c <= 0xDF) {
            if (i + 1 >= n || (s[i + 1] & 0xC0) != 0x80) return false;
            i += 2;
        } else if (c >= 0xE0 && c <= 0xEF) {
            if (i + 2 >= n || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80) return false;
            if (c == 0xE0 && s[i + 1] < 0xA0) return false;
            if (c == 0xED && s[i + 1] >= 0xA0) return false;
            i += 3;
        } else if (c >= 0xF0 && c <= 0xF4) {
            if (i + 3 >= n || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80 ||
                (s[i + 3] & 0xC0) != 0x80) return false;
            if (c == 0xF0 && s[i + 1] < 0x90) return false;
            if (c == 0xF4 && s[i + 1] > 0x8F) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

static inline bool bs_bku1_reserve(BsBku1Buf *b, size_t add) {
    size_t limit = (size_t)BS_BKU1_MAX_META_BYTES + 4u + BS_BKU1_ENVELOPE_BYTES;
    if (add > limit || b->len > limit - add) return false;
    size_t need = b->len + add;
    if (need <= b->cap) return true;
    size_t next = b->cap ? b->cap : 128;
    while (next < need) next = next > limit / 2 ? limit : next * 2;
    uint8_t *grown = realloc(b->data, next);
    if (!grown) return false;
    b->data = grown;
    b->cap = next;
    return true;
}

static inline bool bs_bku1_put_bytes(BsBku1Buf *b, const void *src, size_t n) {
    if (!bs_bku1_reserve(b, n)) return false;
    if (n) memcpy(b->data + b->len, src, n);
    b->len += n;
    return true;
}

static inline bool bs_bku1_put_u8(BsBku1Buf *b, uint8_t v) { return bs_bku1_put_bytes(b, &v, 1); }
static inline bool bs_bku1_put_bool(BsBku1Buf *b, bool v) { return bs_bku1_put_u8(b, v ? 1u : 0u); }

static inline bool bs_bku1_put_u32(BsBku1Buf *b, uint32_t v) {
    uint8_t le[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    return bs_bku1_put_bytes(b, le, 4);
}

static inline bool bs_bku1_put_i32(BsBku1Buf *b, int32_t v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    return bs_bku1_put_u32(b, u);
}

static inline bool bs_bku1_put_opt_i32(BsBku1Buf *b, bool has, int32_t v) {
    return bs_bku1_put_bool(b, has) && (!has || bs_bku1_put_i32(b, v));
}

static inline bool bs_bku1_put_count(BsBku1Buf *b, size_t n) {
    if (n > BS_BKU1_MAX_ARRAY_LEN || n > BS_BKU1_MAX_ITEMS - b->items) return false;
    b->items += n;
    return bs_bku1_put_u32(b, (uint32_t)n);
}

static inline bool bs_bku1_put_str(BsBku1Buf *b, const char *s) {
    if (!s) return false;
    size_t n = strlen(s);
    if (n > BS_BKU1_MAX_META_BYTES || !bs_bku1_utf8_ok((const uint8_t *)s, n)) return false;
    return bs_bku1_put_u32(b, (uint32_t)n) && bs_bku1_put_bytes(b, s, n);
}

static inline bool bs_bku1_put_opt_str(BsBku1Buf *b, const char *s) {
    return bs_bku1_put_bool(b, s != NULL) && (!s || bs_bku1_put_str(b, s));
}

static inline bool bs_bku1_put_str_list(BsBku1Buf *b, const char *const *items, size_t count) {
    if (count && !items) return false;
    if (!bs_bku1_put_count(b, count)) return false;
    for (size_t i = 0; i < count; i++) {
        if (!bs_bku1_put_str(b, items[i])) return false;
    }
    return true;
}

static inline bool bs_bku1_begin_req(BsBku1Buf *b, uint8_t op, uint32_t id, const char *token) {
    *b = (BsBku1Buf){0};
    uint8_t flags = token ? BS_BKU1_FLAG_TOKEN : 0u;
    uint8_t hdr[16] = {
        'B', 'K', 'U', '1', op, flags, 0, 0,
        (uint8_t)id, (uint8_t)(id >> 8), (uint8_t)(id >> 16), (uint8_t)(id >> 24),
        0, 0, 0, 0,
    };
    if (!bs_bku1_put_bytes(b, hdr, sizeof hdr)) return false;
    return !token || bs_bku1_put_str(b, token);
}

static inline bool bs_bku1_finish_req(BsBku1Buf *b, char *err, size_t cap) {
    if (b->len < 16 || b->len - 16 > BS_BKU1_MAX_META_BYTES) {
        bs_bku1_buf_free(b);
        return bs_bku1_fail(err, cap, "BKU1 request exceeds 4 MiB limit");
    }
    uint32_t body = (uint32_t)(b->len - 16);
    b->data[12] = (uint8_t)body;
    b->data[13] = (uint8_t)(body >> 8);
    b->data[14] = (uint8_t)(body >> 16);
    b->data[15] = (uint8_t)(body >> 24);
    return true;
}

static inline bool bs_bku1_encode_session_info(BsBku1Buf *out, uint32_t id, const char *token,
                                               const BsBku1SessionInfoReq *req, char *err, size_t cap) {
    if (!out || !req || !req->session || !*req->session)
        return bs_bku1_fail(err, cap, "invalid BKU1 SessionInfo request");
    bool ok = bs_bku1_begin_req(out, BS_BKU1_OP_SESSION_INFO, id, token) &&
              bs_bku1_put_str(out, req->session) &&
              bs_bku1_put_bool(out, req->want_digest) &&
              bs_bku1_put_opt_str(out, req->camera);
    if (!ok) {
        bs_bku1_buf_free(out);
        return bs_bku1_fail(err, cap, "cannot encode BKU1 SessionInfo request");
    }
    return bs_bku1_finish_req(out, err, cap);
}

static inline bool bs_bku1_enums_ok(uint8_t engine, uint8_t device, uint8_t fmt) {
    return engine <= BS_BKU1_ENGINE_EEVEE && device <= BS_BKU1_DEVICE_METAL &&
           fmt <= BS_BKU1_FORMAT_OPEN_EXR_MULTILAYER;
}

static inline bool bs_bku1_encode_render_frame(BsBku1Buf *out, uint32_t id, const char *token,
                                               const BsBku1RenderFrameReq *req, char *err, size_t cap) {
    if (!out || !req || !req->session || !*req->session ||
        !bs_bku1_enums_ok(req->engine, req->device, req->file_format))
        return bs_bku1_fail(err, cap, "invalid BKU1 RenderFrame request");
    bool ok = bs_bku1_begin_req(out, BS_BKU1_OP_RENDER_FRAME, id, token) &&
              bs_bku1_put_str(out, req->session) &&
              bs_bku1_put_i32(out, req->frame) &&
              bs_bku1_put_u32(out, req->width) &&
              bs_bku1_put_u32(out, req->height) &&
              bs_bku1_put_u32(out, req->percentage) &&
              bs_bku1_put_u32(out, req->samples) &&
              bs_bku1_put_u8(out, req->engine) &&
              bs_bku1_put_u8(out, req->device) &&
              bs_bku1_put_u8(out, req->file_format) &&
              bs_bku1_put_bool(out, req->film_transparent) &&
              bs_bku1_put_opt_str(out, req->camera) &&
              bs_bku1_put_opt_str(out, req->scene) &&
              bs_bku1_put_str_list(out, req->passes, req->pass_count) &&
              bs_bku1_put_opt_str(out, req->path) &&
              bs_bku1_put_bool(out, req->use_cache);
    if (!ok) {
        bs_bku1_buf_free(out);
        return bs_bku1_fail(err, cap, "cannot encode BKU1 RenderFrame request");
    }
    return bs_bku1_finish_req(out, err, cap);
}

static inline bool bs_bku1_encode_render_seq(BsBku1Buf *out, uint32_t id, const char *token,
                                             const BsBku1RenderSeqReq *req, char *err, size_t cap) {
    if (!out || !req || !req->session || !*req->session ||
        (req->frame_count && !req->frames) ||
        !bs_bku1_enums_ok(req->engine, req->device, req->file_format))
        return bs_bku1_fail(err, cap, "invalid BKU1 RenderSequence request");
    bool ok = bs_bku1_begin_req(out, BS_BKU1_OP_RENDER_SEQUENCE, id, token) &&
              bs_bku1_put_str(out, req->session) &&
              bs_bku1_put_opt_i32(out, req->has_start, req->start) &&
              bs_bku1_put_opt_i32(out, req->has_end, req->end) &&
              bs_bku1_put_opt_i32(out, req->has_step, req->step) &&
              bs_bku1_put_count(out, req->frame_count);
    for (size_t i = 0; ok && i < req->frame_count; i++)
        ok = bs_bku1_put_i32(out, req->frames[i]);
    ok = ok &&
         bs_bku1_put_u32(out, req->width) &&
         bs_bku1_put_u32(out, req->height) &&
         bs_bku1_put_u32(out, req->percentage) &&
         bs_bku1_put_u32(out, req->samples) &&
         bs_bku1_put_u8(out, req->engine) &&
         bs_bku1_put_u8(out, req->device) &&
         bs_bku1_put_u8(out, req->file_format) &&
         bs_bku1_put_bool(out, req->film_transparent) &&
         bs_bku1_put_opt_str(out, req->camera) &&
         bs_bku1_put_opt_str(out, req->scene) &&
         bs_bku1_put_str_list(out, req->passes, req->pass_count) &&
         bs_bku1_put_opt_str(out, req->output_dir) &&
         bs_bku1_put_bool(out, req->use_cache);
    if (!ok) {
        bs_bku1_buf_free(out);
        return bs_bku1_fail(err, cap, "cannot encode BKU1 RenderSequence request");
    }
    return bs_bku1_finish_req(out, err, cap);
}

static inline bool bs_bku1_decode_envelope(const uint8_t raw[BS_BKU1_ENVELOPE_BYTES],
                                           BsBku1Envelope *env, char *err, size_t cap) {
    if (raw[2] != 0 || raw[3] != 0)
        return bs_bku1_fail(err, cap, "BKU1 envelope has non-zero reserved bytes");
    uint32_t id = (uint32_t)raw[4] | ((uint32_t)raw[5] << 8) |
                  ((uint32_t)raw[6] << 16) | ((uint32_t)raw[7] << 24);
    uint32_t len = (uint32_t)raw[8] | ((uint32_t)raw[9] << 8) |
                   ((uint32_t)raw[10] << 16) | ((uint32_t)raw[11] << 24);
    if (len > BS_BKU1_MAX_META_BYTES)
        return bs_bku1_fail(err, cap, "BKU1 frame body %u exceeds %u bytes", len, BS_BKU1_MAX_META_BYTES);
    *env = (BsBku1Envelope){.op = raw[0], .flags = raw[1], .id = id, .body_bytes = len};
    return true;
}

static inline bool bs_bku1_get_u8(BsBku1Cur *c, uint8_t *out) {
    if (c->len - c->pos < 1) return false;
    *out = c->data[c->pos++];
    return true;
}

static inline bool bs_bku1_get_bool(BsBku1Cur *c, bool *out) {
    uint8_t v = 0;
    if (!bs_bku1_get_u8(c, &v) || v > 1) return false;
    *out = v == 1;
    return true;
}

static inline bool bs_bku1_get_u32(BsBku1Cur *c, uint32_t *out) {
    if (c->len - c->pos < 4) return false;
    const uint8_t *p = c->data + c->pos;
    *out = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    c->pos += 4;
    return true;
}

static inline bool bs_bku1_get_i32(BsBku1Cur *c, int32_t *out) {
    uint32_t u = 0;
    if (!bs_bku1_get_u32(c, &u)) return false;
    memcpy(out, &u, 4);
    return true;
}

static inline bool bs_bku1_get_u64(BsBku1Cur *c, uint64_t *out) {
    uint32_t lo = 0, hi = 0;
    if (!bs_bku1_get_u32(c, &lo) || !bs_bku1_get_u32(c, &hi)) return false;
    *out = (uint64_t)lo | ((uint64_t)hi << 32);
    return true;
}

static inline bool bs_bku1_get_count(BsBku1Cur *c, uint32_t *out) {
    uint32_t n = 0;
    if (!bs_bku1_get_u32(c, &n) || n > BS_BKU1_MAX_ARRAY_LEN || n > c->items_left) return false;
    c->items_left -= n;
    *out = n;
    return true;
}

static inline bool bs_bku1_get_str(BsBku1Cur *c, char **out) {
    uint32_t n = 0;
    if (!bs_bku1_get_u32(c, &n) || n > c->len - c->pos) return false;
    const uint8_t *p = c->data + c->pos;
    if (memchr(p, 0, n) || !bs_bku1_utf8_ok(p, n)) return false;
    char *copy = malloc((size_t)n + 1);
    if (!copy) return false;
    if (n) memcpy(copy, p, n);
    copy[n] = '\0';
    c->pos += n;
    *out = copy;
    return true;
}

static inline bool bs_bku1_get_opt_str(BsBku1Cur *c, char **out) {
    bool has = false;
    if (!bs_bku1_get_bool(c, &has)) return false;
    if (!has) { *out = NULL; return true; }
    return bs_bku1_get_str(c, out);
}

static inline bool bs_bku1_decode_error(const uint8_t *body, size_t len, BsBku1ErrorRep *out,
                                        char *err, size_t cap) {
    *out = (BsBku1ErrorRep){0};
    BsBku1Cur c = {body, len, 0, BS_BKU1_MAX_ITEMS};
    if (!bs_bku1_get_str(&c, &out->code) || !bs_bku1_get_str(&c, &out->message) ||
        !bs_bku1_get_str(&c, &out->fix_hint) || c.pos != c.len || !*out->code) {
        bs_bku1_error_free(out);
        return bs_bku1_fail(err, cap, "malformed BKU1 Error reply");
    }
    return true;
}

static inline bool bs_bku1_decode_session_info(const uint8_t *body, size_t len,
                                               BsBku1SessionInfoRep *out, char *err, size_t cap) {
    *out = (BsBku1SessionInfoRep){0};
    BsBku1Cur c = {body, len, 0, BS_BKU1_MAX_ITEMS};
    if (!bs_bku1_get_str(&c, &out->session_id) || !bs_bku1_get_u32(&c, &out->pid) ||
        !bs_bku1_get_u64(&c, &out->producer_generation) || !bs_bku1_get_str(&c, &out->scene) ||
        !bs_bku1_get_str(&c, &out->filepath) || !bs_bku1_get_bool(&c, &out->dirty) ||
        !bs_bku1_get_opt_str(&c, &out->sequence_digest) || c.pos != c.len) {
        bs_bku1_session_info_free(out);
        return bs_bku1_fail(err, cap, "malformed BKU1 SessionInfo reply");
    }
    return true;
}

static inline bool bs_bku1_decode_render_frame(const uint8_t *body, size_t len,
                                               BsBku1RenderFrameRep *out, char *err, size_t cap) {
    *out = (BsBku1RenderFrameRep){0};
    BsBku1Cur c = {body, len, 0, BS_BKU1_MAX_ITEMS};
    uint8_t fmt = 0;
    if (!bs_bku1_get_str(&c, &out->path) || !bs_bku1_get_i32(&c, &out->frame) ||
        !bs_bku1_get_u32(&c, &out->width) || !bs_bku1_get_u32(&c, &out->height) ||
        !bs_bku1_get_u8(&c, &fmt) || fmt > BS_BKU1_FORMAT_OPEN_EXR_MULTILAYER ||
        !bs_bku1_get_u64(&c, &out->bytes) || !bs_bku1_get_u64(&c, &out->producer_generation) ||
        !bs_bku1_get_bool(&c, &out->cached) || c.pos != c.len) {
        bs_bku1_render_frame_free(out);
        return bs_bku1_fail(err, cap, "malformed BKU1 RenderFrame reply");
    }
    out->file_format = (BsBku1Format)fmt;
    return true;
}

static inline bool bs_bku1_decode_render_seq(const uint8_t *body, size_t len,
                                             BsBku1RenderSeqRep *out, char *err, size_t cap) {
    *out = (BsBku1RenderSeqRep){0};
    BsBku1Cur c = {body, len, 0, BS_BKU1_MAX_ITEMS};
    uint32_t count = 0;
    if (!bs_bku1_get_str(&c, &out->sequence_digest) ||
        !bs_bku1_get_u64(&c, &out->producer_generation) ||
        !bs_bku1_get_u32(&c, &out->cached_count) ||
        !bs_bku1_get_u32(&c, &out->rendered_count) ||
        !bs_bku1_get_count(&c, &count) || (size_t)count * 9u > c.len - c.pos) {
        bs_bku1_render_seq_free(out);
        return bs_bku1_fail(err, cap, "malformed BKU1 RenderSequence reply");
    }
    if (count) {
        out->frames = calloc(count, sizeof(BsBku1SeqFrame));
        if (!out->frames) {
            bs_bku1_render_seq_free(out);
            return bs_bku1_fail(err, cap, "out of memory decoding BKU1 RenderSequence reply");
        }
        out->frame_count = count;
        for (uint32_t i = 0; i < count; i++) {
            if (!bs_bku1_get_i32(&c, &out->frames[i].frame) ||
                !bs_bku1_get_str(&c, &out->frames[i].path) ||
                !bs_bku1_get_bool(&c, &out->frames[i].cached)) {
                bs_bku1_render_seq_free(out);
                return bs_bku1_fail(err, cap, "malformed BKU1 RenderSequence frame entry");
            }
        }
    }
    if (c.pos != c.len) {
        bs_bku1_render_seq_free(out);
        return bs_bku1_fail(err, cap, "trailing bytes in BKU1 RenderSequence reply");
    }
    return true;
}

#endif
