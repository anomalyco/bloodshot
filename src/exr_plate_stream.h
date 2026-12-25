#pragma once
// Internal stream-plate session-record and sequence-materialization helpers for exr_plate_core.h.
// Extract one top-level string field from the stream-plate daemon's local on-disk SessionRecord file
// (<runtime>/sessions/<session>.json). Zero JSON is ever sent or received on the socket.
static inline char *bs_ep_record_field(const char *raw, const char *key) {
    size_t klen = strlen(key);
    const char *p = raw;
    while ((p = strchr(p, '"')) != NULL) {
        p++;
        if (strncmp(p, key, klen) == 0 && p[klen] == '"') {
            const char *q = p + klen + 1;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            if (*q == ':') {
                q++;
                while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
                if (*q != '"') return NULL;
                q++;
                size_t cap = strlen(q) + 1, out_n = 0;
                char *out = malloc(cap);
                if (!out) return NULL;
                while (*q && *q != '"') {
                    if (*q == '\\') {
                        q++;
                        if (*q == '"' || *q == '\\' || *q == '/') out[out_n++] = *q++;
                        else { free(out); return NULL; }
                    } else out[out_n++] = *q++;
                }
                if (*q != '"') { free(out); return NULL; }
                out[out_n] = '\0';
                return out;
            }
        }
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p += 2; else p++; }
        if (*p == '"') p++;
    }
    return NULL;
}

static inline bool bs_ep_read_record(const char *session, char **sock_out, char **tok_out,
                                     char *err, size_t cap) {
    const char *rt = getenv("BLOODSHOT_PLATE_RUNTIME_DIR");
    const char *home = getenv("HOME");
    char path[PATH_MAX];
    int n = (rt && *rt) ? snprintf(path, sizeof path, "%s/sessions/%s.json", rt, session)
                        : snprintf(path, sizeof path, "%s/.stream-plate/sessions/%s.json", home ? home : "/", session);
    if (n <= 0 || (size_t)n >= sizeof path)
        return bs_ep_fail(err, cap, "stream-plate session record path too long");
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bs_ep_fail(err, cap, "stream-plate session '%s' is not running (%s)", session, path);
    char *buf = malloc(65537);
    if (!buf) { close(fd); return bs_ep_fail(err, cap, "out of memory"); }
    ssize_t got = read(fd, buf, 65536);
    close(fd);
    if (got <= 0 || got >= 65536) { free(buf); return bs_ep_fail(err, cap, "invalid stream-plate session record %s", path); }
    buf[got] = '\0';
    char *sock = bs_ep_record_field(buf, "socket_path");
    char *tok = bs_ep_record_field(buf, "token");
    free(buf);
    if (!sock || sock[0] != '/') {
        free(sock); free(tok);
        return bs_ep_fail(err, cap, "stream-plate session record %s missing socket_path", path);
    }
    if (tok && !*tok) { free(tok); tok = NULL; }
    *sock_out = sock;
    *tok_out = tok;
    return true;
}

static inline bool bs_ep_same_blend(const char *opened, const char *want) {
    if (!want || !*want || strcmp(opened, want) == 0) return true;
    char ra[PATH_MAX], rb[PATH_MAX];
    return realpath(opened, ra) && realpath(want, rb) && strcmp(ra, rb) == 0;
}

static inline bool bs_ep_stream_info(const char *sock, const char *tok, const BsEpSlot *s,
                                   bool want_digest, BsPwSessionInfoRep *rep, char *err, size_t cap) {
    static uint32_t seq_id = 1;
    uint32_t id = __atomic_fetch_add(&seq_id, 1, __ATOMIC_RELAXED);
    if (!id) id = 1;
    BsPwSessionInfoReq req = {.session = s->session, .want_digest = want_digest, .camera = s->camera};
    BsPwBuf pkt = {0};
    if (!bs_pw_encode_session_info(&pkt, id, tok, &req, err, cap)) return false;
    uint8_t *body = NULL; size_t len = 0;
    bool ok = bs_pw_roundtrip(sock, &pkt, id, BS_PW_REP_SESSION_INFO, want_digest ? 30000 : 5000,
                                &body, &len, err, cap);
    bs_pw_buf_free(&pkt);
    if (!ok) return false;
    ok = bs_pw_decode_session_info(body, len, rep, err, cap);
    free(body);
    if (!ok) return false;
    if (strcmp(rep->session_id, s->session) != 0 || !rep->pid ||
        strcmp(rep->scene, s->scene) != 0 || !bs_ep_same_blend(rep->filepath, s->blend)) {
        bs_pw_session_info_free(rep);
        return bs_ep_fail(err, cap, "stream-plate session '%s' has wrong blend or scene", s->session);
    }
    return true;
}

static inline bool bs_ep_stream_sync_locked(BsEpSlot *s, const char *sock, const char *tok,
                                          char *err, size_t cap) {
    BsPwSessionInfoRep info = {0};
    if (!bs_ep_stream_info(sock, tok, s, false, &info, err, cap)) return false;
    uint32_t pid = info.pid;
    uint64_t gen = info.producer_generation;
    bs_pw_session_info_free(&info);
    if (s->has_fence && s->fence_pid == pid && s->fence_gen == gen) return true;
    BsPwSessionInfoRep dinfo = {0};
    if (!bs_ep_stream_info(sock, tok, s, true, &dinfo, err, cap)) return false;
    bool same = s->has_fence && s->cam_digest && dinfo.sequence_digest &&
                strcmp(s->cam_digest, dinfo.sequence_digest) == 0;
    if (!same && s->has_fence) {
        bs_ep_clear_stream_paths(s);
        s->version++;
    }
    free(s->cam_digest);
    s->cam_digest = dinfo.sequence_digest ? strdup(dinfo.sequence_digest) : NULL;
    s->fence_pid = dinfo.pid;
    s->fence_gen = dinfo.producer_generation;
    s->has_fence = true;
    bs_pw_session_info_free(&dinfo);
    return true;
}

static inline bool bs_ep_stream_materialize_locked(BsEpSlot *s, uint64_t first, uint64_t n,
                                                 uint32_t hint_w, uint32_t hint_h,
                                                 char *err, size_t cap) {
    if (first >= s->count || !n || n > s->count - first)
        return bs_ep_fail(err, cap, "stream plate prefetch range outside [0, %llu)", (unsigned long long)s->count);
    char *sock = NULL, *tok = NULL;
    if (!bs_ep_read_record(s->session, &sock, &tok, err, cap)) return false;
    if (!bs_ep_stream_sync_locked(s, sock, tok, err, cap)) {
        free(sock);
        free(tok);
        return false;
    }
    if (!s->stream_paths) {
        s->stream_paths = calloc((size_t)s->count, sizeof(char *));
        if (!s->stream_paths) {
            free(sock);
            free(tok);
            return bs_ep_fail(err, cap, "out of memory");
        }
    }
    int32_t *frames = malloc((size_t)n * sizeof(int32_t));
    if (!frames) {
        free(sock);
        free(tok);
        return bs_ep_fail(err, cap, "out of memory");
    }
    size_t need = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t pic = first + i;
        BsEpStat st;
        if (!s->stream_paths[pic] || !bs_ep_stat_of(s->stream_paths[pic], &st))
            frames[need++] = (int32_t)(s->origin + (int64_t)pic);
    }
    if (!need) {
        free(frames);
        free(sock);
        free(tok);
        return true;
    }
    static uint32_t seq_id = 10000;
    uint32_t id = __atomic_fetch_add(&seq_id, 1, __ATOMIC_RELAXED);
    if (!id) id = 1;
    uint32_t w = s->req_w ? s->req_w : hint_w;
    uint32_t h = s->req_h ? s->req_h : hint_h;
    const char *def_pass = "beauty";
    BsPwRenderSeqReq req = {
        .session = s->session, .frames = frames, .frame_count = need,
        .width = w, .height = h, .percentage = 100, .samples = s->samples,
        .engine = s->engine, .device = s->device, .file_format = s->file_format,
        .film_transparent = s->film_transparent, .camera = s->camera, .scene = s->scene,
        .passes = s->pass_count ? (const char *const *)s->passes : &def_pass,
        .pass_count = s->pass_count ? s->pass_count : 1,
        .output_dir = NULL, .use_cache = true,
    };
    BsPwBuf pkt = {0};
    bool ok = bs_pw_encode_render_seq(&pkt, id, tok, &req, err, cap);
    free(frames);
    uint8_t *body = NULL; size_t blen = 0;
    uint64_t timeout_ms = 300000u + (uint64_t)need * 60000u;
    if (ok) ok = bs_pw_roundtrip(sock, &pkt, id, BS_PW_REP_RENDER_SEQUENCE, timeout_ms, &body, &blen, err, cap);
    bs_pw_buf_free(&pkt);
    free(sock); free(tok);
    if (!ok) return false;
    BsPwRenderSeqRep rep = {0};
    ok = bs_pw_decode_render_seq(body, blen, &rep, err, cap);
    free(body);
    if (!ok) return false;
    if (rep.producer_generation != s->fence_gen) {
        bs_pw_render_seq_free(&rep);
        return bs_ep_fail(err, cap, "stream-plate session '%s' changed while rendering", s->session);
    }
    for (size_t i = 0; i < rep.frame_count; i++) {
        int64_t pic = (int64_t)rep.frames[i].frame - s->origin;
        if (pic >= 0 && (uint64_t)pic < s->count) {
            free(s->stream_paths[pic]);
            s->stream_paths[pic] = strdup(rep.frames[i].path);
        }
    }
    s->rendered_total += rep.rendered_count;
    s->cached_total += rep.cached_count;
    if (getenv("BLOODSHOT_PLATE_TRACE")) {
        fprintf(stderr, "stream-plate %s rendered=%u cached=%u digest=%s\n",
                s->session, rep.rendered_count, rep.cached_count,
                rep.sequence_digest ? rep.sequence_digest : "");
        fflush(stderr);
    }
    bs_pw_render_seq_free(&rep);
    for (uint64_t i = 0; i < n; i++) {
        if (!s->stream_paths[first + i])
            return bs_ep_fail(err, cap, "stream-plate RenderSequence omitted frame %lld",
                              (long long)(s->origin + (int64_t)(first + i)));
    }
    return true;
}
