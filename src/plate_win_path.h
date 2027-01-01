// Shared pure-C23 Windows absolute-path validation and AF_UNIX normalization for
// src/plate_ipc.h, src/plate_wire.h, and src/exr_plate_core.h. Free of Windows SDK
// headers so it can also be exercised directly by the POSIX C23 harness in tools/.
#ifndef BLOODSHOT_PLATE_WIN_PATH_H
#define BLOODSHOT_PLATE_WIN_PATH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static inline bool bs_plate_win_is_sep(char c) { return c == '/' || c == '\\'; }
static inline bool bs_plate_win_is_alpha(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

// Validates an absolute Windows file path slice: permits X:\, \, \\server\share\...,
// \\?\X:\..., and \\?\UNC\server\share\...; rejects \\.\, \??\, other \\?\ namespaces,
// non-drive ':' (ADS), control bytes, '..', and bare drive/UNC-share roots.
static inline bool bs_plate_win_path_ok_n(const char *p, size_t len, size_t cap) {
    if (!p || !len || len >= cap) return false;
    if (len >= 3 && bs_plate_win_is_sep(p[0]) && p[1] == '?' && p[2] == '?' &&
        (len == 3 || bs_plate_win_is_sep(p[3])))
        return false;
    size_t root = 0, colon = SIZE_MAX;
    bool unc = false;
    if (len >= 3 && bs_plate_win_is_sep(p[0]) && bs_plate_win_is_sep(p[1]) &&
        (p[2] == '.' || p[2] == '?') && (len == 3 || bs_plate_win_is_sep(p[3]))) {
        if (p[2] == '.') return false;
        if (len >= 7 && bs_plate_win_is_alpha(p[4]) && p[5] == ':' && bs_plate_win_is_sep(p[6])) {
            root = 7;
            colon = 5;
        } else if (len >= 8 && (p[4] == 'U' || p[4] == 'u') && (p[5] == 'N' || p[5] == 'n') &&
                   (p[6] == 'C' || p[6] == 'c') && bs_plate_win_is_sep(p[7])) {
            root = 8;
            unc = true;
        } else {
            return false;
        }
    } else if (len >= 2 && bs_plate_win_is_sep(p[0]) && bs_plate_win_is_sep(p[1])) {
        root = 2;
        unc = true;
    } else if (len >= 3 && bs_plate_win_is_alpha(p[0]) && p[1] == ':' && bs_plate_win_is_sep(p[2])) {
        root = 3;
        colon = 1;
    } else if (bs_plate_win_is_sep(p[0])) {
        root = 1;
    } else {
        return false;
    }
    if (unc && (len <= root || bs_plate_win_is_sep(p[root]))) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char byte = (unsigned char)p[i];
        if (byte < 0x20 || byte == 0x7f || (byte == ':' && i != colon)) return false;
    }
    size_t comps = 0;
    for (size_t i = root; i < len; ) {
        while (i < len && bs_plate_win_is_sep(p[i])) i++;
        size_t st = i;
        while (i < len && !bs_plate_win_is_sep(p[i])) i++;
        size_t clen = i - st;
        if (!clen) break;
        if (clen == 2 && p[st] == '.' && p[st + 1] == '.') return false;
        if (unc && comps < 2 && clen == 1 && (p[st] == '.' || (comps == 0 && p[st] == '?')))
            return false;
        comps++;
    }
    return comps >= (unc ? 3u : 1u);
}

// Validates p[0..len), strips only \\?\<A-Za-z>:\ (to <A-Za-z>:\) and \\?\UNC\ (to \\),
// checks that the stripped result fits in out[0..cap) with a trailing NUL, and normalizes
// '/' to '\'. Leaves out untouched on failure.
static inline bool bs_plate_win_path_norm_n(const char *p, size_t len, char *out, size_t cap) {
    if (!out || !cap || !bs_plate_win_path_ok_n(p, len, SIZE_MAX)) return false;
    const char *src = p;
    size_t src_len = len, prefix = 0;
    if (len >= 7 && bs_plate_win_is_sep(p[0]) && bs_plate_win_is_sep(p[1]) &&
        p[2] == '?' && bs_plate_win_is_sep(p[3])) {
        if (bs_plate_win_is_alpha(p[4]) && p[5] == ':' && bs_plate_win_is_sep(p[6])) {
            src = p + 4;
            src_len = len - 4;
        } else {
            // bs_plate_win_path_ok_n already rejected every other \\?\ namespace.
            src = p + 8;
            src_len = len - 8;
            prefix = 2;
        }
    }
    if (src_len > cap - 1 || prefix > cap - 1 - src_len) return false;
    if (prefix == 2) {
        out[0] = '\\';
        out[1] = '\\';
    }
    for (size_t i = 0; i < src_len; i++)
        out[prefix + i] = src[i] == '/' ? '\\' : src[i];
    out[prefix + src_len] = '\0';
    return true;
}

#endif
