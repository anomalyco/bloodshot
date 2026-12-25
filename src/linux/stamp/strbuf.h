// Bounds-checked dynamic string builder, small string map, and ASCII lexing
// helpers for the portable C23 stamp shader lowerer. Pure ISO C23.
#pragma once
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char msg[2048];
} BsErr;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
static inline bool bs_err_fmt(BsErr *e, const char *fmt, ...) {
  if (e && !e->msg[0]) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->msg, sizeof e->msg, fmt, ap);
    va_end(ap);
  }
  return false;
}

static inline bool bs_err_oom(BsErr *e) {
  return bs_err_fmt(e, "out of memory while lowering stamp");
}

typedef struct {
  char *data;
  size_t len;
  size_t cap;
  bool oom;
} BsBuf;

static inline void bs_buf_free(BsBuf *b) {
  free(b->data);
  b->data = NULL;
  b->len = 0;
  b->cap = 0;
  b->oom = false;
}

static inline void bs_buf_clear(BsBuf *b) {
  b->len = 0;
  if (b->data) b->data[0] = '\0';
}

static inline const char *bs_buf_cstr(const BsBuf *b) {
  return b->data ? b->data : "";
}

static inline bool bs_buf_reserve(BsBuf *b, size_t extra) {
  if (b->oom) return false;
  if (extra > SIZE_MAX - b->len - 1) {
    b->oom = true;
    return false;
  }
  size_t need = b->len + extra + 1;
  if (need <= b->cap) return true;
  size_t cap = b->cap ? b->cap : 64;
  while (cap < need) {
    if (cap > SIZE_MAX / 2) {
      cap = need;
      break;
    }
    cap *= 2;
  }
  char *p = realloc(b->data, cap);
  if (!p) {
    b->oom = true;
    return false;
  }
  b->data = p;
  b->cap = cap;
  b->data[b->len] = '\0';
  return true;
}

static inline bool bs_buf_push(BsBuf *b, char c) {
  if (!bs_buf_reserve(b, 1)) return false;
  b->data[b->len++] = c;
  b->data[b->len] = '\0';
  return true;
}

static inline bool bs_buf_add(BsBuf *b, const char *s, size_t n) {
  if (!n) return bs_buf_reserve(b, 0);
  if (!bs_buf_reserve(b, n)) return false;
  memcpy(b->data + b->len, s, n);
  b->len += n;
  b->data[b->len] = '\0';
  return true;
}

static inline bool bs_buf_adds(BsBuf *b, const char *s) {
  return bs_buf_add(b, s, strlen(s));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
static inline bool bs_buf_addf(BsBuf *b, const char *fmt, ...) {
  if (b->oom) return false;
  va_list ap, cp;
  va_start(ap, fmt);
  va_copy(cp, ap);
  int n = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);
  if (n < 0 || !bs_buf_reserve(b, (size_t)n)) {
    va_end(cp);
    b->oom = true;
    return false;
  }
  vsnprintf(b->data + b->len, (size_t)n + 1, fmt, cp);
  va_end(cp);
  b->len += (size_t)n;
  return true;
}

static inline void bs_buf_swap(BsBuf *a, BsBuf *b) {
  BsBuf tmp = *a;
  *a = *b;
  *b = tmp;
}

static inline char *bs_strndup(const char *s, size_t n) {
  if (n == SIZE_MAX) return NULL;
  char *p = malloc(n + 1);
  if (!p) return NULL;
  if (n) memcpy(p, s, n);
  p[n] = '\0';
  return p;
}

typedef struct {
  char *key;
  size_t klen;
  char *val;
  size_t vlen;
} BsMapEntry;

typedef struct {
  BsMapEntry *items;
  size_t len;
  size_t cap;
} BsMap;

static inline void bs_map_free(BsMap *m) {
  for (size_t i = 0; i < m->len; i++) {
    free(m->items[i].key);
    free(m->items[i].val);
  }
  free(m->items);
  m->items = NULL;
  m->len = 0;
  m->cap = 0;
}

static inline const BsMapEntry *bs_map_get(const BsMap *m, const char *k, size_t klen) {
  for (size_t i = 0; i < m->len; i++) {
    if (m->items[i].klen == klen && (!klen || !memcmp(m->items[i].key, k, klen)))
      return &m->items[i];
  }
  return NULL;
}

static inline bool bs_map_set(BsMap *m, const char *k, size_t klen, const char *v, size_t vlen) {
  for (size_t i = 0; i < m->len; i++) {
    if (m->items[i].klen == klen && (!klen || !memcmp(m->items[i].key, k, klen))) {
      char *nv = bs_strndup(v, vlen);
      if (!nv) return false;
      free(m->items[i].val);
      m->items[i].val = nv;
      m->items[i].vlen = vlen;
      return true;
    }
  }
  if (m->len == m->cap) {
    size_t cap = m->cap ? m->cap * 2 : 16;
    if (cap < m->cap || cap > SIZE_MAX / sizeof *m->items) return false;
    BsMapEntry *p = realloc(m->items, cap * sizeof *m->items);
    if (!p) return false;
    m->items = p;
    m->cap = cap;
  }
  char *nk = bs_strndup(k, klen);
  char *nv = bs_strndup(v, vlen);
  if (!nk || !nv) {
    free(nk);
    free(nv);
    return false;
  }
  m->items[m->len++] = (BsMapEntry){nk, klen, nv, vlen};
  return true;
}

// ASCII character classes matching Python's `re` on ASCII input.
static inline bool bs_is_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
static inline bool bs_is_py_strip(char c) {
  return bs_is_space(c) || c == '\x1c' || c == '\x1d' || c == '\x1e' || c == '\x1f';
}
static inline bool bs_is_digit(char c) { return c >= '0' && c <= '9'; }
static inline bool bs_is_xdigit(char c) {
  return bs_is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
static inline bool bs_is_alpha_(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
static inline bool bs_is_word(char c) { return bs_is_alpha_(c) || bs_is_digit(c); }

static inline bool bs_word_start(const char *s, size_t i) {
  return i == 0 || !bs_is_word(s[i - 1]);
}
static inline bool bs_word_end(const char *s, size_t n, size_t i) {
  return i >= n || !bs_is_word(s[i]);
}
static inline size_t bs_skip_ws(const char *s, size_t n, size_t i) {
  while (i < n && bs_is_space(s[i])) i++;
  return i;
}
static inline size_t bs_skip_word(const char *s, size_t n, size_t i) {
  while (i < n && bs_is_word(s[i])) i++;
  return i;
}
static inline bool bs_eq(const char *s, size_t n, const char *lit) {
  size_t m = strlen(lit);
  return n == m && (!m || !memcmp(s, lit, m));
}
static inline bool bs_starts(const char *s, size_t n, size_t i, const char *lit) {
  size_t m = strlen(lit);
  return i <= n && n - i >= m && !memcmp(s + i, lit, m);
}
static inline bool bs_match_kw(const char *s, size_t n, size_t i, const char *kw) {
  size_t m = strlen(kw);
  return bs_word_start(s, i) && bs_starts(s, n, i, kw) && bs_word_end(s, n, i + m);
}
static inline void bs_trim(const char *s, size_t *lo, size_t *hi) {
  while (*lo < *hi && bs_is_py_strip(s[*lo])) (*lo)++;
  while (*hi > *lo && bs_is_py_strip(s[*hi - 1])) (*hi)--;
}

static inline bool bs_close_delim(const char *s, size_t n, size_t k, char left, char right,
                                  size_t *out, BsErr *err) {
  int depth = 1;
  for (size_t i = k + 1; i < n; i++) {
    if (s[i] == left) depth++;
    else if (s[i] == right) depth--;
    if (depth > 64) return bs_err_fmt(err, "excessive shader nesting");
    if (depth == 0) {
      *out = i;
      return true;
    }
  }
  return bs_err_fmt(err, "unclosed %c", left);
}

// Validate UTF-8 so non-UTF-8 bytes in comments are rejected consistently.
static inline bool bs_valid_utf8(const char *s, size_t n) {
  size_t i = 0;
  while (i < n) {
    uint8_t c = (uint8_t)s[i];
    if (c < 0x80) { i++; continue; }
    size_t need = 0;
    uint32_t cp = 0, min_cp = 0;
    if ((c & 0xE0) == 0xC0) {
      need = 2;
      cp = c & 0x1F;
      min_cp = 0x80;
    }
    else if ((c & 0xF0) == 0xE0) {
      need = 3;
      cp = c & 0x0F;
      min_cp = 0x800;
    }
    else if ((c & 0xF8) == 0xF0) {
      need = 4;
      cp = c & 0x07;
      min_cp = 0x10000;
    }
    else return false;
    if (i + need > n) return false;
    for (size_t j = 1; j < need; j++) {
      uint8_t b = (uint8_t)s[i + j];
      if ((b & 0xC0) != 0x80) return false;
      cp = (cp << 6) | (b & 0x3F);
    }
    if (cp < min_cp || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    i += need;
  }
  return true;
}

// Shortest round-trip decimal representation matching CPython's str(float) for
// finite non-negative values (used for hexadecimal float literals).
static inline bool bs_format_hex_double(const char *hex, size_t hlen, BsBuf *out, BsErr *err) {
  char tmp[128];
  if (hlen == 0 || hlen >= sizeof tmp) return bs_err_fmt(err, "invalid hex float literal");
  memcpy(tmp, hex, hlen);
  tmp[hlen] = '\0';
  errno = 0;
  char *end = NULL;
  double v = strtod(tmp, &end);
  if (end != tmp + hlen || !isfinite(v) || (errno == ERANGE && v != 0.0 && fabs(v) > 1.0))
    return bs_err_fmt(err, "hexadecimal value too large to represent as a float");
  if (v == 0.0) return bs_buf_adds(out, "0.0f") || bs_err_oom(err);

  char sci[64];
  bool found = false;
  for (int prec = 1; prec <= 17 && !found; prec++) {
    snprintf(sci, sizeof sci, "%.*e", prec - 1, v);
    if (strtod(sci, NULL) == v) {
      found = true;
      break;
    }
    // At exact powers of two the upper IEEE-754 rounding half-interval is
    // twice as wide as the lower, so ties-to-even can step below the interval
    // while bumping the final digit by +1 still round-trips at this precision.
    char *ep = strchr(sci, 'e');
    if (ep && ep > sci && ep[-1] >= '0' && ep[-1] < '9') {
      ep[-1]++;
      if (strtod(sci, NULL) == v) found = true;
    }
  }
  if (!found) snprintf(sci, sizeof sci, "%.16e", v);

  // Parse mantissa digits (without '.') and base-10 exponent from sci.
  char digits[32];
  size_t nd = 0;
  char *ep = strchr(sci, 'e');
  if (!ep) return bs_err_fmt(err, "invalid hex float literal");
  for (const char *p = sci; p < ep && nd + 1 < sizeof digits; p++) {
    if (bs_is_digit(*p)) digits[nd++] = *p;
  }
  while (nd > 1 && digits[nd - 1] == '0') nd--;
  digits[nd] = '\0';
  int exp10 = (int)strtol(ep + 1, NULL, 10);

  if (exp10 >= -4 && exp10 < 16) {
    if (exp10 < 0) {
      bs_buf_adds(out, "0.");
      for (int z = 0; z < -exp10 - 1; z++)
        bs_buf_push(out, '0');
      bs_buf_add(out, digits, nd);
    } else {
      size_t int_digits = (size_t)exp10 + 1;
      if (int_digits >= nd) {
        bs_buf_add(out, digits, nd);
        for (size_t z = nd; z < int_digits; z++)
          bs_buf_push(out, '0');
        bs_buf_adds(out, ".0");
      } else {
        bs_buf_add(out, digits, int_digits);
        bs_buf_push(out, '.');
        bs_buf_add(out, digits + int_digits, nd - int_digits);
      }
    }
  } else {
    bs_buf_push(out, digits[0]);
    if (nd > 1) {
      bs_buf_push(out, '.');
      bs_buf_add(out, digits + 1, nd - 1);
    }
    bs_buf_addf(out, "e%+03d", exp10);
  }
  bs_buf_push(out, 'f');
  return !out->oom || bs_err_oom(err);
}
