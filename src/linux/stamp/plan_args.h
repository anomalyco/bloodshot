// Argument-parsing and identifier-rewriting helpers for portable stamp stages.
// Pure ISO C23; included by plan.h.
#pragma once
#include "lower.h"

static inline bool bs_replace_word(BsBuf *body, const char *word, const char *rep, BsErr *err) {
  size_t wl = strlen(word);
  BsBuf out = {0};
  const char *s = bs_buf_cstr(body);
  for (size_t i = 0; i < body->len;) {
    if (bs_is_word(s[i])) {
      size_t we = bs_skip_word(s, body->len, i);
      if (we - i == wl && !memcmp(s + i, word, wl)) bs_buf_adds(&out, rep);
      else bs_buf_add(&out, s + i, we - i);
      i = we;
    } else {
      bs_buf_push(&out, s[i++]);
    }
  }
  if (out.oom) { bs_buf_free(&out); return bs_err_oom(err); }
  bs_buf_free(body);
  *body = out;
  return true;
}

static inline bool bs_parse_arg(const char *raw, size_t rn, BsBuf *norm,
                                BsBuf *ty, BsBuf *name, BsBuf *slot, BsErr *err) {
  size_t lo = 0, hi = rn;
  bs_trim(raw, &lo, &hi);
  bool in_ws = false;
  for (size_t i = lo; i < hi; i++) {
    if (bs_is_space(raw[i])) {
      if (!in_ws) { bs_buf_push(norm, ' '); in_ws = true; }
    } else {
      bs_buf_push(norm, raw[i]);
      in_ws = false;
    }
  }
  if (norm->oom) return bs_err_oom(err);
  const char *s = bs_buf_cstr(norm);
  size_t n = norm->len;
  // Match `(.+?)(\w+)\s*\[\[\s*(.*?)\s*\]\]`.
  if (n >= 6 && s[n - 2] == ']' && s[n - 1] == ']') {
    for (size_t lb = 2; lb + 2 <= n - 2; lb++) {
      if (s[lb] != '[' || s[lb + 1] != '[') continue;
      size_t ne = lb;
      while (ne > 0 && bs_is_space(s[ne - 1])) ne--;
      size_t ns = ne;
      while (ns > 1 && bs_is_word(s[ns - 1])) ns--;
      if (ns == 0 || ns == ne) continue;
      for (size_t k = 0; k < ns; k++) {
        if (s[k] != ' ') bs_buf_push(ty, s[k]);
      }
      bs_buf_add(name, s + ns, ne - ns);
      for (size_t k = lb + 2; k < n - 2; k++) {
        if (s[k] != ' ') bs_buf_push(slot, s[k]);
      }
      if (ty->oom || name->oom || slot->oom) return bs_err_oom(err);
      return true;
    }
  }
  return bs_err_fmt(err, "unsupported stamp argument: %s", s);
}

static inline bool bs_parse_slot(const char *s, size_t n, bool *is_tex, unsigned *idx) {
  if (n == 10 && !memcmp(s, "texture(", 8) && bs_is_digit(s[8]) && s[9] == ')') {
    *is_tex = true;
    *idx = (unsigned)(s[8] - '0');
    return true;
  }
  if (n == 9 && !memcmp(s, "buffer(", 7) && bs_is_digit(s[7]) && s[8] == ')') {
    *is_tex = false;
    *idx = (unsigned)(s[7] - '0');
    return true;
  }
  return false;
}

static inline bool bs_parse_tex3d(const char *ty, bool *is_write) {
  *is_write = false;
  if (!strcmp(ty, "texture3d<half>") ||
      !strcmp(ty, "texture3d<half,access::read>") ||
      !strcmp(ty, "texture3d<half,access::sample>")) return true;
  if (!strcmp(ty, "texture3d<half,access::write>")) { *is_write = true; return true; }
  return false;
}

static inline bool bs_parse_tex2d(const char *ty, bool *is_array, bool *is_write) {
  *is_array = false;
  *is_write = false;
  const char *p = ty;
  if (!strncmp(p, "texture2d_array<", 16)) { *is_array = true; p += 16; }
  else if (!strncmp(p, "texture2d<", 10)) { p += 10; }
  else return false;
  if (!strncmp(p, "half", 4)) p += 4;
  else if (!strncmp(p, "float", 5)) p += 5;
  else return false;
  if (!strcmp(p, ">") || !strcmp(p, ",access::read>") || !strcmp(p, ",access::sample>"))
    return true;
  if (!strcmp(p, ",access::write>") || !strcmp(p, ",access::read_write>")) {
    *is_write = true;
    return true;
  }
  return false;
}

static inline bool bs_is_const_dev(const char *ty, const char *elem) {
  size_t el = strlen(elem);
  if (strncmp(ty, "deviceconst", 11) != 0 && strncmp(ty, "constdevice", 11) != 0) return false;
  return !strncmp(ty + 11, elem, el) && ty[11 + el] == '*' && ty[12 + el] == '\0';
}
