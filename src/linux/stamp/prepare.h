// Portable stamp preprocessor, loop-bound guard, and kernel extractor.
// Part of the pure-C23 MSL-subset -> HLSL lowerer (no external interpreter).
#pragma once
#include "strbuf.h"

typedef struct {
  char *name;
  char *args;
  size_t args_len;
  char *body;
  size_t body_len;
} BsKernel;

typedef struct {
  BsKernel *items;
  size_t len;
  size_t cap;
} BsKernels;

static inline void bs_kernels_free(BsKernels *ks) {
  for (size_t i = 0; i < ks->len; i++) {
    free(ks->items[i].name);
    free(ks->items[i].args);
    free(ks->items[i].body);
  }
  free(ks->items);
  ks->items = NULL;
  ks->len = 0;
  ks->cap = 0;
}

static inline const BsKernel *bs_kernels_find(const BsKernels *ks, const char *name, size_t n) {
  for (size_t i = 0; i < ks->len; i++) {
    if (strlen(ks->items[i].name) == n && !memcmp(ks->items[i].name, name, n))
      return &ks->items[i];
  }
  return NULL;
}

static inline bool bs_kernels_add(BsKernels *ks, const char *name, size_t nn,
                                  const char *args, size_t na, const char *body, size_t nb) {
  if (ks->len == ks->cap) {
    size_t cap = ks->cap ? ks->cap * 2 : 8;
    if (cap < ks->cap || cap > SIZE_MAX / sizeof *ks->items) return false;
    BsKernel *p = realloc(ks->items, cap * sizeof *ks->items);
    if (!p) return false;
    ks->items = p;
    ks->cap = cap;
  }
  BsKernel k = {bs_strndup(name, nn), bs_strndup(args, na), na, bs_strndup(body, nb), nb};
  if (!k.name || !k.args || !k.body) {
    free(k.name);
    free(k.args);
    free(k.body);
    return false;
  }
  ks->items[ks->len++] = k;
  return true;
}

// Replace //[^\n]* and /*.*?*/ (dotall) with a single space.
static inline bool bs_strip_comments(const char *s, size_t n, BsBuf *out, BsErr *err) {
  for (size_t i = 0; i < n;) {
    if (s[i] == '/' && i + 1 < n && s[i + 1] == '/') {
      i += 2;
      while (i < n && s[i] != '\n') i++;
      bs_buf_push(out, ' ');
    } else if (s[i] == '/' && i + 1 < n && s[i + 1] == '*') {
      size_t j = i + 2;
      while (j + 1 < n && !(s[j] == '*' && s[j + 1] == '/')) j++;
      if (j + 1 < n) {
        bs_buf_push(out, ' ');
        i = j + 2;
      } else {
        bs_buf_push(out, s[i++]);
      }
    } else {
      bs_buf_push(out, s[i++]);
    }
  }
  return !out->oom || bs_err_oom(err);
}

static inline bool bs_is_forbidden_word(const char *w, size_t n) {
  if (n >= 3 && !memcmp(w, "abi", 3)) return true;
  if (n >= 3 && !memcmp(w, "RW", 2)) return true;
  if (n >= 6 && !memcmp(w + n - 6, "Buffer", 6)) return true;
  if (n >= 4 && !memcmp(w, "SV_", 3)) return true;
  if (n >= 12 && !memcmp(w, "Interlocked", 11)) return true;
  static const char *const bad[] = {
      "register", "namespace", "cbuffer", "tbuffer", "groupshared", "shared",
      "globallycoherent", "vk", "numthreads", "while", "do", "goto", "asm",
  };
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
    if (bs_eq(w, n, bad[i])) return true;
  }
  return false;
}

static inline bool bs_check_allowed_source(const char *s, size_t n) {
  for (size_t i = 0; i < n;) {
    unsigned char c = (unsigned char)s[i];
    if (c >= 0x80 || c == '\\' || c == '"' || c == '\'' || c == '`') return false;
    if (bs_is_word(s[i])) {
      size_t j = bs_skip_word(s, n, i);
      if (bs_is_forbidden_word(s + i, j - i)) return false;
      i = j;
    } else {
      i++;
    }
  }
  return true;
}

static inline bool bs_match_preamble(const char *s, size_t n, size_t *end_out) {
  size_t i = bs_skip_ws(s, n, 0);
  if (!bs_starts(s, n, i, "#include <metal_stdlib>")) return false;
  i += 23;
  size_t ws = bs_skip_ws(s, n, i);
  if (ws == i) return false;
  i = ws;
  if (!bs_starts(s, n, i, "using namespace metal;")) return false;
  i = bs_skip_ws(s, n, i + 22);
  if (!bs_starts(s, n, i, "struct BmCustomUni")) return false;
  i = bs_skip_ws(s, n, i + 18);
  if (i >= n || s[i] != '{') return false;
  i++;
  while (i < n && s[i] != '}') i++;
  if (i + 1 >= n || s[i] != '}' || s[i + 1] != ';') return false;
  *end_out = i + 2;
  return true;
}

static inline bool bs_is_line_break(char c) {
  return c == '\n' || c == '\r' || c == '\v' || c == '\f' ||
         c == '\x1c' || c == '\x1d' || c == '\x1e';
}

// Match \s*#define\s+(BM_\w+)\s+<numeric-literal>\s* where <numeric-literal>
// is an integer ([0-9]{1,10}[uU]?) or decimal/scientific float (optional [fF]).
static inline bool bs_parse_define(const char *s, size_t n,
                                   size_t *k0, size_t *k1, size_t *v0, size_t *v1) {
  size_t i = bs_skip_ws(s, n, 0);
  if (!bs_starts(s, n, i, "#define")) return false;
  size_t j = bs_skip_ws(s, n, i + 7);
  if (j == i + 7 || !bs_starts(s, n, j, "BM_")) return false;
  size_t ke = bs_skip_word(s, n, j + 3);
  if (ke == j + 3) return false;
  size_t vs = bs_skip_ws(s, n, ke);
  if (vs == ke) return false;
  size_t ve = vs;
  while (ve < n && bs_is_digit(s[ve])) ve++;
  size_t int_digits = ve - vs;
  bool has_dot = false, has_exp = false;
  size_t frac_digits = 0;
  if (ve < n && s[ve] == '.') {
    has_dot = true;
    ve++;
    size_t fs = ve;
    while (ve < n && bs_is_digit(s[ve])) ve++;
    frac_digits = ve - fs;
  }
  if (int_digits == 0 && frac_digits == 0) return false;
  if (ve < n && (s[ve] == 'e' || s[ve] == 'E')) {
    has_exp = true;
    ve++;
    if (ve < n && (s[ve] == '+' || s[ve] == '-')) ve++;
    size_t es = ve;
    while (ve < n && bs_is_digit(s[ve])) ve++;
    if (ve == es) return false;
  }
  if (has_dot || has_exp) {
    if (ve < n && (s[ve] == 'f' || s[ve] == 'F')) ve++;
    if (ve - vs > 32) return false;
  } else {
    if (int_digits > 10) return false;
    if (ve < n && (s[ve] == 'u' || s[ve] == 'U')) ve++;
  }
  if (bs_skip_ws(s, n, ve) != n) return false;
  *k0 = j;
  *k1 = ke;
  *v0 = vs;
  *v1 = ve;
  return true;
}

// Match \s*#if(n?)def\s+(BM_\w+)\s*
static inline bool bs_parse_ifdef(const char *s, size_t n, bool *neg, size_t *k0, size_t *k1) {
  size_t i = bs_skip_ws(s, n, 0);
  size_t after = 0;
  if (bs_starts(s, n, i, "#ifdef")) { *neg = false; after = i + 6; }
  else if (bs_starts(s, n, i, "#ifndef")) { *neg = true; after = i + 7; }
  else return false;
  size_t j = bs_skip_ws(s, n, after);
  if (j == after || !bs_starts(s, n, j, "BM_")) return false;
  size_t ke = bs_skip_word(s, n, j + 3);
  if (ke == j + 3 || bs_skip_ws(s, n, ke) != n) return false;
  *k0 = j; *k1 = ke;
  return true;
}

static inline bool bs_valid_typedef_rhs(const char *s, size_t n) {
  if (!n) return false;
  if (bs_skip_word(s, n, 0) == n) return true;
  size_t p = 0;
  if (bs_starts(s, n, 0, "texture2d_array<")) p = 16;
  else if (bs_starts(s, n, 0, "texture2d<")) p = 10;
  else if (bs_starts(s, n, 0, "texture3d<")) p = 10;
  else return false;
  if (n <= p + 1 || s[n - 1] != '>') return false;
  for (size_t i = p; i < n - 1; i++) {
    if (s[i] == '<' || s[i] == '>') return false;
  }
  return true;
}

static inline bool bs_preprocess(const char *s, size_t n, BsBuf *body, BsMap *names, BsErr *err) {
  BsBuf stack = {0};
  if (!bs_buf_push(&stack, 1)) return bs_err_oom(err);
  bool first_line = true;
  for (size_t i = 0; i < n;) {
    size_t ls = i;
    while (i < n && !bs_is_line_break(s[i])) i++;
    size_t le = i;
    if (i < n) {
      if (s[i] == '\r' && i + 1 < n && s[i + 1] == '\n') i += 2;
      else i++;
    }
    const char *line = s + ls;
    size_t ln = le - ls;
    bool active = stack.data[stack.len - 1] != 0;
    if (!memchr(line, '#', ln)) {
      if (active) {
        if (!first_line) bs_buf_push(body, '\n');
        first_line = false;
        bs_buf_add(body, line, ln);
      }
      continue;
    }
    size_t k0, k1, v0, v1;
    bool neg = false;
    size_t t0 = 0, t1 = ln;
    bs_trim(line, &t0, &t1);
    if (bs_parse_define(line, ln, &k0, &k1, &v0, &v1)) {
      if (active && !bs_map_set(names, line + k0, k1 - k0, line + v0, v1 - v0)) {
        bs_buf_free(&stack);
        return bs_err_oom(err);
      }
    } else if (bs_parse_ifdef(line, ln, &neg, &k0, &k1)) {
      bool present = bs_map_get(names, line + k0, k1 - k0) != NULL;
      bool next = active && (present != neg);
      if (!bs_buf_push(&stack, next ? 1 : 0)) {
        bs_buf_free(&stack);
        return bs_err_oom(err);
      }
    } else if (stack.len > 1 && bs_eq(line + t0, t1 - t0, "#else")) {
      bool parent = stack.data[stack.len - 2] != 0;
      stack.data[stack.len - 1] = (parent && !active) ? 1 : 0;
    } else if (stack.len > 1 && bs_eq(line + t0, t1 - t0, "#endif")) {
      stack.len--;
    } else {
      bs_buf_free(&stack);
      return bs_err_fmt(err, "unsupported preprocessor directive");
    }
  }
  bool balanced = stack.len == 1;
  bs_buf_free(&stack);
  if (!balanced) return bs_err_fmt(err, "unbalanced stamp conditions");
  return !body->oom || bs_err_oom(err);
}

static inline bool bs_strip_typedefs(const char *s, size_t n, BsMap *names,
                                     BsBuf *out, BsErr *err) {
  for (size_t i = 0; i < n;) {
    if (bs_match_kw(s, n, i, "typedef")) {
      size_t p = bs_skip_ws(s, n, i + 7);
      if (p > i + 7) {
        size_t semi = p;
        while (semi < n && s[semi] != ';' && s[semi] != '{' && s[semi] != '}') semi++;
        if (semi < n && s[semi] == ';' && semi > p) {
          // Check if `s[p..semi]` matches `([^;{}]+?)\s+(\w+)\s*`.
          size_t e = semi;
          while (e > p && bs_is_space(s[e - 1])) e--;
          size_t ns = e;
          while (ns > p && bs_is_word(s[ns - 1])) ns--;
          size_t te = ns;
          while (te > p && bs_is_space(s[te - 1])) te--;
          if (ns < e && te < ns && te > p) {
            if (!bs_valid_typedef_rhs(s + p, te - p) || bs_map_get(names, s + ns, e - ns))
              return bs_err_fmt(err, "unsupported type alias");
            if (!bs_map_set(names, s + ns, e - ns, s + p, te - p))
              return bs_err_oom(err);
          }
          i = semi + 1;
          continue;
        }
      }
    }
    bs_buf_push(out, s[i++]);
  }
  return !out->oom || bs_err_oom(err);
}

// Check header[1] against `[<>]=?\s*(?:[1-9]\d{5,}|[7-9]\d{4})\b`.
static inline bool bs_loop_exceeds_budget(const char *s, size_t n) {
  for (size_t i = 0; i < n; i++) {
    if (s[i] != '<' && s[i] != '>') continue;
    size_t p = i + 1;
    if (p < n && s[p] == '=') p++;
    p = bs_skip_ws(s, n, p);
    size_t d = p;
    while (d < n && bs_is_digit(s[d])) d++;
    size_t len = d - p;
    if (len >= 5 && bs_word_end(s, n, d)) {
      if (len >= 6 && s[p] >= '1' && s[p] <= '9') return true;
      if (len == 5 && s[p] >= '7' && s[p] <= '9') return true;
    }
  }
  return false;
}

// Counting loops only; inject an independent 65536-iteration trip counter.
static inline bool bs_stamp_loops(const char *s, size_t n, BsBuf *out, BsErr *err) {
  size_t i = 0, copied = 0, loop_idx = 0;
  while (i < n) {
    if (!bs_match_kw(s, n, i, "for")) { i++; continue; }
    size_t lp = bs_skip_ws(s, n, i + 3);
    if (lp >= n || s[lp] != '(') { i += 3; continue; }
    size_t stop = 0;
    if (!bs_close_delim(s, n, lp, '(', ')', &stop, err)) return false;

    const char *h = s + lp + 1;
    size_t hn = stop - (lp + 1);
    size_t semi[2], nsemi = 0;
    for (size_t k = 0; k < hn; k++) {
      if (h[k] == ';') {
        if (nsemi < 2) semi[nsemi] = k;
        nsemi++;
      }
    }
    if (nsemi != 2) return bs_err_fmt(err, "expected a bounded counting loop");
    const char *h0 = h, *h1 = h + semi[0] + 1, *h2 = h + semi[1] + 1;
    size_t n0 = semi[0], n1 = semi[1] - semi[0] - 1, n2 = hn - semi[1] - 1;

    // header[0]: \s*(u?int)\s+(\w+)\s*=\s*(.+)
    size_t p = bs_skip_ws(h0, n0, 0);
    if (bs_match_kw(h0, n0, p, "uint")) p += 4;
    else if (bs_match_kw(h0, n0, p, "int")) p += 3;
    else return bs_err_fmt(err, "loops require integer induction variables");
    size_t vs = bs_skip_ws(h0, n0, p);
    size_t ve = bs_skip_word(h0, n0, vs);
    if (vs == p || ve == vs) return bs_err_fmt(err, "loops require integer induction variables");
    size_t eq = bs_skip_ws(h0, n0, ve);
    if (eq >= n0 || h0[eq] != '=') return bs_err_fmt(err, "loops require integer induction variables");
    size_t rhs = bs_skip_ws(h0, n0, eq + 1);
    if (rhs >= n0) return bs_err_fmt(err, "loops require integer induction variables");

    const char *var = h0 + vs;
    size_t vlen = ve - vs;

    // inc = header[2].strip().replace(' ', '')
    size_t i0 = 0, i1 = n2;
    bs_trim(h2, &i0, &i1);
    BsBuf inc = {0};
    for (size_t k = i0; k < i1; k++) {
      if (h2[k] != ' ') bs_buf_push(&inc, h2[k]);
    }
    if (inc.oom) { bs_buf_free(&inc); return bs_err_oom(err); }
    const char *is = bs_buf_cstr(&inc);
    bool is_plus = strstr(is, "++") != NULL;
    const char *step = is_plus ? "++" : "--";
    bool inc_ok = inc.len == vlen + 2 &&
                  ((!memcmp(is, var, vlen) && !memcmp(is + vlen, step, 2)) ||
                   (!memcmp(is, step, 2) && !memcmp(is + 2, var, vlen)));
    bs_buf_free(&inc);

    size_t c0 = bs_skip_ws(h1, n1, 0);
    bool cond_ok = false;
    if (n1 - c0 >= vlen && !memcmp(h1 + c0, var, vlen)) {
      size_t c1 = bs_skip_ws(h1, n1, c0 + vlen);
      cond_ok = c1 < n1 && h1[c1] == (is_plus ? '<' : '>');
    }
    if (!inc_ok || !cond_ok)
      return bs_err_fmt(err, "expected a monotone loop bound and ++ or --");
    if (bs_loop_exceeds_budget(h1, n1))
      return bs_err_fmt(err, "loop exceeds stamp budget");

    bs_buf_add(out, s + copied, i - copied);
    bs_buf_addf(out, "for(%.*s, abiTrip%zu=0;abiTrip%zu<65536 && (%.*s);%.*s,++abiTrip%zu)",
                (int)n0, h0, loop_idx, loop_idx, (int)n1, h1, (int)n2, h2, loop_idx);
    loop_idx++;
    copied = stop + 1;
    i = stop + 1;
  }
  bs_buf_add(out, s + copied, n - copied);
  return !out->oom || bs_err_oom(err);
}

static inline bool bs_stamp_prepare(const char *text, size_t len, BsBuf *out, BsErr *err) {
  BsBuf stripped = {0}, body = {0}, notd = {0}, expanded = {0};
  BsMap names = {0};
  bool ok = false;
  if (!bs_strip_comments(text, len, &stripped, err)) goto done;
  size_t pre_end = 0;
  if (!bs_match_preamble(bs_buf_cstr(&stripped), stripped.len, &pre_end)) {
    bs_err_fmt(err, "expected BmCustomUni preamble");
    goto done;
  }
  const char *rest = bs_buf_cstr(&stripped) + pre_end;
  size_t rest_len = stripped.len - pre_end;
  if (!bs_check_allowed_source(rest, rest_len)) {
    bs_err_fmt(err, "unsupported stamp declaration, resource or loop");
    goto done;
  }
  if (!bs_preprocess(rest, rest_len, &body, &names, err)) goto done;
  if (!bs_strip_typedefs(bs_buf_cstr(&body), body.len, &names, &notd, err)) goto done;

  const char *ns = bs_buf_cstr(&notd);
  for (size_t i = 0; i < notd.len;) {
    if (bs_is_word(ns[i])) {
      size_t j = bs_skip_word(ns, notd.len, i);
      const BsMapEntry *e = bs_map_get(&names, ns + i, j - i);
      if (e) bs_buf_add(&expanded, e->val, e->vlen);
      else bs_buf_add(&expanded, ns + i, j - i);
      i = j;
    } else {
      bs_buf_push(&expanded, ns[i++]);
    }
    if (expanded.len >= (1u << 20)) {
      bs_err_fmt(err, "expanded source too large");
      goto done;
    }
  }
  if (expanded.oom) { bs_err_oom(err); goto done; }
  if (expanded.len >= (1u << 20)) {
    bs_err_fmt(err, "expanded source too large");
    goto done;
  }
  ok = bs_stamp_loops(bs_buf_cstr(&expanded), expanded.len, out, err);
done:
  bs_buf_free(&stripped);
  bs_buf_free(&body);
  bs_buf_free(&notd);
  bs_buf_free(&expanded);
  bs_map_free(&names);
  return ok;
}

static inline bool bs_stamp_kernels(const char *s, size_t n, BsBuf *funcs,
                                    BsKernels *bodies, BsErr *err) {
  size_t copied = 0, i = 0;
  bool any = false;
  while (i < n) {
    if (!bs_match_kw(s, n, i, "kernel")) { i++; continue; }
    size_t p = bs_skip_ws(s, n, i + 6);
    if (p == i + 6 || !bs_match_kw(s, n, p, "void")) { i += 6; continue; }
    size_t ns = bs_skip_ws(s, n, p + 4);
    size_t ne = bs_skip_word(s, n, ns);
    if (ns == p + 4 || ne == ns) { i = p + 4; continue; }
    size_t lp = bs_skip_ws(s, n, ne);
    if (lp >= n || s[lp] != '(') { i = ne; continue; }

    if (any) bs_buf_push(funcs, '\n');
    any = true;
    bs_buf_add(funcs, s + copied, i - copied);

    size_t end = 0;
    if (!bs_close_delim(s, n, lp, '(', ')', &end, err)) return false;
    size_t start = end;
    while (start < n && s[start] != '{') start++;
    bool ws_only = start < n && bs_skip_ws(s, start, end + 1) == start;
    if (bs_kernels_find(bodies, s + ns, ne - ns) || start == 0 || start >= n || !ws_only)
      return bs_err_fmt(err, "bad kernel declaration: %.*s", (int)(ne - ns), s + ns);
    size_t rb = 0;
    if (!bs_close_delim(s, n, start, '{', '}', &rb, err)) return false;
    if (!bs_kernels_add(bodies, s + ns, ne - ns, s + lp + 1, end - (lp + 1),
                        s + start + 1, rb - (start + 1)))
      return bs_err_oom(err);
    copied = rb + 1;
    i = rb + 1;
  }
  if (any) bs_buf_push(funcs, '\n');
  bs_buf_add(funcs, s + copied, n - copied);
  return !funcs->oom || bs_err_oom(err);
}
