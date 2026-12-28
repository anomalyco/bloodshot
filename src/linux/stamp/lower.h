// Portable stamp language lowerer (MSL subset -> HLSL for glslc).
// Matches the project's value math and resource ABI, not arbitrary MSL.
// glslc's HLSL front end provides vector splats/comparisons, struct
// initializers, default arguments, thread references and overloaded math.
#pragma once
#include "prepare.h"

static inline bool bs_emit_sampler(const char *name, size_t nn, const char *args, size_t na,
                                   BsBuf *out, BsErr *err) {
  static const struct { const char *k; unsigned v; } table[] = {
      {"coord::normalized", 0}, {"filter::linear", 0}, {"mip_filter::nearest", 0},
      {"s_address::clamp_to_edge", 0}, {"t_address::clamp_to_edge", 0},
      {"address::clamp_to_edge", 0}, {"s_address::repeat", 1}, {"t_address::repeat", 2},
      {"address::repeat", 3}, {"coord::pixel", 4}, {"filter::nearest", 8},
      {"mip_filter::linear", 16}, {"address::clamp_to_zero", 32},
  };
  unsigned flags = 0;
  size_t i = 0;
  for (;;) {
    size_t c = i;
    while (c < na && args[c] != ',') c++;
    size_t lo = i, hi = c;
    bs_trim(args, &lo, &hi);
    bool found = false;
    for (size_t t = 0; t < sizeof table / sizeof table[0]; t++) {
      if (bs_eq(args + lo, hi - lo, table[t].k)) {
        flags |= table[t].v;
        found = true;
        break;
      }
    }
    if (!found) return bs_err_fmt(err, "unsupported sampler %.*s", (int)(hi - lo), args + lo);
    if (c >= na) break;
    i = c + 1;
  }
  return bs_buf_addf(out, "static const uint %.*s=%uu;", (int)nn, name, flags) || bs_err_oom(err);
}

// Lower inner indices before outer indices using balanced brackets so
// bracketed replacements (abiSource[...]) never stall outer subscripts.
static inline bool bs_subscripts(const char *s, size_t n, const BsMap *kinds,
                                 int depth, BsBuf *out, BsErr *err) {
  if (depth > 64) return bs_err_fmt(err, "excessive nested indices");
  size_t i = 0;
  while (i < n) {
    if (!bs_is_word(s[i])) { bs_buf_push(out, s[i++]); continue; }
    size_t ws = i;
    size_t we = bs_skip_word(s, n, i);
    size_t lb = bs_skip_ws(s, n, we);
    const BsMapEntry *ke = (lb < n && s[lb] == '[' && (ws == 0 || s[ws - 1] != '.'))
                               ? bs_map_get(kinds, s + ws, we - ws)
                               : NULL;
    if (!ke) {
      bs_buf_add(out, s + ws, we - ws);
      i = we;
      continue;
    }
    size_t rb = 0;
    if (!bs_close_delim(s, n, lb, '[', ']', &rb, err)) return false;
    const char *raw = s + lb + 1;
    size_t rlen = rb - (lb + 1);
    if (memchr(raw, ';', rlen)) return bs_err_fmt(err, "invalid nested subscript");
    BsBuf arg = {0};
    if (!bs_subscripts(raw, rlen, kinds, depth + 1, &arg, err)) {
      bs_buf_free(&arg);
      return false;
    }
    const char *as = bs_buf_cstr(&arg);
    if (!strcmp(ke->val, "float")) {
      bs_buf_addf(out, "abiAt(%.*s+uint(%.*s))", (int)(we - ws), s + ws, (int)arg.len, as);
    } else if (!strcmp(ke->val, "half4") || !strcmp(ke->val, "uchar4")) {
      bs_buf_addf(out, "abiRGBA(abiSource[%.*s+uint(%.*s)])",
                  (int)(we - ws), s + ws, (int)arg.len, as);
    } else if (!strcmp(ke->val, "uint")) {
      bs_buf_addf(out, "abiSource[%.*s+uint(%.*s)]", (int)(we - ws), s + ws, (int)arg.len, as);
    } else {
      bs_buf_addf(out, "abiRGBA(abiPixels[uint(%.*s)])", (int)arg.len, as);
    }
    bs_buf_free(&arg);
    i = rb + 1;
  }
  return !out->oom || bs_err_oom(err);
}

static inline const char *bs_map_type_word(const char *w, size_t n) {
  static const struct { const char *k, *v; } map[] = {
      {"mix", "lerp"}, {"fract", "frac"}, {"select", "abiChoose"}, {"rsqrt", "rsqrt"},
      {"as_type", "abiCast"}, {"constant", "static const"}, {"constexpr", "static const"},
      {"half", "float"}, {"half2", "float2"}, {"half3", "float3"}, {"half4", "float4"},
      {"uchar", "uint"}, {"uchar2", "uint2"}, {"uchar3", "uint3"}, {"uchar4", "uint4"},
      {"out", "user_out"}, {"in", "user_in"}, {"point", "user_point"}, {"line", "user_line"},
      {"triangle", "user_triangle"}, {"matrix", "user_matrix"}, {"linear", "user_linear"},
      {"pass", "user_pass"}, {"compile", "user_compile"}, {"sample", "user_sample"},
      {"technique", "user_technique"}, {"filter", "user_filter"}, {"texture", "user_texture"},
      {"vector", "user_vector"}, {"uniform", "user_uniform"}, {"namespace", "user_namespace"},
  };
  for (size_t i = 0; i < sizeof map / sizeof map[0]; i++) {
    if (bs_eq(w, n, map[i].k)) return map[i].v;
  }
  return NULL;
}

// Pass 1: samplers, texture types, constant/thread refs, as_type, level(),
// texture methods (get_*, read/sample/write), return T{...};, atomics, spans.
static inline bool bs_lower_syntax(const char *s, size_t n, BsBuf *out, BsErr *err) {
  for (size_t i = 0; i < n;) {
    if (!bs_is_word(s[i])) { bs_buf_push(out, s[i++]); continue; }
    size_t we = bs_skip_word(s, n, i);
    size_t wl = we - i;

    // \bconstexpr\s+sampler\s+(\w+)\s*\(([^;]+)\)\s*;
    if (bs_eq(s + i, wl, "constexpr")) {
      size_t p = bs_skip_ws(s, n, we);
      if (p > we && bs_match_kw(s, n, p, "sampler")) {
        size_t ns = bs_skip_ws(s, n, p + 7);
        size_t ne = bs_skip_word(s, n, ns);
        size_t lp = bs_skip_ws(s, n, ne);
        if (ns > p + 7 && ne > ns && lp < n && s[lp] == '(') {
          size_t semi = lp + 1;
          while (semi < n && s[semi] != ';') semi++;
          if (semi < n) {
            size_t rp = semi;
            while (rp > lp + 1 && bs_is_space(s[rp - 1])) rp--;
            if (rp > lp + 2 && s[rp - 1] == ')') {
              if (!bs_emit_sampler(s + ns, ne - ns, s + lp + 1, rp - 1 - (lp + 1), out, err))
                return false;
              i = semi + 1;
              continue;
            }
          }
        }
      }
    }
    // \b(?:texture2d(?:_array)?|texture3d)\s*<[^>]+>
    if (bs_eq(s + i, wl, "texture2d") || bs_eq(s + i, wl, "texture2d_array") ||
        bs_eq(s + i, wl, "texture3d")) {
      size_t lt = bs_skip_ws(s, n, we);
      if (lt < n && s[lt] == '<') {
        size_t gt = lt + 1;
        while (gt < n && s[gt] != '>') gt++;
        if (gt < n && gt > lt + 1) {
          bs_buf_adds(out, "uint");
          i = gt + 1;
          continue;
        }
      }
    }
    // \bconstant\s+BmCustomUni\s*&\s*
    if (bs_eq(s + i, wl, "constant")) {
      size_t p = bs_skip_ws(s, n, we);
      if (p > we && bs_match_kw(s, n, p, "BmCustomUni")) {
        size_t amp = bs_skip_ws(s, n, p + 11);
        if (amp < n && s[amp] == '&') {
          bs_buf_adds(out, "BmCustomUni ");
          i = bs_skip_ws(s, n, amp + 1);
          continue;
        }
      }
    }
    // \bthread\s+(\w+)\s*&\s*
    if (bs_eq(s + i, wl, "thread")) {
      size_t ts = bs_skip_ws(s, n, we);
      size_t te = bs_skip_word(s, n, ts);
      size_t amp = bs_skip_ws(s, n, te);
      if (ts > we && te > ts && amp < n && s[amp] == '&') {
        bs_buf_addf(out, "inout %.*s ", (int)(te - ts), s + ts);
        i = bs_skip_ws(s, n, amp + 1);
        continue;
      }
    }
    // \bas_type\s*<\s*(uint|int|float)[234]?\s*>\s*\(
    if (bs_eq(s + i, wl, "as_type")) {
      size_t lt = bs_skip_ws(s, n, we);
      if (lt < n && s[lt] == '<') {
        size_t ts = bs_skip_ws(s, n, lt + 1);
        const char *base = NULL;
        size_t bl = 0;
        if (bs_starts(s, n, ts, "uint")) { base = "uint"; bl = 4; }
        else if (bs_starts(s, n, ts, "int")) { base = "int"; bl = 3; }
        else if (bs_starts(s, n, ts, "float")) { base = "float"; bl = 5; }
        if (base) {
          size_t p = ts + bl;
          if (p < n && (s[p] == '2' || s[p] == '3' || s[p] == '4')) p++;
          size_t gt = bs_skip_ws(s, n, p);
          if (gt < n && s[gt] == '>') {
            size_t lp = bs_skip_ws(s, n, gt + 1);
            if (lp < n && s[lp] == '(') {
              bs_buf_addf(out, "as%s(", base);
              i = lp + 1;
              continue;
            }
          }
        }
      }
    }
    // \b(?:metal::)?level\s*\(
    if (bs_eq(s + i, wl, "metal") && bs_starts(s, n, we, "::level")) {
      size_t lp = bs_skip_ws(s, n, we + 7);
      if (lp < n && s[lp] == '(') {
        bs_buf_push(out, '(');
        i = lp + 1;
        continue;
      }
    }
    if (bs_eq(s + i, wl, "level")) {
      size_t lp = bs_skip_ws(s, n, we);
      if (lp < n && s[lp] == '(') {
        bs_buf_push(out, '(');
        i = lp + 1;
        continue;
      }
    }
    // \b(\w+)\.(get_width|get_height|get_depth|get_array_size|get_num_mip_levels|read|sample|write)
    if (we < n && s[we] == '.') {
      size_t ms = we + 1;
      size_t me = bs_skip_word(s, n, ms);
      size_t ml = me - ms;
      if ((bs_eq(s + ms, ml, "get_width") || bs_eq(s + ms, ml, "get_height") ||
           bs_eq(s + ms, ml, "get_depth")) && me < n && s[me] == '(') {
        size_t a0 = bs_skip_ws(s, n, me + 1);
        size_t a1 = a0;
        while (a1 < n && s[a1] != '(' && s[a1] != ')') a1++;
        if (a1 < n && s[a1] == ')') {
          const char *arg = a1 > a0 ? s + a0 : "0";
          size_t al = a1 > a0 ? a1 - a0 : 1;
          if (bs_eq(s + ms, ml, "get_depth")) {
            bs_buf_addf(out, "abiDepth(%.*s,%.*s)", (int)wl, s + i, (int)al, arg);
          } else {
            char axis = s[ms + 4] == 'w' ? 'x' : 'y';
            bs_buf_addf(out, "abiSize(%.*s,%.*s).%c", (int)wl, s + i, (int)al, arg, axis);
          }
          i = a1 + 1;
          continue;
        }
      }
      if (bs_eq(s + ms, ml, "get_array_size") && bs_starts(s, n, me, "()")) {
        bs_buf_addf(out, "abiLayers(%.*s)", (int)wl, s + i);
        i = me + 2;
        continue;
      }
      if (bs_eq(s + ms, ml, "get_num_mip_levels") && bs_starts(s, n, me, "()")) {
        bs_buf_addf(out, "abiLevels(%.*s)", (int)wl, s + i);
        i = me + 2;
        continue;
      }
      const char *fn = NULL;
      if (bs_eq(s + ms, ml, "read")) fn = "abiRead";
      else if (bs_eq(s + ms, ml, "sample")) fn = "abiSample";
      else if (bs_eq(s + ms, ml, "write")) fn = "abiWrite";
      if (fn) {
        size_t lp = bs_skip_ws(s, n, me);
        if (lp < n && s[lp] == '(') {
          bs_buf_addf(out, "%s(%.*s,", fn, (int)wl, s + i);
          i = lp + 1;
          continue;
        }
      }
    }
    bs_buf_add(out, s + i, wl);
    i = we;
  }
  return !out->oom || bs_err_oom(err);
}

// Pass 2: return T{...};, atomic_*_explicit, and device const spans (run after
// pass 1 so expressions inside braces/atomic args are already lowered).
static inline bool bs_lower_stmts_and_spans(const char *s, size_t n, BsMap *kinds,
                                            BsBuf *out, BsErr *err) {
  BsBuf mid = {0};
  for (size_t i = 0; i < n;) {
    if (!bs_is_word(s[i])) { bs_buf_push(&mid, s[i++]); continue; }
    size_t we = bs_skip_word(s, n, i);
    size_t wl = we - i;
    // \breturn\s+(\w+)\s*(\{[^;]+\});
    if (bs_eq(s + i, wl, "return")) {
      size_t ts = bs_skip_ws(s, n, we);
      size_t te = bs_skip_word(s, n, ts);
      size_t lb = bs_skip_ws(s, n, te);
      if (ts > we && te > ts && lb < n && s[lb] == '{') {
        size_t semi = lb + 1;
        while (semi < n && s[semi] != ';') semi++;
        if (semi < n && semi > lb + 2 && s[semi - 1] == '}') {
          bs_buf_addf(&mid, "{%.*s abiValue=%.*s;return abiValue;}",
                      (int)(te - ts), s + ts, (int)(semi - lb), s + lb);
          i = semi + 1;
          continue;
        }
      }
    }
    // \batomic_(fetch_add|store)_explicit\s*\(([^,;]+),([^;]+?),\s*memory_order_relaxed\s*\)
    const char *afn = NULL;
    if (bs_eq(s + i, wl, "atomic_fetch_add_explicit")) afn = "abiAdd";
    else if (bs_eq(s + i, wl, "atomic_store_explicit")) afn = "abiStore";
    if (afn) {
      size_t lp = bs_skip_ws(s, n, we);
      if (lp < n && s[lp] == '(') {
        size_t c1 = lp + 1;
        while (c1 < n && s[c1] != ',' && s[c1] != ';') c1++;
        if (c1 < n && s[c1] == ',' && c1 > lp + 1) {
          size_t matched_end = 0, c2 = 0;
          for (size_t k = c1 + 2; k < n && s[k] != ';'; k++) {
            if (s[k] != ',') continue;
            size_t m = bs_skip_ws(s, n, k + 1);
            if (!bs_starts(s, n, m, "memory_order_relaxed")) continue;
            size_t rp = bs_skip_ws(s, n, m + 20);
            if (rp < n && s[rp] == ')') {
              c2 = k;
              matched_end = rp + 1;
              break;
            }
          }
          if (matched_end && s[c1 + 1] != ';') {
            bs_buf_addf(&mid, "%s(%.*s,%.*s)", afn,
                        (int)(c1 - (lp + 1)), s + lp + 1,
                        (int)(c2 - (c1 + 1)), s + c1 + 1);
            i = matched_end;
            continue;
          }
        }
      }
    }
    bs_buf_add(&mid, s + i, wl);
    i = we;
  }
  if (mid.oom) { bs_buf_free(&mid); return bs_err_oom(err); }

  // \b(?:device\s+const|const\s+device)\s+(float|uchar4|half4|uint)\s*\*\s*(\w+)
  const char *m = bs_buf_cstr(&mid);
  for (size_t i = 0; i < mid.len;) {
    if (!bs_is_word(m[i])) { bs_buf_push(out, m[i++]); continue; }
    size_t we = bs_skip_word(m, mid.len, i);
    const char *second = NULL;
    if (bs_eq(m + i, we - i, "device")) second = "const";
    else if (bs_eq(m + i, we - i, "const")) second = "device";
    if (second) {
      size_t p = bs_skip_ws(m, mid.len, we);
      if (p > we && bs_match_kw(m, mid.len, p, second)) {
        size_t ts = bs_skip_ws(m, mid.len, p + strlen(second));
        size_t te = bs_skip_word(m, mid.len, ts);
        size_t tl = te - ts;
        if (ts > p + strlen(second) &&
            (bs_eq(m + ts, tl, "float") || bs_eq(m + ts, tl, "uchar4") ||
             bs_eq(m + ts, tl, "half4") || bs_eq(m + ts, tl, "uint"))) {
          size_t star = bs_skip_ws(m, mid.len, te);
          if (star < mid.len && m[star] == '*') {
            size_t ns = bs_skip_ws(m, mid.len, star + 1);
            size_t ne = bs_skip_word(m, mid.len, ns);
            if (ne > ns) {
              if (!bs_map_set(kinds, m + ns, ne - ns, m + ts, tl)) {
                bs_buf_free(&mid);
                return bs_err_oom(err);
              }
              bs_buf_addf(out, "uint %.*s", (int)(ne - ns), m + ns);
              i = ne;
              continue;
            }
          }
        }
      }
    }
    bs_buf_add(out, m + i, we - i);
    i = we;
  }
  bs_buf_free(&mid);
  return !out->oom || bs_err_oom(err);
}

// Replace \b<name>\s*\[([^;=]+?)\]\s*=(?!=)\s*([^;]+); with abiPixels[\1]=abiPack(\2);
static inline bool bs_lower_output_writes(const char *s, size_t n, const char *name,
                                          BsBuf *out, BsErr *err) {
  size_t nl = strlen(name);
  for (size_t i = 0; i < n;) {
    if (!bs_is_word(s[i])) { bs_buf_push(out, s[i++]); continue; }
    size_t we = bs_skip_word(s, n, i);
    if (we - i == nl && !memcmp(s + i, name, nl)) {
      size_t lb = bs_skip_ws(s, n, we);
      if (lb < n && s[lb] == '[') {
        size_t rb = 0, eq = 0;
        for (size_t k = lb + 1; k < n && s[k] != ';' && s[k] != '='; k++) {
          if (s[k] != ']' || k == lb + 1) continue;
          size_t e = bs_skip_ws(s, n, k + 1);
          if (e < n && s[e] == '=' && (e + 1 >= n || s[e + 1] != '=')) {
            rb = k;
            eq = e;
            break;
          }
        }
        if (rb) {
          size_t rs = bs_skip_ws(s, n, eq + 1);
          size_t semi = rs;
          while (semi < n && s[semi] != ';') semi++;
          if (semi < n && semi > rs) {
            bs_buf_addf(out, "abiPixels[%.*s]=abiPack(%.*s);",
                        (int)(rb - (lb + 1)), s + lb + 1,
                        (int)(semi - rs), s + rs);
            i = semi + 1;
            continue;
          }
        }
      }
    }
    bs_buf_add(out, s + i, we - i);
    i = we;
  }
  return !out->oom || bs_err_oom(err);
}

// Final pass: hex floats, half literal suffixes, TYPES word map, and [[ / :: guard.
static inline bool bs_lower_literals_and_types(const char *s, size_t n, BsBuf *out, BsErr *err) {
  BsBuf tmp = {0};
  for (size_t i = 0; i < n;) {
    // \b(0x[0-9a-fA-F]+)p(-?\d+)f?
    if (bs_word_start(s, i) && bs_starts(s, n, i, "0x")) {
      size_t p = i + 2;
      while (p < n && bs_is_xdigit(s[p])) p++;
      if (p > i + 2 && p < n && s[p] == 'p') {
        size_t e = p + 1;
        if (e < n && s[e] == '-') e++;
        size_t d = e;
        while (d < n && bs_is_digit(s[d])) d++;
        if (d > e) {
          if (!bs_format_hex_double(s + i, d - i, &tmp, err)) {
            bs_buf_free(&tmp);
            return false;
          }
          i = (d < n && s[d] == 'f') ? d + 1 : d;
          continue;
        }
      }
    }
    bs_buf_push(&tmp, s[i++]);
  }
  if (tmp.oom) { bs_buf_free(&tmp); return bs_err_oom(err); }

  // (?<=\d)[hH]\b | (?<=\d\.)h\b
  const char *t = bs_buf_cstr(&tmp);
  BsBuf mid = {0};
  for (size_t i = 0; i < tmp.len; i++) {
    bool h_after_digit = (t[i] == 'h' || t[i] == 'H') && i > 0 && bs_is_digit(t[i - 1]) &&
                         bs_word_end(t, tmp.len, i + 1);
    bool h_after_dot = t[i] == 'h' && i >= 2 && t[i - 1] == '.' && bs_is_digit(t[i - 2]) &&
                       bs_word_end(t, tmp.len, i + 1);
    bs_buf_push(&mid, (h_after_digit || h_after_dot) ? 'f' : t[i]);
  }
  bs_buf_free(&tmp);
  if (mid.oom) { bs_buf_free(&mid); return bs_err_oom(err); }

  const char *m = bs_buf_cstr(&mid);
  size_t out_start = out->len;
  for (size_t i = 0; i < mid.len;) {
    if (bs_is_word(m[i])) {
      size_t we = bs_skip_word(m, mid.len, i);
      const char *rep = bs_map_type_word(m + i, we - i);
      if (rep) bs_buf_adds(out, rep);
      else bs_buf_add(out, m + i, we - i);
      i = we;
    } else {
      bs_buf_push(out, m[i++]);
    }
  }
  bs_buf_free(&mid);
  if (out->oom) return bs_err_oom(err);

  const char *res = bs_buf_cstr(out) + out_start;
  size_t rlen = out->len - out_start;
  for (size_t i = 0; i + 1 < rlen; i++) {
    if ((res[i] == '[' && res[i + 1] == '[') || (res[i] == ':' && res[i + 1] == ':'))
      return bs_err_fmt(err, "unsupported stamp attribute or namespace");
  }
  return true;
}

// Rewrite destination-pixel arguments `out[idx]` to `uint(idx)` at calls to
// helpers whose `device (uchar4|half4) &` parameters were lowered to indices.
static inline bool bs_lower_ref_calls(const char *s, size_t n, const char *out_name,
                                      const BsMap *ref_fns, BsBuf *out, BsErr *err) {
  size_t onl = strlen(out_name);
  for (size_t i = 0; i < n;) {
    if (!bs_is_word(s[i])) { bs_buf_push(out, s[i++]); continue; }
    size_t we = bs_skip_word(s, n, i);
    size_t lp = bs_skip_ws(s, n, we);
    const BsMapEntry *fe = (lp < n && s[lp] == '(' && (i == 0 || s[i - 1] != '.'))
                               ? bs_map_get(ref_fns, s + i, we - i)
                               : NULL;
    if (!fe) { bs_buf_add(out, s + i, we - i); i = we; continue; }
    size_t rp = 0;
    if (!bs_close_delim(s, n, lp, '(', ')', &rp, err)) return false;
    uint32_t mask = (uint32_t)strtoul(fe->val, NULL, 10);
    bs_buf_add(out, s + i, lp + 1 - i);
    size_t a0 = lp + 1;
    unsigned k = 0;
    while (a0 <= rp) {
      size_t a1 = a0;
      int depth = 0;
      while (a1 < rp) {
        char c = s[a1];
        if (c == '(' || c == '[' || c == '{') depth++;
        else if ((c == ')' || c == ']' || c == '}') && depth > 0) depth--;
        else if (c == ',' && depth == 0) break;
        a1++;
      }
      if (k > 0) bs_buf_push(out, ',');
      if (k < 32u && (mask & (1u << k))) {
        size_t t0 = a0, t1 = a1;
        bs_trim(s, &t0, &t1);
        size_t bl = (t1 - t0 > onl && !memcmp(s + t0, out_name, onl) &&
                     !bs_is_word(s[t0 + onl]))
                        ? bs_skip_ws(s, t1, t0 + onl)
                        : t1;
        size_t br = 0;
        if (bl >= t1 || s[bl] != '[' || !bs_close_delim(s, t1, bl, '[', ']', &br, err) ||
            br + 1 != t1)
          return bs_err_fmt(err, "device pixel reference requires destination subscript");
        bs_buf_addf(out, "uint(%.*s)", (int)(br - (bl + 1)), s + bl + 1);
      } else {
        bs_buf_add(out, s + a0, a1 - a0);
      }
      if (a1 >= rp) break;
      a0 = a1 + 1;
      k++;
    }
    bs_buf_push(out, ')');
    i = rp + 1;
  }
  return !out->oom || bs_err_oom(err);
}

static inline bool bs_stamp_lower_refs(const char *src, size_t len,
                                       const char *out_name, const char *out_ty,
                                       const char *snap_name, const char *snap_ty,
                                       const BsMap *ref_fns, BsBuf *out, BsErr *err) {
  BsBuf a = {0}, b = {0};
  BsMap kinds = {0};
  bool ok = false;
  if (!bs_lower_syntax(src, len, &a, err)) goto done;
  if (!bs_lower_stmts_and_spans(bs_buf_cstr(&a), a.len, &kinds, &b, err)) goto done;
  bs_buf_swap(&a, &b);
  bs_buf_clear(&b);
  if (snap_name && !bs_map_set(&kinds, snap_name, strlen(snap_name), snap_ty, strlen(snap_ty))) {
    bs_err_oom(err);
    goto done;
  }
  if (out_name && strcmp(out_ty, "uint") != 0) {
    if (!bs_lower_output_writes(bs_buf_cstr(&a), a.len, out_name, &b, err)) goto done;
    bs_buf_swap(&a, &b);
    bs_buf_clear(&b);
    if (ref_fns && ref_fns->len) {
      if (!bs_lower_ref_calls(bs_buf_cstr(&a), a.len, out_name, ref_fns, &b, err)) goto done;
      bs_buf_swap(&a, &b);
      bs_buf_clear(&b);
    }
    if (!bs_map_set(&kinds, out_name, strlen(out_name), "destination", 11)) {
      bs_err_oom(err);
      goto done;
    }
  }
  if (kinds.len) {
    if (!bs_subscripts(bs_buf_cstr(&a), a.len, &kinds, 0, &b, err)) goto done;
    bs_buf_swap(&a, &b);
  }
  ok = bs_lower_literals_and_types(bs_buf_cstr(&a), a.len, out, err);
done:
  bs_buf_free(&a);
  bs_buf_free(&b);
  bs_map_free(&kinds);
  return ok;
}

static inline bool bs_stamp_lower(const char *src, size_t len,
                                  const char *out_name, const char *out_ty,
                                  const char *snap_name, const char *snap_ty,
                                  BsBuf *out, BsErr *err) {
  return bs_stamp_lower_refs(src, len, out_name, out_ty, snap_name, snap_ty, NULL, out, err);
}

static inline bool bs_match_device_ref_param(const char *s, size_t lo, size_t hi,
                                             size_t *ns_out, size_t *ne_out,
                                             const char **ty_out) {
  bs_trim(s, &lo, &hi);
  if (!bs_match_kw(s, hi, lo, "device")) return false;
  size_t ts = bs_skip_ws(s, hi, lo + 6);
  if (ts == lo + 6) return false;
  size_t te = bs_skip_word(s, hi, ts);
  const char *ty = bs_eq(s + ts, te - ts, "uchar4") ? "uchar4"
                 : bs_eq(s + ts, te - ts, "half4") ? "half4" : NULL;
  if (!ty) return false;
  size_t amp = bs_skip_ws(s, hi, te);
  if (amp >= hi || s[amp] != '&') return false;
  size_t ns = bs_skip_ws(s, hi, amp + 1);
  size_t ne = bs_skip_word(s, hi, ns);
  if (ne == ns || bs_skip_ws(s, hi, ne) != hi) return false;
  *ns_out = ns; *ne_out = ne; *ty_out = ty;
  return true;
}

static inline bool bs_rewrite_ref_uses(const char *s, size_t n, const BsMap *refs,
                                       bool allow_assign, BsBuf *out, BsErr *err) {
  for (size_t i = 0; i < n;) {
    if (!bs_is_word(s[i])) { bs_buf_push(out, s[i++]); continue; }
    size_t we = bs_skip_word(s, n, i);
    if ((i == 0 || s[i - 1] != '.') && bs_map_get(refs, s + i, we - i)) {
      size_t eq = bs_skip_ws(s, n, we);
      if (allow_assign && eq < n && s[eq] == '=' && (eq + 1 >= n || s[eq + 1] != '=')) {
        size_t rs = bs_skip_ws(s, n, eq + 1);
        size_t semi = rs;
        while (semi < n && s[semi] != ';') semi++;
        if (semi < n && semi > rs) {
          bs_buf_addf(out, "abiPixels[%.*s]=abiPack(", (int)(we - i), s + i);
          if (!bs_rewrite_ref_uses(s + rs, semi - rs, refs, false, out, err)) return false;
          bs_buf_adds(out, ");");
          i = semi + 1;
          continue;
        }
      }
      bs_buf_addf(out, "abiRGBA(abiPixels[%.*s])", (int)(we - i), s + i);
      i = we;
      continue;
    }
    bs_buf_add(out, s + i, we - i);
    i = we;
  }
  return !out->oom || bs_err_oom(err);
}

// Lower helper `device (uchar4|half4) &p` parameters to `uint p` indices into
// `abiPixels` so reads unpack via `abiRGBA` and writes pack via `abiPack`.
static inline bool bs_lower_helper_refs(const char *s, size_t n, size_t lb,
                                        BsMap *ref_fns, BsBuf *out, BsErr *err) {
  size_t lp = 0;
  while (lp < lb && s[lp] != '(') lp++;
  size_t rp = lb;
  while (rp > lp && s[rp - 1] != ')') rp--;
  if (lp >= lb || rp <= lp) return bs_buf_add(out, s, n) || bs_err_oom(err);
  rp--;
  size_t fe = lp;
  while (fe > 0 && bs_is_space(s[fe - 1])) fe--;
  size_t fs = fe;
  while (fs > 0 && bs_is_word(s[fs - 1])) fs--;

  BsMap refs = {0};
  BsBuf head = {0};
  uint32_t mask = 0;
  bool ok = false;
  bs_buf_add(&head, s, lp + 1);
  size_t p0 = lp + 1;
  unsigned k = 0;
  while (p0 <= rp) {
    size_t p1 = p0;
    int depth = 0;
    while (p1 < rp) {
      char c = s[p1];
      if (c == '(' || c == '[' || c == '<') depth++;
      else if ((c == ')' || c == ']' || c == '>') && depth > 0) depth--;
      else if (c == ',' && depth == 0) break;
      p1++;
    }
    if (k > 0) bs_buf_push(&head, ',');
    size_t ns = 0, ne = 0;
    const char *ty = NULL;
    if (k < 32u && bs_match_device_ref_param(s, p0, p1, &ns, &ne, &ty)) {
      if (!bs_map_set(&refs, s + ns, ne - ns, ty, strlen(ty))) { bs_err_oom(err); goto done; }
      mask |= 1u << k;
      bs_buf_addf(&head, "uint %.*s", (int)(ne - ns), s + ns);
    } else {
      bs_buf_add(&head, s + p0, p1 - p0);
    }
    if (p1 >= rp) break;
    p0 = p1 + 1;
    k++;
  }
  if (!mask) {
    ok = bs_buf_add(out, s, n) || bs_err_oom(err);
    goto done;
  }
  if (ref_fns && fe > fs) {
    char mbuf[16];
    int ml = snprintf(mbuf, sizeof mbuf, "%u", mask);
    if (ml <= 0 || !bs_map_set(ref_fns, s + fs, fe - fs, mbuf, (size_t)ml)) {
      bs_err_oom(err);
      goto done;
    }
  }
  bs_buf_add(&head, s + rp, lb + 1 - rp);
  if (head.oom || !bs_buf_add(out, bs_buf_cstr(&head), head.len)) { bs_err_oom(err); goto done; }
  ok = bs_rewrite_ref_uses(s + lb + 1, n - (lb + 1), &refs, true, out, err);
done:
  bs_buf_free(&head);
  bs_map_free(&refs);
  return ok;
}

// Match `(?m)^\s*(?:inline\s+)?\w+\s+\w+\s*\([^;{}]*\)\s*\{` at line start `pos`.
static inline bool bs_match_helper_head(const char *s, size_t n, size_t pos, size_t *lbrace) {
  size_t p = bs_skip_ws(s, n, pos);
  if (bs_match_kw(s, n, p, "inline")) {
    size_t after = bs_skip_ws(s, n, p + 6);
    if (after > p + 6) p = after;
  }
  size_t t1 = bs_skip_word(s, n, p);
  if (t1 == p) return false;
  size_t ns = bs_skip_ws(s, n, t1);
  if (ns == t1) return false;
  size_t ne = bs_skip_word(s, n, ns);
  if (ne == ns) return false;
  size_t lp = bs_skip_ws(s, n, ne);
  if (lp >= n || s[lp] != '(') return false;
  size_t scan = lp + 1;
  while (scan < n && s[scan] != ';' && s[scan] != '{' && s[scan] != '}') scan++;
  if (scan >= n || s[scan] != '{') return false;
  size_t rp = scan;
  while (rp > lp + 1 && bs_is_space(s[rp - 1])) rp--;
  if (rp <= lp + 1 || s[rp - 1] != ')') return false;
  *lbrace = scan;
  return true;
}

static inline bool bs_stamp_helpers_refs(const char *s, size_t n, BsMap *ref_fns,
                                         BsBuf *out, BsErr *err) {
  size_t i = 0;
  for (size_t pos = 0; pos < n; pos++) {
    if (pos != 0 && s[pos - 1] != '\n') continue;
    if (pos < i) continue;
    size_t lb = 0;
    if (!bs_match_helper_head(s, n, pos, &lb)) continue;
    if (!bs_stamp_lower(s + i, pos - i, NULL, NULL, NULL, NULL, out, err)) return false;
    size_t rb = 0;
    if (!bs_close_delim(s, n, lb, '{', '}', &rb, err)) return false;
    BsBuf rewritten = {0};
    bool ok = bs_lower_helper_refs(s + pos, rb + 1 - pos, lb - pos, ref_fns, &rewritten, err) &&
              bs_stamp_lower(bs_buf_cstr(&rewritten), rewritten.len, NULL, NULL, NULL, NULL, out, err);
    bs_buf_free(&rewritten);
    if (!ok) return false;
    i = rb + 1;
    pos = rb;
  }
  return bs_stamp_lower(s + i, n - i, NULL, NULL, NULL, NULL, out, err);
}

static inline bool bs_stamp_helpers(const char *s, size_t n, BsBuf *out, BsErr *err) {
  return bs_stamp_helpers_refs(s, n, NULL, out, err);
}
