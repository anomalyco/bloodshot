// Device pixel-reference and helper-signature lowering for stamp shaders.
// Included by lower.h; depends only on prepare.h.
#pragma once
#include "prepare.h"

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
