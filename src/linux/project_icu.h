// Linux Unicode bridge for src/linux/project_os.c: break iteration and
// character properties. Loads libicuuc lazily via dlopen (unversioned or
// version-suffixed symbols, matching macOS and Windows with zero link-time ICU
// dependency or SONAME pinning), and falls back to deterministic FriBidi +
// HarfBuzz properties and UAX #29/#14 rules when libicuuc is not installed.
// Include only from src/linux/project_os.c.
#pragma once

#include <dlfcn.h>
#include <fribidi/fribidi.h>
#include <hb.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *(*bs_ubrk_open_fn)(int32_t, const char *, const uint16_t *, int32_t, int32_t *);
typedef int32_t (*bs_ubrk_next_fn)(void *);
typedef void (*bs_ubrk_close_fn)(void *);
typedef int32_t (*bs_u_dir_fn)(int32_t);
typedef int8_t (*bs_u_type_fn)(int32_t);
typedef int8_t (*bs_u_bool_fn)(int32_t);

typedef struct {
  bs_ubrk_open_fn ubrk_open;
  bs_ubrk_next_fn ubrk_next;
  bs_ubrk_close_fn ubrk_close;
  bs_u_dir_fn u_dir;
  bs_u_type_fn u_type;
  bs_u_bool_fn u_isalnum;
  bs_u_bool_fn u_isspace;
} BsProjIcuApi;

static pthread_once_t bs_proj_icu_once = PTHREAD_ONCE_INIT;
static BsProjIcuApi bs_proj_icu = {0};

static inline bool bs_proj_icu_sym(void *h, const char *base, const char *suffix,
                                   void *fn_out, size_t fn_sz) {
  char name[64];
  int n = snprintf(name, sizeof(name), "%s%s", base, suffix);
  if (n <= 0 || (size_t)n >= sizeof(name)) return false;
  void *sym = dlsym(h, name);
  if (!sym) return false;
  memcpy(fn_out, &sym, fn_sz);
  return true;
}

static inline bool bs_proj_icu_bind(void *h, const char *suffix, BsProjIcuApi *api) {
  BsProjIcuApi tmp = {0};
  if (!bs_proj_icu_sym(h, "ubrk_open", suffix, &tmp.ubrk_open, sizeof(tmp.ubrk_open)) ||
      !bs_proj_icu_sym(h, "ubrk_next", suffix, &tmp.ubrk_next, sizeof(tmp.ubrk_next)) ||
      !bs_proj_icu_sym(h, "ubrk_close", suffix, &tmp.ubrk_close, sizeof(tmp.ubrk_close)) ||
      !bs_proj_icu_sym(h, "u_charDirection", suffix, &tmp.u_dir, sizeof(tmp.u_dir)) ||
      !bs_proj_icu_sym(h, "u_charType", suffix, &tmp.u_type, sizeof(tmp.u_type)) ||
      !bs_proj_icu_sym(h, "u_isalnum", suffix, &tmp.u_isalnum, sizeof(tmp.u_isalnum)) ||
      !bs_proj_icu_sym(h, "u_isUWhiteSpace", suffix, &tmp.u_isspace, sizeof(tmp.u_isspace))) {
    return false;
  }
  *api = tmp;
  return true;
}

static void bs_proj_icu_init(void) {
  // Probe the unversioned symlink first (if present), then major SONAMEs 99..50.
  void *h = dlopen("libicuuc.so", RTLD_LAZY | RTLD_LOCAL);
  if (h) {
    if (bs_proj_icu_bind(h, "", &bs_proj_icu)) return;
    for (int ver = 99; ver >= 50; ver--) {
      char suf[8];
      snprintf(suf, sizeof(suf), "_%d", ver);
      if (bs_proj_icu_bind(h, suf, &bs_proj_icu)) return;
    }
    dlclose(h);
  }
  for (int ver = 99; ver >= 50; ver--) {
    char soname[32];
    snprintf(soname, sizeof(soname), "libicuuc.so.%d", ver);
    h = dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
    if (!h) continue;
    char suf[8];
    snprintf(suf, sizeof(suf), "_%d", ver);
    if (bs_proj_icu_bind(h, suf, &bs_proj_icu) ||
        bs_proj_icu_bind(h, "", &bs_proj_icu)) {
      return;
    }
    dlclose(h);
  }
}

// Strict RFC 3629 UTF-8 decoder: rejects truncated sequences, bad continuation
// bytes, overlong encodings, UTF-16 surrogates, and code points above U+10FFFF.
static inline bool bs_proj_utf8_next(const uint8_t *s, size_t n, size_t *idx, uint32_t *cp_out) {
  size_t i = *idx;
  if (i >= n) return false;
  uint8_t b0 = s[i];
  uint32_t cp = 0;
  size_t step = 0;
  if (b0 < 0x80u) {
    cp = b0;
    step = 1u;
  } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < n && (s[i + 1u] & 0xC0u) == 0x80u) {
    cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[i + 1u] & 0x3Fu);
    if (cp < 0x80u) return false;
    step = 2u;
  } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < n && (s[i + 1u] & 0xC0u) == 0x80u &&
             (s[i + 2u] & 0xC0u) == 0x80u) {
    cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[i + 1u] & 0x3Fu) << 6) |
         (uint32_t)(s[i + 2u] & 0x3Fu);
    if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
    step = 3u;
  } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < n && (s[i + 1u] & 0xC0u) == 0x80u &&
             (s[i + 2u] & 0xC0u) == 0x80u && (s[i + 3u] & 0xC0u) == 0x80u) {
    cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[i + 1u] & 0x3Fu) << 12) |
         ((uint32_t)(s[i + 2u] & 0x3Fu) << 6) | (uint32_t)(s[i + 3u] & 0x3Fu);
    if (cp < 0x10000u || cp > 0x10FFFFu) return false;
    step = 4u;
  } else {
    return false;
  }
  *idx = i + step;
  *cp_out = cp;
  return true;
}

static inline bool bs_proj_utf8_valid_cstr(const char *s) {
  if (!s) return true;
  const uint8_t *u = (const uint8_t *)s;
  size_t n = strlen(s);
  size_t i = 0;
  uint32_t cp = 0;
  while (i < n) {
    if (!bs_proj_utf8_next(u, n, &i, &cp)) return false;
  }
  return true;
}

// Fallback Unicode property bitmask using already-linked FriBidi and HarfBuzz.
// Bitmask: 1 = bidi R|AL|AN, 2 = category Cf, 4 = isalnum, 8 = isspace.
static inline int32_t bs_proj_unicode_prop_fallback(uint32_t cp) {
  if (cp > 0x10FFFFu) return 0;
  int32_t mask = 0;
  FriBidiCharType bt = fribidi_get_bidi_type((FriBidiChar)cp);
  if (bt == FRIBIDI_TYPE_RTL || bt == FRIBIDI_TYPE_AL || bt == FRIBIDI_TYPE_AN) {
    mask |= 1;
  }
  hb_unicode_general_category_t cat =
      hb_unicode_general_category(hb_unicode_funcs_get_default(), cp);
  if (cat == HB_UNICODE_GENERAL_CATEGORY_FORMAT) mask |= 2;
  if (cat == HB_UNICODE_GENERAL_CATEGORY_UPPERCASE_LETTER ||
      cat == HB_UNICODE_GENERAL_CATEGORY_LOWERCASE_LETTER ||
      cat == HB_UNICODE_GENERAL_CATEGORY_TITLECASE_LETTER ||
      cat == HB_UNICODE_GENERAL_CATEGORY_MODIFIER_LETTER ||
      cat == HB_UNICODE_GENERAL_CATEGORY_OTHER_LETTER ||
      cat == HB_UNICODE_GENERAL_CATEGORY_DECIMAL_NUMBER) {
    mask |= 4;
  }
  if ((cp >= 0x09u && cp <= 0x0Du) || cp == 0x85u ||
      cat == HB_UNICODE_GENERAL_CATEGORY_SPACE_SEPARATOR ||
      cat == HB_UNICODE_GENERAL_CATEGORY_LINE_SEPARATOR ||
      cat == HB_UNICODE_GENERAL_CATEGORY_PARAGRAPH_SEPARATOR) {
    mask |= 8;
  }
  return mask;
}

typedef enum {
  BS_GB_OTHER = 0,
  BS_GB_CR,
  BS_GB_LF,
  BS_GB_CTRL,
  BS_GB_EXTEND,
  BS_GB_ZWJ,
  BS_GB_SPACING,
  BS_GB_RI,
  BS_GB_L,
  BS_GB_V,
  BS_GB_T,
  BS_GB_LV,
  BS_GB_LVT,
  BS_GB_EPICT,
} BsGbClass;

static inline bool bs_proj_is_epict(uint32_t cp) {
  return (cp >= 0x2600u && cp <= 0x27BFu) || (cp >= 0x1F000u && cp <= 0x1F0FFu) ||
         (cp >= 0x1F300u && cp <= 0x1F3FAu) || (cp >= 0x1F400u && cp <= 0x1F6FFu) ||
         (cp >= 0x1F900u && cp <= 0x1FAFFu) || cp == 0x203Cu || cp == 0x2049u ||
         cp == 0x2122u || cp == 0x2139u || (cp >= 0x231Au && cp <= 0x231Bu) ||
         (cp >= 0x23E9u && cp <= 0x23FAu) || (cp >= 0x25AAu && cp <= 0x25FEu) ||
         (cp >= 0x2B05u && cp <= 0x2B55u) || cp == 0x3030u || cp == 0x303Du ||
         cp == 0x3297u || cp == 0x3299u || cp == 0x00A9u || cp == 0x00AEu;
}

static inline BsGbClass bs_proj_gb_class(hb_unicode_funcs_t *uf, uint32_t cp) {
  if (cp == 0x0Du) return BS_GB_CR;
  if (cp == 0x0Au) return BS_GB_LF;
  if (cp == 0x200Du) return BS_GB_ZWJ;
  if (cp == 0x200Cu || (cp >= 0xFE00u && cp <= 0xFE0Fu) ||
      (cp >= 0xE0100u && cp <= 0xE01EFu) || (cp >= 0x1F3FBu && cp <= 0x1F3FFu) ||
      (cp >= 0xE0020u && cp <= 0xE007Fu)) {
    return BS_GB_EXTEND;
  }
  if (cp >= 0x1F1E6u && cp <= 0x1F1FFu) return BS_GB_RI;
  if ((cp >= 0x1100u && cp <= 0x115Fu) || (cp >= 0xA960u && cp <= 0xA97Cu)) return BS_GB_L;
  if ((cp >= 0x1160u && cp <= 0x11A7u) || (cp >= 0xD7B0u && cp <= 0xD7C6u)) return BS_GB_V;
  if ((cp >= 0x11A8u && cp <= 0x11FFu) || (cp >= 0xD7CBu && cp <= 0xD7FBu)) return BS_GB_T;
  if (cp >= 0xAC00u && cp <= 0xD7A3u) {
    return ((cp - 0xAC00u) % 28u == 0u) ? BS_GB_LV : BS_GB_LVT;
  }
  hb_unicode_general_category_t cat = hb_unicode_general_category(uf, cp);
  if (cat == HB_UNICODE_GENERAL_CATEGORY_NON_SPACING_MARK ||
      cat == HB_UNICODE_GENERAL_CATEGORY_ENCLOSING_MARK) {
    return BS_GB_EXTEND;
  }
  if (cat == HB_UNICODE_GENERAL_CATEGORY_SPACING_MARK) return BS_GB_SPACING;
  if (cat == HB_UNICODE_GENERAL_CATEGORY_CONTROL ||
      cat == HB_UNICODE_GENERAL_CATEGORY_FORMAT ||
      cat == HB_UNICODE_GENERAL_CATEGORY_LINE_SEPARATOR ||
      cat == HB_UNICODE_GENERAL_CATEGORY_PARAGRAPH_SEPARATOR) {
    return BS_GB_CTRL;
  }
  if (bs_proj_is_epict(cp)) return BS_GB_EPICT;
  return BS_GB_OTHER;
}

static inline bool bs_proj_gb_break(BsGbClass prev, BsGbClass cur, bool in_epict_zwj,
                                    size_t ri_run) {
  if (prev == BS_GB_CR && cur == BS_GB_LF) return false;
  if (prev == BS_GB_CR || prev == BS_GB_LF || prev == BS_GB_CTRL) return true;
  if (cur == BS_GB_CR || cur == BS_GB_LF || cur == BS_GB_CTRL) return true;
  if (prev == BS_GB_L && (cur == BS_GB_L || cur == BS_GB_V || cur == BS_GB_LV || cur == BS_GB_LVT))
    return false;
  if ((prev == BS_GB_LV || prev == BS_GB_V) && (cur == BS_GB_V || cur == BS_GB_T)) return false;
  if ((prev == BS_GB_LVT || prev == BS_GB_T) && cur == BS_GB_T) return false;
  if (cur == BS_GB_EXTEND || cur == BS_GB_ZWJ || cur == BS_GB_SPACING) return false;
  if (in_epict_zwj && prev == BS_GB_ZWJ && cur == BS_GB_EPICT) return false;
  if (prev == BS_GB_RI && cur == BS_GB_RI && (ri_run % 2u) == 1u) return false;
  return true;
}

typedef enum {
  BS_LB_AL = 0,
  BS_LB_NU,
  BS_LB_BK,
  BS_LB_CR,
  BS_LB_LF,
  BS_LB_SP,
  BS_LB_ZW,
  BS_LB_WJ,
  BS_LB_GL,
  BS_LB_OP,
  BS_LB_CL,
  BS_LB_NS,
  BS_LB_HY,
  BS_LB_BA,
  BS_LB_B2,
  BS_LB_CM,
  BS_LB_ID,
} BsLbClass;

static inline bool bs_proj_is_cjk_id(uint32_t cp) {
  return (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu) ||
         (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
         (cp >= 0xAC00u && cp <= 0xD7A3u) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
         (cp >= 0x20000u && cp <= 0x323AFu) || (cp >= 0xFF01u && cp <= 0xFF60u) ||
         (cp >= 0x1F1E6u && cp <= 0x1F1FFu) || bs_proj_is_epict(cp);
}

static inline BsLbClass bs_proj_lb_class(hb_unicode_funcs_t *uf, uint32_t cp) {
  if (cp == 0x0Du) return BS_LB_CR;
  if (cp == 0x0Au) return BS_LB_LF;
  if (cp == 0x0Bu || cp == 0x0Cu || cp == 0x85u || cp == 0x2028u || cp == 0x2029u) return BS_LB_BK;
  if (cp == 0x20u) return BS_LB_SP;
  if (cp == 0x200Bu) return BS_LB_ZW;
  if (cp == 0x2060u || cp == 0xFEFFu) return BS_LB_WJ;
  if (cp == 0x00A0u || cp == 0x034Fu || cp == 0x2007u || cp == 0x2011u || cp == 0x202Fu)
    return BS_LB_GL;
  if (cp == '-') return BS_LB_HY;
  if (cp == 0x2014u) return BS_LB_B2;
  if (cp == 0x09u || cp == 0x00ADu || cp == 0x2010u || cp == 0x2013u || cp == 0x3000u)
    return BS_LB_BA;
  if (cp == '(' || cp == '[' || cp == '{' || cp == 0x3008u || cp == 0x300Au || cp == 0x300Cu ||
      cp == 0x300Eu || cp == 0x3010u || cp == 0x3014u || cp == 0xFF08u || cp == 0xFF3Bu ||
      cp == 0xFF5Bu) {
    return BS_LB_OP;
  }
  if (cp == ')' || cp == ']' || cp == '}' || cp == '!' || cp == '?' || cp == ',' || cp == '.' ||
      cp == ';' || cp == ':' || cp == '/' || cp == 0x3001u || cp == 0x3002u || cp == 0x3009u ||
      cp == 0x300Bu || cp == 0x300Du || cp == 0x300Fu || cp == 0x3011u || cp == 0x3015u ||
      cp == 0xFF01u || cp == 0xFF09u || cp == 0xFF0Cu || cp == 0xFF0Eu || cp == 0xFF1Au ||
      cp == 0xFF1Bu || cp == 0xFF1Fu || cp == 0xFF3Du || cp == 0xFF5Du) {
    return BS_LB_CL;
  }
  if (cp == 0x3005u || cp == 0x30FCu || cp == 0x3041u || cp == 0x3043u || cp == 0x3045u ||
      cp == 0x3047u || cp == 0x3049u || cp == 0x3063u || cp == 0x3083u || cp == 0x3085u ||
      cp == 0x3087u || cp == 0x30A1u || cp == 0x30A3u || cp == 0x30A5u || cp == 0x30A7u ||
      cp == 0x30A9u || cp == 0x30C3u || cp == 0x30E3u || cp == 0x30E5u || cp == 0x30E7u) {
    return BS_LB_NS;
  }
  if (cp == 0x200Cu || cp == 0x200Du || (cp >= 0xFE00u && cp <= 0xFE0Fu) ||
      (cp >= 0x1F3FBu && cp <= 0x1F3FFu)) {
    return BS_LB_CM;
  }
  hb_unicode_general_category_t cat = hb_unicode_general_category(uf, cp);
  if (cat == HB_UNICODE_GENERAL_CATEGORY_NON_SPACING_MARK ||
      cat == HB_UNICODE_GENERAL_CATEGORY_ENCLOSING_MARK ||
      cat == HB_UNICODE_GENERAL_CATEGORY_SPACING_MARK) {
    return BS_LB_CM;
  }
  if (cat == HB_UNICODE_GENERAL_CATEGORY_DECIMAL_NUMBER) return BS_LB_NU;
  if (cat == HB_UNICODE_GENERAL_CATEGORY_SPACE_SEPARATOR) return BS_LB_BA;
  if (bs_proj_is_cjk_id(cp)) return BS_LB_ID;
  return BS_LB_AL;
}

static inline int64_t bs_proj_ubrk_fallback(uint32_t kind, const uint8_t *text, size_t n,
                                            uint32_t *out, uint64_t out_cap) {
  if (kind != 0u && kind != 2u) return -1;
  uint32_t *cps = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *offs = (uint32_t *)malloc((n + 1u) * sizeof(uint32_t));
  if (!cps || !offs) {
    free(cps);
    free(offs);
    return -1;
  }
  size_t i = 0, m = 0;
  while (i < n) {
    offs[m] = (uint32_t)i;
    uint32_t cp = 0;
    if (!bs_proj_utf8_next(text, n, &i, &cp)) {
      free(cps);
      free(offs);
      return -1;
    }
    cps[m++] = cp;
  }
  offs[m] = (uint32_t)n;

  hb_unicode_funcs_t *uf = hb_unicode_funcs_get_default();
  uint64_t count = 0;
  BsGbClass prev_gb = bs_proj_gb_class(uf, cps[0]);
  bool in_epict = (prev_gb == BS_GB_EPICT);
  size_t ri_run = (prev_gb == BS_GB_RI) ? 1u : 0u;

  BsLbClass prev_lb = bs_proj_lb_class(uf, cps[0]);
  if (prev_lb == BS_LB_CM) prev_lb = BS_LB_AL;
  BsLbClass before_sp = prev_lb;
  bool saw_sp = (prev_lb == BS_LB_SP);
  bool saw_zw = (prev_lb == BS_LB_ZW);

  for (size_t k = 1u; k < m; k++) {
    BsGbClass cur_gb = bs_proj_gb_class(uf, cps[k]);
    bool gb_brk = bs_proj_gb_break(prev_gb, cur_gb, in_epict, ri_run);
    bool emit = false;

    if (kind == 0u) {
      emit = gb_brk;
    } else {
      BsLbClass cur_lb = bs_proj_lb_class(uf, cps[k]);
      bool is_hard_prev = (prev_lb == BS_LB_BK || prev_lb == BS_LB_CR || prev_lb == BS_LB_LF);
      bool is_hard_cur = (cur_lb == BS_LB_BK || cur_lb == BS_LB_CR || cur_lb == BS_LB_LF);
      if (prev_lb == BS_LB_CR && cur_lb == BS_LB_LF) {
        emit = false;
      } else if (is_hard_prev) {
        emit = true;
      } else if (is_hard_cur || cur_lb == BS_LB_SP || cur_lb == BS_LB_ZW) {
        emit = false;
      } else if (saw_zw) {
        emit = true;
      } else if (!gb_brk || (cur_lb == BS_LB_CM && !saw_sp)) {
        emit = false;
      } else if (cur_lb == BS_LB_WJ || prev_lb == BS_LB_WJ) {
        emit = false;
      } else if (prev_lb == BS_LB_GL) {
        emit = false;
      } else if (cur_lb == BS_LB_GL && !saw_sp && prev_lb != BS_LB_BA && prev_lb != BS_LB_HY) {
        emit = false;
      } else if (cur_lb == BS_LB_CL || cur_lb == BS_LB_NS) {
        emit = false;
      } else if (before_sp == BS_LB_OP) {
        emit = false;
      } else if (saw_sp) {
        emit = true;
      } else if (prev_lb == BS_LB_B2 && cur_lb == BS_LB_B2) {
        emit = false;
      } else if (prev_lb == BS_LB_B2 || cur_lb == BS_LB_B2 || prev_lb == BS_LB_BA) {
        emit = true;
      } else if (prev_lb == BS_LB_HY) {
        emit = (cur_lb != BS_LB_NU);
      } else if (prev_lb == BS_LB_ID || cur_lb == BS_LB_ID) {
        emit = true;
      }

      if (cur_lb == BS_LB_CM && !is_hard_prev && !saw_sp && prev_lb != BS_LB_ZW) {
        // LB9: keep combining mark attached to the preceding base class.
      } else {
        BsLbClass eff = (cur_lb == BS_LB_CM) ? BS_LB_AL : cur_lb;
        if (eff == BS_LB_SP) {
          if (!saw_sp) before_sp = prev_lb;
          saw_sp = true;
        } else {
          saw_zw = (eff == BS_LB_ZW);
          saw_sp = false;
          before_sp = eff;
        }
        prev_lb = eff;
      }
    }

    if (emit) {
      if (out && count < out_cap) out[count] = offs[k];
      count++;
    }
    if (cur_gb == BS_GB_EPICT) {
      in_epict = true;
    } else if (cur_gb != BS_GB_EXTEND && cur_gb != BS_GB_ZWJ) {
      in_epict = false;
    }
    ri_run = (cur_gb == BS_GB_RI) ? (ri_run + 1u) : 0u;
    prev_gb = cur_gb;
  }

  if (out && count < out_cap) out[count] = offs[m];
  count++;
  free(cps);
  free(offs);
  return (int64_t)count;
}

static inline int64_t bs_proj_ubrk(uint32_t kind, const uint8_t *text, uint64_t text_n,
                                   uint32_t *out, uint64_t out_cap) {
  if (kind > 4u) return -1;
  if (!out && out_cap > 0u) return -1;
  pthread_once(&bs_proj_icu_once, bs_proj_icu_init);
  bool have_icu = bs_proj_icu.ubrk_open && bs_proj_icu.ubrk_next && bs_proj_icu.ubrk_close;
  if (!have_icu && kind != 0u && kind != 2u) return -1;
  if (text_n == 0u) return 0;
  if (!text || text_n > (16uLL << 20)) return -1;
  size_t n = (size_t)text_n;
  if (!have_icu) return bs_proj_ubrk_fallback(kind, text, n, out, out_cap);

  uint16_t *u16 = (uint16_t *)malloc((n + 1u) * sizeof(uint16_t));
  uint32_t *map = (uint32_t *)malloc((n + 2u) * sizeof(uint32_t));
  if (!u16 || !map) {
    free(u16);
    free(map);
    return -1;
  }
  size_t i = 0, u = 0;
  while (i < n) {
    size_t start = i;
    uint32_t cp = 0;
    if (!bs_proj_utf8_next(text, n, &i, &cp)) goto bad;
    if (cp <= 0xFFFFu) {
      map[u] = (uint32_t)start;
      u16[u++] = (uint16_t)cp;
    } else {
      uint32_t v = cp - 0x10000u;
      map[u] = (uint32_t)start;
      u16[u++] = (uint16_t)(0xD800u | (v >> 10));
      map[u] = (uint32_t)start;
      u16[u++] = (uint16_t)(0xDC00u | (v & 0x3FFu));
    }
  }
  map[u] = (uint32_t)n;
  int32_t status = 0;
  void *it = bs_proj_icu.ubrk_open((int32_t)kind, "root", u16, (int32_t)u, &status);
  if (!it || status > 0) {
    if (it) bs_proj_icu.ubrk_close(it);
    goto bad;
  }
  uint64_t count = 0;
  for (;;) {
    int32_t end = bs_proj_icu.ubrk_next(it);
    if (end < 0) break;
    if ((size_t)end <= u) {
      if (out && count < out_cap) out[count] = map[(size_t)end];
      count++;
    }
  }
  bs_proj_icu.ubrk_close(it);
  free(u16);
  free(map);
  return (int64_t)count;
bad:
  free(u16);
  free(map);
  return -1;
}

// Bitmask: 1 = bidi R|AL|AN, 2 = category Cf, 4 = isalnum, 8 = isspace.
static inline int32_t bs_proj_unicode_prop(uint32_t cp) {
  if (cp > 0x10FFFFu) return 0;
  pthread_once(&bs_proj_icu_once, bs_proj_icu_init);
  if (!bs_proj_icu.u_dir || !bs_proj_icu.u_type ||
      !bs_proj_icu.u_isalnum || !bs_proj_icu.u_isspace) {
    return bs_proj_unicode_prop_fallback(cp);
  }
  int32_t c = (int32_t)cp;
  int32_t mask = 0;
  int32_t dir = bs_proj_icu.u_dir(c);
  // ICU UCharDirection: U_RIGHT_TO_LEFT=1, U_ARABIC_NUMBER=5, U_RIGHT_TO_LEFT_ARABIC=13.
  if (dir == 1 || dir == 5 || dir == 13) mask |= 1;
  // ICU UCharCategory: U_FORMAT_CHAR=16.
  if (bs_proj_icu.u_type(c) == 16) mask |= 2;
  if (bs_proj_icu.u_isalnum(c)) mask |= 4;
  if (bs_proj_icu.u_isspace(c)) mask |= 8;
  return mask;
}
