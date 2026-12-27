// Windows ICU bridge for src/win/project_os.c: Unicode break iteration and
// character properties loaded once from System32 (icu.dll on Windows 10 1903+,
// falling back to icuuc.dll on Windows 10 1703+). Mirrors src/mac/project_os_mac.m
// without adding a link-time ICU dependency. Include only from src/win/project_os.c.
#pragma once

#if !defined(_WIN32)
#error "src/win/project_icu.h is Windows-only"
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef void *(*bs_ubrk_open_fn)(int32_t, const char *, const uint16_t *, int32_t, int32_t *);
typedef int32_t (*bs_ubrk_next_fn)(void *);
typedef void (*bs_ubrk_close_fn)(void *);
typedef int32_t (*bs_u_dir_fn)(int32_t);
typedef int8_t (*bs_u_type_fn)(int32_t);
typedef int8_t (*bs_u_bool_fn)(int32_t);

static INIT_ONCE bs_proj_icu_once = INIT_ONCE_STATIC_INIT;
static bs_ubrk_open_fn bs_ubrk_open = NULL;
static bs_ubrk_next_fn bs_ubrk_next = NULL;
static bs_ubrk_close_fn bs_ubrk_close = NULL;
static bs_u_dir_fn bs_u_dir = NULL;
static bs_u_type_fn bs_u_type = NULL;
static bs_u_bool_fn bs_u_isalnum = NULL;
static bs_u_bool_fn bs_u_isspace = NULL;

static BOOL CALLBACK bs_proj_icu_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
  (void)once;
  (void)param;
  (void)ctx;
  HMODULE dll = LoadLibraryExW(L"icu.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!dll) dll = LoadLibraryExW(L"icuuc.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!dll) return TRUE;
  bs_ubrk_open = (bs_ubrk_open_fn)(void *)GetProcAddress(dll, "ubrk_open");
  bs_ubrk_next = (bs_ubrk_next_fn)(void *)GetProcAddress(dll, "ubrk_next");
  bs_ubrk_close = (bs_ubrk_close_fn)(void *)GetProcAddress(dll, "ubrk_close");
  bs_u_dir = (bs_u_dir_fn)(void *)GetProcAddress(dll, "u_charDirection");
  bs_u_type = (bs_u_type_fn)(void *)GetProcAddress(dll, "u_charType");
  bs_u_isalnum = (bs_u_bool_fn)(void *)GetProcAddress(dll, "u_isalnum");
  bs_u_isspace = (bs_u_bool_fn)(void *)GetProcAddress(dll, "u_isUWhiteSpace");
  return TRUE;
}

static inline int64_t bs_proj_ubrk(uint32_t kind, const uint8_t *text, uint64_t text_n,
                                   uint32_t *out, uint64_t out_cap) {
  if (!InitOnceExecuteOnce(&bs_proj_icu_once, bs_proj_icu_init, NULL, NULL)) return -1;
  if (!bs_ubrk_open || !bs_ubrk_next || !bs_ubrk_close) return -1;
  if (text_n == 0) return 0;
  if (!text || text_n > (16uLL << 20)) return -1;
  size_t n = (size_t)text_n;
  uint16_t *u16 = (uint16_t *)malloc((n + 1u) * sizeof(uint16_t));
  uint32_t *map = (uint32_t *)malloc((n + 2u) * sizeof(uint32_t));
  if (!u16 || !map) {
    free(u16);
    free(map);
    return -1;
  }
  size_t i = 0, u = 0;
  while (i < n) {
    uint8_t b0 = text[i];
    uint32_t cp = 0;
    size_t step = 1;
    if (b0 < 0x80u) {
      cp = b0;
      step = 1;
    } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < n && (text[i + 1u] & 0xC0u) == 0x80u) {
      cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(text[i + 1u] & 0x3Fu);
      if (cp < 0x80u) goto bad;
      step = 2;
    } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < n && (text[i + 1u] & 0xC0u) == 0x80u &&
               (text[i + 2u] & 0xC0u) == 0x80u) {
      cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(text[i + 1u] & 0x3Fu) << 6) |
           (uint32_t)(text[i + 2u] & 0x3Fu);
      if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) goto bad;
      step = 3;
    } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < n && (text[i + 1u] & 0xC0u) == 0x80u &&
               (text[i + 2u] & 0xC0u) == 0x80u && (text[i + 3u] & 0xC0u) == 0x80u) {
      cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(text[i + 1u] & 0x3Fu) << 12) |
           ((uint32_t)(text[i + 2u] & 0x3Fu) << 6) | (uint32_t)(text[i + 3u] & 0x3Fu);
      if (cp < 0x10000u || cp > 0x10FFFFu) goto bad;
      step = 4;
    } else {
      goto bad;
    }
    if (cp <= 0xFFFFu) {
      map[u] = (uint32_t)i;
      u16[u++] = (uint16_t)cp;
    } else {
      uint32_t v = cp - 0x10000u;
      map[u] = (uint32_t)i;
      u16[u++] = (uint16_t)(0xD800u | (v >> 10));
      map[u] = (uint32_t)i;
      u16[u++] = (uint16_t)(0xDC00u | (v & 0x3FFu));
    }
    i += step;
  }
  map[u] = (uint32_t)n;
  int32_t status = 0;
  void *it = bs_ubrk_open((int32_t)kind, "root", u16, (int32_t)u, &status);
  if (!it || status > 0) {
    if (it) bs_ubrk_close(it);
    goto bad;
  }
  uint64_t count = 0;
  for (;;) {
    int32_t end = bs_ubrk_next(it);
    if (end < 0) break;
    if ((size_t)end <= u) {
      if (out && count < out_cap) out[count] = map[(size_t)end];
      count++;
    }
  }
  bs_ubrk_close(it);
  free(u16);
  free(map);
  return (int64_t)count;
bad:
  free(u16);
  free(map);
  return -1;
}

// Bitmask: 1 = bidi R|AL|AN, 2 = category Cf, 4 = isalnum, 8 = isspace; -1 = unsupported.
static inline int32_t bs_proj_unicode_prop(uint32_t cp) {
  if (!InitOnceExecuteOnce(&bs_proj_icu_once, bs_proj_icu_init, NULL, NULL)) return -1;
  if (!bs_u_dir || !bs_u_type || !bs_u_isalnum || !bs_u_isspace) return -1;
  if (cp > 0x10FFFFu) return 0;
  int32_t c = (int32_t)cp;
  int32_t mask = 0;
  int32_t dir = bs_u_dir(c);
  // ICU UCharDirection: U_RIGHT_TO_LEFT=1, U_ARABIC_NUMBER=5, U_RIGHT_TO_LEFT_ARABIC=13.
  if (dir == 1 || dir == 5 || dir == 13) mask |= 1;
  // ICU UCharCategory: U_FORMAT_CHAR=16.
  if (bs_u_type(c) == 16) mask |= 2;
  if (bs_u_isalnum(c)) mask |= 4;
  if (bs_u_isspace(c)) mask |= 8;
  return mask;
}
