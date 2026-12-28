// Linux Fontconfig catalog bridge for src/linux/project_os.c.
// Emits sorted, deduplicated, NUL-delimited UTF-8 (postscript, family, style,
// path) rows matching src/mac/project_os_mac.m, returning the full required
// byte count (including NUL terminators) or -1 on error.
// Include only from src/linux/project_os.c (after project_icu.h).
#pragma once

#include <fontconfig/fontconfig.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const char *ps;
  const char *family;
  const char *style;
  const char *path;
} BsProjFontRow;

static int bs_proj_font_row_cmp(const void *pa, const void *pb) {
  const BsProjFontRow *a = (const BsProjFontRow *)pa;
  const BsProjFontRow *b = (const BsProjFontRow *)pb;
  int c = strcmp(a->ps, b->ps);
  if (c != 0) return c;
  c = strcmp(a->family, b->family);
  if (c != 0) return c;
  c = strcmp(a->style, b->style);
  if (c != 0) return c;
  return strcmp(a->path, b->path);
}

static inline const char *bs_proj_fc_str(const FcPattern *pat, const char *obj) {
  FcChar8 *val = NULL;
  if (FcPatternGetString(pat, obj, 0, &val) == FcResultMatch && val) {
    return (const char *)val;
  }
  return "";
}

static inline bool bs_proj_append_cstr(const char *s, uint8_t *out, uint64_t cap, uint64_t *pos) {
  size_t len = s ? strlen(s) : 0u;
  if ((uint64_t)len > (uint64_t)INT64_MAX - 1u) return false;
  uint64_t n = (uint64_t)len + 1u;
  if (n > (uint64_t)INT64_MAX - *pos) return false;
  if (out && *pos <= cap && n <= cap - *pos) {
    if (len > 0u) memcpy(out + *pos, s, len);
    out[*pos + len] = 0u;
  }
  *pos += n;
  return true;
}

static inline int64_t bs_proj_fonts_list(uint8_t *out, uint64_t cap) {
  if (!out && cap > 0u) return -1;
  FcConfig *cfg = FcConfigGetCurrent();
  if (!cfg) return -1;
  FcPattern *pat = FcPatternCreate();
  if (!pat) return -1;
  FcObjectSet *os =
      FcObjectSetBuild(FC_POSTSCRIPT_NAME, FC_FAMILY, FC_STYLE, FC_FILE, (char *)NULL);
  if (!os) {
    FcPatternDestroy(pat);
    return -1;
  }
  FcFontSet *fs = FcFontList(cfg, pat, os);
  FcObjectSetDestroy(os);
  FcPatternDestroy(pat);
  if (!fs) return -1;
  if (fs->nfont <= 0) {
    FcFontSetDestroy(fs);
    return 0;
  }

  BsProjFontRow *rows = (BsProjFontRow *)calloc((size_t)fs->nfont, sizeof(*rows));
  if (!rows) {
    FcFontSetDestroy(fs);
    return -1;
  }
  size_t nrows = 0;
  for (int i = 0; i < fs->nfont; i++) {
    const FcPattern *fp = fs->fonts[i];
    if (!fp) continue;
    BsProjFontRow row = {
        .ps = bs_proj_fc_str(fp, FC_POSTSCRIPT_NAME),
        .family = bs_proj_fc_str(fp, FC_FAMILY),
        .style = bs_proj_fc_str(fp, FC_STYLE),
        .path = bs_proj_fc_str(fp, FC_FILE),
    };
    if (!bs_proj_utf8_valid_cstr(row.ps) || !bs_proj_utf8_valid_cstr(row.family) ||
        !bs_proj_utf8_valid_cstr(row.style) || !bs_proj_utf8_valid_cstr(row.path)) {
      continue;
    }
    rows[nrows++] = row;
  }
  if (nrows > 1u) {
    qsort(rows, nrows, sizeof(*rows), bs_proj_font_row_cmp);
  }

  uint64_t pos = 0;
  bool ok = true;
  for (size_t i = 0; i < nrows; i++) {
    if (i > 0u && bs_proj_font_row_cmp(&rows[i - 1u], &rows[i]) == 0) continue;
    if (!bs_proj_append_cstr(rows[i].ps, out, cap, &pos) ||
        !bs_proj_append_cstr(rows[i].family, out, cap, &pos) ||
        !bs_proj_append_cstr(rows[i].style, out, cap, &pos) ||
        !bs_proj_append_cstr(rows[i].path, out, cap, &pos)) {
      ok = false;
      break;
    }
  }
  free(rows);
  FcFontSetDestroy(fs);
  return ok ? (int64_t)pos : -1;
}
