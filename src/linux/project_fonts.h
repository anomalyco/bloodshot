// Linux Fontconfig catalog bridge for src/linux/project_os.c.
// Emits sorted, deduplicated, NUL-delimited UTF-8 (postscript, family, style,
// path) rows matching src/mac/project_os_mac.m, returning the full required
// byte count (including NUL terminators) or -1 on error.
// Include only from src/linux/project_os.c (after project_icu.h).
#pragma once

#include <ctype.h>
#include <fontconfig/fontconfig.h>
#include <ft2build.h>
#include FT_FREETYPE_H
#include <hb-ft.h>
#include <math.h>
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

static inline bool bs_proj_is_last_resort(const char *s) {
  if (!s || !*s) return false;
  static const char needle[] = "lastresort";
  const size_t nlen = sizeof(needle) - 1u;
  for (const char *p = s; *p; p++) {
    if (*p == ' ' || *p == '-' || *p == '_') continue;
    size_t k = 0u;
    const char *q = p;
    while (*q && k < nlen) {
      if (*q == ' ' || *q == '-' || *q == '_') {
        q++;
        continue;
      }
      if ((char)tolower((unsigned char)*q) != needle[k]) break;
      q++;
      k++;
    }
    if (k == nlen) return true;
  }
  return false;
}

// Match a scalable Fontconfig face and open it in FreeType + HarfBuzz.
// Returns 0 on success, 1 if missing/LastResort/no coverage for cp, or -1 on error.
static inline int32_t bs_proj_open_fallback_face(FcConfig *cfg, FT_Library ft, const char *family,
                                                 double size, bool require_cp, uint32_t cp,
                                                 FT_Face *face_out, hb_font_t **hb_out) {
  FcPattern *pat = FcPatternCreate();
  if (!pat) return -1;
  if (!FcPatternAddString(pat, FC_FAMILY, (const FcChar8 *)family) ||
      !FcPatternAddInteger(pat, FC_WEIGHT, FC_WEIGHT_REGULAR) ||
      !FcPatternAddBool(pat, FC_SCALABLE, FcTrue)) {
    FcPatternDestroy(pat);
    return -1;
  }
  if (size > 0.0 && !FcPatternAddDouble(pat, FC_SIZE, size)) {
    FcPatternDestroy(pat);
    return -1;
  }
  if (require_cp) {
    FcCharSet *cs = FcCharSetCreate();
    if (!cs) {
      FcPatternDestroy(pat);
      return -1;
    }
    FcBool added = FcCharSetAddChar(cs, (FcChar32)cp) &&
                   FcPatternAddCharSet(pat, FC_CHARSET, cs);
    FcCharSetDestroy(cs);
    if (!added) {
      FcPatternDestroy(pat);
      return -1;
    }
  }
  if (!FcConfigSubstitute(cfg, pat, FcMatchPattern)) {
    FcPatternDestroy(pat);
    return -1;
  }
  FcDefaultSubstitute(pat);
  FcResult r = FcResultNoMatch;
  FcPattern *match = FcFontMatch(cfg, pat, &r);
  FcPatternDestroy(pat);
  if (!match) return 1;

  const char *fc_ps = bs_proj_fc_str(match, FC_POSTSCRIPT_NAME);
  const char *fc_fam = bs_proj_fc_str(match, FC_FAMILY);
  if (bs_proj_is_last_resort(fc_ps) || bs_proj_is_last_resort(fc_fam)) {
    FcPatternDestroy(match);
    return 1;
  }
  if (require_cp) {
    FcCharSet *mcs = NULL;
    if (FcPatternGetCharSet(match, FC_CHARSET, 0, &mcs) != FcResultMatch || !mcs ||
        !FcCharSetHasChar(mcs, (FcChar32)cp)) {
      FcPatternDestroy(match);
      return 1;
    }
  }
  const char *file = bs_proj_fc_str(match, FC_FILE);
  if (!file[0]) {
    FcPatternDestroy(match);
    return 1;
  }
  int index = 0;
  (void)FcPatternGetInteger(match, FC_INDEX, 0, &index);
  bool had_fc_ps = fc_ps[0] != '\0';
  FT_Face face = NULL;
  FT_Error ferr = FT_New_Face(ft, file, (FT_Long)index, &face);
  FcPatternDestroy(match);
  if (ferr != 0 || !face) return -1;

  const char *ft_ps = FT_Get_Postscript_Name(face);
  if ((!had_fc_ps && (!ft_ps || !ft_ps[0])) || bs_proj_is_last_resort(ft_ps) ||
      bs_proj_is_last_resort(face->family_name)) {
    FT_Done_Face(face);
    return 1;
  }
  // FC_SCALABLE is only a preference in FcFontMatch; reject bitmap-only faces
  // so coverage matches text.c and outline.c, which require scalable outlines.
  if (!FT_IS_SCALABLE(face) || face->units_per_EM == 0) {
    FT_Done_Face(face);
    return 1;
  }
  double pt = size > 0.0 ? size : 16.0;
  if (pt < 1.0) pt = 1.0;
  if (pt > 1024.0) pt = 1024.0;
  if (FT_Set_Char_Size(face, 0, (FT_F26Dot6)lround(pt * 64.0), 72, 72) != 0) {
    FT_Done_Face(face);
    return -1;
  }
  hb_font_t *hb = hb_ft_font_create_referenced(face);
  if (!hb || hb == hb_font_get_empty()) {
    if (hb) hb_font_destroy(hb);
    FT_Done_Face(face);
    return -1;
  }
  *face_out = face;
  *hb_out = hb;
  return 0;
}

static inline int32_t bs_proj_shape_run_ok(hb_font_t *font, hb_buffer_t *buf, const uint8_t *text,
                                           size_t start, size_t end) {
  if (end <= start) return 0;
  size_t len = end - start;
  if (len > (size_t)INT_MAX) return -1;
  hb_buffer_clear_contents(buf);
  hb_buffer_add_utf8(buf, (const char *)(text + start), (int)len, 0u, (int)len);
  if (!hb_buffer_allocation_successful(buf)) return -1;
  hb_buffer_guess_segment_properties(buf);
  hb_shape(font, buf, NULL, 0u);
  if (!hb_buffer_allocation_successful(buf)) return -1;
  unsigned int count = 0u;
  const hb_glyph_info_t *infos = hb_buffer_get_glyph_infos(buf, &count);
  for (unsigned int i = 0u; i < count; i++) {
    if (infos[i].codepoint == 0u) return 2;
  }
  return 0;
}

// Mirrors src/mac/project_os_mac.m: 0 = all glyphs covered without LastResort,
// 1 = missing font / LastResort fallback, 2 = shaped glyph 0 (.notdef), -1 = error.
static inline int32_t bs_proj_font_check_fallback(uint32_t mono, double size,
                                                  const uint8_t *text, uint64_t text_n) {
  if (text_n > (1uLL << 20)) return -1;
  if (text_n > 0u && (!text || memchr(text, 0, (size_t)text_n) != NULL)) return -1;
  if (!isfinite(size) || size < 0.0) return -1;
  size_t n = (size_t)text_n;
  for (size_t i = 0u; i < n;) {
    uint32_t cp = 0u;
    if (!bs_proj_utf8_next(text, n, &i, &cp)) return -1;
  }
  if (n == 0u) return 0;

  FcConfig *cfg = FcConfigGetCurrent();
  if (!cfg) return -1;
  FT_Library ft = NULL;
  if (FT_Init_FreeType(&ft) != 0) return -1;

  const char *family = mono ? "monospace" : "sans-serif";
  FT_Face primary = NULL;
  hb_font_t *hb_primary = NULL;
  FT_Face fallback = NULL;
  hb_font_t *hb_fallback = NULL;
  hb_buffer_t *buf = hb_buffer_create();
  int32_t res = 0;
  if (!buf || !hb_buffer_allocation_successful(buf)) {
    res = -1;
    goto done;
  }
  res = bs_proj_open_fallback_face(cfg, ft, family, size, false, 0u, &primary, &hb_primary);
  if (res != 0) goto done;

  hb_font_t *run_font = NULL;
  size_t run_start = 0u;
  for (size_t i = 0u; i < n;) {
    size_t cp_start = i;
    uint32_t cp = 0u;
    if (!bs_proj_utf8_next(text, n, &i, &cp)) {
      res = -1;
      goto done;
    }
    hb_font_t *want = NULL;
    if (FT_Get_Char_Index(primary, (FT_ULong)cp) != 0u) {
      want = hb_primary;
    } else if (fallback && FT_Get_Char_Index(fallback, (FT_ULong)cp) != 0u) {
      want = hb_fallback;
    } else {
      if (run_font) {
        res = bs_proj_shape_run_ok(run_font, buf, text, run_start, cp_start);
        if (res != 0) goto done;
        run_font = NULL;
      }
      FT_Face next_face = NULL;
      hb_font_t *next_hb = NULL;
      res = bs_proj_open_fallback_face(cfg, ft, family, size, true, cp, &next_face, &next_hb);
      if (res != 0) goto done;
      if (hb_fallback) hb_font_destroy(hb_fallback);
      if (fallback) FT_Done_Face(fallback);
      fallback = next_face;
      hb_fallback = next_hb;
      if (FT_Get_Char_Index(fallback, (FT_ULong)cp) == 0u) {
        res = 2;
        goto done;
      }
      want = hb_fallback;
    }
    if (want != run_font) {
      if (run_font) {
        res = bs_proj_shape_run_ok(run_font, buf, text, run_start, cp_start);
        if (res != 0) goto done;
      }
      run_font = want;
      run_start = cp_start;
    }
  }
  if (run_font) {
    res = bs_proj_shape_run_ok(run_font, buf, text, run_start, n);
  }

done:
  if (buf) hb_buffer_destroy(buf);
  if (hb_fallback) hb_font_destroy(hb_fallback);
  if (fallback) FT_Done_Face(fallback);
  if (hb_primary) hb_font_destroy(hb_primary);
  if (primary) FT_Done_Face(primary);
  FT_Done_FreeType(ft);
  return res;
}
