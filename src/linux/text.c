#define _GNU_SOURCE
#include <fontconfig/fontconfig.h>
#include <fribidi/fribidi.h>
#include <hb-ft.h>
#include FT_TRUETYPE_TABLES_H
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

static _Thread_local FT_Library lib;
static _Thread_local FT_Face faces[256], fallback;
static _Thread_local hb_font_t *hb_faces[256], *hb_fallback;
static _Thread_local char fallback_file[1024], fallback_family[256],
    fallback_ps[128], fallback_spec[1024];
static _Thread_local int fallback_index, fallback_fc_weight;
static _Thread_local uint32_t fallback_weight;
static _Thread_local bool fallback_spec_ready;
static _Thread_local bool project_bound[256];
static bool init(void) { return lib || !FT_Init_FreeType(&lib); }

static bool valid_postscript_name(const char *s, size_t len) {
  if (len == 0 || len > 63)
    return false;
  for (size_t i = 0; i < len; i++) {
    unsigned char b = (unsigned char)s[i];
    if (b < 33 || b > 126)
      return false;
    if (b == '[' || b == ']' || b == '(' || b == ')' || b == '{' || b == '}' ||
        b == '<' || b == '>' || b == '/' || b == '%')
      return false;
  }
  return true;
}

static FT_Face open_face_by_psname(const char *path, const char *want_ps) {
  FT_Face first = NULL;
  if (FT_New_Face(lib, path, 0, &first))
    return NULL;
  if (!want_ps)
    return first;
  FT_Long count = first->num_faces;
  if (count <= 0) {
    FT_Done_Face(first);
    return NULL;
  }
  FT_Face match = NULL;
  for (FT_Long idx = 0; idx < count; idx++) {
    FT_Face cand = idx == 0 ? first : NULL;
    if (idx > 0 && FT_New_Face(lib, path, idx, &cand))
      continue;
    const char *ps = FT_Get_Postscript_Name(cand);
    if (ps && strcmp(ps, want_ps) == 0) {
      if (match) {
        FT_Done_Face(cand);
        FT_Done_Face(match);
        return NULL;
      }
      match = cand;
    } else {
      FT_Done_Face(cand);
    }
  }
  return match;
}

uint32_t bloodshot_font_register_slice(const uint8_t *p, uint64_t n,
                                          uint32_t slot) {
  if (!p || n == 0 || n >= 4096 || memchr(p, 0, n) || slot < 16 ||
      slot >= 256 || project_bound[slot] || !init())
    return 0;
  char name[4096];
  memcpy(name, p, n);
  name[n] = 0;
  const char *want_ps = NULL;
  if (access(name, F_OK) != 0) {
    char *hash = strrchr(name, '#');
    if (hash && !strchr(hash + 1, '/')) {
      size_t ps_len = strlen(hash + 1);
      if (hash == name || !valid_postscript_name(hash + 1, ps_len))
        return 0;
      *hash = 0;
      want_ps = hash + 1;
    }
  }
  FT_Face f = open_face_by_psname(name, want_ps);
  if (!f)
    return 0;
  if (hb_faces[slot]) {
    hb_font_destroy(hb_faces[slot]);
    hb_faces[slot] = NULL;
  }
  if (faces[slot])
    FT_Done_Face(faces[slot]);
  faces[slot] = f;
  return 1;
}
float bs_text_bucket(float pt) {
  unsigned units = lroundf(pt * 16);
  unsigned step = units < 256 ? 1 : units < 512 ? 2 : units < 1024 ? 4 : 8;
  return ((units + step / 2) / step) * step / 16.f;
}
FT_Face bs_linux_face(uint32_t i, float size) {
  if (i >= 256 || !init() || !isfinite(size) || size <= 0 || size > 4096)
    return NULL;
  if (!faces[i] && i <= 10) {
    static const int weights[] = {
        FC_WEIGHT_REGULAR, FC_WEIGHT_MEDIUM,  FC_WEIGHT_SEMIBOLD,
        FC_WEIGHT_BOLD,    FC_WEIGHT_REGULAR, FC_WEIGHT_LIGHT,
        FC_WEIGHT_REGULAR, FC_WEIGHT_REGULAR, FC_WEIGHT_BOLD,
        FC_WEIGHT_REGULAR, FC_WEIGHT_REGULAR};
    FcPattern *p = FcPatternCreate();
    if (!p)
      return NULL;
    FcPatternAddString(p, FC_FAMILY,
                       (const FcChar8 *)(i == 4    ? "monospace"
                                         : i == 10 ? "serif"
                                         : i == 9  ? "Liberation Sans"
                                                   : "sans-serif"));
    FcPatternAddInteger(p, FC_WEIGHT, weights[i]);
    if (i == 7 || i == 8)
      FcPatternAddInteger(p, FC_SLANT, FC_SLANT_ITALIC);
    FcConfigSubstitute(NULL, p, FcMatchPattern);
    FcDefaultSubstitute(p);
    FcResult result;
    FcPattern *match = FcFontMatch(NULL, p, &result);
    FcPatternDestroy(p);
    if (!match)
      return NULL;
    FcChar8 *path;
    int index = 0;
    FcPatternGetInteger(match, FC_INDEX, 0, &index);
    if (FcPatternGetString(match, FC_FILE, 0, &path) == FcResultMatch) {
      FT_Face temp = NULL;
      if (!FT_New_Face(lib, (char *)path, index, &temp))
        faces[i] = temp;
    }
    FcPatternDestroy(match);
  }
  FT_Face f = faces[i];
  return f && f->units_per_EM &&
                 !FT_Set_Char_Size(f, 0, lroundf(bs_text_bucket(size) * 64), 72, 72)
             ? f
             : NULL;
}
uint32_t bloodshot_font_face_known(uint32_t i) {
  return i >= 16 && (i < 256 && faces[i]);
}

// CoreText scales the hhea line box from 16.16 ems. FreeType's active size
// rounds it to device pixels and may instead use the OS/2 line metrics.
static float line_metric(int value, unsigned em, float pt) {
  return (float)(round(value * 65536.0 / em) * (pt / 65536.0));
}

static void registered_metrics(FT_Face f, float pt, float *out) {
  unsigned em = f->units_per_EM;
  if (!em) return;
  const TT_HoriHeader *h = FT_Get_Sfnt_Table(f, ft_sfnt_hhea);
  if (h && h->Ascender > 0 && h->Descender <= 0) {
    out[0] = line_metric(h->Ascender, em, pt);
    out[1] = line_metric(-h->Descender, em, pt);
    out[2] = line_metric(h->Line_Gap, em, pt);
  }
  // Older fonts may omit either height: retain the unhinted H or x then.
  const TT_OS2 *os = FT_Get_Sfnt_Table(f, ft_sfnt_os2);
  if (os && os->version >= 2 && os->version != 0xffff) {
    if (os->sCapHeight > 0) out[3] = os->sCapHeight * pt / em;
    if (os->sxHeight > 0) out[4] = os->sxHeight * pt / em;
  }
}

uint64_t bloodshot_text_metrics_buf(float size, uint32_t i, float *out,
                                       uint64_t n) {
  if (!out || n < 5)
    return 0;
  memset(out, 0, 5 * sizeof(float));
  FT_Face f = bs_linux_face(i, size);
  if (!f)
    return 1;
  FT_Size_Metrics m = f->size->metrics;
  out[0] = m.ascender / 64.f;
  out[1] = -m.descender / 64.f;
  out[2] = fmaxf(0, m.height / 64.f - out[0] - out[1]);
  if (!FT_Load_Char(f, 'H', FT_LOAD_NO_HINTING))
    out[3] = f->glyph->metrics.height / 64.f;
  if (!FT_Load_Char(f, 'x', FT_LOAD_NO_HINTING))
    out[4] = f->glyph->metrics.height / 64.f;
  if (i >= 16) registered_metrics(f, bs_text_bucket(size), out);
  return 1;
}
#include <hb-ot.h>
#include <unicode/utf8.h>

hb_font_t *bs_font(FT_Face f) {
  if (!f)
    return NULL;
  hb_font_t **slot = NULL;
  if (f == fallback) {
    slot = &hb_fallback;
  } else if (f) {
    for (unsigned i = 0; i < 256; i++) {
      if (faces[i] == f) {
        slot = &hb_faces[i];
        break;
      }
    }
  }
  if (slot && *slot)
    return hb_font_reference(*slot);
  hb_face_t *face = hb_ft_face_create_referenced(f);
  hb_font_t *font = hb_font_create(face);
  hb_ot_font_set_funcs(font);
  hb_face_destroy(face);
  if (slot) {
    hb_font_make_immutable(font);
    *slot = hb_font_reference(font);
  }
  return font;
}

static bool has_ot_feature(hb_face_t *face, hb_tag_t table, hb_tag_t want) {
  hb_tag_t tags[32];
  unsigned offset = 0;
  for (;;) {
    unsigned count = 32;
    unsigned total =
        hb_ot_layout_table_get_feature_tags(face, table, offset, &count, tags);
    for (unsigned i = 0; i < count; i++) {
      if (tags[i] == want)
        return true;
    }
    offset += count;
    if (count == 0 || offset >= total)
      return false;
  }
}

void bs_shape(hb_font_t *font, hb_buffer_t *b, uint32_t face) {
  hb_buffer_guess_segment_properties(b);
  hb_feature_t features[] = {{HB_TAG('l', 'i', 'g', 'a'), 0, 0, UINT_MAX},
                             {HB_TAG('c', 'l', 'i', 'g'), 0, 0, UINT_MAX},
                             {HB_TAG('t', 'n', 'u', 'm'), 1, 0, UINT_MAX},
                             {HB_TAG('k', 'e', 'r', 'n'), 0, 0, UINT_MAX}};
  unsigned count = 2;
  if (face == 6) {
    // Fonts without a `tnum` feature (e.g. Liberation Sans) can have equal-width
    // digits in `hmtx` yet still kern digit pairs such as `11` in GPOS; disable
    // kerning there so tabular figures stay fixed-width.
    hb_face_t *hbf = hb_font_get_face(font);
    bool has_tnum =
        has_ot_feature(hbf, HB_OT_TAG_GSUB, HB_TAG('t', 'n', 'u', 'm')) ||
        has_ot_feature(hbf, HB_OT_TAG_GPOS, HB_TAG('t', 'n', 'u', 'm'));
    count = has_tnum ? 3 : 4;
  }
  hb_shape(font, b, features, count);
}

// Keep user fonts, emoji codepoints, and covered glyphs on the primary face.
bool bs_keep_primary(FT_Face primary, uint32_t slot, uint32_t cp) {
  return slot >= 16 || cp >= 0x1f000 || FT_Get_Char_Index(primary, cp) != 0;
}

bool bs_cluster_extend(hb_unicode_funcs_t *uf, uint32_t cp) {
  if (cp == 0x200cu || cp == 0x200du)
    return true;
  hb_unicode_general_category_t cat = hb_unicode_general_category(uf, cp);
  return cat == HB_UNICODE_GENERAL_CATEGORY_NON_SPACING_MARK ||
         cat == HB_UNICODE_GENERAL_CATEGORY_SPACING_MARK ||
         cat == HB_UNICODE_GENERAL_CATEGORY_ENCLOSING_MARK;
}

bool bs_same_subrun(FT_Face primary, FT_Face run_face, bool primary_run,
                    uint32_t slot, uint32_t cp) {
  bool want_primary = bs_keep_primary(primary, slot, cp);
  if (primary_run)
    return want_primary;
  if (want_primary)
    return false;
  return run_face != primary && FT_Get_Char_Index(run_face, cp) != 0;
}

// Choose an outline fallback for a sub-run. Keep user fonts pinned.
FT_Face bs_run_face(FT_Face primary, uint32_t slot, uint32_t cp, float size) {
  if (bs_keep_primary(primary, slot, cp))
    return primary;
  if (!fallback || !FT_Get_Char_Index(fallback, cp)) {
    FcPattern *p = FcPatternCreate();
    FcCharSet *cs = FcCharSetCreate();
    if (!p || !cs) {
      if (cs)
        FcCharSetDestroy(cs);
      if (p)
        FcPatternDestroy(p);
      return primary;
    }
    FcCharSetAddChar(cs, cp);
    FcPatternAddCharSet(p, FC_CHARSET, cs);
    FcCharSetDestroy(cs);
    FcPatternAddBool(p, FC_SCALABLE, FcTrue);
    FcConfigSubstitute(NULL, p, FcMatchPattern);
    FcDefaultSubstitute(p);
    FcResult r;
    FcPattern *match = FcFontMatch(NULL, p, &r);
    FcPatternDestroy(p);
    if (!match)
      return primary;
    FcChar8 *file;
    int index = 0;
    FcPatternGetInteger(match, FC_INDEX, 0, &index);
    FT_Face temp = NULL;
    if (FcPatternGetString(match, FC_FILE, 0, &file) == FcResultMatch &&
        !FT_New_Face(lib, (char *)file, index, &temp)) {
      // FcFontMatch treats FC_CHARSET and FC_SCALABLE as preferences, not hard
      // filters; keep primary (and any cached fallback) when temp lacks cp.
      if (!FT_IS_SCALABLE(temp) || !temp->units_per_EM ||
          !FT_Get_Char_Index(temp, cp)) {
        FT_Done_Face(temp);
        FcPatternDestroy(match);
        return primary;
      }
      if (hb_fallback) {
        hb_font_destroy(hb_fallback);
        hb_fallback = NULL;
      }
      if (fallback)
        FT_Done_Face(fallback);
      fallback = temp;
      size_t flen = strlen((const char *)file);
      if (flen < sizeof(fallback_file))
        memcpy(fallback_file, file, flen + 1);
      else
        fallback_file[0] = 0;
      fallback_index = index;
      fallback_fc_weight = FC_WEIGHT_REGULAR;
      FcPatternGetInteger(match, FC_WEIGHT, 0, &fallback_fc_weight);
      FcChar8 *fam = NULL, *ps = NULL;
      fallback_family[0] = 0;
      if (FcPatternGetString(match, FC_FAMILY, 0, &fam) == FcResultMatch &&
          fam && strlen((const char *)fam) < sizeof(fallback_family))
        snprintf(fallback_family, sizeof(fallback_family), "%s",
                 (const char *)fam);
      const char *ps_str =
          (FcPatternGetString(match, FC_POSTSCRIPT_NAME, 0, &ps) ==
               FcResultMatch &&
           ps)
              ? (const char *)ps
              : FT_Get_Postscript_Name(temp);
      fallback_ps[0] = 0;
      if (ps_str && strlen(ps_str) < sizeof(fallback_ps))
        snprintf(fallback_ps, sizeof(fallback_ps), "%s", ps_str);
      fallback_spec[0] = 0;
      fallback_weight = 0;
      fallback_spec_ready = false;
    }
    FcPatternDestroy(match);
  }
  if (!fallback || !FT_IS_SCALABLE(fallback) || !fallback->units_per_EM ||
      !FT_Get_Char_Index(fallback, cp) ||
      FT_Set_Char_Size(fallback, 0, lroundf(bs_text_bucket(size) * 64), 72, 72))
    return primary;
  return fallback;
}

static int next_cluster(const uint8_t *s, int len, int pos,
                        hb_unicode_funcs_t *uf, uint32_t *base_cp) {
  UChar32 cp;
  U8_NEXT(s, pos, len, cp);
  *base_cp = (uint32_t)cp;
  while (pos < len) {
    int probe = pos;
    U8_NEXT(s, probe, len, cp);
    if (!bs_cluster_extend(uf, (uint32_t)cp))
      break;
    pos = probe;
  }
  return pos;
}

static int prev_cluster(const uint8_t *s, int len, int end,
                        hb_unicode_funcs_t *uf, uint32_t *base_cp) {
  int pos = end;
  UChar32 cp;
  for (;;) {
    while (pos > 0 && (s[--pos] & 0xc0u) == 0x80u) {
    }
    int probe = pos;
    U8_NEXT(s, probe, len, cp);
    if (pos == 0 || !bs_cluster_extend(uf, (uint32_t)cp))
      break;
  }
  *base_cp = (uint32_t)cp;
  return pos;
}

static hb_direction_t run_direction(const uint8_t *s, int lo, int hi,
                                    hb_unicode_funcs_t *uf,
                                    hb_direction_t fallback) {
  for (int pos = lo; pos < hi;) {
    UChar32 cp;
    U8_NEXT(s, pos, hi, cp);
    hb_script_t sc = hb_unicode_script(uf, (uint32_t)cp);
    if (sc != HB_SCRIPT_COMMON && sc != HB_SCRIPT_INHERITED &&
        sc != HB_SCRIPT_UNKNOWN && sc != HB_SCRIPT_INVALID) {
      hb_direction_t dir = hb_script_get_horizontal_direction(sc);
      return HB_DIRECTION_IS_VALID(dir) ? dir : fallback;
    }
  }
  return fallback;
}

static bool shape_span(const uint8_t *s, int len, int lo, int hi, bool rtl,
                       FT_Face primary, uint32_t i, float size, double pt,
                       hb_buffer_t *b, hb_unicode_funcs_t *uf, double *x,
                       double bounds[4], float *offsets, uint64_t cap) {
  int cursor = rtl ? hi : lo;
  // Shape and consume each same-face sub-run immediately: bs_run_face caches
  // a single thread-local fallback face and frees the previous one on miss.
  while (rtl ? cursor > lo : cursor < hi) {
    uint32_t lead;
    int sub_lo, sub_hi;
    if (rtl) {
      sub_hi = cursor;
      sub_lo = prev_cluster(s, hi, cursor, uf, &lead);
      if (sub_lo < lo) {
        int probe = lo;
        UChar32 c;
        U8_NEXT(s, probe, hi, c);
        lead = (uint32_t)c;
        sub_lo = lo;
      }
    } else {
      sub_lo = cursor;
      sub_hi = next_cluster(s, hi, cursor, uf, &lead);
    }
    bool primary_run = bs_keep_primary(primary, i, lead);
    FT_Face f = primary_run ? primary : bs_run_face(primary, i, lead, size);
    if (rtl) {
      while (sub_lo > lo) {
        uint32_t cp;
        int base = prev_cluster(s, hi, sub_lo, uf, &cp);
        if (base < lo) {
          int probe = lo;
          UChar32 c;
          U8_NEXT(s, probe, hi, c);
          cp = (uint32_t)c;
          base = lo;
        }
        if (!bs_same_subrun(primary, f, primary_run, i, cp))
          break;
        sub_lo = base;
      }
      cursor = sub_lo;
    } else {
      while (sub_hi < hi) {
        uint32_t cp;
        int end = next_cluster(s, hi, sub_hi, uf, &cp);
        if (!bs_same_subrun(primary, f, primary_run, i, cp))
          break;
        sub_hi = end;
      }
      cursor = sub_hi;
    }
    if (!f || !f->units_per_EM)
      continue;
    hb_buffer_reset(b);
    hb_buffer_add_utf8(b, (const char *)s, len, sub_lo, sub_hi - sub_lo);
    if (!hb_buffer_allocation_successful(b))
      return false;
    hb_buffer_set_direction(b, rtl ? HB_DIRECTION_RTL : HB_DIRECTION_LTR);
    hb_font_t *font = bs_font(f);
    double scale = pt / f->units_per_EM;
    bs_shape(font, b, i);
    if (!hb_buffer_allocation_successful(b)) {
      hb_font_destroy(font);
      return false;
    }
    unsigned count;
    hb_glyph_info_t *info = hb_buffer_get_glyph_infos(b, &count);
    hb_glyph_position_t *pos = hb_buffer_get_glyph_positions(b, NULL);
    bool sub_rtl = HB_DIRECTION_IS_BACKWARD(hb_buffer_get_direction(b));
    for (unsigned k = 0; k < count; k++) {
      hb_glyph_extents_t box;
      if (bounds && hb_font_get_glyph_extents(font, info[k].codepoint, &box) &&
          box.width && box.height) {
        double a = *x + (box.x_bearing + pos[k].x_offset) * scale,
               y = (box.y_bearing + pos[k].y_offset) * scale;
        bounds[0] = fmin(bounds[0], a);
        bounds[1] = fmax(bounds[1], a + box.width * scale);
        bounds[2] = fmax(bounds[2], y);
        bounds[3] = fmin(bounds[3], y + box.height * scale);
      }
      double width = pos[k].x_advance * scale;
      if (offsets && (!k || info[k - 1].cluster != info[k].cluster)) {
        unsigned next = k + 1;
        while (next < count && info[next].cluster == info[k].cluster)
          next++;
        double adv = width;
        for (unsigned m = k + 1; m < next; m++)
          adv += pos[m].x_advance * scale;
        unsigned end = sub_rtl ? (k ? info[k - 1].cluster : (unsigned)sub_hi)
                               : (next < count ? info[next].cluster
                                               : (unsigned)sub_hi);
        for (unsigned j = info[k].cluster; j < end && j < cap; j++)
          offsets[j] = sub_rtl ? *x + adv : *x;
      }
      *x += width;
    }
    hb_font_destroy(font);
  }
  return true;
}

#include "text_bidi.h"

static float shape(const uint8_t *s, uint64_t n, float size, uint32_t i,
                   float *ink, float *offsets, uint64_t cap, bool *oom) {
  FT_Face primary = bs_linux_face(i, size);
  if (!primary || !s || !n || n > 1048576)
    return 0;
  int len = (int)n;
  bool has_bidi = false;
  for (int j = 0; j < len;) {
    UChar32 cp;
    U8_NEXT(s, j, len, cp);
    if (cp < 0)
      return 0;
    if (!has_bidi && bs_needs_bidi_cp((uint32_t)cp))
      has_bidi = true;
  }
  hb_buffer_t *b = hb_buffer_create();
  if (!b || !hb_buffer_allocation_successful(b)) {
    if (b)
      hb_buffer_destroy(b);
    if (oom)
      *oom = true;
    return 0;
  }
  hb_unicode_funcs_t *uf = hb_unicode_funcs_get_default();
  double pt = (double)bs_text_bucket(size);
  double x = 0;
  double bounds[4] = {INFINITY, -INFINITY, -INFINITY, INFINITY};
  double *bp = ink ? bounds : NULL;
  bool ok = has_bidi
                ? bs_shape_bidi(s, len, primary, i, size, pt, b, uf, &x, bp,
                                offsets, cap)
                : shape_span(s, len, 0, len, false, primary, i, size, pt, b, uf,
                             &x, bp, offsets, cap);
  hb_buffer_destroy(b);
  if (!ok) {
    if (oom)
      *oom = true;
    return 0;
  }
  if (ink && isfinite(bounds[0])) {
    ink[0] = bounds[0];
    ink[1] = bounds[3];
    ink[2] = bounds[1] - bounds[0];
    ink[3] = bounds[2] - bounds[3];
  }
  return x;
}

uint64_t bloodshot_face_table(uint32_t slot, float *adv, uint64_t na,
                                 uint32_t *keys, uint64_t nk, float *kern,
                                 uint64_t np, float *caret, uint64_t nc) {
  if (!bloodshot_font_face_known(slot) || !adv || na < 99)
    return 0;
  memset(adv, 0, 99 * sizeof(float));
  FT_Face f = bs_linux_face(slot, 1000);
  if (!f)
    return 0;
  static const uint32_t extra[] = {0x2014, 0xb7, 0x2192, 0x2026};
  uint32_t cp[99];
  for (unsigned i = 0; i < 99; i++)
    cp[i] = i < 95 ? 32 + i : extra[i - 95];
  hb_font_t *font = bs_font(f);
  hb_buffer_t *b = hb_buffer_create();
  if (!b || !hb_buffer_allocation_successful(b)) {
    if (b)
      hb_buffer_destroy(b);
    hb_font_destroy(font);
    return 0;
  }
  uint64_t pairs = 0;
  float em = 1.f / f->units_per_EM;
  for (int left = -1; left < 99; left++)
    for (unsigned right = 0; right < 99; right++) {
      hb_buffer_reset(b);
      hb_buffer_set_content_type(b, HB_BUFFER_CONTENT_TYPE_UNICODE);
      if (left >= 0)
        hb_buffer_add(b, cp[left], 0);
      hb_buffer_add(b, cp[right], 1);
      if (!hb_buffer_allocation_successful(b)) {
        hb_buffer_destroy(b);
        hb_font_destroy(font);
        return 0;
      }
      bs_shape(font, b, slot);
      if (!hb_buffer_allocation_successful(b)) {
        hb_buffer_destroy(b);
        hb_font_destroy(font);
        return 0;
      }
      unsigned n;
      hb_glyph_position_t *p = hb_buffer_get_glyph_positions(b, &n);
      if (!n)
        continue;
      if (left < 0) {
        adv[right] = p[0].x_advance * em;
        continue;
      }
      float edge = p[0].x_advance * em - adv[left];
      float delta = edge + (n > 1 ? p[1].x_advance * em : 0) - adv[right];
      if (fabsf(delta) < .00001f && fabsf(edge) < .00001f)
        continue;
      if (keys && caret && kern && pairs < nk && pairs < np && pairs < nc) {
        keys[pairs] = left * 128 + right;
        caret[pairs] = edge;
        kern[pairs] = delta;
      }
      pairs++;
    }
  hb_buffer_destroy(b);
  hb_font_destroy(font);
  return pairs + 1;
}
float bloodshot_text_advance(const uint8_t *s, uint64_t n, float size,
                                uint32_t i) {
  return shape(s, n, size, i, NULL, NULL, 0, NULL);
}
uint64_t bloodshot_text_ink_buf(const uint8_t *s, uint64_t n, float size,
                                   uint32_t i, float *out, uint64_t cap) {
  if (!out || cap < 4)
    return 0;
  memset(out, 0, sizeof(float) * 4);
  bool oom = false;
  shape(s, n, size, i, out, NULL, 0, &oom);
  return oom ? 0 : 1;
}
uint64_t bloodshot_text_offsets(const uint8_t *s, uint64_t n, float size,
                                   uint32_t i, float *out, uint64_t cap) {
  if (!isfinite(size) || !(size > 0.0f) || n > 1048576 || (n && !s))
    return 0;
  if (n == 0) {
    if (!out)
      return 1;
    if (cap == 0)
      return 0;
    out[0] = 0.0f;
    return 1;
  }
  uint64_t count = 1;
  int len = (int)n;
  for (int pos = 0; pos < len;) {
    UChar32 cp;
    U8_NEXT(s, pos, len, cp);
    if (cp < 0)
      return 0;
    count++;
  }
  if (!bs_linux_face(i, size))
    return 0;
  if (!out)
    return count;
  if (cap < count)
    return 0;
  float *bytes = calloc(n + 1, sizeof(float));
  if (!bytes)
    return 0;
  bool oom = false;
  float width = shape(s, n, size, i, NULL, bytes, n, &oom);
  if (oom) {
    free(bytes);
    return 0;
  }
  size_t j = 0;
  for (size_t k = 0; k < n; k++)
    if ((s[k] & 192) != 128)
      out[j++] = bytes[k];
  out[j] = width;
  free(bytes);
  return count;
}

#include "project_type.h"
