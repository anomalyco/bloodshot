// Private Fontconfig fallback-face and UI text-measurement helpers for text_bidi.h.
#pragma once

// Match pkg/ui/linux/text_linux.c's fc_weight mapping (0..3).
static int bs_ui_fc_weight(uint32_t w) {
  return w == 0   ? FC_WEIGHT_REGULAR
         : w == 1 ? FC_WEIGHT_MEDIUM
         : w == 2 ? FC_WEIGHT_SEMIBOLD
                  : FC_WEIGHT_BOLD;
}

static uint32_t bs_ui_weight_from_fc(int fc_w) {
  if (fc_w >= FC_WEIGHT_BOLD)
    return 3u;
  if (fc_w >= FC_WEIGHT_SEMIBOLD)
    return 2u;
  if (fc_w >= FC_WEIGHT_MEDIUM)
    return 1u;
  return 0u;
}

static bool bs_ui_fc_name_matches(FcPattern *m, const char *object,
                                  const char *want) {
  FcChar8 *got = NULL;
  for (int i = 0; FcPatternGetString(m, object, i, &got) == FcResultMatch;
       i++) {
    if (got && strcasecmp((const char *)got, want) == 0)
      return true;
  }
  return false;
}

// Mirror pkg/ui/linux/text_linux.c's exact fc_find lookup to verify that a
// non-path spec resolves to the exact (want_file, want_index) collection face.
static bool bs_ui_fc_probe(const char *object, const char *name, uint32_t w,
                           const char *want_file, int want_index,
                           bool *any_hit) {
  *any_hit = false;
  FcPattern *pat = FcPatternCreate();
  if (!pat)
    return false;
  FcPatternAddString(pat, object, (const FcChar8 *)name);
  FcPatternAddInteger(pat, FC_WEIGHT, bs_ui_fc_weight(w));
  FcConfigSubstitute(NULL, pat, FcMatchPattern);
  FcDefaultSubstitute(pat);
  FcResult res = FcResultNoMatch;
  FcPattern *m = FcFontMatch(NULL, pat, &res);
  FcPatternDestroy(pat);
  if (!m)
    return false;
  bool exact = false;
  FcChar8 *file = NULL;
  int index = 0;
  if (FcPatternGetString(m, FC_FILE, 0, &file) == FcResultMatch && file &&
      bs_ui_fc_name_matches(m, object, name)) {
    *any_hit = true;
    if (FcPatternGetInteger(m, FC_INDEX, 0, &index) != FcResultMatch)
      index = 0;
    exact = (index == want_index && strcmp((const char *)file, want_file) == 0);
  }
  FcPatternDestroy(m);
  return exact;
}

// Resolve a spec accepted by pkg/ui's ui_text_register_face for the cached
// thread-local fallback face. Paths open index 0 directly; collection members
// (index > 0) require a family or PostScript name that selects the same face.
static bool bs_ensure_fallback_spec(void) {
  if (fallback_spec_ready)
    return fallback_spec[0] != 0;
  fallback_spec_ready = true;
  fallback_spec[0] = 0;
  fallback_weight = 0;
  if (!fallback_file[0])
    return false;
  if (fallback_index == 0 && strchr(fallback_file, '/')) {
    size_t n = strlen(fallback_file);
    memcpy(fallback_spec, fallback_file, n + 1);
    return true;
  }
  uint32_t w = bs_ui_weight_from_fc(fallback_fc_weight);
  if (fallback_family[0] && !strchr(fallback_family, '/')) {
    bool hit = false;
    if (bs_ui_fc_probe(FC_FAMILY, fallback_family, w, fallback_file,
                       fallback_index, &hit)) {
      snprintf(fallback_spec, sizeof(fallback_spec), "%s", fallback_family);
      fallback_weight = w;
      return true;
    }
  }
  if (fallback_ps[0] && !strchr(fallback_ps, '/')) {
    bool fam_hit = false, ps_hit = false;
    if (bs_ui_fc_probe(FC_FAMILY, fallback_ps, w, fallback_file, fallback_index,
                       &fam_hit) ||
        (!fam_hit && bs_ui_fc_probe(FC_POSTSCRIPT_NAME, fallback_ps, w,
                                    fallback_file, fallback_index, &ps_hit))) {
      snprintf(fallback_spec, sizeof(fallback_spec), "%s", fallback_ps);
      fallback_weight = w;
      return true;
    }
  }
  return false;
}

// Match pkg/ui/linux/text_linux.c's single-line baseline offset from the
// vertical center of TextRun.rect (in physical pixels).
static float bs_ui_baseline_mid_px(FT_Face face, bool trim_cap) {
  if (trim_cap) {
    float cap_px = 0.0f;
    const TT_OS2 *os2 = (const TT_OS2 *)FT_Get_Sfnt_Table(face, FT_SFNT_OS2);
    if (os2 && os2->version >= 2u && os2->version != 0xFFFFu &&
        os2->sCapHeight > 0 && face->units_per_EM > 0u) {
      cap_px =
          (float)FT_MulFix(os2->sCapHeight, face->size->metrics.y_scale) / 64.f;
    }
    if (!(cap_px > 0.0f)) {
      FT_UInt h_gid = FT_Get_Char_Index(face, 'H');
      if (h_gid != 0u &&
          FT_Load_Glyph(face, h_gid, FT_LOAD_DEFAULT | FT_LOAD_TARGET_LIGHT) ==
              0) {
        if (face->glyph->metrics.horiBearingY > 0)
          cap_px = (float)face->glyph->metrics.horiBearingY / 64.0f;
        else if (face->glyph->metrics.height > 0)
          cap_px = (float)face->glyph->metrics.height / 64.0f;
      }
    }
    if (cap_px > 0.0f)
      return 0.5f * cap_px;
  }
  float asc = (float)face->size->metrics.ascender / 64.0f;
  float desc = -(float)face->size->metrics.descender / 64.0f;
  return 0.5f * (asc - desc);
}

static FT_Face bs_ui_fc_open_family(const char *name, bool exact) {
  FcPattern *pat = FcPatternCreate();
  if (!pat)
    return NULL;
  FcPatternAddString(pat, FC_FAMILY, (const FcChar8 *)name);
  FcPatternAddInteger(pat, FC_WEIGHT, FC_WEIGHT_REGULAR);
  FcConfigSubstitute(NULL, pat, FcMatchPattern);
  FcDefaultSubstitute(pat);
  FcResult res = FcResultNoMatch;
  FcPattern *m = FcFontMatch(NULL, pat, &res);
  FcPatternDestroy(pat);
  if (!m)
    return NULL;
  FT_Face face = NULL;
  FcChar8 *file = NULL;
  int index = 0;
  if (FcPatternGetString(m, FC_FILE, 0, &file) == FcResultMatch && file &&
      (!exact || bs_ui_fc_name_matches(m, FC_FAMILY, name))) {
    if (FcPatternGetInteger(m, FC_INDEX, 0, &index) != FcResultMatch)
      index = 0;
    if (FT_New_Face(lib, (const char *)file, index, &face) != 0)
      face = NULL;
  }
  FcPatternDestroy(m);
  return face;
}

// Mirror pkg/ui/linux/text_linux.c's single static fallback face (ui_text_create:
// DejaVu Sans, else Noto Sans, else sans-serif) without clobbering bs_run_face's
// thread-local fallback or faces[0]'s active char size.
static FT_Face bs_ui_static_fallback(uint32_t px_q4) {
  static _Thread_local FT_Face fb = NULL;
  static _Thread_local bool ready = false;
  if (!ready) {
    ready = true;
    if (init()) {
      fb = bs_ui_fc_open_family("DejaVu Sans", true);
      if (!fb)
        fb = bs_ui_fc_open_family("Noto Sans", true);
      if (!fb)
        fb = bs_ui_fc_open_family("sans-serif", false);
    }
  }
  if (!fb || FT_Set_Char_Size(fb, 0, (FT_F26Dot6)(px_q4 * 16u), 72, 72) != 0)
    return NULL;
  return fb;
}

// Match pkg/ui/linux/text_linux.c's HarfBuzz + FreeType advance (in points),
// including its static fallback substitution for any glyph with gid == 0 (e.g.
// pinned user faces >= 16 or sub-runs whose FC_CHARSET spec could not resolve).
static float bs_ui_measure_face(hb_font_t *hb, hb_buffer_t *buf, uint32_t px_q4,
                                float sc, const uint8_t *seg, int seg_len) {
  hb_buffer_clear_contents(buf);
  hb_buffer_add_utf8(buf, (const char *)seg, seg_len, 0, seg_len);
  hb_buffer_guess_segment_properties(buf);
  hb_shape(hb, buf, NULL, 0);
  if (!hb_buffer_allocation_successful(buf))
    return -1.0f;
  unsigned count = 0;
  const hb_glyph_info_t *info = hb_buffer_get_glyph_infos(buf, &count);
  const hb_glyph_position_t *pos = hb_buffer_get_glyph_positions(buf, &count);
  float w_px = 0.0f;
  FT_Face fb = NULL;
  bool fb_loaded = false;
  for (unsigned k = 0; k < count; k++) {
    float adv = (float)pos[k].x_advance / 64.0f;
    if (info[k].codepoint == 0 && (int)info[k].cluster < seg_len) {
      int at = (int)info[k].cluster;
      UChar32 cp;
      U8_NEXT(seg, at, seg_len, cp);
      if (cp > 0) {
        if (!fb_loaded) {
          fb = bs_ui_static_fallback(px_q4);
          fb_loaded = true;
        }
        if (fb) {
          FT_UInt fg = FT_Get_Char_Index(fb, (FT_ULong)cp);
          if (fg &&
              FT_Load_Glyph(fb, fg, FT_LOAD_DEFAULT | FT_LOAD_TARGET_LIGHT) ==
                  0)
            adv = (float)fb->glyph->advance.x / 64.0f;
        }
      }
    }
    w_px += adv;
  }
  return w_px / sc;
}
