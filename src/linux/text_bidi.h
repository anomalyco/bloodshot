// Linux BiDi and font-fallback run splitting for src/linux/text.c (included
// only from text.c). Uses FriBidi (matching src/linux/outline.c) and
// bs_run_face so mixed-direction and mixed-script single-line UI TextRuns
// flushed to pkg/ui/linux/text_linux.c match text measurement.
#pragma once

static bool bs_needs_bidi_cp(uint32_t cp) {
  if (cp < 0x0590u)
    return false;
  FriBidiCharType bt = fribidi_get_bidi_type((FriBidiChar)cp);
  return FRIBIDI_IS_RTL(bt) || bt == FRIBIDI_TYPE_AN ||
         FRIBIDI_IS_EXPLICIT(bt) || FRIBIDI_IS_ISOLATE(bt);
}

static bool bs_shape_bidi(const uint8_t *s, int len, FT_Face primary,
                          uint32_t face, float size, double pt, hb_buffer_t *b,
                          hb_unicode_funcs_t *uf, double *x, double bounds[4],
                          float *offsets, uint64_t cap) {
  size_t sz = (size_t)len;
  FriBidiChar *chars = calloc(sz, sizeof(*chars));
  FriBidiLevel *levels = calloc(sz, sizeof(*levels));
  FriBidiStrIndex *visual = calloc(sz, sizeof(*visual));
  int *byte_off = calloc(sz + 1u, sizeof(*byte_off));
  bool ok = false;
  if (!chars || !levels || !visual || !byte_off)
    goto done;
  int n = 0;
  for (int pos = 0; pos < len;) {
    byte_off[n] = pos;
    UChar32 cp;
    U8_NEXT(s, pos, len, cp);
    if (cp < 0)
      goto done;
    chars[n++] = (FriBidiChar)cp;
  }
  byte_off[n] = len;
  FriBidiParType base = FRIBIDI_PAR_ON;
  if (!fribidi_log2vis(chars, n, &base, NULL, NULL, visual, levels))
    goto done;
  for (int at = 0; at < n;) {
    int start = visual[at], end = start;
    bool rtl = (levels[start] & 1) != 0;
    while (++at < n && visual[at] == end + (rtl ? -1 : 1) &&
           levels[visual[at]] == levels[start])
      end = visual[at];
    int lo = rtl ? end : start, hi = rtl ? start : end;
    if (!shape_span(s, len, byte_off[lo], byte_off[hi + 1], rtl, primary, face,
                    size, pt, b, uf, x, bounds, offsets, cap))
      goto done;
  }
  ok = true;
done:
  free(chars);
  free(levels);
  free(visual);
  free(byte_off);
  return ok;
}

static bool bs_utf8_is_space(const uint8_t *s, int len,
                             hb_unicode_funcs_t *uf) {
  for (int pos = 0; pos < len;) {
    UChar32 cp;
    U8_NEXT(s, pos, len, cp);
    if (cp < 0)
      return false;
    if (cp != ' ' &&
        hb_unicode_general_category(uf, (uint32_t)cp) !=
            HB_UNICODE_GENERAL_CATEGORY_SPACE_SEPARATOR)
      return false;
  }
  return true;
}

static int bs_utf8_encode(uint32_t cp, uint8_t *dst) {
  if (cp < 0x80u) {
    dst[0] = (uint8_t)cp;
    return 1;
  }
  if (cp < 0x800u) {
    dst[0] = (uint8_t)(0xC0u | (cp >> 6));
    dst[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 2;
  }
  if (cp < 0x10000u) {
    dst[0] = (uint8_t)(0xE0u | (cp >> 12));
    dst[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    dst[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 3;
  }
  dst[0] = (uint8_t)(0xF0u | (cp >> 18));
  dst[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
  dst[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
  dst[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
  return 4;
}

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

typedef struct {
  hb_font_t *hb;
  const char *spec;
  uint32_t weight;
  float dy_pt;
} BsRunFace;

typedef struct {
  FT_Face primary;
  hb_font_t *hb;
  hb_buffer_t *buf;
  hb_unicode_funcs_t *uf;
  uint32_t px_q4;
  float sc;
  float primary_mid_px;
  bool trim_cap;
  bool used_fallback;
  uint32_t *spans;
  uint64_t span_cap;
  float *xy;
  uint64_t xy_cap;
  uint8_t *bytes;
  uint64_t byte_cap;
  uint64_t count;
  uint64_t used;
  double pen;
} BsBidiOut;

static bool bs_bidi_intern_spec(BsBidiOut *o, const char *spec, uint32_t weight,
                                uint32_t *out_off, uint32_t *out_meta) {
  if (!spec || !spec[0]) {
    *out_off = 0u;
    *out_meta = 0u;
    return true;
  }
  size_t slen = strlen(spec);
  if (slen == 0 || slen >= 1024u)
    return false;
  for (uint64_t k = 0; k < o->count; k++) {
    uint32_t prev_len = o->spans[k * 4u + 3u] & 0xFFFFu;
    uint32_t prev_off = o->spans[k * 4u + 2u];
    if (prev_len == slen && memcmp(o->bytes + prev_off, spec, slen) == 0) {
      *out_off = prev_off;
      *out_meta = (uint32_t)slen | ((weight & 3u) << 16);
      return true;
    }
  }
  if ((uint64_t)slen > o->byte_cap - o->used)
    return false;
  uint32_t off = (uint32_t)o->used;
  memcpy(o->bytes + off, spec, slen);
  o->used += (uint64_t)slen;
  *out_off = off;
  *out_meta = (uint32_t)slen | ((weight & 3u) << 16);
  return true;
}

static bool bs_bidi_commit(BsBidiOut *o, const BsRunFace *rf, uint64_t start,
                           int seg_len) {
  if (seg_len <= 0)
    return true;
  const uint8_t *seg = o->bytes + start;
  float adv = bs_ui_measure_face(rf->hb, o->buf, o->px_q4, o->sc, seg, seg_len);
  if (adv < 0.0f)
    return false;
  if (bs_utf8_is_space(seg, seg_len, o->uf)) {
    o->used = start;
    o->pen += (double)adv;
    return true;
  }
  if (o->count * 4u + 4u > o->span_cap || o->count * 2u + 3u > o->xy_cap)
    return false;
  uint32_t spec_off = 0u, spec_meta = 0u;
  if (!bs_bidi_intern_spec(o, rf->spec, rf->weight, &spec_off, &spec_meta))
    return false;
  o->spans[o->count * 4u] = (uint32_t)start;
  o->spans[o->count * 4u + 1u] = (uint32_t)seg_len;
  o->spans[o->count * 4u + 2u] = spec_off;
  o->spans[o->count * 4u + 3u] = spec_meta;
  o->xy[o->count * 2u] = (float)o->pen;
  o->xy[o->count * 2u + 1u] = rf->dy_pt;
  o->count++;
  o->pen += (double)adv;
  return true;
}

static bool bs_bidi_emit_raw(BsBidiOut *o, const BsRunFace *rf,
                             const uint8_t *seg, int seg_len) {
  if (seg_len <= 0)
    return true;
  if ((uint64_t)seg_len > o->byte_cap - o->used)
    return false;
  uint64_t start = o->used;
  memcpy(o->bytes + start, seg, (size_t)seg_len);
  o->used += (uint64_t)seg_len;
  return bs_bidi_commit(o, rf, start, seg_len);
}

static bool bs_bidi_emit_mirrored_utf8(BsBidiOut *o, const BsRunFace *rf,
                                       const uint8_t *s, int lo, int hi) {
  uint64_t start = o->used;
  for (int pos = lo; pos < hi;) {
    UChar32 raw;
    U8_NEXT(s, pos, hi, raw);
    if (raw < 0)
      return false;
    FriBidiChar cp = (FriBidiChar)raw, mir = cp;
    if (fribidi_get_mirror_char(cp, &mir))
      cp = mir;
    if (o->byte_cap - o->used < 4u)
      return false;
    o->used += (uint64_t)bs_utf8_encode((uint32_t)cp, o->bytes + o->used);
  }
  return bs_bidi_commit(o, rf, start, (int)(o->used - start));
}

static bool bs_emit_same_face(BsBidiOut *o, const BsRunFace *rf,
                              const uint8_t *s, int lo, int hi, bool rtl) {
  bool guessed_rtl =
      HB_DIRECTION_IS_BACKWARD(run_direction(s, lo, hi, o->uf, HB_DIRECTION_LTR));
  if (guessed_rtl == rtl)
    return bs_bidi_emit_raw(o, rf, s + lo, hi - lo);
  // Neutral-only RTL runs (e.g. trailing ")") and LTR runs whose script
  // defaults to RTL (e.g. Arabic-Indic digits) must be emitted per cluster
  // in visual order because pkg/ui guesses direction from script alone.
  int cur = rtl ? hi : lo;
  while (rtl ? cur > lo : cur < hi) {
    uint32_t lead;
    if (rtl) {
      int c_lo = prev_cluster(s, hi, cur, o->uf, &lead);
      if (c_lo < lo)
        c_lo = lo;
      if (!bs_bidi_emit_mirrored_utf8(o, rf, s, c_lo, cur))
        return false;
      cur = c_lo;
    } else {
      int c_hi = next_cluster(s, hi, cur, o->uf, &lead);
      if (!bs_bidi_emit_raw(o, rf, s + cur, c_hi - cur))
        return false;
      cur = c_hi;
    }
  }
  return true;
}

// Split one directional span into maximal same-face sub-runs in visual order,
// matching shape_span in src/linux/text.c. Consume each fallback face before
// calling bs_run_face again because it caches one thread-local fallback.
static bool bs_emit_face_span(BsBidiOut *o, const uint8_t *s, int lo, int hi,
                              bool rtl, uint32_t ui_slot, float pt) {
  int cursor = rtl ? hi : lo;
  while (rtl ? cursor > lo : cursor < hi) {
    uint32_t lead;
    int sub_lo, sub_hi;
    if (rtl) {
      sub_hi = cursor;
      sub_lo = prev_cluster(s, hi, cursor, o->uf, &lead);
      if (sub_lo < lo) {
        int probe = lo;
        UChar32 c;
        U8_NEXT(s, probe, hi, c);
        lead = (uint32_t)c;
        sub_lo = lo;
      }
    } else {
      sub_lo = cursor;
      sub_hi = next_cluster(s, hi, cursor, o->uf, &lead);
    }
    bool primary_run = bs_keep_primary(o->primary, ui_slot, lead);
    FT_Face f =
        primary_run ? o->primary : bs_run_face(o->primary, ui_slot, lead, pt);
    if (rtl) {
      while (sub_lo > lo) {
        uint32_t cp;
        int base = prev_cluster(s, hi, sub_lo, o->uf, &cp);
        if (base < lo) {
          int probe = lo;
          UChar32 c;
          U8_NEXT(s, probe, hi, c);
          cp = (uint32_t)c;
          base = lo;
        }
        if (!bs_same_subrun(o->primary, f, primary_run, ui_slot, cp))
          break;
        sub_lo = base;
      }
      cursor = sub_lo;
    } else {
      while (sub_hi < hi) {
        uint32_t cp;
        int end = next_cluster(s, hi, sub_hi, o->uf, &cp);
        if (!bs_same_subrun(o->primary, f, primary_run, ui_slot, cp))
          break;
        sub_hi = end;
      }
      cursor = sub_hi;
    }
    BsRunFace rf = {.hb = o->hb, .spec = NULL, .weight = 0u, .dy_pt = 0.0f};
    hb_font_t *fb_hb = NULL;
    if (f && f != o->primary && bs_ensure_fallback_spec() &&
        !FT_Set_Char_Size(f, 0, (FT_F26Dot6)(o->px_q4 * 16u), 72, 72)) {
      fb_hb = hb_ft_font_create_referenced(f);
      if (!fb_hb)
        return false;
      rf.hb = fb_hb;
      rf.spec = fallback_spec;
      rf.weight = fallback_weight;
      rf.dy_pt =
          (o->primary_mid_px - bs_ui_baseline_mid_px(f, o->trim_cap)) / o->sc;
      o->used_fallback = true;
    }
    bool ok = bs_emit_same_face(o, &rf, s, sub_lo, sub_hi, rtl);
    if (fb_hb)
      hb_font_destroy(fb_hb);
    if (!ok)
      return false;
  }
  return true;
}

// Split a single-line UTF-8 TextRun into visual-order, single-face sub-runs
// whose direction agrees with HarfBuzz's hb_buffer_guess_segment_properties and
// whose missing glyphs on built-in faces (< 16) use the same Fontconfig
// fallback face as src/linux/text.c (pkg/ui/linux/text_linux.c only keeps one
// static Latin fallback). `flags & 1` marks UI_RUN_TRIM_CAP for baseline
// alignment. Returns 0 when no split/fallback is needed or on invalid input /
// allocation failure. Otherwise writes `count` (text_off, text_len, spec_off,
// spec_len | (weight << 16)) quads in `out_spans`, (x_pt, dy_pt) pairs in
// `out_xy[0..2*count-1]`, total line advance (pt) in `out_xy[2*count]`, and
// UTF-8 text plus deduplicated fallback font specs in `out_bytes`.
uint64_t bloodshot_text_bidi_runs(const uint8_t *s, uint64_t n,
                                  uint32_t size_milli, uint32_t face,
                                  uint32_t flags, float scale,
                                  uint32_t *out_spans, uint64_t span_cap,
                                  float *out_xy, uint64_t xy_cap,
                                  uint8_t *out_bytes, uint64_t byte_cap) {
  if (!s || n == 0 || n > 65536u || size_milli == 0 || size_milli > 65535u ||
      !out_spans || !out_xy || !out_bytes || xy_cap < 3u)
    return 0;
  int len = (int)n;
  bool has_bidi = false, has_non_ascii = false;
  for (int pos = 0; pos < len;) {
    UChar32 cp;
    U8_NEXT(s, pos, len, cp);
    if (cp < 0)
      return 0;
    if (cp >= 0x80)
      has_non_ascii = true;
    if (!has_bidi && bs_needs_bidi_cp((uint32_t)cp))
      has_bidi = true;
  }
  if (!has_bidi && (!has_non_ascii || face >= 16u))
    return 0;

  float pt = (float)size_milli / 16.0f;
  if (pt < 6.0f)
    pt = 6.0f;
  uint32_t ui_slot = face == 6u ? 4u : (face > 6u && face < 16u) ? 0u : face;
  FT_Face primary = bs_linux_face(ui_slot, pt);
  if (!primary && ui_slot != 0u)
    primary = bs_linux_face(0u, pt);
  if (!primary)
    return 0;

  bool has_missing = false;
  if (face < 16u && has_non_ascii) {
    for (int pos = 0; pos < len;) {
      UChar32 cp;
      U8_NEXT(s, pos, len, cp);
      if (!bs_keep_primary(primary, ui_slot, (uint32_t)cp)) {
        has_missing = true;
        break;
      }
    }
  }
  if (!has_bidi && !has_missing)
    return 0;

  FriBidiChar *chars = NULL;
  FriBidiLevel *levels = NULL;
  FriBidiStrIndex *visual = NULL;
  int *byte_off = NULL;
  int cp_n = 0;
  bool need_bidi_split = false;
  hb_font_t *hb = NULL;
  hb_buffer_t *buf = NULL;
  uint64_t result = 0;
  hb_unicode_funcs_t *uf = hb_unicode_funcs_get_default();

  if (has_bidi) {
    chars = calloc((size_t)len, sizeof(*chars));
    levels = calloc((size_t)len, sizeof(*levels));
    visual = calloc((size_t)len, sizeof(*visual));
    byte_off = calloc((size_t)len + 1u, sizeof(*byte_off));
    if (!chars || !levels || !visual || !byte_off)
      goto done;
    for (int pos = 0; pos < len;) {
      byte_off[cp_n] = pos;
      UChar32 cp;
      U8_NEXT(s, pos, len, cp);
      chars[cp_n++] = (FriBidiChar)cp;
    }
    byte_off[cp_n] = len;
    FriBidiParType base = FRIBIDI_PAR_ON;
    if (!fribidi_log2vis(chars, cp_n, &base, NULL, NULL, visual, levels))
      goto done;
    int start = visual[0], end = start, at = 0;
    bool rtl = (levels[start] & 1) != 0;
    while (++at < cp_n && visual[at] == end + (rtl ? -1 : 1) &&
           levels[visual[at]] == levels[start])
      end = visual[at];
    bool guessed_rtl = HB_DIRECTION_IS_BACKWARD(
        run_direction(s, 0, len, uf, HB_DIRECTION_LTR));
    need_bidi_split = (at < cp_n) || (guessed_rtl != rtl);
    if (!need_bidi_split && !has_missing)
      goto done;
  }

  float sc = (isfinite(scale) && scale >= 0.25f) ? scale : 1.0f;
  float q4 = roundf(pt * sc * 4.0f);
  uint32_t px_q4 = q4 < 24.0f ? 24u : (q4 > 65535.0f ? 65535u : (uint32_t)q4);
  if (FT_Set_Char_Size(primary, 0, (FT_F26Dot6)(px_q4 * 16u), 72, 72))
    goto done;
  hb = hb_ft_font_create_referenced(primary);
  buf = hb_buffer_create();
  if (!hb || !buf || !hb_buffer_allocation_successful(buf))
    goto done;

  bool trim_cap = (flags & 1u) != 0u;
  BsBidiOut out = {
      .primary = primary,
      .hb = hb,
      .buf = buf,
      .uf = uf,
      .px_q4 = px_q4,
      .sc = sc,
      .primary_mid_px = bs_ui_baseline_mid_px(primary, trim_cap),
      .trim_cap = trim_cap,
      .spans = out_spans,
      .span_cap = span_cap,
      .xy = out_xy,
      .xy_cap = xy_cap,
      .bytes = out_bytes,
      .byte_cap = byte_cap,
  };
  if (has_bidi) {
    for (int at = 0; at < cp_n;) {
      int start = visual[at], end = start;
      bool rtl = (levels[start] & 1) != 0;
      while (++at < cp_n && visual[at] == end + (rtl ? -1 : 1) &&
             levels[visual[at]] == levels[start])
        end = visual[at];
      int lo = rtl ? end : start, hi = rtl ? start : end;
      if (!bs_emit_face_span(&out, s, byte_off[lo], byte_off[hi + 1], rtl,
                             ui_slot, pt))
        goto done;
    }
  } else if (!bs_emit_face_span(&out, s, 0, len, false, ui_slot, pt)) {
    goto done;
  }
  if (out.count > 0 && (need_bidi_split || out.used_fallback)) {
    out.xy[out.count * 2u] = (float)out.pen;
    result = out.count;
  }
done:
  if (buf)
    hb_buffer_destroy(buf);
  if (hb)
    hb_font_destroy(hb);
  free(chars);
  free(levels);
  free(visual);
  free(byte_off);
  return result;
}
