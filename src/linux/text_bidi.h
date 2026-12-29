// Linux BiDi run splitting for src/linux/text.c (included only from text.c).
// Uses FriBidi (matching src/linux/outline.c) so mixed-direction lines keep
// embedded LTR runs (digits, Latin) in left-to-right order in both text
// measurement and single-line UI TextRuns flushed to pkg/ui/linux/text_linux.c.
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

// Match pkg/ui/linux/text_linux.c's HarfBuzz + FreeType advance (in points).
static float bs_ui_measure_utf8(FT_Face primary, hb_font_t *hb,
                                hb_buffer_t *buf, uint32_t px_q4, float sc,
                                const uint8_t *seg, int seg_len) {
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
  float pt = (float)px_q4 / (4.0f * sc);
  for (unsigned k = 0; k < count; k++) {
    float adv = (float)pos[k].x_advance / 64.0f;
    if (info[k].codepoint == 0 && (int)info[k].cluster < seg_len) {
      int at = (int)info[k].cluster;
      UChar32 cp;
      U8_NEXT(seg, at, seg_len, cp);
      if (cp > 0) {
        FT_Face fb = bs_run_face(primary, 0u, (uint32_t)cp, pt);
        if (fb && fb != primary &&
            !FT_Set_Char_Size(fb, 0, (FT_F26Dot6)(px_q4 * 16u), 72, 72)) {
          FT_UInt fg = FT_Get_Char_Index(fb, (FT_ULong)cp);
          if (fg &&
              !FT_Load_Glyph(fb, fg, FT_LOAD_DEFAULT | FT_LOAD_TARGET_LIGHT))
            adv = (float)fb->glyph->advance.x / 64.0f;
        }
      }
    }
    w_px += adv;
  }
  return w_px / sc;
}

typedef struct {
  FT_Face primary;
  hb_font_t *hb;
  hb_buffer_t *buf;
  hb_unicode_funcs_t *uf;
  uint32_t px_q4;
  float sc;
  uint32_t *spans;
  uint64_t span_cap;
  float *xs;
  uint64_t x_cap;
  uint8_t *bytes;
  uint64_t byte_cap;
  uint64_t count;
  uint64_t used;
  double pen;
} BsBidiOut;

static bool bs_bidi_commit(BsBidiOut *o, uint64_t start, int seg_len) {
  if (seg_len <= 0)
    return true;
  const uint8_t *seg = o->bytes + start;
  float adv =
      bs_ui_measure_utf8(o->primary, o->hb, o->buf, o->px_q4, o->sc, seg, seg_len);
  if (adv < 0.0f)
    return false;
  if (bs_utf8_is_space(seg, seg_len, o->uf)) {
    o->used = start;
    o->pen += (double)adv;
    return true;
  }
  if (o->count * 2u + 2u > o->span_cap || o->count + 2u > o->x_cap)
    return false;
  o->spans[o->count * 2u] = (uint32_t)start;
  o->spans[o->count * 2u + 1u] = (uint32_t)seg_len;
  o->xs[o->count] = (float)o->pen;
  o->count++;
  o->pen += (double)adv;
  return true;
}

static bool bs_bidi_emit_raw(BsBidiOut *o, const uint8_t *seg, int seg_len) {
  if (seg_len <= 0)
    return true;
  if ((uint64_t)seg_len > o->byte_cap - o->used)
    return false;
  uint64_t start = o->used;
  memcpy(o->bytes + start, seg, (size_t)seg_len);
  o->used += (uint64_t)seg_len;
  return bs_bidi_commit(o, start, seg_len);
}

static bool bs_bidi_emit_mirrored(BsBidiOut *o, const FriBidiChar *chars,
                                  int lo, int hi) {
  uint64_t start = o->used;
  for (int j = lo; j <= hi; j++) {
    FriBidiChar cp = chars[j], mir = cp;
    if (fribidi_get_mirror_char(cp, &mir))
      cp = mir;
    if (o->byte_cap - o->used < 4u)
      return false;
    o->used += (uint64_t)bs_utf8_encode((uint32_t)cp, o->bytes + o->used);
  }
  return bs_bidi_commit(o, start, (int)(o->used - start));
}

// Split a single-line UTF-8 TextRun into visual-order sub-runs whose direction
// agrees with HarfBuzz's hb_buffer_guess_segment_properties. Returns 0 when no
// split is needed (pure LTR, or a single run already matching HarfBuzz's guess)
// or on invalid input/allocation failure. Otherwise writes `count` (off, len)
// pairs in `out_spans`, left x-offsets (pt) in `out_x[0..count-1]`, total line
// advance (pt) in `out_x[count]`, and UTF-8 payloads in `out_bytes`.
uint64_t bloodshot_text_bidi_runs(const uint8_t *s, uint64_t n,
                                  uint32_t size_milli, uint32_t face,
                                  float scale, uint32_t *out_spans,
                                  uint64_t span_cap, float *out_x,
                                  uint64_t x_cap, uint8_t *out_bytes,
                                  uint64_t byte_cap) {
  if (!s || n == 0 || n > 65536u || size_milli == 0 || size_milli > 65535u ||
      !out_spans || !out_x || !out_bytes || x_cap < 2u)
    return 0;
  int len = (int)n;
  bool has_bidi = false;
  for (int pos = 0; pos < len;) {
    UChar32 cp;
    U8_NEXT(s, pos, len, cp);
    if (cp < 0)
      return 0;
    if (!has_bidi && bs_needs_bidi_cp((uint32_t)cp))
      has_bidi = true;
  }
  if (!has_bidi)
    return 0;

  FriBidiChar *chars = calloc((size_t)len, sizeof(*chars));
  FriBidiLevel *levels = calloc((size_t)len, sizeof(*levels));
  FriBidiStrIndex *visual = calloc((size_t)len, sizeof(*visual));
  int *byte_off = calloc((size_t)len + 1u, sizeof(*byte_off));
  hb_font_t *hb = NULL;
  hb_buffer_t *buf = NULL;
  uint64_t result = 0;
  if (!chars || !levels || !visual || !byte_off)
    goto done;
  int cp_n = 0;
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

  hb_unicode_funcs_t *uf = hb_unicode_funcs_get_default();
  {
    int start = visual[0], end = start, at = 0;
    bool rtl = (levels[start] & 1) != 0;
    while (++at < cp_n && visual[at] == end + (rtl ? -1 : 1) &&
           levels[visual[at]] == levels[start])
      end = visual[at];
    if (at == cp_n) {
      bool guessed_rtl = HB_DIRECTION_IS_BACKWARD(
          run_direction(s, 0, len, uf, HB_DIRECTION_LTR));
      if (guessed_rtl == rtl)
        goto done;
    }
  }

  float pt = (float)size_milli / 16.0f;
  if (pt < 6.0f)
    pt = 6.0f;
  float sc = (isfinite(scale) && scale >= 0.25f) ? scale : 1.0f;
  float q4 = roundf(pt * sc * 4.0f);
  uint32_t px_q4 = q4 < 24.0f ? 24u : (q4 > 65535.0f ? 65535u : (uint32_t)q4);
  uint32_t ui_slot = face == 6u ? 4u : (face > 6u && face < 16u) ? 0u : face;
  FT_Face primary = bs_linux_face(ui_slot, pt);
  if (!primary && ui_slot != 0u)
    primary = bs_linux_face(0u, pt);
  if (!primary ||
      FT_Set_Char_Size(primary, 0, (FT_F26Dot6)(px_q4 * 16u), 72, 72))
    goto done;
  hb = hb_ft_font_create_referenced(primary);
  buf = hb_buffer_create();
  if (!hb || !buf || !hb_buffer_allocation_successful(buf))
    goto done;

  BsBidiOut out = {
      .primary = primary, .hb = hb, .buf = buf, .uf = uf,
      .px_q4 = px_q4, .sc = sc, .spans = out_spans, .span_cap = span_cap,
      .xs = out_x, .x_cap = x_cap, .bytes = out_bytes, .byte_cap = byte_cap,
  };
  for (int at = 0; at < cp_n;) {
    int start = visual[at], end = start;
    bool rtl = (levels[start] & 1) != 0;
    while (++at < cp_n && visual[at] == end + (rtl ? -1 : 1) &&
           levels[visual[at]] == levels[start])
      end = visual[at];
    int lo = rtl ? end : start, hi = rtl ? start : end;
    int b_lo = byte_off[lo], b_hi = byte_off[hi + 1];
    bool guessed_rtl = HB_DIRECTION_IS_BACKWARD(
        run_direction(s, b_lo, b_hi, uf, HB_DIRECTION_LTR));
    if (guessed_rtl == rtl) {
      if (!bs_bidi_emit_raw(&out, s + b_lo, b_hi - b_lo))
        goto done;
      continue;
    }
    // Neutral-only RTL runs (e.g. trailing ")") and LTR runs whose script
    // defaults to RTL (e.g. Arabic-Indic digits) must be emitted per cluster
    // in visual order because pkg/ui guesses direction from script alone.
    int cur = rtl ? hi : lo;
    while (rtl ? cur >= lo : cur <= hi) {
      int c_lo, c_hi;
      if (rtl) {
        c_hi = cur;
        c_lo = cur;
        while (c_lo > lo && bs_cluster_extend(uf, (uint32_t)chars[c_lo]))
          c_lo--;
        cur = c_lo - 1;
        if (!bs_bidi_emit_mirrored(&out, chars, c_lo, c_hi))
          goto done;
      } else {
        c_lo = cur;
        c_hi = cur;
        while (c_hi < hi && bs_cluster_extend(uf, (uint32_t)chars[c_hi + 1]))
          c_hi++;
        cur = c_hi + 1;
        if (!bs_bidi_emit_raw(&out, s + byte_off[c_lo],
                              byte_off[c_hi + 1] - byte_off[c_lo]))
          goto done;
      }
    }
  }
  if (out.count > 0) {
    out.xs[out.count] = (float)out.pen;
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
