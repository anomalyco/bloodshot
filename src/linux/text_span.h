// Private cluster-scanning and same-face sub-run shaping helpers for text.c.
#pragma once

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
