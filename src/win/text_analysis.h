// Private analyzer, bidi resolution and shaping for text.c.
#pragma once

#include "text_analysis_internal.h"

// ── Shaping ────────────────────────────────────────────────────────────────────────────────
static bool bs_face_color(IDWriteFontFace *face);

static bool bs_has_glyph(IDWriteFontFace *face, uint32_t cp) {
  UINT16 gid = 0;
  return face && SUCCEEDED(face->lpVtbl->GetGlyphIndices(face, &cp, 1, &gid)) &&
         gid != 0;
}

static bool bs_reserve(void **p, uint32_t *cap, uint32_t need, size_t elem) {
  if (need <= *cap) return true;
  if (!elem) return false;
  size_t max_n = SIZE_MAX / elem;
  if ((size_t)need > max_n) return false;
  uint32_t n = *cap ? *cap : 64u;
  while (n < need) {
    if (n > UINT32_MAX / 2u || (size_t)n > max_n / 2u) {
      n = need;
      break;
    }
    n *= 2u;
  }
  void *q = realloc(*p, (size_t)n * elem);
  if (!q) return false;
  *p = q;
  *cap = n;
  return true;
}

typedef struct BsBuild {
  BsShape sh;
  uint32_t gcap, rcap;
} BsBuild;

static bool bs_run_begin(BsBuild *b, IDWriteFontFace *face, float pen,
                         float em, bool rtl, uint32_t *out) {
  if (b->sh.run_count >= BS_TEXT_MAX_BYTES ||
      !bs_reserve((void **)&b->sh.runs, &b->rcap, b->sh.run_count + 1u,
                  sizeof(BsShapeRun)))
    return false;
  uint32_t i = b->sh.run_count++;
  ((IUnknown *)face)->lpVtbl->AddRef((IUnknown *)face);
  b->sh.runs[i].face = face;
  b->sh.runs[i].first = b->sh.glyph_count;
  b->sh.runs[i].count = 0;
  b->sh.runs[i].pen = pen;
  b->sh.runs[i].em = em;
  b->sh.runs[i].rtl = rtl;
  b->sh.runs[i].color = false;
  *out = i;
  return true;
}

static bool bs_run_glyph(BsBuild *b, uint32_t run, uint32_t cluster,
                         uint16_t gid, float adv, float dx, float dy, float x) {
  if (b->sh.glyph_count == UINT32_MAX ||
      !bs_reserve((void **)&b->sh.glyphs, &b->gcap, b->sh.glyph_count + 1u,
                  sizeof(BsShapeGlyph)))
    return false;
  uint32_t i = b->sh.glyph_count++;
  BsShapeGlyph *g = &b->sh.glyphs[i];
  g->cluster = cluster;
  g->gid = gid;
  g->run = run;
  g->adv = adv;
  g->dx = dx;
  g->dy = dy;
  g->x = x;
  b->sh.runs[run].count++;
  return true;
}

void bs_win_shape_free(BsShape *sh) {
  if (!sh) return;
  for (uint32_t i = 0; i < sh->run_count; i++)
    bs_dw_release(sh->runs[i].face);
  free(sh->runs);
  free(sh->glyphs);
  memset(sh, 0, sizeof(*sh));
}

// Shape one script run with one face. GetGlyphs applies the font's kerning and ligatures, and
// its cluster map is the UTF-16 source position of every glyph.
typedef struct BsFontFeature {
  uint32_t tag, parameter;
} BsFontFeature;
typedef struct BsTypoFeatures {
  BsFontFeature *features;
  uint32_t count;
} BsTypoFeatures;

static bool bs_shape_span(BsBuild *b, IDWriteFontFace *face, const WCHAR *w,
                          uint32_t start, uint32_t len, float em, bool tnum,
                          bool rtl) {
  BsSource src;
  memset(&src, 0, sizeof(src));
  src.iface.lpVtbl = &bs_src_vtbl;
  src.text = w;
  src.len = start + len;
  src.locale = L"en-us";
  src.dir = rtl ? DWRITE_READING_DIRECTION_RIGHT_TO_LEFT
                : DWRITE_READING_DIRECTION_LEFT_TO_RIGHT;
  BsSink sink;
  memset(&sink, 0, sizeof(sink));
  sink.iface.lpVtbl = &bs_sink_vtbl;
  sink.run = sink.local;
  sink.capacity = BS_RUN_SCRIPTS;
  HRESULT hr = bs_analyzer->lpVtbl->AnalyzeScript(bs_analyzer, &src.iface,
                                                  start, len, &sink.iface);
  if (FAILED(hr)) {
    if (sink.run != sink.local) free(sink.run);
    return false;
  }
  if (!sink.count) {
    sink.count = 1;
    sink.run[0].start = start;
    sink.run[0].len = len;
    sink.run[0].sa.script = 0;
    sink.run[0].sa.shapes = DWRITE_SCRIPT_SHAPES_DEFAULT;
  }
  for (uint32_t sk = 0; sk < sink.count; sk++) {
    // An RTL span's script runs are contiguous in logical order, so visual order is their
    // reverse; each run's own glyphs are reversed below.
    uint32_t si = rtl ? sink.count - 1u - sk : sk;
    uint32_t rs = sink.run[si].start, rl = sink.run[si].len;
    if (rs >= start + len) continue;
    if (rs < start) rs = start;
    if (rl == 0 || rl > start + len - rs) rl = start + len - rs;
    if (rl > 65535u) {
      if (sink.run != sink.local) free(sink.run);
      return false;
    }
    uint32_t maxg = rl * 2u + 16u;
    if (maxg > 65535u) maxg = 65535u;
    UINT16 cmap_s[64], gids_s[144];
    DWRITE_SHAPING_TEXT_PROPERTIES tprops_s[64];
    DWRITE_SHAPING_GLYPH_PROPERTIES gprops_s[144];
    FLOAT advs_s[144];
    DWRITE_GLYPH_OFFSET offs_s[144];
    UINT16 *cmap = rl <= 64u ? cmap_s : malloc((size_t)rl * sizeof(UINT16));
    DWRITE_SHAPING_TEXT_PROPERTIES *tprops =
        rl <= 64u ? tprops_s : malloc((size_t)rl * sizeof(*tprops));
    UINT16 *gids = NULL;
    DWRITE_SHAPING_GLYPH_PROPERTIES *gprops = NULL;
    FLOAT *advs = NULL;
    DWRITE_GLYPH_OFFSET *offs = NULL;
    UINT32 actual = 0;
    bool ok = cmap && tprops;
    // Face 6 is the tabular-figure face, as on Linux: 'tnum' on the primary face.
    BsFontFeature feat = {0x6D756E74u /* 'tnum' */, 1u};
    BsTypoFeatures tf = {&feat, 1u};
    const void *features[1] = {&tf};
    UINT32 ranges[1] = {rl};
    while (ok) {
      gids = maxg <= 144u ? gids_s : malloc((size_t)maxg * sizeof(UINT16));
      gprops = maxg <= 144u ? gprops_s : malloc((size_t)maxg * sizeof(*gprops));
      advs = maxg <= 144u ? advs_s : malloc((size_t)maxg * sizeof(FLOAT));
      offs = maxg <= 144u ? offs_s : malloc((size_t)maxg * sizeof(*offs));
      if (!gids || !gprops || !advs || !offs) { ok = false; break; }
      hr = bs_analyzer->lpVtbl->GetGlyphs(
          bs_analyzer, w + rs, rl, face, FALSE, rtl, &sink.run[si].sa,
          L"en-us", NULL, tnum ? features : NULL, tnum ? ranges : NULL,
          tnum ? 1u : 0u, maxg, cmap, tprops, gids, gprops, &actual);
      if (hr == HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER) && maxg < 65535u) {
        if (gids != gids_s) free(gids);
        if (gprops != gprops_s) free(gprops);
        if (advs != advs_s) free(advs);
        if (offs != offs_s) free(offs);
        gids = NULL;
        gprops = NULL;
        advs = NULL;
        offs = NULL;
        maxg = maxg > 32767u ? 65535u : maxg * 2u;
        continue;
      }
      ok = SUCCEEDED(hr) && actual > 0 && actual <= 65535u && actual <= maxg;
      break;
    }
    if (ok) {
      hr = bs_analyzer->lpVtbl->GetGlyphPlacements(
          bs_analyzer, w + rs, cmap, tprops, rl, gids, gprops, actual, face,
          em, FALSE, rtl, &sink.run[si].sa, L"en-us", tnum ? features : NULL,
          tnum ? ranges : NULL, tnum ? 1u : 0u, advs, offs);
      ok = SUCCEEDED(hr);
    }
    if (ok) {
      uint32_t ri = 0;
      ok = bs_run_begin(b, face, b->sh.width, em, rtl, &ri);
      float pen = b->sh.width;
      UINT16 inv_stack[256];
      UINT16 *inv = NULL;
      if (ok) {
        inv = actual <= 256u ? inv_stack
                             : malloc((size_t)actual * sizeof(UINT16));
        if (!inv) {
          ok = false;
        } else {
          // rl <= 65535 so every valid ci is < UINT16_MAX; propagate the
          // preceding cluster onto secondary glyphs of 1-to-many decompositions.
          memset(inv, 0xFF, (size_t)actual * sizeof(UINT16));
          for (UINT32 ci = rl; ci-- > 0;)
            if ((UINT32)cmap[ci] < actual) inv[cmap[ci]] = (UINT16)ci;
          UINT16 last = 0;
          for (UINT32 gi = 0; gi < actual; gi++) {
            if (inv[gi] == UINT16_MAX)
              inv[gi] = last;
            else
              last = inv[gi];
          }
        }
      }
      // DirectWrite returns an RTL run in logical order; reverse it so the glyph array is
      // visual left-to-right, exactly the order the Linux host's HarfBuzz buffer has.
      for (UINT32 k = 0; ok && k < actual; k++) {
        UINT32 gi = rtl ? actual - 1u - k : k;
        uint32_t cl = (uint32_t)inv[gi];
        // DirectWrite's advanceOffset points along the run's advance direction
        // (left for RTL); negate it so BsShapeGlyph.dx is always visual +right.
        float dx = rtl ? -offs[gi].advanceOffset : offs[gi].advanceOffset;
        ok = bs_run_glyph(b, ri, rs + cl, gids[gi], advs[gi],
                          dx, offs[gi].ascenderOffset, pen);
        pen += advs[gi];
      }
      if (inv && inv != inv_stack) free(inv);
      if (ok) {
        b->sh.width = pen;
      } else if (b->sh.run_count == ri + 1u && b->sh.runs[ri].count == 0) {
        bs_dw_release(b->sh.runs[ri].face);
        b->sh.run_count--;
      }
    }
    if (cmap != cmap_s) free(cmap);
    if (tprops != tprops_s) free(tprops);
    if (gids != gids_s) free(gids);
    if (gprops != gprops_s) free(gprops);
    if (advs != advs_s) free(advs);
    if (offs != offs_s) free(offs);
    if (!ok) {
      if (sink.run != sink.local) free(sink.run);
      return false;
    }
  }
  if (sink.run != sink.local) free(sink.run);
  return true;
}

// IDWriteTextAnalyzer::AnalyzeBidi is slot 4; dwrite_c.h keeps it opaque.
typedef struct BsAnalyzerPrefix {
  DW_IUNKNOWN_VTBL(IDWriteTextAnalyzer);
  void *s3;
  HRESULT(STDMETHODCALLTYPE *AnalyzeBidi)(IDWriteTextAnalyzer *,
                                           IDWriteTextAnalysisSource *, UINT32,
                                           UINT32, IDWriteTextAnalysisSink *);
} BsAnalyzerPrefix;

// Unicode UAX #9 P2/P3: first strong character outside isolates sets the base direction,
// matching CoreText (kCTWritingDirectionNatural) and Linux FriBidi (FRIBIDI_PAR_ON).
static DWRITE_READING_DIRECTION bs_bidi_dir(const WCHAR *w, uint32_t wlen) {
  WORD types[256];
  uint32_t isolate = 0;
  for (uint32_t off = 0; off < wlen;) {
    uint32_t n = wlen - off < 256u ? wlen - off : 256u;
    if (n == 256u && off + n < wlen && w[off + n - 1u] >= 0xD800u &&
        w[off + n - 1u] <= 0xDBFFu)
      n--;
    if (!GetStringTypeW(CT_CTYPE2, w + off, (int)n, types))
      return DWRITE_READING_DIRECTION_LEFT_TO_RIGHT;
    for (uint32_t i = 0; i < n; i++) {
      WCHAR c = w[off + i];
      if (c == 0x2066u || c == 0x2067u || c == 0x2068u) {
        if (isolate < UINT32_MAX) isolate++;
        continue;
      }
      if (c == 0x2069u) {
        if (isolate) isolate--;
        continue;
      }
      if (isolate) continue;
      if (c == 0x061Cu || c == 0x200Fu || types[i] == C2_RIGHTTOLEFT)
        return DWRITE_READING_DIRECTION_RIGHT_TO_LEFT;
      if (c == 0x200Eu || types[i] == C2_LEFTTORIGHT)
        return DWRITE_READING_DIRECTION_LEFT_TO_RIGHT;
    }
    off += n;
  }
  return DWRITE_READING_DIRECTION_LEFT_TO_RIGHT;
}

static void bs_bidi_levels(IDWriteTextAnalysisSource *source, uint32_t wlen,
                           uint8_t *levels, uint8_t base) {
  memset(levels, base, wlen);
  const BsAnalyzerPrefix *vt = (const BsAnalyzerPrefix *)bs_analyzer->lpVtbl;
  if (!vt || !vt->AnalyzeBidi) return;
  BsSink sink;
  memset(&sink, 0, sizeof(sink));
  sink.iface.lpVtbl = &bs_sink_vtbl;
  sink.levels = levels;
  sink.level_cap = wlen;
  vt->AnalyzeBidi(bs_analyzer, source, 0, wlen, &sink.iface);
}

// One maximal run of equal resolved bidi level; after L2 reordering the array is visual order.
typedef struct BsLevelRun {
  uint32_t start, len;
  uint8_t level;
} BsLevelRun;

static void bs_reverse_runs(BsLevelRun *r, uint32_t n) {
  for (uint32_t i = 0; i < n / 2u; i++) {
    BsLevelRun t = r[i];
    r[i] = r[n - 1u - i];
    r[n - 1u - i] = t;
  }
}

// Unicode bidi L2: for each level from the highest down to 1, reverse every contiguous
// sequence of runs at or above that level. The result is the visual order of the line.
static void bs_bidi_visual(BsLevelRun *runs, uint32_t n, uint8_t max_level) {
  for (int level = (int)max_level; level >= 1; level--) {
    uint32_t i = 0;
    while (i < n) {
      while (i < n && runs[i].level < (uint8_t)level) i++;
      uint32_t j = i;
      while (j < n && runs[j].level >= (uint8_t)level) j++;
      if (j > i + 1u) bs_reverse_runs(runs + i, j - i);
      i = j;
    }
  }
}

// A shaping plan for one level run: maximal spans of one face, in logical order. For an RTL
// run the caller shapes them in reverse, so the appended glyphs stay visual left-to-right.
typedef struct BsSpanPlan {
  uint32_t start, len;
  IDWriteFontFace *face;
  float em;
  bool primary;
} BsSpanPlan;

static bool bs_plan_spans(const BsFace *f, IDWriteTextAnalysisSource *src,
                          const WCHAR *w, uint32_t wlen, uint32_t start,
                          uint32_t len, float em, BsSpanPlan **out,
                          uint32_t *out_n) {
  uint32_t cap = 8, n = 0;
  BsSpanPlan *v = malloc((size_t)cap * sizeof(BsSpanPlan));
  if (!v) return false;
  uint32_t pos = start, end = start + len;
  while (pos < end) {
    uint32_t cp = bs_u16_cp(w, pos, wlen);
    IDWriteFontFace *face = f->face;
    bool owned = false, primary = false;
    float span_em = em;
    uint32_t span = 0;
    if (bs_has_glyph(f->face, cp)) {
      uint32_t s = pos;
      while (pos < end) {
        cp = bs_u16_cp(w, pos, wlen);
        if (!bs_has_glyph(f->face, cp)) break;
        pos += bs_u16_step(w, pos, wlen);
      }
      span = pos - s;
      pos = s;
      primary = true;
    } else {
      uint32_t step = bs_u16_step(w, pos, wlen);
      UINT32 mapped = 0;
      IDWriteFont *mf = NULL;
      FLOAT scale = 1.0f;
      IDWriteFontCollection *col = f->family[0] ? bs_sys : NULL;
      const WCHAR *fam = f->family[0] ? f->family : NULL;
      if (bs_fallback &&
          FAILED(bs_fallback->lpVtbl->MapCharacters(
              bs_fallback, src, pos, end - pos, col, fam, f->weight, f->style,
              DWRITE_FONT_STRETCH_NORMAL, &mapped, &mf, &scale)))
        mapped = 0;
      if (mapped == 0) {
        bs_dw_release(mf);
        mf = NULL;
        mapped = step <= end - pos ? step : end - pos;
        scale = 1.0f;
      } else if (mapped > end - pos) {
        mapped = end - pos;
      }
      IDWriteFontFace *rf = NULL;
      if (mf) {
        if (FAILED(mf->lpVtbl->CreateFontFace(mf, &rf))) rf = NULL;
        bs_dw_release(mf);
      }
      if (rf) {
        face = rf;
        owned = true;
        span_em = em * (isfinite(scale) && scale > 0.1f ? scale : 1.0f);
      }
      span = mapped;
    }
    if (!owned) ((IUnknown *)face)->lpVtbl->AddRef((IUnknown *)face);
    if (!bs_reserve((void **)&v, &cap, n + 1u, sizeof(BsSpanPlan))) {
      bs_dw_release(face);
      for (uint32_t i = 0; i < n; i++)
        bs_dw_release(v[i].face);
      free(v);
      return false;
    }
    v[n].start = pos;
    v[n].len = span;
    v[n].face = face;
    v[n].em = span_em;
    v[n].primary = primary;
    n++;
    pos += span;
  }
  *out = v;
  *out_n = n;
  return true;
}

static bool bs_shape_level_run(BsBuild *b, const BsFace *f,
                               IDWriteTextAnalysisSource *src, const WCHAR *w,
                               uint32_t wlen, const BsLevelRun *r, float em,
                               bool tnum) {
  BsSpanPlan *spans = NULL;
  uint32_t n = 0;
  if (!bs_plan_spans(f, src, w, wlen, r->start, r->len, em, &spans, &n))
    return false;
  bool rtl = (r->level & 1u) != 0;
  bool ok = true;
  for (uint32_t k = 0; ok && k < n; k++) {
    uint32_t i = rtl ? n - 1u - k : k;
    uint32_t before = b->sh.run_count;
    ok = bs_shape_span(b, spans[i].face, w, spans[i].start, spans[i].len,
                       spans[i].em, tnum && spans[i].primary, rtl);
    for (uint32_t ri = before; ok && ri < b->sh.run_count; ri++)
      b->sh.runs[ri].color = bs_face_color(spans[i].face);
  }
  for (uint32_t i = 0; i < n; i++)
    bs_dw_release(spans[i].face);
  free(spans);
  return ok;
}

// Shape a whole UTF-16 line. fallback maps missing glyphs through IDWriteFontFallback, run
// by run; without it the primary face's .notdef is used. face_table keeps fallback enabled
// so missing glyphs (e.g. U+2192 in Anton) match text_advance, text_offsets, and CoreText.
static bool bs_shape_u16(const WCHAR *w, uint32_t wlen, float pt, uint32_t slot,
                         bool fallback, BsShape *out) {
  memset(out, 0, sizeof(*out));
  BsFace *f = bs_face_slot(slot, pt);
  if (!f || !w || wlen == 0) return false;
  float em = bs_text_bucket(pt);
  BsSource src;
  memset(&src, 0, sizeof(src));
  src.iface.lpVtbl = &bs_src_vtbl;
  src.text = w;
  src.len = wlen;
  src.locale = L"en-us";
  BsBuild b;
  memset(&b, 0, sizeof(b));
  bool ok = true;
  uint8_t *levels = NULL;
  bool bidi = false;
  if (fallback) {
    levels = malloc(wlen);
    if (!levels) return false;
    bool ascii = true;
    for (uint32_t i = 0; i < wlen; i++)
      if (w[i] >= 0x80u) {
        ascii = false;
        break;
      }
    if (ascii) {
      memset(levels, 0, wlen); // ASCII has no bidi levels: skip AnalyzeBidi
    } else {
      src.dir = bs_bidi_dir(w, wlen);
      uint8_t base = src.dir == DWRITE_READING_DIRECTION_RIGHT_TO_LEFT ? 1u : 0u;
      bs_bidi_levels(&src.iface, wlen, levels, base);
    }
    for (uint32_t i = 0; i < wlen; i++)
      if (levels[i] != 0) {
        bidi = true;
        break;
      }
  }
  if (!fallback) {
    ok = bs_shape_span(&b, f->face, w, 0, wlen, em, slot == 6u, false);
  } else if (bidi) {
    BsLevelRun *runs = malloc((size_t)wlen * sizeof(BsLevelRun));
    uint32_t nruns = 0;
    uint8_t max_level = 0;
    if (runs) {
      for (uint32_t i = 0; i < wlen; i++) {
        if (nruns == 0 || runs[nruns - 1].level != levels[i]) {
          runs[nruns].start = i;
          runs[nruns].len = 0;
          runs[nruns].level = levels[i];
          nruns++;
        }
        runs[nruns - 1].len++;
        if (levels[i] > max_level) max_level = levels[i];
      }
      bs_bidi_visual(runs, nruns, max_level);
      for (uint32_t i = 0; ok && i < nruns; i++)
        ok = bs_shape_level_run(&b, f, &src.iface, w, wlen, &runs[i], em,
                                slot == 6u);
    } else {
      ok = false;
    }
    free(runs);
  } else {
    BsLevelRun run = {0, wlen, 0};
    ok = bs_shape_level_run(&b, f, &src.iface, w, wlen, &run, em, slot == 6u);
  }
  free(levels);
  if (ok) {
    out->u16_len = wlen;
    out->width = b.sh.width;
    out->glyphs = b.sh.glyphs;
    out->runs = b.sh.runs;
    out->glyph_count = b.sh.glyph_count;
    out->run_count = b.sh.run_count;
    out->rtl = src.dir == DWRITE_READING_DIRECTION_RIGHT_TO_LEFT;
  } else {
    bs_win_shape_free(&b.sh);
  }
  return ok;
}

// Public shaping seam for outline.c: UTF-8 line in, AddRef'd runs and glyphs out.
bool bs_win_shape_line(const uint8_t *utf8, uint64_t len, float pt,
                       uint32_t slot, BsShape *out) {
  memset(out, 0, sizeof(*out));
  WCHAR *w = NULL;
  uint32_t wlen = 0;
  if (!bs_utf8_to_utf16(utf8, len, &w, &wlen)) return false;
  AcquireSRWLockExclusive(&bs_lock);
  bool ok = bs_shape_u16(w, wlen, pt, slot, true, out);
  ReleaseSRWLockExclusive(&bs_lock);
  free(w);
  return ok;
}
