// Windows text metrics and shaping for bloodshot (src/win/text.c).
//
// Owns the TextMetricsHost surface on Windows with native DirectWrite:
//   - font_register_slice maps a .ttf/.otf/.ttc/.otc file path (with optional #PostScriptName)
//     into user slot 16..255 (IDWriteFontFile -> IDWriteFontFace); directories, unreadable files,
//     and missing or ambiguous PostScript names are rejected without changing the slot.
//   - text_metrics_buf is DWRITE_FONT_METRICS at the same 1/16 pt size bucket the Linux
//     (FreeType) and macOS (CoreText) hosts use: ascent, descent, leading, cap height,
//     x height, in points.
//   - text_advance / text_ink_buf / text_offsets shape the UTF-8 line with
//     IDWriteTextAnalyzer, falling back per run through IDWriteFontFallback, and report the
//     same quantities as the Linux host: pen advance, tight outline bounds in baseline-relative
//     y-up points, and per-codepoint cluster-snapped pen offsets.
//   - face_table is the measured advance + kerning table of a registered face, in em.
//
// Sizes are 1:1 points, as pkg/ui/win/text_win.c draws them (no 96/72 scaling). Every shaped
// glyph carries its UTF-16 cluster so outline.c can stream ink in source order. The BsShape
// record lives in text_shape.h.
//
// Bidi: IDWriteTextAnalyzer::AnalyzeBidi resolves levels, the Unicode L2 rule puts the level
// runs in visual order, and an RTL run's logical glyphs are reversed into visual left-to-right
// order, matching the Linux host's FriBidi pass.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

// The ui package's pure-C DirectWrite COM declarations (vendored in src/vendor/ui/).
#include "../vendor/ui/win/dwrite_c.h"

#ifndef BS_TEXT_MAX_BYTES
#define BS_TEXT_MAX_BYTES 1048576u
#endif
#define BS_FACE_SLOTS 256u
#define BS_FACE_USER 16u
#define BS_PATH_CAP 4096u
#define BS_RUN_SCRIPTS 64u

#include "text_shape.h"

// ── DirectWrite state ───────────────────────────────────────────────────────────────────────
typedef struct BsFace {
  IDWriteFontFace *face;
  WCHAR family[96];
  DWRITE_FONT_WEIGHT weight;
  DWRITE_FONT_STYLE style;
  bool set;
} BsFace;

static SRWLOCK bs_lock = SRWLOCK_INIT;
static bool bs_ready, bs_failed, bs_defaults_tried;
static IDWriteFactory3 *bs_factory;
static IDWriteFontCollection *bs_sys;
static IDWriteTextAnalyzer *bs_analyzer;
static IDWriteFontFallback *bs_fallback;
static BsFace bs_faces[BS_FACE_SLOTS];

static const GUID bs_iid_unknown = {0x00000000u, 0x0000u, 0x0000u,
                                    {0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};

static void bs_dw_release(void *p) {
  if (p) ((IUnknown *)p)->lpVtbl->Release((IUnknown *)p);
}

static bool bs_init(void) {
  if (bs_ready) return true;
  if (bs_failed) return false;
  if (FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, &UI_IID_IDWriteFactory3,
                                 (IUnknown **)&bs_factory)) ||
      !bs_factory ||
      FAILED(bs_factory->lpVtbl->GetSystemFontCollection(bs_factory, &bs_sys, FALSE)) ||
      !bs_sys ||
      FAILED(bs_factory->lpVtbl->CreateTextAnalyzer(bs_factory, &bs_analyzer)) ||
      !bs_analyzer ||
      FAILED(bs_factory->lpVtbl->GetSystemFontFallback(bs_factory, &bs_fallback)) ||
      !bs_fallback) {
    bs_failed = true;
    return false;
  }
  bs_ready = true;
  return true;
}

static void bs_drop_face(BsFace *f) {
  bs_dw_release(f->face);
  memset(f, 0, sizeof(*f));
}

static bool bs_family_face(const WCHAR *family, DWRITE_FONT_WEIGHT weight,
                           DWRITE_FONT_STYLE style, BsFace *out) {
  UINT32 index = 0;
  BOOL exists = FALSE;
  if (FAILED(bs_sys->lpVtbl->FindFamilyName(bs_sys, family, &index, &exists)) ||
      !exists)
    return false;
  IDWriteFontFamily *ff = NULL;
  if (FAILED(bs_sys->lpVtbl->GetFontFamily(bs_sys, index, &ff)) || !ff)
    return false;
  IDWriteFont *font = NULL;
  IDWriteFontFace *face = NULL;
  bool ok = false;
  if (SUCCEEDED(ff->lpVtbl->GetFirstMatchingFont(
          ff, weight, DWRITE_FONT_STRETCH_NORMAL, style, &font)) &&
      font && SUCCEEDED(font->lpVtbl->CreateFontFace(font, &face)) && face) {
    size_t n = wcslen(family);
    if (n >= sizeof out->family / sizeof out->family[0])
      n = sizeof out->family / sizeof out->family[0] - 1;
    memcpy(out->family, family, n * sizeof(WCHAR));
    out->family[n] = 0;
    out->weight = weight;
    out->style = style;
    bs_dw_release(out->face);
    out->face = face;
    out->set = true;
    ok = true;
  }
  bs_dw_release(font);
  bs_dw_release(ff);
  return ok;
}

static bool bs_default_face(uint32_t slot, DWRITE_FONT_WEIGHT weight,
                            DWRITE_FONT_STYLE style, const WCHAR *a,
                            const WCHAR *b) {
  if (bs_faces[slot].set) return true;
  return bs_family_face(a, weight, style, &bs_faces[slot]) ||
         (b && bs_family_face(b, weight, style, &bs_faces[slot]));
}

static void bs_init_defaults(void) {
  if (!bs_init()) return;
  bs_default_face(0, DWRITE_FONT_WEIGHT_REGULAR, DWRITE_FONT_STYLE_NORMAL,
                  L"Segoe UI", L"Arial");
  bs_default_face(1, DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_STYLE_NORMAL,
                  L"Segoe UI", L"Arial");
  bs_default_face(2, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL,
                  L"Segoe UI", L"Arial");
  bs_default_face(3, DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_STYLE_NORMAL,
                  L"Segoe UI", L"Arial");
  bs_default_face(4, DWRITE_FONT_WEIGHT_REGULAR, DWRITE_FONT_STYLE_NORMAL,
                  L"Cascadia Mono", L"Consolas");
  bs_default_face(5, DWRITE_FONT_WEIGHT_LIGHT, DWRITE_FONT_STYLE_NORMAL,
                  L"Segoe UI", L"Arial");
  bs_default_face(6, DWRITE_FONT_WEIGHT_REGULAR, DWRITE_FONT_STYLE_NORMAL,
                  L"Segoe UI", L"Arial"); // tabular figures via the tnum feature
  bs_default_face(7, DWRITE_FONT_WEIGHT_REGULAR, DWRITE_FONT_STYLE_ITALIC,
                  L"Segoe UI", L"Arial");
  bs_default_face(8, DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_STYLE_ITALIC,
                  L"Segoe UI", L"Arial");
  bs_default_face(9, DWRITE_FONT_WEIGHT_REGULAR, DWRITE_FONT_STYLE_NORMAL,
                  L"Segoe UI Variable Display", L"Segoe UI");
  bs_default_face(10, DWRITE_FONT_WEIGHT_REGULAR, DWRITE_FONT_STYLE_NORMAL,
                  L"Cambria", L"Georgia");
}

// The Linux host's size bucket: whole 1/16 pt under 16 pt, then 1/8, 1/4, 1/2.
static float bs_win_size(float pt) {
  unsigned units = (unsigned)lroundf(pt * 16.0f);
  unsigned step = units < 256 ? 1u : units < 512 ? 2u : units < 1024 ? 4u : 8u;
  return (float)(((units + step / 2) / step) * step) / 16.0f;
}

// Caller holds bs_lock exclusively.
static BsFace *bs_face_slot(uint32_t slot, float size) {
  if (slot >= BS_FACE_SLOTS || !isfinite(size) || size <= 0 || size > 4096)
    return NULL;
  if (!bs_init()) return NULL;
  if (!bs_defaults_tried) {
    bs_defaults_tried = true;
    bs_init_defaults();
  }
  BsFace *f = &bs_faces[slot];
  return f->set ? f : NULL;
}

#include "text_ink.h"

// ── Registered font files ───────────────────────────────────────────────────────────────────
#define BS_TTC_MAX_FACES 4096u

// IDWriteFactory3::CreateFontFace is slot 9; IDWriteFontFile::Analyze is slot 5
// (both verified against Windows SDK 10.0.26100.0).
typedef HRESULT(STDMETHODCALLTYPE *BsCreateFontFaceFn)(
    IDWriteFactory3 *, int face_type, UINT32 file_count,
    IDWriteFontFile *const *files, UINT32 face_index, int simulations,
    IDWriteFontFace **out);

typedef struct BsFontFileVtblPrefix {
  DW_IUNKNOWN_VTBL(IDWriteFontFile);
  void *s3, *s4;
  HRESULT(STDMETHODCALLTYPE *Analyze)(IDWriteFontFile *, BOOL *supported,
                                      int *file_type, int *face_type,
                                      UINT32 *face_count);
} BsFontFileVtblPrefix;

static bool bs_project_bound[BS_FACE_SLOTS];

static uint16_t bs_be16(const uint8_t *p) {
  return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static bool bs_valid_psname(const char *s, size_t len) {
  if (len == 0 || len > 63) return false;
  for (size_t i = 0; i < len; i++) {
    unsigned char b = (unsigned char)s[i];
    if (b < 33 || b > 126) return false;
    if (b == '[' || b == ']' || b == '(' || b == ')' || b == '{' || b == '}' ||
        b == '<' || b == '>' || b == '/' || b == '%')
      return false;
  }
  return true;
}

// Reads the preferred OpenType PostScript name (nameID 6) via TryGetFontTable,
// using the same platform/encoding ranking as font_collection.blood.
static bool bs_face_psname(IDWriteFontFace *face, char out[64]) {
  const BsFaceVtblPrefix *vt = (const BsFaceVtblPrefix *)face->lpVtbl;
  if (!vt || !vt->TryGetFontTable || !vt->ReleaseFontTable) return false;
  const void *raw = NULL;
  UINT32 size = 0;
  void *ctx = NULL;
  BOOL exists = FALSE;
  HRESULT hr = vt->TryGetFontTable(face, 0x656D616Eu /* name */, &raw, &size,
                                   &ctx, &exists);
  int best_rank = -1;
  if (SUCCEEDED(hr) && exists && raw && size >= 6u) {
    const uint8_t *t = (const uint8_t *)raw;
    size_t count = bs_be16(t + 2);
    size_t strings = bs_be16(t + 4);
    if (6u + 12u * count <= strings && strings <= (size_t)size) {
      for (size_t i = 0; i < count; i++) {
        const uint8_t *rec = t + 6u + 12u * i;
        if (bs_be16(rec + 6) != 6u) continue;
        uint16_t plat = bs_be16(rec);
        uint16_t enc = bs_be16(rec + 2);
        uint16_t lang = bs_be16(rec + 4);
        size_t rlen = bs_be16(rec + 8);
        size_t roff = bs_be16(rec + 10);
        if (roff > (size_t)size - strings ||
            rlen > (size_t)size - (strings + roff)) {
          best_rank = -1;
          break;
        }
        if (plat != 0u && plat != 1u && plat != 3u) continue;
        int rank = (plat == 3u && enc == 1u && lang == 0x0409u) ? 3
                   : (plat == 3u || plat == 0u)                 ? 2
                   : (plat == 1u && enc == 0u && lang == 0u)    ? 1
                                                                : 0;
        if (rank <= best_rank) continue;
        bool utf16 = plat == 0u || plat == 3u;
        if (utf16 && (rlen & 1u)) continue;
        size_t n = utf16 ? rlen / 2u : rlen;
        if (n == 0 || n > 63u) continue;
        const uint8_t *src = t + strings + roff;
        char tmp[64];
        bool ascii = true;
        for (size_t j = 0; j < n; j++) {
          uint16_t u = utf16 ? bs_be16(src + 2u * j) : src[j];
          if (u >= 0x80u) { ascii = false; break; }
          tmp[j] = (char)u;
        }
        if (ascii && bs_valid_psname(tmp, n)) {
          memcpy(out, tmp, n);
          out[n] = '\0';
          best_rank = rank;
        }
      }
    }
  }
  if (ctx) vt->ReleaseFontTable(face, ctx);
  return best_rank >= 0;
}

// Caller holds the text lock. Only swap the slot once DirectWrite succeeds.
// Pass face_type < 0 to detect via IDWriteFontFile::Analyze, and want_ps != NULL
// to select the unique face matching an exact OpenType PostScript name.
static bool bs_open_file_face(const WCHAR *wpath, int face_type,
                              const char *want_ps, uint32_t slot) {
  if (!bs_init()) return false;
  IDWriteFontFile *file = NULL;
  if (FAILED(bs_factory->lpVtbl->CreateFontFileReference(
          bs_factory, wpath, NULL, &file)) ||
      !file)
    return false;
  BsCreateFontFaceFn create =
      (BsCreateFontFaceFn)bs_factory->lpVtbl->slot09_CreateFontFace;
  const BsFontFileVtblPrefix *fvt = (const BsFontFileVtblPrefix *)file->lpVtbl;
  UINT32 count = 1;
  bool ok = create != NULL;
  if (ok && (face_type < 0 || want_ps)) {
    BOOL supported = FALSE;
    int file_type = 0, analyzed_type = 0;
    if (!fvt || !fvt->Analyze ||
        FAILED(fvt->Analyze(file, &supported, &file_type, &analyzed_type,
                            &count)) ||
        !supported || count == 0 || count > BS_TTC_MAX_FACES) {
      ok = false;
    } else if (face_type < 0) {
      face_type = analyzed_type;
    }
  }
  IDWriteFontFace *chosen = NULL;
  if (ok && !want_ps) {
    if (FAILED(create(bs_factory, face_type, 1, &file, 0,
                      0 /* DWRITE_FONT_SIMULATIONS_NONE */, &chosen)))
      chosen = NULL;
  } else if (ok) {
    for (UINT32 idx = 0; idx < count; idx++) {
      IDWriteFontFace *cand = NULL;
      if (FAILED(create(bs_factory, face_type, 1, &file, idx, 0, &cand)) ||
          !cand)
        continue;
      char ps[64];
      if (bs_face_psname(cand, ps) && strcmp(ps, want_ps) == 0) {
        if (chosen) {
          bs_dw_release(cand);
          bs_dw_release(chosen);
          chosen = NULL;
          break;
        }
        chosen = cand;
      } else {
        bs_dw_release(cand);
      }
    }
  }
  if (chosen) {
    bs_drop_face(&bs_faces[slot]);
    bs_faces[slot].face = chosen;
    bs_faces[slot].weight = DWRITE_FONT_WEIGHT_REGULAR;
    bs_faces[slot].style = DWRITE_FONT_STYLE_NORMAL;
    bs_faces[slot].set = true;
  }
  bs_dw_release(file);
  return chosen != NULL;
}

uint32_t bloodshot_font_register_slice(const uint8_t *path, uint64_t len,
                                          uint32_t slot) {
  if (!path || len == 0 || len >= BS_PATH_CAP || memchr(path, 0, (size_t)len) ||
      slot < BS_FACE_USER || slot >= BS_FACE_SLOTS)
    return 0;
  char spec[BS_PATH_CAP];
  memcpy(spec, path, (size_t)len);
  spec[len] = '\0';
  WCHAR wpath[BS_PATH_CAP];
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, spec, -1, wpath,
                              BS_PATH_CAP);
  if (n <= 0) return 0;
  const char *want_ps = NULL;
  DWORD attrs = GetFileAttributesW(wpath);
  if (attrs == INVALID_FILE_ATTRIBUTES) {
    // A literal path on disk wins; otherwise split a trailing #PostScriptName.
    char *hash = strrchr(spec, '#');
    if (hash && !strchr(hash + 1, '/') && !strchr(hash + 1, '\\')) {
      size_t ps_len = strlen(hash + 1);
      if (hash == spec || !bs_valid_psname(hash + 1, ps_len)) return 0;
      *hash = '\0';
      want_ps = hash + 1;
      n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, spec, -1, wpath,
                              BS_PATH_CAP);
      if (n <= 0) return 0;
      attrs = GetFileAttributesW(wpath);
    }
  }
  if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY))
    return 0;
  WCHAR full[BS_PATH_CAP];
  DWORD flen = GetFullPathNameW(wpath, BS_PATH_CAP, full, NULL);
  if (!flen || flen >= BS_PATH_CAP) return 0;
  AcquireSRWLockExclusive(&bs_lock);
  bool ok = !bs_project_bound[slot] &&
            bs_open_file_face(full, -1, want_ps, slot);
  ReleaseSRWLockExclusive(&bs_lock);
  return ok ? 1u : 0u;
}

uint32_t bloodshot_font_face_known(uint32_t slot) {
  if (slot < BS_FACE_USER || slot >= BS_FACE_SLOTS) return 0;
  AcquireSRWLockShared(&bs_lock);
  bool known = bs_faces[slot].set;
  ReleaseSRWLockShared(&bs_lock);
  return known ? 1u : 0u;
}

#include "text_analysis.h"

// A colour or bitmap face (COLR/CBDT/sbix) is drawn by the UI as colour ink, not a path, so
// animated text reports MissingOutline for it, as the macOS and Linux hosts do for emoji.
static bool bs_face_color(IDWriteFontFace *face) {
  const BsFaceVtblPrefix *vt = (const BsFaceVtblPrefix *)face->lpVtbl;
  if (!vt || !vt->TryGetFontTable) return false;
  static const UINT32 tags[3] = {0x524C4F43u /* COLR */, 0x54444243u /* CBDT */,
                                 0x78696273u /* sbix */};
  for (int i = 0; i < 3; i++) {
    const void *data = NULL;
    UINT32 size = 0;
    void *ctx = NULL;
    BOOL exists = FALSE;
    HRESULT hr = vt->TryGetFontTable(face, tags[i], &data, &size, &ctx, &exists);
    if (ctx && vt->ReleaseFontTable) vt->ReleaseFontTable(face, ctx);
    if (SUCCEEDED(hr) && exists) return true;
  }
  return false;
}

#include "project_type.h"

static bool bs_glyph_ink(IDWriteFontFace *face, uint16_t gid, float em, float dx,
                         float dy, BsInkSink *sink) {
  memset(sink, 0, sizeof(*sink));
  sink->iface.lpVtbl = &bs_gs_vtbl;
  UINT16 g = gid;
  FLOAT adv = 0.0f;
  DWRITE_GLYPH_OFFSET off;
  off.advanceOffset = dx;
  off.ascenderOffset = dy;
  const BsFaceVtblPrefix *vt = (const BsFaceVtblPrefix *)face->lpVtbl;
  if (!vt || !vt->GetGlyphRunOutline) return false;
  HRESULT hr = vt->GetGlyphRunOutline(face, em, &g, &adv, &off, 1, FALSE, FALSE,
                                      &sink->iface);
  return SUCCEEDED(hr) && sink->any;
}

static bool bs_line_ink(const BsShape *sh, BsInkSink *out) {
  memset(out, 0, sizeof(*out));
  if (!sh || (sh->glyph_count && !sh->glyphs) || (sh->run_count && !sh->runs))
    return false;
  bool any = false;
  for (uint32_t i = 0; i < sh->glyph_count; i++) {
    const BsShapeGlyph *g = &sh->glyphs[i];
    if (g->run >= sh->run_count) continue;
    BsInkSink s;
    if (!bs_glyph_ink(sh->runs[g->run].face, g->gid, sh->runs[g->run].em, g->dx,
                      g->dy, &s))
      continue;
    float ox = g->x;
    if (!any) {
      out->minx = s.minx + ox;
      out->maxx = s.maxx + ox;
      out->miny = s.miny;
      out->maxy = s.maxy;
      any = true;
    } else {
      if (s.minx + ox < out->minx) out->minx = s.minx + ox;
      if (s.maxx + ox > out->maxx) out->maxx = s.maxx + ox;
      if (s.miny < out->miny) out->miny = s.miny;
      if (s.maxy > out->maxy) out->maxy = s.maxy;
    }
  }
  out->any = any;
  return any;
}

static float bs_glyph_cap(IDWriteFontFace *face, float em, uint32_t cp) {
  UINT16 gid = 0;
  if (FAILED(face->lpVtbl->GetGlyphIndices(face, &cp, 1, &gid)) || gid == 0)
    return 0.0f;
  BsInkSink s;
  return bs_glyph_ink(face, gid, em, 0.0f, 0.0f, &s) ? s.maxy - s.miny : 0.0f;
}

// ── Exported TextMetricsHost surface ──────────────────────────────────────────────────────
uint64_t bloodshot_text_metrics_buf(float size, uint32_t slot, float *out,
                                       uint64_t n) {
  if (!out || n < 5) return 0;
  memset(out, 0, 5 * sizeof(float));
  AcquireSRWLockExclusive(&bs_lock);
  BsFace *f = bs_face_slot(slot, size);
  if (f) {
    DWRITE_FONT_METRICS m;
    memset(&m, 0, sizeof(m));
    f->face->lpVtbl->GetMetrics(f->face, &m);
    float pt = bs_win_size(size);
    float du = m.designUnitsPerEm ? (float)m.designUnitsPerEm : 2048.0f;
    float k = pt / du;
    out[0] = (float)m.ascent * k;
    out[1] = (float)m.descent * k;
    float gap = (float)m.lineGap * k;
    out[2] = gap > 0.0f ? gap : 0.0f;
    out[3] = (float)m.capHeight * k;
    out[4] = (float)m.xHeight * k;
    if (out[3] <= 0.0f) out[3] = bs_glyph_cap(f->face, pt, 'H');
    if (out[4] <= 0.0f) out[4] = bs_glyph_cap(f->face, pt, 'x');
  }
  ReleaseSRWLockExclusive(&bs_lock);
  return 1;
}

float bloodshot_text_advance(const uint8_t *s, uint64_t n, float size,
                                uint32_t slot) {
  WCHAR *w = NULL;
  uint32_t wlen = 0;
  if (!bs_utf8_to_utf16(s, n, &w, &wlen)) return 0.0f;
  AcquireSRWLockExclusive(&bs_lock);
  BsShape sh;
  float width = 0.0f;
  if (bs_shape_u16(w, wlen, size, slot, true, &sh)) {
    width = sh.width;
    bs_win_shape_free(&sh);
  }
  ReleaseSRWLockExclusive(&bs_lock);
  free(w);
  return width;
}

uint64_t bloodshot_text_ink_buf(const uint8_t *s, uint64_t n, float size,
                                   uint32_t slot, float *out, uint64_t cap) {
  if (!out || cap < 4) return 0;
  memset(out, 0, 4 * sizeof(float));
  WCHAR *w = NULL;
  uint32_t wlen = 0;
  if (!bs_utf8_to_utf16(s, n, &w, &wlen)) return 1;
  AcquireSRWLockExclusive(&bs_lock);
  BsShape sh;
  if (bs_shape_u16(w, wlen, size, slot, true, &sh)) {
    BsInkSink ink;
    if (bs_line_ink(&sh, &ink) && ink.any) {
      out[0] = ink.minx;
      out[1] = -ink.maxy;
      out[2] = ink.maxx - ink.minx;
      out[3] = ink.maxy - ink.miny;
    }
    bs_win_shape_free(&sh);
  }
  ReleaseSRWLockExclusive(&bs_lock);
  free(w);
  return 1;
}

uint64_t bloodshot_text_offsets(const uint8_t *s, uint64_t n, float size,
                                   uint32_t slot, float *out, uint64_t cap) {
  if (!isfinite(size) || !(size > 0.0f) || n > BS_TEXT_MAX_BYTES || (n && !s))
    return 0;
  if (n == 0) {
    if (!out) return 1;
    if (cap == 0) return 0;
    out[0] = 0.0f;
    return 1;
  }
  WCHAR *w = NULL;
  uint32_t wlen = 0;
  if (!bs_utf8_to_utf16(s, n, &w, &wlen) || wlen == 0) {
    free(w);
    return 0;
  }
  uint64_t count = 1;
  for (uint64_t k = 0; k < n; k++)
    if ((s[k] & 192u) != 128u) count++;
  if (!out) { free(w); return count; }
  if (cap < count) { free(w); return 0; }
  AcquireSRWLockExclusive(&bs_lock);
  BsShape sh;
  bool ok = bs_shape_u16(w, wlen, size, slot, true, &sh);
  uint64_t ret = 0;
  if (ok) {
    if ((sh.glyph_count && !sh.glyphs) || (sh.run_count && !sh.runs) ||
        sh.run_count > BS_TEXT_MAX_BYTES || wlen > BS_TEXT_MAX_BYTES) {
      if (!sh.runs || sh.run_count > BS_TEXT_MAX_BYTES) sh.run_count = 0;
    } else {
      float *bnd = malloc(((size_t)wlen + 1u) * sizeof(float));
      if (bnd) {
        for (uint32_t u = 0; u <= wlen; u++)
          bnd[u] = -1.0f;
        for (uint32_t g = 0; g < sh.glyph_count; g++) {
          const BsShapeGlyph *gl = &sh.glyphs[g];
          uint32_t cl = gl->cluster;
          if (cl > wlen || gl->run >= sh.run_count) continue;
          bool rtl = sh.runs[gl->run].rtl;
          float edge = rtl ? gl->x + gl->adv : gl->x;
          // LTR keeps the left edge of the cluster's first glyph; RTL the right edge of its
          // rightmost glyph, which is the caret before the cluster in source order.
          if (bnd[cl] < 0.0f || (rtl && edge > bnd[cl])) bnd[cl] = edge;
        }
        float last = 0.0f;
        for (uint32_t u = 0; u <= wlen; u++) {
          if (bnd[u] < 0.0f)
            bnd[u] = last;
          else
            last = bnd[u];
        }
        bnd[wlen] = sh.width;
        memset(out, 0, (size_t)count * sizeof(float));
        uint64_t j = 0;
        uint32_t u = 0;
        while (u < wlen && j + 1 < count) {
          out[j++] = bnd[u];
          u += bs_u16_step(w, u, wlen);
        }
        out[count - 1] = sh.width;
        free(bnd);
        ret = count;
      }
    }
    bs_win_shape_free(&sh);
  }
  ReleaseSRWLockExclusive(&bs_lock);
  free(w);
  return ret;
}

static void bs_cp_u16(uint32_t cp, WCHAR *w, uint32_t *n) {
  if (cp < 0x10000u) {
    w[0] = (WCHAR)cp;
    *n = 1;
  } else {
    w[0] = (WCHAR)(0xD800u + ((cp - 0x10000u) >> 10));
    w[1] = (WCHAR)(0xDC00u + ((cp - 0x10000u) & 0x3FFu));
    *n = 2;
  }
}

uint64_t bloodshot_face_table(uint32_t slot, float *adv, uint64_t na,
                                 uint32_t *keys, uint64_t nk, float *kern,
                                 uint64_t np, float *caret, uint64_t nc) {
  if (!bloodshot_font_face_known(slot) || !adv || na < 99) return 0;
  memset(adv, 0, 99 * sizeof(float));
  static const uint32_t extra[4] = {0x2014u, 0xB7u, 0x2192u, 0x2026u};
  uint32_t cp[99];
  float em_adv[99];
  for (uint32_t i = 0; i < 99; i++)
    cp[i] = i < 95 ? 32u + i : extra[i - 95];
  AcquireSRWLockExclusive(&bs_lock);
  BsFace *f = bs_face_slot(slot, 1000.0f);
  uint64_t pairs = 0;
  if (f) {
    for (uint32_t i = 0; i < 99; i++) {
      WCHAR w[2];
      uint32_t n = 0;
      bs_cp_u16(cp[i], w, &n);
      BsShape sh;
      em_adv[i] = 0.0f;
      if (bs_shape_u16(w, n, 1000.0f, slot, true, &sh)) {
        em_adv[i] = sh.width / 1000.0f;
        bs_win_shape_free(&sh);
      }
    }
    for (int left = -1; left < 99; left++) {
      for (uint32_t right = 0; right < 99; right++) {
        if (left < 0) {
          adv[right] = em_adv[right];
          continue;
        }
        WCHAR w[4];
        uint32_t n = 0, k = 0;
        bs_cp_u16(cp[left], w, &k);
        n = k;
        bs_cp_u16(cp[right], w + n, &k);
        n += k;
        BsShape sh;
        if (!bs_shape_u16(w, n, 1000.0f, slot, true, &sh)) continue;
        if (sh.glyph_count == 0) {
          bs_win_shape_free(&sh);
          continue;
        }
        float edge = sh.glyphs[0].adv / 1000.0f - em_adv[left];
        float delta = edge +
                      (sh.glyph_count > 1 ? sh.glyphs[1].adv / 1000.0f : 0.0f) -
                      em_adv[right];
        bs_win_shape_free(&sh);
        if (fabsf(delta) < 0.00001f && fabsf(edge) < 0.00001f) continue;
        if (keys && kern && caret && pairs < nk && pairs < np && pairs < nc) {
          keys[pairs] = (uint32_t)left * 128u + right;
          caret[pairs] = edge;
          kern[pairs] = delta;
        }
        pairs++;
      }
    }
  }
  bool found = f != NULL;
  ReleaseSRWLockExclusive(&bs_lock);
  return found ? pairs + 1u : 0u;
}
