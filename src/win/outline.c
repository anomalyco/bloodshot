// Windows glyph outline tessellation for bloodshot (src/win/outline.c).
//
// bloodshot_text_anim_line is the TextMetricsHost seam Stage.animated_text uses: one line of
// UTF-8 becomes (a) the left/right pen edge of every grapheme cluster and (b) a baseline-local
// triangle mesh of the glyph outlines, both as the Linux host (FreeType + GLU tessellation +
// FriBidi) reports them.
//
// DirectWrite supplies the outline (IDWriteFontFace::GetGlyphRunOutline) into a Direct2D path
// geometry, and Direct2D's own tessellator turns that path into a watertight triangle mesh under
// the fill rule the glyph was drawn with. An edge two triangles share is interior: it gets the
// TRI_SHARP bit ui.tri_solid's top-left rule needs so the seam is blended once, while real
// outline edges keep analytic antialiasing. Direct2D is loaded from d2d1.dll at first use, so
// this module adds no link-time library.
//
// The BsShape record is the mirror of src/win/text.c; shape once through that seam.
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

// The ui package's pure-C DirectWrite COM declarations (vendored in src/vendor/ui/).
#include "../vendor/ui/win/dwrite_c.h"

#ifndef BS_TEXT_MAX_BYTES
#define BS_TEXT_MAX_BYTES 1048576u
#endif
#define BS_TRI_MAX 131072u
#define BS_TRI_SHARP_AB 8u
#define BS_TRI_SHARP_BC 16u
#define BS_TRI_SHARP_CA 32u

#include "text_shape.h"

// ── DirectWrite outline sink (the ID2D1SimplifiedGeometrySink vtable) ─────────────────────
typedef struct BsPt {
  float x, y;
} BsPt;
typedef struct BsBez {
  BsPt p1, p2, p3;
} BsBez;
typedef struct IDWriteGeometrySink IDWriteGeometrySink;
typedef struct BsGeometrySinkVtbl {
  DW_IUNKNOWN_VTBL(IDWriteGeometrySink);
  void(STDMETHODCALLTYPE *SetFillMode)(IDWriteGeometrySink *, int);
  void(STDMETHODCALLTYPE *SetSegmentFlags)(IDWriteGeometrySink *, int);
  void(STDMETHODCALLTYPE *BeginFigure)(IDWriteGeometrySink *, BsPt, int);
  void(STDMETHODCALLTYPE *AddLines)(IDWriteGeometrySink *, const BsPt *, UINT32);
  void(STDMETHODCALLTYPE *AddBeziers)(IDWriteGeometrySink *, const BsBez *,
                                      UINT32);
  void(STDMETHODCALLTYPE *EndFigure)(IDWriteGeometrySink *, int);
  HRESULT(STDMETHODCALLTYPE *Close)(IDWriteGeometrySink *);
} BsGeometrySinkVtbl;
struct IDWriteGeometrySink {
  const BsGeometrySinkVtbl *lpVtbl;
};

typedef struct BsFaceVtblPrefix {
  DW_IUNKNOWN_VTBL(IDWriteFontFace);
  void *s3, *s4, *s5, *s6, *s7, *s8, *s9, *s10, *s11, *s12, *s13;
  HRESULT(STDMETHODCALLTYPE *GetGlyphRunOutline)(
      IDWriteFontFace *, FLOAT, const UINT16 *, const FLOAT *,
      const DWRITE_GLYPH_OFFSET *, UINT32, BOOL, BOOL, IDWriteGeometrySink *);
} BsFaceVtblPrefix;

// ── Direct2D path geometry and tessellation sink (d2d1.dll, loaded lazily) ────────────────
typedef struct BsTri {
  float ax, ay, bx, by, cx, cy;
  uint32_t cluster, flags;
} BsTri;

typedef struct BsTessSink BsTessSink;
typedef struct BsTessSinkVtbl {
  DW_IUNKNOWN_VTBL(BsTessSink);
  void(STDMETHODCALLTYPE *AddTriangles)(BsTessSink *, const float *, UINT32);
  HRESULT(STDMETHODCALLTYPE *Close)(BsTessSink *);
} BsTessSinkVtbl;
struct BsTessSink {
  const BsTessSinkVtbl *lpVtbl;
  BsTri *tri;
  uint32_t count, cap;
  bool overflow;
};

typedef struct ID2D1PathGeometry ID2D1PathGeometry;
typedef struct BsD2DPathVtbl {
  DW_IUNKNOWN_VTBL(ID2D1PathGeometry);
  void *s3, *s4, *s5, *s6, *s7, *s8, *s9;
  HRESULT(STDMETHODCALLTYPE *Tessellate)(ID2D1PathGeometry *, const void *,
                                        float, BsTessSink *);
  void *s11, *s12, *s13, *s14, *s15, *s16;
  HRESULT(STDMETHODCALLTYPE *Open)(ID2D1PathGeometry *,
                                   IDWriteGeometrySink **);
} BsD2DPathVtbl;
struct ID2D1PathGeometry {
  const BsD2DPathVtbl *lpVtbl;
};

typedef struct BsD2DFactoryVtbl {
  DW_IUNKNOWN_VTBL(void);
  void *s3, *s4, *s5, *s6, *s7, *s8, *s9;
  HRESULT(STDMETHODCALLTYPE *CreatePathGeometry)(void *,
                                                 ID2D1PathGeometry **);
} BsD2DFactoryVtbl;

static const GUID bs_iid_unknown = {
    0x00000000u, 0x0000u, 0x0000u,
    {0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
static const GUID bs_iid_tess_sink = {
    0x2CD906C1u, 0x12E2u, 0x11DCu,
    {0x9F, 0xED, 0x00, 0x11, 0x43, 0xA0, 0x55, 0xF9}};

static HRESULT STDMETHODCALLTYPE bs_tess_qi(BsTessSink *This, REFIID riid,
                                            void **ppv) {
  if (!ppv) return E_POINTER;
  if (riid && (IsEqualIID(riid, &bs_iid_unknown) ||
               IsEqualIID(riid, &bs_iid_tess_sink))) {
    *ppv = This;
    return S_OK;
  }
  *ppv = NULL;
  return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE bs_tess_addref(BsTessSink *This) {
  (void)This;
  return 1u;
}
static ULONG STDMETHODCALLTYPE bs_tess_release(BsTessSink *This) {
  (void)This;
  return 1u;
}
static void STDMETHODCALLTYPE bs_tess_triangles(BsTessSink *This,
                                                const float *v, UINT32 count) {
  BsTessSink *s = This;
  for (UINT32 i = 0; i < count; i++) {
    if (s->count >= s->cap) {
      uint32_t cap = s->cap ? s->cap * 2u : 256u;
      if (cap > BS_TRI_MAX) cap = BS_TRI_MAX;
      BsTri *q = cap > s->cap ? realloc(s->tri, (size_t)cap * sizeof(BsTri)) : NULL;
      if (!q) {
        s->overflow = true;
        return;
      }
      s->tri = q;
      s->cap = cap;
    }
    BsTri *t = &s->tri[s->count++];
    t->ax = v[i * 6 + 0];
    t->ay = v[i * 6 + 1];
    t->bx = v[i * 6 + 2];
    t->by = v[i * 6 + 3];
    t->cx = v[i * 6 + 4];
    t->cy = v[i * 6 + 5];
    t->cluster = 0;
    t->flags = 0;
  }
}
static HRESULT STDMETHODCALLTYPE bs_tess_close(BsTessSink *This) {
  (void)This;
  return S_OK;
}
static const BsTessSinkVtbl bs_tess_vtbl = {
    .QueryInterface = bs_tess_qi,
    .AddRef = bs_tess_addref,
    .Release = bs_tess_release,
    .AddTriangles = bs_tess_triangles,
    .Close = bs_tess_close,
};

static const GUID bs_iid_d2d_factory = {
    0x06152247u, 0x6F50u, 0x465Au,
    {0x92, 0x45, 0x11, 0x8B, 0xFD, 0x3B, 0x60, 0x07}};
typedef HRESULT(WINAPI *BsD2DCreateFactoryFn)(int, const GUID *, const void *,
                                              void **);
static _Thread_local void *bs_d2d_factory;

static void *bs_d2d(void) {
  if (bs_d2d_factory) return bs_d2d_factory;
  HMODULE dll =
      LoadLibraryExW(L"d2d1.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!dll) return NULL;
  BsD2DCreateFactoryFn create =
      (BsD2DCreateFactoryFn)(void *)GetProcAddress(dll, "D2D1CreateFactory");
  if (!create) {
    FreeLibrary(dll);
    return NULL;
  }
  void *factory = NULL;
  if (FAILED(create(0 /* D2D1_FACTORY_TYPE_SINGLE_THREADED */,
                    &bs_iid_d2d_factory, NULL, &factory)) ||
      !factory) {
    FreeLibrary(dll);
    return NULL;
  }
  bs_d2d_factory = factory;
  return factory;
}

static ID2D1PathGeometry *bs_path(void) {
  void *factory = bs_d2d();
  if (!factory) return NULL;
  const BsD2DFactoryVtbl *vt = *(const BsD2DFactoryVtbl *const *)factory;
  if (!vt || !vt->CreatePathGeometry) return NULL;
  ID2D1PathGeometry *path = NULL;
  if (FAILED(vt->CreatePathGeometry(factory, &path)) || !path) return NULL;
  return path;
}

static bool bs_glyph_mesh(IDWriteFontFace *face, uint16_t gid, float em,
                          BsTessSink *sink) {
  memset(sink, 0, sizeof(*sink));
  sink->lpVtbl = &bs_tess_vtbl;
  ID2D1PathGeometry *path = bs_path();
  if (!path) return false;
  IDWriteGeometrySink *gs = NULL;
  bool ok = SUCCEEDED(path->lpVtbl->Open(path, &gs)) && gs;
  if (ok) {
    UINT16 g = gid;
    FLOAT adv = 0.0f;
    DWRITE_GLYPH_OFFSET off;
    off.advanceOffset = 0.0f;
    off.ascenderOffset = 0.0f;
    const BsFaceVtblPrefix *vt = (const BsFaceVtblPrefix *)face->lpVtbl;
    HRESULT hr = E_FAIL;
    if (vt && vt->GetGlyphRunOutline)
      hr = vt->GetGlyphRunOutline(face, em, &g, &adv, &off, 1, FALSE, FALSE, gs);
    gs->lpVtbl->Close(gs);
    gs->lpVtbl->Release(gs);
    ok = SUCCEEDED(hr);
    if (ok) {
      HRESULT th = path->lpVtbl->Tessellate(path, NULL, 0.25f, sink);
      ok = SUCCEEDED(th) && !sink->overflow;
    }
  }
  path->lpVtbl->Release(path);
  return ok;
}

// ── Interior-edge flags ───────────────────────────────────────────────────────────────────
typedef struct BsEdgeRec {
  int32_t k[4];
  uint16_t count;
  bool used;
} BsEdgeRec;

static uint32_t bs_edge_hash(const int32_t k[4]) {
  uint32_t h = 2166136261u;
  for (int i = 0; i < 4; i++) {
    h ^= (uint32_t)k[i];
    h *= 16777619u;
  }
  return h;
}

static void bs_edge_key(BsPt a, BsPt b, int32_t k[4]) {
  int32_t ax = (int32_t)lroundf(a.x * 1024.0f);
  int32_t ay = (int32_t)lroundf(a.y * 1024.0f);
  int32_t bx = (int32_t)lroundf(b.x * 1024.0f);
  int32_t by = (int32_t)lroundf(b.y * 1024.0f);
  bool swap = ax > bx || (ax == bx && ay > by);
  if (swap) {
    k[0] = bx;
    k[1] = by;
    k[2] = ax;
    k[3] = ay;
  } else {
    k[0] = ax;
    k[1] = ay;
    k[2] = bx;
    k[3] = by;
  }
}

static BsEdgeRec *bs_edge_slot(BsEdgeRec *tab, uint32_t mask, const int32_t k[4],
                               bool insert) {
  uint32_t i = bs_edge_hash(k) & mask;
  for (uint32_t probe = 0; probe <= mask; probe++) {
    BsEdgeRec *r = &tab[i];
    if (!r->used) {
      if (!insert) return NULL;
      memcpy(r->k, k, sizeof r->k);
      r->used = true;
      r->count = 0;
      return r;
    }
    if (!memcmp(r->k, k, sizeof r->k)) return r;
    i = (i + 1u) & mask;
  }
  return NULL;
}

// Mark every edge that two triangles share as a sharp interior edge, leaving the glyph's own
// outline edges smooth for ui.tri_solid's analytic antialiasing.
static bool bs_mark_edges(BsTri *tri, uint32_t n) {
  if (!tri || !n) return true;
  // n disjoint triangles carry 3*n unique edges; size >= 4*n keeps load <= 0.75
  // and guarantees at least one empty slot without overflowing the probe table.
  uint64_t want = (uint64_t)n * 4u;
  uint32_t size = 1u;
  while ((uint64_t)size < want) {
    if (size > UINT32_MAX / 2u) return false;
    size <<= 1;
  }
  if ((size_t)size > SIZE_MAX / sizeof(BsEdgeRec)) return false;
  BsEdgeRec *tab = calloc(size, sizeof(BsEdgeRec));
  if (!tab) return false;
  uint32_t mask = size - 1u;
  for (uint32_t i = 0; i < n; i++) {
    BsPt a = {tri[i].ax, tri[i].ay};
    BsPt b = {tri[i].bx, tri[i].by};
    BsPt c = {tri[i].cx, tri[i].cy};
    int32_t k[4];
    bs_edge_key(a, b, k);
    BsEdgeRec *r = bs_edge_slot(tab, mask, k, true);
    if (r && r->count < 65535u) r->count++;
    bs_edge_key(b, c, k);
    r = bs_edge_slot(tab, mask, k, true);
    if (r && r->count < 65535u) r->count++;
    bs_edge_key(c, a, k);
    r = bs_edge_slot(tab, mask, k, true);
    if (r && r->count < 65535u) r->count++;
  }
  for (uint32_t i = 0; i < n; i++) {
    BsPt a = {tri[i].ax, tri[i].ay};
    BsPt b = {tri[i].bx, tri[i].by};
    BsPt c = {tri[i].cx, tri[i].cy};
    int32_t k[4];
    uint32_t flags = 0;
    bs_edge_key(a, b, k);
    BsEdgeRec *r = bs_edge_slot(tab, mask, k, false);
    if (r && r->count > 1u) flags |= BS_TRI_SHARP_AB;
    bs_edge_key(b, c, k);
    r = bs_edge_slot(tab, mask, k, false);
    if (r && r->count > 1u) flags |= BS_TRI_SHARP_BC;
    bs_edge_key(c, a, k);
    r = bs_edge_slot(tab, mask, k, false);
    if (r && r->count > 1u) flags |= BS_TRI_SHARP_CA;
    tri[i].flags = flags;
  }
  free(tab);
  return true;
}

// ── UTF-8 codepoints, grapheme clusters and the public seam ───────────────────────────────
static int bs_utf8_next(const uint8_t *s, size_t n, size_t *i, uint32_t *cp) {
  size_t at = *i;
  uint32_t b0 = s[at];
  if (b0 < 0x80u) {
    *cp = b0;
    *i = at + 1;
    return 0;
  }
  uint32_t need, v, min;
  if (b0 >= 0xC2u && b0 <= 0xDFu) {
    need = 2;
    v = b0 & 0x1Fu;
    min = 0x80u;
  } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
    need = 3;
    v = b0 & 0x0Fu;
    min = 0x800u;
  } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
    need = 4;
    v = b0 & 0x07u;
    min = 0x10000u;
  } else {
    return -1;
  }
  if (at + need > n) return -1;
  for (uint32_t k = 1; k < need; k++) {
    uint32_t b = s[at + k];
    if ((b & 0xC0u) != 0x80u) return -1;
    v = (v << 6) | (b & 0x3Fu);
  }
  if (v < min || v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) return -1;
  *cp = v;
  *i = at + need;
  return 0;
}

static uint32_t bs_cluster_of(const uint32_t *bounds, uint64_t count,
                              uint32_t u) {
  uint64_t lo = 0, hi = count - 1;
  while (lo + 1 < hi) {
    uint64_t mid = (lo + hi) / 2u;
    if (bounds[mid] <= u)
      lo = mid;
    else
      hi = mid;
  }
  return (uint32_t)lo;
}

static bool bs_emit_glyph(BsTri *tri, uint32_t n, BsTri *out, uint64_t cap,
                          uint64_t *used, float ox, float oy,
                          uint32_t cluster) {
  if ((uint64_t)n > cap - *used) return false;
  for (uint32_t i = 0; i < n; i++) {
    BsTri *t = &out[(*used)++];
    t->ax = tri[i].ax + ox;
    t->ay = tri[i].ay + oy;
    t->bx = tri[i].bx + ox;
    t->by = tri[i].by + oy;
    t->cx = tri[i].cx + ox;
    t->cy = tri[i].cy + oy;
    t->cluster = cluster;
    t->flags = tri[i].flags;
  }
  return true;
}

uint64_t bloodshot_text_anim_line(const uint8_t *s, uint64_t len, float pt,
                                     uint32_t face, const uint32_t *bounds,
                                     uint64_t count, float *edges,
                                     uint64_t edge_cap, void *out,
                                     uint64_t cap) {
  if (!s || !len || len > BS_TEXT_MAX_BYTES || !(pt > 0.0f && pt <= 4096.0f) ||
      !bounds || count < 2 || count > len + 1 || bounds[0] != 0u || !edges ||
      edge_cap < 2u * (count - 1u) || (!out && cap) ||
      cap > SIZE_MAX / sizeof(BsTri))
    return 0;
  uint64_t clusters = count - 1u;
  memset(edges, 0, (size_t)(2u * clusters) * sizeof(float));
  for (uint64_t i = 1; i < count; i++)
    if (bounds[i] <= bounds[i - 1])
      return 0;
  size_t at = 0;
  uint64_t units = 0, cl = 0;
  bool valid = true;
  while (at < len) {
    uint32_t cp = 0;
    if (bs_utf8_next(s, (size_t)len, &at, &cp)) {
      valid = false;
      break;
    }
    if (units == bounds[cl + 1]) {
      cl++;
      if (cl >= count - 1) {
        valid = false;
        break;
      }
    }
    if (units > bounds[cl + 1]) {
      valid = false;
      break;
    }
    units += cp > 0xFFFFu ? 2u : 1u;
  }
  if (!valid || cl + 2 != count || bounds[cl + 1] != units)
    return 0;

  BsShape sh;
  if (!bs_win_shape_line(s, len, pt, face, &sh))
    return 0;
  if ((sh.glyph_count && !sh.glyphs) || (sh.run_count && !sh.runs)) {
    if (!sh.runs) sh.run_count = 0;
    bs_win_shape_free(&sh);
    return 0;
  }
  BsTri *slot = (BsTri *)out;
  uint64_t used = 0;
  bool missing = false, failed = false;
  uint32_t prevk = UINT32_MAX;
  for (uint32_t gi = 0; gi < sh.glyph_count; gi++) {
    BsShapeGlyph *g = &sh.glyphs[gi];
    if (g->run >= sh.run_count) continue;
    uint32_t k = bs_cluster_of(bounds, count, g->cluster);
    if (k >= clusters) k = (uint32_t)(clusters - 1u);
    bool rtl = sh.runs[g->run].rtl;
    if (k != prevk) {
      edges[2u * k + (rtl ? 1u : 0u)] = g->x;
      prevk = k;
    }
    if (g->gid == 0 || sh.runs[g->run].color || !sh.runs[g->run].face) {
      missing = true;
    } else if (!missing && !failed) {
      BsTessSink sink;
      if (!bs_glyph_mesh(sh.runs[g->run].face, g->gid, sh.runs[g->run].em, &sink) ||
          !bs_mark_edges(sink.tri, sink.count)) {
        failed = true;
      } else {
        float origin = rtl ? edges[2u * k + 1u] : edges[2u * k];
        float ox = g->x - origin + g->dx;
        float oy = -g->dy;
        if (!bs_emit_glyph(sink.tri, sink.count, slot, cap, &used, ox, oy, k))
          failed = true;
      }
      free(sink.tri);
    }
    edges[2u * k + (rtl ? 0u : 1u)] = g->x + g->adv;
  }
  bs_win_shape_free(&sh);
  if (missing || failed) {
    if (used) memset(slot, 0, (size_t)used * sizeof(BsTri));
    return missing ? UINT64_MAX : cap + 2u;
  }
  return used + 1u;
}
