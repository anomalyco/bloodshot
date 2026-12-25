// Private DirectWrite geometry sink and cubic-Bezier ink-bounds helpers for text.c.
#pragma once

// ── Outline bounds (for ink metrics) ──────────────────────────────────────────────────────
typedef struct BsPt {
  float x, y;
} BsPt;
typedef struct BsBez {
  BsPt p1, p2, p3;
} BsBez;
typedef struct IDWriteGeometrySink IDWriteGeometrySink;
typedef struct IDWriteGeometrySinkVtbl {
  DW_IUNKNOWN_VTBL(IDWriteGeometrySink);
  void(STDMETHODCALLTYPE *SetFillMode)(IDWriteGeometrySink *, int);
  void(STDMETHODCALLTYPE *SetSegmentFlags)(IDWriteGeometrySink *, int);
  void(STDMETHODCALLTYPE *BeginFigure)(IDWriteGeometrySink *, BsPt, int);
  void(STDMETHODCALLTYPE *AddLines)(IDWriteGeometrySink *, const BsPt *, UINT32);
  void(STDMETHODCALLTYPE *AddBeziers)(IDWriteGeometrySink *, const BsBez *,
                                      UINT32);
  void(STDMETHODCALLTYPE *EndFigure)(IDWriteGeometrySink *, int);
  HRESULT(STDMETHODCALLTYPE *Close)(IDWriteGeometrySink *);
} IDWriteGeometrySinkVtbl;
struct IDWriteGeometrySink {
  const IDWriteGeometrySinkVtbl *lpVtbl;
};

typedef struct BsFaceVtblPrefix {
  DW_IUNKNOWN_VTBL(IDWriteFontFace);
  void *s3, *s4, *s5, *s6, *s7, *s8, *s9, *s10, *s11;
  HRESULT(STDMETHODCALLTYPE *TryGetFontTable)(IDWriteFontFace *, UINT32,
                                              const void **, UINT32 *, void **,
                                              BOOL *);
  void(STDMETHODCALLTYPE *ReleaseFontTable)(IDWriteFontFace *, void *);
  HRESULT(STDMETHODCALLTYPE *GetGlyphRunOutline)(
      IDWriteFontFace *, FLOAT, const UINT16 *, const FLOAT *,
      const DWRITE_GLYPH_OFFSET *, UINT32, BOOL, BOOL, IDWriteGeometrySink *);
} BsFaceVtblPrefix;

typedef struct BsInkSink {
  IDWriteGeometrySink iface;
  float minx, miny, maxx, maxy;
  bool any;
  BsPt cur, start;
} BsInkSink;

static void bs_ink_pt(BsInkSink *s, float x, float y) {
  if (!s->any) {
    s->minx = s->maxx = x;
    s->miny = s->maxy = y;
    s->any = true;
  } else {
    if (x < s->minx) s->minx = x;
    if (x > s->maxx) s->maxx = x;
    if (y < s->miny) s->miny = y;
    if (y > s->maxy) s->maxy = y;
  }
}
static float bs_cubic_at(float c0, float c1, float c2, float c3, float t) {
  float u = 1.0f - t;
  return u * u * u * c0 + 3.0f * u * u * t * c1 + 3.0f * u * t * t * c2 +
         t * t * t * c3;
}
static void bs_ink_axis(BsInkSink *s, int x_axis, float c0, float c1, float c2,
                        float c3) {
  float a = -c0 + 3.0f * c1 - 3.0f * c2 + c3;
  float b = 2.0f * (c0 - 2.0f * c1 + c2);
  float c = c1 - c0;
  float roots[2];
  int n = 0;
  if (fabsf(a) < 1e-9f) {
    if (fabsf(b) > 1e-9f) roots[n++] = -c / b;
  } else {
    float d = b * b - 4.0f * a * c;
    if (d >= 0.0f) {
      float q = sqrtf(d);
      roots[n++] = (-b + q) / (2.0f * a);
      roots[n++] = (-b - q) / (2.0f * a);
    }
  }
  for (int i = 0; i < n; i++) {
    float t = roots[i];
    if (!(t > 0.0f && t < 1.0f)) continue;
    float v = bs_cubic_at(c0, c1, c2, c3, t);
    if (x_axis)
      bs_ink_pt(s, v, s->cur.y);
    else
      bs_ink_pt(s, s->cur.x, v);
  }
}

static HRESULT STDMETHODCALLTYPE bs_gs_qi(IDWriteGeometrySink *This,
                                          REFIID riid, void **ppv) {
  if (!ppv) return E_POINTER;
  if (IsEqualIID(riid, &bs_iid_unknown)) {
    *ppv = This;
    return S_OK;
  }
  *ppv = NULL;
  return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE bs_gs_addref(IDWriteGeometrySink *This) {
  (void)This;
  return 1u;
}
static ULONG STDMETHODCALLTYPE bs_gs_release(IDWriteGeometrySink *This) {
  (void)This;
  return 1u;
}
static void STDMETHODCALLTYPE bs_gs_fill(IDWriteGeometrySink *This, int fill) {
  (void)This;
  (void)fill;
}
static void STDMETHODCALLTYPE bs_gs_seg(IDWriteGeometrySink *This, int flags) {
  (void)This;
  (void)flags;
}
static void STDMETHODCALLTYPE bs_gs_begin(IDWriteGeometrySink *This, BsPt p,
                                          int begin) {
  BsInkSink *s = (BsInkSink *)This;
  (void)begin;
  s->cur = s->start = p;
  bs_ink_pt(s, p.x, p.y);
}
static void STDMETHODCALLTYPE bs_gs_lines(IDWriteGeometrySink *This,
                                          const BsPt *p, UINT32 n) {
  BsInkSink *s = (BsInkSink *)This;
  for (UINT32 i = 0; i < n; i++) {
    bs_ink_pt(s, p[i].x, p[i].y);
    s->cur = p[i];
  }
}
static void STDMETHODCALLTYPE bs_gs_beziers(IDWriteGeometrySink *This,
                                            const BsBez *b, UINT32 n) {
  BsInkSink *s = (BsInkSink *)This;
  for (UINT32 i = 0; i < n; i++) {
    BsPt p0 = s->cur, p1 = b[i].p1, p2 = b[i].p2, p3 = b[i].p3;
    bs_ink_pt(s, p3.x, p3.y);
    s->cur = p3;
    bs_ink_axis(s, 1, p0.x, p1.x, p2.x, p3.x);
    bs_ink_axis(s, 0, p0.y, p1.y, p2.y, p3.y);
  }
}
static void STDMETHODCALLTYPE bs_gs_end(IDWriteGeometrySink *This, int end) {
  BsInkSink *s = (BsInkSink *)This;
  (void)end;
  s->cur = s->start;
}
static HRESULT STDMETHODCALLTYPE bs_gs_close(IDWriteGeometrySink *This) {
  (void)This;
  return S_OK;
}
static const IDWriteGeometrySinkVtbl bs_gs_vtbl = {
    .QueryInterface = bs_gs_qi,
    .AddRef = bs_gs_addref,
    .Release = bs_gs_release,
    .SetFillMode = bs_gs_fill,
    .SetSegmentFlags = bs_gs_seg,
    .BeginFigure = bs_gs_begin,
    .AddLines = bs_gs_lines,
    .AddBeziers = bs_gs_beziers,
    .EndFigure = bs_gs_end,
    .Close = bs_gs_close,
};
