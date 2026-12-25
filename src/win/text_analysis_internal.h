// Private UTF-16 conversion and DirectWrite analysis COM objects for text_analysis.h.
#pragma once

// ── UTF-16 conversion and text analysis COM objects ────────────────────────────────────────
static bool bs_utf8_to_utf16(const uint8_t *s, uint64_t n, WCHAR **out,
                             uint32_t *out_len) {
  *out = NULL;
  *out_len = 0;
  if (!s || n == 0 || n > BS_TEXT_MAX_BYTES || n > 0x7FFFFFFEu) return false;
  int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)s,
                                 (int)n, NULL, 0);
  if (need <= 0) return false;
  WCHAR *w = malloc((size_t)need * sizeof(WCHAR));
  if (!w) return false;
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)s, (int)n,
                          w, need) != need) {
    free(w);
    return false;
  }
  *out = w;
  *out_len = (uint32_t)need;
  return true;
}

static uint32_t bs_u16_cp(const WCHAR *w, uint32_t i, uint32_t len) {
  uint32_t c = w[i];
  if (c >= 0xD800u && c <= 0xDBFFu && i + 1 < len && w[i + 1] >= 0xDC00u &&
      w[i + 1] <= 0xDFFFu)
    return 0x10000u + ((c - 0xD800u) << 10) + (w[i + 1] - 0xDC00u);
  return c;
}
static uint32_t bs_u16_step(const WCHAR *w, uint32_t i, uint32_t len) {
  uint32_t c = w[i];
  return (c >= 0xD800u && c <= 0xDBFFu && i + 1 < len && w[i + 1] >= 0xDC00u &&
          w[i + 1] <= 0xDFFFu)
             ? 2u
             : 1u;
}

typedef struct BsSource {
  IDWriteTextAnalysisSource iface;
  const WCHAR *text;
  uint32_t len;
  const WCHAR *locale;
  DWRITE_READING_DIRECTION dir;
} BsSource;

static HRESULT STDMETHODCALLTYPE bs_src_qi(IDWriteTextAnalysisSource *This,
                                           REFIID riid, void **ppv) {
  if (!ppv) return E_POINTER;
  if (IsEqualIID(riid, &bs_iid_unknown) ||
      IsEqualIID(riid, &UI_IID_IDWriteTextAnalysisSource)) {
    *ppv = This;
    return S_OK;
  }
  *ppv = NULL;
  return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE bs_src_addref(IDWriteTextAnalysisSource *This) {
  (void)This;
  return 1u;
}
static ULONG STDMETHODCALLTYPE bs_src_release(IDWriteTextAnalysisSource *This) {
  (void)This;
  return 1u;
}
static HRESULT STDMETHODCALLTYPE bs_src_at(IDWriteTextAnalysisSource *This,
                                           UINT32 pos, const WCHAR **str,
                                           UINT32 *len) {
  BsSource *s = (BsSource *)This;
  if (pos >= s->len) {
    *str = NULL;
    *len = 0;
    return S_OK;
  }
  *str = s->text + pos;
  *len = s->len - pos;
  return S_OK;
}
static HRESULT STDMETHODCALLTYPE bs_src_before(IDWriteTextAnalysisSource *This,
                                               UINT32 pos, const WCHAR **str,
                                               UINT32 *len) {
  BsSource *s = (BsSource *)This;
  if (pos == 0 || pos > s->len) {
    *str = NULL;
    *len = 0;
    return S_OK;
  }
  *str = s->text;
  *len = pos;
  return S_OK;
}
static DWRITE_READING_DIRECTION STDMETHODCALLTYPE
bs_src_dir(IDWriteTextAnalysisSource *This) {
  return ((BsSource *)This)->dir;
}
static HRESULT STDMETHODCALLTYPE bs_src_locale(IDWriteTextAnalysisSource *This,
                                               UINT32 pos, UINT32 *len,
                                               const WCHAR **locale) {
  BsSource *s = (BsSource *)This;
  *len = pos < s->len ? s->len - pos : 0;
  *locale = s->locale;
  return S_OK;
}
static HRESULT STDMETHODCALLTYPE bs_src_numsub(IDWriteTextAnalysisSource *This,
                                               UINT32 pos, UINT32 *len,
                                               void **sub) {
  BsSource *s = (BsSource *)This;
  *len = pos < s->len ? s->len - pos : 0;
  *sub = NULL;
  return S_OK;
}
static const IDWriteTextAnalysisSourceVtbl bs_src_vtbl = {
    .QueryInterface = bs_src_qi,
    .AddRef = bs_src_addref,
    .Release = bs_src_release,
    .GetTextAtPosition = bs_src_at,
    .GetTextBeforePosition = bs_src_before,
    .GetParagraphReadingDirection = bs_src_dir,
    .GetLocaleName = bs_src_locale,
    .GetNumberSubstitution = bs_src_numsub,
};

typedef struct BsScriptRun {
  uint32_t start, len;
  DWRITE_SCRIPT_ANALYSIS sa;
} BsScriptRun;
typedef struct BsSink {
  IDWriteTextAnalysisSink iface;
  BsScriptRun local[BS_RUN_SCRIPTS];
  BsScriptRun *run;
  uint32_t capacity;
  uint32_t count;
  uint8_t *levels; // when set, SetBidiLevel fills resolved levels for AnalyzeBidi
  uint32_t level_cap;
} BsSink;

static HRESULT STDMETHODCALLTYPE bs_sink_qi(IDWriteTextAnalysisSink *This,
                                            REFIID riid, void **ppv) {
  if (!ppv) return E_POINTER;
  if (IsEqualIID(riid, &bs_iid_unknown) ||
      IsEqualIID(riid, &UI_IID_IDWriteTextAnalysisSink)) {
    *ppv = This;
    return S_OK;
  }
  *ppv = NULL;
  return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE bs_sink_addref(IDWriteTextAnalysisSink *This) {
  (void)This;
  return 1u;
}
static ULONG STDMETHODCALLTYPE bs_sink_release(IDWriteTextAnalysisSink *This) {
  (void)This;
  return 1u;
}
static HRESULT STDMETHODCALLTYPE bs_sink_script(IDWriteTextAnalysisSink *This,
                                                UINT32 pos, UINT32 len,
                                                const DWRITE_SCRIPT_ANALYSIS *sa) {
  BsSink *s = (BsSink *)This;
  if (!sa || !s->run) return E_INVALIDARG;
  if (s->count == s->capacity) {
    if (s->capacity >= BS_TEXT_MAX_BYTES) return E_OUTOFMEMORY;
    uint32_t cap = 2 * s->capacity;
    BsScriptRun *grown = malloc(cap * sizeof(*grown));
    if (!grown) return E_OUTOFMEMORY;
    memcpy(grown, s->run, s->count * sizeof(*grown));
    if (s->run != s->local) free(s->run);
    s->run = grown;
    s->capacity = cap;
  }
  {
    s->run[s->count].start = pos;
    s->run[s->count].len = len;
    s->run[s->count].sa = *sa;
    s->count++;
  }
  return S_OK;
}
static HRESULT STDMETHODCALLTYPE bs_sink_lb(IDWriteTextAnalysisSink *This,
                                            UINT32 p, UINT32 l,
                                            const void *b) {
  (void)This;
  (void)p;
  (void)l;
  (void)b;
  return S_OK;
}
static HRESULT STDMETHODCALLTYPE bs_sink_bidi(IDWriteTextAnalysisSink *This,
                                              UINT32 p, UINT32 l, UINT8 e,
                                              UINT8 r) {
  BsSink *s = (BsSink *)This;
  (void)e;
  if (s->levels && p < s->level_cap) {
    UINT32 end = l > s->level_cap - p ? s->level_cap : p + l;
    memset(s->levels + p, r, end - p);
  }
  return S_OK;
}
static HRESULT STDMETHODCALLTYPE bs_sink_num(IDWriteTextAnalysisSink *This,
                                             UINT32 p, UINT32 l, void *s) {
  (void)This;
  (void)p;
  (void)l;
  (void)s;
  return S_OK;
}
static const IDWriteTextAnalysisSinkVtbl bs_sink_vtbl = {
    .QueryInterface = bs_sink_qi,
    .AddRef = bs_sink_addref,
    .Release = bs_sink_release,
    .SetScriptAnalysis = bs_sink_script,
    .SetLineBreakpoints = bs_sink_lb,
    .SetBidiLevel = bs_sink_bidi,
    .SetNumberSubstitution = bs_sink_num,
};
