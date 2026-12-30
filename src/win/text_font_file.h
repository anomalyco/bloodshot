// Private DirectWrite font-file and PostScript-name helpers for text.c.
#pragma once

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
