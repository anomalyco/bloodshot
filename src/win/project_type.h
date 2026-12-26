// One DirectWrite file slot shared by label verification, metrics and paths.
// The UI resolves a standalone file by its path. Never feed it a collection
// name: its family resolver cannot promise a particular PostScript member.
#pragma once
#include "../mac/err_shared.h"
#include "../linux/linear_seq.h"

typedef struct {
  char path[1024]; // The UI's PATH_CAP, in UTF-8 bytes including the terminator.
  char digest[65];
  BY_HANDLE_FILE_INFORMATION id;
} BsProjectFace;

static BsProjectFace bs_project[BS_FACE_SLOTS];
static bool bs_fonts_sealed;

void bloodshot_project_fonts_seal(void) {
  AcquireSRWLockExclusive(&bs_lock);
  bs_fonts_sealed = true;
  ReleaseSRWLockExclusive(&bs_lock);
}

static bool bs_same_font_file(const BY_HANDLE_FILE_INFORMATION *a,
                              const BY_HANDLE_FILE_INFORMATION *b) {
  return a->dwVolumeSerialNumber == b->dwVolumeSerialNumber &&
         a->nFileIndexHigh == b->nFileIndexHigh && a->nFileIndexLow == b->nFileIndexLow &&
         a->nFileSizeHigh == b->nFileSizeHigh && a->nFileSizeLow == b->nFileSizeLow &&
         CompareFileTime(&a->ftLastWriteTime, &b->ftLastWriteTime) == 0;
}

static bool bs_static_face(IDWriteFontFace *face) {
  const BsFaceVtblPrefix *vt = (const BsFaceVtblPrefix *)face->lpVtbl;
  if (!vt->TryGetFontTable || !vt->ReleaseFontTable || bs_face_color(face)) return false;
  const void *data = NULL;
  UINT32 size = 0;
  void *ctx = NULL;
  BOOL found = FALSE;
  HRESULT hr = vt->TryGetFontTable(face, 0x72617666u /* fvar */, &data, &size, &ctx, &found);
  if (ctx) vt->ReleaseFontTable(face, ctx);
  return SUCCEEDED(hr) && !found;
}

// FILE_SHARE_READ holds the file steady from hashing through face creation.
// The caller holds bs_lock. A rejected face never replaces a working one.
static const char *bs_project_bind(HANDLE file, const WCHAR *path, BsProjectFace *type,
                                   uint32_t slot, const uint8_t *hash) {
  if (GetFileType(file) != FILE_TYPE_DISK || !GetFileInformationByHandle(file, &type->id) ||
      type->id.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY || type->id.nFileSizeHigh ||
      type->id.nFileSizeLow < 12 || type->id.nFileSizeLow > (128u << 20))
    return "expected a regular font file up to 128 MiB";
  const BsProjectFace *prev = &bs_project[slot];
  if (bs_faces[slot].set) {
    if (!bs_project_bound[slot] || strcmp(prev->path, type->path) ||
        !bs_same_font_file(&prev->id, &type->id) || (hash && memcmp(prev->digest, hash, 64)))
      return "slot already bound to a different face; restart preview after changing fonts";
    return NULL;
  }
  if (bs_fonts_sealed) return "restart preview after adding a font";
  DWORD size = type->id.nFileSizeLow, got = 0;
  uint8_t *bytes = malloc(size);
  if (!bytes || !ReadFile(file, bytes, size, &got, NULL) || got != size) {
    free(bytes);
    return "cannot read font file";
  }
  int kind = !memcmp(bytes, "OTTO", 4) ? 0 :
             !memcmp(bytes, "\0\1\0\0", 4) || !memcmp(bytes, "true", 4) ? 1 : -1;
  bs_linux_sha256_hex(bytes, size, type->digest);
  free(bytes);
  if (hash && memcmp(type->digest, hash, 64)) return "font SHA-256 mismatch";
  if (kind < 0) return "expected a standalone OpenType font";
  if (!bs_open_file_face(path, kind, NULL, slot)) return "cannot open font in DirectWrite";
  if (!bs_static_face(bs_faces[slot].face)) {
    bs_drop_face(&bs_faces[slot]);
    return "expected a static outline font";
  }
  bs_project[slot] = *type;
  bs_project_bound[slot] = true;
  return NULL;
}

static const char *bs_project_label(uint32_t slot, const WCHAR *text, uint32_t len,
                                    float pt, float width) {
  IDWriteFontFace *face = bs_faces[slot].face;
  for (uint32_t start = 0; start < len;) {
    uint32_t end = start;
    while (end < len && text[end] != L'\n') end++;
    if (end > start) {
      BsShape line;
      if (!bs_shape_u16(text + start, end - start, pt, slot, true, &line))
        return "cannot shape this label";
      const char *err = NULL;
      if (!line.glyph_count || line.glyph_count > 4096 || !line.run_count)
        err = "cannot shape this label";
      for (uint32_t r = 0; !err && r < line.run_count; r++)
        if (line.runs[r].face != face) err = "missing glyph in requested face";
      for (uint32_t i = 0; !err && i < line.glyph_count; i++)
        if (!line.glyphs[i].gid) err = "missing glyph in requested face";
      if (!err && width > 20 && line.width > width + 1 && !bs_has_glyph(face, 0x2026))
        err = "missing glyph for truncation ellipsis";
      bs_win_shape_free(&line);
      if (err) return err;
    }
    start = end + 1;
  }
  return NULL;
}

uint64_t bloodshot_project_font(const uint8_t *path, uint64_t path_len,
                                   const uint8_t *ps, uint64_t ps_len,
                                   const uint8_t *hash, uint64_t hash_len,
                                   uint32_t slot, const uint8_t *text, uint64_t len,
                                   float pt, float width, uint8_t *out, uint64_t cap) {
  (void)ps;
  BsProjectFace type = {0};
  WCHAR wide[1024], *label = NULL;
  uint32_t n = 0;
  const char *err = "invalid file, slot, text or size";
  if (!path || !path_len || path_len >= sizeof type.path || memchr(path, 0, path_len) ||
      slot < BS_FACE_USER || slot >= BS_FACE_SLOTS || !text || !len || len > 2048 ||
      memchr(text, 0, len) || !(pt >= 6 && pt <= 1024 && width >= 0 && isfinite(width)) ||
      (hash_len && (!hash || hash_len != 64))) goto failed;
  memcpy(type.path, path, path_len);
  int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, type.path, -1, wide, 1024);
  if (count < 4 || !bs_media_wide_is_absolute(wide) ||
      (wide[1] != L':' && wide[1] != L'\\' && wide[1] != L'/')) goto failed;
  const WCHAR *ext = wcsrchr(wide, L'.');
  err = "Windows requires a standalone .ttf or .otf file";
  if (ps_len || !ext || (_wcsicmp(ext, L".ttf") && _wcsicmp(ext, L".otf"))) goto failed;
  err = "invalid UTF-8 in text label";
  if (!bs_utf8_to_utf16(text, len, &label, &n)) goto failed;
  HANDLE file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ, NULL,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  err = "cannot open font file";
  if (file != INVALID_HANDLE_VALUE) {
    AcquireSRWLockExclusive(&bs_lock);
    err = bs_project_bind(file, wide, &type, slot, hash_len ? hash : NULL);
    if (!err) err = bs_project_label(slot, label, n, pt, width);
    ReleaseSRWLockExclusive(&bs_lock);
    CloseHandle(file);
  }
  free(label);
  if (!err) return 0;
failed:
  return out && cap ? bs_err_copy(err, 512, out, cap) : 1;
}
